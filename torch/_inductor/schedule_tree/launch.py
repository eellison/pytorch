"""The runtime side of a tree kernel's launch: the decorator the emitted
kernel names (triton_emit.Adapter.heuristics_decorator). The config list is
the planner's (triton_emit.launch_configs, the list the cost model priced);
no heuristic wrapper of Inductor's runtime runs on it. It goes to
`cached_autotune` as declared, and the first launch checks that the config
the autotuner settled on is one of the declared, or one a named tuning
operation made of a declared one (st-astra/INHERITED.md lists them). With
config.triton.schedule_tree_spill_adjust the post-compile step also runs the
spill adjust (adjust.py) on a list whose compiled readings all spill."""

from __future__ import annotations

import copy
import dataclasses
import functools
import logging
from typing import Any

from torch._logging import trace_structured
from torch.utils._ordered_set import OrderedSet

from ..runtime import triton_heuristics as th
from . import adjust


log = logging.getLogger(__name__)

KINDS = {
    "pointwise": th.HeuristicType.POINTWISE,
    "reduction": th.HeuristicType.REDUCTION,
    "persistent_reduction": th.HeuristicType.PERSISTENT_REDUCTION,
}
CONFIG_ATTRS = ("num_warps", "num_stages")
# meta keys of a search or a pin that owns the config: no spill adjust
SEARCHED = ("frozen_config", "coordinate_descent_tuning", "deterministic")


def entry_of(config: Any) -> dict[str, Any]:
    """A launcher's config as a launch list entry."""
    attrs = {"num_warps": config.num_warps, "num_stages": config.num_stages}
    return {**config.kwargs, **attrs}


def reading(launcher: Any) -> tuple[int, int] | None:
    """A launcher's compiled (registers, spills), always read together; None
    when the backend reports neither."""
    if launcher.n_regs is None or launcher.n_spills is None:
        return None
    return launcher.n_regs, launcher.n_spills


def launch_origin(tuner: TreeAutotuner, declared: list[dict[str, Any]]) -> str:
    """How the config `tuner` launches relates to the declared list:
    "declared"; "rblock" (the runtime halved reduce blocks of a declared
    entry for occupancy); "stages" (a declared entry recompiled without
    pipelining after a resource failure); "adjust" (a cell the spill adjust
    compiled of a declared entry: in the tuner's rows, or read back from the
    autotune cache); a search the meta or the user's config turned on
    ("frozen", "coordesc", "lookup", "plugin"); "" when it is none of these."""
    meta = tuner.inductor_meta
    if meta.get("frozen_config"):
        return "frozen"
    config = tuner.launchers[0].config
    rows = tuner.adjust_rows or []
    if any(r["move"] != "entry" and r["config"] == entry_of(config) for r in rows):
        return "adjust"
    stage_keys = ("num_stages", "NUM_STAGES")
    launched = {**config.kwargs, "num_warps": config.num_warps}
    launched = {k: v for k, v in launched.items() if k not in stage_keys}
    halved = False
    for entry in declared:
        stages = entry.get("num_stages", config.num_stages)
        entry = {k: v for k, v in entry.items() if k not in stage_keys}
        if "XBLOCK" not in launched and entry.get("XBLOCK") == 1:
            entry.pop("XBLOCK")
        if entry == launched and config.num_stages in (stages, 1):
            return "declared" if config.num_stages == stages else "stages"
        differ = [k for k in entry if entry[k] != launched.get(k)]
        ratios = [entry[k] // max(launched.get(k, 0), 1) for k in differ]
        halved = halved or (
            OrderedSet(entry) == OrderedSet(launched)
            and all(k.startswith("R") and k.endswith("BLOCK") for k in differ)
            and all(r > 1 and r & (r - 1) == 0 for r in ratios)
        )
    if halved and tuner._could_rblock_scale:
        return "rblock"
    hit = (tuner.autotune_cache_info or {}).get("autotune_cache_state") == "hit"
    if hit and meta.get(adjust.META_KEY):
        # the survivor an earlier process cached: a move of a declared entry
        # (a half_r cell is also stock's halving, and reads "rblock" above)
        persistent = tuner.heuristic_type == th.HeuristicType.PERSISTENT_REDUCTION
        floors, kept = th._block_minimums(meta), (*config.kwargs, *CONFIG_ATTRS)
        for c in th._explicit_configs(declared):
            entry = {k: v for k, v in entry_of(c).items() if k in kept}
            if entry_of(config) in adjust.moves(persistent, entry, floors).values():
                return "adjust"
    if meta.get("coordinate_descent_tuning"):
        return "coordesc"
    if tuner.looked_up:
        return "lookup"
    if tuner._plugins:
        return "plugin"
    return ""


class TreeAutotuner(th.CachingAutotuner):
    """The autotuner of a tree kernel: the declared list, the origin of the
    config its first launch settles on, and the spill adjust's rows."""

    def __init__(self, *args: Any, declared: list[dict[str, Any]], **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.declared = declared
        # the lookup table's config for this kernel replaced the declared list
        self.looked_up = self.configs is not kwargs["configs"]
        self.origin: str | None = None  # launch_origin, once a launcher is chosen
        # one row per compiled cell of the spill adjust; None until it has run
        self.adjust_rows: list[dict[str, Any]] | None = None
        # stock keeps no autotune cache for a one-entry list its own scaling
        # does not reach; the adjust's survivor is kept there all the same
        meta, name = self.inductor_meta, self.filename
        owned = self.looked_up or any(meta.get(k) for k in SEARCHED)
        if meta.get(adjust.META_KEY) and not owned and not self.save_cache_hook:
            cached = th.check_autotune_cache(self.configs, name, meta, True)
            self.configs, cache, info = cached
            self.autotune_cache_info = info
            self.save_cache_hook = cache and cache.save

    def _dynamic_scale_rblock(self) -> None:
        """The runtime's post-compile step, under precompile's lock: stock's
        occupancy scaling of the reduce block, then the spill adjust."""
        super()._dynamic_scale_rblock()
        if self.adjust_rows is None and self._spill_adjustable():
            self.adjust_rows = self._spill_adjust()
            if self.adjust_rows:
                trace_structured(
                    "artifact",
                    metadata_fn=lambda: {"name": adjust.META_KEY, "encoding": "json"},
                    payload_fn=lambda: self.adjust_rows,
                    expect_trace_id=False,
                    compile_id=self.compile_id,
                )

    def _spill_adjustable(self) -> bool:
        meta, props = self.inductor_meta, self.device_props
        hit = (self.autotune_cache_info or {}).get("autotune_cache_state") == "hit"
        keyed = any(k in e for e in self.declared for k in adjust.TEXT_KEYS)
        return bool(
            meta.get(adjust.META_KEY)
            and (self.heuristic_type != th.HeuristicType.POINTWISE or keyed)
            and not (hit or self.looked_up or self._plugins or self.triton_interpret)
            and not any(meta.get(k) for k in SEARCHED)
            and "strict_reduction_rblock" not in meta
            and props.type == "cuda"
            and props.regs_per_multiprocessor
            and props.warp_size
            and all(reading(x) is not None for x in self.launchers)
        )

    def _spill_adjust(self) -> list[dict[str, Any]]:
        """adjust.next_move on the first launcher when no launcher is at or
        under the line: at most adjust.ATTEMPTS compiles, the survivor takes
        the first launcher's place, and a list the tuner would time none of
        keeps its fewest spills. Returns the record rows."""
        persistent = self.heuristic_type == th.HeuristicType.PERSISTENT_REDUCTION
        line, cell = adjust.line(persistent), self._cell
        if any(cell(x).spills <= line for x in self.launchers):
            return []
        listed = [x.config for x in self.launchers]
        tried, cells, note = [listed[0]], [cell(self.launchers[0])], ""
        floors = th._block_minimums(self.inductor_meta)
        while (move := adjust.next_move(persistent, cells, floors)) is not None:
            name, entry = move
            # a twin stock's scaling already compiled costs no compile
            twins = (x for x in self.launchers if entry_of(x.config) == entry)
            made = next(twins, None) or self._compile_entry(listed[0], entry)
            if made is None:
                note = "no launcher"
                break
            tried.append(made.config)
            cells.append(cell(made, name))
        keep = adjust.survivor(persistent, cells)
        if persistent and cells[keep].spills > line:
            note = "needs alternate text"
        # launchers are rebuilt by every compile: a config names its launcher
        by = {id(x.config): x for x in self.launchers}
        ids = [id(tried[keep] if c is listed[0] else c) for c in listed]
        out = list(OrderedSet(by[i] for i in ids if i in by))
        tuner_line = self.inductor_meta.get("spill_threshold", adjust.SPILL_LINE)
        if out and all(cell(x).spills > tuner_line for x in out):
            out = [min(out, key=lambda x: cell(x).spills)]
        if out and out != self.launchers:
            for x in self.launchers:
                if x not in out:
                    self._close_static_launcher(x)
            kept = [id(x.config) for x in out]
            self.launchers = out
            results = self.compile_results
            self.compile_results = [r for r in results if id(r.config) in kept]
        if len(self.launchers) == 1 and self.save_cache_hook:
            # no tuner run saves a lone launcher; cached, a later process
            # compiles it alone and the adjust does not run again
            only = self.launchers[0]
            self.save_cache_hook(only.config, 0, triton_cache_hash=only.cache_hash)
        head = {"text": self.kernel_hash, "name": self.fn.__name__}
        rows = [
            {**head, **dataclasses.asdict(c), "survivor": i == keep, "note": ""}
            for i, c in enumerate(cells)
        ]
        rows[0]["note"] = note
        for row in rows:
            row["policy"] = adjust.POLICY
        log.debug("tree spill adjust %s: %s", self.fn.__name__, rows)
        return rows

    def _cell(self, launcher: Any, move: str = "entry") -> adjust.Cell:
        got, props = reading(launcher), self.device_props
        per_sm, warp_size = props.regs_per_multiprocessor, props.warp_size
        if got is None or not per_sm or not warp_size:
            raise AssertionError(f"schedule_tree: no reading of {launcher.config}")
        top = adjust.ceiling(launcher.config.num_warps, per_sm, warp_size)
        return adjust.Cell(entry_of(launcher.config), *got, top, move, launcher.shared)

    def _compile_entry(self, base: Any, entry: dict[str, Any]) -> Any:
        """The launcher of `entry` compiled beside the listed ones; None when
        it does not compile or load."""
        cfg = copy.deepcopy(base)
        cfg.kwargs = {k: v for k, v in entry.items() if k not in CONFIG_ATTRS}
        cfg.num_warps, cfg.num_stages = entry["num_warps"], entry["num_stages"]
        self._ensure_kernel_loaded()
        try:
            result = self._precompile_config(cfg)
        except (th.OutOfResources, th.PTXASError):
            return None
        self.compile_results.append(result)
        self._make_launchers()
        made = next((x for x in self.launchers if x.config is result.config), None)
        if made is None:
            self.compile_results.remove(result)
        return made

    def run(self, *args: Any, stream: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        out = super().run(*args, stream=stream, **kwargs)
        if len(self.launchers) == 1 and not self.triton_interpret:
            self.origin = launch_origin(self, self.declared)
            log.debug("tree launch %s: %s", self.fn.__name__, self.origin)
            if not self.origin:
                raise AssertionError(
                    f"schedule_tree: {self.fn.__name__} launched "
                    f"{self.launchers[0].config}, not in its declared list {self.declared}"
                )
            # checked: later launches go straight to the autotuner's run
            self.run = super().run  # type: ignore[method-assign]
        return out


def kernel(
    kind: str,
    size_hints: dict[str, int],
    configs: list[dict[str, Any]],
    filename: str,
    triton_meta: dict[str, Any],
    inductor_meta: dict[str, Any],
    reduction_hint: Any = None,
) -> Any:
    """The decorator of an emitted tree kernel: `configs` to `cached_autotune`
    with no generator or filter of triton_heuristics' wrappers in between."""
    if kind != "pointwise":
        inductor_meta["reduction_hint"] = reduction_hint
    if inductor_meta.get("no_x_dim"):
        size_hints["x"] = 1
    return th.cached_autotune(
        size_hints,
        th._explicit_configs(configs),
        triton_meta=triton_meta,
        inductor_meta=inductor_meta,
        heuristic_type=KINDS[kind],
        filename=filename,
        caching_autotuner_cls=functools.partial(TreeAutotuner, declared=configs),  # type: ignore[arg-type]
    )


pointwise = functools.partial(kernel, "pointwise")
reduction = functools.partial(kernel, "reduction")
persistent_reduction = functools.partial(kernel, "persistent_reduction")
