"""The runtime side of a tree kernel's launch: the decorator the emitted
kernel names (triton_emit.Adapter.heuristics_decorator). The config list is
the planner's (triton_emit.launch_configs, the list the cost model priced);
no heuristic wrapper of Inductor's runtime runs on it. It goes to
`cached_autotune` as declared, and the first launch checks that the config
the autotuner settled on is one of the declared, or one a named tuning
operation made of a declared one (st-astra/INHERITED.md lists them); the
runtime's occupancy scaling of the reduce block is one of them only for a
re-emitted kernel (realization.InductorPlan.reemit). The
post-compile step runs the spill adjust (adjust.py) on a list whose compiled
readings all spill, unless config.triton.schedule_tree_spill_adjust is off
(the emitter then writes adjust.META_KEY False into the kernel's meta). With
config.triton.schedule_tree_inflight_read the first launch also records the
launched binary's in-flight read (inflight.py); nothing reads that row."""

from __future__ import annotations

import copy
import dataclasses
import functools
import logging
import os
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from typing import Any

import torch
from torch._logging import trace_structured
from torch.utils._ordered_set import OrderedSet

from .. import config as inductor_config
from ..runtime import triton_heuristics as th
from ..runtime.cache_dir_utils import triton_cache_dir
from . import adjust, inflight


log = logging.getLogger(__name__)

INFLIGHT_KEY = "schedule_tree_inflight_read"
# inductor_meta: the launch list compiles in stages (TreeAutotuner._compile_held)
STAGED_KEY = "schedule_tree_staged"
# inductor_meta: block name -> the largest block the kernel launches with
# (realization.block_bound): its text masks no lane past the extent
MAX_BLOCKS_KEY = "schedule_tree_max_blocks"
# inductor_meta: size or numel argument -> the most it may be, or the (least,
# most) it may be, on a call the kernel's text is right at (a tile over a
# dynamic extent, InductorPlan.tile_bounds; with a pair per symbolic size
# where its 32-bit index arithmetic rests on the test, Adapter.index_tested)
FITS_KEY = "schedule_tree_fits"

TESTED_REDUCES = "schedule_tree: a text under a fits test beside per-text reduces"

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


def over_bound(config: dict[str, Any], bounds: dict[str, int]) -> dict[str, int]:
    """The blocks of `config` with a tile past the extent the kernel's `bounds`
    name: a block that does not divide its bound (one over it never does)."""
    return {k: config[k] for k, b in bounds.items() if b % config.get(k, 1)}


def staged(src: str) -> str:
    """The kernel text with STAGED_KEY set in its inductor_meta."""
    marker = "inductor_meta={"
    if marker not in src:
        raise ValueError("no inductor_meta in the kernel text")
    return src.replace(marker, f"inductor_meta={{{STAGED_KEY!r}: True, ", 1)


def _warps_above(config: Any, listed: Sequence[Any]) -> list[Any]:
    """The entries of `listed` at `config`'s blocks and more warps."""
    same = (c for c in listed if c.kwargs == config.kwargs)
    return [c for c in same if c.num_warps > config.num_warps]


def launched_binary(tuner: TreeAutotuner) -> bytes | None:
    """The binary of the launcher `tuner` settled on: the file Triton's cache
    keeps under the launcher's hash, which is the one that was loaded (never a
    recompile), in the cache directory of the kernel's compile or the current
    one; None when it is not on hand or the device is not CUDA."""
    meta = tuner.triton_meta
    if meta.get("device_type", "cuda") != "cuda":
        return None
    device = th._resolve_load_device(meta.get("device"), "cuda")
    key, name = tuner.launchers[0].cache_hash, f"{tuner.fn.__name__}.cubin"
    for root in (tuner.compiled_in, triton_cache_dir(device)):
        try:
            with open(os.path.join(root, key, name), "rb") as f:
                return f.read()
        except OSError:
            continue
    return None


def launch_origin(tuner: TreeAutotuner, declared: list[dict[str, Any]]) -> str:
    """How the config `tuner` launches relates to the declared list:
    "declared"; "rblock" (a re-emitted kernel only: the runtime halved
    reduce blocks of a declared entry for occupancy); "stages" (a declared
    entry recompiled without pipelining after a resource failure); "adjust"
    (a cell the spill adjust compiled of
    a declared entry: in the tuner's rows, or read back from the autotune
    cache); a search the meta or the user's config turned on ("frozen",
    "coordesc", "lookup", "plugin"); "" when it is none of these."""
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
    if halved and tuner.reemit and tuner._could_rblock_scale:
        return "rblock"
    hit = (tuner.autotune_cache_info or {}).get("autotune_cache_state") == "hit"
    if hit and meta.get(adjust.META_KEY, True):
        # the survivor an earlier process cached: a move of a declared entry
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

    def __init__(
        self,
        *args: Any,
        declared: list[dict[str, Any]],
        reemit: bool = False,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self.declared = declared
        # Inductor's kernel in Inductor's shape (InductorPlan.reemit): what
        # it compiles and times is never less than what stock does
        self.reemit = reemit
        # the lookup table's config for this kernel replaced the declared list
        self.looked_up = self.configs is not kwargs["configs"]
        self.origin: str | None = None  # launch_origin, once a launcher is chosen
        # one row per compiled cell of the spill adjust; None until it has run
        self.adjust_rows: list[dict[str, Any]] | None = None
        # the first launch's row under schedule_tree_inflight_read
        self.inflight_row: dict[str, Any] | None = None
        # Triton's cache directory at the kernel's compile: with caches off a
        # temporary one, no longer the current one at the first launch
        self.compiled_in = triton_cache_dir(self.triton_meta.get("device", 0))
        meta, name = self.inductor_meta, self.filename
        # FITS_KEY by position among a launch's arguments (the signature less
        # the config's constants): `check_fits` refuses a call past one
        passed = [n for n in self.fn.arg_names if n not in self.configs[0].kwargs]
        fits = meta.get(FITS_KEY) or {}
        ends = {n: b if isinstance(b, tuple) else (0, b) for n, b in fits.items()}
        self.fits = tuple((passed.index(n), lo, hi) for n, (lo, hi) in ends.items())
        # the cells a cost guard refuses: the tail of the list as declared
        listed, tail = kwargs["configs"], meta.get(adjust.REFUSED_KEY, 0)
        self.refused: list[Any] = listed[len(listed) - tail :]
        # stock keeps no autotune cache for a one-entry list its own scaling
        # does not reach; the adjust's survivor is kept there all the same
        owned = self.looked_up or any(meta.get(k) for k in SEARCHED)
        if meta.get(adjust.META_KEY, True) and not owned and not self.save_cache_hook:
            cached = th.check_autotune_cache(self.configs, name, meta, True)
            self.configs, cache, info = cached
            self.autotune_cache_info = info
            self.save_cache_hook = cache and cache.save
        # a staged list: the entries under an earlier entry of their blocks at
        # more warps are held back from the first compile (_compile_held)
        self.order: list[Any] = list(self.configs)
        self.held: list[Any] = []
        self.unbuilt: list[dict[str, Any]] = []  # held entries never compiled
        if meta.get(STAGED_KEY) and not reemit:
            order = self.order
            held = [i for i, c in enumerate(order) if _warps_above(c, order[:i])]
            self.held = [order[i] for i in held]
            self.configs = [c for i, c in enumerate(order) if i not in held]

    def _precompile_config(self, cfg: Any, **kwargs: Any) -> Any:
        """Refuses a config whose block does not divide the kernel's bound,
        whatever named it (the declared list holds none; a lookup table's or
        a frozen config is run as written): the text has no mask for the
        lanes past the extent."""
        bounds = self.inductor_meta.get(MAX_BLOCKS_KEY) or {}
        if over := over_bound(cfg.kwargs, bounds):
            raise AssertionError(
                f"schedule_tree: {self.fn.__name__} has no tail mask, its "
                f"blocks divide {bounds}: refused {over}"
            )
        return super()._precompile_config(cfg, **kwargs)

    def _dynamic_scale_rblock(self) -> None:
        """The runtime's post-compile step, under precompile's lock: the spill
        adjust. Stock's step here (halved reduce blocks compiled beside the
        list when the compiled registers cap the occupancy) runs first for a
        re-emitted kernel, so its compiled set holds stock's; for a kernel the
        planner formed the tuner times the declared list."""
        if self.reemit:
            super()._dynamic_scale_rblock()
        if self.held:
            self._compile_held()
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
            meta.get(adjust.META_KEY, True)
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
        under the line: at most adjust.ATTEMPTS compiles, listed after the
        first launcher and timed with it (adjust.listed: a cell leaves on its
        own compiled spills, and a list the tuner would time none of keeps its
        fewest). A guard's refusal is an estimate: a clean cell of the refused
        tail stays listed and does not hold the adjust off. Returns the record
        rows."""
        persistent = self.heuristic_type == th.HeuristicType.PERSISTENT_REDUCTION
        line, cell = adjust.line(persistent), self._cell
        tail = [id(c) for c in self.refused]
        passed = [x for x in self.launchers if id(x.config) not in tail]
        if any(cell(x).spills <= line for x in passed or self.launchers):
            return []
        listed = [x.config for x in self.launchers]
        tried, cells, note = [listed[0]], [cell(self.launchers[0])], ""
        floors = th._block_minimums(self.inductor_meta)
        while (move := adjust.next_move(persistent, cells, floors)) is not None:
            name, entry = move
            # a move that is itself a listed entry, or a twin stock's
            # scaling compiled of a re-emitted kernel, costs no compile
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
        ids = [id(c) for c in (*tried, *listed[1:])]
        out = list(OrderedSet(by[i] for i in ids if i in by))
        tuner_line = self.inductor_meta.get("spill_threshold", adjust.SPILL_LINE)
        out = [out[i] for i in adjust.listed([cell(x) for x in out], tuner_line)]
        kept = [id(x.config) for x in out]
        if out and out != self.launchers:
            for x in self.launchers:
                if x not in out:
                    self._close_static_launcher(x)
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
        for row, config in zip(rows, tried):
            row.update(listed=id(config) in kept, policy=adjust.POLICY)
        log.debug("tree spill adjust %s: %s", self.fn.__name__, rows)
        return rows

    def _compile_held(self) -> None:
        """The held entries of a staged list, in list order. Fewer warps hold
        more of the same blocks in each thread, so the compiled registers and
        spills do not fall down a column of warps: an entry compiles only
        when the entry over it (its blocks at the next more warps) compiled
        at or under the tuner's spill line with registers under adjust.FAR
        of the entry's own ceiling. Past either it would compile over the
        line, where the tuner times nothing; it and the entries under it are
        not compiled (`unbuilt`). An entry over one without a reading
        compiles, as it does unstaged."""
        held, self.held = self.held, []
        props, meta = self.device_props, self.inductor_meta
        line = meta.get("spill_threshold", adjust.SPILL_LINE)
        sm, warp = props.regs_per_multiprocessor or 65536, props.warp_size or 32
        at = {id(c): i for i, c in enumerate(self.order)}
        for cfg in held:
            above = _warps_above(cfg, self.order[: at[id(cfg)]])
            over = min(above, key=lambda c: c.num_warps)
            made = next((x for x in self.launchers if x.config is over), None)
            got = made and reading(made)
            room = adjust.FAR * adjust.ceiling(cfg.num_warps, sm, warp)
            if made is None or (got and (got[1] > line or got[0] >= room)):
                self.unbuilt.append(entry_of(cfg))
            else:
                self._compile_config(cfg)
        last = len(self.order)
        self.launchers.sort(key=lambda x: at.get(id(x.config), last))
        self.compile_results.sort(key=lambda r: at.get(id(r.config), last))
        log.debug(
            "tree staged list %s: not compiled %s", self.fn.__name__, self.unbuilt
        )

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
        return self._compile_config(cfg)

    def _compile_config(self, cfg: Any) -> Any:
        """The launcher of `cfg` compiled beside the listed ones; None when
        it does not compile or load."""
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

    def _inflight_read(self) -> dict[str, Any]:
        """The launch row with the launched binary's in-flight read; record
        only ("inflight" is None when no binary is on hand or nothing loads)."""
        cubin = launched_binary(self)
        read = inflight.read_cubin(cubin) if cubin else None
        row = {
            "kernel": self.fn.__name__,
            "origin": self.origin,
            "config": entry_of(self.launchers[0].config),
            "inflight": dataclasses.asdict(read) if read else None,
        }
        trace_structured(
            "artifact",
            metadata_fn=lambda: {"name": INFLIGHT_KEY, "encoding": "json"},
            payload_fn=lambda: row,
            expect_trace_id=False,
            compile_id=self.compile_id,
        )
        return row

    def check_fits(self, args: Sequence[Any]) -> None:
        """Raises where a call's integers are past what the text's body fixed
        (`fits`). Every launch of this tuner asks first: `run`, `bench` (the
        autotuner's tuning launches through it) and TextChoice._check."""
        for at, least, most in self.fits:
            if not least <= args[at] <= most:
                raise AssertionError(
                    f"schedule_tree: {self.fn.__name__} launched past its tile: "
                    f"argument {at} is {args[at]}, not in {least}..{most}"
                )

    def bench(self, launcher: Any, *args: Any, **kwargs: Any) -> float:
        self.check_fits(args)
        return super().bench(launcher, *args, **kwargs)

    def run(self, *args: Any, stream: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        self.check_fits(args)
        out = super().run(*args, stream=stream, **kwargs)
        if len(self.launchers) == 1 and not self.triton_interpret:
            self.origin = launch_origin(self, self.declared)
            log.debug("tree launch %s: %s", self.fn.__name__, self.origin)
            if not self.origin:
                raise AssertionError(
                    f"schedule_tree: {self.fn.__name__} launched "
                    f"{self.launchers[0].config}, not in its declared list {self.declared}"
                )
            if inductor_config.triton.schedule_tree_inflight_read:
                self.inflight_row = self._inflight_read()
            if not self.fits:
                # checked: later launches go straight to the autotuner's run
                self.run = super().run  # type: ignore[method-assign]
        return out


class TreeDebugAutotuner(TreeAutotuner, th.DebugAutotuner):
    """A tree kernel's tuner under config.profile_bandwidth. The profiling
    run launches through `bench`, so it asks the fits test as `run` does."""


def kernel(
    kind: str,
    size_hints: dict[str, int],
    configs: list[dict[str, Any]],
    filename: str,
    triton_meta: dict[str, Any],
    inductor_meta: dict[str, Any],
    reduction_hint: Any = None,
    reemit: bool = False,
) -> Any:
    """The decorator of an emitted tree kernel: `configs` to `cached_autotune`
    with no generator or filter of triton_heuristics' wrappers in between."""
    if kind != "pointwise":
        inductor_meta["reduction_hint"] = reduction_hint
    if inductor_meta.get("no_x_dim"):
        size_hints["x"] = 1
    made = {"declared": configs, "reemit": reemit}
    return th.cached_autotune(
        size_hints,
        th._explicit_configs(configs),
        triton_meta=triton_meta,
        inductor_meta=inductor_meta,
        heuristic_type=KINDS[kind],
        filename=filename,
        caching_autotuner_cls=functools.partial(TreeAutotuner, **made),  # type: ignore[arg-type]
        debug_autotuner_cls=functools.partial(TreeDebugAutotuner, **made),  # type: ignore[arg-type]
    )


# What the tuner's bench reads apart on one kernel at one config, twice in one
# process (st-astra/TIMING_BASIS.md, same-process band: p95 on a B200 under
# 200 us, p99 on an H100): a fraction of the timing and a floor in ms.
SAME_PROCESS_BAND = (0.03, 1.0e-3)


class TextChoice:
    """More than one text of one computation (st-astra/DESIGN_multi_text.md),
    launched under one name. `texts` are the kernels of the node's texts, the
    first the plan's priced pick (thunks: the wrapper module's globals are
    compile futures until async_compile.wait has run). The first call tunes
    each text on its own declared list as it is tuned alone (coordinate
    descent included where it is on), then times the
    texts' configs against each other with the tuner's own bench, first /
    other / other / first: another text replaces the first only when each of
    its timings beats each of the first's by more than SAME_PROCESS_BAND, so
    an unresolved pair launches what one text would, in every process. A
    text other than the first that does not build or tune is dropped by
    name. `takes`: how a text after the first makes its
    arguments from the call's (the first text's): its buffers, each an index
    into the call's or an allocation of a buffer only it stores (one the
    first keeps in registers and no other kernel reads), then its numels;
    None where it takes the call's as they are. Everything is decided on the
    first call, in every process (no choice is stored: a warm autotune cache
    skips each text's tuning, not the comparison), so no later call compiles
    or tunes.
    A text after the first may be right only where the call's sizes are
    within what its body fixed (TreeAutotuner.fits, from its own metadata);
    the first is right at every call. Each call tests its own integers,
    whatever was chosen or forced: the choice is made on the first call every
    text is right at, outside a CUDA graph capture, and a call the chosen text
    is not right at launches the first, so one size always computes the same
    way once the choice is made. Such a text has no reduces of its own
    (`finalizes`): `finalize` could not follow the launched text per call.
    `finalizes`: where the texts reduce their partials by different
    expressions, per text one callable per finalized buffer, the call's
    workspaces to the buffer's value. A text is then timed as its launch and
    its own reduces, and the wrapper's finalize lines ask `finalize`, which
    reduces as the launched text does: the launch that follows the choice is
    the last store to the workspaces.
    `check`: the first call also launches every text on clones of what it
    writes and raises where they differ."""

    # `check`'s tolerance, the fusion suite's default; _check widens rtol to
    # two steps of a narrower output dtype
    TOL = {"rtol": 1e-3, "atol": 1e-2}

    def __init__(
        self,
        *texts: Callable[[], TreeAutotuner],
        takes: Sequence[Takes | None] = (),
        check: bool = False,
        finalizes: Sequence[Sequence[Callable[..., Any]]] = (),
    ):
        self.thunks = texts
        self.takes = [None, *takes, *[None] * (len(texts) - 1 - len(takes))]
        self.check = check
        self.finalizes = finalizes
        # the launched text's reduces
        self.reduces: Sequence[Callable[..., Any]] = ()
        self.lock = threading.Lock()
        self.chosen: TreeAutotuner | None = None
        self.take: Takes | None = None
        # the texts' hashes (CachingAutotuner.kernel_hash) in order: with
        # `choice`, the chosen text's hash, what a stored choice is keyed by
        self.texts: tuple[str, ...] = ()
        self.choice: str | None = None
        # "tuner": the texts were timed against each other; "alt_failed": no
        # other text built and tuned; "first": the first text's own launch
        # (the interpreter, a launch plugin) was not to be timed; "forced":
        # `force` named the text
        self.origin: str | None = None
        # text hash -> its kernel's name and its tuned config (block kwargs,
        # warps, stages), registers, spills and timings (ms), or why it was
        # dropped; `cells`: the registers and spills of every config tuned
        self.record: dict[str, dict[str, Any]] = {}

    def run(self, *args: Any, stream: Any, **kwargs: Any) -> Any:
        if self.chosen is None:
            first = self.thunks[0]()
            others = [(t(), take) for t, take in zip(self.thunks[1:], self.takes[1:])]
            tested = any(t.fits for t, _ in others)
            if tested and self.finalizes:
                raise AssertionError(TESTED_REDUCES)
            # with a text not right at every call, the choice is owed until a
            # call every text is right at, outside a CUDA graph capture
            # (nothing is timed into a recording): the first text until then
            fit = all(_fits(t, take, args) for t, take in others)
            if tested and (not fit or torch.cuda.is_current_stream_capturing()):
                return first.run(*args, stream=stream, **kwargs)
            with self.lock:
                if self.chosen is None:
                    i = self._choose(args, kwargs)
                    if self.finalizes:
                        self.reduces = self.finalizes[i]
                    self.take, self.chosen = self.takes[i], self.thunks[i]()
        if not _fits(self.chosen, self.take, args):
            return self.thunks[0]().run(*args, stream=stream, **kwargs)
        if self.take is not None:
            args = _taken(self.take, args)
        return self.chosen.run(*args, stream=stream, **kwargs)

    def force(self, i: int) -> TreeAutotuner:
        """Every later call launches the `i`-th text, whatever the first call
        chose or would choose, and nothing is timed: how a harness runs each
        text, and on the tuner returned each entry of its list, inside the
        compiled graph. Raises the text's error where it did not build."""
        text = self.thunks[i]()
        if isinstance(text, NotBuilt):
            raise text.error
        if text.fits and self.finalizes:
            raise AssertionError(TESTED_REDUCES)
        with self.lock:
            if self.finalizes:
                self.reduces = self.finalizes[i]
            self.take, self.chosen = self.takes[i], text
            self.choice, self.origin = text.kernel_hash, "forced"
        return text

    def finalize(self, at: int, *workspaces: Any) -> Any:
        """The node's `at`-th finalized buffer, reduced from the call's
        workspaces as the launched text reduces its partials."""
        return self.reduces[at](*workspaces)

    def _choose(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> int:
        """The index of the text to launch."""
        texts = [text() for text in self.thunks]
        first = texts[0]
        if isinstance(first, NotBuilt):
            raise first.error
        self.texts = tuple(t.kernel_hash for t in texts if not isinstance(t, NotBuilt))
        self.choice, self.origin = first.kernel_hash, "first"
        if first.triton_interpret or first._plugins:
            return 0
        tuned, own = [], {}
        reduces = dict(zip(map(id, texts), self.finalizes or [()] * len(texts)))
        for i, (text, take) in enumerate(zip(texts, self.takes)):
            if isinstance(text, NotBuilt):
                self.record[f"text {i}, not built"] = {"dropped": text.why}
                continue
            rec = self.record[text.kernel_hash] = {"kernel": text.fn.__name__}
            try:
                own[id(text)] = args if take is None else _taken(take, args)
                if len(text.launchers) == 0:
                    text.precompile()
                rec["cells"] = [
                    {
                        **_config_dict(x.config),
                        "n_regs": x.n_regs,
                        "n_spills": x.n_spills,
                    }
                    for x in text.launchers
                ]
                if len(text.launchers) > 1:
                    text.autotune_to_one_config(*own[id(text)], **kwargs)
                (launcher,) = text.launchers
                # as CachingAutotuner.run descends: the texts are compared at
                # the configs they would launch
                if text.inductor_meta.get("coordinate_descent_tuning") and not getattr(
                    launcher.config, "found_by_coordesc", False
                ):
                    text.launchers = [
                        text.coordinate_descent_tuning(
                            launcher, *own[id(text)], **kwargs
                        )
                    ]
            except Exception as e:
                if text is first:
                    raise
                self._drop(text, e)
                continue
            (launcher,) = text.launchers
            rec.update(
                config=_config_dict(launcher.config),
                n_regs=launcher.n_regs,
                n_spills=launcher.n_spills,
                ms=[],
            )
            tuned.append(text)
        if self.check and len(tuned) > 1:
            takes = dict(zip(map(id, texts), self.takes))
            tuned = self._check(tuned, takes, reduces, args)
        for text in tuned + tuned[::-1] if len(tuned) > 1 else []:
            rec = self.record[text.kernel_hash]
            if "dropped" in rec:
                continue
            try:
                ms = text.bench(text.launchers[0], *own[id(text)], **kwargs)
                if fs := reduces[id(text)]:
                    reduce_ms = self._bench_reduces(text, fs, own[id(text)])
                    rec.setdefault("reduce_ms", []).append(reduce_ms)
                    ms += reduce_ms
            except Exception as e:
                if text is first:
                    raise
                self._drop(text, e)
                continue
            rec["ms"].append(ms)
        tuned = [t for t in tuned if "dropped" not in self.record[t.kernel_hash]]
        if len(tuned) == 1:
            self.origin = "alt_failed"
            return 0
        worst = {id(t): max(self.record[t.kernel_hash]["ms"]) for t in tuned}
        bar = min(self.record[first.kernel_hash]["ms"])
        bar -= max(SAME_PROCESS_BAND[0] * bar, SAME_PROCESS_BAND[1])
        faster = [t for t in tuned[1:] if worst[id(t)] < bar]
        chosen = min(faster, key=lambda t: worst[id(t)], default=first)
        self.choice, self.origin = chosen.kernel_hash, "tuner"
        log.debug("tree launch %s of %s: %s", self.choice, self.texts, self.record)
        return texts.index(chosen)

    def _bench_reduces(
        self, text: TreeAutotuner, fs: Sequence[Callable[..., Any]], args: Sequence[Any]
    ) -> float:
        """ms of a text's reduces of the partials its launch on `args` left,
        timed as CachingAutotuner.bench times the launch."""
        workspaces, device = _workspaces(text, args), text.device_props.type
        how = {} if device == "cpu" else {"rep": 40, "is_vetted_benchmarking": True}

        def reduce() -> None:
            for f in fs:
                f(*workspaces)

        return th.benchmarker.benchmark(fn=reduce, device=device, **how)

    def _drop(self, text: TreeAutotuner, e: Exception) -> None:
        rec = self.record[text.kernel_hash]
        log.warning("tree launch: text %s dropped", rec["kernel"], exc_info=e)
        rec["dropped"] = f"{type(e).__name__}: {e}"[:300]

    def _check(
        self,
        tuned: list[TreeAutotuner],
        takes: dict[int, Takes | None],
        reduces: dict[int, Sequence[Callable[..., Any]]],
        args: tuple[Any, ...],
    ) -> list[TreeAutotuner]:
        """Every text's tuned config on clones of the call's buffers the
        first text writes (its outputs and workspaces, by argument name),
        each compared with the first text's where the text stores it too;
        where the texts reduce their partials differently (`reduces`), a
        workspace is compared as each text reduces its clone. Returns `tuned`
        less the texts, other than the first, that did not launch (dropped)."""
        from ..compile_fx import clone_preserve_strides

        first = tuned[0]
        device = first.get_device_interface()
        stream = device.get_raw_stream(device.current_device())
        names = first.fn.arg_names[: len(args)]
        stores = ("out_ptr", "in_out_ptr", "ws_ptr")
        written = [n.startswith(stores) for n in names]
        # a workspace the texts reduce differently is compared as reduced
        raw = [n.startswith(stores[: 2 if self.finalizes else 3]) for n in names]
        outs: list[list[Any]] = []
        for text in tuned:
            take = takes[id(text)]
            clones = [
                clone_preserve_strides(a) if w else a for a, w in zip(args, written)
            ]
            reduced = [None] * len(reduces[id(text)])
            try:
                own = clones if take is None else _taken(take, clones)
                text.check_fits(own)
                text.reset_to_zero_args(*own)
                text.launchers[0](*own, stream=stream)
                reduced = [f(*_workspaces(text, own)) for f in reduces[id(text)]]
            except Exception as e:
                if text is first:
                    raise
                self._drop(text, e)
                clones = [None] * len(args)
            kept = range(len(args)) if take is None else take[0]
            stored = [c if raw[i] and i in kept else None for i, c in enumerate(clones)]
            outs.append(stored + reduced)
        for text, out in zip(tuned[1:], outs[1:]):
            pairs = [(o, f) for o, f in zip(out, outs[0]) if o is not None]
            try:
                for o, f in pairs:
                    tol = dict(self.TOL)
                    if o.dtype.itemsize == 1:
                        # assert_close compares one-byte floats (fp8) bitwise only
                        tol = {"rtol": 0.0, "atol": 0.0}
                    elif o.is_floating_point():
                        # the texts sum in different orders, so a stored value
                        # may round to its neighbour: two steps of the dtype
                        tol["rtol"] = max(tol["rtol"], 2 * torch.finfo(o.dtype).eps)
                    torch.testing.assert_close(o, f, equal_nan=True, **tol)
            except AssertionError as e:
                raise AssertionError(
                    f"schedule_tree: text {text.fn.__name__} ({text.kernel_hash}) differs "
                    f"from {first.fn.__name__} ({first.kernel_hash}): {e}"
                ) from e
        return [t for t in tuned if "dropped" not in self.record[t.kernel_hash]]


class NotBuilt:
    """Stands in the wrapper module for a text other than a node's first
    whose kernel did not compile (alternate)."""

    fits: tuple[tuple[int, int, int], ...] = ()

    def __init__(self, error: Exception):
        self.error = error
        self.why = f"{type(error).__name__}: {error}"[:300]
        log.warning(
            "tree launch: a text other than the first did not build: %s", self.why
        )

    def run(self, *args: Any, **kwargs: Any) -> Any:
        raise self.error


class _AlternateFuture(Future):
    def __init__(self, future: Any):
        super().__init__()
        self.future = future

    def result(self, timeout: float | None = None) -> Any:
        try:
            return self.future.result(timeout=timeout)
        except Exception as e:
            return NotBuilt(e)


def alternate(define: Callable[[], Any]) -> Any:
    """What the wrapper module binds a text only a TextChoice names to:
    `define`'s kernel (async_compile.triton's: the kernel, or its future
    while compile workers run), or a NotBuilt where the compile fails, here
    or in async_compile.wait, so the node's first text still launches."""
    try:
        text = define()
    except Exception as e:
        return NotBuilt(e)
    return text if isinstance(text, th.CachingAutotuner) else _AlternateFuture(text)


# TextChoice.takes: (buffers: an index into the call's arguments or an
# allocation, numels: a constant or, in a tuple, the index of the call's)
Takes = tuple[Sequence[int | Callable[[], Any]], Sequence[int | tuple[int]]]


def _workspaces(text: TreeAutotuner, args: Sequence[Any]) -> list[Any]:
    """A text's workspaces among its arguments, in its signature's order."""
    return [a for n, a in zip(text.fn.arg_names, args) if n.startswith("ws_ptr")]


def _taken(take: Takes, args: Sequence[Any]) -> tuple[Any, ...]:
    buffers, numels = take
    sized = (args[n[0]] if isinstance(n, tuple) else n for n in numels)
    return (*(args[b] if isinstance(b, int) else b() for b in buffers), *sized)


def _fits(text: Any, take: Takes | None, args: Sequence[Any]) -> bool:
    """Whether the call's sizes are within what `text`'s body fixed
    (TreeAutotuner.fits): tested on every call, before `take` allocates."""
    fits = text.fits
    if fits and take is not None:
        sized = (args[n[0]] if isinstance(n, tuple) else n for n in take[1])
        # a size among the buffers is the first's by position; none is allocated
        args = (*(args[b] if isinstance(b, int) else b for b in take[0]), *sized)
    return all(least <= args[at] <= most for at, least, most in fits)


def _config_dict(config: Any) -> dict[str, int]:
    kwargs = {k: int(v) for k, v in config.kwargs.items()}
    return {**kwargs, "num_warps": config.num_warps, "num_stages": config.num_stages}


pointwise = functools.partial(kernel, "pointwise")
reduction = functools.partial(kernel, "reduction")
persistent_reduction = functools.partial(kernel, "persistent_reduction")
