"""The runtime side of a tree kernel's launch: the decorator the emitted
kernel names (triton_emit.Adapter.heuristics_decorator). The config list is
the planner's (triton_emit.launch_configs, the list the cost model priced);
no heuristic wrapper of Inductor's runtime runs on it. It goes to
`cached_autotune` as declared, and the first launch checks that the config
the autotuner settled on is one of the declared, or one a named tuning
operation made of a declared one (st-astra/INHERITED.md lists them)."""

from __future__ import annotations

import functools
import logging
from typing import Any

from torch.utils._ordered_set import OrderedSet

from ..runtime import triton_heuristics as th


log = logging.getLogger(__name__)

KINDS = {
    "pointwise": th.HeuristicType.POINTWISE,
    "reduction": th.HeuristicType.REDUCTION,
    "persistent_reduction": th.HeuristicType.PERSISTENT_REDUCTION,
}


def launch_origin(tuner: TreeAutotuner, declared: list[dict[str, Any]]) -> str:
    """How the config `tuner` launches relates to the declared list:
    "declared"; "rblock" (the runtime halved reduce blocks of a declared
    entry for occupancy); "stages" (a declared entry recompiled without
    pipelining after a resource failure); a search the meta or the user's
    config turned on ("frozen", "coordesc", "lookup", "plugin"); "" when it
    is none of these."""
    meta = tuner.inductor_meta
    if meta.get("frozen_config"):
        return "frozen"
    config = tuner.launchers[0].config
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
    if meta.get("coordinate_descent_tuning"):
        return "coordesc"
    if tuner.looked_up:
        return "lookup"
    if tuner._plugins:
        return "plugin"
    return ""


class TreeAutotuner(th.CachingAutotuner):
    def __init__(self, *args: Any, declared: list[dict[str, Any]], **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.declared = declared
        # the lookup table's config for this kernel replaced the declared list
        self.looked_up = self.configs is not kwargs["configs"]
        self.origin: str | None = None  # launch_origin, once a launcher is chosen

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
