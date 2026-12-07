"""The unsplit view of lowering's reduction splits.

Lowering decides a reduction's split before fusion and before any price
(ir.Reduction.num_splits). The view reads lowering's own record of each split
(GraphLowering.split_events) and presents a split pair as the one reduction
lowering started from, before the scheduler builds its nodes: the dependencies,
Inductor's fusion and the tree's planner all see an ordinary reduction, and
the partial, left without a reader, is dropped by dead node elimination.

Today the view is built only under ST_FORCE_UNSPLIT=1 (a forced arm for
timing split against unsplit); every event's fate is recorded either way."""

from __future__ import annotations

import dataclasses
import logging
import os

from .. import config, ir
from ..virtualized import V


log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class ViewRecord:
    """One SplitEvent's fate. `skip` is why the view does not cover it ("" when
    it does); `built` is whether the final buffer was rewritten."""

    kind: str
    parts: str
    partial: str
    final: str
    skip: str
    built: bool


# filled under config.triton.schedule_tree_shadow_log, as fusion.shadow_log is
view_log: list[ViewRecord] = []


def _forced() -> bool:
    return os.environ.get("ST_FORCE_UNSPLIT") == "1"


def _skip(
    event: ir.SplitEvent,
    fbuf: ir.ComputedBuffer,
    readers: dict[str, list[ir.Operation]],
) -> str:
    """Why the block split `event` (its final realized as `fbuf`) has no view."""
    (pbuf,), (final,) = event.partials, event.finals
    if not isinstance(pbuf, ir.ComputedBuffer):
        return f"partial is a {type(pbuf).__name__}"
    if not isinstance(final, ir.Reduction) or final.strict_reduction_rblock is not None:
        return "strict reduction"
    users = readers.get(pbuf.get_name(), [])
    if len(users) != 1 or users[0] is not fbuf:
        names = ", ".join(sorted(u.get_name() for u in users))
        return f"partial {pbuf.get_name()} is read by {names}"
    if pbuf.get_name() in V.graph.get_output_names():
        return f"partial {pbuf.get_name()} is a graph output"
    return ""


def unsplit_view(operations: list[ir.Operation]) -> None:
    events = V.graph.split_events
    forced = _forced()
    if not events or not (forced or config.triton.schedule_tree_shadow_log):
        return
    readers: dict[str, list[ir.Operation]] = {}
    for op in operations:
        for name in op.get_read_names():
            readers.setdefault(name, []).append(op)
    final_of = {
        id(op.data): op for op in operations if isinstance(op, ir.ComputedBuffer)
    }
    under: dict[int, str] = {}  # id(event) -> the built view it sits under
    # an event's children sit before it: the outermost split is unsplit first
    for event in reversed(events):
        stage = event.stage
        partial = ", ".join(
            p.get_name() for p in event.partials if isinstance(p, ir.Buffer)
        )
        fbuf = final_of.get(id(event.finals[0])) if len(event.finals) == 1 else None
        name = "" if fbuf is None else fbuf.get_name()
        if id(event) in under:
            skip = f"inside the view of {under[id(event)]}"
        elif event.kind != "block" or stage is None:
            skip = f"kind {event.kind}"
        elif fbuf is None:
            if not readers.get(partial):
                # unsplit by an earlier scheduler build of this graph
                continue
            skip = "the final is not a buffer's reduction"
        else:
            skip = _skip(event, fbuf, readers)
        final = event.finals[0]
        built = forced and not skip
        if built and fbuf and stage and isinstance(final, ir.Reduction):
            fbuf.data = ir.Reduction(
                device=stage.device,
                dtype=stage.dst_dtype,
                inner_fn=stage.inner_fn,
                ranges=list(stage.ranges),
                reduction_ranges=list(stage.reduction_ranges),
                reduction_type=final.reduction_type,
                src_dtype=stage.src_dtype,
                reduction_hint=stage.hint,
            )
            fbuf.get_default_sizes_body.clear_cache(fbuf)
            fbuf.get_free_symbol_uses.clear_cache(fbuf)
            stack = list(event.children)
            while stack:
                child = stack.pop()
                under[id(child)] = name
                stack.extend(child.children)
        parts = "" if stage is None else str(stage.parts)
        log.debug(
            "schedule_tree: split %s (%s parts, partial %s, final %s): %s",
            event.kind,
            parts,
            partial,
            name,
            "unsplit" if built else skip or "view not forced",
        )
        if config.triton.schedule_tree_shadow_log:
            view_log.append(ViewRecord(event.kind, parts, partial, name, skip, built))
