"""The mix-order pairs under the schedule-tree flag (MIX_ORDER_STAGE2.md,
section 9). The regular fuser decides the pairs as it always has
(`MixOrderReduction.can_fuse`, `FusedMixOrderReductions` and its join rules,
in its rounds) and the schedule keeps its node through every post-fusion
pass; at codegen the tree emits the pair with the chunked-rows plan
(CHUNKED_ROWS.md): node1's members with node2's reductions, node2's
lowering-split partials cancelled back to the unsplit reductions (their
finalizes absorbed and skipped as `removed_ops`), then node2's pointwise
epilogue through the planner's own `_codegen_nodes`. A pair the tree cannot
plan is emitted by the planner under a named record; under device TMA every
pair is (the Emitter has no descriptor spelling). The split size is the
planner's rule, its autotune runs here (`_tune_chunk`). The planner's
codegen (`_codegen_mix_order_reduction`) is never entered under the flag and
is the flip's deletion; the decision classes are not."""

from __future__ import annotations

import logging
from typing import Any, TYPE_CHECKING

from torch.utils._ordered_set import OrderedSet

from .. import config, metrics
from ..virtualized import V
from .fusion import (
    _cancel_split,
    _emit,
    _ineligible,
    _tune_chunk,
    Decline,
    plan_or_decline,
    record_shadow,
    reemits,
    ShadowRecord,
    split_finalize,
)
from .realization import split_chunk
from .structure import Member


if TYPE_CHECKING:
    import sympy

    from ..scheduler import BaseSchedulerNode, Scheduler, SchedulerNode
    from .fusion import Plan

log = logging.getLogger(__name__)


def _plan_pair(
    scheduler: Scheduler,
    row: list[SchedulerNode],
    cols: list[SchedulerNode],
    nrow: sympy.Expr,
    chunk: int | None = None,
) -> tuple[Plan | None, list[SchedulerNode], str]:
    """The chunked plan of a pair for emission: the column side's
    lowering-split partials cancelled back to the unsplit reductions (their
    finalizes absorbed, as the post-pass does; restored on a decline), the
    chunk the planner's split size unless given."""
    from ..scheduler import MixOrderReduction

    snodes: list[BaseSchedulerNode] = [*row, *cols]
    names = OrderedSet(s.get_name() for s in snodes)
    absorbed: list[SchedulerNode] = []
    renames: dict[str, str] = {}
    for c in cols:
        if not MixOrderReduction.is_split_reduction(c):
            continue
        f = split_finalize(c)
        if f is None or f.get_name() in names:
            return (
                None,
                [],
                f"{c.get_name()}: split partial without an absorbable finalize",
            )
        if any(f.get_name() in s.ancestors for s in snodes):
            return None, [], f"{f.get_name()}: finalize ahead of a member"
        renames[c.get_outputs()[0].get_name()] = f.get_outputs()[0].get_name()
        absorbed.append(f)
    restores = [
        _cancel_split(c) for c in cols if MixOrderReduction.is_split_reduction(c)
    ]
    members = [Member.from_scheduler_node(s) for s in snodes]
    if chunk is None:
        device = snodes[0].get_device()
        if device is None:
            raise AssertionError(f"{snodes[0].get_name()}: no device")
        chunk = split_chunk(V.graph.sizevars.optimization_hint(nrow), device)
    chunked = ({m.name: list(m.reduce_vars) for m in members[len(row) :]}, chunk)
    plan, why = plan_or_decline(
        scheduler,
        snodes,
        renames=renames,
        codegen=True,
        chunked_only=True,
        chunked=chunked,
    )
    if plan is None:
        for r in restores:
            r()
        return None, [], why
    return plan, absorbed, ""


def codegen_mix_order(scheduler: Scheduler, node: Any, backend: Any) -> bool:
    """Emit a FusedMixOrderReductions through the tree; False leaves it to
    the planner's codegen (under a named record, or under device TMA)."""
    from ..codegen.cuda_combined_scheduling import CUDACombinedScheduling
    from ..scheduler import MixOrderReduction

    if not reemits() or config.triton.use_tensor_descriptor:
        return False
    if isinstance(backend, CUDACombinedScheduling):
        backend = backend._triton_scheduling
    row: list[Any] = list(node.node1.get_nodes())
    cols = [s for s in node.node2.get_nodes() if s.is_reduction()]
    epilogue = [s for s in node.node2.get_nodes() if not s.is_reduction()]
    snodes = [*row, *cols]
    names = [s.get_name() for s in snodes]
    why = _ineligible(scheduler, node.node1) or _ineligible(scheduler, node.node2)
    if why is None:
        nrow = MixOrderReduction.get_numel_rnumel(node.node1)[0]
        plan, absorbed, why = _plan_pair(scheduler, row, cols, nrow)
        if plan is not None:
            chunk = _tune_chunk(scheduler, snodes, plan, backend)
            if chunk != plan.real.inductor.chunk:
                plan, absorbed, why = _plan_pair(scheduler, row, cols, nrow, chunk)
    else:
        plan, absorbed = None, []
    if plan is None:
        # the pair stays the planner's: no tree spelling, whatever the inner reason
        record_shadow(
            lambda: ShadowRecord(names, "fallback", Decline(f"mix-order: {why}"))
        )
        log.debug(
            "schedule_tree: mix-order pair %s stays the planner's: %s", names, why
        )
        return False
    for f in absorbed:
        scheduler.removed_ops.add(f.get_name())
    # the planner's codegen count: one per emitted mix-order kernel
    metrics.codegen_mix_order_reduction += 1
    # the caller frees after node2's epilogue, as the planner does: the fused
    # node's last uses include the epilogue's reads of the column sums
    _emit(snodes, plan, backend, free=False)
    if epilogue:
        backend._codegen_nodes(epilogue)
    backend.free_buffers_in_scheduler()
    return True


__all__ = ["codegen_mix_order"]
