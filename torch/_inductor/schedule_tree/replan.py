"""Lone re-plan (config.triton.schedule_tree_lone_replan): a kernel the
regular fuser left as it is, re-planned by the tree. Only a kernel whose
Inductor-shaped program has a structural reason to change is planned past
the precheck (`repeated_passes`): more than one loop over the same dim, or a
read-back of a buffer stored in an earlier loop. Every other kernel keeps
Inductor's codegen at the cost of one lowering."""

from __future__ import annotations

import collections
import logging
from typing import Any, TYPE_CHECKING

from torch._dynamo.utils import counters
from torch.utils._ordered_set import OrderedSet

from ..virtualized import V
from .fusion import _emit, _emitted_stores, _ineligible, _members, Plan, plan_or_decline
from .loopir import Barrier, Loop, materialized, Program, walk


if TYPE_CHECKING:
    from ..scheduler import BaseSchedulerNode, Scheduler

log = logging.getLogger(__name__)

# a candidate whose program moves at most this fraction of the default's
# bytes is taken without measurement (CE backward: 4.2 of 12.6 GB)
BYTES_TAKE = 0.6


def repeated_passes(prog: Program) -> str | None:
    """Why the program is a re-plan candidate, or None: a dim looped over
    more than once (one pass over the data per loop), or a buffer read back
    from an earlier loop (TritonKernel's invalidated store, a Barrier)."""
    stmts = list(walk(prog.body))
    loops = collections.Counter(s.dim.name for s in stmts if isinstance(s, Loop))
    repeated = sorted(f"{d} x{n}" for d, n in loops.items() if n > 1)
    if repeated:
        return f"loops over {', '.join(repeated)}"
    reloads = sorted(OrderedSet([s.buf.name for s in stmts if isinstance(s, Barrier)]))
    if reloads:
        return f"reloads {', '.join(reloads)}"
    return None


def program_bytes(plan: Plan, scheduler: Scheduler, names: OrderedSet[str]) -> int:
    """The bytes the plan's emitted Program moves (the interpreter's executed
    bytes over its loads and the stores the codegen emission keeps), read off
    the Program after every rewrite, not off the members' accesses. A store
    of a buffer the program does not read back and no node outside `names`
    reads is dropped at codegen (Kernel.remove_kernel_local_buffers), so it
    is not counted here either."""
    from . import interpret

    if plan.emitter is None:
        raise AssertionError("program_bytes: a plan without its emission")
    prog = plan.emitter.p
    kept = materialized(prog)
    stores = OrderedSet(
        b
        for b in _emitted_stores(plan) or OrderedSet()
        if b in kept or not scheduler.can_buffer_be_removed_through_fusion(b, names)
    )
    numels = {
        prm.name: int(V.graph.sizevars.optimization_hint(V.graph.get_numel(prm.name)))
        for prm in prog.params
        if prm.role in ("in", "out", "inout")  # codespell:ignore inout
    }
    exe = interpret.execution_of(prog, plan.real, {}, stores)
    return int(interpret.summary(prog, exe, numels)["bytes"])


def replan_lone(scheduler: Scheduler, node: BaseSchedulerNode, backend: Any) -> bool:
    """Emit `node` through the tree when a re-plan pays; False leaves it to
    the caller (Inductor's codegen, or the mode's own tree path)."""
    snodes = _members(node)
    if _ineligible(scheduler, node) is not None:
        return False
    # the finalize of a split reduction that Inductor's mix-order codegen
    # folded into its kernel: it emits nothing and the partial it reads is a
    # removed buffer
    if any(s.get_name() in scheduler.removed_ops for s in snodes):
        return False
    if not any(s.is_reduction() for s in snodes):
        return False
    base, _ = plan_or_decline(scheduler, snodes, inductor_only=True)
    if base is None or base.emitter is None:
        return False
    reason = repeated_passes(base.emitter.p)
    if reason is None:
        counters["inductor"]["schedule_tree_lone_skipped"] += 1
        return False
    counters["inductor"]["schedule_tree_lone_candidate"] += 1
    name = node.get_name()
    cand, why = plan_or_decline(
        scheduler, snodes, inductor_only=True, recompute_reloads=True
    )
    if cand is None or cand.emitter is None:
        log.debug(
            "schedule_tree: lone %s (%s): recompute declined: %s", name, reason, why
        )
        return False
    if str(cand.emitter.p) == str(base.emitter.p):
        log.debug("schedule_tree: lone %s (%s): no read-back recomputed", name, reason)
        return False
    ops = OrderedSet(s.get_name() for s in snodes)
    try:
        before = program_bytes(base, scheduler, ops)
        after = program_bytes(cand, scheduler, ops)
    except Exception:
        # the interpreter does not evaluate every symbolic extent: no byte
        # count, no take
        log.debug(
            "schedule_tree: lone %s (%s): not costed", name, reason, exc_info=True
        )
        counters["inductor"]["schedule_tree_lone_uncosted"] += 1
        return False
    if after > BYTES_TAKE * before:
        log.debug(
            "schedule_tree: lone %s (%s): recompute moves %d of %d bytes, not taken",
            name,
            reason,
            after,
            before,
        )
        return False
    plan, why = plan_or_decline(
        scheduler, snodes, codegen=True, inductor_only=True, recompute_reloads=True
    )
    if plan is None:
        log.debug("schedule_tree: lone %s: codegen re-plan declined: %s", name, why)
        return False
    log.debug(
        "schedule_tree: lone %s (%s): recompute taken, %d -> %d bytes",
        name,
        reason,
        before,
        after,
    )
    counters["inductor"]["schedule_tree_lone_recompute"] += 1
    from ..codegen.cuda_combined_scheduling import CUDACombinedScheduling

    if isinstance(backend, CUDACombinedScheduling):
        backend = backend._triton_scheduling
    _emit(snodes, plan, backend)
    return True


__all__ = ["repeated_passes", "replan_lone"]
