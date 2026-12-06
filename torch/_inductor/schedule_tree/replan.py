"""Lone re-plan (config.triton.schedule_tree_lone_replan): a kernel the
regular fuser left as it is, re-planned by the tree. Only a kernel whose
Inductor-shaped program has a structural reason to change is planned past
the precheck (`repeated_passes`): more than one loop over the same dim, or a
read-back of a buffer stored in an earlier loop. Every other kernel keeps
Inductor's codegen at the cost of one lowering."""

from __future__ import annotations

import collections
import logging
import os
from typing import Any, TYPE_CHECKING

import sympy

from torch._dynamo.utils import counters
from torch.utils._ordered_set import OrderedSet

from .. import metrics
from ..virtualized import V
from . import fusion
from .fusion import (
    _emit,
    _emitted_stores,
    _ineligible,
    _members,
    _shadow_tree_record,
    Plan,
    plan_or_decline,
    record_shadow,
)
from .loopir import Barrier, Loop, materialized, Program, walk


if TYPE_CHECKING:
    from ..scheduler import BaseSchedulerNode, Scheduler

log = logging.getLogger(__name__)

# a candidate whose program moves at most this fraction of the default's
# bytes is taken without measurement (CE backward: 4.2 of 12.6 GB)
BYTES_TAKE = 0.6
# a tile the register estimate (configs.persistent_fits) rejects within this
# many budgets is borderline: emitted both ways, measured at the first call
BORDERLINE_SLACK = 2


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


def _unpairable(plans: list[Plan]) -> str | None:
    """Why the plans cannot sit behind one MultiKernel call, or None: the
    call takes one argument list and benchmarks its kernels on the first
    inputs, keeping the pick for every later call."""
    if V.graph.cpp_wrapper:
        return "cpp_wrapper"
    calls = []
    for plan in plans:
        if plan.emitter is None:
            raise AssertionError("schedule_tree: plan was not emitted")
        k = plan.emitter.k
        if plan.renames or plan.emitter.p.partials or k.args.workspace_args:
            return "a split partial or a workspace"
        # the numels TritonKernel.add_numel_to_call_args appends
        numels = [
            t.numel for t in k.range_trees if not t.is_reduction or k.inside_reduction
        ]
        if not all(isinstance(n, sympy.Integer) for n in numels):
            return "a symbolic numel"
        _, args, _, types = k.args.python_argdefs()
        calls.append((args, types, numels, k.inplace_update_buffers))
    if any(c != calls[0] for c in calls[1:]):
        return "the forms' call arguments or in-place updates differ"
    return None


def _unflaggable(host: Plan, twin: Plan) -> str | None:
    """Why `twin` (persistent) cannot be a second body of `host` (looped)
    under a config flag, or None: one signature, one call, one set of
    buffers the kernel keeps."""
    if host.emitter is None or twin.emitter is None:
        raise AssertionError("schedule_tree: plan was not emitted")
    k, t = host.emitter.k, twin.emitter.k
    if k.persistent_reduction or not t.persistent_reduction:
        return "not a looped and a persistent form"
    for plan in (host, twin):
        if (
            plan.renames
            or plan.emitter.p.partials
            or plan.emitter.k.args.workspace_args
        ):
            return "a split partial or a workspace"
    sides = []
    for a in (k, t):
        numels = [
            (tr.prefix, tr.numel)
            for tr in a.range_trees
            if not tr.is_reduction or a.inside_reduction
        ]
        if not all(isinstance(n, sympy.Integer) for _, n in numels):
            return "a symbolic numel"
        defs, args, _, types = a.args.python_argdefs()
        sides.append(
            (
                [d.name for d in defs],
                args,
                types,
                numels,
                list(a.args.aliases()),
                a.inplace_update_buffers,
                a.removed_buffers,
                a.inplaced_to_remove,
            )
        )
    if sides[0] != sides[1]:
        return "the forms' arguments, removed buffers or in-place updates differ"
    if list(t.helper_functions) or t._named_constant_defs.getvalue():
        return "the persistent form defines helpers"
    ours = OrderedSet(a.name for a in k.kernel_signature()[0] if a.is_constexpr)
    theirs = OrderedSet(a.name for a in t.kernel_signature()[0] if a.is_constexpr)
    if not theirs <= ours:
        return f"the persistent form's blocks {sorted(theirs - ours)}"
    return None


def _emit_flagged(
    snodes: list[BaseSchedulerNode], host: Plan, twin: Plan, backend: Any
) -> bool:
    """`_emit` for a looped form with its persistent form as a second body
    of the same kernel, the form a constexpr of the config list
    (Adapter.flag_forms): the autotuner times both forms' configs on the
    first call and keeps one. False: the forms do not share a kernel."""
    if host.emitter is None or twin.emitter is None:
        raise AssertionError("schedule_tree: plan was not emitted")
    k = host.emitter.k
    try:
        with V.set_kernel_handler(k):
            host.src = k.flag_forms(twin.emitter.k)
    except NotImplementedError as e:
        log.debug("schedule_tree: forms not flagged: %s", e)
        return False
    _emit(snodes, host, backend)
    return True


def _emit_pair(
    snodes: list[BaseSchedulerNode], plans: list[Plan], backend: Any
) -> None:
    """`_emit` for the forms of one kernel behind a MultiKernel: the first
    call times each (after its own autotune) and keeps the fastest."""
    from ..codegen.multi_kernel import MultiKernel

    kernels = []
    for plan in plans:
        if plan.emitter is None:
            raise AssertionError("schedule_tree: plan was not emitted")
        k = plan.emitter.k
        metrics.generated_kernel_count += 1
        k.kernel_name = backend.define_kernel(plan.src, snodes, k)
        record_shadow(
            lambda plan=plan, k=k: _shadow_tree_record(
                snodes, plan, k.kernel_name, "tree", None
            )
        )
        kernels.append(k)
    multi = MultiKernel(kernels)
    with V.set_kernel_handler(multi):
        for snode in snodes:
            snode.mark_run()
    backend.codegen_comment(snodes, multi.kernel_name)
    with V.graph.wrapper_code.kernel_profile_scope(multi.kernel_name, snodes):
        multi.call_kernel(multi.kernel_name)
    V.graph.removed_buffers |= multi.removed_buffers
    V.graph.inplaced_to_remove |= multi.inplaced_to_remove
    backend.free_buffers_in_scheduler()


def replan_lone(scheduler: Scheduler, node: BaseSchedulerNode, backend: Any) -> bool:
    """Emit `node` through the tree when a re-plan pays; False leaves it to
    the caller (Inductor's codegen, or the mode's own tree path). The
    candidates are planned independently: the read-backs recomputed, and the
    peel's cut as the register estimate realizes it and with every tile the
    estimate rejects within BORDERLINE_SLACK budgets taken. The fewest
    program bytes within BYTES_TAKE of the default's wins (the first on a
    tie); the borderline form is emitted beside the estimate's own, and the
    first call's measurement picks."""
    if _ineligible(scheduler, node) is not None:
        return False
    # the mix-order reduction codegen folds an op into an earlier kernel and
    # removes the buffer it read
    removed = scheduler.removed_ops
    snodes = [s for s in _members(node) if s.get_name() not in removed]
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
    ops = OrderedSet(s.get_name() for s in snodes)

    def priced(plan: Plan, form: str) -> int | None:
        try:
            return program_bytes(plan, scheduler, ops)
        except Exception:
            # the interpreter does not evaluate every symbolic extent: no
            # byte count, no take
            log.debug(
                "schedule_tree: lone %s (%s): %s not costed",
                name,
                reason,
                form,
                exc_info=True,
            )
            return None

    before = priced(base, "default")
    if before is None:
        counters["inductor"]["schedule_tree_lone_uncosted"] += 1
        return False
    forms: dict[str, dict[str, Any]] = {
        "recompute": {"inductor_only": True, "recompute_reloads": True}
    }
    proposed = fusion.PARTITION_PROPOSER(snodes) if fusion.PARTITION_PROPOSER else {}
    if proposed:
        peel = {
            "inductor_only": False,
            "partition": proposed,
            "baseline_programs": base.real.programs,
        }
        forms["peel"] = peel
        forms["both"] = {**peel, "reg_slack": BORDERLINE_SLACK}
    progs = {"default": str(base.emitter.p)}
    takes: dict[str, int] = {}
    for form, kwargs in forms.items():
        cand, why = plan_or_decline(scheduler, snodes, **kwargs)
        if cand is None or cand.emitter is None:
            log.debug(
                "schedule_tree: lone %s (%s): %s declined: %s", name, reason, form, why
            )
            continue
        progs[form] = str(cand.emitter.p)
        if progs[form] == progs["default"]:
            log.debug(
                "schedule_tree: lone %s (%s): %s changes nothing", name, reason, form
            )
            continue
        if form == "both" and progs[form] == progs.get("peel"):
            continue  # no borderline tile
        after = priced(cand, form)
        if after is None:
            continue
        if after > BYTES_TAKE * before:
            log.debug(
                "schedule_tree: lone %s (%s): %s moves %d of %d bytes, not taken",
                name,
                reason,
                form,
                after,
                before,
            )
            continue
        takes[form] = after
    if not takes:
        return False
    form = min(takes, key=takes.__getitem__)
    if form == "both" and "peel" not in progs:
        log.debug(
            "schedule_tree: lone %s: borderline tile without its looped form", name
        )
        return False
    plans = []
    for f in (form, "peel") if form == "both" else (form,):
        plan, why = plan_or_decline(scheduler, snodes, codegen=True, **forms[f])
        if plan is None:
            log.debug(
                "schedule_tree: lone %s: codegen re-plan of %s declined: %s",
                name,
                f,
                why,
            )
            return False
        plans.append(plan)
    flag = os.environ.get("ST_FORM_MECH", "flag") == "flag"
    if len(plans) > 1:
        why = _unflaggable(plans[1], plans[0]) if flag else _unpairable(plans)
        if why is not None:
            log.debug("schedule_tree: lone %s: forms not joined: %s", name, why)
            return False
    log.debug(
        "schedule_tree: lone %s (%s): %s taken, %d -> %d bytes",
        name,
        reason,
        form,
        before,
        takes[form],
    )
    counters["inductor"][f"schedule_tree_lone_{form}"] += 1
    from ..codegen.cuda_combined_scheduling import CUDACombinedScheduling

    if isinstance(backend, CUDACombinedScheduling):
        backend = backend._triton_scheduling
    if len(plans) > 1 and flag:
        # a failed flag_forms leaves the looped form's text as it was
        if not _emit_flagged(snodes, plans[1], plans[0], backend):
            _emit(snodes, plans[1], backend)
    elif len(plans) > 1:
        _emit_pair(snodes, plans, backend)
    else:
        _emit(snodes, plans[0], backend)
    return True


__all__ = ["repeated_passes", "replan_lone"]
