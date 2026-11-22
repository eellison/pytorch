"""Additive post-pass over the scheduler's node list.

After the regular fuser is done, adjacent kernels that share data but were
kept apart for structural reasons (their (numel, rnumel) groups differ) are
offered to the schedule tree: structure, legality, realization and a dry-run
lowering all have to accept; otherwise everything stays exactly as it was.
Accepted candidates become a ScheduleTreeFusedNode, which is emitted through
the tree's own Triton emitter.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

import sympy

import torch
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols
from torch.utils._ordered_set import OrderedSet

from .. import config, ir, metrics
from ..dependencies import MemoryDep
from ..scheduler import BaseSchedulerNode, FusedSchedulerNode, Scheduler, SchedulerNode
from ..virtualized import V
from .lower import lower
from .realization import Realization, realize, split_chunk
from .structure import Kernel, Member
from .triton_emit import Emitter


log = logging.getLogger(__name__)
WINDOW = 4  # how far ahead in the schedule a partner may be


@dataclasses.dataclass
class Plan:
    kernel: Kernel
    real: Realization
    internal: OrderedSet[str]
    members: list[Member]
    min_programs: int = 1


class ScheduleTreeFusedNode(FusedSchedulerNode):
    def __init__(
        self, scheduler: Scheduler, snodes: list[BaseSchedulerNode], plan: Plan
    ) -> None:
        super().__init__(scheduler, snodes)
        self.plan = plan

    def codegen_schedule_tree(self, backend: Any) -> None:
        codegen_tree_node(self, backend)


def _backend_is_triton(scheduler: Scheduler, node: BaseSchedulerNode) -> bool:
    from ..codegen.cuda_combined_scheduling import CUDACombinedScheduling
    from ..codegen.triton import TritonScheduling

    device = node.get_device()
    if device is None or not node.is_gpu():
        return False
    backend = scheduler.get_backend(device)
    if isinstance(backend, CUDACombinedScheduling):
        backend = backend._triton_scheduling
    return isinstance(backend, TritonScheduling)


def _eligible(scheduler: Scheduler, node: BaseSchedulerNode) -> bool:
    if type(node) not in (SchedulerNode, FusedSchedulerNode, ScheduleTreeFusedNode):
        return False
    if not _backend_is_triton(scheduler, node):
        return False
    for snode in node.get_nodes():
        if not isinstance(snode, SchedulerNode) or not isinstance(
            snode.node, ir.ComputedBuffer
        ):
            return False
        if snode.has_aliasing_or_mutation() or snode.node.get_mutation_names():
            return False
        if not all(isinstance(d, MemoryDep) for d in snode.read_writes.reads):
            return False
        body = snode._body
        exprs = list(body.var_ranges.values()) + list(body.indexing_exprs.values())
        if free_unbacked_symbols(exprs):
            return False
    return True


def _shares_data(a: BaseSchedulerNode, b: BaseSchedulerNode) -> bool:
    if (
        a.get_buffer_names() & b.used_buffer_names()
        or b.get_buffer_names() & a.used_buffer_names()
    ):
        return True
    reads_a = OrderedSet(d.name for d in a.read_writes.reads)
    reads_b = OrderedSet(d.name for d in b.read_writes.reads)
    return bool(reads_a & reads_b)


def _internal_buffers(
    scheduler: Scheduler, snodes: list[BaseSchedulerNode]
) -> OrderedSet[str]:
    names = OrderedSet(s.get_name() for s in snodes)
    out: OrderedSet[str] = OrderedSet()
    for s in snodes:
        for buf in s.get_buffer_names():
            if scheduler.can_buffer_be_removed_through_fusion(buf, names):
                out.add(buf)
    return out


def plan_kernel(
    scheduler: Scheduler,
    snodes: list[BaseSchedulerNode],
    split: dict[tuple[str, sympy.Symbol], int] | None = None,
    partial_over: dict[str, sympy.Symbol] | None = None,
    min_programs: int = 1,
) -> tuple[Plan | None, str]:
    """Structure -> legality -> realization -> dry-run lowering + emission."""
    members = [Member.from_scheduler_node(s) for s in snodes]
    for m in members:
        if m.bad:
            return None, f"{m.name}: {m.bad}"
    kernel = Kernel(members, split, partial_over)
    if kernel.error:
        return None, kernel.error
    reals = realize(kernel, min_programs)
    if not reals:
        return None, f"no feasible realization with >= {min_programs} programs"
    real = reals[0]
    internal = _internal_buffers(scheduler, snodes)
    plan = Plan(kernel, real, internal, members, min_programs)
    count = metrics.generated_kernel_count
    try:
        with V.graph.set_current_device(snodes[0].get_device()):
            prog = lower("dry_run", kernel, real, internal)
            Emitter(prog, snodes, real.configs).source()
    except NotImplementedError as e:
        return None, str(e)
    finally:
        metrics.generated_kernel_count = count
    return plan, ""


def _programs_alone(
    scheduler: Scheduler, node: BaseSchedulerNode, cache: dict[int, int]
) -> int:
    if id(node) not in cache:
        if isinstance(node, ScheduleTreeFusedNode):
            cache[id(node)] = node.plan.real.programs
        else:
            plan, _ = plan_kernel(scheduler, list(node.get_nodes()))
            cache[id(node)] = plan.real.programs if plan else 1 << 30
    return cache[id(node)]


def _split_candidates(
    members: list[Member],
) -> list[tuple[dict[tuple[str, sympy.Symbol], int], dict[str, sympy.Symbol]]]:
    """Split moves to try: a reduction member's reduce var, chunked so one
    program streams ~schedule_tree_split_bytes, becomes (chunks, rows) with the
    chunks on the grid and a finalize outside the kernel."""
    out = []
    sv = V.graph.sizevars
    Kernel(members)  # unify, so atoms are comparable across members
    for m in members:
        if (
            not m.is_reduction
            or m.rtype not in ("sum", "max", "min", "prod")
            or m.snode is None
        ):
            continue
        parallel_elsewhere = OrderedSet(
            a for o in members if o is not m for a in o.parallel
        )
        itemsize = max(
            (
                V.graph.get_dtype(b).itemsize
                for b in m.read_bufs
                if b in V.graph.name_to_buffer or b in V.graph.graph_inputs
            ),
            default=4,
        )
        for v in m.reduce_vars:
            if (
                v not in m.var_digits
                or not OrderedSet(m.atoms_of(v)) & parallel_elsewhere
            ):
                continue
            others = sympy.Mul(*[m.ranges[u] for u in m.vars if u != v])
            chunk = split_chunk(itemsize, others)
            if sv.optimization_hint(m.ranges[v]) < 2 * chunk:
                continue
            out.append(({(m.name, v): chunk}, {m.name: v}))
    return out


def try_fuse(
    scheduler: Scheduler,
    a: BaseSchedulerNode,
    b: BaseSchedulerNode,
    cache: dict[int, int],
) -> Plan | None:
    snodes = list(a.get_nodes()) + list(b.get_nodes())
    min_programs = min(
        config.triton.schedule_tree_min_programs,
        max(_programs_alone(scheduler, a, cache), _programs_alone(scheduler, b, cache)),
    )
    plan, why = plan_kernel(scheduler, snodes, min_programs=min_programs)
    if plan is None:
        members = [Member.from_scheduler_node(s) for s in snodes]
        for split, partial in _split_candidates(members):
            plan, why2 = plan_kernel(scheduler, snodes, split, partial, min_programs)
            if plan is not None:
                break
            why += f"; split {split}: {why2}"
    if plan is None:
        log.debug(
            "schedule_tree: %s + %s rejected: %s", a.get_name(), b.get_name(), why
        )
    return plan


def fuse_post_pass(
    scheduler: Scheduler, nodes: list[BaseSchedulerNode]
) -> list[BaseSchedulerNode]:
    cache: dict[int, int] = {}
    fused_any = False
    changed = True
    while changed:
        changed = False
        for i, a in enumerate(nodes):
            if not _eligible(scheduler, a):
                continue
            for j in range(i + 1, min(len(nodes), i + 1 + WINDOW)):
                b = nodes[j]
                if (
                    not _eligible(scheduler, b)
                    or a.group == b.group
                    or not _shares_data(a, b)
                ):
                    continue
                if a.get_device() != b.get_device():
                    continue
                if scheduler.get_node_stream(a) != scheduler.get_node_stream(b):
                    continue
                if scheduler.node_to_mempool.get(a) != scheduler.node_to_mempool.get(b):
                    continue
                if scheduler.will_fusion_create_cycle(a, b):
                    continue
                plan = try_fuse(scheduler, a, b, cache)
                if plan is None:
                    continue
                node3 = ScheduleTreeFusedNode(
                    scheduler, list(a.get_nodes()) + list(b.get_nodes()), plan
                )
                log.debug(
                    "schedule_tree: fused %s + %s:\n%s",
                    a.get_name(),
                    b.get_name(),
                    plan.kernel.show(),
                )
                scheduler.name_to_fused_node.update(
                    {n.get_name(): node3 for n in node3.get_nodes()}
                )
                scheduler.node_to_stream[node3] = scheduler.get_node_stream(a)
                scheduler.node_to_mempool[node3] = scheduler.node_to_mempool.get(a)
                nodes = [n for n in nodes if n is not a and n is not b]
                nodes.insert(i, node3)
                fused_any = changed = True
                break
            if changed:
                break
    if fused_any:
        nodes = sorted(nodes, key=lambda x: x.min_order)
        nodes = scheduler.topological_sort_schedule(nodes)
        scheduler.prune_redundant_deps(nodes)
    return nodes


def codegen_tree_node(node: ScheduleTreeFusedNode, backend: Any) -> None:
    from ..codegen.cuda_combined_scheduling import CUDACombinedScheduling

    if isinstance(backend, CUDACombinedScheduling):
        backend = backend._triton_scheduling
    snodes = list(node.get_nodes())
    # realization is a pure function of the tree; recompute it on the current bodies
    plan, why = plan_kernel(
        node.scheduler,
        snodes,
        node.plan.kernel.split,
        _partial_vars(node.plan),
        node.plan.min_programs,
    )
    if plan is None:
        raise AssertionError(f"schedule_tree: plan no longer valid at codegen: {why}")
    prog = lower(
        str(torch._inductor.utils.Placeholder.KERNEL_NAME),
        plan.kernel,
        plan.real,
        plan.internal,
    )
    log.debug("schedule_tree program:\n%s", prog)
    emitter = Emitter(prog, snodes, plan.real.configs)
    src_code = emitter.source()
    kernel = emitter.k
    kernel.removed_buffers |= OrderedSet(plan.internal)
    kernel_name = backend.define_kernel(src_code, snodes, kernel)
    kernel.kernel_name = kernel_name
    partial_bufs = OrderedSet(prog.partials)
    with V.set_kernel_handler(kernel):
        for snode in snodes:
            if not (snode.get_buffer_names() & partial_bufs):
                snode.mark_run()
    backend.codegen_comment(snodes, kernel_name)
    with V.graph.wrapper_code.kernel_profile_scope(kernel_name, snodes):
        emitter.call_kernel(kernel_name)
    V.graph.removed_buffers |= kernel.removed_buffers
    V.graph.inplaced_to_remove |= kernel.inplaced_to_remove
    backend.free_buffers_in_scheduler()


def _partial_vars(plan: Plan) -> dict[str, sympy.Symbol]:
    out = {}
    for name, atom in plan.kernel.partial_over.items():
        m = plan.kernel.by_name[name]
        for v in m.reduce_vars + m.iter_vars:
            if atom in m.atoms_of(v):
                out[name] = v
    return out


__all__ = [
    "Plan",
    "ScheduleTreeFusedNode",
    "codegen_tree_node",
    "fuse_post_pass",
    "plan_kernel",
    "try_fuse",
]
