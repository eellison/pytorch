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
import itertools
import logging
import os
import traceback
from typing import Any, TYPE_CHECKING
from typing_extensions import Self

import sympy

from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv, ModularIndexing

from .. import config, ir, metrics
from ..runtime.hints import DeviceProperties
from ..scheduler import (
    BaseSchedulerNode,
    FusedSchedulerNode,
    MixOrderReduction,
    Scheduler,
    SchedulerNode,
)
from ..utils import get_gpu_dram_gbps, Placeholder, sympy_product
from ..virtualized import V
from .configs import (
    ISSUE_CLOCK_HZ,
    ISSUE_LANES_PER_SM,
    lane_floor,
    persistent_programs,
    SECTOR,
)
from .loopir import (
    defs,
    Fold,
    Load,
    Loop,
    Masked,
    Op,
    Program,
    reads,
    Reduce,
    Store,
    verify_combo,
)
from .lower import lower, RANDOM_OPS
from .realization import (
    _lane_atom,
    _lane_group,
    access_bytes,
    access_row_aligned,
    inductor_shape_reason,
    Realization,
    realize_inductor,
    split_chunk,
    tensor_axes,
)
from .retile import group_gain
from .structure import contiguous_atom, Kernel, Member, splittable
from .triton_emit import Emitter, TreeComboKernel


if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

    from ..codegen.triton import TritonScheduling

log = logging.getLogger(__name__)
WINDOW = 4  # how far ahead in the schedule a partner may be


@dataclasses.dataclass
class Plan:
    kernel: Kernel
    real: Realization
    min_programs: int = 1
    # lowering-split partial buffer -> its finalize's output, which the tree's
    # own finalize produces instead (the partial buffer is never materialized)
    renames: dict[str, str] = dataclasses.field(default_factory=dict)
    emitter: Emitter | None = None  # the planning emission, reused at codegen
    src: str = ""


@dataclasses.dataclass
class ShadowRecord:
    """One codegen decision in replace/take_all mode, for offline analysis."""

    nodes: list[str]
    status: str  # "tree" | "tree_fused" (post-pass fusion) | "fallback"
    why: str = ""
    # a fallback's kind: "unsupported" (the tree has no spelling yet) or
    # "illegal" (it could not prove the fusion); "unclassified" names a
    # reason the table below does not know, which the census reports
    kind: str = ""
    kernel_name: str = ""
    realizer: str = ""  # "inductor" (Inductor-shaped) | "inductor-generalized"
    # the realization's decisions, the parity golden: dims (name, extent,
    # kind, axis, blocked), tails, and for an Inductor plan its tiling,
    # persistent, no_x_dim, strict_rblock, cooperative and V.choices kwargs
    fingerprint: dict[str, Any] | None = None
    tree: str = ""
    program: Any = None  # the LoopIR Program (tests run loopir.verify on it)
    tails: dict[str, bool] = dataclasses.field(default_factory=dict)
    dims: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    programs: int = 0
    # lowering at codegen reproduced the fusion-time program text (None: the
    # kernel was lowered once)
    idempotent: bool | None = None
    opaque: int = 0  # accesses emitted as written (no sub-dims)
    mutations: int = 0  # members writing a second name of a graph buffer's storage
    aliases: int = 0  # members writing a view of another buffer (a cat input)
    scatters: int = 0  # members writing through a gathered address
    rng: int = 0  # members drawing random numbers (ops.rand family)
    gathers: int = 0  # of which data-dependent (indirect) reads
    moves: list[str] = dataclasses.field(default_factory=list)  # Kernel.moves

    def __post_init__(self) -> None:
        if self.status == "fallback" and not self.kind:
            self.kind = kind_of(self.why)


# a str subclass cannot declare a nonempty __slots__, and the attribute is the point
class Decline(str):  # noqa: SLOT000
    """A decline's reason with its kind, decided where the decline is made:
    `illegal` (structure / legality: a proof the tree could not make),
    `unsupported` (no spelling in the tree yet: ops, reduction types, carries,
    store modes, node kinds, realizations, the hooks' named declines) or
    `internal` (a Python error in planning, lowering or emission: a bug,
    counted by `plan_or_decline`, never silent; the suites fail on one and the
    clean census gate requires none). Composites keep the first decline's
    kind. A plain str where a Decline is expected reads as `unsupported`."""

    kind: str

    def __new__(cls, why: str, kind: str = "unsupported") -> Self:
        self = super().__new__(cls, why)
        self.kind = kind
        return self


def kind_of(why: Any) -> str:
    return getattr(why, "kind", "unsupported")


shadow_log: list[ShadowRecord] = []


def _shadow_tree_record(
    snodes: list[BaseSchedulerNode],
    plan: Plan,
    kernel_name: str,
    status: str,
    idempotent: bool | None = None,
) -> ShadowRecord:
    real = plan.real
    ip = real.inductor
    realizer = "inductor-generalized" if ip.generalized else "inductor"
    if ip.chunk is not None:
        realizer = "inductor-chunked"
    # Triton's tensor axis per dim is the Emitter's layout (tensor_axes); the
    # fifth entry was Dim.blocked, which is `axis is not None` for a grid dim
    # (a scalar grid dim has no tensor axis) and True otherwise
    axes = tensor_axes(real)
    if plan.emitter is None:
        raise AssertionError("schedule_tree: plan was not emitted")
    kinds = {d: plan.emitter.p.kind(d) for d in real.dims}
    fingerprint: dict[str, Any] = {
        "dims": [
            (
                d.name,
                str(d.extent),
                kinds[d],
                axes[d.name],
                axes[d.name] is not None or kinds[d] != "grid",
            )
            for d in real.dims
        ],
        "tails": sorted(real.tails.items()),
    }
    if ip is not None:
        fingerprint.update(
            tiling={k: str(v) for k, v in ip.tiling.items()},
            persistent=ip.persistent,
            no_x_dim=ip.no_x_dim,
            strict_rblock=ip.strict_rblock,
            cooperative=ip.cooperative,
            scalar_accumulators=ip.scalar_accumulators,
            kwargs={k: str(v) for k, v in ip.kernel_kwargs.items() if k != "features"},
            min_blocks=dict(ip.min_blocks),
            persistent_hint=ip.persistent_hint,
            generalized=ip.generalized,
            tile_blocks=dict(ip.tile_blocks),
            configs=plan.emitter.k.tree_configs,
            inductor_configs=plan.emitter.k.inductor_configs,
        )
    return ShadowRecord(
        [s.get_name() for s in snodes],
        status,
        kernel_name=kernel_name,
        idempotent=idempotent,
        realizer=realizer,
        fingerprint=fingerprint,
        tree=plan.kernel.show(),
        program=plan.emitter.p,
        opaque=sum(a.opaque for m in plan.kernel.members for a in m.accesses),
        mutations=sum(bool(m.mutates) for m in plan.kernel.members),
        aliases=sum(bool(m.alias_of) for m in plan.kernel.members),
        scatters=sum(bool(m.scatters) for m in plan.kernel.members),
        rng=sum(
            1
            for m in plan.kernel.members
            if m.body is not None and m.body.has_op("load_seed")
        ),
        gathers=sum(a.indirect for m in plan.kernel.members for a in m.accesses),
        moves=list(plan.kernel.moves),
        tails=dict(real.tails),
        dims=[
            {
                "name": d.name,
                "extent": str(d.extent),
                "kind": kinds[d],
                "blocked": axes[d.name] is not None or kinds[d] != "grid",
                "axis": axes[d.name],
            }
            for d in real.dims
        ],
        programs=real.programs,
    )


class ScheduleTreeFusedNode(FusedSchedulerNode):
    """`members` are emitted by the tree kernel; `absorbed` are the finalizes
    of lowering-split members, whose outputs the tree's wrapper finalize writes."""

    def __init__(
        self,
        scheduler: Scheduler,
        members: list[BaseSchedulerNode],
        absorbed: list[SchedulerNode],
        plan: Plan,
    ) -> None:
        super().__init__(scheduler, members + absorbed)
        self.members = members
        self.absorbed = absorbed
        self.plan = plan

    def codegen_schedule_tree(self, backend: Any) -> None:
        codegen_tree_node(self, backend)


def _members(node: BaseSchedulerNode) -> list[BaseSchedulerNode]:
    if isinstance(node, ScheduleTreeFusedNode):
        return list(node.members)
    return list(node.get_nodes())


def _absorbed(node: BaseSchedulerNode) -> list[SchedulerNode]:
    return list(node.absorbed) if isinstance(node, ScheduleTreeFusedNode) else []


def split_finalize(snode: BaseSchedulerNode) -> SchedulerNode | None:
    """The second-stage reduction over a lowering-split partial, when the tree
    can take it over: it is the partial's only user, reads nothing else, and
    is a plain same-type reduction into a fixed / flexible buffer or a cat
    input's view of one (the wrapper finalize writes through it)."""
    if (
        not isinstance(snode, SchedulerNode)
        or not isinstance(snode.node, ir.ComputedBuffer)
        or not MixOrderReduction.is_split_reduction(snode)
        or len(snode.get_outputs()) != 1
    ):
        return None
    out = snode.get_outputs()[0]
    users = [u for u in out.users if not u.is_weak]
    if len(users) != 1:
        return None
    f = users[0].node
    if (
        not isinstance(f, SchedulerNode)
        or not isinstance(f.node, ir.ComputedBuffer)
        or f.node._split_size is not None
        or f.node.get_reduction_type() != snode.node.get_reduction_type()
        or len(f.get_outputs()) != 1
        or type(f.node.layout)
        not in (ir.FixedLayout, ir.FlexibleLayout, ir.NonOwningLayout)
        or OrderedSet(d.name for d in f.read_writes.reads)
        != OrderedSet([out.get_name()])
    ):
        return None
    return f


def _cancel_split(snode: SchedulerNode) -> Callable[[], None]:
    """cancel_reduction_split() in place; returns the exact undo (the body is
    reverted, and the body cache on the buffer is cleared so a later recompute
    sees the split data again)."""
    saved = (
        snode._body,
        snode._sizes,
        snode.group,
        snode.read_writes,
        snode.unmet_dependencies,
    )
    snode.cancel_reduction_split()

    def restore() -> None:
        snode._body, snode._sizes, snode.group = saved[:3]
        snode.read_writes, snode.unmet_dependencies = saved[3:]
        snode.clear_read_writes_dependent_caches()
        snode.node.get_default_sizes_body.clear_cache(snode.node)  # type: ignore[union-attr]

    return restore


def _triton_backend(
    scheduler: Scheduler, node: BaseSchedulerNode
) -> TritonScheduling | None:
    from ..codegen.cuda_combined_scheduling import CUDACombinedScheduling
    from ..codegen.triton import TritonScheduling

    device = node.get_device()
    if device is None or not node.is_gpu():
        return None
    backend = scheduler.get_backend(device)
    if isinstance(backend, CUDACombinedScheduling):
        backend = backend._triton_scheduling
    return backend if isinstance(backend, TritonScheduling) else None


def _ineligible(scheduler: Scheduler, node: BaseSchedulerNode) -> str | None:
    if type(node) not in (SchedulerNode, FusedSchedulerNode, ScheduleTreeFusedNode):
        return f"node type {type(node).__name__}"
    if _triton_backend(scheduler, node) is None:
        return "not a triton gpu node"
    for snode in node.get_nodes():
        if not isinstance(snode, SchedulerNode) or not isinstance(
            snode.node, ir.ComputedBuffer
        ):
            return f"{snode.get_name()}: not a ComputedBuffer"
        # a mutation (MutationLayoutSHOULDREMOVE: the output is a graph buffer
        # overwritten in place) is a write to a second name of that storage;
        # an alias is a cat input realized into the concatenated buffer
        # (ConcatKernel.realize_into: NonOwningLayout over a ReinterpretView
        # of the base's StorageBox), written as a plain strided buffer with
        # the offset in the wrapper; any other aliasing layout declines
        for b in snode.get_outputs():
            if not b.get_aliases():
                continue
            layout = b.node.layout
            if not (
                isinstance(layout, ir.NonOwningLayout)
                and isinstance(layout.view, ir.ReinterpretView)
                and isinstance(layout.view.data, ir.StorageBox)
            ):
                view = getattr(layout, "view", None)
                return f"{snode.get_name()}: aliasing output ({type(layout).__name__} of {type(view).__name__})"
        # the reads with no index (WeakDep, StarDep) are the Member's:
        # orders between nodes, the mutated storage, or a whole-buffer read
        body = snode._body
        exprs = list(body.var_ranges.values()) + list(body.indexing_exprs.values())
        if free_unbacked_symbols(exprs):
            return f"{snode.get_name()}: unbacked symbols"
    return None


def _eligible(scheduler: Scheduler, node: BaseSchedulerNode) -> bool:
    return _ineligible(scheduler, node) is None


def _shares_data(a: BaseSchedulerNode, b: BaseSchedulerNode) -> bool:
    if (
        a.get_buffer_names() & b.used_buffer_names()
        or b.get_buffer_names() & a.used_buffer_names()
    ):
        return True
    reads_a = OrderedSet(d.name for d in a.read_writes.reads)
    reads_b = OrderedSet(d.name for d in b.read_writes.reads)
    return bool(reads_a & reads_b)


def _has_intermediate(
    scheduler: Scheduler,
    a: BaseSchedulerNode,
    b: BaseSchedulerNode,
    absorbable: OrderedSet[str],
) -> bool:
    """b depends on a through a node outside the pair; fusing them would put
    that node both before and after the kernel (the regular fuser's
    'intermediate nodes between node1 & node2' check). Split finalizes the
    tree absorbs into the kernel are not intermediates."""
    names = a.get_operation_names()
    outside = b.ancestors - names - b.get_operation_names() - absorbable
    return any(
        bool(scheduler.name_to_fused_node[n].ancestors & names)
        for n in outside
        if n in scheduler.name_to_fused_node
    )


def _why(reason: str, members: list[Member], kind: str) -> Decline:
    """Decline reason, tagged when the members hold opaque or gathered
    accesses, draw random numbers, write aliases or scatter, so the census
    can tell declines such a member may explain."""
    counts = {
        "opaque": sum(a.opaque for m in members for a in m.accesses),
        "gathers": sum(a.indirect for m in members for a in m.accesses),
        "rng": sum(
            1 for m in members if m.body is not None and m.body.has_op("load_seed")
        ),
        "alias": sum(bool(m.alias_of) for m in members),
        "scatter": sum(bool(m.scatters) for m in members),
    }
    tags = [f"{k}={n}" for k, n in counts.items() if n]
    return Decline(f"{reason} [{', '.join(tags)}]" if tags else reason, kind)


def plan_kernel(
    scheduler: Scheduler,
    snodes: list[BaseSchedulerNode],
    split: dict[tuple[str, int], Any] | None = None,
    grid_reduced: dict[str, sympy.Symbol] | None = None,
    min_programs: int = 1,
    renames: dict[str, str] | None = None,
    codegen: bool = False,
    inductor_only: bool = False,
    refined: OrderedSet[tuple[str, int]] | None = None,
    chunked_only: bool = False,
    chunked: tuple[dict[str, list[sympy.Symbol]], int] | None = None,
    combo: ComboSeam | None = None,
    held: dict[tuple[str, int], int] | None = None,
    retile: bool = False,
    generalized: bool = False,
) -> tuple[Plan | None, str]:
    """Structure -> legality -> realization -> lowering + emission (kept for
    codegen). One realizer: an Inductor-shaped kernel takes Inductor's own
    realization (refining atoms its tiling splits), any other tree shape
    Inductor's rules per loop path (`realize_inductor`'s generalized branch).
    `inductor_only` (an Inductor-grouped node in replace mode) declines the
    generalized branch, so the node goes to Inductor's codegen; `chunked_only`
    (the mix-order planner's pair, stage 1) takes the chunked-grid plan or
    declines; `min_programs` is the post-pass's policy, recorded on the Plan;
    `combo` (a ComboKernel sub-kernel, stage 1) realizes with Inductor's
    combo kwargs and emits the body alone onto the combo's shared args."""
    backend = _triton_backend(scheduler, snodes[0])
    members = [Member.from_scheduler_node(s) for s in snodes]
    for m in members:
        if m.bad:
            return None, Decline(f"{m.name}: {m.bad}")
    split = dict(split or {})
    refined = OrderedSet(refined or ())
    kernel = Kernel(members, split, grid_reduced, refined, chunked, held)
    # the size default's third arm: a candidate split split at a reference
    # boundary, then unified again (REALIZER_SHAPES.md)
    for _ in range(4):
        if kernel.error or not kernel.wanted_split:
            break
        split.update(kernel.wanted_split)
        refined |= OrderedSet(kernel.wanted_split)
        kernel = Kernel(members, split, grid_reduced, refined, chunked, held)
    if kernel.error:
        return None, _why(kernel.error, members, "illegal")
    renames = dict(renames or {})
    for m in members:
        if m.write_bufs & OrderedSet(renames) and not m.grid_reduced:
            return None, f"{m.name}: lowering-split member is not a split partial"
    count = metrics.generated_kernel_count
    # a planning-time emission names no workspace of the graph: the
    # codegen emission numbers them as Inductor does, in kernel order
    ws_start = None if codegen else next(V.graph.workspace_id)
    if ws_start is not None:
        V.graph.workspace_id = itertools.count(ws_start)
    try:
        device = snodes[0].get_device()
        if device is None:
            raise AssertionError(f"{snodes[0].get_name()}: no device")
        with V.graph.set_current_device(device):
            real: Realization | None = None
            why = "no triton backend"
            if backend is not None:
                for _ in range(4):
                    res, why = realize_inductor(
                        kernel,
                        snodes,
                        backend,
                        inductor_only,
                        chunked_only,
                        None if combo is None else combo.optimize_mask,
                        retile,
                        generalized,
                    )
                    if not isinstance(res, dict):
                        real = res
                        break
                    split.update(res)
                    kernel = Kernel(
                        members, split, grid_reduced, refined, chunked, held
                    )
                    if kernel.error:
                        return None, _why(kernel.error, members, "illegal")
                else:
                    why = "tiling boundaries did not settle after 4 refinements"
            if inductor_only and real is not None and real.inductor.generalized:
                # replace mode emits Inductor-shaped kernels only; the
                # generalized branch is the post-pass's
                real, why = (
                    None,
                    f"not Inductor-shaped: {inductor_shape_reason(kernel)}",
                )
            if real is None:
                return None, _why(
                    f"inductor realization: {why}", members, "unsupported"
                )
            # Inductor rewrites the body right before its codegen (int32
            # strength reduction, index_expr -> value_expr where the value
            # reaches data) and after its kernel's index-dtype guard
            # (SIMDKernel.__init__ -> select_index_dtype, then
            # _prepare_loop_body): the same order here, so the body's
            # BoundVars and the narrowing see the guarded size ranges
            # (RANGES_SNAPSHOT_REVIEW.md); idempotent on a prepared body
            if backend is not None:
                for s in snodes:
                    if not isinstance(s, SchedulerNode):
                        raise AssertionError(f"{s.get_name()}: not a SchedulerNode")
                    backend._prepare_loop_body(s._body)
            prog = lower(str(Placeholder.KERNEL_NAME), kernel, real, renames)
            emitter = Emitter(prog, snodes, real, inplace=codegen)
            if combo is None:
                src = emitter.source()
            else:
                # the shared argument namespace and entry / CSE counters,
                # installed between the Adapter's construction and emission
                combo.kernel.create_sub_kernel(emitter.k)
                src = emitter.source(body_only=True)
    except NotImplementedError as e:
        return None, _why(str(e), members, "unsupported")
    finally:
        metrics.generated_kernel_count = count
        if ws_start is not None:
            V.graph.workspace_id = itertools.count(ws_start)
    plan = Plan(kernel, real, min_programs, renames, emitter, src)
    return plan, ""


def plan_or_decline(
    scheduler: Scheduler, snodes: list[BaseSchedulerNode], *args: Any, **kwargs: Any
) -> tuple[Plan | None, str]:
    """plan_kernel for a caller that has a fallback (Inductor's own codegen
    in replace mode, an unfused pair in the post-pass): a Python error in
    planning, lowering or emission becomes a named decline of kind
    `internal`, with the innermost tree frame in the text, and a warning
    with the traceback. `_codegen_fused` has no fallback and calls
    plan_kernel itself, keeping the real traceback."""
    try:
        return plan_kernel(scheduler, snodes, *args, **kwargs)
    except Exception as e:
        names = [s.get_name() for s in snodes]
        log.warning("schedule_tree: internal error planning %s", names, exc_info=True)
        site = ""
        for frame in reversed(traceback.extract_tb(e.__traceback__)):
            if "schedule_tree" in frame.filename:
                site = f" @ {os.path.basename(frame.filename)}:{frame.lineno}"
                break
        return None, Decline(
            f"internal error: {type(e).__name__}: {e}{site}", "internal"
        )


@dataclasses.dataclass
class Side:
    """A side of a pair planned by itself: its program count, its Program
    and its member names (the issue term compares the fused kernel's issue
    against the sides' own, and the bytes the sides exchanged)."""

    programs: int
    prog: Program | None
    names: OrderedSet[str]


def _alone(
    scheduler: Scheduler, node: BaseSchedulerNode, cache: dict[int, Side]
) -> Side:
    if id(node) not in cache:
        plan: Plan | None
        if isinstance(node, ScheduleTreeFusedNode):
            plan = node.plan
        else:
            plan, _ = plan_or_decline(scheduler, _members(node))
        names = OrderedSet(n.get_name() for n in _members(node))
        if plan is None or plan.emitter is None:
            cache[id(node)] = Side(1 << 30, None, names)
        else:
            cache[id(node)] = Side(plan.real.programs, plan.emitter.p, names)
    return cache[id(node)]


def _programs_alone(
    scheduler: Scheduler, node: BaseSchedulerNode, cache: dict[int, Side]
) -> int:
    return _alone(scheduler, node, cache).programs


def _split_candidates(
    members: list[Member], min_programs: int = 1
) -> list[tuple[dict[tuple[str, int], int], dict[str, sympy.Symbol]]]:
    """Split moves to try: a reduction member's reduce var, chunked by
    Inductor's rsplit rule (fewer rows if that would not give min_programs
    chunks), becomes (chunks, rows) with the chunks a grid-reduced level
    finalized outside the kernel. Every reduction member
    that reduces over the same atoms grid-reduces the chunk atom too. The
    chunk size is a structural input chosen here, before unify, and searched
    by the driver (one candidate per reduce var)."""
    out = []
    sv = V.graph.sizevars
    Kernel(members)  # unify, so atoms are comparable across members
    for m in members:
        if not splittable(m.rtype) or m.snode is None:
            continue
        parallel_elsewhere = OrderedSet(
            a for o in members if o is not m for a in o.parallel
        )
        for v in m.reduce_vars:
            atoms = OrderedSet(m.atoms_of(v)) if v in m.var_splits else OrderedSet()
            if not atoms & parallel_elsewhere:
                continue
            rows = sv.optimization_hint(m.ranges[v])
            chunk = split_chunk(rows, m.snode.get_device(), min_programs)
            if rows < 2 * chunk:
                continue
            levels = {
                o.name: u
                for o in members
                if o.is_reduction
                for u in o.reduce_vars
                if u in o.var_splits and atoms & OrderedSet(o.atoms_of(u))
            }
            if (
                all(splittable(o.rtype) for o in members if o.name in levels)
                and (({(m.name, m.vars.index(v)): chunk}, levels)) not in out
            ):
                out.append(({(m.name, m.vars.index(v)): chunk}, levels))
    return out


def _chunk_candidate(
    members: list[Member], min_programs: int = 1
) -> tuple[dict[str, list[sympy.Symbol]], int] | None:
    """The chunked-rows fact (CHUNKED_ROWS.md) when the members are
    Inductor's mix-order shape: reductions over one atom k that are parallel
    along the rest (the row stats) next to sum / prod reductions over all
    of the rest that are parallel along k (the column sums), pointwise
    members along everything. The chunk is Inductor's rsplit rule on the
    flat rows (fewer if that would not give min_programs programs)."""
    sv = V.graph.sizevars
    reds = [m for m in members if m.is_reduction]
    for k in OrderedSet(a for m in reds for a in m.reduced):
        rows_m = [m for m in reds if OrderedSet(m.reduced) == OrderedSet([k])]
        cols = [
            m
            for m in reds
            if m not in rows_m and OrderedSet(m.parallel) == OrderedSet([k])
        ]
        if not rows_m or not cols:
            continue
        rows = OrderedSet(cols[0].reduced)
        if any(OrderedSet(c.reduced) != rows for c in cols):
            continue
        if any(not splittable(c.rtype) or c.snode is None for c in cols):
            continue
        if any(OrderedSet(m.parallel) != rows for m in rows_m):
            continue
        if any(
            OrderedSet(m.loop_atoms) != rows | OrderedSet([k])
            for m in members
            if not m.is_reduction
        ):
            continue
        if _mix_order_declined(rows_m, cols, k):
            continue
        nrow = sv.optimization_hint(
            sympy.Mul(*[c.ranges[v] for c in cols[:1] for v in c.reduce_vars])
        )
        chunk = split_chunk(nrow, cols[0].snode.get_device(), min_programs)
        if nrow < 2 * chunk:
            return None
        return ({c.name: list(c.reduce_vars) for c in cols}, chunk)
    return None


def _mix_order_declined(rows_m: list[Member], cols: list[Member], k: str) -> bool:
    """MixOrderReduction.can_fuse's size and contiguity gates and the TMA
    spelling, on the tree's members (the realizer keeps only the spelling's
    structural gates). On hints: the policy adds no guards, as the planner
    adds none."""
    sv = V.graph.sizevars
    if config.triton.use_tensor_descriptor:
        return True
    nrow = sv.optimization_hint(
        sympy.Mul(*[cols[0].ranges[v] for v in cols[0].reduce_vars])
    )
    ncol = sympy.Mul(*[rows_m[0].ranges[v] for v in rows_m[0].reduce_vars])
    if not config.triton.mix_order_reduction_non_strict_mode and (
        nrow * sv.optimization_hint(ncol) < 5 * 2**20 or nrow < 4096
    ):
        return True
    if not sv.statically_known_leq(ncol, 1024 * 16):
        return True
    # is_contiguous_node: every read of a row member along its reduction is
    # contiguous along it
    for m in rows_m:
        for acc in m.accesses:
            if acc.is_write or not any(t.var in m.reduce_vars for t in acc.terms):
                continue
            if contiguous_atom(m, acc) != k:
                return True
    return False


def lane_segment_traffic(plan: Plan) -> tuple[int, int]:
    """The post-pass's traffic term for a looped tree kernel, in bytes: what
    the lane block the realization's generator picks (configs.candidates'
    primary) adds against what the fusion saves.

    Added: the accesses contiguous along the lane are fetched in row
    segments of `elem_bytes * block`; below one sector a segment still costs
    a sector, and on a row stride that is not a whole number of sectors every
    segment straddles one extra sector (the sink backward's 1025-column rows
    at lane 256: +1/16 at bf16, measured 7% behind Inductor's whole-row
    kernel, whose segments are whole rows). Saved: for a buffer that members
    on two or more of the pair's Inductor-side nodes read, every side's read
    but the largest (a side reading one column of a buffer another side
    streams saves that column, not the buffer). Provisional: the mix-order
    plan's C1 `select` owns the selection terms and absorbs this one."""
    lane = plan.real.inductor.lane
    if lane is None:
        return 0, 0
    cfgs = plan.emitter.k.tree_configs if plan.emitter is not None else None
    width = cfgs[0].get(lane.block, lane.floor) if cfgs else lane.floor
    members = plan.kernel.members
    added = 0.0
    for m in members:
        for acc in m.accesses:
            if contiguous_atom(m, acc) != lane.atom:
                continue
            size = access_bytes(m, acc)
            if not size:
                continue
            segment = V.graph.get_dtype(acc.buf).itemsize * width
            if segment < SECTOR:
                added += size * (SECTOR / segment - 1)
            elif not access_row_aligned(acc, segment // width):
                added += size * SECTOR / segment
    reads: dict[str, dict[str, int]] = {}  # buffer -> side -> its largest read
    for m in members:
        container = (
            m.snode.scheduler.name_to_fused_node.get(m.name) if m.snode else None
        )
        side = container.get_name() if container is not None else m.name
        for acc in m.accesses:
            if acc.is_write:
                continue
            by_side = reads.setdefault(acc.buf, {})
            by_side[side] = max(by_side.get(side, 0), access_bytes(m, acc))
    saved = sum(
        sum(fp.values()) - max(fp.values()) for fp in reads.values() if len(fp) > 1
    )
    return int(added), saved


SERIAL_STEPS_MAX = 1024  # loop iterations per program: ~1 ms of serial latency


def serial_steps(plan: Plan) -> int:
    """The loop iterations one program of a looped tree kernel runs with the
    generator's primary configs: the product over its loops of ceil(hint /
    block). Each is a dependent memory round trip (Little's law), so a plan
    past SERIAL_STEPS_MAX is latency-bound whatever its bytes
    (BB_hardswish_bn_bwd: 256 programs x 8192 steps, 1.4 -> 6.5 ms).
    Provisional until the mix-order plan's C1 time estimate."""
    inputs = plan.real.inductor.configs
    cfgs = plan.emitter.k.tree_configs if plan.emitter is not None else None
    if inputs is None or not cfgs or inputs.persistent:
        return 1
    steps = 1
    for prefix, hint in inputs.hints.items():
        block = cfgs[0].get(f"{prefix.upper()}BLOCK", 1)
        steps *= -(-hint // block)
    return steps


def _latency(plan: Plan) -> Decline | None:
    steps = serial_steps(plan)
    if steps <= SERIAL_STEPS_MAX:
        return None
    return Decline(
        f"latency: {steps} serial loop steps per program (SERIAL_STEPS_MAX {SERIAL_STEPS_MAX})",
        "unsupported",
    )


def _lane_amp(plan: Plan) -> Decline | None:
    if (late := _latency(plan)) is not None:
        return late
    added, saved = lane_segment_traffic(plan)
    if added <= saved:
        return None
    lane = plan.real.inductor.lane
    if lane is None:
        raise AssertionError("lane traffic without a lane")
    return Decline(
        f"traffic: lane {lane.block} segments add {added / 1e6:.1f} MB of sectors (unaligned rows or sub-sector blocks), the fusion saves {saved / 1e6:.1f} MB",
        "unsupported",
    )


def _held_candidates(
    members: list[Member], min_programs: int = 1
) -> list[dict[tuple[str, int], int]]:
    """Held moves to try: a pointwise member whose atoms some other member
    does not iterate at all (today a loop, so the kernel has few programs)
    keeps rows of its vars inside the program; the quotients are the grid
    and the members without its atoms are replicated along them. The hold is
    a tile first (`_tiled_hold`: a lane of rows on every var, the innermost
    grown to about a wave of programs), then the suffix holds behind it for
    the members whose tile the realizer refuses. Candidates are structural
    guesses: Kernel and the realization decide their legality; the one
    adding the fewest bytes wins, the tile on a tie."""
    out: list[dict[tuple[str, int], int]] = []
    sv = V.graph.sizevars
    Kernel(members)  # unify, so atoms are comparable across members
    # a kernel drawing random values (in any member: Inductor realizes a
    # rand_like as its own node beside the cast that reads it) keeps the
    # layout the stream is drawn on: Inductor's four-per-round draw (rand4x)
    # wants the tile's offsets in one contiguous run, which the plain hold's
    # flattened tile gives and a [rows x lane] tile does not (tl.rand per
    # element then, and a different stream from the flag-off kernel's)
    draws = any(
        n.op == "call_method" and n.target in RANDOM_OPS
        for o in members
        if o.body is not None
        for n in o.body.get_nodes()
    )
    for m in members:
        if m.is_reduction or m.snode is None or not m.iter_vars:
            continue
        others = [o for o in members if o is not m]
        mine = OrderedSet(m.parallel)
        if not any(
            not (mine & OrderedSet(o.loop_atoms + o.grid_reduced)) for o in others
        ):
            continue
        if any(
            o.scatters or o.mutates
            for o in others
            if not (mine & OrderedSet(o.loop_atoms))
        ):
            continue
        ranges = [sv.optimization_hint(m.ranges[v]) for v in m.iter_vars]
        tiled = (
            None
            if draws
            else _tiled_hold(m, ranges, persistent_programs(m.snode.get_device()))
        )
        if tiled is not None and tiled not in out:
            out.append(tiled)
        # the suffix holds behind the tile: the shortest suffix of whole vars
        # leaving about a wave of programs, or the last var cut into
        # (programs, rows). The realizer refuses the tile on some members (a
        # three-var member's tile is five loop nests), and there the suffix
        # hold is the fusion (Q_nvfp4_global's last step, 157 -> 47.5 us).
        sms = DeviceProperties.create(m.snode.get_device()).multi_processor_count
        target = max(min_programs, 4 * sms)
        programs = 1
        for j, r in enumerate(ranges):
            programs *= r
            if programs < target:
                continue
            held = {(m.name, i): ranges[i] for i in range(j + 1, len(ranges))}
            if not held:
                chunk = held_chunk(r, m.snode.get_device(), min_programs)
                if chunk is None:
                    break
                held = {(m.name, j): chunk}
            if held not in out:
                out.append(held)
            break
        log.debug("held: %s ranges %s -> %s", m.name, ranges, out[-2:])
    return out


def _tiled_hold(
    m: Member, ranges: list[int], wave: int
) -> dict[tuple[str, int], int] | None:
    """The hold as a tile: a lane of rows on every var of the member, since
    the kernel's members may read or write contiguously along any of them (a
    lane of 2 elements fetches a 32-byte sector for 4 bytes; a hold of the
    outermost var alone gave the Float8Linear casts 8x the sectors), and the
    innermost var grown until about a wave of programs remains. The rows are
    the generator's lane floor (configs.lane_floor) applied to the held
    member; where it lives is open with st-configs (notes_for_configs.md 7)."""
    if len(ranges) < 2:
        return None
    elem = min(
        (V.graph.get_dtype(b).itemsize for b in m.read_bufs | m.write_bufs), default=4
    )
    rows = []
    for r in ranges:
        p = lane_floor(r, elem)
        while p > 1 and r % p:
            p //= 2
        rows.append(p)
    programs = 1
    for r, p in zip(ranges, rows):
        programs *= r // p
    last = len(ranges) - 1
    while (
        programs > 2 * wave
        and rows[last] * 2 <= ranges[last]
        and ranges[last] % (rows[last] * 2) == 0
    ):
        rows[last] *= 2
        programs //= 2
    if all(p == 1 for p in rows):
        return None
    return {(m.name, i): p for i, p in enumerate(rows) if p > 1}


def held_chunk(rows: int, device: torch.device, min_programs: int = 1) -> int | None:
    """Rows per program for the held move: a power of two dividing `rows`
    that leaves about sixteen programs per SM (a streaming pointwise lane
    wants a few waves of programs, a replicated member wants few programs),
    at least 256 and at least `min_programs` programs."""
    sms = DeviceProperties.create(device).multi_processor_count
    chunk = 1 << max(0, (rows // max(16 * sms, min_programs)).bit_length() - 1)
    while chunk >= 256 and rows % chunk:
        chunk //= 2
    if chunk < 256 or rows // chunk < min_programs:
        return None
    return chunk


# A kernel launch's cost in bytes of DRAM time: the gap between two
# back-to-back Inductor kernels on the device (wrapper call, launch, fill and
# drain), ~3 us, at the device's DRAM bandwidth. A provisional local term
# until the post-pass selection hook (st-mixorder-fp `select`) owns it.
LAUNCH_GAP_S = 3e-6


# A streaming program's issue rate, in ops per second: the device's SMs
# times 128 fp32 lanes at about 1.7 GHz. With LAUNCH_GAP_S the second
# provisional constant of the post-pass's cost terms (an issue-cost term the
# selection hook can own); the ops the lowering issues per element are the
# work it prices, the recompute move is its first user.
ISSUE_LANES_PER_SM = 128
ISSUE_CLOCK_HZ = 1.7e9


@dataclasses.dataclass
class Traffic:
    added: int  # bytes the fused kernel moves that the pair did not
    saved: int  # bytes the pair moved that the fused kernel does not, plus a launch
    text: str


def held_traffic(plan: Plan, scheduler: Scheduler) -> Traffic:
    """The held move's traffic, in bytes: every program repeats the
    replicated members' reads (added); the pair's intermediates are no
    longer read back, their writes are dropped when nothing outside the
    kernel reads them, and one launch goes (saved). Pure in the plan, so a
    selection hook can take it as one term."""
    sv = V.graph.sizevars
    members = plan.kernel.members
    names = OrderedSet(m.name for m in members)

    def access_bytes(m: Member, acc: Any) -> int:
        free = acc.index.free_symbols
        numel = sympy_product(m.ranges[v] for v in m.vars if v in free)
        return sv.optimization_hint(numel) * V.graph.get_dtype(acc.buf).itemsize

    added = (
        sum(
            access_bytes(m, acc)
            for m in members
            if m.replicated
            for acc in m.accesses
            if not acc.is_write
        )
        * plan.real.programs
    )
    saved = 0
    written = {b: m for m in members for b in m.write_bufs}
    for c in members:
        for acc in c.accesses:
            if not acc.is_write and acc.buf in written:
                saved += access_bytes(c, acc)
    for b, p in written.items():
        buf = scheduler.name_to_buf.get(b)
        inside = buf is not None and all(
            isinstance(u.node, BaseSchedulerNode)
            and OrderedSet(u.node.get_operation_names()) <= names
            for u in buf.users
        )
        if inside:  # the write goes with the buffer
            saved += sum(
                access_bytes(p, a) for a in p.accesses if a.is_write and a.buf == b
            )
    device = members[0].snode.get_device() if members[0].snode is not None else None
    gbps = get_gpu_dram_gbps() if device is not None else 0.0
    saved += int(LAUNCH_GAP_S * gbps * 2**30)
    grid = [
        (d.name, str(d.extent), "loop" if d in plan.real.looped else "tile")
        for d in plan.real.dims
    ]
    text = f"traffic: replicated reads add {added >> 20} MB over {plan.real.programs} programs {grid}, the fusion saves {saved >> 20} MB (one launch included)"
    return Traffic(added, saved, text)


def issue_elements(prog: Program) -> int:
    """Statement-elements a Program issues: every Op, Load, Store, Reduce and
    Fold, times the extents of the dims it runs over (its value's own, the
    loops enclosing it, and the grid: every program runs it)."""
    sv = V.graph.sizevars
    grid = OrderedSet(g.dim for g in prog.grid)

    def span(dims: OrderedSet[Any]) -> int:
        n = 1
        for d in dims:
            n *= sv.optimization_hint(d.extent)
        return n

    def count(stmts: list[Any], loops: OrderedSet[Any]) -> int:
        total = 0
        for st in stmts:
            if isinstance(st, (Loop, Masked)):
                inner = loops | OrderedSet([st.dim]) if isinstance(st, Loop) else loops
                total += count(st.body, inner)
                continue
            if not isinstance(st, (Op, Load, Store, Reduce, Fold)):
                continue
            vals = defs(st) or reads(st)
            dims = OrderedSet(d for v in vals for d in getattr(v, "dims", ()))
            total += span(dims | loops | grid)
        return total

    return count(prog.body, OrderedSet())


def issue_traffic(plan: Plan, sides: list[Side], scheduler: Scheduler) -> Traffic:
    """The fusion's issue, in nanoseconds: the statement-elements the fused
    kernel issues beyond the sides' own (a recompute re-evaluates a
    producer's body at the consumer's coordinates; a replicated finalize
    runs in every program), at the issue rate (added); the buffers one side
    wrote and the other read are no longer read back, their writes go when
    nothing outside the kernel reads them, and one launch goes, at the DRAM
    rate (saved). Counted on the lowered Programs, after the lowering's
    coordinate cache and ahead of Triton's own CSE."""
    sv = V.graph.sizevars
    members = plan.kernel.members
    names = OrderedSet(m.name for m in members)
    if plan.emitter is None or any(sd.prog is None for sd in sides):
        return Traffic(0, 0, "issue: no program to count")
    fused = issue_elements(plan.emitter.p)
    alone = sum(issue_elements(sd.prog) for sd in sides if sd.prog is not None)
    added = max(0, fused - alone)

    def side_of(name: str) -> int:
        return next((i for i, sd in enumerate(sides) if name in sd.names), -1)

    def access_bytes(m: Member, acc: Any) -> int:
        free = acc.index.free_symbols
        n = sympy_product(m.ranges[v] for v in m.vars if v in free)
        return sv.optimization_hint(n) * V.graph.get_dtype(acc.buf).itemsize

    saved = 0
    written = {b: m for m in members for b in m.write_bufs}
    exchanged = OrderedSet()
    for c in members:
        for acc in c.accesses:
            if (
                not acc.is_write
                and acc.buf in written
                and side_of(written[acc.buf].name) != side_of(c.name)
            ):
                saved += access_bytes(c, acc)
                exchanged.add(acc.buf)
    for b in exchanged:
        p = written[b]
        buf = scheduler.name_to_buf.get(b)
        if buf is not None and all(
            isinstance(u.node, BaseSchedulerNode)
            and OrderedSet(u.node.get_operation_names()) <= names
            for u in buf.users
        ):
            saved += sum(
                access_bytes(p, a) for a in p.accesses if a.is_write and a.buf == b
            )
    device = members[0].snode.get_device() if members[0].snode is not None else None
    sms = (
        DeviceProperties.create(device).multi_processor_count
        if device is not None
        else 1
    )
    added_s = added / (sms * ISSUE_LANES_PER_SM * ISSUE_CLOCK_HZ)
    saved_s = saved / (get_gpu_dram_gbps() * 2**30) + LAUNCH_GAP_S
    text = f"issue: the fused kernel issues {added / 1e9:.2f} G statement-elements beyond its sides ({added_s * 1e6:.0f} us at the issue rate), the fusion saves {saved >> 20} MB ({saved_s * 1e6:.0f} us, one launch included)"
    return Traffic(int(added_s * 1e9), int(saved_s * 1e9), text)


def _issue_declined(
    plan: Plan, sides: list[Side], scheduler: Scheduler
) -> Decline | str:
    """The issue term decides for the recompute move, its first user; a held
    plan's replicated members are priced in bytes by held_traffic, and their
    statements would be counted here again, so a held plan is only logged."""
    t = issue_traffic(plan, sides, scheduler)
    log.debug("schedule_tree: %s", t.text)
    recomputes = any(m.startswith("recompute:") for m in plan.kernel.moves)
    if recomputes and not plan.kernel.held and t.added > t.saved:
        return Decline(t.text, "unsupported")
    return ""


def _held_declined(plan: Plan, scheduler: Scheduler) -> Decline | None:
    if (late := _latency(plan)) is not None:
        return late
    t = held_traffic(plan, scheduler)
    return None if t.added <= t.saved else Decline(t.text, "unsupported")


def _plan_with_split(
    scheduler: Scheduler,
    snodes: list[BaseSchedulerNode],
    min_programs: int,
    renames: dict[str, str],
) -> tuple[Plan | None, str]:
    """The unsplit kernel first (a kernel with no grid atom plans as one
    program, never a decline); when it has fewer than `min_programs` programs
    the split candidates are tried in order and the first that plans with
    enough programs is taken. `min_programs` is the post-pass's one policy
    input, not a realizer's: a kernel short of it after the split move is
    the post-pass's decline."""
    plan, why = plan_or_decline(
        scheduler, snodes, min_programs=min_programs, renames=renames
    )
    enough = plan is not None and plan.real.programs >= min_programs
    if enough:
        amp = _lane_amp(plan)
        if amp is None:
            return plan, why
        why = amp
    short = None if enough else plan
    members = [Member.from_scheduler_node(s) for s in snodes]
    Kernel(members)  # unify, so atoms are comparable across members
    chunked = _chunk_candidate(members, min_programs)
    if chunked is not None:
        cand, why2 = plan_kernel(
            scheduler,
            snodes,
            min_programs=min_programs,
            renames=renames,
            chunked=chunked,
        )
        if cand is not None and cand.real.programs >= min_programs:
            why2 = _lane_amp(cand) or why2
            if not isinstance(why2, Decline):
                return cand, why2
        programs = f"{cand.real.programs} programs" if cand is not None else ""
        why = Decline(f"{why}; chunked {chunked[1]}: {why2 or programs}", kind_of(why))
    for split, levels in _split_candidates(members, min_programs):
        cand, why2 = plan_or_decline(
            scheduler, snodes, split, levels, min_programs, renames
        )
        if cand is not None and cand.real.programs >= min_programs:
            why2 = _lane_amp(cand) or why2
            if not isinstance(why2, Decline):
                return cand, why2
        programs = f"{cand.real.programs} programs" if cand is not None else ""
        why = Decline(f"{why}; split {split}: {why2 or programs}", kind_of(why))
    # every admissible held candidate is priced; the one adding the fewest
    # bytes wins (the persistent grid over the plain hold when both pass)
    admissible: list[tuple[int, Plan]] = []
    for held in _held_candidates(members, min_programs):
        cand, why2 = plan_or_decline(
            scheduler, snodes, min_programs=min_programs, renames=renames, held=held
        )
        if cand is not None and cand.real.programs >= min_programs:
            why2 = _held_declined(cand, scheduler) or _lane_amp(cand) or why2
            if not isinstance(why2, Decline):
                admissible.append((held_traffic(cand, scheduler).added, cand))
                continue
        programs = f"{cand.real.programs} programs" if cand is not None else ""
        why = Decline(f"{why}; held {held}: {why2 or programs}", kind_of(why))
    if admissible:
        return min(admissible, key=lambda t: t[0])[1], ""
    if short is not None:
        text = f"{short.real.programs} programs after the split move (< {min_programs}); {why}"
        return None, Decline(text, kind_of(why))
    return None, why


def try_fuse(
    scheduler: Scheduler,
    a: BaseSchedulerNode,
    b: BaseSchedulerNode,
    cache: dict[int, Side],
    finalizes: dict[BaseSchedulerNode, SchedulerNode] | None = None,
) -> tuple[Plan, list[SchedulerNode]] | None:
    """Plan a + b. Members that lowering split are first tried as their
    original unsplit reductions (their finalizes absorbed, the tree's split
    move re-splitting them); if that fails they are restored and tried as-is.
    A split partial never fuses with its own finalize."""
    members = _members(a) + _members(b)
    absorbed = _absorbed(a) + _absorbed(b)
    finalizes = finalizes or {}
    member_names = OrderedSet(s.get_name() for s in members)
    # the wrapper writes an absorbed finalize's output after the kernel: a
    # member downstream of one would read it inside the kernel
    taken = OrderedSet(f.get_name() for f in absorbed)
    for m in members:
        if reads := taken & m.ancestors:
            log.debug(
                "schedule_tree: %s + %s rejected: %s reads absorbed finalize %s",
                a.get_name(),
                b.get_name(),
                m.get_name(),
                ", ".join(sorted(reads)),
            )
            return None
    pending: list[tuple[BaseSchedulerNode, SchedulerNode]] = []
    for s in members:
        f = finalizes.get(s)
        if f is None or f in absorbed:
            continue
        if f.get_name() in member_names:
            return None
        container = scheduler.name_to_fused_node.get(f.get_name())
        if type(container) not in (SchedulerNode, FusedSchedulerNode):
            continue
        if any(f.get_name() in m.ancestors for m in members):
            return None
        pending.append((s, f))
    sides = [_alone(scheduler, a, cache), _alone(scheduler, b, cache)]
    min_programs = min(
        config.triton.schedule_tree_min_programs,
        max(sides[0].programs, sides[1].programs),
    )
    renames = {
        next(iter(f.read_writes.reads)).name: f.get_outputs()[0].get_name()
        for f in absorbed
    }
    why = ""
    if pending:
        restores = [_cancel_split(s) for s, _ in pending]  # type: ignore[arg-type]
        trial = dict(renames)
        for s, f in pending:
            trial[s.get_outputs()[0].get_name()] = f.get_outputs()[0].get_name()
        plan, why = _plan_with_split(scheduler, members, min_programs, trial)
        if plan is not None:
            why = _issue_declined(plan, sides, scheduler)
            if not why:
                return plan, absorbed + [f for _, f in pending]
        for r in restores:
            r()
        why = f"unsplit: {why}; split: "
    plan, why2 = _plan_with_split(scheduler, members, min_programs, renames)
    if plan is not None:
        why2 = _issue_declined(plan, sides, scheduler)
    if plan is None or why2:
        log.debug(
            "schedule_tree: %s + %s rejected: %s%s",
            a.get_name(),
            b.get_name(),
            why,
            why2,
        )
        return None
    return plan, absorbed


def _drop_from_container(
    scheduler: Scheduler, nodes: list[BaseSchedulerNode], f: SchedulerNode
) -> list[BaseSchedulerNode]:
    """Remove an absorbed finalize from the schedule; whatever the regular
    fuser had fused it with stays, as a smaller node."""
    container = scheduler.name_to_fused_node[f.get_name()]
    i = nodes.index(container)
    rest = [s for s in container.get_nodes() if s is not f]
    if not rest:
        return nodes[:i] + nodes[i + 1 :]
    node = rest[0] if len(rest) == 1 else FusedSchedulerNode(scheduler, rest)
    for s in rest:
        scheduler.name_to_fused_node[s.get_name()] = node
    scheduler.node_to_stream[node] = scheduler.get_node_stream(container)
    scheduler.node_to_mempool[node] = scheduler.node_to_mempool.get(container)
    return nodes[:i] + [node] + nodes[i + 1 :]


def fuse_post_pass(
    scheduler: Scheduler, nodes: list[BaseSchedulerNode]
) -> list[BaseSchedulerNode]:
    cache: dict[int, Side] = {}
    take_all = config.triton.schedule_tree_mode == "take_all"
    finalizes = {s: f for n in nodes for s in n.get_nodes() if (f := split_finalize(s))}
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
                    or (a.group == b.group and not take_all)
                    or not _shares_data(a, b)
                ):
                    continue
                if a.get_device() != b.get_device():
                    continue
                if scheduler.get_node_stream(a) != scheduler.get_node_stream(b):
                    continue
                if scheduler.node_to_mempool.get(a) != scheduler.node_to_mempool.get(b):
                    continue
                absorbable = OrderedSet(
                    f.get_name() for s in _members(a) if (f := finalizes.get(s))
                )
                if scheduler.will_fusion_create_cycle(a, b) or _has_intermediate(
                    scheduler, a, b, absorbable
                ):
                    continue
                result = try_fuse(scheduler, a, b, cache, finalizes)
                if result is None:
                    continue
                plan, absorbed = result
                node3 = ScheduleTreeFusedNode(
                    scheduler, _members(a) + _members(b), absorbed, plan
                )
                log.debug(
                    "schedule_tree: fused %s + %s:\n%s",
                    a.get_name(),
                    b.get_name(),
                    plan.kernel.show(),
                )
                nodes = [n for n in nodes if n is not a and n is not b]
                for f in absorbed:
                    if f not in _absorbed(a) and f not in _absorbed(b):
                        nodes = _drop_from_container(scheduler, nodes, f)
                scheduler.name_to_fused_node.update(
                    {n.get_name(): node3 for n in node3.get_nodes()}
                )
                scheduler.node_to_stream[node3] = scheduler.get_node_stream(a)
                scheduler.node_to_mempool[node3] = scheduler.node_to_mempool.get(a)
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
    snodes = list(node.members)
    chunked = node.plan.kernel.chunked_vars
    if chunked is not None:
        chunked = (chunked[0], _tune_chunk(node.scheduler, snodes, node.plan, backend))
        # the planner's codegen count: one per emitted mix-order kernel
        metrics.codegen_mix_order_reduction += 1
    # realization is a pure function of the tree; recompute it on the current bodies
    plan, why = plan_kernel(
        node.scheduler,
        snodes,
        node.plan.kernel.split,
        _grid_reduced_vars(node.plan),
        node.plan.min_programs,
        node.plan.renames,
        codegen=True,
        refined=node.plan.kernel.refined,
        chunked=chunked,
        held=node.plan.kernel.held,
    )
    if plan is None:
        raise AssertionError(f"schedule_tree: plan no longer valid at codegen: {why}")
    before, after = node.plan.emitter, plan.emitter
    same = before is not None and after is not None and str(before.p) == str(after.p)
    _emit(snodes, plan, backend, "tree_fused", idempotent=same)


def _tune_chunk(
    scheduler: Scheduler, snodes: list[BaseSchedulerNode], plan: Plan, backend: Any
) -> int:
    """The planner's split-size autotune (simd.py _codegen_mix_order_reduction)
    at emission, for a chunked plan: the chunk is not a decision the
    structure or legality sees, so the plan is re-made per candidate here,
    each benchmarked through TritonKernel's harness; a candidate that does
    not plan scores infinite."""
    chunk_vars, chunk = plan.kernel.chunked_vars  # type: ignore[misc]
    if (
        config.deterministic
        or config.triton.mix_order_reduction_split_size is not None
        or not (
            config.triton.mix_order_reduction_autotune_split_size
            or config.max_autotune
            or config.coordinate_descent_tuning
        )
    ):
        return chunk
    from ..codecache import PyCodeCache
    from ..runtime.coordinate_descent_tuner import CoordescTuner

    def bench(candidate: int) -> float:
        with config.patch(benchmark_kernel=True):
            cand, why = plan_or_decline(
                scheduler,
                snodes,
                plan.kernel.split,
                _grid_reduced_vars(plan),
                plan.min_programs,
                plan.renames,
                refined=plan.kernel.refined,
                chunked=(chunk_vars, candidate),
            )
        if cand is None:
            log.debug("schedule_tree: split size %d does not plan: %s", candidate, why)
            return float("inf")
        mod = PyCodeCache.load(
            cand.src.replace(str(Placeholder.KERNEL_NAME), "triton_")
        )
        ms, _ = backend.benchmark_codegened_module(mod)
        return ms

    return CoordescTuner.autotune_single_field(bench, chunk, 8)


def codegen_node_via_tree(
    scheduler: Scheduler, node: BaseSchedulerNode, backend: Any
) -> bool:
    """replace/take_all: emit a regular (fused) node through the tree, keeping
    its grouping. False means the caller falls back to the regular codegen."""
    from ..codegen.cuda_combined_scheduling import CUDACombinedScheduling

    if isinstance(backend, CUDACombinedScheduling):
        backend = backend._triton_scheduling
    # ops the mix-order reduction codegen already folded into another kernel
    snodes = [s for s in node.get_nodes() if s.get_name() not in scheduler.removed_ops]
    if not snodes:
        return True
    names = [s.get_name() for s in snodes]
    why = _ineligible(scheduler, node)
    plan = None
    if why is None:
        plan, why = plan_or_decline(
            scheduler, snodes, codegen=True, inductor_only=True, retile=True
        )
    if plan is not None and not any(m.startswith("retile:") for m in plan.kernel.moves):
        # a lone kernel whose own accesses carry x % C and x // C on one flat
        # var: the digit split x = C*a + b (the size default's algebra, seeded
        # from the member itself) gives the retile term the two atoms
        for split in _digit_splits(plan.kernel.members):
            cand, why2 = plan_or_decline(
                scheduler,
                snodes,
                split=split,
                refined=OrderedSet(split),
                codegen=True,
                inductor_only=True,
                retile=True,
            )
            if cand is not None and any(
                m.startswith("retile:") for m in cand.kernel.moves
            ):
                log.debug(
                    "schedule_tree: %s re-tiled through the digit split %s",
                    names,
                    split,
                )
                plan = cand
                break
            log.debug(
                "schedule_tree: %s digit split %s: %s",
                names,
                split,
                why2 or "no retile",
            )
            # the generalized realizer tiles the lane group (a stride-1 digit
            # and the reduce atom that continues its run) innermost; taken
            # when the roofline over the split's atoms says it pays
            gen, why3 = plan_or_decline(
                scheduler,
                snodes,
                split=split,
                refined=OrderedSet(split),
                codegen=True,
                inductor_only=False,
                generalized=True,
            )
            lane = _lane_atom(gen.kernel.members) if gen is not None else None
            if gen is not None and log.isEnabledFor(logging.DEBUG):
                for m in gen.kernel.members:
                    for acc in m.accesses:
                        log.debug(
                            "schedule_tree: lane vote %s %s contiguous %s bytes %s terms %s",
                            m.name,
                            acc.buf,
                            contiguous_atom(m, acc),
                            access_bytes(m, acc),
                            [
                                (str(t.var), str(t.lo), str(t.hi), str(t.stride))
                                for t in acc.terms
                            ],
                        )
            group = (
                _lane_group(gen.kernel.members, lane[0])
                if gen is not None and lane is not None
                else []
            )
            if gen is None or len(group) < 2:
                log.debug(
                    "schedule_tree: %s generalized on %s: %s (lane %s, group %s, dims %s)",
                    names,
                    split,
                    why3 or "no lane group",
                    lane,
                    group,
                    [(d.name, str(d.extent)) for d in gen.real.dims]
                    if gen is not None
                    else None,
                )
                continue
            gain, text = group_gain(gen, group)
            log.debug(
                "schedule_tree: %s %s; dims %s",
                names,
                text,
                [(d.name, str(d.extent)) for d in gen.real.dims],
            )
            if gain:
                gen.kernel.moves.append(f"retile:lane{'x'.join(group)}")
                plan = gen
                break
    if plan is None:
        shadow_log.append(ShadowRecord(names, "fallback", why or "no plan"))
        return False
    _emit(snodes, plan, backend)
    return True


def _digit_splits(members: list[Member]) -> list[dict[tuple[str, int], Any]]:
    """The digit splits a member's own accesses ask for: every
    ModularIndexing(v, d, m) (places d and d*m) and FloorDiv(v, d) (place d)
    on one of its vars, static and dividing the var's range, collected per var
    into one split at all its places (the finest: the lane may be a middle
    digit, as T5's size-8 head digit between 1024 and 8192)."""
    sv = V.graph.sizevars
    places: dict[tuple[str, int], OrderedSet[int]] = {}
    for m in members:
        for acc in m.accesses:
            for f in acc.index.atoms(ModularIndexing, FloorDiv):
                v = f.args[0]
                if v not in m.vars:
                    continue
                cands = []
                if isinstance(f, ModularIndexing):
                    d, mod = f.args[1], f.args[2]
                    if isinstance(d, (int, sympy.Integer)) and int(d) > 1:
                        cands.append(int(d))
                    if isinstance(d, (int, sympy.Integer)) and isinstance(
                        mod, (int, sympy.Integer)
                    ):
                        cands.append(int(d) * int(mod))
                elif isinstance(f.args[1], (int, sympy.Integer)):
                    cands.append(int(f.args[1]))
                r = sv.optimization_hint(m.ranges[v])
                for c in cands:
                    if 1 < c < r and r % c == 0:
                        key = (m.name, m.vars.index(v))
                        places.setdefault(key, OrderedSet()).add(c)
    return [{key: tuple(sorted(ps))} for key, ps in places.items()]


def _emit(
    snodes: list[BaseSchedulerNode],
    plan: Plan,
    backend: Any,
    status: str = "tree",
    idempotent: bool | None = None,
    free: bool = True,
) -> None:
    emitter = plan.emitter
    if emitter is None:
        raise AssertionError("schedule_tree: plan was not emitted")
    prog = emitter.p
    log.debug("schedule_tree program:\n%s", prog)
    kernel = emitter.k
    kernel.removed_buffers |= OrderedSet(plan.renames)
    # one generated kernel, as TritonKernel.__init__ counts it flag-off; the
    # planning-time kernels were discounted in plan_kernel
    metrics.generated_kernel_count += 1
    kernel_name = backend.define_kernel(plan.src, snodes, kernel)
    kernel.kernel_name = kernel_name
    shadow_log.append(
        _shadow_tree_record(snodes, plan, kernel_name, status, idempotent)
    )
    # a lowering-split partial renamed to its finalize's output is never
    # materialized; an unsplit member's output is allocated as usual and the
    # wrapper finalize rebinds it (the mix-order planner's wrapper)
    removed = OrderedSet(plan.renames)
    with V.set_kernel_handler(kernel):
        for snode in snodes:
            if not (snode.get_buffer_names() & removed):
                snode.mark_run()
    backend.codegen_comment(snodes, kernel_name)
    with V.graph.wrapper_code.kernel_profile_scope(kernel_name, snodes):
        emitter.call_kernel(kernel_name)
    if config.nan_asserts:
        kernel.codegen_nan_check()
    if config.warn_mix_layout:
        kernel.warn_mix_layout(kernel_name)
    V.graph.removed_buffers |= kernel.removed_buffers
    V.graph.inplaced_to_remove |= kernel.inplaced_to_remove
    if free:
        backend.free_buffers_in_scheduler()


def _grid_reduced_vars(plan: Plan) -> dict[str, sympy.Symbol]:
    """The plan's grid levels as plan_kernel takes them: member -> the var
    whose outermost atom is grid-reduced."""
    out = {}
    if plan.kernel.chunked is not None:
        return out  # the chunked-rows fact carries its own members
    for m in plan.kernel.members:
        for atom in m.grid_reduced:
            for v in m.reduce_vars + m.iter_vars:
                if atom in m.atoms_of(v):
                    out[m.name] = v
    return out


@dataclasses.dataclass
class ComboSeam:
    """What a combo sub-kernel's plan needs from its ComboKernel: the kernel
    whose shared KernelArgs and counters the Adapter joins, and the
    optimize_mask Inductor gives every sub-kernel (`not mixed_sizes`)."""

    kernel: TreeComboKernel
    optimize_mask: bool


def combo_via_tree(
    backend: Any,
    fusion_pns: list[BaseSchedulerNode],
    node_schedule_map: dict[Any, Any],
    enable_autotune: bool,
    mixed_sizes: bool,
    per_subkernel_blocks: bool,
    only_gen_src_code: bool,
) -> TreeComboKernel | None:
    """Stage 1 of COMBO_KERNELS.md, at SIMDScheduling._build_combo_kernel:
    Inductor's ComboKernel keeps the partition, dispatch, heuristics, meta
    and launch; the tree plans each sub-kernel as a program on the combo's
    shared args and the assembler takes the bodies. All or nothing per
    ComboKernel: any decline returns None under one fallback record and
    Inductor builds its own."""
    if config.triton.schedule_tree_mode == "additive":
        return None
    scheduler = fusion_pns[0].scheduler
    removed = getattr(scheduler, "removed_ops", ())
    names = [n.get_name() for pn in fusion_pns for n in pn.get_nodes()]
    count = metrics.generated_kernel_count

    def decline(why: str) -> None:
        # the ComboKernel below counted itself; Inductor's will count again
        metrics.generated_kernel_count = count
        # the pair stays the planner's: no tree spelling, whatever the inner reason
        shadow_log.append(ShadowRecord(names, "fallback", Decline(f"combo: {why}")))
        return None

    if config.triton.use_tensor_descriptor:
        return decline("the device TMA spelling stays with the planner")
    if per_subkernel_blocks:
        return decline(
            "per-subkernel blocks change the body (pid_cache, XBLOCK_k, noinline)"
        )
    kernel = TreeComboKernel(
        triton_kernel_cls=backend.kernel_type,
        enable_autotune=enable_autotune,
        mixed_sizes=mixed_sizes,
        per_subkernel_blocks=per_subkernel_blocks,
    )
    seam = ComboSeam(kernel, not mixed_sizes)
    plans: list[tuple[list[BaseSchedulerNode], Plan]] = []
    for pn in fusion_pns:
        snodes = [s for s in pn.get_nodes() if s.get_name() not in removed]
        if not snodes:
            continue
        why = _ineligible(scheduler, pn)
        if why is None:
            plan, why = plan_or_decline(
                scheduler, snodes, codegen=True, inductor_only=True, combo=seam
            )
        else:
            plan = None
        if plan is None:
            return decline(f"{pn.get_name()}: {why or 'no plan'}")
        plans.append((snodes, plan))
    progs = [plan.emitter.p for _, plan in plans if plan.emitter is not None]
    problems = verify_combo(progs)
    if problems:
        return decline(problems[0])
    for snodes, plan in plans:
        emitter = plan.emitter
        if emitter is None:
            raise AssertionError("schedule_tree: plan was not emitted")
        if not only_gen_src_code:
            with V.set_kernel_handler(emitter.k):
                for snode in snodes:
                    snode.mark_run()
        V.graph.removed_buffers |= emitter.k.removed_buffers
        V.graph.inplaced_to_remove |= emitter.k.inplaced_to_remove
    record = _shadow_tree_record(
        [s for ss, _ in plans for s in ss], plans[0][1], "", "tree"
    )
    kernel.record = record
    shadow_log.append(record)
    return kernel


__all__ = [
    "Plan",
    "ScheduleTreeFusedNode",
    "Decline",
    "kind_of",
    "ShadowRecord",
    "codegen_node_via_tree",
    "codegen_tree_node",
    "fuse_post_pass",
    "plan_kernel",
    "try_fuse",
]
