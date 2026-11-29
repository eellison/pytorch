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
import os
import re
import traceback
from typing import Any, TYPE_CHECKING

import sympy

from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols
from torch.utils._ordered_set import OrderedSet

from .. import config, ir, metrics
from ..scheduler import (
    BaseSchedulerNode,
    FusedSchedulerNode,
    MixOrderReduction,
    Scheduler,
    SchedulerNode,
)
from ..utils import Placeholder
from ..virtualized import V
from .loopir import verify_combo
from .lower import lower
from .realization import (
    inductor_shape_reason,
    Realization,
    realize_inductor,
    split_chunk,
    tensor_axes,
)
from .structure import contiguous_atom, Kernel, Member, splittable
from .triton_emit import Emitter, TreeComboKernel


if TYPE_CHECKING:
    from collections.abc import Callable

    from ..codegen.triton import TritonScheduling

log = logging.getLogger(__name__)
WINDOW = 4  # how far ahead in the schedule a partner may be


@dataclasses.dataclass
class Plan:
    kernel: Kernel
    real: Realization
    members: list[Member]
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
    # tree placement != Inductor's node schedule; None where undefined (the
    # generalized branch has no node schedule to compare with)
    placement_mismatch: bool | None = False
    tiling_mismatch: str | None = None  # tree-derived tiling != Inductor's: how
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
    opaque: int = 0  # accesses emitted as written (no digit spans)
    mutations: int = 0  # members writing a second name of a graph buffer's storage
    aliases: int = 0  # members writing a view of another buffer (a cat input)
    scatters: int = 0  # members writing through a gathered address
    rng: int = 0  # members drawing random numbers (ops.rand family)
    gathers: int = 0  # of which data-dependent (indirect) reads
    moves: list[str] = dataclasses.field(default_factory=list)  # Kernel.moves

    def __post_init__(self) -> None:
        if self.status == "fallback" and not self.kind:
            self.kind = decline_kind(self.why)


# Decline kinds, by the reason's text (every decline names itself; the
# table is the one place the names are read back). `unsupported`: no
# spelling in the tree yet (ops, reduction types, carries, store modes, node
# kinds, realizations); `illegal`: a proof the tree could not make (read
# maps, write density, unification, placement, mutation / alias / scatter
# rules, Inductor's loop structure); `internal`: a Python error in planning,
# lowering or emission (a bug: counted by `plan_or_decline`, never silent;
# the suites fail on one and the clean census gate requires none).
_UNSUPPORTED = re.compile(
    r"planner-owned|template epilogue|combo / foreach|^node type |not a triton gpu node"
    r"|not a ComputedBuffer|non-MemoryDep read|unbacked symbols|aliasing output \("
    r"|\bops\.|reduction type |per-step carry|cooperative reduction|mix-order reduction"
    r"|fixed config|multi-kernel|native matmul|kernel benchmark|kernel type "
    r"|store mode|split partial of|welford across tile and loop|data-dependent random offset"
    r"|reads reduction .* at other coordinates|recompute of .* produced no value"
    r"|masked body result is not its load|not Inductor-shaped|no feasible realization"
    r"|no grid dimension|no triton backend|a grid-reduced member|node schedule: "
    r"|ambiguous alias of "
    r"| param |partial output spec|tuple fold read outside|grid / .* inner dims"
    r"|unmasked store spans|^no plan$|several loop paths|\d+ grid atoms|PDL"
    r"|\d+ loop nests on distinct atoms|programs after the split move"
    r"|sibling tile levels under a blocked grid|reduce tiling .* cuts inside a level"
    r"|^mix-order: |chunked rows|chunked grid"
)
_ILLEGAL = re.compile(
    r"write index|nonlinear write|write does not depend|write depends on|write strides?"
    r"|write not dense|between the write's strides|writes .* \d+ times|a scatter of"
    r"|has no indexed read|an opaque write of|through its view"
    r"|through a gathered index|through an opaque index|reads .* nonlinearly"
    r"|non-static offset|negative offset|non-digit-aligned|not decomposable"
    r"|fits no write slot|reads .* past atom|another program's coordinate"
    r"|through a different digit|is not a write dim|non-separable|at another lane"
    r"|breakpoint propagation|non-divisible|conflicting sizes|two digits of"
    r"|does not reduce|grid-reduced by .* but not split|placed before its producer"
    r"|finalized after the kernel|share storage|is overwritten"
    r"|reads the old value|storage is written by|written by .* and "
    r"|grid \(.*\) != group|illegal on Inductor's loop structure|var split does not cut"
    r"|tiling boundaries did not settle|lowering-split member is not a split partial"
    r"|without a proven edge|no read map|bound .* on a grid-only var"
)


def decline_kind(why: str) -> str:
    if why.startswith("internal error"):
        return "internal"
    if _ILLEGAL.search(why):
        return "illegal"
    if _UNSUPPORTED.search(why):
        return "unsupported"
    return "unclassified"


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
        )
    return ShadowRecord(
        [s.get_name() for s in snodes],
        status,
        kernel_name=kernel_name,
        idempotent=idempotent,
        realizer=realizer,
        placement_mismatch=(
            None if ip is None or ip.generalized else bool(ip.placement_mismatch)
        ),
        tiling_mismatch=None if ip is None or ip.generalized else ip.tiling_mismatch,
        fingerprint=fingerprint,
        tree=plan.kernel.show(),
        program=plan.emitter.p,
        opaque=sum(a.opaque for m in plan.members for a in m.accesses),
        mutations=sum(bool(m.mutates) for m in plan.members),
        aliases=sum(bool(m.alias_of) for m in plan.members),
        scatters=sum(bool(m.scatters) for m in plan.members),
        rng=sum(
            1 for m in plan.members if m.body is not None and m.body.has_op("load_seed")
        ),
        gathers=sum(a.indirect for m in plan.members for a in m.accesses),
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
    is a plain same-type reduction into a fixed/flexible buffer."""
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
        or type(f.node.layout) not in (ir.FixedLayout, ir.FlexibleLayout)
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


def _why(
    reason: str,
    n_opaque: int,
    n_gathers: int = 0,
    n_rng: int = 0,
    n_alias: int = 0,
    n_scatter: int = 0,
) -> str:
    """Decline reason, tagged when the members hold opaque or gathered
    accesses, draw random numbers, write aliases or scatter, so the census
    can tell declines such a member may explain."""
    counts = {
        "opaque": n_opaque,
        "gathers": n_gathers,
        "rng": n_rng,
        "alias": n_alias,
        "scatter": n_scatter,
    }
    tags = [f"{k}={n}" for k, n in counts.items() if n]
    return f"{reason} [{', '.join(tags)}]" if tags else reason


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
            return None, f"{m.name}: {m.bad}"
    split = dict(split or {})
    refined = OrderedSet(refined or ())
    kernel = Kernel(members, split, grid_reduced, refined, chunked)
    # the size default's third arm: a candidate digit split at a reference
    # boundary, then unified again (REALIZER_SHAPES.md)
    for _ in range(4):
        if kernel.error or not kernel.wanted_split:
            break
        split.update(kernel.wanted_split)
        refined |= OrderedSet(kernel.wanted_split)
        kernel = Kernel(members, split, grid_reduced, refined, chunked)
    n_opaque = sum(a.opaque for m in members for a in m.accesses)
    n_gathers = sum(a.indirect for m in members for a in m.accesses)
    n_rng = sum(1 for m in members if m.body is not None and m.body.has_op("load_seed"))
    n_alias = sum(bool(m.alias_of) for m in members)
    n_scatter = sum(bool(m.scatters) for m in members)
    if kernel.error:
        return None, _why(kernel.error, n_opaque, n_gathers, n_rng, n_alias, n_scatter)
    renames = dict(renames or {})
    for m in members:
        if m.write_bufs & OrderedSet(renames) and not m.grid_reduced:
            return None, f"{m.name}: lowering-split member is not a split partial"
    count = metrics.generated_kernel_count
    try:
        with V.graph.set_current_device(snodes[0].get_device()):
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
                    )
                    if not isinstance(res, dict):
                        real = res
                        break
                    split.update(res)
                    kernel = Kernel(members, split, grid_reduced, refined, chunked)
                    if kernel.error:
                        return None, _why(
                            kernel.error, n_opaque, n_gathers, n_rng, n_alias
                        )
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
                    f"inductor realization: {why}",
                    n_opaque,
                    n_gathers,
                    n_rng,
                    n_alias,
                    n_scatter,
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
        return None, _why(str(e), n_opaque, n_gathers, n_rng, n_alias, n_scatter)
    finally:
        metrics.generated_kernel_count = count
    plan = Plan(kernel, real, members, min_programs, renames, emitter, src)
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
        return None, f"internal error: {type(e).__name__}: {e}{site}"


def _programs_alone(
    scheduler: Scheduler, node: BaseSchedulerNode, cache: dict[int, int]
) -> int:
    if id(node) not in cache:
        if isinstance(node, ScheduleTreeFusedNode):
            cache[id(node)] = node.plan.real.programs
        else:
            plan, _ = plan_or_decline(scheduler, _members(node))
            cache[id(node)] = plan.real.programs if plan else 1 << 30
    return cache[id(node)]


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
            atoms = OrderedSet(m.atoms_of(v)) if v in m.var_digits else OrderedSet()
            if not atoms & parallel_elsewhere:
                continue
            rows = sv.optimization_hint(m.ranges[v])
            chunk = split_chunk(rows, m.snode.get_device())
            while chunk > 16 and rows < min_programs * chunk:
                chunk //= 2
            if rows < 2 * chunk:
                continue
            levels = {
                o.name: u
                for o in members
                if o.is_reduction
                for u in o.reduce_vars
                if u in o.var_digits and atoms & OrderedSet(o.atoms_of(u))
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
        chunk = split_chunk(nrow, cols[0].snode.get_device())
        while chunk > 16 and nrow < min_programs * chunk:
            chunk //= 2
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
    if plan is not None and plan.real.programs >= min_programs:
        return plan, why
    short = plan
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
            return cand, why2
        why += f"; chunked {chunked[1]}: {why2 or f'{cand.real.programs} programs'}"
    for split, levels in _split_candidates(members, min_programs):
        cand, why2 = plan_or_decline(
            scheduler, snodes, split, levels, min_programs, renames
        )
        if cand is not None and cand.real.programs >= min_programs:
            return cand, why2
        why += f"; split {split}: {why2 or f'{cand.real.programs} programs'}"
    if short is not None:
        return (
            None,
            f"{short.real.programs} programs after the split move (< {min_programs}); {why}",
        )
    return None, why


def try_fuse(
    scheduler: Scheduler,
    a: BaseSchedulerNode,
    b: BaseSchedulerNode,
    cache: dict[int, int],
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
    min_programs = min(
        config.triton.schedule_tree_min_programs,
        max(_programs_alone(scheduler, a, cache), _programs_alone(scheduler, b, cache)),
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
            return plan, absorbed + [f for _, f in pending]
        for r in restores:
            r()
        why = f"unsplit: {why}; split: "
    plan, why2 = _plan_with_split(scheduler, members, min_programs, renames)
    if plan is None:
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
    cache: dict[int, int] = {}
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
        chunked=node.plan.kernel.chunked_vars,
    )
    if plan is None:
        raise AssertionError(f"schedule_tree: plan no longer valid at codegen: {why}")
    before, after = node.plan.emitter, plan.emitter
    same = before is not None and after is not None and str(before.p) == str(after.p)
    _emit(snodes, plan, backend, "tree_fused", idempotent=same)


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
        plan, why = plan_or_decline(scheduler, snodes, codegen=True, inductor_only=True)
    if plan is None:
        shadow_log.append(ShadowRecord(names, "fallback", why or "no plan"))
        return False
    _emit(snodes, plan, backend)
    return True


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


def codegen_mix_order_via_tree(
    backend: Any,
    node1: BaseSchedulerNode,
    node2_reductions: list[SchedulerNode],
    split_size: int,
    node2_epilogue: list[SchedulerNode] = (),  # type: ignore[assignment]
) -> bool:
    """Stage 1 of MIX_ORDER.md: the planner decided (FusedMixOrderReductions
    and its split size), the tree emits the kernel when its chunked-grid
    plan takes the pair (node2's lowering-split partials cancelled back to
    the unsplit reductions, their finalizes absorbed); otherwise the nodes
    are restored and the planner emits, under a named fallback record.
    node2's epilogue (pointwise consumers of the column sums) is the
    planner's own kernel after the tree's, recorded by name."""
    scheduler = node1.scheduler
    snodes: list[BaseSchedulerNode] = list(node1.get_nodes()) + list(node2_reductions)
    names = [s.get_name() for s in snodes]

    def decline(why: str) -> bool:
        shadow_log.append(ShadowRecord(names, "fallback", f"mix-order: {why}"))
        return False

    if (
        not config.deterministic
        and config.triton.mix_order_reduction_split_size is None
        and (
            config.triton.mix_order_reduction_autotune_split_size
            or config.max_autotune
            or config.coordinate_descent_tuning
        )
    ):
        return decline("split-size autotune stays with the planner")
    if config.triton.use_tensor_descriptor:
        return decline("the device TMA spelling stays with the planner")
    for node in [node1, *node2_reductions]:
        why = _ineligible(scheduler, node)
        if why is not None:
            return decline(why)
    renames: dict[str, str] = {}
    restores: list[Callable[[], None]] = []
    absorbed: list[SchedulerNode] = []

    def restore() -> None:
        for r in restores:
            r()

    for s in node2_reductions:
        if not MixOrderReduction.is_split_reduction(s):
            continue
        f = split_finalize(s)
        if f is None:
            restore()
            return decline(
                f"{s.get_name()}: split partial without an absorbable finalize"
            )
        renames[s.get_outputs()[0].get_name()] = f.get_outputs()[0].get_name()
        absorbed.append(f)
        restores.append(_cancel_split(s))
    members = [Member.from_scheduler_node(s) for s in snodes]
    cols = [m for m in members if m.snode in node2_reductions]
    # the chunked-rows fact (CHUNKED_ROWS.md): the column members' reduce
    # vars are the rows, chunked by the planner's split size
    chunked = ({m.name: list(m.reduce_vars) for m in cols}, split_size)
    plan, why = plan_kernel(
        scheduler,
        snodes,
        renames=renames,
        codegen=True,
        chunked_only=True,
        chunked=chunked,
    )
    if plan is None:
        restore()
        return decline(why)
    if plan.real.inductor.chunk != split_size:
        restore()
        return decline(f"chunk {plan.real.inductor.chunk} != split size {split_size}")
    for f in absorbed:
        scheduler.removed_ops.add(f.get_name())
    # the caller frees after node2's epilogue, as the planner does: the fused
    # node's last uses include the epilogue's reads of the column sums
    _emit(snodes, plan, backend, free=False)
    if node2_epilogue:
        epi = [n.get_name() for e in node2_epilogue for n in e.get_nodes()]
        shadow_log.append(
            ShadowRecord(
                epi, "fallback", "mix-order: node2's epilogue, the planner's kernel"
            )
        )
    return True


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
        shadow_log.append(ShadowRecord(names, "fallback", f"combo: {why}"))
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
    "ShadowRecord",
    "codegen_mix_order_via_tree",
    "codegen_node_via_tree",
    "codegen_tree_node",
    "fuse_post_pass",
    "plan_kernel",
    "try_fuse",
]
