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

import torch
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv

from .. import config, ir, metrics
from ..scheduler import (
    BaseSchedulerNode,
    FusedSchedulerNode,
    MixOrderReduction,
    NodeUser,
    Scheduler,
    SchedulerNode,
)
from ..utils import Placeholder, sympy_product
from ..virtualized import V
from . import cost
from .loopir import verify_combo
from .lower import lower
from .realization import (
    inductor_shape_reason,
    Realization,
    realize_inductor,
    tensor_axes,
    unconfigured,
)
from .structure import Kernel, Member, splittable
from .triton_emit import Emitter, TreeComboKernel


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import sympy

    from ..codegen.triton import TritonScheduling
    from .cost import KernelCost

log = logging.getLogger(__name__)
WINDOW = 4  # how far ahead in the schedule a partner may be


@dataclasses.dataclass
class Plan:
    kernel: Kernel
    real: Realization
    # lowering-split partial buffer -> its finalize's output, which the tree's
    # own finalize produces instead (the partial buffer is never materialized)
    renames: dict[str, str] = dataclasses.field(default_factory=dict)
    emitter: Emitter | None = None  # the planning emission, reused at codegen
    src: str = ""
    estimate: str = ""  # the fusion decision's decision text (post-pass plans)
    # MO2's node form: the lowering-split members re-split in the scheduler to
    # the chunk's parts, whose finalizes stay graph nodes (not absorbed)
    node_finalized: OrderedSet[str] = dataclasses.field(default_factory=OrderedSet)


@dataclasses.dataclass
class Realized:
    """A candidate through structure, legality and realization; what the
    hook estimates and the lowering takes."""

    kernel: Kernel
    real: Realization
    members: list[Member]
    backend: TritonScheduling | None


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
    estimate: str = ""  # the fusion decision's decision text, when the post-pass chose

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
        estimate=plan.estimate,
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
    saved = _node_state(snode)
    snode.cancel_reduction_split()
    return lambda: _restore_node_state(snode, saved)


def _two_stage(
    buf: ir.ComputedBuffer, parts: int
) -> tuple[
    ir.Reduction,
    ir.FixedLayout,
    Callable[[ir.ComputedBuffer], ir.Reduction],
    torch.dtype,
]:
    """The two stages of `buf`'s reduction split into `parts` chunks: the
    partial Reduction over `[parts, *ranges]` (fp32 for a half dtype; each
    program's partial one contiguous row; the chunk's tail masked by
    Inductor's own multilayer loader) with its layout, and a builder of the
    second stage (a plain reduction over `parts` with create_multilayer's
    dtypes and hint) over the buffer that holds the partials. A buffer
    already split by the lowering is split from its unsplit form."""
    red = buf.data
    if not isinstance(red, ir.Reduction):
        raise AssertionError(
            f"{buf.get_name()}: {type(red).__name__} is not a reduction"
        )
    if buf._original_inner_fn is not None:
        inner_fn = buf._original_inner_fn
        ranges, rranges = (
            list(buf._original_ranges),
            list(buf._original_reduction_ranges),
        )  # type: ignore[arg-type]
    else:
        inner_fn, ranges, rranges = (
            red.inner_fn,
            list(red.ranges),
            list(red.reduction_ranges),
        )
    device, rtype, dst_dtype = red.device, red.reduction_type, red.dtype
    numel = sympy_product(rranges)
    block = FloorDiv(numel + (parts - 1), parts)
    default = ir.Reduction.default_value(rtype, dst_dtype)
    wrapper = ir.Reduction._multilayer_wrap_loader(
        inner_fn, rranges, numel, parts, block, default
    )

    def partial_fn(index: Sequence[Any], rindex: Sequence[Any]) -> Any:
        # the partial's index is [part, *ranges]; the loader wants [*ranges, part]
        return wrapper([*index[1:], index[0]], rindex)

    inter_dtype = (
        torch.float32 if dst_dtype in (torch.float16, torch.bfloat16) else dst_dtype
    )
    partial = ir.Reduction(
        device=device,
        dtype=inter_dtype,
        inner_fn=partial_fn,
        ranges=[parts, *ranges],
        reduction_ranges=[block],
        reduction_type=rtype,
        src_dtype=red.src_dtype,
        reduction_hint=red.reduction_hint,
    )
    layout = ir.FixedLayout(device, inter_dtype, [parts, *ranges])
    hint = ir.Reduction._multilayer_second_step_hint(
        parts,
        V.graph.sizevars.optimization_hint(sympy_product(ranges)),
        red.reduction_hint,
    )

    def second(pbuf: ir.ComputedBuffer) -> ir.Reduction:
        loader = pbuf.make_loader()
        return ir.Reduction(
            device=device,
            dtype=dst_dtype,
            inner_fn=lambda index, rindex: loader([rindex[0], *index]),
            ranges=ranges,
            reduction_ranges=[parts],
            reduction_type=rtype,
            src_dtype=inter_dtype,
            reduction_hint=hint,
        )

    # the unsplit form stays on the buffer for a re-split with another `parts`
    buf._original_inner_fn, buf._original_ranges, buf._original_reduction_ranges = (
        inner_fn,
        ranges,
        rranges,
    )
    return partial, layout, second, inter_dtype


def _recompute(snode: SchedulerNode) -> None:
    buf = snode.node
    buf.get_default_sizes_body.clear_cache(buf)  # type: ignore[union-attr]
    snode._compute_attrs()
    snode.clear_read_writes_dependent_caches()


def split_reduction_in_scheduler(
    scheduler: Scheduler, snode: SchedulerNode, parts: int
) -> SchedulerNode:
    """MO2: split a reduction node's reduction into `parts` chunks in the
    scheduler, the inverse of cancel_reduction_split (MIXORDER_FP_PLAN.md
    section 5). A new partial buffer gets its own SchedulerNode, registered
    with the graph and the scheduler and placed before `snode`; `snode`'s own
    buffer becomes the second stage in place, the same name, layout and
    consumers. No new node kind: the finalize fuses by the scheduler's rules
    (siblings horizontally, their casts as epilogues). Returns the partial's
    node; the caller puts it in its node list before `snode`."""
    buf = snode.node
    if not isinstance(buf, ir.ComputedBuffer):
        raise AssertionError(f"{snode.get_name()}: not a ComputedBuffer")
    partial, layout, second, _ = _two_stage(buf, parts)
    pbuf = ir.ComputedBuffer(name=None, layout=layout, data=partial)
    pbuf.origins = OrderedSet(buf.origins)
    pbuf.origin_node = buf.origin_node
    name = V.graph.register_buffer(pbuf, set_name=True)
    V.graph.register_operation(pbuf)
    buf.data = second(pbuf)
    buf._split_size = None
    _recompute(snode)
    pnode = scheduler.create_scheduler_node(pbuf)
    if not isinstance(pnode, SchedulerNode):
        raise AssertionError(f"{name}: {type(pnode).__name__}")
    scheduler.name_to_node[pnode.get_name()] = pnode
    scheduler.name_to_fused_node[pnode.get_name()] = pnode
    out = pnode.outputs[0]
    out.users = [NodeUser(snode, can_inplace=False, is_weak=False)]
    scheduler.name_to_buf[name] = out
    pnode.ancestors = OrderedSet(snode.ancestors)
    pnode.min_order = pnode.max_order = snode.min_order
    for n in scheduler.nodes:
        if n is snode or snode.get_name() in n.ancestors:
            n.ancestors.add(pnode.get_name())
    scheduler.node_to_stream[pnode] = scheduler.get_node_stream(snode)
    scheduler.node_to_mempool[pnode] = scheduler.node_to_mempool.get(snode)
    return pnode


def resplit_lowering_pair(
    partial: SchedulerNode, finalize: SchedulerNode, parts: int
) -> Callable[[], None]:
    """MO2: a reduction the lowering split (its partial `partial`, its second
    stage `finalize`, as split_finalize pairs them) re-split into `parts`
    chunks in place: the partial's buffer becomes the `[parts, *ranges]`
    partial (its only consumer is the finalize), the finalize's buffer the
    second stage over it; names, consumers and the schedule unchanged.
    Returns the exact undo."""
    pbuf, fbuf = partial.node, finalize.node
    if not isinstance(pbuf, ir.ComputedBuffer) or not isinstance(
        fbuf, ir.ComputedBuffer
    ):
        raise AssertionError(
            f"{partial.get_name()} + {finalize.get_name()}: not ComputedBuffers"
        )
    saved = (pbuf.data, pbuf.layout, pbuf._split_size, fbuf.data)
    # the nodes' own state too: a partial restored by _cancel_split has the
    # unsplit body over the lowering-split buffer data
    states = [_node_state(partial), _node_state(finalize)]
    data, layout, second, _ = _two_stage(pbuf, parts)
    pbuf.data, pbuf.layout = data, layout
    pbuf._split_size = parts
    fbuf.data = second(pbuf)
    _recompute(partial)
    _recompute(finalize)

    def undo() -> None:
        pbuf.data, pbuf.layout, pbuf._split_size, fbuf.data = saved
        for snode, state in zip((partial, finalize), states):
            _restore_node_state(snode, state)

    return undo


def _node_state(snode: SchedulerNode) -> tuple[Any, ...]:
    return (
        snode._body,
        snode._sizes,
        snode.group,
        snode.read_writes,
        snode.unmet_dependencies,
    )


def _restore_node_state(snode: SchedulerNode, state: tuple[Any, ...]) -> None:
    snode._body, snode._sizes, snode.group = state[:3]
    snode.read_writes, snode.unmet_dependencies = state[3:]
    snode.clear_read_writes_dependent_caches()
    snode.node.get_default_sizes_body.clear_cache(snode.node)  # type: ignore[union-attr]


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


def realize_candidate(
    scheduler: Scheduler,
    snodes: list[BaseSchedulerNode],
    split: dict[tuple[str, int], Any] | None = None,
    grid_reduced: dict[str, sympy.Symbol] | None = None,
    refined: OrderedSet[tuple[str, int]] | None = None,
    chunked: tuple[dict[str, list[sympy.Symbol]], int] | None = None,
    inductor_only: bool = False,
    chunked_only: bool = False,
    combo_mask: bool | None = None,
) -> tuple[Realized | None, str]:
    """Structure -> legality -> realization, without a lowering: what the
    hook estimates. One realizer: an Inductor-shaped kernel takes Inductor's
    own realization (refining atoms its tiling splits), any other tree shape
    Inductor's rules per loop path (`realize_inductor`'s generalized branch).
    `inductor_only` (an Inductor-grouped node in replace mode) declines the
    generalized branch, so the node goes to Inductor's codegen; `chunked_only`
    (the mix-order planner's pair, stage 1) takes the chunked-grid plan or
    declines."""
    backend = _triton_backend(scheduler, snodes[0])
    members = [Member.from_scheduler_node(s) for s in snodes]
    for m in members:
        if m.bad:
            return None, Decline(f"{m.name}: {m.bad}")
    split = dict(split or {})
    refined = OrderedSet(refined or ())
    kernel = Kernel(members, split, grid_reduced, refined, chunked)
    # the size default's third arm: a candidate split split at a reference
    # boundary, then unified again (REALIZER_SHAPES.md)
    for _ in range(4):
        if kernel.error or not kernel.wanted_split:
            break
        split.update(kernel.wanted_split)
        refined |= OrderedSet(kernel.wanted_split)
        kernel = Kernel(members, split, grid_reduced, refined, chunked)
    if kernel.error:
        return None, _why(kernel.error, members, "illegal")
    if backend is None:
        return None, _why(
            "inductor realization: no triton backend", members, "unsupported"
        )
    device = snodes[0].get_device()
    if device is None:
        raise AssertionError(f"{snodes[0].get_name()}: no device")
    try:
        with V.graph.set_current_device(device):
            real: Realization | None = None
            for _ in range(4):
                res, why = realize_inductor(
                    kernel, snodes, backend, inductor_only, chunked_only, combo_mask
                )
                if not isinstance(res, dict):
                    real = res
                    break
                split.update(res)
                kernel = Kernel(members, split, grid_reduced, refined, chunked)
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
    except NotImplementedError as e:
        return None, _why(str(e), members, "unsupported")
    if real is None:
        return None, _why(f"inductor realization: {why}", members, "unsupported")
    return Realized(kernel, real, members, backend), ""


def plan_kernel(
    scheduler: Scheduler,
    snodes: list[BaseSchedulerNode],
    split: dict[tuple[str, int], Any] | None = None,
    grid_reduced: dict[str, sympy.Symbol] | None = None,
    renames: dict[str, str] | None = None,
    codegen: bool = False,
    inductor_only: bool = False,
    refined: OrderedSet[tuple[str, int]] | None = None,
    chunked_only: bool = False,
    chunked: tuple[dict[str, list[sympy.Symbol]], int] | None = None,
    combo: ComboSeam | None = None,
    realized: Realized | None = None,
) -> tuple[Plan | None, str]:
    """realize_candidate (unless `realized` is given) then lowering +
    emission (kept for codegen). `combo` (a ComboKernel sub-kernel, stage 1)
    realizes with Inductor's combo kwargs and emits the body alone onto the
    combo's shared args."""
    if realized is None:
        realized, why = realize_candidate(
            scheduler,
            snodes,
            split,
            grid_reduced,
            refined,
            chunked,
            inductor_only,
            chunked_only,
            None if combo is None else combo.optimize_mask,
        )
        if realized is None:
            return None, why
    kernel, real, members, backend = (
        realized.kernel,
        realized.real,
        realized.members,
        realized.backend,
    )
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
    plan = Plan(kernel, real, renames, emitter, src)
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
        return None, Decline(_internal_text(e), "internal")


def _cost_alone(
    scheduler: Scheduler, node: BaseSchedulerNode, cache: dict[int, Any]
) -> tuple[KernelCost | None, str]:
    """The estimate's inputs for a node as Inductor would emit it alone (a
    tree node: its plan), or the reason the tree cannot realize it."""
    if id(node) not in cache:
        if isinstance(node, ScheduleTreeFusedNode):
            k, r, why = node.plan.kernel, node.plan.real, ""
        else:
            rz, why = realize_or_decline(scheduler, _members(node))
            if rz is None:
                cache[id(node)] = (None, why)
                return cache[id(node)]
            k, r = rz.kernel, rz.real
        cache[id(node)] = (cost.kernel_cost(node.get_name(), k, r, scheduler), "")
    return cache[id(node)]


@dataclasses.dataclass
class Candidate:
    """One tree the move proposes: plain fusion, or `group` grid-reduced
    across the blocked atoms `rows` in `chunks` rows per program, spelled as
    the IR's `chunked` fact (the persistent realization) or as a split of the
    rows var with the chunk level grid-reduced (the looped one)."""

    kind: str  # "fuse" | "grid_reduce"
    group: tuple[str, ...] = ()
    rows: tuple[str, ...] = ()
    chunked: tuple[dict[str, list[sympy.Symbol]], int] | None = None
    split: dict[tuple[str, int], int] | None = None
    grid_reduced: dict[str, sympy.Symbol] | None = None

    @property
    def chunk(self) -> int:
        if self.chunked is not None:
            return self.chunked[1]
        return next(iter(self.split.values())) if self.split else 0

    def with_chunk(self, k: int) -> Candidate:
        chunked = (self.chunked[0], k) if self.chunked is not None else None
        split = dict.fromkeys(self.split, k) if self.split else None
        return dataclasses.replace(self, chunked=chunked, split=split)

    def __str__(self) -> str:
        if self.kind == "fuse":
            return "fuse"
        form = "chunked" if self.chunked is not None else "split"
        return f"grid_reduce {list(self.group)} across {list(self.rows)} ({form} {self.chunk})"


def propose(members: list[Member]) -> list[Candidate]:
    """The move's candidates on unified members (MIXORDER_FP_PLAN.md
    section 1): plain fusion, and for every set of splittable reductions
    over one atom set R that some other member is parallel along, R blocked
    across programs with those members grid-reduced (their partials
    finalized after the kernel), in both constructions the IR has: the
    `chunked` fact and, when one var spans R, the split of that var. The
    chunk is a placeholder the fusion decision replaces."""
    Kernel(members)  # unify, so atoms are comparable across members
    out = [Candidate("fuse")]
    groups: dict[tuple[str, ...], list[Member]] = {}
    for m in members:
        if m.is_reduction and m.snode is not None and splittable(m.rtype):
            groups.setdefault(tuple(m.reduced), []).append(m)
    for rows, group in groups.items():
        row_set = OrderedSet(rows)
        others = [m for m in members if m not in group]
        if not rows or not all(any(a in o.parallel for o in others) for a in rows):
            continue
        col_vars: dict[str, list[sympy.Symbol]] = {}
        for m in group:
            vs = [
                v
                for v in m.reduce_vars
                if v in m.var_splits and OrderedSet(m.atoms_of(v)) <= row_set
            ]
            if OrderedSet(a for v in vs for a in m.atoms_of(v)) != row_set:
                break
            col_vars[m.name] = vs
        else:
            k = CHUNKS[0]
            for construction in ("chunked", "split"):
                if construction == "chunked":
                    cand = Candidate(
                        "grid_reduce", tuple(col_vars), rows, (col_vars, k)
                    )
                else:
                    spanning = {
                        m.name: v
                        for m in group
                        for v in col_vars[m.name]
                        if OrderedSet(m.atoms_of(v)) == row_set
                    }
                    if len(spanning) != len(group):
                        continue
                    m0 = group[0]
                    split = {(m0.name, m0.vars.index(spanning[m0.name])): k}
                    cand = Candidate(
                        "grid_reduce", tuple(col_vars), rows, None, split, spanning
                    )
                out.append(cand)
    return out


def realize_or_decline(
    scheduler: Scheduler, snodes: list[BaseSchedulerNode], cand: Candidate | None = None
) -> tuple[Realized | None, str]:
    """realize_candidate for a candidate, a Python error a named `internal`
    decline (as plan_or_decline)."""
    try:
        if cand is None:
            return realize_candidate(scheduler, snodes)
        return realize_candidate(
            scheduler,
            snodes,
            cand.split,
            cand.grid_reduced,
            chunked=cand.chunked,
        )
    except Exception as e:
        names = [s.get_name() for s in snodes]
        log.warning("schedule_tree: internal error realizing %s", names, exc_info=True)
        return None, Decline(_internal_text(e), "internal")


def _internal_text(e: Exception) -> str:
    site = ""
    for frame in reversed(traceback.extract_tb(e.__traceback__)):
        if "schedule_tree" in frame.filename:
            site = f" @ {os.path.basename(frame.filename)}:{frame.lineno}"
            break
    return f"internal error: {type(e).__name__}: {e}{site}"


CHUNKS = (16, 32, 64, 128, 256)  # rows per program the move tries, smallest first


def select(
    scheduler: Scheduler,
    base: list[KernelCost],
    realized: list[tuple[Candidate, Realized]],
    device: torch.device,
) -> tuple[list[tuple[Candidate, Candidate, Realized, float]], str]:
    """The fusion decision (MIXORDER_FP_PLAN.md section 3; the profitability check and the feasibility guards): each realized candidate
    against the kernels it replaces (`base`: the sides as Inductor emits
    them and the split finalizes it absorbs) through `cost.decide`; a
    grid-reduce candidate takes the smallest chunk (the most programs) whose
    partials the saving carries. The taken candidates, largest net saving
    first, each with the candidate it was realized as, and the decision
    text."""
    dev = cost.device_constants(device)
    bytes_base, base_lines = cost.base_bytes(base, dev)
    scored: list[tuple[Candidate, Candidate, Realized, float]] = []
    notes = []
    chunks: tuple[int, ...] = CHUNKS
    if config.triton.mix_order_reduction_split_size is not None:
        chunks = (config.triton.mix_order_reduction_split_size,)
    bypass = (
        os.environ.get("ST_FUSION_DECISION_BYPASS") == "1"
    )  # the gate's forced mode
    for cand, rz in realized:
        if (gap := unconfigured(rz.real)) is not None:
            notes.append(f"{cand}: {gap}")
            continue
        kc = cost.kernel_cost(str(cand), rz.kernel, rz.real, scheduler)
        options = [kc]
        if cand.kind == "grid_reduce" and kc.rows:
            options = [kc.with_chunk(k) for k in chunks if kc.rows >= 2 * k] or [kc]
        # chunks ascending: the first whose partials the saving carries
        decisions = [(o, cost.fusion_decision(base, o, dev)) for o in options]
        option, decision = next(
            ((o, d) for o, d in decisions if d.profitable or bypass), decisions[0]
        )
        if not (decision.profitable or bypass):
            notes.append(f"{cand}: {decision.text}")
            continue
        chosen = cand.with_chunk(option.chunk) if option.chunk else cand
        notes.append(
            f"{chosen}: {'forced' if bypass and not decision.profitable else 'ok'} {decision.text}"
        )
        scored.append((chosen, cand, rz, -decision.net))
    scored.sort(key=lambda x: x[3])
    text = f"sides {bytes_base / 2**20:.1f} MB in {len(base)} kernels [{'; '.join(base_lines)}] vs {' | '.join(notes)}"
    return scored, text


def _take_node_form(
    scheduler: Scheduler,
    snodes: list[BaseSchedulerNode],
    cand: Candidate,
    rz: Realized,
    base: list[KernelCost],
    renames: dict[str, str],
    pending: dict[BaseSchedulerNode, SchedulerNode],
) -> tuple[Plan | None, str]:
    """MO2: a taken grid-reduce candidate as the node form. Its column
    members, lowering-split pairs restored to their unsplit form for this
    attempt, are re-split in place to the chunk's parts (the partial a
    `[parts, cols]` buffer, the finalize an ordinary node the regular fuser
    takes with its epilogue), and the kernel is the chunked plan over the
    row members and the partials (`Kernel.finalize['chunk'] == 'node'`).
    Limits: every column member is such a pair, the rows are static and a
    multiple of the chunk (the partial's loader has no tail); otherwise the
    wrapper form stands. Undone on any decline."""
    chunked = next(g for g in rz.real.grid if g.chunk is not None)
    extent = V.graph.sizevars.simplify(chunked.dim.extent)
    if not extent.is_number or int(extent) % cand.chunk:
        return None, f"node form: {extent} rows are not a multiple of {cand.chunk}"
    by = {s.get_name(): s for s in snodes}
    pairs = [(by[n], pending.get(by[n])) for n in cand.group]
    if any(f is None for _, f in pairs):
        return None, "node form: a column member is not a lowering-split pair"
    undos = [resplit_lowering_pair(s, f, int(extent) // cand.chunk) for s, f in pairs]  # type: ignore[arg-type]
    members = [Member.from_scheduler_node(s) for s in snodes]
    col_vars = {m.name: list(m.reduce_vars) for m in members if m.name in cand.group}
    node_cand = Candidate("grid_reduce", cand.group, cand.rows, (col_vars, cand.chunk))
    outs = OrderedSet(o.get_name() for s, _ in pairs for o in s.get_outputs())
    kept = {k: v for k, v in renames.items() if k not in outs}
    rz2, why = realize_or_decline(scheduler, snodes, node_cand)
    plan = None
    if rz2 is not None:
        device = snodes[0].get_device()
        kc = cost.kernel_cost(str(node_cand), rz2.kernel, rz2.real, scheduler)
        d = cost.fusion_decision(base, kc, cost.device_constants(device))  # type: ignore[arg-type]
        if d.profitable or os.environ.get("ST_FUSION_DECISION_BYPASS") == "1":
            plan, why = plan_or_decline(
                scheduler, snodes, renames=kept, chunked=node_cand.chunked, realized=rz2
            )
            if plan is not None:
                plan.estimate = f"node form: {d.text}"
                plan.node_finalized = OrderedSet(cand.group)
                return plan, ""
        else:
            why = d.text
    for undo in undos:
        undo()
    return None, f"node form: {why}"


def fuse_candidates(
    scheduler: Scheduler,
    snodes: list[BaseSchedulerNode],
    base: list[KernelCost],
    renames: dict[str, str],
    pending: dict[BaseSchedulerNode, SchedulerNode] | None = None,
) -> tuple[Plan | None, str]:
    """propose -> realize each candidate -> select -> lower the best that
    lowers. The decline carries every candidate's reason or the estimate.
    `pending` (a lowering-split member -> its finalize) lets a grid-reduce
    take be the node form (`_take_node_form`); the wrapper form otherwise."""
    members = [Member.from_scheduler_node(s) for s in snodes]
    for m in members:
        if m.bad:
            return None, Decline(f"{m.name}: {m.bad}")
    device = snodes[0].get_device()
    if device is None:
        raise AssertionError(f"{snodes[0].get_name()}: no device")
    realized: list[tuple[Candidate, Realized]] = []
    whys: list[str] = []
    for cand in propose(members):
        rz, why = realize_or_decline(scheduler, snodes, cand)
        if rz is None:
            whys.append(f"{cand}: {why}")
            if kind_of(why) == "internal":
                return None, Decline("; ".join(whys), "internal")
            continue
        realized.append((cand, rz))
    if not realized:
        return None, Decline("; ".join(whys), kind_of(whys and whys[0]))
    scored, text = select(scheduler, base, realized, device)
    if not scored:
        return None, Decline(f"estimate: {text}; {'; '.join(whys)}", "policy")
    for cand, realized_as, rz, _ in scored:
        if cand.chunk != realized_as.chunk:
            # the chunk was decided on another chunk's realization: realized
            # itself, it must still pass (its blocks, tile and amplification)
            rz, why = realize_or_decline(scheduler, snodes, cand)
            if rz is None:
                whys.append(f"{cand}: {why}")
                continue
            kc = cost.kernel_cost(str(cand), rz.kernel, rz.real, scheduler)
            d = cost.fusion_decision(base, kc, cost.device_constants(device))
            if not d.profitable and os.environ.get("ST_FUSION_DECISION_BYPASS") != "1":
                whys.append(f"{cand} realized: {d.text}")
                continue
        wrapper = os.environ.get("ST_WRAPPER_FINALIZE") == "1"  # the gate's control
        if cand.kind == "grid_reduce" and pending and not wrapper:
            plan, why = _take_node_form(
                scheduler, snodes, cand, rz, base, renames, pending
            )
            if plan is not None:
                plan.estimate = f"{text}; {plan.estimate}"
                return plan, ""
            whys.append(f"{cand}: {why}")
        plan, why = plan_or_decline(
            scheduler,
            snodes,
            cand.split,
            cand.grid_reduced,
            renames=renames,
            chunked=cand.chunked,
            realized=rz,
        )
        if plan is not None:
            plan.estimate = text
            return plan, ""
        whys.append(f"{cand}: {why}")
    return None, Decline("; ".join(whys), kind_of(whys and whys[0]))


def _dep_bytes(node: BaseSchedulerNode) -> tuple[dict[str, int], dict[str, int]]:
    """buffer -> bytes for a node's reads and its writes (hints)."""
    sv = V.graph.sizevars

    def size(name: str) -> int:
        try:
            return (
                sv.optimization_hint(V.graph.get_numel(name))
                * V.graph.get_dtype(name).itemsize
            )
        except KeyError:
            return 0

    reads = {d.name: size(d.name) for d in node.read_writes.reads}
    writes = {d.name: size(d.name) for d in node.read_writes.writes}
    return reads, writes


def try_fuse(
    scheduler: Scheduler,
    a: BaseSchedulerNode,
    b: BaseSchedulerNode,
    cache: dict[int, Any],
    finalizes: dict[BaseSchedulerNode, SchedulerNode] | None = None,
) -> tuple[Plan, list[SchedulerNode]] | None:
    """Plan a + b against the estimate of a and b as they are. Members that
    lowering split are first tried as their original unsplit reductions
    (their finalizes absorbed, the move re-splitting them); if that fails
    they are restored and tried as-is. A split partial never fuses with its
    own finalize."""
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
    # a pair whose saving bound (shared reads, intermediates, launches of
    # tiny sides) cannot reach the margin is not realized at all
    bound, smaller = cost.saving_bound(*_dep_bytes(a), *_dep_bytes(b))
    if bound < (cost.MARGIN - 1) * smaller:
        log.debug(
            "schedule_tree: %s + %s: saving bound %.1f MB below the margin",
            a.get_name(),
            b.get_name(),
            bound / 2**20,
        )
        return None
    # Inductor's choice, costed before any body changes: the two sides as
    # they are, then the finalizes the unsplit attempt would absorb
    base = [_cost_alone(scheduler, n, cache) for n in (a, b)]
    for _, f in pending:
        c, why = _cost_alone(scheduler, f, cache)
        if c is not None:
            # a consumer Inductor fuses into the finalize (a bf16 dw's cast)
            # outlives the eager finalize as a kernel of its own
            out = f.get_outputs()[0].get_name()
            buf = scheduler.name_to_buf.get(out)
            users = [] if buf is None else [u for u in buf.users if not u.is_weak]
            consumed = any(
                isinstance(u.node, (SchedulerNode, FusedSchedulerNode)) for u in users
            )
            c = dataclasses.replace(c, epilogue=consumed)
        base.append((c, why))
    costs = [c for c, _ in base if c is not None]
    if len(costs) < len(base):
        why = "; ".join(w for c, w in base if c is None)
        log.debug(
            "schedule_tree: %s + %s: no realization alone: %s",
            a.get_name(),
            b.get_name(),
            why,
        )
        return None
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
        plan, why = fuse_candidates(scheduler, members, costs, trial, dict(pending))
        if plan is not None:
            # a node-form member's finalize stays a graph node, and the pair
            # is no longer a lowering split the next round would restore
            for s, _ in pending:
                if s.get_name() in plan.node_finalized:
                    finalizes.pop(s, None)
            kept = plan.node_finalized
            return plan, absorbed + [f for s, f in pending if s.get_name() not in kept]
        for r in restores:
            r()
        why = f"unsplit: {why}; split: "
    plan, why2 = fuse_candidates(scheduler, members, costs[:2], renames)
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
    cache: dict[int, Any] = {}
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
        # the planner's codegen count: one per emitted mix-order kernel
        metrics.codegen_mix_order_reduction += 1
    # realization is a pure function of the tree; recompute it on the current bodies
    plan, why = plan_kernel(
        node.scheduler,
        snodes,
        node.plan.kernel.split,
        _grid_reduced_vars(node.plan),
        node.plan.renames,
        codegen=True,
        refined=node.plan.kernel.refined,
        chunked=chunked,
    )
    if plan is None:
        raise AssertionError(f"schedule_tree: plan no longer valid at codegen: {why}")
    plan.estimate = node.plan.estimate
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
    "Candidate",
    "Plan",
    "Realized",
    "ScheduleTreeFusedNode",
    "Decline",
    "kind_of",
    "ShadowRecord",
    "codegen_node_via_tree",
    "codegen_tree_node",
    "fuse_post_pass",
    "plan_kernel",
    "propose",
    "realize_candidate",
    "select",
    "try_fuse",
]
