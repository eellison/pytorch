"""Realization of a schedule tree: dims, index slots per atom, tails, blocks.

Three realizers, tried in this order by `realize_inductor`. A kernel Inductor could
have produced (one grid level, at most one reduction level, every member at
the root or under the whole reduction path) takes Inductor's own
realization: its node schedule, its tiling (`select_tiling`), its range
trees as dims, its persistent / looped and mask decisions, so the lowering
reproduces Inductor's kernel (`_realize_inductor_shaped`). The mix-order
shape (a reduction grid-reduced across programs with its pointwise rows in
a chunked grid loop) takes the planner's chunked-grid plan
(`_realize_chunked`). Everything else is realized by Inductor's rules per
loop path (`_realize_generalized_levels`): tile or seq per level, the grid
tiling from the paths' accesses, Inductor's thresholds for persistence and
blocks. Atoms map into dims as index slots (x0 = xindex % 128,
x1 = xindex // 128, `_slots`); a tiling boundary inside an atom is a split
seed the planner refines the atom with.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
import math
import os
from typing import Any, TYPE_CHECKING

import sympy

import torch
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import Max

from .. import config, ir
from ..codegen.simd import CantSplit, mix_order_split_size
from ..codegen.simd_kernel_features import (
    DisableReduction,
    EnableReduction,
    SIMDKernelFeatures,
)
from ..runtime.hints import DeviceProperties, get_warp_size, TRITON_MAX_BLOCK
from ..runtime.runtime_utils import next_power_of_2
from ..tiling_utils import analyze_memory_coalescing_for_nodes, analyze_normalized
from ..utils import expr_fits_within_32bit, prefix_is_reduction, sympy_product
from ..virtualized import V
from .configs import (
    candidates,
    ConfigInputs,
    lane_floor,
    live_estimate,
    MAX_GRID,
    Nest,
    persistent_fits,
    program_tile,
    SECTOR_LINE,
    step_live,
    store_floor_of,
)
from .loopir import Dim, GridDim, Index
from .retile import retile as retile_tiling
from .structure import (
    AtomLoop,
    Cmp,
    contiguous_atom,
    Kernel,
    Leaf,
    Loop,
    Member,
    min_strides,
    WHOLE,
)
from .tiling import normalized_read_writes, select_tiling, unguarded_split


log = logging.getLogger(__name__)


if TYPE_CHECKING:
    from ..codegen.triton import TritonScheduling


log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class LaneInfo:
    """A looped generalized kernel's lane: the stride-1 atom of its largest
    accesses, the block that spans it, the block's full-line floor, the
    element size of the access that made it the lane, and whether that
    access's row stride is a whole number of 32-byte sectors."""

    atom: str
    block: str
    floor: int
    elem_bytes: int
    aligned: bool
    # the lane's contiguity group, innermost first: the atoms whose run
    # continues the lane's (each next atom's stride is the product of the
    # extents before it), across the pointwise / reduction boundary
    group: tuple[str, ...] = ()


@dataclasses.dataclass
class InductorPlan:
    """What the emitter hands TritonKernel to be the kernel Inductor builds."""

    tiling: dict[str, sympy.Expr]
    kernel_kwargs: dict[str, Any]  # features, tiling_scores, overrides
    persistent: bool
    # the generalized branch (a tree shape Inductor has no node schedule for:
    # realized by Inductor's rules per level, see _realize_generalized)
    generalized: bool = False
    no_x_dim: bool = False  # scalar grid: Inductor's XBLOCK = 1 idiom
    # a generalized kernel's block floors (inductor_meta["min_blocks"]): the
    # chunked grid dim's chunk, the lane tree's full-line floor; empty for
    # Inductor-shaped kernels
    min_blocks: dict[str, int] = dataclasses.field(default_factory=dict)
    # the largest block a grid dim launches with, where that is under
    # Inductor's (`block_bound`): the tail mask is decided on it, the list
    # drops a config that does not divide it and the tuner refuses one
    # (launch.MAX_BLOCKS_KEY)
    max_blocks: dict[str, int] = dataclasses.field(default_factory=dict)
    # the kernel-level decisions the realization fingerprint records
    strict_rblock: int | None = None
    # a chunked grid kernel with an ordered sum over the program's rows: the
    # rows a step of the chunk loop holds (the launch list's one XBLOCK); the
    # pair tree over the chunk is log2(step) adds inside the step's tile and
    # log2(chunk / step) nested two-trip loops, one carry a level
    ordered_step: int | None = None
    # the carries that tree holds beyond one a sum (levels - 1 each)
    ordered_carries: int = 0
    cooperative: bool = False
    # a persistent generalized kernel: the largest tile one loop nest keeps
    # live (sibling nests are sequential), the one reduction hint Inductor's
    # persistent heuristics are given for the configs unioned into the list
    persistent_hint: int | None = None
    # TritonKernel.use_scalar_accumulators: every plain / online softmax
    # reduction of this looped kernel carries per step (reduced in the body,
    # a [.., 1] carry), not a full step tile collapsed after the loop
    scalar_accumulators: bool = False
    # the chunked-grid plan (Inductor's mix-order kernel): rows per program
    # of the chunked x dim (RSPLIT_SIZE); None otherwise
    chunk: int | None = None
    lane: LaneInfo | None = None  # a looped generalized kernel's lane tree
    # the lane tree's prefix (looped or tile): the last tensor axis (_layout)
    lane_prefix: str | None = None
    # the output lane (DIM1_TARGET.md): (block name, the store's contiguous
    # run in bytes per program, element bytes) of the block that extends a
    # store's run; the generator floors that block to a 128-byte line
    store_lane: tuple[str, int, int] | None = None
    # a looped generalized kernel's tile trees: prefix -> the block, a body
    # constant the Adapter writes (a tile is reduced in one tl.sum)
    tile_blocks: dict[str, int] = dataclasses.field(default_factory=dict)
    # a persistent kernel's tile trees of a symbolic extent: prefix -> the
    # block, a body constant the Adapter writes. The text is right only on a
    # call whose numel of each such tree is at most its block: a node's
    # second text (launch.TextChoice tests the call), never its only one
    tile_bounds: dict[str, int] = dataclasses.field(default_factory=dict)
    # ST_FORCE_FORM applied to this kernel: what was asked, the form it got
    # and the realization's own; None when the switch is unset
    forced_form: dict[str, Any] | None = None
    # the atom-loop form (Kernel.atom_loop): prefix -> the step a level of
    # small extent is walked in, a body constant like a tile block; the tree
    # is looped and no config names its block
    atom_steps: dict[str, int] = dataclasses.field(default_factory=dict)
    # a generalized reduction kernel's config inputs (configs.candidates)
    configs: ConfigInputs | None = None
    # a ComboKernel sub-kernel (stage 1 of COMBO_KERNELS.md): Inductor's combo
    # kwargs are in kernel_kwargs and the Adapter keeps the unit r tree
    combo: bool = False
    # a node no decision took (codegen_node_via_tree, a ComboKernel's
    # sub-kernel, the fuser's mix-order pair), emitted as Inductor's kernel:
    # its list is Inductor's and nothing of the tree's shapes it. Written
    # here once; every site that asks "whose list is this" reads it, none
    # tests the mode
    reemit: bool = False
    # the private atoms of the kernel's wide side pieces
    wide_side_pieces: tuple[str, ...] = dataclasses.field(default=(), repr=False)


@dataclasses.dataclass
class Realization:
    dims: list[Dim]
    indices: dict[str, Index]  # atom -> its index slot
    programs: int  # hint
    tails: dict[str, bool]  # dim name -> lanes past the extent exist (mask needed)
    inductor: InductorPlan
    grid: list[GridDim]  # the launch (Program.grid): the realizer's, copied
    looped: OrderedSet[Dim]  # the dims the lowering opens a Loop over
    index_dtype: torch.dtype = torch.int64  # an argreduce's lane index / accumulator
    # (member, atom) -> the member's own slot of a chunked dim, when it holds
    # the rows in another order than the kernel's flat order
    member_indices: dict[tuple[str, str], Index] = dataclasses.field(
        default_factory=dict
    )
    # a lone node's re-plan (a move's cut, the retile): the launch of
    # Inductor's own kernel for the same members; a collapse is relative to
    # it (the row softmax's normalize runs under the rows' programs in
    # Inductor's kernel too)
    baseline_programs: int | None = None
    # priced as Inductor emits the node alone (fusion._cost_alone): the list
    # is Inductor's, without the cells the tree lists on a take
    # (cost.larger_rblocks)
    alone: bool = False
    # `cost.kernel_costs`' memo: its key -> (the kernel priced, the costs)
    priced: dict[tuple[Any, ...], tuple[Any, list[Any]]] = dataclasses.field(
        default_factory=dict, init=False, repr=False, compare=False
    )


TILE_ELEMS = 2048  # Inductor's reduction configs size a tile about this large


def unconfigured(real: Realization) -> str | None:
    """A generalized realization the autotuner cannot run, by name: a pinned
    block on a one-program grid (check_config: numel == 1 => BLOCK == 1; the
    realizer caps every floor at its dim's extent, so this names a plan of
    another realizer's). The looped-tree arms this held (more looped trees
    than Inductor's configs name; a looped tree left too few lanes by the
    pinned blocks) are retired: the realization names every looped tree's
    block (configs.candidates: per-nest budgets, the lane floor)."""
    plan = real.inductor
    if math.prod(_hint(g.dim.extent) for g in real.grid) == 1:
        pinned = {k: int(b) for k, b in plan.min_blocks.items() if int(b) > 1}
        if pinned:
            return f"one program under pinned blocks {pinned}: not configured"
    if plan.configs is not None and not candidates(plan.configs):
        return "no candidate under the tile budget after its floors: not configured"
    return None


def launch_exceeds(hints: list[tuple[str, int]], pinned: dict[str, int]) -> str | None:
    """A grid dim no admissible block fits into the device's grid
    (configs.MAX_GRID blocks per launch axis): its extent hint over its
    widest block (the pinned chunk, else Inductor's TRITON_MAX_BLOCK, as
    Inductor's generators scale their blocks) is more programs than the
    axis holds. BB sum_sum_f0e3bbdfb32f: a held plan replicated the column
    sum along the pad members' column atoms, an x of 2.6e14, and Inductor's
    generator asserted on it inside the cost model (maxGridSize); the launch
    cannot exist, so the realization declines by name."""
    for prefix, hint in hints:
        block = pinned.get(prefix) or TRITON_MAX_BLOCK[prefix.upper()]
        programs = -(-hint // block)
        if programs > MAX_GRID[prefix]:
            return (
                f"{prefix} = {hint} is {programs} programs at block {block}, over"
                f" the device grid's {MAX_GRID[prefix]} along {prefix}"
            )
    return None


# the elements one warp covers per step in Inductor's config generators
# (num_warps = numel // 128: 32 lanes x 4 per thread): the smallest program
# of a wave, the unit a pointwise member's parallel extent is counted in
WAVE_LANES = 128


def structure_programs(kernel: Kernel) -> int | None:
    """The program count a kernel's structure fixes before any realization:
    the product of its grid atoms' extents (Realization.programs, the finest
    blocking); None for a chunked kernel, whose chunk the realization pins
    (its count is the realization's). The planner's collapse rule reads
    this first, so a collapsed pair is declined before the realizer's tiling
    and node schedules are built for every one of its candidates."""
    if kernel.chunked is not None:
        return None
    return math.prod(_hint(kernel.sizes[a]) for a in kernel.grid)


def collapsed(
    members: list[Member], sizes: dict[str, Any], programs: int, sms: int
) -> str | None:
    """The one collapse predicate (TODO.md 15): a launch under one program
    per SM while some member's own grid is a wave or more and each program
    holds more than one of the member's own programs. A member's own grid
    is this module's program count: one program per element of its parallel
    extent for a reduction (Realization.programs, Inductor's XBLOCK-1
    reduction launch: a row is a program whether the kernel loops it or
    tiles it), one per WAVE_LANES elements for a pointwise member
    (Inductor's warp-step). DistilBert's CE (32768 rows of online-softmax
    stats inside the NLL sum's 4 programs, 80x); the fuzzer's class 3 (a
    whole-tensor pointwise inside a scalar reduction's one program); Q5
    (4096 row sums as 64-row tiles under the grouped amax's 64 programs,
    0.35x). Pure and device-derived; the forced mode's bypass is the
    caller's policy (fusion.realize_candidate), so invariants.
    grid_not_collapsed can still report. `programs` is the finest blocking's
    count (every grid block 1): blocking only lowers the launch further, so
    a collapse at the finest blocking is one at any."""
    programs = max(1, programs)
    if programs >= sms:
        return None
    for m in members:
        par = _hint(sympy_product(sizes[a] for a in m.parallel))
        own = par if m.is_reduction else par // WAVE_LANES
        if own >= sms and own // programs >= 2:
            return (
                f"collapsed: {programs} programs on {sms} SMs, {m.name} parallel"
                f" over {par} ({own} programs of its own, {own // programs} per program)"
            )
    return None


def _hint(e: sympy.Expr) -> int:
    return V.graph.sizevars.optimization_hint(e)


def tile_block(n: sympy.Expr) -> int:
    """A tile's block: the power of two over its extent, or over the hint of a
    symbolic extent (a bounded tile, InductorPlan.tile_bounds)."""
    return next_power_of_2(int(n) if n.is_Integer else _hint(n))


# ---------------------------------------------------------------- Inductor's realization


def inductor_shape_reason(kernel: Kernel) -> str:
    return _inductor_shape(kernel)[1]


def _inductor_shape(kernel: Kernel) -> tuple[tuple[list[str], list[str]] | None, str]:
    if any(m.grid_reduced for m in kernel.members):
        return None, "a grid-reduced member"
    grid = OrderedSet(kernel.grid)
    paths = kernel.paths()
    red: list[str] | None = None
    first: str | None = None
    for m, path in paths:
        if m.is_reduction:
            if red is None:
                red, first = list(path), m.name
            if OrderedSet(m.reduced) != OrderedSet(red) or OrderedSet(
                path
            ) != OrderedSet(red):
                return (
                    None,
                    f"{m.name} reduces {list(m.reduced)} under {list(path)}, {first} {red}",
                )
    reds = OrderedSet(red or [])
    for m, path in paths:
        if OrderedSet(m.loop_atoms) - grid - reds:
            return (
                None,
                f"{m.name} loops over {sorted(OrderedSet(m.loop_atoms) - grid - reds)}, neither grid nor the reduce path {red}",
            )
        if not m.is_reduction:
            inside = OrderedSet(path) == reds and reds
            if OrderedSet(m.parallel) != (grid | reds if inside else grid):
                return (
                    None,
                    f"{m.name} is parallel over {list(m.parallel)}, not {'the grid and the reduce path' if inside else 'the grid'}",
                )
            if path and not inside:
                return (
                    None,
                    f"{m.name} sits under {list(path)}, not the reduce path {red}",
                )
    return (list(kernel.grid), list(red or [])), ""


def _inductor_tree(
    kernel: Kernel, node_schedule: list[Any], red: list[str]
) -> list[Any]:
    """Inductor's node schedule as a tree: one Loop(red...) per reduction
    loop (Disable/EnableReduction delimit them), outside nodes at the root."""
    by = kernel.by_name
    root: list[Any] = []
    leaves: list[Any] | None = None
    for entry in node_schedule:
        if entry is DisableReduction or entry is EnableReduction:
            leaves = None
            continue
        m = by[entry.get_name()]
        if red and OrderedSet(red) <= OrderedSet(m.loop_atoms):
            if leaves is None:
                loop = Loop(red[0])
                root.append(loop)
                tail = loop
                for a in red[1:]:
                    tail.children.append(Loop(a))
                    tail = tail.children[-1]
                leaves = tail.children
            leaves.append(Leaf(m))
        else:
            root.append(Leaf(m))
    return root


Slots = dict[str, tuple[str, sympy.Expr, sympy.Expr]]
Split = dict[tuple[str, int], sympy.Expr]  # (member, var position) -> place


def _slots(
    kernel: Kernel, atoms: list[str], trees: list[tuple[str, sympy.Expr]]
) -> tuple[Slots | None, Split | None]:
    """Fill `trees` ((prefix, numel), outer to inner) from the innermost atom:
    atom -> (prefix, divisor, length). A tree boundary inside an atom yields
    the split seed {(member, var): place} that refines it instead; (None,
    None) when the atoms do not fill the trees."""
    sv = V.graph.sizevars
    # the structure pass's comparator: a view's exact divisions (s//32 rows
    # of 32 under the view's guard) divide the flat numel 4096*s
    cmp = Cmp()
    out: Slots = {}
    i = len(atoms) - 1
    for prefix, numel in reversed(trees):
        need, divisor = sv.simplify(numel), sympy.S.One
        while not cmp.eq(need, 1):
            if i < 0:
                return None, None
            a, size = atoms[i], kernel.sizes[atoms[i]]
            rest = cmp.exact_div(need, size)
            if rest is not None:
                out[a] = (prefix, divisor, size)
                divisor, need, i = divisor * size, rest, i - 1
            elif cmp.divides(need, size):
                for m in kernel.members:
                    for v, ds in m.var_splits.items():
                        for p, _ in ds:
                            if m.split_atom[(v, p)] == a:
                                key = (m.name, m.vars.index(v))
                                return None, {key: sv.simplify(p * need)}
                return None, None
            else:
                return None, None
    return (out, None) if i < 0 else (None, None)


def _constant_mask(
    prefix: str,
    numel: sympy.Expr,
    is_reduction: bool,
    grid_dim: int | None,
    has_zdim: bool,
    persistent: bool,
    optimize_mask: bool,
    strict_rblock: int | None,
    combo: bool = False,
    bound: int | None = None,
) -> bool:
    """TritonKernel._has_constant_mask for a kernel without a fixed config,
    cooperative reduction or native matmul; `combo`: a ComboKernel sub-kernel
    skips the numel == 1 shortcut (is_combo_kernel). `bound`: the largest
    block the kernel lets this grid dim launch with (`block_bound`), in
    place of Inductor's largest block of the dim."""
    from ..codegen.triton import constant_mask, TritonKernel

    sv = V.graph.sizevars
    if not optimize_mask:
        return False
    if (
        not combo
        and sv.statically_known_equals(numel, 1)
        and not (is_reduction and persistent)
    ):
        return True
    if is_reduction and persistent:
        if strict_rblock is not None:
            max_block = strict_rblock
        else:
            max_block = TritonKernel._get_persistent_RBLOCK(numel)
        # a warp mapped along a reduction axis shorter than itself would load
        # out of bounds without the mask
        if max_block < get_warp_size(V.graph.get_current_device_or_throw()):
            return False
    else:
        max_block = bound or TRITON_MAX_BLOCK[prefix.upper()]
    return constant_mask(numel, max_block, grid_dim, has_zdim)


def block_bound(prefix: str, numel: sympy.Expr) -> int | None:
    """The largest XBLOCK a kernel the planner formed launches with, when no
    block that can launch passes the extent: a static power-of-two extent
    under Inductor's largest XBLOCK. Every list the tree declares stops x at
    the dim's size hint, a power of two at most the extent then divides it,
    and no lane lies past the extent: the kernel carries the bound
    (InductorPlan.max_blocks) and its text no x tail mask. A config named
    past the list (a lookup table's, a frozen one) is refused where it
    compiles (launch.TreeAutotuner), not a reason to keep the mask: the
    text does not depend on a table's state. None in batch-invariant mode,
    whose lists name blocks over the hint, and for a symbolic extent, which
    keeps its mask: nothing is asked of the shape env."""
    if prefix != "x" or not isinstance(numel, (int, sympy.Integer)):
        return None
    if config.batch_invariant:
        return None
    n = int(numel)
    return n if 1 < n < TRITON_MAX_BLOCK["X"] and n & (n - 1) == 0 else None


def _forced_form(
    snodes: list[Any], persistent: bool, flip: bool = False
) -> dict[str, Any] | None:
    """The probe switches, read only here and only when set; None when
    neither applies to this kernel. `flip` (Kernel.flip_form) asks this
    kernel what ST_FORCE_FORM=flip asks every kernel.

    ST_FORCE_FORM=FORM[:KERNEL]: the reduction form asked of this kernel
    beside the realization's own (`persistent`). FORM is persistent, looped
    or flip (the form the realization did not choose); KERNEL is a plan
    record's nodes joined by "+" in sorted order, every kernel when absent.
    The forced form skips the register budget, not legality: a form the
    kernel has no spelling for declines by name.

    ST_ATOM_LOOP=BOUND[:STEP[:ORDER]] (`atom_loop`): every generalized kernel
    takes the atom-loop form (structure.AtomLoop) where it applies and its
    own form where it does not. ORDER (tree, outer or inner) is a placement:
    plan_kernel builds the kernel with the form when it is not tree."""
    spec, atom = os.environ.get("ST_FORCE_FORM"), os.environ.get("ST_ATOM_LOOP")
    own, other = ("persistent", "looped") if persistent else ("looped", "persistent")
    forced: dict[str, Any] = {"asked": None, "form": own, "default": own}
    asked, _, name = (spec or "").partition(":")
    if spec and name in ("", "+".join(sorted(s.get_name() for s in snodes))):
        if asked not in ("persistent", "looped", "flip"):
            raise ValueError(f"ST_FORCE_FORM={spec}: persistent, looped or flip")
        forced.update(asked=asked, form=other if asked == "flip" else asked)
    if flip:
        forced.update(asked="flip", form=other)
    if atom:
        bound, step, order = (atom.split(":") + ["", ""])[:3]
        forced["atom_loop"] = form = AtomLoop(
            int(bound), int(step or 0), order or "tree"
        )
        if form.step & (form.step - 1):
            raise ValueError(f"ST_ATOM_LOOP={atom}: the step is a power of two")
        if form.order not in ("tree", "outer", "inner"):
            raise ValueError(f"ST_ATOM_LOOP={atom}: the order is tree, outer or inner")
    return forced if forced["asked"] or atom else None


def _forced_finalize() -> str | None:
    """ST_FORCE_FINALIZE=node|wrapper, a probe switch read only when set: the
    form the compile's grid-reduced finalizes are built in, None when unset.
    ST_WRAPPER_FINALIZE=1 is the old spelling of wrapper. `wrapper` is read
    where a candidate's form is chosen (fusion.finalize_form); `node` after
    the post-pass has committed its plans (fusion._force_node_finalize)."""
    asked = os.environ.get("ST_FORCE_FINALIZE")
    if not asked:
        return "wrapper" if os.environ.get("ST_WRAPPER_FINALIZE") == "1" else None
    if asked not in ("node", "wrapper"):
        raise ValueError(f"ST_FORCE_FINALIZE={asked}: node or wrapper")
    return asked


def _no_tile(
    sizes: dict[str, sympy.Expr], nests: list[Any], bounded: bool = False
) -> str | None:
    """Why the nests of a generalized kernel have no all-tile spelling, the
    register budget aside; None when they have one. `bounded`: a symbolic
    extent is tiled at a fixed block (InductorPlan.tile_bounds)."""
    if not config.triton.persistent_reductions:
        return "config.triton.persistent_reductions is off"
    for path, _, _ in nests:
        dynamic = [a for a in path if not sizes[a].is_Integer]
        if dynamic and not bounded:
            return f"{dynamic[0]} has no static extent to tile"
        block = math.prod(tile_block(sizes[a]) for a in path)
        if block > TRITON_MAX_BLOCK["R0_"]:
            return f"a tile of {block} elements is above TRITON_MAX_BLOCK"
    return None


def _unguarded_index_dtype(
    features: SIMDKernelFeatures, count: sympy.Expr, fits: Any
) -> torch.dtype:
    """Inductor's select_index_dtype over `count` and the same buffers, each
    size asked of `fits`; appends no guard."""
    names: OrderedSet[str] = OrderedSet()
    for node in features.indexing_scheduler_nodes():
        names.update(node.get_buffer_names())
        names.update(node.used_buffer_names())
    sizes = [count]
    for buf in map(V.graph.get_buffer, names):
        mutated = isinstance(buf, ir.MutationOutput) and not buf.has_tensor_output()
        outs = buf.get_mutation_buffers() if mutated else [buf]
        layouts = [b.get_layout() for b in outs if b.has_tensor_output()]
        sizes += [layout.storage_size() for layout in layouts]
    ok = config.assume_32bit_indexing or all(map(fits, sizes))
    overflows = not ok or features.any_index_expr_overflows_int32()
    return torch.int64 if overflows else torch.int32


class PlanningFeatures(SIMDKernelFeatures):
    """The features of a kernel planning builds to read and does not emit (a
    candidate's realization and its Adapter, precision._stock_loads'
    Inductor kernel). Inductor's select_index_dtype appends guards from its
    size checks; this one reads the same sizes (statically known, else the
    hint) and appends none, so a declined candidate leaves the guard set as
    it found it and a taken kernel's guards come from its emission, whose
    features are Inductor's (`emit`). Not Inductor's read under
    ShapeEnv.suppress_guards: guard_or_defer_runtime_assert is cached
    without that state, and the emission's check would be answered from the
    suppressed read, unguarded."""

    def select_index_dtype(self) -> torch.dtype:
        count = self.numel * self.reduction_numel
        return _unguarded_index_dtype(self, count, expr_fits_within_32bit)


class SiblingNestFeatures(SIMDKernelFeatures):
    """The features of a kernel of sibling nests under one grid, planned or
    emitted. The nests run one after another and no index spans two of them,
    so the index width is decided on the largest nest's count (`nest_numel`);
    reduction_numel stays the product over the nests, the tiling's and the
    configs' count. 32 bits only where every size is statically known to fit:
    a guard on the largest nest's count is one no Inductor kernel of the
    graph need have, so none is appended and an unproven kernel is 64-bit.
    A bounded tile (`bounded`: InductorPlan.tile_bounds) is the exception:
    every launch of it tests the call's sizes (launch.FITS_KEY), so it is
    32-bit where the hints fit, still without a guard, and its emission owes
    the test the bounds its index arithmetic stays in int32 under
    (triton_emit.Adapter.index_tested)."""

    def __init__(
        self,
        nodes: list[Any],
        numel: sympy.Expr,
        reduction_numel: sympy.Expr,
        nest_numel: sympy.Expr,
        bounded: bool = False,
    ) -> None:
        super().__init__(nodes, numel, reduction_numel)
        self.nest_numel = nest_numel
        self.bounded = bounded

    def _width(self, fits: Any) -> torch.dtype:
        return _unguarded_index_dtype(self, self.numel * self.nest_numel, fits)

    def index_tested(self) -> bool:
        """32 bits by the hints and by no proof: a bounded tile's width."""
        int_max = torch.iinfo(torch.int32).max
        known = V.graph.sizevars.statically_known_true
        if (
            not self.bounded
            or self._width(lambda e: known(e <= int_max)) == torch.int32
        ):
            return False
        return self._width(expr_fits_within_32bit) == torch.int32

    def select_index_dtype(self) -> torch.dtype:
        int_max = torch.iinfo(torch.int32).max
        known = V.graph.sizevars.statically_known_true
        if self.index_tested():
            return torch.int32
        return self._width(lambda e: known(e <= int_max))


def realize_inductor(
    kernel: Kernel,
    snodes: list[Any],
    backend: TritonScheduling,
    inductor_only: bool = True,
    chunked_only: bool = False,
    combo_mask: bool | None = None,
    retile: bool = False,
    generalized: bool = False,
    reemit: bool = False,
    emit: bool = False,
) -> tuple[Realization | Split | None, str]:
    """Inductor's realization of an Inductor-shaped kernel, or the split seed
    that refines an atom a tiling boundary falls inside, or (None, reason)
    when the tree does not emit this kernel as Inductor's. Any other tree
    shape, and (unless `inductor_only`: replace mode, where the kernel must
    be Inductor's) an Inductor-shaped kernel Inductor itself emits otherwise
    (cooperative, per-step carry, a fixed config, ...), takes Inductor's
    rules per loop path (`_realize_generalized`)."""
    if kernel.side_pieces:
        return _realize_generalized(kernel, snodes, chunked_only, generalized, emit)
    shape, _ = _inductor_shape(kernel)
    if shape is None or kernel.pieces or generalized or kernel.own_realizer:
        # a partitioned kernel's extents are the pieces', not the nodes' features
        # the single-node path's generalized candidate (a digit split's lane
        # group) votes its lane over the inputs too; a tree-shaped fused
        # kernel keeps the linked vote, and so does one marked own_realizer
        return _realize_generalized(kernel, snodes, chunked_only, generalized, emit)
    res, why = _realize_inductor_shaped(
        kernel, shape, snodes, backend, chunked_only, combo_mask, retile, reemit, emit
    )
    if res is None and not inductor_only:
        return _realize_generalized(kernel, snodes, chunked_only, emit=emit)
    return res, why


def _entry_order(dims: dict[str, Dim], slots: dict[str, Any]) -> dict[str, Index]:
    """Inductor's entry order: per range tree, innermost slot first."""
    indices: dict[str, Index] = {}
    for prefix in dims:
        for a, (p, divisor, length) in sorted(
            slots.items(), key=lambda kv: _hint(kv[1][1])
        ):
            if p == prefix:
                indices[a] = Index(a, dims[prefix], divisor, length)
    return indices


def _realize_inductor_shaped(
    kernel: Kernel,
    shape: tuple[list[str], list[str]],
    snodes: list[Any],
    backend: TritonScheduling,
    chunked_only: bool,
    combo_mask: bool | None = None,
    retile: bool = False,
    reemit: bool = False,
    emit: bool = False,
) -> tuple[Realization | Split | None, str]:
    """`combo_mask`: a ComboKernel sub-kernel, with the optimize_mask Inductor
    gives it (ComboKernel.create_triton_kernel's kwargs); None otherwise.
    `retile`: a lone node may take a 2-D tiling its own accesses pay for
    (retile.py) where Inductor's heuristic tiled it 1-D. `reemit`: a node no
    decision took, emitted as Inductor's kernel: Inductor's config list
    alone."""
    from ..codegen.simd import range_tree_layout
    from ..codegen.triton import TritonKernel

    sv = V.graph.sizevars
    grid, red = shape
    numel = sympy_product(kernel.sizes[a] for a in grid)
    rnumel = sympy_product(kernel.sizes[a] for a in red)
    _, (gnumel, grnumel) = max(snodes, key=lambda s: int(s.is_reduction())).group
    if not (
        sv.statically_known_equals(numel, gnumel)
        and sv.statically_known_equals(rnumel, grnumel)
    ):
        return None, f"grid ({numel}, {rnumel}) != group ({gnumel}, {grnumel})"
    try:
        node_schedule = backend.generate_node_schedule(snodes, numel, rnumel)
    except NotImplementedError as e:
        return None, f"node schedule: {e}"
    natural = kernel.root
    kernel.replan(kernel.grid, _inductor_tree(kernel, node_schedule, red))
    if kernel.error:
        why = kernel.error
        kernel.replan(kernel.grid, natural)
        return None, f"illegal on Inductor's loop structure: {why}"
    coalesce = None
    if config.triton.coalesce_tiling_analysis:
        try:
            with unguarded_split():
                coalesce = analyze_memory_coalescing_for_nodes(snodes)
        except (CantSplit, AssertionError) as e:
            # Inductor's analysis splits each node's ranges against the
            # candidate's group and asserts when a static split fails; its own
            # fuser does not offer it such pairs, the post-pass does
            return (
                None,
                f"tiling: Inductor's coalescing analysis fails on a static shape ({e})",
            )
    # the tiling is selected from the tree's normalized accesses
    if coalesce is None:
        args = (node_schedule, numel, rnumel, coalesce)
        with unguarded_split():
            tiling, scores = backend.get_tiling_and_scores(*args)
    else:
        ordered = [kernel.by_name[s.get_name()] for s in snodes]
        selected = select_tiling(
            kernel, grid, red, node_schedule, numel, rnumel, ordered
        )
        if selected is None:
            return None, "Inductor's var split does not cut at the atoms"
        (tiling, scores), _ = selected
    if retile:
        # the accesses over the tree's atoms (a digit split's two atoms are
        # two vars here where Inductor's normalized view has one flat var)
        nrw = normalized_read_writes(kernel, grid, red, per_atom=True)
        analysis = analyze_normalized(nrw) if nrw is not None else coalesce
        if analysis is None:
            try:
                with unguarded_split():
                    analysis = analyze_memory_coalescing_for_nodes(snodes)
            except (CantSplit, AssertionError):
                analysis = None
        if analysis is not None:
            ops = sum(
                1
                for sn in snodes
                for n in sn._body.get_nodes()
                if n.op == "call_method"
                and n.target
                not in (
                    "load",
                    "store",
                    "store_reduction",
                    "index_expr",
                    "get_index",
                    "constant",
                )
            )
            alt, note = retile_tiling(analysis, tiling, snodes[0].get_device(), ops)
            log.debug(
                "schedule_tree retile %s: %s", [s.get_name() for s in snodes], note
            )
            if alt is not None:
                tiling, scores = backend.create_tiling(*alt), None
                kernel.moves.append(f"retile:y{alt[0][0]}x{alt[0][1]}")
    features_type = SIMDKernelFeatures if emit else PlanningFeatures
    features = features_type(node_schedule, numel, rnumel, coalesce)
    # an ordered member's chunk is the one block the kernel pins on its one
    # reduce tree (features.strict_reduction_rblock raises on two)
    blocks = [r.strict_reduction_rblock for r in features.strict_reductions()]
    planned = sorted(OrderedSet(blocks))
    if len(planned) > 1:
        return None, f"strict reductions plan different steps {planned}"
    kwargs: dict[str, Any] = {"features": features, "tiling_scores": scores}
    kernel_type = backend.kernel_type
    kernel_type.apply_feature_required_overrides(features, kwargs)
    kwargs = V.choices.triton_kernel_kwargs(kernel_type, features, [tiling], kwargs)
    if combo_mask is not None:
        kwargs.update(
            pid_cache={"tl.program_id(0)": "pid_offset"},
            optimize_mask=combo_mask,
            is_combo_kernel=True,
        )
    if not issubclass(kernel_type, TritonKernel):
        return None, f"kernel type {kernel_type.__name__}"
    if kwargs.get("fixed_config"):
        return None, "fixed config"
    if config.triton.multi_kernel or config.multi_kernel_hints:
        return None, "multi-kernel"
    if kwargs.get("mix_order_reduction"):
        return None, "mix-order reduction"
    if config.triton.native_matmul:
        return None, "native matmul"
    if config.benchmark_kernel or config.triton.proton_profiling:
        return None, "kernel benchmark / profiling harness"
    # TritonKernel's own decisions, without constructing one
    inside = features.is_reduction()
    strict_rblock = None
    if sum(prefix_is_reduction(p) for p in tiling) == 1:
        strict_rblock = features.strict_reduction_rblock()
    cooperative = kwargs.get("override_cooperative_reduction")
    if cooperative is None and features.contains_op("scan"):
        cooperative = False  # TritonScheduling.create_kernel_choices
    if cooperative is None:
        cooperative = (
            inside
            and strict_rblock is None
            and V.choices.should_use_cooperative_reduction(
                V.graph.get_current_device_or_throw(), numel, rnumel
            )
        )
    if cooperative:
        return None, "cooperative reduction"
    persistent = kwargs.get("override_persistent_reduction")
    if persistent is None:
        persistent = inside and (
            (
                features.contains_op("sort")
                and TritonKernel.has_persistent_RBLOCK(rnumel)
            )
            or V.choices.should_use_persistent_reduction(
                features.with_tiling_scores(scores), False
            )
        )
    forced = _forced_form(snodes, persistent, kernel.flip_form) if inside else None
    tag = ""
    if forced is not None and forced["form"] != forced["default"]:
        tag = f"forced form {forced['form']}: "
        persistent = forced["form"] == "persistent"
        if persistent and not TritonKernel.has_persistent_RBLOCK(rnumel):
            return None, f"{tag}no static persistent RBLOCK for {rnumel}"
        # Inductor's persistent generator spells one block per reduce tree
        # (_get_nd_reduction_numels); its own rule never asks for one this
        # long, and a dynamic extent with a persistent block is within the bound
        reds = [(p, n) for p, n in tiling.items() if prefix_is_reduction(p)]
        for p, n in reds if persistent else ():
            block = next_power_of_2(int(n)) if n.is_Integer else 0
            if block > TRITON_MAX_BLOCK[p.upper()]:
                why = f"a block of {block} elements on {p} is above TRITON_MAX_BLOCK"
                return None, f"{tag}{why}"
        if not persistent and features.contains_op("sort"):
            return None, f"{tag}ops.sort reduces in one persistent block"
    scalar = False
    if inside and not persistent:
        # Inductor's strict loop carries a sum per step with a tree order
        # inside the step: the lowering gives that reduction a per-step carry
        # and its chunk Reduce the order (loopir.PairTree), whatever the
        # scalar-accumulator rule says for the kernel's other reductions
        from ..codegen.triton import scalar_accumulators

        n_red = sum(prefix_is_reduction(p) for p in tiling)
        scalar = scalar_accumulators(features, scores, n_red, False, False)
    numels = {p: sv.simplify(n) for p, n in tiling.items()}
    layout = range_tree_layout(numels, no_r_dim=not inside, no_x_dim=False)
    pw_trees = [(p, numels[p]) for p, _, _ in layout if not prefix_is_reduction(p)]
    r_trees = [(p, numels[p]) for p, _, _ in layout if prefix_is_reduction(p)]
    slots, split = _slots(kernel, grid, pw_trees)
    if slots is None:
        return split, f"tiling {tiling} does not fit the grid atoms"
    if red:
        r_slots, split = _slots(kernel, red, r_trees)
        if r_slots is None:
            return split, f"tiling {tiling} does not fit the reduce atoms"
        slots.update(r_slots)
    dims: dict[str, Dim] = {}
    tails: dict[str, bool] = {}
    looped: OrderedSet[Dim] = OrderedSet()
    max_blocks: dict[str, int] = {}
    # Inductor's own kernel (a re-emitted node, a combo sub-kernel) keeps
    # Inductor's mask
    own = not reemit and combo_mask is None
    for prefix, tensor_dim, grid_dim in layout:
        is_r = prefix_is_reduction(prefix)
        if is_r and not red:
            continue
        dims[prefix] = Dim(prefix, numels[prefix])
        if is_r and not persistent:
            looped.add(dims[prefix])
        bound = block_bound(prefix, numels[prefix]) if own else None
        if bound is not None:
            max_blocks[f"{prefix.upper()}BLOCK"] = bound
        tails[prefix] = not _constant_mask(
            prefix,
            numels[prefix],
            is_r,
            grid_dim,
            "z" in numels,
            persistent,
            kwargs.get("optimize_mask", True),
            strict_rblock,
            combo_mask is not None,
            bound,
        )
    indices = _entry_order(dims, slots)
    programs = math.prod(_hint(n) for _, n in pw_trees)
    if (over := launch_exceeds([(p, _hint(n)) for p, n in pw_trees], {})) is not None:
        return None, over
    kwargs.update(
        override_persistent_reduction=persistent,
        override_cooperative_reduction=False,
    )
    configs, store_lane = None, None
    if inside and red and not reemit:
        shaped = _inductor_shaped_configs(
            kernel, grid, red, pw_trees, r_trees, slots, persistent, programs
        )
        if shaped is not None:
            configs, store_lane = shaped
    plan = InductorPlan(
        tiling,
        kwargs,
        persistent,
        strict_rblock=strict_rblock,
        cooperative=bool(cooperative),
        scalar_accumulators=scalar,
        combo=combo_mask is not None,
        store_lane=store_lane,
        forced_form=forced,
        configs=configs,
        reemit=reemit,
        max_blocks=max_blocks,
    )
    grid = [GridDim(dims[p]) for _, p in sorted(_launch_axes(layout))]
    index_dtype = features.select_index_dtype()
    args = (list(dims.values()), indices, programs, tails, plan, grid, looped)
    real = Realization(*args, index_dtype)
    return real, ""


def _inductor_shaped_configs(
    kernel: Kernel,
    grid: list[str],
    red: list[str],
    pw_trees: list[tuple[str, sympy.Expr]],
    r_trees: list[tuple[str, sympy.Expr]],
    slots: Slots,
    persistent: bool,
    programs: int,
) -> tuple[ConfigInputs, tuple[str, int, int]] | None:
    """The structural candidates of an Inductor-shaped reduction kernel, for
    the one shape Inductor's generator has no term for: a store that runs
    across the kernel lane (the output lane, DIM1_TARGET.md: the dim1 mxfp8
    cast writes 32 fp8 rows per column, Inductor's blocks leave it at that,
    the floors make the [128 x 64] band). One nest over Inductor's reduce
    trees (a tile when persistent, a loop otherwise), the lane's floor on its
    tree. None when no store needs the floor: Inductor's own list stands,
    nothing to autotune over. A re-emitted node keeps Inductor's generator
    alone (the caller's `reemit` gate); for a decision's take, and any kernel
    in take_all, the decorator adds these to Inductor's list."""
    members = kernel.members
    lane = _lane_atom(members)
    lane_atom, lane_elem, _ = lane if lane is not None else (None, 0, True)
    roles_atom = dict.fromkeys(red, "tile" if persistent else "seq")
    store_lane = _store_run(
        members, kernel, lane_atom, roles_atom, OrderedSet(), grid, slots
    )
    store_floor = store_floor_of(store_lane)
    if store_lane is None or store_floor is None:
        return None
    lane_prefix = None
    if lane_atom is not None and lane_atom in slots and slots[lane_atom][1] == 1:
        lane_prefix = slots[lane_atom][0]
    rtypes = carried_rtypes(members)
    shared = loaded_tiles(members)
    r_hints = {p: next_power_of_2(_hint(n)) for p, n in r_trees}
    loops = () if persistent else tuple(p for p, _ in r_trees)
    floor, lane_grid = 1, None
    if lane_prefix is not None and lane_atom is not None:
        lf = lane_floor(_hint(kernel.sizes[lane_atom]), lane_elem)
        if not prefix_is_reduction(lane_prefix):
            lane_grid = (lane_prefix, lf)
        elif loops and loops[-1] == lane_prefix:
            floor = lf
    from .cost import device_constants

    device = V.graph.get_current_device_or_throw()
    inputs = ConfigInputs(
        grid=[(p, next_power_of_2(_hint(n)), None) for p, n in pw_trees],
        nests=[
            Nest(
                tile=math.prod(r_hints.values()) if persistent else 1,
                loops=loops,
                live=live_estimate(rtypes, shared) if persistent else step_live(rtypes),
                floor=floor,
            )
        ],
        hints={} if persistent else r_hints,
        lane=lane_grid,
        persistent=persistent,
        no_x_dim=False,
        programs=programs,
        sms=DeviceProperties.create(device).multi_processor_count,
        max_autotune=bool(config.max_autotune or config.max_autotune_pointwise),
        elem_bytes=lane_elem or 4,
        store_floor=store_floor,
        warp_outstanding_bytes=device_constants(device).k.warp_outstanding_bytes,
    )
    return inputs, store_lane


def _launch_axes(layout: list[Any]) -> list[tuple[int, str]]:
    """(launch axis, prefix) of the layout's grid trees: the realizer's launch."""
    return [(g, p) for p, _, g in layout if g is not None]


# ------------------------------------------- Inductor's rules on tree shapes


def tensor_axes(real: Realization) -> dict[str, int | None]:
    """Triton's tensor axis per dim name (None: a scalar grid dim), a function
    of the names: `_layout` (range_tree_layout per prefix) under the plan's
    scalar-grid idiom. The Emitter and the lowering's typing read this; the
    IR's Dim does not carry it."""
    plan = real.inductor
    numels = {d.name: d.extent for d in real.dims}
    no_x_dim = plan.generalized and plan.no_x_dim
    return {p: t for p, t, _ in _layout(numels, no_x_dim, plan.lane_prefix)}


def _layout(
    numels: dict[str, sympy.Expr], no_x_dim: bool, lane: str | None = None
) -> list[tuple[str, int | None, int | None]]:
    """range_tree_layout for any number of reduce prefixes: (prefix,
    tensor_dim, grid_dim) in range-tree order, pointwise tensor dims z, y, x
    (none when the grid is scalar) then the reduce trees, the lane tree last:
    Triton's blocked layout runs fastest along the last axis, so the
    contiguous tree sits there, as Inductor keeps its contiguous r last."""
    grid = [p for p in ("x", "y", "z") if p in numels]
    reds = [p for p in numels if prefix_is_reduction(p) and p != lane]
    if lane in numels and prefix_is_reduction(lane):
        reds.append(lane)
    tensor = ([] if no_x_dim else list(reversed(grid))) + reds
    return [
        (
            p,
            tensor.index(p) if p in tensor else None,
            grid.index(p) if p in grid else None,
        )
        for p in grid + reds
    ]


def _chunked_shape(
    kernel: Kernel,
) -> tuple[list[str], str, list[Member]] | None:
    """The chunked-rows shape, read off the kernel's own loops
    (CHUNKED_ROWS.md): the rows R are the chunked atoms, one other atom k;
    the column members (grid_reduced == R) reduce exactly R and are parallel
    along k, the other reductions (row stats) reduce exactly k and are
    parallel along R, pointwise members along R + k; every member sits under
    all of R and k. At most one grid atom p, which every member is parallel
    along. With the wrapper finalize p is a batch outside the rows: a
    program is one chunk of one element of p, a partial per (element, chunk,
    column), and the wrapper reduces the chunks of each element. With the
    node form R is one program's chunk and p the chunk index the column
    members' own [P, cols] buffers are indexed by.
    Returns (R, k, column members)."""
    if kernel.chunked is None or len(kernel.grid) > 1:
        return None
    rows, size = kernel.chunked
    if kernel.grid and kernel.finalize.get("chunk") != "node":
        # no chunk spans two elements of the batch: the chunk divides the rows
        # of one element, read off static sizes (no guard; the batch is free)
        each = V.graph.sizevars.simplify(sympy_product(kernel.sizes[a] for a in rows))
        if not each.is_number or int(each) % int(size):
            return None
    grid = OrderedSet(kernel.grid)
    others = [a for a in kernel.sizes if a not in rows and a not in grid]
    if len(others) != 1:
        return None
    k = others[0]
    paths = kernel.paths()
    full, row_set = OrderedSet([*rows, k]), OrderedSet(rows)
    if not paths or any(not (row_set <= OrderedSet(p) <= full) for _, p in paths):
        return None
    cols = []
    for m in kernel.members:
        par, red = OrderedSet(m.parallel) - grid, OrderedSet(m.reduced)
        if m.grid_reduced:
            if red != row_set or par != OrderedSet([k]):
                return None
            cols.append(m)
        elif m.is_reduction:
            if red != OrderedSet([k]) or par != row_set:
                return None
        elif not (row_set <= par <= full):
            # a pointwise along the rows only (a row stat's epilogue) is an
            # x-only statement of the chunk loop
            return None
    return (list(rows), k, cols) if cols else None


def _chunked_orders(
    kernel: Kernel,
    rows: list[str],
    cols: list[Member],
    chunk: int,
    nrow: sympy.Expr,
    ncol: sympy.Expr,
    node: bool,
) -> tuple[int | None, int | None] | None:
    """What the chunked kernel's ordered members ask of it (a member whose
    node promises a sum order, ir.Reduction.strict_reduction_rblock): (the
    persistent column block of the ordered row sums or None, the ordered
    column sums' count); None when a member's order is one the kernel's text
    does not spell. A row sum's order is one pair tree over the persistent
    column tile, so its chunk covers the columns and every ordered row sum
    names the same one. A column sum's is a pair tree over the program's
    rows: the node form (the program's partial is the member's own value),
    the chunk the member's (the tree is spelled across the steps of the
    chunk loop, Emitter.chunk_loop). The chunks are aligned from row 0, so a
    row count they do not divide leaves a short last one: its missing rows
    are steps under the row mask, which add the sum's identity
    (fusion.ragged_parts)."""
    sv = V.graph.sizevars
    row_blocks: OrderedSet[int] = OrderedSet()
    ordered_cols = 0
    for m in kernel.members:
        data = getattr(getattr(m.snode, "node", None), "data", None)
        block = data.strict_reduction_rblock if isinstance(data, ir.Reduction) else None
        if block is None:
            if m.snode is not None and m.snode.has_strict_reduction():
                return None
            continue
        dtypes = (torch.float32, torch.float64)
        if m.rtype != "sum" or data.src_dtype not in dtypes:
            return None
        if data.strict_reduction_multirow:
            return None
        if any(m is c for c in cols):
            if not node or int(block) != chunk:
                return None
            # the promised order is the member's own flat order of the rows
            if [*kernel.grid, *m.grid_reduced] != rows:
                return None
            ordered_cols += 1
        else:
            row_blocks.add(int(block))
    if len(row_blocks) > 1:
        return None
    row = next(iter(row_blocks), None)
    if row is not None and not sv.statically_known_geq(row, ncol):
        return None
    return row, ordered_cols


def _realize_chunked(
    kernel: Kernel,
    snodes: list[Any],
    rows: list[str],
    k: str,
    cols: list[Member],
    reemit: bool = False,
    emit: bool = False,
) -> tuple[Realization | None, str]:
    """The planner's mix-order kernel (simd.py _codegen_mix_order_reduction):
    one persistent kernel on (x = flat rows, r0_ = columns) whose programs
    own RSPLIT_SIZE consecutive flat rows and loop them in XBLOCK steps (the
    chunked grid dim; every row atom a div / mod slot of it, as Inductor's
    _split_iteration_ranges spells the node's row dims); the column sums
    carry per step and are finalized in the wrapper. The gates here are the
    spelling's own (sum / prod partials, an fp32 workspace, an ordered
    member's order one the text spells: _chunked_orders); the planner's size
    and contiguity gates are the policy's
    (fusion._chunk_candidate; the stage-1 hook's planner)."""
    from ..codegen.triton import TritonKernel

    sv = V.graph.sizevars
    sizes = kernel.sizes
    chunk, ncol = sympy.Integer(kernel.chunked[1]), sizes[k]  # type: ignore[index]
    # the grid atom is the outer digit of the flat rows: the node form's
    # chunk index, the wrapper form's batch
    node = kernel.finalize.get("chunk") == "node"
    rows = [*kernel.grid, *rows]
    padded = nrow = sv.simplify(sympy_product(sizes[a] for a in rows))
    if node:
        # a row count the chunk does not divide: the chunk index is a ceil,
        # so the atoms cover the padded rows and a member var over them holds
        # the count (the last program's missing rows are under the row mask)
        short = OrderedSet(
            m.ranges[v]
            for m in kernel.members
            for v in m.bounded
            if m.atoms_of(v) == rows
        )
        if len(short) > 1:
            return None, f"chunked grid: a short last chunk of {list(short)} rows"
        nrow = next(iter(short), nrow)
    for m in cols:
        if m.rtype not in ("sum", "prod"):
            return None, f"chunked grid: column reduction {m.rtype}"
        # the wrapper's partials are accumulated in an fp32 workspace; the
        # node form's in the member's own buffer, whatever its dtype
        if not node and any(
            V.graph.get_dtype(b) not in (torch.float16, torch.bfloat16, torch.float32)
            for b in m.write_bufs
        ):
            return None, f"chunked grid: {m.name} does not accumulate in fp32"
    numel, rnumel = nrow, ncol
    orders = _chunked_orders(kernel, rows, cols, int(chunk), nrow, rnumel, node)
    if orders is None:
        return None, "chunked grid: a strict member whose order the tree does not spell"
    row_block, ordered_cols = orders
    nodes = [m.snode for m in kernel.members]
    features = (SIMDKernelFeatures if emit else PlanningFeatures)(nodes, numel, rnumel)
    # the planner's features: a column partial is a pointwise node there
    # (partial_accumulate), so it is not a reduction node for the hint
    col_snodes = [m.snode for m in cols]
    all_reductions = features.reduction_nodes
    features.reduction_nodes = lambda: [  # type: ignore[method-assign]
        n for n in all_reductions() if n not in col_snodes
    ]
    tiling = {"x": numel, "r0_": rnumel}
    # the planner's kernel is persistent over the columns: a dynamic rnumel
    # has no persistent RBLOCK (apply_feature_required_overrides raises on
    # the override), so the chunked spelling declines by name and the split
    # form or the sides stand
    if not TritonKernel.has_persistent_RBLOCK(rnumel):
        return None, "chunked rows: dynamic columns have no persistent RBLOCK"
    forced = _forced_form(snodes, True, kernel.flip_form)
    if forced is not None and forced["form"] == "looped":
        return None, "forced form looped: chunked rows are persistent by construction"
    kwargs: dict[str, Any] = {
        "features": features,
        "tiling_scores": None,
        "mix_order_reduction": True,
        "override_persistent_reduction": True,
    }
    TritonKernel.apply_feature_required_overrides(features, kwargs)
    kwargs = V.choices.triton_kernel_kwargs(TritonKernel, features, [tiling], kwargs)
    optimize_mask = kwargs.get("optimize_mask", True)
    x = Dim("x", numel)
    r = Dim("r0_", rnumel)
    tails = {
        "x": not _constant_mask("x", numel, False, 0, False, True, optimize_mask, None),
        "r0_": not _constant_mask(
            "r0_", rnumel, True, None, False, True, optimize_mask, None
        ),
    }
    # the planner's chunk count, spelled its way in the wrapper
    # (`math.floor(15/16 + (1/16)*s0)`, not `(s0 + 15) // 16`)
    parts = sv.simplify((numel + chunk - 1) // chunk)
    # the dim's own entry first (a var spanning the rows is `x0 = xindex`);
    # one div / mod slot per row atom, outer to inner in flat order
    indices = {x.name: Index(x.name, x)}

    def slots(order: list[str], tag: str = "") -> dict[str, Index]:
        out, divisor = {}, sympy.S.One
        for a in reversed(order):
            out[a] = Index(a + tag, x, divisor, sizes[a])
            divisor = sv.simplify(divisor * sizes[a])
        return out

    indices.update(slots(rows))
    indices[k] = Index(k, r, 1, rnumel)
    plan = InductorPlan(
        tiling, kwargs, True, chunk=int(chunk), forced_form=forced, reemit=reemit
    )
    plan.strict_rblock = row_block
    if ordered_cols:
        # the row step is the free-order kernel's: every config of the
        # mix-order list runs apply_rsplit_size's one XBLOCK
        from .cost import rsplit_xblock

        rows_in, step = int(chunk), rsplit_xblock(int(chunk), _hint(rnumel))
        if step >= rows_in or rows_in & (rows_in - 1) or step & (step - 1):
            return (
                None,
                f"chunked grid: no pair tree over {rows_in} rows in steps of {step}",
            )
        plan.ordered_step = step
        plan.ordered_carries = ordered_cols * ((rows_in // step).bit_length() - 2)
    grid, looped = [GridDim(x, chunk)], OrderedSet([x])
    index_dtype = features.select_index_dtype()
    args = ([x, r], indices, _hint(parts), tails, plan, grid, looped, index_dtype)
    real = Realization(*args)
    # a column member holding the rows in its own order flattens them that
    # way (the planner's node2 entries are div / mod of its own var order)
    for m in cols:
        held = [*kernel.grid, *m.grid_reduced]
        if held != rows:
            made = sorted(kernel.producers(m).values())
            if made:
                # a value stored in this kernel is forwarded under the kernel's walk
                why = f"{m.name} reads {made} of this kernel in its own row order"
                return None, f"chunked rows: {why} {held}"
            if nrow != padded:
                # the row mask ends at nrow in the kernel's order; this walk
                # holds rows under nrow at the masked positions
                why = f"{m.name} walks {held}, the kernel {nrow} of {padded} rows"
                return None, f"chunked rows: {why}"
            for a, ix in slots(held, f"@{m.name}").items():
                real.member_indices[(m.name, a)] = ix
    return real, ""


def _realize_generalized(
    kernel: Kernel,
    snodes: list[Any],
    chunked_only: bool = False,
    lane_inputs: bool = False,
    emit: bool = False,
) -> tuple[Realization | Split | None, str]:
    """A chunked kernel (CHUNKED_ROWS.md) takes the chunked-grid plan or
    declines, never the per-level rules (which would read its grid-reduced
    rows as grid levels); any other tree shape takes Inductor's rules per
    level. `chunked_only` (the planner's pair, stage 1) requires the fact;
    that pair is a re-emitted node (InductorPlan.reemit)."""
    if kernel.side_pieces and (kernel.chunked is not None or kernel.split):
        return None, "partition: wide sides with a chunked realization"
    if kernel.chunked is not None:
        shape = _chunked_shape(kernel)
        if shape is None:
            atoms = {a: str(s) for a, s in kernel.sizes.items()}
            return (
                None,
                f"chunked rows: not the mix-order shape (atoms {atoms}, grid {kernel.grid}, rows {list(kernel.chunked[0])})",
            )
        return _realize_chunked(kernel, snodes, *shape, chunked_only, emit)
    if chunked_only:
        return None, "chunked grid: not a chunked kernel"
    return _realize_generalized_levels(kernel, snodes, lane_inputs, emit)


def _level_key(a: str, members: list[Member], extent: sympy.Expr) -> tuple[Any, ...]:
    """What a reduce level is, for the order of sibling levels: the accesses
    that touch it (per access: the member's reduction type and whether it
    reduces the level, write or read, the element size, the stride hint at
    the level, the access's constant offset hint (a slice's start), the
    buffer's numel hint), sorted, then the extent hint, larger first. No
    names: a buffer's name and an atom's name follow the graph's and the
    members' order."""
    touched: list[tuple[Any, ...]] = []
    cmp = Cmp()
    for m in members:
        for acc in m.accesses:
            if acc.opaque:
                continue
            for t in acc.terms:
                hi = t.hi if t.hi is not None else m.ranges[t.var]
                for p, _ in m.var_splits.get(t.var, []):
                    if m.split_atom[(t.var, p)] != a:
                        continue
                    if not (cmp.leq(t.lo, p) and cmp.lt(p, hi)):  # hi exclusive
                        continue
                    try:
                        size = V.graph.get_dtype(acc.buf).itemsize
                        numel = _hint(V.graph.get_numel(acc.buf))
                    except (KeyError, AttributeError):
                        size, numel = 0, 0
                    stride = _hint(
                        t.stride * cmp.div(p, t.lo)
                    )  # min_strides' stride at the level
                    touched.append(
                        (
                            str(m.rtype),
                            a in m.reduced,
                            acc.is_write,
                            size,
                            stride,
                            _hint(acc.const),
                            numel,
                        )
                    )
    return (tuple(sorted(touched)), -_hint(extent))


def _canonical_levels(
    levels: list[str],
    paths: list[list[str]],
    lo_atoms: Any,
    lead: list[str],
    members: list[Member],
    sizes: dict[str, sympy.Expr],
) -> list[str]:
    """The non-lane reduce levels in a member-order-free order: a level
    outside another in any nest comes before it (every path's precedence,
    a level may sit under different levels in two nests); among the levels
    whose outer levels are all placed, _level_key chooses, the first
    appearance breaking its last ties."""
    before: dict[str, OrderedSet[str]] = {a: OrderedSet() for a in levels}
    after: dict[str, OrderedSet[str]] = {a: OrderedSet() for a in levels}
    for path in paths:
        chain = [a for a in path if a not in lo_atoms and a not in lead]
        for i, a in enumerate(chain):
            before[a].update(chain[:i])
            after[a].update(chain[i + 1 :])
    own = {a: _level_key(a, members, sizes[a]) for a in levels}
    memo: dict[str, tuple[Any, ...]] = {}

    def key(a: str, seen: tuple[str, ...] = ()) -> tuple[Any, ...]:
        # a level's own descriptor, then its descendants' (two levels alike
        # in themselves differ by what sits under them); a level met again
        # on the way down (cyclic precedence) ends the descent
        if a in memo:
            return memo[a]
        if a in seen:
            return (own[a],)
        below = tuple(sorted(key(b, seen + (a,)) for b in after[a]))
        memo[a] = (own[a], below)
        return memo[a]

    out: list[str] = []
    left = list(levels)
    while left:
        ready = [a for a in left if before[a] <= OrderedSet(out)]
        # cyclic precedence (a level under different levels in two nests,
        # the other way round in another): no level is ready; the key
        # chooses among all of them, which no member order can change
        a = min(ready or left, key=lambda a: (key(a), levels.index(a)))
        out.append(a)
        left.remove(a)
    return out


def _atom_loop_steps(
    form: AtomLoop,
    levels: list[str],
    placed: list[tuple[Member, list[str]]],
    lo_atoms: OrderedSet[str],
    sizes: dict[str, sympy.Expr],
) -> dict[str, int]:
    """level -> the step the atom-loop form walks it in: a level whose
    constant extent n is not a power of two (as a tile it has padded lanes)
    and is at most `form.bound`, a tile or a loop of config blocks (the walk
    pins its block). The step is `form.step` where it is below n, or the
    largest power of two dividing n (every trip full; another step masks its
    last trip). A level some member stores along inside a level it reduces
    keeps its role: as a loop it declines ("must be a tile for it")."""
    steps: dict[str, int] = {}
    for a in levels:
        if not form.walks(sizes[a]):
            continue
        n = int(sizes[a])
        carried_across = False
        for m, mpath in placed:
            inner = [b for b in mpath if b not in lo_atoms]
            if a in inner and a in m.parallel:
                carried_across |= any(o in m.reduced for o in inner[: inner.index(a)])
        step = form.step or (n & -n)
        if not carried_across and step < n:
            steps[a] = step
    return steps


def _role_order(
    levels: list[str], placed: list[tuple[Member, list[str]]], lo_atoms: Any
) -> list[str]:
    """The order the reduce levels take the register budget in: `levels`
    (the lane first, then outer to inner), with the levels some member
    iterates under a level it reduces in the program moved to the front.
    Such a level must be a tile for that member (its carry cannot span a
    loop), so it is decided before the levels that may loop."""
    carried = OrderedSet(
        [
            b
            for m, path in placed
            for i, a in enumerate(path)
            if a in m.reduced and a not in lo_atoms
            for b in path[i + 1 :]
            if b in m.parallel and b not in lo_atoms
        ]
    )
    return sorted(levels, key=lambda a: a not in carried)


def _level_roles(
    levels: list[str],
    nests: list[tuple[list[str], int, int]],
    lane_atom: str | None,
    grid_floor: int,
    sizes: dict[str, sympy.Expr],
) -> dict[str, str]:
    """Tile or seq per reduce level, decided in `levels` order (_role_order)
    from the final roles of the levels decided before it: a level is a tile
    iff, in every nest (path, nest live, chunk) holding it, the program's
    state (the chunk, the tiles already decided on that path, its own
    extent, times the nest's live values: program_tile, the one arithmetic
    every budget reads) fits the register budget. The order the nests are
    visited in does not enter, and a sibling path's tile does not multiply
    in: it is a separate tensor in the emitted kernel (every value keeps the
    shape of the dims it spans)."""
    roles: dict[str, str] = {}
    for a in levels:
        extent = sizes[a]
        tile = config.triton.persistent_reductions and extent.is_Integer
        for path, nest_live, chunk in nests:
            if not tile or a not in path:
                continue
            own = {
                b: next_power_of_2(int(sizes[b]))
                for b in path
                if b != a and roles.get(b) == "tile"
            }
            tile = persistent_fits(
                program_tile(
                    grid_floor * chunk, own, {a: next_power_of_2(int(extent))}
                ),
                nest_live,
            )
        roles[a] = "tile" if tile else "seq"
    return roles


def _placement_paths(kernel: Kernel) -> list[tuple[Member, list[str]]]:
    """Access views for realization; the logical members stay unchanged."""
    placed: list[tuple[Member, list[str]]] = []

    def walk(children: list[Any], path: list[str]) -> None:
        for child in children:
            if isinstance(child, Loop):
                walk(child.children, [*path, child.atom])
                continue
            m, piece = child.member, child.piece
            if m.name in kernel.side_pieces:
                m = copy.copy(m)
                spec = next(iter(m.partition.values()))
                index = spec.main if piece is None else piece.index
                m.accesses = [a for a in m.accesses if a.piece in (None, index)]
                if piece is not None:
                    m.accesses = [a for a in m.accesses if a.piece == index]
                    box = m.accesses[0].ranges
                    if box is None:
                        raise AssertionError("expected a wide side access box")
                    m.ranges = dict(box)
                    m.accesses = [
                        dataclasses.replace(a, ranges=None) for a in m.accesses
                    ]
                    old = m.atoms_of(piece.var)
                    m.var_splits = {
                        **m.var_splits,
                        piece.var: [(sympy.S.One, m.ranges[piece.var])],
                    }
                    m.split_atom = {
                        k: a for k, a in m.split_atom.items() if k[0] != piece.var
                    }
                    m.split_atom[(piece.var, sympy.S.One)] = piece.atom
                    m.parallel = [a for a in m.parallel if a not in old] + [piece.atom]
                m.read_bufs = OrderedSet(a.buf for a in m.accesses if not a.is_write)
            placed.append((m, path))

    walk(kernel.root, [])
    return placed


def _undecided(
    selected: Any, grid: list[str], sizes: sympy.Expr, members: list[Member]
) -> bool:
    """Inductor's selection had nothing to go on for a fused node of a
    symbolic size: the members' splits fell back to one var over the grid
    atoms and no tiling coalesces anything, so its flat default is not a
    choice. The static spelling gets no selection for the same node and
    takes one tree per grid atom; both grids are legal (a preference)."""
    (_, scores), norm = selected
    if len(members) < 2 or len(grid) < 2 or not sizes.free_symbols:
        return False
    return len(norm.index_vars) == 1 and all(v == 0 for v in (scores or {}).values())


def _realize_generalized_levels(
    kernel: Kernel, snodes: list[Any], lane_inputs: bool = False, emit: bool = False
) -> tuple[Realization | Split | None, str]:
    """A kernel Inductor has no node schedule for (sibling loops, a
    grid-reduced level, a member reducing part of a loop path, no grid
    atom), realized by the tree's own rules (ONE_REALIZER.md, stages A and B;
    agent_space/CONFIG_DESIGN.md):

    - the grid tiling once, from the union of every path's accesses
      (`select_tiling` on pointwise = the grid atoms, reduce = the union of
      the paths' atoms; Inductor sums its access scores over the kernel); a
      tiling boundary inside a grid atom is the split seed the caller refines
      with, as for Inductor-shaped kernels; when Inductor's split does not cut
      at the atoms, one tree per grid atom, x the stride-1 one;
    - one reduce tree per level of a path (the tree's loops are the
      structure: a member may reduce one level and be parallel along another,
      which a merged tree could not express); the lane tree (the stride-1
      atom of the largest accesses) is r0_, the others follow in path order,
      the outer level of a path first; at most four (TritonSymbols names
      four reduction prefixes);
    - tile or seq per reduce tree, outer to inner along its path: a tree is
      a tile iff its extent is static and the nest's per-program state (the
      lane rows a grid program holds, the tiles so far, the extent, the live
      values per element) fits REGS_PER_THREAD (persistent_fits); a seq tree adds
      nothing to the state;
    - a single grid dim is scalar (Inductor's XBLOCK = 1 idiom) when some
      tree is a tile and the grid atom is not the lane; `kernel.x_kept`
      (a candidate form, legal only here) keeps x instead: a program holds
      XBLOCK rows of the grid atom (every tile value gets x as its leading
      dim) and XBLOCK is the config list's; no grid atom is x with numel 1
      and one program;
    - dims and tails from range_tree_layout and TritonKernel's constant-mask
      rule; a looped kernel's tile blocks are body constants, its lane tree
      keeps a full-line floor (inductor_meta["min_blocks"]), and the configs
      are the realization's (`configs.candidates`, InductorPlan.configs)."""
    sv = V.graph.sizevars
    members = kernel.members
    placed = kernel.paths()
    private = OrderedSet(p.atom for ps in kernel.side_pieces.values() for p in ps)
    if private:
        placed = _placement_paths(kernel)
        members = [m for m, _ in placed]
    nests: dict[tuple[str, ...], None] = {}
    for _, path in placed:
        nests.setdefault(tuple(path), None)
    # a path that is a prefix of another is the same loop nest, entered at an
    # outer level; the nests are the maximal paths, in placement order
    paths = [
        list(p)
        for p in nests
        if not any(len(q) > len(p) and q[: len(p)] == p for q in nests)
    ]
    strides = min_strides(members)
    big = sympy.Integer(1 << 62)
    grid = sorted(kernel.grid, key=lambda a: _hint(strides.get(a, big)))
    if len(grid) > 3:
        return None, f"{len(grid)} grid atoms"
    union: list[str] = []
    for path in paths:
        union += [a for a in path if a not in union]
    # the split move's (hi, lo): one chunked grid dim over the var's rows, hi
    # its chunk slot, lo its within-chunk slot, the program's tile the chunk
    chunked: dict[str, tuple[str, sympy.Expr, int]] = {}  # hi -> (lo, rows, chunk)
    for name, pos in kernel.split:
        m, v = kernel.by_name[name], kernel.by_name[name].vars[pos]
        atoms = m.atoms_of(v) if v in m.var_splits else []
        if len(atoms) == 2 and atoms[0] in kernel.finalize:
            hi, lo = atoms
            chunked[hi] = (lo, m.ranges[v], int(kernel.sizes[lo]))
    lo_atoms = OrderedSet(lo for lo, _, _ in chunked.values())
    numel = sympy_product(
        chunked[a][1] if a in chunked else kernel.sizes[a] for a in grid
    )
    runion = sympy_product(kernel.sizes[a] for a in union if a not in lo_atoms)
    below = [[kernel.sizes[a] for a in p if a not in lo_atoms] for p in paths]
    rnest = Max(*map(sympy_product, below))
    if private:
        runion = Max(*(sympy_product(kernel.sizes[a] for a in path) for path in paths))
        rnest = runion
    nodes = [m.snode for m in kernel.members]
    device = V.graph.get_current_device_or_throw()
    lane = _lane_atom(members, lane_inputs)
    lane_atom, lane_elem, lane_aligned = lane if lane is not None else (None, 0, True)
    group = (
        _lane_group(members, lane_atom, lane_inputs, list(kernel.grid))
        if lane_atom is not None
        else []
    )
    if len(group) > 1 and group[0] != lane_atom:
        # the group's first atom is the lane (the access that made the group
        # is contiguous along it); its element size is that access's
        lane_atom = group[0]
        lane_elem = min(
            (
                V.graph.get_dtype(acc.buf).itemsize
                for m in members
                for acc in _lane_accesses(m, lane_inputs)
                if contiguous_atom(m, acc) == lane_atom
            ),
            default=lane_elem,
        )
    # the lane in the grid: the program holds that many rows for its loads
    # to fill a line, and every nest's state multiplies by them
    grid_floor = 1
    if lane_atom is not None and lane_atom in grid and lane_atom not in chunked:
        grid_floor = lane_floor(_hint(kernel.sizes[lane_atom]), lane_elem)
    # one reduce tree per level: the tree's loops are the structure (a member
    # may reduce one level and be parallel along another, which a merged
    # tree could not express); a level shared by two nests is one tree; a
    # level is a tile while, in every nest holding it, the program's state
    # (the chunk, the lane tile, the tiles of the levels outside it, times
    # the nest's live values per element) fits the register budget, else it
    # loops (a seq level is always valid; a tile's block is its extent). The
    # roles are decided per level, the lane first (the contiguous dim gets
    # the budget, the others what is left) then outer to inner, each from
    # the final roles of the levels outside it, so a shared level's role
    # does not depend on which nest the walk visits first
    levels: list[str] = []  # the reduce level atoms, outer to inner
    for path in paths:
        levels += [a for a in path if a not in lo_atoms and a not in levels]
    # the lane first, the others in every nest's precedence and, among the
    # levels whose outer levels are placed, by what they are (_level_key):
    # the roles below and the prefixes after them read this order, so it
    # must not follow the members' arrival
    lane_lead = [lane_atom] if lane_atom in levels else []
    levels = lane_lead + _canonical_levels(
        [a for a in levels if a != lane_atom],
        paths,
        lo_atoms,
        lane_lead,
        members,
        kernel.sizes,
    )
    nests: list[tuple[list[str], int, int]] = []  # (path, nest live, chunk)
    for path in paths:
        under = [m for m, p in placed if p == path[: len(p)]]
        nest_live = live_estimate(carried_rtypes(under), loaded_tiles(under))
        # the chunk is the program's tile before any level is decided
        chunk = math.prod(int(kernel.sizes[a]) for a in path if a in lo_atoms)
        nests.append((path, nest_live, chunk))

    if private and len(levels) > 4:
        return None, "partition: wide sides exceed four realization levels"
    for a in private:
        if next_power_of_2(int(kernel.sizes[a])) > TRITON_MAX_BLOCK["R0_"]:
            return None, "partition: a wide side tile exceeds TRITON_MAX_BLOCK"
    order = _role_order(levels, placed, lo_atoms)
    roles_atom = _level_roles(order, nests, lane_atom, grid_floor, kernel.sizes)
    roles_atom.update(dict.fromkeys(private, "tile"))
    own_tiles = all(r == "tile" for r in roles_atom.values())
    forced = _forced_form(snodes, own_tiles, kernel.flip_form) if levels else None
    tag = ""
    if forced is not None:
        forced["default_roles"] = dict(roles_atom)
        role = "tile" if forced["form"] == "persistent" else "seq"
        if forced["asked"] and any(r != role for r in roles_atom.values()):
            tag = f"forced form {forced['form']}: "
            bounded = kernel.flip_form
            if role == "tile" and (why := _no_tile(kernel.sizes, nests, bounded)):
                return None, tag + why
            roles_atom = dict.fromkeys(roles_atom, role)
            roles_atom.update(dict.fromkeys(private, "tile"))
    # the atom-loop form: a second realization of the same tree, asked for by
    # the candidate or forced where it applies by the probe switch
    form = kernel.atom_loop or (forced or {}).get("atom_loop")
    steps_atom: dict[str, int] = {}
    if private and form is not None:
        return None, "partition: wide sides with an atom-loop form"
    if form is not None:
        steps_atom = _atom_loop_steps(form, levels, placed, lo_atoms, kernel.sizes)
        probe = (forced or {}).get("atom_loop")
        if kernel.atom_loop not in (None, probe) and not steps_atom:
            return None, "atom loop: no padded tile level it can walk"
        roles_atom.update(dict.fromkeys(steps_atom, "seq"))
    nest_specs: list[
        tuple[list[str], int, int, int]
    ] = []  # (seq atoms, tiles, step live, nest live)
    # the nests' specs from the final roles: a later path can turn a shared
    # level from tile to seq (a seq level is always valid), and a spec built
    # before that would keep the old tile product and miss the new loop
    for path in paths:
        under = [m for m, p in placed if p == path[: len(p)]]
        rtypes = carried_rtypes(under)
        nest_live = live_estimate(rtypes, loaded_tiles(under))
        # the chunk is the grid's block (the generator's pinned YBLOCK), not
        # the nest's tile: counted in both, the split channel statistics'
        # 16-row chunk entered the state as 256 and every reduce level got
        # block 1 (BB_SLOW_ROWS.md: 784 dependent steps of a 2 KB slab per
        # CTA, 100-330 GB/s)
        tiles = 1
        rest = [a for a in path if a not in lo_atoms]
        for a in rest:
            if roles_atom[a] == "tile":
                tiles *= tile_block(kernel.sizes[a])
            # a walked level's step is part of the program's tile; its block
            # is the realization's, not a loop the config generator widens
            tiles *= steps_atom.get(a, 1)
        seq = [a for a in rest if roles_atom[a] == "seq" and a not in steps_atom]
        nest_specs.append((seq, tiles, step_live(rtypes), nest_live))
    # the nests in the levels' order (the config generator enumerates and
    # caps its per-nest alternatives in this order): by their whole path's
    # positions (a shared first level does not tie two nests)
    nest_specs = [
        spec
        for _, spec in sorted(
            zip(paths, nest_specs),
            key=lambda ps: tuple(levels.index(a) for a in ps[0] if a in levels),
        )
    ]
    n_r = len(levels)
    if n_r > 4:
        return None, f"{n_r} loop nests on distinct atoms"
    # a level a member iterates but does not reduce, nested inside a level
    # it reduces, must be a tile for it: its carry across the outer loop
    # has no slot for a dim the inner loop steps through in chunks (the
    # catalog's visformer channel statistics: the per-(C, H, W) sum over N
    # beside the per-channel sum over (N, H, W), the spatial level a loop
    # under the N loop; notes_for_configs.md section 8). The lowering
    # declines the shape by name; the structure declines it here first
    for m, mpath in placed:
        inner = [a for a in mpath if a not in lo_atoms]
        for i, a in enumerate(inner):
            if a not in m.reduced:
                continue
            for b in inner[i + 1 :]:
                if b in m.parallel and roles_atom.get(b) == "seq":
                    return None, (
                        f"{tag}{m.name} reduces {a} across the nested loop {b} it iterates:"
                        f" {b} must be a tile for it, and its tile does not fit"
                    )
    # the lane tree is r0_ (the block the runtime's features index as the
    # reduction block); the lane's group leads the levels, innermost first:
    # a reduce atom that continues a grid lane's run is the r0_ tree (its
    # block fills the line the lane's extent could not). The other levels
    # follow in the nests' structure (a level outside another before it) and,
    # among siblings, in the order of what they are (_level_key), not of the
    # members' arrival: the prefixes name the tensor axes (_layout: the lane
    # last, the others in prefix order before it), and the config generator
    # and the emitter read the trees in that order, so two schedules of one
    # kernel must agree on it
    lead = [a for a in group if a in levels]
    levels = lead + _canonical_levels(
        [a for a in levels if a not in lead],
        paths,
        lo_atoms,
        lead,
        members,
        kernel.sizes,
    )
    r_prefix = {a: f"r{i}_" for i, a in enumerate(levels)}
    slots: Slots = {a: (p, sympy.S.One, kernel.sizes[a]) for a, p in r_prefix.items()}
    numels: dict[str, sympy.Expr] = {p: kernel.sizes[a] for a, p in r_prefix.items()}
    roles = {r_prefix[a]: r for a, r in roles_atom.items()}
    steps = {r_prefix[a]: b for a, b in steps_atom.items()}
    for p, b in steps.items():
        order = "" if form is None or form.order == "tree" else f":{form.order}"
        kernel.moves.append(f"atom_loop:{p}:{numels[p]}/{b}{order}")
    persistent = n_r > 0 and all(r == "tile" for r in roles.values())
    any_tile = any(r == "tile" for r in roles.values())
    # Inductor's 2-D reduction tiling of a nest: a boundary inside a level
    # is a split seed the caller refines with (as a grid boundary is); a
    # boundary between levels changes nothing, the levels are the trees
    grid_numel = sympy_product(kernel.sizes[a] for a in grid)  # the nodes' own
    # Node bodies span whole partitions; placements retain the atom tiling.
    for path in [] if private else paths:
        under = [m for m, p in placed if p == path[: len(p)]]
        rpath = [a for a in path if a not in lo_atoms]
        rnumel = sympy_product(kernel.sizes[a] for a in rpath)
        sel = select_tiling(
            kernel, grid, rpath, [m.snode for m in under], grid_numel, rnumel, under
        )
        if sel is None:
            continue
        (path_tiling, _), _ = sel
        r_trees = [
            (p, sv.simplify(n))
            for p, n in path_tiling.items()
            if prefix_is_reduction(p)
        ]
        r_slots, split = _slots(kernel, rpath, r_trees)
        if r_slots is None and split is not None:
            return split, f"reduce tiling {path_tiling} cuts inside a level of {path}"
    # the grid: a single grid atom under a tile level is Inductor's scalar
    # XBLOCK = 1 idiom (the tile is the program's work) unless it is the lane
    # (the program must hold a line of rows); otherwise the grid tiling once,
    # from every path's accesses, falling back to one tree per grid atom (x
    # the stride-1 one) when Inductor's split does not cut at the atoms
    scores: dict[str, sympy.Expr] | None = None
    # _slots fills the trees from the last atom (the fastest digit of a flat
    # tree, the x of a (y, x) pair): the grid atoms in the storage order of
    # the heaviest accesses, the lane's last. Passed in min-stride order (lane
    # first) the lane became the slowest digit of a flat x and a channels-last
    # kernel read a sector per element (BB_SLOW_ROWS.md 3, sum_sum_0bad56ceb78f:
    # 1766 us for 95 + 5 of Inductor's); min strides over the linked accesses
    # alone put T5's permuted operand's head digit in the middle
    heavy = _dominant_strides(members, lane_inputs)
    outer_first = sorted(grid, key=lambda a: _hint(heavy.get(a, big)), reverse=True)
    log.debug(
        "schedule_tree grid order %s from heavy %s (grid %s)", outer_first, heavy, grid
    )
    scalar = any_tile and len(grid) <= 1 and not chunked and lane_atom not in grid
    if kernel.x_kept:
        if not (scalar and grid):
            return None, "x kept: not a scalar grid"
        scalar = False
        kernel.moves.append(f"x_kept:{next(iter(grid))}")
    pw_trees: list[tuple[str, sympy.Expr]] | None = None
    if not scalar and not chunked and not private:
        selected = select_tiling(kernel, grid, union, nodes, numel, runion, members)
        if selected is not None and _undecided(selected, grid, numel * runion, members):
            selected = None
        if selected is not None:
            (tiling, scores), _ = selected
            pw_trees = [
                (p, sv.simplify(n))
                for p, n in tiling.items()
                if not prefix_is_reduction(p)
            ]
            pw_slots, split = _slots(kernel, outer_first, pw_trees)
            if pw_slots is None and split is not None:
                return split, f"tiling {tiling} does not fit the grid atoms"
            if pw_slots is None:
                pw_trees = None
            else:
                slots.update(pw_slots)
    pinned: dict[str, int] = {}  # a chunked grid prefix -> its chunk
    if pw_trees is not None and len(pw_trees) > 2 and n_r > 0:
        # Inductor's reduction kernels have at most two pointwise trees (no
        # ZBLOCK in their configs); the rows flatten into x below
        pw_trees = None
    if pw_trees is None and len(grid) > 2 and n_r > 0 and not chunked:
        # the rows in the storage order of the heaviest accesses (the
        # min-stride order puts a per-row scalar's atom first)
        scores = None
        flat, _ = _slots(kernel, outer_first, [("x", grid_numel)])
        if flat is None:
            return None, f"{len(grid)} grid atoms do not flatten into one tree"
        pw_trees = [("x", grid_numel)]
        slots.update(flat)
    if pw_trees is None:
        scores = None
        pw_trees = [(p, kernel.sizes[a]) for p, a in zip(("x", "y", "z"), grid)]
        slots.update(
            {
                a: (p, sympy.S.One, kernel.sizes[a])
                for p, a in zip(("x", "y", "z"), grid)
            }
        )
        for i, (p, a) in enumerate(zip(("x", "y", "z"), grid)):
            if a in chunked:
                lo, rows, chunk = chunked[a]
                # a chunk over fewer rows than itself is the rows (one
                # program; at one row the block must be 1, check_config)
                pinned[p] = min(chunk, next_power_of_2(_hint(rows)))
                pw_trees[i], slots[a] = (
                    (p, rows),
                    (p, sympy.Integer(pinned[p]), kernel.sizes[a]),
                )
                slots[lo] = (p, sympy.S.One, sympy.Integer(pinned[p]))
        if not grid:
            pw_trees = [("x", sympy.S.One)]
    if sum(r == "tile" for r in roles.values()) > 1 and len(pw_trees) > 1:
        # sibling tiles multiply into every dense tile (masks, broadcasts)
        # with the blocked grid's; Inductor has no such kernel. The same
        # kernel over one flat grid tree is Inductor's 1-D tiling of it (the
        # dual cast at 4096 gets x alone from the scores, at 16384 y and x).
        flat_slots, _ = (
            _slots(kernel, outer_first, [("x", numel)]) if not pinned else (None, None)
        )
        if flat_slots is None:
            return None, "sibling tile levels under a blocked grid"
        for a in grid:
            slots.pop(a, None)
        slots.update(flat_slots)
        pw_trees = [("x", numel)]
        scores = None
    numels = {**dict(pw_trees), **numels}
    layout = _layout(
        numels, scalar, r_prefix.get(lane_atom) if lane_atom is not None else None
    )
    tiled = [p for p, r in roles.items() if r == "tile" and persistent]
    tile_bounds = {p: tile_block(numels[p]) for p in tiled if not numels[p].is_Integer}
    dims: dict[str, Dim] = {}
    tails: dict[str, bool] = {}
    max_blocks: dict[str, int] = {}
    for prefix, tensor_dim, grid_dim in layout:
        is_r = prefix_is_reduction(prefix)
        dims[prefix] = Dim(prefix, numels[prefix])
        # a chunked dim's block is its pin
        bound = None if prefix in pinned else block_bound(prefix, numels[prefix])
        if bound is not None:
            max_blocks[f"{prefix.upper()}BLOCK"] = bound
        # a tile under a fits test is launched at any extent up to its block,
        # zero included, so a multiple of the block does not drop its mask
        tails[prefix] = prefix in tile_bounds or not _constant_mask(
            prefix,
            numels[prefix],
            is_r,
            grid_dim,
            "z" in numels,
            is_r and roles[prefix] == "tile",
            True,
            None,
            bound=bound,
        )
    for p, b in steps.items():
        tails[p] = int(numels[p]) % b != 0
    # a chunked dim's own entry first (a var spanning the rows is `x0 = xindex`)
    indices = {p: Index(p, dims[p]) for p in pinned}
    indices.update(_entry_order(dims, slots))
    features = (SIMDKernelFeatures if emit else PlanningFeatures)(nodes, numel, runion)
    if rnest != runion:
        bounded = bool(tile_bounds) and not kernel.index64
        features = SiblingNestFeatures(nodes, numel, runion, rnest, bounded)
    kwargs: dict[str, Any] = {
        "features": features,
        "tiling_scores": scores,
        "override_persistent_reduction": persistent,
        "override_cooperative_reduction": False,
    }
    # a looped kernel's tile trees are body constants (the Adapter writes
    # them); a persistent kernel's are TritonKernel's own static blocks
    tile_blocks = {
        p: next_power_of_2(int(numels[p]))
        for p, r in roles.items()
        if r == "tile" and not persistent
    }
    tile_blocks.update(
        {r_prefix[a]: next_power_of_2(int(kernel.sizes[a])) for a in private}
    )
    tile_blocks.update(steps)
    min_blocks = {f"{p.upper()}BLOCK": chunk for p, chunk in pinned.items()}
    lane_info = None
    lane_prefix = None
    if lane_atom is not None:
        lane_prefix = r_prefix.get(lane_atom)
        if lane_prefix is None and lane_atom in slots:
            lane_prefix = slots[lane_atom][0]
    lane_cfg = None
    if (
        lane_prefix is not None
        and lane_prefix not in pinned
        and roles.get(lane_prefix) != "tile"
        and lane_prefix not in steps
    ):
        # the lane tree keeps a block that fetches a full line per lane
        # (inductor_meta["min_blocks"]: the runtime's floor); the hook reads
        # the floor of a looped kernel's lane
        floor = lane_floor(_hint(numels[lane_prefix]), lane_elem)
        block = f"{lane_prefix.upper()}BLOCK"
        min_blocks[block] = max(min_blocks.get(block, 1), floor)
        lane_cfg = (lane_prefix, min_blocks[block])
        if not persistent and lane_atom is not None:
            lane_info = LaneInfo(
                lane_atom,
                block,
                min_blocks[block],
                lane_elem,
                lane_aligned,
                tuple(group),
            )
    if lane_atom is not None and len(group) > 1 and lane_prefix is not None:
        # the line floor on the group's second atom: what the lane's own
        # extent leaves of a 128-byte line (T5's head digit: 8 bf16 = 16
        # bytes, so R0_BLOCK >= 8)
        run = _hint(kernel.sizes[lane_atom]) * lane_elem
        nxt = group[1]
        nxt_prefix = r_prefix.get(nxt) or (slots[nxt][0] if nxt in slots else None)
        # not on the scalar grid (no_x_dim: XBLOCK is 1 by construction and
        # check_config refuses a floor above it; the fuzzer's seeds 57, 235)
        floored = nxt_prefix is not None and nxt_prefix not in pinned
        floored = floored and nxt_prefix not in steps
        if floored and not (scalar and nxt_prefix == "x") and run < SECTOR_LINE:
            nb = f"{nxt_prefix.upper()}BLOCK"
            # a Triton block is a power of two (a 14-byte run asks for 10 rows
            # and gets 16; the fuzzer's XBLOCK = 10 / 7 configs)
            floor = next_power_of_2(-(-SECTOR_LINE // run))
            min_blocks[nb] = max(min_blocks.get(nb, 1), floor)
    # no floor above its dim's extent: the runtime enforces min_blocks on
    # Inductor's configs too, and check_config refuses a block over a dim of
    # extent 1 (the peel move's one-program column norms, PEEL_rms_col_2049:
    # "one program under pinned blocks", a decline the floors never earn)
    for block_name in list(min_blocks):
        prefix = block_name[: -len("BLOCK")].lower()
        if prefix in numels:
            cap = next_power_of_2(_hint(numels[prefix]))
            min_blocks[block_name] = min(min_blocks[block_name], cap)
    if lane_cfg is not None:
        lane_cfg = (
            lane_cfg[0],
            min_blocks.get(f"{lane_cfg[0].upper()}BLOCK", lane_cfg[1]),
        )
    persistent_hint = None
    if persistent:
        persistent_hint = max(
            math.prod(tile_block(kernel.sizes[a]) for a in path) for path in paths
        )
        # a forced tile skipped the register budget; what Triton compiles is
        # the tile for every row of the grid blocks' floors (min_blocks)
        rows = math.prod(min_blocks.get(f"{p.upper()}BLOCK", 1) for p, _ in pw_trees)
        if tag and (elems := persistent_hint * rows) > TRITON_MAX_BLOCK["R0_"]:
            by = f"tile {persistent_hint} x grid floor {rows}"
            why = f"one program of {elems} elements ({by})"
            return None, f"{tag}{why} is above TRITON_MAX_BLOCK"
    programs = math.prod(
        _hint((n + pinned[p] - 1) // pinned[p]) if p in pinned else _hint(n)
        for p, n in pw_trees
    )
    sms = DeviceProperties.create(device).multi_processor_count
    grid_hints = [(p, _hint(n)) for p, n in pw_trees]
    if (over := launch_exceeds(grid_hints, pinned)) is not None:
        return None, over
    store_lane = _store_run(
        members, kernel, lane_atom, roles_atom, lo_atoms, grid, slots
    )
    configs = None
    if n_r:
        from .cost import device_constants

        lane_grid = None
        if lane_cfg is not None and not prefix_is_reduction(lane_cfg[0]):
            lane_grid = lane_cfg
        configs = ConfigInputs(
            grid=[(p, next_power_of_2(_hint(n)), pinned.get(p)) for p, n in pw_trees],
            nests=[
                Nest(
                    tile=tiles,
                    loops=tuple(r_prefix[a] for a in seq),
                    live=nest_live if persistent else loop_live,
                    floor=lane_cfg[1]
                    if lane_cfg is not None and seq and r_prefix[seq[-1]] == lane_cfg[0]
                    else 1,
                )
                for seq, tiles, loop_live, nest_live in nest_specs
            ],
            floors={
                k[: -len("BLOCK")].lower(): int(b)
                for k, b in min_blocks.items()
                if int(b) > 1
            },
            hints={
                p: next_power_of_2(_hint(numels[p]))
                for p, r in roles.items()
                if r == "seq" and p not in steps
            },
            lane=lane_grid,
            persistent=persistent,
            no_x_dim=scalar,
            programs=programs,
            sms=sms,
            max_autotune=bool(config.max_autotune or config.max_autotune_pointwise),
            elem_bytes=lane_elem or 4,
            store_floor=store_floor_of(store_lane),
            warp_outstanding_bytes=device_constants(device).k.warp_outstanding_bytes,
        )
    plan = InductorPlan(
        dict(numels),
        kwargs,
        persistent,
        generalized=True,
        no_x_dim=scalar,
        min_blocks=min_blocks,
        max_blocks=max_blocks,
        persistent_hint=persistent_hint,
        lane=lane_info,
        lane_prefix=r_prefix.get(lane_atom) if lane_atom is not None else None,
        store_lane=store_lane,
        tile_blocks=tile_blocks,
        tile_bounds=tile_bounds,
        forced_form=forced,
        atom_steps=steps,
        configs=configs,
        wide_side_pieces=tuple(private),
    )
    looped = OrderedSet(d for p, d in dims.items() if roles.get(p) == "seq")
    grid = [GridDim(dims[p], pinned.get(p)) for _, p in sorted(_launch_axes(layout))]
    index_dtype = features.select_index_dtype()
    args = (list(dims.values()), indices, programs, tails, plan, grid, looped)
    real = Realization(*args, index_dtype)
    return real, ""


def _store_run(
    members: list[Member],
    kernel: Kernel,
    lane_atom: str | None,
    roles_atom: dict[str, str],
    lo_atoms: OrderedSet[str],
    grid: list[str],
    slots: Slots,
) -> tuple[str, int, int] | None:
    """The output lane (DIM1_TARGET.md): the kernel's widest store (by
    bytes; the output's bytes go where it goes, a scale store beside a data
    store never sets the floor: the flat-grid dual cast's 1-byte scales asked
    for 128 tiles per program), when it is contiguous along an atom other
    than the kernel lane, writes per program the run its dense chain of
    in-program atoms (tiles and chunks) spans; the first grid atom of the
    chain extends it when it is the innermost of its tree. Returns that
    tree's block, the run in bytes and the element size when the run is
    shorter than a line; None when the widest store runs along the lane,
    fills a line, or no block extends it."""
    sv = V.graph.sizevars
    stores = [
        (access_bytes(m, acc), m, acc)
        for m in members
        for acc in m.accesses
        if acc.is_write and not acc.opaque and not acc.indirect and acc.terms
    ]
    if not stores:
        return None
    top = max(b for b, _, _ in stores)
    for size, m, acc in stores:
        if size != top:
            continue
        c = contiguous_atom(m, acc)
        if c is None or c == lane_atom:
            continue
        elem = V.graph.get_dtype(acc.buf).itemsize
        run, extender = sympy.S.One, None
        for t in sorted(acc.terms, key=lambda t: _hint(t.stride)):
            a = m.split_atom.get((t.var, t.lo))
            if a is None or not sv.statically_known_equals(t.stride, run):
                break
            if a in grid and a not in lo_atoms:
                extender = a
                break
            if roles_atom.get(a) == "seq":
                break
            hi = t.hi if t.hi is not None else m.ranges[t.var]
            run = sv.simplify(run * hi / t.lo)
        if extender is None or slots[extender][1] != 1:
            continue
        run_bytes = _hint(run) * elem
        if run_bytes >= SECTOR_LINE:
            continue
        return f"{slots[extender][0].upper()}BLOCK", run_bytes, elem
    return None


# the reduction types Inductor lowers to one node per output over one
# accumulator set
SHARED_ACCUMULATORS = ("welford_reduce", "welford_combine", "online_softmax_reduce")


def carried_rtypes(members: list[Member]) -> list[str | None]:
    """The reduction types whose accumulators a kernel carries, one per
    accumulator set: a multi-output reduction (var_mean's welford: mean, m2
    and weight; the online softmax's max and sum) is one scheduler node per
    output, each a Member with the reduction type, and Inductor's codegen
    reduces them in one CSE'd accumulator set. Counting the width per output
    tripled a var_mean's live state (the fuzzer's seeds 161 / 327 / 523: the
    looped tree held at block 1 with the budget spent on phantom carries)."""
    out: list[str | None] = []
    seen: OrderedSet[tuple[Any, ...]] = OrderedSet()
    for m in members:
        if not m.is_reduction:
            continue
        if m.rtype not in SHARED_ACCUMULATORS:
            out.append(m.rtype)
            continue
        key = (m.rtype, tuple(sorted(m.read_bufs)), tuple(m.reduced), str(m.ranges))
        if key not in seen:
            seen.add(key)
            out.append(m.rtype)
    return out


def loaded_tiles(members: list[Member]) -> int:
    """The most tiles one member's body holds loaded at once: its reads that
    span an atom (a broadcast scalar or a gathered row costs no tile per
    element), each a live value until consumed."""
    return max(
        (
            sum(
                1
                for acc in m.accesses
                if not acc.is_write and not acc.opaque and len(acc.terms) > 0
            )
            for m in members
        ),
        default=0,
    )


def access_bytes(m: Member, acc: Any) -> int:
    """The access's own footprint in bytes: the span of each of its terms."""
    try:
        elem = V.graph.get_dtype(acc.buf).itemsize
    except KeyError:
        return 0
    spans = [(t.hi if t.hi is not None else m.ranges[t.var]) / t.lo for t in acc.terms]
    return _hint(sympy_product(spans)) * elem


def access_row_aligned(acc: Any, elem_bytes: int) -> bool:
    """Whether the access's row (its smallest stride above 1) is a whole
    number of 32-byte sectors; a one-dimensional access is."""
    outer = [_hint(t.stride) for t in acc.terms if _hint(t.stride) > 1]
    return not outer or (min(outer) * elem_bytes) % 32 == 0


def _dominant_strides(
    members: list[Member], inputs: bool = False
) -> dict[str, sympy.Expr]:
    """atom -> its stride in the heaviest access (bytes) that touches it; with
    `inputs`, the opaque input reads count too (_lane_accesses)."""
    cmp = Cmp()
    best: dict[str, tuple[int, sympy.Expr]] = {}
    for m in members:
        for a in _lane_accesses(m, inputs):
            if not a.terms:
                continue
            try:
                elem = V.graph.get_dtype(a.buf).itemsize
            except KeyError:
                continue
            spans = [
                (t.hi if t.hi is not None else m.ranges[t.var]) / t.lo for t in a.terms
            ]
            weight = _hint(sympy_product(spans)) * elem
            for t in a.terms:
                hi = t.hi if t.hi is not None else m.ranges[t.var]
                for p, _ in m.var_splits.get(t.var, []):
                    if cmp.leq(t.lo, p) and cmp.lt(p, hi):
                        atom = m.split_atom[(t.var, p)]
                        stride = cmp.sv.simplify(t.stride * cmp.div(p, t.lo))
                        if atom not in best or weight > best[atom][0]:
                            best[atom] = (weight, stride)
    return {a: st for a, (_, st) in best.items()}


def _lane_accesses(m: Member, inputs: bool = False) -> list[Any]:
    """The member's accesses; with `inputs`, its opaque input reads parsed
    too: the structure parses only the reads that link members (Member.link),
    but a lone kernel's inputs are what its lane is made of (T5's transposed
    operand). Parsed here for the lane analysis of a lone kernel's digit
    split alone (the generalized realization the single-node path asks for);
    a fused kernel's lane keeps the linked vote (an input-aware vote moved
    the lane of fused kernels onto the other reduce atom: MOD_TILING.md 5d)."""
    if not inputs:
        return list(m.accesses)
    out = []
    for acc in m.accesses:
        if (
            acc.opaque
            and not acc.indirect
            and acc.index is not WHOLE
            and not acc.is_write
        ):
            try:
                acc = m._parse(acc.buf, acc.index, False)
            except Exception:
                pass
        out.append(acc)
    return out


def _lane_atom(
    members: list[Member], inputs: bool = False
) -> tuple[str, int, bool] | None:
    """The stride-1 atom of the kernel's largest accesses (bytes, over every
    member's reads and writes), the element size of the largest access on it
    and whether that access's row (its next stride) is a whole number of
    32-byte sectors; None when no access is contiguous along an atom."""
    weight: dict[str, int] = {}
    widest: dict[str, tuple[int, int, bool]] = {}  # atom -> (bytes, elem, aligned)
    for m in members:
        for acc in _lane_accesses(m, inputs):
            atom = contiguous_atom(m, acc)
            if atom is None:
                continue
            size = access_bytes(m, acc)
            if not size:
                continue
            elem = V.graph.get_dtype(acc.buf).itemsize
            aligned = access_row_aligned(acc, elem)
            weight[atom] = weight.get(atom, 0) + size
            widest[atom] = max(widest.get(atom, (0, 0, True)), (size, elem, aligned))
    if not weight:
        return None
    atom = max(weight, key=lambda a: weight[a])
    return atom, widest[atom][1], widest[atom][2]


def _lane_group(
    members: list[Member],
    lane_atom: str,
    inputs: bool = False,
    grid: list[str] | None = None,
) -> list[str]:
    """The lane's contiguity group, innermost first. Every parsed access has
    a chain: its stride-1 atom, then the atoms whose stride on it is the
    product of the extents already in the chain (a size-8 digit at stride 1
    and a reduce atom at stride 8 are one run of 8 x R), grid and reduce
    atoms alike; a term that does not span its atom whole ends the chain
    inside that atom. The group is the two-atom chain prefix that coalesces
    the most bytes (an access is coalesced when its stride-1 atom is in the
    group), the lane atom's own chain on a tie; [lane_atom] when no chain
    has two atoms."""
    sv = V.graph.sizevars
    chains: list[tuple[int, str, list[str]]] = []  # (bytes, stride-1 atom, chain)
    for m in members:
        for acc in _lane_accesses(m, inputs):
            if acc.opaque or acc.indirect or not acc.terms:
                continue
            first = contiguous_atom(m, acc)
            size = access_bytes(m, acc)
            if first is None or not size:
                continue
            chain: list[str] = []
            run = sympy.S.One
            for t in sorted(acc.terms, key=lambda t: _hint(t.stride)):
                atom = m.split_atom.get((t.var, t.lo))
                if atom is None or not sv.statically_known_equals(t.stride, run):
                    break
                hi = t.hi if t.hi is not None else m.ranges[t.var]
                extent = sv.simplify(hi / t.lo)
                chain.append(atom)
                if not sv.statically_known_equals(extent, _atom_extent(m, t.var, t.lo)):
                    break
                run = sv.simplify(run * extent)
            chains.append((size, first, chain))
    # with `grid`, an access counts as coalesced by the group only on the
    # group's innermost grid atom or on a reduce atom of the group (a flat x
    # makes one grid atom the fastest digit; a reduce atom's tile spans its
    # run wherever it sits); without, on any atom of the group
    grid_set = OrderedSet(grid or [])

    def lanes_of(group: list[str]) -> OrderedSet[str]:
        inner_grid = [a for a in group if a in grid_set][:1]
        return OrderedSet([*inner_grid, *(a for a in group if a not in grid_set)])

    best: tuple[int, int, list[str]] | None = None
    for _, _, chain in chains:
        if len(chain) < 2:
            continue
        group = chain[:2]
        lanes = lanes_of(group)
        score = sum(size for size, first, _ in chains if first in lanes)
        key = (score, 1 if group[0] == lane_atom else 0, group)
        if best is None or key[:2] > best[:2]:
            best = key
    if best is None:
        return [lane_atom]
    return best[2]


def _atom_extent(m: Member, v: Any, lo: Any) -> Any:
    """The extent of the member's atom at split place `lo` of var `v`: the
    next place over `lo`, or the var's range over it."""
    places = sorted((p for p, _ in m.var_splits.get(v, [])), key=_hint)
    for i, p in enumerate(places):
        if p == lo:
            top = places[i + 1] if i + 1 < len(places) else m.ranges[v]
            return V.graph.sizevars.simplify(top / lo)
    return m.ranges[v]


def split_chunk(rows: int, device: torch.device, min_programs: int = 1) -> int:
    """Rows per program for the split move: Inductor's mix-order rule
    (`simd.mix_order_split_size`), halved while fewer than `min_programs`
    programs would result (the post-pass's policy)."""
    chunk = mix_order_split_size(rows, device)
    while chunk > 16 and rows < min_programs * chunk:
        chunk //= 2
    return chunk


__all__ = [
    "InductorPlan",
    "LaneInfo",
    "PlanningFeatures",
    "Realization",
    "access_bytes",
    "access_row_aligned",
    "realize_inductor",
    "split_chunk",
]
