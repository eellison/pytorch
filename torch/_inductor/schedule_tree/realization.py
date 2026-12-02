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

import dataclasses
import math
from typing import Any, TYPE_CHECKING

import sympy

import torch
from torch.utils._ordered_set import OrderedSet

from .. import config
from ..codegen.simd import CantSplit, mix_order_split_size
from ..codegen.simd_kernel_features import (
    DisableReduction,
    EnableReduction,
    SIMDKernelFeatures,
)
from ..runtime.hints import get_warp_size, TRITON_MAX_BLOCK
from ..runtime.runtime_utils import next_power_of_2
from ..tiling_utils import analyze_memory_coalescing_for_nodes
from ..utils import prefix_is_reduction, sympy_product
from ..virtualized import V
from .loopir import Dim, GridDim, Index
from .structure import contiguous_atom, Kernel, Leaf, Loop, Member, min_strides
from .tiling import select_tiling


if TYPE_CHECKING:
    from ..codegen.triton import TritonScheduling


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
    # a tile level's block pinned to its extent in a looped kernel
    # (inductor_meta["min_blocks"]); empty for Inductor-shaped kernels
    min_blocks: dict[str, int] = dataclasses.field(default_factory=dict)
    # the kernel-level decisions the realization fingerprint records
    strict_rblock: int | None = None
    cooperative: bool = False
    # a persistent generalized kernel: the largest tile one loop nest keeps
    # live (sibling nests are sequential), the one reduction hint Inductor's
    # persistent heuristics are given
    persistent_hint: int | None = None
    # TritonKernel.use_scalar_accumulators: every plain / online softmax
    # reduction of this looped kernel carries per step (reduced in the body,
    # a [.., 1] carry), not a full step tile collapsed after the loop
    scalar_accumulators: bool = False
    # the chunked-grid plan (Inductor's mix-order kernel): rows per program
    # of the chunked x dim (RSPLIT_SIZE); None otherwise
    chunk: int | None = None
    # a looped generalized kernel's lane tree: (block name, its floor in
    # elements, element bytes of the accesses that made it the lane)
    lane_block: tuple[str, int, int] | None = None
    # a ComboKernel sub-kernel (stage 1 of COMBO_KERNELS.md): Inductor's combo
    # kwargs are in kernel_kwargs and the Adapter keeps the unit r tree
    combo: bool = False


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


TILE_ELEMS = 2048  # Inductor's reduction configs size a tile about this large
# a looped generalized kernel with more looped trees than this has configs
# nobody owns (the autotuner halves their blocks to fit its tile budget); the
# realization-owned config generator retires this
MAX_LOOPED_TREES = 1
MIN_LANES = 16  # half a sector of 2-byte lanes


def unconfigured(real: Realization) -> str | None:
    """A looped generalized realization whose configs the realizer does not
    own yet, by name: more looped trees than the autotuner's configs name,
    or a looped tree with no pinned block left fewer lanes than MIN_LANES by
    the pinned blocks under Inductor's tile budget (the autotuner halves the
    unpinned block to fit: the GPT-OSS sink backward's 1025-lane row sum
    beside a 1024-wide tile ran in 2-lane steps, 17x)."""
    plan = real.inductor
    # the autotuner refuses a block over a dim of extent 1 (check_config:
    # numel == 1 => BLOCK == 1); a pinned block there is a plan it cannot run
    if math.prod(_hint(g.dim.extent) for g in real.grid) == 1:
        pinned = {k: int(b) for k, b in plan.min_blocks.items() if int(b) > 1}
        if pinned:
            return f"one program under pinned blocks {pinned}: not configured"
    if not plan.generalized or plan.persistent:
        return None
    if len(real.looped) > MAX_LOOPED_TREES:
        return f"{len(real.looped)} looped trees in a generalized kernel are not configured yet"
    for d in real.looped:
        key = f"{d.name.upper()}BLOCK"
        if key in plan.min_blocks:
            continue
        others = math.prod(int(b) for k, b in plan.min_blocks.items() if k != key)
        lanes = max(1, TILE_ELEMS // max(1, others))
        if lanes < MIN_LANES:
            return (
                f"looped {d.name} is left {lanes} lanes under the pinned blocks"
                f" {dict(plan.min_blocks)}: not configured yet"
            )
    return None


def _hint(e: sympy.Expr) -> int:
    return V.graph.sizevars.optimization_hint(e)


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
    out: Slots = {}
    i = len(atoms) - 1
    for prefix, numel in reversed(trees):
        need, divisor = sv.simplify(numel), sympy.S.One
        while not sv.statically_known_equals(need, 1):
            if i < 0:
                return None, None
            a, size = atoms[i], kernel.sizes[atoms[i]]
            if sv.statically_known_multiple_of(need, size):
                out[a] = (prefix, divisor, size)
                divisor, need, i = divisor * size, sv.simplify(need / size), i - 1
            elif sv.statically_known_multiple_of(size, need):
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
) -> bool:
    """TritonKernel._has_constant_mask for a kernel without a fixed config,
    cooperative reduction or native matmul; `combo`: a ComboKernel sub-kernel
    skips the numel == 1 shortcut (is_combo_kernel)."""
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
        max_block = TRITON_MAX_BLOCK[prefix.upper()]
    return constant_mask(numel, max_block, grid_dim, has_zdim)


def realize_inductor(
    kernel: Kernel,
    snodes: list[Any],
    backend: TritonScheduling,
    inductor_only: bool = True,
    chunked_only: bool = False,
    combo_mask: bool | None = None,
) -> tuple[Realization | Split | None, str]:
    """Inductor's realization of an Inductor-shaped kernel, or the split seed
    that refines an atom a tiling boundary falls inside, or (None, reason)
    when the tree does not emit this kernel as Inductor's. Any other tree
    shape, and (unless `inductor_only`: replace mode, where the kernel must
    be Inductor's) an Inductor-shaped kernel Inductor itself emits otherwise
    (cooperative, per-step carry, a fixed config, ...), takes Inductor's
    rules per loop path (`_realize_generalized`)."""
    shape, _ = _inductor_shape(kernel)
    if shape is None:
        return _realize_generalized(kernel, snodes, chunked_only)
    res, why = _realize_inductor_shaped(
        kernel, shape, snodes, backend, chunked_only, combo_mask
    )
    if res is None and not inductor_only:
        return _realize_generalized(kernel, snodes, chunked_only)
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
) -> tuple[Realization | Split | None, str]:
    """`combo_mask`: a ComboKernel sub-kernel, with the optimize_mask Inductor
    gives it (ComboKernel.create_triton_kernel's kwargs); None otherwise."""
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
        tiling, scores = backend.get_tiling_and_scores(
            node_schedule, numel, rnumel, coalesce
        )
    else:
        ordered = [kernel.by_name[s.get_name()] for s in snodes]
        selected = select_tiling(
            kernel, grid, red, node_schedule, numel, rnumel, ordered
        )
        if selected is None:
            return None, "Inductor's var split does not cut at the atoms"
        (tiling, scores), _ = selected
    features = SIMDKernelFeatures(node_schedule, numel, rnumel, coalesce)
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
    scalar = False
    if inside and not persistent:
        # Inductor's strict loop carries sum / prod per step with a tree
        # order inside the step (Reduce.order=tree, reserved); the lowering
        # builds the full-tile carry only
        if strict_rblock is not None:
            return None, "per-step carry (strict reduction loop)"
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
    for prefix, tensor_dim, grid_dim in layout:
        is_r = prefix_is_reduction(prefix)
        if is_r and not red:
            continue
        dims[prefix] = Dim(prefix, numels[prefix])
        if is_r and not persistent:
            looped.add(dims[prefix])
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
        )
    indices = _entry_order(dims, slots)
    programs = math.prod(_hint(n) for _, n in pw_trees)
    kwargs.update(
        override_persistent_reduction=persistent,
        override_cooperative_reduction=False,
    )
    plan = InductorPlan(
        tiling,
        kwargs,
        persistent,
        strict_rblock=strict_rblock,
        cooperative=bool(cooperative),
        scalar_accumulators=scalar,
        combo=combo_mask is not None,
    )
    grid = [GridDim(dims[p]) for _, p in sorted(_launch_axes(layout))]
    index_dtype = features.select_index_dtype()
    args = (list(dims.values()), indices, programs, tails, plan, grid, looped)
    real = Realization(*args, index_dtype)
    return real, ""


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
    return {p: t for p, t, _ in _layout(numels, no_x_dim)}


def _layout(
    numels: dict[str, sympy.Expr], no_x_dim: bool
) -> list[tuple[str, int | None, int | None]]:
    """range_tree_layout for any number of reduce prefixes: (prefix,
    tensor_dim, grid_dim) in range-tree order, pointwise tensor dims z, y, x
    (none when the grid is scalar) then the reduce trees in order."""
    grid = [p for p in ("x", "y", "z") if p in numels]
    reds = [p for p in numels if prefix_is_reduction(p)]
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
    """Inductor's mix-order shape on a chunked kernel (CHUNKED_ROWS.md): the
    rows R are the chunked atoms, one other atom k; the column members
    (grid_reduced == R) reduce exactly R and are parallel along k, the
    other reductions (row stats) reduce exactly k and are parallel along R,
    pointwise members along R + k; every member sits under all of R and k.
    No grid atom (the wrapper finalize), or one grid atom p every member is
    parallel along (MO2's node form: R is one program's chunk, p the chunk
    index the column members' own [P, cols] buffers are indexed by).
    Returns (R, k, column members)."""
    if kernel.chunked is None or len(kernel.grid) > 1:
        return None
    if kernel.grid and kernel.finalize.get("chunk") != "node":
        return None  # a grid atom beside rows that are not one chunk: not the shape
    rows, _ = kernel.chunked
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


def _realize_chunked(
    kernel: Kernel, snodes: list[Any], rows: list[str], k: str, cols: list[Member]
) -> tuple[Realization | None, str]:
    """The planner's mix-order kernel (simd.py _codegen_mix_order_reduction):
    one persistent kernel on (x = flat rows, r0_ = columns) whose programs
    own RSPLIT_SIZE consecutive flat rows and loop them in XBLOCK steps (the
    chunked grid dim; every row atom a div / mod slot of it, as Inductor's
    _split_iteration_ranges spells the node's row dims); the column sums
    carry per step and are finalized in the wrapper. The gates here are the
    spelling's own (sum / prod partials, an fp32 workspace, no strict
    reduction); the planner's size and contiguity gates are the policy's
    (fusion._chunk_candidate; the stage-1 hook's planner)."""
    from ..codegen.triton import TritonKernel

    sv = V.graph.sizevars
    sizes = kernel.sizes
    chunk, ncol = sympy.Integer(kernel.chunked[1]), sizes[k]  # type: ignore[index]
    # the node form's chunk index is the outer digit of the flat rows
    node = kernel.finalize.get("chunk") == "node"
    rows = [*kernel.grid, *rows] if node else rows
    nrow = sv.simplify(sympy_product(sizes[a] for a in rows))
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
    if any(
        m.snode is not None and m.snode.has_strict_reduction() for m in kernel.members
    ):
        return None, "chunked grid: strict reduction"
    numel, rnumel = nrow, ncol
    nodes = [m.snode for m in kernel.members]
    features = SIMDKernelFeatures(nodes, numel, rnumel)
    # the planner's features: a column partial is a pointwise node there
    # (partial_accumulate), so it is not a reduction node for the hint
    col_snodes = [m.snode for m in cols]
    all_reductions = features.reduction_nodes
    features.reduction_nodes = lambda: [  # type: ignore[method-assign]
        n for n in all_reductions() if n not in col_snodes
    ]
    tiling = {"x": numel, "r0_": rnumel}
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
    plan = InductorPlan(tiling, kwargs, True, chunk=int(chunk))
    grid, looped = [GridDim(x, chunk)], OrderedSet([x])
    index_dtype = features.select_index_dtype()
    args = ([x, r], indices, _hint(parts), tails, plan, grid, looped, index_dtype)
    real = Realization(*args)
    # a column member holding the rows in its own order flattens them that
    # way (the planner's node2 entries are div / mod of its own var order)
    for m in cols:
        held = [*kernel.grid, *m.grid_reduced] if node else m.grid_reduced
        if held != rows:
            for a, ix in slots(held, f"@{m.name}").items():
                real.member_indices[(m.name, a)] = ix
    return real, ""


def _realize_generalized(
    kernel: Kernel, snodes: list[Any], chunked_only: bool = False
) -> tuple[Realization | Split | None, str]:
    """A chunked kernel (CHUNKED_ROWS.md) takes the chunked-grid plan or
    declines, never the per-level rules (which would read its grid-reduced
    rows as grid levels); any other tree shape takes Inductor's rules per
    level. `chunked_only` (the planner's pair, stage 1) requires the fact."""
    if kernel.chunked is not None:
        shape = _chunked_shape(kernel)
        if shape is None:
            return None, "chunked rows: not the mix-order shape"
        return _realize_chunked(kernel, snodes, *shape)
    if chunked_only:
        return None, "chunked grid: not a chunked kernel"
    return _realize_generalized_levels(kernel, snodes)


def _realize_generalized_levels(
    kernel: Kernel, snodes: list[Any]
) -> tuple[Realization | Split | None, str]:
    """A kernel Inductor has no node schedule for (sibling loops, a
    grid-reduced level, a member reducing part of a loop path, no grid
    atom), realized by Inductor's rules (ONE_REALIZER.md, stages A and B):

    - the grid tiling once, from the union of every path's accesses
      (`select_tiling` on pointwise = the grid atoms, reduce = the union of
      the paths' atoms; Inductor sums its access scores over the kernel); a
      tiling boundary inside a grid atom is the split seed the caller refines
      with, as for Inductor-shaped kernels; when Inductor's split does not cut
      at the atoms, one tree per grid atom, x the stride-1 one;
    - one reduce tree per level of a path (the tree's loops are the
      structure: a member may reduce one level and be parallel along another,
      which a merged tree could not express); prefixes r0_, r1_, ... in path
      order, the outer level of a path first (Inductor's own order: the
      last is the inner, contiguous one); a looped kernel has at most two
      (Inductor's reduction configs name two), a persistent one up to four
      (its blocks are body constants);
    - tile or seq per reduce tree, outer to inner along its path: a tree is
      a tile iff the product of the trees tiled so far on the path times its
      extent passes should_use_persistent_reduction's threshold for its
      access pattern (1024 when the tree holds a contiguous atom of the
      loads, ReductionHint.INNER; else 64) and the extent is static; a seq
      tree adds nothing to the product;
    - a single grid dim is scalar (Inductor's XBLOCK = 1 idiom) when some
      tree is a tile; no grid atom is x with numel 1 and one program;
    - dims and tails from range_tree_layout and TritonKernel's constant-mask
      rule; Inductor's decorator; a looped kernel pins each tile tree's
      block to its extent (inductor_meta["min_blocks"])."""
    sv = V.graph.sizevars
    members = kernel.members
    placed = kernel.paths()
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
    nodes = [m.snode for m in members]
    # the levels the loads are contiguous along (ReductionHint.INNER is about
    # the reduced variable's stride in the loads; a stride-1 store along a
    # level says nothing about reducing it)
    contiguous = OrderedSet(
        a
        for m in members
        for acc in m.accesses
        if not acc.is_write and (a := contiguous_atom(m, acc))
    )
    slots: Slots = {}
    numels: dict[str, sympy.Expr] = {}
    roles: dict[str, str] = {}
    r_prefix: dict[str, str] = {}  # level atom -> its reduce tree
    for path in paths:
        # one reduce tree per level: the tree's loops are the structure (a
        # member may reduce one level and be parallel along another, which a
        # merged tree could not express); a level shared by two nests is one
        # tree, named at its first appearance
        prod = 1
        for a in path:
            if a in lo_atoms:
                prod *= int(kernel.sizes[a])  # the chunk is the program's tile
                continue
            extent = kernel.sizes[a]
            prefix = r_prefix.get(a)
            if prefix is None:
                prefix = r_prefix[a] = f"r{len(r_prefix)}_"
                slots[a] = (prefix, sympy.S.One, extent)
                numels[prefix] = extent
            threshold = 1024 if a in contiguous else 64
            tile = (
                config.triton.persistent_reductions
                and extent.is_Integer
                and prod * int(extent) <= threshold
            )
            role = "tile" if tile else "seq"
            # a level two nests decide differently loops (a seq level is
            # always valid; a tile pins its block)
            roles[prefix] = role if roles.get(prefix, role) == role else "seq"
            if roles[prefix] == "tile":
                prod *= int(extent)
    n_r = len(r_prefix)
    persistent = n_r > 0 and all(r == "tile" for r in roles.values())
    any_tile = any(r == "tile" for r in roles.values())
    if n_r > 2 and not persistent:
        # a looped kernel's blocks are Inductor's reduction configs, which
        # name two reduce dims; a persistent kernel's are body constants
        flag = (
            ""
            if config.triton.persistent_reductions
            else " (persistent_reductions=False)"
        )
        return (
            None,
            f"{n_r} loop nests on distinct atoms in a looped kernel{flag} (Inductor names two reduce trees)",
        )
    # Inductor's 2-D reduction tiling of a nest: a boundary inside a level
    # is a split seed the caller refines with (as a grid boundary is); a
    # boundary between levels changes nothing, the levels are the trees
    grid_numel = sympy_product(kernel.sizes[a] for a in grid)  # the nodes' own
    for path in paths:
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
    if n_r > 4:
        return None, f"{n_r} loop nests on distinct atoms"
    # the grid: a single grid atom under a tile level is Inductor's scalar
    # XBLOCK = 1 idiom (the tile is the program's work); otherwise the grid
    # tiling once, from every path's accesses, falling back to one tree per
    # grid atom (x the stride-1 one) when Inductor's split does not cut at
    # the atoms
    scores: dict[str, sympy.Expr] | None = None
    scalar = any_tile and len(grid) <= 1 and not chunked
    pw_trees: list[tuple[str, sympy.Expr]] | None = None
    if not scalar and not chunked:
        selected = select_tiling(kernel, grid, union, nodes, numel, runion, members)
        if selected is not None:
            (tiling, scores), _ = selected
            pw_trees = [
                (p, sv.simplify(n))
                for p, n in tiling.items()
                if not prefix_is_reduction(p)
            ]
            pw_slots, split = _slots(kernel, grid, pw_trees)
            if pw_slots is None and split is not None:
                return split, f"tiling {tiling} does not fit the grid atoms"
            if pw_slots is None:
                pw_trees = None
            else:
                slots.update(pw_slots)
    pinned: dict[str, int] = {}  # a chunked grid prefix -> its chunk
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
                lo, rows, pinned[p] = chunked[a]
                pw_trees[i], slots[a] = (
                    (p, rows),
                    (p, sympy.Integer(pinned[p]), kernel.sizes[a]),
                )
                slots[lo] = (p, sympy.S.One, sympy.Integer(pinned[p]))
        if not grid:
            pw_trees = [("x", sympy.S.One)]
    if sum(r == "tile" for r in roles.values()) > 1 and len(pw_trees) > 1:
        # sibling tiles multiply into every dense tile (masks, broadcasts)
        # with the blocked grid's; Inductor has no such kernel
        return None, "sibling tile levels under a blocked grid"
    numels = {**dict(pw_trees), **numels}
    layout = _layout(numels, scalar)
    dims: dict[str, Dim] = {}
    tails: dict[str, bool] = {}
    for prefix, tensor_dim, grid_dim in layout:
        is_r = prefix_is_reduction(prefix)
        dims[prefix] = Dim(prefix, numels[prefix])
        tails[prefix] = not _constant_mask(
            prefix,
            numels[prefix],
            is_r,
            grid_dim,
            "z" in numels,
            is_r and roles[prefix] == "tile",
            True,
            None,
        )
    # a chunked dim's own entry first (a var spanning the rows is `x0 = xindex`)
    indices = {p: Index(p, dims[p]) for p in pinned}
    indices.update(_entry_order(dims, slots))
    features = SIMDKernelFeatures(nodes, numel, runion)
    kwargs: dict[str, Any] = {
        "features": features,
        "tiling_scores": scores,
        "override_persistent_reduction": persistent,
        "override_cooperative_reduction": False,
    }
    min_blocks = {}
    if not persistent:
        for prefix, role in roles.items():
            if role == "tile":
                min_blocks[f"{prefix.upper()}BLOCK"] = next_power_of_2(
                    int(numels[prefix])
                )
    for p, chunk in pinned.items():
        min_blocks[f"{p.upper()}BLOCK"] = chunk  # with the Adapter's hint: pinned
    lane_block = None
    if not persistent and (lane := _lane_atom(members)) is not None:
        # a looped kernel's lane tree (the tree of the stride-1 atom of the
        # largest accesses) keeps a block that fetches a full sector per
        # lane: Inductor's config budget would otherwise halve the one
        # unpinned reduction block first, down to 1; a chunked prefix is
        # the program's rows and stays its chunk
        atom, elem_bytes = lane
        prefix = r_prefix.get(atom) or (slots[atom][0] if atom in slots else None)
        if prefix is not None and prefix not in pinned and numels[prefix].is_Integer:
            floor = min(
                next_power_of_2(int(numels[prefix])), max(32, 128 // elem_bytes)
            )
            block = f"{prefix.upper()}BLOCK"
            min_blocks[block] = max(min_blocks.get(block, 1), floor)
            lane_block = (block, min_blocks[block], elem_bytes)
    persistent_hint = None
    if persistent:
        persistent_hint = max(
            math.prod(next_power_of_2(int(kernel.sizes[a])) for a in path)
            for path in paths
        )
    plan = InductorPlan(
        dict(numels),
        kwargs,
        persistent,
        generalized=True,
        no_x_dim=scalar,
        min_blocks=min_blocks,
        persistent_hint=persistent_hint,
        lane_block=lane_block,
    )
    programs = math.prod(
        _hint((n + pinned[p] - 1) // pinned[p]) if p in pinned else _hint(n)
        for p, n in pw_trees
    )
    looped = OrderedSet(d for p, d in dims.items() if roles.get(p) == "seq")
    grid = [GridDim(dims[p], pinned.get(p)) for _, p in sorted(_launch_axes(layout))]
    index_dtype = features.select_index_dtype()
    args = (list(dims.values()), indices, programs, tails, plan, grid, looped)
    real = Realization(*args, index_dtype)
    return real, ""


def _lane_atom(members: list[Member]) -> tuple[str, int] | None:
    """The stride-1 atom of the kernel's largest accesses (bytes, over every
    member's reads and writes) and the element size of the largest access on
    it; None when no access is contiguous along an atom."""
    weight: dict[str, int] = {}
    widest: dict[str, tuple[int, int]] = {}  # atom -> (bytes, elem bytes)
    for m in members:
        for acc in m.accesses:
            atom = contiguous_atom(m, acc)
            if atom is None:
                continue
            try:
                elem = V.graph.get_dtype(acc.buf).itemsize
            except KeyError:
                continue
            # the access's own footprint: the span of each of its terms
            spans = [
                (t.hi if t.hi is not None else m.ranges[t.var]) / t.lo
                for t in acc.terms
            ]
            size = _hint(sympy_product(spans)) * elem
            weight[atom] = weight.get(atom, 0) + size
            widest[atom] = max(widest.get(atom, (0, 0)), (size, elem))
    if not weight:
        return None
    atom = max(weight, key=lambda a: weight[a])
    return atom, widest[atom][1]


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
    "Realization",
    "realize_inductor",
    "split_chunk",
]
