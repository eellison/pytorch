"""Realization of a schedule tree: dims, index slots per atom, launch configs.

Two realizers. A kernel Inductor could have produced (one grid level, at
most one reduction level, every member at the root or under the whole
reduction path) takes Inductor's own realization: its node schedule, its
tiling (select_tiling), its range trees as dims, its persistent/looped and
mask decisions, so the lowering reproduces Inductor's kernel. Atoms map
into those dims as index slots (x0 = xindex % 128, x1 = xindex // 128);
a tiling boundary inside an atom is a refine request on that atom.

Everything else goes through the tree's own realizer: a pure function of
the tree, recomputed whenever the tree changes and frozen only at codegen.
Enumerates, per grid atom, scalar (one index per program) or blocked (a
tensor axis of XBLOCK indices), and per inner atom tile or seq, under the
constraints: tiles need a static extent; one program's tiles fit a register
budget; a reduction over a seq atom carries an accumulator over the
parallel atoms nested inside it, so those are tiles; multi-output reductions
(online softmax) only reduce tiles; the stride-1 atom of a large access must
not be a scalar grid atom (coalescing); at least `min_programs` programs.
Ranks by a small cost: HBM passes over inputs (a buffer read under different
seq loops is re-read), then tiles that are too small, then tiles on
contiguous dims, then fewer loops, then smaller tiles. Derives a short list
of launch configs for autotuning.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from typing import Any, TYPE_CHECKING

import sympy

import torch
from torch.utils._ordered_set import OrderedSet

from .. import config
from ..codegen.simd_kernel_features import (
    DisableReduction,
    EnableReduction,
    SIMDKernelFeatures,
)
from ..runtime.hints import DeviceProperties, get_warp_size, TRITON_MAX_BLOCK
from ..runtime.runtime_utils import get_max_y_grid, last_power_of_2, next_power_of_2
from ..tiling_utils import analyze_memory_coalescing_for_nodes
from ..utils import prefix_is_reduction, sympy_product
from ..virtualized import V
from .loopir import Dim, Index
from .structure import (
    contiguous_atom,
    Kernel,
    Leaf,
    Loop,
    min_strides,
    MULTI_OUTPUT_REDUCTIONS,
)
from .tiling import score_dims, select_tiling, tiling_mismatch


if TYPE_CHECKING:
    from ..codegen.triton import TritonScheduling


MAX_TILE_PER_STEP = 16384  # elements per iteration of the innermost loop
MIN_TILE = 2048  # below this a program does too little work per launch
# elements of full-tile values live per program before spilling: 8 warps at
# 256 registers per thread (fp32 words)
REG_BUDGET_ELEMS = 65536
REGS_PER_WARP = 256 * 32


@dataclasses.dataclass
class LaunchConfig:
    blocks: dict[str, int]  # dim name -> block (tile dims fixed at next_pow2(extent))
    num_warps: int
    num_stages: int = 1


@dataclasses.dataclass
class InductorPlan:
    """What the emitter hands TritonKernel to be the kernel Inductor builds."""

    tiling: dict[str, sympy.Expr]
    kernel_kwargs: dict[str, Any]  # features, tiling_scores, overrides
    persistent: bool
    # the tree's own placement differed from Inductor's node schedule
    # (Phase-1 shadow for the placement rule that will replace it)
    placement_mismatch: bool = False
    # the tiling selected from the tree's normalized accesses (tiling.py)
    # differed from Inductor's: how (shadow for (F), the tiling that will
    # replace the node-schedule oracle)
    tiling_mismatch: str | None = None
    # the generalized branch (a tree shape Inductor has no node schedule for:
    # realized by Inductor's rules per level, see _realize_generalized); the
    # two shadows above are undefined there and recorded as None
    generalized: bool = False
    no_x_dim: bool = False  # scalar grid: Inductor's XBLOCK = 1 idiom
    # a tile level's block pinned to its extent in a looped kernel
    # (inductor_meta["min_blocks"]); empty for Inductor-shaped kernels
    min_blocks: dict[str, int] = dataclasses.field(default_factory=dict)
    # the kernel-level decisions the realization fingerprint records
    strict_rblock: int | None = None
    cooperative: bool = False


@dataclasses.dataclass
class Realization:
    dims: list[Dim]
    indices: dict[str, Index]  # atom -> its index slot
    configs: list[LaunchConfig]
    programs: int  # hint, for the config with the most programs
    cost: tuple[Any, ...]
    tails: dict[str, bool]  # dim name -> lanes past the extent exist (mask needed)
    inductor: InductorPlan | None = None
    # dim name -> bytes coalesced along it (the tree realizer's tiling_scores)
    scores: dict[str, int] = dataclasses.field(default_factory=dict)
    index_dtype: torch.dtype = torch.int64  # an argreduce's lane index / accumulator


def _hint(e: sympy.Expr) -> int:
    return V.graph.sizevars.optimization_hint(e)


def _itemsize(buf: str) -> int:
    try:
        return V.graph.get_dtype(buf).itemsize
    except Exception:
        return 4


def _is_pow2(n: sympy.Expr) -> bool:
    return n.is_Integer and int(n) > 0 and (int(n) & (int(n) - 1)) == 0


# ---------------------------------------------------------------- Inductor's realization


def inductor_shape(kernel: Kernel) -> tuple[list[str], list[str]] | None:
    """(grid atoms, reduce atoms in loop order) when every reduction member
    reduces the same atoms under one loop path and every pointwise member is
    at the root (parallel == grid) or under that whole path; None otherwise
    (`inductor_shape_reason` says why)."""
    shape, _ = _inductor_shape(kernel)
    return shape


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
                    for v, ds in m.var_digits.items():
                        for p, _ in ds:
                            if m.digit_atom[(v, p)] == a:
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
) -> bool:
    """TritonKernel._has_constant_mask for a kernel without a fixed config,
    cooperative reduction or native matmul."""
    from ..codegen.triton import constant_mask, TritonKernel

    sv = V.graph.sizevars
    if not optimize_mask:
        return False
    if sv.statically_known_equals(numel, 1) and not (is_reduction and persistent):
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
    kernel: Kernel, snodes: list[Any], backend: TritonScheduling
) -> tuple[Realization | Split | None, str]:
    """Inductor's realization of an Inductor-shaped kernel, or the split seed
    that refines an atom a tiling boundary falls inside, or (None, reason)
    when the tree does not emit this kernel as Inductor's."""
    from ..codegen.simd import range_tree_layout
    from ..codegen.triton import TritonKernel

    sv = V.graph.sizevars
    shape = inductor_shape(kernel)
    if shape is None:
        return _realize_generalized(kernel, snodes)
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
    own = kernel.show()
    kernel.replan(kernel.grid, _inductor_tree(kernel, node_schedule, red))
    if kernel.error:
        why = kernel.error
        kernel.replan(kernel.grid, natural)
        return None, f"illegal on Inductor's loop structure: {why}"
    placement_mismatch = kernel.show() != own
    coalesce = (
        analyze_memory_coalescing_for_nodes(snodes)
        if config.triton.coalesce_tiling_analysis
        else None
    )
    # the tiling is selected from the tree's normalized accesses (F);
    # Inductor's own selection (E) stays as the shadow it is compared with
    theirs = backend.get_tiling_and_scores(node_schedule, numel, rnumel, coalesce)
    if coalesce is None:
        tiling, scores = theirs
        mismatch = None
    else:
        ordered = [kernel.by_name[s.get_name()] for s in snodes]
        selected = select_tiling(
            kernel, grid, red, node_schedule, numel, rnumel, ordered
        )
        if selected is None:
            return None, "Inductor's var split does not cut at the atoms"
        (tiling, scores), norm = selected
        mismatch = tiling_mismatch(
            kernel, (tiling, scores), norm, theirs, coalesce.norm_read_writes, grid, red
        )
    features = SIMDKernelFeatures(node_schedule, numel, rnumel, coalesce)
    kwargs: dict[str, Any] = {"features": features, "tiling_scores": scores}
    kernel_type = backend.kernel_type
    kernel_type.apply_feature_required_overrides(features, kwargs)
    kwargs = V.choices.triton_kernel_kwargs(kernel_type, features, [tiling], kwargs)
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
    if inside and not persistent:
        # Inductor carries per step here (reduce in the body, unmasked fold);
        # the lowering builds the full-tile carry only
        if strict_rblock is not None:
            return None, "per-step carry (strict reduction loop)"
        from ..codegen.triton import scalar_accumulators

        n_red = sum(prefix_is_reduction(p) for p in tiling)
        if scalar_accumulators(features, scores, n_red, False, False):
            return None, "per-step carry (scalar accumulators)"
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
    for prefix, tensor_dim, grid_dim in layout:
        is_r = prefix_is_reduction(prefix)
        if is_r and not red:
            continue
        kind = "grid" if not is_r else "tile" if persistent else "seq"
        dims[prefix] = Dim(prefix, numels[prefix], kind, axis=tensor_dim)
        tails[prefix] = not _constant_mask(
            prefix,
            numels[prefix],
            is_r,
            grid_dim,
            "z" in numels,
            persistent,
            kwargs.get("optimize_mask", True),
            strict_rblock,
        )
    # Inductor's entry order: per range tree, innermost slot first
    indices: dict[str, Index] = {}
    for prefix in dims:
        for a, (p, divisor, length) in sorted(
            slots.items(), key=lambda kv: _hint(kv[1][1])
        ):
            if p == prefix:
                indices[a] = Index(a, dims[prefix], divisor, length)
    programs = math.prod(_hint(n) for _, n in pw_trees)
    kwargs.update(
        override_persistent_reduction=persistent,
        override_cooperative_reduction=False,
    )
    plan = InductorPlan(
        tiling,
        kwargs,
        persistent,
        placement_mismatch,
        mismatch,
        strict_rblock=strict_rblock,
        cooperative=bool(cooperative),
    )
    real = Realization(list(dims.values()), indices, [], programs, (), tails, plan)
    real.index_dtype = features.select_index_dtype()
    return real, ""


# ------------------------------------------- Inductor's rules on tree shapes


def _realize_generalized(
    kernel: Kernel, snodes: list[Any]
) -> tuple[Realization | None, str]:
    """A kernel Inductor has no node schedule for (a grid-reduced level, a
    member reducing part of the loop path, no grid atom), realized by
    Inductor's rules applied per level of the one loop path (stage A of
    ONE_REALIZER.md; sibling loops are stage B and stay with realize()):

    - level role, outer to inner: a level is `tile` iff the product of the
      levels tiled so far times its extent passes Inductor's persistent
      threshold for the level's access pattern (should_use_persistent_reduction:
      1024 when the level is a contiguous atom of the members' loads, else
      64) and the extent is static; otherwise `seq`, which adds nothing to the
      product. Mix-order: columns tile, rows seq; a nested group amax: groups
      seq, the group tile.
    - a single grid dim is scalar (Inductor's XBLOCK = 1 persistent idiom)
      when the path holds a tile level; no grid atom is x with numel 1.
    - prefixes: grid dims x, y, z by stride; reduce levels r0_ for the
      innermost level outward (Inductor's inner tensor axis); dims and tails
      from range_tree_layout and TritonKernel's constant-mask rule.
    - a looped kernel pins each tile level's block to its extent
      (inductor_meta["min_blocks"]); a persistent one fixes them as Inductor
      does."""
    from ..codegen.simd import range_tree_layout

    sv = V.graph.sizevars
    paths = kernel.paths()
    chain: list[str] = max((p for _, p in paths), key=len, default=[])
    for m, p in paths:
        if p != chain[: len(p)]:
            return None, f"several loop paths: {m.name} under {p}, not {chain}"
    members = kernel.members
    # the levels the loads are contiguous along (ReductionHint.INNER is about
    # the reduced variable's stride in the loads; a stride-1 store along a
    # level says nothing about reducing it)
    contiguous = OrderedSet(
        a
        for m in members
        for acc in m.accesses
        if not acc.is_write and (a := contiguous_atom(m, acc))
    )
    roles: dict[str, str] = {}
    prod = 1
    for a in chain:
        size = kernel.sizes[a]
        threshold = 1024 if a in contiguous else 64
        tile = (
            config.triton.persistent_reductions
            and size.is_Integer
            and prod * int(size) <= threshold
        )
        roles[a] = "tile" if tile else "seq"
        if tile:
            prod *= int(size)
    persistent = bool(chain) and all(roles[a] == "tile" for a in chain)
    any_tile = any(roles[a] == "tile" for a in chain)
    strides = min_strides(members)
    big = sympy.Integer(1 << 62)
    grid = sorted(kernel.grid, key=lambda a: _hint(strides.get(a, big)))
    if len(grid) > 3:
        return None, f"{len(grid)} grid atoms"
    scalar = any_tile and len(grid) <= 1
    numels: dict[str, sympy.Expr] = {}
    atom_of: dict[str, str] = {}
    for prefix, a in zip(("x", "y", "z"), grid):
        numels[prefix], atom_of[prefix] = kernel.sizes[a], a
    if not grid:
        numels["x"] = sympy.S.One  # one program: Inductor's xnumel = 1
    for i, a in enumerate(reversed(chain)):
        prefix = f"r{i}_"
        numels[prefix], atom_of[prefix] = kernel.sizes[a], a
    if len(chain) > 2:
        return None, f"{len(chain)} reduce levels (Inductor names two)"
    layout = range_tree_layout(numels, no_r_dim=not chain, no_x_dim=scalar)
    numel = sympy_product(numels[p] for p in numels if not prefix_is_reduction(p))
    rnumel = sympy_product(numels[p] for p in numels if prefix_is_reduction(p))
    dims: dict[str, Dim] = {}
    tails: dict[str, bool] = {}
    for prefix, tensor_dim, grid_dim in layout:
        is_r = prefix_is_reduction(prefix)
        a = atom_of.get(prefix)
        kind = "grid" if not is_r else roles[a]
        dims[prefix] = Dim(
            prefix,
            numels[prefix],
            kind,
            blocked=not scalar,
            axis=tensor_dim,
            contiguous=a in contiguous,
        )
        tails[prefix] = not _constant_mask(
            prefix,
            numels[prefix],
            is_r,
            grid_dim,
            "z" in numels,
            is_r and roles[a] == "tile",
            True,
            None,
        )
    indices = {a: Index(a, dims[p]) for p, a in atom_of.items()}
    features = SIMDKernelFeatures(list(snodes), numel, rnumel)
    kwargs: dict[str, Any] = {
        "features": features,
        "tiling_scores": None,
        "override_persistent_reduction": persistent,
        "override_cooperative_reduction": False,
    }
    min_blocks = {}
    if not persistent:
        for prefix, a in atom_of.items():
            if prefix_is_reduction(prefix) and roles[a] == "tile":
                min_blocks[f"{prefix.upper()}BLOCK"] = next_power_of_2(
                    int(numels[prefix])
                )
    plan = InductorPlan(
        dict(numels),
        kwargs,
        persistent,
        generalized=True,
        no_x_dim=scalar,
        min_blocks=min_blocks,
    )
    programs = _hint(numel)
    real = Realization(list(dims.values()), indices, [], programs, (), tails, plan)
    real.index_dtype = features.select_index_dtype()
    return real, ""


# ---------------------------------------------------------------- the tree's realizer


def realize(
    kernel: Kernel, min_programs: int = 1, max_configs: int = 8
) -> list[Realization]:
    """All feasible realizations of `kernel`, best first (empty = infeasible)."""
    sizes = kernel.sizes
    budget = config.triton.schedule_tree_tile_budget
    members = kernel.members
    inner = kernel.inner_atoms()
    grid = list(kernel.grid)
    if len(grid) > 3 or len(inner) > 4:
        return []
    strides = min_strides(members)
    paths = kernel.paths()
    produced = OrderedSet(b for m in members for b in m.write_bufs)
    # accesses: (numel hint, contiguous atom, buffer); the largest ones must
    # coalesce, and each distinct buffer among them is a live full-size tile
    accesses: list[tuple[int, str | None, str]] = []
    external_reads: dict[str, int] = {}
    for m in members:
        for a in m.accesses:
            atoms = (
                m.writes.get(a.buf, OrderedSet())
                if a.is_write
                else m.reads.get(a.buf, OrderedSet())
            )
            numel = math.prod(_hint(sizes[x]) for x in atoms)
            accesses.append((numel, contiguous_atom(m, a), a.buf))
            if not a.is_write and a.buf not in produced:
                external_reads[a.buf] = max(
                    external_reads.get(a.buf, 0), numel * _itemsize(a.buf)
                )
    biggest = max((n for n, _, _ in accesses), default=1)
    must_coalesce = OrderedSet(
        ca for n, ca, _ in accesses if ca is not None and n * 4 >= biggest
    )
    # stride-1 dims of the large accesses only: a row-stat store is stride-1
    # along rows but says nothing about how rows should be tiled
    contiguous = must_coalesce
    live = max(1, len(OrderedSet(b for n, _, b in accesses if n * 4 >= biggest)))
    tile_only = OrderedSet(
        a for m in members if m.rtype in MULTI_OUTPUT_REDUCTIONS for a in m.reduced
    )
    out: list[Realization] = []
    for blocked in itertools.product((False, True), repeat=len(grid)):
        grid_blocked = dict(zip(grid, blocked))
        if any(a in must_coalesce and not grid_blocked[a] for a in grid):
            continue
        for modes in itertools.product(("tile", "seq"), repeat=len(inner)):
            mode = dict(zip(inner, modes))
            if any(mode[a] == "tile" and not sizes[a].is_Integer for a in inner):
                continue
            if any(mode[a] == "seq" for a in tile_only):
                continue
            ok = True
            for m, path in paths:
                elems = math.prod(
                    next_power_of_2(int(sizes[a])) for a in path if mode[a] == "tile"
                )
                elems *= math.prod(8 for a in grid if grid_blocked[a])
                if elems > budget:
                    ok = False
                for i, a in enumerate(path):
                    if a in m.reduced and mode[a] == "seq":
                        if any(
                            b in m.parallel and mode[b] != "tile" for b in path[i + 1 :]
                        ):
                            ok = False
            if not ok:
                continue
            passes = 0
            for buf, nbytes in external_reads.items():
                passes += nbytes * _passes(kernel, buf, mode)
            dims, atom_dim = _make_dims(
                kernel, grid, grid_blocked, inner, mode, strides, contiguous
            )
            score = score_dims(kernel, dims, atom_dim)
            # a tensor spans the blocked grid dims plus the dims of one path
            spans = [
                [a for a in grid if grid_blocked[a]] + list(path) for _, path in paths
            ]
            cfgs = [
                c
                for c in _configs(dims, spans, max_configs, live)
                if _grid_fits(dims, c)
            ]
            if not cfgs:
                continue
            programs = max(_programs(dims, c) for c in cfgs)
            if programs < min_programs:
                continue
            n_contig_tile = sum(
                1 for a in inner if a in contiguous and mode[a] == "tile"
            )
            n_seq = sum(1 for a in inner if mode[a] == "seq")
            # the smallest config bounds the register pressure autotuning can
            # fall back to; the largest bounds the work per step it can reach
            step = min(_elems(spans, c.blocks) for c in cfgs)
            big = max(_elems(spans, c.blocks) for c in cfgs)
            pressure = max(0, step * live - REG_BUDGET_ELEMS)
            # coalescing first (Inductor's tiling score), then the realizer's
            # own terms: passes over external bytes, register pressure, work
            # per step
            cost = (
                -score.value,
                passes,
                pressure,
                max(0, MIN_TILE - big),
                -n_contig_tile,
                n_seq,
                step,
            )
            indices = {a: Index(a, d) for a, d in atom_dim.items()}
            out.append(
                Realization(
                    dims,
                    indices,
                    cfgs,
                    programs,
                    cost,
                    _tails(dims, cfgs),
                    scores=score.by_dim,
                )
            )
    out.sort(key=lambda r: r.cost)
    return out


def _tails(dims: list[Dim], cfgs: list[LaunchConfig]) -> dict[str, bool]:
    """A tile's block is next_pow2(extent), so only a non-pow2 extent has a
    tail; a seq or blocked grid dim has one unless every config's block
    divides the extent; scalar grid dims never do."""
    out = {}
    for d in dims:
        if d.kind == "grid" and not d.blocked:
            out[d.name] = False
        elif d.kind == "tile":
            out[d.name] = not _is_pow2(d.extent)
        else:
            out[d.name] = not d.extent.is_Integer or any(
                int(d.extent) % c.blocks[d.name] for c in cfgs
            )
    return out


def _passes(kernel: Kernel, buf: str, mode: dict[str, str]) -> int:
    keys: OrderedSet[tuple[int, ...]] = OrderedSet()

    def walk(t: Any, key: tuple[int, ...]) -> None:
        if isinstance(t, Leaf):
            if buf in t.member.read_bufs:
                keys.add(key)
            return
        key2 = key + (id(t),) if mode[t.atom] == "seq" else key
        for ch in t.children:
            walk(ch, key2)

    for t in kernel.root:
        walk(t, ())
    return max(1, len(keys))


def _make_dims(kernel, grid, grid_blocked, inner, mode, strides, contiguous):
    big = sympy.Integer(1 << 62)

    def stride_hint(a: str) -> int:
        return _hint(strides.get(a, big))

    grid_sorted = sorted(grid, key=stride_hint)  # smallest stride -> program_id(0)
    inner_sorted = sorted(inner, key=lambda a: -stride_hint(a))  # contiguous last
    dims: list[Dim] = []
    atom_dim: dict[str, Dim] = {}
    for a in grid_sorted:
        d = Dim(
            a,
            kernel.sizes[a],
            "grid",
            blocked=grid_blocked[a],
            contiguous=a in contiguous,
        )
        dims.append(d)
        atom_dim[a] = d
    for a in inner_sorted:
        d = Dim(a, kernel.sizes[a], mode[a], contiguous=a in contiguous)
        dims.append(d)
        atom_dim[a] = d
    # tensor axes: blocked grid dims first, then inner dims, contiguous one last
    with_axis = [d for d in dims if d.kind == "grid" and d.blocked] + [
        d for d in dims if d.kind != "grid"
    ]
    for axis, d in enumerate(with_axis):
        d.axis = axis
    return dims, atom_dim


def _elems(spans: list[list[str]], blocks: dict[str, int]) -> int:
    """Elements of the largest tensor of one step: the product of the blocks
    along one span (blocked grid dims plus the dims of one path)."""
    return max((math.prod(blocks.get(a, 1) for a in span) for span in spans), default=1)


def _programs_per_dim(dims: list[Dim], cfg: LaunchConfig) -> list[int]:
    out = []
    for d in dims:
        if d.kind != "grid":
            continue
        n = _hint(d.extent)
        out.append(-(-n // cfg.blocks[d.name]) if d.blocked else n)
    return out


def _programs(dims: list[Dim], cfg: LaunchConfig) -> int:
    return math.prod(_programs_per_dim(dims, cfg))


def _grid_fits(dims: list[Dim], cfg: LaunchConfig) -> bool:
    """program_id(1) and program_id(2) are capped by the launch API."""
    return all(n <= get_max_y_grid() for n in _programs_per_dim(dims, cfg)[1:])


BLOCKS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)


def _configs(
    dims: list[Dim], spans: list[list[str]], max_configs: int, live: int
) -> list[LaunchConfig]:
    """Blocks for the tunable dims (seq and blocked grid), chosen jointly:
    every pow2 combination whose step fits MAX_TILE_PER_STEP, ranked by
    register pressure of `live` full tiles, then by reaching MIN_TILE elements
    per step, then by the smallest such step, then by balance between the
    dims. Best combinations first, each with its warp/stage variants."""
    fixed = {d.name: next_power_of_2(int(d.extent)) for d in dims if d.kind == "tile"}
    tunable = [d for d in dims if d.kind == "seq" or (d.kind == "grid" and d.blocked)]
    options = []
    for d in tunable:
        lo = 16 if d.contiguous else 2
        cap = next_power_of_2(int(d.extent)) if d.extent.is_Integer else BLOCKS[-1]
        cands = [b for b in BLOCKS if lo <= b <= cap]
        options.append(cands or [min(lo, cap)])
    ranked = []
    for choice in itertools.product(*options) if options else [()]:
        blocks = dict(fixed)
        for d, b in zip(tunable, choice):
            blocks[d.name] = b
        elems = _elems(spans, blocks)
        if elems > MAX_TILE_PER_STEP:
            continue
        pressure = max(0, elems * live - REG_BUDGET_ELEMS)
        balance = max(choice) // min(choice) if choice else 1
        ranked.append((pressure, max(0, MIN_TILE - elems), elems, balance, blocks))
    ranked.sort(key=lambda t: t[:4])
    stages = [1, 2] if any(d.kind == "seq" for d in dims) else [1]
    cfgs: list[LaunchConfig] = []
    for _, _, elems, _, blocks in ranked:
        warps = (
            [8, 16]
            if elems >= MAX_TILE_PER_STEP
            else [4, 8]
            if elems >= MIN_TILE
            else [2, 4]
        )
        # fewer warps than the live tiles need would spill for certain
        need = next_power_of_2(-(-elems * live // REGS_PER_WARP))
        warps = sorted(OrderedSet(min(16, max(w, need)) for w in warps))
        for w in warps:
            for s in stages:
                cfgs.append(LaunchConfig(blocks, w, s))
        if len(cfgs) >= max_configs:
            break
    if not cfgs:
        blocks = dict(fixed)
        for d in tunable:
            blocks[d.name] = 16 if d.contiguous else 4
        cfgs = [LaunchConfig(blocks, 4, 1)]
    return cfgs[:max_configs]


def split_chunk(rows: int, device: torch.device) -> int:
    """Rows per program for the split move: Inductor's mix-order
    `_pick_split_size` (one program per ~8 waves of SMs over the rows, a
    power of two clamped to [16, 128]; `mix_order_reduction_split_size`
    overrides)."""
    if config.triton.mix_order_reduction_split_size is not None:
        return config.triton.mix_order_reduction_split_size
    num_sm = DeviceProperties.create(device).multi_processor_count
    chunk = max(last_power_of_2(rows // (num_sm * 8)), 16)
    return min(chunk, 128)


__all__ = [
    "InductorPlan",
    "LaunchConfig",
    "Realization",
    "inductor_shape",
    "realize",
    "realize_inductor",
    "split_chunk",
]
