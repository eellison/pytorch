"""Realization of a schedule tree: grid / tile / seq per dim, launch configs, cost.

A pure function of the tree, recomputed whenever the tree changes and frozen
only at codegen. Enumerates, per grid atom, scalar (one index per program) or
blocked (a tensor axis of XBLOCK indices), and per inner atom tile or seq,
under the constraints: tiles need a static extent; one program's tiles fit a
register budget; a reduction over a seq atom carries an accumulator over the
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
from typing import Any

import sympy

from torch.utils._ordered_set import OrderedSet

from .. import config
from ..runtime.runtime_utils import get_max_y_grid, next_power_of_2
from ..virtualized import V
from .loopir import Dim
from .structure import (
    contiguous_atom,
    Kernel,
    Leaf,
    min_strides,
    MULTI_OUTPUT_REDUCTIONS,
)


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
class Realization:
    dims: list[Dim]
    atom_dim: dict[str, Dim]
    configs: list[LaunchConfig]
    programs: int  # hint, for the config with the most programs
    cost: tuple[Any, ...]


def _hint(e: sympy.Expr) -> int:
    return V.graph.sizevars.optimization_hint(e)


def _itemsize(buf: str) -> int:
    try:
        return V.graph.get_dtype(buf).itemsize
    except Exception:
        return 4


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
            cost = (
                passes,
                pressure,
                max(0, MIN_TILE - big),
                -n_contig_tile,
                n_seq,
                step,
            )
            out.append(Realization(dims, atom_dim, cfgs, programs, cost))
    out.sort(key=lambda r: r.cost)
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


def split_chunk(itemsize: int, row_elems: sympy.Expr) -> int:
    """Rows per program for the split move: enough rows that one program
    streams ~schedule_tree_split_bytes, clamped to [16, 256], power of two."""
    row_bytes = max(1, _hint(row_elems) * itemsize)
    rows = config.triton.schedule_tree_split_bytes // row_bytes
    return max(16, min(256, 1 << max(0, int(math.log2(max(rows, 1))))))


__all__ = ["LaunchConfig", "Realization", "realize", "split_chunk"]
