"""Realization of a schedule tree: grid / tile / seq per dim, launch configs, cost.

A pure function of the tree, recomputed whenever the tree changes and frozen
only at codegen. Enumerates tile/seq per inner atom under three constraints
(static extent for tiles, a per-program register budget, and a reduction over
a seq atom needs the parallel atoms nested inside it as tiles for its carried
accumulator), ranks by a small cost (HBM passes over inputs, then tiles on
contiguous dims, then fewer loops, then smaller tiles) and derives a short
list of launch configs for autotuning.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from typing import Any

import sympy

import torch

from .. import config
from ..runtime.runtime_utils import next_power_of_2
from ..virtualized import V
from .loopir import Dim
from .structure import contiguous_atom, Kernel, Leaf, Loop, min_strides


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
    programs: int  # hint
    cost: tuple[Any, ...]

    def mode(self, atom: str) -> str:
        return self.atom_dim[atom].kind


def _hint(e: sympy.Expr) -> int:
    return V.graph.sizevars.optimization_hint(e)


def _itemsize(m: Any, buf: str) -> int:
    try:
        return V.graph.get_dtype(buf).itemsize
    except Exception:
        return 4


def realize(kernel: Kernel, max_configs: int = 8) -> list[Realization]:
    """All feasible realizations of `kernel`, best first (empty = infeasible)."""
    sizes = kernel.sizes
    budget = config.triton.schedule_tree_tile_budget
    members = kernel.members
    inner = kernel.inner_atoms()
    strides = min_strides(members)
    contiguous: set[str] = set()
    for m in members:
        for a in m.accesses:
            if (ca := contiguous_atom(m, a)) is not None:
                contiguous.add(ca)
    grid = list(kernel.grid)
    if len(grid) > 3:
        return []
    grid_blocked = {a: a in contiguous for a in grid}
    paths = kernel.paths()
    # buffers read by members, with bytes, for the pass count
    external_reads: dict[str, int] = {}
    produced = {b for m in members for b in m.write_bufs}
    for m in members:
        for a in m.accesses:
            if a.is_write or a.buf in produced:
                continue
            numel = math.prod(_hint(sizes[x]) for x in m.reads.get(a.buf, ()))
            external_reads[a.buf] = max(external_reads.get(a.buf, 0), numel * _itemsize(m, a.buf))
    out: list[Realization] = []
    if len(inner) > 8:
        return out
    for modes in itertools.product(("tile", "seq"), repeat=len(inner)):
        mode = dict(zip(inner, modes))
        if any(mode[a] == "tile" and not sizes[a].is_Integer for a in inner):
            continue
        ok = True
        tile_elems = 1
        for m, path in paths:
            elems = math.prod(next_power_of_2(int(sizes[a])) for a in path if mode[a] == "tile")
            elems *= math.prod(32 for a in grid if grid_blocked[a])
            tile_elems = max(tile_elems, elems)
            if elems > budget:
                ok = False
            for i, a in enumerate(path):
                if a in m.reduced and mode[a] == "seq":
                    if any(b in m.parallel and mode[b] != "tile" for b in path[i + 1 :]):
                        ok = False
        if not ok:
            continue
        # pass count: a buffer read under different seq-loop instances is re-read
        passes = 0
        for buf, nbytes in external_reads.items():
            keys: set[tuple[int, ...]] = set()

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
            passes += nbytes * max(1, len(keys))
        dims, atom_dim = _make_dims(kernel, grid, grid_blocked, inner, mode, strides, contiguous)
        programs = 1
        for a in grid:
            programs *= -(-_hint(sizes[a]) // 32) if grid_blocked[a] else _hint(sizes[a])
        n_contig_tile = sum(1 for a in inner if a in contiguous and mode[a] == "tile")
        n_seq = sum(1 for a in inner if mode[a] == "seq")
        cost = (passes, -n_contig_tile, n_seq, tile_elems)
        out.append(Realization(dims, atom_dim, _configs(dims, sizes, atom_dim, tile_elems, max_configs), programs, cost))
    out.sort(key=lambda r: r.cost)
    return out


def _make_dims(kernel, grid, grid_blocked, inner, mode, strides, contiguous):
    cmp = kernel.cmp
    big = sympy.Integer(1 << 62)

    def stride_hint(a: str) -> int:
        return _hint(strides.get(a, big))

    grid_sorted = sorted(grid, key=stride_hint)  # smallest stride -> program_id(0)
    inner_sorted = sorted(inner, key=lambda a: -stride_hint(a))  # contiguous last
    dims: list[Dim] = []
    atom_dim: dict[str, Dim] = {}
    for a in grid_sorted:
        d = Dim(a, kernel.sizes[a], "grid", blocked=grid_blocked[a], contiguous=a in contiguous)
        dims.append(d)
        atom_dim[a] = d
    for a in inner_sorted:
        d = Dim(a, kernel.sizes[a], mode[a], contiguous=a in contiguous)
        dims.append(d)
        atom_dim[a] = d
    axis = 0
    # tensor axes: blocked grid dims after inner dims so the contiguous dim stays last
    for d in [d for d in dims if d.kind != "grid"] + [d for d in dims if d.kind == "grid" and d.blocked]:
        d.axis = axis
        axis += 1
    if any(d.kind == "grid" and d.blocked and not d.contiguous for d in dims):
        pass
    del cmp
    return dims, atom_dim


def _configs(dims, sizes, atom_dim, tile_elems, max_configs) -> list[LaunchConfig]:
    fixed: dict[str, int] = {}
    seq_dims: list[Dim] = []
    for d in dims:
        if d.kind == "tile":
            fixed[d.name] = next_power_of_2(int(d.extent))
        elif d.kind == "seq":
            seq_dims.append(d)
    grid_blocked = [d for d in dims if d.kind == "grid" and d.blocked]
    base_tile = math.prod(fixed.values()) if fixed else 1
    grid_opts = [32, 64] if grid_blocked else [1]
    seq_opts: list[list[int]] = []
    for d in seq_dims:
        lo = 16 if d.contiguous else 2
        cands = [b for b in (2, 4, 8, 16, 32, 64, 128) if b >= lo and 1024 <= base_tile * b <= 16384]
        if not cands:
            cands = [lo] if base_tile * lo <= 16384 else [max(1, 16384 // base_tile)]
        seq_opts.append(cands[:3])
    cfgs: list[LaunchConfig] = []
    for gb in grid_opts:
        for seq_choice in itertools.product(*seq_opts) if seq_opts else [()]:
            blocks = dict(fixed)
            for d in grid_blocked:
                blocks[d.name] = gb
            for d, b in zip(seq_dims, seq_choice):
                blocks[d.name] = b
            elems = math.prod(blocks.values()) if blocks else 1
            if elems > 16384:
                continue
            warps = [8, 16] if elems >= 16384 else [4, 8] if elems >= 2048 else [2, 4]
            stages = [1, 2] if seq_dims else [1]
            for w in warps:
                for s in stages:
                    cfgs.append(LaunchConfig(blocks, w, s))
    if not cfgs:
        blocks = dict(fixed)
        for d in grid_blocked:
            blocks[d.name] = 32
        for d in seq_dims:
            blocks[d.name] = 16 if d.contiguous else 4
        cfgs = [LaunchConfig(blocks, 4, 1)]
    # keep the list short: spread picks across the enumeration
    if len(cfgs) > max_configs:
        step = len(cfgs) / max_configs
        cfgs = [cfgs[int(i * step)] for i in range(max_configs)]
    return cfgs


def split_chunk(itemsize: int, row_bytes_elems: sympy.Expr) -> int:
    """Rows per program for the split move: enough rows that one program
    streams ~schedule_tree_split_bytes, clamped to [16, 256], power of two."""
    row_bytes = max(1, _hint(row_bytes_elems) * itemsize)
    rows = config.triton.schedule_tree_split_bytes // row_bytes
    return max(16, min(256, 1 << max(0, int(math.log2(max(rows, 1))))))


__all__ = ["LaunchConfig", "Realization", "realize", "split_chunk"]
