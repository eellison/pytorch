"""Triton configs of a tree-planned kernel, from its structure.

The realization decides every block the structure fixes (a tile tree's block
is its extent, a chunked grid dim's its chunk) and enumerates the rest here
from size hints: the lane block (the stride-1 atom of the largest accesses,
from one 128-byte line per lane up to the extent), the grid block, and
num_warps / num_stages from the per-program tile. Per-program register state
(tile elements times live fp32 values per element) bounds both the
persistent decision and the candidates (agent_space/CONFIG_DESIGN.md).
"""

from __future__ import annotations

import dataclasses
import math

from torch.utils._ordered_set import OrderedSet

from ..runtime.runtime_utils import next_power_of_2
from ..runtime.triton_heuristics import _num_warps


# fp32 values per program: 32 KB of registers, eight resident programs in an
# H100's 256 KB register file (four at A100's 64 K regs per SM)
PERSISTENT_STATE_BUDGET = 8192
# a looped step streams its tile: the carries persist, the step's loads die
# with it; 64 regs per thread at 512 threads (the sink backward's lane 256 at
# 16 warps fits, 512 spills: agent_space/sink/run_cfgs.log)
LOOP_STATE_BUDGET = 32768
MAX_LANE_BLOCK = 2048
ACC_WIDTH = {
    "welford_reduce": 3,
    "welford_combine": 3,
    "argmax": 2,
    "argmin": 2,
    "online_softmax_reduce": 2,
}


def lane_floor(extent_hint: int, elem_bytes: int) -> int:
    """Elements per lane that fetch a full 128-byte line (a 32-lane warp at
    least), capped at the extent."""
    return min(next_power_of_2(extent_hint), max(32, 128 // elem_bytes))


@dataclasses.dataclass
class ConfigInputs:
    """What the candidate set is a function of; size hints only."""

    grid: list[tuple[str, int, int | None]]  # (prefix, pow2 hint, pinned block)
    nest_tile: int  # the largest tile product of one loop nest (tile trees)
    loops: dict[str, int]  # seq reduce tree -> pow2 hint
    lane: tuple[str, int] | None  # (prefix, floor): a grid or seq tree
    live: int  # live fp32 values per tile element
    persistent: bool
    no_x_dim: bool
    programs: int
    sms: int
    max_autotune: bool = False
    # the tile product on the lane's own nest: a looped step's tensors span
    # the grid and that nest alone (a sibling nest's tile is a size-1 axis)
    lane_tile: int | None = None


def _ladder(start: int, limit: int, n: int = 4) -> list[int]:
    out = []
    v = start
    while v <= limit and len(out) < n:
        out.append(v)
        v *= 4
    return out or [min(start, limit)]


def _grid_blocks(inp: ConfigInputs) -> list[dict[str, int]]:
    """The grid block tuples: a pinned chunk is fixed, the lane grid dim takes
    its floor and up, one other unpinned grid dim varies while two waves of
    programs remain; the rest are 1."""
    waves = max(1, inp.programs // (2 * inp.sms))
    lane = inp.lane[0] if inp.lane is not None else None
    fixed: dict[str, int] = {}
    free: list[tuple[str, int]] = []
    for prefix, hint, pinned in inp.grid:
        if pinned is not None:
            fixed[prefix] = pinned
        elif inp.no_x_dim or hint == 1:
            fixed[prefix] = 1
        else:
            free.append((prefix, hint))
    if not free:
        return [fixed]
    varying, hint = next(((p, h) for p, h in free if p == lane), free[0])
    fixed.update({p: 1 for p, _ in free if p != varying})
    if inp.lane is not None and varying == lane:
        values = [inp.lane[1] * m for m in (1, 2, 4)]
    else:
        values = [1, 2, 4, 8, 16]
    values = [v for v in values if v <= hint and (v <= waves or v == values[0])]
    return [{**fixed, varying: v} for v in values]


def _state(blocks: dict[str, int], inp: ConfigInputs) -> int:
    tile = inp.nest_tile if inp.persistent or inp.lane_tile is None else inp.lane_tile
    return math.prod(blocks.values()) * tile * inp.live


def candidates(inp: ConfigInputs) -> list[dict[str, int]]:
    """The structural candidate list: block kwargs with num_warps and
    num_stages; the first entry is the primary pick."""
    grids = _grid_blocks(inp)
    budget = PERSISTENT_STATE_BUDGET if inp.persistent else LOOP_STATE_BUDGET
    out: list[dict[str, int]] = []
    if inp.persistent:
        for g in grids:
            if out and _state(g, inp) > budget:
                continue
            elems = math.prod(g.values()) * inp.nest_tile
            warps = _num_warps(elems // 128, max_num_warps=8, min_num_warps=1)
            out.append({**_kw(g), "num_warps": warps, "num_stages": 1})
        if inp.nest_tile <= 1024:
            # one warp reduces its tile in registers (no shared memory), as
            # Inductor's persistent INNER pick
            out.append({**out[0], "num_warps": 1})
        cap = 6 if inp.max_autotune else 4
        return _unique(out)[:cap]
    lane = inp.lane[0] if inp.lane is not None else None
    loops = dict.fromkeys(inp.loops, 1)
    if lane in inp.loops:
        ladder = _ladder(inp.lane[1], min(inp.loops[lane], MAX_LANE_BLOCK))  # type: ignore[index]
    elif inp.loops and lane is None:
        # no contiguous access: the first seq tree takes the ladder from 1
        lane = next(iter(inp.loops))
        ladder = _ladder(1, min(inp.loops[lane], MAX_LANE_BLOCK))
    else:
        ladder = [1]
    lane_is_reduce = lane in inp.loops
    for g in grids:
        for block in ladder:
            blocks = {**g, **loops}
            if lane_is_reduce:
                blocks[lane] = block  # type: ignore[index]
            if _state(blocks, inp) > budget and (out or block != ladder[0]):
                continue
            tile = inp.lane_tile if inp.lane_tile is not None else inp.nest_tile
            elems = math.prod(blocks.values()) * tile
            warps = _num_warps(elems // 128, max_num_warps=16, min_num_warps=2)
            out.append({**_kw(blocks), "num_warps": warps, "num_stages": 1})
    out = _unique(out)
    # the primary pick: the smallest grid block with the widest lane under budget
    first_grid = _kw(grids[0])
    primary = max(
        (c for c in out if all(c[k] == v for k, v in first_grid.items())),
        key=lambda c: c.get(f"{lane.upper()}BLOCK", 0) if lane else 0,
        default=out[0],
    )
    out.remove(primary)
    out.insert(0, primary)
    cap = 16 if inp.max_autotune else 6
    out = out[:cap]
    out.insert(1, {**primary, "num_stages": 2})
    return out


def _kw(blocks: dict[str, int]) -> dict[str, int]:
    return {f"{p.upper()}BLOCK": b for p, b in blocks.items()}


def _unique(configs: list[dict[str, int]]) -> list[dict[str, int]]:
    seen: OrderedSet[tuple[tuple[str, int], ...]] = OrderedSet()
    out = []
    for c in configs:
        key = tuple(sorted(c.items()))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def live_estimate(reductions: list[str | None], shared_reads: int) -> int:
    """Live fp32 values per tile element of one persistent loop nest: its
    reductions' accumulators plus the loaded buffers two or more of its
    members read (one CSE'd tile each); at least two (a load and a result)."""
    acc = sum(ACC_WIDTH.get(r, 1) for r in reductions if r is not None)
    return max(2, acc + shared_reads)


def step_live(reductions: list[str | None]) -> int:
    """Live fp32 values per element of one looped step: the carries plus the
    step's own input tile (its loads die with the step)."""
    return 1 + sum(ACC_WIDTH.get(r, 1) for r in reductions if r is not None)


__all__ = [
    "ConfigInputs",
    "LOOP_STATE_BUDGET",
    "PERSISTENT_STATE_BUDGET",
    "candidates",
    "lane_floor",
    "live_estimate",
    "step_live",
]
