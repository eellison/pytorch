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
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Mapping

from torch.utils._ordered_set import OrderedSet

from ..runtime.hints import DeviceProperties
from ..runtime.runtime_utils import is_power_of_2, next_power_of_2
from ..runtime.triton_heuristics import _num_warps


# live fp32 values per thread of a persistent program: a quarter of the
# register file at the generator's eight warps, four such blocks per SM. The
# per-program budget above admitted a 4096-element tile at live 2 and refused
# a 1024-element one at live 10, while the thread count scales with the tile
# up to eight warps: 16 elements per thread of the first (80 live at the
# QK-norm + RoPE prologue's five, spilling) against four of the second (40)
REGS_PER_THREAD = 64
# a looped step streams its tile: the carries persist, the step's loads die
# with it; 64 regs per thread at 512 threads (the sink backward's lane 256 at
# 16 warps fits, 512 spills: agent_space/sink/run_cfgs.log)
LOOP_STATE_BUDGET = 32768
# the same budget per thread: the program budget at the eight warps it was
# measured for (128 words a thread); what the emitted candidates and the
# invariant are held to (Fable, f_regs9: a per-program budget misreads a
# 16-warp step by two)
LOOP_STATE_BUDGET_PER_THREAD = LOOP_STATE_BUDGET // (32 * 8)
# the widest lane block offered: the loop budget's own cap at 16 warps and
# live 1 (32768 / 16), and the runtime's reduction tile budget halves blocks
# above it (TRITON_MAX_BLOCK); the sink backward's sweep spilled at 512 with
# three carries, under this cap by the budget already
MAX_LANE_BLOCK = 2048

# the device's grid per launch axis (cudaDeviceProp maxGridSize, as Inductor's
# generators hold it): blocks along x, y and z
MAX_GRID = {"x": 2**31 - 1, "y": 65535, "z": 65535}

# programs per SM that keep a streaming program's bandwidth saturated: the
# held move's persistent-grid candidate cuts its rows to this many programs
# (an occupancy policy: with w waves of programs the tail wave idles at
# most 1/w of the device; eight is where the catalog's held rows stopped
# gaining, Q_fp8_tensorwise_2k / Q_nvfp4_global)
PERSISTENT_WAVES = 8

# A streaming program's issue rate, in emitted statements per element per
# second: the device's SMs times 128 fp32 lanes at about 1.7 GHz. A
# provisional constant of the post-pass's cost terms (fusion.issue_traffic,
# retile), beside fusion.LAUNCH_GAP_S.
ISSUE_LANES_PER_SM = 128
ISSUE_CLOCK_HZ = 1.7e9
ACC_WIDTH = {
    "welford_reduce": 3,
    "welford_combine": 3,
    "argmax": 2,
    "argmin": 2,
    "online_softmax_reduce": 2,
}


def persistent_programs(device: Any) -> int:
    """The fewest programs that keep the device's bandwidth saturated for a
    streaming program: PERSISTENT_WAVES blocks per SM (the autotuner may widen
    it, as a candidate like RSPLIT_SIZE)."""

    return PERSISTENT_WAVES * DeviceProperties.create(device).multi_processor_count


def program_tile(
    grid: int,
    tiles: Mapping[str, int],
    loops: Mapping[str, int],
    floors: Mapping[str, int] | None = None,
) -> int:
    """The elements one program's tile holds for one materialized value: the
    grid block times the padded extent of each tile tree the value spans
    times the nest's loop blocks, each no lower than its floor (the runtime
    raises a block to its floor before compiling). Per value, not per
    kernel: sibling persistent trees are separate tensors in the emitted
    kernel (every value keeps the shape of the dims it spans; the emitted
    RBLOCK = R0_BLOCK * R1_BLOCK * ... is a numel constant), so a caller
    passes the trees one value spans -- the realization a path's own tiles,
    the generator a nest's own (Nest.tile) -- and the kernel's state is the
    maximum over its values. The one definition every budget reads: the
    realization's tile roles, the generator's candidates and the model's
    state; the invariant restates it from the emitted text. A 1024-tile
    beside loops of 8 and a floored 4 is 32K (the LN backward one-program
    kernel that tripped LLVM); three 256-wide siblings are a 256-element
    tile, not 2^24 (T7b)."""
    floors = floors or {}
    out = grid
    for p, n in tiles.items():
        out *= max(int(n), floors.get(p, 1))
    for p, b in loops.items():
        out *= max(int(b), floors.get(p, 1))
    return out


def persistent_fits(elems: int, live: int) -> bool:
    """Whether a persistent program of `elems` tile elements holding `live`
    values per element fits REGS_PER_THREAD at the generator's warps for the
    tile (one per 128 elements, one to eight)."""
    warps = _num_warps(max(1, elems // 128), max_num_warps=8, min_num_warps=1)
    return -(-elems // (32 * warps)) * live <= REGS_PER_THREAD


def lane_floor(extent_hint: int, elem_bytes: int) -> int:
    """Elements per lane that fetch a full 128-byte line (a 32-lane warp at
    least), capped at the extent."""
    return min(next_power_of_2(extent_hint), max(32, 128 // elem_bytes))


def held_tile(
    ranges: list[int],
    elem_bytes: int,
    device: Any,
    contiguous: list[bool] | None = None,
) -> list[int]:
    """Rows per var of a held member's tile (the held move, fusion's
    _tiled_hold): the lane floor on every var some access runs along (a line
    of the member's smallest element; a var nobody touches contiguously pays
    for rows with nothing, so it gets one), then the innermost var doubled,
    within its extent, until about two waves of programs remain
    (persistent_programs). The var order is the member's, outer to inner;
    programs are the product of ceil(extent / rows)."""
    touched = contiguous if contiguous is not None else [True] * len(ranges)
    rows = [lane_floor(n, elem_bytes) if c else 1 for n, c in zip(ranges, touched)]
    if not rows:
        return rows
    waves = 2 * persistent_programs(device)

    def programs() -> int:
        return math.prod(-(-n // r) for n, r in zip(ranges, rows))

    while rows[-1] * 2 <= next_power_of_2(ranges[-1]) and programs() > waves:
        rows[-1] *= 2
    return rows


@dataclasses.dataclass(frozen=True)
class Nest:
    """One loop nest of the kernel: the product of its tile trees (body
    constants), its seq trees outer to inner, the fp32 values per element
    live in one of its steps (its carries and the step's loads), and the
    full-line floor of its innermost seq tree (the kernel's lane floor when
    that tree is the lane, else 1). Sequential nests do not add state: the
    kernel's per-program state is the largest nest's."""

    tile: int
    loops: tuple[str, ...]
    live: int
    floor: int = 1


@dataclasses.dataclass
class ConfigInputs:
    """What the candidate set is a function of; size hints only."""

    grid: list[tuple[str, int, int | None]]  # (prefix, pow2 hint, pinned block)
    nests: list[Nest]
    hints: dict[str, int]  # seq tree -> pow2 hint
    lane: tuple[str, int] | None  # (prefix, floor) of the lane when it is a grid dim
    persistent: bool
    no_x_dim: bool
    programs: int
    sms: int
    max_autotune: bool = False
    elem_bytes: int = 4  # of the lane's accesses: bytes in flight per step
    # the output lane floor: (prefix, floor) of the block that extends a
    # store's short contiguous run to a full 128-byte line (DIM1_TARGET.md)
    store_floor: tuple[str, int] | None = None
    # loop tree -> the floor the runtime raises its block to (min_blocks)
    floors: dict[str, int] = dataclasses.field(default_factory=dict)


SECTOR = 32  # bytes: the DRAM sector, the unit a strided access pays per element
SECTOR_LINE = 128  # bytes: a store's run per program should fill a line


def store_floor_of(store_lane: tuple[str, int, int] | None) -> tuple[str, int] | None:
    """The realizer's InductorPlan.store_lane (block name, run bytes per
    program, element bytes) as the generator's floor on that block:
    ceil(128 / run_bytes), 1 when the run already fills a line."""
    if store_lane is None:
        return None
    block, run_bytes, _ = store_lane
    # a Triton block is a power of two: a 48-byte run asks for 3 rows and
    # gets 4 (the integration sweep's R1_BLOCK = 10 / R0_BLOCK = 3)
    floor = next_power_of_2(-(-SECTOR_LINE // max(1, run_bytes)))
    prefix = block[: -len("BLOCK")].lower()
    return (prefix, floor) if floor > 1 else None


# Little's law per program and step: the bandwidth-delay product of one SM
# (H100: ~3 TB/s x 0.44 us round trip over 132 SMs, 10 KB) spread over the
# warps that share it, measured at about 1 KB per warp by the mix-order
# agent's streaming model; a step keeps warps x this many bytes in flight
BYTES_IN_FLIGHT_PER_WARP = 1024
# elements of one program's tile that an output-lane floor may ask for: the
# dim1 cast's [128 x 64] band (16 per thread at 16 warps); the flat-grid dual
# cast's floor of 64 tiles of 1024 (64 K elements per program) spilled to 15 ms
MAX_PROGRAM_ELEMS = 8192


def _ladder(start: int, limit: int, n: int = 4) -> list[int]:
    out = []
    v = start
    while v <= limit and len(out) < n:
        out.append(v)
        v *= 4
    return out or [min(start, limit)]


def grid_floor(prefix: str, hint: int) -> int:
    """The smallest block of a grid dim whose program count fits the
    device's grid (MAX_GRID per launch axis): ceil(hint / max) as a power
    of two. The realizer declines a dim no admissible block fits
    (realization.launch_exceeds); Inductor's generators scale their own
    blocks the same way (_check_max_grid_x)."""
    return next_power_of_2(-(-hint // MAX_GRID[prefix]))


def _grid_blocks(inp: ConfigInputs) -> list[dict[str, int]]:
    """The grid block tuples: a pinned chunk is fixed, the lane grid dim takes
    its floor and up, the output lane's dim (a store whose run is shorter
    than a line) its floor, one other unpinned grid dim varies while two
    waves of programs remain; the rest are 1, every dim at least the block
    its extent needs to fit the device grid. The floors hold together: the
    band of the dim1 mxfp8 cast is the lane's 64 columns by the store's 4
    row groups in one program."""
    waves = max(1, inp.programs // (2 * inp.sms))
    lane = inp.lane[0] if inp.lane is not None else None
    store = inp.store_floor
    fixed: dict[str, int] = {}
    free: list[tuple[str, int]] = []
    for prefix, hint, pinned in inp.grid:
        # never a block above the dim's extent: at extent 1 TritonKernel
        # spells the index as a scalar and check_config refuses any other
        if pinned is not None:
            fixed[prefix] = min(pinned, hint)
        elif inp.no_x_dim or hint == 1:
            fixed[prefix] = 1
        else:
            free.append((prefix, hint))
    if not free:
        return [fixed]
    device_floor = {p: grid_floor(p, h) for p, h in free}
    hints = dict(free)
    if lane in hints:
        varying = lane
    elif store is not None and store[0] in hints:
        varying = store[0]
    else:
        varying = free[0][0]
    hint = hints[varying]
    # the output lane's floor costs a whole tile per row of its dim (a grid
    # atom's row is the nest's tile): cut it while the program's tile, at the
    # lane's floor, exceeds MAX_PROGRAM_ELEMS; a floor cut to 1 is none
    unit = max((n.tile * (n.floor if n.loops else 1) for n in inp.nests), default=1)
    unit *= inp.lane[1] if inp.lane is not None and varying == lane else 1
    for p, h in free:
        if p == varying:
            continue
        block = 1
        if store is not None and p == store[0]:
            block = min(next_power_of_2(store[1]), h)
            while block > 1 and block * unit > MAX_PROGRAM_ELEMS:
                block //= 2
        fixed[p] = max(block, device_floor[p])
    if inp.lane is not None and varying == lane:
        values = [inp.lane[1] * m for m in (1, 2, 4)]
    else:
        values = [1, 2, 4, 8, 16]
    if store is not None and store[0] == varying:
        # the output lane floor: the store's run per program fills a line,
        # cut to MAX_PROGRAM_ELEMS of tile per program
        floor = next_power_of_2(store[1])
        while floor > 1 and floor * unit > MAX_PROGRAM_ELEMS:
            floor //= 2
        values = [v for v in values if v >= floor] or [floor]
    floor = device_floor[varying]
    values = [v for v in values if v >= floor] or [floor]
    kept = [v for v in values if v <= hint and (v <= waves or v == values[0])]
    # a floor above the dim's extent is the extent (the whole dim per program)
    return [{**fixed, varying: v} for v in kept or [hint]]


def _tiles(inp: ConfigInputs, nest: Nest) -> dict[str, int]:
    """The tile trees a nest's values span: its own tile product (the
    realization's per-path product), never the kernel's. Sibling persistent
    trees are separate tensors in the emitted kernel (every value keeps the
    shape of the dims it spans), so the state and the warps of a kernel with
    three 256-wide siblings are a 256-element tile's (T7b: 2 warps), not a
    2^24-element one's (8)."""
    return {"": nest.tile}


def _nest_state(g: int, nest: Nest, blocks: dict[str, int], inp: ConfigInputs) -> int:
    loops = {p: blocks.get(p, 1) for p in nest.loops}
    return program_tile(g, _tiles(inp, nest), loops, inp.floors) * nest.live


def _widest(g: int, nest: Nest, inp: ConfigInputs, budget: int) -> int:
    """The widest block of the nest's innermost seq tree under the budget,
    from its floor up by powers of two, capped at the extent and MAX_LANE_BLOCK."""
    inner = nest.loops[-1]
    cap = min(inp.hints.get(inner, 1), MAX_LANE_BLOCK)
    floor = nest.floor
    if inp.store_floor is not None and inp.store_floor[0] == inner:
        floor = max(floor, inp.store_floor[1])
    block = min(floor, cap) or 1
    while block * 2 <= cap and _nest_state(g, nest, {inner: block * 2}, inp) <= budget:
        block *= 2
    return block


def candidates(inp: ConfigInputs) -> list[dict[str, int]]:
    """The structural candidate list: block kwargs with num_warps and
    num_stages; the first entry is the primary pick (every nest at its widest
    block under the budget, the grid block by bytes in flight), then per-nest
    and per-grid alternates, not their cross product."""
    grids = _grid_blocks(inp)
    budget = LOOP_STATE_BUDGET
    out: list[dict[str, int]] = []
    if inp.persistent:
        tile = max((program_tile(1, _tiles(inp, n), {}) for n in inp.nests), default=1)
        for g in grids:
            ge = math.prod(g.values())
            if out and not all(persistent_fits(ge * tile, n.live) for n in inp.nests):
                continue
            elems = ge * tile
            warps = _num_warps(elems // 128, max_num_warps=8, min_num_warps=1)
            out.append({**_kw(g), "num_warps": warps, "num_stages": 1})
        elems = math.prod(grids[0].values()) * tile
        live = max((n.live for n in inp.nests), default=2)
        if -(-elems // 32) * live <= REGS_PER_THREAD:
            # the whole program fits one warp's registers: it reduces its
            # tile there (no shared memory), as Inductor's persistent INNER pick
            out.append({**out[0], "num_warps": 1})
        if elems // (32 * out[0]["num_warps"]) >= 8:
            # eight or more elements per thread at the primary's warps: the
            # per-element work (the held move's stochastic-rounding cast, the
            # dim1 band best at 4 warps where the count says 8) may want half
            # or double the warps
            for w in (out[0]["num_warps"] // 2, out[0]["num_warps"] * 2):
                if 1 <= w <= 16:
                    out.append({**out[0], "num_warps": w})
        cap = 8 if inp.max_autotune else 6
        return _powers_of_two(_unique(out)[:cap])
    looped = [n for n in inp.nests if n.loops]
    lane_nest = max(looped, key=lambda n: n.floor * n.tile, default=None)

    # a grid block every nest can hold at its floor (a tile-only nest's
    # state is G x tile x live; a looped nest's at its floor block)
    def fits(g: dict[str, int]) -> bool:
        ge = math.prod(g.values())
        return all(
            _nest_state(ge, n, {n.loops[-1]: n.floor} if n.loops else {}, inp) <= budget
            for n in inp.nests
        )

    grids = [g for g in grids if fits(g)] or grids[:1]

    def blocks_for(
        g: dict[str, int], widen: dict[str, int] | None = None
    ) -> dict[str, int]:
        ge = math.prod(g.values())
        blocks = {p: 1 for n in looped for p in n.loops}
        for n in looped:
            # a loop two nests share takes the block both budgets admit
            inner = n.loops[-1]
            widest = _widest(ge, n, inp, budget)
            blocks[inner] = min(blocks[inner], widest) if blocks[inner] > 1 else widest
        if widen:
            blocks.update(widen)
        return blocks

    def config(
        g: dict[str, int], blocks: dict[str, int], stages: int = 1
    ) -> dict[str, int]:
        ge = math.prod(g.values())
        step = max(
            (ge * n.tile * math.prod(blocks[p] for p in n.loops) for n in looped),
            default=ge,
        )
        warps = _num_warps(step // 128, max_num_warps=16, min_num_warps=2)
        return {**_kw({**g, **blocks}), "num_warps": warps, "num_stages": stages}

    # the primary grid block: the smallest whose lane step keeps the flight
    # target of its warps in flight (Little's law), within the wave rule;
    # else the largest
    primary_g = grids[0]
    for g in grids:
        ge = math.prod(g.values())
        b = blocks_for(g)
        if lane_nest is None:
            break
        step = ge * lane_nest.tile * math.prod(b[p] for p in lane_nest.loops)
        primary_g = g
        warps = _num_warps(step // 128, max_num_warps=16, min_num_warps=2)
        if step * inp.elem_bytes >= warps * BYTES_IN_FLIGHT_PER_WARP:
            break
    primary_blocks = blocks_for(primary_g)
    out.append(config(primary_g, primary_blocks))
    out.append(config(primary_g, primary_blocks, stages=2))
    # per-nest alternates: the innermost block of one nest at half, a quarter
    # and a sixteenth of its widest (the others at the primary); the default
    # list keeps the half (triton_emit.default_list), max_autotune all
    for n in looped:
        inner = n.loops[-1]
        for div in (2, 4, 16):
            narrower = max(n.floor, primary_blocks[inner] // div)
            if narrower < primary_blocks[inner]:
                out.append(config(primary_g, {**primary_blocks, inner: narrower}))
    # grid alternates with every nest at its widest for that grid block
    for g in grids:
        if g != primary_g:
            out.append(config(g, blocks_for(g)))
    # num_warps as an axis for a small-work step (<= 4096 elements per
    # program): 1 / 2 / 4 warps, what torchao autotunes for its dim1 kernel
    ge = math.prod(primary_g.values())
    step = max(
        (ge * n.tile * math.prod(primary_blocks[p] for p in n.loops) for n in looped),
        default=ge,
    )
    live = max((n.live for n in looped), default=2)
    if -(-step // 128) * live <= 2 * REGS_PER_THREAD:
        # the step fits four warps' registers at half the file per thread
        # (the autotuner judges the rest): 1 / 2 / 4 warps as an axis, what
        # torchao autotunes for its dim1 kernel
        for w in (1, 2, 4):
            if w != out[0]["num_warps"]:
                out.append({**out[0], "num_warps": w})
    out = _powers_of_two(_unique(out))

    # a candidate whose step holds more per thread than the budget at its
    # warps (the per-program budget at the eight warps it was set for, so a
    # wide floored step at 16 warps still passes) is never emitted: the LN
    # backward one-program kernel's R2 8 / R1 4 step (192 words a thread at
    # 16 warps), a 2048-element step's one-warp alternate (448 at 7 live)
    # the floors may demand a step over the budget on their own (the dim1
    # band's lane by its store rows): then the primary alone stands, as the
    # realizer floored it, and the hard limit on the tile is the invariant's
    out = [c for c in out if _under_budget(c, inp)] or out[:1]
    cap = 16 if inp.max_autotune else 8
    return out[:cap]


def _under_budget(c: dict[str, int], inp: ConfigInputs) -> bool:
    """Every nest's step under the per-thread budget at the config's own
    warps: the contract every offered looped config meets
    (invariants.tile_within_budget reads each the same way), so a warps-axis
    alternate that would hold more a thread than the budget at its fewer
    warps is not offered."""
    g = math.prod(
        v
        for k, v in c.items()
        if k.endswith("BLOCK") and k[:-5].lower() not in inp.hints
    )
    blocks = {k[:-5].lower(): v for k, v in c.items() if k.endswith("BLOCK")}
    threads = 32 * int(c.get("num_warps", 4))
    return all(
        _nest_state(g, n, blocks, inp) <= LOOP_STATE_BUDGET_PER_THREAD * threads
        for n in inp.nests
    )


# The default autotune list under config.triton.schedule_tree_config_ladder
# (the flag names the ladder): the primary and its structural neighbours, cut
# at the cap (entries with the primary). A rung is moves from the primary:
# W+-n the warps by log2 and W=n the warps themselves, R the innermost block
# of the looped nest with the widest step, RFIT that block halved until the
# step is under the per-thread budget at the rung's warps, G the free grid
# block; RESHAPE gives the grid dim the primary widened (the lane, or the
# store's line floor) a quarter and the other grid dim four times, the
# program's area kept. Hand-written baselines from the Dec 5 config probes
# (st-astra/DESIGN_cfglist.md, BLOCKSIZE_STUDY.md), small on purpose. "2"
# keeps the one- and two-warp neighbours in every list; "2w" is "2" with
# room for the rungs "2" cuts. (persistent, looped), each (cap, rungs)
_Rungs = tuple[int, tuple[str, ...]]
_PERSISTENT_2 = ("W-1", "W=2", "W=1", "W+1", "RESHAPE", "G+1 W-2")
_LOOPED_2 = ("R-1", "W-1", "R-2", "W-2", "R-3", "W=2 RFIT", "W=1 RFIT")
LADDERS: dict[str, tuple[_Rungs, _Rungs]] = {
    "1": (
        (6, ("W-1", "W+1", "W-2", "RESHAPE", "G+1 W-2", "W-3")),
        (8, ("R-1", "W-1", "R-2", "W-2", "R-3", "R-3 W-2", "R-4 W-1")),
    ),
    "2": ((6, _PERSISTENT_2), (8, _LOOPED_2)),
    "2w": ((7, _PERSISTENT_2), (9, (*_LOOPED_2, "R-3 W-2"))),
}


def ladder(
    inp: ConfigInputs, primary: dict[str, int], floors: Mapping[str, int], name: str
) -> tuple[list[dict[str, int]], list[str], list[str]]:
    """(the primary and the rungs of LADDERS[name] that apply, cut at the
    cap; the rung each entry came from, "primary" first; the rungs dropped,
    each with its reason). `primary` and `floors` (block kwarg -> the plan's
    min_blocks and tile constants) are as the runtime runs them. A pinned
    grid dim never moves. A rung is dropped whole when a move takes a block
    under its floor or over its extent or the warps out of 1..16, when it
    repeats an entry, and, for a looped kernel, when its step is over the
    per-thread budget at its warps (invariants.tile_within_budget declines a
    kernel that offers one). No rung is dropped on REGS_PER_THREAD."""

    def key(prefix: str) -> str:
        return f"{prefix.upper()}BLOCK"

    looped = [n for n in inp.nests if n.loops]
    lo = dict(floors)
    for prefix, b in inp.floors.items():
        lo[key(prefix)] = max(lo.get(key(prefix), 1), b)
    for n in looped:
        lo[key(n.loops[-1])] = max(lo.get(key(n.loops[-1]), 1), n.floor)
    hi = {key(p): h for p, h, _ in inp.grid} | {key(p): h for p, h in inp.hints.items()}
    free = [
        key(p)
        for p, h, pinned in inp.grid
        if pinned is None and h > 1 and not inp.no_x_dim and key(p) in primary
    ]
    widened = inp.lane or inp.store_floor
    var = key(widened[0]) if widened is not None else None

    def step(n: Nest) -> int:
        return n.tile * math.prod(primary.get(key(p), 1) for p in n.loops)

    widest = max(looped, key=step, default=None)
    lane = key(widest.loops[-1]) if widest is not None else None

    def moved(rung: str) -> tuple[dict[str, int] | None, str]:
        c = dict(primary)

        def shift(k: str | None, n: int) -> bool:
            if k is None or k not in c or (n < 0 and c[k] % (1 << -n)):
                return False
            c[k] = c[k] << n if n >= 0 else c[k] >> -n
            if k == "num_warps":
                return 1 <= c[k] <= 16
            return max(1, lo.get(k, 1)) <= c[k] <= hi.get(k, c[k])

        for move in rung.split():
            if move == "RESHAPE":
                two = len(free) == 2 and var in free
                other = next((g for g in free if g != var), None)
                ok = two and shift(other, 2) and shift(var, -2)
            elif move == "RFIT":
                ok = True
                while ok and not _under_budget(c, inp):
                    ok = shift(lane, -1)
            elif move.startswith("W="):
                c["num_warps"] = int(move[2:])
                ok = True
            elif move[0] == "W":
                ok = shift("num_warps", int(move[1:]))
            elif move[0] == "R":
                ok = shift(lane, int(move[1:]))
            else:
                # the lane grid dim of a one-grid-dim kernel, else the other
                grid = [g for g in free if g != var] or free
                ok = shift(grid[0] if grid else None, int(move[1:]))
            if not ok:
                return None, f"{rung}: {move} leaves its range"
        if not inp.persistent and not _under_budget(c, inp):
            return None, f"{rung}: over the per-thread budget"
        return c, ""

    cap, rungs = LADDERS[name][0 if inp.persistent else 1]
    out, kept, dropped = [dict(primary)], ["primary"], []
    for rung in rungs:
        c, why = moved(rung)
        if c is None:
            dropped.append(why)
        elif c in out:
            dropped.append(f"{rung}: repeats an entry")
        elif len(out) == cap:
            dropped.append(f"{rung}: past the cap of {cap}")
        else:
            out.append(c)
            kept.append(rung)
    return _powers_of_two(out), kept, dropped


def _kw(blocks: dict[str, int]) -> dict[str, int]:
    return {f"{p.upper()}BLOCK": b for p, b in blocks.items()}


def _powers_of_two(configs: list[dict[str, int]]) -> list[dict[str, int]]:
    """Every block the realization emits is a power of two (Triton's blocks
    are): checked here, the one exit of the generator, so a floor or a cut
    that breaks it is a bug named at its source, not a Triton error later."""
    for c in configs:
        for k, v in c.items():
            if k.endswith("BLOCK") and not is_power_of_2(int(v)):
                raise AssertionError(f"block {k} = {v} is not a power of two in {c}")
    return configs


def _unique(configs: list[dict[str, int]]) -> list[dict[str, int]]:
    seen: OrderedSet[tuple[tuple[str, int], ...]] = OrderedSet()
    out = []
    for c in configs:
        key = tuple(sorted(c.items()))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def live_estimate(reductions: list[str | None], loaded: int) -> int:
    """Live fp32 values per tile element of one persistent loop nest: its
    reductions' accumulators plus the tiles one member's body holds loaded
    at once (its reads: the QK-norm + RoPE prologue reads its row twice and
    gathers cos and sin, four tiles, where counting only the buffers two
    members share said none and the 32-head tile of 4096 elements sat at the
    budget: 149 us against Inductor's 120, 128 with the heads looped); at
    least two (a load and a result)."""
    acc = sum(ACC_WIDTH.get(r, 1) for r in reductions if r is not None)
    return max(2, acc + loaded)


def step_live(reductions: list[str | None]) -> int:
    """Live fp32 values per element of one looped step: the carries plus the
    step's own input tile (its loads die with the step)."""
    return 1 + sum(ACC_WIDTH.get(r, 1) for r in reductions if r is not None)


__all__ = [
    "BYTES_IN_FLIGHT_PER_WARP",
    "MAX_GRID",
    "MAX_PROGRAM_ELEMS",
    "SECTOR_LINE",
    "ConfigInputs",
    "Nest",
    "LOOP_STATE_BUDGET",
    "LOOP_STATE_BUDGET_PER_THREAD",
    "persistent_fits",
    "program_tile",
    "REGS_PER_THREAD",
    "candidates",
    "grid_floor",
    "ladder",
    "LADDERS",
    "held_tile",
    "lane_floor",
    "live_estimate",
    "persistent_programs",
    "store_floor_of",
    "step_live",
]
