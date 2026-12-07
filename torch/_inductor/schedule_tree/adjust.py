"""The post-compile spill adjust: what a tree kernel compiles next when the
compiled reading of its launch config spills. A pure function of the kind,
the entry's config, the (registers, spills) readings so far, the register
ceiling for its warps and the block floors: no clock, no store, no device
query, so a replay on recorded readings makes the same moves. The runtime
hook is launch.TreeAutotuner._dynamic_scale_rblock; the switch is
config.triton.schedule_tree_spill_adjust."""

from __future__ import annotations

import dataclasses
from typing import Any


POLICY = "spill-adjust-v2"
META_KEY = "schedule_tree_spill_adjust"
ATTEMPTS = 2
# BORROWED (st-astra/INHERITED.md): the spill count over which stock's tuner
# refuses to time a config (CachingAutotuner.bench). A looped kernel at or
# under it is kept; a persistent kernel's line is 0.
SPILL_LINE = 16
# a reading under this share of its ceiling spills for a reason one halving
# does not reach: the one-step move is skipped
FAR = 0.85
# constexpr keys of a text with an alternate form (0 in the list, 1 the form
# that holds less): the accumulator updates above the row store; row-wide
# values re-loaded instead of held. Flipped one at a time, in this order.
TEXT_KEYS = ("ACC_FIRST", "REREAD")
# inductor_meta: how many entries at the end of the decorator's list a guard
# of the cost model refuses (an estimate; cost.REFUSED_TAIL of them are
# listed, behind the rest)
REFUSED_KEY = "schedule_tree_refused"


@dataclasses.dataclass(frozen=True)
class Cell:
    """A compiled config: a launch list entry (block kwargs, num_warps,
    num_stages) with its reading and the ceiling for its warps. `move` and
    `shared` (bytes) are the record's; no move reads them."""

    config: dict[str, Any]
    registers: int
    spills: int
    ceiling: int
    move: str = "entry"
    shared: int | None = None


def ceiling(num_warps: int, regs_per_sm: int = 65536, warp_size: int = 32) -> int:
    return min(255, regs_per_sm // (warp_size * num_warps))


def line(persistent: bool) -> int:
    return 0 if persistent else SPILL_LINE


def _cut(config: dict[str, Any], by: int, floors: dict[str, int]) -> dict[str, Any]:
    """`config` with its largest reduce block divided by `by`, no lower than
    its floor."""
    rblocks = [k for k in config if k.startswith("R") and k.endswith("BLOCK")]
    if not rblocks:
        return config
    k = max(rblocks, key=config.__getitem__)
    return {**config, k: max(config[k] // by, floors.get(k, 1), 1)}


def moves(
    persistent: bool, config: dict[str, Any], floors: dict[str, int]
) -> dict[str, dict[str, Any]]:
    """Every config the table can make of a list entry, by move name, in the
    table's order but for the reading's part (`next_move`)."""
    out: dict[str, dict[str, Any]]
    out = {k.lower(): {**config, k: 1} for k in TEXT_KEYS if config.get(k) == 0}
    warps = config["num_warps"]
    if ceiling(2 * warps) == ceiling(warps):
        # the per-thread cap binds, not the SM's share: twice the threads
        # hold the same block under the same ceiling
        out["warps_up"] = {**config, "num_warps": 2 * warps}
    if persistent or not any(k.startswith("R") and k.endswith("BLOCK") for k in config):
        return out
    out["half_r"] = _cut(config, 2, floors)
    out["net"] = {**_cut(config, 4, floors), "num_warps": 8, "num_stages": 1}
    if "NUM_STAGES" in config:
        out["net"]["NUM_STAGES"] = 1
    return out


def next_move(
    persistent: bool, cells: list[Cell], floors: dict[str, int]
) -> tuple[str, dict[str, Any]] | None:
    """(move name, config) to compile next, or None. `cells`: the entry, then
    the adjust's own compiles in order. A text key the entry carries is
    flipped first. At the ceiling, one step: twice the warps at the same
    block where the ceiling is the same there, else (looped) half the largest
    reduce block. Then, looped (or at once, far under the ceiling), the
    relative net: the entry's blocks with the largest reduce block at a
    quarter, 8 warps, one stage. No step halves the warps: at the ceiling an
    SM's register file is full at either count, and half the warps is half
    the threads on it. A persistent kernel has no block move."""
    entry = cells[0]
    if cells[-1].spills <= line(persistent) or len(cells) > ATTEMPTS:
        return None
    table = moves(persistent, entry.config, floors)
    step = "warps_up" if "warps_up" in table else "half_r"
    if entry.registers < FAR * entry.ceiling:
        step = ""
    order = [m for m in table if m in (step, "net") or m.upper() in TEXT_KEYS]
    seen = [c.config for c in cells]
    return next(((m, table[m]) for m in order if table[m] not in seen), None)


def survivor(persistent: bool, cells: list[Cell]) -> int:
    """The index of the cell the spill count names (the record's; the tuner
    times every `listed` cell): the first at or under the line, else the
    fewest spills, the earlier of equals (the list is in price order). Never
    the fewest registers."""
    under = [i for i, c in enumerate(cells) if c.spills <= line(persistent)]
    return under[0] if under else min(range(len(cells)), key=lambda i: cells[i].spills)


def listed(cells: list[Cell], tuner_line: int = SPILL_LINE) -> list[int]:
    """The indices of the cells that stay on the launch list: every cell at
    or under the tuner's line, so an entry and the cells made of it are timed
    side by side and a cell leaves on its own compiled spills alone. The
    fewest spills (the earlier of equals) when the tuner would time none."""
    timed = [i for i, c in enumerate(cells) if c.spills <= tuner_line]
    return timed or sorted(range(len(cells)), key=lambda i: cells[i].spills)[:1]
