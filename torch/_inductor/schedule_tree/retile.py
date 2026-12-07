"""Re-tiling a kernel Inductor tiled 1-D, from its own accesses.

Inductor's tiling heuristic scores a candidate split by the bytes it
coalesces, so a kernel with one access coalesced on an outer var (a
transposed operand beside larger contiguous ones) stays 1-D and reads that
operand a sector per element. Here the same normalized accesses (Inductor's
CoalesceVarAnalysis) price every var boundary as a 2-D tiling {y: outer
vars, x: inner vars} against the 1-D one, as a roofline of DRAM time
(sectors: an access coalesced on the last var of its group reads whole
sectors, one coalesced elsewhere a sector per element, a load broadcast over
the x group is cached) and issue time (the body's ops per element, one per
access, a constant div and mod per flat-index boundary; a load broadcast
over the x group is issued once per y row instead of per element), and the
best boundary wins when it beats 1-D by a margin. Under a bandwidth-bound
stream the issue side is slack (measured: a per-element broadcast load with
its derivation costs nothing at 2 TB/s, agent_space/weird/micro_broadcast.py),
so a broadcast operand alone never retiles; the sectors do. Inductor's own
2-D choices are left alone.
"""

from __future__ import annotations

import logging
from typing import Any

from torch.utils._ordered_set import OrderedSet

from ..runtime.hints import DeviceProperties
from ..tiling_utils import (
    CoalesceVarAnalysis,
    find_broadcast_var,
    find_coalesced_var,
    get_score,
    has_indirect_access,
    try_get_buf_size,
)
from ..virtualized import V
from .configs import lane_floor
from .device import SECTOR


log = logging.getLogger(__name__)

MARGIN = 0.10  # the 2-D tiling must beat 1-D by this much of the 1-D time
# instructions per element: a var derived from the flat index is a div and a
# mod by a constant (a shift and a mask for a power of two; multiply-high,
# shifts and a multiply-subtract otherwise)
DERIVE_POW2 = 2
DERIVE_OTHER = 7


def retile(
    analysis: CoalesceVarAnalysis, tiling: dict[str, Any], device: Any, body_ops: int
) -> tuple[tuple[list[Any], list[Any]] | None, str]:
    """(pointwise splits, reduction splits) of the 2-D tiling that beats the
    1-D one, or (None, why). `body_ops`: the node's compute ops per element
    (its LoopBody's, loads and stores aside)."""
    if any(p in tiling for p in ("y", "z")):
        return None, "Inductor's tiling is 2-D already"
    sv = V.graph.sizevars
    nrw = analysis.norm_read_writes
    pw = list(nrw.index_vars)
    if len(pw) < 2:
        return None, "one pointwise var"
    ranges = [sv.optimization_hint(nrw.var_ranges[v]) for v in pw]
    numel = 1
    for r in ranges:
        numel *= r
    accesses = []
    for is_write, table in ((False, nrw.reads), (True, nrw.writes)):
        for expr, bufs in table.items():
            if has_indirect_access(expr):
                continue
            vars_in = OrderedSet(v for v in expr.free_symbols if v in nrw.var_ranges)
            if not vars_in:
                continue
            size = get_score(expr, nrw.var_ranges, bufs)
            cv = find_coalesced_var(expr, nrw.var_ranges)
            bv = None if cv is not None else find_broadcast_var(expr, nrw.var_ranges)
            for b in bufs:
                buf = V.graph.try_get_buffer(b)
                if buf is None:
                    continue
                n = min(size, try_get_buf_size(b) or size)
                accesses.append((vars_in, cv, bv, n, buf.dtype.itemsize, is_write))
    if not accesses:
        return None, "no accesses"
    elem = min(item for *_, item, _ in accesses)
    from .cost import device_constants

    sms = DeviceProperties.create(device).multi_processor_count
    k = device_constants(device).k
    rate = sms * k.issue_lanes_per_sm * k.issue_clock_hz
    bw = k.datasheet_bandwidth

    red = [tiling[p] for p in tiling if p.startswith("r")]
    # a pointwise 2-D tiling's configs give both groups a block of a sector or
    # more (32 x 32 and up), so the y group's last var coalesces too; a tiled
    # reduction's configs keep YBLOCK at 1 (triton_config_tiled_reduction),
    # so there only the x group is a lane. Inductor's tiling names r0_ = 1 on
    # a pointwise kernel: a reduction is an r entry wider than one
    y_is_lane = not any(sv.optimization_hint(r) > 1 for r in red)

    def cost(k: int) -> float:
        # k = 0: the 1-D tiling; else y = pw[:k], x = pw[k:]
        x_group = OrderedSet(pw[k:])
        lanes = OrderedSet([pw[-1]] + ([pw[k - 1]] if k and y_is_lane else []))
        xnumel = 1
        for r in ranges[k:]:
            xnumel *= r
        sectors = 0.0
        issue = float(body_ops) * numel
        for vars_in, cv, bv, n, item, is_write in accesses:
            weight = 2 if is_write else 1
            hoisted = bool(k) and not (vars_in & x_group)
            if cv in lanes:
                sectors += n * item * weight
            elif bv == pw[-1] or hoisted:
                sectors += n * item * weight  # cached: its footprint once
            else:
                sectors += n * SECTOR * weight  # a sector per element
            issue += numel / xnumel if hoisted else numel
        # the flat index derives one var per boundary it crosses; a 2-D
        # tiling has one boundary fewer
        boundaries = [i for i in range(1, len(pw)) if i != k]
        for i in boundaries:
            inner = 1
            for r in ranges[i:]:
                inner *= r
            issue += numel * (DERIVE_POW2 if inner & (inner - 1) == 0 else DERIVE_OTHER)
        return max(sectors / bw, issue / rate)

    base = cost(0)
    best, best_k = base, 0
    for k in range(1, len(pw)):
        xnumel = 1
        for r in ranges[k:]:
            xnumel *= r
        if xnumel < lane_floor(xnumel, elem) or numel // xnumel < 2:
            continue
        c = cost(k)
        if c < best:
            best, best_k = c, k
    if best_k == 0 or best > base * (1 - MARGIN):
        return None, f"1-D {base * 1e6:.1f} us modeled, best 2-D {best * 1e6:.1f} us"
    ynumel = 1
    for r in ranges[:best_k]:
        ynumel *= r
    note = f"retile y {ynumel} x {numel // ynumel}: 1-D {base * 1e6:.1f} us modeled, 2-D {best * 1e6:.1f} us (roofline of sectors and issue)"
    return ([ynumel, numel // ynumel], red), note


def group_gain(plan: Any, group: list[str], device: Any) -> tuple[bool, str]:
    """Whether a generalized plan tiling the lane group innermost beats
    Inductor's 1-D tiling of the same kernel, by the sector side of the
    roofline over the split kernel's atoms: with the group tiled together an
    access coalesced on any atom of the group reads whole runs; under 1-D
    only the innermost pointwise atom's accesses do (the issue side is the
    same body either way)."""
    from ..tiling_utils import analyze_normalized
    from .cost import device_constants
    from .tiling import normalized_read_writes

    kernel = plan.kernel
    grid = list(kernel.grid)
    red = list(
        OrderedSet(a for m in kernel.members for a in m.loop_atoms if a not in grid)
    )
    nrw = normalized_read_writes(kernel, grid, red, per_atom=True)
    if nrw is None:
        return False, "lane group: no per-atom view"
    analyze_normalized(nrw)
    atom_var = dict(zip(grid + red, list(nrw.index_vars) + list(nrw.reduce_vars)))
    group_vars = OrderedSet(atom_var[a] for a in group if a in atom_var)
    pw = list(nrw.index_vars)
    if not pw or not group_vars:
        return False, "lane group: no pointwise var"
    accesses = []
    for is_write, table in ((False, nrw.reads), (True, nrw.writes)):
        for expr, bufs in table.items():
            if has_indirect_access(expr):
                continue
            size = get_score(expr, nrw.var_ranges, bufs)
            cv = find_coalesced_var(expr, nrw.var_ranges)
            for b in bufs:
                buf = V.graph.try_get_buffer(b)
                if buf is None:
                    continue
                n = min(size, try_get_buf_size(b) or size)
                accesses.append((cv, n, buf.dtype.itemsize, is_write))
    if not accesses:
        return False, "lane group: no accesses"
    bw = device_constants(device).k.datasheet_bandwidth

    def sectors(lanes: OrderedSet[Any]) -> float:
        total = 0.0
        for cv, n, item, is_write in accesses:
            total += n * (item if cv in lanes else SECTOR) * (2 if is_write else 1)
        return total

    # a flat x makes one grid atom the fastest digit: of the group's grid
    # atoms only the innermost coalesces its accesses; a reduce / tile atom of
    # the group spans whole runs wherever it sits (T5's (h, r): h the fastest
    # digit, r the tile). A transposed pair (the fuzzer's seed 10: one output
    # contiguous along w, the other along h, both grid atoms) coalesces one
    # side at a time, under the group as under 1-D
    grid_atoms = [a for a in group if a in grid]
    lanes = OrderedSet(atom_var[a] for a in group if a in atom_var and a not in grid)
    if grid_atoms and grid_atoms[0] in atom_var:
        lanes.add(atom_var[grid_atoms[0]])
    base = sectors(OrderedSet([pw[-1]])) / bw
    grouped = sectors(lanes) / bw
    text = f"lane group {group}: 1-D {base * 1e6:.1f} us of sectors modeled, grouped {grouped * 1e6:.1f} us"
    return grouped < base * (1 - MARGIN), text
