"""The fusion decision (MIXORDER_FP_PLAN.md section 3,
FABLE_CONSULT_3).

`kernel_cost` reads one realized kernel into a `KernelCost`: each access's
bytes with the coalescing amplification its realized block implies (one 32 B
sector per element off the lane axis), its programs, iteration space, the
fp32 values its elements hold, its dependent passes, the partial row of
grid-reduced members. `decide` takes a candidate against the kernels it
replaces on the structural difference alone (Inductor's realized kernels are
not priced: their configs are the autotuner's):

    take  iff  bytes + saved >= MARGIN x (bytes + added)  and  the guards hold

`saved` is the bytes the sides move that the candidate does not (shared
reads, intermediates no longer materialized, with the L2 credit on a re-read
the sides' working set keeps resident) plus the launches removed; `added`
is the partials written and read back and the finalizes' launches. The
guards read the candidate alone: amplification (no access amplified by a
launch's worth of sectors), occupancy (a wave of programs within the
margin), latency (its dependent round trips within the margin of its
bandwidth time), state (a program's registers within one SM's). A looped
kernel's later pass over its row re-reads it: on chip between the passes
(the device's register file / L1 or L2 sizes) at the L2 rate and no round
trip, else from DRAM again (`reread_cost`). The
constants are each a microbenchmark's number or a device property (the round
trip by the table's kernels within the microbenchmark's bounds), cited where
they are set; everything reads size hints and the decision never guards on
shapes.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import os
from typing import Any, TYPE_CHECKING

import torch
from torch.utils._ordered_set import OrderedSet

from ..virtualized import V
from .configs import ISSUE_CLOCK_HZ, ISSUE_LANES_PER_SM
from .realization import autotune_candidates, tensor_axes, TILE_ELEMS
from .structure import contiguous_atom, Leaf


if TYPE_CHECKING:
    from .realization import Realization
    from .structure import Kernel, Member

SECTOR = 32  # bytes per memory sector
MARGIN = 1.2  # the saving must exceed the cost by this factor (model error)
# an L2-resident re-read costs bytes / L2_REREAD; a footprint is resident up to
# L2_FRACTION of the device's L2 (the window of traffic since the touch for the
# sides' credit, the capacity for an in-kernel re-read). Measured by
# agent_space/remote_bundle/l2_rate_bench.py on an H100 (60 MB L2), one
# streaming Triton kernel per point: a 16-40 MB footprint re-read in-kernel
# streams at 23.9-25.3 TB/s against the DRAM stream's 2.25 (10.6-11.2x: the
# plateau), 48 MB at 9.1x, 64 MB at 5.9x, 128 MB at 1.0x; a program's own
# 16 KB slice re-read back to back at 10.5x, a 64 KB slice (256 MB in all)
# at 1.2x. (The earlier 1.4 was agent_space/mo/l2_bench.py's torch.sum of
# 2-32 MB tensors, launch-bound at those sizes.)
L2_REREAD = 11.0
L2_FRACTION = 40 / 60
# the sides' credit for a buffer the previous kernel touched is another
# measurement (l2_rate_bench.py `cross`: 20 producer + consumer pairs back to
# back, the consumer a one-pass stream of the producer's input, less the
# producers alone, against the same after a 512 MB flush): the consumer runs
# 1.10x faster at 8 MB, 1.20x at 16 MB, and no faster from 24 MB on (0.75-0.98:
# the producer's dirty lines are written back under it). A kernel-to-kernel
# re-read is not the in-kernel stream: the launch, the ramp and the write-back
# are in its time.
L2_CREDIT = 1.2
L2_CREDIT_FRACTION = 16 / 60
# an on-chip in-kernel re-read charged at the L2 rate (False: no bytes, the
# phases alone; the table's A/B of section 3f)
REREAD_CHARGE = True
L2_BYTES: int | None = None  # overrides the device's L2 size (tests)
# the bytes currency's rate: what a streaming kernel moves per second on an
# H100 (l2_rate_bench.py: a read stream 2.25 TB/s, torch copy_ 2.18 TB/s
# moved, torch.sum 2.20; Inductor's T6 row kernel 50 MB in 22.6 us = 2.2;
# peak is 3.35)
BANDWIDTH = 2.2e12
# one dependent global-memory round trip as a streaming kernel's programs
# see it. agent_space/remote_bundle/latency_bench.py bounds it on an H100: a
# pointer chase alone is 0.16-0.36 us a hop, a chase starved beside a
# bandwidth-bound kernel on another stream 2-10 us depending on the overlap;
# a kernel's own loads queue behind its own traffic, and the table's kernels
# put that at about 2 us (T6 bf16's fused kernel: 43.7 us for 23.3
# register-file rounds x 2 passes; the LN bwd row kernel, the stacked
# rmsnorm). The one constant the kernels set within the bench's bounds.
ROUND_SECONDS = 2.0e-6
# a kernel's fixed cost in a stream: latency_bench.py's one-store kernel is
# 0.9 us of GPU time, and T7's three ~6 us kernels fused into one saved
# 6.7 us (25.6 -> 18.9), about 3 us a kernel
LAUNCH_SECONDS = 3.0e-6
# today's eager per-output finalize (the wrapper's view().sum(dim=0), aten's
# reduce_kernel): a fixed cost whatever the partials' size, 6.1 us at 196 KB
# and 7.5 us at 6 MB on an H100 (probe2, kineto); MO2 makes it a kernel of
# its own and retires this
FINALIZE_SECONDS = 6.0e-6
# the guards, by name; a test lifts one to show what it alone declines
GUARDS = ("amplification", "occupancy", "latency", "state")


@dataclasses.dataclass(frozen=True)
class Device:
    sms: int
    l2_bytes: int
    regfile_bytes: int = 256 * 2**10  # one SM's register file
    warp_slots: int = 64  # resident warps an SM holds
    blocks: int = 32  # resident programs an SM holds


@functools.cache
def _device(index: int) -> Device:
    props = torch.cuda.get_device_properties(index)
    l2 = getattr(props, "L2_cache_size", None) or 50 * 2**20
    regs = getattr(props, "regs_per_multiprocessor", None) or 64 * 2**10
    threads = getattr(props, "max_threads_per_multi_processor", None) or 2048
    return Device(props.multi_processor_count, l2, regs * 4, threads // 32)


def device_constants(device: torch.device) -> Device:
    if device.type != "cuda":
        dev = Device(132, 50 * 2**20)
    else:
        index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        dev = _device(index)
    if L2_BYTES is not None:
        dev = dataclasses.replace(dev, l2_bytes=L2_BYTES)
    return dev


def rsplit_xblock(chunk: int, cols: int) -> int:
    """XBLOCK of the chunked spelling (apply_rsplit_size's rule)."""
    return min(max(chunk // 32, 4 if cols <= 512 else 1), 16)


def launch_bytes() -> float:
    return LAUNCH_SECONDS * BANDWIDTH


def issue_seconds(elements: int, dev: Device) -> float:
    """Statement-elements at a streaming program's issue rate (the SMs' fp32
    lanes at the clock; configs.ISSUE_*), the issue term's currency before
    `decide` prices it in bytes at BANDWIDTH."""
    return elements / (dev.sms * ISSUE_LANES_PER_SM * ISSUE_CLOCK_HZ)


@dataclasses.dataclass
class KernelCost:
    """What the decision needs of one realized kernel."""

    name: str
    loads: dict[str, tuple[int, float]]  # buf -> (bytes, amp)
    stores: dict[str, tuple[int, float]]
    programs: int
    cols: int = 0  # elements of one program's partial row
    rows: int = 0  # extent of the blocked grid dim (0: none)
    chunk: int = 0
    finalize_out_bytes: int = 0
    finalizes: int = 0  # grid-reduced outputs, one eager finalize each
    numel: int = 0  # the kernel's iteration space
    live: int = 1  # fp32 values held per element: loaded operands, accumulators
    phases: int = 1  # dependent passes over the elements (loop nests)
    tile: int = 1  # elements one program holds at a time (owned blocks)
    epilogue: bool = False  # a side's finalize whose epilogue outlives the fusion
    # seconds of issue beyond the sides' own (the recompute move's re-run
    # producer body), set once the plan is lowered (fusion._issue_decision)
    issue: float = 0.0
    # the realized tile: the config generator's primary blocks (Inductor's
    # table where the kernel has no generator); what the residency rule and
    # the in-flight terms read, the owned `tile` being the plan's lower bound
    realized_tile: int = 1
    realized_warps: int = 0  # the primary pick's num_warps (0: Inductor's rule)
    reductions: int = 0
    persistent: bool = False
    # MO2's node form: finalize kernels, one per partial (the scheduler pairs
    # nodes that share a buffer, so sibling finalizes are not fused yet)
    finalize_launches: int = 0
    # bytes a looped kernel reads again in a later pass over its row (the
    # generalized lowering's one nest per reduction level); priced by
    # `reread_cost` from where the row sits between the passes
    reread_bytes: float = 0.0

    @property
    def bytes(self) -> float:
        """Bytes moved with their amplification (partials apart)."""
        return sum(b * a for b, a in self.loads.values()) + sum(
            b * a for b, a in self.stores.values()
        )

    @property
    def amplified(self) -> list[str]:
        return [
            f"{b}x{a:g}" for b, (_, a) in {**self.loads, **self.stores}.items() if a > 1
        ]

    @property
    def partial_bytes(self) -> int:
        return self.programs * self.cols * 4 if self.rows else 0

    @property
    def state_bytes(self) -> int:
        return self.tile * self.live * 4

    @property
    def realized_state(self) -> int:
        return self.realized_tile * self.live * 4

    def with_chunk(self, k: int) -> KernelCost:
        programs = max(1, -(-self.rows // k))
        return dataclasses.replace(self, programs=programs, chunk=k)


def saving_bound(
    reads_a: dict[str, int],
    writes_a: dict[str, int],
    reads_b: dict[str, int],
    writes_b: dict[str, int],
) -> tuple[float, float]:
    """An upper bound of the bytes a fusion of two sides can save, from
    their dependency sets alone (no realization): shared reads once instead
    of twice, intermediates that may die (written by one, read by the
    other: their write and read-back), and one launch; with the smaller
    side's bytes, which the margin applies to. `reads_*` / `writes_*` map
    buffer -> bytes."""
    shared = sum(b for buf, b in reads_a.items() if buf in reads_b)
    inter = sum(2 * b for buf, b in writes_a.items() if buf in reads_b)
    inter += sum(2 * b for buf, b in writes_b.items() if buf in reads_a)
    total_a = sum(reads_a.values()) + sum(writes_a.values())
    total_b = sum(reads_b.values()) + sum(writes_b.values())
    return shared + inter + launch_bytes(), max(1.0, min(total_a, total_b))


def reread_cost(k: KernelCost, dev: Device) -> tuple[float, int]:
    """What a kernel's re-read of its row costs: the bytes charged and the
    dependent DRAM passes. A program's re-read footprint (its share of
    `reread_bytes`) that stays on chip between the passes, in the SM's
    register file / L1 with its resident neighbours or in L2 across every
    resident program (the device's own sizes: register file, block and warp
    slots, L2; no threshold), is served at
    the L2 rate (the sides' credit, `L2_REREAD`) and is no DRAM round trip;
    otherwise it is DRAM again: full bytes and a pass of round trips."""
    if not k.reread_bytes:
        return 0.0, 1
    per_program = k.reread_bytes / k.programs
    # resident programs per SM: the register file, the block slots, and the
    # warp slots at Inductor's warps for the tile (triton_config's rule, one
    # element per thread, 1 to 8 warps: the config generator's estimate)
    warps = k.realized_warps or max(1, min(8, k.realized_tile // 256))
    per_sm = min(
        dev.blocks,
        dev.warp_slots // warps,
        max(1, dev.regfile_bytes // max(1, k.realized_state)),
    )
    resident = min(k.programs, dev.sms * per_sm)
    on_chip = (
        per_program * per_sm <= dev.regfile_bytes
        or per_program * resident <= dev.l2_bytes
    )
    if on_chip:
        return (k.reread_bytes / L2_REREAD if REREAD_CHARGE else 0.0), 1
    return k.reread_bytes, k.phases


def total_bytes(k: KernelCost, dev: Device) -> float:
    """The kernel's bytes with its re-reads as priced."""
    return k.bytes + reread_cost(k, dev)[0]


def latency_bytes(k: KernelCost, dev: Device) -> float:
    """Little's law per kernel, in bytes: the state its elements hold in
    registers (4 B per loaded operand and accumulator) passes through the
    SMs' register files in rounds, each a dependent memory round trip the
    bandwidth cannot hide, once per pass over the elements from DRAM (a pass
    over an on-chip row adds none: `reread_cost`). Blocks cancel: a wider
    tile makes fewer programs resident (the config generator's resident
    estimate refines this)."""
    rounds = k.numel * 4 * k.live / (dev.sms * dev.regfile_bytes)
    phases = reread_cost(k, dev)[1] if k.reread_bytes else k.phases
    return rounds * phases * ROUND_SECONDS * BANDWIDTH


def wave(k: KernelCost, dev: Device) -> float:
    """What a kernel under a wave pays: idle SMs move nothing, so its bytes
    cost sms / programs times their bandwidth time (Q5's 64 programs of 132
    double its bytes). The term of the occupancy guard, on both sides of the
    decision (relative: the sides under a wave pay the same); off with it."""
    if "occupancy" not in GUARDS:
        return 1.0
    return max(1.0, dev.sms / max(1, k.programs))


def base_bytes(kernels: list[KernelCost], dev: Device) -> tuple[float, list[str]]:
    """Bytes the sides move as they are, in order: loads and stores with
    their amplification, a re-read within L2 capacity of its last touch
    discounted (the one place the sides' realized behavior enters: a
    structural fact of their working set), each kernel's bytes at its wave
    factor; one line per kernel."""
    total = 0.0
    lines = []
    moved = 0  # bytes moved so far; a buffer's last touch is a point on it
    last: dict[str, int] = {}
    window = L2_CREDIT_FRACTION * dev.l2_bytes
    for k in kernels:
        nbytes = 0.0
        for buf, (b, amp) in k.loads.items():
            # the part of the buffer still resident: what the window holds
            # beyond the traffic since its touch (a buffer larger than the
            # window is never resident whole)
            room = window - (moved - last[buf]) if buf in last else 0.0
            hit = min(b, max(0.0, room))
            nbytes += (hit / L2_CREDIT + (b - hit)) * amp
            last[buf] = moved + int(b)
        for buf, (b, amp) in k.stores.items():
            nbytes += b * amp
            last[buf] = moved + int(b)
        moved += int(nbytes)
        w = wave(k, dev)
        total += nbytes * w
        amped = k.amplified
        lines.append(
            f"{k.name}: {nbytes * w / 2**20:.1f} MB ({len(k.loads)} loads, {len(k.stores)} stores"
            + (f", amp {' '.join(amped)}" if amped else "")
            + f"), {k.programs} programs"
            + (f" (x{w:.1f} under a wave)" if w > 1 else "")
        )
    return total, lines


def amplified_bytes(k: KernelCost) -> dict[str, float]:
    """buf -> the extra bytes its amplification moves."""
    return {b: n * (a - 1) for b, (n, a) in {**k.loads, **k.stores}.items() if a > 1}


def guards(k: KernelCost, dev: Device) -> list[str]:
    """The guards the candidate fails, by name with the numbers."""
    out = []
    # an amplified access matters once its extra sectors are a launch's worth
    amped = {b: x for b, x in amplified_bytes(k).items() if x > launch_bytes()}
    amped_text = " ".join(f"{b} +{x / 2**20:.0f} MB" for b, x in amped.items())
    checks = {
        "amplification": (bool(amped), f"amplification ({amped_text})"),
        # occupancy is relative to the sides: named in fusion_decision
        # the round trips may exceed the bandwidth time by the margin, the
        # model's declared error, and no more: T6 fp32's kernel at 1.1x of
        # its bytes is a measured 1.5x win, T6 bf16's at 2.2x a loss
        "latency": (
            latency_bytes(k, dev) > MARGIN * total_bytes(k, dev),
            f"latency ({latency_bytes(k, dev) / 2**20:.0f} MB of round trips over {total_bytes(k, dev) / 2**20:.0f} MB of bytes)",
        ),
        "state": (
            k.state_bytes > dev.regfile_bytes,
            f"state ({k.state_bytes // 2**10} KB per program over the register file)",
        ),
    }
    for name in GUARDS:
        if name not in checks:
            continue
        failing, text = checks[name]
        if failing:
            out.append(text)
    return out


@dataclasses.dataclass
class Decision:
    saved: float  # bytes the candidate does not move, launches included
    added: float  # partials, finalizes
    failed: list[str]  # guards failed
    lines: list[str]
    bytes: float = 0.0  # the candidate's own bytes

    @property
    def profitable(self) -> bool:
        """The sides, structurally the candidate's bytes plus the saving,
        exceed the candidate, its bytes plus the cost, by the margin:
        bytes + saved >= MARGIN x (bytes + added). The candidate's bytes
        enter because a launch saved on a 300 MB kernel is within the
        margin, the model's error, of reshaping that kernel."""
        if self.failed:
            return False
        return self.bytes + self.saved >= MARGIN * (self.bytes + self.added)

    @property
    def net(self) -> float:
        return self.saved - self.added

    @property
    def text(self) -> str:
        return (
            f"saved {self.saved / 2**20:.1f} MB, added {self.added / 2**20:.1f} MB"
            + (f", fails {', '.join(self.failed)}" if self.failed else "")
            + (
                f", under the margin of its {self.bytes / 2**20:.0f} MB"
                if not self.failed and not self.profitable
                else ""
            )
            + f" [{'; '.join(self.lines)}]"
        )


def fusion_decision(base: list[KernelCost], cand: KernelCost, dev: Device) -> Decision:
    """The candidate against the kernels it replaces (the sides as Inductor
    emits them and the split finalizes it absorbs)."""
    bytes_base, _ = base_bytes(base, dev)
    # the kernels the candidate replaces, less itself and the epilogue of
    # each absorbed finalize it cannot take (the eager reduce has no
    # epilogue: a bf16 dw keeps its cast kernel); the eager finalizes it
    # adds are costs, once
    launches = len(base) - 1 - sum(k.epilogue for k in base)
    w = wave(cand, dev)
    nbytes = total_bytes(cand, dev) * w
    reread, dram_phases = reread_cost(cand, dev)
    where = "on chip" if dram_phases == 1 else "from DRAM"
    saved = bytes_base - nbytes + launches * launch_bytes()
    added = 2 * cand.partial_bytes + cand.finalize_out_bytes
    added += cand.finalizes * FINALIZE_SECONDS * BANDWIDTH
    added += cand.issue * BANDWIDTH
    added += cand.finalize_launches * launch_bytes()
    lines = [
        f"{cand.name}: {nbytes / 2**20:.1f} MB ({len(cand.loads)} loads,"
        f" {len(cand.stores)} stores"
        + (f", re-reads {reread / 2**20:.1f} MB {where}" if reread else "")
        + f"), {cand.programs} programs"
        + (
            f", chunk {cand.chunk}, partials {2 * cand.partial_bytes / 2**20:.1f} MB"
            if cand.chunk
            else ""
        )
        + f", {launches:+d} launches"
        + (f" (x{w:.1f} under a wave)" if w > 1 else "")
        + (f", {cand.finalizes} finalizes" if cand.finalizes else "")
        + (f", issue {cand.issue * 1e6:.0f} us beyond the sides" if cand.issue else "")
        + (
            f", {cand.finalize_launches} finalize kernels"
            if cand.finalize_launches
            else ""
        )
    ]
    decision = Decision(saved, added, guards(cand, dev), lines, nbytes)
    # the occupancy guard, relative: a candidate under a wave with fewer
    # programs than any side, when that drop costs more than the saving
    # (the wave factor is in both sides' bytes); sides under a wave too
    # lose no occupancy by fusing, and keep the launch and the intermediate
    fewest = min((k.programs for k in base), default=cand.programs)
    under = cand.programs * MARGIN < dev.sms and cand.programs < fewest
    if "occupancy" in GUARDS and under and not decision.profitable:
        decision.failed.insert(
            0,
            f"occupancy ({cand.programs} programs under a wave of {dev.sms} SMs,"
            f" the sides' fewest {fewest})",
        )
    return decision


def _nests(kernel: Kernel) -> dict[str, tuple[int, ...]]:
    """member name -> the chain of Loop objects it sits under (sibling nests
    over one atom are distinct nests: each loads its operands again)."""
    out: dict[str, tuple[int, ...]] = {}

    def walk(t: Any, chain: tuple[int, ...]) -> None:
        if isinstance(t, Leaf):
            out[t.member.name] = chain
        else:
            for ch in t.children:
                walk(ch, (*chain, id(t)))

    for t in kernel.root:
        walk(t, ())
    return out


def kernel_cost(
    name: str, kernel: Kernel, real: Realization, scheduler: Any
) -> KernelCost:
    """The terms' inputs for a realized kernel: each access's bytes and
    amplification from the realization's layout, the partials of
    grid-reduced members. A buffer written and read only inside the kernel
    (not a graph output) is never moved."""
    hint = V.graph.sizevars.optimization_hint
    axes = tensor_axes(real)
    tensor_dims = [d.name for d in real.dims if axes[d.name] is not None]
    lane = max(tensor_dims, key=lambda n: axes[n]) if tensor_dims else None  # type: ignore[arg-type]
    plan = real.inductor
    looped = OrderedSet([d.name for d in real.looped])
    extents = {d.name: hint(d.extent) for d in real.dims}
    # the chunked spelling's GridDim carries its chunk as a sympy constant
    chunked = next((g for g in real.grid if g.chunk is not None), None)
    chunk = hint(chunked.chunk) if chunked is not None else 0
    # a program's partial row: the member's parallel atoms less the node
    # form's chunk index (a grid atom)
    cols = 0
    for m in kernel.members:
        if m.grid_reduced:
            own = [a for a in m.parallel if a not in kernel.grid]
            cols += math.prod(hint(kernel.sizes[a]) for a in own) if own else 1

    # the autotuner's list for a configured realization
    # (realization.autotune_candidates: the structural candidates, which the
    # runtime runs as given, then Inductor's configs under the floors); its
    # first entry is the primary the terms read. The autotuner may pick any
    # entry: a term that depends on the block prices the primary, the one
    # the generator sized by the nests' budgets
    pickable = autotune_candidates(real)
    primary = pickable[0] if pickable else {}

    def known_block(prefix: str) -> int | None:
        """The block the realization owns along a dim: a persistent tile's
        extent, a pinned block, the chunked spelling's XBLOCK from its chunk."""
        if prefix.startswith("r") and prefix not in looped:
            return extents[prefix]
        if (b := plan.min_blocks.get(f"{prefix.upper()}BLOCK")) is not None:
            return int(b)
        if chunked is not None and chunked.dim.name == prefix:
            return rsplit_xblock(chunk, cols)
        return None

    def block(prefix: str) -> int:
        """The realized block along a dim: the config generator's primary
        pick when the kernel is configured (a min_blocks entry is a floor the
        generator respects, not the block it picks: T1 nestedoff's R1 floor
        of 2 under a primary of 128), else the owned block, else an estimate
        of the autotuner's: a looped reduction tree up to 128 lanes
        (Inductor's reduction configs take a short loop whole), a grid dim
        what Inductor's tile budget leaves over the reduction blocks."""
        b = primary.get(f"{prefix.upper()}BLOCK")
        if b is not None:
            return int(b)
        b = known_block(prefix)
        if b is not None:
            return b
        if prefix.startswith("r"):
            return min(extents[prefix], 128)
        r_elems = 1
        for d in real.dims:
            if d.name.startswith("r"):
                r_elems *= known_block(d.name) or min(extents[d.name], 128)
        return max(1, min(128, TILE_ELEMS // r_elems))

    def prefix_of(m: Member, atom: str) -> str | None:
        ix = real.member_indices.get((m.name, atom)) or real.indices.get(atom)
        return ix.dim.name if ix is not None else None

    def amp_of(m: Member, acc: Any) -> float:
        if acc.opaque or acc.indirect:
            return 1.0
        elem = V.graph.get_dtype(acc.buf).itemsize
        atom = contiguous_atom(m, acc)
        if atom is None:
            touched = OrderedSet(
                [
                    prefix_of(m, m.split_atom[(t.var, t.lo)])
                    for t in acc.terms
                    if (t.var, t.lo) in m.split_atom
                ]
            )
            # a broadcast along the lanes is resident; a strided lane access
            # touches one sector per element
            return 1.0 if lane not in touched else max(1.0, SECTOR / elem)
        lanes = run_block(m, acc)
        amp = max(1.0, SECTOR / (elem * lanes))
        # a segment of lanes on a row stride that is not a whole number of
        # sectors straddles one extra sector (the sink backward's 1025-column
        # rows: +1/16 at bf16 and lane 256, a measured 7% behind Inductor)
        rows = [hint(t.stride) for t in acc.terms if hint(t.stride) > 1]
        if rows and (min(rows) * elem) % SECTOR:
            amp += SECTOR / (elem * lanes)
        return amp

    def run_block(m: Member, acc: Any) -> int:
        """The lanes one sector-run covers: from the stride-1 var, its digits
        inner to outer and then the next var whose stride is the span so
        far, each atom's block multiplied in while the blocks before it span
        their atoms whole (then consecutive lanes of the outer atom are
        consecutive addresses)."""
        ts = sorted(
            (t for t in acc.terms if t.var in m.var_splits),
            key=lambda t: hint(t.stride),
        )
        span = 1
        lanes = 1
        for t in ts:
            if hint(t.stride) != span:
                break
            for atom in reversed(m.atoms_of(t.var)):
                p = prefix_of(m, atom)
                if p is None:
                    return max(1, lanes)
                b = block(p)
                extent = hint(kernel.sizes[atom])
                lanes *= min(b, extent)
                span *= extent
                if b < extent:
                    return max(1, lanes)
        return max(1, lanes)

    members = kernel.members
    names = OrderedSet([m.name for m in members])
    written = OrderedSet([b for m in members for b in m.write_bufs])
    partial_bufs = OrderedSet(
        [b for m in members if m.grid_reduced for b in m.write_bufs]
    )
    outputs = OrderedSet(V.graph.get_output_names())

    def dead(buf: str) -> bool:
        if buf not in written or buf in outputs:
            return False
        sb = scheduler.name_to_buf.get(buf)
        return sb is not None and all(
            u.is_weak or u.node.get_name() in names for u in sb.users
        )

    loads: dict[str, tuple[int, float]] = {}
    stores: dict[str, tuple[int, float]] = {}
    # the generalized looped lowering opens one nest per reduction level and
    # loads its operands in each: what a buffer's nests read beyond its size
    # is read again (pigeonhole: two nests over disjoint halves re-read
    # nothing, two over the whole buffer re-read it once)
    looped_general = plan.generalized and not plan.persistent
    nest_of = _nests(kernel) if looped_general else {}
    touched: dict[str, dict[tuple[int, ...], int]] = {}
    for m in members:
        for acc in m.accesses:
            buf = acc.buf
            # a partial is the workspace's; a read of a buffer the kernel
            # writes is the producer's value (legality: same index), not a
            # load; a dead intermediate is never stored
            if (
                buf in partial_bufs
                or (buf in written and not acc.is_write)
                or dead(buf)
            ):
                continue
            nbytes = hint(V.graph.get_numel(buf)) * V.graph.get_dtype(buf).itemsize
            a = amp_of(m, acc)
            if m.replicated and not acc.is_write:
                # the held move: a member replicated along the grid reads its
                # inputs once per program, every read after the first an L2
                # re-read of the same buffer
                nbytes = int(nbytes * (1 + (max(1, real.programs) - 1) / L2_REREAD))
            if os.environ.get("ST_COST_DEBUG"):
                atom = contiguous_atom(m, acc)
                p = prefix_of(m, atom) if atom else None
                print(
                    f"cost {name}: {m.name} {'store' if acc.is_write else 'load'} {buf}"
                    f" atom={atom} prefix={p} block={block(p) if p else None} amp={a:g}"
                    f" lane={lane} dims={[d.name for d in real.dims]} looped={sorted(looped)}"
                )
            target = stores if acc.is_write else loads
            prev = target.get(buf)
            target[buf] = (nbytes, max(a, prev[1]) if prev else a)
            if not acc.is_write and m.name in nest_of:
                # the elements this nest reads of the buffer (its vars'
                # ranges); members of one nest share the read (CSE)
                vs = [v for v in m.vars if v in acc.index.free_symbols]
                elems = math.prod(hint(m.ranges[v]) for v in vs) if vs else 1
                per_nest = touched.setdefault(buf, {})
                nest = nest_of[m.name]
                per_nest[nest] = max(per_nest.get(nest, 0), elems)
    node = kernel.finalize.get("chunk") == "node"
    out_bytes = sum(
        hint(V.graph.get_numel(b)) * V.graph.get_dtype(b).itemsize for b in partial_bufs
    )
    if node:
        # the node form's finalizes are Inductor's second stages: priced as
        # one launch per partial and the partials read back (2 x partial_bytes)
        out_bytes = 0
    n_red = sum(1 for m in members if m.is_reduction)
    # a persistent kernel loads its elements once; the looped generalized
    # one passes over them once per reduction level
    phases = n_red if looped_general else 1
    reread = 0.0
    for buf, per_nest in touched.items():
        numel = hint(V.graph.get_numel(buf))
        extra = sum(per_nest.values()) - numel
        if extra > 0:
            reread += extra * V.graph.get_dtype(buf).itemsize * loads[buf][1]
    # the iteration space and per-program tile of the widest member, over
    # its own atoms (op4's 192 columns beside op0's 256 are not a 192 x 256
    # space); the tile is the blocks the realization owns (persistent
    # extents, pinned blocks), unowned dims count 1. A block is a dim's: two
    # atoms of one member merged into one dim (a digit split's quotient and
    # remainder) share it, so the tile along a dim is the block against the
    # member's span on that dim, once (the mxfp4 pack's x of 4096 x 128
    # under XBLOCK 128 is a tile of 128, not 128 x 128)
    numel = 1
    tile = 1
    realized_tile = 1
    for m in members:
        m_numel = 1
        spans: dict[str, int] = {}  # dim -> the member's elements along it
        for atom in m.loop_atoms:
            if atom not in kernel.sizes:
                continue
            n = hint(kernel.sizes[atom])
            m_numel *= n
            ix = real.member_indices.get((m.name, atom)) or real.indices.get(atom)
            if ix is not None:
                spans[ix.dim.name] = spans.get(ix.dim.name, 1) * n
        m_tile = 1
        m_realized = 1
        for dim, span in spans.items():
            b = known_block(dim)
            m_tile *= min(span, b) if b is not None else 1
            m_realized *= min(span, block(dim))
        numel = max(numel, m_numel)
        tile = max(tile, m_tile)
        realized_tile = max(realized_tile, m_realized)
    if os.environ.get("ST_COST_DEBUG"):
        print(
            f"cost {name}: numel={numel} extents={extents}"
            f" live={len(loads) + n_red} phases={phases} red={n_red} tile={tile}"
            f" persistent={plan.persistent} generalized={plan.generalized} chunk={chunk}"
            f" min_blocks={plan.min_blocks} primary={primary} realized_tile={realized_tile} reread={reread / 2**20:.1f}MB"
        )
    return KernelCost(
        name,
        loads,
        stores,
        real.programs,
        cols,
        extents[chunked.dim.name] if chunked is not None else 0,
        chunk,
        out_bytes,
        0 if node else len(partial_bufs),
        numel,
        len(loads) + n_red,
        max(1, phases),
        tile,
        realized_tile=realized_tile,
        realized_warps=int(primary.get("num_warps", 0)),
        reductions=n_red,
        persistent=bool(plan.persistent),
        finalize_launches=len(partial_bufs) if node else 0,
        reread_bytes=reread,
    )


__all__ = [
    "Decision",
    "Device",
    "KernelCost",
    "base_bytes",
    "fusion_decision",
    "device_constants",
    "guards",
    "issue_seconds",
    "kernel_cost",
    "latency_bytes",
    "reread_cost",
    "saving_bound",
    "total_bytes",
    "wave",
]
