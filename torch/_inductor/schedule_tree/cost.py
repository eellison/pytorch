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
is the partials written and read back and the finalizes' launches, beyond
those the sides hold already (`held_bytes`). The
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

import collections
import contextlib
import dataclasses
import functools
import hashlib
import itertools
import logging
import math
import os
import re
import sys
from typing import Any, TYPE_CHECKING

import torch
from torch.utils._ordered_set import OrderedSet

from ..runtime.hints import TRITON_MAX_BLOCK
from ..runtime.runtime_utils import next_power_of_2
from ..utils import prefix_is_reduction
from ..virtualized import V
from . import device as device_tables
from .configs import candidates, LOOP_STATE_BUDGET_PER_THREAD, step_live
from .device import B200, DeviceConstants, H100, SECTOR
from .lower import partial_dtype
from .realization import tensor_axes, TILE_ELEMS
from .structure import contiguous_atom, Leaf


log = logging.getLogger(__name__)

# why -> the kernels priced without the config list they would be emitted
# with (`KernelCost.unlisted`); the decision's inputs for them are a guess
unlisted_kernels: collections.Counter[str] = collections.Counter()


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from .realization import Realization
    from .structure import Kernel, Member

MARGIN = 1.2  # the saving must exceed the cost by this factor (model error)
# the share of the decisions the model is sure of that the arbiter still
# measures (a deterministic sample on the sequence key): the ledger's labels
# where the model is confident, without which the band could only grow
AUDIT_FRACTION = float(
    os.environ.get("TORCHINDUCTOR_SCHEDULE_TREE_AUDIT_FRACTION", "0.05")
)
# an on-chip in-kernel re-read charged at the L2 rate (False: no bytes, the
# phases alone; the table's A/B of section 3f)
REREAD_CHARGE = True
L2_BYTES: int | None = None  # overrides the device's L2 size (tests)
# the measured constants (bandwidth, round trips, floors, L2 rates) are the
# device's: device.py's table, `Device.k`
# the per-program critical path (device.py's trip constants): a kernel whose
# programs are few and long (the primary gate's program collapse: a wide
# producer fused into a 128 - 1024-program consumer) takes at least its
# waves of programs x trips x that trip: `critical_path_bytes`. Off until
# checked against the forced collapse rows' residuals (plan 3v)
CRITICAL_PATH = False
# the per-program floor (plan 3as, DESIGN_per_cta.md; device.py's
# t_cta_seconds): a kernel takes at least programs x t_CTA / SMs;
# mean_sum_60b7's lane spelling (1,152,000 programs of 1 KB) is 707 us by it
# against 538 of bytes, and the split spelling's 72,000 programs are not
# bound. `shadow_programs` prices with it on when it is off
PROGRAM_FLOOR = True
# the guards, by name; a test lifts one to show what it alone declines
GUARDS = ("amplification", "occupancy", "latency", "state")
# the guards a measurement may overrule under the arbiter (measurement_required):
# each stands for a fact of the compiled kernel that its timing shows (bytes in
# flight, register pressure); with the arbiter off they veto like the others
# (but for LATENCY_OVERRIDE)
MEASURED_GUARDS = ("latency", "state")
# the devices whose latency refusal the price overrides (Decision.overridden):
# over an H100's 24 timed latency calls the veto missed 7 wins and a price
# under the margin took 16 with one loss (st-astra/LEAD_PLAN.md, Dec 8 02:14);
# a B200 keeps the veto until it has its own calls
LATENCY_OVERRIDE = ("H100",)


@dataclasses.dataclass(frozen=True)
class Device:
    sms: int
    l2_bytes: int
    regfile_bytes: int = device_tables.DEFAULT_REGFILE_BYTES
    warp_slots: int = device_tables.DEFAULT_WARP_SLOTS
    blocks: int = device_tables.DEFAULT_BLOCKS
    k: DeviceConstants = H100  # the measured constants it is priced with

    def bytes_of(self, seconds: float) -> float:
        """Seconds in the decision's currency, bytes at the bandwidth: the
        one place a time is converted."""
        return seconds * self.k.bandwidth


@functools.cache
def _device(index: int) -> Device:
    props = torch.cuda.get_device_properties(index)
    t = device_tables
    l2 = getattr(props, "L2_cache_size", None) or t.DEFAULT_L2_BYTES
    regs = getattr(props, "regs_per_multiprocessor", None)
    threads = getattr(props, "max_threads_per_multi_processor", None)
    sms = props.multi_processor_count
    return Device(
        sms,
        l2,
        regs * 4 if regs else t.DEFAULT_REGFILE_BYTES,
        threads // 32 if threads else t.DEFAULT_WARP_SLOTS,
        k=t.constants(t.device_name(props.major, props.minor, sms)),
    )


def device_constants(device: torch.device) -> Device:
    if device.type != "cuda":
        dev = Device(device_tables.DEFAULT_SMS, device_tables.DEFAULT_L2_BYTES)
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


def launch_bytes(dev: Device) -> float:
    return dev.bytes_of(dev.k.launch_seconds)


def floor_bytes(dev: Device) -> float:
    """A kernel's least time, in bytes at the bandwidth."""
    return dev.bytes_of(dev.k.kernel_floor_seconds)


def issue_seconds(elements: int, dev: Device) -> float:
    """Statement-elements at a streaming program's issue rate (the SMs' fp32
    lanes at the clock; device.py's issue_*), the issue term's currency before
    `decide` prices it in bytes at the bandwidth."""
    return elements / (dev.sms * dev.k.issue_lanes_per_sm * dev.k.issue_clock_hz)


@dataclasses.dataclass
class KernelCost:
    """What the decision needs of one realized kernel."""

    name: str
    loads: dict[str, tuple[int, float]]  # buf -> (bytes, amp)
    stores: dict[str, tuple[int, float]]
    programs: int
    cols: int = 0  # elements of one partial row, over the partial buffers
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
    # programs per SM pinned from outside (the register prior's band, a
    # compiled n_regs): resident_per_sm takes it over the state estimate
    residency_pin: int = 0
    trips: int = 1  # steps of a program's loops (the product over its looped dims)
    # the bytes one program's step (the realized tile) loads, 0 when no step
    # is recorded (hand-built costs keep the register-state estimate)
    step_bytes: float = 0.0
    # the realized step's in-bounds fraction (tile quantization): masked
    # lanes move no DRAM bytes but hold registers and issue slots
    fill: float = 1.0
    # per member: (name, allocated lanes, active lanes) of its own tile
    member_tiles: tuple[tuple[str, int, int], ...] = ()
    # fill averaged over a program's steps, the loop tail included (sum_281f's
    # 1152 rows over 3 x 512: 0.75 where `fill` reads the first step's 1.0);
    # logged for the candidate dataset, not priced (Dec 5: features, not terms)
    fill_steps: float = 1.0
    # the unique bytes of the buffers a looped kernel reads again (the cache
    # footprint `reread_cost` tests; `reread_bytes` is the volume it charges)
    reread_footprint: float = 0.0
    # the autotune candidate this cost is priced under (the fastest of the
    # kernel's list by `time_bytes`) and how many the list had
    config: dict[str, int] = dataclasses.field(default_factory=dict)
    alternatives: int = 1
    reductions: int = 0
    persistent: bool = False
    # MO2's node form: finalize kernels, one per partial (the scheduler pairs
    # nodes that share a buffer, so sibling finalizes are not fused yet)
    finalize_launches: int = 0
    # bytes a looped kernel reads again in a later pass over its row (the
    # generalized lowering's one nest per reduction level); priced by
    # `reread_cost` from where the row sits between the passes
    reread_bytes: float = 0.0
    # the lane spelling's partial slots (a slot per lane along the
    # grid-reduced atoms, times the column member's output): fixed by the
    # structure, not by the blocks a config puts in a program
    partial_elems: int = 0
    # bytes of a partial element: the workspace's dtype (the member's own
    # buffer's in the node form), the mean over the partials' elements
    partial_width: float = 4.0
    # the same in the members' own dtypes: the node form's partial
    member_width: float = 4.0
    # each partial's share of the partials' bytes in the members' dtypes (the
    # node form's finalize kernels each read their own)
    member_shares: tuple[float, ...] = ()
    # buf -> sectors per sector's worth before the completed-store discount
    # (the check reads these against the compiled layout)
    raw_amps: dict[str, float] = dataclasses.field(default_factory=dict)
    # why the kernel is priced without the config list it would be emitted
    # with ("" when the list is the emitter's)
    unlisted: str = ""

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
        """The partials as the lowering allocates them (partial_target): a
        row per chunk of the blocked dim, not per launched program (a chunk's
        row is shared by the programs along the other grid dims)."""
        if self.partial_elems:
            return round(self.partial_elems * self.partial_width)
        if not self.rows:
            return 0
        parts = -(-self.rows // self.chunk) if self.chunk else self.programs
        return round(parts * self.cols * self.partial_width)

    @property
    def state_bytes(self) -> int:
        # the larger of the owned tile's state and the realized step's (a
        # step the register file cannot hold spills: the catalog's
        # f2eb6784cabb, 8192 elements x 10 live values per program)
        return max(self.tile, self.realized_tile) * self.live * 4

    @property
    def realized_state(self) -> int:
        return self.realized_tile * self.live * 4

    @property
    def priced_warps(self) -> int:
        """The realized warps, or Inductor's rule for the tile where the
        primary pick names none: one element per thread, 1 to 8 warps."""
        return self.realized_warps or max(1, min(8, self.realized_tile // 256))

    def with_chunk(self, k: int) -> KernelCost:
        # only the chunked dim's count moves with the chunk: the programs
        # along the kernel's other grid dims are launched at every rung
        was = max(1, -(-self.rows // self.chunk)) if self.chunk else self.programs
        programs = max(1, -(-self.rows // k)) * max(1, self.programs // was)
        return dataclasses.replace(self, programs=programs, chunk=k)

    def node_form(self) -> KernelCost:
        """A chunked kernel's wrapper form as its node form (MO2): each
        eager finalize a kernel over a partial in its member's dtype."""
        return dataclasses.replace(
            self,
            finalizes=0,
            finalize_out_bytes=0,
            finalize_launches=self.finalizes,
            partial_width=self.member_width,
        )


def saving_bound(
    reads_a: dict[str, int],
    writes_a: dict[str, int],
    reads_b: dict[str, int],
    writes_b: dict[str, int],
    dev: Device,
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
    return shared + inter + launch_bytes(dev), max(1.0, min(total_a, total_b))


def reread_cost(k: KernelCost, dev: Device) -> tuple[float, int]:
    """What a kernel's re-read of its row costs: the bytes charged and the
    dependent DRAM passes. A program's re-read footprint (its share of
    `reread_bytes`) that stays on chip between the passes, in the SM's
    register file / L1 with its resident neighbours or in L2 across every
    resident program (the device's own sizes: register file, block and warp
    slots, L2; no threshold), is served at
    the L2 rate (`l2_reread`) and is no DRAM round trip;
    otherwise it is DRAM again: full bytes and a pass of round trips."""
    if not k.reread_bytes:
        return 0.0, 1
    # the footprint between the passes is the unique bytes, not the volume
    # (three passes over a row keep one row); a hand-built cost without a
    # footprint recorded keeps the volume
    footprint = k.reread_footprint or k.reread_bytes
    per_program = footprint / k.programs
    per_sm = resident_per_sm(k, dev)
    on_chip = (
        per_program * per_sm <= dev.regfile_bytes
        or per_program * resident_programs(k, dev) <= dev.k.l2_fraction * dev.l2_bytes
    )
    if on_chip:
        return (k.reread_bytes / dev.k.l2_reread if REREAD_CHARGE else 0.0), 1
    return k.reread_bytes, k.phases


def resident_per_sm(k: KernelCost, dev: Device) -> int:
    """Programs an SM holds at once: the fewest of the block slots, the warp
    slots at the realized warps (Inductor's rule for the tile where the
    primary pick names none: one element per thread, 1 to 8 warps), and the
    register file over the realized step's state."""
    slots = min(dev.blocks, max(1, dev.warp_slots // k.priced_warps))
    if k.residency_pin:
        return max(1, min(slots, k.residency_pin))
    return min(slots, max(1, dev.regfile_bytes // max(1, k.realized_state)))


def resident_programs(k: KernelCost, dev: Device) -> int:
    """Programs resident at once across the device, no more than the grid."""
    return min(k.programs, dev.sms * resident_per_sm(k, dev))


def in_flight_bytes(k: KernelCost, dev: Device) -> float:
    """Bytes the resident programs have on the way at once: each program's
    step loads (the active lanes' bytes: `step_bytes`), no more than its
    warps keep outstanding (persm_bench: 1 KB a warp), times the programs
    resident."""
    per_program = min(k.step_bytes, k.priced_warps * dev.k.warp_outstanding_bytes)
    return resident_programs(k, dev) * per_program


def starvation(k: KernelCost, dev: Device) -> float:
    """How far a kernel's stream falls short of the bandwidth: the
    bandwidth-delay product (at the streaming round trip) over the bytes its
    resident programs keep in flight, 1 when they cover it (or no step is
    recorded)."""
    if not k.step_bytes:
        return 1.0
    needed = dev.k.saturation_inflight_bytes
    return max(1.0, needed / max(in_flight_bytes(k, dev), 1.0))


def total_bytes(k: KernelCost, dev: Device) -> float:
    """The kernel's bytes with its re-reads as priced."""
    return k.bytes + reread_cost(k, dev)[0]


def latency_bytes(k: KernelCost, dev: Device) -> float:
    """The larger of two Little's-law readings of a kernel's dependent
    latency, in bytes. By state: the state its elements hold in registers
    (4 B per loaded operand and accumulator) passes through the SMs'
    register files in rounds, each a dependent round trip the bandwidth
    cannot hide, once per pass over the elements from DRAM (a pass over an
    on-chip row adds none: `reread_cost`; bf16 halves the bytes and not the
    rounds: T6 bf16's looped kernel loses where fp32 wins). By bytes in
    flight: a stream runs at the bandwidth only while the bytes its resident
    programs keep in flight cover the bandwidth-delay product (bandwidth x
    stream_round_seconds); fewer or smaller steps (Q5's 64 programs) stream
    at that fraction (`starvation`). The step is the emitted configuration's primary
    pick (kernel_cost)."""
    rounds = k.numel * 4 * k.live / (dev.sms * dev.regfile_bytes)
    phases = reread_cost(k, dev)[1] if k.reread_bytes else k.phases
    by_state = dev.bytes_of(rounds * phases * dev.k.round_seconds)
    return max(by_state, total_bytes(k, dev) * starvation(k, dev))


def wave(k: KernelCost, dev: Device) -> float:
    """Wave quantization: programs go to the SMs round robin, so the kernel
    takes ceil(programs / SMs) program-times where the ideal is programs /
    SMs (a 1.06-wave kernel pays 2, 128 programs on 132 SMs pay 1.03); under
    one wave the idle SMs move nothing (Q5's 64 programs pay 2.06). The term
    of the occupancy guard, on both sides of the decision (relative: sides as
    quantized lose nothing by fusing); off with it."""
    if "occupancy" not in GUARDS or k.programs <= 0:
        return 1.0
    return math.ceil(k.programs / dev.sms) * dev.sms / k.programs


def cta_bandwidth(warps: int, dev: Device) -> float:
    """What one resident CTA streams on its own: 4 GB/s a warp's worth,
    growing as the square root of its warps (4 / 8 / 16 GB/s at 1 / 4 / 16,
    the measured 4 / 10 / 15), no more than the SM's share."""
    one_warp = dev.k.cta_bandwidth_1warp
    return min(dev.k.sm_share_bandwidth, one_warp * math.sqrt(max(1, warps)))


def critical_path_bytes(k: KernelCost, dev: Device) -> float:
    """The per-program critical path, in bytes at the bandwidth: the waves
    of programs the device runs (programs over the programs resident at
    once) times a program's trips, each the fixed trip cost plus the
    resident programs' steps at what they stream together (their CTA
    bandwidths, no more than the SM's share). 0 while CRITICAL_PATH is off."""
    if not (CRITICAL_PATH or _shadow_chain) or k.programs <= 0 or not k.step_bytes:
        return 0.0
    per_sm = min(resident_per_sm(k, dev), max(1, -(-k.programs // dev.sms)))
    rounds = math.ceil(k.programs / max(1, dev.sms * per_sm))
    # one program's own chain: its trips, once per pass (a looped
    # generalized kernel opens one nest per reduction level over the same
    # range), each the fixed cost plus its step at what one CTA streams;
    # the programs resident together overlap their chains (a round takes
    # one chain), and where their streams add up to more than the SM's
    # share the bytes term is the longer one
    trip = dev.k.trip_fixed_seconds + k.step_bytes / cta_bandwidth(k.priced_warps, dev)
    return dev.bytes_of(rounds * k.trips * k.phases * trip)


_shadow_chain = False
_shadow_programs = False


def t_cta(warps: int, dev: Device) -> float:
    """Seconds an SM spends retiring one CTA of `warps` warps (t_cta_seconds:
    the measured points, the next measured warp count above)."""
    for w, seconds in dev.k.t_cta_seconds:
        if warps <= w:
            return seconds
    return dev.k.t_cta_seconds[-1][1]


def program_floor_bytes(k: KernelCost, dev: Device) -> float:
    """The per-program floor in bytes at the bandwidth: the kernel's programs
    over the SMs, each t_CTA at its warps. 0 while PROGRAM_FLOOR is off and
    no shadow asks for it."""
    if not (PROGRAM_FLOOR or _shadow_programs) or k.programs <= 0:
        return 0.0
    return dev.bytes_of(k.programs * t_cta(k.priced_warps, dev) / dev.sms)


def floors_bytes(k: KernelCost, dev: Device) -> float:
    """What a kernel takes at least whatever its bytes: its programs' critical
    path, the kernel floor, the per-program floor; the one maximum every
    pricing of a kernel's time reads (time_bytes, the sides in base_bytes,
    the candidate in fusion_decision)."""
    return max(
        critical_path_bytes(k, dev), floor_bytes(dev), program_floor_bytes(k, dev)
    )


@contextlib.contextmanager
def shadow_programs() -> Iterator[None]:
    """Price with the per-program floor on, for the shadow verdict the
    decision records beside its own."""
    global _shadow_programs
    prev = _shadow_programs
    _shadow_programs = True
    try:
        yield
    finally:
        _shadow_programs = prev


@contextlib.contextmanager
def shadow_chain() -> Iterator[None]:
    """Price with the per-program chain on, for the shadow verdict the
    decision records beside its own (the term is off until the held-out
    run reads those verdicts)."""
    global _shadow_chain
    prev = _shadow_chain
    _shadow_chain = True
    try:
        yield
    finally:
        _shadow_chain = prev


def time_bytes(k: KernelCost, dev: Device) -> float:
    """A kernel's time in the bytes currency: its bytes at its wave factor,
    its dependent latency, its programs' critical path or the kernel floor,
    whichever is longest. What the autotune list is ranked by: the
    autotuner runs the fastest candidate, so a kernel's cost is its fastest
    candidate's (`kernel_cost`)."""
    return max(
        total_bytes(k, dev) * wave(k, dev), latency_bytes(k, dev), floors_bytes(k, dev)
    )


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
    window = dev.k.l2_credit_fraction * dev.l2_bytes
    for k in kernels:
        nbytes = 0.0
        for buf, (b, amp) in k.loads.items():
            # the part of the buffer still resident: what the window holds
            # beyond the traffic since its touch (a buffer larger than the
            # window is never resident whole)
            room = window - (moved - last[buf]) if buf in last else 0.0
            hit = min(b, max(0.0, room))
            nbytes += (hit / dev.k.l2_credit + (b - hit)) * amp
            last[buf] = moved + int(b)
        for buf, (b, amp) in k.stores.items():
            nbytes += b * amp
            last[buf] = moved + int(b)
        moved += int(nbytes)
        w = wave(k, dev)
        # a side's time as the candidate's is priced: its bytes at its wave
        # factor, its programs' critical path or the floor (symmetric)
        total += max(nbytes * w, floors_bytes(k, dev))
        amped = k.amplified
        lines.append(
            f"{k.name}: {nbytes * w / 2**20:.1f} MB ({len(k.loads)} loads, {len(k.stores)} stores"
            + (f", amp {' '.join(amped)}" if amped else "")
            + f"), {k.programs} programs"
            + (f" (x{w:.2f} waves)" if w > 1.005 else "")
            + (f", no config list ({k.unlisted})" if k.unlisted else "")
        )
    return total, lines


def amplified_bytes(k: KernelCost) -> dict[str, float]:
    """buf -> the extra bytes its amplification moves."""
    return {b: n * (a - 1) for b, (n, a) in {**k.loads, **k.stores}.items() if a > 1}


def guards(k: KernelCost, dev: Device) -> list[str]:
    """The guards the candidate fails, by name with the numbers."""
    out = []
    # an amplified access matters once its extra sectors exceed the model's
    # margin on the kernel's own bytes (sum_30fd's x16 stream; not Q1's
    # scale store at 10% of its kernel)
    amped = {
        b: x
        for b, x in amplified_bytes(k).items()
        if x > (MARGIN - 1) * max(k.bytes, 1.0)
    }
    amped_text = " ".join(f"{b} +{x / 2**20:.0f} MB" for b, x in amped.items())
    checks = {
        "amplification": (bool(amped), f"amplification ({amped_text})"),
        # occupancy is relative to the sides: named in fusion_decision
        # the round trips may exceed the bandwidth time by the margin, the
        # model's declared error, and no more: T6 fp32's kernel at 1.1x of
        # its bytes is a measured 1.5x win, T6 bf16's at 2.2x a loss
        "latency": (
            latency_bytes(k, dev) > MARGIN * total_bytes(k, dev),
            f"latency ({latency_bytes(k, dev) / 2**20:.0f} MB of round trips over {total_bytes(k, dev) / 2**20:.0f} MB of bytes"
            + (
                f"; x{starvation(k, dev):.1f} starved: {in_flight_bytes(k, dev) / 2**20:.1f} MB in flight"
                f" of the {dev.k.saturation_inflight_bytes / 2**20:.1f} the bandwidth needs,"
                f" {resident_programs(k, dev)} resident programs x {k.step_bytes / 2**10:.1f} KB steps)"
                if starvation(k, dev) > 1
                else ")"
            ),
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
    # the predicted time ratio of the candidate to the sides (predicted_ratio),
    # logged in the text: the one quantity the ledger fits the band on and
    # cost.unsure gates on
    ratio: float | None = None
    # the latency guard alone refuses and the price, under the margin on a
    # LATENCY_OVERRIDE device, overrides it: the refusal stays in `failed`
    overridden: bool = False

    @property
    def profitable(self) -> bool:
        """The sides, structurally the candidate's bytes plus the saving,
        exceed the candidate, its bytes plus the cost, by the margin:
        bytes + saved >= MARGIN x (bytes + added). The candidate's bytes
        enter because a launch saved on a 300 MB kernel is within the
        margin, the model's error, of reshaping that kernel."""
        if self.failed and not self.overridden:
            return False
        return self.bytes + self.saved >= MARGIN * (self.bytes + self.added)

    @property
    def net(self) -> float:
        return self.saved - self.added

    @property
    def text(self) -> str:
        return (
            f"saved {self.saved / 2**20:.1f} MB, added {self.added / 2**20:.1f} MB"
            + (f", ratio {self.ratio:.3f}" if self.ratio is not None else "")
            + (f", fails {', '.join(self.failed)}" if self.failed else "")
            + (" (overridden by the price)" if self.overridden else "")
            + (
                f", under the margin of its {self.bytes / 2**20:.0f} MB"
                if not self.failed and not self.profitable
                else ""
            )
            + f" [{'; '.join(self.lines)}]"
        )


def measurement_required(d: Decision) -> list[str]:
    """The guards refusing a decision that only MEASURED_GUARDS refuse: under
    the arbiter it is timed against its sides, a valid winning comparison
    takes it and anything else keeps the sides (an overridden latency refusal
    too: the arbiter still times it and writes its row). [] when no guard
    refuses it or another guard does too."""
    names = [f.split(" ", 1)[0] for f in d.failed]
    return names if names and all(n in MEASURED_GUARDS for n in names) else []


def held_bytes(k: KernelCost, dev: Device) -> tuple[float, float]:
    """What a kernel's grid-reduced members cost beyond its own bytes: the
    partials written and read back, and with them the finalizes."""
    # the partials: the programs write them at the stream's rate; the eager
    # finalize reads them back at its own measured rate, the node form's
    # second stages at the stream's, each a kernel over its own partial (one
    # shape, the members' dtypes) and not under a kernel's floor
    read_back = float(k.partial_bytes)
    if k.finalizes:
        read_back = dev.bytes_of(k.partial_bytes / dev.k.finalize_bandwidth)
    elif n := k.finalize_launches:
        shares = k.member_shares if len(k.member_shares) == n else (1 / n,) * n
        read_back = sum(max(k.partial_bytes * s, floor_bytes(dev)) for s in shares)
    partials = k.partial_bytes + read_back
    held = partials + k.finalize_out_bytes
    held += dev.bytes_of(k.finalizes * dev.k.finalize_seconds)
    held += k.finalize_launches * launch_bytes(dev)
    return partials, held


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
    nbytes = max(total_bytes(cand, dev) * w, floors_bytes(cand, dev))
    programs_floor = program_floor_bytes(cand, dev)
    reread, dram_phases = reread_cost(cand, dev)
    where = "on chip" if dram_phases == 1 else "from DRAM"
    saved = bytes_base - nbytes + launches * launch_bytes(dev)
    partials, added = held_bytes(cand, dev)
    # a side that holds partials (a kernel taken earlier, Inductor's
    # mix-order pair) pays for them as it is: the step is charged what the
    # candidate adds over its sides, so one final kernel is charged the same
    # whichever join order reaches it
    paid = sum(held_bytes(k, dev)[1] for k in base)
    added -= paid
    # the issue beyond the sides is per lane, masked lanes included
    added += dev.bytes_of(cand.issue) / max(cand.fill, 1e-6)
    lines = [
        f"{cand.name}: {nbytes / 2**20:.1f} MB ({len(cand.loads)} loads,"
        f" {len(cand.stores)} stores"
        + (f", re-reads {reread / 2**20:.1f} MB {where}" if reread else "")
        + f"), {cand.programs} programs"
        + (
            f", chunk {cand.chunk}, partials {partials / 2**20:.1f} MB"
            if cand.chunk
            else ""
        )
        + (f", {paid / 2**20:.1f} MB held by the sides" if paid else "")
        + f", {launches:+d} launches"
        + (f" (x{w:.2f} waves)" if w > 1.005 else "")
        + (f", fill {cand.fill:.2f}" if cand.fill < 0.995 else "")
        + (f", {cand.finalizes} finalizes" if cand.finalizes else "")
        + (f", issue {cand.issue * 1e6:.0f} us beyond the sides" if cand.issue else "")
        + (
            f", programs' floor {programs_floor / 2**20:.1f} MB"
            if programs_floor > total_bytes(cand, dev) * w
            else ""
        )
        + (
            f", {cand.finalize_launches} finalize kernels"
            if cand.finalize_launches
            else ""
        )
        + (f", no config list ({cand.unlisted})" if cand.unlisted else "")
    ]
    decision = Decision(saved, added, guards(cand, dev), lines, nbytes)
    # the occupancy guard, relative: a candidate paying more wave
    # quantization than the margin and than every side, when the priced
    # check fails (the wave factor is in both sides' bytes); sides as
    # quantized lose nothing by fusing, and keep the launch and the
    # intermediate
    worst = max((wave(k, dev) for k in base), default=1.0)
    short = decision.bytes + decision.saved < MARGIN * (decision.bytes + decision.added)
    if "occupancy" in GUARDS and w > MARGIN and w > worst and short:
        decision.failed.insert(
            0,
            f"occupancy ({cand.programs} programs: x{w:.2f} waves of {dev.sms} SMs,"
            f" the sides' worst x{worst:.2f})",
        )
    names = [f.split(" ", 1)[0] for f in decision.failed]
    decision.overridden = (
        names == ["latency"] and not short and dev.k.device in LATENCY_OVERRIDE
    )
    # the predicted time ratio (predicted_ratio's definition): each side at its
    # bytes or its round trips and what it holds, plus the launches the
    # candidate saves; the candidate at its bytes or round trips plus all it
    # holds and its issue
    launches = len(base) - 1 - sum(k.epilogue for k in base)
    sides = sum(time_bytes(k, dev) for k in base) + launches * launch_bytes(dev) + paid
    mine = max(decision.bytes, latency_bytes(cand, dev)) + decision.added + paid
    decision.ratio = mine / max(sides, 1.0)
    return decision


# the declared error of the terms the arbiter's unsure band reads: the
# bytes, the wave factor, the re-read charge and the issue price at the
# model's margin; the stream round trip at the spread of its measurements
# (device.py's stream_round_slow_seconds)


def predicted_ratio(base: list[KernelCost], cand: KernelCost, dev: Device) -> float:
    """The candidate's predicted time against the sides', in bytes at the
    bandwidth: each side at its bytes (its wave factor in) or its round
    trips, whichever is longer (`time_bytes`), plus the launches the
    candidate saves; the candidate at its bytes or its round trips plus
    what it adds (partials, finalizes, issue beyond the sides, its own
    extra launches), as fusion_decision prices them. Below 1 the candidate
    is predicted faster."""
    ratio = fusion_decision(base, cand, dev).ratio
    if ratio is None:
        raise AssertionError("fusion_decision left the ratio unset")
    return ratio


def unsure(
    base: list[KernelCost],
    cand: KernelCost,
    dev: Device,
    *,
    plan_change: bool = False,
    symbolic: bool = False,
    novel: bool = False,
    family: str | None = None,
) -> list[str]:
    """The arbiter's band (plan 4b', Elias): one quantity, the predicted
    time ratio of the candidate to the sides, unsure inside the model's
    error band either way (the ledger's calibrated band for `family`,
    BAND_PROPOSAL.md, else 1 / MARGIN to MARGIN), and the effects the
    model does not represent, named by the caller: a storage or in-place
    plan change, symbolic shapes, a candidate kind with no history. [] when
    the ratio is outside the band and nothing else is flagged, or when a
    hard guard declines on its own (an amplified stream or a spilling tile
    is not a close call). A decision only the measured guards refuse
    (`measurement_required`) names them and nothing else: it is never sure.
    The per-term breakdown is `unsure_terms`, for the feedback record only."""
    d = fusion_decision(base, cand, dev)
    if need := measurement_required(d):
        return [f"{g} guard" for g in need]
    if any(f.startswith(("amplification", "state")) for f in d.failed):
        return []
    out = []
    ratio = predicted_ratio(base, cand, dev)
    band = calibrated_band(family, dev.k)
    if band is not None:
        # the ledger's band (calibration.py): the model's own error quantile
        # over measured decisions, per family where the ledger has enough
        if abs(math.log(max(ratio, 1e-9))) < band:
            out.append(f"ratio {ratio:.2f} (band x{math.exp(band):.2f})")
    elif 1 / MARGIN <= ratio <= MARGIN:
        out.append(f"ratio {ratio:.2f}")
    # the absolute band: a gain or loss within a kernel's floor is inside
    # the measurement's own noise on a launch-bound pair (Fable, Dec 3)
    launches = len(base) - 1 - sum(k.epilogue for k in base)
    sides = sum(time_bytes(k, dev) for k in base) + launches * launch_bytes(dev)
    if abs(sides - ratio * sides) < floor_bytes(dev):
        out.append(
            f"gain {abs(sides - ratio * sides) / dev.k.bandwidth * 1e6:.1f} us under a kernel's floor"
        )
    if plan_change:
        out.append("plan change")
    if symbolic:
        out.append("symbolic shapes")
    if novel:
        out.append("no history")
    return out


def unsure_terms(base: list[KernelCost], cand: KernelCost, dev: Device) -> list[str]:
    """The terms the decision is not sure of, for the feedback record: a
    decision that flips when one term moves by its declared error is
    confounded, the terms disagreeing inside their errors; the names of the
    terms that flip it, [] when none does (or the guards decline it on
    their own). Each term is moved on the candidate against the sides as
    priced: the bytes and the wave factor by MARGIN (the sides' way and the
    candidate's), the stream round trip by its measured spread, the re-read
    charge from the L2 rate to DRAM, the issue price by MARGIN."""
    d0 = fusion_decision(base, cand, dev)
    hard = ("amplification", "state")
    if any(f.startswith(hard) for f in d0.failed):
        return []
    sure = d0.profitable
    out = []

    def flips(k: DeviceConstants, **attrs: Any) -> bool:
        with _patched(**attrs):
            moved = dataclasses.replace(dev, k=k)
            return fusion_decision(base, cand, moved).profitable != sure

    slow = dev.k.stream_round_slow_seconds
    for name, k, attrs in (
        ("bytes", dev.k, {"MARGIN": 1.0}),
        ("bytes", dev.k, {"MARGIN": MARGIN * MARGIN}),
        ("waves", dev.k, {"GUARDS": tuple(g for g in GUARDS if g != "occupancy")}),
        ("latency", dataclasses.replace(dev.k, stream_round_seconds=slow), {}),
        ("latency", dev.k, {"GUARDS": tuple(g for g in GUARDS if g != "latency")}),
        ("reread", dev.k, {"REREAD_CHARGE": False}),
        ("reread", dataclasses.replace(dev.k, l2_reread=1.0), {}),
    ):
        if name not in out and flips(k, **attrs):
            out.append(name)
    if cand.issue and "issue" not in out:
        scaled = dataclasses.replace(cand, issue=cand.issue * MARGIN)
        if fusion_decision(base, scaled, dev).profitable != sure:
            out.append("issue")
        scaled = dataclasses.replace(cand, issue=cand.issue / MARGIN)
        if fusion_decision(base, scaled, dev).profitable != sure:
            out.append("issue")
    return out


class _patched:
    """Module constants set for a block (the unsure band's perturbations; a
    device's measured constant is moved on its table instead)."""

    def __init__(self, **attrs: Any) -> None:
        self.attrs = attrs
        self.saved: dict[str, Any] = {}

    def __enter__(self) -> None:
        g = globals()
        for k, v in self.attrs.items():
            self.saved[k] = g[k]
            g[k] = v

    def __exit__(self, *exc: Any) -> None:
        globals().update(self.saved)


def decision_family(rtypes: Any) -> str:
    """The family a decision is calibrated under, from its members' reduction
    types (the ledger's families, ledger_table.family: pointwise, var_mean,
    amax, sum_one, sum_chain)."""
    ops = [r for r in rtypes if r]
    if not ops:
        return "pointwise"
    if any(r.startswith("welford") or r == "var_mean" for r in ops):
        return "var_mean"
    if any(r in ("amax", "argmax", "max", "any", "min", "argmin") for r in ops):
        return "amax"
    if all(r in ("sum", "mean") for r in ops):
        return "sum_one" if len(ops) == 1 else "sum_chain"
    return "_".join(sorted(OrderedSet(ops)))


# the modules whose code prices a decision: a change to any of them, constants
# or code, is a model change the calibration must be re-fitted for
FINGERPRINT_SOURCES = ("cost.py", "configs.py", "realization.py", "structure.py")


def model_fingerprint(k: DeviceConstants = H100) -> str:
    """A hash of the priced constants and the guard set (the upper-case module
    constants, as patched), of the device's table `k` (its name with its
    values: a band fitted on one device's ledger is not another's, whatever
    their tables hold) and of the pricing modules' source
    (FINGERPRINT_SOURCES): a calibration is valid for the model it was fitted
    under, and a code change without a constant change still moves it."""
    g = globals()
    items = sorted(
        (name, repr(g[name]))
        for name in g
        if re.fullmatch(r"[A-Z][A-Z0-9_]+", name)
        and name not in ("MODEL_FINGERPRINT", "AUDIT_FRACTION")  # not priced
        and isinstance(g[name], (int, float, bool, str, tuple))
    )
    items += [(f"k.{name}", repr(v)) for name, v in dataclasses.asdict(k).items()]
    h = hashlib.sha1("\n".join(f"{k}={v}" for k, v in items).encode())
    here = os.path.dirname(os.path.abspath(__file__))
    for name in FINGERPRINT_SOURCES:
        try:
            with open(os.path.join(here, name), "rb") as f:
                h.update(f.read())
        except OSError:
            h.update(name.encode())
    return h.hexdigest()[:12]


@functools.lru_cache(None)
def _calibration(k: DeviceConstants = H100) -> dict[str, Any] | None:
    """calibration.py's table when it was fitted under this model's
    fingerprint on the device of table `k`; None (the MARGIN rule stands) when
    absent or stale, said once."""
    try:
        from .calibration import CALIBRATION
    except ImportError:
        return None
    fingerprint = model_fingerprint(k)
    if CALIBRATION.get("fingerprint") != fingerprint:
        log.warning(
            "schedule_tree: calibration.py was fitted under model %s, this is %s (%s):"
            " the MARGIN band stands until the ledger is re-fitted",
            CALIBRATION.get("fingerprint"),
            fingerprint,
            k.name,
        )
        return None
    return CALIBRATION


def calibrated_band(family: str | None, k: DeviceConstants = H100) -> float | None:
    """The unsure band for `family`: the quantile of |log(pred / truth)| over
    the ledger's measured decisions, the family's own when it had
    `min_family_n` rows, else the global one; None without a valid calibration."""
    cal = _calibration(k)
    if cal is None:
        return None
    fam = cal.get("families", {}).get(family or "")
    if fam and fam.get("n", 0) >= cal.get("min_family_n", 20):
        return float(fam["band"])
    return float(cal["global"])


def audit_sample(key: Any) -> bool:
    """Whether a decision the model is sure of is still measured: a
    deterministic AUDIT_FRACTION of the sequence keys (the same key gives the
    same answer in every compile), so the ledger holds labels where the model
    is confident and the band can shrink on evidence."""
    if AUDIT_FRACTION <= 0:
        return False
    h = int(hashlib.sha1(str(key).encode()).hexdigest()[:8], 16)
    return h % 10000 < int(AUDIT_FRACTION * 10000)


def _nests(kernel: Kernel, keep: Callable[[Any], bool] | None = None) -> dict[str, Any]:
    """member name -> the chain of Loop objects it sits under (sibling nests
    over one atom are distinct nests: each loads its operands again); with
    `keep`, the chain of (loop id, atom) of the Loops it admits."""
    out: dict[str, Any] = {}

    def walk(t: Any, chain: tuple[Any, ...]) -> None:
        if isinstance(t, Leaf):
            if t.piece is None:
                out[t.member.name] = chain
            return
        if keep is None:
            link: tuple[Any, ...] = (*chain, id(t))
        else:
            link = (*chain, (id(t), t.atom)) if keep(t) else chain
        for ch in t.children:
            walk(ch, link)

    for t in kernel.root:
        walk(t, ())
    return out


def _components(rtype: str | None) -> int:
    """fp32 accumulator values per element of a reduction: welford's
    (mean, m2, weight), an argreduce's (value, index), else one."""
    if rtype is None:
        return 0
    if rtype.startswith("welford"):
        return 3
    # an argreduce carries (value, index) in every spelling (argmax,
    # argmax_value, argmax_with_value); an online softmax (max, sum)
    if rtype.startswith(("argmax", "argmin", "online_softmax")):
        return 2
    return 1


def step_sectors(
    terms: list[tuple[int, int, int | None, list[tuple[int, str, int, int]]]],
    spans: dict[str, int],
    const: int,
    elem: int,
) -> tuple[OrderedSet[int], int]:
    """The distinct 32-byte sectors the addresses of one tile step touch and
    the elements it covers. `terms`: (stride, lo, n, weights) per var term,
    each var's value the sum of its atoms' slots (dim // divisor) % length at
    their digit weights (address_terms); `spans`: the coordinates a step
    walks per dim; `const`: the access's constant offset (A[16 i] and
    A[16 i + 8] touch distinct sectors: Astra #3). Digit-aware: sum_30fd's
    channel on x's slowest digit (x // 1024 at stride 1 beside x % 128 at
    stride 589824) is a sector per lane under any XBLOCK, x16; a stride-1
    fast digit coalesces."""
    names = list(spans)
    sectors: OrderedSet[int] = OrderedSet()
    points = 0
    for coords in itertools.product(*(range(spans[d]) for d in names)):
        at = dict(zip(names, coords))
        addr = const
        for stride, lo, n, weights in terms:
            v = sum(
                w * ((at.get(d, 0) // divisor) % length)
                for w, d, divisor, length in weights
            )
            digit = v // lo
            addr += stride * (digit % n if n else digit)
        sectors.add(addr * elem // SECTOR)
        points += 1
    return sectors, points


def cap_tile(spans: dict[str, int], elem: int) -> dict[str, int]:
    """A step's tile cut to 4096 coordinates for the sector count, the widest
    span halved first. A span above a sector's elements is cut to whole
    sectors' worth of them: a run cut inside a sector rounds up to a sector
    on every row of the tile while the elements needed round up once over the
    tile (a 144-element bf16 run halved to 9 beside 16 x 16 rows read 256
    sectors for 144 needed, x1.778 for a run that is x1.000 whole)."""
    spans = dict(spans)
    per_sector = max(1, SECTOR // elem)
    while math.prod(spans.values()) > 4096:
        widest = max(spans, key=lambda d: spans[d])
        half = spans[widest] // 2
        if half < 1:
            break
        whole = max(per_sector, half - half % per_sector)
        spans[widest] = whole if spans[widest] > per_sector else half
    return spans


@dataclasses.dataclass(frozen=True)
class KernelFacts:
    """What a realized kernel's cost reads whatever the config: `kernel_facts`
    builds it once per kernel, `cost_at` prices one config from it. No field
    holds a device constant or a hardware number: `dev` is the kernel's own
    device, the one `cost_at` and `price_cell` price on unless given another.
    The planner's objects are held, not copied: the facts stand while the
    kernel and its realization are not changed."""

    # the kernel as realized, the graph its buffers are in and its size hints
    name: str
    kernel: Kernel
    real: Realization
    plan: Any  # real.inductor
    members: list[Member]
    graph: Any
    hint: Callable[[Any], int]
    # the dims: their hinted extents, the looped ones, the chunked grid dim
    # and its chunk, the finalize's node form; `lane` is the debug print's
    extents: dict[str, int]
    looped: OrderedSet[str]
    looped_general: bool
    lane: str | None
    chunked: Any
    chunk: int
    node: bool
    # the partials of the grid-reduced members, as KernelCost names them
    cols: int
    rows: int
    out_bytes: int
    partial_bufs: OrderedSet[str]
    partial_elems: int
    partial_width: float
    member_width: float
    member_sizes: list[int]
    member_nbytes: int
    # the buffers the members write: the dead ones (no reader outside the
    # kernel), the (member, buffer) reads the lowering reads back and the
    # buffers it keeps for them; each member's chain of loop nests
    written: OrderedSet[str]
    dead: OrderedSet[str]
    read_back: OrderedSet[tuple[str, str]]
    materialized: dict[str, bool]
    nest_of: dict[str, Any]
    # the autotune list the kernel is emitted with (`_emitted_configs`) and
    # why it is not the emitter's ("" when it is)
    configs: list[dict[str, int]]
    unlisted: str
    dev: Device
    # id(access) -> its spelling (index text, the order it walks its
    # buffer in), read once for every config
    spellings: dict[int, tuple[str, Any]] = dataclasses.field(default_factory=dict)

    def known_block(self, prefix: str) -> int | None:
        """The block the realization owns along a dim: a persistent tile's
        extent, a pinned block, the chunked spelling's XBLOCK from its chunk."""
        if prefix.startswith("r") and prefix not in self.looped:
            return self.extents[prefix]
        if (b := self.plan.atom_steps.get(prefix)) is not None:
            return b
        if (b := self.plan.min_blocks.get(f"{prefix.upper()}BLOCK")) is not None:
            return int(b)
        if self.chunked is not None and self.chunked.dim.name == prefix:
            return rsplit_xblock(self.chunk, self.cols)
        return None

    def prefix_of(self, m: Member, atom: str) -> str | None:
        real = self.real
        ix = real.member_indices.get((m.name, atom)) or real.indices.get(atom)
        return ix.dim.name if ix is not None else None

    def divisor_of(self, m: Member, atom: str) -> int:
        """The atom's slot within its dim: (dim // divisor) % length. The
        divisor-1 slot is the dim's fastest digit, the one consecutive lanes
        of a block walk."""
        real = self.real
        ix = real.member_indices.get((m.name, atom)) or real.indices.get(atom)
        return self.hint(ix.divisor) if ix is not None else 1

    def domain(self, m: Member, acc: Any) -> int:
        """The elements an access spans: the ranges of the member vars in its
        index (a broadcast's missing var spans none); for an opaque or
        gathered index, no more than the member's iteration space (a body
        loads once per iteration) and the buffer."""
        numel = self.hint(self.graph.get_numel(acc.buf))
        # a gather executes once per lane of its member (a cross entropy's
        # 8192 picks of a 4 GB logits buffer are 8192 elements, not 4 GB:
        # the side kernel at x132 waves priced 540 GB); the vars its
        # indirect value depends on are not in the address, so every var
        # counts (Astra #2: A[index[i]] is not one element). An opaque
        # index (a view the structure cannot read) is the same bound: the
        # gate's small side members (pointwise_3508's op4: 12288 elements)
        # loaded 1.5 M-element producers priced whole, a saving the fusion
        # never had
        vs = (
            list(m.vars)
            if acc.indirect or acc.opaque
            else [v for v in m.vars if v in acc.index.free_symbols]
        )
        return min(numel, math.prod(self.hint(m.ranges[v]) for v in vs) if vs else 1)


def kernel_facts(
    name: str, kernel: Kernel, real: Realization, scheduler: Any
) -> KernelFacts:
    """The config-free half of a realized kernel's cost: the partials of
    grid-reduced members, the buffers the lowering never stores or reads
    back (a buffer written and read only inside the kernel, not a graph
    output, is never moved unless a sibling nest reads it back) and the
    autotune list the kernel is emitted with. Reads the scheduler and
    V.graph, so it runs while the kernel's graph is compiled; a kernel
    priced without its list is counted and warned of here."""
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
    members = kernel.members
    node = kernel.finalize.get("chunk") == "node"

    def _dim_of(atom: str) -> str | None:
        ix = real.indices.get(atom)
        return ix.dim.name if ix is not None else None

    # the partials as the lowering emits them (partial_target): per buffer
    # of a grid-reduced member a row of the member's parallel atoms (a kept
    # grid atom is one), less the ones in the chunked dim, which index the
    # slot (the node form's chunk index, the wrapper form's batch: `rows`
    # counts its elements); the lane spelling has a row per lane along the
    # grid-reduced atoms, fixed by the structure and not by a config's blocks
    cols = partial_elems = partial_nbytes = member_nbytes = out_bytes = 0
    member_sizes = []
    for m in members:
        if not m.grid_reduced:
            continue
        own = [
            a
            for a in m.parallel
            if not (chunked is not None and _dim_of(a) == chunked.dim.name)
        ]
        row = math.prod(hint(kernel.sizes[a]) for a in own)
        out_row = math.prod(hint(kernel.sizes[a]) for a in m.parallel)
        slots = (
            math.prod(hint(kernel.sizes[a]) for a in m.grid_reduced)
            if kernel.lane_reduced
            else 0
        )
        for b in m.write_bufs:
            dtype = V.graph.get_dtype(b)
            cols += row
            partial_elems += slots * row
            itemsize = (dtype if node else partial_dtype(dtype)).itemsize
            partial_nbytes += max(slots, 1) * row * itemsize
            member_sizes.append(max(slots, 1) * row * dtype.itemsize)
            member_nbytes += member_sizes[-1]
            # an eager finalize writes its reduce's output, the member's
            # whole row in the workspace's element (the member's buffer keeps
            # the layout of the split the plan absorbed, [its parts, row]);
            # the node form's second stages are priced as kernels
            out_bytes += 0 if node else out_row * itemsize
    partial_width = partial_nbytes / (partial_elems or cols) if cols else 4.0
    member_width = member_nbytes / (partial_elems or cols) if cols else 4.0

    # the primary the terms read: the generator's first candidate, the head
    # of the autotune list the kernel is emitted with (_emitted_configs). The
    # autotuner may pick any entry: a term that depends on the block prices
    # the primary, the one the generator sized by the nests' budgets
    pickable = candidates(plan.configs) if plan.configs is not None else []
    primary = pickable[0] if pickable else {}

    names = OrderedSet([m.name for m in members])
    written = OrderedSet([b for m in members for b in m.write_bufs])
    writer_of = {b: m for m in members for b in m.write_bufs}
    partial_bufs = OrderedSet(
        [b for m in members if m.grid_reduced for b in m.write_bufs]
    )
    outputs = OrderedSet(V.graph.get_output_names())
    nest_of = _nests(kernel)
    looped_general = plan.generalized and not plan.persistent

    def dead(buf: str) -> bool:
        if buf not in written or buf in outputs:
            return False
        sb = scheduler.name_to_buf.get(buf)
        return sb is not None and all(
            u.is_weak or u.node.get_name() in names for u in sb.users
        )

    # the region chains the lowering opens: the Loops over dims it loops (a
    # Loop over a persistent tile atom is no region); a writer's value is
    # defined where it is stored, inside its parallel loops and after its
    # own reduction loops
    region_of = _nests(kernel, lambda lp: _dim_of(lp.atom) in looped)

    def defined_in(m: Member) -> tuple[int, ...]:
        chain = region_of.get(m.name, ())
        own = OrderedSet(m.reduced)
        return tuple(lp for lp, atom in chain if atom not in own)

    def read_back(m: Member, buf: str) -> bool:
        """The lowering keeps a member-written buffer and reads it back when
        the reader sits outside the region the value is defined in (lower.py
        `load`: a value defined in a sibling nest is complete by then and
        reloaded behind a barrier; the Emitter keeps it: materialized(p)),
        unless the reader recomputes the producer at its own coordinates."""
        w = writer_of.get(buf)
        if w is None or f"recompute:{m.name}.{buf}" in kernel.moves:
            return False
        wc = defined_in(w)
        rc = tuple(lp for lp, _ in region_of.get(m.name, ()))
        if rc[: len(wc)] != wc:
            return True
        # the reader also consumes the result of a reduction of the writer's
        # nest and runs where that result is defined: the buffer is read back
        # when the writer's region is not a prefix of that place (Q_ln_fp8:
        # the normalized row, held per element inside the loop its row amax
        # closes, is stored and reloaded to quantize). A reduction over a
        # persistent tile closes no loop (a persistent kernel, or a chunked
        # one that holds its rows whole) and a writer reduced over the same
        # loop is defined beside it: the store is forwarded
        wn = region_of.get(w.name, ())
        return any(
            (r := writer_of.get(a.buf)) is not None
            and r is not w
            and r.is_reduction
            and region_of.get(r.name, ()) == wn
            and defined_in(r)[: len(wc)] != wc
            for a in m.accesses
            if not a.is_write
        )

    dev = device_constants(_device_of(kernel))
    # the buffers the lowering keeps because a sibling nest reads them back
    materialized: dict[str, bool] = {}
    read_backs: OrderedSet[tuple[str, str]] = OrderedSet()
    for m in members:
        for acc in m.accesses:
            if not acc.is_write and acc.buf in written and read_back(m, acc.buf):
                materialized[acc.buf] = True
                read_backs.add((m.name, acc.buf))
    dead_bufs = OrderedSet([b for b in written if dead(b)])
    kept = [b for b in written if b not in dead_bufs or materialized.get(b)]
    pointers = len(_load_buffers(kernel)) + len(kept)
    configs, unlisted = _emitted_configs(real, plan, extents, kernel, pointers)
    if unlisted:
        unlisted_kernels[unlisted] += 1
        log.warning(
            "schedule_tree: %s is priced without its config list: %s", name, unlisted
        )

    # the blocked rows: the chunked dim's extent, or the lane spelling's
    # grid-reduced lanes (one partial slot per program along them)
    lane_dims = OrderedSet(
        [d for a in kernel.lane_reduced if (d := _dim_of(a)) is not None]
    )
    if chunked is not None:
        rows = extents[chunked.dim.name]
    else:
        rows = math.prod(extents[d] for d in lane_dims) if lane_dims else 0

    return KernelFacts(
        name=name,
        kernel=kernel,
        real=real,
        plan=plan,
        members=members,
        graph=V.graph,
        hint=hint,
        extents=extents,
        looped=looped,
        looped_general=looped_general,
        lane=lane,
        chunked=chunked,
        chunk=chunk,
        node=node,
        cols=cols,
        rows=rows,
        out_bytes=out_bytes,
        partial_bufs=partial_bufs,
        partial_elems=partial_elems,
        partial_width=partial_width,
        member_width=member_width,
        member_sizes=member_sizes,
        member_nbytes=member_nbytes,
        written=written,
        dead=dead_bufs,
        read_back=read_backs,
        materialized=materialized,
        nest_of=nest_of,
        configs=configs,
        unlisted=unlisted,
        dev=dev,
    )


def cost_at(
    facts: KernelFacts, cfg: dict[str, int], dev: Device | None = None
) -> KernelCost:
    """The kernel's cost under one config (block kwargs with num_warps, in
    `facts.configs` or not): each access's bytes and amplification from the
    realization's layout at the config's blocks, with its launch, tile, step
    and trips. Facts in, config in, cost out: nothing else is read. `dev`
    (default: the kernel's own) prices the held move's re-reads and the
    completed-store discount into the loads and stores, so a cost is priced
    with the device it was built for."""
    f = facts
    if dev is None:
        dev = f.dev

    def block(prefix: str) -> int:
        """The realized block along a dim: the candidate's when it names
        the dim (a min_blocks entry is a floor the generator respects,
        not the block it picks: T1 nestedoff's R1 floor of 2 under a
        primary of 128), else the owned block, else an estimate of the
        autotuner's: a looped reduction tree up to 128 lanes (Inductor's
        reduction configs take a short loop whole), a grid dim what
        Inductor's tile budget leaves over the reduction blocks."""
        b = cfg.get(f"{prefix.upper()}BLOCK")
        if b is not None:
            return int(b)
        b = f.known_block(prefix)
        if b is not None:
            return b
        if prefix.startswith("r"):
            return min(f.extents[prefix], 128)
        r_elems = 1
        for d in f.real.dims:
            if d.name.startswith("r"):
                r_elems *= f.known_block(d.name) or min(f.extents[d.name], 128)
        return max(1, min(128, TILE_ELEMS // r_elems))

    def step_block(prefix: str) -> int:
        """The realized block as a program's step holds it: the generator
        blocks a nest's innermost seq tree only, so an outer seq tree it
        does not name steps one lane at a time (var_mean_d1c3f1a57d33's
        9 x 9 outer loops over a 128-wide tile: 81 serial steps, not an
        81 x 128 step)."""
        if (
            f.plan.configs is not None
            and prefix in f.looped
            and cfg.get(f"{prefix.upper()}BLOCK") is None
            and f.known_block(prefix) is None
        ):
            return 1
        return block(prefix)

    def programs_along(prefix: str) -> int:
        """Programs the launch puts along a grid dim: its extent over the
        candidate's block (a chunked dim over its chunk); a dim no
        candidate names launches a program per lane."""
        n = f.extents[prefix]
        if f.chunked is not None and f.chunked.dim.name == prefix:
            return -(-n // max(1, f.chunk))
        b = cfg.get(f"{prefix.upper()}BLOCK")
        return -(-n // max(1, min(n, int(b)))) if b is not None else n

    def index_of(m: Member, atom: str) -> Any:
        return f.real.member_indices.get((m.name, atom)) or f.real.indices.get(atom)

    def address_terms(m: Member, acc: Any) -> tuple[list[Any], OrderedSet[str]]:
        """The address function of an access: each term is stride x
        ((v // lo) % n) of its var's value, and a var's value is its
        atoms' slots (dim // divisor) % length at their digit weights (a
        32-group split 16 x 2 over two dims is one var: Q1 reads it
        whole); with the dims the terms span."""
        terms = []
        dims_used: OrderedSet[str] = OrderedSet()
        for t in acc.terms or acc.priced:
            if t.var not in m.var_splits:
                continue
            atoms = m.atoms_of(t.var)  # outer to inner
            weights = []
            w = 1
            for atom in reversed(atoms):
                ix = index_of(m, atom)
                if ix is None:
                    weights = []
                    break
                weights.append((w, ix.dim.name, f.hint(ix.divisor), f.hint(ix.length)))
                dims_used.add(ix.dim.name)
                w *= f.hint(f.kernel.sizes[atom])
            if not weights:
                continue
            lo = f.hint(t.lo)
            n = (f.hint(t.hi) // lo) if t.hi is not None else None
            terms.append((f.hint(t.stride), lo, n, weights))
        return terms, dims_used

    def walk_order(terms: list[Any]) -> tuple[Any, ...]:
        """The order an access walks its buffer in: how far the address
        moves on the first step of every digit (dim, divisor) of its vars,
        over the terms that read the digit's var (a view of a permute
        reads one var through several terms, each (v // lo) % n of it).
        Two loads of one buffer walk it in two orders when a digit they
        share has two strides (x and x.T); an offset or a slice of a walk
        shares its strides."""
        steps: dict[Any, int] = {}
        for stride, lo, n, weights in terms:
            for w, d, q, ln in weights:
                if ln > 1:
                    step = stride * ((w // lo) % n if n is not None else w // lo)
                    steps[d, q] = steps.get((d, q), 0) + step
        return tuple(sorted((digit, step) for digit, step in steps.items() if step))

    def step_lanes(m: Member, acc: Any) -> int | None:
        """The lanes one step of the program gives an access: a grid
        dim's step block, a looped reduce dim's block, a persistent
        reduce dim's extent, over the dims its address spans; None
        when the address is not read (a gather, an opaque read). A
        per-row scalar beside a 128-lane load is one lane, not 128
        (Astra #5: nine scalars priced at the widest member's tile put
        7.5x the bytes in flight and hid the latency veto)."""
        if acc.indirect or not (acc.terms or acc.priced):
            return None
        terms, dims = address_terms(m, acc)
        # the finest digit the address reads on a dim is its address
        # granularity there: a per-row scalar spelled x // 128 inside a
        # 1024-lane x block changes every 128 lanes, 8 lanes a step
        grain: dict[str, int] = {}
        for _, _, _, weights in terms:
            for _, d, divisor, _ in weights:
                grain[d] = min(grain.get(d, divisor), max(1, divisor))
        lanes = 1
        for d in dims:
            if prefix_is_reduction(d) and d not in f.looped:
                span = f.extents[d]
            elif prefix_is_reduction(d):
                span = min(f.extents[d], block(d))
            else:
                span = min(f.extents[d], step_block(d))
            lanes *= -(-span // grain.get(d, 1))
        return lanes

    def sectors_of(m: Member, acc: Any) -> tuple[OrderedSet[int], int] | None:
        """The distinct 32-byte sectors the addresses of one tile step
        touch and the elements it loads (the access's address function,
        a stride per digit of each var and the digit's slot (dim //
        divisor) % length, over every blocked dim's coordinates); None
        for an access priced at one sector per element's worth (opaque,
        gathered, a broadcast along every blocked dim: a per-row scalar
        is resident). Order-free (a 32-lane group split 16 x 2 across
        two dims is covered whole, Q1), digit-aware (sum_30fd's channel
        on x's slowest digit is a sector per element under any XBLOCK,
        x16; Q2b's rows along x coalesce); modulo and floor digits count
        as the addresses they make. The tile is capped at 4096
        coordinates (cap_tile)."""
        # a read that links no members is opaque to structure and still
        # priced by its own terms (Q1's input, read by one member of
        # each side kernel: a stride-2 pair of loads)
        if acc.indirect or not (acc.terms or acc.priced):
            return None
        elem = f.graph.get_dtype(acc.buf).itemsize
        terms, dims_used = address_terms(m, acc)
        digits = terms
        # the coordinates one program touches around a step: a grid
        # dim's block; a reduce dim's whole extent, its tile at once and
        # its loop over consecutive steps (the sector a step half-uses
        # the next step completes, in L1 or L2: Q1's 32-lane group split
        # with the 2 in a looped tree of block 1 is still one run)
        spans = {}
        for d in dims_used:
            if d.startswith("r"):
                spans[d] = f.extents[d]
            elif step_block(d) > 1:
                spans[d] = min(f.extents[d], step_block(d))
        if not spans:
            return None
        spans = cap_tile(spans, elem)
        key = (
            tuple((st, lo, n, tuple(ws)) for st, lo, n, ws in terms),
            tuple(sorted(spans.items())),
            f.hint(acc.const) if acc.const is not None else 0,
            elem,
        )
        sectors, points = _sectors(key)
        needed = max(1, -(-(points * elem) // SECTOR))
        if os.environ.get("ST_COST_DEBUG") and len(sectors) > needed:
            print(
                f"cost {f.name}: amp {m.name} {acc.buf} digits={digits} spans={spans}"
                f" sectors={len(sectors)} needed={needed}"
            )
        return sectors, points

    def amp_of(touches: list[tuple[OrderedSet[int], int]], elem: int) -> float:
        """Sectors per sector's worth of elements over a buffer's
        accesses in one step together: the sectors any of them touch
        against the sectors all their elements need. Two loads at 2i
        and 2i + 1 (Q1's pack) each half-use every sector and together
        fill it: one stream, not two at x2 (the second is an L1 hit)."""
        if not touches:
            return 1.0
        union: OrderedSet[int] = OrderedSet()
        points = 0
        for sectors, n in touches:
            union |= sectors
            points += n
        return max(1.0, len(union) / max(1, -(-(points * elem) // SECTOR)))

    # buf -> (index spelling -> elements): distinct spellings of one
    # buffer in one kernel are distinct loads (the lowering does not CSE
    # them), one spelling shared by members is one. A spelling is the
    # index text with the order its access walks the buffer in
    # (`walk_order`): members that hold the rows in two orders spell one
    # index and load twice. The bytes of one order are its index texts'
    # elements together, no more than the buffer (pigeonhole: offsets and
    # slices of one walk); every further order walks the buffer again
    domains: dict[tuple[str, bool], dict[tuple[str, Any], int]] = {}
    load_lanes: dict[str, int] = {}  # buf -> the lanes a step gives its loads
    # buf -> (index spelling -> its step's sectors and elements)
    touches: dict[tuple[str, bool], dict[str, tuple[OrderedSet[int], int]]] = {}
    copies: dict[str, int] = {}
    # the generalized looped lowering opens one nest per reduction level
    # and loads its operands in each: what a buffer's nests read beyond
    # its size is read again (pigeonhole: two nests over disjoint halves
    # re-read nothing, two over the whole buffer re-read it once)
    touched: dict[str, dict[tuple[int, ...], int]] = {}
    # a buffer the kernel stores and reads back behind a barrier: the
    # read-back's volume and the buffer's bytes (its footprint between
    # the passes), priced by `reread_cost` where the program's slab
    # times the programs resident decides on chip or DRAM (Q_ln_fp8:
    # 256 KB x 256 programs at once is DRAM; Inductor's one-row
    # programs keep 16 KB each in L2)
    read_back_bytes = 0.0
    read_back_footprint: dict[str, int] = {}
    for m in f.members:
        for acc in m.accesses:
            buf = acc.buf
            # a partial is the workspace's; a read of a buffer the kernel
            # writes is the producer's value (legality: same index), not
            # a load, unless the lowering reads it back; a dead
            # intermediate is never stored unless it is read back
            kept = not acc.is_write and (m.name, buf) in f.read_back
            if buf in f.partial_bufs:
                continue
            if buf in f.written and not acc.is_write and not kept:
                continue
            if acc.is_write and buf in f.dead and not f.materialized.get(buf):
                continue
            elems = f.domain(m, acc)
            touch = sectors_of(m, acc)
            a = amp_of([touch] if touch else [], f.graph.get_dtype(buf).itemsize)
            if not acc.is_write:
                sl = step_lanes(m, acc)
                if sl is not None:
                    load_lanes[buf] = max(load_lanes.get(buf, 0), sl)
            if kept:
                itemsize = f.graph.get_dtype(buf).itemsize
                read_back_bytes += elems * itemsize * a
                read_back_footprint[buf] = f.hint(f.graph.get_numel(buf)) * itemsize
                continue
            if m.replicated and not acc.is_write:
                # the held move: a member replicated along the grid reads
                # its inputs once per program along its replicated atoms,
                # every read after the first an L2 re-read of the buffer
                dims = OrderedSet(
                    [p for a_ in m.replicated if (p := f.prefix_of(m, a_))]
                )
                copies[buf] = max(
                    copies.get(buf, 1),
                    math.prod(programs_along(p) for p in dims) if dims else 1,
                )
            if os.environ.get("ST_COST_DEBUG"):
                atom = contiguous_atom(m, acc)
                pfx = f.prefix_of(m, atom) if atom else None
                digits = [
                    (
                        t.var,
                        [
                            (
                                at,
                                f.prefix_of(m, at),
                                f.hint(f.kernel.sizes[at]),
                                f.divisor_of(m, at),
                            )
                            for at in reversed(m.atoms_of(t.var))
                        ],
                    )
                    for t in sorted(
                        (t for t in acc.terms if t.var in m.var_splits),
                        key=lambda t: f.hint(t.stride),
                    )
                ]
                print(
                    f"cost {f.name}: {m.name} {'store' if acc.is_write else 'load'} {buf}"
                    f" atom={atom} prefix={pfx} block={block(pfx) if pfx else None} amp={a:g} digits={digits}"
                    f" elems={elems} kept={kept} lane={f.lane} dims={[d.name for d in f.real.dims]}"
                    f" looped={sorted(f.looped)}"
                )
            key = (buf, acc.is_write)
            spelled = domains.setdefault(key, {})
            if (spelling := f.spellings.get(id(acc))) is None:
                order: tuple[Any, ...] = ()
                if not (acc.is_write or acc.indirect) and (acc.terms or acc.priced):
                    order = walk_order(address_terms(m, acc)[0])
                spelling = f.spellings[id(acc)] = (str(acc.index), order)
            spelled[spelling] = max(spelled.get(spelling, 0), elems)
            if touch is not None:
                touches.setdefault(key, {})[spelling[0]] = touch
            if not acc.is_write and f.looped_general and m.name in f.nest_of:
                per_nest = touched.setdefault(buf, {})
                nest = f.nest_of[m.name]
                per_nest[nest] = max(per_nest.get(nest, 0), elems)
    loads: dict[str, tuple[int, float]] = {}
    stores: dict[str, tuple[int, float]] = {}
    raw_amps: dict[str, float] = {}
    for (buf, store), spellings in domains.items():
        numel = f.hint(f.graph.get_numel(buf))
        itemsize = f.graph.get_dtype(buf).itemsize
        nbytes = min(numel, sum(spellings.values())) * itemsize
        if not store:
            # per order: (stride by digit, elements by index text)
            walks: list[tuple[dict[Any, int], dict[str, int]]] = []
            for (text, order), n in spellings.items():
                fits = (w for w in walks if all(w[0].get(d, s) == s for d, s in order))
                if (walk := next(fits, None)) is None:
                    walks.append(walk := ({}, {}))
                walk[0].update(order)
                walk[1][text] = max(walk[1].get(text, 0), n)
            nbytes = sum(min(numel, sum(w[1].values())) for w in walks) * itemsize
            nbytes = int(nbytes * (1 + (copies.get(buf, 1) - 1) / dev.k.l2_reread))
        amp = amp_of(list(touches.get((buf, store), {}).values()), itemsize)
        raw_amps[buf] = amp
        covered = sum(spellings.values()) >= numel
        if store and covered and numel * itemsize <= dev.k.store_completed_bytes:
            amp = 1 + (amp - 1) * dev.k.store_sector_completed
        (stores if store else loads)[buf] = (int(nbytes), amp)
    n_red = sum(1 for m in f.members if m.is_reduction)
    # a persistent kernel loads its elements once; the looped generalized
    # one passes over them once per reduction level
    phases = n_red if f.looped_general else 1
    reread = read_back_bytes
    footprint = float(sum(read_back_footprint.values()))
    for buf, per_nest in touched.items():
        numel = f.hint(f.graph.get_numel(buf))
        extra = sum(per_nest.values()) - numel
        if extra > 0:
            itemsize = f.graph.get_dtype(buf).itemsize
            reread += extra * itemsize * loads[buf][1]
            footprint += numel * itemsize
    # the fp32 values a program holds per element: the largest nest's
    # loads and its reductions' accumulator components (a welford holds
    # three), sibling nests being sequential; members that reduce the
    # same operands the same way share one accumulator (var_mean's two
    # outputs are one welford fold)
    live = 1
    for chain in OrderedSet(f.nest_of.values()):
        in_nest = [m for m in f.members if f.nest_of.get(m.name) == chain]
        nest_loads = OrderedSet(
            [
                a.buf
                for m in in_nest
                for a in m.accesses
                if not a.is_write and a.buf in loads
            ]
        )
        folds = OrderedSet(
            [
                (
                    m.rtype,
                    tuple(sorted(a.buf for a in m.accesses if not a.is_write)),
                )
                for m in in_nest
                if m.is_reduction
            ]
        )
        live = max(live, len(nest_loads) + sum(_components(r) for r, _ in folds))
    # an ordered sum over the chunk's rows holds a carry a level of its pair
    # tree across the loop's steps (the count Emitter.chunk_loop writes)
    live += f.plan.ordered_carries
    # the iteration space and per-program tile of the widest member,
    # over its own atoms (op4's 192 columns beside op0's 256 are not a
    # 192 x 256 space); the tile is the blocks the realization owns
    # (persistent extents, pinned blocks), unowned dims count 1. A block
    # is a dim's: two atoms of one member merged into one dim (a digit
    # split's quotient and remainder) share it, so the tile along a dim
    # is the block against the member's span on that dim, once (the
    # mxfp4 pack's x of 4096 x 128 under XBLOCK 128 is a tile of 128,
    # not 128 x 128). The realized tile is the lanes the candidate
    # allocates (a persistent tree's next power of two, a blocked dim's
    # block): the state; the active lanes are the step's bytes
    numel = 1
    tile = 1
    allocated = 1
    active = 1
    in_bounds = 1
    busy = 1.0
    member_tiles = []
    for m in f.members:
        m_numel = 1
        spans: dict[str, int] = {}  # dim -> the member's elements along it
        for atom in m.loop_atoms:
            if atom not in f.kernel.sizes:
                continue
            n = f.hint(f.kernel.sizes[atom])
            m_numel *= n
            ix = f.real.member_indices.get((m.name, atom)) or f.real.indices.get(atom)
            if ix is not None:
                spans[ix.dim.name] = spans.get(ix.dim.name, 1) * n
        m_tile = 1
        m_alloc = 1
        m_active = 1
        m_busy = 1.0
        for dim, span in spans.items():
            b = f.known_block(dim)
            m_tile *= min(span, b) if b is not None else 1
            sb = step_block(dim)
            m_active *= min(span, sb)
            # the lanes in bounds averaged over the dim's steps: a span
            # of 1152 under a block of 512 is 3 steps, the last a quarter
            # full (sum_281f's rows: 0.75, not the first step's 1.0)
            m_busy *= span / max(1, -(-span // max(1, sb)))
            if dim.startswith("r") and dim not in f.looped:
                m_alloc *= next_power_of_2(f.extents[dim])
            else:
                m_alloc *= min(sb, next_power_of_2(max(span, 1)))
        numel = max(numel, m_numel)
        tile = max(tile, m_tile)
        member_tiles.append((m.name, m_alloc, m_active))
        if m_alloc > allocated:
            allocated, active, in_bounds, busy = m_alloc, m_active, m_active, m_busy
        elif m_alloc == allocated and m_active < in_bounds:
            # among the widest members the one with fewer lanes in bounds
            # sets fill, whichever comes first (the step's bytes below
            # still read the first one)
            in_bounds, busy = m_active, m_busy
    fill = in_bounds / max(allocated, 1)
    fill_steps = busy / max(allocated, 1)
    # a step's bytes: each load at the lanes its own address spans in a
    # step (a per-row scalar is one lane), the widest member's active
    # lanes for a load whose address is not read
    step_bytes = float(
        sum(
            min(active, load_lanes.get(b, active)) * f.graph.get_dtype(b).itemsize
            for b in [*loads, *read_back_footprint]
        )
    )
    programs = (
        math.prod(programs_along(g.dim.name) for g in f.real.grid) if f.real.grid else 1
    )
    # a program's steps: each looped dim's extent over its block; a
    # chunked grid dim's loop runs over the program's chunk of rows
    trips = math.prod(
        -(
            -(
                f.chunk
                if f.chunked is not None and f.chunked.dim.name == d
                else f.extents[d]
            )
            // max(1, block(d))
        )
        for d in f.looped
        if d in f.extents
    )
    kc = KernelCost(
        f.name,
        loads,
        stores,
        programs,
        f.cols,
        f.rows,
        f.chunk,
        f.out_bytes,
        0 if f.node else len(f.partial_bufs),
        numel,
        live,
        max(1, phases),
        tile,
        realized_tile=allocated,
        realized_warps=int(cfg.get("num_warps", 0)),
        trips=int(trips),
        raw_amps=raw_amps,
        step_bytes=step_bytes,
        fill=fill,
        member_tiles=tuple(member_tiles),
        fill_steps=fill_steps,
        reread_footprint=footprint,
        config=dict(cfg),
        alternatives=len(f.configs),
        reductions=n_red,
        persistent=bool(f.plan.persistent),
        finalize_launches=len(f.partial_bufs) if f.node else 0,
        reread_bytes=reread,
        partial_elems=f.partial_elems,
        partial_width=f.partial_width,
        member_width=f.member_width,
        member_shares=tuple(
            n / f.member_nbytes for n in f.member_sizes if f.member_nbytes
        ),
        unlisted=f.unlisted,
    )
    if os.environ.get("ST_COST_DEBUG"):
        print(
            f"cost {f.name}: cfg={cfg} numel={numel} extents={f.extents}"
            f" live={live} phases={phases} red={n_red} tile={tile}"
            f" persistent={f.plan.persistent} generalized={f.plan.generalized} chunk={f.chunk}"
            f" min_blocks={f.plan.min_blocks} looped={sorted(f.looped)} tile_blocks={f.plan.tile_blocks}"
            f" allocated={allocated} active={active} fill={fill:.2f}"
            f" step_bytes={step_bytes} programs={programs} (lanes {f.real.programs})"
            f" reread={reread / 2**20:.1f}MB footprint={footprint / 2**20:.1f}MB"
            f" state={kc.state_bytes // 1024}KB resident/sm={resident_per_sm(kc, dev)}"
            f" resident={resident_programs(kc, dev)} in_flight={in_flight_bytes(kc, dev) / 2**10:.0f}KB"
            f" starvation={starvation(kc, dev):.2f} wave={wave(kc, dev):.2f}"
            f" time={time_bytes(kc, dev) / 2**20:.1f}MB"
        )
    return kc


def kernel_costs(
    name: str, kernel: Kernel, real: Realization, scheduler: Any
) -> list[KernelCost]:
    """The terms' inputs for a realized kernel: each access's bytes and
    amplification from the realization's layout, the partials of
    grid-reduced members. A buffer written and read only inside the kernel
    (not a graph output) is never moved unless the lowering reads it back
    from a sibling nest. The kernel is priced under every candidate of its
    autotune list (`_emitted_configs`: blocks, warps, and with them its
    launch, tile, step and amplification), one cost per candidate in the
    list's order (`kernel_facts`, `cost_at`), then, when the latency term
    prices every listed cell as starved (`starvation`), the larger reduce
    blocks the take lists too (`larger_rblocks`; behind any other list
    they are listed and not priced: `listed_costs`); `kernel_cost` takes the
    fastest."""
    facts = kernel_facts(name, kernel, real, scheduler)
    dev = facts.dev
    # `select` prices one kernel under the live terms and under each shadow's,
    # and the sides again per candidate: the same costs, a function of the
    # kernel and the realization (which owns the memo), the device, the list,
    # the kernel's moves and which of its buffers have no reader outside it
    memo_key = (
        dev,
        tuple(kernel.moves),
        tuple(b in facts.dead for b in facts.written),
        tuple(tuple(c.items()) for c in facts.configs),
        facts.unlisted,
    )
    # a debug print or a trace function (a recorder reading `cost_at`'s
    # locals) watches the pricing itself: it gets the real run
    watched = os.environ.get("ST_COST_DEBUG") or sys.gettrace() is not None
    hit = real.priced.get(memo_key)
    if hit is not None and hit[0] is kernel and not watched:
        return [dataclasses.replace(k, name=name) for k in hit[1]]
    costs = [cost_at(facts, c) for c in facts.configs]
    if all(starvation(k, dev) > 1 for k in costs):
        costs += larger_rblocks(facts, costs)
    real.priced[memo_key] = (kernel, [dataclasses.replace(k) for k in costs])
    if os.environ.get("ST_COST_DEBUG") and len(costs) > 1:
        ranked = sorted(costs, key=lambda k: time_bytes(k, dev))
        print(
            f"cost {name}: candidates by time (MB): "
            f"{[(round(time_bytes(k, dev) / 2**20, 1), k.programs, k.config) for k in ranked]}"
        )
    return costs


def price(k: KernelCost, dev: Device) -> dict[str, Any]:
    """One (kernel, config) cell's price, for the offline tables: `time_us`
    is `time_bytes` in microseconds at the device's bandwidth; `terms` are
    what it is the largest of (`stream_us` = `bytes_us` x `wave`,
    `latency_us`, `floors_us`; `arm` names the one that is the price:
    "bytes", "latency" or "floors") beside the launch and state the guards
    read; `guards` are the failing guards' texts (none: the cell passes).
    `k` is one config's cost built for `dev` (`cost_at`)."""
    us = 1e6 / dev.k.bandwidth
    nbytes, waves = total_bytes(k, dev), wave(k, dev)
    lat, floors = latency_bytes(k, dev), floors_bytes(k, dev)
    arms = {"bytes": nbytes * waves, "latency": lat, "floors": floors}
    terms = {
        "bytes_us": nbytes * us,
        "wave": waves,
        "stream_us": nbytes * waves * us,
        "latency_us": lat * us,
        "floors_us": floors * us,
        "arm": max(arms, key=arms.__getitem__),
        "programs": k.programs,
        "state_bytes": k.state_bytes,
        "resident_programs": resident_programs(k, dev),
        "starvation": starvation(k, dev),
        "trips": k.trips,
    }
    time = time_bytes(k, dev) * us
    return {"time_us": time, "terms": terms, "guards": guards(k, dev)}


def price_cell(
    facts: KernelFacts, cfg: dict[str, int], dev: Device | None = None
) -> dict[str, Any]:
    """`price` of the kernel under `cfg` on `dev` (default: the kernel's own
    device): the cost is rebuilt for that device, so a constant set is
    swapped by this one argument (`dataclasses.replace(facts.dev,
    k=device.SETS[name].k)`)."""
    dev = facts.dev if dev is None else dev
    return price(cost_at(facts, cfg, dev), dev)


# (address terms, spans, element size) -> (sectors touched, points): the
# step's addresses enumerated once per distinct access shape; a kernel's
# configs and a repeated tower's pairs ask for the same ones (ig_stories's
# post-pass spent 60% of its time here, 98M Python coordinate evaluations)
_SECTOR_MEMO: dict[tuple[Any, ...], tuple[OrderedSet[int], int]] = {}


def _sectors(key: tuple[Any, ...]) -> tuple[OrderedSet[int], int]:
    hit = _SECTOR_MEMO.get(key)
    if hit is not None:
        return hit
    import numpy as np

    terms, spans, const, elem = key
    names = [d for d, _ in spans]
    shape = [n for _, n in spans]
    grid = np.indices(shape, dtype=np.int64).reshape(len(shape), -1) if shape else None
    points = int(math.prod(shape)) if shape else 1
    # the access's constant offset: A[16 i] and A[16 i + 8] touch distinct
    # sectors (step_sectors, the reference loop, takes it the same way)
    addr = np.full(points, int(const), dtype=np.int64)
    for stride, lo, n, weights in terms:
        v = np.zeros(points, dtype=np.int64)
        for w, d, divisor, length in weights:
            coord = grid[names.index(d)] if grid is not None and d in names else 0
            v += int(w) * ((coord // int(divisor)) % int(length))
        digit = v // int(lo)
        addr += int(stride) * (digit % int(n) if n else digit)
    sectors: OrderedSet[int] = OrderedSet(
        int(x) for x in np.unique(addr * int(elem) // SECTOR)
    )
    if len(_SECTOR_MEMO) > 1 << 16:
        _SECTOR_MEMO.clear()
    _SECTOR_MEMO[key] = (sectors, points)
    return sectors, points


# inductor_meta's keys under which Inductor filters a reduction's list to one
# pick (filter_reduction_configs_for_determinism)
ONE_PICK_KEYS = (
    "deterministic",
    "force_filter_reduction_configs",
    "are_deterministic_algorithms_enabled",
)


def larger_rblocks(facts: KernelFacts, costs: list[KernelCost]) -> list[KernelCost]:
    """The cells a take lists behind Inductor's static list: at the first
    entry's other blocks and warps, the smallest larger reduce block the
    latency term does not price as starved (`starvation`), when one exists,
    and the one covering the reduce extent in one step (Inductor's own cap on
    a reduce block), or the largest under it the generator's per-thread step
    budget allows (the invariant's reading: every block, step_live). The term
    is flat once a step passes what its warps keep outstanding, so it cannot
    order them or the entry, and a starved cell is not always the slower one:
    the tuner times them with the list. Only cells failing no guard the first
    entry passes, and none the list already holds. None where the list is not
    Inductor's to add to (a re-emitted node, a node priced alone, a list of
    the tree's own generator), the list is Inductor's one pick (deterministic
    mode), the reduce block is the kernel's own (pinned, strict) or the first
    entry names no single reduce block (a persistent tile, the mix-order
    split). st-astra/INHERITED.md: the static-rule list on a take."""
    from ..codegen.triton import TritonKernel
    from .triton_emit import block_pins, rides_inductor

    f, plan, dev = facts, facts.plan, facts.dev
    if f.unlisted or f.real.alone or plan.reemit or plan.strict_rblock is not None:
        return []
    if not rides_inductor(f.real):
        return []
    meta = TritonKernel.inductor_meta_common()
    if any(meta.get(k) for k in ONE_PICK_KEYS):
        return []
    first = costs[0]
    keys = [k for k in first.config if k.startswith("R") and k.endswith("_BLOCK")]
    if len(keys) != 1 or "num_warps" not in first.config:
        return []
    key, prefix = keys[0], keys[0][:-5].lower()
    if prefix in block_pins(f.real.grid, f.real.looped):
        return []
    live = step_live([m.rtype for m in f.members if m.is_reduction])
    threads = 32 * first.config["num_warps"]
    top = min(next_power_of_2(f.extents[prefix]), TRITON_MAX_BLOCK[prefix.upper()])
    walked = []
    block = 2 * first.config[key]
    while block <= top:
        cell = {**first.config, key: block}
        elems = math.prod(v for k, v in cell.items() if k.endswith("BLOCK"))
        if -(-elems * live // threads) > LOOP_STATE_BUDGET_PER_THREAD:
            break
        walked.append(cost_at(f, cell))
        block *= 2
    fed = next((k for k in walked if starvation(k, dev) <= 1), None)
    held = [g.split(" ", 1)[0] for g in guards(first, dev)]
    out: list[KernelCost] = []
    for k in (fed, walked[-1] if walked else None):
        if k is None or k.config in [x.config for x in costs + out]:
            continue
        if all(g.split(" ", 1)[0] in held for g in guards(k, dev)):
            out.append(k)
    return out


def kernel_cost(
    name: str, kernel: Kernel, real: Realization, scheduler: Any
) -> KernelCost:
    """The kernel's cost: its fastest launched candidate's (`kernel_costs`,
    `launched`, `time_bytes`), as the autotuner runs it."""
    costs = kernel_costs(name, kernel, real, scheduler)
    dev = device_constants(_device_of(kernel))
    cells = launched(costs, dev, real.inductor.reemit)
    return min(cells, key=lambda k: time_bytes(k, dev))


# how many of the cells a guard refuses the emitter still lists, behind the
# priced ones: the first in listed order
REFUSED_TAIL = 1


def launched(
    costs: list[KernelCost], dev: Device, reemit: bool = False
) -> list[KernelCost]:
    """The listed cells the kernel is priced on: the ones no guard refuses.
    A guard refuses a cell, not the kernel, and it is an estimate: while
    another listed cell passes the refused cell is not priced, and the
    emitter lists the first REFUSED_TAIL refused cells behind these, where
    they are still compiled and timed.
    When every cell is refused the list stands and `fusion_decision` refuses
    the form on its fastest cell. The occupancy guard is relative to the
    sides and reads the cell this picks. A re-emitted node
    (InductorPlan.reemit) is Inductor's kernel with Inductor's list: every
    listed cell is priced there and the list keeps Inductor's order."""
    if reemit:
        return costs
    passing = [k for k in costs if not guards(k, dev)]
    return passing or costs


def launch_order(
    costs: list[KernelCost], added: int, dev: Device, reemit: bool = False
) -> list[KernelCost]:
    """The listed cells (`listed_costs`) in the emitter's order: the list's
    cells no guard refuses, the `added` cells, then the first REFUSED_TAIL
    refused cells of the list. The list stands as it is, the added cells
    behind it, when a guard refuses all of it or none of it."""
    base = costs[: len(costs) - added]
    bad = [] if reemit else [k for k in base if guards(k, dev)]
    if not 0 < len(bad) < len(base):
        return costs
    kept = [k for k in base if all(k is not x for x in bad)]
    return kept + costs[len(base) :] + bad[:REFUSED_TAIL]


def refused_configs(
    name: str, kernel: Kernel, real: Realization, scheduler: Any
) -> list[dict[str, int]]:
    """The configs of the kernel's list a guard refuses (not in `launched`):
    the emitter lists the first REFUSED_TAIL of them behind the others."""
    costs = kernel_costs(name, kernel, real, scheduler)
    kept = launched(costs, device_constants(_device_of(kernel)), real.inductor.reemit)
    return [k.config for k in costs if not any(k is x for x in kept)]


def listed_costs(
    name: str, kernel: Kernel, real: Realization, scheduler: Any
) -> tuple[list[KernelCost], int]:
    """The kernel's cells as the emitter lists them and how many of them
    follow its list: the priced ones (`kernel_costs`) and, behind a list the
    price does not read as starved, the same larger reduce blocks
    (`larger_rblocks`). Whether an entry is starved is the price's
    estimate, so it does not decide what the tuner times; those cells are
    listed and recorded and enter no price."""
    facts = kernel_facts(name, kernel, real, scheduler)
    costs = kernel_costs(name, kernel, real, scheduler)
    listed = len(facts.configs)
    if len(costs) == listed:
        costs = costs + larger_rblocks(facts, costs)
    return costs, len(costs) - listed


def added_configs(
    name: str, kernel: Kernel, real: Realization, scheduler: Any
) -> list[dict[str, int]]:
    """The configs the emitter lists behind the kernel's list
    (`listed_costs`)."""
    costs, added = listed_costs(name, kernel, real, scheduler)
    return [k.config for k in costs[len(costs) - added :]]


def _device_of(kernel: Kernel) -> torch.device:
    for m in kernel.members:
        for acc in m.accesses:
            buf = V.graph.try_get_buffer(acc.buf)
            if buf is not None:
                return buf.get_device()
    return torch.device("cuda")


def _emitted_configs(
    real: Realization, plan: Any, extents: dict[str, int], kernel: Kernel, pointers: int
) -> tuple[list[dict[str, int]], str]:
    """The autotune list the kernel is emitted with (block kwargs with
    num_warps): `triton_emit.launch_configs`, the function the emitter's
    decorator names its list from, on the model's counts of the kernel's
    loads, reductions and `pointers` buffers; the fp8 cast's floor is the
    emitter's alone (0 here). With why the list is not the emitter's ("" when
    it is): the generator's candidates when the function raises, the empty
    config when no list is known (the realization's blocks and the table
    estimate stand)."""
    from .triton_emit import launch_configs

    n_red, loads = _reduction_count(kernel), _load_buffers(kernel)
    try:
        _, out, why = launch_configs(
            real, _device_of(kernel), len(loads), n_red, pointers
        )
    except Exception as e:
        log.debug("schedule_tree: the launch list raised", exc_info=True)
        out = candidates(plan.configs) if plan.configs is not None else []
        why = f"the launch list raised {type(e).__name__}: {e}"[:160]
    if not out:
        return [{}], why or "an empty list"
    return out, why


def _reduction_count(kernel: Kernel) -> int:
    """The reductions the emitted kernel counts (the emitter's
    Program.n_reductions): members that reduce the same operands the same
    way over the same atoms share one reduction op (var_mean's two outputs
    are one welford), so the count is the distinct folds, not the reducing
    members."""
    folds = OrderedSet(
        [
            (
                m.rtype,
                tuple(m.reduced),
                tuple(sorted(a.buf for a in m.accesses if not a.is_write)),
            )
            for m in kernel.members
            if m.is_reduction
        ]
    )
    return len(folds)


def _load_buffers(kernel: Kernel) -> OrderedSet[str]:
    """The buffers the emitted kernel loads (the emitter's num_load: its
    Program's distinct Loads): the members' reads less the buffers a member
    writes, whose values the lowering forwards (var_mean_84dec355d0a4's
    four in-kernel intermediates counted as loads put the model's
    num_load at Inductor's register_intensive threshold and its list apart
    from the emitted one)."""
    written = OrderedSet([b for m in kernel.members for b in m.write_bufs])
    return OrderedSet(
        [
            a.buf
            for m in kernel.members
            for a in m.accesses
            if not a.is_write and a.buf not in written
        ]
    )


__all__ = [
    "B200",
    "H100",
    "Decision",
    "Device",
    "KernelCost",
    "KernelFacts",
    "base_bytes",
    "fusion_decision",
    "held_bytes",
    "device_constants",
    "guards",
    "in_flight_bytes",
    "issue_seconds",
    "kernel_cost",
    "kernel_costs",
    "kernel_facts",
    "cost_at",
    "price",
    "price_cell",
    "latency_bytes",
    "measurement_required",
    "resident_programs",
    "starvation",
    "reread_cost",
    "saving_bound",
    "time_bytes",
    "total_bytes",
    "unsure",
    "wave",
    "audit_sample",
    "calibrated_band",
    "decision_family",
    "model_fingerprint",
    "MODEL_FINGERPRINT",
]

# after every constant: the fingerprint a calibration must match
MODEL_FINGERPRINT = model_fingerprint()
