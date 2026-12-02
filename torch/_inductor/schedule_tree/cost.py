"""The hook's inputs and its decision (MIXORDER_FP_PLAN.md section 3,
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
bandwidth time), state (a program's registers within one SM's). Five
measured constants, each set by a microbenchmark and by no case; everything reads
size hints and the hook never guards on shapes.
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
from .realization import tensor_axes, TILE_ELEMS
from .structure import contiguous_atom


if TYPE_CHECKING:
    from .realization import Realization
    from .structure import Kernel, Member

SECTOR = 32  # bytes per memory sector
MARGIN = 1.2  # the saving must exceed the cost by this factor (model error)
# an L2-resident re-read costs bytes / L2_REREAD, within L2_FRACTION of the L2
# of traffic since the touch: agent_space/mo/l2_bench.py on H100 (60 MB L2),
# cold / warm re-read 1.4 at 8-12 MB, 1.0 by 32 MB
L2_REREAD = 1.4
L2_FRACTION = 0.5
L2_BYTES: int | None = None  # overrides the device's L2 size (tests)
# the bytes currency's rate: what a streaming kernel moves per second on an
# H100 (T6's row kernel, 50 MB in 22.6 us; peak is 3.35 TB/s)
BANDWIDTH = 2.4e12
# one dependent global-memory round trip as a streaming kernel's programs
# see it: between the idle latency (0.36 us, a pointer chase alone) and a
# chase starved beside a bandwidth-bound kernel (10 us), both
# agent_space/remote_bundle/latency_bench.py on an H100; a kernel's own
# loads queue behind its own traffic, and T6 bf16's fused kernel (43.7 us
# for 23.3 register-file rounds x 2 passes) and T1's (1.3 us a round) put
# it at about 2 us. The one constant a kernel sets, not a microbenchmark.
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
GUARDS = ("amplification", "occupancy", "latency", "state")  # latency: a cost in added


@dataclasses.dataclass(frozen=True)
class Device:
    sms: int
    l2_bytes: int
    regfile_bytes: int = 256 * 2**10  # one SM's register file


@functools.cache
def _device(index: int) -> Device:
    props = torch.cuda.get_device_properties(index)
    l2 = getattr(props, "L2_cache_size", None) or 50 * 2**20
    regs = getattr(props, "regs_per_multiprocessor", None) or 64 * 2**10
    return Device(props.multi_processor_count, l2, regs * 4)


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


def latency_bytes(k: KernelCost, dev: Device) -> float:
    """Little's law per kernel, in bytes: the state its elements hold in
    registers (4 B per loaded operand and accumulator) passes through the
    SMs' register files in rounds, each a dependent memory round trip the
    bandwidth cannot hide, once per pass over the elements. Blocks cancel:
    a wider tile makes fewer programs resident (the config generator's
    resident estimate refines this)."""
    rounds = k.numel * 4 * k.live / (dev.sms * dev.regfile_bytes)
    return rounds * k.phases * ROUND_SECONDS * BANDWIDTH


def base_bytes(kernels: list[KernelCost], dev: Device) -> tuple[float, list[str]]:
    """Bytes the sides move as they are, in order: loads and stores with
    their amplification, a re-read within L2 capacity of its last touch
    discounted (the one place the sides' realized behavior enters: a
    structural fact of their working set); one line per kernel."""
    total = 0.0
    lines = []
    moved = 0  # bytes moved so far; a buffer's last touch is a point on it
    last: dict[str, int] = {}
    for k in kernels:
        nbytes = 0.0
        for buf, (b, amp) in k.loads.items():
            if buf in last and moved - last[buf] <= L2_FRACTION * dev.l2_bytes:
                nbytes += b * amp / L2_REREAD
            else:
                nbytes += b * amp
            last[buf] = moved + int(b)
        for buf, (b, amp) in k.stores.items():
            nbytes += b * amp
            last[buf] = moved + int(b)
        moved += int(nbytes)
        total += nbytes
        amped = k.amplified
        lines.append(
            f"{k.name}: {nbytes / 2**20:.1f} MB ({len(k.loads)} loads, {len(k.stores)} stores"
            + (f", amp {' '.join(amped)}" if amped else "")
            + f"), {k.programs} programs"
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
        # a wave of programs within the margin: idle SMs move nothing (Q5's
        # 64 programs of 132 double its bytes; LN fp32's 128 are 3% short)
        "occupancy": (
            k.programs * MARGIN < dev.sms,
            f"occupancy ({k.programs} programs under a wave of {dev.sms} SMs)",
        ),
        # the round trips may exceed the bandwidth time by the margin, the
        # model's declared error, and no more: T6 fp32's kernel at 1.1x of
        # its bytes is a measured 1.5x win, T6 bf16's at 2.2x a loss
        "latency": (
            latency_bytes(k, dev) > MARGIN * k.bytes,
            f"latency ({latency_bytes(k, dev) / 2**20:.0f} MB of round trips over {k.bytes / 2**20:.0f} MB of bytes)",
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
    def taken(self) -> bool:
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
                if not self.failed and not self.taken
                else ""
            )
            + f" [{'; '.join(self.lines)}]"
        )


def decide(base: list[KernelCost], cand: KernelCost, dev: Device) -> Decision:
    """The candidate against the kernels it replaces (the sides as Inductor
    emits them and the split finalizes it absorbs)."""
    bytes_base, _ = base_bytes(base, dev)
    # the kernels the candidate replaces, less itself and the epilogue of
    # each absorbed finalize it cannot take (the eager reduce has no
    # epilogue: a bf16 dw keeps its cast kernel); the eager finalizes it
    # adds are costs, once
    launches = len(base) - 1 - sum(k.epilogue for k in base)
    saved = bytes_base - cand.bytes + launches * launch_bytes()
    added = 2 * cand.partial_bytes + cand.finalize_out_bytes
    added += cand.finalizes * FINALIZE_SECONDS * BANDWIDTH
    added += cand.issue * BANDWIDTH
    lines = [
        f"{cand.name}: {cand.bytes / 2**20:.1f} MB ({len(cand.loads)} loads,"
        f" {len(cand.stores)} stores), {cand.programs} programs"
        + (
            f", chunk {cand.chunk}, partials {2 * cand.partial_bytes / 2**20:.1f} MB"
            if cand.chunk
            else ""
        )
        + f", {launches:+d} launches"
        + (f", {cand.finalizes} finalizes" if cand.finalizes else "")
        + (f", issue {cand.issue * 1e6:.0f} us beyond the sides" if cand.issue else "")
    ]
    return Decision(saved, added, guards(cand, dev), lines, cand.bytes)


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
    cols = 0
    for m in kernel.members:
        if m.grid_reduced:
            cols += (
                math.prod(hint(kernel.sizes[a]) for a in m.parallel)
                if m.parallel
                else 1
            )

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
        """The realized block, or an estimate of the autotuner's for a block
        the realization does not own yet: a looped reduction tree up to 128
        lanes (Inductor's reduction configs take a short loop whole), a grid
        dim what Inductor's tile budget leaves over the reduction blocks
        (the config generator replaces this)."""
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
    out_bytes = sum(
        hint(V.graph.get_numel(b)) * V.graph.get_dtype(b).itemsize for b in partial_bufs
    )
    n_red = sum(1 for m in members if m.is_reduction)
    # the generalized looped lowering opens one nest per reduction level and
    # re-reads for each; a persistent kernel loads its elements once
    phases = n_red if plan.generalized and not plan.persistent else 1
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
        for dim, span in spans.items():
            b = known_block(dim)
            m_tile *= min(span, b) if b is not None else 1
        numel = max(numel, m_numel)
        tile = max(tile, m_tile)
    if os.environ.get("ST_COST_DEBUG"):
        print(
            f"cost {name}: numel={numel} extents={extents}"
            f" live={len(loads) + n_red} phases={phases} red={n_red} tile={tile}"
            f" persistent={plan.persistent} generalized={plan.generalized} chunk={chunk}"
            f" min_blocks={plan.min_blocks}"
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
        len(partial_bufs),
        numel,
        len(loads) + n_red,
        max(1, phases),
        tile,
    )


__all__ = [
    "Decision",
    "Device",
    "KernelCost",
    "base_bytes",
    "decide",
    "device_constants",
    "guards",
    "issue_seconds",
    "kernel_cost",
    "latency_bytes",
    "saving_bound",
]
