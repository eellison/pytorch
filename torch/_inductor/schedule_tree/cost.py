"""The hook's inputs and terms (MIXORDER_FP_PLAN.md section 3).

`kernel_cost` reads one realized kernel into a `KernelCost`: each access's
bytes with the coalescing amplification its realized block implies (one 32 B
sector per element off the lane axis), the programs, the per-program partial
row of grid-reduced members. `traffic` sums a sequence of kernels, a fixed
launch cost each, with an L2 reuse credit for re-reads within L2 capacity. `Terms` are the named
predicates `select` applies to a candidate against Inductor's choice:
`traffic` (bytes moved, each kernel's divided by its SM utilization, the
occupancy term, with margin) and `partials` (partial bytes well below the
bytes saved). Constants come from device properties; the module-level
values are the knobs and the tests' negative controls. Everything reads size
hints: the hook never guards. A time estimate over the same inputs replaces
the predicates once the realization owns its blocks.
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
from .realization import tensor_axes
from .structure import contiguous_atom


if TYPE_CHECKING:
    from .realization import Realization
    from .structure import Kernel, Member

SECTOR = 32  # bytes per memory sector
MARGIN = 1.2  # a candidate must move this much less than Inductor's choice
PARTIAL_FRACTION = 0.5  # 2 * partial bytes <= this fraction of the bytes saved
PARTIAL_STEP = 0.05  # a larger chunk is taken only for this much less traffic
# an L2-resident re-read costs bytes / L2_REREAD, within L2_FRACTION of the L2
# of traffic since the touch: agent_space/mo/l2_bench.py on H100 (60 MB L2),
# cold / warm re-read 1.4 at 8-12 MB, 1.0 by 32 MB
L2_REREAD = 1.4
L2_FRACTION = 0.5
LAUNCH_BYTES = (
    8 * 2**20
)  # a kernel costs at least this move: its launch (H100; calibrate)
L2_BYTES: int | None = None  # overrides the device's L2 size (tests)
CHUNKS = (16, 32, 64, 128, 256)  # rows per program tried for a blocked grid dim
TILE_ELEMS = 2048  # Inductor's reduction configs size a tile about this large


@dataclasses.dataclass(frozen=True)
class Device:
    sms: int
    l2_bytes: int


@functools.cache
def _device(index: int) -> Device:
    props = torch.cuda.get_device_properties(index)
    l2 = getattr(props, "L2_cache_size", None) or 50 * 2**20
    return Device(props.multi_processor_count, l2)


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


@dataclasses.dataclass
class KernelCost:
    """What the terms need of one realized kernel."""

    name: str
    loads: dict[str, tuple[int, float]]  # buf -> (bytes, amp)
    stores: dict[str, tuple[int, float]]
    programs: int
    cols: int = 0  # elements of one program's partial row
    rows: int = 0  # extent of the blocked grid dim (0: none)
    chunk: int = 0
    finalize_out_bytes: int = 0

    @property
    def partial_bytes(self) -> int:
        return self.programs * self.cols * 4 if self.rows else 0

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
    other: their write and read-back), and the launch of a side that moves
    less than a launch; with the smaller side's bytes, which the margin
    applies to. `reads_*` / `writes_*` map buffer -> bytes."""
    shared = sum(b for buf, b in reads_a.items() if buf in reads_b)
    inter = sum(2 * b for buf, b in writes_a.items() if buf in reads_b)
    inter += sum(2 * b for buf, b in writes_b.items() if buf in reads_a)
    total_a = sum(reads_a.values()) + sum(writes_a.values())
    total_b = sum(reads_b.values()) + sum(writes_b.values())
    launch = sum(LAUNCH_BYTES for t in (total_a, total_b) if t < LAUNCH_BYTES)
    return shared + inter + launch, max(1.0, min(total_a, total_b))


def utilization(programs: int, dev: Device) -> float:
    """The fraction of the SMs a launch can occupy: below one program per
    SM the rest idle, and the kernel's bytes move that much slower."""
    return min(1.0, programs / dev.sms)


def traffic(kernels: list[KernelCost], dev: Device) -> tuple[float, list[str]]:
    """Bytes the kernels move in order (loads and stores with their
    amplification, partials written and read back, the finalize's output),
    a re-read within L2 capacity of its last touch discounted, each kernel
    at least a launch, and each divided by its SM utilization (the
    occupancy term: bytes a launch of few programs moves cost more); one
    line per kernel."""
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
        nbytes += k.partial_bytes
        moved += int(nbytes)
        # a kernel costs at least its launch (the launch is hidden under a
        # kernel that moves more); the finalize after a blocked kernel is
        # one more kernel reading the partials
        nbytes = max(nbytes, LAUNCH_BYTES)
        util = utilization(k.programs, dev)
        nbytes /= util
        if k.partial_bytes:
            nbytes += max(k.partial_bytes + k.finalize_out_bytes, LAUNCH_BYTES)
        total += nbytes
        amped = [f"{b}x{a:g}" for b, (_, a) in {**k.loads, **k.stores}.items() if a > 1]
        lines.append(
            f"{k.name}: {nbytes / 2**20:.1f} MB ({len(k.loads)} loads, {len(k.stores)} stores"
            + (f", amp {' '.join(amped)}" if amped else "")
            + f"), {k.programs} programs"
            + (f" (util {util:.2f})" if util < 1 else "")
            + (
                f", chunk {k.chunk}, partials {2 * k.partial_bytes / 2**20:.1f} MB"
                if k.chunk
                else ""
            )
        )
    return total, lines


@dataclasses.dataclass
class Terms:
    """The hook's terms for one candidate against Inductor's choice."""

    programs: int
    programs_alone: int  # the most any side has alone
    bytes_fused: float
    bytes_base: float
    partial_bytes: int

    @property
    def bytes_saved(self) -> float:
        return self.bytes_base - (self.bytes_fused - 2 * self.partial_bytes)

    def failing(self, dev: Device) -> list[str]:
        out = []
        if self.bytes_base < MARGIN * self.bytes_fused:
            out.append(
                f"traffic ({self.bytes_fused / 2**20:.1f} MB vs {self.bytes_base / 2**20:.1f} MB)"
            )
        if 2 * self.partial_bytes > PARTIAL_FRACTION * max(self.bytes_saved, 1.0):
            out.append(
                f"partials ({2 * self.partial_bytes / 2**20:.1f} MB of {self.bytes_saved / 2**20:.1f} MB saved)"
            )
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
    chunked = next((g for g in real.grid if isinstance(g.chunk, int)), None)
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
            return rsplit_xblock(chunked.chunk, cols)  # type: ignore[arg-type]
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
        return max(1.0, SECTOR / (elem * run_block(m, acc)))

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
    return KernelCost(
        name,
        loads,
        stores,
        real.programs,
        cols,
        extents[chunked.dim.name] if chunked is not None else 0,
        chunked.chunk if chunked is not None else 0,  # type: ignore[arg-type]
        out_bytes,
    )


__all__ = [
    "CHUNKS",
    "Device",
    "KernelCost",
    "Terms",
    "device_constants",
    "kernel_cost",
    "saving_bound",
    "traffic",
    "utilization",
]
