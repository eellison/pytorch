"""Facts of a lowered Program as it runs: what each access executes, touches
and requests, what each loop steps, what a program holds (plan 3w, the
interpreter in shadow). IR execution only: no bandwidth, no latency, no
price. A hardware model reads these; the decision does not (shadow).

The IR says what a program does; the realization and the config say how it
runs: `Execution` carries that (lanes per dim, the tensor axes, the launch,
the chunk, the warps, the stores the emission drops). Facts are marked
"exact" where the IR and the execution determine them, "bound" where a
domain was too large to enumerate, "unknown" where the data decides (a
gather's addresses, a predicate's density).

Requested sectors and unique bytes are two quantities and stay two: the
sectors a warp's instructions request under a layout (what the LSU and L2
see: Q1's loads at 2i and 2i + 1 each request every sector, sum_30fd's
lanes a sector each) and the distinct addresses a kernel touches (what
DRAM moves once per kernel, cache permitting). Their ratio is reuse, a
cache's question, priced apart.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from typing import Any

import sympy

from torch.utils._ordered_set import OrderedSet

from .loopir import Load, Loop, Masked, Program, reads, Reduce, Store, Value


SECTOR = 32  # bytes
ENUMERATE_CAP = 1 << 16  # addresses enumerated exactly per access, else bounded


@dataclasses.dataclass
class Execution:
    """How a Program runs: the realization's and the config's decisions.
    `blocks`: lanes one program holds along a dim at a time (a grid dim's
    block, a loop dim's block, a tile dim's whole extent; 1 for a scalar
    grid dim); `axes`: the dims that are tensor axes, in tensor order (a
    dim absent here is one value per instruction: a loop's counter, a
    scalar grid dim); `extents`: each dim's extent; `programs`: the launch;
    `chunks`: a chunked grid dim's rows per program; `removed`: buffers the
    emission does not store (dead intermediates)."""

    blocks: dict[str, int]
    axes: list[str]
    extents: dict[str, int]
    programs: int
    warps: int = 4
    chunks: dict[str, int] = dataclasses.field(default_factory=dict)
    removed: OrderedSet[str] = dataclasses.field(default_factory=OrderedSet)

    def lanes(self, dims: list[str]) -> int:
        return math.prod(self.blocks.get(d, 1) for d in dims if d in self.axes)


@dataclasses.dataclass
class Layout:
    """A blocked layout over the execution's tensor axes, Triton's terms:
    elements a thread holds per axis, threads of a warp per axis, the axis
    order fastest first."""

    size_per_thread: list[int]
    threads_per_warp: list[int]
    order: list[int]


@dataclasses.dataclass
class AccessFacts:
    buf: str
    kind: str  # "load" | "store"
    itemsize: int
    index: sympy.Expr
    dims: list[str]  # the dims the address spans (an indirect value's included)
    lanes: int  # elements one program's instruction tile holds for this access
    trips: int  # times a program issues the tile (its enclosing loops' steps)
    executions: int  # elements accessed over the kernel, repeats included
    unique: int  # distinct elements touched over the kernel
    provenance: str  # "exact" | "bound" | "unknown"
    notes: list[str] = dataclasses.field(default_factory=list)

    @property
    def bytes(self) -> int:
        return self.executions * self.itemsize

    @property
    def unique_bytes(self) -> int:
        return self.unique * self.itemsize


@dataclasses.dataclass
class LoopFacts:
    dim: str
    trips: int
    step_bytes: int  # the body's loads at their own lanes, one trip
    carries: int


@dataclasses.dataclass
class KernelFacts:
    programs: int
    accesses: list[AccessFacts]
    loops: list[LoopFacts]
    live_words: (
        int  # the most fp32 words of values alive across a statement, per program
    )
    issue: int  # statement elements a program issues
    unknowns: list[str]


def _dims_of(prog: Program, expr: sympy.Expr) -> list[str]:
    """The dims an address spans: the dims of its index symbols and, for an
    indirect symbol, the dims of the value it is bound to (a gather runs
    once per lane of what indexes it; which addresses is the data's)."""
    by_sym = {ix.sym: ix.dim.name for ix in prog.indices}
    out: list[str] = []
    for sym in expr.free_symbols:
        if sym in by_sym:
            out.append(by_sym[sym])
        elif sym in prog.indirect:
            out.extend(d.name for d in prog.indirect[sym].dims)
    return [d.name for d in prog.dims if d.name in out]


def _gathered(prog: Program, expr: sympy.Expr) -> bool:
    return any(sym in prog.indirect for sym in expr.free_symbols)


def _enumerate(
    prog: Program, expr: sympy.Expr, exe: Execution, dims: list[str]
) -> int | None:
    """Distinct addresses of an index over the dims' whole extents (every
    program, every trip): exact when the domain is within the cap."""
    domain = math.prod(exe.extents[d] for d in dims)
    if domain > ENUMERATE_CAP or _gathered(prog, expr):
        return None
    slots = [ix for ix in prog.indices if ix.sym in expr.free_symbols]
    fn = sympy.lambdify([ix.sym for ix in slots], expr, modules="math")
    seen: OrderedSet[int] = OrderedSet()
    for coords in itertools.product(*(range(exe.extents[d]) for d in dims)):
        at = dict(zip(dims, coords))
        vals = [(at[ix.dim.name] // int(ix.divisor)) % int(ix.length) for ix in slots]
        seen.add(int(fn(*vals)))
    return len(seen)


def interpret(
    prog: Program, exe: Execution, numels: dict[str, int] | None = None
) -> KernelFacts:
    """Walk the Program once under the execution and record its facts."""
    numels = numels or {}
    accesses: list[AccessFacts] = []
    loops: list[LoopFacts] = []
    unknowns: list[str] = []
    grid_dims = [g.dim.name for g in prog.grid]

    def trips_of(dim: str) -> int:
        extent = exe.chunks.get(dim, exe.extents[dim])
        return -(-extent // max(1, exe.blocks.get(dim, 1)))

    def programs_along(dim: str) -> int:
        extent = exe.extents[dim]
        if dim in exe.chunks:
            return -(-extent // exe.chunks[dim])
        return -(-extent // max(1, exe.blocks.get(dim, 1)))

    def visit(stmts: list[Any], enclosing: list[str], pred: bool) -> None:
        for s in stmts:
            if isinstance(s, (Load, Store)):
                if isinstance(s, Store) and s.buf.name in exe.removed:
                    unknowns.append(f"store {s.buf.name} not emitted")
                    continue
                dims = _dims_of(prog, s.index)
                lanes = exe.lanes(dims)
                trips = math.prod(trips_of(d) for d in enclosing)
                # every program issues it, every trip of its loops: the
                # spanned dims cover their extents once between them, the
                # others repeat the access
                spanned = math.prod(exe.extents[d] for d in dims)
                repeats = math.prod(
                    programs_along(d) for d in grid_dims if d not in dims
                ) * math.prod(trips_of(d) for d in enclosing if d not in dims)
                executions = spanned * repeats
                notes = []
                provenance = "exact"
                if pred:
                    provenance = "unknown"
                    notes.append("under a data-dependent predicate")
                unique = _enumerate(prog, s.index, exe, dims)
                if unique is None:
                    numel = numels.get(s.buf.name, spanned)
                    unique = min(numel, spanned)
                    provenance = "unknown" if _gathered(prog, s.index) else "bound"
                    notes.append("addresses bounded by the spanned extents")
                accesses.append(
                    AccessFacts(
                        s.buf.name,
                        "store" if isinstance(s, Store) else "load",
                        s.buf.dtype.itemsize if s.buf.dtype is not None else 4,
                        s.index,
                        dims,
                        lanes,
                        trips,
                        executions,
                        unique,
                        provenance,
                        notes,
                    )
                )
            elif isinstance(s, Loop):
                step = 0
                for inner in s.body:
                    if isinstance(inner, Load):
                        dims = _dims_of(prog, inner.index)
                        itemsize = inner.buf.dtype.itemsize if inner.buf.dtype else 4
                        step += exe.lanes(dims) * itemsize
                loops.append(
                    LoopFacts(s.dim.name, trips_of(s.dim.name), step, len(s.iter_args))
                )
                visit(s.body, enclosing + [s.dim.name], pred)
            elif isinstance(s, Masked):
                visit(s.body, enclosing, True)

    visit(prog.body, [], False)
    return KernelFacts(
        exe.programs,
        accesses,
        loops,
        _live_words(prog, exe),
        _issue(prog, exe),
        unknowns,
    )


def _live_words(prog: Program, exe: Execution) -> int:
    """The most fp32 words a program holds across one statement: every value
    defined before it and used at or after it, at the lanes of its dims (a
    loop's carries live through the loop). An estimate of registers: the
    backend's promotion, replication and spills are its own."""
    order: list[Any] = []

    def flat(stmts: list[Any]) -> None:
        for s in stmts:
            order.append(s)
            if isinstance(s, Loop):
                flat(s.body)
            elif isinstance(s, Masked):
                flat(s.body)

    flat(prog.body)
    defined_at: dict[Value, int] = {}
    last_use: dict[Value, int] = {}
    for i, s in enumerate(order):
        outs = getattr(s, "out", None)
        outs = (
            outs
            if isinstance(outs, (tuple, list))
            else ([outs] if outs is not None else [])
        )
        for v in (
            list(outs)
            + list(getattr(s, "results", []))
            + list(getattr(s, "iter_args", []))
        ):
            if isinstance(v, Value):
                defined_at.setdefault(v, i)
        for v in (
            reads(s) + tuple(getattr(s, "yields", [])) + tuple(getattr(s, "inits", []))
        ):
            if isinstance(v, Value):
                last_use[v] = i
    # a loop's carries are alive across its whole body
    for i, s in enumerate(order):
        if isinstance(s, Loop):
            end = i + len(list(_flatten(s.body)))
            for v in s.iter_args:
                last_use[v] = max(last_use.get(v, i), end)

    def words(v: Value) -> int:
        lanes = exe.lanes([d.name for d in v.dims])
        return lanes * max(1, (v.dtype.itemsize if v.dtype is not None else 4) // 4)

    best = 0
    for i in range(len(order)):
        live = sum(
            words(v) for v, at in defined_at.items() if at <= i <= last_use.get(v, at)
        )
        best = max(best, live)
    return best


def _flatten(stmts: list[Any]) -> list[Any]:
    out: list[Any] = []
    for s in stmts:
        out.append(s)
        if isinstance(s, (Loop, Masked)):
            out.extend(_flatten(s.body))
    return out


def _issue(prog: Program, exe: Execution) -> int:
    """Statement elements one program issues: each statement at the lanes of
    its value's dims, times the trips of its enclosing loops."""

    def trips_of(dim: str) -> int:
        extent = exe.chunks.get(dim, exe.extents[dim])
        return -(-extent // max(1, exe.blocks.get(dim, 1)))

    def count(stmts: list[Any], trips: int) -> int:
        total = 0
        for s in stmts:
            if isinstance(s, Loop):
                total += count(s.body, trips * trips_of(s.dim.name))
                continue
            if isinstance(s, Masked):
                total += count(s.body, trips)
                continue
            out = getattr(s, "out", None)
            vals = out if isinstance(out, (tuple, list)) else [out]
            v = next((x for x in vals if isinstance(x, Value)), None)
            if v is None and isinstance(s, Store):
                v = s.value
            if isinstance(v, Value):
                total += exe.lanes([d.name for d in v.dims]) * trips
            elif isinstance(s, Reduce):
                total += exe.lanes([d.name for d in s.axes]) * trips
        return total

    return count(prog.body, 1)


def contiguity_first_layout(
    prog: Program, exe: Execution, access: AccessFacts
) -> Layout:
    """The blocked layout Triton's coalescing pass would pick for one access
    on its own (Coalesce.cpp: the axis the address is most contiguous along
    runs fastest; ties to the later axis): a warp's 32 lanes along that
    axis, each holding a vector of up to 4 contiguous elements within the
    block, the other axes one element a thread. A family member, not a
    fact: the compiled layout is the fact where the kernel exists."""
    n = len(exe.axes)
    strides = []
    for a, d in enumerate(exe.axes):
        strides.append(
            abs(_address_delta(prog, access.index, d)) if d in access.dims else 0
        )
    fastest = max(
        range(n),
        key=lambda a: (strides[a] == 1, -strides[a] if strides[a] else -(1 << 60), a),
    )
    spt = [1] * n
    tpw = [1] * n
    block = exe.blocks.get(exe.axes[fastest], 1)
    if strides[fastest] == 1:
        spt[fastest] = max(1, min(4, block // 32 if block >= 32 else 1))
    tpw[fastest] = max(1, min(32, block // spt[fastest]))
    rest = 32 // tpw[fastest]
    for a in sorted(range(n), key=lambda a: -a):
        if a == fastest or rest == 1:
            continue
        t = max(1, min(rest, exe.blocks.get(exe.axes[a], 1)))
        tpw[a] = t
        rest //= t
    order = [fastest] + [a for a in sorted(range(n), reverse=True) if a != fastest]
    return Layout(spt, tpw, order)


def _address_delta(prog: Program, expr: sympy.Expr, dim: str) -> int:
    """The address change for one step along a dim (at the origin)."""
    zero = {ix.sym: 0 for ix in prog.indices}
    one = dict(zero)
    for ix in prog.indices:
        if ix.dim.name == dim and int(ix.divisor) == 1:
            one[ix.sym] = 1 % max(1, int(ix.length))
    a0, a1 = expr.subs(zero), expr.subs(one)
    return int(a1 - a0) if a0.is_number and a1.is_number else 0


def requested_sectors(
    prog: Program, exe: Execution, access: AccessFacts, layout: Layout
) -> tuple[float, int]:
    """One warp instruction's distinct 32-byte sectors for the access under
    the layout, and the instructions a program issues for it over its
    trips: (sectors per instruction, instructions). A thread's elements
    along the fastest axis are one vector instruction only when the
    address is contiguous along that axis (the backend vectorizes on
    pointer contiguity); otherwise each is its own instruction. Symbols of
    dims outside the tensor axes are one value per instruction (0)."""
    n = len(exe.axes)
    spt, tpw, order = layout.size_per_thread, layout.threads_per_warp, layout.order
    by_axis: dict[int, list[Any]] = {}
    uniform = {}
    for ix in prog.indices:
        if ix.dim.name in exe.axes:
            by_axis.setdefault(exe.axes.index(ix.dim.name), []).append(ix)
        else:
            uniform[ix.sym] = 0
    expr = access.index.subs(uniform)
    syms = [ix for axis in by_axis.values() for ix in axis]
    fn = sympy.lambdify([ix.sym for ix in syms], expr, modules="math")

    def address(point: dict[int, int]) -> int:
        vals = []
        for ix in syms:
            e = point.get(exe.axes.index(ix.dim.name), 0)
            vals.append((e // int(ix.divisor)) % int(ix.length))
        return int(fn(*vals))

    fast = order[0]
    contiguous = abs(address({fast: 1}) - address({})) == 1
    vec = spt[fast] if contiguous else 1
    regs = [
        range(spt[a]) if not (a == fast and vec > 1) else range(1) for a in range(n)
    ]
    sectors_total = 0
    instructions = 0
    for reg in itertools.product(*regs):
        sectors: OrderedSet[int] = OrderedSet()
        for lane in range(32):
            coord = [0] * n
            rem = lane
            for a in order:
                coord[a] = rem % tpw[a]
                rem //= tpw[a]
            for v in range(vec):
                point = {
                    a: coord[a] * spt[a] + (v if (a == fast and vec > 1) else reg[a])
                    for a in range(n)
                }
                sectors.add(address(point) * access.itemsize // SECTOR)
        sectors_total += len(sectors)
        instructions += 1
    per_instruction = sectors_total / max(1, instructions)
    # the instructions a program issues: its lanes over a warp's elements
    # per instruction, over the trips
    per_warp = 32 * vec
    warps_needed = -(-access.lanes // per_warp)
    return per_instruction, warps_needed * access.trips


def total_requested_sectors(
    prog: Program,
    exe: Execution,
    facts: KernelFacts,
    layout_for: Any = None,
) -> dict[str, float]:
    """Sectors every access requests over the kernel under a layout per
    access (`layout_for(access)`; the contiguity-first family by default):
    buf -> sectors, loads and stores alike. The quantity a tiling choice
    should weigh (the realizer reads the input load alone today; a scale
    store at 3% of its sectors was invisible to it)."""
    out: dict[str, float] = {}
    for acc in facts.accesses:
        layout = (
            layout_for(acc) if layout_for else contiguity_first_layout(prog, exe, acc)
        )
        per, instructions = requested_sectors(prog, exe, acc, layout)
        out[acc.buf] = out.get(acc.buf, 0.0) + per * instructions * exe.programs
    return out


__all__ = [
    "AccessFacts",
    "Execution",
    "KernelFacts",
    "Layout",
    "LoopFacts",
    "contiguity_first_layout",
    "interpret",
    "requested_sectors",
    "total_requested_sectors",
]
