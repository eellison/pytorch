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
import functools
import itertools
import math
from typing import Any, TYPE_CHECKING

import sympy

from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv

from .device import SECTOR
from .loopir import (
    defs,
    Fold,
    live_statements,
    Load,
    Loop,
    Masked,
    Program,
    reads,
    Reduce,
    RTYPES,
    Store,
    Value,
    values,
)


if TYPE_CHECKING:
    import torch

    from .cost import Device


ENUMERATE_CAP = 1 << 16  # addresses enumerated exactly per access, else bounded
# the index functions Inductor's sympy carries (FloorDiv, ModularIndexing),
# as integer arithmetic for lambdify
_INDEX_FUNCTIONS = [
    {
        "FloorDiv": lambda a, b: a // b,
        "ModularIndexing": lambda a, b, c: (a // b) % c,
        "Mod": lambda a, b: a % b,
        "floor": math.floor,
    },
    "math",
]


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
    # the dims of the tensor the op moves (the lanes), a subset of `dims`:
    # a chunked grid dim reached only through its program-uniform slot
    # i_x // chunk adds addresses per program, not lanes
    lane_dims: list[str] | None = None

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


def _plain(expr: sympy.Expr) -> sympy.Expr:
    """The index without Inductor's Identity wrappers (a sympy printer
    dispatches on the class name and writes Identity(x) as the matrix I in
    lambdify's code: amax_sum_bf7830302e6d raised NameError on it)."""
    from torch.utils._sympy.functions import Identity

    return expr.replace(lambda e: isinstance(e, Identity), lambda e: e.args[0])


def _moved_dims(s: Any) -> list[str]:
    """The dims of the tensor a memory op moves: a store's value, a load's
    out (Triton loads the pointer tensor's shape and broadcasts after)."""
    v = s.value if isinstance(s, Store) else s.out
    return [d.name for d in v.dims]


def _uniform_slot(prog: Program, expr: sympy.Expr, dim: str, exe: Execution) -> bool:
    """The address reads `dim` only through its chunk slot, FloorDiv(i, chunk):
    one value per program (the partial store's row of a chunked grid), not a
    lane. The slot must be present; it is replaced by a fresh symbol, and the
    residual must name the dim neither by its index (a term multiplying the
    index by its own slot) nor through a gathered value spanning it. Reads
    the IR's index as written where _address_axes reads it range-simplified:
    a digit the simplification would drop keeps the dim a lane here, the
    conservative side."""
    chunk = exe.chunks.get(dim)
    if chunk is None:
        return False
    syms = [ix.sym for ix in prog.indices if ix.dim.name == dim]
    slots = [FloorDiv(sym, chunk) for sym in syms if expr.has(FloorDiv(sym, chunk))]
    if not slots:
        return False
    rest = expr
    for slot in slots:
        rest = rest.subs(slot, sympy.Dummy("slot"))
    return not any(sym in rest.free_symbols for sym in syms) and not any(
        dim in (d.name for d in prog.indirect[sym].dims)
        for sym in rest.free_symbols
        if sym in prog.indirect
    )


def _address_axes(prog: Program, expr: sympy.Expr) -> list[str]:
    """The dims an address spans as the emitter reads it: after simplification
    with the indices' ranges (a digit such as i // 16 with i < 16 names a dim
    the address does not span), a gathered index contributing the dims of
    the value it is bound to; the raw symbols where no graph is live (the
    hand-built tests)."""
    try:
        return [d.name for d in prog.index_dims(expr)]
    except Exception:
        return _dims_of(prog, expr)


# the stores whose chunk slot the emitter rewrites to the program id (a
# partial's row); an in-out buffer keeps the slot's pointer across the tile
SLOT_ROLES = ("workspace", "out")


def _store_lane_dims(
    prog: Program, s: Any, exe: Execution, dims: list[str]
) -> list[str]:
    """The lanes a memory op moves. A load's: its out's dims among the dims
    its address spans. A store's: its value's dims, and the tensor axes its
    address walks -- the emitter keeps every tree a store's address spans
    active, so a value stored across a tile is written by every lane of it
    -- a constant address taking its mask's dims instead (the emitter
    broadcasts the value to the mask), less a chunked dim a partial's address
    reads only through its program-uniform slot (SLOT_ROLES: the emitter maps
    it to the program id). Not modeled: a parity-mode store inside a
    reduction, which the emitter broadcasts over every active tree."""
    moved = OrderedSet(_moved_dims(s))
    if not isinstance(s, Store):
        return [d for d in dims if d in moved]
    addressed = _address_axes(prog, s.index)
    if not addressed and s.mask is not None:
        addressed = [d.name for d in s.mask.dims]
    slot_roles = getattr(s.buf, "role", None) in SLOT_ROLES
    for d in addressed:
        if d in exe.axes and not (slot_roles and _uniform_slot(prog, s.index, d, exe)):
            moved.add(d)
    return [d.name for d in prog.dims if d.name in moved]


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
    slots = tuple(
        (ix.sym, ix.dim.name, ix.divisor, ix.length)
        for ix in prog.indices
        if ix.sym in expr.free_symbols
    )
    return _distinct(expr, slots, tuple((d, exe.extents[d]) for d in dims))


# the key is everything the count reads: a kernel's configs and the planner's
# and the shadow record's summaries of one Program ask for the same counts
# (pointwise_43588d3e9780: 804 enumerations of 180 distinct ones)
@functools.lru_cache(maxsize=1 << 12)
def _distinct(
    expr: sympy.Expr,
    slots: tuple[tuple[sympy.Symbol, str, Any, Any], ...],
    spans: tuple[tuple[str, int], ...],
) -> int:
    fn = sympy.lambdify(
        [sym for sym, _, _, _ in slots], _plain(expr), modules=_INDEX_FUNCTIONS
    )
    dims = [d for d, _ in spans]
    seen: OrderedSet[int] = OrderedSet()
    for coords in itertools.product(*(range(n) for _, n in spans)):
        at = dict(zip(dims, coords))
        vals = [(at[d] // int(div)) % int(length) for _, d, div, length in slots]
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

    # an Inductor-shaped Program iterates a reduce dim in the range tree's
    # own loop, no Loop statement: a non-grid dim whose block is under its
    # extent is an implicit loop (T6's column sum: R0_BLOCK 8 over 32768
    # rows read as one trip gave 8 MB of sectors for 97)
    explicit = OrderedSet(
        st.dim.name for st in _flatten(prog.body) if isinstance(st, Loop)
    )
    implicit = [
        d
        for d in exe.extents
        if d not in grid_dims
        and d not in explicit
        and exe.blocks.get(d, exe.extents[d]) < exe.extents[d]
    ]
    for d in implicit:
        loops.append(LoopFacts(d, trips_of(d), 0, 0))

    def visit(stmts: list[Any], enclosing: list[str], pred: bool) -> None:
        for s in stmts:
            if isinstance(s, (Load, Store)):
                if isinstance(s, Store) and s.buf.name in exe.removed:
                    unknowns.append(f"store {s.buf.name} not emitted")
                    continue
                dims = _dims_of(prog, s.index)
                lane_dims = _store_lane_dims(prog, s, exe, dims)
                lanes = exe.lanes(lane_dims)
                trips = math.prod(trips_of(d) for d in enclosing + implicit)
                # every program issues it, every trip of its loops: the
                # lane dims cover their extents once between them, the
                # others repeat the access
                spanned = math.prod(exe.extents[d] for d in lane_dims)
                repeats = math.prod(
                    programs_along(d) for d in grid_dims if d not in lane_dims
                ) * math.prod(
                    trips_of(d) for d in enclosing + implicit if d not in lane_dims
                )
                executions = spanned * repeats
                notes = []
                provenance = "exact"
                if pred:
                    provenance = "unknown"
                    notes.append("under a data-dependent predicate")
                unique = _enumerate(prog, s.index, exe, dims)
                if unique is None:
                    addressed = math.prod(exe.extents[d] for d in dims)
                    unique = min(numels.get(s.buf.name, addressed), addressed)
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
                        lane_dims,
                    )
                )
            elif isinstance(s, Loop):
                step = 0
                for inner in s.body:
                    if isinstance(inner, Load):
                        moved = _moved_dims(inner)
                        dims = [d for d in _dims_of(prog, inner.index) if d in moved]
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


def _live_words(prog: Program, exe: Execution, hoisted: bool = False) -> int:
    """The most fp32 words a program holds across one statement: every value
    defined before it and used at or after it, at the lanes of its dims (a
    loop's carries live through the loop). An estimate of registers: the
    backend's promotion, replication and spills are its own. `hoisted`:
    every load of a straight-line region (the body, a loop's body) is
    defined at the region's top, as the emitter places loads before compute
    (the register prior's reading: the loads of a body are in flight together)."""
    order: list[Any] = []
    region_start: list[int] = []

    def flat(stmts: list[Any], start: int | None = None) -> None:
        for s in stmts:
            at = len(order)
            order.append(s)
            region_start.append(at if start is None else start)
            if isinstance(s, Loop):
                flat(s.body, at + 1)
            elif isinstance(s, Masked):
                flat(s.body, region_start[at])

    flat(prog.body, 0)
    defined_at: dict[Value, int] = {}
    if hoisted:
        for i, s in enumerate(order):
            if isinstance(s, Load):
                defined_at[s.out] = region_start[i]
    last_use: dict[Value, int] = {}
    for i, s in enumerate(order):
        outs = getattr(s, "out", None)
        outs = (
            outs
            if isinstance(outs, (tuple, list))
            else ([outs] if outs is not None else [])
        )
        for v in list(outs) + list(getattr(s, "iter_args", [])):
            if isinstance(v, Value):
                defined_at.setdefault(v, i)
        if isinstance(s, Loop):
            # a loop's results are defined after its body
            end = i + len(_flatten(s.body))
            for v in s.results:
                if isinstance(v, Value):
                    defined_at.setdefault(v, end)
        used = (
            reads(s) + tuple(getattr(s, "yields", [])) + tuple(getattr(s, "inits", []))
        )
        if isinstance(s, (Load, Store)):
            # a gathered address reads the index value it is bound to
            used += tuple(
                prog.indirect[sym]
                for sym in s.index.free_symbols
                if sym in prog.indirect
            )
        for v in used:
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
    """Statement elements one program issues: each statement that reaches a
    surviving store (loopir.live_statements, the stores the emission drops
    excluded: Triton's DCE), at the lanes of its value's dims, times the
    trips of its enclosing loops."""
    stored = OrderedSet(s.buf.name for s in _flatten(prog.body) if isinstance(s, Store))
    live = live_statements(prog, stored - exe.removed)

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
            if id(s) not in live:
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
    runs fastest; ties to the later axis): along that axis each thread
    holds a vector of up to 16 bytes of contiguous elements and the warp's
    lanes follow, the remaining lanes along the other axes, one element a
    thread there. A family member, not a fact: the compiled layout is the
    fact where the kernel exists (sum_281f's split kernel: 16-byte vectors
    along a 4-wide run, 32 lanes along the rows, coalesced; without the
    vectors the family read it x16)."""
    n = len(exe.axes)
    lane_dims = access.lane_dims if access.lane_dims is not None else access.dims

    def blk(a: int) -> int:
        return exe.blocks.get(exe.axes[a], 1) if exe.axes[a] in lane_dims else 1

    strides = []
    for a, d in enumerate(exe.axes):
        strides.append(
            abs(_address_delta(prog, access.index, d)) if d in lane_dims else 0
        )
    fastest = max(
        range(n),
        key=lambda a: (strides[a] == 1, -strides[a] if strides[a] else -(1 << 60), a),
    )
    spt = [1] * n
    tpw = [1] * n
    block = blk(fastest)
    vec = (
        max(1, min(block, 16 // max(1, access.itemsize)))
        if strides[fastest] == 1
        else 1
    )
    while True:
        tpw = [1] * n
        tpw[fastest] = max(1, min(32, block // vec))
        rest = 32 // tpw[fastest]
        for a in sorted(range(n), key=lambda a: -a):
            if a == fastest or rest == 1:
                continue
            t = max(1, min(rest, blk(a)))
            tpw[a] = t
            rest //= t
        # a warp is 32 threads: when the axes cannot seat them at this
        # vector width, the vector shrinks (a 64-wide fp32 row seats 32
        # threads at 2 elements each, not 16 at 4)
        if rest == 1 or vec == 1:
            break
        vec //= 2
    spt[fastest] = vec
    order = [fastest] + [a for a in sorted(range(n), reverse=True) if a != fastest]
    return Layout(spt, tpw, order)


def _address_delta(prog: Program, expr: sympy.Expr, dim: str) -> int:
    """The address change for one step along a dim (at the origin)."""
    expr = _plain(expr)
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
    by_axis: dict[int, list[Any]] = {}
    uniform = {}
    for ix in prog.indices:
        if ix.dim.name in exe.axes:
            by_axis.setdefault(exe.axes.index(ix.dim.name), []).append(ix)
        else:
            uniform[ix.sym] = 0
    # a gathered address is the data's: its lanes are counted at one sector
    # each (the bound a gather can reach), the index itself read as 0
    gathered = _gathered(prog, access.index)
    for sym in prog.indirect:
        uniform[sym] = 0
    per_instruction, vec = _warp_sectors(
        access.index,
        tuple(uniform),
        tuple(
            (ix.sym, a, ix.divisor, ix.length)
            for a, axis in by_axis.items()
            for ix in axis
        ),
        len(exe.axes),
        tuple(layout.size_per_thread),
        tuple(layout.threads_per_warp),
        tuple(layout.order),
        access.itemsize,
    )
    if gathered:
        per_instruction = float(min(32 * vec, access.lanes))
    # the instructions a program issues: its lanes over a warp's elements
    # per instruction, over the trips
    per_warp = 32 * vec
    warps_needed = -(-access.lanes // per_warp)
    return per_instruction, warps_needed * access.trips


# keyed on everything the walk reads, as `_distinct` is: the index, the symbols
# read as 0, the tensor axes' slots (sym, axis, divisor, length) and the layout
@functools.lru_cache(maxsize=1 << 12)
def _warp_sectors(
    index: sympy.Expr,
    uniform: tuple[sympy.Symbol, ...],
    slots: tuple[tuple[sympy.Symbol, int, Any, Any], ...],
    n: int,
    spt: tuple[int, ...],
    tpw: tuple[int, ...],
    order: tuple[int, ...],
    itemsize: int,
) -> tuple[float, int]:
    """`requested_sectors`' walk: a warp instruction's distinct sectors under
    the layout, and the elements a thread's instruction holds."""
    expr = _plain(index).subs(dict.fromkeys(uniform, 0))
    fn = sympy.lambdify([sym for sym, _, _, _ in slots], expr, modules=_INDEX_FUNCTIONS)

    def address(point: dict[int, int]) -> int:
        vals = [
            (point.get(a, 0) // int(div)) % int(length) for _, a, div, length in slots
        ]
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
                sectors.add(address(point) * itemsize // SECTOR)
        sectors_total += len(sectors)
        instructions += 1
    return sectors_total / max(1, instructions), vec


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


def sum_depth(prog: Program, exe: Execution) -> dict[str, int]:
    """The accumulation depth of a Program's floating sums under an
    execution, per accumulator dtype: the most additions one summand passes
    through. A Fold adds one per trip of the loops that carry it; a Reduce
    adds log2 of the lanes it folds and, over an axis the kernel loops
    without a Loop statement (an Inductor-shaped reduce dim, a chunked grid
    dim), the trips, since every lane adds once a trip. A sum's rounding
    error grows with it. Per kernel: a kernel summing another's partials
    adds its depth to theirs. A record; no decision reads it."""
    acc_dtype = RTYPES["sum"].acc_dtypes
    grid_dims = [g.dim.name for g in prog.grid]
    stmts = _flatten(prog.body)
    explicit = OrderedSet(s.dim.name for s in stmts if isinstance(s, Loop))

    def trips_of(dim: str) -> int:
        extent = exe.chunks.get(dim, exe.extents[dim])
        return -(-extent // max(1, exe.blocks.get(dim, 1)))

    def implicit(dim: str) -> bool:
        if dim in explicit:
            return False
        if dim in grid_dims:
            return dim in exe.chunks
        return exe.blocks.get(dim, exe.extents[dim]) < exe.extents[dim]

    def visit(body: list[Any], depth: dict[Value, int], dtype: torch.dtype) -> None:
        for s in body:
            if isinstance(s, Masked):
                visit(s.body, depth, dtype)
                continue
            if isinstance(s, Loop):
                for arg, init in zip(s.iter_args, s.inits):
                    depth[arg] = depth.get(init, 0)
                visit(s.body, depth, dtype)
                first = [depth.get(y, 0) for y in s.yields]
                # the second trip starts from the first's yields: a value
                # joining the carry is counted once, the step once a trip
                depth.update(zip(s.iter_args, first))
                visit(s.body, depth, dtype)
                steps = trips_of(s.dim.name) - 1
                for res, y, d in zip(s.results, s.yields, first):
                    depth[res] = d + steps * (depth.get(y, 0) - d)
                continue
            d = max((depth.get(v, 0) for v in reads(s)), default=0)
            if (
                isinstance(s, (Fold, Reduce))
                and s.rtype == "sum"
                and acc_dtype(values(s.value)[0].dtype) == dtype
            ):
                if isinstance(s, Fold):
                    d += 1
                else:
                    axes = [a.name for a in s.axes]
                    looped = [trips_of(a) for a in axes if implicit(a)]
                    d += math.prod(looped) if looped else 0
                    d += math.ceil(math.log2(exe.lanes(axes)))
            for v in defs(s):
                depth[v] = d

    out: dict[str, int] = {}
    sums = [s for s in stmts if isinstance(s, (Fold, Reduce)) and s.rtype == "sum"]
    for dtype in OrderedSet(acc_dtype(values(s.value)[0].dtype) for s in sums):
        if not dtype.is_floating_point:
            continue
        depth: dict[Value, int] = {}
        visit(prog.body, depth, dtype)
        out[str(dtype).removeprefix("torch.")] = max(depth.values())
    return out


def aten_sum_depth(inputs: int, outputs: int, sms: int, sm_threads: int) -> int:
    """The accumulation depth of ATen's CUDA `x.view(inputs, outputs).sum(dim=0)`
    over contiguous floating storage, from its launch rule (setReduceConfig
    and ReduceOp in aten/src/ATen/native/cuda/Reduce.cuh): a thread adds its
    values into 4 accumulators and joins them in sequence, a block's threads
    and warps join as trees, and the blocks sharing an output are joined by
    the last one (a thread adds its share in sequence, then the trees
    again). Read from the source, not measured; the output vector width is
    taken from `outputs` alone (ATen also reads the addresses)."""
    fastest = outputs == 1  # the reduced dim is the contiguous one
    vec = 1 if fastest else next(v for v in (4, 2, 1) if outputs % v == 0)
    dim0, dim1 = (inputs, 1) if fastest else (outputs // vec, inputs)
    if fastest and dim0 >= 128:
        dim0 //= 4
    threads = 512 // vec

    def pow2(n: int) -> int:
        return threads if n >= threads else 1 << (n.bit_length() - 1)

    width = min(pow2(dim0), 32)
    height = min(pow2(dim1), threads // width)
    width = min(pow2(dim0), threads // height)
    step_in, step_out = (width, 1) if fastest else (1, width)
    by_warps = -(-inputs // step_in) >= min(16 * height, 256)
    if by_warps:
        step_in *= height
    else:
        step_out *= height
    per_thread = -(-inputs // step_in)
    grid = -(-(outputs // vec) // step_out)
    target = sms * (sm_threads // (width * height))
    blocks = 1
    if by_warps and per_thread >= 256 and grid <= target:
        most, least = -(-per_thread // 16), -(-per_thread // 256)
        blocks = min(max(-(-target // grid), least), most)
        per_thread = -(-inputs // (step_in * blocks))
    joined = (width if fastest else 1) * (height if by_warps else 1)
    trees = joined.bit_length() - 1
    depth = -(-per_thread // 4) + 3 + trees
    if blocks > 1:
        depth += -(-blocks // joined) + trees
    return depth


def finalize_depth_estimate(prog: Program, dev: Device) -> dict[str, int]:
    """The accumulation depth of the wrapper's finalize of a Program's sum
    partials (triton_emit.partial_reduces: `ws.view(parts, numel).sum(dim=0)`,
    ATen's reduce on the device), per workspace dtype and at hint sizes.
    sum_depth counts the kernel only and reads nothing for a form whose sums
    the finalize does (lane partials); a summand passes through both, and
    the two are kept apart. An estimate (aten_sum_depth). A record; no
    decision reads it."""
    from ..virtualized import V

    hint = V.graph.sizevars.optimization_hint
    out: dict[str, int] = {}
    for buf, part in prog.partials.items():
        live = buf not in V.graph.removed_buffers
        if live and part.rtype == "sum" and part.ws.dtype.is_floating_point:
            parts, numel = (int(hint(s)) for s in part.ws.shape)
            key = str(part.ws.dtype).removeprefix("torch.")
            depth = aten_sum_depth(parts, numel, dev.sms, 32 * dev.warp_slots)
            out[key] = max(out.get(key, 0), depth)
    return out


def execution_of(
    prog: Program,
    real: Any,
    config: dict[str, int],
    emitted: OrderedSet[str] | None = None,
) -> Execution:
    """The Execution of a realization under one autotune config: a grid
    dim's lanes are its block (its chunk's rows go to `chunks`), a loop
    dim's its block, a tile dim's its extent; the tensor axes are the
    realization's (tensor_axes); the launch is the grid's extents over
    their blocks or chunks; the stores the emission drops are the graph's
    removed buffers."""
    from ..virtualized import V
    from .realization import tensor_axes

    hint = V.graph.sizevars.optimization_hint
    axes_of = tensor_axes(real)
    looped = OrderedSet(d.name for d in real.looped)
    grid = {g.dim.name: g for g in real.grid}
    extents = {d.name: int(hint(d.extent)) for d in real.dims}
    blocks: dict[str, int] = {}
    chunks: dict[str, int] = {}
    for d in real.dims:
        cfg_block = config.get(f"{d.name.upper()}BLOCK")
        if d.name in grid:
            g = grid[d.name]
            if g.chunk is not None:
                chunks[d.name] = int(hint(g.chunk))
            blocks[d.name] = int(cfg_block) if cfg_block is not None else 1
        elif d.name in looped:
            blocks[d.name] = int(cfg_block) if cfg_block is not None else 1
        else:
            blocks[d.name] = extents[d.name]
        blocks[d.name] = max(1, min(blocks[d.name], extents[d.name]))
    programs = 1
    for name in grid:
        per = chunks.get(name, blocks[name])
        programs *= -(-extents[name] // max(1, per))
    axes = [
        name
        for name, _ in sorted(
            ((n, a) for n, a in axes_of.items() if a is not None), key=lambda t: t[1]
        )
    ]
    # the stores the emission drops: those not among the kernel's own
    # output and in-out arguments when given, else the graph's removed
    # buffers (a workspace store is the partials', always emitted)
    removed = OrderedSet(
        s.buf.name
        for s in _flatten(prog.body)
        if isinstance(s, Store)
        and s.buf.role != "workspace"
        and (
            s.buf.name not in emitted
            if emitted is not None
            else s.buf.name in V.graph.removed_buffers
        )
    )
    return Execution(
        blocks,
        axes,
        extents,
        programs,
        int(config.get("num_warps", 4) or 4),
        chunks,
        removed,
    )


def summary(
    prog: Program, exe: Execution, numels: dict[str, int] | None = None
) -> dict[str, Any]:
    """The facts of a Program under an execution, compact, for the shadow
    record: per buffer the bytes executed, the unique bytes, the sectors
    requested under the contiguity-first layout family, the provenance;
    the loops, the live words, the issue, the unknowns. No price."""
    facts = interpret(prog, exe, numels)
    sectors = total_requested_sectors(prog, exe, facts)
    per_buf: dict[str, dict[str, Any]] = {}
    for acc in facts.accesses:
        d = per_buf.setdefault(
            acc.buf,
            {
                "kind": acc.kind,
                "bytes": 0,
                "unique_bytes": 0,
                "provenance": acc.provenance,
            },
        )
        d["bytes"] += acc.bytes
        d["unique_bytes"] = max(d["unique_bytes"], acc.unique_bytes)
        if acc.provenance != "exact":
            d["provenance"] = acc.provenance
        d["sectors"] = sectors.get(acc.buf, 0.0)
    return {
        "programs": facts.programs,
        "warps": exe.warps,
        "accesses": per_buf,
        "loops": [dataclasses.asdict(lp) for lp in facts.loops],
        "live_words": facts.live_words,
        "issue": facts.issue,
        "sum_depth": sum_depth(prog, exe),
        "unknowns": facts.unknowns,
        "bytes": sum(d["bytes"] for d in per_buf.values()),
        "unique_bytes": sum(d["unique_bytes"] for d in per_buf.values()),
        "sector_bytes": SECTOR * sum(sectors.values()),
    }


__all__ = [
    "AccessFacts",
    "Execution",
    "KernelFacts",
    "Layout",
    "LoopFacts",
    "aten_sum_depth",
    "contiguity_first_layout",
    "execution_of",
    "finalize_depth_estimate",
    "interpret",
    "requested_sectors",
    "sum_depth",
    "summary",
    "total_requested_sectors",
]
