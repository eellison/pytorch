"""The small-domain checker (plan 3w, step 4): a Program's meaning executed
directly on a tiny shape, with nothing of the interpreter's in it. Every
program of the launch, every trip of every loop (a Loop statement's and the
range tree's own over a non-grid dim blocked under its extent), every lane
of the tile: the address each lane's load or store touches, as integers in
plain Python loops; a masked-off lane touches nothing; an indirect symbol
reads a concrete index tensor the test supplies. From the touched
addresses: elements accessed with repeats, distinct elements, and under a
layout the distinct sectors of each warp instruction. The interpreter's
"exact" facts must equal these on shapes small enough to enumerate; its
bounds must bound them.

No term, span, slot, digit or domain appears here: an Index is a function
of a dim's coordinate, (coord // divisor) % length (a piece's offset is in
the address, where the lowering writes it), and a lane is a tuple of
coordinates; that is all.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from typing import Any, TYPE_CHECKING

import sympy

from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv

from .device import SECTOR
from .loopir import Load, Loop, Mask, Masked, Op, Program, Store, Value


if TYPE_CHECKING:
    from .interpret import Execution, Layout


@dataclasses.dataclass
class Touched:
    """One access's touches over the whole kernel."""

    buf: str
    kind: str
    itemsize: int
    addresses: list[int]  # one per executed lane, in execution order
    per_instruction: list[
        list[int]
    ]  # the lanes of each warp instruction, under the layout

    @property
    def executions(self) -> int:
        return len(self.addresses)

    @property
    def unique(self) -> int:
        return len(OrderedSet(self.addresses))

    @property
    def bytes(self) -> int:
        return self.executions * self.itemsize

    @property
    def unique_bytes(self) -> int:
        return self.unique * self.itemsize

    def sectors(self) -> float:
        """Distinct 32-byte sectors per warp instruction, averaged."""
        if not self.per_instruction:
            return 0.0
        total = 0
        for lanes in self.per_instruction:
            total += len(OrderedSet([a * self.itemsize // SECTOR for a in lanes]))
        return total / len(self.per_instruction)


def _coords_of_lane(
    exe: Execution, layout: Layout, lane: int, reg: tuple[int, ...]
) -> dict[str, int]:
    """A warp lane's coordinate along each tensor axis under the layout: the
    lanes spread over threadsPerWarp in the layout's order, each holding
    sizePerThread elements per axis; `reg` picks one of a thread's elements."""
    coord: dict[str, int] = {}
    rem = lane
    for a in layout.order:
        t = layout.threads_per_warp[a]
        coord[exe.axes[a]] = (rem % t) * layout.size_per_thread[a] + reg[a]
        rem //= t
    return coord


def run(
    prog: Program,
    exe: Execution,
    layout_for: Any = None,
    indirect_values: dict[sympy.Symbol, Any] | None = None,
) -> dict[tuple[str, str, int], Touched]:
    """Execute the Program on the tiny shape and return each access's
    touches, keyed by (buffer, kind, the statement's loc). `layout_for(load
    or store)` gives the Layout its warp instructions are read under (None:
    no instruction grouping, sectors unavailable). `indirect_values[sym]` is
    a callable from the lane's coordinates to the gathered index."""
    indirect_values = indirect_values or {}
    grid_dims = [g.dim.name for g in prog.grid]
    out: dict[tuple[str, str, int], Touched] = {}
    explicit = OrderedSet(
        st.dim.name for st in _flat(prog.body) if isinstance(st, Loop)
    )
    implicit = [
        d
        for d in exe.extents
        if d not in grid_dims
        and d not in explicit
        and exe.blocks.get(d, exe.extents[d]) < exe.extents[d]
    ]

    def index_value(ix: Any, coord: int) -> int:
        return (coord // int(ix.divisor)) % int(ix.length)

    def address(expr: sympy.Expr, at: dict[str, int]) -> int:
        env = {}
        for ix in prog.indices:
            env[ix.sym] = index_value(ix, at.get(ix.dim.name, 0))
        for sym, fn in indirect_values.items():
            env[sym] = fn(at)
        v = sympy.sympify(expr.xreplace(env) if env else expr)
        from torch.utils._sympy.functions import FloorDiv, Identity, ModularIndexing

        v = v.replace(lambda e: isinstance(e, Identity), lambda e: e.args[0])
        v = v.replace(
            lambda e: isinstance(e, FloorDiv),
            lambda e: sympy.floor(e.args[0] / e.args[1]),
        )
        v = v.replace(
            lambda e: isinstance(e, ModularIndexing),
            lambda e: sympy.Mod(sympy.floor(e.args[0] / e.args[1]), e.args[2]),
        )
        return int(v)

    def program_origin(pid: int) -> dict[str, int]:
        """The grid coordinate a program starts at along each grid dim."""
        at: dict[str, int] = {}
        rem = pid
        for d in grid_dims:
            per = exe.chunks.get(d, exe.blocks.get(d, 1))
            n = -(-exe.extents[d] // per)
            at[d] = (rem % n) * per
            rem //= n
        return at

    def lane_coords(
        origin: dict[str, int], trip: dict[str, int], lane_tuple: dict[str, int]
    ) -> dict[str, int]:
        at = dict(origin)
        for d, step in trip.items():
            at[d] = at.get(d, 0) + step
        for d, c in lane_tuple.items():
            at[d] = at.get(d, 0) + c
        return at

    def in_extent(at: dict[str, int]) -> bool:
        return all(at.get(d, 0) < exe.extents[d] for d in exe.extents)

    def evaluate(v: Any, at: dict[str, int], values: dict[Value, Any]) -> Any:
        if not isinstance(v, Value):
            return v
        return values.get(v, True)

    def exec_stmts(
        stmts: list[Any],
        origin: dict[str, int],
        trip: dict[str, int],
        pred: Any,
        values: dict[Value, Any],
        enclosing: list[str],
    ) -> None:
        for st in stmts:
            if isinstance(st, Mask):
                values[st.out] = ("mask", st.dim.name)
            elif isinstance(st, Op):
                values[st.out] = ("op", st)
            elif isinstance(st, Loop):
                extent = exe.chunks.get(st.dim.name, exe.extents[st.dim.name])
                block = max(1, exe.blocks.get(st.dim.name, 1))
                for start in range(0, extent, block):
                    exec_stmts(
                        st.body,
                        origin,
                        {**trip, st.dim.name: start},
                        pred,
                        values,
                        enclosing + [st.dim.name],
                    )
            elif isinstance(st, Masked):
                exec_stmts(
                    st.body, origin, trip, ("and", pred, st.pred), values, enclosing
                )
            elif isinstance(st, (Load, Store)):
                if isinstance(st, Store) and st.buf.name in exe.removed:
                    continue
                # the lanes are the moved tensor's elements: a store's value,
                # a load's out; a store also writes every tensor axis its
                # address walks (the emitter keeps those trees active),
                # except a chunked dim the address reads only through its
                # slot (i // chunk: one row per program). The address is
                # read as the emitter reads it, simplified with the indices'
                # ranges, where a graph is live
                moved = [
                    d.name for d in (st.value if isinstance(st, Store) else st.out).dims
                ]
                if isinstance(st, Store):
                    # the address as the emitter reads it: range-simplified
                    # where a graph is live, a gathered index contributing
                    # its value's dims; a constant address takes the mask's
                    try:
                        spanned = [d.name for d in prog.index_dims(st.index)]
                    except Exception:
                        spanned = [
                            ix.dim.name
                            for ix in prog.indices
                            if ix.sym in st.index.free_symbols
                        ] + [
                            d.name
                            for sym, val in prog.indirect.items()
                            if sym in st.index.free_symbols
                            for d in val.dims
                        ]
                    if not spanned and st.mask is not None:
                        spanned = [d.name for d in st.mask.dims]
                    own: dict[str, list[Any]] = {}
                    for ix in prog.indices:
                        own.setdefault(ix.dim.name, []).append(ix.sym)
                    for d in spanned:
                        if d in moved or d not in exe.axes:
                            continue
                        chunk = exe.chunks.get(d)
                        syms = own.get(d, [])
                        slots = [
                            FloorDiv(sym, chunk)
                            for sym in syms
                            if chunk and st.index.has(FloorDiv(sym, chunk))
                        ]
                        if slots and getattr(st.buf, "role", None) in (
                            "workspace",
                            "out",
                        ):
                            # the partial's row: one slot per program, when no
                            # index of the dim (every digit) and no gathered
                            # value spanning it remains beside the slot
                            rest = st.index
                            for slot in slots:
                                rest = rest.subs(slot, sympy.Dummy("slot"))
                            through_gather = any(
                                d in (dd.name for dd in prog.indirect[s2].dims)
                                for s2 in rest.free_symbols
                                if s2 in prog.indirect
                            )
                            if (
                                not any(sym in rest.free_symbols for sym in syms)
                                and not through_gather
                            ):
                                continue
                        moved.append(d)
                key = (
                    st.buf.name,
                    "store" if isinstance(st, Store) else "load",
                    st.loc,
                )
                t = out.setdefault(
                    key,
                    Touched(
                        st.buf.name,
                        key[1],
                        st.buf.dtype.itemsize if st.buf.dtype else 4,
                        [],
                        [],
                    ),
                )
                # the implicit loops of the range trees, outermost first
                implicit_steps = [
                    range(0, exe.extents[d], max(1, exe.blocks.get(d, 1)))
                    for d in implicit
                    if d not in enclosing
                ]
                implicit_dims = [d for d in implicit if d not in enclosing]
                for steps in (
                    itertools.product(*implicit_steps) if implicit_steps else [()]
                ):
                    trip2 = {**trip, **dict(zip(implicit_dims, steps))}
                    layout = layout_for(st) if layout_for else None
                    lanes = _tile_lanes(exe, layout, moved)
                    for warp in lanes:
                        instr: list[int] = []
                        for lane_tuple in warp:
                            at = lane_coords(origin, trip2, lane_tuple)
                            if not in_extent(at) or not _holds(
                                st.mask, pred, at, values, exe, address
                            ):
                                continue
                            addr = address(st.index, at)
                            t.addresses.append(addr)
                            instr.append(addr)
                        if layout is not None and instr:
                            t.per_instruction.append(instr)

    for pid in range(exe.programs):
        exec_stmts(prog.body, program_origin(pid), {}, True, {}, [])
    return out


def _holds(
    mask: Any,
    pred: Any,
    at: dict[str, int],
    values: dict[Value, Any],
    exe: Execution,
    addr: Any,
) -> bool:
    """Whether a lane is active: its range-tree masks (lane < extent along
    the masked dims) and the Masked predicates in force; `addr` evaluates an
    index expression at the lane's coordinates."""
    return _truth(mask, at, values, exe, addr) and _truth(pred, at, values, exe, addr)


def _truth(
    v: Any, at: dict[str, int], values: dict[Value, Any], exe: Execution, addr: Any
) -> bool:
    if v is None or v is True:
        return True
    if isinstance(v, tuple) and v and v[0] == "and":
        return _truth(v[1], at, values, exe, addr) and _truth(
            v[2], at, values, exe, addr
        )
    if isinstance(v, Value):
        d = values.get(v)
        if d is None:
            return True
        if d[0] == "mask":
            return at.get(d[1], 0) < exe.extents[d[1]]
        if d[0] == "op":
            op: Op = d[1]
            if op.name in ("and_", "logical_and"):
                return all(_truth(a, at, values, exe, addr) for a in op.args)
            if op.name in ("or_", "logical_or"):
                return any(_truth(a, at, values, exe, addr) for a in op.args)
            if op.name == "constant":
                return bool(op.args[0])
            if op.name in ("lt", "le", "gt", "ge", "eq", "ne"):
                x, y = (_scalar(a, at, values, addr) for a in op.args)
                return {
                    "lt": x < y,
                    "le": x <= y,
                    "gt": x > y,
                    "ge": x >= y,
                    "eq": x == y,
                    "ne": x != y,
                }[op.name]
        return True
    return bool(v)


def _scalar(v: Any, at: dict[str, int], values: dict[Value, Any], addr: Any) -> Any:
    if isinstance(v, Value):
        d = values.get(v)
        if d and d[0] == "op":
            op: Op = d[1]
            if op.name == "constant":
                return op.args[0]
            if op.name == "index_expr":
                return addr(sympy.sympify(op.args[0]), at)
        return 0
    return v


def _tile_lanes(
    exe: Execution, layout: Layout | None, moved: list[str]
) -> list[list[dict[str, int]]]:
    """The lanes of a tensor over the `moved` axes of the tile, grouped by
    warp instruction under the layout (every coordinate exactly once);
    without a layout, one group of all of them in row-major order."""
    axes = exe.axes
    blocks = [exe.blocks.get(a, 1) if a in moved else 1 for a in axes]
    if layout is None:
        allc = [
            dict(zip(axes, c)) for c in itertools.product(*(range(b) for b in blocks))
        ]
        return [allc]
    n = len(axes)
    spt, tpw = layout.size_per_thread, layout.threads_per_warp
    if math.prod(tpw) != 32:
        raise ValueError(
            f"a warp is 32 threads, the layout seats {math.prod(tpw)}: {layout}"
        )
    fast = layout.order[0]
    # a warp covers spt x tpw along each axis; warps tile the block. A
    # thread's elements along the fastest axis go in one instruction (the
    # layout's vector); its elements along the other axes are instructions
    # of their own
    cover = [spt[a] * tpw[a] for a in range(n)]
    reps = [-(-blocks[a] // max(1, cover[a])) for a in range(n)]
    groups: list[list[dict[str, int]]] = []
    for base in itertools.product(*(range(r) for r in reps)):
        for reg in itertools.product(
            *(range(spt[a]) if a != fast else range(1) for a in range(n))
        ):
            lanes = []
            for lane in range(32):
                for v in range(spt[fast]):
                    reg_v = tuple(v if a == fast else reg[a] for a in range(n))
                    c = _coords_of_lane(exe, layout, lane, reg_v)
                    full = {axes[a]: base[a] * cover[a] + c[axes[a]] for a in range(n)}
                    if all(full[axes[a]] < blocks[a] for a in range(n)):
                        lanes.append(full)
            if lanes:
                groups.append(lanes)
    return groups


def _flat(stmts: list[Any]) -> list[Any]:
    out: list[Any] = []
    for s in stmts:
        out.append(s)
        if isinstance(s, (Loop, Masked)):
            out.extend(_flat(s.body))
    return out


__all__ = ["Touched", "run"]
