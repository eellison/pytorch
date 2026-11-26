"""Transient per-kernel loop form the schedule tree lowers to.

A Program is a signature (ordered params), dims and a statement list.
Structure (grid dims, tile dims, scf.for-like sequential loops with explicit
iter args / yields / results, tile reductions) is explicit; elementwise math
stays opaque (`Op` = one ops-handler call), so a backend emitter hands it to
its existing ops handler unchanged. Masks are ordinary i1 Values: a Load or
Store names the predicate it runs under (None = every lane), and nothing is
masked implicitly. Nothing here names a backend: block names and program ids
are the emitter's business.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from typing import Any, TYPE_CHECKING

import sympy

import torch
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.symbol import symbol_is_type, SymT


if TYPE_CHECKING:
    from ..sizevars import SizeVarAllocator


@dataclasses.dataclass(eq=False)
class Dim:
    name: str
    extent: sympy.Expr
    kind: str  # 'grid' | 'seq' | 'tile'
    blocked: bool = True  # False: one element per program (scalar grid dim)
    axis: int | None = None  # tensor axis; None = scalar
    bounds: list[sympy.Expr] = dataclasses.field(
        default_factory=list
    )  # extra predicates
    contiguous: bool = False  # stride-1 dim of some access (coalescing hint)

    def __post_init__(self) -> None:
        self.extent = sympy.sympify(self.extent)

    def __repr__(self) -> str:
        return f"{self.name}[{self.extent}]"


@dataclasses.dataclass(eq=False)
class Index:
    """A loop index carved out of a dim: ((dim // divisor) % length) + offset.
    Indices are the symbols the program's index expressions are written in;
    several indices can share one dim (Inductor's x0 = xindex % 128,
    x1 = xindex // 128). `offset` is a per-slot constant for a sub-range (a
    peeled tail, a phase's slice); which block the dim's index visits at
    counter k is the Loop's map, not the slot's."""

    name: str
    dim: Dim
    divisor: sympy.Expr = sympy.S.One
    length: sympy.Expr | None = None  # None: the whole dim
    offset: sympy.Expr = sympy.S.Zero

    def __post_init__(self) -> None:
        self.divisor = sympy.sympify(self.divisor)
        self.length = (
            self.dim.extent if self.length is None else sympy.sympify(self.length)
        )
        self.offset = sympy.sympify(self.offset)
        self.sym = sympy.Symbol(f"i_{self.name}", integer=True, nonnegative=True)

    def __repr__(self) -> str:
        if self.divisor == 1 and self.length == self.dim.extent:
            s = f"{self.name}={self.dim.name}"
        else:
            s = f"{self.name}=({self.dim.name}//{self.divisor})%{self.length}"
        return s if self.offset == 0 else f"{s}+{self.offset}"


@dataclasses.dataclass(eq=False)
class Param:
    name: str
    role: str  # 'in' | 'out' | 'inout' | 'workspace' | 'size'  # codespell:ignore inout
    dtype: torch.dtype | None = None  # None for size params
    shape: list[sympy.Expr] = dataclasses.field(default_factory=list)
    stride: list[sympy.Expr] | None = None  # None: contiguous or unknown
    sym: sympy.Symbol | None = None  # size params: the symbol the body uses
    storage: str | None = None  # the graph buffer this param's storage is (mutation)

    def __repr__(self) -> str:
        return self.name

    def describe(self) -> str:
        if self.role == "size":
            return f"size {self.name}"
        s = f"{self.role} {self.name}: {self.dtype}{list(self.shape)}"
        return s if self.stride is None else f"{s} stride {list(self.stride)}"


@dataclasses.dataclass(eq=False)
class Value:
    """An SSA value: its dtype and the dims it varies along (its span). Both
    are set by the lowering; verify() checks every use against them."""

    id: int
    dtype: torch.dtype | None = None
    dims: tuple[Dim, ...] = ()
    # computed from indices and constants alone (record-time provenance): a
    # random stream offset must be such a value, never data
    index_derived: bool = False
    # Inductor's range for the value (ValueRanges; None = unknown): the
    # entry of the recording member's body in its BoundVars table, what
    # CSEProxy._bound_variable reads, so indirect_indexing's wrap-negative
    # select and bounds assert follow Inductor's own data. The claim holds on
    # the active lanes of `bounds_src`'s domain (a masked-off lane may hold
    # any value, as in Inductor); a value two members share carries the
    # intersection
    bounds: Any = None
    bounds_src: str | None = None

    def __repr__(self) -> str:
        return f"%{self.id}"


def values(x: Any) -> tuple[Value, ...]:
    """The Values of a scalar-or-tuple statement operand."""
    return tuple(x) if isinstance(x, (tuple, list)) else (x,)


@dataclasses.dataclass(eq=False)
class Op:
    name: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    out: Value


@dataclasses.dataclass(eq=False)
class Load:  # masked-off lanes do not access memory and read `other`
    buf: Param
    index: sympy.Expr
    # the range-tree masks of the dims the address spans (TritonKernel's
    # mask_vars); the ops.masked predicate in force is the enclosing Masked's,
    # and the lanes touched are both: lanes(mask, pred)
    mask: Value | None
    other: Any
    out: Value
    in_reduction: bool = True  # issued inside a reduction's iteration space
    # a repeated ops.load of a buffer stored in this kernel: `out` is the
    # value the first read defined (record-time CSE keeps one value), the
    # statement stands for the read itself, which TritonKernel spells as a
    # read-after-write barrier and a tl.load its text CSE then drops
    again: bool = False


@dataclasses.dataclass(eq=False)
class Store:
    buf: Param
    index: sympy.Expr
    value: Value
    mask: Value | None
    mode: Any = None
    reduction: bool = False  # a reduction node's own store (ops.store_reduction)
    # issued inside a reduction's iteration space: the store's address sees
    # every range tree (TritonKernel.inside_reduction), else the grid trees
    in_reduction: bool = True
    # record position (Program.tick, the clock Value ids come from): a Store
    # defines no Value, and the order statements spell their addresses in
    # names the kernel's size arguments
    seq: int = -1


@dataclasses.dataclass(eq=False)
class Masked:
    """ops.masked's scope (TritonKernel's `_load_mask`): `body` runs under
    `pred`, the conjunction of the body's own mask with the enclosing
    predicate, recorded ahead of the statement new mask first (mask_loads).
    A Load in the body touches lanes(mask, pred). `result` is the body's
    value: on the direct path (`direct`: every output of the body is a raw
    load of a buffer the kernel does not produce) a Load carrying `other`;
    else the body's loads keep the default `other` and the enclosing region
    selects where(pred, result, full(other)) right after. A value made in
    the body is visible later only as `result` or inside another Masked body
    under the same `pred` (TritonKernel's CSE is keyed by the mask's name);
    no Loop opens inside a Masked body and no Masked sits in a preamble."""

    pred: Value
    other: Any
    body: list[Any] = dataclasses.field(default_factory=list)
    result: Value | None = None
    direct: bool = False


def lanes(mask: Value | None, pred: Value | None) -> tuple[Value, ...]:
    """The predicates a memory op runs under: its own range-tree mask and the
    ops.masked predicate in force; every lane rule takes both."""
    return tuple(v for v in (mask, pred) if v is not None)


@dataclasses.dataclass(eq=False)
class Mask:
    """i1 tile: the lanes of `dim` inside its extent (its tail predicate).
    `pred` is the relation the lanes satisfy, over the symbol named after the
    dim (the dim's own index), for passes that reason about masks."""

    dim: Dim
    out: Value
    pred: Any = None


@dataclasses.dataclass(eq=False)
class Splat:
    """A constant tile spanning `dims` (size 1 on the others). `value`, `dtype`
    and `out` are tuples for a tuple accumulator (one per component)."""

    value: Any
    dtype: Any
    dims: list[Dim]
    out: Any


@dataclasses.dataclass(eq=False)
class Reduce:
    """Cross-lane combine over `axes`, every lane; `axes` is a subset of the
    value's dims and the result keeps the others (size 1 on the reduced
    axes). `value`, `dtype` and `out` are tuples for a tuple rtype."""

    rtype: str
    dtype: Any
    value: Any
    axes: list[Dim]
    out: Any


@dataclasses.dataclass(eq=False)
class Fold:
    """Lane-wise out = combine_rtype(acc, value) on the lanes of `mask`, acc
    elsewhere. `acc`, `value` and `out` are tuples for a tuple rtype."""

    rtype: str
    acc: Any
    value: Any
    out: Any
    mask: Value | None = None


@dataclasses.dataclass(eq=False)
class Loop:
    """loop dim iter(%arg = %init, ...) -> %result, ...: body ends with
    yield; results are defined after the loop. The counter ascends over
    [lo, hi) by step (scf.for); bounds default to the dim's whole extent
    stepped by the emitter's block. Which block the dim's index visits at
    counter k is `map` = (coef, base): index = base + coef*k + lane, default
    (1, 0). A reversed loop is (-1, base) with base ceil-aligned,
    step*ceil((hi-lo)/step) - step, so the partial block comes first and the
    one-sided `index < hi` mask covers it. The rewrite that sets a map owns
    the legality check for the carries it reorders; verify() is silent on
    order."""

    dim: Dim
    iter_args: list[Value] = dataclasses.field(default_factory=list)
    inits: list[Value] = dataclasses.field(default_factory=list)
    body: list[Any] = dataclasses.field(default_factory=list)
    yields: list[Value] = dataclasses.field(default_factory=list)
    results: list[Value] = dataclasses.field(default_factory=list)
    lo: sympy.Expr = sympy.S.Zero
    hi: sympy.Expr | None = None  # None: the dim's extent
    step: sympy.Expr | None = None  # None: the emitter's block for the dim
    map: tuple[int, sympy.Expr] = (1, sympy.S.Zero)  # (coef in {+1, -1}, base)
    stages: int | None = None  # pipelining depth; None: the backend's rule
    # statements anchored ahead of this loop by the lowering (loads hoisted
    # out of the body, the accumulator splats, mask conjunctions), in record
    # order: TritonKernel writes these to its body at encounter time while
    # walking the loop's section, after the preceding section's flush
    preamble: list[Any] = dataclasses.field(default_factory=list)

    def __post_init__(self) -> None:
        if self.map[0] not in (1, -1):
            raise ValueError(f"Loop map coef must be +1 or -1, got {self.map[0]}")

    def bounds(self) -> tuple[sympy.Expr, sympy.Expr]:
        hi = self.dim.extent if self.hi is None else self.hi
        return sympy.sympify(self.lo), sympy.sympify(hi)

    def has_tail(self, sv: SizeVarAllocator, step: sympy.Expr | None = None) -> bool:
        """Lanes past the trip count exist in some iteration: derived, never
        stored, and conservative: an unknown or unprovable step counts as
        tailed. The emitter's constant-mask rule is the same test."""
        step = self.step if step is None else step
        if step is None:
            return True
        lo, hi = self.bounds()
        return not sv.statically_known_multiple_of(hi - lo, step)


@dataclasses.dataclass(frozen=True)
class RType:
    arity: int
    commutative: bool  # order of combination is free (up to float rounding)
    acc_dtypes: Any  # (src dtype) -> accumulator dtype(s)
    # loop-carried components when more than the outputs (an argreduce
    # carries (value, index) and outputs one of them)
    carry: int = 0

    def identity(self, dtype: torch.dtype) -> Any:
        from ..ir import Reduction

        return Reduction.default_accumulator(self.name, dtype)

    name: str = ""

    def ncarry(self) -> int:
        return self.carry or self.arity


def _acc_upcast(dtype: torch.dtype) -> torch.dtype:
    """The accumulator dtype of a reduction over `dtype`: Inductor's default
    Triton policy (upcast_acc_dtype), stated here without a backend query."""
    if dtype.is_floating_point and dtype.itemsize <= 2:
        return torch.float32
    if not dtype.is_floating_point and not dtype.is_complex and dtype != torch.bool:
        if dtype.is_signed and dtype.itemsize <= 4:
            return torch.int32
    return dtype


def _value_index(dtype: torch.dtype) -> tuple[torch.dtype, torch.dtype]:
    return _acc_upcast(dtype), torch.int64


def _welford(dtype: torch.dtype) -> tuple[torch.dtype, ...]:
    return (_acc_upcast(dtype),) * 3


def _softmax(dtype: torch.dtype) -> tuple[torch.dtype, ...]:
    return (_acc_upcast(dtype),) * 2


def _rtype(
    name: str, arity: int, commutative: bool, acc_dtypes: Any, carry: int = 0
) -> RType:
    return RType(arity, commutative, acc_dtypes, carry, name)


# rtype -> arity, commutativity, accumulator dtype rule; identities come from
# ir.Reduction.default_accumulator (a unit test pins the arities against it)
RTYPES: dict[str, RType] = {
    "sum": _rtype("sum", 1, True, _acc_upcast),
    "prod": _rtype("prod", 1, True, _acc_upcast),
    "dot": _rtype("dot", 1, True, _acc_upcast),
    "xor_sum": _rtype("xor_sum", 1, True, _acc_upcast),
    "any": _rtype("any", 1, True, lambda d: torch.bool),
    "max": _rtype("max", 1, True, _acc_upcast),
    "min": _rtype("min", 1, True, _acc_upcast),
    "fmax": _rtype("fmax", 1, True, _acc_upcast),
    # the lower index wins a tie: the combine is not commutative
    "argmax": _rtype("argmax", 1, False, lambda d: torch.int64, carry=2),
    "argmin": _rtype("argmin", 1, False, lambda d: torch.int64, carry=2),
    "argmax_value": _rtype("argmax_value", 1, False, _acc_upcast, carry=2),
    "argmin_value": _rtype("argmin_value", 1, False, _acc_upcast, carry=2),
    "argmax_with_value": _rtype("argmax_with_value", 2, False, _value_index),
    "argmin_with_value": _rtype("argmin_with_value", 2, False, _value_index),
    "welford_reduce": _rtype("welford_reduce", 3, True, _welford),
    "welford_combine": _rtype("welford_combine", 3, True, _welford),
    "online_softmax_reduce": _rtype("online_softmax_reduce", 2, True, _softmax),
}


@dataclasses.dataclass(eq=False)
class Partial:  # split reduction: `ws` holds one slice per program along the split grid dim
    buf: str  # the buffer the finalize writes
    src: str  # the member's own output buffer (== buf unless renamed)
    ws: Param  # workspace param, shape [parts, numel]
    rtype: str
    dtype: torch.dtype


@dataclasses.dataclass(eq=False)
class Program:
    name: str
    dims: list[Dim]
    params: list[Param] = dataclasses.field(default_factory=list)
    indices: list[Index] = dataclasses.field(default_factory=list)
    body: list[Any] = dataclasses.field(default_factory=list)
    partials: dict[str, Partial] = dataclasses.field(default_factory=dict)
    # kernel-local buffers read back from a sibling region: stored after all
    materialized: OrderedSet[str] = dataclasses.field(default_factory=OrderedSet)
    n_reductions: int = 0  # ops.reduction calls (TritonKernel.num_reduction)
    # data-dependent index symbols (SymT.INDIRECT, from the body) and the
    # indirect_indexing Op value each is bound to; a Load index may mention
    # them, a Store index may not (gathered writes decline)
    indirect: dict[sympy.Symbol, Value] = dataclasses.field(default_factory=dict)
    _n: int = 0

    def tick(self) -> int:
        """The record clock: Value ids, and a Store's `seq`."""
        self._n += 1
        return self._n

    def value(self) -> Value:
        return Value(self.tick())

    @property
    def grid(self) -> list[Dim]:
        return [d for d in self.dims if d.kind == "grid"]

    def index_dims(self, expr: sympy.Expr, indirect: bool = True) -> list[Dim]:
        """Dims of the indices an expression uses, in program dim order; an
        indirect symbol contributes the dims of the value it is bound to
        (`indirect=False`: the index symbols' dims alone, TritonKernel's view
        of an address when it picks the range-tree masks of a predicated
        load). The expression is read after simplification with the indices'
        ranges, as TritonKernel reads an address: a node var split into atoms
        leaves terms such as `i_l0 // 16` with i_l0 < 16 that name a dim the
        address does not span (its mask would be one Inductor does not
        write); the spelling the kernel records and emits is left as is."""
        from ..virtualized import V

        ranges = {i.sym: i.length for i in self.indices}
        if expr.free_symbols & OrderedSet(ranges):
            expr = V.graph.sizevars.simplify_with_ranges(expr, ranges)
        syms = expr.free_symbols
        used = OrderedSet(i.dim for i in self.indices if i.sym in syms)
        if indirect:
            for sym in syms:
                v = self.indirect.get(sym)
                if v is not None:
                    used.update(v.dims)
        return [d for d in self.dims if d in used]

    def __str__(self) -> str:
        lines = [f"program {self.name} grid {self.grid} dims {self.dims}"]
        if any(repr(i) != f"{i.name}={i.dim.name}" for i in self.indices):
            lines.append(f"  indices {self.indices}")
        lines += [f"  {p.describe()}" for p in self.params]
        for d in self.dims:
            for b in d.bounds:
                lines.append(f"  bound {d}: {b}")
        _print(self.body, lines, 1)
        return "\n".join(lines)


def uses(stmts: list[Any]) -> Counter[Value]:
    """How many times each Value is read in `stmts` (nested regions included)."""

    def walk(x: Any) -> Any:
        if isinstance(x, Value):
            yield x
        elif isinstance(x, (tuple, list)):
            for y in x:
                yield from walk(y)

    n: Counter[Value] = Counter()
    for s in stmts:
        if isinstance(s, Op):
            n.update(walk((s.args, tuple(s.kwargs.values()))))
        elif isinstance(s, (Load, Store)):
            n.update(walk([s.mask] + ([s.value] if isinstance(s, Store) else [])))
        elif isinstance(s, Reduce):
            n.update(values(s.value))
        elif isinstance(s, Fold):
            n.update(values(s.acc) + values(s.value))
            if s.mask is not None:
                n[s.mask] += 1
        elif isinstance(s, Loop):
            n += uses(s.preamble)
            n.update(s.inits)
            n += uses(s.body)
            n.update(s.yields)
        elif isinstance(s, Masked):
            n[s.pred] += 1
            n += uses(s.body)
    return n


def verify(prog: Program, sv: SizeVarAllocator | None = None) -> list[str]:
    """The IR's rules as checks; returns the violations (empty when sound).
    Every use after its def along the region chain; Loop arities and carry
    dims equal across inits / iter args / yields; Reduce axes inside the
    value's dims; masks are i1; tail-guarded yields when the loop has a
    tail (with `sv`); a Mask of a loop dim inside that loop; and the segment
    rule: a region is cut into segments at each Loop, and an op made in
    segment k is not used in segment k+1 (Inductor invalidates its CSE when
    a loop closes), except loads (its outside_loop_vars), masks and values
    computed from indices and constants alone (range-tree names). Masked:
    a value made in the body is used later only while its predicate is in
    force (the body, a body nested in it, a later body under the same
    predicate) or once it is the result of a Masked under that predicate; the direct path's result is a Load carrying `other`
    and a where-path body's loads keep the default; no Loop inside, none
    in a preamble."""
    problems: list[str] = []
    defined: OrderedSet[Value] = OrderedSet()
    load_of: dict[Value, Load] = {}  # load value -> its statement
    scoped: dict[Value, Value] = {}  # value made in a Masked body -> its pred
    # storage -> (buffer stored to it, its index, scattered), first store in
    # program order; `scattered`: a gathered address or a store mode, after
    # which the storage may not be loaded at all nor stored again
    stored: dict[str, tuple[str, sympy.Expr, bool]] = {}
    loaded: OrderedSet[str] = OrderedSet()  # storages loaded so far
    # storages stored inside a loop that has closed: complete for the
    # program's domain, readable at any index after it
    completed: OrderedSet[str] = OrderedSet()
    stored_in: list[OrderedSet[str]] = []  # per open loop, the storages it stores
    escaped: OrderedSet[Value] = OrderedSet()  # made inside a loop that has ended
    made: dict[Value, tuple[int, int]] = {}  # value -> (id(stmts), segment)
    crossing: OrderedSet[Value] = OrderedSet()  # may be used in a later segment

    def defs(s: Any) -> tuple[Value, ...]:
        if isinstance(s, (Op, Load, Mask)):
            return (s.out,)
        if isinstance(s, (Splat, Reduce, Fold)):
            return values(s.out)
        if isinstance(s, Loop):
            return tuple(s.results)
        return ()

    segs: dict[int, int] = {}  # id(stmts) -> segment being walked

    pred_stack: list[Value | None] = [None]  # the ops.masked predicate in force

    def check_use(v: Any, where: str) -> None:
        if isinstance(v, Value) and v not in defined:
            problems.append(f"{where}: {v} used before its definition")
        elif isinstance(v, Value) and v in scoped and scoped[v] not in pred_stack:
            problems.append(f"{where}: {v} is used outside its masked scope")
        elif isinstance(v, Value) and v in escaped and v not in crossing:
            problems.append(f"{where}: {v} is used after the loop that made it")
        elif isinstance(v, Value) and v in made and v not in crossing:
            sid, k = made[v]
            if sid in segs and segs[sid] != k:
                problems.append(
                    f"{where}: {v} made in segment {k} is used in segment {segs[sid]}"
                )

    def dims_of(v: Value) -> tuple[Dim, ...]:
        return tuple(v.dims)

    def walk(stmts: list[Any], loops: list[Loop], preamble: bool = False) -> None:
        sid = id(stmts)
        segs[sid] = 0
        for s in stmts:
            if isinstance(s, Masked):
                check_use(s.pred, "masked")
                if s.pred.dtype not in (None, torch.bool):
                    problems.append(f"masked {s.pred}: predicate is {s.pred.dtype}")
                if preamble:
                    problems.append(f"masked {s.pred}: inside a loop preamble")
                if any(isinstance(b, Loop) for b in s.body):
                    problems.append(f"masked {s.pred}: a loop opens inside")
                before = OrderedSet(made)
                pred_stack.append(s.pred)
                walk(s.body, loops)
                pred_stack.pop()
                if s.result not in defined:
                    problems.append(f"masked {s.pred}: result {s.result} undefined")
                for v in made:
                    if v not in before and v is not s.result:
                        scoped[v] = s.pred
                # the result escapes, a value of an earlier body under the
                # same predicate included (TritonKernel.masked returns the
                # CSE hit)
                if scoped.get(s.result) is s.pred:
                    del scoped[s.result]
                ld = load_of.get(s.result)
                for b in s.body:
                    if isinstance(b, Load) and not b.again and not s.direct:
                        if b.other != _default_other(b):
                            problems.append(
                                f"masked {s.pred}: where-path load {b.out} carries other={b.other}"
                            )
                if s.direct and (
                    ld is None or ld.other != (s.other or _default_other(ld))
                ):
                    problems.append(
                        f"masked {s.pred}: direct result {s.result} is not a load of other={s.other}"
                    )
                continue
            if isinstance(s, Op):
                for a in s.args:
                    check_use(a, s.name)
                if s.name == "check_bounds":
                    # the checked address, like a Load's: its indirect symbols
                    # bound and defined where the Op sits
                    for sym in s.kwargs["expr"].free_symbols:
                        if symbol_is_type(sym, SymT.INDIRECT):
                            v = prog.indirect.get(sym)
                            if v is None:
                                problems.append(
                                    f"check_bounds: unbound indirect symbol {sym}"
                                )
                            elif v not in defined:
                                problems.append(
                                    f"check_bounds: indirect {sym} used before {v}"
                                )
                vals = [a for a in s.args if isinstance(a, Value)]
                if all(a in crossing for a in vals):
                    crossing.add(s.out)  # computed from indices and constants
                if s.name == "load_seed":
                    buf = s.args[0]
                    if isinstance(buf, Param) and buf.role != "in":
                        problems.append(
                            f"load_seed: {buf.name} is stored in the program"
                        )
                elif s.name in ("rand", "randn", "randint64"):
                    ndim = sum(d.axis is not None for d in prog.dims)
                    if s.kwargs.get("ndim") != ndim:
                        problems.append(
                            f"{s.name} {s.out}: ndim {s.kwargs.get('ndim')} != program's {ndim}"
                        )
                    off = s.args[1]
                    if not (isinstance(off, Value) and off.index_derived):
                        problems.append(
                            f"{s.name} {s.out}: offset {off} is not index-derived"
                        )
            elif isinstance(s, Mask):
                crossing.add(s.out)
                if s.dim.kind == "seq" and not any(lp.dim is s.dim for lp in loops):
                    problems.append(f"mask {s.out}: loop dim {s.dim} outside its loop")
            elif isinstance(s, Load):
                st = s.buf.storage or s.buf.name
                loaded.add(st)
                if s.again and s.out not in defined:
                    problems.append(f"load {s.out}: repeated read before the first")
                if st in stored:
                    # the one legal read after a write: a kernel-local buffer
                    # stored in an earlier loop and read back at the index it
                    # was stored at (TritonKernel's invalidated store cache)
                    wname, windex, scattered = stored[st]
                    reload = (
                        not scattered
                        and wname == s.buf.name
                        and s.buf.name in prog.materialized
                        and (st in completed or sympy.expand(windex - s.index) == 0)
                    )
                    if not reload:
                        problems.append(
                            f"load {s.out}: {s.buf.name} read after {wname} overwrote its storage {st}"
                        )
                for sym in s.index.free_symbols:
                    if symbol_is_type(sym, SymT.INDIRECT):
                        v = prog.indirect.get(sym)
                        if v is None:
                            problems.append(
                                f"load {s.out}: unbound indirect symbol {sym}"
                            )
                        elif v not in defined:
                            problems.append(
                                f"load {s.out}: indirect {sym} used before {v}"
                            )
                crossing.add(s.out)  # issued outside a loop it survives the loop
                load_of.setdefault(s.out, s)
                for m in lanes(s.mask, pred_stack[-1]):
                    check_use(m, f"load {s.buf}")
                    if m.dtype not in (None, torch.bool):
                        problems.append(f"load {s.buf}: mask {m} is {m.dtype}")
            elif isinstance(s, Store):
                st = s.buf.storage or s.buf.name
                gathered = any(
                    symbol_is_type(x, SymT.INDIRECT) for x in s.index.free_symbols
                )
                scattered = gathered or s.mode is not None
                if s.mode not in (None, "atomic_add"):
                    problems.append(f"store {s.buf.name}: mode {s.mode}")
                for sym in s.index.free_symbols:
                    if (
                        symbol_is_type(sym, SymT.INDIRECT)
                        and prog.indirect.get(sym) not in defined
                    ):
                        problems.append(
                            f"store {s.buf.name}: unbound indirect symbol {sym}"
                        )
                # a scattered storage is never loaded and stored exactly once
                if scattered and st in loaded:
                    problems.append(
                        f"store {s.buf.name}: scatter into {st}, which the program loads"
                    )
                if st in stored and (scattered or stored[st][2]):
                    problems.append(
                        f"store {s.buf.name}: {st} stored again after a scatter"
                    )
                stored.setdefault(st, (s.buf.name, s.index, scattered))
                for open_loop in stored_in:
                    open_loop.add(st)
                if not loops:
                    crossing.add(s.value)  # TritonKernel.store's outside_loop_vars
                check_use(s.value, f"store {s.buf}")
                check_use(s.mask, f"store {s.buf}")
            elif isinstance(s, Splat):
                if len(values(s.out)) != len(values(s.value)):
                    problems.append(f"splat {s.out}: {len(values(s.value))} values")
            elif isinstance(s, Reduce):
                for v in values(s.value):
                    check_use(v, f"{s.rtype}")
                    missing = [d for d in s.axes if v.dims and d not in v.dims]
                    if missing:
                        problems.append(f"{s.rtype} {s.out}: axes {missing} not in {v}")
                rt = RTYPES.get(s.rtype)
                if rt is not None and len(values(s.out)) != rt.arity:
                    problems.append(f"{s.rtype} {s.out}: arity {rt.arity}")
                if s.rtype == "any" and s.out.dtype not in (None, torch.bool):
                    problems.append(f"any {s.out}: dtype {s.out.dtype}")
                # a reduction's result outlives every later loop
                # (TritonKernel.reduction's outside_loop_vars)
                crossing.update(values(s.out))
            elif isinstance(s, Fold):
                for v in values(s.acc) + values(s.value):
                    check_use(v, f"fold {s.rtype}")
                check_use(s.mask, f"fold {s.rtype}")
                rt = RTYPES.get(s.rtype)
                if rt is not None and len(values(s.out)) != rt.ncarry():
                    problems.append(f"fold {s.rtype} {s.out}: arity {rt.ncarry()}")
            elif isinstance(s, Loop):
                walk(s.preamble, loops, True)  # defined ahead of the loop, outside it
                n = len(s.iter_args)
                if not (len(s.inits) == len(s.yields) == len(s.results) == n):
                    problems.append(f"loop {s.dim}: carry arity mismatch")
                for i, init in zip(s.iter_args, s.inits):
                    check_use(init, f"loop {s.dim} init")
                    if i.dims and init.dims and dims_of(i) != dims_of(init):
                        problems.append(f"loop {s.dim}: {i} dims != init {init} dims")
                folds = {values(f.out)[0]: f for f in s.body if isinstance(f, Fold)}
                defined.update(s.iter_args)
                before = OrderedSet(made)
                stored_in.append(OrderedSet())
                walk(s.body, loops + [s])
                completed.update(stored_in.pop())
                yields = OrderedSet(s.yields)
                escaped.update(v for v in made if v not in before and v not in yields)
                segs[sid] += 1
                crossing.update(s.results)
                for i, y in zip(s.iter_args, s.yields):
                    check_use(y, f"loop {s.dim} yield")
                    if i.dims and y.dims and dims_of(i) != dims_of(y):
                        problems.append(f"loop {s.dim}: yield {y} dims != {i} dims")
                    if sv is not None and s.has_tail(sv) and s.dim in y.dims:
                        f = folds.get(y)
                        if f is None or f.mask is None:
                            problems.append(f"loop {s.dim}: {y} has no tail guard")
            defined.update(defs(s))
            for v in defs(s):
                made[v] = (sid, segs[sid])
        del segs[sid]

    walk(prog.body, [])
    return problems


def _default_other(ld: Load) -> Any:
    """The `other` a load spells with no ops.masked value: TritonKernel.load's."""
    dt = ld.buf.dtype
    return 0.0 if dt is not None and dt.is_floating_point else 0


def _outs(x: Any) -> str:
    return ", ".join(map(str, values(x)))


def _print(stmts: list[Any], lines: list[str], depth: int) -> None:
    pad = "  " * depth
    for s in stmts:
        if isinstance(s, Loop):
            iters = ", ".join(f"{a} = {i}" for a, i in zip(s.iter_args, s.inits))
            res = ", ".join(map(str, s.results))
            rng = ""
            if s.lo != 0 or s.hi is not None or s.step is not None:
                lo, hi = s.bounds()
                rng = f" [{lo}, {hi}) step {s.step}"
            if s.map != (1, 0):
                rng += f" map {s.map}"
            if s.preamble:
                lines.append(f"{pad}preamble of loop {s.dim}:")
                _print(s.preamble, lines, depth + 1)
            lines.append(f"{pad}loop {s.dim}{rng} iter({iters}) -> {res}:")
            _print(s.body, lines, depth + 1)
            lines.append(f"{pad}  yield {', '.join(map(str, s.yields))}")
        elif isinstance(s, Masked):
            d = " direct" if s.direct else ""
            lines.append(f"{pad}masked {s.pred} other={s.other}{d} -> {s.result}:")
            _print(s.body, lines, depth + 1)
        elif isinstance(s, Op):
            b = "" if s.out.bounds is None else f"  # in {s.out.bounds}"
            args = [str(a) for a in s.args]
            if not args:  # an effect op: its data is in the kwargs
                args = [f"{k}={v}" for k, v in s.kwargs.items()]
            lines.append(f"{pad}{s.out} = {s.name}({', '.join(args)}){b}")
        elif isinstance(s, Load):
            m = "" if s.mask is None else f", mask={s.mask}, other={s.other}"
            again = " (again)" if s.again else ""
            lines.append(f"{pad}{s.out} = load {s.buf}[{s.index}]{m}{again}")
        elif isinstance(s, Store):
            m = "" if s.mask is None else f", mask={s.mask}"
            lines.append(f"{pad}store {s.buf}[{s.index}] = {s.value}{m}")
        elif isinstance(s, Mask):
            lines.append(f"{pad}{s.out} = mask {s.dim}")
        elif isinstance(s, Splat):
            o = _outs(s.out)
            lines.append(f"{pad}{o} = splat({s.value}, {s.dtype}, dims {s.dims})")
        elif isinstance(s, Reduce):
            o, v = _outs(s.out), _outs(s.value)
            lines.append(f"{pad}{o} = {s.rtype}({v}, tile axes {s.axes})")
        elif isinstance(s, Fold):
            m = "" if s.mask is None else f", mask={s.mask}"
            o, a, v = _outs(s.out), _outs(s.acc), _outs(s.value)
            lines.append(f"{pad}{o} = fold {s.rtype}({a}, {v}{m})")


__all__ = [
    "RTYPES",
    "Dim",
    "Fold",
    "Index",
    "Load",
    "Loop",
    "Mask",
    "Masked",
    "Op",
    "Param",
    "Partial",
    "Program",
    "Reduce",
    "Splat",
    "Store",
    "Value",
    "lanes",
    "uses",
    "values",
    "verify",
]
