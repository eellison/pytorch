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
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.symbol import symbol_is_type, SymT


if TYPE_CHECKING:
    from collections.abc import Iterator


@dataclasses.dataclass(eq=False)
class Dim:
    """A loop dimension; what it is to the program is read off the program:
    in `Program.grid`, under a Loop of the body, or a tile axis (neither)."""

    name: str
    extent: sympy.Expr
    # the loop's block as a symbol (the kernel's `{NAME}BLOCK` constexpr), so a
    # piece boundary can be written in it; set by the pass that needs it
    block: sympy.Symbol | None = None

    def __post_init__(self) -> None:
        self.extent = sympy.sympify(self.extent)

    def __repr__(self) -> str:
        return f"{self.name}[{self.extent}]"

    def block_symbol(self) -> sympy.Symbol:
        if self.block is None:
            self.block = sympy.Symbol(
                f"{self.name.upper()}BLOCK", integer=True, positive=True
            )
        return self.block


@dataclasses.dataclass(frozen=True)
class Piece:
    """One sub-range [lo, hi) of a Loop's dim, in the dim's coordinates; `lo`
    and `hi` may be written in the dim's block symbol. `tail`: the piece's
    last step has lanes past `hi`, so the dim's Mask applies in it; a piece
    with `tail=False` is whole steps and its body runs unmasked. The pieces of
    a Loop partition [0, extent) in order and are visited in order by the same
    program, so a later piece's iter_args are the earlier piece's results (the
    carry continues; no combine across pieces). Peel's static breakpoints and
    the tail split's block-symbolic one are the same field (TAIL_SPLIT.md)."""

    lo: sympy.Expr
    hi: sympy.Expr
    tail: bool


@dataclasses.dataclass(eq=False)
class GridDim:
    """One launch axis of `Program.grid` (the axis is the list position): the
    program `pid` along it owns the contiguous run `[pid*chunk, (pid+1)*chunk)`
    of `dim` (chunk None: the coordinate `pid`), `ceil(extent / chunk)`
    programs; a Loop over `dim` walks the run, the ragged last run is the dim's
    Mask in that Loop and the slot `i_dim // chunk` is exact (no divisibility)."""

    dim: Dim
    chunk: int | sympy.Expr | None = None

    def __repr__(self) -> str:
        return f"{self.dim}" if self.chunk is None else f"{self.dim} chunk {self.chunk}"


@dataclasses.dataclass(eq=False)
class Index:
    """A loop index carved out of a dim: (dim // divisor) % length. Indices
    are the symbols the program's index expressions are written in; several
    indices can share one dim (Inductor's x0 = xindex % 128,
    x1 = xindex // 128). `offset`: the slot is a piece of a partitioned var
    (structure.Partition) starting there; the var's value is offset + the
    slot, which the lowering writes into the addresses (the symbol itself
    stays in [0, length))."""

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
        off = f"+{self.offset}" if self.offset != 0 else ""
        if self.divisor == 1 and self.length == self.dim.extent:
            return f"{self.name}={self.dim.name}{off}"
        return f"{self.name}=({self.dim.name}//{self.divisor})%{self.length}{off}"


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
    loc: int = -1  # record position (Program.tick); the first out's id by default

    def __post_init__(self) -> None:
        if self.loc < 0:
            self.loc = values(self.out)[0].id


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
    loc: int = -1  # record position (Program.tick); the first out's id by default
    # the cache hint the program's own reuse derives (derive_cache_hints):
    # 'evict_last' on a load whose address the program loads again later,
    # 'evict_first' on the last load of such an address and on a reduction's
    # streamed input (a buffer loaded once), None otherwise.
    # The emitter spells it 1:1 and applies no rule of its own
    eviction: str | None = None
    # an Inductor-shaped kernel only: the address as the recording member
    # spelled it (one symbol per member var) and each var's slots, outer to
    # inner. TritonKernel.load's unit-stride test reads this spelling; `index`
    # writes a var joined over several slots in its split chain
    spelled: tuple[sympy.Expr, dict[sympy.Symbol, list[Index]]] | None = None

    def __post_init__(self) -> None:
        if self.loc < 0:
            self.loc = values(self.out)[0].id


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
    loc: int = -1  # record position (Program.tick), set by the lowering
    # '.cs' on a store of a buffer the program never loads and whose bytes
    # exceed the L2 (a streamed output), else None (derive_cache_hints)
    cache_modifier: str | None = None


@dataclasses.dataclass(eq=False)
class Barrier:
    """TritonKernel's read-after-write fence (tl.debug_barrier) ahead of a
    read-back of a buffer stored in this kernel: one per ops.load, carrying
    that read's address and range-tree mask (the read's identity for verify;
    the Emitter's section follows them, as the Load's does). `index` is
    never spelled."""

    buf: Param
    index: sympy.Expr
    mask: Value | None
    loc: int = -1  # record position (Program.tick), set by the lowering


@dataclasses.dataclass(eq=False)
class Masked:
    """ops.masked's scope (TritonKernel's `_load_mask`): `body` runs under
    `pred`, the conjunction of the body's own mask with the enclosing
    predicate, recorded ahead of the statement new mask first (mask_loads).
    A Load in the body touches lanes(mask, pred). `result` is the body's
    value: on the direct path (`direct`: every output of the body is a raw
    load of a buffer the kernel does not produce) a Load carrying the
    body's `other`; else the body's loads keep the default `other` and the
    enclosing region selects where(pred, result, full(other)) right after
    (the `other` is on the Load or on that where: not a field here). A value made in
    the body is visible later only as `result` or inside another Masked body
    under the same `pred` (TritonKernel's CSE is keyed by the mask's name);
    no Loop opens inside a Masked body."""

    pred: Value
    body: list[Any] = dataclasses.field(default_factory=list)
    result: Value | None = None
    direct: bool = False
    loc: int = -1  # record position (Program.tick), set by the lowering


def lanes(mask: Value | None, pred: Value | None) -> tuple[Value, ...]:
    """The predicates a memory op runs under: its own range-tree mask and the
    ops.masked predicate in force; every lane rule takes both."""
    return tuple(v for v in (mask, pred) if v is not None)


@dataclasses.dataclass(eq=False)
class Mask:
    """i1 tile: the lanes of `dim` inside its extent (its tail predicate)."""

    dim: Dim
    out: Value
    loc: int = -1  # record position (Program.tick); the first out's id by default

    def __post_init__(self) -> None:
        if self.loc < 0:
            self.loc = values(self.out)[0].id


@dataclasses.dataclass(eq=False)
class Splat:
    """A constant tile spanning `dims` (size 1 on the others); the dtype is the
    out's. `value` and `out` are tuples for a tuple accumulator (one per
    component). `scan`: a looped scan's carry init (nan for a floating
    accumulator, else 0: not the combine's identity; the first step's select
    discards it), spelled by TritonKernel.scan's own text."""

    value: Any
    dims: list[Dim]
    out: Any
    loc: int = -1  # record position (Program.tick); the first out's id by default
    scan: bool = False

    def __post_init__(self) -> None:
        if self.loc < 0:
            self.loc = values(self.out)[0].id


@dataclasses.dataclass(eq=False)
class Reduce:
    """Cross-lane combine over `axes`, every lane; `axes` is a subset of the
    value's dims and the result keeps the others (size 1 on the reduced
    axes); the result dtype is the out's. `value` and `out` are tuples for a
    tuple rtype."""

    rtype: str
    value: Any
    axes: list[Dim]
    out: Any
    loc: int = -1  # record position (Program.tick); the first out's id by default

    def __post_init__(self) -> None:
        if self.loc < 0:
            self.loc = values(self.out)[0].id


@dataclasses.dataclass(eq=False)
class Fold:
    """Lane-wise out = combine_rtype(acc, value) on the lanes of `mask`, acc
    elsewhere. `acc`, `value` and `out` are tuples for a tuple rtype."""

    rtype: str
    acc: Any
    value: Any
    out: Any
    mask: Value | None = None
    loc: int = -1  # record position (Program.tick); the first out's id by default

    def __post_init__(self) -> None:
        if self.loc < 0:
            self.loc = values(self.out)[0].id


@dataclasses.dataclass(eq=False)
class Scan:
    """Inclusive scan along `axis` with the rtype's combine, every lane: the
    counterpart of Reduce, whose result drops the axes; a scan's keeps every
    dim of the value. The lowering gives the result the dense tile
    (TritonKernel.scan broadcasts its operands to dense_size), so an operand
    spans a subset of the result's dims. `value` and `out` are tuples for a
    tuple rtype."""

    rtype: str
    value: Any
    axis: Dim
    out: Any
    loc: int = -1  # record position (Program.tick); the first out's id by default

    def __post_init__(self) -> None:
        if self.loc < 0:
            self.loc = values(self.out)[0].id


@dataclasses.dataclass(eq=False)
class Sort:
    """(keys, indices) sorted along `axis` by key; the result keeps every dim
    of the values."""

    value: tuple[Value, Value]
    axis: Dim
    out: tuple[Value, Value]
    stable: bool
    descending: bool
    loc: int = -1  # record position (Program.tick); the first out's id by default

    def __post_init__(self) -> None:
        if self.loc < 0:
            self.loc = values(self.out)[0].id


@dataclasses.dataclass(eq=False)
class LastLane:
    """The lane of `value` at the last position of `axis` (the block's last
    lane, RBLOCK - 1), the axis dropped: Reduce's typing without a combine
    (a looped scan's running total is selected, not reduced: tl.reduce has
    no non-commutative form). Sound under the loop model's rule 3: inside
    its loop the only step with lanes past the extent is the last one, whose
    carry no later step reads, so an `other`-padded last lane is never
    consumed."""

    value: Value
    axis: Dim
    out: Value
    loc: int = -1  # record position (Program.tick); the out's id by default

    def __post_init__(self) -> None:
        if self.loc < 0:
            self.loc = self.out.id


@dataclasses.dataclass(eq=False)
class Step:
    """Mask's twin for the iteration: `dim`'s loop is past its first step
    (`roffset > 0`), a scalar i1 defined inside the loop and used there
    only. The looped scan selects its carry with it; welford's first-step
    select (`roffset == 0`, spelled by the Emitter inside its fold) is the
    same predicate negated, the sign this is not scan-only."""

    dim: Dim
    out: Value
    loc: int = -1  # record position (Program.tick); the out's id by default

    def __post_init__(self) -> None:
        if self.loc < 0:
            self.loc = self.out.id


@dataclasses.dataclass(eq=False)
class Loop:
    """loop dim iter(%arg = %init, ...) -> %result, ...: body ends with
    yield; results are defined after the loop. The counter ascends over the
    dim's whole extent, or over the program's chunk of a chunked grid dim
    (scf.for over a blocked dim: the one departure from scf.for, which is
    what lets Value.dims type the carries; the sub-range is the dim's, so
    no bounds land on the Loop). A piece of a partitioned var is a Dim of
    the piece's extent whose slot carries the start (Index.offset), never a
    bounded Loop; a visiting order (reversal) is a pass that adds its field
    with its legality checks; nothing here anticipates it. The
    loop dim has a tail iff a `Mask` of it is in the body (the lowering
    writes one exactly when the realization says lanes past the extent
    exist); then every yield spanning the dim is a masked fold (verify). A
    carry that does not span the dim may be yielded unguarded (a looped
    scan's where-pair): the tailed step is the last one, so the carry it
    produces is never consumed; the reorder pass's rule (every carry a
    commutative Fold, else order-fixed) keeps that true."""

    dim: Dim
    iter_args: list[Value] = dataclasses.field(default_factory=list)
    inits: list[Value] = dataclasses.field(default_factory=list)
    body: list[Any] = dataclasses.field(default_factory=list)
    yields: list[Value] = dataclasses.field(default_factory=list)
    results: list[Value] = dataclasses.field(default_factory=list)

    loc: int = -1  # record position (Program.tick), set by the lowering
    # None: one piece [0, extent) with the dim's tail rule (`tailed`)
    pieces: list[Piece] | None = None

    def tailed(self) -> bool:
        return any(isinstance(b, Mask) and b.dim is self.dim for b in self.body)


def split_tail(prog: Program) -> list[Loop]:
    """The tail split: a tailed Loop (a Mask of its dim in the body) over a dim
    of extent N becomes the pieces [0, M) unmasked and [M, N) masked, with
    M = floor(N / B) * B in the dim's block symbol B, so whatever block the
    autotuner picks, the main piece is whole steps and the one masked step is
    the tail. Loops along which a Scan or Sort runs are left alone (their
    step order carries data); so is a chunked grid dim's loop (its range is the
    program's chunk, not the dim). Returns the loops it split."""
    out: list[Loop] = []
    chunked = OrderedSet(g.dim for g in prog.grid if g.chunk is not None)

    def along(stmts: list[Any], d: Dim) -> bool:
        for st in stmts:
            if isinstance(st, (Scan, Sort)) and getattr(st, "dim", None) is d:
                return True
            if isinstance(st, Loop) and along(st.body, d):
                return True
            if isinstance(st, Masked) and along(st.body, d):
                return True
        return False

    def walk(stmts: list[Any]) -> None:
        for st in stmts:
            if isinstance(st, Loop):
                walk(st.body)
                if (
                    st.pieces is None
                    and st.tailed()
                    and st.dim not in chunked
                    and not along(st.body, st.dim)
                ):
                    n, b = st.dim.extent, st.dim.block_symbol()
                    main = FloorDiv(n, b) * b
                    st.pieces = [Piece(sympy.S.Zero, main, False), Piece(main, n, True)]
                    out.append(st)
            elif isinstance(st, Masked):
                walk(st.body)

    walk(prog.body)
    return out


def derive_cache_hints(prog: Program, l2_bytes: int) -> None:
    """Cache hints from the program's own reuse, in program order (the
    order the emitter walks: statements, then a Loop's body, then a Masked's).
    Reuse is a fact of the buffer: two loads of one buffer in a program
    touch the same lines in whole (a pass-1 read re-read in pass 2 at the
    same index) or in part (a row read whole in one loop and in slices in
    another: the MLA indexer, the QK-norm + RoPE; keyed by exact address
    these lost their hints and 30% of their speed). Every load of a buffer
    but the last gets `evict_last`; the last gets `evict_first` when an
    earlier load has its very index (the address is done), nothing when
    the overlap is partial. A buffer loaded once, at an address that moves
    along every body dim of a program that has one and spans each dim it
    uses, is a streamed input:
    `evict_first`, TritonKernel's rule for the only load of a buffer inside
    a persistent or looped reduction (BB mean_sum_60b7c9e320b2: 1.18 GB read
    once by the fused kernel, 4% slower than the same kernel with the hint
    Inductor's side has); in a program without body dims (a pointwise one)
    it gets no hint. A load whose
    address does not move along some dim of the program's body (a loop it
    sits in, a sibling nest's dim, a lane: TritonKernel's is_broadcasted
    rule, derived) is read again along that dim by another step or lane:
    `evict_last` (the MLA indexer's weight loads beside the row's second
    nest measured 7% without it). A Store of a
    non-workspace buffer the program never loads, whose bytes exceed the L2,
    gets `.cs` (a streamed output); an output that is read back, or that fits
    the L2, gets none. Loads inside a Loop are visited once: the hint
    describes the loop's reuse across passes, not across iterations (the
    emitter's loop body is one text).

    Reuse across programs is a fact of the index: a load whose address does
    not vary along some grid dim is read again by every program along it
    (a weight row, a cos/sin table), and an address with no unit stride
    along any dim re-touches its sectors from neighbouring lanes and steps;
    both keep `evict_last`, before the in-program rule."""
    loads: list[tuple[Load, tuple[Dim, ...]]] = []
    stores: list[Store] = []
    loaded_bufs: OrderedSet[Param] = OrderedSet()
    sym_dim = {ix.sym: ix.dim for ix in prog.indices}
    grid_dims = OrderedSet(g.dim for g in prog.grid)

    def dims_of(index: sympy.Expr) -> OrderedSet[Dim]:
        return OrderedSet(sym_dim[s] for s in index.free_symbols if s in sym_dim)

    def shared_across_programs(index: sympy.Expr) -> bool:
        ds = dims_of(index)
        return bool(grid_dims) and any(g not in ds for g in grid_dims)

    def covers_its_dims(index: sympy.Expr) -> bool:
        # TritonKernel.is_broadcasted's notion: the index's slots on a dim
        # span it (x % 32 alone walks 32 of x's 4096 steps and comes back)
        numel: dict[Dim, sympy.Expr] = {}
        for ix in prog.indices:
            if ix.sym in index.free_symbols:
                numel[ix.dim] = numel.get(ix.dim, sympy.S.One) * ix.length
        return all((n - d.extent).is_nonnegative for d, n in numel.items())

    def coalesced(index: sympy.Expr) -> bool:
        if not index.free_symbols & OrderedSet(sym_dim):
            return True  # a scalar address: nothing to coalesce
        return any(
            sympy.sympify(index).diff(s) == 1
            for s in index.free_symbols
            if s in sym_dim
        )

    def walk(stmts: list[Any], loops: tuple[Dim, ...]) -> None:
        for st in stmts:
            if isinstance(st, Load):
                loads.append((st, loops))
                loaded_bufs.add(st.buf)
            elif isinstance(st, Store):
                stores.append(st)
            elif isinstance(st, Loop):
                walk(st.body, loops + (st.dim,))
            elif isinstance(st, Masked):
                walk(st.body, loops)

    walk(prog.body, ())
    by_buf: dict[Param, list[Load]] = {}
    for ld, _ in loads:
        ld.eviction = None
        by_buf.setdefault(ld.buf, []).append(ld)
    for group in by_buf.values():
        if len(group) < 2:
            continue
        for ld in group[:-1]:
            ld.eviction = "evict_last"
        if any(ld.index == group[-1].index for ld in group[:-1]):
            group[-1].eviction = "evict_first"
    body_dims = OrderedSet(d for d in prog.dims if d not in grid_dims)
    for ld, loops in loads:
        if ld.index.is_number:
            continue  # a scalar load (one element, every program): the emitter broadcasts it
        ds = dims_of(ld.index)
        broadcast = bool(body_dims - ds) or (
            bool(loops) and not (ds & OrderedSet(loops))
        )
        if broadcast or shared_across_programs(ld.index) or not coalesced(ld.index):
            ld.eviction = "evict_last"
        elif body_dims and len(by_buf[ld.buf]) == 1 and covers_its_dims(ld.index):
            ld.eviction = "evict_first"
    for st in stores:
        st.cache_modifier = None
        if st.buf.role == "workspace" or st.mode is not None or st.buf in loaded_bufs:
            continue
        if st.buf.dtype is None or not st.buf.shape:
            continue
        numel = sympy.Mul(*[sympy.sympify(d) for d in st.buf.shape])
        if not numel.is_number:
            continue  # a symbolic size: no claim about the L2
        if int(numel) * torch.empty((), dtype=st.buf.dtype).element_size() > l2_bytes:
            st.cache_modifier = ".cs"


@dataclasses.dataclass(frozen=True)
class RType:
    name: str
    arity: int
    commutative: bool  # order of combination is free (up to float rounding)
    acc_dtypes: Any  # (src dtype) -> accumulator dtype(s)
    # loop-carried components when more than the outputs (an argreduce
    # carries (value, index) and outputs one of them)
    carry: int = 0

    def identity(self, dtype: torch.dtype) -> Any:
        from ..ir import Reduction

        return Reduction.default_accumulator(self.name, dtype)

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


# Op kwargs that are the IR's own markers, not operands of the op
IR_KWARGS = ("full", "identity_dtype", "draws4x")
# the random stream ops (their offset is index-derived, their value unknown)
RANDOM_OPS = ("rand", "randn", "randint64")

# rtype -> arity, commutativity, accumulator dtype rule; identities come from
# ir.Reduction.default_accumulator (a unit test pins the arities against it)
RTYPES: dict[str, RType] = {
    "sum": RType("sum", 1, True, _acc_upcast),
    "prod": RType("prod", 1, True, _acc_upcast),
    "dot": RType("dot", 1, True, _acc_upcast),
    "xor_sum": RType("xor_sum", 1, True, _acc_upcast),
    "any": RType("any", 1, True, lambda d: torch.bool),
    "max": RType("max", 1, True, _acc_upcast),
    "min": RType("min", 1, True, _acc_upcast),
    "fmax": RType("fmax", 1, True, _acc_upcast),
    # the lower index wins a tie: the combine is not commutative
    "argmax": RType("argmax", 1, False, lambda d: torch.int64, carry=2),
    "argmin": RType("argmin", 1, False, lambda d: torch.int64, carry=2),
    "argmax_value": RType("argmax_value", 1, False, _acc_upcast, carry=2),
    "argmin_value": RType("argmin_value", 1, False, _acc_upcast, carry=2),
    "argmax_with_value": RType("argmax_with_value", 2, False, _value_index),
    "argmin_with_value": RType("argmin_with_value", 2, False, _value_index),
    "welford_reduce": RType("welford_reduce", 3, True, _welford),
    "welford_combine": RType("welford_combine", 3, True, _welford),
    "online_softmax_reduce": RType("online_softmax_reduce", 2, True, _softmax),
}


@dataclasses.dataclass(eq=False)
class Partial:  # split reduction: `ws` holds one slice per program along the split grid dim
    buf: str  # the buffer the finalize writes
    ws: Param  # workspace param, shape [parts, numel]
    rtype: str
    dtype: torch.dtype
    # the member buffer whose store `ws` takes when it is not `buf`: the
    # lowering's partial renamed to its finalize's output, never materialized
    renamed: str | None = None


@dataclasses.dataclass(eq=False)
class Program:
    name: str
    dims: list[Dim]
    params: list[Param] = dataclasses.field(default_factory=list)
    indices: list[Index] = dataclasses.field(default_factory=list)
    body: list[Any] = dataclasses.field(default_factory=list)
    partials: dict[str, Partial] = dataclasses.field(default_factory=dict)
    n_reductions: int = 0  # ops.reduction calls (TritonKernel.num_reduction)
    # kernel metadata, as n_reductions: a looped reduction TritonKernel's
    # scalar-accumulator rule applies to (plain, argreduce, or an online
    # softmax of a row tile); the Emitter checks the SCALAR_ACCUMULATORS hint
    # it derives from the IR against use_scalar_accumulators with it
    scalar_eligible: bool = False
    # data-dependent index symbols (SymT.INDIRECT, from the body) and the
    # indirect_indexing Op value each is bound to; a Load index may mention
    # them, a Store index may not (gathered writes decline)
    indirect: dict[sympy.Symbol, Value] = dataclasses.field(default_factory=dict)
    # the launch, in axis order; every other dim is covered inside a program
    grid: list[GridDim] = dataclasses.field(default_factory=list)
    # per member: the (buffer, address in program slots) of every ops.load
    # its body makes, a value forwarded from this kernel's own store included.
    # A load the lowering decided dead (a partition piece outside its
    # predicate) is not here: these, not the scheduler's deps, are a member's
    # reads for the in-place decision
    reads: dict[str, OrderedSet[tuple[str, sympy.Expr]]] = dataclasses.field(
        default_factory=dict
    )
    # the buffers read by a producer recomputed in place of a read-back
    # (Lowering.recompute_reloads): the emission refuses an in-place reuse
    # that aliases one with a buffer the kernel writes
    recompute_reads: OrderedSet[str] = dataclasses.field(default_factory=OrderedSet)
    _n: int = 0

    def tick(self) -> int:
        """The record clock: Value ids and every statement's `loc`."""
        self._n += 1
        return self._n

    def value(self) -> Value:
        return Value(self.tick())

    @property
    def grid_dims(self) -> list[Dim]:
        return [g.dim for g in self.grid]

    def chunk_of(self, d: Dim) -> int | sympy.Expr | None:
        return next((g.chunk for g in self.grid if g.dim is d), None)

    def loop_dims(self) -> OrderedSet[Dim]:
        return OrderedSet(st.dim for st in walk(self.body) if isinstance(st, Loop))

    def is_loop(self, d: Dim, looped: OrderedSet[Dim] | None = None) -> bool:
        """Looped and not grid; `looped` from a caller that holds the set
        (verify's memo, the lowering's realizer-given set before the body)."""
        looped = self.loop_dims() if looped is None else looped
        return d in looped and d not in self.grid_dims

    def kind(self, d: Dim) -> str:
        if d in self.grid_dims:
            return "grid"
        return "loop" if d in self.loop_dims() else "block"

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
        return self.text()

    def text(self, loc: bool = False) -> str:
        """The printout; with `loc`, each loop's record position (`@n`)."""
        lines = [f"program {self.name} grid {self.grid} dims {self.dims}"]
        if any(repr(i) != f"{i.name}={i.dim.name}" for i in self.indices):
            lines.append(f"  indices {self.indices}")
        lines += [f"  {p.describe()}" for p in self.params]
        _print(self.body, lines, 1, loc)
        return "\n".join(lines)


def ranges(prog: Program) -> dict[Value, Any]:
    """Inductor's value ranges, replayed over the IR: ValueRangeAnalysis op by
    op (what BoundVars runs over a node's FX body), with each Index's range
    [0, length) for the index symbols, an indirect symbol's range that of its
    value (set_indirect), loads, reductions, masks and random values
    unknown, and an ops.masked result the body's (BoundVars.masked_subblock
    does not union the other in). Unknown is left out of the dict. Size
    symbols take the shape env's ranges at call time: evaluated under the
    kernel's guards, as BoundVars is in Inductor (SIMDKernel.__init__ picks
    the index dtype, then _prepare_loop_body builds the table)."""
    from torch.utils._sympy.value_ranges import bound_sympy, ValueRanges

    from ..bounds import ValueRangeAnalysis
    from ..virtualized import V

    vra = ValueRangeAnalysis()
    unknown = ValueRanges.unknown()
    out: dict[Value, Any] = {}
    shape_env = getattr(getattr(V.graph, "sizevars", None), "shape_env", None)
    env: dict[Any, Any] = dict(getattr(shape_env, "var_to_range", None) or {})

    def upper(v: Any) -> Any:
        return bound_sympy(v, env).upper if isinstance(v, sympy.Expr) else v

    syms: dict[Any, Any] = dict(env)
    syms.update({ix.sym: ValueRanges(0, upper(ix.length) - 1) for ix in prog.indices})

    def arg(a: Any) -> Any:
        if isinstance(a, Value):
            return out.get(a, unknown)
        if isinstance(a, sympy.Expr) and not isinstance(a, sympy.Number):
            return bound_sympy(a, syms)
        return a

    # BoundVars' unbounded_vars: a value dominated by a load, a reduction, a
    # mask or an ops.masked result is unknown and never evaluated; any other
    # value is evaluated even when an input's range is unknown (an op over
    # an unknown non-dominated input still has a range: minimum(x, 31) is
    # [-oo, 31], as Inductor's table says)
    dominated: OrderedSet[Value] = OrderedSet()

    def walk(stmts: list[Any]) -> None:
        for s in stmts:
            if isinstance(s, Masked):
                walk(s.body)
                if s.result is not None:
                    dominated.add(
                        s.result
                    )  # its users: masked_subblock's dominated nodes
            elif isinstance(s, Loop):
                dominated.update(s.iter_args)
                dominated.update(s.results)
                walk(s.body)
            elif isinstance(s, (Load, Mask)):
                dominated.add(s.out)
            elif isinstance(s, (Splat, Fold, Reduce, Scan, Sort, LastLane, Step)):
                dominated.update(values(s.out))
            elif isinstance(s, Op):
                r = unknown
                if s.name == "indirect_indexing":
                    r = arg(s.args[0])
                    for sym, v in prog.indirect.items():
                        if v is s.out:
                            syms[sym] = r
                elif s.name == "where" and s.kwargs.get("full"):
                    r = arg(s.args[1])
                elif any(isinstance(a, Value) and a in dominated for a in s.args):
                    dominated.add(s.out)
                elif s.name in ("index_expr", "value_expr"):
                    # BoundVars.get_index: the expression's bound, a constant's too
                    expr = bound_sympy(sympy.sympify(s.args[0]), syms)
                    r = getattr(vra, s.name)(expr, s.args[1])
                else:
                    try:
                        args = [arg(a) for a in s.args]
                        kw = {k: v for k, v in s.kwargs.items() if k not in IR_KWARGS}
                        r = getattr(vra, s.name)(*args, **kw)
                    except NotImplementedError:
                        r = unknown
                if isinstance(r, ValueRanges) and r != unknown:
                    out[s.out] = r

    walk(prog.body)
    return out


def walk(stmts: list[Any]) -> Iterator[Any]:
    """Every statement of `stmts` and of the bodies nested in it, in program
    order (a Loop or Masked ahead of its body)."""
    for s in stmts:
        yield s
        if isinstance(s, (Loop, Masked)):
            yield from walk(s.body)


def defs(s: Any) -> tuple[Value, ...]:
    """The Values a statement defines (a Loop: its results)."""
    if isinstance(s, (Op, Load, Mask, LastLane, Step)):
        return (s.out,)
    if isinstance(s, (Splat, Reduce, Fold, Scan, Sort)):
        return values(s.out)
    if isinstance(s, Loop):
        return tuple(s.results)
    return ()


def reads(s: Any) -> tuple[Value, ...]:
    """The Values a statement reads, with multiplicity; a Loop reads its
    inits and yields, a Masked its predicate (their bodies are statements of
    their own: walk them)."""

    def flat(x: Any) -> Iterator[Value]:
        if isinstance(x, Value):
            yield x
        elif isinstance(x, (tuple, list)):
            for y in x:
                yield from flat(y)

    if isinstance(s, Op):
        return tuple(flat((s.args, tuple(s.kwargs.values()))))
    if isinstance(s, (Load, Barrier)):
        return tuple(flat([s.mask]))
    if isinstance(s, Store):
        return tuple(flat([s.mask, s.value]))
    if isinstance(s, (Reduce, Scan, Sort)):
        return values(s.value)
    if isinstance(s, LastLane):
        return (s.value,)
    if isinstance(s, Fold):
        return values(s.acc) + values(s.value) + tuple(flat([s.mask]))
    if isinstance(s, Loop):
        return tuple(s.inits) + tuple(s.yields)
    if isinstance(s, Masked):
        return (s.pred,)
    return ()


def active_dims(prog: Program, all_trees: bool) -> list[Dim]:
    """TritonKernel's active range trees for a statement: every tree inside
    the reduction, the grid trees for an outside node (disable_reduction)."""
    return [d for d in prog.dims if all_trees or d in prog.grid_dims]


def gathered(expr: Any, prog: Program) -> bool:
    """The address reads a data-dependent (indirect) symbol."""
    return any(x in prog.indirect for x in expr.free_symbols)


def index_derived(prog: Program) -> OrderedSet[Value]:
    """Values computed from indices and constants alone: an index_expr,
    value_expr or constant over no gathered symbol, and any op over such
    values only (never a load, a load_seed or a random op). A random
    stream offset must be one (the lowering declines otherwise; verify
    checks)."""
    out: OrderedSet[Value] = OrderedSet()
    for s in walk(prog.body):
        if not isinstance(s, Op):
            continue
        vals = [a for a in s.args if isinstance(a, Value)]
        exprs = [a for a in s.args if isinstance(a, sympy.Expr)]
        is_gathered = any(gathered(a, prog) for a in exprs)
        if (s.name in ("index_expr", "value_expr", "constant") and not is_gathered) or (
            bool(vals)
            and all(v in out for v in vals)
            and s.name != "load_seed"
            and s.name not in RANDOM_OPS
        ):
            out.add(s.out)
    return out


def materialized(prog: Program) -> OrderedSet[str]:
    """Buffers the program both stores and loads (TritonKernel's
    must_keep_buffers: a kernel-local buffer read back is kept)."""
    stmts = list(walk(prog.body))
    stored = OrderedSet(s.buf.name for s in stmts if isinstance(s, Store))
    loaded = OrderedSet(s.buf.name for s in stmts if isinstance(s, Load))
    return stored & loaded


def live_statements(
    prog: Program, emitted: OrderedSet[str] | None = None
) -> OrderedSet[int]:
    """The statements that reach a surviving store, by id: Triton's DCE drops
    the rest (Q_nvfp4_block's dead full-tile encode counted as 6 us of issue
    beyond the sides). Roots: the Stores whose buffer the kernel emits
    (`emitted`: the kernel's own output and in-out arguments; None: every
    Store). Backwards: a statement is live when a live one reads one of its
    outputs; a Loop when its body holds a live statement or its results are
    read, and then its yields, iter args and inits root the body; a Masked's
    result roots its body and its predicate; an indirect symbol in a live
    Load's address roots the value it is bound to."""
    order = list(walk(prog.body))
    producer: dict[Value, Any] = {}
    parent: dict[int, Any] = {}

    def register(stmts: list[Any], up: Any) -> None:
        for st in stmts:
            parent[id(st)] = up
            for v in defs(st):
                producer.setdefault(v, st)
            if isinstance(st, Loop):
                for v in st.results + st.iter_args:
                    producer.setdefault(v, st)
                register(st.body, st)
            elif isinstance(st, Masked):
                if st.result is not None:
                    producer.setdefault(st.result, st)
                register(st.body, st)

    register(prog.body, None)
    live: OrderedSet[int] = OrderedSet()
    # a workspace store (a grid-reduce partial) is emitted whatever the
    # kernel's argument list says: the finalize reads it after the kernel
    work: list[Any] = [
        st
        for st in order
        if isinstance(st, Store)
        and (
            emitted is None
            or st.buf.name in emitted
            or getattr(st.buf, "role", None) == "workspace"
        )
    ]
    while work:
        st = work.pop()
        if id(st) in live:
            continue
        live.add(id(st))
        # the regions a live statement sits in are live
        up = parent.get(id(st))
        while up is not None and id(up) not in live:
            live.add(id(up))
            if isinstance(up, Loop):
                work.extend(producer[v] for v in up.yields + up.inits if v in producer)
            elif isinstance(up, Masked):
                if up.pred in producer:
                    work.append(producer[up.pred])
            up = parent.get(id(up))
        needed: list[Value] = list(reads(st))
        if isinstance(st, Loop):
            needed += list(st.yields) + list(st.inits)
        elif isinstance(st, Masked):
            needed.append(st.pred)
            if st.result is not None:
                needed.append(st.result)
        if isinstance(st, (Load, Store)):
            for sym in st.index.free_symbols:
                v = prog.indirect.get(sym)
                if v is not None:
                    needed.append(v)
        for v in needed:
            src = producer.get(v)
            if src is not None and id(src) not in live:
                work.append(src)
            if src is st and isinstance(st, Loop):
                # a loop's own results: its body's yields define them
                work.extend(producer[y] for y in st.yields if y in producer)
    return live


def uses(stmts: list[Any]) -> Counter[Value]:
    """How many times each Value is read in `stmts` (nested regions included)."""
    return Counter(v for s in walk(stmts) for v in reads(s))


def tailed_dims(prog: Program) -> OrderedSet[Dim]:
    """The dims with a Mask statement: lanes past the extent exist."""
    return OrderedSet(m.dim for m in walk(prog.body) if isinstance(m, Mask))


def has_partial_store(prog: Program) -> bool:
    """Some store writes a program's slice: a workspace store, or a store
    whose address has the chunk slot of a chunked grid dim (MO2's node
    form, the member's own [P, cols] buffer)."""
    slots = [
        FloorDiv(ix.sym, g.chunk)
        for g in prog.grid
        if g.chunk is not None
        for ix in prog.indices
        if ix.dim is g.dim and ix.length == g.dim.extent
    ]
    return any(
        isinstance(s, Store)
        and (s.buf.role == "workspace" or any(s.index.has(x) for x in slots))
        for s in walk(prog.body)
    )


def verify_pieces(lp: Loop) -> list[str]:
    """The pieces of a Loop partition [0, extent) in order; a piece without a
    tail exists only on a tailed loop (the pass's claim: whole steps)."""
    if not lp.pieces:
        return []
    errs = []
    if sympy.simplify(lp.pieces[0].lo) != 0:
        errs.append(f"{lp.dim}: first piece starts at {lp.pieces[0].lo}")
    for a, b in zip(lp.pieces, lp.pieces[1:]):
        if sympy.simplify(a.hi - b.lo) != 0:
            errs.append(
                f"{lp.dim}: pieces [{a.lo}, {a.hi}) and [{b.lo}, {b.hi}) do not meet"
            )
    if sympy.simplify(lp.pieces[-1].hi - lp.dim.extent) != 0:
        errs.append(
            f"{lp.dim}: last piece ends at {lp.pieces[-1].hi}, extent {lp.dim.extent}"
        )
    if any(not pc.tail for pc in lp.pieces) and not lp.tailed():
        errs.append(f"{lp.dim}: an unmasked piece on a loop with no tail mask")
    return errs


def verify(prog: Program, parity: bool = False) -> list[str]:
    """The IR's rules as checks; returns the violations (empty when sound).
    Every use after its def along the region chain; Loop arities and carry
    dims equal across inits / iter args / yields; Reduce axes inside the
    value's dims; masks are i1; tail-guarded yields when the loop has a
    tail (a Mask of its dim in its body); a Mask of a loop dim inside that
    loop; and, with `parity` (text parity, not soundness), the segment rule:
    a region is cut into segments at each Loop, and an op made in
    segment k is not used in segment k+1 (Inductor invalidates its CSE when
    a loop closes), except loads (its outside_loop_vars), masks and values
    computed from indices and constants alone (range-tree names). Masked:
    a value made in the body is used later only while its predicate is in
    force (the body, a body nested in it, a later body under the same
    predicate) or once it is the result of a Masked under that predicate; the direct path's result is a Load carrying `other`
    and a where-path body's loads keep the default; no Loop inside, none
    ahead of a loop."""
    problems: list[str] = []
    looped, grid = prog.loop_dims(), prog.grid_dims
    tailed, has_ws = tailed_dims(prog), has_partial_store(prog)

    def is_loop(d: Dim) -> bool:
        return prog.is_loop(d, looped)

    defined: OrderedSet[Value] = OrderedSet()
    readbacks: list[Load] = []  # loads of a storage the program stored, so far
    scoped: dict[Value, Value] = {}  # value made in a Masked body -> its pred
    # storage -> (buffer stored to it, its index, scattered), first store in
    # program order; `scattered`: a gathered address or a store mode, after
    # which the storage may not be loaded at all nor stored again
    stored: dict[str, tuple[str, sympy.Expr, bool]] = {}
    loaded: OrderedSet[str] = OrderedSet()  # storages loaded so far
    # storages stored inside a loop that has closed: complete for the
    # program's domain, readable at any index after it
    completed: OrderedSet[str] = OrderedSet()
    derived = index_derived(prog)
    stored_in: list[OrderedSet[str]] = []  # per open loop, the storages it stores
    escaped: OrderedSet[Value] = OrderedSet()  # made inside a loop that has ended
    made: dict[Value, tuple[int, int]] = {}  # value -> (id(stmts), segment)
    crossing: OrderedSet[Value] = OrderedSet()  # may be used in a later segment
    load_of: dict[
        Value, Load
    ] = {}  # load value -> its statement (may sit outside its Masked)

    segs: dict[int, int] = {}  # id(stmts) -> segment being walked

    pred_stack: list[Value | None] = [None]  # the ops.masked predicate in force

    def check_use(v: Any, where: str) -> None:
        if isinstance(v, Value) and v not in defined:
            problems.append(f"{where}: {v} used before its definition")
        elif isinstance(v, Value) and v in scoped and scoped[v] not in pred_stack:
            problems.append(f"{where}: {v} is used outside its masked scope")
        elif isinstance(v, Value) and v in escaped:
            # soundness: nothing made in a loop body outlives the loop but
            # its yields (`crossing` is the segment rule's exemption, not
            # this one's: a body load or the loop dim's mask is gone too)
            problems.append(f"{where}: {v} is used after the loop that made it")
        elif parity and isinstance(v, Value) and v in made and v not in crossing:
            # text parity, not soundness: Inductor invalidates its CSE when a
            # loop closes, so a value it would recompute in the next segment
            # must be recorded again there (the lowering's segment-scoped
            # CSE does that); a value defined before a loop is usable after
            # it in any sound program
            sid, k = made[v]
            if sid in segs and segs[sid] != k:
                problems.append(
                    f"{where}: {v} made in segment {k} is used in segment {segs[sid]}"
                )

    def same_read(b: Barrier, ld: Load) -> bool:
        return (
            b.buf is ld.buf
            and b.mask is ld.mask
            and sympy.expand(b.index - ld.index) == 0
        )

    def walk(stmts: list[Any], loops: list[Loop]) -> None:
        sid = id(stmts)
        segs[sid] = 0
        for pos, s in enumerate(stmts):
            if isinstance(s, Barrier):
                # the fence ahead of a read-back: its own Load follows it, or
                # it is a repeated read-back of a value already loaded (the
                # record-time CSE kept one Load; TritonKernel fences each)
                if s.mask is not None:
                    check_use(s.mask, f"barrier {s.buf}")
                nxt = stmts[pos + 1] if pos + 1 < len(stmts) else None
                own = isinstance(nxt, Load) and same_read(s, nxt)
                if not own and not any(same_read(s, ld) for ld in readbacks):
                    problems.append(
                        f"barrier {s.buf}[{s.index}]: no read-back of it follows or precedes"
                    )
                continue
            if isinstance(s, Masked):
                check_use(s.pred, "masked")
                if s.pred.dtype not in (None, torch.bool):
                    problems.append(f"masked {s.pred}: predicate is {s.pred.dtype}")
                if any(isinstance(b, Loop) for b in s.body):
                    problems.append(f"masked {s.pred}: a loop opens inside")
                before = OrderedSet(made)
                pred_stack.append(s.pred)
                walk(s.body, loops)
                pred_stack.pop()
                result = s.result
                if result is None or result not in defined:
                    problems.append(f"masked {s.pred}: result {result} undefined")
                for v in made:
                    if v not in before and v is not result:
                        scoped[v] = s.pred
                # the result escapes, a value of an earlier body under the
                # same predicate included (TritonKernel.masked returns the
                # CSE hit)
                if result is not None and scoped.get(result) is s.pred:
                    del scoped[result]
                ld = load_of.get(result) if result is not None else None
                for b in s.body:
                    if isinstance(b, Load) and not s.direct:
                        if b.other != default_other(b.buf.dtype):
                            problems.append(
                                f"masked {s.pred}: where-path load {b.out} carries other={b.other}"
                            )
                if s.direct and ld is None:
                    problems.append(
                        f"masked {s.pred}: direct result {s.result} is not a load"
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
                elif s.name in RANDOM_OPS:
                    off = s.args[1]
                    if not (isinstance(off, Value) and off in derived):
                        problems.append(
                            f"{s.name} {s.out}: offset {off} is not index-derived"
                        )
            elif isinstance(s, Mask):
                crossing.add(s.out)
                if s.dim in looped and not any(lp.dim is s.dim for lp in loops):
                    problems.append(f"mask {s.out}: loop dim {s.dim} outside its loop")
            elif isinstance(s, Load):
                st = s.buf.storage or s.buf.name
                loaded.add(st)
                if st in stored:
                    # the one legal read after a write: a kernel-local buffer
                    # stored in an earlier loop and read back at the index it
                    # was stored at (TritonKernel's invalidated store cache)
                    wname, windex, scattered = stored[st]
                    prev = stmts[pos - 1] if pos else None
                    fenced = isinstance(prev, Barrier) and same_read(prev, s)
                    reload = (
                        not scattered
                        and wname == s.buf.name
                        and fenced
                        and (st in completed or sympy.expand(windex - s.index) == 0)
                    )
                    readbacks.append(s)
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
                scattered = gathered(s.index, prog) or s.mode is not None
                if s.mode not in (None, "atomic_add"):
                    problems.append(f"store {s.buf.name}: mode {s.mode}")
                if (
                    s.buf.role == "workspace"
                    and s.value.dtype is not None
                    and s.value.dtype != s.buf.dtype
                ):
                    # a partial is stored in its slot's dtype; the finalize
                    # casts to the output's (a bf16 value in an fp32 slot
                    # was rounded before the cross-program sum)
                    problems.append(
                        f"store {s.buf.name}: a {s.value.dtype} partial in a "
                        f"{s.buf.dtype} workspace"
                    )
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
                if s.mask is None and pred_stack[-1] is None:
                    # across a dim the program masks, a store needs the mask
                    # (a chunked grid dim outside its loop: no tail, the slot)
                    syms = s.index.free_symbols
                    over = OrderedSet(s.value.dims)
                    over.update(ix.dim for ix in prog.indices if ix.sym in syms)
                    for d in (d for d in over if d in tailed):
                        if prog.chunk_of(d) is None or any(lp.dim is d for lp in loops):
                            problems.append(
                                f"store {s.buf.name}: unmasked across tailed {d}"
                            )
                if s.buf.role == "workspace":
                    # each program writes its own slice: the chunk slot
                    for g in (g for g in prog.grid if g.chunk is not None):
                        whole = [ix for ix in prog.indices if ix.dim is g.dim]
                        whole = [ix.sym for ix in whole if ix.length == g.dim.extent]
                        slots = [FloorDiv(w, g.chunk) for w in whole]
                        if whole and not any(s.index.has(x) for x in slots):
                            problems.append(
                                f"store {s.buf.name}: no chunk slot {whole[0]} // {g.chunk}"
                            )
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
                for d in (d for d in s.axes if d in grid):
                    # a program's partial over the chunk its GridDim gives it,
                    # on its way to a Partial or its own buffer (the proxy:
                    # some store of a program's slice)
                    if prog.chunk_of(d) is None:
                        problems.append(f"{s.rtype} {s.out}: grid dim {d} has no chunk")
                    if any(d in o.dims for o in values(s.out)):
                        problems.append(f"{s.rtype} {s.out}: result spans grid dim {d}")
                    if not has_ws:
                        problems.append(
                            f"{s.rtype} {s.out}: over grid dim {d} with no partial store"
                        )
                if s.rtype == "any" and s.out.dtype not in (None, torch.bool):
                    problems.append(f"any {s.out}: dtype {s.out.dtype}")
                # a reduction's result outlives every later loop
                # (TritonKernel.reduction's outside_loop_vars)
                crossing.update(values(s.out))
            elif isinstance(s, (Scan, Sort)):
                what = f"scan {s.rtype}" if isinstance(s, Scan) else "sort"
                outs = values(s.out)
                # an operand may be broadcast along the axis (x[:, None]
                # scanned over r): its dims are within the result's
                for v in values(s.value):
                    check_use(v, what)
                    if (
                        v.dims
                        and outs[0].dims
                        and not OrderedSet(v.dims) <= OrderedSet(outs[0].dims)
                    ):
                        problems.append(
                            f"{what} {s.out}: {v} spans more than the result"
                        )
                for o in outs:
                    if o.dims and s.axis not in o.dims:
                        problems.append(f"{what} {s.out}: result drops {s.axis}")
                # Mask's rule: along a loop dim only inside that dim's loop
                # (the loop dim is the body's tile axis there)
                if is_loop(s.axis) and not any(lp.dim is s.axis for lp in loops):
                    problems.append(
                        f"{what} {s.out}: loop dim {s.axis} outside its loop"
                    )
                n = RTYPES[s.rtype].arity if isinstance(s, Scan) else 2
                if len(values(s.out)) != n or len(values(s.value)) != n:
                    problems.append(f"{what} {s.out}: arity {n}")
            elif isinstance(s, LastLane):
                check_use(s.value, f"last lane {s.out}")
                if s.value.dims and s.axis not in s.value.dims:
                    problems.append(f"last lane {s.out}: {s.axis} not in {s.value}")
                want = tuple(d for d in s.value.dims if d is not s.axis)
                if s.out.dims != want:
                    problems.append(f"last lane {s.out}: dims {s.out.dims} != {want}")
                if is_loop(s.axis) and not any(lp.dim is s.axis for lp in loops):
                    problems.append(
                        f"last lane {s.out}: loop dim {s.axis} outside its loop"
                    )
            elif isinstance(s, Step):
                if not is_loop(s.dim) or not any(lp.dim is s.dim for lp in loops):
                    problems.append(f"step {s.out}: loop dim {s.dim} outside its loop")
                if s.out.dtype not in (None, torch.bool) or s.out.dims:
                    problems.append(f"step {s.out}: not a scalar i1")
            elif isinstance(s, Fold):
                for v in values(s.acc) + values(s.value):
                    check_use(v, f"fold {s.rtype}")
                check_use(s.mask, f"fold {s.rtype}")
                rt = RTYPES.get(s.rtype)
                if rt is not None and len(values(s.out)) != rt.ncarry():
                    problems.append(f"fold {s.rtype} {s.out}: arity {rt.ncarry()}")
            elif isinstance(s, Loop):
                n = len(s.iter_args)
                if not (len(s.inits) == len(s.yields) == len(s.results) == n):
                    problems.append(f"loop {s.dim}: carry arity mismatch")
                if s.dim in grid and prog.chunk_of(s.dim) is None:
                    problems.append(f"loop {s.dim}: a grid dim with no chunk")
                if any(lp.dim is s.dim for lp in loops):
                    problems.append(f"loop {s.dim}: nested in a loop over {s.dim}")
                for i, init in zip(s.iter_args, s.inits):
                    check_use(init, f"loop {s.dim} init")
                    if i.dims and init.dims and i.dims != init.dims:
                        problems.append(f"loop {s.dim}: {i} dims != init {init} dims")
                folds = {
                    o: f for f in s.body if isinstance(f, Fold) for o in values(f.out)
                }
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
                    if i.dims and y.dims and i.dims != y.dims:
                        problems.append(f"loop {s.dim}: yield {y} dims != {i} dims")
                    if s.tailed() and s.dim in y.dims:
                        f = folds.get(y)
                        if f is None or f.mask is None:
                            problems.append(f"loop {s.dim}: {y} has no tail guard")
            defined.update(defs(s))
            for v in defs(s):
                made[v] = (sid, segs[sid])
        del segs[sid]

    walk(prog.body, [])
    return problems


def verify_combo(progs: list[Program]) -> list[str]:
    """The cross-program rules of a combo kernel (sub-kernels dispatched by
    program id, no order among them): no storage written by two programs,
    none written by one and read by another. Each program verifies on its
    own; the hook declines the same two cases before emission."""
    problems: list[str] = []
    writers: dict[str, str] = {}
    readers: dict[str, OrderedSet[str]] = {}
    for prog in progs:
        for prm in prog.params:
            if prm.role in ("out", "inout"):  # codespell:ignore inout
                if prm.name in writers and writers[prm.name] != prog.name:
                    problems.append(
                        f"{prm.name}: written by {writers[prm.name]} and {prog.name}"
                    )
                writers.setdefault(prm.name, prog.name)
            if prm.role in ("in", "inout"):  # codespell:ignore inout
                readers.setdefault(prm.name, OrderedSet()).add(prog.name)
    for name, writer in writers.items():
        for reader in readers.get(name, ()):
            if reader != writer:
                problems.append(f"{name}: written by {writer}, read by {reader}")
    return problems


def default_other(dtype: Any) -> Any:
    """The `other` a load spells with no ops.masked value: TritonKernel.load's
    `other=0.0` whatever the dtype (an int or bool load reads 0.0 too),
    `other=0` for a float8_e4m3fn input stored as uint8 (CUDA before sm89)."""
    from ..codegen.triton_utils import use_uint8_triton_storage_for_cuda_float8_e4m3fn

    return 0 if use_uint8_triton_storage_for_cuda_float8_e4m3fn(dtype) else 0.0


def _outs(x: Any) -> str:
    return ", ".join(map(str, values(x)))


def _print(stmts: list[Any], lines: list[str], depth: int, loc: bool = False) -> None:
    pad = "  " * depth
    for s in stmts:
        if isinstance(s, Loop):
            iters = ", ".join(f"{a} = {i}" for a, i in zip(s.iter_args, s.inits))
            res = ", ".join(map(str, s.results))
            rng = f"  @{s.loc}" if loc else ""
            lines.append(f"{pad}loop {s.dim} iter({iters}) -> {res}:{rng}")
            _print(s.body, lines, depth + 1, loc)
            lines.append(f"{pad}  yield {', '.join(map(str, s.yields))}")
        elif isinstance(s, Masked):
            d = " direct" if s.direct else ""
            lines.append(f"{pad}masked {s.pred}{d} -> {s.result}:")
            _print(s.body, lines, depth + 1, loc)
        elif isinstance(s, Barrier):
            m = "" if s.mask is None else f", mask={s.mask}"
            lines.append(f"{pad}barrier {s.buf}[{s.index}]{m}")
        elif isinstance(s, Op):
            args = [str(a) for a in s.args]
            if not args:  # an effect op: its data is in the kwargs
                args = [f"{k}={v}" for k, v in s.kwargs.items()]
            lines.append(f"{pad}{s.out} = {s.name}({', '.join(args)})")
        elif isinstance(s, Load):
            m = "" if s.mask is None else f", mask={s.mask}, other={s.other}"
            lines.append(f"{pad}{s.out} = load {s.buf}[{s.index}]{m}")
        elif isinstance(s, Store):
            m = "" if s.mask is None else f", mask={s.mask}"
            mode = "" if s.mode is None else f", mode={s.mode}"
            lines.append(f"{pad}store {s.buf}[{s.index}] = {s.value}{m}{mode}")
        elif isinstance(s, Mask):
            lines.append(f"{pad}{s.out} = mask {s.dim}")
        elif isinstance(s, Splat):
            o = _outs(s.out)
            lines.append(f"{pad}{o} = splat({s.value}, dims {s.dims})")
        elif isinstance(s, Reduce):
            o, v = _outs(s.out), _outs(s.value)
            lines.append(f"{pad}{o} = {s.rtype}({v}, tile axes {s.axes})")
        elif isinstance(s, Fold):
            m = "" if s.mask is None else f", mask={s.mask}"
            o, a, v = _outs(s.out), _outs(s.acc), _outs(s.value)
            lines.append(f"{pad}{o} = fold {s.rtype}({a}, {v}{m})")
        elif isinstance(s, Scan):
            o, v = _outs(s.out), _outs(s.value)
            lines.append(f"{pad}{o} = scan {s.rtype}({v}, axis {s.axis})")
        elif isinstance(s, Sort):
            o, v = _outs(s.out), _outs(s.value)
            flags = f"stable={s.stable}, descending={s.descending}"
            lines.append(f"{pad}{o} = sort({v}, axis {s.axis}, {flags})")
        elif isinstance(s, LastLane):
            lines.append(f"{pad}{s.out} = last_lane({s.value}, axis {s.axis})")
        elif isinstance(s, Step):
            lines.append(f"{pad}{s.out} = step {s.dim}")


__all__ = [
    "verify_combo",
    "LastLane",
    "Step",
    "IR_KWARGS",
    "RANDOM_OPS",
    "RTYPES",
    "Barrier",
    "Dim",
    "Fold",
    "GridDim",
    "Index",
    "Load",
    "Loop",
    "Mask",
    "Masked",
    "Op",
    "Param",
    "Partial",
    "Program",
    "RType",
    "Reduce",
    "active_dims",
    "gathered",
    "Scan",
    "Sort",
    "Splat",
    "Store",
    "Value",
    "default_other",
    "defs",
    "index_derived",
    "live_statements",
    "lanes",
    "materialized",
    "ranges",
    "reads",
    "uses",
    "values",
    "verify",
    "walk",
]
