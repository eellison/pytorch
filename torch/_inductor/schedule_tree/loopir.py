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

from torch.utils._ordered_set import OrderedSet


if TYPE_CHECKING:
    import torch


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
    """A loop index carved out of a dim: (dim // divisor) % length. Indices
    are the symbols the program's index expressions are written in; several
    indices can share one dim (Inductor's x0 = xindex % 128, x1 = xindex // 128)."""

    name: str
    dim: Dim
    divisor: sympy.Expr = sympy.S.One
    length: sympy.Expr | None = None  # None: the whole dim

    def __post_init__(self) -> None:
        self.divisor = sympy.sympify(self.divisor)
        self.length = (
            self.dim.extent if self.length is None else sympy.sympify(self.length)
        )
        self.sym = sympy.Symbol(f"i_{self.name}", integer=True, nonnegative=True)

    def __repr__(self) -> str:
        if self.divisor == 1 and self.length == self.dim.extent:
            return f"{self.name}={self.dim.name}"
        return f"{self.name}=({self.dim.name}//{self.divisor})%{self.length}"


@dataclasses.dataclass(eq=False)
class Param:
    name: str
    role: str  # 'in' | 'out' | 'inout' | 'workspace' | 'size'  # codespell:ignore inout
    dtype: torch.dtype | None = None  # None for size params
    shape: list[sympy.Expr] = dataclasses.field(default_factory=list)
    stride: list[sympy.Expr] | None = None  # None: contiguous or unknown
    sym: sympy.Symbol | None = None  # size params: the symbol the body uses

    def __repr__(self) -> str:
        return self.name

    def describe(self) -> str:
        if self.role == "size":
            return f"size {self.name}"
        s = f"{self.role} {self.name}: {self.dtype}{list(self.shape)}"
        return s if self.stride is None else f"{s} stride {list(self.stride)}"


@dataclasses.dataclass(eq=False)
class Value:
    id: int

    def __repr__(self) -> str:
        return f"%{self.id}"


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
    mask: Value | None
    other: Any
    out: Value
    in_reduction: bool = True  # issued inside a reduction's iteration space


@dataclasses.dataclass(eq=False)
class Store:
    buf: Param
    index: sympy.Expr
    value: Value
    mask: Value | None
    mode: Any = None
    reduction: bool = False  # a reduction node's own store (ops.store_reduction)


@dataclasses.dataclass(eq=False)
class Mask:  # i1 tile: the lanes of `dim` inside its extent (its tail predicate)
    dim: Dim
    out: Value


@dataclasses.dataclass(eq=False)
class Splat:  # a constant tile spanning `dims` (size 1 on the others)
    value: Any
    dtype: torch.dtype
    dims: list[Dim]
    out: Value


@dataclasses.dataclass(eq=False)
class Reduce:  # over tile axes, every lane; result keeps dims (size 1 on reduced axes)
    rtype: str
    dtype: Any
    value: Value
    dims: list[Dim]
    out: Value


@dataclasses.dataclass(eq=False)
class Fold:  # out = combine_rtype(acc, value) on the lanes of `mask`, acc elsewhere
    rtype: str
    acc: Value
    value: Value
    out: Value
    mask: Value | None = None


@dataclasses.dataclass(eq=False)
class Loop:
    """loop dim iter(%arg = %init, ...) -> %result, ...: body ends with
    yield; results are defined after the loop."""

    dim: Dim
    iter_args: list[Value] = dataclasses.field(default_factory=list)
    inits: list[Value] = dataclasses.field(default_factory=list)
    body: list[Any] = dataclasses.field(default_factory=list)
    yields: list[Value] = dataclasses.field(default_factory=list)
    results: list[Value] = dataclasses.field(default_factory=list)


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
    _n: int = 0

    def value(self) -> Value:
        self._n += 1
        return Value(self._n)

    @property
    def grid(self) -> list[Dim]:
        return [d for d in self.dims if d.kind == "grid"]

    def index_dims(self, expr: sympy.Expr) -> list[Dim]:
        """Dims of the indices an expression uses, in program dim order."""
        syms = expr.free_symbols
        used = OrderedSet(i.dim for i in self.indices if i.sym in syms)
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
            n[s.value] += 1
        elif isinstance(s, Fold):
            n.update((s.acc, s.value) + ((s.mask,) if s.mask is not None else ()))
        elif isinstance(s, Loop):
            n.update(s.inits)
            n += uses(s.body)
            n.update(s.yields)
    return n


def _print(stmts: list[Any], lines: list[str], depth: int) -> None:
    pad = "  " * depth
    for s in stmts:
        if isinstance(s, Loop):
            iters = ", ".join(f"{a} = {i}" for a, i in zip(s.iter_args, s.inits))
            res = ", ".join(map(str, s.results))
            lines.append(f"{pad}loop {s.dim} iter({iters}) -> {res}:")
            _print(s.body, lines, depth + 1)
            lines.append(f"{pad}  yield {', '.join(map(str, s.yields))}")
        elif isinstance(s, Op):
            lines.append(f"{pad}{s.out} = {s.name}({', '.join(map(str, s.args))})")
        elif isinstance(s, Load):
            m = "" if s.mask is None else f", mask={s.mask}, other={s.other}"
            lines.append(f"{pad}{s.out} = load {s.buf}[{s.index}]{m}")
        elif isinstance(s, Store):
            m = "" if s.mask is None else f", mask={s.mask}"
            lines.append(f"{pad}store {s.buf}[{s.index}] = {s.value}{m}")
        elif isinstance(s, Mask):
            lines.append(f"{pad}{s.out} = mask {s.dim}")
        elif isinstance(s, Splat):
            lines.append(f"{pad}{s.out} = splat({s.value}, {s.dtype}, dims {s.dims})")
        elif isinstance(s, Reduce):
            lines.append(f"{pad}{s.out} = {s.rtype}({s.value}, tile axes {s.dims})")
        elif isinstance(s, Fold):
            m = "" if s.mask is None else f", mask={s.mask}"
            lines.append(f"{pad}{s.out} = fold {s.rtype}({s.acc}, {s.value}{m})")


__all__ = [
    "Dim",
    "Fold",
    "Index",
    "Load",
    "Loop",
    "Mask",
    "Op",
    "Param",
    "Partial",
    "Program",
    "Reduce",
    "Splat",
    "Store",
    "Value",
    "uses",
]
