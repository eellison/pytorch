"""Transient per-kernel loop form the schedule tree lowers to.

A Program is a signature (ordered params), dims and a statement list.
Structure (grid dims, tile dims, scf.for-like sequential loops with explicit
iter args / yields / results, tile reductions, masked regions) is explicit;
elementwise math stays opaque (`Op` = one ops-handler call), so a backend
emitter hands it to its existing ops handler unchanged. Nothing here names a
backend: block names, program ids and mask variables are the emitter's
business.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from typing import Any, TYPE_CHECKING

import sympy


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
        self.sym = sympy.Symbol(f"d_{self.name}", integer=True, nonnegative=True)

    def __repr__(self) -> str:
        return f"{self.name}[{self.extent}]"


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
class Load:
    buf: Param
    index: sympy.Expr
    out: Value


@dataclasses.dataclass(eq=False)
class Store:
    buf: Param
    index: sympy.Expr
    value: Value
    mode: Any = None


@dataclasses.dataclass(eq=False)
class Splat:  # a constant tile spanning `dims` (size 1 on the others)
    value: Any
    dtype: torch.dtype
    dims: list[Dim]
    out: Value


@dataclasses.dataclass(eq=False)
class Reduce:  # over tile axes; result keeps dims (size 1 on reduced axes)
    rtype: str
    dtype: Any
    value: Value
    dims: list[Dim]
    out: Value


@dataclasses.dataclass(eq=False)
class Fold:  # out = combine_rtype(acc, value); lanes outside the dims' bounds contribute the identity
    rtype: str
    acc: Value
    value: Value
    out: Value


@dataclasses.dataclass(eq=False)
class Masked:  # ops.masked: region evaluated under mask, else `other`
    mask: Any
    body: list[Any]
    result: Value
    other: Any
    out: Value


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
    body: list[Any] = dataclasses.field(default_factory=list)
    partials: dict[str, Partial] = dataclasses.field(default_factory=dict)
    _n: int = 0

    def value(self) -> Value:
        self._n += 1
        return Value(self._n)

    @property
    def grid(self) -> list[Dim]:
        return [d for d in self.dims if d.kind == "grid"]

    def __str__(self) -> str:
        lines = [f"program {self.name} grid {self.grid} dims {self.dims}"]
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
        elif isinstance(s, (Store, Reduce)):
            n[s.value] += 1
        elif isinstance(s, Fold):
            n.update((s.acc, s.value))
        elif isinstance(s, Masked):
            n.update(walk(s.mask))
            n += uses(s.body)
            n[s.result] += 1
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
            lines.append(f"{pad}{s.out} = load {s.buf}[{s.index}]")
        elif isinstance(s, Store):
            lines.append(f"{pad}store {s.buf}[{s.index}] = {s.value}")
        elif isinstance(s, Splat):
            lines.append(f"{pad}{s.out} = splat({s.value}, {s.dtype}, dims {s.dims})")
        elif isinstance(s, Reduce):
            lines.append(f"{pad}{s.out} = {s.rtype}({s.value}, tile axes {s.dims})")
        elif isinstance(s, Fold):
            lines.append(f"{pad}{s.out} = fold {s.rtype}({s.acc}, {s.value})")
        elif isinstance(s, Masked):
            lines.append(f"{pad}{s.out} = masked({s.mask}, other={s.other}):")
            _print(s.body, lines, depth + 1)
            lines.append(f"{pad}  -> {s.result}")


__all__ = [
    "Dim",
    "Fold",
    "Load",
    "Loop",
    "Masked",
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
