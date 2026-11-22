"""Transient per-kernel loop form the schedule tree lowers to.

A Program is dims plus a statement list. Structure (grid dims, tile dims,
sequential loops with carried accumulators, tile reductions, masked regions)
is explicit; elementwise math stays opaque (`Op` = one ops-handler call), so
a backend emitter hands it to its existing ops handler unchanged. Nothing
here names a backend: block names, program ids and mask variables are the
emitter's business.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import sympy

from torch.utils._ordered_set import OrderedSet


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
class Value:
    id: int

    def __repr__(self) -> str:
        return f"%{self.id}"


@dataclasses.dataclass
class Op:
    name: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    out: Value


@dataclasses.dataclass
class Load:
    buf: str
    index: sympy.Expr
    out: Value


@dataclasses.dataclass
class Store:
    buf: str
    index: sympy.Expr
    value: Value
    mode: Any = None


@dataclasses.dataclass
class Reduce:  # over tile axes; result keeps dims (size 1 on reduced axes)
    rtype: str
    dtype: Any
    value: Value
    dims: list[Dim]
    out: Value


@dataclasses.dataclass
class Carry:  # fold value into an accumulator across a sequential loop
    rtype: str
    dtype: Any
    value: Value
    loop: Loop
    out: Value  # defined after the loop


@dataclasses.dataclass
class Masked:  # ops.masked: region evaluated under mask, else `other`
    mask: Any
    body: list[Any]
    result: Value
    other: Any
    out: Value


@dataclasses.dataclass
class Loop:
    dim: Dim
    body: list[Any] = dataclasses.field(default_factory=list)
    post: list[Any] = dataclasses.field(default_factory=list)
    carries: list[Carry] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class Program:
    name: str
    dims: list[Dim]
    body: list[Any] = dataclasses.field(default_factory=list)
    internal: OrderedSet[str] = dataclasses.field(
        default_factory=OrderedSet
    )  # register buffers
    workspaces: dict[str, tuple[Any, list[sympy.Expr]]] = dataclasses.field(
        default_factory=dict
    )
    partials: dict[str, Any] = dataclasses.field(default_factory=dict)
    _n: int = 0

    def value(self) -> Value:
        self._n += 1
        return Value(self._n)

    @property
    def grid(self) -> list[Dim]:
        return [d for d in self.dims if d.kind == "grid"]

    def __str__(self) -> str:
        lines = [f"program {self.name} grid {self.grid} dims {self.dims}"]
        if self.internal:
            lines.append(f"  internal (register) buffers: {sorted(self.internal)}")
        for d in self.dims:
            for b in d.bounds:
                lines.append(f"  bound {d}: {b}")
        _print(self.body, lines, 1)
        return "\n".join(lines)


def _print(stmts: list[Any], lines: list[str], depth: int) -> None:
    pad = "  " * depth
    for s in stmts:
        if isinstance(s, Loop):
            lines.append(f"{pad}loop {s.dim} carried {[c.out for c in s.carries]}:")
            _print(s.body, lines, depth + 1)
            if s.post:
                lines.append(f"{pad}after {s.dim}:")
                _print(s.post, lines, depth + 1)
        elif isinstance(s, Op):
            lines.append(f"{pad}{s.out} = {s.name}({', '.join(map(str, s.args))})")
        elif isinstance(s, Load):
            lines.append(f"{pad}{s.out} = load {s.buf}[{s.index}]")
        elif isinstance(s, Store):
            lines.append(f"{pad}store {s.buf}[{s.index}] = {s.value}")
        elif isinstance(s, Reduce):
            lines.append(f"{pad}{s.out} = {s.rtype}({s.value}, tile axes {s.dims})")
        elif isinstance(s, Carry):
            lines.append(
                f"{pad}{s.out} = carry {s.rtype}({s.value}) across {s.loop.dim}"
            )
        elif isinstance(s, Masked):
            lines.append(f"{pad}{s.out} = masked({s.mask}, other={s.other}):")
            _print(s.body, lines, depth + 1)
            lines.append(f"{pad}  -> {s.result}")


__all__ = [
    "Carry",
    "Dim",
    "Load",
    "Loop",
    "Masked",
    "Op",
    "Program",
    "Reduce",
    "Store",
    "Value",
]
