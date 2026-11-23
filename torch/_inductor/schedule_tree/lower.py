"""Schedule tree + member LoopBodys -> loopir.Program.

Lowering walks the tree and runs every member body once under a recording
ops handler. The only decisions made here are structural: which buffers stay
in registers, where a reduction's result lives (tile reduce vs. carried across
a sequential loop), split-reduction partials, which extra masks a bounded var
needs, and how a read of a produced buffer at other coordinates is served
(the producer is pointwise: it is recomputed at the consumer's coordinates,
using the slot decomposition legality proved).
"""

from __future__ import annotations

import dataclasses
from typing import Any, TYPE_CHECKING

import sympy

import torch
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import ModularIndexing

from .. import ir
from ..ops_handler import DefaultHandler
from ..utils import sympy_subs
from ..virtualized import V
from .loopir import (
    Dim,
    Fold,
    Load,
    Loop,
    Masked,
    Op,
    Param,
    Partial,
    Program,
    Reduce,
    Splat,
    Store,
)
from .structure import (
    Kernel,
    Leaf as TreeLeaf,
    Loop as TreeLoop,
    Member,
    MULTI_OUTPUT_REDUCTIONS,
)


if TYPE_CHECKING:
    from .realization import Realization


@dataclasses.dataclass
class Leaf:
    member: Member
    vars: list[
        tuple[sympy.Symbol, sympy.Expr, list[Dim]]
    ]  # (var, range, dims outer..inner)
    partial_over: Dim | None = (
        None  # grid dim this member nominally reduces: write a partial
    )

    @property
    def name(self) -> str:
        return self.member.name

    @property
    def reduced(self) -> list[Dim]:
        return [d for _, _, dims in self.vars[self.member.n_iter :] for d in dims]

    def exprs(self) -> list[sympy.Expr]:
        out = []
        for _, _, dims in self.vars:
            expr, stride = sympy.S.Zero, sympy.S.One
            for d in reversed(dims):
                expr, stride = expr + d.sym * stride, stride * d.extent
            out.append(expr)
        return out


_MULTI_OUTPUT = dict.fromkeys(MULTI_OUTPUT_REDUCTIONS, 2)


class _Recorder(DefaultHandler):
    def __init__(
        self, lw: Lowering, leaf: Leaf, loops: list[Loop], region: list[Any]
    ) -> None:
        self.lw, self.leaf, self.loops, self.region = lw, leaf, loops, region
        self.recomputing = 0

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if name in (
            "indirect_indexing",
            "scan",
            "sort",
            "bucketize",
            "partial_accumulate",
            "load_seed",
        ):
            raise NotImplementedError(f"schedule_tree: ops.{name}")
        out = self.lw.prog.value()
        self.lw.note_syms(*args)
        self.region.append(Op(name, args, kwargs, out))
        return out

    def masked(self, mask: Any, body: Any, other: Any) -> Any:
        saved, self.region = self.region, []
        result = body()
        sub, self.region = self.region, saved
        out = self.lw.prog.value()
        self.region.append(Masked(mask, sub, result, other, out))
        return out

    def load(self, name: str, index: sympy.Expr) -> Any:
        lw = self.lw
        if name not in lw.defs:
            out = lw.prog.value()
            lw.note_syms(index)
            self.region.append(Load(lw.param(name, "in"), index, out))
            return out
        value, store_index = lw.defs[name]
        if V.graph.sizevars.statically_known_equals(store_index, index):
            return value
        key = (name, index)
        if key in lw.recomputed:
            return lw.recomputed[key]
        producer, exprs, identity = lw.recompute_exprs(self.leaf, name, index)
        if identity:  # same coordinates on every write atom: the stored value itself
            lw.recomputed[key] = value
            return value
        if producer.member.is_reduction:
            raise NotImplementedError(
                f"schedule_tree: {self.leaf.name} reads reduction {name} at other coordinates"
            )
        self.recomputing += 1
        saved, self.leaf = self.leaf, producer
        lw.recompute_value = None
        try:
            producer.member.body(exprs, [])
        finally:
            self.leaf = saved
            self.recomputing -= 1
        value = lw.recompute_value
        if value is None:
            raise NotImplementedError(
                f"schedule_tree: recompute of {producer.name} produced no value"
            )
        lw.recomputed[key] = value
        return value

    def store(self, name: str, index: sympy.Expr, value: Any, mode: Any = None) -> None:
        if self.recomputing:
            self.lw.recompute_value = value
            return
        lw = self.lw
        lw.defs[name] = (value, index)
        if name in lw.internal:
            return
        if mode is not None:
            raise NotImplementedError(f"schedule_tree: store mode {mode}")
        if (hi := self.leaf.partial_over) is not None:
            ivars = self.leaf.vars[: self.leaf.member.n_iter]
            numel = sympy.Mul(*[r for _, r, dims in ivars if hi not in dims])
            rtype, _ = lw.dtypes[value]
            out = lw.renames.get(name, name)
            dtype = V.graph.get_dtype(out)
            ws_dtype = (
                torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
            )
            ws = Param(f"{out}_partial", "workspace", ws_dtype, [hi.extent, numel])
            lw.prog.params.append(ws)
            lw.prog.partials[out] = Partial(out, name, ws, rtype, dtype)
            buf, index = ws, index + numel * hi.sym
        else:
            buf = lw.param(name, "out")
        lw.note_syms(index)
        self.region.append(Store(buf, index, value, mode))

    def store_reduction(self, name: str, index: sympy.Expr, value: Any) -> None:
        self.store(name, index, value)

    def reduction(self, dtype: Any, src_dtype: Any, rtype: str, value: Any) -> Any:
        prog, reduced = self.lw.prog, self.leaf.reduced
        n_out = _MULTI_OUTPUT.get(rtype, 1)
        tile = [d for d in reduced if d.kind == "tile"]
        seq = [lp for lp in reversed(self.loops) if lp.dim in reduced]
        if n_out > 1 and seq:
            raise NotImplementedError(f"schedule_tree: {rtype} carried across a loop")
        if tile:
            out = (
                tuple(prog.value() for _ in range(n_out)) if n_out > 1 else prog.value()
            )
            self.region.append(Reduce(rtype, dtype, value, tile, out))
            value = out
        for lp in seq:  # innermost first; the rest of the member runs after that loop
            value = self.fold_across(lp, rtype, dtype, value)
        if n_out == 1:
            self.lw.dtypes[value] = (rtype, dtype)
        return value

    def fold_across(self, lp: Loop, rtype: str, dtype: Any, value: Any) -> Any:
        """Accumulate `value` across `lp` as an explicit iter arg: a full-tile
        identity splat before the loop, a Fold in the body yielded back, and the
        reduction over the loop axis of the result after the loop. Recording
        continues in the loop's parent region."""
        prog = self.lw.prog
        acc_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        inside = self.loops[: self.loops.index(lp) + 1]
        dims = [
            d
            for d in prog.dims
            if d.axis is not None
            and (d.kind != "seq" or any(d is l.dim for l in inside))
        ]
        init, acc, out, res, red = (prog.value() for _ in range(5))
        identity = ir.Reduction.default_accumulator(rtype, acc_dtype)
        parent = self.lw.parent_region[lp]
        at = next(i for i, s in enumerate(parent) if s is lp)
        parent.insert(at, Splat(identity, acc_dtype, dims, init))
        self.region.append(Fold(rtype, acc, value, out))
        lp.iter_args.append(acc)
        lp.inits.append(init)
        lp.yields.append(out)
        lp.results.append(res)
        self.region = parent
        parent.append(Reduce(rtype, dtype, res, [lp.dim], red))
        return red


class Lowering:
    """One tree walk: seq atoms open Loops, tile atoms add tensor axes, every
    member body runs once under _Recorder with its vars expressed in the dims."""

    def __init__(
        self,
        name: str,
        kernel: Kernel,
        real: Realization,
        internal: OrderedSet[str],
        renames: dict[str, str] | None = None,
    ) -> None:
        self.kernel = kernel
        self.real = real
        self.internal = OrderedSet(internal)
        self.renames = dict(renames or {})
        self.defs: dict[str, tuple[Any, sympy.Expr]] = {}
        self.dtypes: dict[Any, tuple[str, Any]] = {}
        self.recomputed: dict[tuple[str, sympy.Expr], Any] = {}
        self.recompute_value: Any = None
        self.leaves: dict[str, Leaf] = {}
        self.params: dict[str, Param] = {}
        self.syms: OrderedSet[sympy.Symbol] = OrderedSet()
        self.parent_region: dict[Loop, list[Any]] = {}
        self.prog = Program(name, real.dims)

    def param(self, name: str, role: str) -> Param:
        p = self.params.get(name)
        if p is None:
            buf = V.graph.get_buffer(name)
            p = Param(
                name,
                role,
                V.graph.get_dtype(name),
                list(buf.get_size()),
                list(buf.get_stride()),
            )
            self.params[name] = p
            self.prog.params.append(p)
        elif p.role != role:
            p.role = "inout"  # codespell:ignore inout
        return p

    def note_syms(self, *exprs: Any) -> None:
        for e in exprs:
            if isinstance(e, sympy.Expr):
                self.syms |= e.free_symbols

    def leaf(self, m: Member) -> Leaf:
        if m.name not in self.leaves:
            partial = self.kernel.partial_over.get(m.name)
            vars_ = [
                (v, m.ranges[v], [self.real.atom_dim[a] for a in m.atoms_of(v)])
                for v in m.vars
            ]
            self.leaves[m.name] = Leaf(
                m, vars_, self.real.atom_dim[partial] if partial else None
            )
        return self.leaves[m.name]

    def run(self) -> Program:
        self._walk(self.kernel.root, self.prog.body, [])
        for d in self.prog.dims:
            self.note_syms(d.extent, *d.bounds)
        dim_syms = OrderedSet(d.sym for d in self.prog.dims)
        for s in sorted(self.syms - dim_syms, key=str):
            self.prog.params.append(Param(str(s), "size", sym=s))
        return self.prog

    def _walk(self, children: list[Any], region: list[Any], loops: list[Loop]) -> None:
        for ch in children:
            if isinstance(ch, TreeLoop):
                dim = self.real.atom_dim[ch.atom]
                if dim.kind == "seq":
                    lp = Loop(dim)
                    region.append(lp)
                    self.parent_region[lp] = region
                    self._walk(ch.children, lp.body, loops + [lp])
                else:  # tile atoms add a tensor axis, not a loop
                    self._walk(ch.children, region, loops)
            elif isinstance(ch, TreeLeaf):
                self._leaf(self.leaf(ch.member), region, loops)
            else:
                raise AssertionError(f"unexpected tree node {ch!r}")

    def _leaf(self, leaf: Leaf, region: list[Any], loops: list[Loop]) -> None:
        exprs = leaf.exprs()
        for (var, rng, dims), expr in zip(leaf.vars, exprs):
            stride = sympy.Mul(*[d.extent for d in dims])
            if not V.graph.sizevars.statically_known_equals(stride, rng):
                bound = sympy.Lt(expr, rng)
                inner = [d for d in dims if d.kind != "grid"]
                if not inner:
                    raise NotImplementedError(
                        f"{leaf.name}: bound {bound} on a grid-only var"
                    )
                if bound not in inner[-1].bounds:
                    inner[-1].bounds.append(bound)
        n = leaf.member.n_iter
        with V.set_ops_handler(_Recorder(self, leaf, loops, region)):
            leaf.member.body(exprs[:n], exprs[n:])

    def recompute_exprs(
        self, consumer: Leaf, buf: str, index: sympy.Expr
    ) -> tuple[Leaf, list[sympy.Expr], bool]:
        """Producer leaf, its var values at the consumer's read coordinates, and
        whether those are exactly the producer's own coordinates."""
        c = consumer.member
        entry = self.kernel.edge_decomp.get((c.name, buf))
        if entry is None:
            raise NotImplementedError(
                f"schedule_tree: {c.name} reads {buf} without a proven edge"
            )
        producer, decomps = entry
        subs = dict(zip(c.vars, consumer.exprs()))
        decomp = None
        for orig, d in decomps.items():
            if sympy_subs(orig, subs) == index:
                decomp = d
                break
        if decomp is None:
            raise NotImplementedError(
                f"schedule_tree: no decomposition for {c.name} reading {buf}[{index}]"
            )
        atom_dim = self.real.atom_dim

        def slot(atom: str) -> sympy.Expr:
            off, parts, div, mod = decomp.get(atom, (0, [], 1, None))
            flat = sympy.Integer(off) + sum(
                (k * atom_dim[a].sym for a, k in parts), sympy.S.Zero
            )
            return flat if mod is None else ModularIndexing(flat, div, mod)

        identity = all(
            mod is None and off == 0 and len(parts) == 1 and parts[0] == (atom, 1)
            for atom, (off, parts, div, mod) in decomp.items()
        )
        exprs = []
        for v in producer.vars:
            exprs.append(
                sum(
                    (
                        p * slot(producer.digit_atom[(v, p)])
                        for p, _ in producer.var_digits[v]
                    ),
                    sympy.S.Zero,
                )
            )
        return self.leaf(producer), exprs, identity


def lower(
    name: str,
    kernel: Kernel,
    real: Realization,
    internal: OrderedSet[str],
    renames: dict[str, str] | None = None,
) -> Program:
    return Lowering(name, kernel, real, internal, renames).run()


__all__ = ["Leaf", "Lowering", "lower"]
