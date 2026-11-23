"""Schedule tree + member LoopBodys -> loopir.Program.

Lowering walks the tree and runs every member body once under a recording
ops handler. The only decisions made here are structural: which buffers stay
in registers, where a reduction's result lives (tile reduce vs. carried across
a sequential loop), split-reduction partials, the masks (one i1 value per dim
per region for its tail and bounds, and-ed onto the memory ops that index
that dim; `ops.masked` predicates are folded into the same values), and how a
read of a produced buffer at other coordinates is served (the producer is
pointwise: it is recomputed at the consumer's coordinates, using the slot
decomposition legality proved).
"""

from __future__ import annotations

import dataclasses
import functools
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
_CMP = {
    "lt": lambda a, b: sympy.Lt(a, b),
    "gt": lambda a, b: sympy.Lt(b, a),
    "le": lambda a, b: sympy.Le(a, b),
    "ge": lambda a, b: sympy.Le(b, a),
}


def _is_pow2(n: sympy.Expr) -> bool:
    return n.is_Integer and int(n) > 0 and (int(n) & (int(n) - 1)) == 0


class _Recorder(DefaultHandler):
    def __init__(
        self, lw: Lowering, leaf: Leaf, loops: list[Loop], region: list[Any]
    ) -> None:
        self.lw, self.leaf, self.loops, self.region = lw, leaf, loops, region
        self.recomputing = 0
        self.pred: Any = None  # conjunction of the enclosing ops.masked predicates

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
        return self.lw.op(self.region, name, args, kwargs)

    # -- masks: region-scoped CSE over the enclosing regions (outer values stay visible)

    def _scope(self) -> list[list[Any]]:
        regions = [self.lw.prog.body] + [lp.body for lp in self.loops]
        at = next(i for i, r in enumerate(regions) if r is self.region)
        return regions[: at + 1]

    def cse(self, key: tuple[Any, ...], make: Any) -> Any:
        cache = self.lw.cache
        for r in reversed(self._scope()):
            if (id(r), key) in cache:
                return cache[(id(r), key)]
        v = cache[(id(self.region), key)] = make()
        return v

    def conj(self, preds: list[Any]) -> Any:
        m = None
        for p in filter(None, preds):
            make = functools.partial(self.lw.op, self.region, "and_", (m, p))
            m = p if m is None else self.cse(("and", m, p), make)
        return m

    def mask_for(self, dims: list[Dim], *extra: Any) -> Any:
        return self.conj([self.lw.dim_mask[d] for d in dims] + list(extra))

    def index_dims(self, index: sympy.Expr) -> list[Dim]:
        return [d for d in self.lw.prog.dims if d.sym in index.free_symbols]

    def scope_dims(self) -> list[Dim]:
        return [
            d
            for d in self.lw.prog.dims
            if d.kind != "seq" or any(d is lp.dim for lp in self.loops)
        ]

    def masked(self, mask: Any, body: Any, other: Any) -> Any:
        """ops.masked lowered away: loads inside take the predicate on their
        mask, the result is where(pred, result, other). A predicate the active
        dim bounds already imply is dropped altogether; a result that is itself
        a load made here takes `other` directly."""
        if self.lw.implied(mask, self.scope_dims()):
            return body()
        saved, self.pred = self.pred, self.conj([self.pred, mask])
        start = len(self.region)
        try:
            result = body()
        finally:
            self.pred = saved
        for st in self.region[start:]:
            if isinstance(st, Load) and st.out is result:
                st.other = other
                return result
        return self.lw.op(self.region, "where", (mask, result, other), {})

    def load(self, name: str, index: sympy.Expr) -> Any:
        lw = self.lw
        if name not in lw.defs:
            buf = lw.param(name, "in")
            mask = self.mask_for(self.index_dims(index), self.pred)

            def make() -> Any:
                lw.note_syms(index)
                other = 0.0 if buf.dtype.is_floating_point else 0
                out = lw.prog.value()
                self.region.append(Load(buf, index, mask, other, out))
                return out

            return self.cse(("load", buf, index, mask), make)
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
        mask = self.mask_for(self.index_dims(index))
        self.region.append(Store(buf, index, value, mask, mode))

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
            value = self.identity_outside(self.mask_for(tile), rtype, src_dtype, value)
            out = (
                tuple(prog.value() for _ in range(n_out)) if n_out > 1 else prog.value()
            )
            self.region.append(Reduce(rtype, dtype, value, tile, out))
            value = out
        done = list(tile)
        for lp in seq:  # innermost first; the rest of the member runs after that loop
            value = self.fold_across(lp, rtype, dtype, value, done)
            done.append(lp.dim)
        if n_out == 1:
            self.lw.dtypes[value] = (rtype, dtype)
        return value

    def identity_outside(self, mask: Any, rtype: str, dtype: Any, value: Any) -> Any:
        if mask is None:
            return value
        identity = ir.Reduction.default_accumulator(rtype, dtype)
        if isinstance(identity, (tuple, list)):
            identity = identity[0]
        return self.lw.op(self.region, "where", (mask, value, identity), {})

    def fold_across(
        self, lp: Loop, rtype: str, dtype: Any, value: Any, done: list[Dim]
    ) -> Any:
        """Accumulate `value` across `lp` as an explicit iter arg: an identity
        splat before the loop over the dims the value still spans (not the
        `done` dims it was already reduced over), a Fold in the body yielded
        back, and the reduction over the loop axis of the result after the
        loop. Recording continues in the loop's parent region."""
        prog = self.lw.prog
        acc_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        inside = self.loops[: self.loops.index(lp) + 1]
        dims = [
            d
            for d in prog.dims
            if d.axis is not None
            and not any(d is x for x in done)
            and (d.kind != "seq" or any(d is l.dim for l in inside))
        ]
        value = self.identity_outside(self.mask_for(dims), rtype, acc_dtype, value)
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
        self.dim_mask: dict[
            Dim, Any
        ] = {}  # per dim: its tail/bounds predicate, or None
        self.cache: dict[tuple[Any, ...], Any] = {}  # (id(region), key) -> Value
        self.expr_of: dict[Any, sympy.Expr] = {}  # index_expr / constant Values
        self.pred_of: dict[Any, Any] = {}  # comparisons of those, as sympy relations
        self.prog = Program(name, real.dims)

    def op(
        self, region: list[Any], name: str, args: tuple[Any, ...], kwargs: Any = None
    ) -> Any:
        out = self.prog.value()
        self.note_syms(*args)
        region.append(Op(name, args, kwargs or {}, out))
        if name in ("index_expr", "constant"):
            self.expr_of[out] = sympy.sympify(args[0])
        elif name in _CMP and all(a in self.expr_of for a in args):
            self.pred_of[out] = _CMP[name](self.expr_of[args[0]], self.expr_of[args[1]])
        elif name == "and_" and all(a in self.pred_of for a in args):
            self.pred_of[out] = sympy.And(self.pred_of[args[0]], self.pred_of[args[1]])
        return out

    def implied(self, pred: Any, dims: list[Dim]) -> bool:
        """Is `pred` (an i1 Value) entailed by the tails and bounds of `dims`?"""
        rel = self.pred_of.get(pred)
        if rel is None:
            return False
        known = [sympy.Lt(d.sym, d.extent) for d in dims] + [
            b for d in dims for b in d.bounds
        ]
        eq = V.graph.sizevars.statically_known_equals
        return all(
            any(
                type(r) is type(k) and eq(r.lhs, k.lhs) and eq(r.rhs, k.rhs)
                for k in known
            )
            for r in (rel.args if isinstance(rel, sympy.And) else [rel])
        )

    def define_mask(self, d: Dim, region: list[Any]) -> None:
        """A tile's block is next_pow2(extent), so only a non-pow2 extent has a
        tail; a seq or blocked grid dim has one unless every config's block
        divides the extent; scalar grid dims never do. Bounds come from vars
        whose range the dims overrun."""
        if d.kind == "grid" and not d.blocked:
            tail = False
        elif d.kind == "tile":
            tail = not _is_pow2(d.extent)
        else:
            tail = not d.extent.is_Integer or any(
                int(d.extent) % c.blocks[d.name] for c in self.real.configs
            )
        preds = [sympy.Lt(d.sym, d.extent)] if tail else []
        m = None
        for b in preds + d.bounds:
            lhs = self.op(region, "index_expr", (b.lhs, torch.int32))
            if b.rhs.is_number:
                rhs = self.op(region, "constant", (int(b.rhs), torch.int32))
            else:
                rhs = self.op(region, "index_expr", (b.rhs, torch.int32))
            v = self.op(region, "lt", (lhs, rhs))
            m = v if m is None else self.op(region, "and_", (m, v))
        self.dim_mask[d] = m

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
        for m in self.kernel.members:
            self.bound(self.leaf(m))
        for d in self.prog.dims:
            if d.kind != "seq":
                self.define_mask(d, self.prog.body)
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
                    self.define_mask(dim, lp.body)
                    self._walk(ch.children, lp.body, loops + [lp])
                else:  # tile atoms add a tensor axis, not a loop
                    self._walk(ch.children, region, loops)
            elif isinstance(ch, TreeLeaf):
                self._leaf(self.leaf(ch.member), region, loops)
            else:
                raise AssertionError(f"unexpected tree node {ch!r}")

    def bound(self, leaf: Leaf) -> None:
        for (var, rng, dims), expr in zip(leaf.vars, leaf.exprs()):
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

    def _leaf(self, leaf: Leaf, region: list[Any], loops: list[Loop]) -> None:
        exprs = leaf.exprs()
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
