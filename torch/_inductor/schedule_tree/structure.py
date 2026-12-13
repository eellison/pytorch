"""Kernel structure: dims, roles, split/merge unification, the tree, placement.

Every member node's loop vars and every buffer coordinate are refined into
mixed-radix splits until all accesses agree; splits linked by an access are
unioned into atoms ("the same loop dim" across nodes). Splits such as
D -> D/G x G or rows -> chunks x rows_per_chunk fall out of this. Extents are
sympy expressions: a var whose range is not a multiple of its split chain gets
a bounded (ceil) top split, which is the shape every dynamic split has.

Per node an atom is parallel (the node's output varies along it) or reduced.
A kernel is the set of grid atoms (parallel for every member) plus a tree of
Loop(atom) / Leaf(member). One rule places each member: descend into the last
loop that holds its producers while the loop atom is one the member iterates
and every producer inside is parallel along it; then append the member's
remaining loops. Atoms may reject a fusion but never approve one: legality is
checked on the real indices afterwards (legality.py).
"""

from __future__ import annotations

import collections
import contextlib
import copy
import dataclasses
import itertools
import weakref
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple

import sympy

import torch
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv, Identity, ModularIndexing
from torch.utils._sympy.symbol import symbol_is_type, SymT

from .. import config
from ..dependencies import StarDep
from ..loop_body import LoopBody, MemoryUsageType
from ..virtualized import V
from .window import window_reduction


# the comparator's memo across the Cmp instances of one post-pass: a
# question's answer depends on the sizevars' facts and the expressions
# alone, the post-pass adds no fact (its questions are statically_known_*),
# and it asks the same questions for every pair of a repeated tower (the
# internal corpus: 37M `norm` calls in one graph's post-pass, 60% of its
# compile time, in Kernel.__init__'s unify and legality). Outside the scope
# nothing is memoized (a test changes a range between two questions)
_CMP_MEMO: dict[str, dict[tuple[Any, ...], Any] | None] = {"shared": None}


@contextlib.contextmanager
def shared_cmp_memo() -> Iterator[None]:
    outer = _CMP_MEMO["shared"]
    _CMP_MEMO["shared"] = {}
    try:
        yield
    finally:
        _CMP_MEMO["shared"] = outer


class Cmp:
    """Symbolic comparisons on extents and strides; unknown is never True."""

    def __init__(self) -> None:
        self.sv = V.graph.sizevars
        self.memo = _CMP_MEMO["shared"]

    def _memo(self, key: tuple[Any, ...], compute: Callable[[], Any]) -> Any:
        if self.memo is None:
            return compute()
        if key not in self.memo:
            self.memo[key] = compute()
        return self.memo[key]

    def _relax(self, e: sympy.Expr, upper: bool) -> sympy.Expr | None:
        return self._memo(("relax", e, upper), lambda: self._relax_(e, upper))

    def _relax_(self, e: sympy.Expr, upper: bool) -> sympy.Expr | None:
        """An upper (lower) bound of e with its FloorDivs removed: floor(n/d)
        is at most n/d and at least (n - d + 1)/d for an integer n and d >= 1.
        Which bound a FloorDiv takes follows the sign of its occurrence (one
        under a negative coefficient takes the other bound: s - s//2 is at
        most s - (s-1)/2, not s - s/2), so a FloorDiv under a factor whose
        sign is not proved, a denominator not proved >= 1, or any function
        other than a sum, product, Min or Max around it gives None."""
        if not e.has(FloorDiv):
            return e
        if isinstance(e, FloorDiv):
            n, d = e.args
            if d.has(FloorDiv) or not self.sv.statically_known_geq(d, 1):
                return None
            n = self._relax(n, upper)
            if n is None:
                return None
            return n / d if upper else (n - d + 1) / d
        if isinstance(e, sympy.Add) or type(e).__name__ in ("Max", "Min"):
            parts = [self._relax(t, upper) for t in e.args]
            if any(part is None for part in parts):
                return None
            return sympy.Add(*parts) if isinstance(e, sympy.Add) else type(e)(*parts)
        if isinstance(e, sympy.Mul):
            coeff, rest = e.as_coeff_Mul()
            factors = sympy.Mul.make_args(rest)
            inner = [f for f in factors if f.has(FloorDiv)]
            outer = [f for f in factors if not f.has(FloorDiv)]
            if len(inner) != 1 or not all(
                self.sv.statically_known_geq(f, 0) for f in outer
            ):
                return None
            r = self._relax(inner[0], upper if coeff > 0 else not upper)
            return None if r is None else coeff * sympy.Mul(*outer) * r
        return None

    def norm(self, e: Any) -> sympy.Expr:
        """Exact size divisions in their integer spelling (canon_size), and
        the `Max(1, x)` clamp Inductor puts on dynamic sizes dropped when x
        is provably at least 1 (the clamp is then the identity), so places,
        strides and sizes spelled with and without it compare equal."""
        e = sympy.sympify(e)
        return self._memo(("norm", e), lambda: self._drop_clamps(self.canon_size(e)))

    def _drop_clamps(self, e: sympy.Expr) -> sympy.Expr:
        def is_max1(f: Any) -> bool:
            # sympy's Max and torch's own (torch.utils._sympy.functions.Max)
            return (
                isinstance(f, sympy.Basic)
                and type(f).__name__ == "Max"
                and len(f.args) == 2
                and 1 in f.args
            )

        if not any(is_max1(f) for f in sympy.preorder_traversal(e)):
            return e
        return e.replace(
            is_max1,
            lambda f: next(x for x in f.args if x != 1)
            if self._rel(1, next(x for x in f.args if x != 1), False, False)
            else f,
        )

    def eq(self, a: Any, b: Any) -> bool:
        if a == b or self.sv.statically_known_equals(a, b):
            return True
        a, b = self.norm(a), self.norm(b)
        if a == b or self.sv.statically_known_equals(a, b):
            return True
        # 32*(s//32) and s, (s + 31)//32 and s//32, under the view's guard
        return sympy.expand(self.rational(a) - self.rational(b)) == 0

    def _rel(self, a: Any, b: Any, strict: bool, normalize: bool = True) -> bool:
        a, b = sympy.sympify(a), sympy.sympify(b)
        key = ("rel", a, b, strict, normalize)
        return self._memo(key, lambda: self._rel_(a, b, strict, normalize))

    def _rel_(
        self, a: sympy.Expr, b: sympy.Expr, strict: bool, normalize: bool
    ) -> bool:
        if normalize:
            a, b = self.norm(a), self.norm(b)
        if a == b:
            return not strict
        # a positive multiple of d is at least d: 1 <= n // d when d | n, n >= 1
        if (
            not strict
            and a == 1
            and isinstance(b, FloorDiv)
            and self.divides(b.args[1], b.args[0])
            and self._rel(1, b.args[0], False, False)
            and self._rel(1, b.args[1], False, False)
        ):
            return True
        # x <= x * ceil(n / d): the ceil (n + d - 1) // d of a size n >= 1 in
        # chunks of d >= 1 is at least 1 (n >= d need not hold), and x >= 0
        geq = self.sv.statically_known_geq
        for f in () if strict else sympy.Mul.make_args(b):
            if isinstance(f, FloorDiv) and a * f == b:
                n, d = sympy.expand(f.args[0] - f.args[1] + 1), f.args[1]
                if geq(a, 0) and geq(n, 1) and geq(d, 1):
                    return True
        if (self.sv.statically_known_lt if strict else self.sv.statically_known_leq)(
            a, b
        ):
            return True
        # relax FloorDivs, then bound the difference (ranges of a and b alone
        # cannot show ceil(s/256) < s; their difference can)
        lo_b, hi_a = self._relax(b, False), self._relax(a, True)
        if lo_b is None or hi_a is None:
            return False
        diff = sympy.expand(lo_b - hi_a)
        if diff.free_symbols:
            return (
                self.sv.statically_known_gt if strict else self.sv.statically_known_geq
            )(diff, 0)
        return bool(diff > 0) if strict else bool(diff >= 0)

    def leq(self, a: Any, b: Any) -> bool:
        return self._rel(a, b, False)

    def lt(self, a: Any, b: Any) -> bool:
        return self._rel(a, b, True)

    def divides(self, p: Any, q: Any) -> bool:
        key = ("divides", sympy.sympify(p), sympy.sympify(q))
        return self._memo(
            key,
            lambda: self.sv.statically_known_multiple_of(q, p)
            or self.exact_div(q, p) is not None,
        )

    def exact_div(self, n: Any, d: Any) -> sympy.Expr | None:
        """n / d in integer form (a polynomial, or FloorDiv(num, den) of the
        reduced fraction) when d > 0 divides n, else None. Divisibility is
        the shape env's: a multiple_of fact, or the equality num ==
        den*(num//den) a view's guard states (Eq(4096*s, 131072*(s//32)) is
        not turned into Mod(s, 32) == 0 by the shape env). Exact FloorDivs
        inside n and d are rationals while proving, never in the result."""
        n, d = sympy.sympify(n), sympy.sympify(d)
        key = ("exact_div", n, d)
        return self._memo(key, lambda: self._exact_div(n, d))

    def _exact_div(self, n: sympy.Expr, d: sympy.Expr) -> sympy.Expr | None:
        n, d = self._drop_clamps(n), self._drop_clamps(d)
        if d == 0 or not self.sv.statically_known_gt(d, 0):
            return None
        num, den = _fraction(self.rational(n) / self.rational(d))
        if not (_integral(num) and _integral(den)):
            return (
                None  # a proof-only rational under a function (FloorDiv(s/32 + 1, 2))
            )
        if den == 1:
            return sympy.expand(num)
        if not self.sv.statically_known_gt(den, 0):
            return None
        # a view's guard states num == m*(num//m) for its own m (32 for
        # x.view(s // 32, 32, ...)); a multiple m of den proves den | num too
        mults = [den * 2**j for j in range(7)] if den.is_Integer else [den]
        if self.sv.statically_known_multiple_of(num, den) or any(
            self.sv.statically_known_equals(num, m * FloorDiv(num, m)) for m in mults
        ):
            return FloorDiv(num, den)
        return None

    def rational(self, e: Any) -> sympy.Expr:
        """e with every exact size FloorDiv a rational: for proofs only (the
        printer has no spelling for s/32)."""
        e = sympy.sympify(e)
        if not e.has(FloorDiv):
            return e
        key = ("rational", e)
        return self._memo(key, lambda: self._rational(e))

    def _rational(self, e: sympy.Expr) -> sympy.Expr:
        def sub(f: FloorDiv) -> sympy.Expr:
            if self.exact_div(*f.args) is None:
                return f
            n, d = (self.rational(a) for a in f.args)
            return n / d

        return e.replace(lambda f: isinstance(f, FloorDiv), sub)

    def canon_size(self, e: Any) -> sympy.Expr:
        """One integer spelling of size expressions with exact divisions:
        (n + c)//d is n//d when d | n and 0 <= c < d, the reduced fraction's
        FloorDiv(num, den) or polynomial when d | n, and a term k*(n//d) of a
        sum is (k/d)*n when that is a polynomial. Every rewrite is an
        identity for integers, so node vars may appear (FloorDiv(2*v, 2) is
        v); no range of theirs is used."""
        e = sympy.sympify(e)
        if not e.has(FloorDiv):
            return e
        key = ("canon_size", e)
        return self._memo(key, lambda: self._canon_size(e))

    def _canon_size(self, e: sympy.Expr) -> sympy.Expr:
        def floor(f: FloorDiv) -> sympy.Expr:
            n, d = f.args
            q = self.exact_div(n, d)
            if q is not None:
                return q
            c = sum((t for t in sympy.Add.make_args(n) if t.is_number), sympy.S.Zero)
            if (
                c != 0
                and self._rel(0, c, False, False)
                and self._rel(c, d, True, False)
            ):
                q = self.exact_div(n - c, d)
                if q is not None:
                    return q
            return f

        e = e.replace(lambda f: isinstance(f, FloorDiv), floor)
        if not e.has(FloorDiv) or not isinstance(e, (sympy.Add, sympy.Mul)):
            return e
        out = []
        for t in sympy.Add.make_args(sympy.expand(e)):
            if t.has(FloorDiv):
                num, den = _fraction(self.rational(t))
                if den == 1 and _integral(num):
                    t = sympy.expand(num)
            out.append(t)
        return sympy.Add(*out)

    def div(self, q: Any, p: Any) -> sympy.Expr:
        """q / p for a p known to divide q; the integer spelling when the
        division is proved exact (an atom of s//32 rows, not s/32: sizes
        reach the lowering and the printer)."""
        key = ("div", sympy.sympify(q), sympy.sympify(p))

        def compute() -> sympy.Expr:
            exact = self.exact_div(q, p)
            if exact is not None:
                return exact
            return self.sv.simplify(sympy.cancel(self.norm(q) / self.norm(p)))

        return self._memo(key, compute)

    def order(self, items: list[Any]) -> list[Any] | None:
        """Sort expressions non-decreasingly (ties allowed: a split may have
        size 1); None if some pair is incomparable."""
        out: list[Any] = []
        for x in items:
            for i, y in enumerate(out):
                if self.leq(x, y):
                    out.insert(i, x)
                    break
                if not self.leq(y, x):
                    return None
            else:
                out.append(x)
        return out


def _fraction(e: sympy.Expr) -> tuple[sympy.Expr, sympy.Expr]:
    """(num, den) of e over one denominator (cancel alone leaves s/32 + 31/32,
    whose fraction() is the sum over 1)."""
    return sympy.fraction(sympy.together(sympy.cancel(e)))


def _integral(e: sympy.Expr) -> bool:
    """No non-integer rational and no negative power anywhere in e: the
    spelling an index or a size may take (a rational inside a FloorDiv or a
    Min would print as float arithmetic)."""
    return all(r.is_Integer for r in e.atoms(sympy.Rational)) and not any(
        p.exp.is_negative for p in e.atoms(sympy.Pow)
    )


def _size_expr(e: sympy.Expr, vars_: OrderedSet[sympy.Symbol]) -> bool:
    """True when e mentions no node var (sizes and constants only)."""
    return not (sympy.sympify(e).free_symbols & vars_)


def _norm_div(e: sympy.Expr, vars_: OrderedSet[sympy.Symbol], cmp: Cmp) -> sympy.Expr:
    """FloorDiv(a*v + b, c) == FloorDiv(v, c/a) exactly when a | c and 0 <= b < a;
    a, b, c may be size expressions (proved through cmp, never a guard)."""
    if not isinstance(e, (FloorDiv, ModularIndexing)):
        return e
    base, div = e.args[0], e.args[1]
    lin = sympy.expand(base)
    syms = list(lin.free_symbols & vars_)
    if len(syms) != 1 or not _size_expr(div, vars_):
        return e
    v = syms[0]
    try:
        p = sympy.Poly(lin, v)
    except sympy.PolynomialError:
        return e
    if p.degree() != 1:
        return e
    a, b = p.all_coeffs()
    if (a, b) == (1, 0) or not cmp.lt(0, a) or not cmp.divides(a, div):
        return e
    if not (cmp.leq(0, b) and cmp.lt(b, a)):
        return e
    return type(e)(v, cmp.div(div, a), *e.args[2:])


@dataclasses.dataclass(frozen=True)
class Term:
    var: sympy.Symbol
    lo: sympy.Expr  # split place of the term's lowest split
    hi: sympy.Expr | None  # exclusive upper place; None = the var's top
    stride: sympy.Expr  # buffer stride of the lowest split


def _distribute_mod(
    e: sympy.Expr,
    ranges: dict[sympy.Symbol, sympy.Expr],
    vars_: OrderedSet[sympy.Symbol],
    cmp: Cmp,
) -> sympy.Expr:
    """ModularIndexing(sum of var terms, 1, m) -> per-term form when the terms
    form a mixed radix that never carries, e.g. with d1 < 128:
    ModularIndexing(128*d0 + d1, 1, 4096) == 128*ModularIndexing(d0, 1, 32) + d1.
    "No carry" is the sum of the spans below m, linear in the size symbols.
    A divisor d first drops the terms below it: ModularIndexing(d*H + L, d, m)
    is ModularIndexing(H, 1, m) when L's terms have positive coefficients d
    does not divide, its constant is in [0, d) and its span stays below d
    (with p1 < 2048, ModularIndexing(4096*p0 + 2*p1 + 1, 4096, s) is
    ModularIndexing(p0, 1, s)); negative terms would make the truncating
    division differ from the floor, so they decline."""
    if not isinstance(e, ModularIndexing):
        return e
    if e.args[1] != 1:
        high = _drop_low_terms(e.args[0], e.args[1], ranges, vars_, cmp)
        if high is None:
            return e
        return _distribute_mod(ModularIndexing(high, 1, e.args[2]), ranges, vars_, cmp)
    m = e.args[2]
    if not _size_expr(m, vars_):
        return e
    items = []
    for t in sympy.Add.make_args(sympy.expand(e.args[0])):
        coef, rest = t.as_independent(*vars_, as_Add=False)
        if not (isinstance(rest, sympy.Symbol) and rest in ranges and cmp.lt(0, coef)):
            return e
        items.append((coef, rest, ranges[rest]))
    coefs = cmp.order([c for c, _, _ in items])
    if coefs is None:
        return e
    items.sort(key=lambda it: coefs.index(it[0]))
    out, below = sympy.S.Zero, sympy.S.Zero  # below: max value of the lower terms
    for i, (c, v, r) in enumerate(items):
        if cmp.divides(m, c):
            continue
        span = sympy.expand(c * (r - 1))
        if cmp.lt(below + span, m):
            out += c * v
        elif (
            cmp.divides(c, m)
            and cmp.lt(below, c)
            and all(cmp.divides(m, cj) for cj, _, _ in items[i + 1 :])
        ):
            out += c * ModularIndexing(v, 1, cmp.div(m, c))
        else:
            return e
        below += span
    return out


def _drop_low_terms(
    base: sympy.Expr,
    d: sympy.Expr,
    ranges: dict[sympy.Symbol, sympy.Expr],
    vars_: OrderedSet[sympy.Symbol],
    cmp: Cmp,
) -> sympy.Expr | None:
    """H with base == d*H + L and 0 <= L < d over the ranges, else None."""
    if not _size_expr(d, vars_):
        return None
    high, low = sympy.S.Zero, sympy.S.Zero  # low: L's maximum
    for t in sympy.Add.make_args(sympy.expand(base)):
        coef, rest = t.as_independent(*vars_, as_Add=False)
        if rest == 1:
            if not cmp.leq(0, coef):
                return None
            low += coef
            continue
        if (
            isinstance(rest, ModularIndexing)
            and rest.args[0] in ranges
            and all(_size_expr(a, vars_) and cmp.lt(0, a) for a in rest.args[1:])
            and cmp.lt(0, coef)
            and cmp.exact_div(coef, d) is None
        ):
            # a digit of one var: 0 up to its modulus less one
            low += coef * (rest.args[2] - 1)
            continue
        if not (isinstance(rest, sympy.Symbol) and rest in ranges and cmp.lt(0, coef)):
            return None
        q = cmp.exact_div(coef, d)
        if q is not None:
            high += q * rest
        else:
            low += coef * (ranges[rest] - 1)
    if high == 0 or not cmp.lt(low, d):
        return None
    return high


def _drop_low_floor(
    e: sympy.Expr,
    ranges: dict[sympy.Symbol, sympy.Expr],
    vars_: OrderedSet[sympy.Symbol],
    cmp: Cmp,
) -> sympy.Expr:
    """FloorDiv(d*H + L, d*c) is FloorDiv(H, c) when 0 <= L < d over the
    ranges and d, c > 0 (write H = c*q + r: d*r + L stays under d*c)."""
    base, div = e.args
    if not (_size_expr(div, vars_) and cmp.lt(0, div)):
        return e
    for t in sympy.Add.make_args(sympy.expand(base)):
        d, rest = t.as_independent(*vars_, as_Add=False)
        c = None if rest == 1 or d == 1 else cmp.exact_div(div, d)
        if c is None:
            continue
        high = _drop_low_terms(base, d, ranges, vars_, cmp)
        if high is not None and high != base:
            return FloorDiv(high, c)
    return e


def normalize_index(
    index: sympy.Expr,
    ranges: dict[sympy.Symbol, sympy.Expr],
    vars_: OrderedSet[sympy.Symbol],
    cmp: Cmp,
) -> sympy.Expr:
    """The one spelling the structure pass, legality and the lowering reason
    on: Identity dropped, exact size divisions in integer form, mods that
    never wrap distributed over their terms, FloorDivs of one scaled var
    reduced. Each step is an identity over the ranges, proved through cmp."""
    index = sympy.sympify(index)
    index = index.replace(lambda e: isinstance(e, Identity), lambda e: e.args[0])
    if index.has(FloorDiv):
        index = cmp.canon_size(index)
        index = index.replace(
            lambda e: isinstance(e, FloorDiv),
            lambda e: _drop_low_floor(e, ranges, vars_, cmp),
        )
    index = index.replace(
        lambda e: isinstance(e, ModularIndexing),
        lambda e: _distribute_mod(e, ranges, vars_, cmp),
    )
    return index.replace(
        lambda e: isinstance(e, (FloorDiv, ModularIndexing)),
        lambda e: _norm_div(e, vars_, cmp),
    )


def _mod_never_wraps(
    e: ModularIndexing,
    ranges: dict[sympy.Symbol, sympy.Expr],
    vars_: OrderedSet[sympy.Symbol],
    cmp: Cmp,
) -> bool:
    """0 <= base < d*m over the ranges, for e = ModularIndexing(base, d, m):
    base is a sum of var terms and a constant whose coefficients are proved
    >= 0 (a var is never negative, so neither is base) and its top, every var
    at its range's last value, is proved under d*m."""
    base, d, m = e.args
    if not all(_size_expr(a, vars_) and cmp.lt(0, a) for a in (d, m)):
        return False
    top = sympy.S.Zero
    for t in sympy.Add.make_args(sympy.expand(base)):
        coef, rest = t.as_independent(*vars_, as_Add=False)
        if not cmp.leq(0, coef):
            return False
        if rest == 1:
            top += coef
        elif isinstance(rest, sympy.Symbol) and rest in ranges:
            top += coef * (ranges[rest] - 1)
        else:
            return False
    return cmp.lt(top, d * m)


def drop_unwrapped_mods(
    index: sympy.Expr,
    ranges: dict[sympy.Symbol, sympy.Expr],
    vars_: OrderedSet[sympy.Symbol],
    cmp: Cmp,
) -> sympy.Expr:
    """ModularIndexing(base, d, m) as FloorDiv(base, d) where the modulus is
    proved never to wrap (a view of a symbolic size: with r < s and c < 9,
    ModularIndexing(r + s*c, 9, s) is FloorDiv(r + s*c, 9)); unproved keeps
    it. An identity on the lanes inside the ranges, the ones a load's own
    masks leave on; asked of statically known facts, never a guard."""
    return index.replace(
        lambda e: isinstance(e, ModularIndexing)
        and _mod_never_wraps(e, ranges, vars_, cmp),
        lambda e: FloorDiv(e.args[0], e.args[1]),
    )


def terms(
    index: sympy.Expr,
    vars_: list[sympy.Symbol],
    ranges: dict[sympy.Symbol, sympy.Expr],
    cmp: Cmp,
) -> tuple[list[Term], sympy.Expr]:
    """Split index into one Term per node var sub-dim plus a constant.
    Divisors and moduli may be size expressions; a FloorDiv or ModularIndexing
    of anything but a single node var is non-separable."""
    vs = OrderedSet(vars_)
    index = normalize_index(index, ranges, vs, cmp)
    # one stride per var part: expand() spreads a symbolic stride such as
    # (A + 1)*(B + 1) over several monomials of the same var
    strides: dict[sympy.Expr, sympy.Expr] = {}
    for t in sympy.Add.make_args(sympy.expand(index)):
        if t == 0:
            continue
        coef, rest = t.as_independent(*vars_, as_Add=False)
        strides[rest] = strides.get(rest, sympy.S.Zero) + coef
    out, const = [], strides.pop(sympy.S.One, sympy.S.Zero)
    for rest, coef in strides.items():
        if coef.free_symbols:
            coef = sympy.factor(coef)
        if isinstance(rest, sympy.Symbol) and rest in vs:
            out.append(Term(rest, sympy.S.One, None, coef))
        elif (
            isinstance(rest, (FloorDiv, ModularIndexing))
            and rest.args[0] in vs
            and all(_size_expr(a, vs) for a in rest.args[1:])
        ):
            v, div = rest.args[0], rest.args[1]
            hi = div * rest.args[2] if isinstance(rest, ModularIndexing) else None
            out.append(Term(v, div, hi, coef))
        else:
            raise NotImplementedError(f"non-separable index term {coef * rest}")
    return out, const


@dataclasses.dataclass
class Partition:
    """A var cut into pieces at boundaries: `cuts` ascending from 0 to the
    var's range, piece i the sub-range [cuts[i], cuts[i+1]). The largest
    piece (`main`) is the member's var in the kernel (its range the piece's
    extent, the piece's start in the member's addresses: Leaf.exprs).
    Scalar sides replay the body with the var bound to a constant; wide
    sides have private placements. `live`, per
    piece: the loads (buffer, index name) the piece reads (a move that
    decided a load is dead on a piece, by its predicates, leaves it out);
    None: every load. The split move's digits are the uniform case of this
    cut and a chunked grid dim the case indexed by pid; they stay apart."""

    cuts: list[int]
    main: int
    live: list[OrderedSet[tuple[str | None, str]]] | None = None

    @property
    def pieces(self) -> list[tuple[int, int]]:
        return list(zip(self.cuts, self.cuts[1:]))

    @property
    def extent(self) -> int:
        lo, hi = self.pieces[self.main]
        return hi - lo

    @property
    def offset(self) -> int:
        return self.pieces[self.main][0]

    def sides(self) -> list[int]:
        return [i for i in range(len(self.pieces)) if i != self.main]

    @property
    def wide(self) -> bool:
        return any(self.pieces[i][1] - self.pieces[i][0] != 1 for i in self.sides())

    def alive(self, i: int, key: tuple[str | None, str]) -> bool:
        return self.live is None or key in self.live[i]

    def __repr__(self) -> str:
        return "[" + ", ".join(f"{lo}:{hi}" for lo, hi in self.pieces) + "]"


def _cut_off_body(body: LoopBody, cut: dict[sympy.Symbol, Partition]) -> bool:
    """A cut keyed by a var the member's body does not have. The proposer
    (peel.candidates) reads the node's own body; a member read as a window
    reduction (window.py) has the window's vars instead, and the cut var
    would become one more var of the member that its body never takes."""
    return any(v not in body.var_ranges for v in cut)


@dataclasses.dataclass
class Access:
    buf: str
    index: sympy.Expr
    terms: list[Term]  # all terms (legality works on `index` itself)
    full: list[Term]  # terms that cover a whole sub-dim: these unify
    const: sympy.Expr
    is_write: bool
    view: tuple[Any, ...]
    # a read whose index does not separate into sub-dims (a wrapped or
    # clamped expression of several node vars): no terms, no breakpoints, not
    # part of the buffer's views or the coalescing scores; emitted as written.
    # It must not read a buffer produced in the same kernel (legality).
    opaque: bool = False
    indirect: bool = False  # a gather: the index carries a data-dependent symbol
    # the piece of a partitioned var this access belongs to (None: the
    # whole var); a member's piece writes of one buffer are disjoint
    piece: int | None = None
    # an opaque read's terms when its index does separate (a read that links
    # no members, left opaque so it ties no vars): the cost model's
    # coalescing reads them; structure, legality and unification do not
    priced: list[Term] = dataclasses.field(default_factory=list)
    # A wide side's local box; None uses the member's main ranges.
    ranges: dict[sympy.Symbol, sympy.Expr] | None = dataclasses.field(
        default=None, repr=False
    )


def _offset_outside(
    const: sympy.Expr, stride: sympy.Expr, n: sympy.Expr, span: sympy.Expr, cmp: Cmp
) -> bool:
    """The constant offset does not land inside this sub-dim: it is a whole
    number of spans, or lies below the span's stride."""
    if const.is_Integer and stride.is_Integer and n.is_Integer:
        return (int(const) // int(stride)) % int(n) == 0
    return cmp.divides(span, const) or (cmp.leq(0, const) and cmp.lt(const, stride))


def _full_terms(
    ts: list[Term], const: sympy.Expr, ranges: dict[sympy.Symbol, sympy.Expr], cmp: Cmp
) -> list[Term]:
    """Terms whose span is a whole split of the buffer: the span divides the
    next-outer stride and the constant offset does not land inside the span.
    Anything else is an affine sub-range read (stride, offset, extent) and is
    left to legality."""
    out = []
    for t in ts:
        hi = t.hi if t.hi is not None else ranges[t.var]
        n = cmp.div(hi, t.lo)
        span = cmp.sv.simplify(t.stride * n)
        outer = [u.stride for u in ts if cmp.lt(t.stride, u.stride)]
        if outer and not all(cmp.divides(span, o) for o in outer):
            continue
        if const != 0 and not _offset_outside(const, t.stride, n, span, cmp):
            continue
        out.append(t)
    return out


def _same_walk(
    mw: Member, w: Access, mr: Member, r: Access, cmp: Cmp
) -> list[tuple[Term, Term]]:
    """The (writer term, reader term) pairs when a write and a read of one
    buffer are the same index over equal ranges and that index is one-to-one:
    each term's span fits under every larger stride, so an iteration point
    has an address of its own and the reader at a point loads what the writer
    stored at that point. The terms then walk together whether or not they
    cover a whole sub-dim (a padded stride: 1376*p0 + p1 with p1 < 1370).
    Statically known answers only; [] otherwise."""
    if w.opaque or r.opaque or w.indirect or r.indirect:
        return []
    if w.piece is not None or r.piece is not None or len(w.terms) != len(r.terms):
        return []
    if not w.terms or not cmp.eq(w.const, r.const):
        return []
    his = [t.hi if t.hi is not None else mw.ranges[t.var] for t in w.terms]
    spans = [t.stride * cmp.div(hi, t.lo) for t, hi in zip(w.terms, his)]
    if any(not cmp.leq(1, t.stride) for t in w.terms) or any(
        not cmp.leq(spans[i], w.terms[j].stride)
        and not cmp.leq(spans[j], w.terms[i].stride)
        for i, j in itertools.combinations(range(len(spans)), 2)
    ):
        return []
    pairs: list[tuple[Term, Term]] = []
    left = list(r.terms)
    var_of: dict[sympy.Symbol, sympy.Symbol] = {}
    for t, hi in zip(w.terms, his):
        for u in left:
            u_hi = u.hi if u.hi is not None else mr.ranges[u.var]
            if (
                cmp.eq(t.stride, u.stride)
                and cmp.eq(t.lo, u.lo)
                and cmp.eq(hi, u_hi)
                and cmp.eq(mw.ranges[t.var], mr.ranges[u.var])
                and var_of.setdefault(t.var, u.var) == u.var
            ):
                left.remove(u)
                pairs.append((t, u))
                break
        else:
            return []
    if len(OrderedSet(var_of.values())) != len(var_of):
        return []
    return pairs


def _walk_together(
    members: list[Member], inputs: OrderedSet[str], cmp: Cmp
) -> list[tuple[Member, Term, Member, Term]]:
    """Inputs every reader spells as one index over equal ranges (_same_walk)
    with a var in several terms: the readers' vars walk together whole, so the
    input's layout cuts none of them. Those reads go opaque, keeping their
    terms for the price; returns the whole-var ties for unify."""
    ties: list[tuple[Member, Term, Member, Term]] = []
    one = sympy.S.One
    for buf in inputs:
        reads = [
            (m, i, a)
            for m in members
            for i, a in enumerate(m.accesses)
            if a.buf == buf and not a.is_write
        ]
        m0, _, a0 = reads[0]
        if len(OrderedSet(t.var for t in a0.terms)) == len(a0.terms):
            continue
        var_of = {m0.name: {t.var: t.var for t in a0.terms}}
        for m, _, a in reads:
            pairs = _same_walk(m0, a0, m, a, cmp)
            to = var_of.setdefault(m.name, {})
            if not pairs or m.rotations or a.ranges is not None:
                break
            if any(to.setdefault(t.var, u.var) != u.var for t, u in pairs):
                break
        else:
            named = {m.name: m for m, _, _ in reads}
            for m, i, a in reads:
                m.accesses[i] = Access(buf, a.index, [], [], a.const, False, (), True)
                m.accesses[i].priced = a.terms
            for name, to in list(var_of.items())[1:]:
                for v, u in to.items():
                    w, r = Term(v, one, None, one), Term(u, one, None, one)
                    ties.append((m0, w, named[name], r))
    return ties


_SUPPORTED_REDUCTIONS = (
    "sum",
    "max",
    "min",
    "prod",
    "any",
    "online_softmax_reduce",
    "welford_reduce",
    "welford_combine",
    "argmax",
    "argmin",
    "argmax_value",
    "argmin_value",
    "argmax_with_value",
    "argmin_with_value",
    "custom",  # ir.Scan
    "sort",  # ir.Sort
)
# Cross-program combine of a grid-reduced level, as the torch op the wrapper
# finalize applies to the per-program partials. A reduction can be split across
# programs iff RTYPES says its combine is commutative and this table spells
# it; tuple rtypes (welford, online softmax) wait for their own finalize.
FINALIZE_OPS = {"sum": "sum", "prod": "prod", "max": "amax", "min": "amin"}

# Per graph: a lowering-split pair's partial buffer -> the parts the post
# pass cut it to once its kernel was final (fusion._cut_node_finish). The
# member keeps its unsplit body; every later plan of it stores the chunked
# form's partials into that [parts, *ranges] buffer, and the second stage
# stays a graph node over it. Read by the structure (the kernel's finalize
# kind), the lowering and the emitter
NODE_CUTS: weakref.WeakKeyDictionary[Any, dict[str, int]] = weakref.WeakKeyDictionary()


def node_cuts(graph: Any) -> dict[str, int]:
    return NODE_CUTS.setdefault(graph, {})


def splittable(rtype: str | None) -> bool:
    from .loopir import RTYPES

    return rtype in FINALIZE_OPS and RTYPES[rtype].commutative


# The recompute bound. P: a reader runs a producer's body again at no more
# than REPLAY_POINTS coordinates. Q: a body runs at no more than REPLAY_CHAIN
# coordinates through a chain of such readers (the points multiply along
# it). Past either the buffer stays in memory. The number is Inductor's own
# inline limit (config.realize_reads_threshold); structural, not a config.
REPLAY_POINTS = 4
REPLAY_CHAIN = 4


# the index of a buffer read whole, without coordinates (ops.bucketize's
# boundaries and sorter: the scheduler's StarDep reads): an opaque read that
# no rule parses, places by or scores; a write of its storage in the kernel
# declines through legality (no same-program proof for an opaque read)
WHOLE = sympy.Symbol("whole_read")


def _gathered(index: sympy.Expr) -> bool:
    return any(
        symbol_is_type(x, SymT.INDIRECT) for x in sympy.sympify(index).free_symbols
    )


def _view_layouts(buf: Any) -> tuple[Any, Any] | None:
    """((offset, size, stride) of the view, (size, stride) of the base) of a
    buffer whose layout is a view of another (NonOwningLayout over a
    ReinterpretView); None for anything else."""
    view = getattr(getattr(buf, "layout", None), "view", None)
    if view is None:
        return None
    try:
        vl, bl = view.get_layout(), view.data.get_layout()
    except (AttributeError, NotImplementedError):
        return None
    return (vl.offset, list(vl.size), list(vl.stride)), (list(bl.size), list(bl.stride))


def _aliases_of(buf: Any) -> list[str]:
    try:
        return list(buf.get_inputs_that_alias_output())
    except NotImplementedError:
        return []


def alias_chain(name: str, scheduler: Any) -> list[str]:
    """The names after `name` following the one input each buffer aliases,
    through the scheduler's buffers; empty for a non-alias. Stops at a cycle
    and at a buffer aliasing several inputs (SetSourceTensorKernel, a
    FallbackKernel with several aliased args): the storage keys on that
    buffer and `from_scheduler_node` declines a member reading through it."""
    name_to_buf = getattr(scheduler, "name_to_buf", {})
    chain: list[str] = []
    seen = OrderedSet([name])
    while name in name_to_buf:
        aliases = _aliases_of(name_to_buf[name].node)
        if len(aliases) != 1 or aliases[0] in seen:
            break
        name = aliases[0]
        seen.add(name)
        chain.append(name)
    return chain


def storage_of(name: str, scheduler: Any) -> str:
    """The storage a buffer name stands for: the base of its alias chain, then
    the mutated storage's real name. The one definition behind
    `Member.storage` (`read_real`) and the lowering's `Param.storage`."""
    real = getattr(scheduler, "mutation_real_name", {})
    base = (alias_chain(name, scheduler) or [name])[-1]
    return real.get(base, base)


_JOINED: weakref.WeakKeyDictionary[LoopBody, Any] = weakref.WeakKeyDictionary()
_UNJOINED = (
    object()
)  # the memo's "nothing merged" (a value that is the key would pin it)


def joined_body(body: LoopBody) -> LoopBody:
    """The body with its adjacent contiguous loops merged (Inductor's
    `LoopBody.merge_loops`: every indexing expression sees the pair as one
    run). Under loop_ordering_after_fusion Inductor merges after fusion and
    skips tree nodes, so the tree would otherwise realize each var of the
    pair as its own tile dim. The node's own body is left as it is."""
    joined = _JOINED.get(body)
    if joined is None:
        joined = body.merge_loops()
        # merge_loops compares tuple sizes against list sizes, so it never
        # takes its own no-op return: keep the node's body when nothing merged
        if [list(s) for s in joined.sizes] == [list(s) for s in body.sizes]:
            joined = _UNJOINED
        _JOINED[body] = joined
    return body if joined is _UNJOINED else joined


@dataclasses.dataclass(frozen=True)
class Rotation:
    """A digit group of a member's vars read at (composite + shift) mod
    extent (a roll): `term` is the read's own index node. A member that takes
    the frame lets the group's vars stand for the digits of that rotated
    composite, where the producer's element sits; the body's own var is then
    a digit of the composite rotated back (Member.body_values)."""

    term: sympy.Expr
    vars: tuple[sympy.Symbol, ...]  # outer to inner
    weights: tuple[int, ...]
    extent: int
    shift: int


def _rotation(e: sympy.Expr, ranges: dict[sympy.Symbol, sympy.Expr]) -> Rotation | None:
    base, div, mod = e.args
    if div != 1 or not isinstance(mod, sympy.Integer):
        return None
    shift, rest = base.as_coeff_Add()
    digits = []
    for t in sympy.Add.make_args(rest):
        w, v = t.as_coeff_Mul()
        n = sympy.sympify(ranges.get(v))
        if n is None or not n.is_Integer or not w.is_Integer:
            return None
        if n != 1:  # a range-1 digit is always 0: in no group
            digits.append((int(w), v))
    digits.sort(key=lambda d: -d[0])
    place = 1
    for w, v in reversed(digits):
        if w != place:
            return None
        place *= int(ranges[v])
    if not digits or place != mod or not shift.is_Integer or not 0 < shift < mod:
        return None
    vars_, weights = tuple(v for _, v in digits), tuple(w for w, _ in digits)
    return Rotation(e, vars_, weights, int(mod), int(shift))


class Member:
    """One scheduler node as the structure layer sees it."""

    def __init__(
        self,
        name: str,
        var_ranges: dict[sympy.Symbol, sympy.Expr],
        n_iter: int,
        reads: list[tuple[str, sympy.Expr]],
        writes: list[tuple[str, sympy.Expr]],
        reduction_type: str | None,
        snode: Any = None,
        body: LoopBody | None = None,
        mutates: dict[str, str] | None = None,
        alias_of: dict[str, str] | None = None,
        store_modes: dict[str, Any] | None = None,
        read_real: dict[str, str] | None = None,
        read_alias: OrderedSet[str] | None = None,
        alias_layout: dict[str, tuple[Any, list[Any], list[Any]]] | None = None,
        base_layout: dict[str, tuple[list[Any], list[Any]]] | None = None,
        partition: dict[sympy.Symbol, Partition] | None = None,
        pieces_of: dict[tuple[str, sympy.Expr], int] | None = None,
    ) -> None:
        self.name = name
        # var -> its Partition: the var's range here is the main piece's
        # extent (the caller rewrote the accesses); (buf, index) -> piece
        self.partition: dict[sympy.Symbol, Partition] = dict(partition or {})
        self._pieces_of = dict(pieces_of or {})
        self.wide_sides = config.triton.schedule_tree_wide_side_pieces and any(
            spec.wide for spec in self.partition.values()
        )
        # read name -> the storage it stands for, where they differ: an
        # earlier mutation's name of a mutated storage, or a view of a base
        # buffer (`read_alias`: the names resolved through an alias; a read of
        # a storage's old value through one has no same-index proof)
        self.read_real: dict[str, str] = dict(read_real or {})
        self.read_alias: OrderedSet[str] = OrderedSet(read_alias or ())
        # alias (written or read) -> (offset, size, stride) of its view, and
        # -> the base's (size, stride): two views of one base are disjoint by
        # these (Kernel._verify_aliases)
        self.alias_layout = dict(alias_layout or {})
        self.base_layout = dict(base_layout or {})
        # body load name -> the name the read stands for (the scheduler's
        # mutation_renames of this node): the lowering maps ops.load through it
        self.renamed_reads: dict[str, str] = {}
        # (buffer, index) of a read -> var -> [lo, hi), the interval of the
        # var the body's masks keep the read to (peel.guards); a var without
        # an entry is not narrowed. Legality proves the read on it.
        self.read_guards: dict[
            tuple[str, sympy.Expr], dict[sympy.Symbol, tuple[int, int]]
        ] = {}
        # (buffer, index) of a read -> the (e, n) with e < n wherever the
        # body's masks let the read run (peel.bounds); read through under_mask
        self.read_bounds: dict[
            tuple[str, sympy.Expr], list[tuple[sympy.Expr, sympy.Expr]]
        ] = {}
        # written buffer -> the graph buffer whose storage it overwrites
        # (Inductor's mutation_real_name); its old value is read under the
        # real name, its new value under the written name
        self.mutates: dict[str, str] = dict(mutates or {})
        # written buffer -> the base buffer it is a view of (a cat input
        # realized into the concatenated buffer: NonOwningLayout); the kernel
        # writes it as a plain strided buffer, the offset is the wrapper's
        self.alias_of: dict[str, str] = dict(alias_of or {})
        # written buffer -> ops.store mode (None, or "atomic_add" for a
        # scatter that accumulates); a scatter is a write through a gathered
        # (data-dependent) address: an opaque write, `Member.scatters`
        self.store_modes: dict[str, Any] = dict(store_modes or {})
        self.scatters: dict[str, Any] = {}
        self.snode = snode
        self.body = body
        self.vars = list(var_ranges)
        self.ranges = dict(var_ranges)
        self.n_iter = n_iter
        self.rtype = reduction_type
        self.bad: str | None = None
        self.cmp = Cmp()
        # writes are parsed now (the dense-write rule and every split are
        # stated on them); reads wait for link(): only a read that can tie
        # node vars to another member's is worth parsing
        self._reads = list(reads)
        self._writes: list[Access] = []
        for buf, index in writes:
            if _gathered(index):
                # a scatter: the address is data, the write has no view and
                # nothing in the kernel may read the storage (Kernel's
                # scatter proofs); keyed on the indirect symbol alone
                self._writes.append(
                    Access(buf, index, [], [], sympy.S.Zero, True, (), True, True)
                )
                self.scatters[buf] = self.store_modes.get(buf)
                continue
            try:
                acc = self._parse(buf, index, True)
            except NotImplementedError as e:
                self.bad = self.bad or str(e)
                continue
            acc.piece = self._pieces_of.get((buf, index))
            self._writes.append(acc)
        self.accesses: list[Access] = list(self._writes)
        # the frame taken by the last link(): the rotated groups of this
        # member's reads of the candidate kernel's buffers, or why not
        self.rotations: list[Rotation] = []
        self.rotation_error: str | None = None
        self.inconsistent: OrderedSet[str] = OrderedSet()
        self.read_bufs = OrderedSet(b for b, _ in reads)
        self.write_bufs = OrderedSet(b for b, _ in writes)
        # filled by unify()
        self.var_splits: dict[sympy.Symbol, list[tuple[sympy.Expr, sympy.Expr]]] = {}
        self.split_atom: dict[tuple[sympy.Symbol, sympy.Expr], str] = {}
        self.bounded: OrderedSet[sympy.Symbol] = OrderedSet()
        self.parallel: list[str] = []
        self.reduced: list[str] = []  # reduced in the kernel (loops / tiles)
        self.grid_reduced: list[str] = []  # reduce levels placed across programs
        # grid atoms the member does not iterate: every program recomputes it
        self.replicated: list[str] = []
        self.reads: dict[str, OrderedSet[str]] = {}
        self.writes: dict[str, OrderedSet[str]] = {}

    def under_mask(self, buf: str, index: sympy.Expr) -> sympy.Expr:
        """A read's index as it addresses wherever the read runs: under its
        own bounds (read_bounds: the predicates the body masks this load
        with) a wrap ModularIndexing(e, 1, n) with 0 <= e shown is e. A wrap
        with another divisor or modulus, or under another read's bound, stays."""
        for e, n in self.read_bounds.get((buf, index), ()):
            if self.cmp.leq(0, e):
                index = index.xreplace({ModularIndexing(e, 1, n): e})
        return index

    def _parse(self, buf: str, index: sympy.Expr, is_w: bool) -> Access:
        box = None
        if self.wide_sides:
            piece = self._pieces_of.get((buf, index))
            for v, spec in self.partition.items():
                if piece is not None and spec.wide and piece in spec.sides():
                    lo, hi = spec.pieces[piece]
                    box = {**self.ranges, v: sympy.Integer(hi - lo)}
        ranges = self.ranges if box is None else box
        read = index if is_w else self.under_mask(buf, index)
        ts, c = terms(read, self.vars, ranges, self.cmp)
        wide = [
            t
            for t in ts
            if not self.cmp.leq(t.hi if t.hi is not None else ranges[t.var], t.lo)
        ]
        if any(
            self.cmp.eq(a.stride, b.stride) for a, b in itertools.combinations(wide, 2)
        ):
            # two terms at one stride (an unfold's i + j: overlapping windows)
            # are not splits of the buffer: no structure, emitted as written;
            # legality refuses any in-kernel reader of such a write
            return Access(buf, index, [], [], sympy.S.Zero, is_w, (), True, ranges=box)
        full = _full_terms(ts, c, ranges, self.cmp)
        places = [(str(t.var), t.lo, t.hi, t.stride) for t in full]
        view = (buf, tuple(sorted(places, key=str)))
        return Access(buf, index, ts, full, c, is_w, view, ranges=box)

    def rotated_reads(self, written: OrderedSet[str]) -> list[Rotation]:
        """The rotated digit groups in this member's reads of `written`
        buffers (those other members of a candidate kernel write)."""
        out: list[Rotation] = []
        for buf, index in self._reads:
            if buf not in written or index is WHOLE or _gathered(index):
                continue
            for e in sympy.sympify(index).atoms(ModularIndexing):
                rot = _rotation(e, self.ranges)
                if rot is not None and rot not in out:
                    out.append(rot)
        return out

    def _take_frame(self, written: OrderedSet[str]) -> None:
        from .loopir import RANDOM_OPS

        rots = self.rotated_reads(written)
        if not rots:
            return
        why = None
        grouped = [v for r in rots for v in r.vars]
        if self.is_reduction:
            why = "is not pointwise"
        elif self.partition:
            why = "is partitioned"
        elif self.mutates or self.alias_of or self.read_alias or self.read_real:
            why = "mutates or aliases"
        elif self.scatters:
            why = "scatters"
        elif self.body is not None and any(
            self.body.has_op(op) for op in (*RANDOM_OPS, "load_seed")
        ):
            why = "draws random numbers"
        elif any(2 * r.extent > torch.iinfo(torch.int32).max for r in rots):
            why = "rotates a group past the index width"
        elif len(OrderedSet(grouped)) != len(grouped):
            why = "has a var in two rotated groups"
        if why is None:
            self.rotations = rots
        else:
            self.rotation_error = f"rotation: {self.name} {why}"

    def body_values(
        self, keys: list[sympy.Symbol], frame: list[sympy.Expr]
    ) -> dict[sympy.Expr, sympy.Expr]:
        """What the body's var symbols `keys` (in var order) stand for given
        the vars' frame values: those values, except under a rotation, where
        a group var is its digit of the composite rotated back and the
        rotated term itself (spelled in `keys`) is the frame composite."""
        subs: dict[sympy.Expr, sympy.Expr] = dict(zip(keys, frame))
        at = {v: i for i, v in enumerate(self.vars)}
        for rot in self.rotations:
            digits = list(zip(rot.weights, rot.vars))
            comp = sum((w * frame[at[v]] for w, v in digits), sympy.S.Zero)
            subs[rot.term.xreplace(dict(zip(self.vars, keys)))] = comp
            back = comp + (rot.extent - rot.shift)
            for w, v in digits:
                subs[keys[at[v]]] = ModularIndexing(back, w, self.ranges[v])
        return subs

    def _in_frame(self, index: sympy.Expr) -> tuple[sympy.Expr, bool]:
        """`index` over the frame's vars, and whether it uses a group var's
        body value (outside a rotated term): no structure, emitted as
        written."""
        index = sympy.sympify(index)
        blank = {r.term: sympy.S.Zero for r in self.rotations}
        group = OrderedSet(v for r in self.rotations for v in r.vars)
        off = bool(index.xreplace(blank).free_symbols & group)
        return index.xreplace(self.body_values(self.vars, self.vars)), off

    def link(
        self, linking: OrderedSet[str], written: OrderedSet[str] | None = None
    ) -> None:
        """Parse the reads of linking buffers (written in the kernel, or read
        by several members: the only reads that can tie this member's node
        vars to another's); every other read is opaque by construction.
        `written`: the buffers the kernel's members write; a rotated read of
        another member's (a roll of its rows) puts this member in the rotated
        frame, where that read is plain (Rotation; behind
        schedule_tree_rotated_frame)."""
        self.rotations, self.rotation_error = [], None
        others = OrderedSet(written or ()) - self.write_bufs
        if config.triton.schedule_tree_rotated_frame:
            self._take_frame(others)
        reads: list[Access] = []
        for buf, index in self._reads:
            acc = None
            off = False
            if self.rotations and index is not WHOLE:
                index, off = self._in_frame(index)
            if off and buf in others:
                self.rotation_error = (
                    f"rotation: {self.name} reads {buf} off its rotated frame"
                )
            if index is WHOLE:
                acc = Access(buf, index, [], [], sympy.S.Zero, False, (), True)
            elif _gathered(index):
                # a gather is opaque by construction: terms() would fold the
                # data-dependent term into the constant and parse the rest
                acc = Access(buf, index, [], [], sympy.S.Zero, False, (), True, True)
            elif off:
                acc = Access(buf, index, [], [], sympy.S.Zero, False, (), True)
            else:
                try:
                    acc = self._parse(buf, index, False)
                except NotImplementedError:
                    acc = None
                if acc is not None and buf not in linking:
                    priced, const = acc.terms, acc.const
                    acc = Access(buf, index, [], [], const, False, (), True)
                    acc.priced = priced
            if acc is None:
                acc = Access(buf, index, [], [], sympy.S.Zero, False, (), True)
            reads.append(acc)
        writes = list(self._writes)
        for i, a in enumerate(writes if self.rotations else ()):
            index, off = self._in_frame(a.index)
            if off:
                writes[i] = Access(a.buf, index, [], [], sympy.S.Zero, True, (), True)
        self.accesses = reads + writes
        views: dict[str, OrderedSet[tuple[Any, ...]]] = {}
        for a in self.accesses:
            if not a.opaque and a.ranges is None:
                views.setdefault(a.buf, OrderedSet()).add(a.view)
        self.inconsistent = OrderedSet(b for b, vs in views.items() if len(vs) > 1)

    @staticmethod
    def from_scheduler_node(
        snode: Any,
        partition: dict[sympy.Symbol, Partition] | None = None,
        window: bool = False,
    ) -> Member:
        """A Member from a SchedulerNode's LoopBody: its vars, reads and
        writes by index, reduction type, mutations, aliases and store modes;
        `bad` names what the tree has no spelling for. `partition`: var ->
        Partition; the member's accesses are the main piece's (the var offset
        by the piece start) plus each side piece's live accesses over its box."""
        # `window`: a pointwise body combining a window of loads of one buffer
        # is a reduction over the window (window.py); for the members of a
        # fusion candidate, not for a node priced or emitted as Inductor runs it
        windowed = window_reduction(snode) if window else None
        body = joined_body(windowed[0] if windowed else snode._body)
        # the body loads a mutated storage under the name it had when the
        # IR was built; the scheduler renames the dep to the mutating buffer
        # the node comes after (SchedulerNode.mutation_renames), i.e. the
        # read is of the new value: the writer's output, under its name
        renames = dict(snode.mutation_renames)
        partition = dict(partition or {})
        bad: str | None = None
        if len(partition) > 1:
            partition, bad = {}, f"partition: {len(partition)} vars of one member"
        for v, spec in partition.items():
            if not spec.wide:
                continue
            if not config.triton.schedule_tree_wide_side_pieces:
                partition, bad = {}, f"partition: a side piece of extent > 1 {spec}"
            elif snode.is_reduction() or body.reduce_vars or v not in body.iter_vars:
                partition, bad = {}, "partition: wide sides require a pointwise member"
            elif spec.live is None or any(spec.live[i] for i in spec.sides()):
                partition, bad = {}, "partition: a wide side piece has a live load"
            elif body.has_op("load_seed") or body.has_op("bucketize"):
                partition, bad = {}, "partition: wide sides have an untracked read"
        # a side piece has extent 1 along its cut var only: cut on one of
        # several reduction vars its value still spans the others, and the
        # side lowering folds it onto the main result unreduced
        if len(body.reduce_vars) > 1 and any(v in body.reduce_vars for v in partition):
            partition, bad = {}, "partition: side piece spans reduction vars"
        if _cut_off_body(body, partition):
            partition, bad = {}, "partition: a cut on a var the body does not have"
        var_ranges = dict(body.var_ranges)
        for v, spec in partition.items():
            var_ranges[v] = sympy.Integer(spec.extent)
        pieces_of: dict[tuple[str, sympy.Expr], int] = {}

        def by_piece(
            buf: str, index: sympy.Expr, key: tuple[str | None, str], is_read: bool
        ) -> list[Any]:
            nonlocal bad
            vs = [v for v in partition if v in index.free_symbols]
            if not vs:
                return [index]
            if len(vs) > 1:
                bad = bad or f"partition: {vs} in one index"
                return [index]
            (v,), spec = vs, partition[vs[0]]
            out = []
            if not is_read or spec.alive(spec.main, key):
                out.append(index.subs(v, v + spec.offset))
                pieces_of[(buf, out[-1])] = spec.main
            for i in spec.sides():
                if is_read and not spec.alive(i, key):
                    continue
                lo = spec.pieces[i][0]
                out.append(index.subs(v, v + lo if spec.wide else lo))
                pieces_of[(buf, out[-1])] = i
            return out

        from . import peel  # peel imports this module

        scanned = {} if partition else peel.guards(body)
        bounded = {} if partition else peel.bounds(body)
        read_bounds: dict[
            tuple[str, sympy.Expr], list[tuple[sympy.Expr, sympy.Expr]]
        ] = {}
        # a read spelled under several index names is narrowed on a var only
        # when every spelling is (the hull of their intervals)
        read_guards: dict[tuple[str, sympy.Expr], dict[sympy.Symbol, tuple[int, int]]]
        read_guards = {}
        reads, writes = [], []
        for mtype, lst in body.memory_usage.items():
            for entry in lst:
                index = body.indexing_exprs[entry.index_name]
                key = (entry.buffer_name, entry.index_name)
                if mtype == MemoryUsageType.LOAD:
                    name = renames.get(entry.buffer_name, entry.buffer_name)
                    g = scanned.get(key, {})
                    b = bounded.get(key, [])
                    read_bounds[(name, index)] = [
                        x for x in read_bounds.get((name, index), b) if x in b
                    ]
                    old = read_guards.get((name, index))
                    if old is None:
                        read_guards[(name, index)] = dict(g)
                    else:
                        read_guards[(name, index)] = {
                            v: (min(old[v][0], g[v][0]), max(old[v][1], g[v][1]))
                            for v in old
                            if v in g
                        }
                    for idx in by_piece(name, index, key, True):
                        if (name, idx) not in reads:
                            reads.append((name, idx))
                elif mtype in (MemoryUsageType.STORE, MemoryUsageType.STORE_REDUCTION):
                    buf = entry.buffer_name
                    if buf is None:
                        continue
                    for idx in by_piece(buf, index, key, False):
                        if (buf, idx) not in writes:
                            writes.append((buf, idx))
        rtype = snode.node.get_reduction_type() if snode.is_reduction() else None
        if windowed:
            rtype = windowed[1]
        real: dict[str, str] = getattr(snode.scheduler, "mutation_real_name", {})
        mutates = {
            b.get_name(): real.get(t, t)
            for b in snode.get_outputs()
            for t in b.get_mutations()
        }
        alias_of = {
            b.get_name(): b.get_aliases()[0]
            for b in snode.get_outputs()
            if b.get_aliases()
        }
        # a StarDep is the mutated storage's (it orders the write) or a read
        # of the whole buffer; a WeakDep is an order between nodes (inside the
        # kernel the mutation rule's, outside it the scheduler's)
        mutated = OrderedSet(real.get(t, t) for t in mutates.values())
        for d in snode.read_writes.reads:
            if isinstance(d, StarDep) and real.get(d.name, d.name) not in mutated:
                reads.append((d.name, WHOLE))
        # every name a read stands for resolves to its storage (`storage_of`,
        # the lowering's Param.storage); a read through a view keeps the
        # view's layouts for the alias rules
        name_to_buf = getattr(snode.scheduler, "name_to_buf", {})
        alias_layout, base_layout = {}, {}
        for b in snode.get_outputs():
            if b.get_name() in alias_of:
                layouts = _view_layouts(b.node)
                if layouts is not None:
                    alias_layout[b.get_name()], base_layout[b.get_name()] = layouts
        read_real: dict[str, str] = {}
        read_alias: OrderedSet[str] = OrderedSet()
        ambiguous: str | None = None
        for b, _ in reads:
            chain = alias_chain(b, snode.scheduler)
            if chain:
                read_alias.add(b)
                layouts = _view_layouts(name_to_buf[b].node)
                if layouts is not None:
                    alias_layout[b], base_layout[b] = layouts
            last = (chain or [b])[-1]
            if last in name_to_buf and len(_aliases_of(name_to_buf[last].node)) > 1:
                ambiguous = ambiguous or last
            n = storage_of(b, snode.scheduler)
            if n != b:
                read_real[b] = n
        store_modes = {
            entry.buffer_name: entry.mode
            for mtype, lst in body.memory_usage.items()
            if mtype in (MemoryUsageType.STORE, MemoryUsageType.STORE_REDUCTION)
            for entry in lst
            if entry.buffer_name is not None
        }
        m = Member(
            snode.get_name(),
            var_ranges,
            len(body.iter_vars),
            reads,
            writes,
            rtype,
            snode=snode,
            body=body,
            mutates=mutates,
            alias_of=alias_of,
            store_modes=store_modes,
            read_real=read_real,
            read_alias=read_alias,
            alias_layout=alias_layout,
            base_layout=base_layout,
            partition=partition,
            pieces_of=pieces_of,
        )
        m.renamed_reads = renames
        m.read_guards = {k: g for k, g in read_guards.items() if g}
        m.read_bounds = {k: b for k, b in read_bounds.items() if b}
        m.bad = m.bad or bad
        if any(spec.wide for spec in partition.values()):
            if m.mutates or m.alias_of or m.read_alias:
                m.bad = m.bad or "partition: wide side member mutates or aliases"
            if m.scatters:
                m.bad = m.bad or "partition: wide side member scatters"
        if ambiguous is not None:
            m.bad = m.bad or f"ambiguous alias of {ambiguous}"
        if rtype is not None and rtype not in _SUPPORTED_REDUCTIONS:
            m.bad = m.bad or f"reduction type {rtype}"
        if snode.is_split_scan():
            m.bad = m.bad or "kernel type TritonSplitScanKernel"
        if body.has_op("partial_accumulate"):
            m.bad = m.bad or "ops.partial_accumulate"
        return m

    def storage(self, name: str) -> str:
        """The storage a buffer name the member accesses stands for."""
        return (
            self.mutates.get(name)
            or self.alias_of.get(name)
            or self.read_real.get(name, name)
        )

    @property
    def is_reduction(self) -> bool:
        return self.rtype is not None

    @property
    def loop_atoms(self) -> list[str]:
        return self.parallel + self.reduced

    @property
    def iter_vars(self) -> list[sympy.Symbol]:
        return self.vars[: self.n_iter]

    @property
    def reduce_vars(self) -> list[sympy.Symbol]:
        return self.vars[self.n_iter :]

    def atoms_of(self, v: sympy.Symbol) -> list[str]:
        """Atoms of var v, outer to inner."""
        return [self.split_atom[(v, p)] for p, _ in reversed(self.var_splits[v])]


def _piece_offset_error(
    members: list[Member], pieces: dict[str, Partition]
) -> str | None:
    """A main piece that starts above 0 needs each var on its atom to have
    the same main piece there (the side pieces are each member's own replays
    and may differ). The start is each member's own (Leaf.exprs), so members
    at different starts on one atom are expressible; nothing proposes or
    checks that alignment yet, so it stays refused."""
    for m in members:
        for v in m.var_splits:
            atoms = m.atoms_of(v)
            for a in atoms:
                spec = pieces.get(a)
                own = m.partition.get(v) if a == atoms[-1] else None
                offset = max(spec.offset if spec else 0, own.offset if own else 0)
                if offset and not (
                    spec and own and spec.pieces[spec.main] == own.pieces[own.main]
                ):
                    return (
                        f"partition: {m.name}.{v} on atom {a} is cut "
                        f"{own or 'nowhere'}, the atom's piece is {spec or 'none'} "
                        f"(main piece starts at {offset})"
                    )
    return None


def _rotation_error(m: Member, members: list[Member]) -> str | None:
    """A member in a rotated frame holds its group's digits whole (no bound
    in a mask), and its store, restated in the frame, is an address no
    member of the kernel reads."""
    for v in (v for r in m.rotations for v in r.vars):
        if v in m.bounded:
            return f"rotation: {m.name}.{v} is bounded"
    outputs = OrderedSet(m.storage(b) for b in m.write_bufs)
    for c in members:
        if c is not m and any(c.storage(b) in outputs for b in c.read_bufs):
            return f"rotation: {c.name} reads the output of rotated {m.name}"
    return None


def _main_alignment_error(members: list[Member], cmp: Cmp) -> str | None:
    from .legality import check_edge

    reads: dict[str, list[tuple[Member, Access]]] = {}
    for m in sorted(members, key=lambda m: m.name):
        if m.bounded:
            return f"partition: main alignment has a bounded domain in {m.name}"
        for a in m.accesses:
            if not a.is_write and a.ranges is None:
                reads.setdefault(m.storage(a.buf), []).append((m, a))
    for buf, accesses in sorted(reads.items()):
        for (m, a), (n, b) in itertools.combinations(accesses, 2):
            if m is n:
                continue
            for p, w, c, r in ((m, a, n, b), (n, b, m, a)):
                if w.buf in p.read_alias or r.buf in c.read_alias:
                    return f"partition: main alignment through an alias of {buf}"
                producer, consumer = copy.copy(p), copy.copy(c)
                producer.accesses = [dataclasses.replace(w, is_write=True)]
                consumer.accesses = [r]
                # Only addressed atoms are slots; every slot must be pinned.
                producer.parallel = []
                producer.reduced = p.loop_atoms
                err, _ = check_edge(
                    consumer, producer, w.buf, OrderedSet(), cmp, read_buf=r.buf
                )
                if err:
                    return f"partition: main alignment via {buf}: {err}"
    return None


class _UF:
    def __init__(self) -> None:
        self.p: dict[Any, Any] = {}

    def find(self, x: Any) -> Any:
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: Any, b: Any) -> None:
        self.p[self.find(a)] = self.find(b)


class _Points:
    """Breakpoints of one var or buffer: hard split places plus soft ends. A
    var starts at its place 1; a buffer has no place of its own unless the
    kernel writes it (the writer's stride-1 split): an input's places are
    only those its readers' terms and the split seeds put there, so a term
    refines its var only where another access put a place inside its span
    (INDEX_EXPR_DIGITS.md: the base point mapped through a term's `lo` was
    splitting vars Inductor's range tree keeps whole)."""

    def __init__(self, top: sympy.Expr | None) -> None:
        self.splits: OrderedSet[sympy.Expr] = OrderedSet(
            [sympy.S.One] if top is not None else []
        )
        self.ends: OrderedSet[sympy.Expr] = OrderedSet()
        self.top = top  # the var's own range; None for buffers

    def add(self, p: sympy.Expr, end: bool, cmp: Cmp) -> bool:
        p = cmp.sv.simplify(p)
        if p in self.splits or p in self.ends:
            return False
        if self.top is not None:
            # at or beyond the var's range: an end, maybe a ceil top; inside
            # it, or not comparable to a symbolic range: a split (the chain
            # then gets a ceil top, which is also correct when the split
            # turns out larger than the range: one chunk, masked)
            end = cmp.leq(self.top, p)
        (self.ends if end else self.splits).add(p)
        return True


Split = tuple[sympy.Expr, sympy.Expr, str, sympy.Symbol, sympy.Expr]


def _chains(m: Member) -> dict[str, list[Split]]:
    """The member's flat split chains per role, innermost split first: (flat
    place, size, atom, var, place within the var), the flat place being the
    split's place within its var times the ranges of the inner vars of the
    same role (the node's row-major index, as Inductor's is_compatible reads
    the node's ranges)."""
    out: dict[str, list[Split]] = {}
    for role, vs in (("iter", m.iter_vars), ("reduce", m.reduce_vars)):
        chain: list[Split] = []
        inner: sympy.Expr = sympy.S.One
        for v in reversed(vs):
            for p, q in m.var_splits.get(v, []):
                chain.append((p * inner, q / p, m.split_atom[(v, p)], v, p))
            inner = inner * m.ranges[v]
        out[role] = chain
    return out


def default_align(
    members: list[Member], sizes: dict[str, sympy.Expr], cmp: Cmp, seeds: bool = True
) -> tuple[list[tuple[str, str]], dict[tuple[str, int], int]]:
    """unify's post-pass: co-iterate by Inductor's grouping (REALIZER_SHAPES.md).
    Inductor's node schedule co-iterates nodes of one numel with no access
    linking them; here the members the parsed links left on their own loop
    vars take the reference's when their flat split chains agree. The
    reference is the first reduction member, else the first linked member,
    else the first member; its atoms are the kernel's. Every other atom is a
    candidate; the members holding candidates form components (connected
    through candidate atoms), each matched through one anchor, its first
    member in topological order: the anchor's iter chain against the
    reference's iter chain and its reduce chain against the reference's,
    split by split by flat place and size (`Cmp.eq`; a symbolic place it
    cannot prove is no match), an atom the anchor already shares with the
    reference having to sit where the reference has it. A pointwise anchor
    whose chain does not match the reference's iter chain may match its
    iter chain followed by its reduce chain (Inductor's `numel == numel *
    rnumel` with is_compatible: the reduce splits innermost), taking the
    reduce loop vars; its placement, inside the reduction's loop or in a
    sibling loop after it, is `_insert`'s and Inductor's node schedule's
    as before. A rename is per loop var, applied to every holder; a
    component renames every candidate the match names or nothing.
    When no arm matches because one candidate sub-dims a run of
    reference splits at its flat place (resnet's max-pool `p0[1024]` against
    `l0[64] x l1[16]`), the third arm asks for a split of that split at the
    first reference boundary: a seed `{(member, var position): place}` the
    caller feeds back through `Kernel`'s split refinement, after which the
    pieces match by flat place and size. Only the candidate is ever split;
    a reference split spanning several candidate splits is no match.
    Legality proves every in-kernel read on the real indices after.
    Returns ((member, arm) pairs, the wanted split): the arm is "" or " (r)".
    A component is renamed through its anchor's chain only: a member of it
    whose own candidate atoms the anchor does not hold keeps them, and is
    its own anchor on the caller's next pass (the fixed point); with
    `seeds=False` the third arm is off (later passes)."""
    aligned: list[tuple[str, str]] = []
    wanted: dict[tuple[str, int], int] = {}
    if len(members) < 2 or any(m.bad for m in members):
        return aligned, wanted
    holders: dict[str, OrderedSet[str]] = collections.defaultdict(OrderedSet)
    for m in members:
        for a in m.parallel + m.reduced:
            holders[a].add(m.name)
    by_name = {m.name: m for m in members}
    ref = next((m for m in members if m.is_reduction), None)
    if ref is None:
        linked = [
            m
            for m in members
            if any(len(holders[a]) > 1 for a in m.parallel + m.reduced)
        ]
        ref = linked[0] if linked else members[0]
    ref_atoms = OrderedSet(ref.parallel + ref.reduced)
    ref_chains = _chains(ref)
    # candidate components: members connected through non-reference atoms
    comp: dict[str, str] = {}  # candidate atom -> the component's anchor
    order: dict[str, int] = {}
    for m in _topo(members):
        order[m.name] = len(order)
        if m is ref:
            continue
        cands = [a for a in m.parallel + m.reduced if a not in ref_atoms]
        if not cands:
            continue
        roots = OrderedSet(comp[a] for a in cands if a in comp)
        root = min(roots, key=order.__getitem__) if roots else m.name
        for a, r in list(comp.items()):
            if r in roots:
                comp[a] = root
        for a in cands:
            comp[a] = root

    def match(
        chain: list[Split], ref_chain: list[Split], rename: dict[str, str]
    ) -> bool:
        if len(chain) != len(ref_chain):
            return False
        for (fp, q, a, _, _), (rfp, rq, ra, _, _) in zip(chain, ref_chain):
            if not (cmp.eq(fp, rfp) and cmp.eq(q, rq)):
                return False
            if a in ref_atoms:
                if a != ra:
                    return False
            elif rename.setdefault(a, ra) != ra:
                return False
        return True

    def seed(anchor: Member, chain: list[Split], ref_chain: list[Split]) -> bool:
        # the first candidate split that spans whole reference splits from
        # its flat place: cut it at the first boundary
        j = 0
        for fp, q, a, v, p in chain:
            while j < len(ref_chain) and cmp.lt(ref_chain[j][0], fp):
                j += 1
            if j >= len(ref_chain) or not cmp.eq(ref_chain[j][0], fp):
                return False
            rq = ref_chain[j][1]
            if cmp.eq(q, rq):
                j += 1
                continue
            if a not in ref_atoms and cmp.lt(rq, q) and cmp.divides(rq, q):
                wanted[(anchor.name, anchor.vars.index(v))] = p * rq
                return True
            return False
        return False

    rnumel = sympy.Mul(*[ref.ranges[v] for v in ref.reduce_vars])
    mixed = ref_chains["reduce"] + [
        (fp * rnumel, q, a, v, p) for fp, q, a, v, p in ref_chains["iter"]
    ]
    for root in OrderedSet(comp.values()):
        anchor = by_name[root]
        rename: dict[str, str] = {}
        chains = _chains(anchor)
        arm = ""
        ok = match(chains["iter"], ref_chains["iter"], rename) and (
            not chains["reduce"]
            or match(chains["reduce"], ref_chains["reduce"], rename)
        )
        if not ok and not chains["reduce"] and ref_chains["reduce"]:
            rename, arm = {}, " (r)"
            ok = match(chains["iter"], mixed, rename)
        if not ok:
            if not seeds:
                continue
            # the third arm: a split seed, applied by the caller's refinement.
            # A pointwise anchor whose iter chain spans numel * rnumel is
            # seeded against `iter ++ reduce` (the reduce splits innermost),
            # not against the iter chain of a reference whose total it does
            # not share (a dropout mask over a softmax row x its 8 columns
            # splits 68248 at 8, not at 8531)
            total = sympy.Mul(*[q for _, q, _, _, _ in chains["iter"]])
            ref_total = sympy.Mul(*[q for _, q, _, _, _ in ref_chains["iter"]])
            if (
                not chains["reduce"]
                and ref_chains["reduce"]
                and not cmp.eq(total, ref_total)
                and cmp.eq(total, ref_total * rnumel)
            ):
                seed(anchor, chains["iter"], mixed)
                continue
            for role in ("iter", "reduce"):
                if chains[role] and seed(anchor, chains[role], ref_chains[role]):
                    break
            else:
                if not chains["reduce"] and ref_chains["reduce"]:
                    seed(anchor, chains["iter"], mixed)
            continue
        if not rename:
            continue
        for m in members:
            if not any(a in rename for a in m.parallel + m.reduced):
                continue
            aligned.append((m.name, arm))
            m.split_atom = {k: rename.get(a, a) for k, a in m.split_atom.items()}
            m.parallel = [rename.get(a, a) for a in m.parallel]
            m.reduced = [rename.get(a, a) for a in m.reduced]
            m.reads = {
                b: OrderedSet(rename.get(a, a) for a in s) for b, s in m.reads.items()
            }
            m.writes = {
                b: OrderedSet(rename.get(a, a) for a in s) for b, s in m.writes.items()
            }
        for old, new in rename.items():
            holders[new] |= holders.pop(old)
            sizes.pop(old, None)
    return aligned, wanted


def unify(
    members: list[Member],
    cmp: Cmp | None = None,
    split: dict[tuple[str, int], int] | None = None,
    tied: list[tuple[Member, Term, Member, Term]] | None = None,
) -> dict[str, sympy.Expr]:
    """Refine members' vars and buffers into splits until all accesses agree;
    union splits linked by an access or tied whole (_walk_together). An input
    has no place of its own (see _Points). Fills each member's splits, atoms and
    roles; returns atom -> size. Members whose structure cannot be expressed
    (non-divisible chain, incomparable symbolic places, two splits of one var
    on one atom) get `bad` set."""
    cmp = cmp or Cmp()
    written = OrderedSet(b for m in members for b in m.write_bufs)
    pts: dict[Any, _Points] = {}
    for m in members:
        for v in m.vars:
            pts[(m.name, v)] = _Points(m.ranges[v])
    by_name = {m.name: m for m in members}
    for (name, pos), chunk in (split or {}).items():
        # the split move seeds a place; a split even when the var's range is
        # symbolic (the chain then gets a ceil top and a bound). The var is
        # named by its position in the member's own var order, which is the
        # same across the planning and codegen bodies (their symbols are not)
        places = [
            cmp.sv.simplify(cmp.norm(c))
            for c in (chunk if isinstance(chunk, tuple) else (chunk,))
        ]
        if any(not p.is_Integer for p in places):
            # a symbolic split place cannot seed the chain (it came from a size
            # ratio the facts could not reduce): the member is inexpressible
            by_name[name].bad = f"symbolic split chunk {chunk}"
            continue
        pts[(name, by_name[name].vars[pos])].splits.update(places)
    acc = [
        (m, a)
        for m in members
        for a in m.accesses
        if a.ranges is None and (a.buf in written or a.buf not in m.inconsistent)
    ]
    for _, a in acc:
        pts.setdefault(a.buf, _Points(None))
        if a.buf in written:
            pts[a.buf].splits.add(sympy.S.One)

    def hi_of(m: Member, t: Term) -> sympy.Expr:
        return t.hi if t.hi is not None else m.ranges[t.var]

    # terms that are no whole sub-dim of a buffer written here but that its
    # writer and a reader spell the same way (_same_walk): the two vars are
    # linked to each other, the buffer gets no place from them
    stores: dict[str, list[tuple[Member, Access]]] = {}
    for m, a in acc:
        if a.is_write:
            stores.setdefault(a.buf, []).append((m, a))
    walks = [
        (mw, t, m, u)
        for m, a in acc
        if not a.is_write
        for mw, w in stores.get(a.buf, [])
        if mw is not m
        for t, u in _same_walk(mw, w, m, a, cmp)
        if t not in w.full or u not in a.full
    ] + list(tied or ())

    changed, rounds = True, 0
    while changed:
        changed, rounds = False, rounds + 1
        if rounds > 64:
            # symbolic places that never close under propagation (seen once,
            # from a stride spread over several terms); a decline, not a hang
            for m in members:
                m.bad = m.bad or "breakpoint propagation did not converge"
            return {}
        for m, a in acc:
            for t in a.full:
                vp, bp = pts[(m.name, t.var)], pts[a.buf]
                hi = hi_of(m, t)
                for p in list(vp.splits):
                    # a split not provably beyond the span propagates (symbolic
                    # ranges: see _Points.add)
                    if cmp.leq(t.lo, p) and not cmp.lt(hi, p) and cmp.divides(t.lo, p):
                        changed |= bp.add(t.stride * cmp.div(p, t.lo), False, cmp)
                # a var's own range is a soft end for the buffer; ends that
                # landed on a var from elsewhere never propagate further
                p = m.ranges[t.var]
                if t.hi is None and cmp.divides(t.lo, p):
                    changed |= bp.add(t.stride * cmp.div(p, t.lo), True, cmp)
                s_hi = t.stride * cmp.div(hi, t.lo)
                for q, end in [(q, False) for q in bp.splits] + [
                    (q, True) for q in bp.ends
                ]:
                    if not cmp.divides(t.stride, q) or not cmp.leq(t.stride, q):
                        continue
                    if t.hi is not None and not cmp.leq(q, s_hi):
                        continue
                    changed |= vp.add(cmp.div(q, t.stride) * t.lo, end, cmp)
        for mw, t, mr, u in walks:
            vw, vr = pts[(mw.name, t.var)], pts[(mr.name, u.var)]
            hi = hi_of(mw, t)
            for src, dst in ((vw, vr), (vr, vw)):
                for p in list(src.splits):
                    if cmp.leq(t.lo, p) and not cmp.lt(hi, p):
                        changed |= dst.add(p, False, cmp)

    # split chains: splits (all inside the span) plus a top. The top is the
    # var's range when the chain divides it, else the smallest end at or
    # beyond the range that it divides, else R * ceil(range / R) for the
    # outermost split R (a masked split: the var is bounded and the lowering
    # masks the iterations past its range).
    chains: dict[Any, list[sympy.Expr] | None] = {}
    bad: dict[str, str] = {}
    for key, p in pts.items():
        places = cmp.order(list(p.splits))
        if places is None or not all(
            cmp.divides(a, b) for a, b in itertools.pairwise(places)
        ):
            chains[key] = None
            continue
        if p.top is not None:
            tops = [p.top] + [
                e for e in p.ends if not cmp.eq(e, p.top) and cmp.leq(p.top, e)
            ]
            tops = [t for t in tops if cmp.divides(places[-1], t)]
            if not tops:
                r = places[-1]
                tops = [cmp.sv.simplify(r * FloorDiv(p.top + r - 1, r))]
            best = tops[0]
            for t in tops[1:]:
                if cmp.lt(t, best):
                    best = t
            places = places + [best]
        chains[key] = places
    for m in members:
        for v in m.vars:
            if chains[(m.name, v)] is None:
                bad.setdefault(m.name, f"non-divisible or unordered split of {v}")
    for m, a in acc:
        if chains.get(a.buf) is None and a.full:
            bad.setdefault(m.name, f"non-divisible split of buffer {a.buf}")

    def splits(
        chain: list[sympy.Expr], lo: sympy.Expr, hi: sympy.Expr
    ) -> list[tuple[sympy.Expr, sympy.Expr]]:
        ps = [p for p in chain if cmp.leq(lo, p) and cmp.leq(p, hi)]
        return list(itertools.pairwise(ps))

    def term_hi(ch: list[sympy.Expr], t: Term) -> sympy.Expr:
        return (
            t.hi if t.hi is not None else ch[-1]
        )  # chain top, not the range: bounded vars

    uf = _UF()
    for m, a in acc:
        for t in a.full:
            ch = chains[(m.name, t.var)]
            if ch is None:
                continue
            for p, _ in splits(ch, t.lo, term_hi(ch, t)):
                uf.union(
                    ("v", m.name, t.var, p),
                    ("b", a.buf, cmp.sv.simplify(t.stride * cmp.div(p, t.lo))),
                )
    for mw, t, mr, u in walks:
        cw, cr = chains[(mw.name, t.var)], chains[(mr.name, u.var)]
        if cw is None or cr is None:
            continue
        theirs = [q for q, _ in splits(cr, u.lo, term_hi(cr, u))]
        for p, _ in splits(cw, t.lo, term_hi(cw, t)):
            if p in theirs:
                uf.union(("v", mw.name, t.var, p), ("v", mr.name, u.var, p))
    atom_size: dict[Any, sympy.Expr] = {}
    conflicts: OrderedSet[Any] = OrderedSet()
    for m in members:
        for v in m.vars:
            ch = chains[(m.name, v)]
            if ch is None:
                continue
            for p, q in itertools.pairwise(ch):
                a_ = uf.find(("v", m.name, v, p))
                size = cmp.div(q, p)
                if a_ in atom_size and not cmp.eq(atom_size[a_], size):
                    conflicts.add(a_)
                atom_size.setdefault(a_, size)

    names: dict[Any, str] = {}

    def name(a: Any) -> str:
        if a not in names:
            names[a] = f"l{len(names)}"  # loop vars: the kernel's shared loop dims
        return names[a]

    for m in members:
        m.var_splits, m.split_atom, m.bounded = {}, {}, OrderedSet()
        m.parallel, m.reduced, m.reads, m.writes = [], [], {}, {}
        # a member is unified again for every candidate kernel (sides, fuse,
        # each grid_reduce spelling): the levels a previous candidate placed
        # across programs are not this one's (left over, 5 candidates gave
        # BB sum_sum_sum's lanes a 15-atom partial priced at 1e17 MB)
        m.grid_reduced, m.replicated = [], []
        seen: OrderedSet[str] = OrderedSet()
        for i, v in enumerate(m.vars):
            ch = chains[(m.name, v)]
            if ch is None:
                continue
            if not cmp.eq(ch[-1], m.ranges[v]):
                m.bounded.add(v)
            ds = list(itertools.pairwise(ch))
            m.var_splits[v] = ds
            atoms = []
            for p, _ in ds:
                raw = uf.find(("v", m.name, v, p))
                a_ = name(raw)
                m.split_atom[(v, p)] = a_
                if raw in conflicts:
                    bad.setdefault(m.name, f"conflicting sizes on atom {a_}")
                if a_ in seen:
                    bad.setdefault(m.name, f"two splits of {m.name} on atom {a_}")
                seen.add(a_)
                atoms.append(a_)
            (m.parallel if i < m.n_iter else m.reduced).extend(reversed(atoms))
        for a in m.accesses:
            if a.ranges is not None:
                continue
            atoms_: OrderedSet[str] = OrderedSet()
            for t in a.terms:
                ch = chains[(m.name, t.var)]
                if ch is None:
                    continue
                for p, _ in splits(ch, t.lo, term_hi(ch, t)):
                    atoms_.add(name(uf.find(("v", m.name, t.var, p))))
            (m.writes if a.is_write else m.reads).setdefault(
                a.buf, OrderedSet()
            ).update(atoms_)
        m.bad = m.bad or bad.get(m.name)
    return {names[a]: s for a, s in atom_size.items() if a in names}


# ---------------------------------------------------------------- tree


@dataclasses.dataclass
class Loop:
    atom: str
    children: list[Any] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(frozen=True)
class Piece:
    var: sympy.Symbol
    index: int
    extent: int
    atom: str


@dataclasses.dataclass
class Leaf:
    member: Member
    piece: Piece | None = dataclasses.field(default=None, repr=False)


def leaves(t: Any) -> list[Member]:
    if isinstance(t, Leaf):
        return [t.member] if t.piece is None else []
    return [m for c in t.children for m in leaves(c)]


def _after(members: list[Member]) -> dict[str, OrderedSet[str]]:
    """Members a writer must follow: every reader of the old value of a
    storage it overwrites (the scheduler's WeakDeps, derived from the
    accesses)."""
    out: dict[str, OrderedSet[str]] = {m.name: OrderedSet() for m in members}
    for w in members:
        for buf, real in w.mutates.items():
            # a read of the writer's own output name is the new value (a
            # producer edge), every other name of the storage the old one:
            # rests on one writer per storage in a kernel (_verify_mutations
            # declines two), so no name of the storage is newer than buf
            out[w.name].update(
                r.name
                for r in members
                if r is not w
                and any(b != buf and r.storage(b) == real for b in r.read_bufs)
            )
    return out


def _topo(members: list[Member]) -> list[Member]:
    left, out, done = list(members), [], OrderedSet()
    writer = {b: m.name for m in members for b in m.write_bufs}
    after = _after(members)
    while left:
        for m in left:
            if all(
                writer.get(b) in (None, m.name) or writer[b] in done
                for b in m.read_bufs
            ) and all(r in done for r in after[m.name]):
                out.append(m)
                done.add(m.name)
                left.remove(m)
                break
        else:
            return members
    return out


class AtomLoop(NamedTuple):
    """The atom-loop form of a kernel (Kernel.atom_loop): a reduce level of
    small constant extent that is not a power of two is walked in-thread in
    steps instead of held as a tile of padded lanes. `bound`: the largest
    extent walked; `step`: lanes per trip (a power of two), 0 for the largest
    power of two dividing the extent; `order`: where a member's own loops
    hold the levels it can walk, "tree" (the placement's order), "outer" or
    "inner" (outside or inside the member's other own loops)."""

    bound: int
    step: int = 0
    order: str = "tree"

    def __str__(self) -> str:
        step = f" step {self.step}" if self.step else ""
        return f"atom loop {self.bound}{step}" + (
            "" if self.order == "tree" else f" {self.order}"
        )

    def walks(self, size: sympy.Expr) -> bool:
        """A constant extent with padded lanes as a tile, at most `bound`."""
        return (
            bool(size.is_Integer)
            and size <= self.bound
            and int(size) & (int(size) - 1) != 0
        )


class Kernel:
    """A candidate kernel: unified members, grid atoms and the placement tree."""

    def __init__(
        self,
        members: list[Member],
        split: dict[tuple[str, int], int] | None = None,
        grid_reduced: dict[str, sympy.Symbol | list[sympy.Symbol]] | None = None,
        refined: OrderedSet[tuple[str, int]] | None = None,
        chunked: tuple[dict[str, list[sympy.Symbol]], int] | None = None,
        held: dict[tuple[str, int], int] | None = None,
        x_kept: bool = False,
        atom_loop: AtomLoop | None = None,
        flip_form: bool = False,
        index64: bool = False,
        own_realizer: bool = False,
    ) -> None:
        """`split` seeds a place in a member var, keyed (member name, the
        var's position in the member's own var order) so the key survives a
        re-planned body (the split move: the var is cut into (chunks,
        within-chunk) atoms); the keys in `refined` are the size default's
        own seeds (its third arm) and print as that move; `grid_reduced` names, per
        member, a reduce var whose outermost atom is a reduce level placed
        across programs (a bare var: the split move's chunk slot, the inner
        digit staying the program's loop), or a list of reduce vars every
        atom of which is (the grid-reduce move without a chunk: one partial
        per lane along them, `lane_reduced`): the member writes one partial
        per program and the
        level is finalized after the kernel (`finalize`, per atom: `wrapper`,
        a workspace the wrapper reduces; `node`, the member's own [P, cols]
        buffer an ordinary graph node reduces). An atom is a grid atom iff every
        member is parallel along it or grid-reduces it. `chunked` is the
        kernel-level fact of CHUNKED_ROWS.md: ({column member: its reduce
        vars}, chunk): the rows (the atoms of those vars, in flat order)
        are partitioned across programs in chunks of `chunk` consecutive
        flat rows and the column members' partials are finalized after the
        kernel; the row atoms stay real atoms (and Loops), a column member
        keeps them in `reduced` and lists them in `grid_reduced`, and they
        are not grid atoms. Every member is parallel along all of them or
        grid-reduces all of them, and holds them in flat order. `x_kept`:
        the realization keeps x on a single grid atom a member is reduced
        across (a program holds XBLOCK lanes of partials), where its rule
        makes the grid scalar; it declines where that rule keeps x itself.
        `atom_loop`: the realization walks its small padded tile levels in
        steps (AtomLoop); it declines where no level is one. Its order is
        the placement's (_insert). `flip_form`: the realization takes the
        reduction form it does not choose (a node's second text,
        launch.TextChoice), as ST_FORCE_FORM=flip asks it. `index64`: a
        bounded tile of the realization indexes in 64 bits (the second text
        made again where its emission found no bounds its index arithmetic
        stays in int32 under, triton_emit.NO_INDEX_BOUNDS). `own_realizer`:
        the realization skips the Inductor-shaped attempt and takes the
        tree's rules per level (a late re-cut of a node whose masked take
        did: the cut changes, not the form)."""
        self.cmp = Cmp()
        self.x_kept = x_kept
        self.atom_loop = atom_loop
        self.flip_form = flip_form
        self.index64 = index64
        self.own_realizer = own_realizer
        self.error: str | None = None
        self.side_pieces: dict[str, list[Piece]] = {}
        # the held move: a split whose inner atoms stay inside the program as
        # loops; the outer atom joins the grid and members that do not
        # iterate it are replicated along it
        self.held = dict(held or {})
        self.held_atoms: OrderedSet[str] = OrderedSet()  # the rows kept in-program
        named0 = {m.name: m for m in members}
        self.split = dict(split or {})
        for (n, i), chunk in self.held.items():
            m = named0[n]
            if V.graph.sizevars.statically_known_lt(chunk, m.ranges[m.vars[i]]):
                self.split[(n, i)] = chunk  # a whole held var needs no split
        self.refined: OrderedSet[tuple[str, int]] = OrderedSet(refined or ())
        wide = [m for m in members if m.wide_sides]
        if wide:
            self.members = members
            self.sizes = {}
            self.grid = []
            self.root = []
            self.moves = []
            self.finalize = {}
            self.chunked = None
            self.wanted_split = {}
            self.error = next((f"{m.name}: {m.bad}" for m in members if m.bad), None)
            if self.error:
                return
            for m in wide:
                outputs = OrderedSet([m.storage(b) for b in m.write_bufs])
                for c in members:
                    if c is not m and any(c.storage(b) in outputs for b in c.read_bufs):
                        self.error = (
                            f"partition: {c.name} reads output of wide member {m.name}"
                        )
                        return
            if chunked is not None:
                self.error = "partition: wide sides under a chunked root"
                return
        written = OrderedSet(b for m in members for b in m.write_bufs)
        readers = collections.Counter(b for m in members for b in m.read_bufs)
        linking = written | OrderedSet(b for b, n in readers.items() if n >= 2)
        # a storage overwritten in the kernel links its old-value readers to
        # the writer (the same-index rule needs their reads parsed)
        mutated = OrderedSet(real for m in members for real in m.mutates.values())
        stale = OrderedSet(
            b for m in members for b in m.read_bufs if m.storage(b) in mutated
        )
        linking |= stale
        for m in members:
            m.link(linking, written)
        shared = OrderedSet(b for b, n in readers.items() if n >= 2) - written - stale
        tied = _walk_together(members, shared, self.cmp)
        self.sizes = unify(members, self.cmp, self.split, tied)
        # every move names itself: "Inductor + moves" is read off this list,
        # and a kernel with no moves must be Inductor's text (census rule)
        named = {m.name: m for m in members}
        self.moves: list[str] = []
        # a partitioned var's innermost atom -> its Partition (the atom's
        # extent is the main piece's; the side pieces replay the body)
        self.pieces: dict[str, Partition] = {}
        for m in members:
            for v, spec in m.partition.items():
                self.moves.append(f"piece:{m.name}.{v}@{spec}")
                if v not in m.var_splits:
                    continue
                atom = m.atoms_of(v)[-1]
                prev = self.pieces.setdefault(atom, spec)
                # one atom has one extent: a second main piece is refused
                if not wide and prev.pieces[prev.main] != spec.pieces[spec.main]:
                    self.error = self.error or (
                        f"partition: atom {atom} has main piece {prev} and "
                        f"{spec} ({m.name}.{v})"
                    )
        for n, i in self.split:
            m, v = named[n], named[n].vars[i]
            if (n, i) in self.held:
                self.moves.append(f"held:{n}.{v} x {self.held[(n, i)]}")
            elif (n, i) in self.refined:
                pieces = "x".join(
                    str(q / p) for p, q in reversed(m.var_splits.get(v, []))
                )
                self.moves.append(f"size_default:{n} (split {m.ranges[v]}={pieces})")
            else:
                self.moves.append(f"split:{n}.{v}")
        aligned, self.wanted_split = default_align(members, self.sizes, self.cmp)
        # to a fixed point: a member another anchor's component carried is
        # renamed where that chain names its atoms only (PADDED_WRITE_DIGITS.md,
        # pyhpc's where_77); each pass retires a candidate atom, so it ends
        while aligned and not self.wanted_split:
            more, _ = default_align(members, self.sizes, self.cmp, seeds=False)
            if not more:
                break
            aligned += more
        self.moves += [f"size_default:{n}{arm}" for n, arm in aligned]
        if wide:
            self.pieces = {
                m.atoms_of(v)[-1]: spec
                for m in members
                for v, spec in m.partition.items()
                if v in m.var_splits
            }
        self.members = _topo(members)
        self.finalize: dict[str, str] = {}  # grid-reduced atom -> finalize kind
        # (row atoms in flat order, chunk) and the input it was keyed by
        self.chunked: tuple[list[str], int] | None = None
        self.chunked_vars = chunked
        levels: dict[str, list[str]] = {}  # member name -> grid-reduced atoms
        self.lane_reduced: list[str] = []  # the list form's atoms: a slot per lane
        for name_, v in (grid_reduced or {}).items():
            m = next(x for x in members if x.name == name_)
            if isinstance(v, (list, tuple)):
                # whole vars, or (var, place): the var's atoms at places >= place,
                # an outer run of a joined var, resolved after unify so a split
                # seed refining the var cannot rename the selection
                atoms = []
                for u in v:
                    if isinstance(u, tuple):
                        u, place = u
                        atoms += [
                            m.split_atom[(u, p)]
                            for p, _ in reversed(m.var_splits.get(u, []))
                            if self.cmp.sv.statically_known_geq(p, place)
                        ]
                    elif u in m.var_splits:
                        atoms += m.atoms_of(u)
                self.lane_reduced += [a for a in atoms if a not in self.lane_reduced]
            else:
                atoms = [m.atoms_of(v)[0]] if v in m.var_splits else []
            if atoms:
                levels[name_] = atoms
        # (reader, writer, storage) -> the reader's maps onto the writer's write
        # of the storage's old value: all identity (Inductor's fusable_weak_dep:
        # same index, same size); filled by _verify
        self.mutation_edges: dict[tuple[str, str, str], Any] = {}
        self.scatter_proofs: dict[str, dict[str, Any]] = {}
        # (alias, sibling alias) -> the base dim along which their views are
        # disjoint (the cat dim); filled by _verify_aliases
        self.alias_disjoint: dict[tuple[str, str], int] = {}
        # (consumer, buf) -> (producer, {read index: read map}); filled by _verify
        self.read_maps: dict[tuple[str, str], tuple[Member, dict[sympy.Expr, Any]]] = {}
        # (P, Q) of the read maps, as REPLAY_POINTS and REPLAY_CHAIN count
        # them; filled by _replay_bound
        self.replay_reach: tuple[int, int] = (0, 1)
        for m in self.members:
            if m.bad:
                self.error = self.error or f"{m.name}: {m.bad}"
            self.error = self.error or m.rotation_error
            if m.rotations:
                self.error = self.error or _rotation_error(m, self.members)
        self.error = self.error or (
            _main_alignment_error(self.members, self.cmp)
            if wide
            else _piece_offset_error(self.members, self.pieces)
        )
        writers: dict[str, str] = {}
        for m in self.members:
            for b in m.write_bufs:
                if b in writers:
                    self.error = (
                        self.error or f"{b} written by {writers[b]} and {m.name}"
                    )
                writers[b] = m.name
        if self.error:
            self.grid: list[str] = []
            self.root: list[Any] = []
            return
        side_axes: OrderedSet[str] = OrderedSet()
        for m in sorted(wide, key=lambda m: m.name):
            for v, spec in m.partition.items():
                if not spec.wide:
                    continue
                if len(m.atoms_of(v)) != 1:
                    self.error = "partition: a split wide side axis"
                    return
                side_axes.update(m.atoms_of(v))
                pieces = self.side_pieces.setdefault(m.name, [])
                for i in spec.sides():
                    lo, hi = spec.pieces[i]
                    atom = f"p{sum(len(ps) for ps in self.side_pieces.values())}"
                    pieces.append(Piece(v, i, hi - lo, atom))
                    self.sizes[atom] = sympy.Integer(hi - lo)
        for name_, atoms in levels.items():
            m = self.by_name[name_]
            for atom in atoms:
                if atom not in m.reduced:
                    self.error = f"{name_} does not reduce {atom}"
                    return
                m.reduced.remove(atom)
                m.grid_reduced.append(atom)
                # over a buffer the post pass cut (NODE_CUTS) the finalize is
                # a graph node
                to_node = any(b in node_cuts(V.graph) for b in m.writes)
                self.finalize[atom] = "node finish" if to_node else "wrapper"
                self.moves.append(f"grid_reduce:{name_}.{atom}")
        # a grid level is shared: every member reducing that atom splits it
        # the same way (its split is one atom), so it can join the grid
        for name_, atoms in levels.items():
            for atom in atoms:
                for m in self.members:
                    if atom not in m.parallel and atom not in m.grid_reduced:
                        epi = "" if atom in m.reduced else self._epilogue_of(m, levels)
                        self.error = f"{atom} is grid-reduced by {name_} but not split by {m.name}"
                        if epi:
                            self.error = f"{epi}: {name_} grid-reduces {atom}"
                        return
        rows: list[str] = []
        if chunked is not None:
            col_vars, chunk = chunked
            for name_, vs in col_vars.items():
                m = self.by_name[name_]
                atoms = [a for v in vs if v in m.var_splits for a in m.atoms_of(v)]
                if not atoms or any(a not in m.reduced for a in atoms):
                    self.error = f"chunked rows: {name_} does not reduce {atoms}"
                    return
                if rows and sorted(atoms) != sorted(rows):
                    self.error = f"chunked rows differ: {rows} vs {atoms} ({name_})"
                    return
                rows = rows or atoms

            # the flat order of R is the row side's (the planner flattens
            # node1 by its own var order); a column member holding the rows
            # in another order keeps it (grid_reduced), as the planner's
            # node2 keeps its own entries

            def held_rows(m: Member) -> list[str]:
                return [
                    a
                    for v in m.vars
                    if v in m.var_splits
                    for a in m.atoms_of(v)
                    if a in rows
                ]

            for m in self.members:
                if m.name not in col_vars and OrderedSet(held_rows(m)) == OrderedSet(
                    rows
                ):
                    rows = held_rows(m)
                    break
            for m in self.members:
                rows_held = held_rows(m)
                if m.name in col_vars:
                    m.grid_reduced = rows_held
                    continue
                if any(a not in m.parallel for a in rows):
                    epi = "" if rows_held else self._epilogue_of(m, col_vars)
                    who = f"{epi}: it" if epi else m.name
                    self.error = f"{who} is not parallel along the chunked rows {rows}"
                    return
                # another axis order is only another stride per row atom
                # slot; within one var the atoms are digits of the var's own
                # slot, which is spelled along the flat order
                for v in m.vars:
                    held = (
                        [a for a in m.atoms_of(v) if a in rows]
                        if v in m.var_splits
                        else []
                    )
                    if held != [a for a in rows if a in held]:
                        self.error = (
                            f"chunked rows out of flat order in {m.name}: {held}"
                        )
                        return
            self.chunked = (rows, chunk)
            # the wrapper form's kernel either way; over buffers the post
            # pass cut (NODE_CUTS) its finalizes are graph nodes
            cut = node_cuts(V.graph)
            cols = [self.by_name[n] for n in col_vars]
            to_node = any(b in cut for m in cols for b in m.writes)
            self.finalize["chunk"] = "node finish" if to_node else "wrapper"
            for name_ in col_vars:
                self.moves.append(f"blocked:{name_}.{{{', '.join(rows)}}}")
        # an atom is a grid atom iff every member is parallel along it or
        # grid-reduces it; under the held move a pure member that does not
        # iterate the atom at all is replicated along it instead (its body is
        # invariant in the atom), and the split's inner atoms stay loops
        inner: OrderedSet[str] = OrderedSet()
        for (n, i), chunk in self.held.items():
            m = self.by_name[n]
            v = m.vars[i]
            # the atoms within the chunk (a later refinement may cut it again)
            for p, _ in m.var_splits.get(v, []):
                if self.cmp.lt(p, chunk):
                    inner.add(m.split_atom[(v, p)])

        def replicable(m: Member) -> bool:
            return bool(self.held) and not m.scatters and not m.mutates

        def admits(m: Member, a: str) -> bool:
            if a in m.parallel or a in m.grid_reduced:
                return True
            return replicable(m) and a not in m.loop_atoms

        self.held_atoms = inner
        grid: list[str] = []
        for m in self.members:
            for a in m.parallel + m.grid_reduced:
                if a in grid or a in rows or a in inner or a in side_axes:
                    continue
                if all(admits(o, a) for o in self.members):
                    grid.append(a)
        for m in self.members:
            m.replicated = [
                a for a in grid if a not in m.parallel and a not in m.grid_reduced
            ]
            if m.replicated:
                self.moves.append(f"replicate:{m.name}.{{{', '.join(m.replicated)}}}")
        # a replicated member writes from one program; a member mutating that
        # storage writes it from every program, and the kernel orders nothing
        # across programs (sum_sum_019999975a39: a `full` replicated to program
        # 0 beside the copy overwriting part of it, the fill landing after)
        mutated = {real: o.name for o in self.members for real in o.mutates.values()}
        for m in self.members:
            for b in m.write_bufs if m.replicated else ():
                real = m.storage(b)
                if real in mutated and mutated[real] != m.name:
                    self.error = (
                        f"replicated {m.name} writes {b}, which {mutated[real]} mutates:"
                        " no order across programs"
                    )
                    return
        self.replan(grid)
        if self.chunked is not None:
            # MO2's node form: the chunk index is a grid atom and the rows are
            # one program's chunk, so a column member's partial is a store to
            # its own [P, cols] buffer and the finalize an ordinary graph node;
            # with no grid atom the partials go to a workspace the wrapper
            # finalizes
            total = sympy.Mul(*[self.sizes[a] for a in rows])
            if self.grid and self.cmp.eq(total, sympy.Integer(self.chunked[1])):
                self.finalize["chunk"] = "node"
            # the natural placement only groups the members; the chunked
            # placement is verified (sibling nests over the rows would be
            # declined by the row-loop rule)
            self.replan(self.grid, self._chunked_root())

    def _chunked_root(self) -> list[Any]:
        """The chunked kernel's placement (CHUNKED_ROWS.md): one nest over the
        row atoms in flat order, the natural placement's leaf groups as
        sibling sub-nests under it (their own atoms, the rows removed), the
        column members last, under the last sub-nest of their own atoms
        (the planner's node schedule: node1's side ahead of the partials)."""
        if self.side_pieces:
            self.error = "partition: wide sides under a chunked root"
            return self.root
        rows = list(self.chunked_atoms())
        cols = [m for m in self.members if m.grid_reduced]
        groups: list[tuple[list[str], list[Member]]] = []

        def collect(children: list[Any], path: list[str]) -> None:
            # in placement order: a run of leaves is one group, a Loop recurses
            run: list[Member] = []
            for c in children:
                if isinstance(c, Leaf):
                    if c.member not in cols:
                        run.append(c.member)
                    continue
                if run:
                    groups.append(([a for a in path if a not in rows], run))
                    run = []
                collect(c.children, path + [c.atom])
            if run:
                groups.append(([a for a in path if a not in rows], run))

        collect(self.root, [])
        skip = OrderedSet([*rows, *self.grid])
        col_path = [a for a in cols[0].loop_atoms if a not in skip] if cols else []
        # a column member reading what a member of the last sub-nest reduces
        # there (a row stat) runs after that nest closes: its own sub-nest
        read = OrderedSet(b for c in cols for b in c.read_bufs)
        after = groups and any(m.write_bufs & read for m in groups[-1][1])
        if not groups or groups[-1][0] != col_path or after:
            groups.append((col_path, []))
        groups[-1][1].extend(cols)
        outer = Loop(rows[0])
        tail = outer
        for a in rows[1:]:
            tail.children.append(Loop(a))
            tail = tail.children[-1]
        for path, group in groups:
            node = tail
            for a in path:
                node.children.append(Loop(a))
                node = node.children[-1]
            node.children += [Leaf(m) for m in group]
        return [outer]

    def replan(self, grid: list[str], root: list[Any] | None = None) -> None:
        """Place every member under `grid` (or take the placement `root`) and
        verify legality."""
        self.grid = list(grid)
        self.root = []
        self.read_maps = {}
        self.replay_reach = (0, 1)
        self.mutation_edges = {}
        self.scatter_proofs = {}
        self.alias_disjoint = {}
        self.error = None
        if self.side_pieces:
            if self.chunked is not None:
                self.error = "partition: wide sides under a chunked root"
            elif any(m.replicated for m in self.members):
                self.error = "partition: wide sides with replicated members"
            elif any(m.grid_reduced for m in self.members):
                self.error = "partition: wide sides with grid reductions"
            elif root is not None:
                self.error = "partition: wide sides with an explicit root"
            elif any(
                a in grid
                for m in self.members
                for piece in self.side_pieces.get(m.name, [])
                for a in [piece.atom, *m.atoms_of(piece.var)]
            ):
                self.error = "partition: a wide side axis in the launch grid"
            if self.error:
                return
        if root is not None:
            self.root = root
        else:
            for m in self.members:
                self.error = self._insert(m)
                if self.error:
                    return
        self.error = self._verify()
        if self.error or not self.side_pieces:
            return
        for m in self.members:
            for piece in self.side_pieces.get(m.name, []):
                self.error = self._insert(m, piece)
                if self.error:
                    return

    @property
    def by_name(self) -> dict[str, Member]:
        return {m.name: m for m in self.members}

    def producers(self, c: Member) -> dict[str, str]:
        return {
            m.name: b
            for m in self.members
            if m is not c
            for b in m.write_bufs
            if b in c.read_bufs
        }

    def _epilogue_of(self, m: Member, reducers: dict[str, Any]) -> str:
        """Decline text for a member that blocks a grid reduction only by reading
        its result. Pure: it reads nothing else made in the kernel, so it could
        run after the finalize."""
        prods = self.producers(m)
        fed = [n for n in reducers if n in prods]
        if not fed:
            return ""
        kind = "a pure" if m.rtype is None and len(fed) == len(prods) else "an"
        return f"{m.name} is {kind} epilogue of {fed[0]} (reads {prods[fed[0]]})"

    def _insert(self, c: Member, piece: Piece | None = None) -> str | None:
        if piece is not None:
            if self.chunked is not None:
                return "partition: wide sides under a chunked root"
            if c.replicated:
                return "partition: wide sides with replicated members"
            skip = OrderedSet(self.grid) | OrderedSet(c.atoms_of(piece.var))
            path = [a for a in c.loop_atoms if a not in skip] + [piece.atom]
            tail = self.root
            for a in path:
                loop = Loop(a)
                tail.append(loop)
                tail = loop.children
            tail.append(Leaf(c, piece))
            return None
        prods = OrderedSet(self.producers(c))
        # the atom-loop form's order: the levels it can walk go outside or
        # inside the member's other loops. Outside, the member does not enter
        # a producer's loop over another level first: it joins the last nest
        # over a level it walks (a second walk of the level reloads what the
        # first made), or opens its own. No placed loop is moved
        form = self.atom_loop
        order = "tree" if form is None else form.order
        small: list[str] = []
        if form is not None and order != "tree":
            small = [a for a in c.loop_atoms if form.walks(self.sizes[a])]
            small = [a for a in small if a not in self.grid]
        outer = bool(small) and order == "outer"
        left = False  # of a producer's loop the tree order shares
        children, enclosing = self.root, []
        while True:
            idx = [
                i
                for i, ch in enumerate(children)
                if OrderedSet(n.name for n in leaves(ch)) & prods
            ]
            share = [
                i
                for i, ch in enumerate(children)
                if any(n.read_bufs & c.read_bufs for n in leaves(ch))
            ]
            k = idx[-1] if idx else (share[-1] if share else None)
            if k is None or (k != len(children) - 1 and not idx):
                # nothing here places this member: outside, it still joins the
                # last nest when that nest walks its level
                ch = children[-1] if outer and children and not enclosing else None
                if (
                    isinstance(ch, Loop)
                    and ch.atom in small
                    and all(ch.atom in n.parallel for n in leaves(ch))
                ):
                    enclosing.append(ch.atom)
                    children = ch.children
                break
            ch = children[k]
            if (
                outer
                and isinstance(ch, Loop)
                and ch.atom in c.loop_atoms
                and ch.atom not in small
                and not all(a in enclosing for a in small)
            ):
                left, ch = True, children[-1]
                if k == len(children) - 1 or len(children) - 1 not in share:
                    break
                if not (isinstance(ch, Loop) and ch.atom in small):
                    break
            inside = [n for n in leaves(ch) if n.name in prods]
            if (
                isinstance(ch, Loop)
                and ch.atom in c.loop_atoms
                and all(ch.atom in n.parallel for n in inside)
            ):
                enclosing.append(ch.atom)
                children = ch.children
            else:
                break
        rest = [a for a in c.loop_atoms if a not in enclosing and a not in self.grid]
        mine = [a for a in rest if a in small]
        others = [a for a in rest if a not in small]
        if left or rest != (mine + others if outer else others + mine):
            # the order two reduced levels are folded in changes with it
            if len(c.reduced) > 1 and not splittable(c.rtype):
                return f"{form}: {c.name} is {c.rtype} across the interchanged levels"
            rest = mine + others if outer else others + mine
            self.moves.append(f"atom_order:{c.name}.{{{', '.join(small)}}}:{order}")
        tail = children
        for a in rest:
            lp = Loop(a)
            tail.append(lp)
            tail = lp.children
        tail.append(Leaf(c))
        return None

    def chunked_atoms(self) -> OrderedSet[str]:
        """The row atoms of a chunked kernel: in grid's role for legality
        (one program owns one flat row, so same row coordinates mean the
        same program), while staying Loops in the tree."""
        return OrderedSet(self.chunked[0]) if self.chunked else OrderedSet()

    def paths(self) -> list[tuple[Member, list[str]]]:
        out: list[tuple[Member, list[str]]] = []

        def walk(t: Any, path: list[str]) -> None:
            if isinstance(t, Leaf):
                if t.piece is None:
                    out.append((t.member, path))
            else:
                for ch in t.children:
                    walk(ch, path + [t.atom])

        for t in self.root:
            walk(t, [])
        return out

    def _verify(self) -> str | None:
        from .legality import check_edge, identity_map

        pos: dict[str, int] = {}
        path: dict[str, list[Any]] = {}

        def walk(t: Any, loops: list[Any]) -> None:
            if isinstance(t, Leaf):
                if t.piece is None:
                    pos[t.member.name] = len(pos)
                    path[t.member.name] = loops
            else:
                for ch in t.children:
                    walk(ch, loops + [t])

        for t in self.root:
            walk(t, [])
        rows = list(self.chunked_atoms())
        if rows:
            # one program owns one flat row: every member sits under the
            # same row Loops, or a sibling would run another program's rows
            heads = [path[m.name][: len(rows)] for m in self.members]
            if [x.atom for x in heads[0]] != rows or any(
                any(x is not y for x, y in zip(h, heads[0])) or len(h) != len(rows)
                for h in heads
            ):
                return f"not every member is under the chunked row loops {rows}"
        by = self.by_name
        for c in self.members:
            for pn, buf in self.producers(c).items():
                if pos[pn] > pos[c.name]:
                    return f"{c.name} placed before its producer {pn}"
                if by[pn].grid_reduced:
                    # the partials are combined after the kernel: there is no
                    # finished value of buf for an in-kernel reader
                    return f"{pn} is finalized after the kernel: {c.name} cannot read {buf} in it"
                common = []
                for x, y in zip(path[pn], path[c.name]):
                    if x is not y:
                        break
                    common.append(x.atom)
                shared = (
                    OrderedSet(self.grid) | self.chunked_atoms() | OrderedSet(common)
                )
                # a replicated producer holds the same value in every program
                # along its replicated atoms: no coordinate to pin there
                shared -= OrderedSet(by[pn].replicated)
                err, maps = check_edge(c, by[pn], buf, shared, self.cmp)
                if err:
                    return err
                self.read_maps[(c.name, buf)] = (by[pn], maps)
                if any(not identity_map(rm) for rm in maps.values()):
                    why = self._replay_refusal(by[pn])
                    if why:
                        return f"{c.name} reads {buf} at other coordinates: {why}"
                    self.moves.append(f"recompute:{c.name}.{buf}")
        return (
            self._replay_bound()
            or self._verify_aliases()
            or self._verify_scatters()
            or self._verify_mutations(pos)
        )

    def _replay_bound(self) -> str | None:
        """Why the replays the read maps ask for are over the recompute bound
        (REPLAY_POINTS, REPLAY_CHAIN); sets `replay_reach`. A member replayed
        at k coordinates replays the pointwise members it reads k times each,
        at whatever coordinates it reads them, so the points multiply along a
        chain of readers; a reduction is never replayed and ends the chain."""
        from .legality import identity_map

        readers: dict[str, list[tuple[str, int]]] = {}
        for (c, _), (p, maps) in self.read_maps.items():
            n = sum(not identity_map(rm) for rm in maps.values())
            readers.setdefault(p.name, []).append((c, n))
        runs: dict[str, int] = {}

        def chain(name: str) -> int:
            if name not in runs:
                rs = () if self.by_name[name].is_reduction else readers.get(name, ())
                runs[name] = max((max(n, 1) * chain(c) for c, n in rs), default=1)
            return runs[name]

        edges = [(n, c, p) for p, rs in readers.items() for c, n in rs]
        n, c, p = max(edges, default=(0, "", ""))
        q, at = max(((chain(name), name) for name in readers), default=(1, ""))
        self.replay_reach = (n, q)
        over = f"over the recompute bound (P {REPLAY_POINTS}, Q {REPLAY_CHAIN})"
        if n > REPLAY_POINTS:
            return f"{c} recomputes {p} at {n} points: {over}"
        if q > REPLAY_CHAIN:
            return f"{at} would run at {q} points along its chain of readers: {over}"
        return None

    def _replay_refusal(self, p: Member) -> str | None:
        """Why a read of p's buffer at other coordinates than p stores at
        cannot run p's body again there (the lowering's replay, which also
        replays the pointwise members p reads from; a reduction's result is
        never replayed). A replay is the stored value only when the body
        reads memory nothing in the kernel overwrites: a mutated storage
        holds its old value only until the mutation's store. (A buffer stored
        with a mode has no reader in the kernel at all: _verify_scatters; a
        replayed random draw is the Emitter's to check, which knows the
        stream each draw is spelled on: Emitter.draw.)"""
        overwritten = OrderedSet(st for m in self.members for st in m.mutates.values())
        seen: OrderedSet[str] = OrderedSet()
        todo = [p]
        while todo:
            q = todo.pop()
            if q.name in seen or q.is_reduction:
                continue
            seen.add(q.name)
            stale = [b for b in q.read_bufs if q.storage(b) in overwritten]
            if stale:
                return f"{q.name} reads {stale[0]}, which the kernel overwrites"
            todo.extend(self.by_name[n] for n in self.producers(q))
        return None

    def _verify_scatters(self) -> str | None:
        """What replaces the dense-write rule for a scatter (a write through a
        gathered address) or a store with a mode (an atomic add at any
        address), recorded as `scatter_proofs[buf]`: no member reads the
        storage under any of its names (Inductor: a synchronizing store mode
        never satisfies a read, and fusable_weak_dep's `not indirect` clause;
        the lowering has no stored value to hand a reader, the memory holds
        the sum), exactly one writer of the storage, and a store mode
        Inductor spells (None or atomic_add). Every lane of the member's
        domain runs once by construction (its node vars are products of loop
        vars), the device assert is Inductor's text, and the dense mask is
        verify()'s."""
        for w in self.members:
            modes = {b: m for b, m in w.store_modes.items() if m is not None}
            modes.update(w.scatters)
            for buf, mode in modes.items():
                if mode not in (None, "atomic_add"):
                    return f"{w.name}: store mode {mode} of {buf}"
                st = w.storage(buf)
                for o in self.members:
                    if any(o.storage(b) == st for b in o.read_bufs):
                        return f"{o.name} reads {buf}, a scatter of {w.name}"
                    if o is not w and any(o.storage(b) == st for b in o.write_bufs):
                        return f"{buf}'s storage is written by {o.name} and scattered by {w.name}"
                self.scatter_proofs[buf] = {
                    "writer": w.name,
                    "mode": mode,
                    "names": sorted(OrderedSet([buf, st])),
                    "storage": st,
                }
        return None

    def _verify_aliases(self) -> str | None:
        """An alias (a view of a base buffer) is written under its own name
        with the base's strides and no offset, so nothing in the kernel can
        relate it to the base: no member reads, writes or mutates the base
        under its own name (Inductor never fuses a reader or a mutator of the
        base with the alias writer: the concat Nop node sits between them).
        Another view of the base in the kernel (a sibling cat input written
        or read: two names of one storage) is allowed when the layouts prove
        the two views disjoint (`_disjoint_views`: distinct storages for every
        rule of the kernel), else a decline."""
        for m in self.members:
            for buf, base in m.alias_of.items():
                for o in self.members:
                    for b in o.read_bufs | o.write_bufs:
                        if b == buf or o.storage(b) != base:
                            continue
                        d = (
                            None
                            if b == base
                            else _disjoint_views(m, buf, o, b, self.cmp)
                        )
                        if d is None:
                            return f"{m.name}: {buf} and {o.name}'s {b} share storage {base}"
                        self.alias_disjoint[(buf, b)] = d
        return None

    def _verify_mutations(self, pos: dict[str, int]) -> str | None:
        """Inductor's rule for fusing the readers of a storage's old value with
        its writer (Scheduler.fusable_weak_dep): one writer, every read of the
        old value at the writer's own index and size, and the reads placed
        before the write. Several reading members are what Inductor admits
        too: its "one reading node" is the fused node the readers already
        form; each lane reads its own element before writing it, whoever
        reads it."""
        from .legality import check_edge, identity_map

        writers: dict[str, Member] = {}
        for w in self.members:
            for buf, real in w.mutates.items():
                if real in writers:
                    return f"{real} is overwritten by {writers[real].name} and {w.name}"
                writers[real] = w
                # the old value is read under the storage's own name or an
                # earlier mutation's (read_real): one storage, one rule; the
                # writer's own output name is the new value (a producer edge),
                # and with one writer per storage no other name is newer
                readers = [
                    (r, b)
                    for r in self.members
                    if r is not w
                    for b in r.read_bufs
                    if b != buf and r.storage(b) == real
                ]
                if readers and buf in w.scatters:
                    # fusable_weak_dep's `not indirect` clause
                    return f"{real} is overwritten through a gathered index: {readers[0][0].name} cannot read its old value in the kernel"
                for r, read_buf in readers:
                    if read_buf in r.read_alias:
                        # the view's index carries no offset: no same-index
                        # proof across the two layouts
                        return f"{r.name} reads the old value of {real} through its view {read_buf}"
                    if pos[r.name] > pos[w.name]:
                        return f"{r.name} reads the old value of {real} after {w.name} overwrites it"
                    shared = OrderedSet(self.grid) | self.chunked_atoms()
                    err, maps = check_edge(
                        r, w, buf, shared, self.cmp, read_buf=read_buf
                    )
                    if err:
                        return err
                    if not all(identity_map(rm) for rm in maps.values()):
                        return f"{r.name} reads the old value of {real} at another coordinate than {w.name} writes"
                    self.mutation_edges[(r.name, w.name, real)] = maps
        return None

    def show(self, real: Any = None) -> str:
        """The placement tree over the kernel's loop vars (l0, l1, ...; a
        node var is a product of loop vars); with a realization, each loop
        var is marked block or loop as realized."""
        head = f"loop vars {dict(sorted(self.sizes.items()))} grid {self.grid}"
        if self.chunked:
            head += f" blocked {{{', '.join(self.chunked[0])}}} x {self.chunked[1]}"
        if self.finalize:
            head += f" finalize {self.finalize}"
        lines = [head]
        if self.moves:
            lines.append(f"moves {self.moves}")
        for name, pos in self.split:
            m = self.by_name[name]
            var = m.vars[pos]
            lvs = ", ".join(f"{a}[{self.sizes.get(a)}]" for a in m.atoms_of(var))
            lines.append(f"split node var {name}.{var} -> ({lvs})")

        def walk(t: Any, d: int) -> None:
            if isinstance(t, Leaf):
                m = t.member
                s = f"{m.name} ({m.rtype or 'pw'}; par={m.parallel} red={m.reduced}"
                if m.grid_reduced:
                    s += f" red@grid={m.grid_reduced}"
                if m.replicated:
                    s += f" replicated={m.replicated}"
                if t.piece is not None:
                    p = t.piece
                    s += f" piece={p.var}:{p.index}[{p.extent}]@{p.atom}"
                lines.append("  " * d + s + ")")
            else:
                kind = ""
                if real is not None and t.atom in real.indices:
                    dim = real.indices[t.atom].dim
                    inner = "loop" if dim in real.looped else "block"
                    kind = f" ({'grid' if dim.name[0] in 'xyz' else inner})"
                lines.append(
                    "  " * d + f"loop {t.atom}[{self.sizes.get(t.atom)}]{kind}:"
                )
                for ch in t.children:
                    walk(ch, d + 1)

        for t in self.root:
            walk(t, 1)
        return "\n".join(lines)


def _view_box(
    off: Any,
    size: list[Any],
    stride: list[Any],
    base: tuple[list[Any], list[Any]],
    cmp: Cmp,
) -> dict[int, tuple[sympy.Expr, sympy.Expr]] | None:
    """The index box a view occupies inside its base, per base dim with a
    size above 1: [c, c + n). Proven from the layouts alone: the base's
    strides form a mixed radix (each at least the span of the dims below:
    an address decodes to one multi-index), the view has the base's strides,
    and its offset decomposes over them, largest stride first, with every
    split's range inside the base's. None when any step is unproven."""
    bsize, bstride = base
    if len(size) != len(bsize):
        return None
    dims = [i for i in range(len(bsize)) if not cmp.eq(bsize[i], 1)]
    if any(not cmp.eq(stride[i], bstride[i]) for i in dims):
        return None
    order = cmp.order([bstride[i] for i in dims])
    if order is None:
        return None
    dims.sort(key=lambda i: order.index(bstride[i]))
    below: sympy.Expr = sympy.S.One
    for i in dims:
        if not cmp.leq(below, bstride[i]):
            return None
        below = cmp.sv.simplify(bstride[i] * bsize[i])
    rem, box = sympy.sympify(off), {}
    for i in reversed(dims):
        s = bstride[i]
        q = cmp.sv.simplify(FloorDiv(rem, s))
        r = cmp.sv.simplify(rem - s * q)
        if not (cmp.leq(0, r) and cmp.lt(r, s)):
            return None
        if not (cmp.leq(0, q) and cmp.leq(q + size[i], bsize[i])):
            return None
        box[i] = (q, cmp.sv.simplify(q + size[i]))
        rem = r
    if not cmp.eq(rem, 0):
        return None
    return box


def _disjoint_views(m: Member, a: str, o: Member, b: str, cmp: Cmp) -> int | None:
    """The base dim along which alias a of m and alias b of o occupy disjoint
    index ranges of their common base (cat's slices along the cat dim), or
    None when the layouts do not prove it. Disjoint ranges along one dim of
    an injective base layout are disjoint address sets."""
    if a not in m.alias_layout or b not in o.alias_layout:
        return None
    box_a = _view_box(*m.alias_layout[a], m.base_layout[a], cmp)
    box_b = _view_box(*o.alias_layout[b], o.base_layout[b], cmp)
    if box_a is None or box_b is None or box_a.keys() != box_b.keys():
        return None
    for i, (lo_a, hi_a) in box_a.items():
        lo_b, hi_b = box_b[i]
        if cmp.leq(hi_a, lo_b) or cmp.leq(hi_b, lo_a):
            return i
    return None


def contiguous_atom(m: Member, a: Access) -> str | None:
    """The atom of the stride-1 split of an access, if any."""
    if a.ranges is not None:
        return None
    for t in a.terms:
        if t.stride == 1 and (t.var, t.lo) in m.split_atom:
            return m.split_atom[(t.var, t.lo)]
    return None


def min_strides(members: list[Member]) -> dict[str, sympy.Expr]:
    """atom -> smallest stride at which any member's access touches it."""
    out: dict[str, sympy.Expr] = {}
    cmp = Cmp()
    for m in members:
        for a in m.accesses:
            if a.ranges is not None:
                continue
            for t in a.terms:
                hi = t.hi if t.hi is not None else m.ranges[t.var]
                for p, _ in m.var_splits.get(t.var, []):
                    if cmp.leq(t.lo, p) and cmp.leq(p, hi):
                        atom = m.split_atom[(t.var, p)]
                        s = cmp.sv.simplify(t.stride * cmp.div(p, t.lo))
                        if atom not in out or cmp.lt(s, out[atom]):
                            out[atom] = s
    return out


__all__ = [
    "WHOLE",
    "Access",
    "Cmp",
    "Kernel",
    "Leaf",
    "Loop",
    "Member",
    "Term",
    "contiguous_atom",
    "leaves",
    "min_strides",
    "terms",
    "unify",
]
