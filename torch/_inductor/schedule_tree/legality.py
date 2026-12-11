"""Exact legality of one in-kernel producer -> consumer edge, on the real indices.

The consumer may read the producer's buffer inside the same program only if
every element it reads was written by the same program in the same iteration
of every loop the two share. Proven arithmetically on the affine-after-split
form (no solver; unproven = reject):

  1. the producer's write index, in its split symbols, is an injective strided
     map from its write splits to storage: every parallel split (a size-1
     split may be absent), plus any reduced split the index addresses (a scan
     or sort writes one element per lane; a reduction's write addresses none
     and its value is the loop's result). Strides ascend and each is at least
     the previous slot's stride times its size; a padded layout leaves gaps
     between slots, a dense one has none;
  2. every consumer read index, in the consumer's split symbols, decomposes
     term by term into those slots (coefficient = k * slot stride, 0 <= k)
     with a static offset that the strides absorb exactly, and no slot
     overflows its size given the split ranges (interval bound per slot => the
     whole read stays inside the written elements and decodes without
     carries); a term may span consecutive slots only across dense boundaries;
  3. a slot on a shared loop var is pinned to the consumer's own split on that
     var (one term, k = 1, offset 0); a slot on a reduced loop var the consumer
     does not share is readable only after the producer's loop closes, which
     the lowering's sibling-region reload (barrier) provides and verify()
     checks.

Symbolic strides and sizes go through sizevars facts (structure.Cmp).
"""

from __future__ import annotations

import sympy

from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv, ModularIndexing

from .structure import _size_expr, Cmp, Member, normalize_index


def _split_sym(tag: str, v: sympy.Symbol, p: sympy.Expr) -> sympy.Symbol:
    return sympy.Symbol(
        f"{tag}_{v}_{p}".replace(" ", ""), integer=True, nonnegative=True
    )


def in_splits(index: sympy.Expr, m: Member, tag: str, cmp: Cmp) -> sympy.Expr | None:
    """Exact rewrite of index into m's split symbols; None if a FloorDiv or
    ModularIndexing is not aligned with the var's split places."""
    var_expr: dict[sympy.Symbol, sympy.Expr] = {}
    for v, ds in m.var_splits.items():
        var_expr[v] = sum((_split_sym(tag, v, p) * p for p, _ in ds), sympy.S.Zero)

    def span(
        v: sympy.Symbol, lo: sympy.Expr, hi: sympy.Expr | None
    ) -> sympy.Expr | None:
        ds = m.var_splits.get(v)
        if ds is None:
            return None
        places = [p for p, _ in ds] + [ds[-1][1]]
        if not any(cmp.eq(lo, p) for p in places):
            return None
        if hi is not None and not any(cmp.eq(hi, p) for p in places):
            return None
        out = sympy.S.Zero
        for p, q in ds:
            if cmp.leq(lo, p) and (hi is None or cmp.leq(q, hi)):
                out += _split_sym(tag, v, p) * cmp.div(p, lo)
        return out

    vars_ = OrderedSet(m.vars)
    index = normalize_index(index, m.ranges, vars_, cmp)
    rep = {}
    for f in index.atoms(sympy.Function):
        if not f.free_symbols & vars_:
            continue  # a size expression such as FloorDiv(s + 255, 256): a coefficient
        if not isinstance(f, (FloorDiv, ModularIndexing)):
            return None
        if f.args[0] not in vars_ or not all(_size_expr(a, vars_) for a in f.args[1:]):
            return None
        v, div = f.args[0], f.args[1]
        hi = div * f.args[2] if isinstance(f, ModularIndexing) else None
        e = span(v, div, hi)
        if e is None:
            return None
        rep[f] = e
    if any(s not in var_expr for s in index.free_symbols if s in m.vars):
        return None
    return sympy.expand(index.xreplace(rep).xreplace(var_expr))


def _linear(
    expr: sympy.Expr, syms: list[sympy.Symbol]
) -> tuple[sympy.Expr, dict[sympy.Symbol, sympy.Expr]] | None:
    coefs = {}
    for s in syms:
        c = expr.diff(s)
        if c.free_symbols & OrderedSet(syms):
            return None
        if c != 0:
            coefs[s] = c
    return expr.xreplace(dict.fromkeys(syms, 0)), coefs


def strided_write(p: Member, windex: sympy.Expr, cmp: Cmp):
    """(w0, [(stride, size, atom)] ascending, [boundary i -> i+1 is dense])
    if the write is an injective strided map of p's write splits (rule 1:
    its parallel splits, plus the reduced splits the index addresses; a scan
    or sort writes along its reduced atom, a reduction's write never does),
    else an error string. A reduced slot is pinned by rule 3 where the reader
    shares the atom; where it does not, the read happens after the producer's
    loop closed (a seq atom: the lowering's reload behind a barrier) or at the
    identity index (a tile atom: the lowering's store-cache shortcut; any
    other read of a scan recomputes a reduction, which it declines)."""
    syms = {
        _split_sym("p", v, pl): (v, pl)
        for v, ds in p.var_splits.items()
        for pl, _ in ds
    }
    w = in_splits(windex, p, "p", cmp)
    if w is None:
        return "write index is not affine in the splits"
    lin = _linear(w, list(syms))
    if lin is None:
        return "nonlinear write index"
    w0, coefs = lin
    slots = []
    for s, (v, pl) in syms.items():
        atom = p.split_atom[(v, pl)]
        size = cmp.div(dict(p.var_splits[v])[pl], pl)
        if s not in coefs:
            if atom in p.parallel and not cmp.eq(size, 1):
                return f"write does not depend on parallel atom {atom}"
            continue
        if atom not in p.parallel and atom not in p.reduced:
            return f"write depends on non-parallel atom {atom}"
        if not cmp.leq(1, coefs[s]):
            return f"non-positive write stride on {atom}"
        if cmp.eq(size, 1):
            # a size-1 split is identically 0: it addresses nothing and takes
            # no part in keeping the strides disjoint (dynamic shapes spell such
            # a digit at a place like (s//128)/Max(1, s//128))
            continue
        slots.append((coefs[s], size, atom))
    strides = cmp.order([s for s, _, _ in slots])
    if strides is None:
        return "incomparable write strides"
    slots.sort(key=lambda t: strides.index(t[0]))
    below = sympy.S.One  # one past the span of the lower slots
    dense = []
    for s, size, atom in slots:
        if not cmp.leq(below, s):
            return f"write strides not provably disjoint at loop var {atom} (stride {s} below {below})"
        dense.append(cmp.eq(below, s))
        below = cmp.sv.simplify(s * size)
    return w0, slots, dense[1:]


# read map: producer atom -> (offset, [(consumer atom, k)], div, mod); the
# atom's value at the consumer's coordinates is ((offset + sum(k * atom)) // div) % mod; mod is
# None for a slot that was proven to hold the whole read on its own
ReadMap = dict[
    str, tuple[sympy.Expr, list[tuple[str, sympy.Expr]], sympy.Expr, sympy.Expr | None]
]


def identity_map(read_map: ReadMap) -> bool:
    """The read lands on the producer's own coordinates on every write atom: a
    consumer that reads it needs no recompute."""
    return all(
        mod is None and off == 0 and parts == [(atom, 1)]
        for atom, (off, parts, div, mod) in read_map.items()
    )


def check_edge(
    c: Member,
    p: Member,
    buf: str,
    shared: OrderedSet[str],
    cmp: Cmp,
    read_buf: str | None = None,
) -> tuple[str | None, dict[sympy.Expr, ReadMap]]:
    """(None, read maps) if every read of buf by c is proven same-program on
    the shared atoms given p's write, else (reason, {}). The read map of each
    read index (producer atom -> offset and consumer splits) lets the lowering
    recompute a pointwise producer at the consumer's coordinates."""
    err, maps = _check_edge(c, p, buf, shared, cmp, read_buf or buf)
    return (err, {}) if err else (None, maps)


def _check_edge(c, p, buf, shared, cmp, read_buf):
    # read_buf differs from buf for a mutation: the reader sees the storage's
    # old value under its real name, the writer writes the new one under buf
    maps: dict[sympy.Expr, ReadMap] = {}
    wdeps = [a for a in p.accesses if a.is_write and a.buf == buf]
    rdeps = [a for a in c.accesses if not a.is_write and a.buf == read_buf]
    if len(wdeps) > 1 and all(a.piece is not None for a in wdeps):
        # a partitioned var's piece writes are disjoint along it; a read is
        # proven against the main piece's (a side piece is one constant)
        mains = OrderedSet(sp.main for sp in p.partition.values())
        wdeps = [a for a in wdeps if a.piece in mains]
    if len(wdeps) != 1:
        return f"{p.name} writes {buf} {len(wdeps)} times", maps
    if wdeps[0].indirect:
        return f"{c.name} reads {buf}, a scatter of {p.name}", maps
    if wdeps[0].opaque:
        # no splits: a non-injective write (overlapping windows)
        return f"{c.name} reads {buf}, an opaque write of {p.name}", maps
    if not rdeps:
        return f"{c.name} has no indexed read of {buf}", maps
    if any(rd.indirect for rd in rdeps):
        # whole-buffer dependence: no same-program proof without a barrier
        return f"{c.name} reads {buf} through a gathered index", maps
    if any(rd.opaque for rd in rdeps):
        return f"{c.name} reads {buf} through an opaque index", maps
    strided = strided_write(p, wdeps[0].index, cmp)
    if isinstance(strided, str):
        return f"{p.name}->{c.name} via {buf}: {strided}", maps
    w0, slots, dense = strided
    slot_atoms = OrderedSet(atom for _, _, atom in slots)
    for a in shared:
        if a not in slot_atoms:
            size1 = any(
                cmp.eq(dict(p.var_splits[v])[pl], pl)
                for (v, pl), b in p.split_atom.items()
                if b == a
            )
            if not size1:
                return (
                    f"{p.name}->{c.name} via {buf}: shared atom {a} is not a write dim of {p.name}",
                    maps,
                )
    csyms = {
        _split_sym("c", v, pl): (v, pl)
        for v, ds in c.var_splits.items()
        for pl, _ in ds
    }
    for rd in rdeps:
        r = in_splits(c.under_mask(rd.buf, rd.index), c, "c", cmp)
        if r is None:
            return (
                f"{c.name} reads {buf} with a non-split-aligned index {rd.index}",
                maps,
            )
        lin = _linear(r, list(csyms))
        if lin is None:
            return f"{c.name} reads {buf} nonlinearly", maps
        r0, coefs = lin
        # a size-1 consumer split is identically 0: its term addresses nothing
        # (the producer's rule in strided_write, mirrored)
        coefs = {
            sym: coef
            for sym, coef in coefs.items()
            if not cmp.eq(
                cmp.div(
                    dict(c.var_splits[csyms[sym][0]])[csyms[sym][1]], csyms[sym][1]
                ),
                1,
            )
        }
        off = cmp.sv.simplify(r0 - w0)
        if off.free_symbols & OrderedSet(csyms):
            return f"{c.name} reads {buf} at a non-static offset {off}", maps
        # a read the body's masks keep to an interval of a var is proven on
        # the interval: the split symbol is its low end plus a symbol over
        # the interval's extent, and the decode below runs on that symbol.
        # Not on a shared atom (the program's own coordinate is pinned on the
        # true offset), and for a positive coefficient only (the low end is
        # then the address minimum). box: split symbol -> (low end, extent)
        box: dict[sympy.Symbol, tuple[int, int]] = {}
        guard = c.read_guards.get((rd.buf, rd.index), {})
        for sym, coef in coefs.items():
            v, pl = csyms[sym]
            if v not in guard or c.split_atom[(v, pl)] in shared:
                continue
            q = sympy.sympify(dict(c.var_splits[v])[pl])
            pl = sympy.sympify(pl)
            if not (pl.is_Integer and q.is_Integer and cmp.leq(1, coef)):
                continue
            # the split's digit over the interval: an interval only when the
            # digits above it do not change
            digits = int(q) // int(pl)
            first, last = guard[v][0] // int(pl), (guard[v][1] - 1) // int(pl)
            if first // digits != last // digits or last - first + 1 == digits:
                continue
            box[sym] = (first % digits, last - first + 1)
            off = cmp.sv.simplify(off + coef * box[sym][0])
        if not cmp.leq(0, off):
            return f"{c.name} reads {buf} at a negative offset {off}", maps
        # per-slot offset and extent: the offset decomposed over the write
        # strides, innermost first; a symbolic quotient is taken only when the
        # remainder provably stays inside the slot (no guard)
        slot_off: dict[str, sympy.Expr] = {}
        slot_terms: dict[str, list[tuple[sympy.Symbol, sympy.Expr]]] = {
            atom: [] for _, _, atom in slots
        }
        rem = off
        for s, size, atom in reversed(slots):
            if rem.is_Integer and s.is_Integer:
                slot_off[atom] = sympy.Integer(int(rem) // int(s))
                rem = sympy.Integer(int(rem) % int(s))
                continue
            q = cmp.sv.simplify(FloorDiv(rem, s))
            r_ = cmp.sv.simplify(rem - s * q)
            if cmp.leq(0, r_) and cmp.lt(r_, s):
                slot_off[atom], rem = q, r_
            else:
                return (
                    f"{c.name} reads {buf}: offset {off} not decomposable over symbolic stride {s}",
                    maps,
                )
        if not cmp.eq(rem, 0):
            return (
                f"{c.name} reads {buf} between the write's strides (offset {off})",
                maps,
            )
        for sym, coef in coefs.items():
            # home slot: the largest write stride dividing the coefficient; the
            # per-slot bound below rejects overflow into the next slot
            home = None
            for s, size, atom in reversed(slots):
                if cmp.leq(s, coef) and cmp.divides(s, coef):
                    home = (atom, cmp.div(coef, s))
                    break
            if home is None:
                return (
                    f"{c.name} reads {buf}: term {coef}*{sym} fits no write slot",
                    maps,
                )
            slot_terms[home[0]].append((sym, home[1]))

        # a consumer term whose extent spans several producer splits is checked
        # against the merged (flattened) size of consecutive slots; a shared slot
        # never merges (it must carry the program's own coordinate exactly), nor
        # does a slot across a padded boundary (the gap is never written)
        def term_hi(atom: str) -> sympy.Expr:
            hi = slot_off[atom]
            for sym, k in slot_terms[atom]:
                v, pl = csyms[sym]
                if sym in box:
                    hi = hi + k * (box[sym][1] - 1)
                    continue
                hi = hi + k * (cmp.div(dict(c.var_splits[v])[pl], pl) - 1)
            return hi

        groups: list[list[int]] = []
        i = 0
        while i < len(slots):
            j = i
            while True:
                hi, rel = sympy.S.Zero, sympy.S.One
                for s_, n_, a_ in slots[i : j + 1]:
                    hi = hi + term_hi(a_) * rel
                    rel = cmp.sv.simplify(rel * n_)
                if cmp.lt(hi, rel):
                    break
                if (
                    j + 1 >= len(slots)
                    or slots[j][2] in shared
                    or slots[j + 1][2] in shared
                    or not dense[j]
                ):
                    return (
                        f"{c.name} reads {buf} past atom {slots[j][2]} of {p.name} (max {hi} >= {rel})",
                        maps,
                    )
                j += 1
            groups.append(list(range(i, j + 1)))
            i = j + 1
        for s, size, atom in slots:
            # a shared slot, or a reduced slot the consumer does not share, is
            # read at the consumer's own lane only: the identity term through
            # the same split (a sibling loop over the same atom reads it so;
            # any other lane would be a recompute of a scan, which the
            # lowering declines, so legality says so itself)
            if atom not in shared and atom not in p.reduced:
                continue
            ts = slot_terms[atom]
            # the consumer's own lane on an interval is its low end plus the
            # interval's symbol
            low = box[ts[0][0]][0] if len(ts) == 1 and ts[0][0] in box else 0
            pinned = (
                cmp.eq(slot_off[atom], low) and len(ts) == 1 and cmp.eq(ts[0][1], 1)
            )
            same_split = pinned and c.split_atom[csyms[ts[0][0]]] == atom
            if atom in shared:
                if not pinned:
                    return (
                        f"{c.name} reads {buf} at another program's coordinate on shared atom {atom}",
                        maps,
                    )
                if not same_split:
                    return (
                        f"{c.name} reads {buf} on shared atom {atom} through a different split",
                        maps,
                    )
            elif not same_split:
                return (
                    f"{c.name} reads {buf} along {p.name}'s scanned atom {atom} at another lane",
                    maps,
                )
        read_map: ReadMap = {}
        for group in groups:
            off_flat, parts_flat, rel = sympy.S.Zero, [], sympy.S.One
            rels = []
            for l in group:
                _, n_, a_ = slots[l]
                rels.append(rel)
                off_flat = off_flat + slot_off[a_] * rel
                parts_flat += [
                    (c.split_atom[csyms[sym]], k * rel) for sym, k in slot_terms[a_]
                ]
                # back from the interval's symbol to the split symbol, in
                # this slot's units
                for sym, k in slot_terms[a_]:
                    if sym in box:
                        off_flat = off_flat - k * rel * box[sym][0]
                rel = cmp.sv.simplify(rel * n_)
            for l, div in zip(group, rels):
                _, n_, a_ = slots[l]
                mod = n_ if len(group) > 1 else None
                read_map[a_] = (off_flat, parts_flat, div, mod)
        maps[rd.index] = read_map
    return None, maps


__all__ = ["check_edge", "in_splits", "strided_write"]
