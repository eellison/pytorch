"""The peel move (PEEL_DESIGN.md): a looped row read piecewise is cut into
pieces (structure.Partition) so that its largest piece is one persistent
tile. Breakpoints come from the body's comparisons of the var against
constants (the cat / pad / slice spellings), else from the largest power of
two below the range (a realized cat or a plain 2^k + small row has the same
looped kernel and no predicate). The move only decides the cuts and which
loads each piece keeps; the lowering of pieces (the main piece's Dim with
its Index.offset, the constant replays, the Fold combine) is the
partition primitive's. Nothing here names a cat or a column."""

from __future__ import annotations

import itertools
import math
from typing import Any, TYPE_CHECKING

import sympy

from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv, ModularIndexing

from ..runtime.runtime_utils import next_power_of_2
from . import fusion
from .structure import Partition


if TYPE_CHECKING:
    from ..loop_body import LoopBody


CMP = OrderedSet(["lt", "le", "gt", "ge", "eq", "ne"])
LOGIC = OrderedSet(["and_", "or_", "logical_and", "logical_or", "logical_not", "not_"])


def _affine(expr: sympy.Expr, var: sympy.Symbol) -> tuple[int, int] | None:
    """(a, b) of expr == a * var + b with integer a, b; None otherwise (a
    strided or wrapped index, ModularIndexing / FloorDiv of the var, is not
    affine in it)."""
    expr = sympy.sympify(expr)
    if expr.free_symbols - OrderedSet([var]) or expr.has(ModularIndexing, FloorDiv):
        return None
    if not expr.has(var):
        return (0, int(expr)) if expr.is_Integer else None
    try:
        poly = sympy.Poly(sympy.expand(expr), var)
    except sympy.PolynomialError:
        return None
    if poly.degree() != 1:
        return None
    a, b = poly.all_coeffs()
    if not (a.is_Integer and b.is_Integer):
        return None
    return int(a), int(b)


def _index_of(arg: Any, body: LoopBody) -> sympy.Expr | None:
    """The sympy index an index_expr / load argument names: a get_index
    module call (LoopBodyBlock traces `self.get_index(name)`), or the name."""
    if hasattr(arg, "target") and arg.target == "get_index":
        arg = arg.args[0]
    if isinstance(arg, str):
        return body.indexing_exprs.get(arg)
    return arg if isinstance(arg, sympy.Expr) else None


def _node_interval(
    node: Any, body: LoopBody, var: sympy.Symbol, piece: tuple[int, int] | None
) -> tuple[int, int] | None:
    """[lo, hi] of an integer-valued node over `piece` of `var`; None when
    the node is not an index expression or constant affine in the var alone."""
    if not hasattr(node, "target"):
        if isinstance(node, (int, bool)):
            return int(node), int(node)
        return None
    if node.target == "constant":
        v = node.args[1]
        if isinstance(v, bool) or isinstance(v, (int, float)) and float(v).is_integer():
            return int(v), int(v)
        return None
    if node.target in ("index_expr", "value_expr"):
        expr = _index_of(node.args[1], body)
        if expr is None:
            return None
        ab = _affine(expr, var)
        if ab is None:
            return None
        a, b = ab
        if a == 0:
            return b, b
        if piece is None:
            return None
        lo, hi = piece
        vals = (a * lo + b, a * (hi - 1) + b)
        return min(vals), max(vals)
    if node.target == "to_dtype":
        return _node_interval(node.args[1], body, var, piece)
    return None


def _truth(
    node: Any, body: LoopBody, var: sympy.Symbol, piece: tuple[int, int]
) -> bool | None:
    """Three-valued truth of a boolean node on `piece`."""
    if not hasattr(node, "target"):
        return bool(node) if isinstance(node, bool) else None
    t = node.target
    if t == "constant":
        return bool(node.args[1]) if isinstance(node.args[1], (bool, int)) else None
    if t == "to_dtype":
        return _truth(node.args[1], body, var, piece)
    if t in CMP:
        x, y = (_node_interval(a, body, var, piece) for a in node.args[1:3])
        if x is None or y is None:
            return None
        (xl, xh), (yl, yh) = x, y
        if t == "lt":
            return True if xh < yl else (False if xl >= yh else None)
        if t == "le":
            return True if xh <= yl else (False if xl > yh else None)
        if t == "gt":
            return True if xl > yh else (False if xh <= yl else None)
        if t == "ge":
            return True if xl >= yh else (False if xh < yl else None)
        if t == "eq":
            if xl == xh == yl == yh:
                return True
            return False if xh < yl or xl > yh else None
        if xl == xh == yl == yh:  # ne
            return False
        return True if xh < yl or xl > yh else None
    if t in ("and_", "logical_and"):
        vals = [_truth(a, body, var, piece) for a in node.args[1:3]]
        if any(v is False for v in vals):
            return False
        return True if all(v is True for v in vals) else None
    if t in ("or_", "logical_or"):
        vals = [_truth(a, body, var, piece) for a in node.args[1:3]]
        if any(v is True for v in vals):
            return True
        return False if all(v is False for v in vals) else None
    if t in ("logical_not", "not_"):
        v = _truth(node.args[1], body, var, piece)
        return None if v is None else not v
    return None


def _breakpoints(body: LoopBody, var: sympy.Symbol, n: int) -> OrderedSet[int]:
    """Where the body's comparisons of `var` against constants change truth,
    inside (0, n)."""
    out: OrderedSet[int] = OrderedSet()
    graphs = [body.root_block.graph] + [b.graph for b in body.subblocks.values()]
    for g in graphs:
        for node in g.nodes:
            if node.op != "call_method" or node.target not in CMP:
                continue
            sides: list[tuple[int, int]] = []
            for a in node.args[1:3]:
                iv = None
                if hasattr(a, "target") and a.target in ("index_expr", "value_expr"):
                    expr = _index_of(a.args[1], body)
                    iv = _affine(expr, var) if expr is not None else None
                elif hasattr(a, "target") and a.target == "constant":
                    v = a.args[1]
                    iv = (0, int(v)) if isinstance(v, (int, bool)) else None
                elif isinstance(a, (int, bool)):
                    iv = (0, int(a))
                if iv is not None:
                    sides.append(iv)
            if len(sides) != 2:
                continue
            (a1, b1), (a2, b2) = sides
            a, b = a1 - a2, b1 - b2  # e = a * var + b, compared with 0
            if a == 0:
                continue
            # the sign of e changes once, between var = c - 1 and var = c
            # (c the first var with e >= 0); eq / ne change back after it
            c = math.ceil(-b / a) if a > 0 else math.floor(-b / a) + 1
            for p in (c, c + 1) if node.target in ("eq", "ne") else (c,):
                if 0 < p < n:
                    out.add(int(p))
    return out


def _loads(body: LoopBody) -> list[tuple[Any, tuple[str | None, str], list[Any]]]:
    """Every load node with its (buffer, index name) and the chain of masked
    predicates it sits under (outermost first)."""
    out: list[tuple[Any, tuple[str | None, str], list[Any]]] = []

    def walk(graph: Any, preds: list[Any]) -> None:
        for node in graph.nodes:
            if node.op == "call_method" and node.target == "load":
                idx = node.args[2]
                if hasattr(idx, "target") and idx.target == "get_index":
                    idx = idx.args[0]
                out.append((node, (node.args[1], idx), preds))
            elif node.op == "call_module" and node.target in body.subblocks:
                walk(body.subblocks[node.target].graph, preds + [node.args[0]])

    walk(body.root_block.graph, [])
    return out


def scan(body: LoopBody, var: sympy.Symbol, n: int) -> Partition | None:
    """The pieces of `var` (range `n`) in `body`, or None when there is
    nothing to peel (no breakpoint) or the pieces are not v1's shape (every
    piece but the largest of extent 1)."""
    points = _breakpoints(body, var, n)
    if not points:
        # no piecewise read (a realized cat, a plain 2^k + small row): the
        # largest power of two below the range is the piece boundary
        pow2 = 1 << (n.bit_length() - 1)
        if 1 < pow2 < n:
            points.add(pow2)
    if not points:
        return None
    cuts = [0] + sorted(points) + [n]
    pieces = list(itertools.pairwise(cuts))
    main = max(range(len(pieces)), key=lambda i: pieces[i][1] - pieces[i][0])
    if any(hi - lo != 1 for i, (lo, hi) in enumerate(pieces) if i != main):
        return None
    loads = _loads(body)
    live: list[OrderedSet[tuple[str | None, str]]] = []
    for piece in pieces:
        keep: OrderedSet[tuple[str | None, str]] = OrderedSet()
        for _, key, preds in loads:
            if all(_truth(p, body, var, piece) is not False for p in preds):
                keep.add(key)
        live.append(keep)
    return Partition([sympy.Integer(c) for c in cuts], main, live)


# Inductor's persistent limit for a row (ReductionHint.INNER): above it the
# node's own kernel is looped and re-streams the row per pass
INDUCTOR_PERSISTENT = 1024
# the largest main piece the cut is known to pay for: at 2048 the looped
# piece runs two steps of 1024 against Inductor's two steps of 2048 over
# 2049 (3.3x on an H100); at 4096 the generator's 1024 block makes four
# steps against Inductor's three of 2048 and loses 29%, so the cut waits
# for the block (a config question, not the move's)
MAX_MAIN = 2048


def _pays(main: int, n: int) -> bool:
    """The cut pays when Inductor's kernel over the whole row is looped and
    the main piece needs fewer lanes (a persistent tile, or one step fewer
    at the generator's block); measured on the H100 (PEEL_DESIGN.md)."""
    return (
        n > INDUCTOR_PERSISTENT
        and main <= MAX_MAIN
        and next_power_of_2(main) < next_power_of_2(n)
    )


def candidates(snodes: list[Any]) -> dict[str, dict[sympy.Symbol, Partition]]:
    """The peel of each member var the hook takes: a reduce var whose cut
    pays (_pays), and every other
    member's var of the same range with the same pieces (a pointwise epilogue
    over the row). Empty when no reduce var qualifies, or when two members
    disagree on the pieces of one range."""
    specs: dict[str, dict[sympy.Symbol, Partition]] = {}
    flips: OrderedSet[int] = OrderedSet()
    by_range: dict[int, list[sympy.Expr]] = {}
    for s in snodes:
        body = getattr(s, "_body", None)
        if body is None:
            continue
        n_iter = len(body.iter_vars)
        for i, (v, rng) in enumerate(body.var_ranges.items()):
            if not isinstance(rng, (int, sympy.Integer)) or int(rng) < 2:
                continue
            n = int(rng)
            spec = scan(body, v, n)
            if spec is None:
                continue
            if by_range.setdefault(n, spec.cuts) != spec.cuts:
                return {}
            specs.setdefault(s.get_name(), {})[v] = spec
            if i >= n_iter and _pays(int(spec.extent), n):
                flips.add(n)
    if not flips:
        return {}
    out: dict[str, dict[sympy.Symbol, Partition]] = {}
    for name, d in specs.items():
        kept = {v: sp for v, sp in d.items() if int(sp.cuts[-1]) in flips}
        if kept:
            out[name] = kept
    return out


# the move registers itself as the post-pass's partition proposal
fusion.PARTITION_PROPOSER = candidates

__all__ = ["candidates", "scan"]
