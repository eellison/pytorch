"""The peel move (PEEL_DESIGN.md): a looped row read piecewise is cut into
pieces (structure.Partition) so that its largest piece is one persistent
tile. Breakpoints come from the body's comparisons of the var against
constants (the cat / pad / slice spellings), else from the largest power of
two below the range (a realized cat or a plain 2^k + small row has the same
looped kernel and no predicate). The move only decides the cuts and which
loads each piece keeps; the lowering of pieces (the main piece's Dim, its
start in the addresses, the constant replays, the Fold combine) is the
partition primitive's. Nothing here names a cat or a column."""

from __future__ import annotations

import itertools
import math
from typing import Any, TYPE_CHECKING

import sympy

import torch
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv, ModularIndexing

from .. import config
from . import fusion
from .structure import joined_body, Partition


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


def _fits(dtype: Any, lo: int, hi: int) -> bool:
    """Whether a cast to `dtype` keeps every integer of [lo, hi]: a narrower
    dtype wraps or rounds, and the interval is not known past it."""
    if not isinstance(dtype, torch.dtype) or dtype == torch.bool:
        return False
    if dtype.is_floating_point:
        return max(abs(lo), abs(hi)) <= 1 / torch.finfo(dtype).eps
    return torch.iinfo(dtype).min <= lo and hi <= torch.iinfo(dtype).max


def _node_interval(
    node: Any, body: LoopBody, var: sympy.Symbol, piece: tuple[int, int] | None
) -> tuple[int, int] | None:
    """[lo, hi] of an integer-valued node over `piece` of `var`; None when
    the node is not an index expression or constant affine in the var alone,
    or is cast to a dtype that does not hold the interval."""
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
        if a != 0 and piece is None:
            return None
        ends = (b, b) if a == 0 else (a * piece[0] + b, a * (piece[1] - 1) + b)
        iv = min(ends), max(ends)
        return iv if _fits(node.args[2], *iv) else None
    if node.target == "to_dtype":
        iv = _node_interval(node.args[1], body, var, piece)
        return iv if iv is not None and _fits(node.args[2], *iv) else None
    return None


def _truth(
    node: Any, body: LoopBody, var: sympy.Symbol, piece: tuple[int, int]
) -> bool | None:
    """Three-valued truth of a node on `piece`. Only values that are 0 or 1
    are judged (a comparison, a 0 / 1 constant, their casts and
    combinations): on those the bitwise and_ / or_ are the logical ops and a
    cast keeps the value. Anything else is unknown."""
    if not hasattr(node, "target"):
        return bool(node) if isinstance(node, bool) else None
    t = node.target
    if t == "constant":
        v = node.args[1]
        return bool(v) if isinstance(v, (bool, int)) and v in (0, 1) else None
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


def guards(
    body: LoopBody,
) -> dict[tuple[str | None, str], dict[sympy.Symbol, tuple[int, int]]]:
    """Per load (buffer, index name) and var, the hull [lo, hi) of the var's
    pieces on which some chain of masked predicates the load sits under is
    not decided False: the load runs nowhere else. A var the masks do not
    narrow, or narrow to nothing, has no entry (unknown = the whole range)."""
    out: dict[tuple[str | None, str], dict[sympy.Symbol, tuple[int, int]]] = {}
    loads = _loads(body)
    for var, size in body.var_ranges.items():
        if not sympy.sympify(size).is_Integer:
            continue
        n = int(size)
        points = _breakpoints(body, var, n)
        if not points:
            continue
        pieces = list(itertools.pairwise([0] + sorted(points) + [n]))
        for key in OrderedSet(k for _, k, _ in loads):
            chains = [preds for _, k, preds in loads if k == key]
            live = [
                piece
                for piece in pieces
                if any(
                    all(_truth(p, body, var, piece) is not False for p in preds)
                    for preds in chains
                )
            ]
            if live and (live[0][0], live[-1][1]) != (0, n):
                out.setdefault(key, {})[var] = (live[0][0], live[-1][1])
    return out


def bounds(
    body: LoopBody,
) -> dict[tuple[str | None, str], list[tuple[sympy.Expr, sympy.Expr]]]:
    """Per load (buffer, index name), the (e, n) of the index comparisons
    `e < n` that are a masked predicate of every chain the load sits under:
    the load runs only where e < n (Inductor's split loader masks its ragged
    tail so). int64 compares only: a narrower one is not shown to hold e."""
    out: dict[tuple[str | None, str], list[tuple[sympy.Expr, sympy.Expr]]] = {}
    for _, key, preds in _loads(body):
        found = []
        for p in preds:
            sides = p.args[1:3] if getattr(p, "target", None) == "lt" else ()
            if len(sides) == 2 and all(
                getattr(a, "target", None) == "index_expr" and a.args[2] == torch.int64
                for a in sides
            ):
                e, n = (_index_of(a.args[1], body) for a in sides)
                if e is not None and n is not None:
                    found.append((e, n))
        out[key] = [b for b in out.get(key, found) if b in found]
    return {key: found for key, found in out.items() if found}


def scan(
    body: LoopBody, var: sympy.Symbol, n: int, wide: bool = False
) -> Partition | None:
    """The pieces of `var` (range `n`) in `body`, or None when there is
    nothing to peel (no breakpoint) or the pieces are not the asked shape:
    every piece but the largest of extent 1, or (`wide`) a side piece of
    larger extent, cut at the body's own comparisons, every side piece
    without a load (a constant fill)."""
    points = _breakpoints(body, var, n)
    if not points and not wide:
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
    sides = [i for i in range(len(pieces)) if i != main]
    if any(pieces[i][1] - pieces[i][0] != 1 for i in sides) != wide:
        return None
    loads = _loads(body)
    live: list[OrderedSet[tuple[str | None, str]]] = []
    for piece in pieces:
        keep: OrderedSet[tuple[str | None, str]] = OrderedSet()
        for _, key, preds in loads:
            if all(_truth(p, body, var, piece) is not False for p in preds):
                keep.add(key)
        live.append(keep)
    if wide and any(live[i] for i in sides):
        return None
    return Partition([sympy.Integer(c) for c in cuts], main, live)


def _pays(main: int, n: int) -> bool:
    """A cut at a data boundary never adds work: it removes the padding lanes
    and the per-element selects and masks, and the side pieces are small. So
    every static breakpoint is taken; the realizer configures the main piece
    as it does any reduction (block, persistent or looped, from the per-nest
    budget). A measured loss is a realizer or config gap to fix (the 4097
    row at a fixed 1024 block was one), not a limit to reinstate here."""
    return 0 < main < n


def candidates(snodes: list[Any]) -> dict[str, dict[sympy.Symbol, Partition]]:
    """The peel of each member var the hook takes: a reduce var with a
    static breakpoint (_pays), and every other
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
        body = joined_body(body)  # the body the Member is built from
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
    out: dict[str, dict[sympy.Symbol, Partition]] = {}
    for name, d in specs.items() if flips else ():
        kept = {v: sp for v, sp in d.items() if int(sp.cuts[-1]) in flips}
        if kept:
            out[name] = kept
    wide = _wide_sides(snodes)
    if wide and not config.triton.schedule_tree_wide_side_pieces:
        why = f"wide side pieces {wide}: schedule_tree_wide_side_pieces is off"
        fusion.record_disposition("skipped", "+".join(wide), why)
        wide = {}
    for name, d in wide.items():
        out.setdefault(name, d)
    return out


def _wide_sides(snodes: list[Any]) -> dict[str, dict[sympy.Symbol, Partition]]:
    """The cut of a pointwise member's var whose side pieces are constant
    fills of any extent (a pad over a row), when a load of its main piece
    reads a buffer another node of the candidate also reads: the main piece
    can then ride that node's loop over the buffer and the two share the
    load. Whether the placed accesses do align is the kernel's to prove."""
    out: dict[str, dict[sympy.Symbol, Partition]] = {}
    for s in snodes:
        body = getattr(s, "_body", None)
        if body is None or s.is_reduction():
            continue
        body = joined_body(body)
        renames = s.mutation_renames
        others = OrderedSet(
            d.name for o in snodes if o is not s for d in o.read_writes.reads
        )
        for v in body.iter_vars:
            rng = body.var_ranges[v]
            if not isinstance(rng, (int, sympy.Integer)) or int(rng) < 2:
                continue
            spec = scan(body, v, int(rng), wide=True)
            if spec is None or spec.live is None:
                continue
            bufs = [renames.get(b, b) for b, _ in spec.live[spec.main] if b]
            if any(b in others for b in bufs):
                out.setdefault(s.get_name(), {})[v] = spec
    return out


# the move registers itself as the post-pass's partition proposal
fusion.PARTITION_PROPOSER = candidates

__all__ = ["candidates", "scan"]
