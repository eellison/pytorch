"""Inductor's tiling inputs from the tree's structure.

Inductor tiles a fused node from `extract_normalized_read_writes`: one var set
for all nodes (NodeSplitGetter) and every access rewritten over it. The
tree's atoms carry the same information: every member var is a run of atoms,
so the maximal atom runs that no member var boundary crosses are Inductor's
vars, and a member var is a linear combination of the vars it spans. From
those, `analyze_normalized` and `compute_tiling_strategy` are Inductor's own.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, TYPE_CHECKING

import sympy

from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import Identity

from ..tiling_utils import analyze_normalized, FusedNormalizedReadsWrites
from ..utils import sympy_product, sympy_subs
from ..virtualized import V


if TYPE_CHECKING:
    from .structure import Kernel, Member


def segments(kernel: Kernel, atoms: list[str]) -> list[list[str]]:
    """Maximal runs of `atoms` (outer to inner) that no member var boundary
    crosses: Inductor's normalized vars over this part of the space."""
    pos = {a: i for i, a in enumerate(atoms)}
    ends: OrderedSet[int] = OrderedSet()
    for m in kernel.members:
        for v in m.var_digits:
            run = [pos[a] for a in m.atoms_of(v) if a in pos]
            if run:
                ends.add(max(run))
    out: list[list[str]] = []
    run_: list[str] = []
    for i, a in enumerate(atoms):
        run_.append(a)
        if i in ends or i == len(atoms) - 1:
            out.append(run_)
            run_ = []
    return out


def normalized_read_writes(
    kernel: Kernel, pw_atoms: list[str], red_atoms: list[str]
) -> FusedNormalizedReadsWrites | None:
    """`extract_normalized_read_writes` of the members, from the structure;
    None when a member var is not a run of the given atoms."""
    pw_segs, red_segs = segments(kernel, pw_atoms), segments(kernel, red_atoms)
    sv = V.graph.sizevars
    ranges: dict[sympy.Symbol, int] = {}
    seg_var: dict[str, tuple[sympy.Symbol, sympy.Expr]] = {}  # atom -> (var, stride)
    pw_vars: list[sympy.Symbol] = []
    red_vars: list[sympy.Symbol] = []
    for seg in pw_segs + red_segs:
        n = sympy.Symbol(f"n{len(ranges)}", integer=True, nonnegative=True)
        ranges[n] = sv.simplify(sympy_product(kernel.sizes[a] for a in seg))
        (pw_vars if seg in pw_segs else red_vars).append(n)
        stride = sympy.S.One
        for a in reversed(seg):
            seg_var[a] = (n, stride)
            stride = stride * kernel.sizes[a]
    op_names = OrderedSet(m.name for m in kernel.members)
    outputs: OrderedSet[str] = OrderedSet()
    removed: OrderedSet[str] = OrderedSet()
    for m in kernel.members:
        for b in m.write_bufs:
            if V.graph.scheduler.can_buffer_be_removed_through_fusion(b, op_names):
                removed.add(b)
            else:
                outputs.add(b)
    reads: dict[sympy.Expr, OrderedSet[str]] = defaultdict(OrderedSet)
    writes: dict[sympy.Expr, OrderedSet[str]] = defaultdict(OrderedSet)
    for m in kernel.members:
        subs = {}
        for v in m.vars:
            if v not in m.var_digits:
                return None
            e = _var_expr(m, v, seg_var)
            if e is None:
                return None
            subs[v] = e
        for a in m.accesses:
            if a.is_write and a.buf not in outputs:
                continue
            if not a.is_write and a.buf in removed:
                continue
            index = a.index.replace(Identity, lambda x: x)
            expr = sv.simplify_with_ranges(sympy_subs(index, subs), ranges)
            (writes if a.is_write else reads)[expr].add(a.buf)
    return FusedNormalizedReadsWrites(
        OrderedSet(pw_vars), OrderedSet(red_vars), dict(reads), dict(writes), ranges
    )


def _var_expr(
    m: Member, v: sympy.Symbol, seg_var: dict[str, tuple[sympy.Symbol, sympy.Expr]]
) -> sympy.Expr | None:
    """A member var as Inductor spells it over the normalized vars: the atom
    run of `v` is a run of whole segments, so a linear combination of their
    vars; each segment's var enters with the place of its innermost atom."""
    expr = sympy.S.Zero
    for p, _ in m.var_digits[v]:  # inner to outer
        a = m.digit_atom[(v, p)]
        if a not in seg_var:
            return None
        n, stride = seg_var[a]
        if stride == 1:
            expr = expr + p * n
    return expr


def tiling_mismatch(
    kernel: Kernel,
    pw_atoms: list[str],
    red_atoms: list[str],
    node_schedule: list[Any],
    numel: sympy.Expr,
    rnumel: sympy.Expr,
    tiling: dict[str, sympy.Expr],
    scores: dict[str, sympy.Expr] | None,
) -> str | None:
    """How the tiling selected from the tree's normalized accesses differs
    from Inductor's (`tiling`, `scores`), or None when they agree."""
    from ..codegen.triton import TritonScheduling

    norm = normalized_read_writes(kernel, pw_atoms, red_atoms)
    if norm is None:
        return "member var is not a run of the kernel's atoms"
    selection = TritonScheduling.compute_tiling_strategy(
        node_schedule, numel, rnumel, analyze_normalized(norm)
    )
    sv = V.graph.sizevars
    same = dict(selection.tiling).keys() == dict(tiling).keys() and all(
        sv.statically_known_equals(selection.tiling[k], tiling[k]) for k in tiling
    )
    if not same:
        return f"tiling {dict(selection.tiling)} vs Inductor's {dict(tiling)}"
    if (selection.tiling_scores is None) != (scores is None) or (
        scores is not None and dict(selection.tiling_scores) != dict(scores)
    ):
        return f"scores {selection.tiling_scores} vs Inductor's {scores}"
    return None
