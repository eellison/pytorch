"""Inductor's tiling inputs from the tree's structure.

Inductor tiles a fused node from `extract_normalized_read_writes`: one var set
for all nodes (NodeSplitGetter's search over the nodes' size tuples, which
can stop short of the finest common split) and every node's accesses
rewritten over it (`_split_iteration_ranges` + `apply_var_mapping`: a node
var becomes a linear combination of the group vars it has pieces in, each
piece weighted by the sizes after it in its group and in the var). The
tree's atoms express that rewrite directly: a group is a run of atoms, a
member var is a run of atoms, and a piece is their overlap. From the
normalized accesses, `analyze_normalized` and `compute_tiling_strategy` are
Inductor's own.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, TYPE_CHECKING

import sympy

from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import Identity

from ..dependencies import ReadWrites
from ..tiling_utils import (
    _FusedNodeView,
    analyze_normalized,
    FusedNormalizedReadsWrites,
    NodeSplitGetter,
)
from ..utils import sympy_product, sympy_subs
from ..virtualized import V


if TYPE_CHECKING:
    from .structure import Kernel, Member


def _fused_view(kernel: Kernel) -> Any:
    """The members as Inductor's analysis sees them: the scheduler's fused
    node when the members are exactly its nodes (its deps are a fusion-time
    snapshot), else a view over the members' nodes."""
    snodes = [m.snode for m in kernel.members]
    if len(snodes) == 1:
        return snodes[0]
    fused = V.graph.scheduler.name_to_fused_node.get(snodes[0].get_first_name())
    if fused is not None and list(fused.get_nodes()) == snodes:
        return fused
    return _FusedNodeView(
        nodes=snodes,
        read_writes=ReadWrites.merge_list([n.read_writes for n in snodes]),
        group=max(snodes, key=lambda n: int(n.is_reduction())).group,
    )


Groups = list[list[str]]


def _groups(atoms: list[str], sizes: dict[str, Any], split: tuple) -> Groups | None:
    """`atoms` (outer to inner) cut into runs of the sizes in `split`; None
    when a cut falls inside an atom."""
    sv = V.graph.sizevars
    out: Groups = []
    i = 0
    for size in split:
        run: list[str] = []
        prod = sympy.S.One
        while not sv.statically_known_equals(prod, size):
            if i >= len(atoms) or sv.statically_known_gt(prod, size):
                return None
            run.append(atoms[i])
            prod = prod * sizes[atoms[i]]
            i += 1
        out.append(run)
    return out if i == len(atoms) else None


def normalized_read_writes(
    kernel: Kernel, pw_atoms: list[str], red_atoms: list[str]
) -> FusedNormalizedReadsWrites | None:
    """`extract_normalized_read_writes` of the members, with the accesses
    rewritten from the structure; None when Inductor's split does not cut
    at the atoms."""
    view = _fused_view(kernel)
    pw_split, red_split = NodeSplitGetter(view).get_node_splits()
    pw_groups = _groups(pw_atoms, kernel.sizes, pw_split)
    red_groups = _groups(red_atoms, kernel.sizes, red_split)
    if pw_groups is None or red_groups is None:
        return None
    sv = V.graph.sizevars
    ranges: dict[sympy.Symbol, int] = {}
    # atom -> (its group's var, product of the sizes after it in the group)
    group_var: dict[str, tuple[sympy.Symbol, sympy.Expr]] = {}
    pw_vars: list[sympy.Symbol] = []
    red_vars: list[sympy.Symbol] = []
    for g, group in enumerate(pw_groups + red_groups):
        n = sympy.Symbol(f"n{len(ranges)}", integer=True, nonnegative=True)
        ranges[n] = sv.simplify(sympy_product(kernel.sizes[a] for a in group))
        (pw_vars if g < len(pw_groups) else red_vars).append(n)
        after = sympy.S.One
        for a in reversed(group):
            group_var[a] = (n, after)
            after = after * kernel.sizes[a]
    op_names = OrderedSet(m.name for m in kernel.members)
    outputs: OrderedSet[str] = OrderedSet()
    removed: OrderedSet[str] = OrderedSet()
    for m in kernel.members:
        for b in m.write_bufs:
            if V.graph.scheduler.can_buffer_be_removed_through_fusion(b, op_names):
                removed.add(b)
            else:
                outputs.add(b)
    inputs = OrderedSet(dep.name for dep in view.read_writes.reads) - removed
    reads: dict[sympy.Expr, OrderedSet[str]] = defaultdict(OrderedSet)
    writes: dict[sympy.Expr, OrderedSet[str]] = defaultdict(OrderedSet)
    for m in kernel.members:
        subs = {}
        for v in m.vars:
            if v not in m.var_digits:
                return None
            e = _var_expr(m, v, group_var)
            if e is None:
                return None
            subs[v] = e
        for a in m.accesses:
            if a.buf not in (outputs if a.is_write else inputs):
                continue
            index = a.index.replace(Identity, lambda x: x)
            expr = sv.simplify_with_ranges(sympy_subs(index, subs), ranges)
            (writes if a.is_write else reads)[expr].add(a.buf)
    return FusedNormalizedReadsWrites(
        OrderedSet(pw_vars), OrderedSet(red_vars), dict(reads), dict(writes), ranges
    )


def _var_expr(
    m: Member, v: sympy.Symbol, group_var: dict[str, tuple[sympy.Symbol, sympy.Expr]]
) -> sympy.Expr | None:
    """A member var as apply_var_mapping spells it: per piece (its atoms in
    one group), the group var times the sizes after the piece in the group
    and in the var, i.e. the place of the piece's last atom in both."""
    expr = sympy.S.Zero
    prev: sympy.Symbol | None = None
    for p, _ in m.var_digits[v]:  # inner to outer
        a = m.digit_atom[(v, p)]
        if a not in group_var:
            return None
        n, after = group_var[a]
        if n is not prev:  # the innermost atom of a new piece
            expr = expr + p * after * n
        prev = n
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
    inductor_norm: FusedNormalizedReadsWrites | None = None,
) -> str | None:
    """How the tiling selected from the tree's normalized accesses differs
    from Inductor's (`tiling`, `scores`), or None when they agree. With
    Inductor's normalized accesses, a difference names the accesses behind it."""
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
    if same and (selection.tiling_scores is None) == (scores is None):
        if scores is None or dict(selection.tiling_scores) == dict(scores):
            return None
    what = "tiling" if not same else "scores"
    ours = selection.tiling if not same else selection.tiling_scores
    theirs = tiling if not same else scores
    out = f"{what} {dict(ours or {})} vs Inductor's {dict(theirs or {})}"
    if inductor_norm is not None:
        out += _norm_diff(norm, inductor_norm)
        members = {
            m.name: (
                {str(v): str(r) for v, r in m.ranges.items()},
                {str(v): m.atoms_of(v) for v in m.var_digits},
                sorted(m.read_bufs),
                sorted(m.write_bufs),
            )
            for m in kernel.members
        }
        out += f"; members {members}; atoms {pw_atoms} {red_atoms}"
    return out


def _norm_diff(a: FusedNormalizedReadsWrites, b: FusedNormalizedReadsWrites) -> str:
    out = ""
    if dict(a.var_ranges) != dict(b.var_ranges):
        out += f"; vars {dict(a.var_ranges)} vs {dict(b.var_ranges)}"
    for kind in ("reads", "writes"):
        x, y = getattr(a, kind), getattr(b, kind)
        only_a = {str(e): sorted(v) for e, v in x.items() if e not in y}
        only_b = {str(e): sorted(v) for e, v in y.items() if e not in x}
        both = [e for e in x if e in y and x[e] != y[e]]
        bufs = {str(e): (sorted(x[e]), sorted(y[e])) for e in both}
        if only_a or only_b or bufs:
            out += f"; {kind} tree-only {only_a} inductor-only {only_b} bufs {bufs}"
    return out
