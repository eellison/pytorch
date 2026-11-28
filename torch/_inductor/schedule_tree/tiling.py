"""Inductor's tiling inputs from the tree's structure.

Inductor tiles a fused node from `extract_normalized_read_writes`: one var set
for all nodes (NodeSplitGetter's search over the nodes' size tuples, which
can stop short of the finest common split when member boundaries interleave)
and every node's accesses rewritten over it (`_split_iteration_ranges` +
`apply_var_mapping`: a node var becomes a linear combination of the group
vars it has pieces in, each piece weighted by the sizes after it in its
group and in the var). Here the same selection rule runs over the members'
size tuples (`_node_split`), the group split is cut at the atoms, and the
tree's atoms express the rewrite directly: a group is a run of atoms, a
member var is a run of atoms, and a piece is their overlap. From the
normalized accesses, `analyze_normalized` and `compute_tiling_strategy` are
Inductor's own. `SIMDKernel._split_iteration_ranges` stays the compatibility
test (PARITY.md, deferred fixes).
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from typing import Any, TYPE_CHECKING

import sympy

from torch.utils._ordered_set import OrderedSet

from ..dependencies import ReadWrites
from ..tiling_utils import (
    analyze_normalized,
    FusedNormalizedReadsWrites,
    merge_normalized_accesses,
    node_access_exprs,
    simplify_normalized_accesses,
)
from ..utils import sympy_product
from ..virtualized import V


if TYPE_CHECKING:
    from .structure import Kernel, Member


Split = tuple[sympy.Expr, ...]


def _member_sizes(
    m: Member, numel: sympy.Expr, rnumel: sympy.Expr
) -> tuple[tuple[Split, Split], bool]:
    """A member's (pointwise, reduction) sizes as `get_pw_red_splits` sees
    them, and whether they are a split option (a pointwise member over the
    whole space moves its trailing vars with product rnumel to the reduction
    part; one that cannot is only a size to be compatible with)."""
    sv = V.graph.sizevars
    pw = tuple(m.ranges[v] for v in m.vars[: m.n_iter])
    red = tuple(m.ranges[v] for v in m.vars[m.n_iter :])
    if m.is_reduction or sv.statically_known_equals(sympy_product(pw), numel):
        return (pw, red), True
    prod, i = sympy.S.One, len(pw) - 1
    while i >= 0:
        prod = prod * pw[i]
        if prod == rnumel:
            return (pw[:i], pw[i:]), True
        i -= 1
    return (pw, red), False


def _node_split(
    members: list[Member], numel: sympy.Expr, rnumel: sympy.Expr
) -> tuple[Split, Split]:
    """NodeSplitGetter.get_node_splits over the members' size tuples: each
    member's split and, per iteration, adjacent merges of them, tried longest
    first in node-reversed insertion order; a split is compatible when
    _split_iteration_ranges cuts every member's sizes to it, and a finer
    split it induces is tried in turn; a pointwise split tried once is not
    retried (Inductor's seen_pw_splits, keyed on the pointwise part only)."""
    from ..codegen.simd import CantSplit, SIMDKernel

    group = (numel, rnumel)
    pw_options: dict[int, OrderedSet[Split]] = defaultdict(OrderedSet)
    red_options: dict[int, OrderedSet[Split]] = defaultdict(OrderedSet)
    all_sizes: OrderedSet[tuple[Split, Split]] = OrderedSet()
    for m in reversed(members):
        (pw, red), option = _member_sizes(m, numel, rnumel)
        if not option:
            all_sizes.add((pw, red))
            continue
        pw, red = SIMDKernel.prepare_split_iteration_lengths(group, (pw, red), rnumel)
        pw, red = tuple(pw), tuple(red)
        pw_options[len(pw)].add(pw)
        red_options[len(red)].add(red)
        all_sizes.add((pw, red))
    if len(all_sizes) == 1:
        return next(iter(all_sizes))
    if not pw_options:
        return (numel,), (rnumel,)
    seen: OrderedSet[Split] = OrderedSet()

    def try_split(pw: Split, red: Split) -> tuple[Split, Split] | None:
        if pw in seen:
            return None
        seen.add(pw)
        for n_pw, n_red in all_sizes:
            try:
                splits, _ = SIMDKernel._split_iteration_ranges(pw + red, (n_pw, n_red))
            except CantSplit:
                return None
            flat = tuple(itertools.chain.from_iterable(splits[: len(pw)]))
            if flat != pw:
                if out := try_split(flat, red):
                    return out
        return pw, red

    def add_combined(options: dict[int, OrderedSet[Split]], length: int) -> None:
        for split in list(options[length]):
            for i in range(len(split) - 1):
                merged = split[:i] + (sympy_product(split[i : i + 2]),) + split[i + 2 :]
                options[len(merged)].add(merged)

    max_pw, max_red = max(pw_options), max(red_options)
    for it, total in enumerate(range(max_pw + max_red, 0, -1)):
        for pw_len in range(total, 0, -1):
            for pw in pw_options[pw_len]:
                for red in red_options[total - pw_len]:
                    if out := try_split(pw, red):
                        return out
        add_combined(pw_options, max_pw - it)
        add_combined(red_options, max_red - it)
    return (numel,), (rnumel,)


def _inputs(members: list[Member]) -> OrderedSet[str]:
    """Inductor's inputs: the names read by the merged deps of the members
    (a read of a sibling's output at its write address is not one)."""
    merged = ReadWrites.merge_list([m.snode.read_writes for m in members])
    return OrderedSet(dep.name for dep in merged.reads)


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
    kernel: Kernel,
    pw_atoms: list[str],
    red_atoms: list[str],
    members: list[Member] | None = None,
) -> FusedNormalizedReadsWrites | None:
    """`extract_normalized_read_writes` of the members (in Inductor's node
    order when given), with the accesses rewritten from the structure; None
    when Inductor's split does not cut at the atoms."""
    members = members or kernel.members
    numel = sympy_product(kernel.sizes[a] for a in pw_atoms)
    rnumel = sympy_product(kernel.sizes[a] for a in red_atoms)
    pw_split, red_split = _node_split(members, numel, rnumel)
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
    inputs = _inputs(members) - removed
    reads: dict[sympy.Expr, OrderedSet[str]] = defaultdict(OrderedSet)
    writes: dict[sympy.Expr, OrderedSet[str]] = defaultdict(OrderedSet)
    for m in members:
        subs = {}
        for v in m.vars:
            if v not in m.var_digits:
                return None
            e = _var_expr(m, v, group_var)
            if e is None:
                return None
            subs[v] = e
        if m.body is None:
            return None
        # extract_normalized_read_writes's own per-node block, with the
        # structure's var mapping in place of apply_var_mapping's
        own_reads, own_writes = node_access_exprs(m.body, inputs, outputs)
        merge_normalized_accesses(own_reads, subs, reads)
        merge_normalized_accesses(own_writes, subs, writes)
    reads, writes = simplify_normalized_accesses(reads, writes, ranges)
    return FusedNormalizedReadsWrites(
        OrderedSet(pw_vars), OrderedSet(red_vars), reads, writes, ranges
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


Selection = tuple[dict[str, sympy.Expr], dict[str, sympy.Expr] | None]


def select_tiling(
    kernel: Kernel,
    pw_atoms: list[str],
    red_atoms: list[str],
    node_schedule: list[Any],
    numel: sympy.Expr,
    rnumel: sympy.Expr,
    members: list[Member] | None = None,
) -> tuple[Selection, FusedNormalizedReadsWrites] | None:
    """Inductor's tiling and tiling scores, from the tree's normalized
    accesses; None when the structure cannot express Inductor's split."""
    from ..codegen.triton import TritonScheduling

    norm = normalized_read_writes(kernel, pw_atoms, red_atoms, members)
    if norm is None:
        return None
    selection = TritonScheduling.compute_tiling_strategy(
        node_schedule, numel, rnumel, analyze_normalized(norm)
    )
    return (selection.tiling, selection.tiling_scores), norm


def tiling_mismatch(
    kernel: Kernel,
    ours: Selection,
    norm: FusedNormalizedReadsWrites,
    theirs: Selection,
    inductor_norm: FusedNormalizedReadsWrites | None,
    pw_atoms: list[str],
    red_atoms: list[str],
) -> str | None:
    """How the tree's selection differs from Inductor's, or None when they
    agree; with Inductor's normalized accesses, the accesses behind it."""
    sv = V.graph.sizevars
    (tiling, scores), (tiling2, scores2) = ours, theirs
    same = dict(tiling).keys() == dict(tiling2).keys() and all(
        sv.statically_known_equals(tiling[k], tiling2[k]) for k in tiling
    )
    if same and (scores is None) == (scores2 is None):
        if scores is None or dict(scores) == dict(scores2 or {}):
            return None
    what = "tiling" if not same else "scores"
    a, b = (tiling, tiling2) if not same else (scores, scores2)
    out = f"{what} {dict(a or {})} vs Inductor's {dict(b or {})}"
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
