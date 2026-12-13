"""Schedule tree + member LoopBodys -> loopir.Program.

Lowering walks the tree and runs every placement once under a recording
ops handler. The only decisions made here are structural: where a
reduction's result lives (tile reduce vs. carried across a sequential loop),
split-reduction partials, the masks (one i1 value per dim
per region for its tail and bounds, and-ed onto the memory ops that index
that dim or whose value spans it; `ops.masked` predicates are folded into the
same values), and how a read of a produced buffer is served: a value defined
in an enclosing region is reused, one defined in a sibling region (an earlier
reduction loop) is re-loaded (the buffer is marked must-keep), and a read at
other coordinates recomputes the pointwise producer there, through the read
map legality proved. Every produced buffer is stored; Inductor's
kernel-exit pass drops the stores of buffers no later kernel reads.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any, TYPE_CHECKING

import sympy

import torch
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv, ModularIndexing
from torch.utils._sympy.symbol import symbol_is_type, SymT
from torch.utils._sympy.value_ranges import ValueRanges

from .. import config, ir
from ..dtype_propagation import DtypePropagationOpsHandler
from ..ops_handler import DefaultHandler
from ..utils import (
    dtype_from_size,
    prefix_is_reduction,
    sympy_index_symbol_with_prefix,
    sympy_subs,
)
from ..virtualized import V
from .legality import identity_map
from .loopir import (
    _acc_upcast,
    active_dims,
    Barrier,
    default_other,
    derive_cache_hints,
    Dim,
    Fold,
    gathered,
    Index,
    index_derived,
    IR_KWARGS,
    LastLane,
    Load,
    Loop,
    Mask,
    Masked,
    Op,
    or_of_bool_sum,
    PairTree,
    Param,
    Partial,
    Program,
    RANDOM_OPS,
    Reduce,
    RTYPES,
    Scan,
    Sort,
    Splat,
    Step,
    Store,
    Value,
)
from .realization import tensor_axes
from .structure import (
    Cmp,
    drop_unwrapped_mods,
    Kernel,
    Leaf as TreeLeaf,
    Loop as TreeLoop,
    Member,
    node_cuts,
    normalize_index,
    Piece,
    splittable,
    storage_of,
)


log = logging.getLogger(__name__)

# a read-back is recomputed only from a producer whose arithmetic is these
# ops, at most RECOMPUTE_MAX_OPS of them (CE backward's one-hot row is 14;
# its loads, constants and casts are not counted, the byte gate prices the
# loads): past that the recompute is not known to be cheaper than the store
# and reload it replaces
RECOMPUTE_FREE_OPS = frozenset(
    ["load", "constant", "index_expr", "to_dtype", "store", "output"]
)
RECOMPUTE_CHEAP_OPS = frozenset(
    ["add", "sub", "mul", "truediv", "neg", "abs", "where", "minimum", "maximum"]
    + ["eq", "ne", "lt", "le", "gt", "ge", "logical_and", "logical_or", "logical_not"]
)
RECOMPUTE_MAX_OPS = 32


if TYPE_CHECKING:
    from .realization import Realization


def inductor_draws_4x(member: Member) -> bool:
    """Whether Inductor's kernel for `member` (the scheduler node the
    post-pass offered, Inductor's own fusion of it) draws its randoms four
    per Philox round: TritonOverrides._can_use_4x_random, which asks for a
    1-D kernel on CUDA; the node's tiling is Inductor's."""
    from ..codegen.triton import TritonScheduling

    snode = member.snode
    if snode is None or config.align_random_eager:
        return False
    # Inductor's kernel for the member is its fusion group before the tree's
    # post-pass replaced it (fusion.fuse_post_pass keeps the snapshot); the
    # member's own node when there is none
    from .fusion import inductor_groups

    scheduler = getattr(V.graph, "scheduler", None)
    groups = inductor_groups.get(id(scheduler), {}) if scheduler is not None else {}
    node: Any = groups.get(snode.get_name(), snode)
    if node.is_reduction():
        return False
    if V.graph.get_current_device_or_throw().type != "cuda":
        return False
    numel, rnumel = node.group[1]
    tiling = TritonScheduling.select_tiling(list(node.get_nodes()), numel, rnumel)
    return sum(not prefix_is_reduction(p) for p in tiling) == 1


def partial_dtype(dtype: torch.dtype) -> torch.dtype:
    """The dtype a grid-reduced member's partial is accumulated and stored
    in (its workspace slot's): fp32 for a half output, else the output's."""
    return torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype


@dataclasses.dataclass
class Leaf:
    member: Member
    vars: list[
        tuple[sympy.Symbol, sympy.Expr, list[Index]]
    ]  # (var, range, index slots outer..inner)
    # the member's grid-reduced levels (one slot each): it writes a partial
    # per slot, the finalize reducing the slots
    partial_over: list[Index] = dataclasses.field(default_factory=list)
    # the body runs on one placeholder symbol per var; `subs` is each one's
    # value in the program's indices (exprs())
    syms: list[sympy.Symbol] = dataclasses.field(default_factory=list)
    subs: dict[sympy.Symbol, sympy.Expr] = dataclasses.field(default_factory=dict)
    piece: Piece | None = dataclasses.field(default=None, repr=False)
    # per var whose slots overrun its range, (value, limit) in the program's
    # indices: the leaf's loads and stores run under value < limit
    bounds: list[tuple[sympy.Expr, sympy.Expr]] = dataclasses.field(
        default_factory=list
    )

    @property
    def name(self) -> str:
        return self.member.name

    # the dims of the lane slots: levels reduced across programs (the lane
    # spelling, the split spelling's chunk level), one partial per lane, not
    # reduce axes of the program (a chunked grid dim's rows stay ones)
    lanes: OrderedSet[Dim] = dataclasses.field(default_factory=OrderedSet)

    @property
    def reduced(self) -> list[Dim]:
        slots = [ix for _, _, ixs in self.vars[self.member.n_iter :] for ix in ixs]
        # Dim is eq=False: by identity
        return [d for d in OrderedSet(ix.dim for ix in slots) if d not in self.lanes]

    def exprs(self) -> list[sympy.Expr]:
        out = []
        for v, _, ixs in self.vars:
            expr, stride = sympy.S.Zero, sympy.S.One
            for ix in reversed(ixs):
                expr, stride = expr + ix.sym * stride, stride * ix.length
            # a partitioned var's slots count from its own main piece's start
            spec = self.member.partition.get(v)
            if self.piece is not None and v == self.piece.var:
                if spec is None:
                    raise AssertionError(f"missing partition for {v}")
                out.append(expr + spec.pieces[self.piece.index][0])
            else:
                out.append(expr if spec is None else expr + spec.offset)
        return out


@dataclasses.dataclass(eq=False)
class Region:
    """One nesting level of the program: the top, a loop body or an
    ops.masked body. A Value is defined in one region and visible from it and
    the regions nested in it."""

    stmts: list[Any]  # prog.body, Loop.body or Masked.body
    parent: Region | None
    loop: Loop | None  # the loop this region is the body of
    masked: Masked | None = None  # the ops.masked this region is the body of
    other: Any = None  # a direct-path body's `other` (mask_loads(value=other))

    def chain(self) -> list[Region]:
        return (self.parent.chain() if self.parent else []) + [self]

    @property
    def pred(self) -> Any:
        """The ops.masked predicate in force: the innermost Masked's."""
        for r in reversed(self.chain()):
            if r.masked is not None:
                return r.masked.pred
        return None

    @property
    def scope(self) -> Region:
        """The loop body or top level the record-time caches live in: a
        Masked region scopes the predicate, and the caches key on it
        (TritonCSE.augment_key) under the enclosing level, so two masked
        bodies under one predicate share, as TritonKernel's do."""
        r = self
        while r.masked is not None and r.parent is not None:
            r = r.parent
        return r

    @property
    def loops(self) -> list[Loop]:
        return [r.loop for r in self.chain() if r.loop is not None]

    def before(self, child: Region, stmt: Any) -> None:
        """Anchor `stmt` ahead of the loop whose body is `child` (a region
        nested in this one): inserted in this region's statements right
        before the Loop, so hoisted statements sit in the scope that defines
        them, in record order; `loc` says they were recorded after the loop
        opened, which is what the Emitter's section rule reads."""
        if child.loop is None:
            raise AssertionError("before(): the child region is not a loop body")
        self.stmts.insert(self.stmts.index(child.loop), stmt)


class _Recorder(DefaultHandler):
    def __init__(
        self, lw: Lowering, leaf: Leaf, region: Region, in_reduction: bool
    ) -> None:
        self.lw, self.leaf, self.region = lw, leaf, region
        self.in_reduction = in_reduction  # the leaf sits under a reduce loop
        self.recomputing = 0
        # a partitioned var (structure.Partition): the body replays once per
        # side piece with the var a constant (`piece`); the n-th reduction of a
        # replay folds onto the main replay's n-th result (`folds`); a
        # reduction member's own store waits for the last replay (`deferred`)
        self.piece: tuple[sympy.Symbol, sympy.Expr] | None = None
        self.home = region  # where each replay of the body starts
        self.calls = 0
        self.folds: list[Any] = []
        self.deferred: dict[str, tuple[sympy.Expr, Any, Any]] = {}
        self.flushing = False
        self.nested = 0  # inside _reduction: its own reductions are not pieces
        # leaf.bounds as predicates, in every mask of the leaf (mask_for)
        self.bound: list[Any] = []
        self.bound_dims: OrderedSet[Dim] = OrderedSet()
        for value, limit in leaf.bounds:
            dtype = dtype_from_size(limit)
            self.bound_dims |= OrderedSet(lw.prog.index_dims(value))
            lhs = self._default("index_expr", (value, dtype), {})
            # LoopBody records index_expr of an integer as a constant
            if limit.is_number:
                rhs = self._default("constant", (int(limit), dtype), {})
            else:
                rhs = self._default("index_expr", (limit, dtype), {})
            self.bound.append(self._default("lt", (lhs, rhs), {}))

    @property
    def partitioned(self) -> bool:
        return bool(self.leaf.member.partition) and not self.recomputing

    @property
    def folds_sides(self) -> bool:
        """The cut var is one the member reduces: a side piece is one more
        element of the reduction, folded onto the main piece's result, and
        the member's store waits for the last fold. A reduction cut on a var
        it iterates (another member's reduce var of the same range) has a
        reduction and a store of its own per piece instead."""
        m = self.leaf.member
        return self.partitioned and any(v in m.reduce_vars for v in m.partition)

    @property
    def folding(self) -> bool:
        """Decided predicates are recorded as constants: under a partition's
        replays those the piece's range decides, elsewhere in a generalized
        kernel only comparisons of constants (a pad column's `1024 < 1024`;
        a range-decided one keeps Inductor's spelling, so the issue term
        prices a recompute as Inductor's kernels run it). A parity kernel
        keeps Inductor's spelling throughout, its dead loads included."""
        return self.partitioned or self.lw.real.inductor.generalized

    def begin_piece(self, sym: sympy.Symbol, c: sympy.Expr) -> None:
        c = sympy.sympify(c)
        self.piece, self.calls = (sym, c), 0
        self.leaf.subs[sym] = c
        if not self.folds_sides:
            # the main replay's reduction left the member after its loops
            self.region = self.home

    def flush(self) -> None:
        """After the last replay: the reduction members' stores, of the
        folded results."""
        self.piece, self.flushing = None, True
        for name, (index, value, mode) in self.deferred.items():
            self.store(name, index, value, mode, reduction=True)
        self.deferred.clear()

    @property
    def pred(self) -> Any:
        """The ops.masked predicate in force (the enclosing Masked's)."""
        return self.region.pred

    @property
    def masked_other(self) -> Any:
        """The `other` the loads of a direct-path ops.masked body carry
        (TritonKernel's mask_loads(value=other)); None on the where path."""
        for r in reversed(self.region.chain()):
            if r.masked is not None:
                return r.other if r.masked.direct else None
        return None

    def depth(self, v: Any) -> int:
        """Position in the current region chain of the region defining `v`;
        a value from a sibling masked body under the same predicate (a CSE
        hit there) counts as the current region's."""
        chain = self.region.chain()
        r = self.lw.region_of[v]
        return chain.index(r) if r in chain else len(chain) - 1

    def indirect_indexing(
        self, var: Any, size: Any, check: bool = True, wrap_neg: bool = True
    ) -> Any:
        """ops.indirect_indexing: a data-dependent index. The Op's value is
        bound to a fresh SymT.INDIRECT symbol that the body's set_indirect
        shim substitutes into the addresses that follow; the Emitter spells
        the value through TritonKernel's CSEProxy (wrap-negative, bounds
        assert) and maps the symbol to the TMP symbol it returns."""
        lw = self.lw
        out = lw.op(
            self.region,
            "indirect_indexing",
            (var,),
            {"size": sympy.sympify(size), "check": check, "wrap_neg": wrap_neg},
        )
        # a fresh symbol per call: the body's set_indirect shim substitutes
        # it for its own placeholder sequentially (LoopBody.replace_indirect),
        # so a symbol that names another placeholder of the same body would
        # be rewritten again by the next substitution (a wrong address).
        # Values are shared through `canon` at the access instead
        sym = sympy_index_symbol_with_prefix(SymT.INDIRECT, len(lw.prog.indirect))
        lw.prog.indirect[sym] = out
        return sym

    def canon(self, expr: Any) -> Any:
        """A body index in the program's indices, its indirect symbols
        canonicalized: every symbol bound to one indirect_indexing value
        spells as the first symbol bound to it, so a second member gathering
        through the same index records the same address and the gather and
        everything after it CSE, as Inductor's do through its store cache
        (else the welford behind an embedding is lowered twice and
        num_reduction over-counts)."""
        if not isinstance(expr, sympy.Expr):
            return expr
        expr = self.lw.canon_index(sympy_subs(expr, self.leaf.subs))
        ind = self.lw.prog.indirect
        subs = {}
        for sym in expr.free_symbols:
            v = ind.get(sym)
            if v is not None:
                first = next(s0 for s0, v0 in ind.items() if v0 is v)
                if first is not sym:
                    subs[sym] = first
        return expr.xreplace(subs) if subs else expr

    def anchor(
        self, expr: Any, span: OrderedSet[Dim], free: bool = False
    ) -> tuple[Region, Region | None]:
        """Where a memory op on `expr` is issued: the outermost region that
        binds the dims it spans (TritonKernel lifts loop-invariant loads out
        of the loop), never under a predicate (a computed predicate is bound
        where it was computed) unless the op is `free` of it (hoists), and
        never above the region defining an
        indirect value in `expr`. Returns the region and, when it is an
        ancestor of the current one, the loop body the statement precedes."""
        region = self.region
        while free and region.masked is not None and region.parent is not None:
            region = region.parent
        if self.pred is None or free:
            # a chunked grid loop hoists nothing: codegen_body's mix-order
            # branch issues every load inside the step loop
            while (
                region.parent is not None
                and (loop := region.loop) is not None
                and loop.dim not in span
                and self.lw.prog.chunk_of(loop.dim) is None
            ):
                region = region.parent
        chain = self.region.chain()
        for sym in expr.free_symbols:
            v = self.lw.prog.indirect.get(sym)
            if v is not None and self.depth(v) > chain.index(region):
                region = chain[self.depth(v)]
        if region is self.region:
            return region, None
        return region, next(r for r in chain if r.parent is region)

    def place(self, region: Region, stmt: Any) -> None:
        """Append `stmt` to `region`, or ahead of the loop the current region
        sits under when `region` is an ancestor."""
        if region is self.region:
            region.stmts.append(stmt)
        else:
            inner = next(r for r in self.region.chain() if r.parent is region)
            region.before(inner, stmt)

    def check_bounds(self, expr: Any, size: Any, lower: bool, upper: bool) -> None:
        """ops.check_bounds: the kernel asserts a composite address is in
        range (a scatter's or a clamped gather's). An Op with the address as
        data, anchored in the leaf region where the body asks for it (its
        symbols are bound there); spelled through CSEProxy.check_bounds."""
        expr = self.canon(expr)
        self.lw.note_syms(expr, size)
        kw = {"expr": expr, "size": size, "lower": lower, "upper": upper}
        # anchored as a load of that address would be: TritonKernel hoists a
        # loop-invariant check ahead of the loop with the loads it belongs to
        span = OrderedSet(self.index_dims(expr)) | self.lw.span_of(self.pred)
        region, before = self.anchor(expr, span)
        self.lw.op(region, "check_bounds", (), kw, before=before)

    def load_seed(self, name: str, offset: Any) -> Any:
        """ops.load_seed: the seed of a random op, a scalar read of the graph's
        seeds buffer at a constant index. Not a Load (no index, mask or other;
        never an access): an Op on the buffer's Param, which the Emitter spells
        through CSEProxy with the index lifted to a load_seed_offset argument."""
        buf = self.lw.param(name, "in")
        if self.recomputing:
            self.lw.prog.recompute_reads.add(name)
        return self.lw.op(self.region, "load_seed", (buf,), {"offset": int(offset)})

    def _rand(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        """ops.rand / randn / randint64: the stream position is the offset
        value, which must come from indices alone (`index_derived`). `draws4x`:
        Inductor's own kernel for the member draws four values per Philox
        round (TritonOverrides.rand in a 1-D kernel); the Emitter keeps that
        stream when the tile's offsets are one contiguous run."""
        off = args[1]
        if not (isinstance(off, Value) and off in index_derived(self.lw.prog)):
            raise NotImplementedError(
                f"schedule_tree: data-dependent random offset in ops.{name}"
            )
        if name in ("rand", "randn") and self.lw.real.inductor.generalized:
            # an Inductor-shaped kernel has Inductor's own trees, where
            # TritonOverrides.rand already decides as Inductor does
            kwargs = {**kwargs, "draws4x": inductor_draws_4x(self.leaf.member)}
        if name in ("rand", "randn") and self.recomputing:
            # a second draw of a value the producer's own leaf stores: the
            # Emitter keeps the two on one stream (Emitter.draw)
            kwargs = {**kwargs, "replay": True}
        return self.lw.op(self.region, name, args, kwargs)

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        args = tuple(self.canon(a) for a in args)
        if self.folding:
            folded = self._fold_predicate(name, args)
            if folded is not None:
                return self.lw.note_tail(name, args, folded)
        if name in RANDOM_OPS:
            return self._rand(name, args, kwargs)
        if name == "bucketize":
            # ops.bucketize reads its boundaries (and sorter) whole: a pointer
            # with no index. The params are declared here, in record order,
            # so the kernel's arguments come in Inductor's order (its
            # args.input at the op); the Emitter spells the op through
            # TritonKernel.bucketize, which spells the same pointer
            for whole in (args[1], args[5]):
                if whole is not None:
                    self.lw.param(whole[0], "in")
                    if self.recomputing:
                        self.lw.prog.recompute_reads.add(whole[0])
        out = self.lw.op(self.region, name, args, kwargs)
        return self.lw.note_tail(name, args, out)

    def _bounds(self, v: Any) -> Any:
        """The value range of an index expression or constant Value under a
        partitioned member's replays (the piece's constant, the main piece's
        slot range); None for anything else."""
        from torch.utils._sympy.value_ranges import bound_sympy

        expr = self.lw.expr_of.get(v) if isinstance(v, Value) else v
        if expr is None or isinstance(expr, bool):
            return None
        if isinstance(expr, (int, float)):
            return ValueRanges(expr, expr)
        if not isinstance(expr, sympy.Expr):
            return None
        ranges = {
            ix.sym: ValueRanges(0, ix.length - 1)
            for ix in self.lw.prog.indices
            if ix.length is not None and ix.length.is_number
        }
        if expr.free_symbols - OrderedSet(ranges):
            return None
        return bound_sympy(expr, ranges)

    def _fold_predicate(self, name: str, args: tuple[Any, ...]) -> Any:
        """A comparison of an index expression with a constant decided by
        the vars' ranges (a piece's range under a partition's replays), and
        the logic and selects on it, record as constants (the loads lose
        their predicate; a dead arm is never emitted). Undecided ones stay."""
        lw = self.lw
        if name in ("index_expr", "value_expr"):
            out = lw.op(self.region, name, args, {})
            lw.expr_of[out] = args[0]
            return out
        if name == "constant":
            out = lw.op(self.region, name, args, {})
            lw.expr_of[out] = args[0]
            return out
        const = {v: lw.expr_of.get(v) for v in args if isinstance(v, Value)}

        def truth(v: Any) -> bool | None:
            e = const.get(v, v) if isinstance(v, Value) else v
            return e if isinstance(e, bool) else None

        if name in ("lt", "le", "gt", "ge", "eq", "ne") and len(args) == 2:
            x, y = self._bounds(args[0]), self._bounds(args[1])
            if x is None or y is None:
                return None
            if not self.partitioned and not (x.is_singleton() and y.is_singleton()):
                return None
            decided = {
                "lt": (x.upper < y.lower, x.lower >= y.upper),
                "le": (x.upper <= y.lower, x.lower > y.upper),
                "gt": (x.lower > y.upper, x.upper <= y.lower),
                "ge": (x.lower >= y.upper, x.upper < y.lower),
                "eq": (
                    x.is_singleton() and y.is_singleton() and x.lower == y.lower,
                    x.upper < y.lower or x.lower > y.upper,
                ),
                "ne": (
                    x.upper < y.lower or x.lower > y.upper,
                    x.is_singleton() and y.is_singleton() and x.lower == y.lower,
                ),
            }[name]
            if decided[0] or decided[1]:
                return self._constant_bool(bool(decided[0]))
            return None
        if name in ("and_", "logical_and") and len(args) == 2:
            t = [truth(a) for a in args]
            if False in t:
                return self._constant_bool(False)
            if t == [True, True]:
                return self._constant_bool(True)
            if True in t:
                return args[1 - t.index(True)]
            return None
        if name in ("or_", "logical_or") and len(args) == 2:
            t = [truth(a) for a in args]
            if True in t:
                return self._constant_bool(True)
            if t == [False, False]:
                return self._constant_bool(False)
            if False in t:
                return args[1 - t.index(False)]
            return None
        if name in ("logical_not", "not_") and len(args) == 1:
            t = truth(args[0])
            return None if t is None else self._constant_bool(not t)
        if name == "where" and len(args) == 3:
            t = truth(args[0])
            if t is None:
                return None
            pick = args[1] if t else args[2]
            if isinstance(pick, Value):
                return pick
            return self._default("constant", (pick, torch.float32), {})
        return None

    def _constant_bool(self, b: bool) -> Any:
        out = self.lw.op(self.region, "constant", (b, torch.bool), {})
        self.lw.expr_of[out] = b
        return out

    # -- masks: region-scoped CSE over the enclosing regions (outer values stay visible)

    def cse(
        self,
        key: tuple[Any, ...],
        make: Any,
        region: Region | None = None,
        free: bool = False,
    ) -> Any:
        # keyed on the predicate in force (none for a load `free` of it) and
        # kept per enclosing level, as TritonCSE.augment_key partitions by
        # the load mask's name
        cache, key = self.lw.cache, (key, None if free else self.pred)
        for r in reversed(self.region.scope.chain()):
            if (r, key) in cache:
                return cache[(r, key)]
        v = cache[((region or self.region).scope, key)] = make()
        return v

    def conj(self, preds: list[Any], free: bool = False) -> Any:
        """The conjunction of masks, recorded in the deepest region that
        defines its operands: a conjunction of root masks first wanted inside
        a loop is placed ahead of that loop, where a hoisted load can use it
        (the Emitter spells tree-mask conjunctions inline, so placement is
        not text). Under an ops.masked predicate nothing is hoisted: the
        conjunction belongs to the body (TritonKernel's CSE scope), unless
        it is the mask of a load `free` of the predicate."""
        m = None
        chain = self.region.chain()
        for p in filter(None, preds):
            if m is None:
                m = p
                continue
            depth = len(chain) - 1
            if self.pred is None or free:
                depth = max(self.depth(v) for v in (m, p))
            region = chain[depth]
            before = chain[depth + 1] if depth + 1 < len(chain) else None
            m = self.lw.op(region, "and_", (m, p), before=before)
        return m

    def mask_for(self, dims: list[Dim], *extra: Any) -> Any:
        if self.bound:
            # the predicate's own dims take their tails with it
            mine = OrderedSet(dims) | self.bound_dims
            dims = [d for d in self.lw.prog.dims if d in mine]
        masks = [self.lw.dim_mask[d] for d in dims]
        return self.conj(masks + list(extra) + self.bound)

    def inside(self, buf: Param, index: sympy.Expr) -> bool:
        """The address stays in the buffer at every value of its slots (each
        in [0, length) on the lanes of its dims' own masks): affine with
        coefficients >= 0 and its top within the layout's last element, of a
        buffer every dim of which is proved at least 1 (the last element of
        [4, 0, 8] is 23 by its strides and its storage holds nothing)."""
        prog = self.lw.prog
        cmp = Cmp()
        if buf.stride is None or gathered(index, prog):
            return False
        if not all(cmp.leq(1, n) for n in buf.shape):
            return False
        length = {ix.sym: ix.length for ix in prog.indices}
        syms = [s for s in index.free_symbols if s in length]
        top = index
        if syms:
            try:
                poly = sympy.Poly(index, *syms)
            except sympy.PolynomialError:
                return False
            signs = [cmp.leq(0, c) for c in poly.coeffs()]
            if poly.total_degree() > 1 or not all(signs):
                return False
            top = index.xreplace({s: length[s] - 1 for s in syms})
        last = sum((n - 1) * st for n, st in zip(buf.shape, buf.stride))
        return cmp.leq(0, top) and cmp.leq(top, last)

    def hoists(self, buf: Param, index: sympy.Expr, dims: list[Dim]) -> bool:
        """A plain input load under a where-path predicate or a leaf bound
        that the innermost loop does not move and whose address is proved
        inside its buffer: it reads memory on the lanes the predicate
        turns off too, where its value is never selected or stored, so it
        takes its dims' masks alone and is issued once above the loop."""
        if index.is_number or self.masked_other is not None:
            return False
        if self.pred is None and not self.bound:
            return False
        chain = reversed(self.region.chain())
        loop = next((r.loop for r in chain if r.masked is None), None)
        if loop is None or loop.dim in dims or self.lw.prog.chunk_of(loop.dim):
            return False
        return self.inside(buf, index)

    def index_dims(self, index: sympy.Expr) -> list[Dim]:
        return self.lw.prog.index_dims(index)

    def invariant(self, index: sympy.Expr, dims: list[Dim]) -> bool:
        """TritonKernel._reduction_invariant_indexing_shape: inside the
        reduction, a masked load whose address and predicate leave some
        reduction axis out keeps that axis (and every pointwise axis it does
        not span) singleton, with the masks of the axes it spans alone; a
        fixed-size (tile) reduction axis can be left out only when its extent
        is provably positive, a loop runs no body when empty; never in a
        mix-order kernel. An axis the address or the predicate is broadcast
        over (Lowering.dense) is not left out: Inductor reads block shapes."""
        if not self.in_reduction:
            return False
        if self.lw.real.inductor.kernel_kwargs.get("mix_order_reduction"):
            return False
        span = OrderedSet(dims) | self.lw.span_of(self.pred)
        span |= self.lw.dense_of(index, self.pred)
        reduced = [d for d in self.lw.prog.dims if d not in self.lw.prog.grid_dims]
        omitted = [d for d in reduced if d not in span]
        if not omitted:
            return False
        sv = V.graph.sizevars
        return all(
            d in self.lw.looped or sv.statically_known_gt(d.extent, 0) for d in omitted
        )

    def masked(self, mask: Any, body: Any, other: Any) -> Any:
        """ops.masked as a Masked region: its body records under the
        conjoined predicate (new mask first, as TritonKernel.mask_loads),
        with TritonKernel.masked's decision taken from the body's graph before
        it runs: when every output of the body is a raw load of a buffer this
        kernel does not produce (and not an unspec scalar), the loads inside
        take `other` and the result is the load itself; otherwise the loads
        keep their default `other` and the result is where(pred, result,
        other) with `other` a full tile, recorded after the region. The
        predicate is dropped from the result's mask_vars either way."""
        from ..codegen.triton_utils import should_unwrap_unspec_arg

        produced = OrderedSet(self.lw.kernel.producers(self.leaf.member).values())
        outs = (
            list(body.graph.find_nodes(op="output")) if hasattr(body, "graph") else []
        )
        direct = bool(outs)
        for node in outs:
            for arg in node.args:
                if (
                    getattr(arg, "target", None) != "load"
                    or arg.args[1] in produced
                    or should_unwrap_unspec_arg(arg.args[1])
                ):
                    direct = False
        if self.folding and isinstance(self.lw.expr_of.get(mask), bool):
            if self.lw.expr_of[mask]:
                return body()  # the piece is inside the mask: no predicate
            # outside it: the body never runs (its loads are not reads of this
            # kernel), the value is `other`: a direct body's load dtype, else
            # the dtype `other` spells (TritonKernel's full(other) tile)
            if direct:
                (node,) = outs
                dtype = V.graph.get_dtype(node.args[0].args[1])
            else:
                of_other = {bool: torch.bool, int: torch.int64}
                dtype = of_other.get(type(other), torch.float32)
            return self._default("constant", (other, dtype), {})
        tail = self.lw.tail_of.get(mask)
        if (
            tail is not None
            and self.pred is None
            and self.lw.dim_mask[tail] is not None
        ):
            # the predicate is the dim's own tail (a ragged last chunk's
            # "this row exists"), which every load along the dim carries
            # already: the body records without it, so its reads are the
            # other members' reads, and `other` is selected for an absent row
            args = (mask, body(), other)
            return self.lw.op(self.region, "where", args, {"full": True})
        pred = self.conj([mask, self.pred])
        m = Masked(pred, direct=direct, loc=self.lw.prog.tick())
        saved = self.region
        saved.stmts.append(m)
        self.region = Region(m.body, saved, None, m)
        self.region.other = other
        try:
            result = body()
        finally:
            self.region = saved
        m.result = result
        if direct:
            ld = self.lw.load_stmt.get(result)
            if ld is None or ld.other != other:
                raise NotImplementedError(
                    "schedule_tree: masked body result is not its load"
                )
            return result
        # `other` spelled as a full tile of the result's shape, selected by the
        # conjoined predicate (TritonKernel.masked's new_mask), which the
        # Emitter then drops from the result's mask_vars as TritonKernel does
        return self.lw.op(self.region, "where", (pred, result, other), {"full": True})

    def forwarded(self, name: str, value: Any) -> Any:
        """A buffer's value read inside the kernel that wrote it (or recomputed
        at the read's coordinates): Inductor's semantics keep the compute-dtype
        value (its store_cache / an inlined producer), so the graph's rounding
        at a bf16 / fp16 buffer is not applied; under
        config.emulate_precision_casts it is, as Inductor's lowering emulates
        eager's casts: down to the buffer's dtype without the compute-type
        upcast, then back (the unfused graph rounded through memory;
        pytorch_unet's channel sums over a bf16 where-output)."""
        if not config.emulate_precision_casts:
            return value
        try:
            dtype = V.graph.get_dtype(name)
        except KeyError:
            return value
        if dtype not in (torch.bfloat16, torch.float16):
            return value
        down = self._default("to_dtype", (value, dtype), {"use_compute_types": False})
        return self._default("to_dtype", (down, dtype), {})

    def load(self, name: str, index: sympy.Expr) -> Any:
        """ops.load: a Load of an input (one per member spelling of an
        address, cached per region chain), a read of a value stored earlier
        in this region chain, a read-back of a buffer a sibling region
        stored, or a recompute of a pointwise producer at other coordinates."""
        lw = self.lw
        own = None
        if not lw.real.inductor.generalized:
            slots = {v: ixs for v, (_, _, ixs) in zip(self.leaf.syms, self.leaf.vars)}
            own = (index, slots)
        index = self.canon(index)
        rotated = bool(self.leaf.member.rotations)
        if rotated or gathered(index, lw.prog):
            own = None  # the member's vars are not its slots' plain sums
        name = self.leaf.member.renamed_reads.get(name, name)
        lw.prog.reads.setdefault(self.leaf.name, OrderedSet()).add((name, index))
        chain = self.region.chain()
        stores = lw.defs.get(name, [])
        defined_here = [d for d in stores if d[2] in chain]
        sv = V.graph.sizevars
        # the store at this address: its value is the read (a piece's store
        # for a read of that piece)
        for value, store_index, _ in reversed(defined_here):
            if sv.statically_known_equals(store_index, index):
                return self.forwarded(name, value)
        defined = None
        reload = False
        if stores and not defined_here:
            if lw.recompute_reloads:
                why = self.recomputable(name)
                if why is None:
                    return self.forwarded(name, self.recompute(name, index))
                log.debug("schedule_tree: %s read back, not recomputed: %s", name, why)
            # defined in a sibling region (an earlier loop): the buffer is
            # complete by now, so keep it and read it back, a barrier ahead
            # of every read (TritonKernel's invalidated_stores)
            reload = True
            lw.prog.reloads.setdefault(name, OrderedSet()).add(self.leaf.name)
        elif len(defined_here) == 1:
            defined = defined_here[0]
        elif defined_here:
            # several stores (a partitioned member's pieces) and none at this
            # address: the value is recomputed at the read's coordinates, not
            # forwarded from any one store
            defined = (None, None, defined_here[-1][2])
        if defined is None:
            buf = lw.param(name, "in")
            if self.recomputing:
                # also when the address is one the kernel already loaded
                lw.prog.recompute_reads.add(name)
            dims = lanes = self.index_dims(index)
            free = not reload and self.hoists(buf, index, dims)
            if self.pred is not None and not index.is_number and not free:
                # TritonKernel.indexing's need_dense: under a load mask an index
                # whose own symbols (a gathered value's symbol is not one) do
                # not span every active tree takes all their masks (a tree with
                # no tail still counts: Inductor keys on its range trees, not
                # on their masks), unless the address and the predicate are
                # reduction-invariant, which sees the gathered values' dims as
                # Inductor's block shapes do. The broadcast that goes with it
                # is the Emitter's (TritonKernel.indexing's) spelling, not data.
                # The trees in scope here are the grid / tile dims and the seq
                # dims of the enclosing loops: a sibling loop nest's dim is no
                # tree of this region, and its mask is not defined here
                open_loops = OrderedSet(l.dim for l in self.region.loops)
                active = [
                    d
                    for d in active_dims(lw.prog, self.in_reduction)
                    if not lw.is_loop(d) or d in open_loops
                ]
                direct = lw.prog.index_dims(index, indirect=False)
                if any(d not in direct for d in active):
                    if self.invariant(index, dims):
                        lanes = lw.lanes_of(index)
                    else:
                        dims = lanes = active
            # the range-tree masks only: the predicate is the region's
            if free:
                mask = self.conj([lw.dim_mask[d] for d in lanes], free)
                span = OrderedSet(dims) | lw.span_of(mask)
            else:
                mask = self.mask_for(lanes)
                span = OrderedSet(dims) | lw.span_of(mask) | lw.span_of(self.pred)
            region, before = self.anchor(index, span, free)

            fresh: dict[str, Any] = {}
            # a zero `other` of a direct-path body spells as the default
            # (TritonKernel.load: `if self._load_other:`)
            other = default_other(buf.dtype)
            if self.masked_other:
                other = self.masked_other

            def make() -> Any:
                if reload:
                    self.place(region, Barrier(buf, index, mask, loc=lw.prog.tick()))
                lw.note_syms(index)
                out = lw.prog.value()
                ld = Load(buf, index, mask, other, out, self.in_reduction, spelled=own)
                fresh["ld"] = ld
                lw.load_stmt[out] = ld
                self.place(region, ld)
                dense = lw.dense_of(index) if free else lw.dense_of(index, self.pred)
                if dense:
                    lw.dense[out] = dense
                return lw.define(out, span, buf.dtype, region, lw.span_of(mask))

            # keyed on the canonical address, mask and the spelled `other` (a
            # where-path body's default-other load hits an earlier direct-path
            # load of the same address only when the two spell the same): one
            # Load per address per region chain, whatever the members'
            # spellings or TritonKernel's eviction clauses would have said
            key = ("load", buf, index, mask, type(other).__name__, other)
            if index.is_number:
                # a scalar load is kept per segment, as an op: TritonKernel
                # keeps its broadcast across a loop close (outside_loop_vars),
                # not the load line, so the next loop's body loads it again
                seg = (region.scope, lw.segment(region, before), key, self.pred)
                out = lw.op_cache.get(seg)
                if out is None:
                    out = lw.op_cache[seg] = make()
            else:
                out = self.cse(key, make, region, free)
            if reload and "ld" not in fresh:
                # a repeated read-back of a stored buffer: one value (the
                # record-time CSE), one more fence, as every ops.load of it
                # is TritonKernel's (the tl.load text its CSE then drops)
                self.place(region, Barrier(buf, index, mask, loc=lw.prog.tick()))
            return out
        if rotated:
            # the frame forwards the producer's own element or nothing: no
            # read map is stated in body coordinates
            raise NotImplementedError(
                f"schedule_tree: {self.leaf.name} reads {name} off its rotated frame"
            )
        value, _, _ = defined
        # a replay's loads run under the predicate in force: its value serves
        # that predicate's lanes only
        key = (name, index, self.pred)
        if key in lw.recomputed:
            return self.forwarded(name, lw.recomputed[key])
        producer, exprs, identity, coords = lw.recompute_exprs(self.leaf, name, index)
        if identity and value is not None:
            # same coordinates on every write atom: the one store's value itself
            lw.recomputed[key] = value
            return self.forwarded(name, value)
        if producer.member.is_reduction:
            raise NotImplementedError(
                f"schedule_tree: {self.leaf.name} reads reduction {name} at other coordinates"
            )
        value = self.replay(producer, exprs, coords)
        lw.recomputed[key] = value
        return self.forwarded(name, value)

    def recomputable(self, name: str) -> str | None:
        """Why a read of `name`, stored by an earlier loop of this kernel,
        must be read back rather than recomputed from its producer; None
        when the recompute is exact: a pointwise producer with a body, no
        random op and no store mode; every buffer it reads a kernel input no
        member writes (its inputs are the same at the read as at the store);
        and a buffer of no lower precision than its value (a bf16 round trip
        through memory rounds; a recompute would not, unless
        emulate_precision_casts rounds the forwarded value as the store
        did)."""
        lw = self.lw
        entry = lw.kernel.read_maps.get((self.leaf.member.name, name))
        if entry is None:
            return f"{self.leaf.name} reads {name} without a proven edge"
        m = entry[0]
        if m.rotations or self.leaf.member.rotations:
            return f"{m.name} or {self.leaf.name} is in a rotated frame"
        if m.is_reduction or m.body is None:
            return f"{m.name} is not a pointwise member with a body"
        if any(m.body.has_op(op) for op in RANDOM_OPS):
            return f"{m.name} draws random numbers"
        if any(mode is not None for mode in m.store_modes.values()):
            return f"{m.name} stores with a mode"
        if m.partition:
            return f"{m.name} stores {name} in pieces"
        ops = {k: n for k, n in m.body.op_counts.items() if k not in RECOMPUTE_FREE_OPS}
        costly = sorted(OrderedSet(ops) - RECOMPUTE_CHEAP_OPS)
        if costly or sum(ops.values()) > RECOMPUTE_MAX_OPS:
            return f"{m.name} has {sum(ops.values())} ops ({', '.join(costly) or 'all cheap'}): a recompute per read is not cheap"
        written = OrderedSet(
            b
            for other in lw.kernel.members
            for b in (*other.write_bufs, *other.mutates.values(), *other.mutates)
        )
        shared = m.read_bufs & written
        if shared:
            return f"{m.name} reads {sorted(shared)}, written in this kernel"
        try:
            dtype = V.graph.get_dtype(name)
        except KeyError:
            return f"{name} has no dtype"
        if (
            dtype in (torch.bfloat16, torch.float16)
            and not config.emulate_precision_casts
        ):
            return f"{name} is {dtype}: the read-back is rounded, a recompute is not"
        return None

    def recompute(self, name: str, index: sympy.Expr) -> Any:
        """The producer of `name` replayed at the read's coordinates (the
        stored value's region is closed: its SSA value is not visible here,
        even at identical coordinates)."""
        producer, exprs, _, coords = self.lw.recompute_exprs(self.leaf, name, index)
        self.lw.prog.recompute_reads |= producer.member.read_bufs
        return self.replay(producer, exprs, coords)

    def replay(
        self, producer: Leaf, exprs: list[sympy.Expr], coords: dict[str, sympy.Expr]
    ) -> Any:
        """Run a pointwise producer's body at other coordinates; its store
        yields the value instead of storing."""
        lw = self.lw
        body = producer.member.body
        if body is None:
            raise AssertionError(f"schedule_tree: {producer.name} has no body")
        self.recomputing += 1
        lw.prog.replays[producer.name] = lw.prog.replays.get(producer.name, 0) + 1
        saved, self.leaf = self.leaf, producer
        # the producer's atoms take the read's coordinates while its body
        # runs: a read it makes of its own producer resolves at them
        saved_coords = lw.coords.get(id(producer))
        lw.coords[id(producer)] = coords
        lw.recompute_value = None
        try:
            body(exprs, [])
        finally:
            self.leaf = saved
            self.recomputing -= 1
            if saved_coords is None:
                del lw.coords[id(producer)]
            else:
                lw.coords[id(producer)] = saved_coords
        value = lw.recompute_value
        if value is None:
            raise NotImplementedError(
                f"schedule_tree: recompute of {producer.name} produced no value"
            )
        return value

    def store(
        self,
        name: str,
        index: sympy.Expr,
        value: Any,
        mode: Any = None,
        reduction: bool = False,
    ) -> None:
        """ops.store: the value is defined for later reads in this region
        chain; a split partial goes to the kernel's workspace slice; a
        replicated member's store is owned by the program at coordinate 0 of
        its replicated atoms; under a recompute nothing is stored."""
        index = self.canon(index)
        if self.recomputing:
            self.lw.recompute_value = value
            return
        if self.folds_sides and reduction and not self.flushing:
            # a partitioned reduction's result is final after the last replay
            self.deferred[name] = (index, value, mode)
            return
        lw = self.lw
        if mode not in (None, "atomic_add"):
            raise NotImplementedError(f"schedule_tree: store mode {mode}")
        if mode != "atomic_add":
            # CSEProxy.store: an atomic add never seeds the store cache (the
            # memory holds the sum, not the value); a later load is a Load
            lw.defs.setdefault(name, []).append((value, index, self.region))
        his = self.leaf.partial_over
        if not his and name in node_cuts(V.graph):
            # a final value stored into the [parts, *ranges] buffer
            why = f"node finish of {name}: the member is not grid-reduced"
            raise NotImplementedError(f"schedule_tree: {why}")
        if his:
            buf, index = self.partial_target(name, index, value, his)
        else:
            buf = lw.param(name, "out")
        lw.note_syms(index)
        # lanes along a dim the value spans but the index does not all write
        # one address: only the lanes inside that dim may
        dims = OrderedSet(self.index_dims(index)) | lw.span_of(value)
        for h in his:
            if lw.prog.chunk_of(h.dim) is not None:
                # the chunk slot is the program's index: no tail
                dims.discard(h.dim)
        owners = []
        if not his and mode is None:
            # a replicated member computes the same value in every program
            # along its replicated atoms: the program at coordinate 0 writes it
            for a in self.leaf.member.replicated:
                idx = self._default(
                    "index_expr", (lw.real.indices[a].sym, torch.int32), {}
                )
                zero = self._default("constant", (0, torch.int32), {})
                owners.append(self._default("eq", (idx, zero), {}))
        mask = self.mask_for([d for d in lw.prog.dims if d in dims], *owners)
        if mask is None:
            # a value spanning a predicated dim its mask does not cover would
            # store garbage lanes (the Emitter trusted this of the IR before)
            for d in lw.span_of(value) - OrderedSet(self.index_dims(index)):
                if lw.real.tails[d.name]:
                    raise NotImplementedError(
                        f"schedule_tree: unmasked store spans {d}"
                    )
        st = Store(
            buf,
            index,
            value,
            mask,
            mode,
            reduction,
            self.in_reduction,
            loc=lw.prog.tick(),
        )
        self.region.stmts.append(st)

    def partial_target(
        self, name: str, index: sympy.Expr, value: Any, his: list[Index]
    ) -> tuple[Param, sympy.Expr]:
        """Where a grid-reduced member's store goes: one slot per grid-reduced
        level, row-major (a chunked grid dim's slot is its chunk, the
        program; a plain one's the slot's own index, one partial per lane
        along it). The member's own [P, cols] buffer when the finalize is a
        graph node (MO2: the one chunked slot replaces the chunk-index digit
        of its address), else a workspace slice [parts, numel] the wrapper
        finalizes (`Partial`), the Store's index the flat slot times numel
        plus the member's own index, so the emitter's generic path spells
        it."""
        lw = self.lw
        ivars = self.leaf.vars[: self.leaf.member.n_iter]
        rtype = lw.rtype_of.get(value)
        if rtype is None:
            # a window member's scale or cast after its reduction (window.py):
            # the partial would hold the scaled value, not the reduction
            raise NotImplementedError(
                "schedule_tree: split partial of a value computed after its reduction"
            )
        if not splittable(rtype):
            raise NotImplementedError(f"schedule_tree: split partial of {rtype}")
        parts_each, slots = [], []
        batch_digits: dict[sympy.Symbol, sympy.Expr] = {}
        lane_dims = OrderedSet(lw.real.indices[a].dim for a in lw.kernel.lane_reduced)
        for h in his:
            chunk = lw.prog.chunk_of(h.dim)
            if chunk is None:
                if h.dim not in lane_dims:
                    # the split spelling's level is its chunked grid dim; a
                    # bare level elsewhere has no slot
                    raise NotImplementedError(
                        f"schedule_tree: partial over unchunked {h.dim}"
                    )
                parts_each.append(h.length)
                slots.append(h.sym)
            else:
                n = V.graph.sizevars.simplify((h.dim.extent + chunk - 1) // chunk)
                part = FloorDiv(lw.real.indices[h.dim.name].sym, chunk)
                # digits of the chunked dim in the member's address are a batch
                # outside its rows. A program is one chunk of one element: the
                # digits are the program's, the slot its chunk within the
                # element, and the wrapper's reduce over the slots is unchanged.
                # The rows of one element are static (realization's check); the
                # batch need not be
                outer = [
                    ix
                    for _, _, ixs in ivars
                    for ix in ixs
                    if ix.dim is h.dim and ix.sym in index.free_symbols
                ]
                if outer and lw.kernel.finalize.get("chunk") != "node":
                    steps = [ix.divisor for ix in outer]
                    each = min(steps) if all(d.is_Integer for d in steps) else None
                    if each is None or each % chunk or any(d % each for d in steps):
                        why = f"{outer} are not digits over whole chunks of {h.dim}"
                        raise NotImplementedError(f"schedule_tree: {why}")
                    for ix in outer:
                        step = sympy.Integer(ix.divisor // chunk)
                        batch_digits[ix.sym] = ModularIndexing(part, step, ix.length)
                    inner = sympy.Integer(each // chunk)
                    parts_each.append(inner)
                    slots.append(ModularIndexing(part, sympy.S.One, inner))
                    continue
                parts_each.append(n)
                slots.append(part)
        if lw.kernel.finalize.get("chunk") == "node":
            if len(his) != 1 or lw.prog.chunk_of(his[0].dim) is None:
                raise NotImplementedError("schedule_tree: node form over lane slots")
            (hi,), (part,) = his, slots
            digits = [ix.sym for _, _, ixs in ivars for ix in ixs if ix.dim is hi.dim]
            return lw.param(name, "out"), index.xreplace(dict.fromkeys(digits, part))
        # a cut var's range is its main piece's; the slice holds every piece
        cut = self.leaf.member.partition
        whole = [(cut[v].cuts[-1] if v in cut else r, ixs) for v, r, ixs in ivars]
        numel = sympy.Mul(*[r for r, ixs in whole if not any(h in ixs for h in his)])
        index = index.xreplace(batch_digits)
        flat = sympy.S.Zero
        for i, slot in enumerate(slots):
            flat = flat + slot * sympy.Mul(*parts_each[i + 1 :])
        out = lw.renames.get(name, name)
        cut_to = node_cuts(V.graph).get(name)
        if cut_to is not None:
            # the partial's own address, into the pair's graph buffer: the
            # second stage is a graph node, so no Partial and no wrapper finalize
            total = V.graph.sizevars.simplify(sympy.Mul(*parts_each))
            buf = lw.param(name, "out")
            held = V.graph.sizevars.simplify(sympy.Mul(*buf.shape[1:]) - numel)
            if out != name or total != cut_to or held != 0:
                why = f"{total} slots of {numel}, cut to {buf.shape}"
                raise NotImplementedError(
                    f"schedule_tree: node finish of {name}: {why}"
                )
            return buf, index + numel * flat
        if out in lw.prog.partials:
            # a later piece's store of the same member
            return lw.prog.partials[out].ws, index + numel * flat
        dtype = V.graph.get_dtype(out)
        ws_dtype = partial_dtype(dtype)
        ws = Param(
            f"{out}_partial", "workspace", ws_dtype, [sympy.Mul(*parts_each), numel]
        )
        lw.prog.params.append(ws)
        renamed = name if name != out else None
        lw.prog.partials[out] = Partial(out, ws, rtype, dtype, renamed)
        return ws, index + numel * flat

    def store_reduction(self, name: str, index: sympy.Expr, value: Any) -> None:
        self.store(name, index, value, reduction=True)

    def reduction(self, dtype: Any, src_dtype: Any, rtype: str, value: Any) -> Any:
        # one reduction per (source dtype, type, value, reduced dims), as
        # TritonKernel's reduction_cache across nodes (the output dtype is not
        # part of its key: torch.max's values and indices nodes share one);
        # counted per call, as CSEProxy.reduction counts num_reduction; a
        # grid-reduced member's reduction is a partial accumulate there
        # (the planner's converted node), not a reduction
        if rtype != (emitted := or_of_bool_sum(rtype, src_dtype, dtype)):
            out = self.reduction(dtype, src_dtype, emitted, value)
            # a wrapper finalize of its partials stays torch's own sum
            self.lw.rtype_of[out] = rtype
            return out
        if self.folds_sides and not self.nested:
            return self._partitioned_reduction(dtype, src_dtype, rtype, value)
        if not self.leaf.partial_over:
            self.lw.prog.n_reductions += 1
        elif not isinstance(dtype, (tuple, list)):
            # a partial is stored in its workspace's dtype (the accumulator's:
            # fp32 for a half output) and cast to the output's by the
            # finalize, once; the same rule as partial_target's
            dtype = partial_dtype(dtype)
        key = ("reduction", tuple(self.leaf.reduced), rtype, src_dtype, value)
        out = self.cse(key, lambda: self._reduction(dtype, src_dtype, rtype, value))
        # a result carried across a loop is defined after it: the member
        # continues in the region that defines it (cache hit or miss alike)
        first = out[0] if isinstance(out, tuple) else out
        self.region = self.lw.region_of.get(first, self.region)
        return out

    def _partitioned_reduction(
        self, dtype: Any, src_dtype: Any, rtype: str, value: Any
    ) -> Any:
        """A partitioned member's reduction: the main replay reduces its piece
        (an argreduce keeps its (value, index) pair), each side replay folds
        the piece's value onto the running result with the rtype's combine;
        the body sees the kind's components either way."""
        from ..codegen.triton import _argreduce_kind, ARG_REDUCTION_TYPES

        arg = rtype in ARG_REDUCTION_TYPES
        kind = _argreduce_kind(rtype) if arg else None
        pair_rtype = (
            ("argmax_with_value" if rtype.startswith("argmax") else "argmin_with_value")
            if arg
            else rtype
        )

        def select(res: Any) -> Any:
            if not arg:
                return res
            val, idx = res
            if kind is None:
                raise AssertionError(f"schedule_tree: {rtype} is not an argreduce")
            return {"index": idx, "value": val, "value_and_index": (val, idx)}[kind]

        if self.piece is None:
            if not self.leaf.partial_over:
                self.lw.prog.n_reductions += 1
            acc_dtype = (
                (_acc_upcast(src_dtype), self.lw.real.index_dtype) if arg else dtype
            )
            key = ("reduction", tuple(self.leaf.reduced), pair_rtype, src_dtype, value)
            # _reduction's two-pass fallbacks (a persistent online softmax or
            # welford) reduce through self.reduction: those are its own
            self.nested += 1
            try:
                res = self.cse(
                    key,
                    lambda: self._reduction(acc_dtype, src_dtype, pair_rtype, value),
                )
            finally:
                self.nested -= 1
            first = res[0] if isinstance(res, tuple) else res
            self.region = self.lw.region_of.get(first, self.region)
            self.folds.append(res)
            return select(res)
        n, self.calls = self.calls, self.calls + 1
        if n >= len(self.folds):
            raise AssertionError(f"partition: replay reduction {n} has no main result")
        acc = self.folds[n]
        vals: tuple[Any, ...] = (value,) if not isinstance(value, tuple) else value
        fold_rtype = pair_rtype
        if arg:
            lane_dtype = self.lw.real.index_dtype
            m = self.leaf.member
            flat = sympy.S.Zero
            for sym, v in zip(self.leaf.syms[m.n_iter :], m.reduce_vars):
                flat = flat * m.ranges[v] + self.leaf.subs[sym]
            lane = self._default("index_expr", (flat, lane_dtype), {})
            vals = (value, lane)
        elif rtype == "welford_reduce":
            # one sample folds as the triple (mean, m2, weight) = (v, 0, 1)
            fold_rtype = "welford_combine"
            zero = self._default("constant", (0.0, torch.float32), {})
            one = self._default("constant", (1.0, torch.float32), {})
            vals = (self._default("to_dtype", (value, torch.float32), {}), zero, one)
        accs = acc if isinstance(acc, tuple) else (acc,)

        def make() -> Any:
            outs = tuple(self.lw.prog.value() for _ in accs)
            span: OrderedSet[Dim] = OrderedSet()
            for x in accs + vals:
                span |= self.lw.span_of(x)
            for o, a in zip(outs, accs):
                self.lw.define(o, span, a.dtype, self.region)
            self.region.stmts.append(
                Fold(fold_rtype, _one(accs), _one(vals), _one(outs), None)
            )
            return outs if isinstance(acc, tuple) else outs[0]

        res = self.cse(("fold", fold_rtype, accs, vals), make)
        if isinstance(acc, tuple) != isinstance(res, tuple):
            raise AssertionError(
                f"partition fold of {self.leaf.name}: acc {acc!r} res {res!r}"
            )
        self.folds[n] = res
        return select(res)

    def _reduction(self, dtype: Any, src_dtype: Any, rtype: str, value: Any) -> Any:
        """Splat ; Loop { Fold } ; Reduce per reduced level (the tile axes
        at once, then each loop, innermost first). Tuple rtypes carry one
        Value per component; an argreduce carries (value, lane index) and
        outputs the component(s) its kind names, so its inner levels use the
        `_with_value` form."""
        from ..codegen.triton import (
            _argreduce_kind,
            ARG_REDUCTION_TYPES,
            PLAIN_REDUCTION_TYPES,
        )

        prog, reduced, rt = self.lw.prog, self.leaf.reduced, RTYPES[rtype]
        tile = [d for d in reduced if d not in self.lw.looped]  # a chunk: a tile
        seq = [lp for lp in reversed(self.region.loops) if lp.dim in reduced]
        vals = value if isinstance(value, tuple) else (value,)
        if not seq and rtype == "online_softmax_reduce" and len(vals) == 1:
            # all rows are in registers: TritonKernel's two-pass fallback
            vmax = self.reduction(dtype, src_dtype, "fmax", value)
            shift = vmax
            if self.partitioned:
                # the side pieces fold onto (max, sum): a piece with every
                # element -inf is (-inf, 0), not the nan of -inf - -inf
                ninf = self._default("constant", (float("-inf"), dtype), {})
                zero = self._default("constant", (0.0, dtype), {})
                empty = self._default("eq", (vmax, ninf), {})
                shift = self._default("where", (empty, zero, vmax), {})
            exp = self._default("exp", (self._default("sub", (value, shift), {}),), {})
            return vmax, self.reduction(dtype, src_dtype, "sum", exp)
        if not seq and rtype == "welford_reduce":
            # all rows are in registers: TritonKernel's welford_reduce_fallback
            total = self.reduction(dtype, dtype, "sum", value)
            numel = sympy.Mul(*[d.extent for d in reduced])
            rnumel = self._default("index_expr", (numel, dtype), {})
            mean = self._default("truediv", (total, rnumel), {})
            dx = self._default("sub", (value, mean), {})
            m2 = self.reduction(dtype, dtype, "sum", self._default("mul", (dx, dx), {}))
            return mean, m2, rnumel
        arg = rtype in ARG_REDUCTION_TYPES
        # TritonKernel.reduction's scalar_loop / scalar_online_softmax: under
        # use_scalar_accumulators a plain reduction, or an online softmax of a
        # row tile (not of split partials), carries per step. Its argreduce
        # (scalar_argreduce) reduces the chunk with the two-pass first-index
        # helper, which the chunk Reduce's rtype does not name: declined.
        eligible = seq and (
            rtype in PLAIN_REDUCTION_TYPES
            or arg
            or (rtype == "online_softmax_reduce" and len(vals) == 1)
        )
        prog.scalar_eligible |= bool(eligible)
        order = self.sum_order(rtype, src_dtype, bool(seq))
        # a chunked grid loop always carries per step (the planner's
        # accum += tl.sum(v, 0)); a seq loop under use_scalar_accumulators;
        # an ordered sum's loop (each step is one chunk of its order, the
        # carry its left fold across chunks: TritonKernel's strict loop)
        per_step = eligible and (
            self.lw.real.inductor.scalar_accumulators
            or any(prog.chunk_of(lp.dim) is not None for lp in seq)
            or order is not None
        )
        if per_step and arg:
            raise NotImplementedError("schedule_tree: per-step carry of an argreduce")
        # a level is a list of dims (a whole-tile Reduce over them) or a Loop
        # (a carry across it); per step, the loop's own dim is reduced as a
        # chunk inside its body first, so the carry does not span it
        levels: list[Any] = [tile] if tile else []
        for lp in seq:
            levels += [[lp.dim], lp] if per_step else [lp]
        joined: list[Dim] = []
        if rtype == "welford_reduce" and len(levels) > 1:
            # TritonKernel's _welford_loop: one running triple per lane over
            # every reduced dim, the tile's and the loop's, folded across the
            # loop and combined once after it (no per-tile reduce first)
            if len(seq) != 1:
                raise NotImplementedError("schedule_tree: welford across several loops")
            levels, joined = [seq[0]], tile
        if per_step and rtype == "online_softmax_reduce":
            # each lane's partial is (x, 1): the step's (max, sum) is the
            # pair's reduce, masked to the identity (-inf, 0)
            vals = (value, 1.0)
        if arg:
            idx_dtype = self.lw.real.index_dtype
            if len(vals) == 2:  # lowering.py's logical index (several reduced vars)
                value, lane = vals
                lane = self._default("to_dtype", (lane, idx_dtype), {})
            else:
                # the node's flattened reduction position: Inductor's physical
                # `rindex` once its reduce vars are flattened in order
                (value,) = vals
                m = self.leaf.member
                flat = sympy.S.Zero
                for e, v in zip(self.leaf.exprs()[m.n_iter :], m.reduce_vars):
                    flat = flat * m.ranges[v] + e
                lane = self._default("index_expr", (flat, idx_dtype), {})
            vals, acc = (value, lane), _acc_upcast(src_dtype)
            kinds = {
                "index": (idx_dtype,),
                "value": (acc,),
                "value_and_index": (acc, idx_dtype),
            }
            out_dtypes, mid_dtypes = kinds[_argreduce_kind(rtype)], (acc, idx_dtype)
            mid_rtype = (
                "argmax_with_value"
                if rtype.startswith("argmax")
                else "argmin_with_value"
            )
        elif rt.arity > 1:
            mid_rtype, mid_dtypes = rtype, ()
            out_dtypes = (
                tuple(dtype)
                if isinstance(dtype, (tuple, list))
                else (dtype,) * rt.arity
            )
        else:
            out_dtypes = (dtype,)
            mid_rtype, mid_dtypes = rtype, ()
        done: list[Dim] = []
        axes: OrderedSet[Dim] = OrderedSet()
        for level in levels:
            axes.update(level if isinstance(level, list) else [level.dim])
        for i, level in enumerate(levels):
            last = i == len(levels) - 1
            lrt = rtype if last or not arg else mid_rtype
            ldt = out_dtypes if last or not arg else mid_dtypes
            if isinstance(level, list):
                # as TritonKernel.reduction: the mask of every dim the member
                # iterates (the grid's too) and the load predicate keep the lanes
                # outside its range at the identity; a lane index stays unmasked
                mine = OrderedSet(
                    ix.dim for _, _, slots in self.leaf.vars for ix in slots
                )
                if any(prog.chunk_of(d) is not None for d in level):
                    # the chunk of a chunked grid loop: only its own lanes
                    # take the identity (lanes of the other dims are never
                    # stored); the planner's tl.where(xmask, v, identity)
                    mine = OrderedSet(level)
                mask = self.mask_for([d for d in prog.dims if d in mine], self.pred)
                if mask is None and any(self.lw.is_loop(d) for d in level):
                    # TritonKernel spells a scalar `1.0` lane weight into
                    # online_softmax_reduce here; a Reduce input is a Value
                    raise NotImplementedError(
                        "schedule_tree: per-step carry without a step mask"
                    )
                default = ir.Reduction.default_value(rtype, src_dtype)
                idents: tuple[Any, ...] = (
                    tuple(default) if isinstance(default, (tuple, list)) else (default,)
                )
                masked = []
                for v, c in zip(vals, idents):
                    if isinstance(v, Value):
                        masked.append(self.identity_outside(mask, src_dtype, v, c))
                        continue
                    # a literal lane weight: a tile at the value's shape and
                    # dtype (TritonKernel's where_cond("1.0", "0.0") claims
                    # value.shape), its identity spelled as the same literal kind
                    w = self.identity_outside(mask, src_dtype, v, type(v)(c))
                    wspan = OrderedSet(self.lw.span_of(vals[0]))
                    self.lw.define(
                        w, wspan, _acc_upcast(src_dtype), self.lw.region_of[w]
                    )
                    masked.append(w)
                vals = tuple(masked) + tuple(vals[len(idents) :])
                outs = tuple(prog.value() for _ in ldt)
                red = Reduce(lrt, _one(vals), level, _one(outs))
                if order is not None:
                    # the identity leads the one chunk of a held tile; a
                    # loop's carry starts from it
                    red.order = dataclasses.replace(order, lead=order.lead and last)
                    if any(prog.chunk_of(d) is not None for d in level):
                        # a step of a chunked grid loop holds `step` rows of
                        # the program's chunk: the tree inside the step here,
                        # the tree across the steps the carry's (fold_across)
                        step = self.lw.real.inductor.ordered_step
                        if step is None or order.chunk % step:
                            raise NotImplementedError(
                                f"schedule_tree: {order} across a chunked grid loop of step {step}"
                            )
                        red.order = dataclasses.replace(order, chunk=step, lead=False)
                self.region.stmts.append(red)
                left: OrderedSet[Dim] = OrderedSet()
                for v in vals:
                    left |= self.lw.span_of(v)
                left -= OrderedSet(level)
                for o, dt in zip(outs, ldt):
                    self.lw.define(o, left, dt, self.region)
                vals = outs
                done.extend(level)
            else:
                across = None
                if order is not None and prog.chunk_of(level.dim) is not None:
                    across = dataclasses.replace(order, lead=False)
                vals = self.fold_across(
                    level, lrt, src_dtype, ldt, vals, done, axes, joined, across
                )
                done.append(level.dim)
                done.extend(joined)
        for o in vals:
            self.lw.rtype_of[o] = rtype
        return _one(vals)

    def sum_order(self, rtype: str, src_dtype: Any, looped: bool) -> PairTree | None:
        """The order the member's reduction node promises, None when it
        promises none. The node carries it: ir.Reduction.strict_reduction_rblock
        (config.numerics strict_reduction / strict) is the chunk of eager's
        inner-tree sum for this range, and a multirow node (its range padded
        to the chunk in its own body) has no leading identity. The adds of an
        fp32 / fp64 sum over one dim are spelled (triton_emit.pair_tree). Any
        other ordered reduction (a prod, a small float, the one-lane chunk of
        a split's final stage) keeps TritonKernel.reduce_tile's text in one
        tile, as before. reduce_tile names the order only in a kernel with one
        reduce prefix (InductorPlan.strict_rblock), so in any other kernel, or
        in a loop (no per-step carry here), the order would be dropped: declined."""
        snode = self.leaf.member.snode
        data = getattr(getattr(snode, "node", None), "data", None)
        chunk = data.strict_reduction_rblock if isinstance(data, ir.Reduction) else None
        if chunk is None:
            return None
        spelled = (
            rtype == "sum"
            and chunk > 1
            and src_dtype in (torch.float32, torch.float64)
            and len(self.leaf.reduced) == 1
            and not self.partitioned
        )
        if spelled:
            return PairTree(int(chunk), not data.strict_reduction_multirow)
        if looped or self.lw.real.inductor.strict_rblock is None:
            where = "in a loop" if looped else "in a kernel that pins no strict block"
            raise NotImplementedError(
                f"schedule_tree: ordered {rtype} (chunk {chunk}) of {src_dtype} over {self.leaf.reduced} {where}"
            )
        return None

    def along_axis(self, name: str) -> Dim:
        """The one tile dim an ops.scan / ops.sort runs along: the member's
        reduce dims must be a single persistent block (TritonKernel scans it
        in one tl.associative_scan; across a loop it carries the running
        total per step, the per-step carry the tree declines; sort is
        persistent-only in Inductor) and no ops.masked predicate may be in
        force (TritonKernel asserts)."""
        reduced = self.leaf.reduced
        if self.pred is not None:
            raise NotImplementedError(f"schedule_tree: ops.{name} under ops.masked")
        if any(self.lw.is_loop(d) for d in reduced):
            if name != "scan":
                raise NotImplementedError(
                    f"schedule_tree: ops.{name} across {reduced} (Inductor: persistent only)"
                )
            if len(reduced) != 1:
                # Inductor's 2-D reduction tiling flattens its trees into one
                # scanned axis; no looped kernel of that shape to match yet
                raise NotImplementedError(
                    f"schedule_tree: ops.scan across {len(reduced)} loop dims {reduced}"
                )
            if not any(l.dim is reduced[0] for l in self.region.loops):
                raise NotImplementedError(
                    f"schedule_tree: ops.scan along {reduced[0]} outside its loop"
                )
            return reduced[0]
        if len(reduced) != 1:
            raise NotImplementedError(
                f"schedule_tree: ops.{name} over {len(reduced)} tile dims {reduced}"
            )
        return reduced[0]

    def along(self, stmt: Any, outs: tuple[Value, ...], dtypes: Any) -> Any:
        """Record an along-axis statement: its results are the dense tile
        (TritonKernel broadcasts the operands to dense_size and the results
        carry every range-tree mask), typed by the op's dtypes. A looped dim
        the statement sits outside of is not part of its tile (a one-program
        reduce-then-cumsum scans after the reduction's loop closed: its
        result spanning the loop's dim took that loop's mask on the store)."""
        prog = self.lw.prog
        self.region.stmts.append(stmt)
        dense = OrderedSet(
            d
            for d in prog.dims
            if d in self.lw.vector
            and (not self.lw.is_loop(d) or any(d is l.dim for l in self.region.loops))
        )
        for o, dt in zip(outs, dtypes):
            self.lw.define(o, dense, dt, self.region)
        return _one(outs)

    def scan(self, dtypes: Any, combine_fn: Any, vals: Any) -> Any:
        """ops.scan: an inclusive scan along the reduce dim with a named
        combine (the rtype whose table combine traces as `combine_fn` does;
        no callable reaches the IR). One Scan per (combine, operands) in the
        region chain, as TritonKernel's cse_multiple keys the scan line."""
        axis = self.along_axis("scan")
        # a looped scan's carry takes the block's last lane along the
        # innermost tensor axis (TritonKernel.scan_last_lane, dim=-1); a
        # generalized layout may loop the scanned dim beside a lane tree
        # (S5's one-program reduce-then-cumsum: the lane is the reduced
        # columns, the scanned rows loop beside it)
        from .realization import tensor_axes

        axes = tensor_axes(self.lw.real)
        last = max((a for a in axes.values() if a is not None), default=None)
        if self.lw.is_loop(axis) and axes.get(axis.name) != last:
            raise NotImplementedError(
                f"schedule_tree: looped scan along {axis.name}, not the kernel's last axis"
            )
        vals = tuple(vals)
        rtype = scan_rtype(combine_fn, len(vals))
        if rtype is None:
            raise NotImplementedError(
                f"schedule_tree: ops.scan combine {trace_combine(combine_fn, len(vals))[1]}"
            )
        # Inductor keys the scan line over the `.to(dtype)`'d operands
        key = ("scan", axis, rtype, vals, tuple(dtypes))

        def make() -> Any:
            outs = tuple(self.lw.prog.value() for _ in vals)
            stmt = Scan(rtype, _one(vals), axis, _one(outs))
            partial = self.along(stmt, outs, dtypes)
            if not self.lw.is_loop(axis):
                return partial
            return self.looped_scan(axis, rtype, outs, dtypes)

        out = self.cse(key, make)
        return out if isinstance(out, tuple) else (out,)

    def looped_scan(
        self, axis: Dim, rtype: str, partials: tuple[Value, ...], dtypes: Any
    ) -> Any:
        """TritonKernel.scan's running total across the loop over `axis`: a
        carry per component (init nan / 0, not the identity), the block's
        partial scan combined with it for the step's result and its last
        lane for the next carry, both selected on Step (the first step takes
        the partials as they are). The combine is the rtype's single op."""
        from ..codegen.triton import upcast_compute_type

        lw, prog = self.lw, self.lw.prog
        if len(partials) != 1:
            raise NotImplementedError("schedule_tree: looped scan of a tuple combine")
        fn = ir.REDUCTION_COMBINE_FN[rtype]
        ops_ = trace_combine(lambda a, b: tuple(fn(x, y) for x, y in zip(a, b)), 1)[1]
        if len(ops_) != 1:
            raise NotImplementedError(f"schedule_tree: looped scan combine {rtype}")
        op = ops_[0][0]
        lp = next(l for l in self.region.loops if l.dim is axis)
        body = next(r for r in self.region.chain() if r.loop is lp)
        acc_dtypes = tuple(upcast_compute_type(dt) for dt in dtypes)
        idents = tuple(float("nan") if dt.is_floating_point else 0 for dt in acc_dtypes)
        dims = [
            d
            for d in prog.dims
            if d in lw.vector
            and d is not axis
            and (not lw.is_loop(d) or any(d is l.dim for l in body.loops))
        ]
        accs, finish = self.open_carry(lp, body, dims, idents, acc_dtypes, scan=True)
        (partial,), (acc,) = partials, accs
        dense = OrderedSet(d for d in prog.dims if d in lw.vector)
        last = lw.define(
            prog.value(), dense - OrderedSet([axis]), acc_dtypes[0], self.region
        )
        self.region.stmts.append(LastLane(partial, axis, last))
        first = lw.define(prog.value(), OrderedSet(), torch.bool, self.region)
        self.region.stmts.append(Step(axis, first))
        acc_next = self._default(op, (acc, last), {})
        full = self._default(op, (acc, partial), {})
        result = self._default("where", (first, full, partial), {})
        carry = self._default("where", (first, acc_next, last), {})
        finish((carry,))
        return result

    def open_carry(
        self,
        lp: Loop,
        body: Region,
        dims: list[Dim],
        idents: tuple[Any, ...],
        dtypes: tuple[Any, ...],
        scan: bool = False,
    ) -> tuple[tuple[Value, ...], Any]:
        """A carry slot of `lp` per component: the identity Splat over `dims`
        ahead of the loop, the iter args typed in the body, the results typed
        in the parent; returns the iter args and `finish(yields)`, which
        extends the yields and types the results after the yields' span.
        No region change: the caller records where it stands."""
        prog = self.lw.prog
        parent = body.parent
        if parent is None:
            raise AssertionError("a loop body has a parent region")
        n = len(dtypes)
        inits, accs, ress = (tuple(prog.value() for _ in range(n)) for _ in range(3))
        parent.before(body, Splat(_one(idents), dims, _one(inits), scan=scan))
        lp.iter_args.extend(accs)
        lp.inits.extend(inits)
        lp.results.extend(ress)
        for init, acc, dt in zip(inits, accs, dtypes):
            self.lw.define(init, OrderedSet(dims), dt, parent)
            self.lw.define(acc, OrderedSet(dims), dt, body)

        def finish(outs: tuple[Value, ...]) -> tuple[Value, ...]:
            lp.yields.extend(outs)
            for out, res, dt in zip(outs, ress, dtypes):
                self.lw.define(res, self.lw.span_of(out), dt, parent)
            return ress

        return accs, finish

    def sort(self, dtypes: Any, vals: Any, stable: bool, descending: bool) -> Any:
        """ops.sort: (keys, indices) sorted along the reduce dim."""
        axis = self.along_axis("sort")
        vals = tuple(vals)
        if len(vals) != 2:
            raise NotImplementedError(f"schedule_tree: ops.sort of {len(vals)} values")
        key = ("sort", axis, vals, stable, descending)

        def make() -> Any:
            outs = (self.lw.prog.value(), self.lw.prog.value())
            stmt = Sort(vals, axis, outs, stable, descending)
            return self.along(stmt, outs, dtypes)

        return self.cse(key, make)

    def identity_outside(self, mask: Any, dtype: Any, value: Any, identity: Any) -> Any:
        """where(mask, value, identity) as TritonKernel.reduction spells it;
        the source dtype rides along for the identity's integer width."""
        if mask is None:
            return value
        args = (mask, value, identity)
        return self.lw.op(self.region, "where", args, {"identity_dtype": dtype})

    def fold_across(
        self,
        lp: Loop,
        rtype: str,
        src_dtype: Any,
        out_dtypes: tuple[Any, ...],
        vals: tuple[Any, ...],
        done: list[Dim],
        axes: OrderedSet[Dim],
        joined: list[Dim] | None = None,
        order: PairTree | None = None,
    ) -> tuple[Any, ...]:
        """Accumulate `vals` across `lp` as explicit iter args, one per carried
        component: identity splats before the loop over the dims the values
        still span (not the `done` dims they were already reduced over) and a
        Fold in the body yielded back. The carry spans the grid dims, the
        values' dims, the reduction's own `axes` and the loops it sits in: a
        sibling nest's tile is a size-1 axis of it, not a factor of every
        step's work. A carry spanning the loop dim is
        tail-guarded (the Fold is masked) and reduced over the loop axis after
        the loop, together with the `joined` tile dims (welford: one combine
        over every reduced lane); one that does not (the loop dim is `done`:
        a per-step chunk was reduced in the body) is unmasked and final.
        Recording continues in the loop's parent region."""
        from ..codegen.triton import ARG_REDUCTION_TYPES

        prog, rt = self.lw.prog, RTYPES[rtype]
        if rtype in ARG_REDUCTION_TYPES:
            accd = (_acc_upcast(src_dtype), self.lw.real.index_dtype)
            ident = ir.Reduction.default_accumulator(rtype, src_dtype)
            idents: tuple[Any, ...] = (ident, torch.iinfo(accd[1]).max)
        elif rt.arity > 1:
            accd = tuple(rt.acc_dtypes(src_dtype))
            idents = tuple(ir.Reduction.default_accumulator(rtype, accd[0]))
        else:
            dtype = out_dtypes[0]
            # TritonKernel.splat: the accumulator's type (upcast_acc_dtype,
            # int32 for a narrow signed int) holds the source's identity
            accd = (_acc_upcast(dtype),)
            idents = (ir.Reduction.default_accumulator(rtype, dtype),)
        n = len(accd)
        body = next(r for r in self.region.chain() if r.loop is lp)
        inside = body.loops
        vspan: OrderedSet[Dim] = OrderedSet()
        for v in vals:
            vspan |= self.lw.span_of(v)
        grid = prog.grid_dims
        dims = [
            d
            for d in prog.dims
            if d in self.lw.vector
            and not any(d is x for x in done)
            and (
                d in grid
                or (not self.lw.is_loop(d) and (d in vspan or d in axes))
                or any(d is l.dim for l in inside)
            )
        ]
        # a value spanning a loop nested inside this carry's loop, over a dim
        # the fold does not reduce, has no slot in the carry (the carry would
        # need that dim's whole extent as an axis; the loop steps through it
        # in chunks): the member needs that level as a tile, and this shape
        # declines (a 5-D broadcast into a carry without the dim otherwise)
        stray = [
            d
            for d in vspan
            if self.lw.is_loop(d)
            and not any(d is x for x in dims)
            and not any(d is x for x in done)
            and d not in axes
        ]
        if stray:
            raise NotImplementedError(
                f"schedule_tree: a carry across {lp.dim.name} of a value spanning the nested loop {stray[0].name} it does not reduce (that level must be a tile for this member)"
            )
        carried = any(d is lp.dim for d in dims)
        # lanes outside the mask keep the accumulator (TritonKernel's
        # `acc = where(mask, acc + v, acc)`; bit-exact with it under fp fusion)
        mask = self.mask_for(dims) if carried else None
        parent = body.parent
        if parent is None:
            raise AssertionError("a loop body has a parent region")
        accs, finish = self.open_carry(lp, body, dims, idents, accd)
        outs = tuple(prog.value() for _ in range(n))
        reds = tuple(prog.value() for _ in out_dtypes)
        fold = Fold(rtype, _one(accs), _one(vals), _one(outs), mask, order=order)
        if order is not None and (carried or n != 1):
            raise NotImplementedError(f"schedule_tree: {order} across {lp.dim.name}")
        self.region.stmts.append(fold)
        span = self.lw.span
        vspan = vspan | self.lw.span_of(mask)
        for out, dt in zip(outs, accd):
            self.lw.define(out, OrderedSet(dims) | vspan, dt, body)
        ress = finish(outs)
        self.region = parent
        if not carried:
            return ress
        reduced = [lp.dim, *(joined or [])]
        for red, dt in zip(reds, out_dtypes):
            self.lw.define(red, span[ress[0]] - OrderedSet(reduced), dt, parent)
        parent.stmts.append(Reduce(rtype, _one(ress), reduced, _one(reds)))
        return reds


def _one(t: tuple[Any, ...]) -> Any:
    """A 1-tuple as the scalar statement field, a longer one as is."""
    return t[0] if len(t) == 1 else t


class _Trace(DefaultHandler):
    def __init__(self) -> None:
        self.ops: list[Any] = []

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        self.ops.append((name, args, tuple(sorted(kwargs.items()))))
        return f"t{len(self.ops)}"


def trace_combine(fn: Any, arity: int) -> tuple[Any, list[Any]]:
    """The ops a scan combine calls over symbolic operands (what
    TritonKernel._lift_helper spells into the helper), and its outputs."""
    t = _Trace()
    a = tuple(f"a{i}" for i in range(arity))
    b = tuple(f"b{i}" for i in range(arity))
    with V.set_ops_handler(t):
        out = fn(a, b)
    # unwrapped: an OpsValue's `==` is an ops.eq on the active handler
    return tuple(getattr(o, "value", o) for o in out), t.ops


def scan_rtype(combine_fn: Any, arity: int) -> str | None:
    """The rtype whose combine `combine_fn` is: the first in RTYPES whose
    REDUCTION_COMBINE_FN traces to the same ops (cumsum's `ops.add` is
    `sum`'s, cumprod's `ops.mul` is `prod`'s); None names no rtype. RTYPES
    order decides a tie: `sum` and `dot` both trace to `add`, `sum` first."""
    want = trace_combine(combine_fn, arity)
    for name, rt in RTYPES.items():
        fn = ir.REDUCTION_COMBINE_FN.get(name)
        if fn is None or rt.arity != arity:
            continue
        if (
            trace_combine(lambda a, b: tuple(fn(x, y) for x, y in zip(a, b)), arity)
            == want
        ):
            return name
    return None


def l2_cache_bytes() -> int:
    """The device's L2 in bytes (the threshold of the streaming-store hint);
    50 MB when the device does not say."""
    try:
        props = torch.cuda.get_device_properties(V.graph.get_current_device_or_throw())
        return int(getattr(props, "L2_cache_size", 0)) or 50 * 2**20
    except Exception:
        return 50 * 2**20


class Lowering:
    """One tree walk: seq atoms open Loops, tile atoms add tensor axes, every
    member body runs once under _Recorder with its vars expressed in the dims."""

    def __init__(
        self,
        name: str,
        kernel: Kernel,
        real: Realization,
        renames: dict[str, str] | None = None,
        recompute_reloads: bool = False,
    ) -> None:
        self.kernel = kernel
        self.real = real
        self.renames = dict(renames or {})
        # a read of a buffer an earlier loop stored is recomputed from its
        # pointwise producer instead of read back, where that is exact
        # (_Recorder.recomputable); the store then has no reader in the kernel
        self.recompute_reloads = recompute_reloads
        # buffer -> its stores, (value, store index, region stored in), in
        # order: a partitioned member stores one piece per replay, and a
        # read of the buffer resolves to the store at its own index, never
        # to the last store (the sink backward's masked fill read the sink
        # column's value for the whole row)
        self.defs: dict[str, list[tuple[Any, sympy.Expr, Region]]] = {}
        self.region_of: dict[Any, Region] = {}  # Value -> region defining it
        self.span: dict[Any, OrderedSet[Dim]] = {}  # dims a Value varies along
        # dims whose range-tree masks a Value carries (TritonKernel's
        # mask_vars): a load's own mask, an op's operands' lanes
        self.lanes: dict[Any, OrderedSet[Dim]] = {}
        # loop axes a Value's block is broadcast over without varying along
        # them: an index_expr under a load mask is spelled over every open
        # loop (TritonKernel.indexing's need_dense), and so is what is
        # computed from it or loaded under it
        self.dense: dict[Any, OrderedSet[Dim]] = {}
        self.rtype_of: dict[Any, str] = {}  # reduction result -> its rtype
        # index expressions and constants by Value, for a partition's
        # predicate folding (only a partitioned member's replays read it)
        self.expr_of: dict[Any, Any] = {}
        self.recomputed: dict[tuple[str, sympy.Expr, Any], Any] = {}
        self.recompute_value: Any = None
        # a leaf under recompute (by id): its atoms' values at the read's coordinates
        self.coords: dict[int, dict[str, sympy.Expr]] = {}
        self.leaves: dict[str | tuple[str, Piece], Leaf] = {}
        self.params: dict[str, Param] = {}
        self.syms: OrderedSet[sympy.Symbol] = OrderedSet()
        self.dim_mask: dict[Dim, Any] = {}  # per dim: its tail predicate, or None
        # a load's value -> its statement: the masked direct-path check reads it
        # (the Load may sit outside the Masked body: hoisted, or a CSE hit)
        self.load_stmt: dict[Any, Load] = {}
        # loads and reductions: (region, key) -> Value, visible from the region
        # and the regions nested in it (a load issued outside a loop stays
        # valid after it, Inductor's outside_loop_vars)
        self.cache: dict[tuple[Any, ...], Any] = {}
        # ops: (region, segment, key) -> Value; a region is cut into segments
        # at each Loop and an op made in segment k is visible in segment k and
        # the loops nested in it only (Inductor invalidates every other CSE
        # entry when a loop closes)
        self.op_cache: dict[tuple[Any, ...], Any] = {}
        # the dims that are tensor axes (not a scalar grid dim): what a
        # Value's `dims` may name
        self.vector = OrderedSet(
            d for d in real.dims if tensor_axes(real)[d.name] is not None
        )
        self.merged: dict[tuple[str, Any, Any], Index] = {}  # chunked_slots
        self.slot_subs: dict[sympy.Symbol, sympy.Expr] = {}  # whole-dim slot -> chain
        # a ragged chunked grid dim (the chunk does not divide it): its
        # within-chunk digit -> (the digit in the dim's entry and the chunk
        # digit, the chunk digit). The chunk digit never wraps, so
        # chunk * i_hi + i_lo is the entry itself (canon_index)
        self.ragged_digits: dict[sympy.Symbol, tuple[sympy.Expr, sympy.Symbol]] = {}
        self.index_of: dict[Any, Any] = {}  # an index_expr's Value -> its index
        # a predicate that is a chunked grid dim's own tail (i_d < extent)
        self.tail_of: dict[Any, Dim] = {}
        # a chunked grid dim's chunk and within-chunk slots are the program's
        # and its loop's (Inductor's RSPLIT_SIZE / XBLOCK), not index entries
        chunked = [g.dim for g in real.grid if g.chunk is not None]
        indices = [
            ix
            for ix in real.indices.values()
            if ix.dim not in chunked or ix.length == ix.dim.extent
        ]
        # the launch and "d is looped" are the realizer's decisions, copied;
        # the body says the same once it exists (Program.loop_dims, run)
        self.prog = Program(name, real.dims, indices=indices, grid=real.grid)
        self.looped = real.looped

    def define(
        self,
        v: Value,
        span: OrderedSet[Dim],
        dtype: Any,
        region: Region,
        lanes: OrderedSet[Dim] | None = None,
    ) -> Value:
        """Type a Value: the dims it varies along (`span`, scalar grid dims
        included), its tile axes (`dims`), dtype, defining region, and the
        dims whose masks it carries (`lanes`, its span unless given)."""
        self.span[v] = span
        self.lanes[v] = span if lanes is None else lanes
        v.dims, v.dtype = self.ordered(span), dtype
        self.region_of[v] = region
        return v

    def is_loop(self, d: Dim) -> bool:
        return self.prog.is_loop(d, self.looped)

    def span_of(self, v: Any) -> OrderedSet[Dim]:
        return self.span.get(v, OrderedSet()) if v is not None else OrderedSet()

    def dense_of(self, *operands: Any) -> OrderedSet[Dim]:
        out: OrderedSet[Dim] = OrderedSet()
        for a in operands:
            gathered = isinstance(a, sympy.Expr)
            for v in map(self.prog.indirect.get, a.free_symbols) if gathered else [a]:
                out |= self.dense.get(v, OrderedSet())
        return out

    def lanes_of(self, index: sympy.Expr) -> list[Dim]:
        """TritonKernel.indexing's masks of an address it does not broadcast:
        the range trees of its own index symbols and the masks the values it
        gathers through carry (a gathered index loaded under a predicate
        spans the predicate's dims as data and carries none of their masks;
        one loaded along a per-program grid dim carries that dim's mask and
        has no tile axis for it), in program dim order."""
        lanes = OrderedSet(self.prog.index_dims(index, indirect=False))
        for sym in index.free_symbols:
            v = self.prog.indirect.get(sym)
            if v is not None:
                lanes |= self.lanes[v]
        return [d for d in self.prog.dims if d in lanes]

    def ordered(self, span: OrderedSet[Dim]) -> tuple[Dim, ...]:
        """A span as a Value's dims: the tile axes it varies along, in program
        dim order; a per-program scalar dim (no axis) is implicit."""
        return tuple(d for d in self.prog.dims if d in span and d in self.vector)

    @staticmethod
    def segment(region: Region, before: Region | None = None) -> int:
        """Index of the segment a statement appended to `region` sits in (the
        number of its loops so far), or of one inserted ahead of the loop whose
        body is `before`."""
        n = 0
        for s in region.stmts:
            if before is not None and s is before.loop:
                break
            if isinstance(s, Loop):
                n += 1
        return n

    def visible(self, region: Region) -> list[tuple[Region, int]]:
        """(region, segment) pairs an op recorded in `region` may reuse: the
        region's current segment and, per ancestor, the segment holding the
        chain's loop."""
        chain = region.chain()
        return [(r, self.segment(r, c)) for r, c in zip(chain, chain[1:] + [None])]

    def op(
        self,
        region: Region,
        name: str,
        args: tuple[Any, ...],
        kwargs: Any = None,
        before: Region | None = None,
    ) -> Any:
        """Record an op in `region` (ahead of the loop whose body is `before`,
        for an op hoisted out of the region being recorded) with record-time
        CSE over the region chain, segment-scoped."""
        kwargs = kwargs or {}
        # keyed on the predicate in force and kept per enclosing level
        # (TritonCSE.augment_key: nothing outside a masked body is a hit
        # inside it, two bodies under one predicate share)
        key: Any = ("op", name, args, tuple(sorted(kwargs.items())), region.pred)
        try:
            hash(key)
        except TypeError:
            key = None
        scope = (before or region).scope
        if key is not None:
            for r, seg in reversed(self.visible(scope)):
                hit = self.op_cache.get((r, seg, key))
                if hit is not None:
                    return hit
        out = self.prog.value()
        self.note_syms(*args)
        stmt = Op(name, args, kwargs, out)
        if before is None:
            region.stmts.append(stmt)
        else:
            region.before(before, stmt)
        if key is not None:
            self.op_cache[(region.scope, self.segment(region.scope, before), key)] = out
        span: OrderedSet[Dim] = OrderedSet()
        lanes: OrderedSet[Dim] = OrderedSet()
        for a in args:
            if isinstance(a, sympy.Expr):
                span |= OrderedSet(self.prog.index_dims(a))
                lanes |= OrderedSet(self.lanes_of(a))
            else:
                span |= self.span_of(a)
                lanes |= self.lanes.get(a, OrderedSet())
        dense = self.dense_of(*args)
        if name in ("index_expr", "value_expr") and region.pred is not None:
            # a chunked loop's tree is not active in its body
            open_loops = [l.dim for l in region.loops if not self.prog.chunk_of(l.dim)]
            if args[0] != 0 and any(d not in span for d in open_loops):
                dense |= OrderedSet(open_loops)
        if dense:
            self.dense[out] = dense
        dtype = self.op_dtype(name, args, kwargs or {})
        return self.define(out, span, dtype, region, lanes)

    def op_dtype(self, name: str, args: tuple[Any, ...], kwargs: Any) -> Any:
        """The op's result dtype by Inductor's propagation rules; the IR's
        own markers are not op arguments."""
        rule = getattr(DtypePropagationOpsHandler(), name, None)
        if rule is None:
            return None
        kw = {k: v for k, v in kwargs.items() if k not in IR_KWARGS}
        try:
            return rule(*args, **kw)
        except (TypeError, AttributeError, KeyError):
            return None

    def note_tail(self, name: str, args: tuple[Any, ...], out: Any) -> Any:
        """Remember an index_expr's index, and a comparison that is a
        chunked grid dim's own tail: its entry below its extent."""
        if name in ("index_expr", "constant"):
            self.index_of[out] = args[0]
        elif name == "lt" and len(args) == 2:
            a, b = (self.index_of.get(v) for v in args)
            for g in self.prog.grid:
                entry = self.real.indices.get(g.dim.name)
                if (
                    g.chunk is not None
                    and entry is not None
                    and a == entry.sym
                    and b is not None
                    and V.graph.sizevars.statically_known_equals(b, g.dim.extent)
                ):
                    self.tail_of[out] = g.dim
        return out

    def define_mask(self, d: Dim, region: Region) -> None:
        """The dim's tail (the realization says whether lanes past the extent
        exist)."""
        m = None
        if self.real.tails[d.name]:
            m = self.define(self.prog.value(), OrderedSet([d]), torch.bool, region)
            region.stmts.append(Mask(d, m))
        self.dim_mask[d] = m

    def param(self, name: str, role: str) -> Param:
        p = self.params.get(name)
        if p is None:
            buf = V.graph.get_buffer(name)
            real = (
                getattr(V.graph.scheduler, "mutation_real_name", {})
                if V.graph.scheduler
                else {}
            )
            # a read renamed to a fallback mutator's output (a MutationOutput,
            # NoneLayout) is described by the storage it stands for; the
            # pointer is the real storage's either way (KernelArgs.input)
            if isinstance(buf, ir.TorchBindObject):
                raise NotImplementedError(f"schedule_tree: torchbind input {name}")
            desc = buf
            if not isinstance(buf.layout, ir.Layout):
                desc = V.graph.get_buffer(real.get(name, name))
            p = Param(
                name,
                role,
                desc.get_dtype(),
                list(desc.get_size()),
                list(desc.get_stride()),
                storage=storage_of(name, V.graph.scheduler),
            )
            self.params[name] = p
            self.prog.params.append(p)
        elif p.role != role:
            p.role = "inout"  # codespell:ignore inout
        return p

    def note_syms(self, *exprs: Any) -> None:
        for e in exprs:
            if isinstance(e, sympy.Expr):
                self.syms |= OrderedSet(
                    x for x in e.free_symbols if not symbol_is_type(x, SymT.INDIRECT)
                )

    def leaf(self, m: Member, piece: Piece | None = None) -> Leaf:
        key = m.name if piece is None else (m.name, piece)
        if key not in self.leaves:
            # one slot per grid-reduced level: the atoms of one chunked dim
            # (the chunked-rows kernel's row digits) share the program's
            # chunk slot; a plain grid dim's atom is its own slot
            chunked = OrderedSet(g.dim for g in self.real.grid if g.chunk is not None)
            partials: list[Index] = []
            for a in m.grid_reduced:
                ix = self.real.indices[a]
                if ix.dim in chunked and any(h.dim is ix.dim for h in partials):
                    continue
                partials.append(ix)
            vars_ = []
            own = self.real.member_indices
            for v in m.vars:
                if piece is not None and v == piece.var:
                    ix = self.real.indices[piece.atom]
                    vars_.append((v, sympy.Integer(piece.extent), [ix]))
                    continue
                ixs = self.chunked_slots(
                    [own.get((m.name, a), self.real.indices[a]) for a in m.atoms_of(v)],
                    m.ranges[v],
                )
                vars_.append((v, m.ranges[v], ixs))
            leaf = Leaf(m, vars_, partials, piece=piece)
            # a lane slot's dim holding an atom the member reduces inside the
            # program (a chunked dim's rows) stays a reduce axis
            lanes = OrderedSet(
                self.real.indices[a].dim for a in m.grid_reduced if a not in m.reduced
            )
            for a in m.reduced:
                lanes.discard(own.get((m.name, a), self.real.indices[a]).dim)
            leaf.lanes = lanes
            leaf.syms = [
                sympy.Symbol(f"v{i}_{m.name}", integer=True, nonnegative=True)
                for i in range(len(m.vars))
            ]
            leaf.subs = m.body_values(leaf.syms, leaf.exprs())
            self.leaves[key] = leaf
        return self.leaves[key]

    def name_like_inductor(self) -> None:
        """Order the program's indices as Inductor names its entries (the
        Emitter looks them up in this order): per node in schedule order,
        per range tree (x, then the reduce trees), the node's vars inner
        first (`construct_entries` walks reversed lengths), so a chunked
        kernel's raw text has Inductor's `x2 = xindex % 14, x3 = ...`."""
        order: list[Index] = []
        for m in self.kernel.members:
            leaf = self.leaves[m.name]
            for d in self.prog.dims:
                for _, _, ixs in reversed(leaf.vars):
                    for ix in reversed(ixs):
                        if ix.dim is d and ix not in order:
                            order.append(ix)
        self.prog.indices = order + [ix for ix in self.prog.indices if ix not in order]

    def chunked_slots(self, ixs: list[Index], rng: sympy.Expr) -> list[Index]:
        """Consecutive slots (outer to inner) of one chunked grid dim collapse
        to one slot of the dim: the chunk and within-chunk slots are the
        program's and its loop's (Inductor's RSPLIT_SIZE / XBLOCK), not
        index arithmetic; the dim's whole entry (x0 = xindex) when they
        cover it, a div / mod of it otherwise."""
        sv = V.graph.sizevars
        out: list[Index] = []
        i = 0
        while i < len(ixs):
            ix = ixs[i]
            if self.prog.chunk_of(ix.dim) is None:
                out.append(ix)
                i += 1
                continue
            # consecutive slots merge only along the dim's divisor chain
            # (outer.divisor == inner.divisor * inner.length): a permuted or
            # transposed pair keeps its two entries, as Inductor's node keeps
            # its two vars
            j = i
            while (
                j + 1 < len(ixs)
                and ixs[j + 1].dim is ix.dim
                and sv.statically_known_equals(
                    ixs[j].divisor, ixs[j + 1].divisor * ixs[j + 1].length
                )
            ):
                j += 1
            group = ixs[i : j + 1]
            divisor = group[-1].divisor
            length = sv.simplify(sympy.Mul(*[g.length for g in group]))
            d = ix.dim
            # the var spans the dim (a ragged chunk count is a ceil, so the
            # slot lengths may exceed the extent): the dim's own entry; a
            # joined var spans it beside other slots when the group's length
            # is the dim's padded extent
            chunk = self.prog.chunk_of(d)
            padded = (
                FloorDiv(d.extent + chunk - 1, chunk) * chunk if chunk else d.extent
            )
            spans = sv.statically_known_equals(
                rng, d.extent
            ) or sv.statically_known_equals(length, padded)
            if sv.statically_known_equals(divisor, 1) and spans:
                out.append(self.real.indices[d.name])
            else:
                key = (d.name, divisor, length)
                slot = self.merged.get(key)
                if slot is None:
                    slot = Index(f"{d.name}_{len(self.merged)}", d, divisor, length)
                    self.merged[key] = slot
                    self.prog.indices.append(slot)
                out.append(slot)
            i = j + 1
        return out

    def split_chain(self, d: Dim) -> list[Index] | None:
        """The dim's finest contiguous split chain among the program's slots,
        inner to outer, divisor 1 up to the extent; None when there is none."""
        sv = V.graph.sizevars
        slots = [
            ix for ix in self.prog.indices if ix.dim is d and ix.length != d.extent
        ]
        chain: list[Index] = []
        at = sympy.S.One
        while not sv.statically_known_equals(at, d.extent):
            nxt = [ix for ix in slots if sv.statically_known_equals(ix.divisor, at)]
            if not nxt:
                return None
            ix = min(nxt, key=lambda ix: sv.optimization_hint(ix.length))
            slots.remove(ix)
            chain.append(ix)
            at = sv.simplify(at * ix.length)
        return chain

    def canon_index(self, expr: sympy.Expr) -> sympy.Expr:
        """One spelling per address: a whole-dim slot written in its dim's
        split chain (`slot_subs`) and the slots' ranges applied, the two steps
        of Inductor's _reuse_load_index_basis that make two members' loads
        of one address print alike (`(96*l0 + l1) // 96` is `l0`)."""
        expr = expr.xreplace(self.slot_subs)
        for lo, (whole, hi) in self.ragged_digits.items():
            if lo in expr.free_symbols:
                folded = sympy.expand(expr.xreplace({lo: whole}))
                if hi not in folded.free_symbols:
                    expr = folded
        ranges = {ix.sym: ix.length for ix in self.prog.indices}
        if expr.free_symbols & OrderedSet(ranges):
            expr = V.graph.sizevars.simplify_with_ranges(expr, ranges)
        # simplify_with_ranges proves a mod or division away only on numeric
        # bounds; with a symbolic size the structure pass's normalizer does
        # (the address legality proved, so the emitter prints that one). A
        # parity kernel (Inductor's own grouping) keeps Inductor's spelling
        syms = OrderedSet(ranges)
        if self.real.inductor.generalized and any(
            any(a.free_symbols - syms for a in f.args)
            for f in expr.atoms(FloorDiv, ModularIndexing)
        ):
            full = {
                ix.sym: ix.length if ix.length is not None else ix.dim.extent
                for ix in self.prog.indices
            }
            cmp = Cmp()
            expr = normalize_index(expr, full, syms, cmp)
            expr = drop_unwrapped_mods(expr, full, syms, cmp)
        return expr

    def run(self) -> Program:
        for m in self.kernel.members:
            self.bound(self.leaf(m))
            for piece in self.kernel.side_pieces.get(m.name, []):
                self.bound(self.leaf(m, piece))
        # one address, one spelling: a whole-dim slot is written in the dim's
        # split chain where the program has one (Inductor's
        # _reuse_load_index_basis rewrites the flat coordinate the same way
        # so the two loads CSE); canon() applies it to every body index
        for ix in self.prog.indices:
            if ix.divisor == 1 and ix.length == ix.dim.extent:
                chain = self.split_chain(ix.dim)
                if chain:
                    self.slot_subs[ix.sym] = sum(
                        (c.sym * c.divisor for c in chain), sympy.S.Zero
                    )
        sv = V.graph.sizevars
        for g in self.prog.grid:
            entry = self.real.indices.get(g.dim.name)
            if g.chunk is None or entry not in self.prog.indices:
                continue
            mine = [(k, ix) for k, ix in self.merged.items() if k[0] == g.dim.name]
            for (_, div_lo, len_lo), lo in mine:
                if div_lo != 1 or not sv.statically_known_equals(len_lo, g.chunk):
                    continue
                for (_, div_hi, len_hi), hi in mine:
                    ragged = sv.statically_known_gt(div_hi * len_hi, g.dim.extent)
                    if sv.statically_known_equals(div_hi, g.chunk) and ragged:
                        whole = entry.sym - g.chunk * hi.sym
                        self.ragged_digits[lo.sym] = (whole, hi.sym)
        if any(g.chunk is not None for g in self.prog.grid):
            self.name_like_inductor()
        root = Region(self.prog.body, None, None)
        for d in self.prog.dims:
            if d not in self.looped:
                self.define_mask(d, root)
        self._walk(self.kernel.root, root, False)
        for d in self.prog.dims:
            self.note_syms(d.extent)
        index_syms = OrderedSet(ix.sym for ix in self.prog.indices)
        for s in sorted(self.syms - index_syms, key=str):
            self.prog.params.append(Param(str(s), "size", sym=s))
        if self.prog.loop_dims() != self.looped:
            raise AssertionError(
                f"schedule_tree: loops {self.prog.loop_dims()} != {self.looped}"
            )
        derive_cache_hints(self.prog, l2_cache_bytes())
        return self.prog

    def _walk(self, children: list[Any], region: Region, in_reduction: bool) -> None:
        for ch in children:
            if isinstance(ch, TreeLoop):
                dim, lp = self.real.indices[ch.atom].dim, region.loop
                if dim in self.looped and lp is not None and lp.dim is dim:
                    # another slot of the loop already open: no new loop
                    self._walk(ch.children, region, True)
                elif dim in self.looped:
                    # a seq dim, or the within-chunk slot of a chunked grid
                    # dim (the loop over the program's chunk)
                    lp = Loop(dim, loc=self.prog.tick())
                    region.stmts.append(lp)
                    body = Region(lp.body, region, lp)
                    self.define_mask(dim, body)
                    self._walk(ch.children, body, True)
                else:  # tile atoms add a tensor axis, not a loop
                    self._walk(ch.children, region, True)
            elif isinstance(ch, TreeLeaf):
                self._leaf(self.leaf(ch.member, ch.piece), region, in_reduction)
            else:
                raise AssertionError(f"unexpected tree node {ch!r}")

    def bound(self, leaf: Leaf) -> None:
        """A var whose slots overrun its range (the ceil top of a split that
        does not divide the size) has lanes past the range: a pointwise leaf
        whose slots provably cover it runs its loads and stores under var < range
        (Leaf.bounds). The slots are a mixed radix, so with the inner slots
        whose product divides the range taken out of both sides the
        predicate is the one Inductor's split reducer computes
        (_multilayer_wrap_loader: block * chunk + i < numel) and the two CSE.
        A leaf that reduces, a piece, or slots not proved to cover declines,
        and so does a leaf whose body asserts an address in range (check_bounds
        of an index expression, indirect_indexing of a value): the kernel's
        assert is not under these predicates."""
        cmp = Cmp()
        m = leaf.member
        for var, rng, ixs in leaf.vars:
            stride = sympy.Mul(*[ix.length for ix in ixs])
            if cmp.eq(stride, rng):
                continue
            pointwise = m.n_iter == len(m.vars) and not m.partition
            if not pointwise or leaf.piece is not None or not cmp.leq(rng, stride):
                slots = [f"{ix.name}[{ix.length}]" for ix in ixs]
                raise NotImplementedError(
                    f"{leaf.name}: {var}[{rng}] overruns its slots {slots}"
                )
            checks = ("check_bounds", "indirect_indexing")
            if m.body is not None and any(m.body.has_op(op) for op in checks):
                raise NotImplementedError(f"{leaf.name}: checks past {var}[{rng}]")
            k, inner = len(ixs), sympy.S.One
            while k and cmp.divides(inner * ixs[k - 1].length, rng):
                k, inner = k - 1, inner * ixs[k - 1].length
            value, radix = sympy.S.Zero, sympy.S.One
            for ix in reversed(ixs[:k]):
                value, radix = value + ix.sym * radix, radix * ix.length
            leaf.bounds.append((value, cmp.div(rng, inner)))

    def _leaf(self, leaf: Leaf, region: Region, in_reduction: bool) -> None:
        n, body = leaf.member.n_iter, leaf.member.body
        if body is None:
            raise AssertionError(f"schedule_tree: {leaf.name} has no body")
        rec = _Recorder(self, leaf, region, in_reduction)
        with V.set_ops_handler(rec):
            body(leaf.syms[:n], leaf.syms[n:])
            if leaf.name in self.kernel.side_pieces:
                return
            # a partitioned var: the main piece above, then the body once
            # per side piece with the var a constant, in piece order
            for var, spec in leaf.member.partition.items():
                sym = leaf.syms[leaf.member.vars.index(var)]
                saved = leaf.subs[sym]
                for i in spec.sides():
                    rec.begin_piece(sym, spec.pieces[i][0])
                    try:
                        body(leaf.syms[:n], leaf.syms[n:])
                    except Exception as e:
                        raise AssertionError(
                            f"partition replay of {leaf.name} piece {spec.pieces[i]}: "
                            f"{type(e).__name__}: {e}; folds {[type(f).__name__ for f in rec.folds]}"
                        ) from e
                leaf.subs[sym] = saved
            rec.flush()

    def atom_value(self, leaf: Leaf, atom: str) -> sympy.Expr:
        """The leaf's coordinate on an atom: under a recompute the value the
        read gave it; else the atom's slot index, or, when that slot was
        merged into its dim's entry (a var spanning a chunked grid dim: the
        split pair (l1[32], l0[16]) is one index i_y), the atom as that
        entry's digit, (i_y // divisor) % length."""
        value = self.coords.get(id(leaf), {}).get(atom)
        if value is not None:
            return value
        ix = self.real.indices[atom]
        if ix in self.prog.indices or ix.length is None:
            return ix.sym
        entry = self.real.indices[ix.dim.name]
        if entry not in self.prog.indices:
            self.prog.indices.append(entry)
        return ModularIndexing(entry.sym, ix.divisor, ix.length)

    def var_values(self, leaf: Leaf) -> list[sympy.Expr]:
        """The leaf's var values: its own slots (a chunked kernel's member slot
        is not the atom's index) unless it is under a recompute, where its
        atoms hold the read's coordinates."""
        if id(leaf) not in self.coords:
            return leaf.exprs()
        m = leaf.member
        return [
            sum(
                (
                    p * self.atom_value(leaf, m.split_atom[(v, p)])
                    for p, _ in m.var_splits[v]
                ),
                sympy.S.Zero,
            )
            for v in m.vars
        ]

    def recompute_exprs(
        self, consumer: Leaf, buf: str, index: sympy.Expr
    ) -> tuple[Leaf, list[sympy.Expr], bool, dict[str, sympy.Expr]]:
        """Producer leaf, its var values at the consumer's read coordinates,
        whether those are exactly the producer's own coordinates, and its
        atoms' values there (a nested recompute reads at those)."""
        c = consumer.member
        entry = self.kernel.read_maps.get((c.name, buf))
        if entry is None:
            raise NotImplementedError(
                f"schedule_tree: {c.name} reads {buf} without a proven edge"
            )
        producer, maps = entry
        subs = dict(zip(c.vars, self.var_values(consumer)))
        read_map = None
        for orig, d in maps.items():
            # the canonical address; a split consumer var substitutes as a
            # sum, equal after expansion
            cand = self.canon_index(sympy_subs(orig, subs))
            if cand == index or sympy.expand(cand - index) == 0:
                read_map = d
                break
        if read_map is None:
            seen = [f"{orig} -> {sympy_subs(orig, subs)}" for orig in maps]
            raise NotImplementedError(
                f"schedule_tree: no read map for {c.name} reading {buf}[{index}] (proven reads: {seen})"
            )

        def slot(atom: str) -> sympy.Expr:
            off, parts, div, mod = read_map.get(atom, (0, [], 1, None))
            flat = sympy.Integer(off) + sum(
                (k * self.atom_value(consumer, a) for a, k in parts), sympy.S.Zero
            )
            return flat if mod is None else ModularIndexing(flat, div, mod)

        identity = identity_map(read_map) and id(consumer) not in self.coords
        coords = {a: slot(a) for a in OrderedSet(producer.split_atom.values())}
        # a var over a dim entry's digits folds back to the entry
        # (672*(i_y % 16) + 10752*(i_y // 16) is 672*i_y)
        sv = V.graph.sizevars
        ranges = {
            ix.sym: ix.length if ix.length is not None else ix.dim.extent
            for ix in self.prog.indices
        }
        exprs = []
        for v in producer.vars:
            e = sum(
                (
                    p * coords[producer.split_atom[(v, p)]]
                    for p, _ in producer.var_splits[v]
                ),
                sympy.S.Zero,
            )
            exprs.append(
                sv.simplify_with_ranges(sv.combine_modular_indexing_pairs(e), ranges)
            )
        return self.leaf(producer), exprs, identity, coords


def lower(
    name: str,
    kernel: Kernel,
    real: Realization,
    renames: dict[str, str] | None = None,
    recompute_reloads: bool = False,
) -> Program:
    return Lowering(name, kernel, real, renames, recompute_reloads).run()


__all__ = ["Leaf", "Lowering", "lower"]
