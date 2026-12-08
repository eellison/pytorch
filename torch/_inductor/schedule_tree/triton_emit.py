"""loopir.Program -> Triton source and wrapper calls, through a thin adapter
over Inductor's TritonKernel.

Reused from TritonKernel as-is: the ops handler (TritonKernelOverrides via
CSEProxy), CSE, KernelArgs, range-tree entries (`tree.lookup`, so index
expressions simplify and print exactly as Inductor's), `indexing()` (pointer
expression and broadcast; the program's mask is passed as the override),
the per-dim header, signature, meta and decorator helpers, printers and
imports. Owned here: the kernel's layout (prologue per dim, loops with iter
args, tile reductions, loads and stores with the program's explicit mask,
Env-scoped code buffers and CSE caches) and its assembly.

The realization decides what the Adapter is built from. Inductor's
realization gives Inductor's own numels, tensor and grid dims, features and
kernel kwargs, so the kernel is the one Inductor emits, heuristics decorator
included. The tree's realization gives its dims and configs, and the kernel
takes the schedule_tree decorator.
"""

from __future__ import annotations

import contextlib
import dataclasses
from typing import Any, cast, TYPE_CHECKING

import sympy

import torch
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.value_ranges import ValueRanges
from torch.utils._triton import get_triton_version

from .. import config, ir
from ..codegen.common import CSEVariable, DeferredLine
from ..codegen.simd import CantSplit, constant_repr, IterationRangesRoot
from ..codegen.triton import (
    is_sympy_integer_like,
    TritonKernel,
    TritonOverrides,
    TritonSymbols,
    upcast_compute_type,
    update_constant_dtype,
)
from ..codegen.triton_combo_kernel import ComboKernel
from ..codegen.triton_utils import should_unwrap_unspec_arg
from ..runtime.hints import AutotuneHint
from ..runtime.runtime_utils import next_power_of_2
from ..utils import IndentedBuffer, prefix_is_reduction, ScopedDict, triton_type
from ..virtualized import V
from .loopir import (
    Barrier,
    defs,
    Dim,
    Fold,
    gathered,
    Index,
    IR_KWARGS,
    LastLane,
    Load,
    Loop,
    Mask,
    Masked,
    materialized,
    Op,
    Param,
    Program,
    ranges,
    reads,
    Reduce,
    Scan,
    Sort,
    Splat,
    Step,
    Store,
    uses,
    Value,
    values,
    walk,
)
from .realization import tensor_axes
from .structure import FINALIZE_OPS


if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from .realization import Realization


@dataclasses.dataclass(eq=False)
class Env:
    """One nesting level of the kernel body: the top level or a loop body.
    Owns the code of that level (one buffer, statements in program order),
    the CSE scope over the parent's, and the dims bound here. A value is
    defined in one env and used from it or its ancestors."""

    parent: Env | None
    loop: Loop | None = None  # the loop this env is the body of
    code: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    scope: Any = None  # CSE cache, scoped over the parent's
    masks: dict[Dim, Any] = dataclasses.field(default_factory=dict)  # bound here
    emitted: OrderedSet[Any] = dataclasses.field(default_factory=OrderedSet)  # entries

    def __post_init__(self) -> None:
        if self.scope is None:
            self.scope = {} if self.parent is None else ScopedDict(self.parent.scope)

    def chain(self) -> Iterator[Env]:
        """This env and its ancestors, innermost first."""
        e: Env | None = self
        while e is not None:
            yield e
            e = e.parent

    def mask_names(self) -> OrderedSet[str]:
        """The range-tree masks bound in this env and its ancestors."""
        return OrderedSet(str(m) for e in self.chain() for m in e.masks.values())

    def is_tree_mask(self, v: Any) -> bool:
        """A bound mask or a conjunction of bound masks (TritonKernel's own
        mask strings, which need no `other` and are spelled inline)."""
        return v is not None and all(
            n in self.mask_names() for n in str(v).split(" & ")
        )


class Adapter(TritonKernel):
    """TritonKernel hosting the ops handler, CSE, args and indexing for a
    Program; its range trees are the Program's dims, and its prologue, body
    and assembly are the Emitter's."""

    def __init__(self, prog: Program, real: Realization) -> None:
        self.prog = prog
        self.real = real
        # Inductor-shaped: Inductor's text (its section order, flattened
        # reduction index, store placement); the generalized branch takes
        # Inductor's dims, kwargs and decorator with the tree's body rules
        self.parity = not real.inductor.generalized
        self.active: OrderedSet[str] = OrderedSet()  # prefixes live in the region
        self.tree_env: Env | None = None  # the env being emitted
        self.root: Env | None = None
        # dims are named by Inductor's prefixes; numels and kwargs are the
        # realization's (Inductor's own, or its rules per loop path)
        # Triton's tensor axis per dim (None: a scalar grid dim), from the
        # dim names and the plan: the IR does not carry it
        self.axis = {d: tensor_axes(real)[d.name] for d in prog.dims}
        numels, kwargs = real.inductor.tiling, real.inductor.kernel_kwargs
        if config.triton.enable_pdl:
            # TritonKernel writes the PDL wait and launch into buffers the
            # Emitter does not bind (body, post_loop_combine); their place
            # among the tree's sections is not designed
            raise NotImplementedError(
                "schedule_tree: programmatic dependent launch (PDL) placement"
            )
        super().__init__(numels, **kwargs)
        if real.inductor.generalized:
            self.no_x_dim = real.inductor.no_x_dim
            self.min_blocks = dict(real.inductor.min_blocks)
        chunk = next((g.chunk for g in prog.grid if g.chunk is not None), None)
        if chunk is not None and kwargs.get("mix_order_reduction"):
            # the chunked grid dim's rows per program: TritonKernel's
            # RSPLIT_SIZE spellings (header, signature, inductor_meta, grid)
            self.rsplit_size = int(chunk)
        # the Emitter's root buffer, until codegen_body splices it
        self.tree_body: IndentedBuffer | None = None
        # a combo sub-kernel's op trace names a buffer by the argument its
        # line spelled; the Emitter declares every param up front, so
        # KernelArgs.input would hand back the out_ptr of a storage the kernel
        # also writes where Inductor's load, recorded before the store, got
        # an in_ptr
        self.trace_ptr: dict[str, str] = {}

    def construct_range_trees(
        self, pid_cache, inside_reduction, is_reduction, numels, no_x_dim
    ):
        trees = []
        for i, d in enumerate(self.prog.dims):
            prefix = d.name
            grid = self.prog.grid_dims
            grid_dim = grid.index(d) if d in grid else None
            trees.append(
                IterationRangesRoot(
                    f"{prefix}index",
                    d.extent,
                    prefix,
                    i if grid_dim is None else grid_dim,
                    self,
                    pid_cache or {},
                    is_loop=self.prog.is_loop(d),
                    tensor_dim=self.axis[d],
                    grid_dim=grid_dim,
                    has_zdim="z" in numels,
                )
            )
        if self.real.inductor.combo and not any(
            prefix_is_reduction(d.name) for d in self.prog.dims
        ):
            # a combo sub-kernel keeps Inductor's unit r tree: ComboKernel
            # writes `r0_numel = 1` from it (codegen_static_numels_sub_kernel
            # has no inside_reduction guard); no program dim spans it
            trees.append(
                IterationRangesRoot(
                    "r0_index",
                    sympy.S.One,
                    "r0_",
                    len(trees),
                    self,
                    pid_cache or {},
                    is_loop=False,
                    tensor_dim=None,
                    grid_dim=None,
                    has_zdim="z" in numels,
                )
            )
        return trees

    @property
    def loop_prefixes(self) -> OrderedSet[str]:
        """Not cached: a LoopIR pass may run between construction and emission
        (the range trees' is_loop is the one thing fixed at construction)."""
        return OrderedSet(d.name for d in self.prog.loop_dims())

    def get_load_buffer(self, indexing: Any) -> IndentedBuffer:
        """A load or bounds check goes where the Emitter is writing (one
        buffer per env); TritonKernel's own rule would hoist a loop-invariant
        one into its body buffer, which the Emitter does not bind."""
        return self.compute

    def create_constant_mask(self, entry: Any) -> str:
        """A scalar grid dim's all-true mask as a broadcastable [1, ..., 1]
        tile on the generalized branch: sibling nests' tiles multiply into
        the dense tile Inductor spells it over (MLA's three tiles exceed
        Triton's tensor numel), and the mask's lanes are all true either way."""
        if self.real.inductor.generalized and entry.tensor_dim is None:
            ones = ", ".join(["1"] * self.triton_tensor_ndim())
            return f"{entry.mask_name()} = tl.full([{ones}], True, tl.int1)"
        return super().create_constant_mask(entry)

    @property  # TritonKernel's is a cached_property
    def add_persistent_rblock(self) -> bool:
        """Inductor's 2-D looped-reduction heuristic simulates its node
        schedule over the kernel's tiling; a member whose rows are the grid
        (the split move's column sum) has no such mapping: the flag stays off."""
        try:
            return super().add_persistent_rblock
        except CantSplit:
            return False

    def size_hints(self) -> dict[str, int]:
        """A persistent generalized kernel's reduce trees are body constants,
        so Inductor's heuristics see one reduction hint, the largest tile a
        loop nest keeps live; a looped one keeps its two named trees."""
        hints = super().size_hints()
        plan = self.real.inductor
        if plan.generalized and plan.persistent_hint is not None:
            for p in [p for p in hints if prefix_is_reduction(p)]:
                hints.pop(p)
            hints["r0_"] = plan.persistent_hint
        for g in self.prog.grid:
            if g.chunk is not None and g.dim not in self.prog.loop_dims():
                # the tile over the dim is its chunk: hint cap + min_blocks floor
                hints[g.dim.name] = next_power_of_2(int(g.chunk))
        return hints

    # TritonKernel writes rnumel/RBLOCK and the range-tree headers when it is
    # constructed; here Emitter.prologue writes them, per dim, into its Env.
    def codegen_range_tree(self):
        pass

    def codegen_body(self) -> None:
        """The Emitter's root buffer is the kernel body (TritonKernel.codegen_kernel
        and ComboKernel's sub-kernel codegen call this after the prologue, which
        the Emitter leaves empty)."""
        if self.tree_body is not None:
            self.body.splice(self.tree_body)
            self.tree_body = None

    def codegen_reduction_numels(self, buffer):
        pass

    def emit_entry(self, entry):
        # Inductor's entry emission: at an entry's first use, the symbols of
        # each index name-sorted (SIMDKernel.codegen_indexing, which also
        # replaces precomputed sizes); once per Env that binds its dim: a
        # loop-dim entry in each loop body that uses it, the rest at the top
        if self.tree_env is None or self.root is None:
            raise AssertionError("entries are emitted inside an Env")
        env = self.tree_env if entry.prefix in self.loop_prefixes else self.root
        if entry in env.emitted:
            return
        env.emitted.add(entry)
        env.code.writeline(
            f"{entry.name} = {self.kexpr(self.rename_indexing(entry.expr))}"
        )

    def active_range_trees(self):
        return [t for t in self.range_trees if t.prefix in self.active]

    def _trace_kernel_arg(self, name, *, store):
        return self.trace_ptr.get(name) or super()._trace_kernel_arg(name, store=store)

    def _has_constant_mask(self, tree):
        # a combo sub-kernel's unit r tree is no program dim: masked (as
        # TritonKernel answers for it under is_combo_kernel), never asked
        return not self.real.tails.get(tree.prefix, True)


class Emitter:
    """Walks a Program and drives the Adapter: writes the prologue per dim,
    binds index entries and masks, emits loops with carried accumulators,
    tile reductions and masked regions through TritonKernel's ops handler,
    assembles the kernel around the body, and emits the wrapper-side call."""

    def __init__(
        self, prog: Program, nodes: list[Any], real: Realization, inplace: bool = False
    ) -> None:
        self.p = prog
        self.nodes = list(nodes)
        self.real = real
        self.inplace = inplace  # decide in-place updates (codegen, not planning)
        self.k = Adapter(prog, real)
        self.tree_of = dict(zip(prog.dims, self.k.range_trees))
        self.inner = [d for d in prog.dims if d not in prog.grid_dims]
        # the chunked grid dim, if any (Inductor's mix-order kernel): its
        # loop, carries and partial stores take codegen_body's spellings
        self.chunked = next((g.dim for g in prog.grid if g.chunk is not None), None)
        # Inductor's flattened reduction index (rbase, roffset, rindex) is
        # part of its kernels; nothing here reads it, and the tree's tiles
        # may exceed Triton's tensor numel, so the tree's kernels omit it
        self.rflat = self.k.parity and bool(self.inner)
        self.val: dict[Any, Any] = {}
        self.entry: dict[Index, Any] = {}  # program slot -> range-tree entry
        # Loads of a buffer the program loads again later (the eviction rule)
        self.loaded_later: OrderedSet[int] = OrderedSet()
        self.ptr: dict[Param, str] = {}  # param -> kernel argument name
        self.sub: dict[sympy.Symbol, sympy.Symbol] = {}
        self.workspace: dict[
            Param, tuple[str, str, int]
        ] = {}  # workspace param -> (ptr arg, outer name, element offset)
        # loop-carried slots: the iter arg (and its init, when nothing else
        # reads it) are emitted under one `_accN` name; a Fold that is the
        # slot's yield and the iter arg's only use is written in place
        self.acc_name: dict[Value, str] = {}
        self.nacc = 0
        self.inplace_folds: OrderedSet[Value] = OrderedSet()
        self.inplace_yields: dict[Value, Value] = {}  # an Op yield -> its iter arg
        self.reduction_carries: OrderedSet[Value] = OrderedSet()  # Fold yields' results
        self.n_uses: Any = None
        self.entered: OrderedSet[Any] = (
            OrderedSet()
        )  # values broadcast on reduction entry

    # ---------------------------------------------------------------- kernel

    def block_name(self, d: Dim) -> str:
        return f"{d.name.upper()}BLOCK"

    @staticmethod
    def loads_in_scope(
        stmts: list[Any], scope: tuple[Any, Any]
    ) -> Iterator[tuple[Load, tuple[Any, Any]]]:
        """Every Load under `stmts` with its (enclosing Loop, enclosing Masked
        predicate), program order."""
        for st in stmts:
            if isinstance(st, Load):
                yield st, scope
            elif isinstance(st, Loop):
                yield from Emitter.loads_in_scope(st.body, (st, scope[1]))
            elif isinstance(st, Masked):
                yield from Emitter.loads_in_scope(st.body, (scope[0], st.pred))

    def address(self, s: Load | Store) -> sympy.Expr:
        """The address in the program's indices, indirect symbols bound."""
        return s.index.xreplace(self.sub)

    def source(self, body_only: bool = False) -> str:
        """The kernel's text; `body_only`: a combo sub-kernel, whose root
        buffer the ComboKernel assembler takes (TreeComboKernel), the
        decorator, signature, static numels and blocks being its own."""
        k, p = self.k, self.p
        with k:
            if self.inplace:
                for n in self.nodes:
                    n.decide_inplace_update()
            for ix in p.indices:
                e = self.tree_of[ix.dim].lookup(ix.divisor, ix.length)
                self.entry[ix], self.sub[ix.sym] = e, e.symbol()
            k.active = OrderedSet(d.name for d in p.dims if not p.is_loop(d))
            k.num_reduction = p.n_reductions
            k.must_keep_buffers |= materialized(p)
            # inputs first: a read of a storage the kernel also overwrites
            # (mutation) must get its own in_ptr, as it does in Inductor where
            # the reader node is codegen'd before the writer; KernelArgs.input
            # would otherwise hand back the out_ptr registered for the write
            for prm in sorted(p.params, key=lambda q: q.role != "in"):
                self.declare(prm)
            self.plan_loops(p.body, uses(p.body))
            # Inductor's value ranges, replayed over the IR once, here, under
            # the kernel's guards (TritonKernel.__init__ has picked the index
            # dtype, as before BoundVars in Inductor): what CSEProxy's
            # indirect_indexing / check_bounds / masked read off
            # TritonKernel's variables under the Emitter
            self.rs = ranges(self.p)
            # a Load counts as "again" only when it is another load: the same
            # buffer at the same address, mask and other in the same CSE
            # scope (the enclosing loop and ops.masked predicate) is the line
            # Inductor's CSE merges (its count is net of hits); past a loop
            # close or under another predicate Inductor loads anew
            loads = list(self.loads_in_scope(p.body, (None, None)))
            self.loaded_later = OrderedSet(
                [
                    id(st)
                    for i, (st, scope) in enumerate(loads)
                    if any(
                        o.buf is st.buf
                        and not (
                            o.index == st.index
                            and o.mask is st.mask
                            and o.other == st.other
                            and o_scope == scope
                        )
                        for o, o_scope in loads[i + 1 :]
                    )
                ]
            )
            root = Env(None)
            k.root = k.tree_env = root
            self.prologue(root)
            self.region(root, p.body)
            self.check_unbound()
            k.tree_env = None
            # the per-step carries the lowering built (the hint is read off
            # them) against the decision TritonKernel takes on the same
            # features: a full-tile carry under use_scalar_accumulators, or
            # the reverse, is caught here, not by the census
            hinted = AutotuneHint.SCALAR_ACCUMULATORS in k.autotune_hints
            if k.parity and hinted != (k.use_scalar_accumulators and p.scalar_eligible):
                raise AssertionError(
                    f"schedule_tree: per-step carries {hinted}, "
                    f"use_scalar_accumulators {k.use_scalar_accumulators}"
                )
        # kernel-local buffers were removed on exit; the signature follows
        with V.set_kernel_handler(k):
            k.active = OrderedSet(d.name for d in p.dims)
            k.tree_body = root.code
            return root.code.getvalue() if body_only else k.codegen_kernel()

    def prologue(self, env: Env) -> None:
        """TritonKernel's prologue, per dim: rnumel and RBLOCK, each dim's
        index and mask (a seq dim's base; its index is the loop body's), then
        the flattened reduction index."""
        k = self.k
        if self.inner:
            TritonKernel.codegen_reduction_numels(k, env.code)
        for d in self.p.dims:
            tree = self.tree_of[d]
            if self.p.is_loop(d):
                base = k.iteration_ranges_ranges_code(tree)
                env.code.writeline(f"{d.name}base = {base}")
            else:
                k.iteration_ranges_codegen_header(tree, env.code)
        if not self.rflat:
            return
        if any(self.p.is_loop(d) for d in self.p.dims):
            bases = k._get_reduction_symbols("base", integer=True, nonnegative=True)
            rbase = k.index_to_str(k._flatten_reduction_indices(bases))
            env.code.splice(f"rbase = {rbase}")
        else:
            k.codegen_reduction_indices(env.code)

    def declare(self, prm: Param) -> None:
        # the argument a param is spelled with is fixed here: a read of a
        # storage the kernel also overwrites (mutation) keeps its in_ptr even
        # after the write registered an out_ptr for the same storage, as in
        # Inductor where the reader node is codegen'd before the writer
        k = self.k
        if prm.role == "in":
            self.ptr[prm] = k.args.input(prm.name)
        elif prm.role in ("out", "inout"):  # codespell:ignore inout
            self.ptr[prm] = k.args.output(prm.name)
        elif prm.role == "workspace":
            # same-dtype workspaces share one allocation, at element offsets;
            # one KernelArgs.workspace call for all of them (each call names a
            # new workspace_N, and the planner's wrapper numbers them once)
            if prm not in self.workspace:
                same = [
                    q
                    for q in self.p.params
                    if q.role == "workspace" and q.dtype == prm.dtype
                ]
                total = sympy.Add(*[sympy.Mul(*q.shape) for q in same])
                if prm.dtype is None:
                    raise AssertionError(f"workspace {prm.name} has no dtype")
                ptr, outer, off = k.args.workspace(total, False, dtype=prm.dtype)
                for q in same:
                    self.workspace[q] = (ptr, outer, off)
                    off = off + sympy.Mul(*q.shape)
        elif prm.role == "size":
            pass  # rename_indexing registers size symbols on use, as TritonKernel
        else:
            raise NotImplementedError(f"schedule_tree: {prm.role} param {prm.name}")

    def plan_loops(self, stmts: list[Any], n_uses: Any) -> None:
        # accumulators are named in program order (`_acc{n}`): walk is
        # pre-order, a loop ahead of the loops nested in it
        self.n_uses = n_uses
        for s in walk(stmts):
            if not isinstance(s, Loop):
                continue
            folds = {o: f for f in s.body if isinstance(f, Fold) for o in values(f.out)}
            ops = {o.out: (i, o) for i, o in enumerate(s.body) if isinstance(o, Op)}
            slots = zip(s.iter_args, s.inits, s.yields, s.results)
            for i, (arg, init, y, res) in enumerate(slots):
                if self.p.chunk_of(s.dim) is not None:
                    name = f"accum{i}"  # codegen_body's mix-order carries
                else:
                    name = f"_acc{self.nacc}"
                    self.nacc += 1
                self.acc_name[arg] = name
                if n_uses[init] == 1:
                    self.acc_name[init] = name
                f = folds.get(y)
                if f is not None:
                    self.reduction_carries.add(res)
                if f is not None and arg in values(f.acc) and n_uses[arg] == 1:
                    self.inplace_folds.add(y)
                elif y in ops and n_uses[y] == 1:
                    # an Op yield rebinds the accumulator in place when no
                    # later statement of the body reads the old value
                    # (TritonKernel.scan's `acc = tl.where(...)`)
                    i, _ = ops[y]
                    later = [
                        u
                        for t in s.body[i + 1 :]
                        for u in [t, *walk(getattr(t, "body", []))]
                    ]
                    if not any(arg in reads(u) for u in later):
                        self.inplace_yields[y] = arg

    def call_kernel(self, name: str) -> None:
        self.k.call_kernel(name, deallocate_ws=False)
        self.finalize_partials()
        self.k.deallocate_workspaces()

    def finalize_partials(self) -> None:
        """The cross-program half of a split reduction: reduce the per-program
        partials in the wrapper (as the mix-order path does)."""
        wrapper = V.graph.wrapper_code
        sv = wrapper.codegen_python_sizevar
        # one reduce per partial, spelled as the mix-order planner spells it
        # (a pooled `.view(n, S, R).op(dim=1)` is a different ATen reduce
        # configuration and need not be bitwise equal)
        for buf, part in self.p.partials.items():
            if buf in V.graph.removed_buffers:
                continue
            _, outer, off = self.workspace[part.ws]
            size = sympy.Mul(*part.ws.shape)
            parts, numel = (sv(x) for x in part.ws.shape)
            op = FINALIZE_OPS[part.rtype]
            nth = V.graph.sizevars.simplify(off / size)
            if nth.is_Integer:
                lo = f"{nth} * ({parts}) * ({numel})"
                hi = f"({nth} + 1) * ({parts}) * ({numel})"
            else:
                lo, hi = sv(off), sv(off + size)
            reduced = f"{outer}[{lo} : {hi}].view({parts}, {numel}).{op}(dim=0)"
            buffer = V.graph.get_buffer(part.buf)
            if not isinstance(buffer, ir.Buffer):
                raise AssertionError(f"partial output {part.buf} is {type(buffer)}")
            shape = [sv(s) for s in buffer.get_layout().size]
            reduced += f".view([{', '.join(shape)}])"
            spec = buffer.get_output_spec()
            if isinstance(spec, ir.NonOwningLayout):
                # a view into another buffer's storage (a cat destination):
                # write through it; copy_ converts from the workspace dtype
                wrapper.codegen_allocation(buffer)
                wrapper.writeline(f"{part.buf}.copy_({reduced})")
                continue
            if type(spec) not in (ir.FixedLayout, ir.FlexibleLayout):
                raise NotImplementedError(
                    f"schedule_tree: partial output spec {type(spec).__name__}"
                )
            if part.dtype != part.ws.dtype:
                reduced += f".to({part.dtype})"
            wrapper.writeline(f"{part.buf} = {reduced}")
            wrapper.allocated.add(part.buf)

    # ---------------------------------------------------------------- dims / masks

    def tile_shape(self, dims: list[Dim]) -> tuple[str, ...]:
        shape = ["1"] * self.k.triton_tensor_ndim()
        for d in dims:
            axis = self.k.axis[d]
            if axis is not None:
                shape[axis] = self.block_name(d)
        return tuple(shape)

    def mask(self, env: Env, s: Mask) -> None:
        """Bind the dim's mask (defined by its header) in the env that binds
        the dim."""
        d, k = s.dim, self.k
        var = k.create_cse_var(
            self.tree_of[d].mask_name(),
            ValueRanges.unknown(),
            torch.bool,
            self.tile_shape([d]),
        )
        env.masks[d] = var
        self.val[s.out] = var

    # ---------------------------------------------------------------- statements

    def arg(self, a: Any) -> Any:
        if isinstance(a, (tuple, list)):
            return type(a)(self.arg(x) for x in a)
        if isinstance(a, sympy.Expr) and not isinstance(a, sympy.Number):
            return a.xreplace(self.sub)
        return self.val.get(a, a)

    def bind(self, env: Env) -> None:
        """Point the kernel's buffers and CSE scope at `env`: its one buffer,
        statements in program order."""
        k = self.k
        k.tree_env = env
        k.cse._cache = env.scope
        k.loads = k.compute = k.stores = env.code

    def layout(self, env: Env, stmts: list[Any]) -> list[list[Any]]:
        """The emitter's layout policy for a body, over the IR: the dims'
        masks first, then the loads that read only through them (not gathered,
        not behind a read-after-write barrier on their buffer), then the rest
        in program order with the stores last (a store a later statement of
        the body reads back through a barrier stays in place). Loads issued
        early and stores issued late is what Inductor's sections give the
        compiler (memory-level parallelism, no aliasing fence between loads);
        measured against program order: 717 of 5802 kernels slower, 88 with
        more spills, on the per-commit sets (Dec 1)."""
        # segments are Inductor's node groups, read off the IR: a loop ends
        # one, and so does a reduce that collapses a loop's carry (the
        # post-loop combine: the epilogue's loads follow it); a persistent
        # body and a mix-order step are each one group, every node's loads
        # ahead of the first reduce (codegen_body writes one loads section
        # per step). Nothing moves across a boundary, loads early and stores
        # late within
        out: list[list[Any]] = []
        segment: list[Any] = []
        for st in stmts:
            if isinstance(st, Loop) or (
                isinstance(st, Reduce) and self.collapses(env, st)
            ):
                out += [self.layout_segment(segment), [st]]
                segment = []
            else:
                segment.append(st)
        return out + [self.layout_segment(segment)]

    def preemit_entries(self, stmts: list[Any]) -> None:
        """The entries the segment's loads and index expressions will read,
        emitted ahead of its statements through TritonKernel's own indexing
        (prepare_indexing / codegen_indexing: the symbols of the simplified
        index, each entry once per env), under the trees each statement sees.
        A generalized kernel's stores and the workspace partials keep their
        own emission (their spelling needs the value or the slice)."""
        k = self.k
        for st in walk(stmts):
            if isinstance(st, Load):
                k.codegen_indexing(k.prepare_indexing(self.address(st)))
            elif isinstance(st, Store) and st.buf.role != "workspace" and k.parity:
                with self.active(self.store_prefixes(st, None)):
                    k.codegen_indexing(k.prepare_indexing(self.address(st)))
            elif isinstance(st, Op):
                for a in st.args:
                    e = self.arg(a)
                    if isinstance(e, sympy.Expr) and not e.is_number:
                        k.codegen_indexing(k.prepare_indexing(e))

    def layout_segment(self, stmts: list[Any]) -> list[Any]:
        later_mem: dict[int, OrderedSet[Any]] = {}
        seen: OrderedSet[Any] = OrderedSet()
        for st in reversed(stmts):
            later_mem[id(st)] = OrderedSet(seen)
            for x in [st, *walk(getattr(st, "body", []))]:
                if isinstance(x, (Load, Barrier)):
                    seen.add(x.buf)
        fenced: OrderedSet[Any] = OrderedSet()
        # a load goes early only once what it reads is there: a mask, or a
        # conjunction of masks (an Op), defined before this body or placed
        # early itself
        early_defs: OrderedSet[Any] = OrderedSet(self.val)
        early, rest, stores = [], [], []
        for st in stmts:
            if isinstance(st, Barrier):
                fenced.add(st.buf)
            ready = all(v in early_defs for v in reads(st))
            if isinstance(st, Mask) or (
                isinstance(st, Op) and st.name == "and_" and ready
            ):
                early.append(st)
                early_defs.update(defs(st))
            elif (
                isinstance(st, Load)
                and ready
                and st.buf not in fenced
                and not gathered(st.index, self.p)
            ):
                early.append(st)
                early_defs.update(defs(st))
            elif isinstance(st, Store) and st.buf not in later_mem[id(st)]:
                stores.append(st)
            else:
                rest.append(st)
        return early + rest + stores

    def region(self, env: Env, stmts: list[Any]) -> None:
        for segment in self.layout(env, stmts):
            # the segment's index entries first (Inductor's indexing_code
            # header): an entry first read after the hoisted loads would
            # otherwise compute an i64 division with every load live. A
            # loop is its own segment and its body's entries are its own
            # (its dim's index is defined by its header)
            self.bind(env)
            if not any(isinstance(s, (Loop, Reduce)) for s in segment):
                self.preemit_entries(segment)
            for s in segment:
                if isinstance(s, Loop):
                    self.loop(env, s)
                else:
                    self.bind(env)
                    self._stmt(env, s)

    def check_unbound(self) -> None:
        """TritonKernel must have written nothing into a buffer the Emitter
        does not bind (its body, indexing code, post-loop buffers and
        prologue): a non-empty one is text already lost, an error."""
        k = self.k
        unbound = [
            (f.name, getattr(k.env, f.name))
            for f in dataclasses.fields(k.env)
            if f.name not in ("loads", "compute", "stores")
        ]
        unbound.append(("prologue", k.prologue))
        for name, buf in unbound:
            if isinstance(buf, IndentedBuffer) and buf.getvalue():
                raise AssertionError(
                    f"schedule_tree: TritonKernel wrote to its unbound {name} buffer: "
                    f"{buf.getvalue()[:200]!r}"
                )

    def _stmt(self, env: Env, s: Any) -> None:
        self._emit(env, s)

    def _emit(self, env: Env, s: Any) -> None:
        code = env.code
        if isinstance(s, Op):
            self.op(s)
        elif isinstance(s, Load):
            self.load(code, s)
        elif isinstance(s, Barrier):
            # TritonKernel's read-after-write fence ahead of the read it guards
            code.writeline(DeferredLine(s.buf.name, "tl.debug_barrier()"))
        elif isinstance(s, Masked):
            self.masked(env, s)
        elif isinstance(s, Store):
            self.store(code, s)
        elif isinstance(s, Mask):
            self.mask(env, s)
        elif isinstance(s, Splat):
            self.splat(code, s)
        elif isinstance(s, Reduce):
            self.reduce(env, s)
        elif isinstance(s, Fold):
            self.fold(env, code, s)
        elif isinstance(s, (Scan, Sort)):
            self.along(s)
        elif isinstance(s, LastLane):
            self.last_lane(s)
        elif isinstance(s, Step):
            self.step(s)
        else:
            raise AssertionError(f"unknown statement {s!r}")

    def masked(self, env: Env, s: Masked) -> None:
        """TritonKernel.mask_loads: the body's statements see the predicate
        as `_load_mask` (their CSE key, the integer-index mask and the `other`
        of a scalar load; a Load's own indexing clears it); `_load_other`
        stays None, `other` is each Load's own. The where that follows the region drops the
        predicate from the result's mask_vars, as TritonKernel.masked does;
        a folded region (the load is the value) drops it here."""
        k, pv = self.k, self.val[s.pred]
        saved = k._load_mask
        k._load_mask = pv
        try:
            for st in s.body:
                self._stmt(env, st)
        finally:
            k._load_mask = saved
        if s.folded:
            r = self.val[s.result]
            r.mask_vars = OrderedSet(
                m for m in r.mask_vars if m is not pv and str(m) != str(pv)
            )

    def op(self, s: Op) -> None:
        """One ops-handler call through TritonKernel; the IR's own forms
        (barrier, load_seed, indirect_indexing, a reduction identity or
        ops.masked `where`, a tree-mask conjunction) are spelled here."""
        args = [self.arg(a) for a in s.args]
        if s.name == "load_seed":
            # CSEProxy.load_seed: tl.load(in_ptr + load_seed_offset), the index
            # lifted to a kernel argument; not counted in num_load
            self.val[s.out] = V.ops.load_seed(s.args[0].name, s.kwargs["offset"])
            return
        if s.name == "indirect_indexing":
            # through the kernel's CSEProxy: Inductor's wrap-negative where,
            # bounds-driven device_assert and TMP symbol
            kw = s.kwargs
            sym = V.ops.indirect_indexing(
                args[0], kw["size"], kw["check"], kw["wrap_neg"]
            )
            # two gathers through one index tensor CSE to one Op: every body
            # symbol bound to it spells the same TMP symbol
            for body_sym, v in self.p.indirect.items():
                if v is s.out:
                    self.sub[body_sym] = sym
            self.val[s.out] = sym
            return
        if s.kwargs.get("full"):
            # ops.masked's other (a constant), as TritonKernel.masked
            v = args[1]
            if v.bounds.is_bool:
                args[2] = bool(args[2])
            args[2] = self.k.cse.generate(
                self.k.compute,
                f"tl.full({v}.shape, {constant_repr(args[2])}, {v}.dtype)",
                dtype=v.dtype,
                shape=v.shape,
            )
        elif "identity_dtype" in s.kwargs:
            # a reduction identity (a constant), inline as TritonKernel.reduction
            v = args[1]
            if isinstance(v, CSEVariable):
                v = self.entering(self.k.compute, v)
                dtype, shape = v.dtype, v.shape
            else:
                # a literal lane weight (where_cond("1.0", "0.0")), the
                # value's shape and dtype as the lowering typed it
                dtype, shape = s.out.dtype, self.tile_shape(list(s.out.dims))
                v = constant_repr(v)
            if dtype is None:
                raise AssertionError(f"reduction identity for {s.out} has no dtype")
            c = update_constant_dtype(args[2], s.kwargs["identity_dtype"], dtype)
            self.val[s.out] = self.k.cse.generate(
                self.k.compute,
                f"tl.where({args[0]}, {v}, {constant_repr(c)})",
                dtype=dtype,
                shape=shape,
            )
            self.entered.add(self.val[s.out])
            return
        env = self.k.tree_env
        if (
            s.name == "and_"
            and env is not None
            and all(env.is_tree_mask(a) for a in args)
        ):
            # TritonKernel spells a conjunction of range-tree masks inline
            a, b = args
            names = OrderedSet(str(a).split(" & ")) | OrderedSet(str(b).split(" & "))
            shape = tuple(x if str(x) != "1" else y for x, y in zip(a.shape, b.shape))
            self.val[s.out] = self.k.create_cse_var(
                " & ".join(sorted(names)), ValueRanges.unknown(), torch.bool, shape
            )
            return
        kwargs = {kk: self.arg(v) for kk, v in s.kwargs.items() if kk not in IR_KWARGS}
        if s.out in self.inplace_yields:
            # the accumulator's rebind, in place and in order (the ops
            # handler's expression text under the accumulator's name)
            acc = self.val[self.inplace_yields[s.out]]
            expr = getattr(TritonOverrides, s.name)(*args, **kwargs)
            self.k.compute.writeline(f"{acc} = {expr}")
            self.val[s.out] = self.k.create_cse_var(
                str(acc), ValueRanges.unknown(), acc.dtype, acc.shape
            )
            return
        self.val[s.out] = getattr(V.ops, s.name)(*args, **kwargs)
        v = self.val[s.out]
        r = self.rs.get(s.out)
        if r is not None and isinstance(v, CSEVariable):
            # the replayed range reaches TritonKernel's variable before
            # indirect_indexing / check_bounds / masked read it (CSEProxy's
            # _bound_variable finds no node under the Emitter)
            v.bounds = v.bounds.tighten(r)
        if s.kwargs.get("full"):
            # TritonKernel.masked: the predicate is not a mask of the result
            # (it would otherwise ride along into every address computed from
            # it: a gathered store's or a bounds check's mask)
            self.val[s.out].mask_vars.discard(args[0])
            self.val[s.out].mask_vars.discard(str(args[0]))

    @contextlib.contextmanager
    def active(self, prefixes: Iterable[str]) -> Iterator[None]:
        """TritonKernel's active range trees for one statement."""
        k = self.k
        saved, k.active = k.active, OrderedSet(prefixes)
        try:
            yield
        finally:
            k.active = saved

    def load(self, code: IndentedBuffer, s: Load) -> None:
        """TritonKernel.load minus its mask inference: the program's mask is the
        operand, `other` is the program's. Eviction policy follows TritonKernel:
        evict_last for broadcast or uncoalesced loads, else evict_first unless
        the buffer is loaded again later in the kernel."""
        k, name = self.k, s.buf.name
        ptr = self.ptr[s.buf]
        # CSEProxy.load counts a fresh load, but hands a gather to indirect_load
        # before counting it
        if not gathered(s.index, self.p):
            k.num_load += 1
        counts = k._load_counts
        counts[name] += 1
        dtype = V.graph.get_dtype(name)
        index = self.address(s)
        mask = None if s.mask is None else self.val[s.mask]
        self._load(code, s, ptr, name, dtype, index, mask)

    def _load(self, code, s, ptr, name, dtype, index, mask) -> None:
        k = self.k
        is_gathered = gathered(s.index, self.p)
        scalar = is_sympy_integer_like(index)
        unspec = should_unwrap_unspec_arg(name)
        pred = k._load_mask
        tree_mask = k.tree_env is not None and k.tree_env.is_tree_mask(mask)
        # the lanes are the program's: the Load's own mask (its address's
        # dims) and the predicate. TritonKernel.indexing under a load mask
        # would take every active tree's mask and broadcast the address to
        # the dense tile (need_dense); it is asked with no load mask in force
        # under a predicate, a value that misses a grid dim of the tile is
        # loaded on the dense tile (the pointer broadcast, as TritonKernel's
        # dense_indexing under a load mask): a row or column loaded narrow and
        # broadcast after the load is a layout conversion (ads_prospector
        # var_mean_71 1.25x, mtml_ctr slice_sub_192 1.26x at the G3 milestone);
        # a value missing reduce dims alone keeps its row shape (Inductor's
        # reduction-invariant rule, by the IR)
        dense = pred is not None and any(
            d not in s.out.dims for d in self.p.grid_dims if k.axis[d] is not None
        )
        k._load_mask = None
        try:
            indexing = k.indexing(
                index, override_mask=mask, block_ptr=False, dense_indexing=dense
            )
        finally:
            k._load_mask = pred
        if pred is not None:
            # by name, so the line sorts them as TritonKernel's mask_str does
            # (a tree-mask conjunction is one string: "r0_mask & xmask")
            names = [n for m in indexing.mask_vars for n in str(m).split(" & ")]
            # a gathered index made under the predicate carries it already
            mask_vars = OrderedSet([*(n for n in names if n != str(pred)), pred])
            indexing = dataclasses.replace(indexing, mask_vars=mask_vars)
        rindex = indexing.has_rindex()
        # as TritonKernel: `other` only when a reduction index or a predicate
        # beyond the range trees' own masks is involved
        other = ""
        if indexing.has_mask() and (rindex or not tree_mask or pred is not None):
            other = f", other={constant_repr(s.other)}"
        # the hint is the IR's: one per address (the program's, whatever a
        # member's spelling of it), Inductor's rule: a broadcast or
        # uncoalesced address is kept (evict_last); inside a reduction's
        # iteration space a buffer loaded again later in the program is kept,
        # the last load of it is not (evict_first); outside, no hint
        address = s.index.xreplace(self.sub)
        coalesced = any(st == 1 for st in k.get_strides_of_load(address).values())
        if unspec:
            # as TritonKernel.load: an unspec 0-d tensor is the scalar argument
            # itself (passed as float32 when half: triton_utils.signature_of)
            line, shape = ptr, ()
            if dtype in (torch.float16, torch.bfloat16):
                if config.triton.codegen_upcast_to_fp32:
                    dtype = torch.float32
                else:
                    line += f".to({triton_type(dtype)})"
        elif scalar:
            # as TritonKernel.load: a constant index loads a scalar, broadcast below
            line, shape = f"tl.load({ptr} + ({index}))", ()
        else:
            # broadcast: the address spans fewer than the kernel's trees,
            # wherever the load sits (TritonKernel judges it against the
            # node's active trees, so a loop-invariant load of a reduction is
            # broadcast and an epilogue's is not: the same value, two hints)
            with self.active(d.name for d in self.p.dims):
                broadcast = k.is_broadcasted(address)
            if broadcast or not coalesced:
                ep = ", eviction_policy='evict_last'"
            elif k.inside_reduction and (
                k.persistent_reduction or k.range_trees[-1].is_loop or k.loop_prefixes
            ):
                again = id(s) in self.loaded_later and (rindex or is_gathered)
                ep = f", eviction_policy='{'evict_last' if again else 'evict_first'}'"
            else:
                ep = ""
            line = f"tl.load({ptr} + ({indexing.index_str}), {indexing.mask_str}{ep}{other})"
            shape = indexing.expand_shape or TritonSymbols.get_block_shape(
                indexing.index
            )
            # the value's tile: the address's, broadcast by its masks (a
            # predicate of unknown shape makes it the dense tile)
            shape = k._broadcast_shape_with_masks(shape, indexing.mask_vars)
            if shape is None:
                shape = tuple(k.dense_size_list())
        if (
            dtype in (torch.float16, torch.bfloat16)
            and config.triton.codegen_upcast_to_fp32
        ):
            line, dtype = line + ".to(tl.float32)", torch.float32
        if dtype == torch.bool and torch.version.hip is None and not unspec:
            line += ".to(tl.int1)"
        k._handle_pdl_before_access(code, name)
        # one Load, one line: the IR's identity decides loads, not the text
        # (the line is still registered so an identical line hits it)
        v = k.cse.newvar(dtype=dtype, shape=shape)
        if k.current_node:
            k.current_node.codegen_originating_info(code, only_once=True)
        code.writeline(f"{v} = {line}")
        k.cse.put(line, v)
        k._handle_pdl_after_load(code, v)
        # TritonKernel names a range-tree mask by its string; the program's
        # bound mask var (the override) would ride along as an object and
        # meet its own name again through a gathered index (`xmask & xmask`)
        v.mask_vars = OrderedSet()
        for m in indexing.mask_vars:
            if k.tree_env is not None and k.tree_env.is_tree_mask(m):
                v.mask_vars.update(str(m).split(" & "))
            else:
                v.mask_vars.add(m)
        if scalar and not unspec:
            line = f"tl.broadcast_to({v}, {indexing.expand_str})"
            v = k.cse.generate(code, line, dtype=dtype, shape=indexing.expand_shape)
            if indexing.mask_vars:
                zero = {torch.bool: "True"}.get(
                    dtype, "0.0" if dtype.is_floating_point else "0"
                )
                fill = constant_repr(s.other) if s.other else zero
                line = f"tl.where({indexing.mask_str}, {v}, {fill})"
                shape = k._broadcast_shape_with_masks(v.shape, indexing.mask_vars)
                v = k.cse.generate(code, line, dtype=dtype, shape=shape)
        self.val[s.out] = v
        k.trace_ptr[name] = ptr
        k.record_op_trace("load", (name, index), {}, v)  # as CSEProxy.load

    def store_prefixes(self, s: Store, spans: OrderedSet[Dim] | None) -> list[str]:
        """The trees a store's address is spelled over: the dims its value
        spans (`spans`, None before the value is known: every active dim), so
        the pointer is as dense as the value and no denser."""
        k = self.k
        return [
            d.name
            for d in self.p.dims
            if d.name in k.active and (k.axis[d] is None or spans is None or d in spans)
        ]

    def store(self, code: IndentedBuffer, s: Store) -> None:
        """TritonKernel.store / store_reduction for a Store statement: the
        active trees per Inductor's rules, a workspace store by element
        offset (by program id and count in a chunked-grid kernel)."""
        k, v = self.k, self.val[s.value]
        # A store is as dense as its value: hide dims the value does not vary
        # along so indexing() does not broadcast the pointer to the tile.
        spans = OrderedSet(
            d
            for d in self.p.dims
            if k.axis[d] is not None and str(v.shape[k.axis[d]]) != "1"
        )
        with self.active(self.store_prefixes(s, spans)):
            index = self.address(s)
            mask = None if s.mask is None else self.val[s.mask]
            if s.buf.role == "workspace" and self.chunked is not None:
                # codegen_body's mix-order partial store: the program's
                # slice of the pooled workspace, by program id and count
                ptr, _, off = self.workspace[s.buf]
                parts, numel = s.buf.shape
                nth = V.graph.sizevars.simplify(off / (parts * numel))
                if not nth.is_Integer:
                    raise NotImplementedError(
                        f"schedule_tree: partial {s.buf.name} not at a slice boundary"
                    )
                # the program id by the chunked dim's launch axis; the slice
                # in row-major over the inner dims (numel is their product)
                axis = self.p.grid_dims.index(self.chunked)
                pid = f"tl.program_id({axis}) + {nth} * tl.num_programs({axis})"
                inner = [d for d in self.p.dims if d is not self.chunked]
                strides = [
                    [f"{e.name}numel" for e in inner[i + 1 :]]
                    for i in range(len(inner))
                ]
                off = " + ".join(
                    " * ".join([self.tree_of[d].name] + st)
                    for d, st in zip(inner, strides)
                )
                mask = " & ".join(self.tree_of[d].mask_name() for d in inner)
                numel_s = " * ".join(f"{d.name}numel" for d in inner)
                code.writeline(
                    f"tl.store({ptr} + ({pid}) * {numel_s} + {off}, {v}, {mask})"
                )
                return
            if s.buf.role == "workspace":
                ptr, _, off = self.workspace[s.buf]
                index = index + off
            else:
                ptr = self.ptr[s.buf]
                k.num_store += 1
                k.store_buffer_names.add(s.buf.name)
            indexing = k.indexing(
                index,
                dense_indexing=True,
                override_mask=mask,
                block_ptr=False,
                mask_constant_index=s.mode == "atomic_add",
            )
            index_str = indexing.index_str
            if is_sympy_integer_like(index) and k.is_combo_kernel:
                # TritonKernel.store in a combo kernel: the pointer takes the
                # dense tile shape, whatever the value's
                index_str += f".broadcast_to({k.dense_size_str()})"
            elif is_sympy_integer_like(index) and v.shape is not None:
                # as TritonKernel.store: a constant pointer takes the value's shape
                if not all(str(x) == "1" for x in v.shape):
                    index_str += f".broadcast_to({', '.join(map(str, v.shape))})"
            if s.mode == "atomic_add":
                # TritonKernel.store's atomic_add: bool accumulates with OR
                k.atomic_add_found = True
                op_name = "atomic_or" if s.buf.dtype == torch.bool else "atomic_add"
                line = f"tl.{op_name}({ptr} + ({index_str}), {v}, {indexing.mask_str}, sem='relaxed')"
            else:
                line = f"tl.store({ptr} + ({index_str}), {v}, {indexing.mask_str})"
            if s.buf.role == "workspace":
                code.writeline(line)
            else:
                if s.buf.name in k.args.inplace_buffers and k.is_broadcasted(index):
                    # triton#1615: a broadcast load may see a later in-place store
                    code.writeline(DeferredLine(s.buf.name, "tl.debug_barrier()"))
                k._handle_pdl_before_access(code, s.buf.name, consider_reads=True)
                code.writeline(DeferredLine(s.buf.name, line))
                # a combo sub-kernel's op trace (CSEProxy.store records it on
                # Inductor's path; the shared-body decision compares it)
                k.trace_ptr[s.buf.name] = ptr
                k.record_op_trace("store", (s.buf.name, index, v, s.mode), {})

    def entering(self, code: IndentedBuffer, v: Any, shape: Any = None) -> Any:
        """A value entering a reduction that is narrower than the tile it
        reduces over (a constant, a row) is broadcast to it once, a fold's to
        its accumulator's shape: it would otherwise reduce to a single lane. A
        value already on the tile enters as it is (TritonKernel.reduction
        broadcasts every one; Triton drops the no-op)."""
        k = self.k
        if v in self.entered:
            return v
        if shape is None:
            if not k.parity:
                # a generalized kernel's dense tile spans sibling loops' dims
                return v
            shape = k.dense_size_list()
        shape = tuple(shape)
        if v.shape is not None and tuple(map(str, v.shape)) == tuple(map(str, shape)):
            self.entered.add(v)
            return v
        expr = f"tl.broadcast_to({v}, [{', '.join(map(str, shape))}])"
        out = k.cse.generate(code, expr, dtype=v.dtype, shape=shape)
        self.entered.add(out)
        return out

    def _upcast(self, v: Any) -> Any:
        if v.dtype in (torch.float16, torch.bfloat16):
            return V.ops.to_dtype(v, torch.float32)
        return v

    def collapses(self, env: Env, s: Reduce) -> bool:
        """A Reduce over a loop dim placed after that loop collapses its
        results; one inside the loop (a per-step chunk) or over tile dims
        reduces a whole tile."""
        inside = [e.loop.dim for e in env.chain() if e.loop is not None]
        return any(self.p.is_loop(d) and d not in inside for d in s.axes)

    def reduce(self, env: Env, s: Reduce) -> None:
        """TritonKernel.reduce_tile per axis, innermost first; a small-float
        reduction is computed and returned in float32 (the store converts).
        A whole-tile reduce casts to the result dtype inline and is when an
        argreduce's two-pass helper pays off."""
        from ..codegen.triton import ARG_REDUCTION_TYPES, get_triton_reduction_function

        k = self.k
        whole = not self.collapses(env, s)
        code = env.code
        vals = [self._upcast(self.val[v]) for v in values(s.value)]
        outs = values(s.out)
        step = env.loop is not None and env.loop.dim is self.chunked
        chunked = self.chunked
        if step and chunked is not None and any(d is chunked for d in s.axes):
            # the per-step chunk of a chunked grid loop, as codegen_body
            # spells it: the plain reduce along the chunk axis, unbroadcast
            # and uncast (the carry is [1, R0_BLOCK], the fold broadcasts);
            # the split move's tile reduce takes the whole-tile path
            (v,), (out,), axis = vals, outs, self.k.axis[chunked]
            fn = get_triton_reduction_function(s.rtype)
            shape = tuple(x for i, x in enumerate(v.shape) if i != axis)
            res = k.cse.generate(code, f"{fn}({v}, {axis})", dtype=v.dtype, shape=shape)
            self.val[out] = res
            self.entered.add(res)
            return
        if whole:
            vals = [self.entering(code, v) for v in vals]
        out_dtypes = [
            torch.float32 if o.dtype in (torch.float16, torch.bfloat16) else o.dtype
            for o in outs
        ]
        arg = s.rtype in ARG_REDUCTION_TYPES
        if arg and whole and vals[1].shape != vals[0].shape:
            # tl.reduce wants equal shapes: the lane index spans the reduced
            # dims only (TritonKernel's tl.broadcast_to(rindex, value.shape))
            v, i = vals
            expr = f"tl.broadcast_to({i}, {v}.shape)"
            vals[1] = k.cse.generate(code, expr, dtype=i.dtype, shape=v.shape)
        # a reduced dim is a tile axis (the realization gives it one)
        dims = sorted(s.axes, key=lambda d: -cast(int, k.axis[d]))
        for d in dims:
            last = d is dims[-1]
            # TritonKernel's final_reduction casts the result inline
            dtype = out_dtypes[0] if (last and whole) or len(outs) > 1 else None
            out = None
            src_dtype = vals[0].dtype
            shape = tuple(
                "1" if i == k.axis[d] else x for i, x in enumerate(vals[0].shape)
            )
            if arg and last:
                out = tuple(k.cse.newvar(dtype=dt, shape=shape) for dt in out_dtypes)
            elif src_dtype is torch.bool and not whole:
                # TritonKernel.reduction's `src_dtype == torch.bool` branch: a
                # bool loop accumulator is cast to int8 ahead of its final
                # reduce (tl.reduce once refused int1) and the result var is
                # typed bool, so no conversion follows; a spelling, not a move
                if arg or len(vals) != 1:
                    raise NotImplementedError(
                        f"schedule_tree: bool loop result of {s.rtype}"
                    )
                acc = k.cse.generate(
                    code,
                    f"{vals[0]}.to(tl.int8)",
                    dtype=torch.int8,
                    shape=vals[0].shape,
                )
                vals, out = [acc], (k.cse.newvar(dtype=torch.bool, shape=shape),)
            res = k.reduce_tile(
                code, s.rtype, src_dtype, tuple(vals), dtype, k.axis[d], out, whole
            )
            vals = list(res)
        for o, v, dt in zip(outs, vals, out_dtypes):
            if dt is None:
                raise AssertionError(f"reduce result {o} has no dtype")
            self.val[o] = v if v.dtype == dt else V.ops.to_dtype(v, dt)
            # a reduce result is never re-broadcast (a per-step chunk enters
            # its Fold as is, TritonKernel folds the chunk unbroadcast)
            self.entered.add(self.val[o])

    def splat(self, code: IndentedBuffer, s: Splat) -> None:
        k, shape = self.k, self.tile_shape(s.dims)
        outs = values(s.out)
        # the init constants, one per accumulator component
        consts: tuple[Any, ...] = (
            tuple(s.value) if isinstance(s.value, (tuple, list)) else (s.value,)
        )
        for out, val in zip(outs, consts):
            dt = out.dtype
            if dt is None:
                raise AssertionError(f"accumulator {out} has no dtype")
            if s.scan:
                expr = k.scan_acc_init_expr(dt)
            else:
                expr = f"tl.full([{', '.join(shape)}], {constant_repr(val)}, {triton_type(dt)})"
            name = self.acc_name.get(out)
            if (
                name is not None
                and self.chunked is not None
                and self.k.axis[self.chunked] == 0
                and len(shape) == 2
                and shape[0] == "1"
            ):
                # codegen_body's mix-order carry init
                expr = f"tl.full([{shape[1]}], {constant_repr(val)}, {triton_type(dt)})[None, :]"
            if name is None:
                self.val[out] = k.cse.generate(code, expr, dtype=dt, shape=tuple(shape))
            else:
                code.writeline(f"{name} = {expr}")
                self.val[out] = k.create_cse_var(
                    name, ValueRanges.unknown(), dt, tuple(shape)
                )

    def fold(self, env: Env, code: IndentedBuffer, s: Fold) -> None:
        """TritonKernel.fold rebinds the accumulators in place, which is what
        a Fold that is its slot's yield and the iter arg's only use means; a
        plain Fold read elsewhere gets a fresh value."""
        k = self.k
        accs = tuple(self.val[a] for a in values(s.acc))
        vals = tuple(
            self.entering(code, self._upcast(self.val[v]), accs[0].shape)
            for v in values(s.value)
        )
        outs = values(s.out)
        mask = None if s.mask is None else str(self.val[s.mask])
        if all(o in self.inplace_folds for o in outs):
            first = None
            if s.rtype == "welford_reduce":
                loop = env.loop
                if loop is None:
                    raise AssertionError("welford_reduce fold outside a loop")
                # Inductor's flattened loop offset when the kernel defines it
                offset = "roffset" if self.rflat else f"{loop.dim.name}offset"
                first = f"{offset} == 0"
            res = k.fold(code, s.rtype, vals[0].dtype, accs, vals, mask, first=first)
            for o, r in zip(outs, res):
                self.val[o] = r
            return
        if len(accs) != 1:
            raise NotImplementedError(
                "schedule_tree: a tuple fold read outside its loop"
            )
        (acc,), (v,) = accs, vals
        # a string, or the ops handler's variable (then generate returns it)
        expr: Any = ir.get_reduction_combine_fn(s.rtype, v.dtype)(acc, v)
        shape = tuple(a if str(b) == "1" else b for a, b in zip(acc.shape, v.shape))
        if mask is not None:
            # TritonKernel's spelling: combine, then keep acc off the mask
            new = k.cse.generate(code, expr, dtype=acc.dtype, shape=shape)
            expr = f"tl.where({mask}, {new}, {acc})"
        self.val[s.out] = k.cse.generate(code, expr, dtype=acc.dtype, shape=shape)

    def along(self, s: Scan | Sort) -> None:
        """TritonKernel.scan / sort (they write to the kernel's compute
        buffer): the scan's combine is the rtype's table combine, the raw fn
        the lowering's cumsum / cumprod pass, so _lift_helper spells the same
        helper."""
        k = self.k
        vals = tuple(self.val[v] for v in values(s.value))
        if any(o.dtype is None for o in values(s.out)):
            raise AssertionError(f"{type(s).__name__} result without a dtype")
        dtypes: tuple[torch.dtype, ...] = tuple(
            cast(torch.dtype, o.dtype) for o in values(s.out)
        )
        if isinstance(s, Scan):
            fn = ir.REDUCTION_COMBINE_FN[s.rtype]

            def combine(a: Any, b: Any) -> Any:
                return tuple(fn(x, y) for x, y in zip(a, b))

            # TritonKernel.scan's partial scan alone: the carry of a looped
            # scan is the IR's (a Loop slot, LastLane, Step, two wheres)
            dtypes = tuple(upcast_compute_type(dt) for dt in dtypes)
            masks = k.scan_masks()
            if k._load_mask:
                raise AssertionError("ops.scan not supported inside ops.masked")
            wide = [k.scan_broadcast(v, dt) for v, dt in zip(vals, dtypes)]
            res = k.scan_partial(dtypes, combine, wide, masks)
        else:
            res = k.sort(dtypes, vals, s.stable, s.descending)
        for o, r in zip(values(s.out), res):
            self.val[o] = r

    def last_lane(self, s: LastLane) -> None:
        """TritonKernel.scan's select of the block's last lane; the base and
        block names are the flattened ones in a parity kernel, the dim's own
        otherwise (the rflat rule)."""
        p = s.axis.name
        base, block = (
            ("rbase", "RBLOCK") if self.rflat else (f"{p}base", f"{p.upper()}BLOCK")
        )
        self.val[s.out] = self.k.scan_last_lane(self.val[s.value], base, block)

    def step(self, s: Step) -> None:
        """The loop's iteration predicate, spelled inline where it is read
        (`roffset > 0`, as TritonKernel.scan writes it): a variable named by
        its text, no line."""
        offset = "roffset" if self.rflat else f"{s.dim.name}offset"
        self.val[s.out] = self.k.create_cse_var(
            f"{offset} > 0", ValueRanges.unknown(), torch.bool, ()
        )

    def loop(self, env: Env, lp: Loop) -> None:
        """The loop body is built in a child env and spliced into the parent
        afterwards, so anything the body defines in the parent (an entry of a
        top-level dim first used in the body) precedes the loop. The body's
        CSE scope goes with its env: the parent's entries stay valid after
        the loop, the body's are never read from outside (the IR's regions)."""
        k, d = self.k, lp.dim
        p, block, tree = d.name, self.block_name(d), self.tree_of[d]
        inits = IndentedBuffer()
        for arg, init in zip(lp.iter_args, lp.inits):
            name, v = self.acc_name[arg], self.val[init]
            if str(v) != name:
                inits.writeline(f"{name} = {v}")
                v = k.create_cse_var(name, ValueRanges.unknown(), v.dtype, v.shape)
            self.val[arg] = v
        if self.p.chunk_of(d) is not None:
            self.chunk_loop(env, lp, inits)
            return
        child = Env(env, lp)
        k.active.add(p)
        self.bind(child)
        k.iteration_ranges_codegen_header(tree, child.code)
        if self.rflat and d is self.inner[-1]:
            k.codegen_reduction_indices(child.code)
        self.region(child, lp.body)
        for arg, y in zip(lp.iter_args, lp.yields):
            if str(self.val[y]) != str(self.val[arg]):
                child.code.writeline(f"{self.val[arg]} = {self.val[y]}")
        k.active.discard(p)
        env.code.splice(inits)
        stages = ""
        if torch.version.hip and get_triton_version() > (3, 2):
            stages = ", num_stages = 2"
        env.code.writeline(f"for {p}offset in tl.range(0, {p}numel, {block}{stages}):")
        with env.code.indent():
            env.code.splice(child.code)
        self.bind(env)
        for arg, r in zip(lp.iter_args, lp.results):
            v = self.val[arg]
            if d not in r.dims and self.n_uses[r] > 0:
                # a per-step carry that is read after the loop: TritonKernel
                # names it there (post_loop_combine's `result = acc`, in
                # reduction order; a full-tile Reduce's lines would follow in
                # loc order, but no kernel mixes the two under the scalar
                # gate); a reduction's carry hints the autotuner (a looped
                # scan's carry is read by nothing and hints nothing); a
                # full-tile carry feeds its Reduce by name
                out = k.cse.newvar(dtype=v.dtype, shape=v.shape)
                env.code.writeline(f"{out} = {v}")
                if r in self.reduction_carries:
                    k.autotune_hints.add(AutotuneHint.SCALAR_ACCUMULATORS)
                v = out
            self.val[r] = v

    def chunk_loop(self, env: Env, lp: Loop, inits: IndentedBuffer) -> None:
        """The loop over the program's chunk of a chunked grid dim, as
        codegen_body's mix-order branch spells it: the dim's tail mask and the
        next step's index open each step, its entries come at first use; the
        carries are final after the loop (no post-loop combine, no
        scalar-accumulator hint)."""
        d = lp.dim
        p, block, tree = d.name, self.block_name(d), self.tree_of[d]
        child = Env(env, lp)
        self.bind(child)
        if self.real.tails[d.name]:
            child.code.writeline(f"{tree.mask_name()} = {tree.name} < {p}numel")
        # the next step's index is computed at the top of the step, as
        # codegen_body's mix-order branch advances it ahead of the loads (the
        # pipeliner sees the next addresses early), but into its own name:
        # every entry of the step, including one the kernel derives while
        # spelling a statement, reads this step's index
        nxt = f"{tree.name}_next"
        child.code.writeline(f"{nxt} = {tree.name} + {block}")
        self.region(child, lp.body)
        for arg, y in zip(lp.iter_args, lp.yields):
            if str(self.val[y]) != str(self.val[arg]):
                child.code.writeline(f"{self.val[arg]} = {self.val[y]}")
        child.code.writeline(f"{tree.name} = {nxt}")
        env.code.splice(inits)
        env.code.writeline(f"split_size = min(RSPLIT_SIZE, {p}numel - {p}offset)")
        env.code.writeline(
            f"for _ in tl.range(0, split_size, {block}, num_stages=NUM_STAGES):"
        )
        with env.code.indent():
            env.code.splice(child.code)
        self.bind(env)
        for arg, r in zip(lp.iter_args, lp.results):
            self.val[r] = self.val[arg]


class TreeComboKernel(ComboKernel):
    """Inductor's ComboKernel over the tree's Adapters: partition, dispatch,
    heuristics, meta, static numels, block baking, the shared-body form and
    the launch are its own code; each sub-kernel's body is the Emitter's
    root buffer, spliced by `Adapter.codegen_body` when ComboKernel asks
    for it (`Emitter.source(body_only=True)` leaves it on the Adapter).
    `call_kernel` names the shadow record the hook appended."""

    record: Any = None

    def call_kernel(self, name: str) -> None:
        if self.record is not None:
            self.record.kernel_name = name
        super().call_kernel(name)


__all__ = ["Adapter", "Emitter", "TreeComboKernel"]
