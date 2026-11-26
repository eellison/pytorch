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

import dataclasses
from typing import Any, TYPE_CHECKING

import sympy

import torch
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.value_ranges import ValueRanges
from torch.utils._triton import get_triton_version

from .. import config, ir
from ..codegen.common import CSEVariable, DeferredLine
from ..codegen.simd import constant_repr, IterationRangesRoot
from ..codegen.simd_kernel_features import SIMDKernelFeatures
from ..codegen.triton import is_sympy_integer_like, TritonKernel, TritonSymbols
from ..codegen.triton_utils import config_of, should_unwrap_unspec_arg
from ..utils import (
    DelayReplaceLine,
    IndentedBuffer,
    Placeholder,
    ScopedDict,
    sympy_product,
    sympy_subs,
    triton_type,
)
from ..virtualized import V
from .loopir import (
    Dim,
    Fold,
    Index,
    Load,
    Loop,
    Mask,
    Masked,
    Op,
    Param,
    Partial,
    Program,
    Reduce,
    Splat,
    Store,
    uses,
    Value,
    values,
)
from .structure import FINALIZE_OPS


if TYPE_CHECKING:
    from .realization import Realization

_GRID_PREFIXES = ("x", "y", "z")
_INNER_PREFIXES = ("r0_", "r1_", "r2_", "r3_")


def _identity_for(constant: Any, src_dtype: torch.dtype, dtype: torch.dtype) -> Any:
    """TritonKernel.reduction's update_constant_dtype: an integer identity at
    the source dtype's limit moves to the value dtype's limit."""
    if src_dtype.is_floating_point or src_dtype == torch.bool:
        return constant
    if src_dtype == dtype or constant == 0:
        return constant
    if constant == torch.iinfo(src_dtype).max:
        return torch.iinfo(dtype).max
    if constant == torch.iinfo(src_dtype).min:
        return torch.iinfo(dtype).min
    return constant


def assign_prefixes(prog: Program) -> dict[Dim, str]:
    grid = [d for d in prog.dims if d.kind == "grid"]
    inner = [d for d in prog.dims if d.kind != "grid"]
    if len(grid) > len(_GRID_PREFIXES) or len(inner) > len(_INNER_PREFIXES):
        raise NotImplementedError(
            f"schedule_tree: {len(grid)} grid / {len(inner)} inner dims"
        )
    out = dict(zip(grid, _GRID_PREFIXES))
    out.update(zip(inner, _INNER_PREFIXES))
    return out


@dataclasses.dataclass(eq=False)
class Env:
    """One nesting level of the kernel body: the top level or a loop body.
    Owns the code of that level, TritonKernel's per-body buffers (combine:
    the finals of a loop just closed, its post_loop_combine; header: index
    entries, masks, reduction stores and whatever precedes a loop; then
    loads, compute, stores, post), the CSE scope over the parent's, and the
    dims bound here. A value is defined in one env and used from it or its
    ancestors."""

    parent: Env | None
    dims: list[Dim]  # bound at this level
    loop: Loop | None = None  # the loop this env is the body of
    code: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    combine: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    header: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    loads: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    compute: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    stores: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    post: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    scope: Any = None  # CSE cache, scoped over the parent's
    masks: dict[Dim, Any] = dataclasses.field(default_factory=dict)  # bound here
    emitted: OrderedSet[Any] = dataclasses.field(default_factory=OrderedSet)  # entries

    def __post_init__(self) -> None:
        if self.scope is None:
            self.scope = {} if self.parent is None else ScopedDict(self.parent.scope)

    @property
    def active(self) -> list[Dim]:
        """Dims bound in this env and its ancestors."""
        return (self.parent.active if self.parent else []) + self.dims

    def mask_names(self) -> OrderedSet[str]:
        """The range-tree masks bound in this env and its ancestors."""
        out = self.parent.mask_names() if self.parent else OrderedSet()
        out |= OrderedSet(str(m) for m in self.masks.values())
        return out

    def is_tree_mask(self, v: Any) -> bool:
        """A bound mask or a conjunction of bound masks (TritonKernel's own
        mask strings, which need no `other` and are spelled inline)."""
        return v is not None and all(
            n in self.mask_names() for n in str(v).split(" & ")
        )

    def chain(self) -> list[Env]:
        return (self.parent.chain() if self.parent else []) + [self]

    def flush(self) -> None:
        bufs = (
            self.combine,
            self.header,
            self.loads,
            self.compute,
            self.stores,
            self.post,
        )
        for b in bufs:
            self.code.splice(b)
            b.clear()


class Adapter(TritonKernel):
    """TritonKernel hosting the ops handler, CSE, args and indexing for a
    Program; its range trees are the Program's dims, and its prologue, body
    and assembly are the Emitter's."""

    def __init__(self, prog: Program, nodes: list[Any], real: Realization) -> None:
        self.prog = prog
        self.real = real
        # Inductor-shaped: Inductor's text (its section order, flattened
        # reduction index, store placement); the generalized branch takes
        # Inductor's dims, kwargs and decorator with the tree's body rules
        self.parity = real.inductor is not None and not real.inductor.generalized
        self.active: OrderedSet[str] = OrderedSet()  # prefixes live in the region
        self.tree_env: Env | None = None  # the env being emitted
        self.root: Env | None = None
        inner = [d for d in prog.dims if d.kind != "grid"]
        if real.inductor is not None:
            self.prefixes = {d: d.name for d in prog.dims}
            numels, kwargs = real.inductor.tiling, real.inductor.kernel_kwargs
        else:
            self.prefixes = assign_prefixes(prog)
            # TritonKernel's convention: a pointwise kernel has r0_numel 1
            numels = {self.prefixes[d]: d.extent for d in prog.dims}
            numels.setdefault("r0_", sympy.S.One)
            numel = sympy_product(d.extent for d in prog.grid)
            rnumel = sympy_product(d.extent for d in inner)
            kwargs = {
                "features": SIMDKernelFeatures(list(nodes), numel, rnumel),
                "override_persistent_reduction": bool(inner)
                and all(d.kind == "tile" for d in inner),
                "override_cooperative_reduction": False,
            }
        self.loop_prefixes = OrderedSet(
            self.prefixes[d] for d in prog.dims if d.kind == "seq"
        )
        self.tails = {self.prefixes[d]: real.tails[d.name] for d in prog.dims}
        super().__init__(numels, **kwargs)
        if real.inductor is not None and real.inductor.generalized:
            self.no_x_dim = real.inductor.no_x_dim
            self.min_blocks = dict(real.inductor.min_blocks)

    def construct_range_trees(
        self, pid_cache, inside_reduction, is_reduction, numels, no_x_dim
    ):
        trees = []
        for i, d in enumerate(self.prog.dims):
            prefix = self.prefixes[d]
            grid_dim = _GRID_PREFIXES.index(prefix) if d.kind == "grid" else None
            trees.append(
                IterationRangesRoot(
                    f"{prefix}index",
                    d.extent,
                    prefix,
                    i if grid_dim is None else grid_dim,
                    self,
                    pid_cache or {},
                    is_loop=d.kind == "seq",
                    tensor_dim=d.axis,
                    grid_dim=grid_dim,
                    has_zdim="z" in numels,
                )
            )
        return trees

    # TritonKernel writes rnumel/RBLOCK and the range-tree headers when it is
    # constructed; here Emitter.prologue writes them, per dim, into its Env.
    def codegen_range_tree(self):
        pass

    def codegen_reduction_numels(self, buffer):
        pass

    def emit_entry(self, entry):
        # an entry is spelled once per Env that binds its dim: a loop-dim
        # entry in each loop body that uses it, the rest once at the top
        if self.tree_env is None or self.root is None:
            raise AssertionError("entries are emitted inside an Env")
        env = self.tree_env if entry.prefix in self.loop_prefixes else self.root
        if entry in env.emitted:
            return
        env.emitted.add(entry)
        env.header.writeline(
            f"{entry.name} = {self.kexpr(self.rename_indexing(entry.expr))}"
        )

    def active_range_trees(self):
        return [t for t in self.range_trees if t.prefix in self.active]

    def _has_constant_mask(self, tree):
        return not self.tails[tree.prefix]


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
        self.k = Adapter(prog, nodes, real)
        self.prefix = self.k.prefixes
        self.configs = real.configs
        self.tree_of = dict(zip(prog.dims, self.k.range_trees))
        self.inner = [d for d in prog.dims if d.kind != "grid"]
        # Inductor's flattened reduction index (rbase, roffset, rindex) is
        # part of its kernels; nothing here reads it, and the tree's tiles
        # may exceed Triton's tensor numel, so the tree's kernels omit it
        self.rflat = self.k.parity and bool(self.inner)
        self.val: dict[Any, Any] = {}
        self.entry: dict[Index, Any] = {}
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
        self.loop_results: OrderedSet[Value] = OrderedSet()
        self.entered: OrderedSet[Any] = (
            OrderedSet()
        )  # values broadcast on reduction entry

    # ---------------------------------------------------------------- kernel

    def block_name(self, d: Dim) -> str:
        return f"{self.prefix[d].upper()}BLOCK"

    def define_entry(self, ix: Index) -> None:
        """Entries are defined up front, not at first use as in Inductor, so
        SIMDKernel.codegen_indexing's host-side precompute of symbolic
        products (ps0 = 384*s0) is applied here."""
        e = self.entry[ix]
        sv = V.graph.sizevars
        reps = {ps: sv.lookup_precomputed_size(ps) for ps in e.precomputed_args()}
        if reps:
            e.expr = sympy_subs(e.expr, reps)
        e.codegen()

    def source(self) -> str:
        k, p = self.k, self.p
        with k:
            if self.inplace:
                for n in self.nodes:
                    n.decide_inplace_update()
            for ix in p.indices:
                e = self.tree_of[ix.dim].lookup(ix.divisor, ix.length)
                self.entry[ix], self.sub[ix.sym] = e, e.symbol()
            k.active = OrderedSet(self.prefix[d] for d in p.dims if d.kind != "seq")
            k.num_reduction = p.n_reductions
            k.must_keep_buffers |= p.materialized
            # inputs first: a read of a storage the kernel also overwrites
            # (mutation) must get its own in_ptr, as it does in Inductor where
            # the reader node is codegen'd before the writer; KernelArgs.input
            # would otherwise hand back the out_ptr registered for the write
            for prm in sorted(p.params, key=lambda q: q.role != "in"):
                self.declare(prm)
            self.plan_loops(p.body, uses(p.body))
            root = Env(None, [d for d in p.dims if d.kind != "seq"])
            k.root = k.tree_env = root
            self.prologue(root)
            for ix in p.indices:
                if ix.dim.kind != "seq":
                    self.define_entry(ix)
            self.region(root, p.body)
            k.tree_env = None
        # kernel-local buffers were removed on exit; the signature follows
        with V.set_kernel_handler(k):
            k.active = OrderedSet(self.prefix.values())
            return self.assemble(root.code)

    def prologue(self, env: Env) -> None:
        """TritonKernel's prologue, per dim: rnumel and RBLOCK, each dim's
        index and mask (a seq dim's base; its index is the loop body's), then
        the flattened reduction index."""
        k = self.k
        if self.inner:
            TritonKernel.codegen_reduction_numels(k, env.header)
        for d in self.p.dims:
            tree = self.tree_of[d]
            if d.kind == "seq":
                base = k.iteration_ranges_ranges_code(tree)
                env.header.writeline(f"{self.prefix[d]}base = {base}")
            else:
                k.iteration_ranges_codegen_header(tree, env.header)
        if not self.rflat:
            return
        if k.loop_prefixes:
            bases = k._get_reduction_symbols("base", integer=True, nonnegative=True)
            rbase = k.index_to_str(k._flatten_reduction_indices(bases))
            env.header.splice(f"rbase = {rbase}")
        else:
            k.codegen_reduction_indices(env.header)

    def static_numels(self, code: IndentedBuffer) -> None:
        """TritonKernel.codegen_static_numels: a static numel is restated as
        a constant; a persistent dim's block and a scalar grid dim's block
        are constexprs."""
        k, sv = self.k, V.graph.sizevars
        for d in self.p.dims:
            tree, block = self.tree_of[d], self.block_name(d)
            numel = sv.simplify(tree.numel)
            if isinstance(numel, (sympy.Integer, int)):
                code.writeline(f"{tree.prefix}numel = {int(numel)}")
            if tree.is_reduction and k.persistent_reduction:
                val = k._get_persistent_reduction_block(tree.numel)
                code.writeline(f"{block}: tl.constexpr = {val}")
            elif d.kind == "grid" and d.axis is None:
                code.writeline(f"{block}: tl.constexpr = 1")

    def assemble(self, body: IndentedBuffer) -> str:
        """TritonKernel.codegen_kernel around the Emitter's body."""
        k = self.k
        size_hints = k.size_hints()
        argdefs, signature, mutated_args = k.kernel_signature()
        triton_meta, inductor_meta = k.kernel_meta(argdefs, signature, mutated_args)
        if not k.uses_tma:
            inductor_meta.pop("tma_min_block_sizes", None)
        k._filter_pdl(body)
        triton_meta["configs"] = [
            config_of(
                signature,
                skip_cpp_wrapper_input_tensor_alignment=True,
                pointer_range_override=k.pointer_range_override(),
            )
        ]
        k.triton_meta, k.inductor_meta = triton_meta, inductor_meta
        code = IndentedBuffer()
        code.splice(k.gen_common_triton_imports())
        driver = "cpu" if V.graph.get_current_device_or_throw().type == "cpu" else "gpu"
        code.splice(f"triton_helpers.set_driver_to_{driver}()")
        for helper in k.helper_functions:
            code.writeline("")
            code.splice(helper)
        if self.real.inductor is not None:
            decorator = k.heuristics_decorator(
                size_hints, signature, triton_meta, inductor_meta
            )
        else:
            decorator = self.tree_decorator(triton_meta, inductor_meta)
        code.splice(decorator)
        code.writeline(
            f"def {Placeholder.KERNEL_NAME}({', '.join(x.full_name() for x in argdefs)}):"
        )
        with code.indent():
            self.static_numels(code)
            for old, new in k.args.aliases():
                code.writeline(f"{old} = {new}")
            code.splice(k._named_constant_defs)
            code.splice(body)
        return code.getvalue()

    def tree_decorator(self, triton_meta: Any, inductor_meta: Any) -> str:
        """The realization's configs over the blocks kernel_signature made
        arguments (every block but a persistent dim's)."""
        k = self.k
        tunable = [
            d
            for d in self.p.dims
            if d.axis is not None
            and not (self.tree_of[d].is_reduction and k.persistent_reduction)
        ]
        cfgs = []
        for c in self.configs:
            cfg = {self.block_name(d): c.blocks[d.name] for d in tunable}
            cfg.update(num_warps=c.num_warps, num_stages=c.num_stages)
            cfgs.append(cfg)
        inductor_meta = {
            **inductor_meta,
            "tiling_scores": {
                self.prefix[d]: self.real.scores.get(d.name, 0) for d in self.p.dims
            },
        }
        return f"""
            @triton_heuristics.schedule_tree(
                configs={cfgs!r},
                filename=__file__,
                triton_meta={triton_meta!r},
                inductor_meta={inductor_meta!r}
            )
            @triton.jit
        """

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
            # same-dtype workspaces share one allocation, at element offsets
            self.workspace[prm] = k.args.workspace(
                sympy.Mul(*prm.shape), False, dtype=prm.dtype
            )
        elif prm.role == "size":
            pass  # rename_indexing registers size symbols on use, as TritonKernel
        else:
            raise NotImplementedError(f"schedule_tree: {prm.role} param {prm.name}")

    def plan_loops(self, stmts: list[Any], n_uses: Any) -> None:
        for s in stmts:
            if isinstance(s, Loop):
                self.loop_results.update(s.results)
                folds = {
                    o: f for f in s.body if isinstance(f, Fold) for o in values(f.out)
                }
                for arg, init, y in zip(s.iter_args, s.inits, s.yields):
                    name = f"_acc{self.nacc}"
                    self.nacc += 1
                    self.acc_name[arg] = name
                    if n_uses[init] == 1:
                        self.acc_name[init] = name
                    f = folds.get(y)
                    if f is not None and arg in values(f.acc) and n_uses[arg] == 1:
                        self.inplace_folds.add(y)
                self.plan_loops(s.body, n_uses)

    def call_kernel(self, name: str) -> None:
        self.k.call_kernel(name, deallocate_ws=False)
        self.finalize_partials()
        self.k.deallocate_workspaces()

    def finalize_partials(self) -> None:
        """The cross-program half of a split reduction: reduce the per-program
        partials in the wrapper (as the mix-order path does)."""
        wrapper = V.graph.wrapper_code
        sv = wrapper.codegen_python_sizevar
        # same-shaped partials sit back to back in one pooled workspace:
        # reduce them with a single launch
        groups: list[list[Partial]] = []
        for buf, part in self.p.partials.items():
            if buf in V.graph.removed_buffers:
                continue
            g = groups[-1] if groups else None
            if g is not None:
                prev = g[-1]
                _, outer0, off0 = self.workspace[prev.ws]
                _, outer1, off1 = self.workspace[part.ws]
                same = (
                    outer0 == outer1
                    and off1 == off0 + sympy.Mul(*prev.ws.shape)
                    and (prev.ws.shape, prev.rtype) == (part.ws.shape, part.rtype)
                )
                if same:
                    g.append(part)
                    continue
            groups.append([part])
        for gi, g in enumerate(groups):
            first = g[0]
            _, outer, off = self.workspace[first.ws]
            parts, numel = (sv(x) for x in first.ws.shape)
            op = FINALIZE_OPS[first.rtype]
            end = sv(off + len(g) * sympy.Mul(*first.ws.shape))
            if len(g) == 1:
                results = [f"{outer}[{off}:{end}].view({parts}, {numel}).{op}(dim=0)"]
            else:
                red = f"{outer}_{op}{gi}"
                wrapper.writeline(
                    f"{red} = {outer}[{off}:{end}].view({len(g)}, {parts}, {numel}).{op}(dim=1)"
                )
                results = [f"{red}[{i}]" for i in range(len(g))]
            for part, reduced in zip(g, results):
                buffer = V.graph.get_buffer(part.buf)
                shape = [sv(s) for s in buffer.get_layout().size]
                reduced += f".view([{', '.join(shape)}])"
                if part.dtype != part.ws.dtype:
                    reduced += f".to({part.dtype})"
                spec = buffer.get_output_spec()
                if type(spec) not in (ir.FixedLayout, ir.FlexibleLayout):
                    raise NotImplementedError(
                        f"schedule_tree: partial output spec {type(spec).__name__}"
                    )
                wrapper.writeline(f"{part.buf} = {reduced}")
                wrapper.allocated.add(part.buf)

    # ---------------------------------------------------------------- dims / masks

    def tile_shape(self, dims: list[Dim]) -> tuple[str, ...]:
        shape = ["1"] * self.k.triton_tensor_ndim()
        for d in dims:
            if d.axis is not None:
                shape[d.axis] = self.block_name(d)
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

    def bind(self, env: Env, ordered: bool = False) -> None:
        """Point the kernel's buffers and CSE scope at `env`. `ordered`: every
        statement goes to the header in program order (what precedes a loop at
        the top level is written straight to TritonKernel's body)."""
        k = self.k
        k.tree_env = env
        k.cse._cache = env.scope
        if ordered:
            k.loads = k.compute = k.stores = env.header
        else:
            k.loads, k.compute, k.stores = env.loads, env.compute, env.stores

    def region(self, env: Env, stmts: list[Any]) -> None:
        """TritonKernel's layout per body: index entries and masks, then loads,
        compute, stores, post; a nested loop flushes what precedes it. A load
        under a computed predicate stays in compute order."""
        looped = any(d.kind == "seq" for d in self.p.dims)
        ordered = env.parent is None and looped  # until the first loop
        for s in stmts:
            if isinstance(s, Loop):
                # the segment's own loads / compute / stores, then the loop's
                # preamble in record order (TritonKernel's body writes while
                # walking the loop's section), then the loop
                env.flush()
                for ps in s.preamble:
                    self.bind(env, True)
                    self._stmt(env, ps)
                env.flush()
                self.loop(env, s)
                ordered = False
                continue
            self.bind(env, ordered)
            self._stmt(env, s)
        env.flush()

    def _stmt(self, env: Env, s: Any) -> None:
        k = self.k
        if True:
            if isinstance(s, Op):
                self.op(s)
            elif isinstance(s, Load):
                # a load under a computed mask or an ops.masked predicate
                # follows the mask (TritonKernel.get_load_buffer's tmpmask), a
                # gather its index value (TritonKernel.indirect_load)
                pure = s.mask is None or env.is_tree_mask(self.val[s.mask])
                pure = pure and k._load_mask is None
                gathered = any(x in self.p.indirect for x in s.index.free_symbols)
                self.load(k.loads if pure and not gathered else k.compute, s)
            elif isinstance(s, Masked):
                self.masked(env, s)
            elif isinstance(s, Store):
                # TritonKernel's post_loop_store: a reduction node's store comes
                # last in a persistent kernel and right after the post-loop
                # reduces (before the outside nodes) in a looped one
                buf = k.stores
                if s.reduction and k.parity:
                    buf = env.post if k.persistent_reduction else env.header
                self.store(buf, s)
            elif isinstance(s, Mask):
                self.mask(env, s)
            elif isinstance(s, Splat):
                self.splat(k.compute, s)
            elif isinstance(s, Reduce):
                # a loop's result is reduced right after the loop (TritonKernel's
                # post_loop_combine), before the reduction stores and this
                # region's loads
                seq = all(d.kind == "seq" for d in s.axes)
                self.reduce(env.combine if seq else k.compute, s)
            elif isinstance(s, Fold):
                self.fold(env, k.compute, s)
            else:
                raise AssertionError(f"unknown statement {s!r}")

    def masked(self, env: Env, s: Masked) -> None:
        """TritonKernel.mask_loads: the body's statements see the predicate
        as `_load_mask` (their CSE key, need_dense, the integer-index mask and
        the `other` of a scalar load); `_load_other` stays None, `other` is
        each Load's own. TritonKernel.masked then drops the predicate from
        the result's mask_vars (the where path's result does it in `op`)."""
        k, pv = self.k, self.val[s.pred]
        saved = k._load_mask
        k._load_mask = pv
        try:
            for st in s.body:
                self._stmt(env, st)
        finally:
            k._load_mask = saved
        if s.direct:
            r = self.val[s.result]
            r.mask_vars = OrderedSet(
                m for m in r.mask_vars if m is not pv and str(m) != str(pv)
            )

    def op(self, s: Op) -> None:
        args = [self.arg(a) for a in s.args]
        if s.name == "load_seed":
            # CSEProxy.load_seed: tl.load(in_ptr + load_seed_offset), the index
            # lifted to a kernel argument; not counted in num_load
            self.val[s.out] = V.ops.load_seed(s.args[0].name, s.kwargs["offset"])
            return
        if s.name in ("rand", "randn", "randint64"):
            kw = {kk: self.arg(v) for kk, v in s.kwargs.items() if kk != "ndim"}
            self.val[s.out] = getattr(V.ops, s.name)(*args, **kw)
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
        if s.name == "where" and not isinstance(s.args[2], Value):
            v = args[1]
            if s.kwargs.get("full"):  # ops.masked's other, as TritonKernel.masked
                if v.bounds.is_bool:
                    args[2] = bool(args[2])
                args[2] = self.k.cse.generate(
                    self.k.compute,
                    f"tl.full({v}.shape, {constant_repr(args[2])}, {v}.dtype)",
                    dtype=v.dtype,
                    shape=v.shape,
                )
            else:  # a reduction identity, inline as TritonKernel.reduction
                v = self.entering(self.k.compute, v)
                c = _identity_for(args[2], s.kwargs["identity_dtype"], v.dtype)
                self.val[s.out] = self.k.cse.generate(
                    self.k.compute,
                    f"tl.where({args[0]}, {v}, {constant_repr(c)})",
                    dtype=v.dtype,
                    shape=v.shape,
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
        kwargs = {kk: self.arg(v) for kk, v in s.kwargs.items() if kk != "full"}
        self.val[s.out] = getattr(V.ops, s.name)(*args, **kwargs)
        v = self.val[s.out]
        if s.out.bounds is not None and isinstance(v, CSEVariable):
            # the recorded range reaches TritonKernel's variable before
            # indirect_indexing / check_bounds / masked read it (CSEProxy's
            # _bound_variable finds no node under the Emitter)
            v.bounds = v.bounds.tighten(s.out.bounds)
        if s.name == "where" and s.kwargs.get("full"):
            # TritonKernel.masked: the predicate is not a mask of the result
            # (it would otherwise ride along into every address computed from
            # it: a gathered store's or a bounds check's mask)
            self.val[s.out].mask_vars.discard(args[0])
            self.val[s.out].mask_vars.discard(str(args[0]))

    def load(self, code: IndentedBuffer, s: Load) -> None:
        """TritonKernel.load minus its mask inference: the program's mask is the
        operand, `other` is the program's. Eviction policy follows TritonKernel:
        evict_last for broadcast or uncoalesced loads, else evict_first unless
        the buffer is loaded again later in the kernel."""
        k, name = self.k, s.buf.name
        ptr = self.ptr.get(s.buf) or k.args.input(name)
        if s.again:
            # TritonKernel.load for a repeated read of a stored buffer: the
            # barrier is written, the tl.load line is a CSE hit (no new text,
            # no num_load); the value is the first read's
            code.writeline(DeferredLine(name, "tl.debug_barrier()"))
            return
        # CSEProxy.load counts a fresh load, but hands a gather to indirect_load
        # before counting it
        gathered = any(x in self.p.indirect for x in s.index.free_symbols)
        if not gathered:
            k.num_load += 1
        counts = k._load_counts
        counts[name] += 1
        dtype = V.graph.get_dtype(name)
        index = s.index.xreplace(self.sub)
        mask = None if s.mask is None else self.val[s.mask]
        saved = k.active
        # as TritonKernel: outside nodes see only the grid trees; loads of the
        # reduction (hoisted ones included) see every tree
        kinds = ("grid",) if not s.in_reduction else ("grid", "seq", "tile")
        k.active = OrderedSet(self.prefix[d] for d in self.p.dims if d.kind in kinds)
        try:
            self._load(code, s, ptr, name, dtype, index, mask, counts)
        finally:
            k.active = saved

    def _load(self, code, s, ptr, name, dtype, index, mask, counts) -> None:
        k = self.k
        gathered = any(x in self.p.indirect for x in s.index.free_symbols)
        scalar = is_sympy_integer_like(index)
        unspec = should_unwrap_unspec_arg(name)
        pred = k._load_mask
        tree_mask = k.tree_env is not None and k.tree_env.is_tree_mask(mask)
        if (
            pred is not None
            and not scalar
            and not unspec
            and (mask is None or tree_mask)
        ):
            # under an ops.masked predicate TritonKernel.indexing takes its
            # own need_dense / reduction-invariant path and adds the predicate
            # to the range-tree masks of the address; the program's lanes and
            # its dense / invariant proofs must agree with what it infers
            indexing = k.indexing(
                index, block_ptr=False, allow_reduction_invariant_indexing=True
            )
            self._check_lanes(s, name, index, mask, pred, indexing)
        else:
            # a dense Load takes TritonKernel.indexing's need_dense path: the
            # address broadcast to the active trees' tile when it does not
            # span them all (the program's mask stays the operand)
            indexing = k.indexing(
                index, override_mask=mask, block_ptr=False, dense_indexing=s.dense
            )
        rindex = indexing.has_rindex()
        # as TritonKernel: `other` only when a reduction index or a predicate
        # beyond the range trees' own masks is involved
        other = ""
        if indexing.has_mask() and (rindex or not tree_mask or pred is not None):
            other = f", other={constant_repr(s.other)}"
        coalesced = any(st == 1 for st in k.get_strides_of_load(index).values())
        make_line: Any = lambda line: line  # noqa: E731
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
            if k.is_broadcasted(index) or not coalesced:
                ep = ", eviction_policy='evict_last'"
            elif (
                s.in_reduction
                and k.inside_reduction
                and (
                    k.persistent_reduction
                    or k.range_trees[-1].is_loop
                    or k.loop_prefixes
                )
            ):
                expected = counts[name]

                def decide_later() -> str:
                    if counts[name] > expected and rindex:
                        return "evict_last"
                    return "evict_first"

                ep = ", eviction_policy='<EP>'"
                make_line = lambda line: DelayReplaceLine("<EP>", decide_later, line)  # noqa: E731
            else:
                ep = ""
            line = f"tl.load({ptr} + ({indexing.index_str}), {indexing.mask_str}{ep}{other})"
            shape = indexing.expand_shape or TritonSymbols.get_block_shape(
                indexing.index
            )
            shape = k._broadcast_shape_with_masks(shape, indexing.mask_vars)
        if (
            dtype in (torch.float16, torch.bfloat16)
            and config.triton.codegen_upcast_to_fp32
        ):
            line, dtype = line + ".to(tl.float32)", torch.float32
        if dtype == torch.bool and torch.version.hip is None and not unspec:
            line += ".to(tl.int1)"
        if name in self.p.materialized:
            # read-after-write of a buffer stored earlier in this kernel
            # (TritonKernel's invalidated_stores barrier)
            code.writeline(DeferredLine(name, "tl.debug_barrier()"))
        k._handle_pdl_before_access(code, name)
        v = k.cse.generate(code, make_line(line), dtype=dtype, shape=shape)
        k._handle_pdl_after_load(code, v)
        if v.use_count > 1:
            # a CSE hit is not another load (CSEProxy.load counts fresh vars only)
            counts[name] -= 1
            if not gathered:
                k.num_load -= 1
        v.mask_vars = indexing.mask_vars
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

    def _check_lanes(self, s, name, index, mask, pred, indexing) -> None:
        """TritonKernel.indexing's masks and broadcast for a load under a
        predicate against the program's: lanes(mask, pred), `dense`,
        `invariant`. A disagreement is an Emitter inference contradicting the
        IR, an error rather than a decline."""
        k = self.k
        want = OrderedSet(str(mask).split(" & ")) if mask is not None else OrderedSet()
        want.add(str(pred))
        got = OrderedSet(str(m) for m in indexing.mask_vars)
        bc = indexing.index_str.startswith("tl.broadcast_to(")
        dense_shape = tuple(map(str, k.dense_size_list()))
        dense = bc and tuple(map(str, indexing.expand_shape or ())) == dense_shape
        invariant = bc and not dense
        if got != want or dense != s.dense or invariant != s.invariant:
            raise AssertionError(
                f"schedule_tree: load {name}[{index}]: TritonKernel.indexing masks "
                f"{sorted(got)} dense={dense} invariant={invariant} vs program "
                f"{sorted(want)} dense={s.dense} invariant={s.invariant}"
            )

    def store(self, code: IndentedBuffer, s: Store) -> None:
        k, v = self.k, self.val[s.value]
        # A store is as dense as its value: hide dims the value does not vary
        # along so indexing() does not broadcast the pointer to the tile.
        spans = OrderedSet(
            d for d in self.p.dims if d.axis is not None and str(v.shape[d.axis]) != "1"
        )
        saved = k.active
        if k.parity:
            # as TritonKernel: a store inside the reduction sees every tree (an
            # address that does not span them all is broadcast, dense_indexing),
            # a store outside it and a reduction's own store the grid trees
            kinds = (
                ("grid",)
                if s.reduction or not s.in_reduction
                else ("grid", "seq", "tile")
            )
            k.active = OrderedSet(
                self.prefix[d]
                for d in self.p.dims
                if d.kind in kinds and self.prefix[d] in saved
            )
        else:
            k.active = OrderedSet(
                self.prefix[d]
                for d in self.p.dims
                if self.prefix[d] in saved and (d.axis is None or d in spans)
            )
        try:
            index = s.index.xreplace(self.sub)
            mask = None if s.mask is None else self.val[s.mask]
            # the lowering masks every dim the value spans; a value spanning a
            # masked dim its mask does not cover would store garbage lanes
            if mask is None:
                for d in spans - OrderedSet(self.p.index_dims(s.index)):
                    if self.real.tails[d.name] or d.bounds:
                        raise NotImplementedError(
                            f"schedule_tree: unmasked store spans {d}"
                        )
            if s.buf.role == "workspace":
                ptr, _, off = self.workspace[s.buf]
                index = index + off
            else:
                ptr = self.ptr.get(s.buf) or k.args.output(s.buf.name)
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
            if is_sympy_integer_like(index) and v.shape is not None:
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
        finally:
            k.active = saved

    def entering(self, code: IndentedBuffer, v: Any, shape: Any = None) -> Any:
        """A value entering a reduction is broadcast once to the dense tile (a
        fold: to its accumulator's shape, the dense tile in an Inductor-shaped
        kernel), as TritonKernel.reduction does before masking and reducing: a
        constant or a sub-tile value would otherwise reduce to a single lane."""
        k = self.k
        if v in self.entered:
            return v
        if shape is None:
            if self.real.inductor is None:
                # a tree-realized kernel's dense tile spans other members' dims
                return v
            shape = k.dense_size_list()
        shape = tuple(shape)
        expr = f"tl.broadcast_to({v}, [{', '.join(map(str, shape))}])"
        out = k.cse.generate(code, expr, dtype=v.dtype, shape=shape)
        self.entered.add(out)
        return out

    def _upcast(self, v: Any) -> Any:
        if v.dtype in (torch.float16, torch.bfloat16):
            return V.ops.to_dtype(v, torch.float32)
        return v

    def reduce(self, code: IndentedBuffer, s: Reduce) -> None:
        """TritonKernel.reduce_tile per axis, innermost first; a small-float
        reduction is computed and returned in float32 (the store converts).
        A Reduce over fresh values (not loop results) is a whole-tile
        reduce, which is when an argreduce's two-pass helper pays off."""
        from ..codegen.triton import ARG_REDUCTION_TYPES

        k = self.k
        whole = not any(v in self.loop_results for v in values(s.value))
        vals = [self._upcast(self.val[v]) for v in values(s.value)]
        if whole:
            vals = [self.entering(code, v) for v in vals]
        outs = values(s.out)
        dts = (
            tuple(s.dtype)
            if isinstance(s.dtype, (tuple, list))
            else (s.dtype,) * len(outs)
        )
        out_dtypes = [
            torch.float32 if d in (torch.float16, torch.bfloat16) else d for d in dts
        ]
        arg = s.rtype in ARG_REDUCTION_TYPES
        if arg and whole and vals[1].shape != vals[0].shape:
            # tl.reduce wants equal shapes: the lane index spans the reduced
            # dims only (TritonKernel's tl.broadcast_to(rindex, value.shape))
            v, i = vals
            expr = f"tl.broadcast_to({i}, {v}.shape)"
            vals[1] = k.cse.generate(code, expr, dtype=i.dtype, shape=v.shape)
        dims = sorted(s.axes, key=lambda d: -d.axis)
        for d in dims:
            last = d is dims[-1]
            # TritonKernel's final_reduction casts the result inline
            dtype = (
                out_dtypes[0] if (last and d.kind == "tile") or len(outs) > 1 else None
            )
            out = None
            if arg and last:
                shape = tuple(
                    "1" if i == d.axis else x for i, x in enumerate(vals[0].shape)
                )
                out = tuple(k.cse.newvar(dtype=dt, shape=shape) for dt in out_dtypes)
            res = k.reduce_tile(
                code, s.rtype, vals[0].dtype, tuple(vals), dtype, d.axis, out, whole
            )
            vals = list(res)
        for o, v, dt in zip(outs, vals, out_dtypes):
            self.val[o] = v if v.dtype == dt else V.ops.to_dtype(v, dt)

    def splat(self, code: IndentedBuffer, s: Splat) -> None:
        k, shape = self.k, self.tile_shape(s.dims)
        outs = values(s.out)
        dts = (
            tuple(s.dtype)
            if isinstance(s.dtype, (tuple, list))
            else (s.dtype,) * len(outs)
        )
        for out, val, dt in zip(outs, values(s.value), dts):
            expr = f"tl.full([{', '.join(shape)}], {constant_repr(val)}, {triton_type(dt)})"
            name = self.acc_name.get(out)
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
                offset = "roffset" if self.rflat else f"{self.prefix[loop.dim]}offset"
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
        expr = ir.get_reduction_combine_fn(s.rtype, v.dtype)(acc, v)
        shape = tuple(a if str(b) == "1" else b for a, b in zip(acc.shape, v.shape))
        if mask is not None:
            # TritonKernel's spelling: combine, then keep acc off the mask
            new = k.cse.generate(code, expr, dtype=acc.dtype, shape=shape)
            expr = f"tl.where({mask}, {new}, {acc})"
        self.val[s.out] = k.cse.generate(code, expr, dtype=acc.dtype, shape=shape)

    def loop(self, env: Env, lp: Loop) -> None:
        """The loop body is built in a child env and spliced after the parent
        flushes, so anything the body defines in the parent (an entry of a
        top-level dim, as TritonKernel writes to its body) precedes the loop."""
        k, d = self.k, lp.dim
        p, block, tree = self.prefix[d], self.block_name(d), self.tree_of[d]
        inits = IndentedBuffer()
        for arg, init in zip(lp.iter_args, lp.inits):
            name, v = self.acc_name[arg], self.val[init]
            if str(v) != name:
                inits.writeline(f"{name} = {v}")
                v = k.create_cse_var(name, ValueRanges.unknown(), v.dtype, v.shape)
            self.val[arg] = v
        child = Env(env, [d], lp)
        k.active.add(p)
        self.bind(child)
        k.iteration_ranges_codegen_header(tree, child.header)
        if self.rflat and d is self.inner[-1]:
            k.codegen_reduction_indices(child.header)
        for ix in self.p.indices:
            if ix.dim is d:
                self.define_entry(ix)
        self.region(child, lp.body)
        for arg, y in zip(lp.iter_args, lp.yields):
            if str(self.val[y]) != str(self.val[arg]):
                child.code.writeline(f"{self.val[arg]} = {self.val[y]}")
        k.active.discard(p)
        env.flush()
        env.code.splice(inits)
        stages = ""
        if torch.version.hip and get_triton_version() > (3, 2):
            stages = ", num_stages = 2"
        env.code.writeline(f"for {p}offset in tl.range(0, {p}numel, {block}{stages}):")
        with env.code.indent():
            env.code.splice(child.code)
        self.bind(env)
        for arg, r in zip(lp.iter_args, lp.results):
            self.val[r] = self.val[arg]


__all__ = ["Adapter", "Emitter", "assign_prefixes"]
