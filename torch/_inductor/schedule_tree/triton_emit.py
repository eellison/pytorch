"""loopir.Program -> Triton source and wrapper calls, through a thin adapter
over Inductor's TritonKernel.

Reused from TritonKernel as-is: the ops handler (TritonKernelOverrides via
CSEProxy), CSE, KernelArgs, range-tree entries (`tree.lookup`, so index
expressions simplify and print exactly as Inductor's), `indexing()` (pointer
expression and broadcast; the program's mask is passed as the override),
printers, imports, meta construction helpers. Owned here: loads and stores
with the program's explicit mask operand, sequential loops with iter args,
tile reductions, region-scoped code buffers + CSE caches.

Two emission modes follow the realization. Inductor's realization: the
Adapter is TritonKernel with Inductor's tiling and features, so its range
trees, prologue, loop headers, heuristics decorator (pointwise / reduction /
persistent_reduction with the same size_hints, reduction_hint, inductor_meta)
and kernel call are Inductor's own. The tree's realization: range trees come
from the LoopIR dims, the prologue and loops are written here, and the
kernel takes the schedule_tree decorator with the realization's configs.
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
from ..codegen.common import ArgName, ConstexprArg, DeferredLine, SizeArg
from ..codegen.simd import constant_repr, IterationRangesRoot
from ..codegen.simd_kernel_features import SIMDKernelFeatures
from ..codegen.triton import get_triton_reduction_function, TritonKernel, TritonSymbols
from ..codegen.triton_utils import (
    config_of,
    equal_1_arg_indices,
    signature_to_meta,
    triton_meta_device_props,
)
from ..utils import (
    DelayReplaceLine,
    IndentedBuffer,
    Placeholder,
    ScopedDict,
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
    Op,
    Param,
    Partial,
    Program,
    Reduce,
    Splat,
    Store,
    uses,
    Value,
)


if TYPE_CHECKING:
    from .realization import Realization

_COMBINE = {
    "sum": lambda a, b: f"{a} + {b}",
    "prod": lambda a, b: f"{a} * {b}",
    "max": lambda a, b: f"triton_helpers.maximum({a}, {b})",
    "min": lambda a, b: f"triton_helpers.minimum({a}, {b})",
}
_GRID_PREFIXES = ("x", "y", "z")
_INNER_PREFIXES = ("r0_", "r1_", "r2_", "r3_")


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
    Owns the code of that level, TritonKernel's per-body buffers (header:
    index entries, masks and whatever precedes a loop; then loads, compute,
    stores, post), the CSE scope over the parent's, and the dims bound here.
    A value is defined in one env and used from it or its ancestors."""

    parent: Env | None
    dims: list[Dim]  # bound at this level
    loop: Loop | None = None  # the loop this env is the body of
    code: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    header: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    loads: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    compute: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    stores: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    post: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    scope: Any = None  # CSE cache, scoped over the parent's
    masks: dict[Dim, Any] = dataclasses.field(default_factory=dict)  # bound here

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
        for b in (self.header, self.loads, self.compute, self.stores, self.post):
            self.code.splice(b)
            b.clear()


class Adapter(TritonKernel):
    """TritonKernel whose body is written by the Emitter. With Inductor's
    realization it is built exactly as Inductor builds it (tiling, features,
    kernel kwargs); otherwise its range trees come from the LoopIR dims."""

    def __init__(self, prog: Program, nodes: list[Any], real: Realization) -> None:
        self.prog = prog
        self.real = real
        self.parity = real.inductor is not None
        self.active: OrderedSet[str] = OrderedSet()  # prefixes live in the region
        self.env: Env | None = None  # the env being emitted
        self.root: Env | None = None
        if self.parity:
            self.prefixes = {d: d.name for d in prog.dims}
            super().__init__(real.inductor.tiling, **real.inductor.kernel_kwargs)
        else:
            self.prefixes = assign_prefixes(prog)
            tiling = {self.prefixes[d]: d.extent for d in prog.dims}
            numel = sympy.Mul(*[d.extent for d in prog.grid])
            rnumel = sympy.Mul(*[d.extent for d in prog.dims if d.kind != "grid"])
            features = SIMDKernelFeatures(list(nodes), numel, rnumel)
            super().__init__(
                tiling,
                features=features,
                override_persistent_reduction=True,
                override_cooperative_reduction=False,
            )
        self.loop_prefixes = OrderedSet(
            self.prefixes[d] for d in prog.dims if d.kind == "seq"
        )
        self.tails = {self.prefixes[d]: real.tails[d.name] for d in prog.dims}

    def construct_range_trees(
        self, pid_cache, inside_reduction, is_reduction, numels, no_x_dim
    ):
        if self.parity:
            return super().construct_range_trees(
                pid_cache, inside_reduction, is_reduction, numels, no_x_dim
            )
        trees, grid = [], 0
        for i, d in enumerate(self.prog.dims):
            is_grid = d.kind == "grid"
            prefix = self.prefixes[d]
            trees.append(
                IterationRangesRoot(
                    f"{prefix}index",
                    d.extent,
                    prefix,
                    i,
                    self,
                    pid_cache or {},
                    is_loop=False,
                    tensor_dim=d.axis,
                    grid_dim=grid if is_grid else None,
                    has_zdim=False,
                )
            )
            grid += is_grid
        return trees

    # With the tree's realization the prologue and loops are the Emitter's.
    def codegen_range_tree(self):
        if self.parity:
            super().codegen_range_tree()

    def codegen_reduction_numels(self, buffer):
        if self.parity:
            super().codegen_reduction_numels(buffer)

    def codegen_iteration_ranges_entry(self, entry):
        # an entry is defined in the env that binds its dim: a loop-dim entry
        # in the loop body, the rest at the top (before the loop that uses it)
        if self.env is None or self.root is None:
            raise AssertionError("entries are emitted inside an Env")
        env = self.env if entry.prefix in self.loop_prefixes else self.root
        env.header.writeline(
            f"{entry.name} = {self.kexpr(self.rename_indexing(entry.expr))}"
        )

    def active_range_trees(self):
        return [t for t in self.range_trees if t.prefix in self.active]

    def _has_constant_mask(self, tree):
        if self.parity:
            return super()._has_constant_mask(tree)
        return not self.tails.get(tree.prefix, False)

    def codegen_body(self):
        pass  # the body is already in self.body

    def codegen_kernel(self, name=None):
        if not self.parity:
            raise AssertionError("tree-realized kernels are wrapped by Emitter")
        return super().codegen_kernel(name)


class Emitter:
    """Walks a Program and drives the Adapter: binds index entries and masks,
    emits loops with carried accumulators, tile reductions and masked regions
    through TritonKernel's ops handler, then either hands the body to
    TritonKernel.codegen_kernel (Inductor's realization) or wraps it with the
    schedule_tree decorator, and emits the wrapper-side call."""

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
        self.val: dict[Any, Any] = {}
        self.entry: dict[Index, Any] = {}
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

    # ---------------------------------------------------------------- kernel

    def block_name(self, d: Dim) -> str | None:
        if d.kind == "grid" and not d.blocked:
            return None
        return f"{self.prefix[d].upper()}BLOCK"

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
            for prm in p.params:
                self.declare(prm)
            self.plan_loops(p.body, uses(p.body))
            root = Env(None, [d for d in p.dims if d.kind != "seq"])
            k.root = k.env = root
            if not k.parity:
                for d in root.dims:
                    self.define_dim(root.header, d)
            for ix in p.indices:
                if ix.dim.kind != "seq":
                    self.entry[ix].codegen()
            self.region(root, p.body)
            k.env = None
        # kernel-local buffers were removed on exit; the signature follows
        with V.set_kernel_handler(k):
            if k.parity:
                k.active = OrderedSet(self.prefix.values())
                k.body.splice(root.code)
                return k.codegen_kernel()
            return self._wrap(root.code.getvalue())

    def declare(self, prm: Param) -> None:
        k = self.k
        if prm.role == "in":
            k.args.input(prm.name)
        elif prm.role in ("out", "inout"):  # codespell:ignore inout
            k.args.output(prm.name)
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
                folds = {f.out: f for f in s.body if isinstance(f, Fold)}
                for arg, init, y in zip(s.iter_args, s.inits, s.yields):
                    name = f"_acc{self.nacc}"
                    self.nacc += 1
                    self.acc_name[arg] = name
                    if n_uses[init] == 1:
                        self.acc_name[init] = name
                    f = folds.get(y)
                    if f is not None and f.acc is arg and n_uses[arg] == 1:
                        self.inplace_folds.add(y)
                self.plan_loops(s.body, n_uses)

    def _wrap(self, body: str) -> str:
        k, p = self.k, self.p
        argdefs, _, signature, _ = k.args.python_argdefs()
        for d in p.grid:
            sizearg = SizeArg(f"{self.prefix[d]}numel", d.extent)
            signature.append(sizearg)
            argdefs.append(ArgName(sizearg.name))
        blocks = [b for d in p.dims if (b := self.block_name(d))]
        for b in blocks:
            signature.append(ConstexprArg(b))
            argdefs.append(ArgName(b, is_constexpr=True))
        triton_meta: dict[str, Any] = {
            "signature": signature_to_meta(
                signature, size_dtype=k.index_dtype, argdefs=argdefs
            ),
            "device": triton_meta_device_props(V.graph.get_current_device_or_throw()),
            "constants": {},
            **k.triton_meta_common(),
        }
        for arg_num in equal_1_arg_indices(signature):
            triton_meta["constants"][signature[arg_num].name] = 1
        triton_meta["configs"] = [
            config_of(
                signature,
                skip_cpp_wrapper_input_tensor_alignment=True,
                pointer_range_override=k.pointer_range_override(),
            )
        ]
        inductor_meta = {
            "grid_type": ("Grid1D", "Grid2D", "Grid3D")[len(p.grid) - 1],
            "kernel_name": str(Placeholder.DESCRIPTIVE_NAME),
            "mutated_arg_names": [],
            "optimize_mem": V.graph.is_inference or V.graph.is_backward,
            **k.inductor_meta_per_kernel(),
            **k.inductor_meta_common(),
        }
        k.triton_meta, k.inductor_meta = triton_meta, inductor_meta
        cfgs = []
        for c in self.configs:
            cfg = {
                self.block_name(d): b
                for d in p.dims
                for n, b in c.blocks.items()
                if n == d.name and self.block_name(d)
            }
            cfg.update(num_warps=c.num_warps, num_stages=c.num_stages)
            cfgs.append(cfg)
        src = IndentedBuffer()
        src.splice(TritonKernel.gen_common_triton_imports())
        src.writeline("triton_helpers.set_driver_to_gpu()")
        src.splice(
            f"""
            @triton_heuristics.schedule_tree(
                configs={cfgs!r},
                filename=__file__,
                triton_meta={triton_meta!r},
                inductor_meta={inductor_meta!r}
            )
            @triton.jit
            """
        )
        src.writeline(
            f"def {Placeholder.KERNEL_NAME}({', '.join(x.full_name() for x in argdefs)}):"
        )
        with src.indent():
            # static numels keep same-shaped kernels from sharing one source
            for d in p.grid:
                if d.extent.is_Integer:
                    src.writeline(f"{self.prefix[d]}numel = {int(d.extent)}")
            src.splice(body)
        return src.getvalue()

    def call_kernel(self, name: str) -> None:
        k = self.k
        if k.parity:
            k.call_kernel(name, deallocate_ws=False)
            self.finalize_partials()
            k.deallocate_workspaces()
            return
        wrapper = V.graph.wrapper_code
        wrapper.write_triton_header_once()
        _, call_args, _, arg_types = k.args.python_argdefs()
        for d, tree in zip(self.p.dims, k.range_trees):
            if d.kind != "grid":
                continue
            if isinstance(tree.numel, (sympy.Integer, sympy.Symbol)):
                expr = tree.numel
            else:
                expr = wrapper.generate_numel_expr(name, tree)
            call_args.append(expr)
            arg_types.append(type(expr))
        for ws in k.args.workspace_args:
            wrapper.generate_workspace_allocation(ws)
        wrapper.generate_kernel_call(
            name,
            call_args,
            triton=True,
            arg_types=arg_types,
            triton_meta=k.triton_meta,
            inductor_meta=k.inductor_meta,
        )
        self.finalize_partials()
        k.deallocate_workspaces()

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
            op = {"max": "amax", "min": "amin"}.get(first.rtype, first.rtype)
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

    def idx(self, expr: Any) -> str:
        return self.k.kexpr(
            self.k.rename_indexing(sympy.sympify(expr).xreplace(self.sub))
        )

    def tile_shape(self, dims: list[Dim]) -> tuple[str, ...]:
        shape = ["1"] * self.k.triton_tensor_ndim()
        for d in dims:
            if d.axis is not None:
                shape[d.axis] = self.block_name(d)
        return tuple(shape)

    def shape_idx(self, d: Dim) -> str:
        ndim = self.k.triton_tensor_ndim()
        return (
            "[" + ", ".join(":" if i == d.axis else "None" for i in range(ndim)) + "]"
        )

    def define_dim(self, code: IndentedBuffer, d: Dim) -> None:
        """The tree's realization: the dim's index tile (Inductor's prologue
        and loop headers do this with its realization)."""
        p, ndim = self.prefix[d], self.k.triton_tensor_ndim()
        block = self.block_name(d)
        if d.kind == "grid":
            g = self.p.grid.index(d)
            if block is None:
                code.writeline(
                    f"{p}index = tl.full([{', '.join(['1'] * ndim)}], tl.program_id({g}), tl.int32)"
                )
            else:
                code.writeline(f"{p}offset = tl.program_id({g}) * {block}")
                code.writeline(
                    f"{p}index = {p}offset + tl.arange(0, {block}){self.shape_idx(d)}"
                )
        elif d.kind == "tile":
            code.writeline(f"{p}index = tl.arange(0, {block}){self.shape_idx(d)}")
        else:
            code.writeline(
                f"{p}index = {p}offset + tl.arange(0, {block}){self.shape_idx(d)}"
            )

    def mask(self, env: Env, s: Mask) -> None:
        """Bind the dim's mask in the env that binds the dim."""
        d, k = s.dim, self.k
        tree = self.tree_of[d]
        if not k.parity:  # Inductor's headers already defined {p}mask
            p = self.prefix[d]
            env.header.writeline(f"{p}mask = {p}index < {self.idx(d.extent)}")
        var = k.create_cse_var(
            tree.mask_name(), ValueRanges.unknown(), torch.bool, self.tile_shape([d])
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
        k.env = env
        k.cse._cache = env.scope
        if ordered:
            k.loads = k.compute = k.stores = env.header
        else:
            k.loads, k.compute, k.stores = env.loads, env.compute, env.stores

    def region(self, env: Env, stmts: list[Any]) -> None:
        """TritonKernel's layout per body: index entries and masks, then loads,
        compute, stores, post; a nested loop flushes what precedes it. A load
        under a computed predicate stays in compute order."""
        k = self.k
        looped = any(d.kind == "seq" for d in self.p.dims)
        ordered = env.parent is None and looped  # until the first loop
        for s in stmts:
            self.bind(env, ordered)
            if isinstance(s, Op):
                self.op(s)
            elif isinstance(s, Load):
                pure = s.mask is None or env.is_tree_mask(self.val[s.mask])
                self.load(k.loads if pure else k.compute, s)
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
                # post-loop combine), before this region's loads
                seq = all(d.kind == "seq" for d in s.dims)
                self.reduce(env.header if seq else k.compute, s)
            elif isinstance(s, Fold):
                self.fold(k.compute, s)
            elif isinstance(s, Loop):
                self.loop(env, s)
                ordered = False
            else:
                raise AssertionError(f"unknown statement {s!r}")
        env.flush()

    def op(self, s: Op) -> None:
        args = [self.arg(a) for a in s.args]
        if s.name == "where" and not isinstance(s.args[2], Value):
            v = args[1]
            if s.kwargs.get("full"):  # ops.masked's other, as TritonKernel.masked
                args[2] = self.k.cse.generate(
                    self.k.compute,
                    f"tl.full({v}.shape, {constant_repr(args[2])}, {v}.dtype)",
                    dtype=v.dtype,
                    shape=v.shape,
                )
            else:  # a reduction identity, typed by the value
                args[2] = V.ops.constant(args[2], v.dtype)
        env = self.k.env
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

    def load(self, code: IndentedBuffer, s: Load) -> None:
        """TritonKernel.load minus its mask inference: the program's mask is the
        operand, `other` is the program's. Eviction policy follows TritonKernel:
        evict_last for broadcast or uncoalesced loads, else evict_first unless
        the buffer is loaded again later in the kernel."""
        k, name = self.k, s.buf.name
        ptr = k.args.input(name)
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
        indexing = k.indexing(index, override_mask=mask, block_ptr=False)
        rindex = indexing.has_rindex()
        # as TritonKernel: `other` only when a reduction index or a predicate
        # beyond the range trees' own masks is involved
        other = ""
        tree_mask = k.env is not None and k.env.is_tree_mask(mask)
        if indexing.has_mask() and (rindex or not tree_mask):
            other = f", other={constant_repr(s.other)}"
        coalesced = any(st == 1 for st in k.get_strides_of_load(index).values())
        make_line: Any = lambda line: line  # noqa: E731
        if k.is_broadcasted(index) or not coalesced:
            ep = ", eviction_policy='evict_last'"
        elif (
            s.in_reduction
            and k.inside_reduction
            and (k.persistent_reduction or k.range_trees[-1].is_loop or k.loop_prefixes)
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
        line = (
            f"tl.load({ptr} + ({indexing.index_str}), {indexing.mask_str}{ep}{other})"
        )
        shape = indexing.expand_shape or TritonSymbols.get_block_shape(indexing.index)
        shape = k._broadcast_shape_with_masks(shape, indexing.mask_vars)
        if (
            dtype in (torch.float16, torch.bfloat16)
            and config.triton.codegen_upcast_to_fp32
        ):
            line, dtype = line + ".to(tl.float32)", torch.float32
        if dtype == torch.bool and torch.version.hip is None:
            line += ".to(tl.int1)"
        if name in self.p.materialized:
            # read-after-write of a buffer stored earlier in this kernel
            # (TritonKernel's invalidated_stores barrier)
            code.writeline(DeferredLine(name, "tl.debug_barrier()"))
        k._handle_pdl_before_access(code, name)
        v = k.cse.generate(code, make_line(line), dtype=dtype, shape=shape)
        k._handle_pdl_after_load(code, v)
        if v.use_count > 1:
            counts[name] -= 1  # a CSE hit is not another load
        v.mask_vars = indexing.mask_vars
        self.val[s.out] = v

    def store(self, code: IndentedBuffer, s: Store) -> None:
        k, v = self.k, self.val[s.value]
        # A store is as dense as its value: hide dims the value does not vary
        # along so indexing() does not broadcast the pointer to the tile.
        saved = k.active
        spans = OrderedSet(
            d for d in self.p.dims if d.axis is not None and str(v.shape[d.axis]) != "1"
        )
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
                ptr = k.args.output(s.buf.name)
                k.num_store += 1
                k.store_buffer_names.add(s.buf.name)
            indexing = k.indexing(
                index, dense_indexing=True, override_mask=mask, block_ptr=False
            )
            line = f"tl.store({ptr} + ({indexing.index_str}), {v}, {indexing.mask_str})"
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

    def _upcast(self, v: Any) -> Any:
        if v.dtype in (torch.float16, torch.bfloat16):
            return V.ops.to_dtype(v, torch.float32)
        return v

    def reduce(self, code: IndentedBuffer, s: Reduce) -> None:
        k = self.k
        v = self._upcast(self.val[s.value])
        # as TritonKernel.reduction: a small-float reduction is computed and
        # returned in float32; the store converts
        out_dtype = s.dtype
        if out_dtype in (torch.float16, torch.bfloat16):
            out_dtype = torch.float32
        shape = [str(x) for x in v.shape]
        if s.rtype == "online_softmax_reduce":
            if len(s.dims) != 1:
                raise NotImplementedError(
                    "schedule_tree: online softmax over several tile axes"
                )
            d = s.dims[0]
            out_shape = list(shape)
            out_shape[d.axis] = "1"
            mx = k.cse.newvar(dtype=v.dtype, shape=tuple(out_shape))
            sm = k.cse.newvar(dtype=v.dtype, shape=tuple(out_shape))
            ones = f"tl.full({v}.shape, 1, {triton_type(v.dtype)})"
            code.writeline(
                f"{mx}, {sm} = triton_helpers.online_softmax_reduce({v}, {ones}, {d.axis}, "
                f"{config.use_fast_math}, {config.strict_signed_zero})"
            )
            code.writeline(f"{mx} = tl.expand_dims({mx}, {d.axis})")
            code.writeline(f"{sm} = tl.expand_dims({sm}, {d.axis})")
            self.val[s.out[0]], self.val[s.out[1]] = mx, sm
            return
        dims = sorted(s.dims, key=lambda d: -d.axis)
        for d in dims:
            shape[d.axis] = "1"
            # TritonKernel's spelling: reduce the axis away, then re-expand
            expr = f"{get_triton_reduction_function(s.rtype)}({v}, {d.axis})"
            if k.parity and k.num_reduction_dims == 1 and d.axis == len(shape) - 1:
                expr = k.reduction_resize(expr)
            else:
                expr = f"tl.expand_dims({expr}, {d.axis})"
            dtype = v.dtype
            if d is dims[-1] and d.kind == "tile":
                # TritonKernel's final_reduction casts the result inline
                expr, dtype = f"{expr}.to({triton_type(out_dtype)})", out_dtype
            v = k.cse.generate(code, expr, dtype=dtype, shape=tuple(shape))
        self.val[s.out] = v if v.dtype == out_dtype else V.ops.to_dtype(v, out_dtype)

    def splat(self, code: IndentedBuffer, s: Splat) -> None:
        k, shape = self.k, self.tile_shape(s.dims)
        expr = f"tl.full([{', '.join(shape)}], {constant_repr(s.value)}, {triton_type(s.dtype)})"
        name = self.acc_name.get(s.out)
        if name is None:
            self.val[s.out] = k.cse.generate(
                code, expr, dtype=s.dtype, shape=tuple(shape)
            )
        else:
            code.writeline(f"{name} = {expr}")
            self.val[s.out] = k.create_cse_var(
                name, ValueRanges.unknown(), s.dtype, tuple(shape)
            )

    def fold(self, code: IndentedBuffer, s: Fold) -> None:
        k = self.k
        acc, v = self.val[s.acc], self._upcast(self.val[s.value])
        expr = _COMBINE[s.rtype](acc, v)
        shape = tuple(a if str(b) == "1" else b for a, b in zip(acc.shape, v.shape))
        if s.mask is not None:
            # TritonKernel's spelling: combine, then keep acc off the mask
            new = k.cse.generate(code, expr, dtype=acc.dtype, shape=shape)
            expr = f"tl.where({self.val[s.mask]}, {new}, {acc})"
        if s.out in self.inplace_folds:
            code.writeline(f"{acc} = {expr}")
            self.val[s.out] = acc
            return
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
        if k.parity:
            k.iteration_ranges_codegen_header(tree, child.header)
            if d is [x for x in self.p.dims if x.kind == "seq"][-1]:
                k.codegen_reduction_indices(child.header)
        else:
            self.define_dim(child.header, d)
        for ix in self.p.indices:
            if ix.dim is d:
                self.entry[ix].codegen()
        self.region(child, lp.body)
        for arg, y in zip(lp.iter_args, lp.yields):
            if str(self.val[y]) != str(self.val[arg]):
                child.code.writeline(f"{self.val[arg]} = {self.val[y]}")
        k.active.discard(p)
        tree.cache_clear()  # the entries of a sibling loop are its own
        env.flush()
        env.code.splice(inits)
        if k.parity:
            stages = ""
            if torch.version.hip and get_triton_version() > (3, 2):
                stages = ", num_stages = 2"
            env.code.writeline(
                f"for {p}offset in tl.range(0, {p}numel, {block}{stages}):"
            )
        else:
            env.code.writeline(
                f"for {p}offset in range(0, {self.idx(d.extent)}, {block}):"
            )
        with env.code.indent():
            env.code.splice(child.code)
        self.bind(env)
        for arg, r in zip(lp.iter_args, lp.results):
            self.val[r] = self.val[arg]


__all__ = ["Adapter", "Emitter", "assign_prefixes"]
