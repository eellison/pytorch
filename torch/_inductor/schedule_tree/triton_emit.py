"""loopir.Program -> Triton source and wrapper calls, through a thin adapter
over Inductor's TritonKernel.

Reused from TritonKernel as-is: the ops handler (TritonKernelOverrides via
CSEProxy), CSE, KernelArgs, `indexing()` (pointer expression and broadcast
only: the Adapter reports every range tree's mask as constant, so no mask is
ever inferred), printers, imports, meta construction helpers. Owned here:
range-tree construction from Dims, dim definitions, loads and stores with the
program's explicit mask operand, sequential loops with iter args, tile
reductions, region-scoped code buffers + CSE caches, the heuristics decorator
and the kernel call.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import sympy

import torch
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.value_ranges import ValueRanges

from .. import config, ir
from ..codegen.common import ArgName, ConstexprArg, DeferredLine, SizeArg
from ..codegen.simd import constant_repr, IterationRangesRoot
from ..codegen.simd_kernel_features import SIMDKernelFeatures
from ..codegen.triton import TritonKernel, TritonSymbols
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
    Load,
    Loop,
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
    from .realization import LaunchConfig


_REDUCE_FN = {"sum": "tl.sum", "max": "tl.max", "min": "tl.min", "prod": "tl.prod"}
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


class Adapter(TritonKernel):
    """TritonKernel whose range trees come from LoopIR dims and whose loop
    structure, masks and code buffers are driven by the Emitter."""

    def __init__(
        self, prog: Program, nodes: list[Any], prefixes: dict[Dim, str]
    ) -> None:
        self.prog = prog
        self.prefixes = prefixes
        self.active: OrderedSet[str] = (
            OrderedSet()
        )  # prefixes of dims live in the current region
        tiling = {prefixes[d]: d.extent for d in prog.dims}
        numel = sympy.Mul(*[d.extent for d in prog.grid])
        rnumel = sympy.Mul(*[d.extent for d in prog.dims if d.kind != "grid"])
        features = SIMDKernelFeatures(list(nodes), numel, rnumel)
        super().__init__(
            tiling,
            features=features,
            override_persistent_reduction=True,
            override_cooperative_reduction=False,
        )

    def construct_range_trees(
        self, pid_cache, inside_reduction, is_reduction, numels, no_x_dim
    ):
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

    # The prologue, loops and per-entry assignments are emitted by Emitter.
    def codegen_range_tree(self):
        pass

    def codegen_reduction_numels(self, buffer):
        pass

    def codegen_iteration_ranges_entry(self, entry):
        pass

    def active_range_trees(self):
        return [t for t in self.range_trees if t.prefix in self.active]

    def _has_constant_mask(self, tree):
        return True  # masks are explicit operands; none is inferred from an index

    def codegen_kernel(self, name=None):
        raise AssertionError("schedule_tree kernels are emitted by Emitter")


class Emitter:
    """Walks a Program and drives the Adapter: defines dims and masks, emits
    loops with carried accumulators, tile reductions and masked regions through
    TritonKernel's ops handler, then wraps the body with the heuristics
    decorator and emits the wrapper-side call (and the split finalize)."""

    def __init__(
        self, prog: Program, nodes: list[Any], configs: list[LaunchConfig]
    ) -> None:
        self.p = prog
        self.prefix = assign_prefixes(prog)
        self.k = Adapter(prog, nodes, self.prefix)
        self.configs = configs
        self.val: dict[Any, Any] = {}
        self.entry: dict[Dim, Any] = {}
        self.index_var: dict[sympy.Symbol, Any] = {}  # dim symbol -> its index tile
        self.sub: dict[sympy.Symbol, sympy.Symbol] = {}
        self.workspace: dict[
            Param, tuple[str, str, int]
        ] = {}  # workspace param -> (ptr arg, outer name, element offset)
        # loop-carried slots: the iter arg (and its init, when nothing else
        # reads it) are emitted under one `_accN` name; a Fold that is the
        # slot's yield and the iter arg's only use is written in place
        self.acc_name: dict[Value, str] = {}
        self.nacc = 0
        self.inplace: OrderedSet[Value] = OrderedSet()

    # ---------------------------------------------------------------- kernel

    def block_name(self, d: Dim) -> str | None:
        if d.kind == "grid" and not d.blocked:
            return None
        return f"{self.prefix[d].upper()}BLOCK"

    def source(self) -> str:
        k, p = self.k, self.p
        with k:
            for d, tree in zip(p.dims, k.range_trees):
                e = tree.lookup(sympy.S.One, d.extent)
                e.set_name(e.name)
                self.entry[d], self.sub[d.sym] = e, e.symbol()
                self.index_var[d.sym] = k.create_cse_var(
                    e.name,
                    ValueRanges.unknown(),
                    k.get_index_dtype_as_torch_dtype(),
                    self.tile_shape([d]),
                )
            k.active = OrderedSet(self.prefix[d] for d in p.dims if d.kind != "seq")
            for prm in p.params:
                self.declare(prm)
            self.plan_loops(p.body, uses(p.body))
            code = IndentedBuffer()
            for d in p.dims:
                if d.kind != "seq":
                    self.define_dim(code, d)
            self.region(code, p.body, {})
            body = code.getvalue()
        return self._wrap(body)

    def declare(self, prm: Param) -> None:
        k = self.k
        if prm.role == "in":
            k.args.input(prm.name)
        elif prm.role == "out":
            k.args.output(prm.name)
        elif prm.role == "workspace":
            # same-dtype workspaces share one allocation, at element offsets
            self.workspace[prm] = k.args.workspace(
                sympy.Mul(*prm.shape), False, dtype=prm.dtype
            )
        elif prm.role == "size":
            k.args.size(prm.sym)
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
                        self.inplace.add(y)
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
            src.splice(body)
        return src.getvalue()

    def call_kernel(self, name: str) -> None:
        k = self.k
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
        p, e, ndim = self.prefix[d], self.entry[d], self.k.triton_tensor_ndim()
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
        code.writeline(f"{e.name} = {p}index")

    # ---------------------------------------------------------------- statements

    def arg(self, a: Any) -> Any:
        if isinstance(a, (tuple, list)):
            return type(a)(self.arg(x) for x in a)
        if isinstance(a, sympy.Expr) and not isinstance(a, sympy.Number):
            return a.xreplace(self.sub)
        return self.val.get(a, a)

    def region(self, code: IndentedBuffer, stmts: list[Any], cache: Any) -> None:
        k = self.k
        for s in stmts:
            k.loads = k.compute = k.stores = code
            k.cse._cache = cache
            if isinstance(s, Op):
                self.op(s)
            elif isinstance(s, Load):
                self.load(code, s)
            elif isinstance(s, Store):
                self.store(code, s)
            elif isinstance(s, Splat):
                self.splat(code, s)
            elif isinstance(s, Reduce):
                self.reduce(code, s)
            elif isinstance(s, Fold):
                self.fold(code, s)
            elif isinstance(s, Loop):
                self.loop(code, s, cache)
            else:
                raise AssertionError(f"unknown statement {s!r}")

    def op(self, s: Op) -> None:
        args = [self.arg(a) for a in s.args]
        if s.name == "index_expr" and s.args[0] in self.index_var:
            self.val[s.out] = self.index_var[s.args[0]]  # the dim's own index tile
            return
        if s.name == "where" and not isinstance(s.args[2], Value):
            args[2] = V.ops.constant(
                args[2], args[1].dtype
            )  # scalar other, typed by the value
        kwargs = {kk: self.arg(v) for kk, v in s.kwargs.items()}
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
        indexing = k.indexing(index, override_mask=mask, block_ptr=False)
        other = f", other={constant_repr(s.other)}" if mask is not None else ""
        coalesced = any(st == 1 for st in k.get_strides_of_load(index).values())
        make_line: Any = lambda line: line  # noqa: E731
        if k.is_broadcasted(index) or not coalesced:
            ep = ", eviction_policy='evict_last'"
        elif k.inside_reduction:
            expected, rindex = counts[name], indexing.has_rindex()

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
        k.active = OrderedSet(
            self.prefix[d]
            for d in self.p.dims
            if self.prefix[d] in saved
            and (d.axis is None or str(v.shape[d.axis]) != "1")
        )
        try:
            index = s.index.xreplace(self.sub)
            mask = None if s.mask is None else self.val[s.mask]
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
        for d in sorted(s.dims, key=lambda d: -d.axis):
            shape[d.axis] = "1"
            v = k.cse.generate(
                code,
                f"{_REDUCE_FN[s.rtype]}({v}, {d.axis}, keep_dims=True)",
                dtype=v.dtype,
                shape=tuple(shape),
            )
        self.val[s.out] = v if v.dtype == s.dtype else V.ops.to_dtype(v, s.dtype)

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
        if s.out in self.inplace:
            code.writeline(f"{acc} = {expr}")
            self.val[s.out] = acc
            return
        shape = tuple(a if str(b) == "1" else b for a, b in zip(acc.shape, v.shape))
        self.val[s.out] = k.cse.generate(code, expr, dtype=acc.dtype, shape=shape)

    def loop(self, code: IndentedBuffer, lp: Loop, cache: Any) -> None:
        k, d = self.k, lp.dim
        p, block = self.prefix[d], self.block_name(d)
        for arg, init in zip(lp.iter_args, lp.inits):
            name, v = self.acc_name[arg], self.val[init]
            if str(v) != name:
                code.writeline(f"{name} = {v}")
                v = k.create_cse_var(name, ValueRanges.unknown(), v.dtype, v.shape)
            self.val[arg] = v
        k.active.add(p)
        code.writeline(f"for {p}offset in range(0, {self.idx(d.extent)}, {block}):")
        with code.indent():
            self.define_dim(code, d)
            self.region(code, lp.body, ScopedDict(cache))
            k.loads = k.compute = k.stores = code
            for arg, y in zip(lp.iter_args, lp.yields):
                if str(self.val[y]) != str(self.val[arg]):
                    code.writeline(f"{self.val[arg]} = {self.val[y]}")
        k.active.discard(p)
        k.cse._cache = cache
        for arg, r in zip(lp.iter_args, lp.results):
            self.val[r] = self.val[arg]


__all__ = ["Adapter", "Emitter", "assign_prefixes"]
