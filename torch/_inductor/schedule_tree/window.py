"""A pointwise body that combines a window of loads is a reduction.

A reader whose body loads one buffer at n constant offsets of one address and
combines the loads with a single associative op (a pool: add then a scale, or
maximum / minimum) is, for the tree, a reduction over the window: Inductor's
pool lowerings are a Reduction unrolled to a pointwise (Reduction.create at
window_size <= 25), and the member's body is rebuilt as
`store_reduction(epilogue(reduction(op, load(buf, base + offset))))` with a
reduce var per window dim, the ops after the combine (scales, casts) replayed
on the result. Unify then links the window to the producer's atom through the
shared buffer, the reader reduces an atom the producer iterates, and the
realization places it under the producer's tile like any member that reduces
one level and is parallel along another: the plane is read once and reduced in
registers, where the recompute move re-ran the producer per tap through n
scalar loads (var_mean_84dec; agent_space/DESIGN_84dec.md). The node's own
body is untouched, as the member join's is."""

from __future__ import annotations

import weakref
from typing import Any

import sympy

import torch
from torch._prims_common import get_computation_dtype
from torch.utils._ordered_set import OrderedSet

from .. import config, dependencies
from ..loop_body import LoopBody
from ..virtualized import ops, V


COMBINE = {"add": "sum", "maximum": "max", "minimum": "min"}
SCALE = ("truediv", "mul")
# a node is a candidate's member many times; its body is one
_windows: weakref.WeakKeyDictionary[LoopBody, tuple[LoopBody, str] | None] = (
    weakref.WeakKeyDictionary()
)


def _lattice(offsets: list[int]) -> list[tuple[int, int]] | None:
    """The window's dims, outer to inner, as (stride, count): the offsets must
    be exactly the lattice {sum_d j_d * stride_d : j_d < count_d}, each once."""
    held = sorted(offsets)
    if len(OrderedSet(held)) != len(held) or held[0] != 0:
        return None
    dims: list[tuple[int, int]] = []
    while held != [0]:
        s = held[1]
        n = 1
        while n * s in held:
            n += 1
        starts = [o for o in held if (o - s) not in held]
        if sorted(a + j * s for a in starts for j in range(n)) != held:
            return None
        dims.append((s, n))
        held = starts
    return list(reversed(dims))


def _combine_dtype(rtype: str, src_dtype: torch.dtype) -> torch.dtype | None:
    """The reduction's dtype for a window of `src_dtype` taps, or None when
    the emitter's reduction would not compute what the unrolled combine
    does: the emitter reduces fp16 / bf16 in fp32 while the taps combine in
    the small dtype when codegen_upcast_to_fp32 is off, and tl.sum widens a
    bool where the bare add is one bit (a_window2.txt)."""
    small = src_dtype in (torch.float16, torch.bfloat16)
    if small and not config.triton.codegen_upcast_to_fp32:
        return None
    if rtype != "sum":
        return src_dtype
    if src_dtype is torch.bool:
        return None
    # Inductor's pool sums into the compute dtype (fp32 for a bf16 plane)
    return get_computation_dtype(src_dtype)


def _index_expr(body: LoopBody, node: Any) -> sympy.Expr | None:
    if getattr(node, "op", None) != "call_module" or node.target != "get_index":
        return None
    return body.indexing_exprs.get(node.args[0])


def _is(node: Any, target: str) -> bool:
    return node.op == "call_method" and node.target == target


def window_reduction(snode: Any) -> tuple[LoopBody, str] | None:
    """The reader's body as a reduction over its window, with the reduction
    type, or None when the body is not n loads of one buffer at constant
    offsets of one address combined by one associative op (scales by a
    constant and casts after the combine allowed)."""
    body: LoopBody = snode._body
    if body not in _windows:
        _windows[body] = _window_reduction(body)
    return _windows[body]


def _window_reduction(body: LoopBody) -> tuple[LoopBody, str] | None:
    if body.reduce_vars or body.has_op("reduction") or body.has_op("store_reduction"):
        return None
    graph = body.root_block.graph
    stores = [n for n in graph.nodes if _is(n, "store")]
    loads = [n for n in graph.nodes if _is(n, "load")]
    if len(stores) != 1 or len(loads) < 2:
        return None
    store = stores[0]
    _, out_name, store_ix, value = store.args[:4]
    if len(store.args) > 4 and store.args[4] is not None:
        return None  # a store mode (an atomic add): not a plain output
    # the ops between the combine and the store, replayed on the reduction's
    # result as they are: (target, args after the value, kwargs)
    epilogue: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
    while True:
        if _is(value, "to_dtype"):
            epilogue.append(("to_dtype", tuple(value.args[2:]), dict(value.kwargs)))
            value = value.args[1]
            continue
        if value.op == "call_method" and value.target in SCALE:
            x, c = value.args[1], value.args[2]
            if value.target == "mul" and _is(x, "constant"):
                x, c = c, x
            if not _is(c, "constant"):
                return None
            epilogue.append((value.target, (c,), {}))
            value = x
            continue
        break
    if value.op != "call_method" or value.target not in COMBINE:
        return None
    op = value.target
    leaves: list[Any] = []

    def collect(n: Any) -> bool:
        if _is(n, op):
            return collect(n.args[1]) and collect(n.args[2])
        if _is(n, "load"):
            leaves.append(n)
            return True
        return False

    if (
        not collect(value)
        or len(leaves) != len(loads)
        or len(OrderedSet(leaves)) != len(loads)
    ):
        return None
    bufs = OrderedSet([n.args[1] for n in leaves])
    if len(bufs) != 1 or any(len(n.users) != 1 for n in leaves):
        return None
    (buf,) = bufs
    exprs = [_index_expr(body, n.args[2]) for n in leaves]
    if any(e is None for e in exprs):
        return None
    deltas = [sympy.expand(e - exprs[0]) for e in exprs]
    if not all(d.is_Integer for d in deltas):
        return None
    lo = min(int(d) for d in deltas)
    base = sympy.expand(exprs[0] + lo)
    dims = _lattice([int(d) - lo for d in deltas])
    if dims is None:
        return None
    store_index = _index_expr(body, store_ix)
    if store_index is None:
        return None
    iter_vars = list(body.iter_vars)
    ranges = [body.var_ranges[v] for v in iter_vars]
    store_index = sympy.expand(store_index)
    strides = [store_index.coeff(v) for v in iter_vars]
    linear = sum((s * v for s, v in zip(strides, iter_vars)), sympy.S.Zero)
    if (
        any(not s.is_Integer for s in strides)
        or sympy.expand(store_index - linear) != 0
    ):
        return None  # not a strided output (a scatter or a modular layout)
    rtype = COMBINE[op]
    src_dtype = V.graph.get_dtype(buf)
    dtype = _combine_dtype(rtype, src_dtype)
    if dtype is None:
        return None
    w_strides = [s for s, _ in dims]

    def fn(index: Any, rindex: Any) -> Any:
        flat = base.subs(dict(zip(iter_vars, index))) + sum(
            (s * r for s, r in zip(w_strides, rindex)), sympy.S.Zero
        )
        v = ops.reduction(dtype, src_dtype, rtype, ops.load(buf, flat))
        for target, args, kwargs in reversed(epilogue):
            if target in SCALE:
                args = (ops.constant(*args[0].args[1:], **args[0].kwargs),)
            v = getattr(ops, target)(v, *args, **kwargs)
        out_ix = sum((s * i for s, i in zip(strides, index)), sympy.S.Zero)
        return ops.store_reduction(out_name, out_ix, v)

    args, var_ranges = dependencies.index_vars_squeeze(
        list(ranges), [n for _, n in dims], prefix="w"
    )
    return LoopBody(fn, args, var_ranges, *args), rtype
