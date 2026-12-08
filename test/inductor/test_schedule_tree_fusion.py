# Owner(s): ["module: inductor"]

import ast
import asyncio
import concurrent.futures
import contextlib
import copy
import dataclasses
import gc
import hashlib
import importlib
import inspect
import itertools
import json
import logging
import math
import os
import re
import sys
import tempfile
import textwrap
import time
import traceback
import types
import unittest
from unittest import mock

import sympy

import torch
import torch._functorch.config
import torch._inductor.config as inductor_config
import torch.nn.functional as F
from torch._dynamo.eval_frame import _debug_get_cache_entry_list
from torch._dynamo.exc import ShortenTraceback, SkipFrame
from torch._dynamo.source import ConstantSource
from torch._dynamo.utils import counters
from torch._inductor import compile_fx, metrics
from torch._inductor.async_compile import AsyncCompile, CompiledTritonKernels
from torch._inductor.codecache import _load_triton_kernel_from_source, code_hash
from torch._inductor.graph import GraphLowering
from torch._inductor.output_code import MockFXGraphCacheOutput
from torch._inductor.schedule_tree import (
    accumulate,
    configs,
    cost,
    fallback,
    fusion,
    loopir,
    realization,
    split_tile,
    structure,
    window,
)
from torch._inductor.schedule_tree.legality import (
    check_edge,
    identity_map,
    strided_write,
)
from torch._inductor.schedule_tree.lower import partial_dtype
from torch._inductor.schedule_tree.structure import (
    _norm_div,
    Cmp,
    Kernel,
    Member,
    normalize_index,
    Partition,
    terms,
    WHOLE,
)
from torch._inductor.scheduler import (
    FusedSchedulerNode,
    Scheduler,
    SchedulerNode,
    StarDep,
)
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.triton_bundler import TritonBundler
from torch._inductor.utils import (
    clear_caches,
    fresh_cache,
    Placeholder,
    run_and_get_code as _run_and_get_code,
)
from torch._inductor.virtualized import V
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU, IS_H100
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv, Identity, ModularIndexing
from torch.utils._sympy.value_ranges import ValueRanges


E4 = torch.float8_e4m3fn


def strip_kernel_paths(codes):
    # A "# kernel path:" comment names the cache directory, a random temp name
    # that a short-token assertion on the text can match.
    return [re.sub(r"(?m)^[ \t]*# kernel path: .*\n", "", c) for c in codes]


def run_and_get_code(fn, *args, **kwargs):
    out, codes = _run_and_get_code(fn, *args, **kwargs)
    return out, strip_kernel_paths(codes)


def kernel_names(codes):
    return [m for c in codes for m in re.findall(r"(triton_\w+)\.run\(", c)]


def widened_layout_conversions(ttgir):
    """(elements in, elements out) of every tt.broadcast in Triton's GPU IR
    that widens its operand and whose result is the operand of a
    ttg.convert_layout."""
    shape = r"tensor<([0-9x]+)x[a-z]\w*, [^>]*>+"
    wide = {}
    for m in re.finditer(
        rf"(%[\w.]+) = tt\.broadcast %[\w.]+ : {shape} -> {shape}", ttgir
    ):
        a, b = (math.prod(int(d) for d in g.split("x")) for g in m.groups()[1:])
        if b > a:
            wide[m.group(1)] = (a, b)
    moved = re.findall(r"= ttg\.convert_layout (%[\w.]+) :", ttgir)
    return [wide[v] for v in moved if v in wide]


# ---------------------------------------------------------------- the patterns


def rms_sum(x, w):
    return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w).sum()


def t2_chunk(x, residual, weight):
    x = x + residual
    var = x.pow(2).mean(-1, keepdim=True)
    xn = x * torch.rsqrt(var + 1e-6) * weight
    gate, up = xn.chunk(2, dim=-1)
    return F.silu(gate) * up


def t6_rms_col(x, w):
    return (x * torch.rsqrt(x.pow(2).mean(1, keepdim=True)) * w).sum(0)


def rms_flat_col(x, w, s):
    # an RMS norm per row with a scale per group of rows, under a column sum:
    # the row member is parallel over [groups, rows per group], the column
    # member reduces the flattened rows
    groups = s.shape[0]
    ms = (x.view(groups, x.shape[0] // groups, -1).pow(2) * s).mean(2)
    return (x * torch.rsqrt(ms.view(-1, 1)) * w).sum(0)


def rms_col_count(x, w):
    # a column sum and a column count of one normalized tensor: two partials
    # of one shape, fp32 and int64
    y = x * torch.rsqrt(x.pow(2).mean(1, keepdim=True)) * w
    return y.sum(0), (y > 0).sum(0)


def t6_rms_col_epilogue(x, w):
    # the column sum's finalize with an epilogue Inductor fuses into it
    return t6_rms_col(x, w) * 2 + 1


def t6_softmax_col(x):
    return x.softmax(1).sum(0)


def t6_rownorm_col(x):
    return (x / x.sum(1, keepdim=True)).sum(0)


def q1_mxfp4_pack(x):
    b = x.float().view(4096, 128, 32)
    e = torch.ceil(torch.log2(b.abs().amax(-1, keepdim=True).clamp(min=2**-127) / 6))
    q = torch.round(b * torch.exp2(-e)).clamp(-7, 7).to(torch.int8).view(4096, 2048, 2)
    packed = ((q[..., 0] & 0xF) | ((q[..., 1] & 0xF) << 4)).to(torch.uint8)
    return packed, (e + 127).to(torch.uint8)


def q2a_block128x128(x):
    M, N = x.shape
    b = x.float().view(M // 128, 128, N // 128, 128)
    s = b.abs().amax((1, 3), keepdim=True) / 448
    return (b / s).to(E4).view(-1, N), s


def q2b_colgroups128(x):
    b = x.float().view(32, 128, 4096)
    s = b.abs().amax(1, keepdim=True) / 448
    return (b / s).to(E4).view(4096, 4096), s


def q5_sum_group_amax(x):
    return x.float().sum(1).view(64, 64).amax(1)


def t7_mla(x, ln_w, ln_b, cos, sin, split=(64, 192)):
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    normed = (x - mean) / torch.sqrt(var + 1e-5) * ln_w + ln_b
    k_rot, k_pass = torch.split(normed.unsqueeze(1), list(split), dim=-1)
    return k_rot * cos + k_rot * sin, k_pass * 2


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def indexer_keys(h, ln_w, ln_b, cos, sin, rope=64):
    # the MLA indexer as its origin spells it: the rotation reads the
    # normalized row 32 columns to either side through a cat
    k = F.layer_norm(h, (h.shape[-1],), ln_w, ln_b, 1e-6).unsqueeze(2)
    k_rot, k_pass = torch.split(k, [rope, h.shape[-1] - rope], dim=-1)
    cos, sin = cos.unsqueeze(2), sin.unsqueeze(2)
    k_rot = (k_rot * cos) + (rotate_half(k_rot) * sin)
    return torch.cat([k_rot, k_pass], dim=-1).squeeze(2)


def blockwise_weight_quant(w):
    # torchao torch_blockwise_scale_weight_quant(w, 128) in plain torch
    h, wd = w.shape
    b = (
        w.reshape(h // 128, 128, wd // 128, 128)
        .permute(0, 2, 1, 3)
        .reshape(-1, 128 * 128)
    )
    amax = b.abs().amax(1, keepdim=True).clamp(min=1e-12)
    s = (448.0 / amax).to(torch.float32)
    q = (b * s).clamp(-448.0, 448.0).to(E4)
    return q.view(h // 128, wd // 128, 128, 128).permute(0, 2, 1, 3).reshape(h, wd), s


def layer_norm_fwd_bwd(rows, cols, dtype, dynamic=False):
    """LayerNorm forward + backward: the backward is Inductor's mix-order
    kernel (two row sums + dx with the dw / db column sums)."""
    x = torch.randn(rows, cols, device=GPU_TYPE, dtype=dtype, requires_grad=True)
    w = torch.randn(cols, device=GPU_TYPE, requires_grad=True)
    b = torch.randn(cols, device=GPU_TYPE, requires_grad=True)
    dy = torch.randn_like(x)
    if dynamic:
        torch._dynamo.mark_dynamic(x, 0)
        torch._dynamo.mark_dynamic(dy, 0)

    def fwd_bwd():
        x.grad = w.grad = b.grad = None
        F.layer_norm(x.float(), (cols,), w, b, 1e-5).to(x.dtype).backward(dy)
        return x.grad, w.grad, b.grad

    return fwd_bwd


def layer_norm_grads(f, rows, cols):
    """The gradients of `f` (a layernorm forward, eager or compiled) at `rows`."""
    g = torch.Generator(device=GPU_TYPE).manual_seed(rows)
    randn = lambda *shape: torch.randn(*shape, device=GPU_TYPE, generator=g)  # noqa: E731
    x, w, b, dy = randn(rows, cols), randn(cols), randn(cols), randn(rows, cols)
    leaves = [t.requires_grad_() for t in (x, w, b)]
    return torch.autograd.grad(f(*leaves), leaves, dy)


def layer_norm_rows_fwd_bwd(shape, cols, consumer, dynamic=()):
    """LayerNorm forward + backward over rows `shape` (several row dims that
    do not merge, CHUNKED_ROWS.md). `consumer="scale"`: the output is
    scaled per row by a tensor stored transposed ((t, b) strides), so every
    backward member indexes the rows as (b, t) (vit's shape).
    `consumer="nchw"`: x is a channels-first tensor permuted to
    channels-last, so the backward reads x and stores dx permuted
    (convnextv2's shape). `dynamic` names the row dims marked dynamic."""
    if consumer == "nchw":
        # convnextv2's shape without autograd: row sums of a channels-last
        # x next to column sums that also read a channels-first tensor, so
        # the column member keeps (b, hw) apart while the row member's rows
        # are one var
        b, h, w = shape
        x = torch.randn(b, h, w, cols, device=GPU_TYPE)
        g = torch.randn(b, cols, h, w, device=GPU_TYPE)
        for d in dynamic:
            torch._dynamo.mark_dynamic(x, d)
            torch._dynamo.mark_dynamic(g, d if d == 0 else d + 1)

        def rows_cols():
            return x.sum(-1), (x * g.permute(0, 2, 3, 1)).sum(dim=(0, 1, 2))

        return rows_cols
    else:
        b, t = shape
        leaf = torch.randn(b, t, cols, device=GPU_TYPE, requires_grad=True)
        x = leaf
        scale = torch.randn(t, b, device=GPU_TYPE).t()[:, :, None]
    weight = torch.randn(cols, device=GPU_TYPE, requires_grad=True)
    bias = torch.randn(cols, device=GPU_TYPE, requires_grad=True)
    dy = torch.randn(x.shape, device=GPU_TYPE)
    for d in dynamic:
        torch._dynamo.mark_dynamic(leaf, d)
        torch._dynamo.mark_dynamic(dy, d)
        torch._dynamo.mark_dynamic(scale, d)

    def fwd_bwd():
        leaf.grad = weight.grad = bias.grad = None
        out = F.layer_norm(x, (cols,), weight, bias, 1e-5) * scale
        out.backward(dy)
        return leaf.grad, weight.grad, bias.grad

    return fwd_bwd


def mix_order_bf16_rows(rows=6461, cols=2048, epilogue=False):
    """dpa_product_ctr's region sum_sum_sum_cb7600d659ff (the internal census):
    a bf16 activation's LayerNorm-style backward, two row sums and two column
    sums in the mix-order kernel, the result's bf16 column sum outside it (a
    split reduction); the rows are ragged against the chunk. `epilogue`: the
    column sums are stored in bf16 (node2's pointwise epilogue, the
    planner's own kernel after the mix-order one)."""
    x = torch.randn(rows, cols, device=GPU_TYPE, dtype=torch.bfloat16)
    a1, a2, a4 = (torch.randn(rows, cols, device=GPU_TYPE) for _ in range(3))
    w = torch.randn(cols, device=GPU_TYPE)
    s = torch.randn(rows, 1, device=GPU_TYPE)

    def f():
        xf = x.float()
        m3 = (xf * a1) * (a2 * (1 - a2))
        m4 = m3 * w
        s1 = m4.sum(1, keepdim=True)
        s2 = (m4 * a4).sum(1, keepdim=True)
        add = xf * a2 + (s / cols) * (m4 * cols - s1 - a4 * s2)
        c1 = add.to(torch.bfloat16)
        c2 = c1.sum(0, keepdim=True).view(cols).float()
        s3, s4 = (m3 * a4).sum(0), m3.sum(0)
        if epilogue == "cast":
            s3, s4 = s3.to(torch.bfloat16), s4.to(torch.bfloat16)
        elif epilogue == "add":
            return s3, s4, (s3 + s4).to(torch.bfloat16), add, c1, c2
        return s3, s4, add, c1, c2

    return f


def norms_sharing_weights(
    kind="rms", n=3, shape=(32768, 768), dtype=torch.float32, bias=False
):
    """test_mix_order_reduction's sharing-weights backward: `n` norms over one
    weight; the planner pairs each norm's row side with its own column sums,
    the regular fuser alone fuses the row sides (and the column sums)
    horizontally, so the policy pairs at member granularity."""
    M, N = shape
    xs = [
        torch.randn(M, N, dtype=dtype, device=GPU_TYPE, requires_grad=True)
        for _ in range(n)
    ]
    w = torch.randn(N, dtype=dtype, device=GPU_TYPE, requires_grad=True)
    b = (
        torch.randn(N, dtype=dtype, device=GPU_TYPE, requires_grad=True)
        if bias
        else None
    )
    dys = [torch.randn_like(xs[0]) for _ in range(n)]

    def f(xs, w, b):
        if kind == "rms":
            return [F.rms_norm(x, x.shape[-1:], w, eps=1e-5) for x in xs]
        return [F.layer_norm(x, x.shape[-1:], w, bias=b, eps=1e-5) for x in xs]

    leaves = [*xs, w] + ([b] if bias else [])

    def grads():
        ys = torch.compile(f)(xs, w, b)
        return torch.autograd.grad(ys, leaves, dys)

    return grads


def entry_lines(src):
    """The range-tree entry lines of a kernel (`x2 = xindex % 14`), in text
    order: Inductor numbers entries inner first per node."""
    return re.findall(r"^\s+((?:x|y|z|r\d+_)\d+ = .*)$", src, re.MULTILINE)


def mix_order_kernel(codes):
    """The source of the kernel launched on MixOrderReductionGrid, if any."""
    for code in codes:
        i = code.find("'grid_type': 'MixOrderReductionGrid'")
        if i < 0:
            continue
        start = max(code.rfind(m, 0, i) for m in ("@triton_heuristics", "@tree_launch"))
        return code[start : code.find("''', device_str", start)]
    return None


def stacked_rmsnorm_bwd(x, r, w1, w2, g1, g2):
    """Two chained rms norms (h1 = norm(x) * w1, y = h1 + r, h2 = norm(y) * w2)
    and their backward for upstream grads g2 (of h2) and g1 (of h1): the
    recomputed row stats, the per-row backward sums and dx, and the dw column
    sums, as in a recsys training graph."""

    def fwd(v):
        rs = torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-6)
        return v * rs, rs

    def bwd(n, rs, w, g):
        gw = g * w
        return (gw - n * (gw * n).mean(-1, keepdim=True)) * rs, (g * n).sum(0)

    w1f, w2f = w1.float(), w2.float()
    n1, rs1 = fwd(x.float())
    h1 = n1 * w1f
    n2, rs2 = fwd(h1 + r.float())
    dy, dw2 = bwd(n2, rs2, w2f, g2.float())
    dx, dw1 = bwd(n1, rs1, w1f, g1.float() + dy)
    outs = (h1, n2 * w2f, dx, dy, dw1, dw2)
    return tuple(o.to(x.dtype) for o in outs)


def fill_copy_col_sums(x, y, m):
    """A buffer with two writers in sequence (a constant fill, then a copy
    over all of it through a view), read through a broadcast by two column
    sums and by a later pointwise use, next to a producer that does not read
    it. A kernel that joins the producer with the sums must launch after the
    copy; the fill is far from the copied values, so a read of it shows."""
    rows, cols = x.shape
    p = x * y + 0.5
    buf = torch.full((cols,), 64.0, dtype=m.dtype, device=x.device)
    buf.as_strided((cols,), (1,)).copy_(m.squeeze())
    t = p + buf.view(1, cols).expand(rows, cols).float() / 8.0
    return p, t.sum(0), (t * t).sum(0), buf.float() * 2.0 + 1.0


def _fill_copy_args(rows=65536, cols=64):
    x, y = (torch.rand(rows, cols, device=GPU_TYPE) + 0.5 for _ in range(2))
    m = (torch.rand(1, cols, 1, device=GPU_TYPE) + 0.5).to(torch.bfloat16)
    return x, y, m


def _mla_args(rot, dtype=torch.float32):
    return (
        torch.randn(4096, 256, device=GPU_TYPE, dtype=dtype),
        torch.randn(256, device=GPU_TYPE, dtype=dtype),
        torch.randn(256, device=GPU_TYPE, dtype=dtype),
        torch.randn(4096, 1, rot, device=GPU_TYPE, dtype=dtype),
        torch.randn(4096, 1, rot, device=GPU_TYPE, dtype=dtype),
    )


# the sink backward's row kernel (the lane spelling of grid-reduce with the
# cut) forced through the decision seam: its codegen tests assert structure;
# the model's own verdict on it is a close call (plan 3ar)
SINK_ROW_SEAM = {"ST_FUSION_DECISION_BYPASS": "1", "ST_FUSION_DECISION_PREFER": "lanes"}


# reductions over the last dim, for test_piece_reduction_special_values
_PIECE_REDUCTIONS = {
    "amax": lambda x: x.amax(-1),
    "amin": lambda x: x.amin(-1),
    "argmax": lambda x: x.argmax(-1),
    "argmin": lambda x: x.argmin(-1),
    "max": lambda x: tuple(x.max(-1)),
    "min": lambda x: tuple(x.min(-1)),
    "sum": lambda x: x.sum(-1),
    "prod": lambda x: (x * 0.01 + 1).prod(-1),
    "mean": lambda x: x.mean(-1),
    "var": lambda x: x.var(-1),
    "any": lambda x: (x > 0).any(-1),
    "all": lambda x: (x < 0).all(-1),
    "logsumexp": lambda x: torch.logsumexp(x, -1),
}
# the row width past which the scores piece is looped (default 1024)
_PIECE_LOOPED_WIDTH = {"logsumexp": 4096, "max": 8192, "min": 8192}


@instantiate_parametrized_tests
class TestScheduleTreeFusion(TestCase):
    def setUp(self):
        super().setUp()
        # caches off: a test recompiles one graph under a mocked timer, an env
        # var or a GUARDS patch that is no part of the FX graph cache key; a
        # cache hit skips the planner and the shadow log stays empty
        ctx = inductor_config.patch(
            {
                "triton.schedule_tree_fusion": True,
                "triton.schedule_tree_strict": True,
                "triton.schedule_tree_shadow_log": True,
                "force_disable_caches": True,
            }
        )
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)
        # the audit sample off: a test pins what the gate decides; the sample
        # has its own test
        audit = mock.patch.object(cost, "AUDIT_FRACTION", 0.0)
        audit.__enter__()
        self.addCleanup(audit.__exit__, None, None, None)
        self._shadow_start = len(fusion.shadow_log)

    def tearDown(self):
        # a bug counted as a decline is still a failing test
        internal = [
            r for r in fusion.shadow_log[self._shadow_start :] if r.kind == "internal"
        ]
        self.assertFalse(internal, [(r.nodes, r.why) for r in internal])
        super().tearDown()

    def _check(self, fn, args, n_tree, n_total, tol=None, dynamic_dim0=False, ref=None):
        """Compile with the flag on; expect n_tree schedule-tree kernels among
        n_total Triton kernels and numerics against eager."""
        tol = tol or dict(rtol=1e-3, atol=1e-2)
        if dynamic_dim0:
            torch._dynamo.mark_dynamic(args[0], 0)
        ref = fn(*args) if ref is None else ref
        cfn = torch.compile(fn, fullgraph=True)
        fusion.shadow_log.clear()
        out, codes = run_and_get_code(cfn, *args)
        names = kernel_names(codes)
        self.assertEqual(len(names), n_total, names)
        tree = OrderedSet(
            r.kernel_name for r in fusion.shadow_log if r.status != "fallback"
        )
        self.assertEqual(sum(n in tree for n in names), n_tree, (names, tree))
        for r in fusion.shadow_log:
            if r.program is not None:
                self.assertEqual(
                    loopir.verify(r.program, parity=True), [], r.kernel_name
                )
            if r.idempotent is not None:
                self.assertTrue(
                    r.idempotent, f"{r.kernel_name}: lowering is not idempotent"
                )
        self._close(out, ref, tol)
        return cfn

    @contextlib.contextmanager
    def _cheap_eager_finalize(self):
        """The device table with an eager finalize at the stream's rate and a
        6 us fixed time (the table before the in-situ constants): the wrapper
        form of a small region passes the decision."""
        real = cost.device_constants

        def cheap(device):
            dev = real(device)
            k = dataclasses.replace(
                dev.k, finalize_seconds=6.0e-6, finalize_bandwidth=dev.k.bandwidth
            )
            return dataclasses.replace(dev, k=k)

        with mock.patch.object(cost, "device_constants", cheap):
            yield

    @contextlib.contextmanager
    def _priced(self):
        """The fusion decisions made while the block runs: (the candidate's
        cost, its decision, the device table) each."""
        seen = []
        real = cost.fusion_decision

        def spy(base, cand, dev):
            d = real(base, cand, dev)
            seen.append((cand, d, dev))
            return d

        with mock.patch.object(cost, "fusion_decision", spy):
            yield seen

    def _wrapper_added(self, kc, dev):
        """A wrapper-form candidate's added bytes by hand: the partials
        written, read back at the eager finalize's rate, its outputs and its
        fixed time per output."""
        self.assertGreater(kc.finalizes, 0)
        self.assertEqual((kc.finalize_launches, kc.issue), (0, 0.0))
        return (
            kc.partial_bytes
            + dev.bytes_of(kc.partial_bytes / dev.k.finalize_bandwidth)
            + kc.finalize_out_bytes
            + dev.bytes_of(kc.finalizes * dev.k.finalize_seconds)
        )

    @contextlib.contextmanager
    def _late_node_form_decline(self):
        """The node form declining at its own realization: inside
        `_take_node_form`, after the members are re-split, the node candidate
        does not realize. Yields the counts of re-splits and of their undos."""
        counts = {"resplit": 0, "undone": 0, "declined": 0}
        inside = []
        real_take = fusion._take_node_form
        real_realize = fusion.realize_or_decline
        real_resplit = fusion.resplit_lowering_pair

        def take(*args, **kwargs):
            inside.append(True)
            try:
                return real_take(*args, **kwargs)
            finally:
                inside.pop()

        def realize(*args):
            if inside:
                counts["declined"] += 1
                return None, "forced: the re-split members do not realize"
            return real_realize(*args)

        def resplit(*args):
            undo = real_resplit(*args)
            counts["resplit"] += 1

            def counted():
                counts["undone"] += 1
                undo()

            return counted

        with (
            mock.patch.object(fusion, "_take_node_form", take),
            mock.patch.object(fusion, "realize_or_decline", realize),
            mock.patch.object(fusion, "resplit_lowering_pair", resplit),
        ):
            yield counts

    @contextlib.contextmanager
    def _declines(self):
        """The post-pass's decline reasons logged while the block runs."""
        records: list[str] = []

        class Cap(logging.Handler):
            def emit(self, r):
                if "rejected" in r.getMessage():
                    records.append(r.getMessage())

        cap, lg = Cap(logging.DEBUG), logging.getLogger("torch._inductor.schedule_tree")
        level = lg.level
        lg.setLevel(logging.DEBUG)
        lg.addHandler(cap)
        try:
            yield records
        finally:
            lg.removeHandler(cap)
            lg.setLevel(level)

    def _close(self, out, ref, tol):
        outs = out if isinstance(out, (tuple, list)) else [out]
        refs = ref if isinstance(ref, (tuple, list)) else [ref]
        for o, r in zip(outs, refs):
            self.assertEqual(o.float(), r.float(), **tol)

    @contextlib.contextmanager
    def _scalar_fuse(self):
        """The decision is shown a plain fuse in its default form only (no
        x-kept twin of a one-row-a-program realization)."""
        select = fusion.select

        def forms(scheduler, base, realized, *a, **kw):
            realized = [
                r for r in realized if not (r[0].kind == "fuse" and r[0].x_kept)
            ]
            return select(scheduler, base, realized, *a, **kw)

        with mock.patch.object(fusion, "select", forms):
            yield

    @contextlib.contextmanager
    def _members(self):
        """The members the post-pass builds while the block runs, as
        (name, [ranges]); `joined` names the members built from a joined
        body rather than the node's own."""

        class Seen(list):
            joined: OrderedSet[str]

        seen = Seen()
        seen.joined = OrderedSet()
        orig = structure.Member.from_scheduler_node

        def spy(snode, partition=None, **kw):
            m = orig(snode, partition, **kw)
            seen.append((m.name, [int(m.ranges[v]) for v in m.vars]))
            if m.body is not snode._body:
                seen.joined.add(m.name)
            return m

        structure.Member.from_scheduler_node = staticmethod(spy)
        try:
            yield seen
        finally:
            structure.Member.from_scheduler_node = staticmethod(orig)

    def _taken_dims(self):
        taken = [r for r in fusion.shadow_log if r.status != "fallback"]
        return [[(int(d["extent"]), d["kind"]) for d in r.dims] for r in taken]

    @staticmethod
    def _bn_pair(x, w, b):
        # var_mean_mean_1fc0's BatchNorm-training pair: the channel stats
        # over (n, h, w) beside normalize, relu6 and the mean over (h, w)
        c = x.shape[1]
        red, sp = tuple(range(x.dim())), tuple(range(2, x.dim()))
        red = tuple(d for d in red if d != 1)
        shape = (1, c) + (1,) * (x.dim() - 2)
        var, mean = torch.var_mean(x.float(), red, correction=0, keepdim=True)
        y = (x.float() - mean) * torch.rsqrt(var + 1e-5) * w.view(shape) + b.view(shape)
        y = y.to(torch.bfloat16).float().clamp(0, 6)
        return y.mean(sp), var.flatten(), mean.flatten()

    @parametrize("flat", [False, True])
    @parametrize("merged_at_creation", [False, True])
    def test_member_joins_its_contiguous_spatial_pair(self, flat, merged_at_creation):
        # The body of an NCHW node keeps h and w as two loop vars under
        # loop_ordering_after_fusion (Inductor merges them after fusion and
        # skips tree nodes; with the flag off, fbcode's default, the body
        # arrives merged), so the tree realized each as its own tile dim and
        # the lane ran 7 elements. The member arrives with the pair joined,
        # as Inductor's merge_loops would do it: the kernel for [n, c, 7, 7]
        # is the kernel for [n, c, 49], under either setting of the flag
        x = torch.randn(8, 64, 7, 7, device=GPU_TYPE, dtype=torch.bfloat16)
        w, b = torch.randn(64, device=GPU_TYPE), torch.randn(64, device=GPU_TYPE)
        if flat:
            x = x.reshape(8, 64, 49)
        patch = {
            "triton.schedule_tree_mode": "take_all",
            "loop_ordering_after_fusion": not merged_at_creation,
        }
        with self._members() as members, inductor_config.patch(patch):
            self._check(self._bn_pair, (x, w, b), 2, 2, tol=dict(rtol=2e-2, atol=5e-2))
        stats = [r for n, r in members if len(r) >= 3]
        self.assertTrue(stats, members)
        self.assertTrue(all(49 in r and 7 not in r for r in stats), members)
        dims = self._taken_dims()
        self.assertTrue(any((49, "block") in d for d in dims), dims)
        self.assertNotIn(7, [e for d in dims for e, _ in d])

    @parametrize(
        "n,hw,red,halved",
        [
            (32, 7, "mean", True),
            (128, 7, "mean", True),
            (32, 5, "mean", False),
            (32, 9, "mean", False),
            (32, 7, "amax", False),
        ],
    )
    def test_tile_past_one_warp_is_emitted_in_named_halves(self, n, hw, red, halved):
        # var_mean_mean_3a94's kernel (n 32) and 19ff's (n 128, n looped): the
        # 49-lane tile is padded to 64, two warps along the last axis, and is
        # written as two 32-lane halves combined before one lane reduce, at
        # the rank of the unsplit text. Controls: a 25-lane tile fits one
        # warp, 81 lanes (padded to 128) would be four halves, past
        # split_tile.MAX_HALVES, and amax halves have no combine; all three
        # keep one r0_index
        x = torch.randn(n, 960, hw, hw, device=GPU_TYPE, dtype=torch.bfloat16)
        w, b = torch.randn(960, device=GPU_TYPE), torch.randn(960, device=GPU_TYPE)

        def fn(x, w, b):
            wv, bv = w.view(1, -1, 1, 1), b.view(1, -1, 1, 1)
            var, mean = torch.var_mean(x.float(), (0, 2, 3), correction=0, keepdim=True)
            y = (x.float() - mean) * torch.rsqrt(var + 1e-5) * wv + bv
            y = y.to(torch.bfloat16).float().clamp(0, 6)
            pooled = y.mean((2, 3)) if red == "mean" else y.amax((2, 3))
            return pooled, var.flatten(), mean.flatten()

        seen, select = [], fusion.select

        def forms(scheduler, base, realized, *a, **kw):
            seen.extend(str(r[0]) for r in realized)
            return select(scheduler, base, realized, *a, **kw)

        fusion.shadow_log.clear()
        with (
            inductor_config.patch({"triton.schedule_tree_mode": "additive"}),
            mock.patch.object(fusion, "select", forms),
        ):
            out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), x, w, b)
        # 3a94's persistent kernel is offered its x-kept form, 19ff's looped
        # one is not
        if hw == 7:
            self.assertEqual("fuse (x kept)" in seen, n == 32, seen)
        self._close(out, fn(x, w, b), dict(rtol=2e-2, atol=5e-2))
        fused = [r.kernel_name for r in fusion.shadow_log if r.status == "tree_fused"]
        self.assertEqual(len(fused), 1, [(r.status, r.why) for r in fusion.shadow_log])
        kernel = rf"def {fused[0]}\(.*?\n''', device_str"
        found = re.search(kernel, "\n".join(codes), re.DOTALL)
        self.assertIsNotNone(found, fused)
        src = found.group(0)
        block = {5: 32, 7: 64, 9: 128}[hw]
        self.assertIn(f"R0_BLOCK: tl.constexpr = {block}\n", src)
        shapes = re.findall(r"tl\.(?:full|broadcast_to)\(.*?\[([^\]]*)\]", src)
        shapes += re.findall(r"\)\[((?:None|:)[^\]]*)\]", src)
        self.assertEqual(max(len(dims.split(",")) for dims in shapes), 2, shapes)
        self.assertNotRegex(src, r"reshape|permute")
        index = re.findall(r"^ *r0_index(\w*) = (.*)$", src, re.MULTILINE)
        lane_sums = re.findall(r"tl\.sum\(([^()]*), 1\)", src)
        self.assertTrue(lane_sums, src)
        if not halved:
            self.assertEqual(index, [("", "tl.arange(0, R0_BLOCK)[None, :]")])
            self.assertTrue(all(re.fullmatch(r"\w+", v) for v in lane_sums), lane_sums)
            self.assertRegex(src, r"r0_mask( & r1_mask)? & xmask")
            return
        want = [
            ("_0", "tl.arange(0, 32)[None, :]"),
            ("_1", "32 + tl.arange(0, 32)[None, :]"),
        ]
        self.assertEqual(index, want)
        self.assertTrue(
            all(re.fullmatch(r"(\w+)_0 \+ \1_1", v) for v in lane_sums), lane_sums
        )
        self.assertNotIn("tl.arange(0, R0_BLOCK)", src)
        # the scalar grid's mask is all true: a half's masks leave it out
        self.assertRegex(src, r"tl\.load\(.*, r0_mask_0( & r1_mask)?, ")
        self.assertNotRegex(src, r"r0_mask_\d[^,\n]*& xmask")
        # n looped (19ff): the halves' welford states combined, then one reduce
        combine = r"welford_combine\((\w+)_0, (\w+)_0, (\w+)_0, \1_1, \2_1, \3_1\)"
        self.assertEqual(bool(re.search(combine, src)), n == 128)

    @parametrize("dtype,halved", [(torch.bool, False), (torch.int64, True)])
    def test_tile_with_a_bool_lane_sum_keeps_its_text(self, dtype, halved):
        # tl.sum widens an int1 operand before it adds and the halves' `+`
        # does not (two true lanes cancel), so a tile with a bool sum along
        # its lanes is not halved; the int64 count of the same mask is
        x = torch.randn(32, 960, 7, 7, device=GPU_TYPE, dtype=torch.bfloat16)
        w, b = torch.randn(960, device=GPU_TYPE), torch.randn(960, device=GPU_TYPE)

        def fn(x, w, b):
            wv, bv = w.view(1, -1, 1, 1), b.view(1, -1, 1, 1)
            var, mean = torch.var_mean(x.float(), (0, 2, 3), correction=0, keepdim=True)
            y = (x.float() - mean) * torch.rsqrt(var + 1e-5) * wv + bv
            y = y.to(torch.bfloat16).float().clamp(0, 6)
            return y.mean((2, 3)), (x.float() > 2).sum((2, 3), dtype=dtype)

        fusion.shadow_log.clear()
        with inductor_config.patch({"triton.schedule_tree_mode": "additive"}):
            out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), x, w, b)
        self.assertEqual(out[1], fn(x, w, b)[1])
        fused = [r.kernel_name for r in fusion.shadow_log if r.status == "tree_fused"]
        self.assertEqual(len(fused), 1, [(r.status, r.why) for r in fusion.shadow_log])
        src = "\n".join(codes)
        self.assertRegex(src, rf"def {fused[0]}\(")
        self.assertEqual("r0_index_1 = 32 + tl.arange(0, 32)" in src, halved)
        self.assertEqual("tl.arange(0, R0_BLOCK)" in src, not halved)

    def test_join_undone_when_another_member_reads_the_pair_apart(self):
        # The spatial sum's member has (h, w) as one var of 49; the consumer
        # reads a second input transposed (49*c + w//7 + 7*(w % 7) over its
        # own 49), which tells the two digits apart: unify splits the joined
        # var at 7 and the kernel has the pair as two atoms again
        x = torch.randn(64, 7, 7, device=GPU_TYPE)
        y = torch.randn(64, 7, 7, device=GPU_TYPE)

        def f(x, y):
            s = x.sum((1, 2))
            return s, x - s[:, None, None] + y.transpose(1, 2)

        with (
            self._members() as members,
            inductor_config.patch({"triton.schedule_tree_mode": "take_all"}),
        ):
            self._check(f, (x, y), 1, 1)
        self.assertTrue(all(r == [64, 49] for _, r in members), members)
        dims = self._taken_dims()
        self.assertEqual(len(dims), 1, dims)
        self.assertEqual(sorted(e for e, _ in dims[0]), [7, 7, 64], dims)

    def test_lane_candidate_spans_an_outer_run_of_a_joined_var(self):
        # a total sum's [C, A, B] is one var; the row sums are parallel over
        # (C, A): the lane grid-reduce takes that outer run of the joined var
        # (C whole and A, the outer atom of the (A, B) pair unify split back)
        # across the grid, one program per row, not C alone or nothing
        x = torch.randn(16, 512, 1024, device=GPU_TYPE)

        def f(x):
            return x.sum(), x.sum(-1)

        patch = {"triton.schedule_tree_mode": "take_all", "split_reductions": False}
        with inductor_config.patch(patch):
            self._check(f, (x,), 1, 1, tol=dict(rtol=1e-3, atol=1e-1))
        dims = self._taken_dims()
        self.assertEqual(len(dims), 1, dims)
        self.assertIn((16 * 512, "grid"), dims[0], dims)

    def test_lane_candidate_mixes_a_whole_var_and_an_outer_run(self):
        # the same pair on a strided input: C does not join A (its stride is
        # twice A's extent times B), so the total sum's member is [C, A*B]
        # and the row sums' [C, A | B]; the lane selection is C whole plus
        # the outer run of the joined (A, B) var, across the grid together
        x = torch.randn(32, 512, 1024, device=GPU_TYPE)[::2]

        def f(x):
            return x.sum(), x.sum(-1)

        patch = {"triton.schedule_tree_mode": "take_all", "split_reductions": False}
        with self._members() as members, inductor_config.patch(patch):
            self._check(f, (x,), 1, 1, tol=dict(rtol=1e-3, atol=1e-1))
        self.assertIn([16, 512 * 1024], [r for _, r in members], members)
        dims = self._taken_dims()
        self.assertEqual(len(dims), 1, dims)
        self.assertIn((16 * 512, "grid"), dims[0], dims)

    def test_joined_body_is_memoized_for_a_no_op(self):
        calls = []

        class Body:
            sizes = ((4,), (8,))

            def merge_loops(self):
                calls.append(self)
                return self

        body = Body()
        for _ in range(3):
            self.assertIs(structure.joined_body(body), body)
        self.assertEqual(len(calls), 1)

    @parametrize("width, pieces", [(256, (96, 160)), (6144, (2048, 4096))])
    def test_reduce_trees_do_not_follow_member_order(self, width, pieces):
        # a layer-normed row split into two pieces, each reduced again: the
        # kernel's two split trees came out as r1_ / r2_ in the order the
        # scheduler handed the piece members over, and the tile order, the
        # blocks and the autotune list followed. The trees are named by what
        # they are: both member orders give the same named dims, the same
        # fingerprint, the same emitted config list and the same bits (the
        # wide pieces loop, so the generator's per-nest enumeration is
        # exercised too). The names are this test's, not the decision: the
        # take is forced. The bits are compared at one config: two compiles
        # may autotune to different list entries, and another num_warps sums
        # in another order. The members' statements keep the scheduler's order
        rows = {256: 4096, 6144: 512}.get(width, 128)
        x = torch.randn(rows, width, device=GPU_TYPE)
        w, b = torch.randn(width, device=GPU_TYPE), torch.randn(width, device=GPU_TYPE)
        cos, sin = (torch.randn(rows, 1, pieces[0], device=GPU_TYPE) for _ in range(2))

        def normed(x):
            mean = x.mean(-1, keepdim=True)
            var = ((x - mean) ** 2).mean(-1, keepdim=True)
            return ((x - mean) / torch.sqrt(var + 1e-5) * w + b).unsqueeze(1)

        def outputs(x):
            rot, *keep = torch.split(normed(x), list(pieces), dim=-1)
            return [rot * cos + rot * sin] + [k * (i + 2) for i, k in enumerate(keep)]

        def f1(x):
            return tuple(outputs(x))

        def f2(x):  # the piece members in the other order
            return tuple(reversed(outputs(x)))

        from torch._inductor.runtime.triton_heuristics import CachingAutotuner

        def first_listed(self, launcher, *args, **kwargs):
            return 1.0 + self.launchers.index(launcher)

        seen = []
        patch = {"triton.schedule_tree_mode": "take_all"}
        if len(pieces) > 2:  # the wide row's stats as one reduction, not a split
            patch["split_reductions"] = False
        for f in (f1, f2):
            torch._dynamo.reset()
            fusion.shadow_log.clear()
            with (
                inductor_config.patch(patch),
                mock.patch.multiple(cost, GUARDS=(), MARGIN=0.0),
                mock.patch.object(CachingAutotuner, "bench", first_listed),
            ):
                out, codes = run_and_get_code(torch.compile(f, fullgraph=True), x)
            recs = [r for r in fusion.shadow_log if r.status == "tree_fused"]
            self.assertEqual(
                len(recs), 1, [(r.status, r.why) for r in fusion.shadow_log]
            )
            rec = recs[0]
            src = codes[0][codes[0].index(f"def {rec.kernel_name}") - 4000 :]
            start = src.index("configs=[")
            listed = src[start : src.index("],", start) + 1]
            dims = [(d["name"], int(d["extent"]), d["kind"]) for d in rec.dims]
            fp = {k: v for k, v in rec.fingerprint.items() if k != "kwargs"}
            seen.append((dims, fp, listed, out))
        (dims1, fp1, listed1, out1), (dims2, fp2, listed2, out2) = seen
        self.assertEqual(dims1, dims2)
        self.assertEqual(fp1, fp2)
        self.assertEqual(listed1, listed2)
        self.assertIn(
            pieces[0], [e for _, e, _ in dims1], dims1
        )  # the rotary piece's tree
        for a, b in zip(out1, reversed(out2)):
            self.assertTrue(
                torch.equal(a.view(torch.int32), b.view(torch.int32)),
                (a - b).abs().max(),
            )

    def test_sort_along_a_second_reduce_tree_declines(self):
        # TritonKernel.sort sorts along the kernel's first reduction axis;
        # a tree kernel whose sorted dim is its second reduce tree (the row
        # sum's lane is r0_, the sort runs over the other dim) has no axis
        # argument to give it: the emitter declines by name instead of
        # sorting the wrong axis
        x = torch.randn(1024, 32, 128, device=GPU_TYPE)

        def f(x):
            return x.sum(-1), torch.sort(x, 1).values

        ref = f(x)
        with (
            self._declines() as declines,
            inductor_config.patch({"triton.schedule_tree_mode": "take_all"}),
        ):
            out = torch.compile(f, fullgraph=True)(x)
        self._close(out[0], ref[0], dict(rtol=1e-4, atol=1e-4))  # the sum's order
        self.assertEqual(out[1], ref[1])  # the sorted values, exactly
        self.assertTrue(any("sort along" in d for d in declines), declines[:3])

    def test_no_join_when_an_access_reads_one_var_of_the_pair(self):
        # a per-column bias is read at the inner var alone: the pair is not
        # one run for every access of the member, so it stays two vars
        x = torch.randn(64, 7, 7, device=GPU_TYPE)
        bias = torch.randn(7, device=GPU_TYPE)

        def f(x, bias):
            y = x + bias
            return y.sum((1, 2)), (y * 2).sum((1, 2))

        with (
            self._members() as members,
            inductor_config.patch({"triton.schedule_tree_mode": "take_all"}),
        ):
            self._check(f, (x, bias), 1, 1)
        self.assertTrue(members)
        self.assertEqual(list(members.joined), [], members)
        self.assertTrue(all(r == [64, 7, 7] for _, r in members), members)

    @inductor_config.patch({"triton.nested_reduction": True})
    def test_nested_planner_stands_down(self):
        # rmsnorm + block amax is the nested planner's pair (small dim in r).
        # With the tree's post-pass taking pairs the planner stands down and
        # the tree's split move fuses the same two reductions into one
        # kernel; in "additive" / "replace" and with the tree off the planner
        # keeps the pair
        mode = "take_all"
        B, D, G = 256, 4096, 32

        def fn(x):
            y = x / torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-6)
            return y.view(B, D // G, G).abs().amax(dim=-1)

        x = torch.randn(B, D, device=GPU_TYPE)
        metrics.reset()
        with inductor_config.patch({"triton.schedule_tree_mode": mode}):
            self._check(fn, (x,), 1, 1)
        self.assertEqual(metrics.codegen_nested_reduction, 0)
        for flags in (
            {"triton.schedule_tree_mode": "additive"},
            {"triton.schedule_tree_mode": "replace"},
            {"triton.schedule_tree_fusion": False},
        ):
            torch._dynamo.reset()
            metrics.reset()
            with inductor_config.patch(flags):
                out = torch.compile(fn)(x)
            self.assertEqual(out, fn(x), rtol=1e-3, atol=1e-2)
            self.assertEqual(metrics.codegen_nested_reduction, 1)

    def _dynamic_rows(self, fn, rows, cols):
        """fn over a (rows, cols) bf16 input with dim 0 dynamic: the tree
        takes its static plan (same statuses, no more kernels), Inductor alone
        emits more kernels (the fusion is what the test sees), no symbolic
        mod or division is left in the kernel, and at every row count the
        dynamic kernel matches Inductor's own dynamic code bit for bit."""

        def compile_(dynamic, tree):
            torch._dynamo.reset()
            fusion.shadow_log.clear()
            x = torch.randn(rows[0], cols, device=GPU_TYPE, dtype=torch.bfloat16)
            if dynamic:
                torch._dynamo.mark_dynamic(x, 0)
            with inductor_config.patch({"triton.schedule_tree_fusion": tree}):
                cfn = torch.compile(fn)
                _, codes = run_and_get_code(cfn, x)
            return cfn, codes, [r.status for r in fusion.shadow_log]

        _, codes, static_status = compile_(False, True)
        n_static = len(kernel_names(codes))
        off, off_codes, _ = compile_(True, False)
        self.assertGreater(len(kernel_names(off_codes)), n_static)
        cfn, codes, status = compile_(True, True)
        self.assertEqual(status, static_status)
        # Inductor's own grouping around the tree's kernel may differ with
        # the sizes; the tree's plan does not
        self.assertLessEqual(len(kernel_names(codes)), n_static)
        src = codes[0]
        self.assertRegex(src, r"_xnumel = .*\bs\d+")  # really dynamic
        self.assertNotRegex(src, r"% \(?ks\d|// \(?ks\d")
        for r in rows:
            x = torch.randn(r, cols, device=GPU_TYPE, dtype=torch.bfloat16)
            for o, e in zip(cfn(x), off(x)):
                self.assertEqual(o.view(torch.uint8), e.view(torch.uint8))
        return src, off_codes[0]

    @staticmethod
    def _divisible_ks(src):
        """{ks arg: has tt.divisibility 16} over the kernels in src."""
        out = {}
        for m in re.finditer(
            r"'signature': \{(.*?)\}.*?'configs': \[\{(.*?)\}\]\}", src
        ):
            names = re.findall(r"'(\w+)':", m.group(1))
            hinted = {
                int(i)
                for i in re.findall(
                    r"\((\d+),\): \[\['tt.divisibility', 16\]\]", m.group(2)
                )
            }
            for i, n in enumerate(names):
                if n.startswith("ks"):
                    out[n] = out.get(n, False) or i in hinted
        return out

    def test_sides_facts_are_built_only_for_the_shadow_record(self):
        # the interpreter's facts of a take's sides have one reader, the
        # shadow record: a compile that keeps no record never runs the
        # interpreter (it enumerates every access's addresses in Python)
        from torch._inductor.schedule_tree import interpret

        B, D, G = 256, 4096, 32

        def fn(x):
            y = x / torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-6)
            return y.view(B, D // G, G).abs().amax(dim=-1)

        x = torch.randn(B, D, device=GPU_TYPE)
        take_all = {"triton.schedule_tree_mode": "take_all"}
        for record in (True, False):
            patch = {**take_all, "triton.schedule_tree_shadow_log": record}
            fusion.shadow_log.clear()
            counted = mock.patch.object(interpret, "summary", wraps=interpret.summary)
            with inductor_config.patch(patch), counted as summary:
                _, codes = run_and_get_code(torch.compile(fn, fullgraph=True), x)
            self.assertEqual(len(kernel_names(codes)), 1)
            taken = [r for r in fusion.shadow_log if r.status != "fallback"]
            sides = [len(r.interp_sides) for r in taken]
            if record:
                self.assertEqual(sides, [2])
                self.assertGreater(summary.call_count, 2)
            else:
                self.assertEqual(sides, [])
                self.assertEqual(summary.call_count, 0)

    @parametrize(
        "case,no_decision",
        [
            ("taken", ""),
            ("one_kernel", "one_kernel"),
            ("mix_order", "mix_order"),
            ("mix_order_opened", "split_alone"),
            ("split_sum", "split_alone"),
            ("unbacked", "ineligible"),
            ("small", "ineligible"),
            ("apart", "other"),
        ],
    )
    def test_scan_record_says_why_nothing_was_priced(self, case, no_decision):
        # a post-pass scan that prices no candidate names its class and every
        # pair it dropped; the taken pair is the control: no class, none dropped
        x = torch.randn(4096, 2048, device=GPU_TYPE)
        if case in ("taken", "small"):
            shape = (32, 960, 7, 7) if case == "taken" else (4, 64, 16, 16)
            x = torch.randn(shape, device=GPU_TYPE, dtype=torch.bfloat16)

            def fn(x):
                var, mean = torch.var_mean(x.float(), (0, 2, 3), keepdim=True)
                y = ((x.float() - mean) * torch.rsqrt(var + 1e-5)).to(torch.bfloat16)
                return y.float().clamp(0, 6).mean((2, 3)), var.flatten()

        elif case == "one_kernel":

            def fn(x):
                return x.sin() + 1

        elif case in ("mix_order", "mix_order_opened"):

            def fn(x):
                return x.sum(0), x.sum(1)

        elif case == "unbacked":
            x = torch.randn(256, 32, device=GPU_TYPE)
            torch._dynamo.decorators.mark_unbacked(x, 0)

            def fn(x):
                return x.sum(1, keepdim=True) * 2 + x

        elif case == "apart":

            def fn(x):
                return x.sin(), torch.arange(4096, device=x.device).float().cos()

        else:

            def fn(x):
                return x.sum()

        # the opened mix-order node passes the node check: the pairs left are
        # the node with the finalizes of its own split columns
        fusion.scan_log.clear()
        with mock.patch.object(fusion, "OPEN_STOCK_PAIR", case != "mix_order"):
            torch.compile(fn, fullgraph=True)(x)
        (scan,) = fusion.scan_log
        self.assertEqual(scan.no_decision, no_decision)
        reasons = {
            "taken": "",
            "one_kernel": r"1 Triton kernel of \d+ nodes",
            "mix_order": r"1 stock mix-order kernel of \d+ kernels; 1 x node: .*",
            "mix_order_opened": r"\d+ x own_finalize: .*",
            "split_sum": r"\d+ x own_finalize: .*",
            "unbacked": r"\d+ x node: op\d+: unbacked symbols.*",
            "small": "1 x candidates: .*",
            "apart": r"no pair within \d+ nodes shares data",
        }
        self.assertRegex(scan.reason, f"^{reasons[case]}$")
        self.assertEqual(scan.priced > 0, case == "taken")
        self.assertEqual(scan.fused, case == "taken")
        stages = [r.stage for r in scan.skipped]
        expect = {"mix_order": ["node"], "unbacked": ["node"]}
        expect.update(split_sum=["own_finalize"], small=["candidates"])
        expect["mix_order_opened"] = ["own_finalize"]
        self.assertEqual(stages, expect.get(case, []), scan.skipped)
        if case == "mix_order":
            self.assertIn("FusedMixOrderReductions", scan.skipped[0].why)
        fusion.scan_log.clear()
        with inductor_config.patch({"triton.schedule_tree_shadow_log": False}):
            torch._dynamo.reset()
            torch.compile(fn, fullgraph=True)(x)
        self.assertEqual(fusion.scan_log, [])

    @parametrize(
        "stages,no_decision",
        [
            (["node"], "mix_order"),
            (["node", "candidates"], "ineligible"),
            (["node", "own_finalize"], "ineligible"),
            (["own_finalize"], "split_alone"),
        ],
    )
    def test_scan_record_class_beside_a_mix_order_kernel(self, stages, no_decision):
        # a pair refused past the node check outranks the stock mix-order kernel
        sk = [fusion.SkippedRegion(["op0", "op1"], s, f"why {s}") for s in stages]
        scan = fusion.ScanRecord(4, kernels=4, mix_order=1, near=2, far=0, skipped=sk)
        scan.close()
        self.assertEqual(scan.no_decision, no_decision)
        self.assertIn(f"1 x {stages[-1]}: why {stages[-1]}", scan.reason)

    @parametrize("case", ["taken", "declined"])
    def test_lowered_records_under_the_switch(self, case):
        # ST_RECORD_LOWERED=1: every priced candidate and every side is
        # lowered for its text hash and register prior, a declined candidate
        # included; the taken one's hash is the emitted kernel's planned_text.
        # The switch moves no decision, and unset it records nothing
        if case == "taken":
            x = torch.randn(32, 960, 7, 7, device=GPU_TYPE, dtype=torch.bfloat16)

            def fn(x):
                var, mean = torch.var_mean(x.float(), (0, 2, 3), keepdim=True)
                y = ((x.float() - mean) * torch.rsqrt(var + 1e-5)).to(torch.bfloat16)
                return y.float().clamp(0, 6).mean((2, 3)), var.flatten()

        else:
            x = torch.randn(1 << 20, 64, device=GPU_TYPE, dtype=torch.bfloat16)

            def fn(x):
                rows = x.float().sum(-1)
                return rows, (rows * rows).sum()

        def decisions(switch):
            fusion.shadow_log.clear()
            fusion.scan_log.clear()
            fusion.lowered_log.clear()
            torch._dynamo.reset()
            with mock.patch.dict(os.environ, {"ST_RECORD_LOWERED": switch}):
                torch.compile(fn, fullgraph=True)(x)
            shadow = [
                (r.nodes, r.status, r.estimate, r.text) for r in fusion.shadow_log
            ]
            return shadow, [dataclasses.asdict(r) for r in fusion.scan_log]

        unset = decisions("0")
        self.assertEqual(fusion.lowered_log, [])
        self.assertEqual(decisions("1"), unset)
        cands = [r for r in fusion.lowered_log if r.role == "candidate"]
        sides = [r for r in fusion.lowered_log if r.role == "side"]
        self.assertGreaterEqual(len(sides), 2)
        for r in cands + sides:
            self.assertTrue(r.text and r.prior and r.prior["regs"] > 0 and r.config, r)
        self.assertEqual(len({r.text for r in cands + sides}), len(cands + sides))
        fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
        taken = [r.text for r in cands if r.taken]
        self.assertEqual(taken, [r.planned_text for r in fused])
        self.assertEqual(len(taken), case == "taken")
        if case == "declined":
            self.assertGreaterEqual(len(cands), 2)
            self.assertFalse(any(r.scored for r in cands))

    @parametrize("case", ["lone", "declined"])
    def test_stock_price_records_under_the_switch(self, case):
        # ST_RECORD_STOCK_PRICE=1 in additive mode: every kernel left to
        # Inductor gets a price record from the tree's realization of it
        # alone (a side an earlier decision call priced included), joined to
        # the emitted text by its Source Nodes (the two kernels of a split
        # reduction share theirs). The switch moves no decision and no text,
        # and unset it records nothing
        x = torch.randn(1 << 20, 64, device=GPU_TYPE, dtype=torch.bfloat16)

        def fn(x):
            rows = x.float().sum(-1)
            return rows if case == "lone" else (rows, (rows * rows).sum())

        def build(switch):
            fusion.scan_log.clear()
            fusion.stock_price_log.clear()
            torch._dynamo.reset()
            env = mock.patch.dict(os.environ, {"ST_RECORD_STOCK_PRICE": switch})
            with env, inductor_config.patch({"triton.schedule_tree_mode": "additive"}):
                _, codes = run_and_get_code(torch.compile(fn, fullgraph=True), x)
            codes = [re.sub(r"(?m)^# AOT ID: .*\n", "", c) for c in codes]
            return codes, [dataclasses.asdict(r) for r in fusion.scan_log]

        unset = build("0")
        self.assertEqual(fusion.stock_price_log, [])
        codes, scans = build("1")
        self.assertEqual((codes, scans), unset)
        self.assertEqual(scans[0]["priced"] > 0, case == "declined")
        emitted = re.findall(r"Source Nodes: \[([^\]]*)\]", "\n".join(codes))
        listed = {tuple(sorted(e.split(", "))) for e in emitted}
        recs = fusion.stock_price_log
        self.assertEqual(len(recs), 1 if case == "lone" else 3)
        self.assertEqual({tuple(r.sources) for r in recs}, listed)
        for r in recs:
            self.assertTrue(r.base and r.configs and not r.why, r)
            self.assertEqual(r.list_source, "tree list for the realization")
            self.assertEqual(r.base["config"], r.configs[0])
            launch = [c for c in r.cells if not c["guards"]] or r.cells
            self.assertEqual(len(r.cells), len(r.configs))
            best = min(c["time_us"] for c in launch)
            self.assertEqual(r.cells[r.picked]["time_us"], best)
            self.assertEqual((r.owner, r.earlier), ("inductor", case == "declined"))

    def test_unbacked_pair_is_recorded(self):
        # a row count without a hint (unbacked): the post-pass cannot plan
        # the reduction and its epilogue, and says so in the shadow log
        # instead of leaving the pair untried and unrecorded
        def fn(x, w):
            return x.sum(1, keepdim=True) * w + x

        x = torch.randn(256, 32, device=GPU_TYPE)
        w = torch.randn(256, 1, device=GPU_TYPE)
        torch._dynamo.decorators.mark_unbacked(x, 0)
        torch._dynamo.decorators.mark_unbacked(w, 0)
        fusion.shadow_log.clear()
        out = torch.compile(fn)(x, w)
        self.assertEqual(out, fn(x, w))
        whys = [str(r.why) for r in fusion.shadow_log if r.status == "fallback"]
        self.assertTrue(
            any("post-pass" in w and "unbacked symbols" in w for w in whys), whys
        )

    def test_dynamic_nvfp4_block_fuses(self):
        # the packed-pair read of the scale is 4096*ModularIndexing(4096*p0 +
        # 2*p1 + 1, 4096, s): the divisor-d mod rule makes it 4096*p0, the
        # read separates and the fusion is the static plan; the emitter prints
        # the normalized address (no `% ks0`)
        def fn(x):
            M, N = x.shape
            b = x.float().view(M, N // 16, 16)
            s = (b.abs().amax(-1, keepdim=True) / 6.0).to(torch.float8_e4m3fn)
            v = (b / s.float().clamp(min=1e-12)).clamp(-6, 6)
            code = (v.abs() * 2).round().clamp(max=7).to(torch.uint8)
            code = code | ((v < 0).to(torch.uint8) << 3)
            code = code.view(M, N // 2, 2)
            return code[..., 0] | (code[..., 1] << 4), s.view(M, N // 16)

        self._dynamic_rows(fn, [512, 384, 520], 1024)

    def test_dynamic_mx_dual_cast_fuses(self):
        # x.view(M // 32, 32, N) spells sizes as s//32, (s + 31)//32 and
        # 32*(s//32) across the members; the view's guard makes those exact
        # and the comparator equal, so the atoms agree and the dual cast is
        # one kernel as in the static plan
        def fn(x):
            M, N = x.shape
            xr = x.view(M, N // 32, 32)
            ra = xr.abs().amax(-1, keepdim=True).float()
            x_row = (
                (xr / (ra / 448.0).clamp(min=1e-12)).to(torch.float8_e4m3fn).view(M, N)
            )
            xc = x.view(M // 32, 32, N)
            ca = xc.abs().amax(1, keepdim=True).float()
            x_col = (
                (xc / (ca / 448.0).clamp(min=1e-12)).to(torch.float8_e4m3fn).view(M, N)
            )
            return x_row, x_col.t().contiguous(), ra, ca

        src, off_src = self._dynamic_rows(fn, [2048, 352, 1024], 1024)
        # the transposed store's stride ks0 is s, a multiple of 32 by the
        # view's guard: the tree hints it 16-divisible (st.global vectorizes),
        # Inductor's own kernels do not, and no guard is added
        self.assertEqual(self._divisible_ks(src), {"ks0": True})
        self.assertEqual(self._divisible_ks(off_src), {"ks0": False})

    @parametrize("dynamic", ["rows", "rows_and_cols"])
    @inductor_config.patch(
        {"triton.schedule_tree_mode": "take_all", "triton.nested_reduction": True}
    )
    def test_dynamic_nested_pair_fuses(self, dynamic):
        # rmsnorm + block amax with a dynamic batch (and a dynamic D): the
        # consumer's row var carries a size-1 split at the symbolic place
        # (s//128)/Max(1, s//128) that Inductor spells for dynamic sizes; a
        # size-1 split addresses nothing and takes no part in the write
        # strides' being disjoint, and Max(1, s//128) is s//128 once s//128 is
        # provably at least 1, so the pair is proven same-program and fuses
        def fn(x):
            B, D = x.shape
            y = x / torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-6)
            return y.view(B, D // 128, 128).abs().amax(dim=-1)

        metrics.reset()
        # at least a wave of rows: the selection hook declines pairs under
        # 132 programs on occupancy, which is not what this test is about
        if dynamic == "rows":
            x = torch.randn(256, 1024, device=GPU_TYPE)
            torch._dynamo.mark_dynamic(x, 0)
            cfn = torch.compile(fn)
            shapes = [(256, 1024), (384, 1024)]
        else:
            cfn = torch.compile(fn, dynamic=True)
            shapes = [(256, 512), (384, 1024), (512, 2048)]
        start = len(fusion.shadow_log)
        for B, D in shapes:
            x = torch.randn(B, D, device=GPU_TYPE)
            out, codes = run_and_get_code(cfn, x)
            self.assertEqual(out, fn(x), rtol=1e-3, atol=1e-2)
            whys = [str(r.why) for r in fusion.shadow_log[start:]]
            if dynamic == "rows":
                self.assertEqual(len(kernel_names(codes)), 1, whys)
        self.assertEqual(metrics.codegen_nested_reduction, 0)
        # with a dynamic D the realization still declines the pair ("2 looped
        # trees in a generalized kernel are not configured yet"); legality
        # must not be the reason in either case
        whys = [str(r.why) for r in fusion.shadow_log[start:]]
        self.assertFalse(
            [
                w
                for w in whys
                if "disjoint" in w or "symbolic split chunk" in w or "internal" in w
            ],
            whys,
        )

    def test_chunked_realization_declines_dynamic_columns(self):
        # the nested dynamic subset under take_all (the nested parity runner's
        # mode): layernorm + block amax under dynamic=True, the sub-parent
        # epilogue with a dynamic reduction axis, the materialized parent
        # output with a dynamic batch. The chunked (mix-order) realization is
        # persistent over the columns and a symbolic rnumel has no persistent
        # RBLOCK: Inductor's apply_feature_required_overrides raised on the
        # override ("cannot override persistent reduction with unknown
        # dynamic rnumel") and the pair was an internal error on st-integ's
        # tip. The chunked spelling declines by name instead; every graph
        # compiles and matches, no pair is an internal decline
        G = 16

        def ln_amax(x):
            y = F.layer_norm(x, (x.shape[-1],))
            return y.reshape(x.shape[0], -1, G).abs().amax(dim=-1)

        def sub_parent(x, weight):
            batch, dim = x.shape
            y = F.rms_norm(x, (dim,), weight)
            yg = y.view(batch, dim // G, G)
            scale = (yg.abs().amax(dim=-1) / 6.0).clamp(min=1e-12, max=448.0)
            pairs = yg.view(batch, dim // G, G // 2, 2)
            return (pairs[..., 0] + 2 * pairs[..., 1]) / scale.unsqueeze(-1)

        def materialized(x):
            n = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6)
            return n, n.view(x.shape[0], 1024 // 32, 32).abs().amax(dim=-1)

        def mark(tensors, dims):
            for t, d in zip(tensors, dims):
                torch._dynamo.mark_dynamic(t, d)
            return tensors

        cases = [
            (
                ln_amax,
                True,
                [(torch.randn(B, 4096, device=GPU_TYPE),) for B in (32, 64)],
            ),
            (
                sub_parent,
                False,
                [
                    mark(
                        (
                            torch.randn(4, D, device=GPU_TYPE),
                            torch.randn(D, device=GPU_TYPE),
                        ),
                        (1, 0),
                    )
                    for D in (4096, 4608)
                ],
            ),
            (
                materialized,
                False,
                [
                    mark((torch.randn(B, 1024, device=GPU_TYPE),), (0,))
                    for B in (32, 48)
                ],
            ),
        ]
        for fn, dynamic, inputs in cases:
            torch._dynamo.reset()
            fusion.shadow_log.clear()
            with (
                inductor_config.patch(
                    {
                        "triton.schedule_tree_mode": "take_all",
                        "triton.nested_reduction": True,
                    }
                ),
                self._declines() as declines,
            ):
                cfn = torch.compile(fn, dynamic=dynamic, fullgraph=True)
                for args in inputs:
                    self.assertEqual(cfn(*args), fn(*args), atol=1e-2, rtol=1e-2)
            whys = [str(r.why) for r in fusion.shadow_log] + list(declines)
            self.assertFalse(
                [w for w in whys if "internal" in w or "cannot override" in w], whys
            )

    # ---- the compile-time arbiter (MIXORDER_FP_PLAN.md 4b')

    class _FakeSched:
        current_device = torch.device(GPU_TYPE)

        def get_backend(self, device):
            return object()

    def _arbitrate(self, specs, timed=None, **patch):
        """specs: name -> (ms, spills, predicted); the sources are the names,
        the timer mocked (no kernel compiled; the real timer's abort rule, one
        rep past the bound ends it), a fresh graph per call unless `graph` is
        passed through patch."""
        graph = patch.pop("graph", None) or _FakeGraph()
        alts = [
            fusion.Alternative(n, [fusion.Launch(n, [], [])], pred)
            for n, (_, _, pred) in specs.items()
        ]

        def timer(scheduler, launches, device, bound=None, inputs=None):
            if timed is not None:
                timed.append(launches[0].src)
            ms, spills, _ = specs[launches[0].src]
            return ms, spills, bound is not None and ms > bound

        cfg = {
            "triton.schedule_tree_arbiter": True,
            "triton.schedule_tree_arbiter_budget": 100,
            **patch,
        }
        with (
            V.set_graph_handler(graph),
            inductor_config.patch(cfg),
            mock.patch.object(fusion, "_time_sequence", timer),
        ):
            return fusion.arbitrate(self._FakeSched(), alts)

    @unittest.skipUnless(GPU_TYPE == "cuda", "CUDA graphs")
    def test_arbiter_replay_capture_with_dead_kernels_pending(self):
        # A collection inside the replay's capture finalizes the kernels a
        # tuning sweep dropped; their module unload is refused on a capturing
        # stream and the capture fails (901), so the arbiter would fall back
        # to do_bench. The replay keeps the collector off inside the capture
        # and leaves the dead kernels pending.
        from triton.compiler.compiler import CompiledKernel

        from torch._inductor.runtime import static_triton_launcher

        Static = static_triton_launcher.StaticallyLaunchedTritonKernel

        unloads = []  # per unload of a loaded module: was the stream capturing

        def spy(orig):
            def run(kernel):
                if kernel.module is not None or getattr(kernel, "modules", None):
                    unloads.append(torch.cuda.is_current_stream_capturing())
                return orig(kernel)

            return run

        x = torch.randn(1 << 16, device=GPU_TYPE)
        out = torch.empty_like(x)
        enabled_in_capture = []

        def call(args):
            if torch.cuda.is_current_stream_capturing():
                enabled_in_capture.append(gc.isenabled())
                if gc.isenabled():  # stands in for an automatic collection
                    gc.collect()
            torch.add(args[0], 1, out=args[1])

        mod = types.SimpleNamespace(call=call)
        patch = {"coordinate_descent_tuning": True, "force_disable_caches": True}
        gc.collect()
        thresholds = gc.get_threshold()
        # collector on but never triggered: the sweep's losers stay pending
        gc.set_threshold(0)
        try:
            with inductor_config.patch(patch):
                torch.compile(lambda a: (a * 2 + 1).sum())(x)
            triton_del, static_close = spy(CompiledKernel.__del__), spy(Static.close)
            with (
                mock.patch.object(CompiledKernel, "__del__", triton_del),
                mock.patch.object(Static, "close", static_close),
            ):
                ms = fusion._replay_ms(mod, [x, out], None, x.device, 5)
                pending_after_replay = not unloads
                gc.collect()
        finally:
            gc.set_threshold(*thresholds)
        self.assertGreater(ms, 0)
        self.assertEqual(enabled_in_capture, [False])
        self.assertTrue(gc.isenabled())
        self.assertTrue(pending_after_replay, "the replay collected")
        self.assertTrue(unloads, "no dead kernel was pending: nothing was tested")
        self.assertFalse(any(unloads), unloads)
        # a caller that runs with the collector off stays that way
        gc.disable()
        try:
            self.assertGreater(fusion._replay_ms(mod, [x, out], None, x.device, 5), 0)
            self.assertFalse(gc.isenabled())
        finally:
            gc.enable()

    def test_arbiter_keeps_the_default_when_a_sequence_was_not_replayed(self):
        # a sequence the replay could not capture is timed by do_bench for the
        # record, and a decision is never made on it: do_bench times the host's
        # enqueue for short sequences (the launch-count bias the replay
        # removed) and two instruments do not compare. The candidate's
        # do_bench time is the faster one; the default stands, the record says
        # "unmeasurable" with the reason and both times
        import json
        import tempfile

        feedback = os.path.join(tempfile.mkdtemp(), "arbiter.jsonl")
        alts = [
            fusion.Alternative(n, [fusion.Launch(n, [], [])], pred)
            for n, pred in (("inductor", 1.0), ("fuse", 0.5))
        ]

        def timer(scheduler, launches, device, bound=None, inputs=None):
            if launches[0].src == "fuse":
                return fusion.Timing(
                    0.5, 0, fallback_reason="RuntimeError: capture refused"
                )
            return fusion.Timing(1.0, 0, instrument="graph_replay")

        cfg = {
            "triton.schedule_tree_arbiter": True,
            "triton.schedule_tree_arbiter_budget": 100,
            "triton.schedule_tree_arbiter_log": feedback,
        }
        with (
            V.set_graph_handler(_FakeGraph()),
            inductor_config.patch(cfg),
            mock.patch.object(fusion, "_time_sequence", timer),
        ):
            arb = fusion.arbitrate(self._FakeSched(), alts)
        self.assertIsNone(arb.chosen)
        self.assertIn(
            "unmeasurable: replay unavailable (fuse: RuntimeError: capture refused)",
            arb.why,
        )
        self.assertEqual(arb.times_ms, {"inductor": 1.0, "fuse": 0.5})
        recs = [json.loads(ln) for ln in open(feedback)]
        decision = next(r for r in recs if r["kind"] == "decision")
        self.assertEqual(decision["disposition"], "unmeasurable")
        self.assertIsNone(decision["chosen"])
        by_name = {a["name"]: a for a in decision["alternatives"]}
        self.assertEqual(by_name["fuse"]["instrument"], "do_bench")
        self.assertEqual(by_name["fuse"]["time_ms"], 0.5)
        self.assertEqual(by_name["inductor"]["instrument"], "graph_replay")

    def test_arbiter_deterministic_choice(self):
        # the fastest wins
        arb = self._arbitrate(
            {"a": (1.0, 0, 5.0), "b": (0.5, 0, 9.0), "c": (0.9, 0, 1.0)}
        )
        self.assertEqual(arb.chosen.name, "b")
        self.assertEqual(arb.why, "arbiter: a 1000.0 us, b 500.0 us, c 900.0 us -> b")
        # the default's time bounds the rest: a candidate past ARBITER_ABORT
        # of it is cut short at its first rep, censored, never the winner
        arb = self._arbitrate({"a": (1.0, 0, 5.0), "b": (5.0, 0, 1.0)})
        self.assertEqual(arb.chosen.name, "a")
        self.assertEqual(arb.why, "arbiter: a 1000.0 us, b >= 5000.0 us (aborted) -> a")
        # a tie within the noise goes to the earliest in position (the
        # default), whatever the model predicted
        arb = self._arbitrate(
            {"a": (1.01, 0, 5.0), "b": (1.00, 0, 1.0), "c": (1.02, 0, 3.0)}
        )
        self.assertEqual(arb.chosen.name, "a")
        arb = self._arbitrate({"a": (1.05, 0, 5.0), "b": (1.00, 0, 1.0)})
        self.assertEqual(arb.chosen.name, "b")
        # spills are diagnostic, not a veto: the measured time decides, the
        # count is in the text
        arb = self._arbitrate({"a": (2.0, 0, 1.0), "b": (0.1, 4, 1.0)})
        self.assertEqual(arb.chosen.name, "b")
        self.assertIn("b 100.0 us (4 spills)", arb.why)
        arb = self._arbitrate({"a": (1.0, 2, 1.0), "b": (1.5, 0, 1.0)})
        self.assertEqual(arb.chosen.name, "a")
        # a candidate that fails to run is out; the default's failure is no
        # comparison, not an infinitely slow baseline: it stands, named
        arb = self._arbitrate(
            {"a": (3.0, 0, 1.0), "b": (float("inf"), 0, 9.0), "c": (2.0, 0, 9.0)}
        )
        self.assertEqual(arb.chosen.name, "c")
        arb = self._arbitrate({"a": (float("inf"), 0, 1.0), "b": (3.0, 0, 9.0)})
        self.assertIsNone(arb.chosen)
        self.assertIn("a did not run", arb.why)
        # off: no choice, the reason named
        arb = self._arbitrate(
            {"a": (2.0, 0, 1.0), "b": (0.1, 0, 1.0)},
            **{"triton.schedule_tree_arbiter": False},
        )
        self.assertIsNone(arb.chosen)
        self.assertEqual(arb.why, "arbiter off")
        # deterministic mode: no timing-dependent decision, the default stands
        timed = []
        arb = self._arbitrate(
            {"a": (2.0, 0, 1.0), "b": (0.1, 0, 1.0)}, timed, deterministic=True
        )
        self.assertIsNone(arb.chosen)
        self.assertEqual(
            (arb.why, timed), ("arbiter: deterministic mode, a stands", [])
        )

    def test_arbiter_budget_and_cache(self):
        # the budget counts kernels compiled for timing (one per fake launch)
        graph = _FakeGraph()
        timed = []
        budget = {"triton.schedule_tree_arbiter_budget": 3, "graph": graph}
        arb = self._arbitrate({"a": (1.0, 0, 1.0), "b": (0.5, 0, 1.0)}, timed, **budget)
        self.assertEqual(arb.chosen.name, "b")
        # the same alternatives again: a cache hit, nothing timed, no budget spent
        arb = self._arbitrate({"a": (1.0, 0, 1.0), "b": (0.5, 0, 1.0)}, timed, **budget)
        self.assertEqual(arb.chosen.name, "b")
        self.assertEqual(
            timed, ["a", "b", "a", "a"]
        )  # a's two bracket re-timings cost nothing
        with V.set_graph_handler(graph):
            st = fusion._arbiter_state()
            self.assertEqual((st["spent"], st["timed"], st["offered"]), (2, 2, 4))
        # one kernel of budget left: the default (cached) and the best
        # predicted of the new ones are compared, the rest named as not timed
        arb = self._arbitrate(
            {"a": (1.0, 0, 1.0), "c": (0.9, 0, 5.0), "d": (0.8, 0, 1.0)},
            timed,
            **budget,
        )
        self.assertEqual(arb.chosen.name, "d")
        self.assertIn("not timed (budget): c", arb.why)
        # the budget spent: the default stands, the reason names the budget
        arb = self._arbitrate({"a": (1.0, 0, 1.0), "e": (0.1, 0, 1.0)}, timed, **budget)
        self.assertIsNone(arb.chosen)
        self.assertIn("budget of 3 kernels spent (3 used): a stands", arb.why)
        # a budget never selects without the default: an uncached default
        # beside cached candidates stands, whatever their times
        arb = self._arbitrate(
            {"z": (9.0, 0, 1.0), "b": (0.5, 0, 1.0), "d": (0.8, 0, 1.0)},
            timed,
            **budget,
        )
        self.assertIsNone(arb.chosen)
        self.assertIn(
            "budget of 3 kernels spent (3 used): z not timed, stands", arb.why
        )

    def test_arbiter_keeps_the_default_when_the_baseline_moves(self):
        # the bracket: a candidate wins only if the default, re-timed after
        # it, agrees with its first time within the noise; a baseline that
        # moved names interference and stands
        seen = []

        def timer(scheduler, launches, device, bound=None, inputs=None):
            seen.append(launches[0].src)
            if launches[0].src == "a":
                return (1.0 if seen.count("a") == 1 else 1.3), 0, False
            return 0.7, 0, False

        alts = [
            fusion.Alternative(n, [fusion.Launch(n, [], [])], 0.0) for n in ("a", "b")
        ]
        cfg = {
            "triton.schedule_tree_arbiter": True,
            "triton.schedule_tree_arbiter_budget": 100,
        }
        with (
            V.set_graph_handler(_FakeGraph()),
            inductor_config.patch(cfg),
            mock.patch.object(fusion, "_time_sequence", timer),
        ):
            arb = fusion.arbitrate(self._FakeSched(), alts)
        self.assertIsNone(arb.chosen)
        self.assertIn(
            "a re-timed 1300.0 us against 1000.0: unstable, it stands", arb.why
        )
        self.assertEqual(seen, ["a", "b", "a"])

    @unittest.skipUnless(IS_H100, "the catalog shape is an H100 measurement")
    def test_arbiter_decides_layer_norm_by_measurement(self):
        # O_layer_norm_fwd_bwd_mo_off (the catalog, MIXORDER_FP_PLAN.md 3k):
        # the LN backward pair, whose node form the integration tip measured
        # 1.48x slower and the input-fix tip 1.63x faster than Inductor's
        # kernels. Under the arbiter (gate "always": the measurement itself
        # is under test) the model's finalist is timed as a sequence against
        # Inductor's sequence for the region; whichever it picks, the
        # compiled function must be no slower than Inductor's own. Each timed
        # sequence is checked to carry its kernels' own text and Inductor's
        # side to be more than one kernel; the feedback carries the decision
        # and, when the tree won, the codegen pin hit with the frozen config.
        import json
        import tempfile

        from torch._inductor.runtime.benchmarking import benchmarker

        x = torch.randn(
            4096, 4096, device=GPU_TYPE, dtype=torch.bfloat16, requires_grad=True
        )
        w = torch.randn(4096, device=GPU_TYPE, requires_grad=True)
        b = torch.randn(4096, device=GPU_TYPE, requires_grad=True)
        dy = torch.randn(4096, 4096, device=GPU_TYPE, dtype=torch.bfloat16)

        def fn():
            y = F.layer_norm(x.float(), (4096,), w, b, 1e-5).to(x.dtype)
            return torch.autograd.grad(y, (x, w, b), dy)

        ref = fn()
        lengths = []
        real = fusion._sequence_source

        def checked(launches, device, inputs=None):
            src = real(launches, device, inputs)
            for i, l in enumerate(launches):
                kernel = l.src[l.src.index("@triton.jit") :]
                self.assertIn(
                    kernel.replace(str(Placeholder.KERNEL_NAME), f"triton_{i}"), src
                )
                self.assertIn(f"triton_{i}.run(", src)
            self.assertIn("def produce():", src)
            self.assertIn("INPUTS = [", src)
            lengths.append(len(launches))
            return src

        logged = []
        handler = logging.Handler()
        handler.emit = lambda r: logged.append(r.getMessage())  # type: ignore[method-assign]
        logger = logging.getLogger("torch._inductor.schedule_tree.fusion")
        logger.addHandler(handler)
        level = logger.level
        logger.setLevel(logging.DEBUG)
        times = {}
        feedback = os.path.join(tempfile.mkdtemp(), "arbiter.jsonl")
        arbiter = {
            "triton.schedule_tree_mode": "take_all",
            "triton.schedule_tree_arbiter": True,
            "triton.schedule_tree_arbiter_budget": 16,
            "triton.schedule_tree_arbiter_gate": "always",
            "triton.schedule_tree_arbiter_log": feedback,
        }
        try:
            for mode, patch in (
                ("inductor", {"triton.schedule_tree_fusion": False}),
                ("arbiter", arbiter),
            ):
                torch._dynamo.reset()
                fusion.shadow_log.clear()
                patch = {
                    "triton.mix_order_reduction": False,
                    "force_disable_caches": True,
                    **patch,
                }
                with (
                    inductor_config.patch(patch),
                    mock.patch.object(fusion, "_sequence_source", checked),
                ):
                    cfn = torch.compile(fn, fullgraph=False)
                    out, _ = run_and_get_code(cfn)
                    for o, r in zip(out, ref):
                        self.assertEqual(o, r, rtol=5e-2, atol=5e-1)
                    times[mode] = benchmarker.benchmark_gpu(cfn, rep=100)
        finally:
            logger.removeHandler(handler)
            logger.setLevel(level)
        arbitrated = [m for m in logged if "arbiter (fusion decision" in m]
        self.assertTrue(arbitrated, logged[-5:])
        self.assertIn(" -> ", arbitrated[0])
        self.assertGreaterEqual(max(lengths, default=0), 2, lengths)
        self.assertLessEqual(
            times["arbiter"], 1.05 * times["inductor"], (times, arbitrated)
        )
        recs = [json.loads(ln) for ln in open(feedback)]
        decided = [
            r for r in recs if r["kind"] == "decision" and r["disposition"] == "timed"
        ]
        self.assertTrue(decided, recs)
        # each timed sequence was captured and replayed (no host enqueue in
        # the sample); do_bench is the fallback for a sequence that does not capture
        instruments = [
            a["instrument"] for a in decided[0]["alternatives"] if a["timed"]
        ]
        self.assertTrue(
            instruments and all(i == "graph_replay" for i in instruments),
            decided[0]["alternatives"],
        )
        if decided[0]["chosen"] != "inductor":
            pins = [
                r
                for r in recs
                if r["kind"] == "disposition" and r["disposition"] == "codegen"
            ]
            self.assertTrue(pins and pins[0]["pin_hit"], pins)
            self.assertTrue(pins[0]["frozen"], pins)

    @unittest.skipUnless(IS_H100, "the catalog shape is an H100 measurement")
    def test_arbiter_pins_the_measured_config(self):
        # The arbiter times a kernel under a benchmark name; its final codegen
        # compiles the same text under its own and would autotune again (the
        # 8-vs-1-warp flip seen across processes). A tree kernel the arbiter
        # chose carries the measured config frozen in its own text
        # (inductor_meta["frozen_config"]: one config, no autotune, no
        # coordinate descent, no RBLOCK scaling), so it is in the artifact
        # and every cache key; Inductor's own kernels keep the lookup-table
        # pin. With caches ON and one cache dir, the first fresh process
        # arbitrates and compiles, the second restores the graph from the
        # FX cache without arbitrating: both run the frozen configs, and
        # agree on the plan and on every kernel's config. The measurement is
        # real (compile, autotune, the config that ran); the times compared
        # are fixed, a candidate at half its default and the default the same
        # when re-timed, so the arbitration is conclusive on a busy GPU too
        # (a default that moved between its two timings stands unfrozen).
        import json
        import subprocess
        import sys
        import tempfile

        script = textwrap.dedent(
            """
            import dataclasses, gc, json, re
            import torch, torch.nn.functional as F
            import torch._inductor.config as cfg
            import torch._inductor.schedule_tree.fusion as fusion
            from torch._dynamo.utils import counters
            from torch._inductor.runtime.triton_heuristics import CachingAutotuner, generate_lookup_hash_from_source_code
            from torch._inductor.utils import run_and_get_code
            measure, arbitrate, defaults, timed = fusion._time_sequence, fusion.arbitrate, [], []
            def fixed_times(scheduler, launches, device, bound=None, inputs=None):
                t = fusion._as_timing(measure(scheduler, launches, device, None, inputs))
                timed.append(t.ms)
                ms = 1.0 if any(launches is d for d in defaults) else 0.5
                return t if t.ms == float("inf") else dataclasses.replace(t, ms=ms)
            def note_default(scheduler, alternatives, *args, **kwargs):
                defaults.append(alternatives[0].launches)
                return arbitrate(scheduler, alternatives, *args, **kwargs)
            fusion._time_sequence, fusion.arbitrate = fixed_times, note_default
            x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            w = torch.randn(4096, device="cuda", requires_grad=True)
            b = torch.randn(4096, device="cuda", requires_grad=True)
            dy = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
            def fn():
                y = F.layer_norm(x.float(), (4096,), w, b, 1e-5).to(x.dtype)
                return torch.autograd.grad(y, (x, w, b), dy)
            patch = {"triton.schedule_tree_fusion": True, "triton.schedule_tree_mode": "take_all", "triton.mix_order_reduction": False,
                     "triton.schedule_tree_arbiter": True, "triton.schedule_tree_arbiter_budget": 16, "triton.schedule_tree_arbiter_gate": "always", "force_disable_caches": False}
            with cfg.patch(patch):
                _, codes = run_and_get_code(torch.compile(fn, fullgraph=False))
            names = [m for c in codes for m in re.findall(r"(triton_\\w+)\\.run\\(", c)]
            final, pinned, frozen = {}, 0, 0
            for at in gc.get_objects():
                try:
                    if not isinstance(at, CachingAutotuner) or not at.launchers:
                        continue
                except ReferenceError:  # a dead weak proxy among the objects
                    continue
                name = at.fn.__name__
                if re.fullmatch(r"triton_\\d+", name):
                    continue  # the arbiter's own benchmark modules
                c = at.launchers[0].config
                final[name] = [dict(c.kwargs), c.num_warps, c.num_stages]
                fz = at.inductor_meta.get("frozen_config")
                if fz:
                    frozen += 1
                    want = [{k: v for k, v in fz.items() if k not in ("num_warps", "num_stages")}, fz["num_warps"], fz["num_stages"]]
                    assert want == final[name], ("frozen", name, final[name], fz)
                    assert not at.configs or len(at.configs) == 1, (name, at.configs)  # the autotuner frees the list after precompile
                pin = cfg.autotune_lookup_table.get(generate_lookup_hash_from_source_code(str(at.size_hints), at.fn.src))
                if pin is not None and not fz:
                    pinned += 1
                    want = [{k: v for k, v in pin.items() if k not in ("num_warps", "num_stages")}, pin["num_warps"], pin["num_stages"]]
                    assert want == final[name], (name, final[name], pin)
            print("RESULT " + json.dumps({"names": names, "final": final, "pinned": pinned, "frozen": frozen, "pins": len(cfg.autotune_lookup_table), "timed": len(timed), "cache_hit": counters["inductor"]["fxgraph_cache_hit"]}))
            """
        )
        runs = []
        with tempfile.TemporaryDirectory() as cache_dir:
            env = {
                **os.environ,
                "TORCHINDUCTOR_FORCE_DISABLE_CACHES": "0",
                "TORCHINDUCTOR_CACHE_DIR": cache_dir,
                "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
            }
            for _ in range(2):
                proc = subprocess.run(
                    [sys.executable, "-c", script],
                    capture_output=True,
                    text=True,
                    timeout=900,
                    env=env,
                )
                lines = [
                    ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")
                ]
                self.assertTrue(lines, proc.stderr[-3000:])
                runs.append(json.loads(lines[0][len("RESULT ") :]))
        first, second = runs
        # the default, the candidate, the default again: the fixed times decided
        self.assertGreaterEqual(first["timed"], 3, first)
        self.assertGreaterEqual(first["pins"], 2, first)
        self.assertGreaterEqual(
            first["frozen"], 1, first
        )  # the tree's winner runs its frozen config
        self.assertEqual(sorted(first["names"]), sorted(second["names"]))
        self.assertEqual(first["final"], second["final"])
        # the second process restored the graph from the cache: no
        # arbitration (no pins), the frozen configs from the artifact's text
        self.assertGreaterEqual(second["cache_hit"], 1, second)
        self.assertEqual(
            (second["timed"], second["pins"], second["frozen"]),
            (0, 0, first["frozen"]),
            second,
        )

    ARBITER_ON = {
        "triton.schedule_tree_mode": "take_all",
        "triton.schedule_tree_arbiter": True,
        "triton.schedule_tree_arbiter_budget": 16,
        "triton.schedule_tree_arbiter_gate": "always",
    }

    @staticmethod
    def _lone_timer(fast):
        """A mocked sequence timer: 0.5 ms when `fast(src)` holds for the
        sequence's first kernel, 1 ms otherwise (no kernel is compiled)."""

        def timer(scheduler, launches, device, bound=None, inputs=None):
            return (0.5 if fast(launches[0].src) else 1.0), 0, False

        return timer

    @inductor_config.patch(ARBITER_ON)
    def test_arbiter_decides_the_peel(self):
        # the 1025-wide softmax row: the peel's rule cuts it at 1024 (the main
        # piece one persistent tile). Under the arbiter the cut is a candidate
        # against Inductor's looped kernel: taken when it measures faster,
        # else Inductor's stands, the record naming the measurement
        def fn(x):
            return torch.softmax(x, -1)

        x = torch.randn(4096, 1025, device=GPU_TYPE)
        ref = fn(x)
        for cut_wins in (True, False):
            torch._dynamo.reset()
            fusion.shadow_log.clear()
            timer = self._lone_timer(
                lambda src, w=cut_wins: ("persistent_reduction(" in src) == w
            )
            with mock.patch.object(fusion, "_time_sequence", timer):
                out, _ = run_and_get_code(torch.compile(fn), x)
            self._close(out, ref, dict(rtol=1e-2, atol=1e-2))
            recs = [r for r in fusion.shadow_log if r.status != "fallback"]
            self.assertEqual(
                len(recs), 1, [(r.status, r.why) for r in fusion.shadow_log]
            )
            self.assertEqual(
                any(m.startswith("piece:") for m in recs[0].moves),
                cut_wins,
                recs[0].moves,
            )
            want = (
                "inductor 1000.0 us, cut 500.0 us -> cut"
                if cut_wins
                else "inductor 500.0 us, cut 1000.0 us -> inductor"
            )
            self.assertIn(f"arbiter (lone kernel): {want}", recs[0].estimate)

    @inductor_config.patch(ARBITER_ON)
    def test_arbiter_ships_the_measured_cut_kernel(self):
        # GPT-OSS sink row, 1000 + 1 wide: fusing the scaled cat into the softmax
        # takes a cut, and that candidate (one kernel against Inductor's two)
        # wins the measurement. The plan re-made for the frozen config must
        # keep the candidate's partition, which the codegen re-realization
        # reads: the kernel that ships is the measured text at the measured
        # config, not the uncut kernel autotuning at its first call
        B, H, S = 2, 4, 1000

        def fn(s, sinks):
            sink = sinks.reshape(1, -1, 1, 1).expand(B, -1, S, 1)
            x = torch.cat([s * 0.125, sink], -1)
            x = x - x.max(-1, True)[0]
            return torch.softmax(x.float(), -1).to(s.dtype)[..., :-1].clone()

        s = torch.randn(B, H, S, S, device=GPU_TYPE, dtype=torch.bfloat16)
        sinks = torch.randn(H, device=GPU_TYPE, dtype=torch.bfloat16)
        ref = fn(s, sinks)
        cfg = {"XBLOCK": 1, "num_warps": 8, "num_stages": 1}
        measured = []

        def timer(scheduler, launches, device, bound=None, inputs=None):
            if len(launches) != 1:
                return fusion.Timing(1.0, instrument="graph_replay")
            measured.append(fusion.kernel_text(launches[0].src))
            kernels = [{"config_dict": cfg}]
            return fusion.Timing(0.5, kernels=kernels, instrument="graph_replay")

        fusion.shadow_log.clear()
        with mock.patch.object(fusion, "_time_sequence", timer):
            out, codes = run_and_get_code(torch.compile(fn), s, sinks)
        self._close(out, ref, dict(rtol=1e-2, atol=1e-2))
        recs = [r for r in fusion.shadow_log if r.status == "tree_fused"]
        self.assertEqual(len(recs), 1, [(r.status, r.why) for r in fusion.shadow_log])
        self.assertIn("-> fuse cut", recs[0].estimate)
        self.assertEqual(len(set(measured)), 1, len(measured))
        names = kernel_names(codes)
        texts = [measured[0].replace(str(Placeholder.KERNEL_NAME), n) for n in names]
        self.assertEqual([t in codes[0] for t in texts], [True], names)
        self.assertIn(f"'frozen_config': {cfg!r}", codes[0])
        self.assertTrue(any("@[0:1000, 1000:1001]" in m for m in recs[0].moves))

    @inductor_config.patch(ARBITER_ON)
    def test_arbiter_keeping_inductor_restores_the_split(self):
        # try_fuse cancels a lowering split to plan the pair unsplit and
        # restores it when the pair is not taken; a rejection after the plan
        # (here the arbiter keeping Inductor) must leave the split and its
        # finalize as they were, or the partial runs with no second stage
        x = torch.randn(4, 2**18, device=GPU_TYPE)

        def fn(x):
            return x.sum(-1), x.sum(0)

        ref = fn(x)
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            _, codes = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        off = kernel_names(codes)
        self.assertEqual(len(off), 3, off)  # row partial, its finalize, column sum
        torch._dynamo.reset()
        fusion.shadow_log.clear()

        def timer(scheduler, launches, device, bound=None, inputs=None):
            return (0.5 if len(launches) >= len(off) else 1.0), 0, False

        # the split's 16384 one-row programs are priced out by the programs'
        # floor before any measurement; this is the arbiter's restore, so off
        with (
            mock.patch.object(cost, "PROGRAM_FLOOR", False),
            mock.patch.object(fusion, "_time_sequence", timer),
            self._declines() as declines,
        ):
            out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        self._close(out, ref, dict(rtol=1e-4, atol=1e-2))
        self.assertEqual(len(kernel_names(codes)), len(off), kernel_names(codes))
        fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
        self.assertEqual(fused, [], [(r.nodes, r.why) for r in fused])
        self.assertTrue(any("-> inductor" in d for d in declines), declines)

    @parametrize(
        "arbiter,fused_ms,taken",
        [
            (False, 0.5, False),
            (True, 0.5, True),
            (True, 0.98, False),
            (True, 1.5, False),
        ],
    )
    def test_state_refusal_is_measured_under_the_arbiter(
        self, arbiter, fused_ms, taken
    ):
        # measurement required, through the compile: a pair whose fused kernel
        # only the state guard refuses (forced here). With the arbiter off the
        # guard vetoes. With it on, at the gate "unsure" (the sure shortcut
        # reachable), the fused text is timed against its sides and taken only
        # when it wins beyond the noise; its guard_call row says which
        x = torch.randn(4, 2**18, device=GPU_TYPE)

        def fn(x):
            return x.sum(-1), x.sum(0)

        ref = fn(x)
        state = "state (999 KB per program over the register file)"
        timed = []

        def timer(scheduler, launches, device, bound=None, inputs=None):
            tree = any("schedule_tree" in l.src for l in launches)
            timed.append(tree)
            return (fused_ms if tree else 1.0), 0, False

        path = os.path.join(tempfile.mkdtemp(), "arbiter.jsonl")
        cfg = {
            **self.ARBITER_ON,
            "triton.schedule_tree_arbiter": arbiter,
            "triton.schedule_tree_arbiter_gate": "unsure",
            "triton.schedule_tree_arbiter_log": path,
        }
        fusion.shadow_log.clear()
        with (
            inductor_config.patch(cfg),
            mock.patch.object(cost, "PROGRAM_FLOOR", False),
            mock.patch.object(cost, "guards", lambda k, dev: [state]),
            mock.patch.object(fusion, "_time_sequence", timer),
        ):
            out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        self._close(out, ref, dict(rtol=1e-4, atol=1e-2))
        fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
        self.assertEqual(
            bool(fused), taken, [(r.status, r.why) for r in fusion.shadow_log]
        )
        rows = []
        if os.path.exists(path):
            with open(path) as f:
                rows = [r for r in map(json.loads, f) if r["kind"] == "guard_call"]
        if not arbiter:
            # the switch off: the guard vetoes, nothing is timed for it
            self.assertEqual((rows, timed), ([], []))
            return
        measured = [r for r in rows if r["reason"] == "timed"]
        self.assertEqual(len(measured), 1, [(r["name"], r["reason"]) for r in rows])
        row = measured[0]
        won = "fused" if fused_ms * (1 + fusion.ARBITER_NOISE) < 1 else "sides"
        got = (row["guards"], row["measured_ratio"], row["winner"], row["applied"])
        self.assertEqual(got, (["state"], fused_ms, won, "fused" if taken else "sides"))
        times = (row["fused"]["time_ms"], row["sides"]["time_ms"])
        self.assertEqual(times, (fused_ms, 1.0))
        self.assertEqual({n["tree"] for n in row["sides"]["nodes"]}, {False})
        # the call's other refused forms: never measured, never applied
        rest = {(r["applied"], r.get("measured_ratio")) for r in rows if r is not row}
        self.assertEqual(rest, {("sides", None)})

    @inductor_config.patch(ARBITER_ON)
    def test_arbiter_decides_the_lane_group(self):
        # T5's amax_sum (test_retile_lane_group_across_reduction): the digit
        # split's lane group, which the roofline takes today, is a candidate
        # against Inductor's 1-D tiling under the arbiter
        a = torch.randn(64, 1024, 1024, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(8, 1024, 1024, 8, device=GPU_TYPE).permute(0, 3, 1, 2)

        def fn(a, b):
            y = (a.view(8, 8, 1024, 1024) + b).to(torch.bfloat16)
            return y.view(64, 1024, 1024), y.float().amax(-1)

        # the reference is Inductor's own compile (the bf16 round trip of y
        # differs from eager's, as in test_retile_lane_group_across_reduction)
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref, _ = run_and_get_code(torch.compile(fn, fullgraph=True), a, b)
        for grouped_wins in (True, False):
            torch._dynamo.reset()
            fusion.shadow_log.clear()
            # the lane group derives no row from the flat var in a load;
            # Inductor's 1-D tiling does (x0 % 1024), the grid order aside
            timer = self._lone_timer(
                lambda src, w=grouped_wins: (
                    re.search(r"tl\.load\([^\n]*% 1024", src) is None
                )
                == w
            )
            with mock.patch.object(fusion, "_time_sequence", timer):
                out, _ = run_and_get_code(torch.compile(fn, fullgraph=True), a, b)
            self.assertEqual(out, ref)
            recs = [r for r in fusion.shadow_log if r.status != "fallback"]
            self.assertTrue(recs, [(r.status, r.why) for r in fusion.shadow_log])
            taken = any("retile:lane" in (r.tree or "") for r in recs)
            self.assertEqual(taken, grouped_wins, [r.tree for r in recs])
            est = " | ".join(r.estimate or "" for r in recs)
            self.assertIn("arbiter (lone kernel): inductor", est)
            self.assertIn("-> retile:lane" if grouped_wins else "-> inductor", est)

    @staticmethod
    def _module_text(code):
        # less what differs from one compile to the next
        skip = ("# AOT ID", "# kernel path")
        return "\n".join(l for l in code.splitlines() if not l.startswith(skip))

    @staticmethod
    def _state(scheduler):
        """What a kernel build could leave behind: every attribute of the
        scheduler, its nodes and buffers, the graph and the wrapper (objects
        by identity, plain containers and scalars by content), the loop
        bodies' text and the metrics' counters."""

        def attrs(obj):
            out = {}
            for k, v in vars(obj).items():
                if isinstance(v, (int, float, str, bool, itertools.count, type(None))):
                    out[k] = repr(v)
                elif isinstance(v, (list, tuple, dict, set, frozenset, OrderedSet)):
                    out[k] = (id(v), len(v), repr(v) if len(v) < 64 else None)
                else:
                    out[k] = id(v)
            return out

        nodes = {id(m): m for n in scheduler.nodes for m in (n, *n.get_nodes())}
        return {
            "scheduler": attrs(scheduler),
            "graph": attrs(V.graph),
            "wrapper": attrs(V.graph.wrapper_code),
            "nodes": {m.get_name(): attrs(m) for m in nodes.values()},
            "buffers": {k: attrs(b) for k, b in scheduler.name_to_buf.items()},
            "deps": {
                m.get_name(): (repr(m.read_writes), repr(m.unmet_dependencies))
                for m in nodes.values()
            },
            "bodies": {
                m.get_name(): m._body.debug_str()
                for m in nodes.values()
                if isinstance(m, SchedulerNode) and m._body is not None
            },
            "metrics": {
                k: v for k, v in vars(metrics).items() if isinstance(v, (int, float))
            },
        }

    def _side_builds(self, fn, args, patches=(), raising=False, check=True):
        """fn compiled with every node of the final schedule built as an
        arbiter side (`_inductor_launch`) where the post-pass builds them,
        between fusion and Scheduler.merge_loops: the sides' kernel texts by
        node, whether merge_loops then changed a member's loops, and the
        module's code. The schedule's state is asserted the same after the
        builds as before them; with `raising`, each build raises after its
        kernel is generated."""
        orig, texts, merged, inside = Scheduler.merge_loops, {}, [], []

        def merge_loops(scheduler):
            if inside:  # _loops_merged's own call
                return orig(scheduler)
            inside.append(True)
            try:
                before = self._state(scheduler)
                for node in scheduler.nodes:
                    try:
                        launch = fusion._inductor_launch(scheduler, node)
                    except (NotImplementedError, ZeroDivisionError):
                        continue
                    texts[node.get_name()] = fusion.kernel_text(launch.src)
                if check:
                    self.assertEqual(self._state(scheduler), before)
            finally:
                inside.clear()
            members = [
                m
                for n in scheduler.nodes
                for m in n.get_nodes()
                if isinstance(m, SchedulerNode)
            ]
            sizes = [m._sizes for m in members]
            orig(scheduler)
            merged.append(any(m._sizes != s for m, s in zip(members, sizes)))

        def boom(*a, **k):
            raise ZeroDivisionError("injected")

        torch._dynamo.reset()
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                mock.patch.object(Scheduler, "merge_loops", merge_loops)
            )
            for p in patches:
                stack.enter_context(p)
            if raising:
                stack.enter_context(mock.patch.object(fusion, "_launch_of", boom))
            _, codes = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        return texts, any(merged), [self._module_text(c) for c in codes]

    @inductor_config.patch({"triton.schedule_tree_fusion": False})
    def test_arbiter_side_build_leaves_the_schedule_as_it_was(self):
        # the arbiter builds an Inductor side from the loops codegen will
        # have: Scheduler.merge_loops applied to the side's nodes for the
        # build and undone after it (`_loops_merged`). Nothing of that may
        # stay: the schedule's state after the builds is the state before
        # them, and the module is the one compiled without them, for a side
        # with an in-place reuse, a fused side, a raising build and a refused
        # merge (loop_ordering_after_fusion off: the side is today's text)
        def inplace(x):
            return x.sum(-1).relu() + 1

        def fused(x):
            a = x + 1
            return a, a.sum(-1), a.sum(0)

        x = torch.randn(8, 16, 32, device=GPU_TYPE)
        unmerged = mock.patch.object(
            fusion, "_loops_merged", lambda scheduler, node: contextlib.nullcontext()
        )
        for fn in (inplace, fused):
            torch._dynamo.reset()
            _, plain = run_and_get_code(torch.compile(fn, fullgraph=True), x)
            plain = [self._module_text(c) for c in plain]
            texts, merged, codes = self._side_builds(fn, (x,))
            self.assertEqual(codes, plain)
            self.assertTrue(merged)  # merge_loops has loops to merge here
            self.assertTrue(texts)
            # every side is the kernel the module defines
            for name, text in texts.items():
                self.assertEqual(
                    sum(
                        text.replace(str(Placeholder.KERNEL_NAME), k) in codes[0]
                        for k in set(kernel_names(codes))
                    ),
                    1,
                    (name, text, codes[0]),
                )
            if fn is inplace:
                self.assertTrue(any("in_out_ptr0" in t for t in texts.values()), texts)
            else:
                self.assertTrue(any("_" in name for name in texts), list(texts))
            # a build that raises restores as well
            none, _, codes = self._side_builds(fn, (x,), raising=True)
            self.assertEqual((none, codes), ({}, plain))
            # the refused merge: the build is the one over the loops as they
            # are, and it too leaves the module alone; the leftover-memo case:
            # no loop state to undo, but the build's memos on the fused node
            # (get_coalesce_analysis, get_operation_names) go as well
            off = inductor_config.patch(loop_ordering_after_fusion=False)
            texts_off, merged, codes_off = self._side_builds(fn, (x,), [off])
            self.assertFalse(merged)
            as_is, _, codes = self._side_builds(fn, (x,), [off, unmerged], check=False)
            self.assertEqual((texts_off, codes_off), (as_is, codes))

    def test_arbiter_times_the_inductor_side_that_ships(self):
        # an Inductor side the arbiter keeps by measurement ships at the
        # measured config only when codegen's kernel is the measured text.
        # Scheduler.merge_loops runs between the measurement and codegen: a
        # side built from the loops as they are at the decision is not the
        # kernel the module defines (a [4, 2**18] column sum here), so it
        # was timed for nothing and shipped autotuned. Every comparison is
        # recorded and counted (side_checked / side_mismatch)
        def fn(x):
            return x.sum(-1), x.sum(0)

        def config_of(src):
            cfg = {"XBLOCK": 1 if "reduction(" in src else 512}
            if "R0_BLOCK : tl.constexpr" in src:
                cfg["R0_BLOCK"] = 64
            return {**cfg, "num_warps": 8, "num_stages": 1}

        def compiled(*patches):
            sides, recs = [], []

            def timer(scheduler, launches, device, bound=None, inputs=None):
                # Inductor's sides come first and win
                ms = 1.0 if sides else 0.5
                if not sides:
                    sides.extend(fusion.kernel_text(l.src) for l in launches)
                kernels = [{"config_dict": config_of(l.src)} for l in launches]
                return fusion.Timing(ms, kernels=kernels, instrument="graph_replay")

            def write(rec, suffix=""):
                recs.append(rec)

            x = torch.randn(4, 1 << 18, device=GPU_TYPE)
            torch._dynamo.reset()
            with contextlib.ExitStack() as stack:
                stack.enter_context(
                    inductor_config.patch(
                        {**self.ARBITER_ON, "triton.schedule_tree_mode": "additive"}
                    )
                )
                stack.enter_context(mock.patch.object(fusion, "_time_sequence", timer))
                stack.enter_context(mock.patch.object(fusion, "_write_record", write))
                for p in patches:
                    stack.enter_context(p)
                out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), x)
            self._close(out, (x.sum(-1), x.sum(0)), dict(rtol=1e-3, atol=1e-2))
            pins = [r for r in recs if r.get("disposition") == "codegen"]
            return sides, pins, self._module_text(codes[0])

        def shipped(sides, code):
            return [
                any(
                    t.replace(str(Placeholder.KERNEL_NAME), k) in code
                    for k in set(kernel_names([code]))
                )
                for t in sides
            ]

        sides, pins, code = compiled()
        self.assertEqual(len(sides), 3)
        self.assertEqual(shipped(sides, code), [True] * 3)
        self.assertEqual([r["side_hit"] for r in pins], [True] * 3)
        self.assertEqual(
            [r["measured_text"] == r["shipped_text"] for r in pins], [True] * 3
        )
        self.assertEqual((pins[-1]["side_checked"], pins[-1]["side_mismatch"]), (3, 0))
        self.assertEqual(code.count("frozen_config"), 3)

        # the control: sides built from the loops as they are at the decision
        # are counted (one of the three is not the shipped kernel, and the
        # module defines it without the measured config)
        as_is = mock.patch.object(
            fusion, "_loops_merged", lambda scheduler, node: contextlib.nullcontext()
        )
        old_sides, pins, old_code = compiled(as_is)
        self.assertEqual(sorted(shipped(old_sides, old_code)), [False, True, True])
        self.assertEqual((pins[-1]["side_checked"], pins[-1]["side_mismatch"]), (3, 1))
        self.assertEqual(sum(not r["side_hit"] for r in pins), 1)
        self.assertEqual(old_code.count("frozen_config"), 2)

        # loop_ordering_after_fusion off: Scheduler.merge_loops merges
        # nothing, and the side is the text built from the loops as they are
        off = inductor_config.patch(loop_ordering_after_fusion=False)
        sides_off, pins, code_off = compiled(off)
        self.assertEqual(pins[-1]["side_mismatch"], 0)
        self.assertEqual((sides_off, code_off), compiled(off, as_is)[::2])

    def test_harness_value_takes_a_size_literal_call_arg(self):
        # KernelArgs.python_argdefs lists a size argument's call value as
        # the sympy expression itself, a symbol or a literal once the size
        # simplified to a constant (BB amax_sum_1b3d54d2fe57,
        # var_mean_168aa7e4d819 and five more rows of the fast set under the
        # arbiter: "argument of type 'One' is not iterable" when the harness
        # searched it for "seed_offset"); the harness value of such an
        # argument is the size's hint
        from torch._inductor.codegen.common import SizeArg

        class _Graph(_FakeGraph):
            constants: dict = {}

            def try_get_buffer(self, name):
                return None

        device = torch.device(GPU_TYPE, 0)
        with V.set_graph_handler(_Graph()):
            self.assertEqual(
                fusion._harness_value(sympy.S.One, SizeArg("ks0", sympy.S.One), device),
                "1",
            )
            self.assertEqual(
                fusion._harness_value(
                    sympy.Integer(0), SizeArg("ks1", sympy.S.Zero), device
                ),
                "0",
            )
            self.assertEqual(
                fusion._harness_value(
                    sympy.Integer(7), SizeArg("ks2", sympy.Integer(7)), device
                ),
                "7",
            )
            self.assertEqual(
                fusion._harness_value(
                    "load_seed_offset",
                    SizeArg("load_seed_offset", sympy.S.Zero),
                    device,
                ),
                "0",
            )
            self.assertEqual(
                fusion._harness_value("ks3", SizeArg("ks3", sympy.Integer(12)), device),
                "12",
            )

    def test_arbiter_timer_aborts_past_the_bound(self):
        # the real timer on a fake sequence module whose call sleeps: with a
        # bound below its rep the screen (the short form of the final
        # protocol) ends the timing, censored, in fewer calls than a full
        # measurement; under the floor nothing aborts; a recoverable failure
        # is a Timing of inf with the text; a context-poisoning fault raises
        import types

        calls = []

        def fake_module(ms):
            def call(args):
                calls.append(ms)
                time.sleep(ms / 1e3)

            return types.SimpleNamespace(
                get_args=list,
                call=call,
                triton_0=types.SimpleNamespace(launchers=[]),
            )

        def failing(msg):
            def call(args):
                raise RuntimeError(msg)

            return types.SimpleNamespace(
                get_args=list,
                call=call,
                triton_0=types.SimpleNamespace(launchers=[]),
            )

        class _Graph(_FakeGraph):
            def set_current_device(self, device):
                return contextlib.nullcontext()

        launches = [fusion.Launch("slow", [], [])]
        device = torch.device(GPU_TYPE, 0)
        with (
            V.set_graph_handler(_Graph()),
            mock.patch.object(
                fusion, "_sequence_source", lambda launches, device, inputs: "src"
            ),
        ):
            with mock.patch(
                "torch._inductor.codecache.PyCodeCache.load",
                lambda src: fake_module(20.0),
            ):
                t = fusion._time_sequence(
                    self._FakeSched(), launches, device, bound=2.0
                )
                self.assertTrue(t.aborted)
                self.assertGreater(t.ms, 2.0)
                screened = len(calls)
                calls.clear()
                t = fusion._time_sequence(
                    self._FakeSched(), launches, device, bound=1000.0
                )
                self.assertFalse(t.aborted)
                self.assertGreater(len(calls), screened)
                calls.clear()
            with mock.patch(
                "torch._inductor.codecache.PyCodeCache.load",
                lambda src: fake_module(0.05),
            ):
                t = fusion._time_sequence(
                    self._FakeSched(), launches, device, bound=0.01
                )
                self.assertFalse(t.aborted)
            with mock.patch(
                "torch._inductor.codecache.PyCodeCache.load",
                lambda src: failing("CUDA out of memory. Tried to allocate"),
            ):
                t = fusion._time_sequence(self._FakeSched(), launches, device)
                self.assertEqual(t.ms, float("inf"))
                self.assertIn("out of memory", t.failed)
            with mock.patch(
                "torch._inductor.codecache.PyCodeCache.load",
                lambda src: failing(
                    "CUDA error: an illegal memory access was encountered"
                ),
            ):
                with self.assertRaises(RuntimeError):
                    fusion._time_sequence(self._FakeSched(), launches, device)

    def test_arbiter_screen_does_not_leave_the_primary_config_cached(self):
        # The screen narrows each autotuner to its primary config and runs
        # it, which caches that launcher as run()'s fast path; left cached,
        # the autotune of the survivors never ran and the timing and the pin
        # were the primary config's (gpt-oss sinks: 2805 us frozen against
        # 2179 us autotuned). A real two-config autotuner whose primary is
        # the slow config must end on the fast one: in the timing, in its
        # launcher, and in the lookup-table pin.
        src = textwrap.dedent(
            """
            import torch
            import triton
            import triton.language as tl
            from torch._inductor.runtime import triton_heuristics
            from torch._inductor.runtime.hints import DeviceProperties, HeuristicType
            from torch._inductor.runtime.triton_compat import Config

            N = 1 << 24

            @triton_heuristics.cached_autotune(
                size_hints={"x": N},
                configs=[Config({"XBLOCK": 32}, num_warps=1, num_stages=1), Config({"XBLOCK": 1024}, num_warps=4, num_stages=1)],
                triton_meta={"signature": {"in_ptr0": "*fp32", "out_ptr0": "*fp32", "xnumel": "i32", "XBLOCK": "constexpr"},
                             "device": DeviceProperties.create(torch.device("GPU", torch.get_device_module("GPU").current_device())),
                             "constants": {}, "configs": [{}]},
                heuristic_type=HeuristicType.POINTWISE,
                filename=__file__,
                inductor_meta={"grid_type": "Grid1D", "kernel_name": "triton_0", "mutated_arg_names": [], "autotune_pointwise": True},
            )
            @triton.jit
            def triton_0(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr):
                xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)
                xmask = xindex < xnumel
                tl.store(out_ptr0 + xindex, tl.load(in_ptr0 + xindex, xmask) * 2.0, xmask)

            def get_args():
                x = torch.randn(N, device="GPU")
                return [x, torch.empty_like(x)]

            def call(args):
                triton_0.run(args[0], args[1], N, stream=torch.get_device_module("GPU").current_stream().cuda_stream)
            """
        ).replace("GPU", GPU_TYPE)
        from torch._inductor.codecache import PyCodeCache
        from torch._inductor.runtime.triton_heuristics import (
            generate_lookup_hash_from_source_code,
        )

        class _Graph(_FakeGraph):
            def set_current_device(self, device):
                return contextlib.nullcontext()

        mod = PyCodeCache.load(src)
        with (
            V.set_graph_handler(_Graph()),
            mock.patch.object(fusion, "_sequence_source", lambda l, d, i: src),
            inductor_config.patch(autotune_lookup_table={}),
        ):
            t = fusion._time_sequence(
                self._FakeSched(),
                [fusion.Launch("k", [], [])],
                torch.device(GPU_TYPE, 0),
                bound=1000.0,
            )
            at = mod.triton_0
            pin = inductor_config.autotune_lookup_table.get(
                generate_lookup_hash_from_source_code(str(at.size_hints), at.fn.src)
            )
        self.assertFalse(t.aborted)
        self.assertEqual(t.kernels[0]["config_dict"]["XBLOCK"], 1024, t.kernels)
        self.assertEqual(len(at.launchers), 1)
        self.assertEqual(at.launchers[0].config.kwargs["XBLOCK"], 1024)
        self.assertIs(at._cached_launcher.config, at.launchers[0].config)
        self.assertEqual(pin["XBLOCK"], 1024, pin)

    def test_arbiter_prefilter_prunes_what_the_model_prices_out(self):
        # a candidate priced past 2x the sides in bytes, or failing the
        # amplification guard, is not compiled. A profitable candidate, one
        # failing only the relative occupancy guard, and one only the latency
        # and state guards refuse (measurement required; DistilBert infer's
        # 80x candidate priced 1.94x was pruned on latency before) go to the
        # measurement inside the price bound; a latency or state refusal
        # beside another guard's is pruned as before
        mb = 2**20
        latency = "latency (56362 MB of round trips over 3816 MB of bytes)"
        state = "state (512 KB per program over the register file)"
        occupancy = "occupancy (4 programs under a wave)"
        amplification = "amplification (buf3 +900 MB)"

        def priced(saved, failed, nbytes):
            return fusion.arbiter_prefilter(
                cost.Decision(saved * mb, 0.0, failed, [], nbytes * mb)
            )

        for failed in ([latency], [state], [latency, state]):
            self.assertIsNone(priced(-61098.6, failed, 125917))
            self.assertIn("modeled 2.50x", priced(-120, failed, 200))
        self.assertIn(
            "modeled 1.94x the sides, fails latency",
            priced(-61098.6, [occupancy, latency], 125917),
        )
        self.assertIn(
            f"fails {amplification}; state", priced(50, [amplification, state], 300)
        )
        self.assertIsNone(
            fusion.arbiter_prefilter(cost.Decision(100 * mb, 10 * mb, [], [], 300 * mb))
        )
        self.assertIsNone(
            fusion.arbiter_prefilter(
                cost.Decision(
                    -20 * mb, 0.0, ["occupancy (4 programs under a wave)"], [], 300 * mb
                )
            )
        )
        self.assertIn(
            "modeled 2.50x",
            fusion.arbiter_prefilter(cost.Decision(-120 * mb, 0.0, [], [], 200 * mb)),
        )
        self.assertIn(
            "fails amplification",
            fusion.arbiter_prefilter(
                cost.Decision(
                    50 * mb, 0.0, ["amplification (buf3 +900 MB)"], [], 300 * mb
                )
            ),
        )

    def test_arbiter_times_more_finalists_when_the_model_is_unsure(self):
        # a sure region, and one the model is unsure of by a single term,
        # time one finalist against Inductor's kernels; a very unsure region
        # (two terms flip the decision, or the top two candidates are priced
        # inside the model's error) times the configured finalists in the
        # model's order (parked at 1 by default; 3 here), the rest
        # shortlisted out; the reason names the terms
        seen = []

        def fake_alternatives(unsure):
            def supplier(*args):
                alts = [
                    fusion.Alternative(
                        n,
                        [fusion.Launch(n, [], [])],
                        i,
                        None if i == 0 else ("wrapper", n, None, None),
                    )
                    for i, n in enumerate(["inductor", "c1", "c2", "c3", "c4"])
                ]
                return alts, [], unsure

            return supplier

        def fake_arbitrate(
            scheduler, alternatives, reason="", device=None, unsure=None, **kw
        ):
            seen.append(([a.name for a in alternatives], reason, list(unsure or [])))
            return fusion.Arbitration(
                None,
                {},
                {},
                "arbiter: budget of 0 kernels spent (0 used): inductor stands",
            )

        device = torch.device(GPU_TYPE, 0)
        cfg = {
            "triton.schedule_tree_arbiter": True,
            "triton.schedule_tree_arbiter_gate": "always",
            "triton.schedule_tree_arbiter_unsure_finalists": 3,
        }
        with (
            V.set_graph_handler(_FakeGraph()),
            inductor_config.patch(cfg),
            mock.patch.object(fusion, "arbitrate", fake_arbitrate),
        ):
            with mock.patch.object(
                fusion, "FUSION_ALTERNATIVES", fake_alternatives([])
            ):
                plan, why = fusion._arbitrated(
                    None, [], [], {}, None, None, [], "t", [], device
                )
            with mock.patch.object(
                fusion, "FUSION_ALTERNATIVES", fake_alternatives(["bytes"])
            ):
                fusion._arbitrated(None, [], [], {}, None, None, [], "t", [], device)
            with mock.patch.object(
                fusion, "FUSION_ALTERNATIVES", fake_alternatives(["bytes", "waves"])
            ):
                plan2, why2 = fusion._arbitrated(
                    None, [], [], {}, None, None, [], "t", [], device
                )
        self.assertEqual(seen[0], (["inductor", "c1"], "fusion decision", []))
        self.assertEqual(
            seen[1], (["inductor", "c1"], "fusion decision, unsure of bytes", ["bytes"])
        )
        self.assertEqual(
            seen[2],
            (
                ["inductor", "c1", "c2", "c3"],
                "fusion decision, unsure of bytes, waves",
                ["bytes", "waves"],
            ),
        )
        self.assertIn("shortlisted out: c2, c3, c4", why)
        self.assertIn("shortlisted out: c4", why2)
        self.assertIsNone(plan)
        # the other face of very unsure: one term, the top two candidates
        # priced inside the model's error of each other (no sides here: a
        # zero band, so only equal prices qualify)
        self.assertTrue(
            fusion.very_unsure(
                ["bytes"],
                [
                    fusion.Alternative("i", [], 0.0),
                    fusion.Alternative("a", [], -5.0),
                    fusion.Alternative("b", [], -5.0),
                ],
                0.0,
            )
        )
        self.assertFalse(
            fusion.very_unsure(
                ["bytes"],
                [
                    fusion.Alternative("i", [], 0.0),
                    fusion.Alternative("a", [], -5.0),
                    fusion.Alternative("b", [], -4.0),
                ],
                0.0,
            )
        )
        self.assertTrue(
            fusion.very_unsure(
                ["bytes"],
                [
                    fusion.Alternative("i", [], 0.0),
                    fusion.Alternative("a", [], -5.0),
                    fusion.Alternative("b", [], -4.0),
                ],
                10.0,
            )
        )

    def test_arbiter_gate_lets_the_model_decide_when_sure(self):
        # the gate: with no unsure term the model's verdict stands without a
        # measurement (its first "take", else Inductor's kernels), recorded
        # as a disposition; record-only mode times but applies the model's
        # verdict too
        import json
        import tempfile

        calls = []

        def fake_alternatives(unsure, verdicts):
            def supplier(*args):
                alts = [
                    fusion.Alternative("inductor", [fusion.Launch("i", [], [])], 0.0)
                ]
                alts += [
                    fusion.Alternative(
                        n, [fusion.Launch(n, [], [])], -1.0, ("wrapper", n, None, n), v
                    )
                    for n, v in verdicts
                ]
                return alts, [], unsure

            return supplier

        def fake_arbitrate(
            scheduler, alternatives, reason="", device=None, unsure=None, **kw
        ):
            calls.append(reason)
            return fusion.Arbitration(
                None, {}, {}, "arbiter: ... -> inductor (record-only: not applied)"
            )

        device = torch.device(GPU_TYPE, 0)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "arbiter.jsonl")
            cfg = {
                "triton.schedule_tree_arbiter": True,
                "triton.schedule_tree_arbiter_log": path,
            }
            with (
                V.set_graph_handler(_FakeGraph()),
                inductor_config.patch(cfg),
                mock.patch.object(fusion, "arbitrate", fake_arbitrate),
            ):
                # sure, the model declines: Inductor's kernels, no timing
                with mock.patch.object(
                    fusion,
                    "FUSION_ALTERNATIVES",
                    fake_alternatives([], [("c1", "decline")]),
                ):
                    plan, why = fusion._arbitrated(
                        None, [], [], {}, None, None, [], "t", [], device
                    )
                self.assertIsNone(plan)
                self.assertIn("model (sure): declined", why)
                self.assertEqual(calls, [])
                # sure, the model takes: its first take, no timing (the plan
                # is the payload's, a string here)
                with mock.patch.object(
                    fusion,
                    "FUSION_ALTERNATIVES",
                    fake_alternatives([], [("c1", "decline"), ("c2", "take")]),
                ):
                    with self.assertRaises(
                        AttributeError
                    ):  # a string has no .estimate: the take reached the plan
                        fusion._arbitrated(
                            None, [], [], {}, None, None, [], "t", [], device
                        )
                self.assertEqual(calls, [])
                # unsure: measured; the fake arbiter is inconclusive (chosen
                # None), so Inductor's kernels stand (a routed take is not
                # taken unmeasured), the reason the arbiter's
                with mock.patch.object(
                    fusion,
                    "FUSION_ALTERNATIVES",
                    fake_alternatives(["bytes"], [("c1", "take")]),
                ):
                    plan, why = fusion._arbitrated(
                        None, [], [], {}, None, None, [], "t", [], device
                    )
                self.assertIsNone(plan)
                self.assertIn("arbiter: ...", why)
                self.assertEqual(calls, ["fusion decision, unsure of bytes"])
                # record-only: measured, the model's verdict applied
                with (
                    inductor_config.patch(
                        {"triton.schedule_tree_arbiter_mode": "record"}
                    ),
                    mock.patch.object(
                        fusion,
                        "FUSION_ALTERNATIVES",
                        fake_alternatives([], [("c1", "decline")]),
                    ),
                ):
                    plan, why = fusion._arbitrated(
                        None, [], [], {}, None, None, [], "t", [], device
                    )
                self.assertEqual(calls[-1], "fusion decision")
                self.assertIn("model: declined", why)
            recs = [json.loads(ln) for ln in open(path)]
        kinds = [(r["kind"], r["disposition"]) for r in recs]
        self.assertEqual(
            kinds[:2], [("disposition", "model"), ("disposition", "model")]
        )

    def test_audit_sample_routes_a_sure_decision(self):
        # the audit sample (BAND_PROPOSAL.md): with the gate "unsure" a decision
        # the model is sure of is still measured for AUDIT_FRACTION of the
        # default sequence's keys, as metadata beside the unsure terms (the
        # reason says "audit sample", the arbiter gets audit=True, unsure stays
        # empty); record mode and the gate "always" measure everything anyway
        # and take no audit mark
        calls = []

        def fake_alternatives(*args):
            alts = [fusion.Alternative("inductor", [fusion.Launch("i", [], [])], 0.0)]
            alts.append(
                fusion.Alternative(
                    "c1",
                    [fusion.Launch("c1", [], [])],
                    -1.0,
                    ("wrapper", "c1", None, "c1"),
                    "decline",
                )
            )
            return alts, [], [], "sum_one"

        def fake_arbitrate(
            scheduler, alternatives, reason="", device=None, unsure=None, **kw
        ):
            calls.append(
                (reason, list(unsure or []), kw.get("family"), kw.get("audit"))
            )
            self.assertEqual(kw.get("region"), [])  # the fake's snodes: none
            return fusion.Arbitration(None, {}, {}, "arbiter: ... -> inductor")

        device = torch.device(GPU_TYPE, 0)
        cfg = {"triton.schedule_tree_arbiter": True}
        with (
            V.set_graph_handler(_FakeGraph()),
            inductor_config.patch(cfg),
            mock.patch.object(fusion, "arbitrate", fake_arbitrate),
            mock.patch.object(fusion, "FUSION_ALTERNATIVES", fake_alternatives),
        ):
            with mock.patch.object(cost, "AUDIT_FRACTION", 1.0):
                plan, why = fusion._arbitrated(
                    None, [], [], {}, None, None, [], "t", [], device
                )
                self.assertEqual(
                    calls, [("fusion decision, audit sample", [], "sum_one", True)]
                )
                self.assertIsNone(plan)
                self.assertIn(
                    "arbiter: ...", why
                )  # measured (the fake): Inductor stands
                with inductor_config.patch(
                    {"triton.schedule_tree_arbiter_mode": "record"}
                ):
                    fusion._arbitrated(
                        None, [], [], {}, None, None, [], "t", [], device
                    )
                self.assertEqual(calls[-1], ("fusion decision", [], "sum_one", False))
                with inductor_config.patch(
                    {"triton.schedule_tree_arbiter_gate": "always"}
                ):
                    fusion._arbitrated(
                        None, [], [], {}, None, None, [], "t", [], device
                    )
                self.assertEqual(calls[-1], ("fusion decision", [], "sum_one", False))
            # the sample off (the suite's default): the sure decision is the model's
            plan, why = fusion._arbitrated(
                None, [], [], {}, None, None, [], "t", [], device
            )
            self.assertEqual(len(calls), 3)
            self.assertIn("model (sure): declined", why)

    def test_guard_call_is_taken_only_on_a_winning_comparison(self):
        # measurement required: a form only the latency and state guards refuse
        # (Alternative.guard_call) is put to the arbiter even where the model
        # is sure, and is taken only as the arbiter's choice; an inconclusive
        # comparison, the sides winning, record mode and a call the model takes
        # another form of all keep it out. One guard_call row per form each time
        calls = []
        verdict = [""]  # the fake arbiter's choice by name; "": inconclusive

        def guarded(name, price, model="decline"):
            facts = {
                "guards": ["state"],
                "price_ratio": price,
                "unsure": ["state guard"],
            }
            launches = [fusion.Launch(name, [], [])]
            payload = ("wrapper", name, None, name)
            return fusion.Alternative(name, launches, -1.0, payload, model, {}, facts)

        def plain(name, model):
            launches = [fusion.Launch(name, [], [])]
            return fusion.Alternative(
                name, launches, -1.0, ("wrapper", name, None, name), model
            )

        def fake_arbitrate(
            scheduler, alternatives, reason="", device=None, unsure=None, **kw
        ):
            names = [a.name for a in alternatives]
            calls.append((names, list(unsure or [])))
            st = fusion._arbiter_state()
            if not verdict[0]:
                st["disposition"] = "unstable"
                return fusion.Arbitration(None, {}, {}, "arbiter: unstable")
            st["disposition"] = "timed"
            ms = dict.fromkeys(names, 1.0)
            ms[verdict[0]] = 0.5
            timings = {
                n: fusion.Timing(t, instrument="graph_replay") for n, t in ms.items()
            }
            chosen = next(a for a in alternatives if a.name == verdict[0])
            return fusion.Arbitration(
                chosen, ms, {}, f"arbiter: -> {chosen.name}", timings
            )

        def run(alts, unsure=(), **cfg):
            del calls[:]
            sides = fusion.Alternative("inductor", [fusion.Launch("i", [], [])], 0.0)
            with (
                inductor_config.patch({f"triton.{k}": v for k, v in cfg.items()}),
                mock.patch.object(
                    fusion,
                    "FUSION_ALTERNATIVES",
                    lambda *a: ([sides, *alts], [], list(unsure)),
                ),
            ):
                return fusion._arbitrated(
                    None, [], [], {}, None, fusion.Sides(None, []), [], "t", [], device
                )

        def rows():
            with open(path) as f:
                recs = [json.loads(ln) for ln in f]
            os.remove(path)  # each case reads its own rows
            return [
                (
                    r["name"],
                    r["reason"],
                    r["applied"],
                    r.get("winner"),
                    r.get("measured_ratio"),
                )
                for r in recs
                if r["kind"] == "guard_call"
            ]

        device = torch.device(GPU_TYPE, 0)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "arbiter.jsonl")
            cfg = {
                "triton.schedule_tree_arbiter": True,
                "triton.schedule_tree_arbiter_log": path,
            }
            with (
                V.set_graph_handler(_FakeGraph()),
                inductor_config.patch(cfg),
                mock.patch.object(fusion, "arbitrate", fake_arbitrate),
            ):
                # the model sure, the comparison inconclusive: the sides
                plan, why = run([guarded("g", 0.7)])
                self.assertIsNone(plan)
                self.assertIn("arbiter: unstable", why)
                self.assertEqual(calls, [(["inductor", "g"], ["state guard"])])
                self.assertEqual(rows(), [("g", "unstable", "sides", None, None)])
                # the sides win the comparison: the sides
                verdict[0] = "inductor"
                plan, why = run([guarded("g", 0.7)])
                self.assertIsNone(plan)
                self.assertEqual(len(calls), 1)
                self.assertEqual(rows(), [("g", "timed", "sides", "sides", 2.0)])
                # the model's sure decline of another form stands unmeasured, and
                # of two refused forms the cheaper is the one measured
                plan, why = run(
                    [plain("c1", "decline"), guarded("g", 0.9), guarded("h", 0.7)]
                )
                self.assertIsNone(plan)
                self.assertEqual(calls, [(["inductor", "h"], ["state guard"])])
                self.assertEqual(
                    rows(),
                    [
                        ("g", "another form", "sides", None, None),
                        ("h", "timed", "sides", "sides", 2.0),
                    ],
                )
                # record mode: timed, never applied
                verdict[0] = "g"
                plan, why = run(
                    [guarded("g", 0.7)], schedule_tree_arbiter_mode="record"
                )
                self.assertIsNone(plan)
                self.assertIn("model: declined", why)
                self.assertEqual(rows(), [("g", "timed", "sides", "fused", 0.5)])
                # a refused form the supplier marked a take is still no model's
                # take: sure or not, it is the sides without a winning comparison
                verdict[0] = ""
                for unsure in ([], ["bytes"]):
                    plan, why = run([guarded("g", 0.7, "take")], unsure)
                    self.assertIsNone(plan)
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(rows(), [("g", "unstable", "sides", None, None)])
                # the model takes another form: that form is the call's, by the
                # gate as before, and the refused one is not measured
                with self.assertRaises(AttributeError):  # the take reached the plan
                    run([guarded("g", 0.7), plain("c2", "take")])
                self.assertEqual(calls, [])
                self.assertEqual(rows(), [("g", "another form", "sides", None, None)])
                # the one way in: the arbiter chose it over the sides
                verdict[0] = "g"
                with self.assertRaises(AttributeError):  # the take reached the plan
                    run([guarded("g", 0.7)])
                self.assertEqual(calls, [(["inductor", "g"], ["state guard"])])
                self.assertEqual(rows(), [("g", "timed", "fused", "fused", 0.5)])

    def test_sequence_renders_a_launchs_after_statements(self):
        # a Launch's after-statements (the wrapper's finalize of a split
        # reduction's partials) run in the sequence after its kernel, each
        # `{buffer}` the argument's slot; a buffer the sequence does not
        # name is an error at render time, not a NameError at replay
        from torch._inductor.codegen.common import get_device_op_overrides

        graph = _FakeGraph()
        graph.device_ops = get_device_op_overrides("cuda")
        with V.set_graph_handler(graph):
            launch = fusion.Launch(
                "def KERNEL_NAME(a, ws): pass",
                ["buf0", "ws0"],
                ["torch.empty(8)", "torch.empty(8)"],
                after=["_fin0 = {ws0}.view(2, 4).sum(dim=0)"],
            )
            src = fusion._sequence_source([launch], torch.device("cuda", 0))
            run, fin = (
                next(l for l in src.splitlines() if l.strip().startswith(key))
                for key in ("triton_0.run(", "_fin0 = ")
            )
            self.assertEqual(fin.strip(), "_fin0 = args[1].view(2, 4).sum(dim=0)")
            self.assertLess(src.index(run), src.index(fin))
            bad = dataclasses.replace(launch, after=["_ = {buf9}.sum()"])
            with self.assertRaisesRegex(AssertionError, "buf9"):
                fusion._sequence_source([bad], torch.device("cuda", 0))

    def test_arbiter_measures_the_wrapper_finalize(self):
        # the wrapper form's partials are reduced after the kernel by the
        # wrapper (`.sum(dim=0)`); the arbiter's sequence carries that reduce
        # as the plan's after-statements, so the candidate is timed against
        # the sides (which carry Inductor's finalize kernels) instead of
        # being excluded as "not comparable". LN bwd 8192x768 fp32 under
        # ST_WRAPPER_FINALIZE=1 and the arbiter in record mode, the timing
        # stubbed: the grid_reduce alternative's launch carries the finalize
        import json
        import tempfile

        fn = layer_norm_fwd_bwd(8192, 768, torch.float32)
        seen: list[list[fusion.Launch]] = []
        real: list[fusion.Timing] = []
        measure = fusion._time_sequence

        def timer(scheduler, launches, device, bound=None, inputs=None):
            seen.append(list(launches))
            if any(l.after for l in launches) and not real:
                # one real capture of a sequence with a finalize: it runs
                real.append(measure(scheduler, launches, device, None, inputs))
            return fusion.Timing(1.0, 0, instrument="graph_replay")

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "arbiter.jsonl")
            torch._dynamo.reset()
            with (
                inductor_config.patch(
                    {
                        "triton.mix_order_reduction": False,
                        "triton.schedule_tree_arbiter": True,
                        "triton.schedule_tree_arbiter_mode": "record",
                        "triton.schedule_tree_arbiter_budget": 100,
                        "triton.schedule_tree_arbiter_log": path,
                    }
                ),
                mock.patch.dict(os.environ, {"ST_WRAPPER_FINALIZE": "1"}),
                mock.patch.object(fusion, "_time_sequence", timer),
            ):
                torch.compile(fn)()
            recs = [json.loads(ln) for ln in open(path)]
        excluded = [r for r in recs if r.get("disposition") == "excluded"]
        self.assertEqual(excluded, [])
        # the measured alternatives include a grid_reduce (the wrapper form
        # with partials) timed like the rest
        timed = [
            a["name"]
            for r in recs
            if r.get("kind") == "decision"
            for a in r["alternatives"]
            if a["timed"]
        ]
        self.assertTrue(any(n.startswith("grid_reduce") for n in timed), timed)
        with_fin = [s for seq in seen for l in seq if l.after for s in l.after]
        self.assertTrue(with_fin, [[l.after for l in seq] for seq in seen])
        pat = r"^_fin\d+ = \{\w+\}\[[^\]]+\](\.view\(torch\.\w+\))?\.view\(\d+, \d+\)\.sum\(dim=0\)\.view\(\[[\d, ]*\]\)(\.to\(torch\.\w+\))?$"
        for stmt in with_fin:
            self.assertRegex(stmt, pat)
        # the capture itself succeeded (a failed capture falls back to do_bench)
        self.assertEqual(len(real), 1)
        self.assertEqual((real[0].failed, real[0].instrument), ("", "graph_replay"))
        self.assertTrue(math.isfinite(real[0].ms) and real[0].ms > 0, real[0])

    def test_arbiter_excludes_a_candidate_whose_facts_were_not_captured(self):
        # the tree kernel's storage lookup fails: every tree alternative is
        # excluded with the reason and none is timed
        import json

        fn = layer_norm_fwd_bwd(8192, 768, torch.float32)
        seen: list[list[fusion.Launch]] = []
        plan_launch = fusion._plan_launch
        tree_srcs: list[str] = []

        def failing(plan, device):
            tree_srcs.append(plan.src)
            with mock.patch.object(fusion, "_storage_of", side_effect=KeyError("gone")):
                return plan_launch(plan, device)

        def timer(scheduler, launches, device, bound=None, inputs=None):
            seen.append(list(launches))
            return fusion.Timing(1.0, 0, instrument="graph_replay")

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "arbiter.jsonl")
            torch._dynamo.reset()
            with (
                inductor_config.patch(
                    {
                        "triton.mix_order_reduction": False,
                        "triton.schedule_tree_arbiter": True,
                        "triton.schedule_tree_arbiter_mode": "record",
                        "triton.schedule_tree_arbiter_budget": 100,
                        "triton.schedule_tree_arbiter_log": path,
                    }
                ),
                mock.patch.dict(os.environ, {"ST_WRAPPER_FINALIZE": "1"}),
                mock.patch.object(fusion, "_plan_launch", failing),
                mock.patch.object(fusion, "_time_sequence", timer),
            ):
                torch.compile(fn)()
            with open(path) as f:
                recs = [json.loads(ln) for ln in f]
        excluded = [r for r in recs if r.get("disposition") == "excluded"]
        self.assertTrue(tree_srcs and excluded, (len(tree_srcs), recs))
        for r in excluded:
            self.assertRegex(r["why"], "facts were not captured .*KeyError.*gone")
        self.assertFalse([l for seq in seen for l in seq if l.src in tree_srcs])

    def test_row_key_follows_the_source_not_the_buffer_names(self):
        # the dataset's row key (fusion.row_key): a renumbered buffer (another
        # compile of the same graph) keeps the key; one block size changed in
        # the source moves it (the negative control); the extras count
        src = "def triton_(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr = 64): pass"
        k = fusion.row_key([fusion.Launch(src, ["buf3", "buf7"], [], ["1024"])])
        self.assertEqual(
            k, fusion.row_key([fusion.Launch(src, ["buf12", "buf40"], [], ["1024"])])
        )
        self.assertNotEqual(
            k,
            fusion.row_key(
                [
                    fusion.Launch(
                        src.replace("64", "128"), ["buf3", "buf7"], [], ["1024"]
                    )
                ]
            ),
        )
        self.assertNotEqual(
            k, fusion.row_key([fusion.Launch(src, ["buf3", "buf7"], [], ["2048"])])
        )
        # the same buffer in two arguments is one name, two distinct buffers two
        self.assertNotEqual(
            fusion.row_key([fusion.Launch(src, ["buf3", "buf3"], [], [])]),
            fusion.row_key([fusion.Launch(src, ["buf3", "buf4"], [], [])]),
        )

    def test_row_key_tells_finalize_storage_and_views_apart(self):
        # what the source and the argument list do not say: the eager statements
        # after the kernel (a sum and a max finalize of the same partials), an
        # argument that shares another's storage, a view's geometry. Each moves
        # the key, by position (a renumbered compile keeps it), and a launch
        # with none of them has the key it had
        src = "def triton_(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr = 64): pass"

        def key(args=("buf3", "buf7"), **more):
            return fusion.row_key([fusion.Launch(src, list(args), [], ["8"], **more)])

        def fin(buf, op):
            return [f"_fin0 = {{{buf}}}[0:64].view(4, 16).{op}(dim=0)"]

        # the key a plain launch had before any of this was part of it
        self.assertEqual(key(), code_hash(f"{src}|a0,a1|8"))
        self.assertEqual(key(), key(storage=["buf3", "buf7"], views={}, after=[]))
        self.assertNotEqual(
            key(after=fin("buf7", "sum")), key(after=fin("buf7", "max"))
        )
        self.assertNotEqual(
            key(after=fin("buf7", "sum")), key(after=fin("buf3", "sum"))
        )
        self.assertNotEqual(key(after=fin("buf7", "sum")), key())
        self.assertEqual(
            key(after=fin("buf7", "sum")),
            key(("buf12", "buf40"), after=fin("buf40", "sum")),
        )
        self.assertNotEqual(key(storage=["buf3", "buf3"]), key())
        self.assertEqual(
            key(storage=["buf3", "buf3"]),
            key(("buf12", "buf40"), storage=["buf12", "buf12"]),
        )
        # one alias topology under either name of the shared storage, or a
        # name that is no argument
        for name in ("buf7", "buf1"):
            self.assertEqual(key(storage=["buf3", "buf3"]), key(storage=[name, name]))
        # a storage no other argument is on is no alias
        self.assertEqual(key(storage=["buf3", "buf1"]), key())
        views = [{"buf7": ([4, 16], [stride, 1], 0)} for stride in (16, 32)]
        based = dict(storage=["buf3", "buf1"])
        self.assertNotEqual(key(**based, views=views[0]), key(**based, views=views[1]))
        self.assertNotEqual(key(**based, views=views[0]), key(**based))
        self.assertEqual(
            key(**based, views=views[0]),
            key(
                ("buf12", "buf40"),
                storage=["buf12", "buf9"],
                views={"buf40": views[0]["buf7"]},
            ),
        )

    def test_row_key_is_one_per_execution(self):
        # two descriptions of one execution have one key: the views dictionary
        # filled in either order; and what the harness does outside the timed
        # launches (mutated, zeroed) is not in it, a size argument's hint is
        src = "def triton_(in_ptr0, out_ptr0, ks0, xnumel, XBLOCK: tl.constexpr = 64): pass"
        args, values = (
            ["buf3", "buf7", "s0"],
            ["rand_strided([64])", "rand_strided([64])", "64"],
        )

        def key(values=values, **more):
            return fusion.row_key([fusion.Launch(src, args, values, ["8"], **more)])

        g3, g7 = ([4, 16], [16, 1], 0), ([4, 16], [32, 1], 0)
        based = dict(storage=["buf1", "buf2", "s0"])
        k = key(**based, views={"buf3": g3, "buf7": g7})
        self.assertEqual(k, key(**based, views={"buf7": g7, "buf3": g3}))
        self.assertNotEqual(k, key(**based, views={"buf3": g7, "buf7": g3}))
        # a view is of an argument (_launch_of makes no other, the harness
        # reads no other): one of anything else is not dropped from the key
        with self.assertRaisesRegex(AssertionError, "a view of .'buf1'., no argument"):
            key(**based, views={"buf3": g3, "buf1": g7})

        self.assertEqual(key(), code_hash(f"{src}|a0,a1,a2|8|hints:a2=64"))
        self.assertNotEqual(key(), key(values[:2] + ["128"]))
        self.assertEqual(key(), key(["rand_strided([128])"] + values[1:]))
        self.assertEqual(key(), key(mutated=["buf7"], zeroed=["buf7"]))

        # a consumer on its producer's storage, whichever buffer names it
        def pair(out, read):
            produce = fusion.Launch(
                src, ["buf3", "buf7", "s0"], [], ["8"], ["buf3", out, "s0"]
            )
            consume = fusion.Launch(
                src, ["buf9", "buf8", "s0"], [], ["8"], [read, "buf8", "s0"]
            )
            return fusion.row_key([produce, consume])

        for shared in ("buf9", "buf1"):
            self.assertEqual(pair("buf7", "buf7"), pair(shared, shared))
        self.assertNotEqual(pair("buf7", "buf7"), pair("buf7", "buf9"))

    def test_record_all_times_every_alternative(self):
        # the candidate dataset's collection: record mode with
        # schedule_tree_arbiter_record_all skips the finalist shortlist (and
        # the prefilter, in fusion_alternatives), so the arbiter sees every
        # alternative; the flag means nothing outside record mode
        seen = []

        def fake_alternatives(*args):
            alts = [
                fusion.Alternative(
                    n,
                    [fusion.Launch(n, [], [])],
                    i,
                    None if i == 0 else ("wrapper", n, None, None),
                    "" if i == 0 else "decline",
                )
                for i, n in enumerate(["inductor", "c1", "c2", "c3", "c4"])
            ]
            return alts, [], ["bytes"], "sum_one"

        def fake_arbitrate(
            scheduler, alternatives, reason="", device=None, unsure=None, **kw
        ):
            seen.append([a.name for a in alternatives])
            return fusion.Arbitration(None, {}, {}, "arbiter: ... (record-only)")

        device = torch.device(GPU_TYPE, 0)
        with (
            V.set_graph_handler(_FakeGraph()),
            inductor_config.patch(
                {
                    "triton.schedule_tree_arbiter": True,
                    "triton.schedule_tree_arbiter_record_all": True,
                }
            ),
            mock.patch.object(fusion, "arbitrate", fake_arbitrate),
            mock.patch.object(fusion, "FUSION_ALTERNATIVES", fake_alternatives),
        ):
            self.assertFalse(fusion._record_all())  # decide mode: the flag is inert
            fusion._arbitrated(None, [], [], {}, None, None, [], "t", [], device)
            with inductor_config.patch({"triton.schedule_tree_arbiter_mode": "record"}):
                self.assertTrue(fusion._record_all())
                fusion._arbitrated(None, [], [], {}, None, None, [], "t", [], device)
        self.assertEqual(seen[0], ["inductor", "c1"])  # the shortlist, as always
        self.assertEqual(seen[1], ["inductor", "c1", "c2", "c3", "c4"])

    def test_arbiter_records_every_decision(self):
        # the feedback record: the model's order and verdicts, the times, the
        # winner, whether the model's own choice (its first "take") won and
        # by how much it was wrong, the regret terms, the unsure terms, the
        # compile's totals; one JSON line per decision in the log file
        import json
        import tempfile

        graph = _FakeGraph()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "arbiter.jsonl")
            patch = {
                "triton.schedule_tree_arbiter": True,
                "triton.schedule_tree_arbiter_budget": 100,
                "triton.schedule_tree_arbiter_log": path,
            }
            specs = {
                "inductor": (1.0, 0, 0.0),
                "fuse": (1.5, 0, -2.0),
                "fuse2": (0.6, 0, -1.0),
            }
            alts = [
                fusion.Alternative(
                    n,
                    [fusion.Launch(n, [], [])],
                    pred,
                    None,
                    "" if n == "inductor" else "take",
                )
                for n, (_, _, pred) in specs.items()
            ]

            def timer(scheduler, launches, device, bound=None, inputs=None):
                ms, spills, _ = specs[launches[0].src]
                return ms, spills, bound is not None and ms > bound

            with (
                V.set_graph_handler(graph),
                inductor_config.patch(patch),
                mock.patch.object(fusion, "_time_sequence", timer),
            ):
                arb = fusion.arbitrate(
                    self._FakeSched(),
                    alts,
                    "fusion decision, unsure of bytes",
                    unsure=["bytes"],
                )
                self.assertEqual(arb.chosen.name, "fuse2")
                arb = fusion.arbitrate(self._FakeSched(), alts[:2], "fusion decision")
                self.assertEqual(arb.chosen.name, "inductor")
            recs = [json.loads(ln) for ln in open(path)]
        recs = [r for r in recs if r["kind"] == "decision"]
        self.assertEqual(len(recs), 2)
        r = recs[0]
        self.assertEqual(
            (r["default"], r["model_choice"], r["chosen"], r["model_agreed"]),
            ("inductor", "fuse", "fuse2", False),
        )
        self.assertEqual(
            (r["model_wrong_by"], r["model_wrong_beyond_margin"], r["unsure"]),
            (2.5, True, ["bytes"]),
        )
        self.assertEqual(
            [a["name"] for a in r["alternatives"]], ["inductor", "fuse", "fuse2"]
        )
        self.assertEqual([a["time_ms"] for a in r["alternatives"]], [1.0, 1.5, 0.6])
        # the candidate dataset's row key: the sequence's code hash, one per
        # distinct source; no interpreter summary on a bare alternative
        keys = [a["key"] for a in r["alternatives"]]
        self.assertTrue(all(isinstance(k, str) and k for k in keys), keys)
        self.assertEqual(len(set(keys)), 3)
        self.assertEqual(keys[0], fusion.row_key(alts[0].launches))
        # one text hash per launch, one per distinct kernel text
        texts = [a["texts"] for a in r["alternatives"]]
        self.assertEqual([len(t) for t in texts], [1, 1, 1])
        self.assertEqual(len({t[0] for t in texts}), 3)
        self.assertIsNone(r["region"])  # a bare arbitrate call: no region named
        self.assertEqual([a["summary"] for a in r["alternatives"]], [None] * 3)
        self.assertEqual(
            (r["disposition"], r["missed_speedup"], r["winner_over_default"]),
            ("timed", 2.5, 0.6),
        )
        self.assertEqual(
            r["compile_totals"],
            {
                "regions": 1,
                "timed": 1,
                "unsure": 1,
                "agreed": 0,
                "wrong_beyond_margin": 1,
                "catastrophic": 0,
                "budget": 0,
            },
        )
        r = recs[1]
        self.assertEqual(
            (r["model_choice"], r["chosen"], r["model_agreed"], r["model_wrong_by"]),
            ("fuse", "inductor", False, 1.5),
        )
        self.assertEqual(
            r["compile_totals"],
            {
                "regions": 2,
                "timed": 2,
                "unsure": 1,
                "agreed": 0,
                "wrong_beyond_margin": 2,
                "catastrophic": 0,
                "budget": 0,
            },
        )

    def test_arbiter_flags_a_catastrophic_candidate(self):
        # a candidate at ARBITER_CATASTROPHIC of the default or more is a
        # realizer bug, not a tuning miss: flagged in the record whether or
        # not it was rejected, counted, and dumped next to the record with
        # its plan, sources and compiled facts
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "arbiter.jsonl")
            cfg = {
                "triton.schedule_tree_arbiter": True,
                "triton.schedule_tree_arbiter_budget": 100,
                "triton.schedule_tree_arbiter_log": path,
            }
            specs = {"inductor": (1.0, 0), "fuse": (3.0, 0), "fuse2": (0.9, 0)}
            alts = [
                fusion.Alternative(
                    "inductor", [fusion.Launch("inductor", [], [])], 0.0
                ),
                fusion.Alternative(
                    "fuse",
                    [fusion.Launch("def fuse(): pass", ["buf0"], ["x"])],
                    -1.0,
                    None,
                    "take",
                    {"dims": [("x", "4")], "grid": [("x", "4", None)]},
                ),
                fusion.Alternative(
                    "fuse2", [fusion.Launch("fuse2", [], [])], -0.5, None, "take"
                ),
            ]

            def timer(scheduler, launches, device, bound=None, inputs=None):
                ms, spills = specs[launches[0].src.split("(")[0].replace("def ", "")]
                return fusion.Timing(
                    ms,
                    spills,
                    bound is not None and ms > bound,
                    kernels=[
                        {
                            "kernel": "triton_0",
                            "config": "XBLOCK: 1",
                            "n_regs": 40,
                            "n_spills": 0,
                        }
                    ],
                    instrument="graph_replay",  # a mocked timer stands for the measurement
                )

            with (
                V.set_graph_handler(_FakeGraph()),
                inductor_config.patch(cfg),
                mock.patch.object(fusion, "_time_sequence", timer),
            ):
                arb = fusion.arbitrate(self._FakeSched(), alts, "fusion decision")
            self.assertEqual(arb.chosen.name, "fuse2")
            recs = [
                json.loads(ln)
                for ln in open(path)
                if json.loads(ln)["kind"] == "decision"
            ]
            self.assertEqual(recs[0]["catastrophic"], ["fuse"])
            self.assertEqual(recs[0]["compile_totals"]["catastrophic"], 1)
            dumps = [f for f in os.listdir(d) if ".catastrophic." in f]
            self.assertEqual(len(dumps), 1, dumps)
            dump = json.load(open(os.path.join(d, dumps[0])))
            self.assertEqual(
                (dump["name"], dump["ratio"], dump["aborted"], dump["plan"]["grid"]),
                ("fuse", 3.0, True, [["x", "4", None]]),
            )
            self.assertIn("def fuse", dump["sources"][0])
            self.assertEqual(dump["compiled"][0]["n_regs"], 40)

    def test_arbiter_compares_only_what_will_execute(self):
        # a wrapper-form plan with finalize work (partials the wrapper
        # reduces, absorbed finalizes it writes) is not a comparable
        # sequence: it is excluded; and a node the tree fused in an earlier
        # round is timed as its own plan, not as Inductor's codegen of its
        # members, and declines the comparison when that plan has such work
        import types

        def fake_plan(partials, renames):
            return types.SimpleNamespace(
                renames=renames,
                emitter=types.SimpleNamespace(
                    p=types.SimpleNamespace(partials=partials), workspace={}
                ),
            )

        # a partial whose workspace is no argument of the kernel: the
        # sequence cannot spell its finalize
        unspellable = {"buf3": types.SimpleNamespace(rtype="sum", ws=None)}

        self.assertFalse(fusion.has_wrapper_finalize(fake_plan({}, {})))
        self.assertTrue(fusion.has_wrapper_finalize(fake_plan(unspellable, {})))
        self.assertTrue(fusion.has_wrapper_finalize(fake_plan({}, {"buf1": "buf2"})))
        self.assertFalse(
            fusion.has_wrapper_finalize(types.SimpleNamespace(renames={}, emitter=None))
        )
        node = fusion.ScheduleTreeFusedNode.__new__(fusion.ScheduleTreeFusedNode)
        node.plan = fake_plan({}, {})
        node.absorbed = []
        node.get_device = lambda: torch.device(GPU_TYPE, 0)
        node.get_name = lambda: "fused"
        node.min_order = 0
        sched = types.SimpleNamespace(topological_sort_schedule=lambda nodes: nodes)
        with (
            mock.patch.object(
                fusion,
                "_plan_launch",
                lambda plan, device: fusion.Launch("plan", [], []),
            ),
            mock.patch.object(fusion, "_inductor_launch") as il,
        ):
            launches = fusion.Sides(sched, [node]).launches()
            self.assertEqual([l.src for l in launches], ["plan"])
            il.assert_not_called()
        node.plan = fake_plan(unspellable, {})
        with self.assertRaises(NotImplementedError):
            fusion.Sides(sched, [node]).launches()

    def test_arbiter_sequence_shares_storage(self):
        # the sequence allocates one tensor per storage: an argument that
        # shares a producer's storage (an in-place pair, a mutation's real
        # buffer) is the producer's tensor; a view is as_strided over its
        # base, the base allocated once even when it is no argument itself
        class _Graph(_FakeGraph):
            class device_ops:
                @staticmethod
                def import_get_raw_stream_as(name):
                    return f"from torch._C import _cuda_getCurrentRawStream as {name}"

                @staticmethod
                def device_guard(index):
                    return f"torch.cuda._DeviceGuard({index})"

                @staticmethod
                def set_device(index):
                    return f"torch.cuda.set_device({index})"

            def try_get_buffer(self, name):
                return None

        alloc = "rand_strided([8], [1], device='cuda:0', dtype=torch.float32)"
        launches = [
            fusion.Launch(
                "def k0(out_ptr0, ks0): pass",
                ["buf0", "s0"],
                [alloc, "8"],
                ["8"],
                ["buf0", "s0"],
            ),
            fusion.Launch(
                "def k1(in_ptr0, out_ptr1): pass",
                ["buf1", "buf2"],
                [alloc, alloc],
                [],
                ["buf0", "base"],
                {"buf2": ([4], [1], 2)},
            ),
        ]
        with V.set_graph_handler(_Graph()):
            src = fusion._sequence_source(launches, torch.device(GPU_TYPE, 0))
        lines = [
            ln.strip()
            for ln in src.splitlines()
            if ln.strip().startswith(("a0 =", "a1 =", "a2 =", "a3 =", "triton_"))
        ]
        self.assertEqual(lines[0], f"a0 = {alloc}")
        self.assertEqual(lines[1], "a1 = 8")
        self.assertEqual(
            lines[2], f"a2 = {alloc}"
        )  # the view's base (no graph buffer here: the view's own allocation stands in)
        self.assertEqual(lines[3], "a3 = a2.as_strided([4], [1], 2)")
        self.assertIn("triton_0.run(args[0], args[1], 8, stream=stream)", src)
        self.assertIn("triton_1.run(args[0], args[3], stream=stream)", src)

    def test_arbiter_sequence_resets_mutated_state(self):
        # a rep's changes are put back before the next: an argument a kernel
        # mutates (an in-place output) is restored from a snapshot taken
        # once, a zeroed workspace is zeroed again; the restore is its own
        # function the timer runs with the rep and whose cost it takes out
        import types

        class _Graph(_FakeGraph):
            class device_ops:
                @staticmethod
                def import_get_raw_stream_as(name):
                    return f"from torch._C import _cuda_getCurrentRawStream as {name}"

                @staticmethod
                def device_guard(index):
                    return f"torch.cuda._DeviceGuard({index})"

                @staticmethod
                def set_device(index):
                    return f"torch.cuda.set_device({index})"

            def try_get_buffer(self, name):
                return None

            def set_current_device(self, device):
                return contextlib.nullcontext()

        alloc = "rand_strided([8], [1], device='cuda:0', dtype=torch.float32)"
        launches = [
            fusion.Launch(
                "def k0(in_out_ptr0, ws_ptr, out_ptr1): pass",
                ["buf0", "ws", "buf1"],
                [alloc, "torch.zeros(8, device='cuda:0', dtype=torch.float32)", alloc],
                [],
                None,
                {},
                ["buf0"],
                ["ws"],
            )
        ]
        with V.set_graph_handler(_Graph()):
            src = fusion._sequence_source(launches, torch.device(GPU_TYPE, 0))
        self.assertIn("RESET = True", src)
        self.assertIn("SNAP[0] = a0.clone()", src)
        self.assertIn("def reset(args):", src)
        self.assertIn("args[0].copy_(SNAP[0])", src)
        self.assertIn("args[1].zero_()", src)
        self.assertNotIn("args[2].", src.split("def reset")[1])
        # the timer runs the restore with every rep and subtracts its cost
        calls = []

        def fake_module():
            def call(args):
                calls.append("call")

            def reset(args):
                calls.append("reset")

            return types.SimpleNamespace(
                get_args=list,
                call=call,
                reset=reset,
                RESET=True,
                triton_0=types.SimpleNamespace(launchers=[]),
            )

        device = torch.device(GPU_TYPE, 0)
        with (
            V.set_graph_handler(_Graph()),
            mock.patch.object(
                fusion, "_sequence_source", lambda launches, device, inputs: "src"
            ),
            mock.patch(
                "torch._inductor.codecache.PyCodeCache.load", lambda src: fake_module()
            ),
        ):
            timing = fusion._time_sequence(self._FakeSched(), launches, device)
        self.assertFalse(timing.aborted)
        self.assertGreaterEqual(calls.count("reset"), calls.count("call"))
        self.assertGreater(calls.count("call"), 1)

    @staticmethod
    def _harness_graph():
        from torch._inductor.codegen.common import get_device_op_overrides

        graph = _FakeGraph()
        graph.device_ops = get_device_op_overrides("cuda")
        graph.try_get_buffer = lambda name: None
        return graph

    @staticmethod
    def _fake_launch(
        sig, args, storage=None, views=None, mutated=(), after=(), body=None
    ):
        alloc = "rand_strided([8], [1], device='cuda:0', dtype=torch.float32)"
        if body is None:
            # an out pointer is stored through whole, as Inductor's kernels do
            outs = re.findall(r"\bout_ptr\d+", sig)
            body = "\n    ".join(f"tl.store({o} + (x0), tmp0, None)" for o in outs)
        src = f"def k({sig}): {body or 'pass'}"
        values = [alloc] * len(args)
        return fusion.Launch(
            src,
            list(args),
            values,
            [],
            storage,
            views or {},
            list(mutated),
            [],
            list(after),
        )

    def test_arbiter_region_inputs(self):
        # a region's inputs are what its kernels read before any of them
        # wrote it, by storage span, and one set for every alternative: the
        # default's intermediate is not one, an alternative that does not
        # name an input allocates it, so each is timed behind the same write
        L, device = self._fake_launch, torch.device("cuda", 0)
        default = [
            L("in_ptr0, out_ptr0", ["x", "t"]),
            L("in_ptr0, in_out_ptr1", ["t", "e"], mutated=["e"]),
        ]
        fused = [L("in_ptr0, in_ptr1, out_ptr0", ["x", "e", "y"])]
        lone = [L("in_ptr0, out_ptr0", ["x", "y"])]
        alts = [
            fusion.Alternative(n, l, 0.0)
            for n, l in (("default", default), ("fused", fused), ("lone", lone))
        ]
        with V.set_graph_handler(self._harness_graph()):
            inputs = fusion._region_inputs(alts, device)
            srcs = [fusion._sequence_source(a.launches, device, inputs) for a in alts]
            own = fusion._sequence_source(default, device)
        self.assertEqual(
            {k: spans for k, (_, spans) in inputs.items()},
            {"e": [fusion._WHOLE], "x": [fusion._WHOLE]},
        )

        def produced(src):
            line = next(ln for ln in src.splitlines() if ln.startswith("INPUTS = "))
            return ast.literal_eval(line.split(" = ", 1)[1])

        self.assertEqual([len(produced(src)) for src in srcs], [2, 2, 2])
        self.assertEqual(len(produced(own)), 2)
        # default: x, t, e; lone: x, y and the input it does not name
        self.assertEqual([src.count(" = rand_strided(") for src in srcs], [3, 3, 3])
        # only the mutated input is restored, not the outputs
        self.assertEqual([src.count(".clone()") for src in srcs], [1, 0, 0])

        def inputs_of(*launches):
            launches = list(launches)
            slots = fusion._sequence_slots(launches, device)
            return fusion._sequence_inputs(launches, slots)

        def view(lo, n, step=1):
            return ([n], [step], lo)

        def reads(name, v):
            if v is None:
                return L("in_ptr0, out_ptr1", ["base", "y"])
            return L("in_ptr0, out_ptr1", [name, "y"], ["base", "y"], {name: v})

        head = L("out_ptr0", ["v0"], ["base"], {"v0": view(0, 4)}, mutated=["v0"])
        with V.set_graph_handler(self._harness_graph()):
            # the same view kernel 0 wrote: the sequence's own
            self.assertEqual(inputs_of(head, reads("v0", view(0, 4))), {})
            # what kernel 0 did not write, in the storage it wrote
            self.assertEqual(
                inputs_of(head, reads("v1", view(4, 4))), {"base": [(4, 8)]}
            )
            self.assertEqual(
                inputs_of(head, reads("v2", view(2, 4))), {"base": [(4, 6)]}
            )
            # the whole storage read: all of it but what kernel 0 wrote
            self.assertEqual(
                inputs_of(head, reads("base", None)), {"base": [(4, fusion._WHOLE[1])]}
            )
            # two writes that cover the read
            tail = L("out_ptr0", ["v1"], ["base"], {"v1": view(4, 4)}, mutated=["v1"])
            self.assertEqual(inputs_of(head, tail, reads("v2", view(2, 4))), {})
            # a strided write leaves gaps: a contiguous read over it is an input
            gaps = L("out_ptr0", ["g"], ["base"], {"g": view(0, 2, 2)}, mutated=["g"])
            self.assertEqual(
                inputs_of(gaps, reads("v3", view(0, 3))), {"base": [(0, 3)]}
            )
            # a workspace is its kernel's: the after-statement that reads it
            # reads what the kernel wrote
            fin = ["_fin0 = {ws}.sum()"]
            split = L("in_ptr0, ws_ptr, xnumel", ["x", "ws"], after=fin)
            self.assertEqual(inputs_of(split), {"x": [fusion._WHOLE]})
            # an after-statement's operand no kernel wrote is an input
            late = L("in_ptr0, out_ptr0", ["x", "y"], after=["_fin0 = {x} + {y}"])
            self.assertEqual(inputs_of(late), {"x": [fusion._WHOLE]})

            # an in-place pair whose first buffer the kernel computed itself:
            # the pointer is only stored through, the kernel's output
            def pair(body):
                sig = "in_out_ptr0, in_ptr0"
                return L(sig, ["e", "x"], ["t", "x"], mutated=["e"], body=body)

            store = "tl.store(in_out_ptr0 + (x0), tmp1, xmask)"
            self.assertEqual(inputs_of(pair(store)), {"x": [fusion._WHOLE]})
            for use in ("tl.load(in_out_ptr0 + (x0))", "p = in_out_ptr0"):
                self.assertEqual(
                    sorted(inputs_of(pair(f"{use}; {store}"))), ["t", "x"], use
                )
            # a kernel whose signature does not parse: its inputs are unknown
            with self.assertRaises(NotImplementedError):
                inputs_of(fusion.Launch("k", ["x"], ["8"]))

    @staticmethod
    def _cpu_graph(sizes=None):
        # a graph whose device ops spell a CPU sequence, so the arbiter's
        # module runs as written with kernels that are plain Python
        graph = _FakeGraph()
        graph.device_ops = types.SimpleNamespace(
            import_get_raw_stream_as=lambda name: f"{name} = lambda index: None",
            device_guard=lambda index: "torch.no_grad()",
            set_device=lambda index: "pass",
        )

        def buffer(name):
            n = (sizes or {}).get(name)
            if n is None:
                return None
            return types.SimpleNamespace(
                get_size=lambda: [n],
                get_stride=lambda: [1],
                get_device=lambda: "cpu",
                get_dtype=lambda: torch.float32,
                get_layout=lambda: None,
            )

        graph.try_get_buffer = buffer
        return graph

    @staticmethod
    def _cpu_launch(
        sig, body, args, storage=None, views=None, mutated=(), after=(), n=8, makes=None
    ):
        alloc = f"rand_strided([{n}], [1], device='cpu', dtype=torch.float32)"
        src = f"class {Placeholder.KERNEL_NAME}:\n    @staticmethod\n    def run({sig}, stream=None):\n        {body}\n"
        values = [alloc] * len(args)
        return fusion.Launch(
            src,
            list(args),
            values,
            [],
            storage,
            views or {},
            list(mutated),
            [],
            list(after),
            makes or {},
        )

    def _run_cpu_sequence(self, launches, sizes=None):
        """The sequence's module run as _replay_ms runs it (reset, produce,
        call), twice: each argument's first value and its value after each
        repetition."""
        from torch._inductor.codecache import PyCodeCache

        device = torch.device("cpu")
        with V.set_graph_handler(self._cpu_graph(sizes)):
            mod = PyCodeCache.load(fusion._sequence_source(launches, device))
            slots = fusion._sequence_slots(launches, device).of
        args = mod.get_args()
        first = {n: args[i].clone() for n, i in slots.items()}
        reps = []
        for _ in range(2):
            mod.reset(args)
            mod.produce()
            mod.call(args)
            reps.append({n: args[i].clone() for n, i in slots.items()})
        return first, reps

    def test_arbiter_sequence_follows_a_reuse_chain(self):
        # kernel 0 writes b in place of a, kernel 1 writes c in place of b:
        # a, b and c are one tensor whichever launch names one first, and
        # the consumer of c receives what the chain computed from a's first
        # value, in every repetition
        L, device = self._cpu_launch, torch.device("cpu")
        make = L("in_ptr0, out_ptr0", "out_ptr0.copy_(in_ptr0 + 3)", ["x", "a"])
        k0 = L("in_out_ptr0", "in_out_ptr0.mul_(2)", ["b"], ["a"], mutated=["b"])
        k1 = L("in_out_ptr0", "in_out_ptr0.add_(1)", ["c"], ["b"], mutated=["c"])
        use = L("in_ptr0, out_ptr0", "out_ptr0.copy_(in_ptr0)", ["c", "y"])
        with V.set_graph_handler(self._cpu_graph()):
            for order in itertools.permutations([make, k0, k1, use]):
                slots = fusion._sequence_slots(list(order), device)
                self.assertEqual(len({slots.of[n] for n in "abc"}), 1, order)
                self.assertEqual([slots.where[n] for n in "bc"], [("a", None)] * 2)
        first, reps = self._run_cpu_sequence([make, k0, k1, use])
        for rep in reps:
            self.assertEqual(rep["y"], (first["x"] + 3) * 2 + 1)
        # the chain's head is the region's input: read before written, so
        # put back before each repetition
        first, reps = self._run_cpu_sequence([k0, k1, use])
        for rep in reps:
            self.assertEqual(rep["y"], first["b"] * 2 + 1)
        # two launches that tell one argument two storages: no sequence
        other = L("in_out_ptr0", "pass", ["c"], ["x"], mutated=["c"])
        loop = L("in_out_ptr0", "pass", ["a"], ["c"], mutated=["a"])
        with V.set_graph_handler(self._cpu_graph()):
            with self.assertRaisesRegex(NotImplementedError, "two storages"):
                fusion._sequence_slots([k0, k1, other], device)
            with self.assertRaisesRegex(NotImplementedError, "cycle"):
                fusion._sequence_slots([k0, k1, loop], device)

    def test_arbiter_sequence_views_keep_their_place_in_the_storage(self):
        L, device = self._cpu_launch, torch.device("cpu")
        sizes = {"base": 8, "a": 8}

        def view(lo, n):
            return ([n], [1], lo)

        def write(name, lo, value):
            body = f"out_ptr0.fill_({value})"
            return L("out_ptr0", body, [name], ["base"], {name: view(lo, 4)}, n=4)

        whole = L("in_ptr0, out_ptr0", "out_ptr0.copy_(in_ptr0)", ["base", "y"])
        # a partial write: the consumer of the whole storage reads kernel
        # 0's half and, in the other half, the storage's first value
        first, reps = self._run_cpu_sequence([write("v0", 0, 5.0), whole], sizes)
        for rep in reps:
            self.assertEqual(rep["y"][:4], torch.full([4], 5.0))
            self.assertEqual(rep["y"][4:], first["base"][4:])
        # the view named before its base, and two views side by side
        first, reps = self._run_cpu_sequence(
            [write("v1", 4, 7.0), write("v0", 0, 5.0), whole], sizes
        )
        for rep in reps:
            self.assertEqual(rep["y"], torch.tensor([5.0] * 4 + [7.0] * 4))
        # a view of a buffer another kernel wrote in place of a third: the
        # view is of the first one's tensor, at its own place
        k0 = L("in_out_ptr0", "in_out_ptr0.mul_(2)", ["b"], ["a"], mutated=["b"])
        part = L(
            "in_ptr0, out_ptr0",
            "out_ptr0.copy_(in_ptr0)",
            ["v", "z"],
            ["b", "z"],
            {"v": view(2, 4)},
            n=4,
        )
        for order in ([k0, part], [part, k0]):
            with V.set_graph_handler(self._cpu_graph(sizes)):
                slots = fusion._sequence_slots(order, device)
            self.assertEqual(slots.where["v"], ("a", view(2, 4)))
        first, reps = self._run_cpu_sequence([k0, part], sizes)
        for rep in reps:
            self.assertEqual(rep["z"], first["b"][2:6] * 2)
        # a view of a view: the offsets add, the size and strides are the
        # inner view's
        outer = L("out_ptr0", "pass", ["w"], ["base"], {"w": view(4, 4)}, n=4)
        inner = L("out_ptr0", "pass", ["u"], ["w"], {"u": ([2], [1], 1)}, n=2)
        with V.set_graph_handler(self._cpu_graph(sizes)):
            slots = fusion._sequence_slots([inner, outer], device)
        self.assertEqual(slots.where["u"], ("base", ([2], [1], 5)))
        self.assertEqual(slots.where["w"], ("base", view(4, 4)))
        # a different non-unit stride at each level: a view's stride counts
        # the storage's elements already, so only the offsets add
        sizes, copy = {"base": 16}, "out_ptr0.copy_(in_ptr0)"
        odd = {"w": ([4], [2], 1)}
        rows = L("in_ptr0, out_ptr0", copy, ["x", "w"], ["x", "base"], odd, n=4)
        pick = {"u": ([2], [4], 2)}
        last = L("in_ptr0, out_ptr0", copy, ["u", "y"], ["w", "y"], pick, n=2)
        for order in ([rows, last], [last, rows]):
            with V.set_graph_handler(self._cpu_graph(sizes)):
                slots = fusion._sequence_slots(order, device)
            self.assertEqual(slots.where["u"], ("base", ([2], [4], 3)))
        first, reps = self._run_cpu_sequence([rows, last], sizes)
        for rep in reps:
            self.assertEqual(rep["y"], first["x"][[1, 3]])

    def test_arbiter_sequence_restarts_a_mutation_from_its_first_value(self):
        # a mutation's new name is the mutated buffer's storage: its reader
        # receives the mutated value, and each repetition mutates the first
        # value, not the last repetition's
        L = self._cpu_launch
        mutate = L("in_out_ptr0", "in_out_ptr0.add_(1)", ["m"], ["x"], mutated=["m"])
        use = L("in_ptr0, out_ptr0", "out_ptr0.copy_(in_ptr0 * 2)", ["m", "y"])
        first, reps = self._run_cpu_sequence([mutate, use])
        for rep in reps:
            self.assertEqual(rep["m"], first["m"] + 1)
            self.assertEqual(rep["y"], (first["m"] + 1) * 2)

    def test_arbiter_sequence_binds_a_finalize_to_its_reader(self):
        # the wrapper binds a partial's buffer to the eager reduce of the
        # tree kernel's workspace; the kernel left of the finalize's
        # container reads that tensor, out of place or reusing it in place
        L = self._cpu_launch
        fin = dict(after=["_fin0 = {ws}.view(2, 4).sum(dim=0)"], makes={"buf": "_fin0"})
        tree = L("in_ptr0, out_ptr0", "out_ptr0.copy_(in_ptr0 + 1)", ["x", "ws"], **fin)
        reads = L("in_ptr0, out_ptr0", "out_ptr0.copy_(in_ptr0 * 2)", ["buf", "y"], n=4)
        reuses = L(
            "in_out_ptr0", "in_out_ptr0.mul_(2)", ["y"], ["buf"], mutated=["y"], n=4
        )
        device = torch.device("cpu")
        for residual in (reads, reuses):
            first, reps = self._run_cpu_sequence([tree, residual])
            for rep in reps:
                self.assertEqual(rep["y"], (first["x"] + 1).view(2, 4).sum(dim=0) * 2)
            with V.set_graph_handler(self._cpu_graph()):
                slots = fusion._sequence_slots([tree, residual], device)
                inputs = fusion._sequence_inputs([tree, residual], slots)
                src = fusion._sequence_source([tree, residual], device)
            # the finalize makes buf: no producer outside the sequence does
            self.assertEqual(list(inputs), ["x"])
            self.assertIn(f"args[{slots.base_of['buf']}] = _fin0", src)
            self.assertIn("RESET = False", src)
        with V.set_graph_handler(self._cpu_graph()):
            # a buffer no kernel of the sequence names stays a local
            alone = fusion._sequence_source([tree], device)
            other = L("in_ptr0, out_ptr0", "pass", ["z", "y"], n=4)
            self.assertNotIn("] = _fin0", alone)
            self.assertNotIn(
                "] = _fin0", fusion._sequence_source([tree, other], device)
            )
            # the made tensor cannot replace a view made before it, another
            # buffer's storage, or what an earlier kernel was given
            view = L("in_ptr0", "pass", ["v"], ["buf"], {"v": ([2], [1], 1)}, n=4)
            alias = L(
                "in_ptr0, in_ptr1", "pass", ["buf", "base"], ["base", "base"], n=4
            )
            for bad in ([tree, view], [tree, alias], [reads, tree]):
                with self.assertRaisesRegex(
                    NotImplementedError, "not a storage of its own"
                ):
                    fusion._sequence_source(bad, device)
        self.assertNotEqual(
            fusion._sequence_key([tree], device),
            fusion._sequence_key([dataclasses.replace(tree, makes={})], device),
        )

    def test_arbiter_storage_of_follows_views_to_their_base(self):
        # a view's offset is its own layout's (a NonOwningLayout's is 0),
        # a view of a view adds them, and a mutation's or an in-place
        # pair's name is followed first; a lookup that fails is an error
        from torch._inductor import ir

        device = torch.device("cpu")

        def fixed(n, offset=0):
            return ir.FixedLayout(
                device, torch.float32, [n], [1], sympy.Integer(offset)
            )

        graph = _FakeGraph()
        with V.set_graph_handler(graph):
            base = ir.Buffer(name="base", layout=fixed(16))
            mid = ir.Buffer(
                name="mid",
                layout=ir.NonOwningLayout(
                    ir.ReinterpretView(data=base, layout=fixed(8, 4))
                ),
            )
            leaf = ir.Buffer(
                name="leaf",
                layout=ir.NonOwningLayout(
                    ir.ReinterpretView(data=mid, layout=fixed(2, 3))
                ),
            )
            buffers = {b.get_name(): b for b in (base, mid, leaf)}
            graph.try_get_buffer = buffers.get
            graph.scheduler = types.SimpleNamespace(mutation_real_name={"new": "mid"})
            pair = types.SimpleNamespace(other_names=["leaf", "out"])
            kernel = types.SimpleNamespace(
                args=types.SimpleNamespace(inplace_buffers={"out": pair})
            )
            self.assertEqual(fusion._storage_of(kernel, "base"), ("base", None))
            self.assertEqual(fusion._storage_of(kernel, "mid"), ("base", ([8], [1], 4)))
            self.assertEqual(fusion._storage_of(kernel, "new"), ("base", ([8], [1], 4)))
            self.assertEqual(
                fusion._storage_of(kernel, "leaf"), ("base", ([2], [1], 7))
            )
            self.assertEqual(fusion._storage_of(kernel, "out"), ("base", ([2], [1], 7)))
            graph.try_get_buffer = mock.Mock(side_effect=KeyError("gone"))
            with self.assertRaises(KeyError):
                fusion._storage_of(kernel, "mid")

    def test_arbiter_refuses_a_launch_whose_facts_were_not_captured(self):
        # a kernel whose alias or mutation facts cannot be read is not timed
        # as if it had none: the launch is refused, with the reason
        device = torch.device("cpu")
        argdefs = ([types.SimpleNamespace(name="in_ptr0")], ["buf0"], [None], None)

        def kernel(signature):
            return types.SimpleNamespace(
                args=types.SimpleNamespace(
                    python_argdefs=lambda: argdefs, inplace_buffers={}
                ),
                kernel_signature=signature,
                kernel_benchmark_extra_args=list,
            )

        graph = self._cpu_graph({"buf0": 8})
        graph.scheduler = types.SimpleNamespace(mutation_real_name={})
        with V.set_graph_handler(graph):
            launch = fusion._launch_of(
                kernel(lambda: (None, None, ["in_ptr0"])), "", device
            )
            self.assertEqual((launch.storage, launch.mutated), (["buf0"], ["buf0"]))
            no_signature = kernel(mock.Mock(side_effect=RuntimeError("no signature")))
            with self.assertRaisesRegex(
                NotImplementedError, "not captured .*no signature"
            ):
                fusion._launch_of(no_signature, "", device)
            with (
                mock.patch.object(fusion, "_storage_of", side_effect=KeyError("gone")),
                self.assertRaisesRegex(
                    NotImplementedError, "not captured .*KeyError.*gone"
                ),
            ):
                fusion._launch_of(kernel(lambda: (None, None, [])), "", device)

    def _six_kernels(self):
        """p0 -> f0 -> e0 <- e1 <- f1 <- p1, each its own scheduler node (in
        the schedule's order p0, f0, p1, f1, e1, e0), and a way to put
        containers in the scheduler's fusion table for a block."""

        def fn(x, y):
            p0, p1 = x + 1, y + 1
            f0, f1 = p0 * 2, p1 * 2
            e1 = f1 + 3
            return p0, p1, f0, f1, e1, f0 + e1

        g = self._lowered(fn, torch.randn(8), torch.randn(8), max_fusion_size=1)
        sched = g.scheduler
        p0, f0, p1, f1, e1, e0 = sched.nodes

        def named(scheduler, node):
            return fusion.Launch(node.get_name(), [], [])

        @contextlib.contextmanager
        def fused(*containers, real_launch=False):
            table = dict(sched.name_to_fused_node)
            for c in containers:
                table.update({n.get_name(): c for n in c.get_nodes()})
            with contextlib.ExitStack() as stack:
                stack.enter_context(V.set_graph_handler(g))
                stack.enter_context(
                    mock.patch.object(sched, "name_to_fused_node", table)
                )
                if not real_launch:
                    stack.enter_context(
                        mock.patch.object(fusion, "_inductor_launch", named)
                    )
                yield

        return sched, (p0, f0, p1, f1, e1, e0), fused

    @staticmethod
    def _names(nodes):
        return [n.get_name() for n in nodes]

    @staticmethod
    def _residual_srcs(pair):
        return tuple([l.src for l in ls] for ls in pair)

    def test_arbiter_residuals_follow_the_scheduler_dependencies(self):
        # the pending finalizes come in the partials' order (f0, f1), their
        # containers c0 = [f0, e0], c1 = [f1, e1], and e0 reads e1: the
        # shipped schedule runs what is left of c1 first. Timed in the
        # partials' order, e0 reads e1's output before e1 wrote it, which
        # then counts as a region input: a time of another program
        # (Astra, a_arb_chainres.txt)
        sched, (p0, f0, p1, f1, e1, e0), fused = self._six_kernels()
        c0 = FusedSchedulerNode(sched, [f0, e0])
        c1 = FusedSchedulerNode(sched, [f1, e1])
        names, srcs = self._names, self._residual_srcs
        with fused(c0, c1):
            pair = fusion._residual_launches(sched, [p0, p1], [f0, f1], [f0, f1])
            self.assertEqual(srcs(pair), ([], names([e1, e0])))
            # the default side: the containers whole, c1 before c0, and the
            # nodes kept aligned with their launches (_freeze_sides)
            sides = fusion.Sides(sched, [p0, p1, c0, c1])
            self.assertEqual([l.src for l in sides.launches()], names([p0, p1, c1, c0]))
            self.assertEqual(names(sides.nodes), names([p0, p1, c1, c0]))
        # a rest the tree's members read runs before the tree kernel: f1's
        # container also holds p0, which the member f0 reads
        c = FusedSchedulerNode(sched, [f1, p0])
        with fused(c):
            pair = fusion._residual_launches(sched, [p1, f0], [f1], [f1])
            self.assertEqual(srcs(pair), (names([p0]), []))

    def test_arbiter_residual_is_each_container_once_without_the_absorbed(self):
        sched, (p0, f0, p1, f1, e1, e0), fused = self._six_kernels()
        names, srcs = self._names, self._residual_srcs
        # two finalizes in one container: the container once
        c = FusedSchedulerNode(sched, [f0, f1, e1])
        with fused(c):
            self.assertEqual(fusion._containers(sched, [f0, f1]), [c])
            self.assertIs(fusion._without(sched, c, []), c)
            self.assertEqual(
                names(fusion._without(sched, c, [f0]).get_nodes()), names([f1, e1])
            )
            self.assertIs(fusion._without(sched, c, [f0, f1]), e1)
            self.assertIsNone(fusion._without(sched, f0, [f0]))
            # the node form keeps f1: one kernel of [f1, e1]; the wrapper
            # form absorbs both: e1 alone
            pair = fusion._residual_launches(sched, [p0, p1], [f0, f1], [f0])
            self.assertEqual(srcs(pair), ([], ["_".join(names([f1, e1]))]))
            pair = fusion._residual_launches(sched, [p0, p1], [f0, f1], [f0, f1])
            self.assertEqual(srcs(pair), ([], names([e1])))
        # a finalize alone in its container leaves nothing; a container
        # that keeps its finalize is emitted whole
        c1 = FusedSchedulerNode(sched, [f1, e1])
        with fused(c1):
            pair = fusion._residual_launches(sched, [p0, p1], [f0, f1], [f0])
            self.assertEqual(srcs(pair), ([], [c1.get_name()]))
            self.assertEqual(
                fusion._residual_launches(sched, [p0], [f0], [f0]), ([], [])
            )
        # what is left is no Triton kernel (here a CPU node): the error
        # fusion_alternatives records as that alternative's exclusion
        with fused(c1, real_launch=True):
            with self.assertRaisesRegex(NotImplementedError, "not a Triton kernel"):
                fusion._residual_launches(sched, [p0, p1], [f0, f1], [f0, f1])

    def test_arbiter_declines_a_read_after_a_store_that_may_not_cover(self):
        # a pointer a kernel stores through is taken as written whole, so the
        # elements a scatter keeps would be neither region inputs nor
        # restored. Launch does not carry a write's coverage: the decision is
        # declined when a later kernel reads (or writes in place) a buffer
        # stored through at a computed address or under a computed mask; an
        # address of iteration variables and sizes is a dense write (a tiled
        # kernel's, a partial's slot per program)
        import json

        L, A, device = self._fake_launch, fusion.Alternative, torch.device("cuda", 0)

        def store(index, mask="xmask", more=""):
            body = f"tl.store(out_ptr0 + {index}, tmp1, {mask}{more})"
            return L("out_ptr0", ["b"], body=body)

        slot = "(tl.program_id(0) + {} * tl.num_programs(0)) * r0_numel + r0_index"

        rmw = "tl.store(in_out_ptr0 + (x0), tl.load(in_out_ptr0 + (x0)) + 1, None)"
        use = L("in_ptr0, out_ptr0", ["b", "y"])
        add = L("in_out_ptr0", ["b"], mutated=["b"], body=rmw)
        whole = store("(x0)")
        kept = [
            store("(tmp0)"),
            store("(x0)", "tmp2"),
            store("(x0 + 16*tmp3)", "xmask"),
            store("(x0 // 2)"),
            store("(tl.full([XBLOCK], 1, tl.int32))", "None"),
            store(slot.format(1), "r0_mask"),
            L("out_ptr0", ["b"], body="pass"),
        ]
        covering = [
            whole,
            store("(r0_2)", "r0_mask & xmask"),
            store("(x3)", "None", ", cache_modifier='.cs'"),
            store("(x0 + 16*y1)", "xmask & ymask"),
            store("(x2 + 16*r0_1 + 64*x3)", "r0_mask"),
            store("(tl.full([XBLOCK, 1], 0, tl.int32))", "None"),
            store(slot.format(0), "r0_mask"),
        ]
        atomic = "tl.atomic_add(out_ptr0 + (tmp0), tmp1, xmask, sem='relaxed')"

        def inputs(*launches):
            return sorted(fusion._region_inputs([A("a", list(launches), 0.0)], device))

        with V.set_graph_handler(self._harness_graph()):
            for k in kept:
                for later in (use, add):
                    with self.assertRaisesRegex(
                        NotImplementedError,
                        "b is read after a store that may not cover",
                    ):
                        inputs(k, later)
                # nothing reads it, or a covering store came between
                self.assertEqual(inputs(k), [])
                self.assertEqual(inputs(k, whole, use), [])
            for k in covering:
                self.assertEqual(inputs(k, use), [])
                self.assertEqual(inputs(k, add, use), [])
            # an accumulate reads what the buffer held without being a read
            with self.assertRaisesRegex(NotImplementedError, "other than a store"):
                inputs(L("out_ptr0", ["b"], body=atomic))
            # the limit of reading the text: a strided or offset address of
            # iteration variables keeps elements and still passes. No emitter
            # writes one into a buffer that is no view
            for index in ("(2*x0)", "(x0 + 8)"):
                self.assertEqual(inputs(store(index), add, use), [])

        # the whole decision: nothing is timed, the default stands, and the
        # record counts it as unmeasurable under this reason
        feedback = os.path.join(tempfile.mkdtemp(), "arbiter.jsonl")
        alts = [A("inductor", [whole, use], 0.0), A("fuse", [kept[0], use], -1.0)]
        timed = []
        cfg = {
            "triton.schedule_tree_arbiter": True,
            "triton.schedule_tree_arbiter_log": feedback,
        }
        with (
            V.set_graph_handler(self._harness_graph()),
            inductor_config.patch(cfg),
            mock.patch.object(
                fusion, "_time_sequence", lambda *a, **k: timed.append(a)
            ),
        ):
            arb = fusion.arbitrate(self._FakeSched(), alts)
        self.assertIsNone(arb.chosen)
        self.assertIn("may not cover it", arb.why)
        self.assertIn("inductor stands", arb.why)
        self.assertEqual(timed, [])
        with open(feedback) as f:
            recs = [json.loads(ln) for ln in f]
        decision = next(r for r in recs if r["kind"] == "decision")
        self.assertEqual(decision["disposition"], "unmeasurable")
        self.assertIn("may not cover it", decision["why"])

    def test_arbiter_partial_store_then_in_place_write_drifts(self):
        # what the decline above stands between: a buffer of ones, a store
        # into its first half, an in-place add. The half the store kept is
        # no region input and is not put back, so the harness run without
        # the decline reads 2, then 3 there. When the harness tracks a
        # write's coverage this half reads 2 in every repetition and the
        # decline can go
        L, A = self._cpu_launch, fusion.Alternative
        ones = "torch.ones(8)"
        part = dataclasses.replace(
            L("out_ptr0", "out_ptr0[:4] = 1", ["b"]), values=[ones]
        )
        add = L("in_out_ptr0", "in_out_ptr0.add_(1)", ["b"], mutated=["b"])
        _, reps = self._run_cpu_sequence([part, add])
        self.assertEqual([rep["b"][:4].tolist() for rep in reps], [[2.0] * 4] * 2)
        self.assertEqual(
            [rep["b"][4:].tolist() for rep in reps], [[2.0] * 4, [3.0] * 4]
        )
        with V.set_graph_handler(self._cpu_graph()):
            with self.assertRaisesRegex(NotImplementedError, "may not cover it"):
                fusion._region_inputs([A("a", [part, add], 0.0)], torch.device("cpu"))

    def test_arbiter_declines_inputs_it_cannot_tell(self):
        timed = []
        alts = [
            fusion.Alternative(n, [fusion.Launch(n, ["buf0"], ["8"])], 0.0)
            for n in ("a", "b")
        ]

        def timer(scheduler, launches, device, bound=None, inputs=None):
            timed.append(launches[0].src)
            return 1.0, 0, False

        with (
            V.set_graph_handler(_FakeGraph()),
            inductor_config.patch({"triton.schedule_tree_arbiter": True}),
            mock.patch.object(fusion, "_time_sequence", timer),
        ):
            arb = fusion.arbitrate(self._FakeSched(), alts)
        self.assertIsNone(arb.chosen)
        self.assertIn("signature did not parse", arb.why)
        self.assertEqual(timed, [])

    def test_arbiter_times_every_alternative_behind_one_input_set(self):
        # every sequence the arbiter times (the default's bracket too) is
        # handed the region's inputs, not its own: the default's intermediate
        # `t` is in no set, `y` (read by the default only) and the storage `p`
        # an in-place kernel loads from before storing are in every one
        L, A, rw = self._fake_launch, fusion.Alternative, "in_ptr0, in_out_ptr1"
        body = "tl.store(in_out_ptr1 + (x0), tl.load(in_out_ptr1 + (x0)), None)"
        kw = dict(mutated=["e"], body=body)
        default = [
            L("in_ptr0, in_ptr1, out_ptr0", ["x", "y", "t"]),
            L(rw, ["t", "e"], ["t", "p"], **kw),
        ]
        fused = [L(rw, ["x", "e"], ["x", "p"], **kw)]
        alts = [A("default", default, 0.0), A("fused", fused, 0.0)]
        handed = []

        def timer(scheduler, launches, device, bound=None, inputs=None):
            handed.append((len(launches), inputs))
            return float(len(launches)), 0, False

        with (
            V.set_graph_handler(self._harness_graph()),
            inductor_config.patch({"triton.schedule_tree_arbiter": True}),
            mock.patch.object(fusion, "_time_sequence", timer),
        ):
            arb = fusion.arbitrate(self._FakeSched(), alts)
        self.assertEqual(arb.chosen.name, "fused")
        self.assertEqual([n for n, _ in handed], [2, 1, 2])
        for _, inputs in handed:
            self.assertIs(inputs, handed[0][1])
        spans = {k: v for k, (_, v) in handed[0][1].items()}
        self.assertEqual(spans, {k: [fusion._WHOLE] for k in "pxy"})

    def test_arbiter_timer_releases_the_sequence_tensors(self):
        # PyCodeCache keeps a sequence's module, so the tensors its globals
        # hold (the views `produce` writes through, the snapshots `reset`
        # copies from) are dropped when the timing ends: timed, aborted or
        # failed, and for the generated module under the names it uses
        from torch._inductor.codecache import PyCodeCache
        from torch._inductor.runtime.benchmarking import benchmarker

        def fake_module(fail):
            at = types.SimpleNamespace(launchers=[])
            mod = types.SimpleNamespace(SPANS=[], SNAP={}, triton_0=at)

            def get_args():
                mod.SPANS[:] = [torch.zeros(4)]
                mod.SNAP[0] = torch.zeros(4)
                return []

            def call(args):
                if fail:
                    raise RuntimeError("CUDA out of memory. Tried to allocate")

            mod.get_args, mod.call = get_args, call
            return mod

        graph = self._harness_graph()
        graph.set_current_device = lambda device: contextlib.nullcontext()
        device, sched = torch.device("cpu"), self._FakeSched()
        alloc = "rand_strided([8], [1], device='cpu', dtype=torch.float32)"
        body = "tl.store(in_out_ptr1 + (x0), tl.load(in_out_ptr1 + (x0)), None)"
        src = f"def k(in_ptr0, in_out_ptr1): {body}"
        launches = [fusion.Launch(src, ["x", "e"], [alloc] * 2, [], mutated=["e"])]
        bench = lambda fn, **kw: (fn(), 50.0)[1]  # noqa: E731
        interface = "torch._dynamo.device_interface.get_interface_for_device"
        with (
            V.set_graph_handler(graph),
            mock.patch(interface, mock.MagicMock()),
            mock.patch.object(benchmarker, "benchmark_gpu", bench),
            mock.patch.object(benchmarker, "benchmark", bench),
        ):
            for bound, fail in ((None, False), (1.0, False), (None, True)):
                mod = fake_module(fail)
                with mock.patch.object(PyCodeCache, "load", lambda src: mod):
                    t = fusion._time_sequence(sched, launches, device, bound)
                self.assertEqual((t.aborted, bool(t.failed)), (bound == 1.0, fail))
                self.assertEqual((mod.SPANS, mod.SNAP), ([], {}))
            mod = PyCodeCache.load(fusion._sequence_source(launches, device))
            mod.get_args()
            self.assertEqual((len(mod.SPANS), len(mod.SNAP)), (2, 1))
            # no kernel behind the text: the timing fails after get_args
            t = fusion._time_sequence(sched, launches, device)
            self.assertIn("triton_0", t.failed)
            self.assertEqual((mod.SPANS, mod.SNAP), ([], {}))

    @unittest.skipUnless(GPU_TYPE == "cuda", "CUDA graphs")
    def test_arbiter_produce_keeps_every_bit(self):
        # `produce` writes the region's inputs in place through a byte view of
        # their storage, exact for every dtype (a float8 has no mul, a uint16
        # no bitwise_or of its own) and layout (an expanded input rejects an
        # in-place op), NaN payloads included; an input a kernel mutates is at
        # its first value again after reset + produce, eager or replayed
        from torch._inductor.codecache import PyCodeCache

        def raw(a):
            storage = a.untyped_storage()
            span = torch.empty(0, dtype=torch.uint8, device=a.device)
            return span.set_(storage, 0, (storage.nbytes(),))

        device = torch.device("cuda", 0)
        dtypes = [
            "bool",
            "uint8",
            "int8",
            "int16",
            "uint16",
            "int32",
            "uint32",
            "int64",
            "uint64",
            "float16",
            "bfloat16",
            "float32",
            "float64",
            "complex64",
            "complex128",
            "float8_e4m3fn",
            "float8_e5m2",
            "float4_e2m1fn_x2",
        ]
        for dtype in dtypes:
            values = [
                f"rand_strided([4, 8], [{step}, 1], device='cuda:0', dtype=torch.{dtype})"
                for step in (8, 0)
            ]
            launch = fusion.Launch(
                "def k(in_out_ptr0, in_ptr1): pass",
                ["buf0", "buf1"],
                values,
                mutated=["buf0"],
            )
            with V.set_graph_handler(self._harness_graph()):
                mod = PyCodeCache.load(fusion._sequence_source([launch], device))
            args = mod.get_args()
            for a in args:
                raw(a).random_(0, 256)
                raw(a)[: a.element_size()] = 0xFF
            mod.SNAP[0] = args[0].clone()
            want = [raw(a).clone() for a in args]
            self.assertEqual(
                sum(span.numel() for span in mod.SPANS), sum(w.numel() for w in want)
            )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                mod.produce()
            for write in (mod.produce, graph.replay):
                raw(args[0]).zero_()  # the kernel's in-place write
                self.assertFalse(torch.equal(raw(args[0]), want[0]), dtype)
                mod.reset(args)
                write()
                for a, w in zip(args, want):
                    self.assertTrue(torch.equal(raw(a), w), dtype)

    @unittest.skipUnless(GPU_TYPE == "cuda", "CUDA graphs")
    def test_arbiter_replay_reads_the_first_value_of_a_mutated_input(self):
        # every replay reads the input's first value: the old harness copied a
        # snapshot taken after the tuning run (the post-mutation value) over
        # the value reset had just restored
        from torch._inductor.codecache import PyCodeCache

        device = torch.device("cuda", 0)
        alloc = "rand_strided([64], [1], device='cuda:0', dtype=torch.float32)"
        launch = fusion.Launch(
            "def k(in_out_ptr0, out_ptr1): pass",
            ["buf0", "buf1"],
            [alloc, alloc],
            mutated=["buf0"],
        )
        with V.set_graph_handler(self._harness_graph()):
            mod = PyCodeCache.load(fusion._sequence_source([launch], device))

        def call(args):
            args[0].add_(1)
            args[1].copy_(args[0])

        mod.call = call
        args = mod.get_args()
        first = args[0].clone()
        call(args)  # the tuning run
        ms = fusion._replay_ms(mod, args, mod.reset, device, 5)
        self.assertGreater(ms, 0)
        self.assertEqual(args[1], first + 1)

    def test_arbiter_freezes_inductor_sides_when_they_win(self):
        # Inductor's kernels winning by measurement run the configs they
        # were measured at: frozen by node set in V.graph.frozen_node_configs
        # (one launch per side node), bound to the measured kernel's text,
        # which Inductor's codegen_node_schedule writes into the kernel's
        # text as inductor_meta["frozen_config"] (one config, no autotune)
        # only when its kernel is the measured one
        import types

        class _Graph(_FakeGraph):
            def __init__(self):
                super().__init__()
                self.frozen_node_configs = {}

        def node(*names):
            return types.SimpleNamespace(
                get_nodes=lambda: [
                    types.SimpleNamespace(get_name=lambda n=n: n) for n in names
                ]
            )

        sides = fusion.Sides(None, [node("op1", "op2"), node("op3")])
        sides._launches = [
            fusion.Launch("@triton.jit\ndef k1(): pass", [], []),
            fusion.Launch("@triton.jit\ndef k3(): pass", [], []),
        ]
        timing = fusion.Timing(
            1.0,
            0,
            kernels=[
                {"config_dict": {"XBLOCK": 64, "num_warps": 4, "num_stages": 1}},
                {
                    "config_dict": {
                        "XBLOCK": 1,
                        "R0_BLOCK": 512,
                        "num_warps": 8,
                        "num_stages": 1,
                    }
                },
            ],
        )
        g = _Graph()
        with V.set_graph_handler(g):
            fusion._freeze_sides(sides, timing)
            self.assertEqual(
                g.frozen_node_configs[frozenset({"op1", "op2"})],
                fusion.FrozenConfig(
                    {"XBLOCK": 64, "num_warps": 4, "num_stages": 1},
                    "@triton.jit\ndef k1(): pass",
                ),
            )
            self.assertEqual(
                fusion.frozen_for_nodes(
                    [types.SimpleNamespace(get_name=lambda: "op3")]
                ).config,
                {"XBLOCK": 1, "R0_BLOCK": 512, "num_warps": 8, "num_stages": 1},
            )
            fusion._freeze_sides(
                sides, fusion.Timing(1.0, 0, kernels=[{}])
            )  # misaligned: nothing added
            self.assertEqual(len(g.frozen_node_configs), 2)

        # Inductor's own codegen honors the map when the kernel is the
        # measured one (a pointwise kernel over op0 frozen at XBLOCK 128
        # carries the key and runs that one config), and ignores an entry
        # bound to another kernel's text (a frozen YBLOCK handed to a kernel
        # without one failed at compile)
        def compiled(frozen):
            from torch._inductor.graph import GraphLowering

            orig = GraphLowering.__init__

            def init(self, *a, **k):
                orig(self, *a, **k)
                if frozen is not None:
                    self.frozen_node_configs[frozenset({"op0"})] = frozen

            x = torch.randn(1 << 16, device=GPU_TYPE)
            torch._dynamo.reset()
            with (
                inductor_config.patch({"triton.schedule_tree_fusion": False}),
                mock.patch.object(GraphLowering, "__init__", init),
            ):
                out, codes = run_and_get_code(
                    torch.compile(lambda x: x * 2 + 1, fullgraph=True), x
                )
            self.assertEqual(out, x * 2 + 1)
            return codes[0]

        code = compiled(None)
        name = re.search(r"def (triton_\w+)\(", code).group(1)
        src = re.search(r"\'\'\'(.*?)\'\'\'", code, re.DOTALL).group(1)
        measured = fusion.kernel_text(src.replace(name, str(Placeholder.KERNEL_NAME)))
        cfg = {"XBLOCK": 128, "num_warps": 4, "num_stages": 1}
        self.assertIn(
            "'frozen_config': {'XBLOCK': 128, 'num_warps': 4, 'num_stages': 1}",
            compiled(fusion.FrozenConfig(cfg, measured)),
        )
        other = {"XBLOCK": 64, "YBLOCK": 16, "num_warps": 4, "num_stages": 1}
        self.assertNotIn(
            "frozen_config",
            compiled(fusion.FrozenConfig(other, measured + "\n    pass")),
        )

    def test_frozen_config_binds_to_the_measured_tree_kernel(self):
        # the tree's emission takes a frozen config only when it is the
        # measured kernel's text (FrozenConfig.matches); another text (a
        # codegen in-place decision, another realization) keeps its own
        # autotune list, the drop recorded. Each compile must emit op0
        # through the tree (Inductor's own codegen binds the same way, so a
        # fallback would pass the text checks unseen)
        from torch._inductor.graph import GraphLowering

        def compiled(make):
            orig = GraphLowering.__init__
            emitted = []
            emit = fusion._emit

            def init(self, *a, **k):
                orig(self, *a, **k)
                if make is not None:
                    self.frozen_node_configs[frozenset({"op0"})] = make()

            def record(snodes, plan, *a, **k):
                emitted.append(([s.get_name() for s in snodes], plan))
                return emit(snodes, plan, *a, **k)

            x = torch.randn(512, 1024, device=GPU_TYPE)
            torch._dynamo.reset()
            with (
                inductor_config.patch(
                    {
                        "triton.schedule_tree_fusion": True,
                        "triton.schedule_tree_mode": "replace",
                    }
                ),
                mock.patch.object(GraphLowering, "__init__", init),
                mock.patch.object(fusion, "_emit", record),
            ):
                out, codes = run_and_get_code(
                    torch.compile(lambda x: x.sum(1), fullgraph=True), x
                )
            self.assertEqual(out, x.sum(1), atol=1e-3, rtol=1e-4)
            plans = [p for names, p in emitted if names == ["op0"]]
            self.assertEqual(len(plans), 1, [n for n, _ in emitted])
            return codes[0], plans[0]

        code, _ = compiled(None)
        name = re.search(r"def (triton_\w+)\(", code).group(1)
        src = re.search(r"\'\'\'(.*?)\'\'\'", code, re.DOTALL).group(1)
        measured = fusion.kernel_text(src.replace(name, str(Placeholder.KERNEL_NAME)))
        cfg = {"XBLOCK": 2, "num_warps": 2, "num_stages": 1}
        code, plan = compiled(lambda: fusion.FrozenConfig(cfg, measured))
        self.assertIn(f"'frozen_config': {cfg!r}", code)
        self.assertEqual(plan.frozen, fusion.FrozenConfig(cfg, measured))
        self.assertIn("frozen_config", plan.src)
        code, plan = compiled(lambda: fusion.FrozenConfig(cfg, measured + "\n    pass"))
        self.assertNotIn("frozen_config", code)
        self.assertIsNone(plan.frozen)
        self.assertNotIn("frozen_config", plan.src)

    def test_arbiter_budget_is_shared_across_decisions(self):
        # one graph, two decisions drawing on one per-graph budget (the same
        # state the fusion decisions draw on): two lone softmax rows of
        # different widths, each a power of two plus one so the peel offers
        # its cut (a wider side piece is no constant: no cut). The budget counts
        # kernels compiled for timing: at 3 the first decision spends 2
        # (Inductor's kernel and the cut) and the second can time its
        # default but no candidate, so Inductor's tiling stands, named; at
        # 4 both decide
        def fn(x, y):
            return torch.softmax(x, -1), torch.softmax(y, -1)

        x = torch.randn(4096, 1025, device=GPU_TYPE)
        y = torch.randn(4096, 2049, device=GPU_TYPE)
        for budget, expect in (
            (3, "arbiter: budget of 3 kernels spent (2 used): inductor stands"),
            (4, "arbiter (lone kernel): inductor 1000.0 us, cut 1000.0 us -> inductor"),
        ):
            logged = []
            handler = logging.Handler()
            handler.emit = lambda r: logged.append(r.getMessage())  # type: ignore[method-assign]
            logger = logging.getLogger("torch._inductor.schedule_tree.fusion")
            logger.addHandler(handler)
            level = logger.level
            logger.setLevel(logging.DEBUG)
            try:
                torch._dynamo.reset()
                patch = {
                    **self.ARBITER_ON,
                    "triton.schedule_tree_arbiter_budget": budget,
                }
                with (
                    inductor_config.patch(patch),
                    mock.patch.object(
                        fusion, "_time_sequence", lambda *a, **k: (1.0, 0, False)
                    ),
                ):
                    run_and_get_code(torch.compile(fn, fullgraph=True), x, y)
            finally:
                logger.removeHandler(handler)
                logger.setLevel(level)
            lone = [
                m
                for m in logged
                if "arbiter (lone kernel)" in m or "arbiter: budget" in m
            ]
            self.assertEqual(len(lone), 2, lone)
            self.assertIn(
                "arbiter (lone kernel): inductor 1000.0 us, cut 1000.0 us -> inductor",
                lone[0],
            )
            self.assertIn(expect, lone[1])

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_sibling_tile_beside_a_loop_is_scoped(self):
        # the sink softmax forward: the 2049-wide online softmax loop and the
        # 2048-wide epilogue are nests on distinct atoms. The loop's carries
        # and the value it combines span the grid and its own tree only: a
        # tile for the epilogue is a size-1 axis of them (every r0 step once
        # did 2048x the work, 892 us -> 4.3 s on the weird catalog)
        B, H, S = 1, 2, 2048

        def fn(scores, sinks):
            x = torch.cat([scores, sinks.reshape(1, -1, 1, 1).expand(B, -1, S, 1)], -1)
            return torch.softmax(x.float(), -1)[..., :-1].to(scores.dtype)

        scores = torch.randn(B, H, S, S, device=GPU_TYPE, dtype=torch.bfloat16)
        sinks = torch.randn(H, device=GPU_TYPE, dtype=torch.bfloat16)
        cfn = self._check(fn, (scores, sinks), 1, 1, dict(rtol=1e-2, atol=1e-2))
        _, codes = run_and_get_code(cfn, scores, sinks)
        src = codes[0]
        # the invariant: the 2048-wide epilogue is one whole persistent tree
        # and no tensor spans it together with another r tree's block (the
        # 2048x blow-up spanned both). The spelling has moved twice since
        # the test was written, both on purpose: the st-weird merge made the
        # store's 2048 run the lane tree (r0_, last), so the 2049 loop became
        # r1_ with carries [XBLOCK, R1_BLOCK, 1]; the lone-kernel retile then
        # peeled the sink column and dropped the loop. When a loop is
        # spelled, its carries span its own block and are a size-1 axis of
        # the tile
        tile = re.search(r"(R\d)_BLOCK: tl\.constexpr = 2048\n", src)
        self.assertIsNotNone(tile, src[:2000])
        for lp in re.findall(r"for (r\d)_offset in tl\.range", src):
            loop = lp.upper()
            self.assertNotEqual(loop, tile.group(1))
            self.assertRegex(
                src,
                rf"tl\.full\(\[XBLOCK, (?:1, {loop}_BLOCK|{loop}_BLOCK, 1)\], float\(\"-inf\"\)",
            )
        self.assertNotIn("R1_BLOCK, R0_BLOCK]", src)
        self.assertNotIn("R0_BLOCK, R1_BLOCK]", src)

    @parametrize("op", ["softmax", "log_softmax"])
    @parametrize("width", [1024, 1000])
    @parametrize("persistent", [True, False])
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_online_softmax_all_ninf_piece(self, op, width, persistent):
        # the peel reduces the scores piece on its own and folds the sink onto
        # (max, sum). Query row 0 is fully masked: its scores piece is all
        # -inf and the row is [0, ..., 0, 1] wherever the sink is finite. The
        # persistent piece is TritonKernel's two-pass (max, then the sum of
        # exp(x - max)), whose exp(-inf - -inf) made that piece's sum NaN and
        # the whole row with it; the looped piece carries (-inf, 0) through
        # online_softmax_combine. The other non-finite classes (a -inf, +inf
        # or NaN sink, a +inf or NaN score) are NaN rows in eager too
        H, Q = 6, 64

        def fn(w, sinks, mask):
            w = w.masked_fill(mask, float("-inf"))
            x = torch.cat([w, sinks.reshape(1, -1, 1, 1).expand(1, -1, Q, 1)], -1)
            return getattr(F, op)(x.float(), -1)

        torch.manual_seed(0)
        w = (torch.randn(1, H, Q, width, device=GPU_TYPE) * 4).to(torch.bfloat16)
        w[..., 1, 5], w[..., 2, 7] = float("inf"), float("nan")
        sinks = torch.randn(H, device=GPU_TYPE).to(torch.bfloat16)
        sinks[0], sinks[1], sinks[2] = float("-inf"), float("inf"), float("nan")
        mask = torch.rand(Q, width, device=GPU_TYPE) < 0.3
        mask[0], mask[1, 5], mask[2, 7] = True, False, False
        ref = fn(w, sinks, mask)
        self.assertTrue(ref[0, 0, 0].isnan().all())
        self.assertFalse(ref[0, 3:, 0].isnan().any())
        self.assertTrue(ref[0, 3:, 1:3].isnan().all())
        self.assertFalse(ref[0, 3:, 3:].isnan().any())
        fusion.shadow_log.clear()
        with inductor_config.patch({"triton.persistent_reductions": persistent}):
            out, codes = run_and_get_code(torch.compile(fn), w, sinks, mask)
        moves = [m for r in fusion.shadow_log for m in r.moves]
        self.assertTrue(any(m.startswith("piece:") for m in moves), moves)
        kind = "persistent_reduction" if persistent else "reduction"
        self.assertEqual(codes[0].count(f"@tree_launch.{kind}("), 1)
        self.assertIn("online_softmax_combine(", codes[0])
        self.assertEqual(out.isnan(), ref.isnan())
        self.assertEqual(out, ref, rtol=1e-4, atol=1e-5)

    @parametrize("persistent", [True, False])
    @inductor_config.patch({"triton.schedule_tree_mode": "additive"})
    def test_online_softmax_all_ninf_piece_additive(self, persistent):
        # the default mode takes the same peel when the consumer drops the
        # sink column (the weird catalog's A_sink_softmax)
        H, Q, S = 4, 64, 2048

        def fn(scores, sinks):
            x = torch.cat([scores, sinks.reshape(1, -1, 1, 1).expand(1, -1, Q, 1)], -1)
            return torch.softmax(x.float(), -1)[..., :-1].to(scores.dtype)

        torch.manual_seed(0)
        scores = torch.randn(1, H, Q, S, device=GPU_TYPE, dtype=torch.bfloat16)
        scores[:, :, 0] = float("-inf")
        sinks = torch.randn(H, device=GPU_TYPE, dtype=torch.bfloat16)
        ref = fn(scores, sinks)
        self.assertEqual(ref[:, :, 0].abs().max().item(), 0.0)
        fusion.shadow_log.clear()
        with inductor_config.patch({"triton.persistent_reductions": persistent}):
            out, codes = run_and_get_code(torch.compile(fn), scores, sinks)
        moves = [m for r in fusion.shadow_log for m in r.moves]
        self.assertTrue(any(m.startswith("piece:") for m in moves), moves)
        self.assertIn("online_softmax_combine(", codes[0])
        self.assertEqual(out.isnan(), ref.isnan())
        self.assertEqual(out, ref, rtol=1e-2, atol=1e-4)

    @parametrize("op", sorted(_PIECE_REDUCTIONS))
    @parametrize("looped", [False, True])
    @parametrize("empty_piece", [False, True])
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_piece_reduction_special_values(self, op, looped, empty_piece):
        # every reduction kind over cat([masked scores, sink]) with the sink
        # peeled, the scores piece in registers and looped: the fold of the
        # sink onto the scores piece's partial sees that reduction's identity
        # (query row 0 is fully masked, head 0's sink is -inf too), a +inf
        # and a NaN on either side, and an argmax tie across the pieces.
        # empty_piece adds a zero-length piece to the cat
        H, Q = 6, 64
        width = _PIECE_LOOPED_WIDTH.get(op, 1024) if looped else 64

        def fn(w, sinks, mask):
            w = w.masked_fill(mask, float("-inf"))
            parts = [w, sinks.reshape(1, -1, 1, 1).expand(1, -1, Q, 1)]
            if empty_piece:
                parts.insert(1, w[..., :0])
            return _PIECE_REDUCTIONS[op](torch.cat(parts, -1).float())

        torch.manual_seed(0)
        w = (torch.randn(1, H, Q, width, device=GPU_TYPE) * 4).to(torch.bfloat16)
        w[..., 1, 5], w[..., 2, 7] = float("inf"), float("nan")
        sinks = torch.randn(H, device=GPU_TYPE).to(torch.bfloat16)
        sinks[0], sinks[1], sinks[2] = float("-inf"), float("inf"), float("nan")
        # row 3: the sink ties the scores' maximum
        w[0, 3:, 3] = w[0, 3:, 3].clamp(max=2.0)
        w[0, 3:, 3, 9] = 2.0
        sinks[3] = 2.0
        mask = torch.rand(Q, width, device=GPU_TYPE) < 0.3
        mask[0], mask[1, 5], mask[2, 7], mask[3, 9] = True, False, False, False
        ref = fn(w, sinks, mask)
        fusion.shadow_log.clear()
        # the width loops the piece on an H100; the config on any device
        with inductor_config.patch({"triton.persistent_reductions": not looped}):
            out, codes = run_and_get_code(torch.compile(fn), w, sinks, mask)
        moves = [m for r in fusion.shadow_log for m in r.moves]
        self.assertTrue(any(m.startswith("piece:") for m in moves), moves)
        kind = "reduction" if looped else "persistent_reduction"
        self.assertEqual(codes[0].count(f"@tree_launch.{kind}("), 1)
        self.assertEqual(out, ref, rtol=1e-4, atol=1e-5)

    def test_carry_across_a_nested_loop_declines(self):
        # visformer's channel statistics (MOD_TILING.md 5b): two reductions of
        # one channels-last tensor with different reduce sets fused into one
        # kernel, the per-channel sum over (N, H, W) and the per-(C, H, W) sum
        # over N. Where the realization loops a spatial level the second
        # member iterates but does not reduce, that member's carry across the
        # N loop has no slot for it, and the lowering emitted a broadcast of
        # an r0-spanning value into a carry without r0 (Triton: Cannot
        # broadcast ['32', '8', '1', '4', '8'] to [32, 1, 1, 4, 8]). The shape
        # declines now; whichever plan the post-pass takes, the graph compiles
        # and matches Inductor's own compile
        x = torch.randn(128, 192, 28, 28, device=GPU_TYPE, dtype=torch.bfloat16)
        x = x.to(memory_format=torch.channels_last)
        w = torch.randn(192, device=GPU_TYPE)

        def fn(x, w):
            y = x.float() * w.view(1, -1, 1, 1)
            return y.sum(dim=(0, 2, 3)), y.sum(dim=0), (y * y).sum(dim=(0, 2, 3))

        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref = torch.compile(fn, fullgraph=True)(x, w)
        torch._dynamo.reset()
        with inductor_config.patch({"triton.schedule_tree_mode": "take_all"}):
            out = torch.compile(fn, fullgraph=True)(x, w)
        self.assertEqual(out, ref, atol=1e-2, rtol=1e-4)

    def test_recompute_through_a_chunked_grid_slot(self):
        # ghostnet's channel sums (MOD_TILING.md 5b): a channels-last pointwise
        # producer that is also an output (so it is materialized), a split
        # reduction over (N, H, W) whose chunked rows fold the split pair
        # (l1, l0) into one grid index i_y, and a consumer reading the
        # producer at a channel offset, so the producer's body is recomputed
        # at the read's coordinates. Its split var's value was rebuilt from
        # the pair's slot symbols, which the Program never bound
        # (NameError('i_l0 is not defined') in Triton); an atom whose slot was
        # merged into its dim's entry is that entry's digit. Compared with
        # Inductor's own compile: y is bit-identical; z and total read y's
        # unrounded fp32 value inside the fused kernel where Inductor's
        # unfused kernels read the stored bf16 (the latitude Inductor's own
        # fusions take with emulate_precision_casts off), so z is within one
        # bf16 ulp and the channel sums within that rounding's band
        N, C, H, W = 128, 672, 14, 14
        x = torch.randn(N, C, H, W, device=GPU_TYPE, dtype=torch.bfloat16)
        x = x.to(memory_format=torch.channels_last)
        s = torch.randn(1, C, 1, 1, device=GPU_TYPE)
        b = torch.randn(1, C, 1, 1, device=GPU_TYPE, dtype=torch.bfloat16)

        def fn(x, s, b):
            y = (x * ((s + 3).clamp(0, 6) / 6).to(torch.bfloat16) + b * 0.005).to(
                torch.bfloat16
            )
            total = y.float().sum(dim=(0, 2, 3))
            z = y[:, : C // 2] + y[:, C // 2 :]
            return y, total, z

        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref = torch.compile(fn, fullgraph=True)(x, s, b)
        torch._dynamo.reset()
        with inductor_config.patch({"triton.schedule_tree_mode": "take_all"}):
            fusion.shadow_log.clear()
            out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), x, s, b)
        self.assertEqual(out[0], ref[0], atol=0, rtol=0)
        self.assertEqual(out[2], ref[2], atol=2**-5, rtol=0)
        self.assertEqual(out[1], ref[1], atol=16, rtol=5e-2)
        # the plan is the post-pass's choice (on st-weird's tip the split +
        # recompute, on the integration branch its hook may keep the pair
        # apart); whichever is taken, no slot symbol may leak into the text
        self.assertNotIn("i_l", "\n".join(codes))

    def test_text_assertions_do_not_see_the_cache_dir(self):
        from torch._inductor.runtime.cache_dir_utils import cache_dir

        x = torch.randn(64, 64, device=GPU_TYPE)
        _, raw = _run_and_get_code(torch.compile(lambda x: x + 1), x)
        self.assertIn(cache_dir(), "\n".join(raw))
        self.assertNotIn(cache_dir(), "\n".join(strip_kernel_paths(raw)))

    def test_retile_keeps_inductor_2d(self):
        # a transposed operand beside a contiguous one: Inductor's own
        # heuristic tiles it 2-D, and the retile term never runs on a 2-D
        # tiling (the controls of MOD_TILING.md)
        x = torch.randn(2048, 4096, device=GPU_TYPE, dtype=torch.bfloat16)
        w = torch.randn(4096, 2048, device=GPU_TYPE, dtype=torch.bfloat16)

        def fn(x, w):
            return x + w.t()

        with inductor_config.patch({"triton.schedule_tree_mode": "take_all"}):
            out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), x, w)
        self.assertEqual(out, fn(x, w))
        self.assertIn("size_hints={'y': 2048, 'x': 4096}", "\n".join(codes))

    def test_retile_transposed_copy_kept_1d(self):
        # a lone transposed copy Inductor keeps 1-D (triton.max_tiles=1; the
        # catalog agent's fuzz row): the 1-D load requests a sector per
        # element, the 2-D tiling coalesces it. retile priced the two the
        # same (46.6 us both) because Inductor's tiling names r0_ = 1 on a
        # pointwise kernel and that read as a tiled reduction, whose y group
        # is no lane; measured 33.0 us 1-D against 14.2 us 2-D
        x = torch.randn(1024, 4096, device=GPU_TYPE)

        def fn(x):
            return x.t().contiguous()

        with inductor_config.patch(
            {"triton.schedule_tree_mode": "take_all", "triton.max_tiles": 1}
        ):
            out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        self.assertEqual(out, fn(x))
        self.assertIn("size_hints={'y': 4096, 'x': 1024}", "\n".join(codes))
        recs = fusion.shadow_log[self._shadow_start :]
        rec = next(r for r in recs if r.status != "fallback")
        self.assertTrue(any(m.startswith("retile:") for m in rec.moves), rec.moves)

    def test_retile_keeps_inductor_tiled_reduction(self):
        # a permuted view reshaped into a reduction's rows: Inductor's view
        # lowering keeps the two digits apart and tiles y x x x r itself, and
        # the retile term never runs on a 2-D tiling. The merged-var form (T5's
        # amax_sum in the BB corpus) is seeded as a digit split and declined
        # there: a tiled reduction's configs keep YBLOCK at 1, so the outer
        # digit is no lane (MOD_TILING.md 5c)
        A, R, B = 64, 1024, 1024
        t = torch.randn(B, R, A, device=GPU_TYPE, dtype=torch.bfloat16)

        def fn(t):
            return t.permute(2, 0, 1).reshape(A * B, R).amax(-1)

        with inductor_config.patch({"triton.schedule_tree_mode": "take_all"}):
            out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), t)
        self.assertEqual(out, fn(t))
        self.assertIn("size_hints={'y': 64, 'x': 1024, 'r0_': 1024}", "\n".join(codes))

    def test_retile_lane_group_across_reduction(self):
        # T5's amax_sum (MOD_TILING.md 5c, 5d, 6): the node stores the big
        # contiguous bf16 output, so Inductor merges the pointwise dims into
        # one flat var (x 65536, r 1024) and reads the permuted fp32 operand,
        # strides (8388608, 1, 8192, 8), as 8*r + 8192*(x % 1024) + ...: its
        # stride-1 run is the size-8 head digit h and r continues it at
        # stride 8, which no y/x split of the pointwise dims coalesces. The
        # digit split seeded from the member's own terms exposes h, the lane
        # group (h, r) is tiled innermost by the generalized realizer, and the
        # roofline over the atoms takes it (648.7 -> 536.6 us on the repro)
        a = torch.randn(64, 1024, 1024, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(8, 1024, 1024, 8, device=GPU_TYPE).permute(0, 3, 1, 2)

        def fn(a, b):
            y = (a.view(8, 8, 1024, 1024) + b).to(torch.bfloat16)
            return y.view(64, 1024, 1024), y.float().amax(-1)

        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref, codes = run_and_get_code(torch.compile(fn, fullgraph=True), a, b)
        self.assertIn("size_hints={'x': 65536, 'r0_': 1024}", "\n".join(codes))
        torch._dynamo.reset()
        with inductor_config.patch({"triton.schedule_tree_mode": "take_all"}):
            fusion.shadow_log.clear()
            out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), a, b)
        self.assertEqual(out, ref)
        code = "\n".join(codes)
        self.assertIn("R0_BLOCK", code)
        # no load derives a row from the flat var any more, and the head
        # digit h is the fastest x digit (the grid in the permuted operand's
        # storage order: x % 8, then the 1024 digit, then c), so an XBLOCK
        # covers whole (h, r) runs
        self.assertNotRegex(code, r"tl\.load\([^\n]*% 1024")
        self.assertIn("x0 = (xindex % 8)", code)
        self.assertTrue(
            any("retile:lane" in (r.tree or "") for r in fusion.shadow_log),
            [r.tree for r in fusion.shadow_log],
        )

    @parametrize(
        "shape,dtype",
        [((100, 14, 7, 7), torch.bfloat16), ((129, 33, 3, 5), torch.float32)],
        name_fn=lambda shape, dtype: f"{'x'.join(map(str, shape))}_{str(dtype)[6:]}",
    )
    def test_lane_group_line_floor_is_a_power_of_two(self, shape, dtype):
        # the fuzzer's seeds 1002 / 1008 (test_schedule_tree_fuzz.py): a
        # whole-tensor amax fused with the pointwise that reads it, the lane
        # group's second atom floored to a 128-byte line from a 14- or 20-byte
        # lane run: ceil(128 / 14) = 10 and ceil(128 / 20) = 7 reached
        # Inductor's configs as XBLOCK and its check_config refused them
        # ("XBLOCK=10 ... assumes XBLOCK divides max_block"); the floor is a
        # power of two
        a = torch.randn(shape, device=GPU_TYPE, dtype=dtype)

        def fn(a):
            m = a.amax(dim=[0, 1, 2, 3], keepdim=True)
            return a * m, a - m

        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref = torch.compile(fn, fullgraph=True)(a)
        torch._dynamo.reset()
        with inductor_config.patch({"triton.schedule_tree_mode": "take_all"}):
            out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), a)
        self.assertEqual(out, ref)
        for block in re.findall(r"min_blocks': \{([^}]*)\}", "\n".join(codes)):
            for b in re.findall(r": (\d+)", block):
                self.assertEqual(int(b) & (int(b) - 1), 0, block)

    def test_lane_group_line_floor_skips_the_scalar_grid(self):
        # the fuzzer's seed 57 (and 13 more of 300): a [64, 1] fp32 pair, a
        # pad and a cast, realized on the scalar grid (no_x_dim: the x tree
        # is the program's own index, XBLOCK 1 by construction) with the lane
        # group's second atom on x: the line floor made it XBLOCK 8 and
        # Inductor's check_config asserted inside the post-pass's costing
        # ("numel == 1 => BLOCK == 1 but xnumel==1 and XBLOCK=8"); the floor
        # skips the scalar grid
        a = torch.randn(64, 1, device=GPU_TYPE)

        def fn(a):
            return torch.nn.functional.pad(a, (2, 0)), a.to(torch.float16)

    def test_collapsed_candidate_is_named_before_the_estimate(self):
        # the fuzzer's seed 107 (class 3, 15 of 600 seeds): a row mean, the
        # mean of the means (one program) and the pointwise over the whole
        # tensor; the plain fusion of all of them is one program covering
        # 25600 elements, which the occupancy guard rejected after realizing
        # and pricing it. The candidate is named a collapse before the
        # estimate, and the tree's kernels run Inductor's launches
        a0 = torch.randn(100, 256, device=GPU_TYPE, dtype=torch.bfloat16)
        a1 = torch.randn(1, 256, device=GPU_TYPE, dtype=torch.bfloat16)

        def fn(a0, a1):
            t0 = a0.float().mean(dim=1)
            t1 = a0.to(torch.float32)
            t2 = torch.where(
                a0 > 0, a0, torch.zeros((), device=a0.device, dtype=a0.dtype)
            )
            return t0, t1, t2, t0.mean(dim=0), torch.cat([a0, a1], dim=0)

        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref = torch.compile(fn, fullgraph=True)(a0, a1)
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        with inductor_config.patch({"triton.schedule_tree_mode": "take_all"}):
            with self.assertLogs("torch._inductor.schedule_tree", level="DEBUG") as cm:
                out = torch.compile(fn, fullgraph=True)(a0, a1)
        self.assertEqual(out, ref)
        self.assertTrue(
            any("collapsed: 1 programs" in m for m in cm.output),
            [m[:200] for m in cm.output if "rejected" in m][:4],
        )
        self.assertFalse(any("occupancy (1 programs" in m for m in cm.output))
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        self.assertFalse(
            [
                r.nodes
                for r in fusion.shadow_log
                if r.status == "tree_fused" and r.programs < sms
            ]
        )

    def test_transposed_pair_is_not_a_lane_group(self):
        # the fuzzer's seed 10: erf and its transposed copy, one output
        # contiguous along w and one along h, both grid atoms of the flat x.
        # The lane group (h, w) priced both as coalesced and tiled it, with w
        # the fastest digit and the transposed store a sector per element; a
        # flat x coalesces one grid atom at a time, so the group gains nothing
        # and the pair keeps Inductor's layout
        a = torch.randn(2, 100, 256, 1, device=GPU_TYPE)

        def fn(a):
            t = torch.erf(a)
            return t, t.permute([0, 3, 2, 1]).contiguous()

        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref = torch.compile(fn, fullgraph=True)(a)
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        with inductor_config.patch({"triton.schedule_tree_mode": "take_all"}):
            out = torch.compile(fn, fullgraph=True)(a)
        self.assertEqual(out, ref)
        taken = [r for r in fusion.shadow_log if r.status != "fallback"]
        self.assertFalse(
            [
                r.moves
                for r in taken
                if any(m.startswith("retile:lane") for m in r.moves)
            ],
            [(r.nodes, r.moves, r.realizer) for r in taken],
        )

    def test_hold_does_not_replicate_a_member_parallel_elsewhere(self):
        # the BB gate's maxGridSize row: a column sum of x beside a pad of x
        # along the same axis. The pad's padded view unifies its columns as
        # other atoms than the sum's, so the sum "does not iterate" the pad
        # member's atoms and the held move replicated it along them: a grid
        # of columns x padded columns (x ~ 2.6e14 on the model, over
        # maxGridSize). A member parallel over atoms outside the held ones is
        # not a replication target; no hold is proposed for the pair
        x = torch.randn(64, 1000, device=GPU_TYPE)

        def fn(x):
            return torch.nn.functional.pad(x, (0, 4)) * 2, x.sum(0)

        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref = torch.compile(fn, fullgraph=True)(x)
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        with inductor_config.patch({"triton.schedule_tree_mode": "take_all"}):
            with self.assertLogs("torch._inductor.schedule_tree", level="DEBUG") as cm:
                out = torch.compile(fn, fullgraph=True)(x)
        self.assertEqual(out, ref)
        self.assertFalse(
            [m for m in cm.output if "held:" in m],
            [m[:200] for m in cm.output if "held" in m][:4],
        )
        numel = x.numel() + 64 * 4
        self.assertFalse(
            [(r.nodes, r.programs) for r in fusion.shadow_log if r.programs > numel]
        )

    @parametrize("mode", ["additive", "take_all"])
    def test_tile_constant_store_takes_the_tile(self, mode):
        # Inductor's test_jvp_compile_backward under the tree: the jvp forward
        # leaves a scalar zero (buf4: float32[]) and a [4, 32] zero fill, and
        # the post-pass fuses them into one program whose pointwise dims are
        # tile trees under the scalar grid (dims [x[1], r1_[4], r0_[32]]). The
        # store's value is a dims-less constant, [1, 1]; the emitter activated
        # only the trees the value spans, so indexing() broadcast the address
        # to [1, 1] while it still carried r1_ and r0_'s index tensors
        # (Triton: "Cannot broadcast ... ['4', '32'], [1, 1]"). A tree the
        # store's index spans stays active whatever the value spans: the
        # pointer takes the tile and Triton broadcasts the value to it
        def jvp_fn(f, x):
            return torch.func.jvp(f, (x.clone(),), (torch.ones_like(x),))[1]

        def compute(f, x):
            first, rest = x[..., :1], x[..., 1:]
            return jvp_fn(lambda X: f(torch.cat([X, rest])), first)

        net = torch.nn.Sequential(
            torch.nn.Linear(4, 32), torch.nn.Linear(32, 32), torch.nn.Linear(32, 8)
        ).to(GPU_TYPE)
        x = torch.rand((4,), device=GPU_TYPE)
        eager_out = compute(net, x).sum()
        eager_out.backward()
        eager_grads = [p.grad.clone() for p in net.parameters() if p.grad is not None]
        net.zero_grad()
        torch._dynamo.reset()
        with inductor_config.patch({"triton.schedule_tree_mode": mode}):
            compiled_out = torch.compile(compute)(net, x).sum()
            compiled_out.backward()
        self.assertEqual(eager_out, compiled_out)
        for eg, cg in zip(
            eager_grads, [p.grad for p in net.parameters() if p.grad is not None]
        ):
            self.assertEqual(eg, cg)

    # ------------------------------------------------------------ forced spellings
    # One test per spelling the planner can emit, on a small representative
    # pair, the other candidates filtered out of propose() and the cost
    # guards lifted so the spelling is taken whenever it plans: it must
    # compile and match eager (the remote box's r0_index NameError was an
    # emitter bug on a spelling only its decision took).

    def _forced(self, fn, args, keep, want, mode="take_all", patch=None, tol=None):
        orig = fusion.propose

        def only(members):
            cands = [c for c in orig(members) if keep(c)]
            return cands

        ref = fn(*args)
        with unittest.mock.patch.object(fusion, "propose", only):
            out, names, fused, declined = self._decision(
                fn,
                args,
                mode,
                attrs={"GUARDS": (), "MARGIN": 0.0},
                patch=patch,
            )
        moves = [m for r in fused for m in r.moves]
        taken = bool(fused) if want == "" else any(m.startswith(want) for m in moves)
        self.assertTrue(
            taken, (want, [(r.nodes, r.moves, r.realizer) for r in fused], declined[:3])
        )
        self._close(out, ref, tol or dict(rtol=1e-2, atol=1e-2))
        return fused

    def test_forced_plain_fuse(self):
        # a realized producer read through a broadcast (Inductor keeps the
        # pair apart: "memory deps did not match"; bucketize is realized so a
        # broadcast consumer does not recompute it): the tree's plain fusion,
        # the search once per element and the store broadcast in-kernel
        def fn(inp, bounds):
            return (
                torch.bucketize(inp, bounds)
                .unsqueeze(-1)
                .expand(-1, -1, 64)
                .contiguous()
            )

        inp = torch.rand(64, 64, device=GPU_TYPE) * 2 - 1
        bounds = torch.tensor([-0.9, -0.8, 0.1, 0.2, 0.5, 0.9], device=GPU_TYPE)
        fused = self._forced(
            fn,
            (inp, bounds),
            lambda c: c.kind == "fuse",
            "",
            mode="additive",
            tol=dict(rtol=0.0, atol=0.0),
        )
        self.assertTrue(fused, "no plain fusion taken")
        self.assertTrue(
            all(
                not m.startswith(("grid_reduce:", "held:", "split:", "blocked:"))
                for r in fused
                for m in r.moves
            ),
            [r.moves for r in fused],
        )

    def test_forced_grid_reduce_chunked(self):
        # the mix-order pair, the chunked (persistent) construction
        def fn(x):
            return x.sum(dim=1), x.sum(dim=0)

        x = torch.randn(4096, 512, device=GPU_TYPE)
        self._forced(
            fn,
            (x,),
            lambda c: c.kind == "grid_reduce" and c.chunked is not None,
            "blocked:",
        )

    def test_forced_grid_reduce_split(self):
        # the same pair, the split (looped) construction with the workspace
        # store; the planner's own mix-order hook out of the way so the pair
        # reaches the post-pass, and enough rows for the split's programs
        def fn(x):
            return x.sum(dim=1), x.sum(dim=0)

        x = torch.randn(32768, 64, device=GPU_TYPE)
        # Inductor's own split reductions off: with them the split candidate
        # is realized as the node form (test_forced_grid_reduce_node_form)
        self._forced(
            fn,
            (x,),
            lambda c: c.kind == "grid_reduce" and c.split is not None,
            "split:",
            patch={"triton.mix_order_reduction": False, "split_reductions": False},
        )

    def test_forced_grid_reduce_node_form(self):
        # the split form under Inductor's own split reductions: the node form
        def fn(x):
            return x.sum(dim=1), x.sum(dim=0)

        x = torch.randn(32768, 64, device=GPU_TYPE)
        fused = self._forced(
            fn,
            (x,),
            lambda c: c.kind == "grid_reduce" and c.split is not None,
            "blocked:",
            patch={"split_reductions": True, "triton.mix_order_reduction": False},
        )
        self.assertTrue(
            any("'chunk': 'node'" in (r.tree or "") for r in fused),
            [r.tree for r in fused],
        )

    def _split_pinned(self, fn, args, configs=None, patch=None, code=None):
        """`fn` with only the split grid_reduce proposed and taken, every buffer
        the wrapper allocates NaN-filled (a partial slot no program writes shows
        in the result); `configs` replaces the kernel's emitted list. Returns the
        output and the list of the kernel that stores a partial per program
        (None: the plan was declined); the generated module is appended to
        `code`."""
        from torch._inductor.schedule_tree import triton_emit

        guards = torch._C._dynamo.guards
        alloc = getattr(guards, f"_empty_strided_{GPU_TYPE}")
        lists, propose = triton_emit.config_lists, fusion.propose

        def poisoned(*a):
            t = alloc(*a)
            return t.fill_(math.nan) if t.is_floating_point() else t

        def split(members):
            cands = propose(members)
            return [c for c in cands if c.kind == "grid_reduce" and c.split is not None]

        def listed(real, *a):
            own, theirs, emitted = lists(real, *a)
            pinned = triton_emit.block_pins(real.grid, real.looped)
            return own, theirs, configs if configs and pinned else emitted

        mode = {"triton.schedule_tree_mode": "take_all", **(patch or {})}
        torch._dynamo.reset()
        with (
            inductor_config.patch(mode),
            mock.patch.multiple(cost, GUARDS=(), MARGIN=0.0),
            mock.patch.object(fusion, "propose", split),
            mock.patch.object(triton_emit, "config_lists", listed),
            mock.patch.object(guards, f"_empty_strided_{GPU_TYPE}", poisoned),
        ):
            out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        if code is not None:
            code.append(codes[0])
        if "ws_ptr + (tl.program_id(0)" not in codes[0]:
            return out, None
        (emitted,) = re.findall(r"^ *configs=(\[.*\]),$", codes[0], re.MULTILINE)
        return out, ast.literal_eval(emitted)

    def test_split_member_store_follows_its_readers(self):
        # the absorbed sum's per-row value is a buffer of one of the kernel's
        # own ops: dropped when the partial is its one reader, stored when it
        # is also a graph output (can_buffer_be_removed_through_fusion)
        def dropped(x, w):
            r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
            return r, (x * r * w).sum()

        def kept(x, w):
            r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
            s = (x * r * w).sum(-1)
            return r, s, s.sum()

        x = torch.rand(30000, 512, device=GPU_TYPE) + 0.5
        args = (x, torch.rand(512, device=GPU_TYPE))
        for fn, stores in ((dropped, 2), (kept, 3)):
            code: list[str] = []
            out, emitted = self._split_pinned(fn, args, code=code)
            self.assertTrue(emitted)
            self._close(out, fn(*args), dict(rtol=1e-3, atol=1e-3))
            self.assertEqual(code[0].count("tl.store("), stores, code[0])

    @parametrize("fixture", ["column_sum", "rms_sum"])
    def test_split_block_pin_every_config(self, fixture):
        # the split's kernel stores one partial per program and the wrapper
        # sums ceil(rows / chunk) slots: right at XBLOCK == chunk only. Every
        # config of the emitted list is run alone (the autotuner's pick hides
        # the others), then coordinate descent from the list
        from torch._inductor.schedule_tree import triton_emit

        if fixture == "column_sum":
            fn = lambda x: (x.sum(dim=1), x.sum(dim=0))  # noqa: E731
            args = (torch.randn(30001, 64, device=GPU_TYPE),)
            patch = {"triton.mix_order_reduction": False, "split_reductions": False}
        else:
            # core row mean_sum_60b7c9e320b2: Inductor's generator on the rows'
            # extent listed XBLOCK 64 over a chunk of 16
            fn = rms_sum
            args = (
                torch.rand(30000, 512, device=GPU_TYPE) + 0.5,
                torch.rand(512, device=GPU_TYPE),
            )
            patch = {}
        ref, tol = fn(*args), dict(rtol=1e-3, atol=1e-3)
        out, emitted = self._split_pinned(fn, args, patch=patch)
        self.assertTrue(emitted)
        self._close(out, ref, tol)
        for c in emitted:
            out, only = self._split_pinned(fn, args, [c], patch)
            self.assertEqual(only, [c])
            self._close(out, ref, tol)
        cd = {**patch, "coordinate_descent_tuning": True}
        out, tuned = self._split_pinned(fn, args, patch=cd)
        self.assertEqual(tuned, emitted)
        self._close(out, ref, tol)
        # a block of two chunks: the emit-time check raises under strict and
        # otherwise turns the plan into an internal decline (Inductor's kernels run) ...
        wide = {**emitted[0], "XBLOCK": 2 * emitted[0]["XBLOCK"]}
        with self.assertRaisesRegex(Exception, "pinned to its chunk"):
            self._split_pinned(fn, args, [wide], patch)
        lax = {**patch, "triton.schedule_tree_strict": False}
        with self._declines() as whys:
            out, declined = self._split_pinned(fn, args, [wide], lax)
        self.assertIsNone(declined)
        self.assertTrue(any("pinned to its chunk" in w for w in whys), whys)
        self._close(out, ref, tol)
        # ... and the control: without the check every other slot is unwritten
        with mock.patch.object(triton_emit, "check_block_pins", lambda *a: None):
            out, ran = self._split_pinned(fn, args, [wide], patch)
        self.assertEqual(ran, [wide])
        outs = out if isinstance(out, tuple) else (out,)
        self.assertTrue(any(o.isnan().any() for o in outs))

    def _lanes_row(self, row):
        """Core rows mean_sum_60b7c9e320b2 ("rms") and
        var_mean_sum_53c829d32b0c ("var", bf16 in) at test size: a per-row
        reduction, a pointwise on its result and a sum over everything."""
        if row == "rms":

            def fn(x, w):
                r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
                return r, (x * r * w).sum()

            x = torch.rand(30000, 512, device=GPU_TYPE) + 0.5
        else:

            def fn(x, w):
                xf = x.float()
                var, mean = torch.var_mean(xf, dim=-1, keepdim=True, correction=0)
                r = torch.rsqrt(var + 1e-6)
                return mean, r, ((xf - mean) * r * w).sum()

            x = (torch.rand(60000, 512, device=GPU_TYPE) + 0.5).to(torch.bfloat16)
        return fn, (x, torch.rand(512, device=GPU_TYPE) + 0.5)

    @contextlib.contextmanager
    def _lanes_only(self, configs=None, patch=None, seen=None, x_kept=True, fuse=False):
        """Only grid_reduce's lanes form is proposed and taken (one partial
        per grid element, summed by the wrapper), in its x-kept form unless
        `x_kept` is False, every buffer the wrapper
        allocates NaN-filled; `configs` replaces the kernel's emitted list.
        `seen` gets what the autotuner timed, as (config, time, GPU IR), and
        the config it launched. `fuse`: the plain fuse instead, the decision
        shown only its scalar or its x-kept form."""
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
        from torch._inductor.schedule_tree import triton_emit

        guards = torch._C._dynamo.guards
        alloc = getattr(guards, f"_empty_strided_{GPU_TYPE}")
        lists, propose, select = triton_emit.config_lists, fusion.propose, fusion.select
        bench, launch = CachingAutotuner.benchmark_all_configs, CachingAutotuner.run
        seen = {} if seen is None else seen

        def poisoned(*a):
            t = alloc(*a)
            return t.fill_(math.nan) if t.is_floating_point() else t

        def lanes(members):
            if fuse:
                return [c for c in propose(members) if c.kind == "fuse"]
            cands = [c for c in propose(members) if c.kind == "grid_reduce"]
            cands = [c for c in cands if c.split is None and c.chunked is None]
            return [c for c in cands if c.x_kept == x_kept]

        def forms(scheduler, base, realized, *a, **kw):
            realized = [r for r in realized if r[0].x_kept == x_kept]
            return select(scheduler, base, realized, *a, **kw)

        def listed(real, *a):
            own, theirs, emitted = lists(real, *a)
            return own, theirs, configs or emitted

        def flat(c):
            return {**c.kwargs, "num_warps": c.num_warps, "num_stages": c.num_stages}

        def timed(tuner, *a, **kw):
            res = bench(tuner, *a, **kw)
            ir = {str(r.config): r.kernel.asm["ttgir"] for r in tuner.compile_results}
            seen["timed"] = [
                (flat(k.config), t, ir[str(k.config)]) for k, t in res.items()
            ]
            return res

        def launched(tuner, *a, **kw):
            res = launch(tuner, *a, **kw)
            seen["launched"] = flat(tuner.launchers[0].config)
            return res

        # Triton's own compile result, in this process, keeps the GPU IR
        mode = {
            "triton.schedule_tree_mode": "take_all",
            "use_static_cuda_launcher": False,
            "compile_threads": 1,
            **(patch or {}),
        }
        with (
            inductor_config.patch(mode),
            mock.patch.multiple(cost, GUARDS=(), MARGIN=0.0),
            mock.patch.object(fusion, "propose", lanes),
            mock.patch.object(fusion, "select", forms),
            mock.patch.object(triton_emit, "config_lists", listed),
            mock.patch.object(guards, f"_empty_strided_{GPU_TYPE}", poisoned),
            mock.patch.object(CachingAutotuner, "benchmark_all_configs", timed),
            mock.patch.object(CachingAutotuner, "run", launched),
        ):
            yield

    def _lanes_list(self, code):
        """The emitted list of the one kernel of `code`, which stores a
        partial per x lane."""
        self.assertEqual(code.count("def triton_"), 1)
        self.assertIn("tl.store(ws_ptr + (", code)
        self.assertIn("'no_x_dim': False", code)
        (emitted,) = re.findall(r"^ *configs=(\[.*\]),$", code, re.MULTILINE)
        return ast.literal_eval(emitted)

    @parametrize("row", ["rms", "var"])
    def test_grid_reduced_member_keeps_x(self, row):
        # the x-kept form of the lanes candidate: x stays a tensor axis under
        # a member reduced across the programs, so XBLOCK is the config
        # list's and coordinate descent can move it (the default form's
        # program is one row and its list is two warp counts at XBLOCK 1).
        # Every listed config alone, a block the list does not name, then
        # coordinate descent
        fn, args = self._lanes_row(row)
        ref, tol = fn(*args), dict(rtol=1e-3, atol=1e-3)

        def run(configs=None, cd=False):
            torch._dynamo.reset()
            with self._lanes_only(configs, {"coordinate_descent_tuning": cd}):
                out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
            self._close(out, ref, tol)
            return codes[0], self._lanes_list(codes[0])

        code, emitted = run()
        self.assertIn("@tree_launch.persistent_reduction", code)
        self.assertGreater(len(OrderedSet(c["XBLOCK"] for c in emitted)), 1)
        self.assertLessEqual(
            max(c["XBLOCK"] for c in emitted) * 512, configs.MAX_PROGRAM_ELEMS
        )
        for c in [*emitted, {"XBLOCK": 64, "num_warps": 8, "num_stages": 1}]:
            self.assertEqual(run([c])[1], [c])
        run(cd=True)

    @parametrize("row", ["rms", "var"])
    def test_grid_reduced_default_entry(self, row):
        # LOAD-BEARING DEFAULT ENTRY: {XBLOCK 2, 1 warp} is the fastest listed
        # config of the x-kept lanes kernel on B200 (the two wider entries
        # are 1.5x to 2.2x slower on mean_sum_60b7c9e320b2 there). It is not
        # the generator's: default_list appends Inductor's persistent-reduction
        # pick for these hints after the primary and its warps variant, so it
        # is third; the generator's entries at one warp follow it
        # (config_lists). It has to survive the floors, the pin filter and the
        # dedup, nothing may freeze the kernel to another entry, the default
        # autotune has to time it, and what launches is the fastest timed
        fn, args = self._lanes_row(row)
        seen: dict = {}
        torch._dynamo.reset()
        with self._lanes_only(seen=seen):
            out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        self._close(out, fn(*args), dict(rtol=1e-3, atol=1e-3))
        emitted = self._lanes_list(codes[0])
        self.assertEqual(emitted[2], {"XBLOCK": 2, "num_warps": 1, "num_stages": 1})
        self.assertEqual(emitted[3:], [{**emitted[0], "num_warps": 1}])
        self.assertNotIn("frozen_config", codes[0])
        self.assertEqual([c for c, _, _ in seen["timed"]], emitted)
        self.assertEqual(seen["launched"], min(seen["timed"], key=lambda e: e[1])[0])
        # the kept form's known failure (census MBL_ce: a value widened along
        # the row and then moved between layouts goes through shared memory,
        # 2048 stores per program) is in none of the listed configs
        for c, _, ttgir in seen["timed"]:
            self.assertEqual(widened_layout_conversions(ttgir), [], c)
        mbl_ce = """
%tmp49_53 = tt.broadcast %tmp49 : tensor<1x1x1x1xf32, #blocked1> -> tensor<1x1x1x2048xf32, #blocked1> loc(#loc119)
%tmp49_54 = ttg.convert_layout %tmp49_53 : tensor<1x1x1x2048xf32, #blocked1> -> tensor<1x1x1x2048xf32, #blocked> loc(#loc119)
"""
        self.assertEqual(widened_layout_conversions(mbl_ce), [(1, 2048)])

    @unittest.mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    def test_atom_loop_form(self):
        # ST_ATOM_LOOP=<bound>[:<step>] walks a small level that is not a
        # power of two in steps instead of padding its tile: 12 reduced and
        # stored along (3 trips of 4 lanes, or the step asked for, the last
        # trip masked where it does not divide 12) and 3 stored along. Unset,
        # above the bound, or at a step no smaller than the extent, the
        # kernel is the padded persistent one
        def reduced(x):
            s = x.sum(-1)
            return s * 2, s.amax(-1)

        def stored(x, w):
            y = x.sin()
            return y, y[:, None, :] * w

        x = torch.randn(1024, 12, 64, device=GPU_TYPE)
        y = torch.randn(4096, 64, device=GPU_TYPE)
        w = torch.randn(4096, 3, 64, device=GPU_TYPE)
        cases = [
            (reduced, (x,), "", "pad", 16, 1, 0.75),
            (reduced, (x,), "26", "loop", 4, 3, 1.0),
            (reduced, (x,), "26:1", "loop", 1, 12, 1.0),
            (reduced, (x,), "26:8", "loop", 8, 2, 0.75),
            (reduced, (x,), "26:16", "pad", 16, 1, 0.75),
            (reduced, (x,), "8", "pad", 16, 1, 0.75),
            (stored, (y, w), "", "pad", 4, 1, 0.75),
            (stored, (y, w), "26", "loop", 1, 3, 1.0),
            (stored, (y, w), "26:2", "loop", 2, 2, 0.75),
        ]
        for fn, args, spec, form, lanes, trips, useful in cases:
            torch._dynamo.reset()
            with mock.patch.dict(os.environ, {"ST_ATOM_LOOP": spec}):
                self._check(fn, args, 1, 1)
            (rec,) = [r for r in fusion.shadow_log if r.atoms]
            (atom,) = rec.atoms
            got = (atom["form"], atom["lanes"], atom["trips"], atom["useful"])
            self.assertEqual(got, (form, lanes, trips, useful), spec)
            self.assertEqual(atom["carried"], form == "loop" and fn is reduced)
            self.assertEqual(rec.fingerprint["persistent"], form == "pad", spec)
            walked = [m for m in rec.moves if m.startswith("atom_loop:")]
            self.assertEqual(len(walked), form == "loop", rec.moves)

    @unittest.mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    def test_atom_loop_order(self):
        # ST_ATOM_LOOP=<bound>:<step>:<order> places the level the form walks
        # outside or inside a member's own loops: 12 heads reduce 64 columns
        # of a stored mask and scale them. In the tree's order the 12 is
        # inside the reduced level and stays a padded tile; outside, one walk
        # holds the reduce and its consumer and each trip reduces its own
        # lanes; inside moves only the consumer's nest (the tile stays)
        def heads(x, t):
            m = t.sin()
            s = (x * m[:, None, :]).sum(-1)
            return m, x * s[..., None]

        x = torch.randn(4096, 12, 64, device=GPU_TYPE)
        t = torch.randn(4096, 64, device=GPU_TYPE)
        cases = [
            ("26", [], "pad", 16),
            ("26::outer", ["atom_order:op1.{l2}:outer"], "loop", 4),
            ("26:2:outer", ["atom_order:op1.{l2}:outer"], "loop", 2),
            ("26::inner", ["atom_order:op2.{l2}:inner"], "pad", 16),
        ]
        for spec, placed, form, lanes in cases:
            torch._dynamo.reset()
            with mock.patch.dict(os.environ, {"ST_ATOM_LOOP": spec}):
                self._check(heads, (x, t), 1, 1)
            (rec,) = [r for r in fusion.shadow_log if r.atoms]
            order = [m for m in rec.moves if m.startswith("atom_order:")]
            self.assertEqual(order, placed, spec)
            (atom,) = rec.atoms
            self.assertEqual((atom["form"], atom["lanes"]), (form, lanes), spec)
            self.assertFalse(atom["carried"])
            walked = [m for m in rec.moves if m.startswith("atom_loop:")]
            self.assertEqual(len(walked), form == "loop", rec.moves)

    @parametrize("row", ["rms", "var"])
    def test_grid_reduced_x_kept_is_a_second_form(self, row):
        # x kept is a second form of a chunkless grid_reduce candidate, not
        # the realization's rule: proposed beside the default form (no x: a
        # program is one row) with or without the arbiter, and declined where
        # the default form keeps x itself
        fn, args = self._lanes_row(row)
        realize, propose = fusion.realize_or_decline, fusion.propose
        seen, scored = [], []

        def realized(scheduler, snodes, cand=None):
            rz, why = realize(scheduler, snodes, cand)
            if cand is not None:
                seen.append((str(cand), cand.x_kept, rz is not None, str(why)))
            return rz, why

        def measured(scheduler, snodes, base, renames, pending, sides, ranked, *a):
            scored.append([str(s[0]) for s in ranked])
            return None, fusion.Decline("not measured here", "policy")

        def chunked(members):
            cands = [c for c in propose(members) if c.chunked is not None]
            return [dataclasses.replace(c, x_kept=True) for c in cands]

        def run(arbiter, **patches):
            del seen[:], scored[:]
            torch._dynamo.reset()
            mode = {
                "triton.schedule_tree_mode": "take_all",
                "triton.schedule_tree_arbiter": arbiter,
            }
            patches = dict(realize_or_decline=realized, _arbitrated=measured, **patches)
            with inductor_config.patch(mode), mock.patch.multiple(fusion, **patches):
                out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
            self._close(out, fn(*args), dict(rtol=1e-3, atol=1e-3))
            return codes[0]

        run(False)
        self.assertTrue([n for n, kept, ok, _ in seen if kept and ok])
        run(True)
        (ranked,) = scored
        kept = [n for n, x, ok, _ in seen if x and ok]
        self.assertTrue(kept)
        for n in kept:
            self.assertIn("(lanes, x kept)", n)
            self.assertIn(n, ranked)
            self.assertIn(n.replace(", x kept", ""), ranked)
        code = run(False, propose=chunked)
        self.assertTrue(seen)
        for _, _, ok, why in seen:
            self.assertFalse(ok)
            # the chunked-rows rule may decline before the x-kept rule is asked
            self.assertRegex(
                why, "chunked rows: not the mix-order|x kept: not a scalar grid"
            )
        self.assertNotIn("ws_ptr", code)
        torch._dynamo.reset()
        with self._lanes_only(x_kept=False):
            _, codes = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        self.assertIn("'no_x_dim': True", codes[0])
        self.assertIn("tl.store(ws_ptr + (", codes[0])

    def _norm_copy(self, rows, dtype=torch.float32):
        """A row norm and a pointwise on half of its columns (the indexer's
        LayerNorm + copy): fused, one grid atom under a tile, no member
        reduced across the grid."""

        def fn(x, w, b):
            k = F.layer_norm(x.float(), (128,), w, b, 1e-6).to(x.dtype)
            return k, k[:, 64:] * 2.0

        x = torch.randn(rows, 128, device=GPU_TYPE, dtype=dtype)
        return fn, (x, *(torch.randn(128, device=GPU_TYPE) for _ in range(2)))

    def _fused_list(self, code, x_kept):
        """The emitted list of the one kernel of `code`, in the asked form:
        the x-kept text takes XBLOCK as a parameter (the launcher refuses a
        block above 1 otherwise) and holds x as the leading tensor dim."""
        self.assertEqual(code.count("def triton_"), 1)
        self.assertIn(f"'no_x_dim': {not x_kept}", code)
        (params,) = re.findall(r"^def triton_\w+\((.*)\):$", code, re.MULTILINE)
        self.assertEqual("XBLOCK : tl.constexpr" in params, x_kept)
        self.assertEqual("tl.arange(0, XBLOCK)[:, None, None]" in code, x_kept)
        (emitted,) = re.findall(r"^ *configs=(\[.*\]),$", code, re.MULTILINE)
        return ast.literal_eval(emitted)

    def test_fuse_x_kept_is_a_second_form(self):
        # x kept beside a plain fuse the default realization built one row a
        # program, no member reduced across the grid: both forms realize and
        # reach the decision, the price ranks them (either first under a
        # controlled price), each lowers alone, and a fuse whose default form
        # keeps x gets no second form
        fn, args = self._norm_copy(4096)
        realize, select, decide = (
            fusion.realize_or_decline,
            fusion.select,
            cost.fusion_decision,
        )
        seen, ranked = [], []

        def realized(scheduler, snodes, cand=None, **kw):
            rz, why = realize(scheduler, snodes, cand, **kw)
            if cand is not None and rz is not None:
                reduced = any(m.grid_reduced for m in rz.members)
                seen.append((str(cand), rz.real.inductor.no_x_dim, reduced))
            return rz, why

        def selected(*a, **kw):
            scored, text = select(*a, **kw)
            ranked.append([str(s.cand) for s in scored])
            return scored, text

        def priced(bonus):
            def decision(base, kc, dev):
                d = decide(base, kc, dev)
                kept = "x kept" in kc.name
                return dataclasses.replace(d, saved=d.saved + bonus) if kept else d

            return decision

        def run(fn, args, bonus=0.0):
            del seen[:], ranked[:]
            torch._dynamo.reset()
            with (
                inductor_config.patch({"triton.schedule_tree_mode": "take_all"}),
                mock.patch.multiple(
                    fusion, realize_or_decline=realized, select=selected
                ),
                mock.patch.object(cost, "fusion_decision", priced(bonus)),
            ):
                out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
            self._close(out, fn(*args), dict(rtol=1e-3, atol=1e-3))
            return codes[0]

        both = [("fuse", True, False), ("fuse (x kept)", False, False)]
        self._fused_list(run(fn, args, 1e12), True)
        self.assertEqual(seen, both)
        self.assertEqual(ranked, [["fuse (x kept)", "fuse"]])
        self._fused_list(run(fn, args, -1e12), False)
        self.assertEqual(seen, both)
        self.assertEqual(ranked, [["fuse"]])
        for x_kept in (False, True):
            torch._dynamo.reset()
            with self._lanes_only(x_kept=x_kept, fuse=True):
                out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
            self._close(out, fn(*args), dict(rtol=1e-3, atol=1e-3))
            blocks = OrderedSet(c["XBLOCK"] for c in self._fused_list(codes[0], x_kept))
            self.assertEqual(max(blocks) > 1, x_kept)

        def pointwise(x, w, b):
            return x + w, (x + w) * b

        run(pointwise, args)
        self.assertNotIn("x kept", str(seen))

    @parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_fuse_x_kept_launches_every_block(self, dtype):
        # the x-kept form of a plain fuse at every listed config alone and at
        # a block the list does not name, the launched config read back from
        # the tuner (a refused text falls back to the planner off: two
        # kernels), on a row count no block divides and one below the block;
        # one row is no grid atom, so there is no x to keep and no second form
        tol = (
            dict(rtol=2e-2, atol=2e-2)
            if dtype is torch.bfloat16
            else dict(rtol=1e-3, atol=1e-3)
        )

        def run(rows, configs=None):
            fn, args = self._norm_copy(rows, dtype)
            seen = {}
            torch._dynamo.reset()
            with self._lanes_only(configs, seen=seen, fuse=True):
                out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
            self._close(out, fn(*args), tol)
            if configs:
                self.assertEqual(seen["launched"], configs[0])
            return self._fused_list(codes[0], True), codes[0]

        emitted, _ = run(4099)
        self.assertGreater(len(OrderedSet(c["XBLOCK"] for c in emitted)), 1)
        for c in [*emitted, {"XBLOCK": 64, "num_warps": 8, "num_stages": 1}]:
            listed, code = run(4099, [c])
            self.assertEqual(listed, [c])
            # every row-dependent load and store is under the x tail mask
            self.assertIn("xmask = xindex < xnumel", code)
            rows = [ln for ln in code.splitlines() if "*x0)" in ln and "tl." in ln]
            self.assertEqual(len(rows), 4)
            for ln in rows:
                self.assertIn("xmask", ln)
        run(5, [{"XBLOCK": 8, "num_warps": 2, "num_stages": 1}])
        fn, args = self._norm_copy(1, dtype)
        torch._dynamo.reset()
        with self._lanes_only(fuse=True):
            out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        self._close(out, fn(*args), tol)
        self.assertEqual(codes[0].count("def triton_"), 2)

    def test_fuse_x_kept_dynamic_rows(self):
        # symbolic rows through one compiled graph of the x-kept plain fuse
        # at a block above 1: fewer rows than the block and a prime count, the
        # runtime xnumel kept, the same guard set as with the tree off
        fn, (x, w, b) = self._norm_copy(4096)
        tol = dict(rtol=1e-3, atol=1e-3)
        captured = []
        orig = GraphLowering.codegen

        def codegen(self_, *a, **kw):
            res = orig(self_, *a, **kw)
            captured.append(
                sorted(str(g.expr) for g in self_.sizevars.shape_env.guards)
            )
            return res

        def run(configs=None, patch=None, sizes=(7, 3, 2, 3989)):
            full = x.clone()
            torch._dynamo.mark_dynamic(full, 0)
            torch._dynamo.reset()
            with self._lanes_only(configs, patch, fuse=True):
                cfn = torch.compile(fn, fullgraph=True)
                out, codes = run_and_get_code(cfn, full, w, b)
                self._close(out, fn(x, w, b), tol)
                graphs = counters["stats"]["unique_graphs"]
                for rows in sizes:
                    part = x[:rows].contiguous()
                    self._close(cfn(part, w, b), fn(part, w, b), tol)
                self.assertEqual(counters["stats"]["unique_graphs"], graphs)
            return codes[0]

        with mock.patch.object(GraphLowering, "codegen", codegen):
            run(patch={"triton.schedule_tree_fusion": False}, sizes=())
            code = run([{"XBLOCK": 8, "num_warps": 2, "num_stages": 1}])
        self.assertEqual(captured[0], captured[1])
        self._fused_list(code, True)
        self.assertNotRegex(code, r"\n    xnumel = ")
        self.assertIn("xmask = xindex < xnumel", code)

    def test_grid_reduced_keeps_x_dynamic_rows(self):
        # symbolic rows through one compiled graph at every listed config and
        # a block the list does not name: fewer rows than XBLOCK and a prime
        # count (the x lanes past the grid are masked before the partial is
        # stored; an unmasked one is a NaN in the sum), then one row, which
        # dynamo compiles again with or without the tree. Same guard set as
        # with the tree off; control: a guard planted in the list hook shows
        from torch._dynamo.utils import counters
        from torch._inductor.graph import GraphLowering
        from torch._inductor.schedule_tree import triton_emit

        fn, (x, w) = self._lanes_row("rms")
        tol = dict(rtol=1e-3, atol=1e-3)
        captured = []
        orig = GraphLowering.codegen

        def codegen(self_, *a, **kw):
            res = orig(self_, *a, **kw)
            captured.append(
                sorted(str(g.expr) for g in self_.sizevars.shape_env.guards)
            )
            return res

        def run(configs=None, patch=None, sizes=(7, 3, 2, 29989)):
            full = x.clone()
            torch._dynamo.mark_dynamic(full, 0)
            torch._dynamo.reset()
            with self._lanes_only(configs, patch):
                cfn = torch.compile(fn, fullgraph=True)
                out, codes = run_and_get_code(cfn, full, w)
                self._close(out, fn(x, w), tol)
                graphs = counters["stats"]["unique_graphs"]
                for rows in sizes:
                    part = x[:rows].contiguous()
                    self._close(cfn(part, w), fn(part, w), tol)
                self.assertEqual(counters["stats"]["unique_graphs"], graphs)
                if sizes:
                    self._close(cfn(x[:1].contiguous(), w), fn(x[:1], w), tol)
            return codes[0]

        with mock.patch.object(GraphLowering, "codegen", codegen):
            run(patch={"triton.schedule_tree_fusion": False}, sizes=())
            emitted = self._lanes_list(run(sizes=()))
            self.assertEqual(captured[0], captured[1])
            real = triton_emit.config_lists

            def guarded(*a):
                sv = V.graph.sizevars
                syms = [s for s in sv.shape_env.var_to_val if str(s).startswith("s")]
                sv.evaluate_expr(sympy.Ge(syms[0], 12345))
                return real(*a)

            with mock.patch.object(triton_emit, "config_lists", guarded):
                run(sizes=())
            self.assertNotEqual(captured[1], captured[2])
        self.assertGreater(len(OrderedSet(c["XBLOCK"] for c in emitted)), 1)
        for c in [*emitted, {"XBLOCK": 64, "num_warps": 8, "num_stages": 1}]:
            self.assertEqual(self._lanes_list(run([c])), [c])
        self._lanes_list(run(patch={"coordinate_descent_tuning": True}))

    def test_forced_held(self):
        # a whole-tensor amax replicated into the cast it scales: the held move
        def fn(x):
            s = x.float().abs().amax() / 448.0
            return (x.float() / s).to(torch.float8_e4m3fn), s

        x = torch.randn(1024, 4096, device=GPU_TYPE, dtype=torch.bfloat16)
        self._forced(
            fn, (x,), lambda c: c.kind == "held", "held:", tol=dict(rtol=0.0, atol=0.0)
        )

    def test_forced_peel(self):
        # the 1025-wide softmax row (a lone kernel): the peel cuts it at 1024
        # + 1; the cut is the arbiter's to take, its replay timing made to win
        def fn(x):
            return torch.softmax(x, -1)

        x = torch.randn(4096, 1025, device=GPU_TYPE)
        ref = fn(x)
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        timer = self._lone_timer(lambda src: "persistent_reduction(" in src)
        with (
            inductor_config.patch(
                {"triton.schedule_tree_mode": "take_all", **self.ARBITER_ON}
            ),
            mock.patch.object(fusion, "_time_sequence", timer),
        ):
            out = torch.compile(fn)(x)
        recs = [r for r in fusion.shadow_log if r.status != "fallback"]
        moves = [m for r in recs for m in r.moves]
        self.assertTrue(
            any(m.startswith("piece:") for m in moves),
            [(r.status, r.moves, r.why) for r in fusion.shadow_log],
        )
        self._close(out, ref, dict(rtol=1e-2, atol=1e-2))

    def test_forced_retile(self):
        # the lone kernel's retile through the digit split: T5's amax_sum (the
        # lane group (h, r) tiled innermost); a transposed copy Inductor holds
        # 1-D (triton.max_tiles 1) does not re-tile today: retile() prices
        # its 1-D and 2-D the same (46.6 us modeled both) although the 1-D
        # load is a sector per element, a model finding kept out of this test
        a = torch.randn(64, 1024, 1024, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(8, 1024, 1024, 8, device=GPU_TYPE).permute(0, 3, 1, 2)

        def fn(a, b):
            y = (a.view(8, 8, 1024, 1024) + b).to(torch.bfloat16)
            return y.view(64, 1024, 1024), y.float().amax(-1)

        # the reference is Inductor's own compile: the fused kernel reads the
        # unrounded fp32 sum of a + b where Inductor's second kernel re-reads
        # the bf16 (its own latitude, a one-ulp class)
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref = torch.compile(fn, fullgraph=True)(a, b)
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        with inductor_config.patch({"triton.schedule_tree_mode": "take_all"}):
            out = torch.compile(fn, fullgraph=True)(a, b)
        moves = [
            m for r in fusion.shadow_log if r.status != "fallback" for m in r.moves
        ]
        self.assertTrue(
            any(m.startswith("retile:") for m in moves),
            [(r.nodes, r.moves, r.realizer) for r in fusion.shadow_log],
        )
        self._close(out, ref, dict(rtol=1e-2, atol=1e-2))

    def test_replicated_store_under_an_owner_mask_takes_the_mask_shape(self):
        # the fuzzer's seed 128 (held family): a whole-tensor amax scaling the
        # input, a keepdim amax over (N, W) and its consumers, fused as a
        # replicate plan (replicate:op2.{l1, l2} ...). The replicated member's
        # result is stored once by its owner lanes: the mask is the owner
        # predicate `x == 0` over the tile (spanning x), the address spans r0
        # alone, and the emitter activated only the trees the value and the
        # address span, so Triton saw a [1, 1, 1, R0] pointer under a
        # [XBLOCK, 1, 1, R0] mask ("Expected pointer argument to have shape
        # ..."). A tree the mask spans stays active too
        a0 = torch.randn(64, 7, 256, 1, device=GPU_TYPE).to(
            memory_format=torch.channels_last
        )
        a1 = torch.randn(1, 7, 2, 1, device=GPU_TYPE).to(
            memory_format=torch.channels_last
        )

        def fn(a0, a1):
            t0 = a0.float().abs().amax()
            t1 = (a0.float() / (t0 + 1e-6)).to(torch.float32)
            t2 = a0.amax(dim=[0, 2], keepdim=True)
            t3 = torch.mul(a0, t2)
            t4 = torch.where(
                t3 > 0, t3, torch.zeros((), device=t3.device, dtype=t3.dtype)
            )
            t5 = torch.cat([t2, a1], dim=2)
            return t1, t4, t5

        ref = fn(a0, a1)
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        # the emitter is the test: the replicate plan is forced through the
        # decision seam (the cost model's latency guard declines this
        # 16384-program hold on a 1 MB graph: "3 MB of round trips over 1 MB
        # of bytes", a launch-bound row the guard has no measurement for)
        seam = {"ST_FUSION_DECISION_BYPASS": "1", "ST_FUSION_DECISION_PREFER": "held"}
        with (
            inductor_config.patch({"triton.schedule_tree_mode": "take_all"}),
            mock.patch.dict(os.environ, seam),
        ):
            out = torch.compile(fn, fullgraph=True)(a0, a1)
        self._close(out, ref, dict(rtol=1e-4, atol=1e-4))
        moves = [
            m for r in fusion.shadow_log if r.status != "fallback" for m in r.moves
        ]
        self.assertTrue(
            any(m.startswith("replicate:") for m in moves),
            [(r.nodes, r.moves) for r in fusion.shadow_log if r.status != "fallback"],
        )

    def test_retile_row_scale_stays_1d(self):
        # a per-row scale read as x // C per element costs nothing under a
        # bandwidth-bound stream (measured, agent_space/weird/micro_broadcast.py:
        # the broadcast load and its derivation hide under the DRAM time), so
        # the roofline keeps Inductor's 1-D tiling
        x = torch.randn(1024, 4096, device=GPU_TYPE, dtype=torch.bfloat16)
        s = torch.randn(1024, device=GPU_TYPE)

        def fn(x, s):
            return (x.float() * s[:, None]).to(torch.bfloat16)

        with inductor_config.patch({"triton.schedule_tree_mode": "take_all"}):
            out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), x, s)
        self.assertEqual(out, fn(x, s))
        self.assertIn("size_hints={'x': 4194304}", "\n".join(codes))

    def test_retile_leaves_inductor_2d_and_inner_bias(self):
        # Inductor's own 2-D tiling (a transposed copy) is left alone, and a
        # bias along the inner dim (coalesced under 1-D) does not retile
        x = torch.randn(2048, 4096, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(4096, device=GPU_TYPE, dtype=torch.bfloat16)

        def transposed(x):
            return x.t().contiguous() + 1

        def inner_bias(x, b):
            return x + b[None, :]

        with inductor_config.patch({"triton.schedule_tree_mode": "take_all"}):
            out, codes = run_and_get_code(torch.compile(transposed, fullgraph=True), x)
            self.assertEqual(out, transposed(x))
            self.assertIn("size_hints={'y': 4096, 'x': 2048}", "\n".join(codes))
            out, codes = run_and_get_code(
                torch.compile(inner_bias, fullgraph=True), x, b
            )
            self.assertEqual(out, inner_bias(x, b))
            self.assertIn("size_hints={'x': 8388608}", "\n".join(codes))

    @mock.patch.dict(
        os.environ,
        {"ST_FUSION_DECISION_BYPASS": "1", "ST_FUSION_DECISION_PREFER": "split"},
    )
    def test_forwarded_value_rounds_under_emulate_precision_casts(self):
        # BB's pytorch_unet row: a pointwise writes
        # a bf16 output that channel sums read; Inductor keeps them apart and
        # rounds through memory, the tree fuses them and forwards the fp32
        # value, so the sums see the unrounded one (nearer exact arithmetic,
        # off the graph's own bf16 semantics). Inductor's own fusions forward
        # the compute-dtype value too; under emulate_precision_casts the
        # forward rounds as Inductor's lowering emulates eager's casts. The
        # host here is the stacked rmsnorm backward (bf16 intermediates the
        # tree's fused kernel forwards; Inductor's own fusion takes the
        # unet's pair in a unit-sized graph)
        bf = torch.bfloat16
        args = tuple(
            torch.randn(*shape, device=GPU_TYPE, dtype=bf)
            for shape in ((8191, 96), (8191, 96), (96,), (96,), (8191, 96), (8191, 96))
        )

        def run(mode, emulate):
            fusion.shadow_log.clear()
            torch._dynamo.reset()
            patch = {
                "triton.schedule_tree_mode": mode,
                "emulate_precision_casts": emulate,
            }
            with inductor_config.patch(patch):
                out = torch.compile(stacked_rmsnorm_bwd, fullgraph=True)(*args)
            if mode == "off":
                return out, None
            fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
            self.assertTrue(fused, [(r.status, r.why) for r in fusion.shadow_log])
            casts = [
                st
                for r in fused
                for st in loopir.walk(r.program.body)
                if isinstance(st, loopir.Op)
                and st.name == "to_dtype"
                and st.kwargs.get("use_compute_types") is False
            ]
            return out, casts

        def gap(a, b):
            return max(
                (x.double() - y.double()).abs().max().item() for x, y in zip(a, b)
            )

        # the flag changes Inductor's own kernels too (its lowering emulates
        # the casts): each tree output is held to Inductor's under the same
        # flag. Without it both forward the compute-dtype value (the same
        # numbers); with it the forwarded intermediates round as Inductor's do
        off_plain, _ = run("off", False)
        off_emulated, _ = run("off", True)
        plain, casts = run("take_all", False)
        self.assertEqual(casts, [])
        self._close(plain, off_plain, dict(rtol=1e-2, atol=1e-2))
        emulated, casts = run("take_all", True)
        self.assertTrue(casts)
        self.assertLessEqual(gap(emulated, off_emulated), gap(plain, off_emulated))
        self._close(emulated, off_emulated, dict(rtol=1e-2, atol=1e-2))
        self.assertGreater(gap(emulated, plain), 0.0)

    @parametrize("returned", [True, False])
    def test_held_replicated_scalar_finalize(self, returned):
        # tensorwise fp8: the global amax is a split reduction whose finalize
        # (and the scale after it) iterate none of the cast's atoms; the held
        # move cuts the cast's rows into (programs, rows), replicates the
        # finalize per program and the cast streams its rows (no 1-program
        # kernel, no re-read of x by a third kernel)
        x = torch.randn(2048, 4096, device=GPU_TYPE, dtype=torch.bfloat16)

        def fn(x):
            s = 448.0 / x.float().abs().amax().clamp(min=1e-12)
            q = (x.float() * s).to(torch.float8_e4m3fn)
            return (q, s) if returned else q

        # the hook prices the replicated reads of the partials per program
        # (L2 re-reads): the suffix holds (2048 programs of whole rows) stay
        # under the margin, the tiled hold (a lane of rows on both vars, a
        # few hundred programs) is over it: two kernels, the partials and the
        # fused finalize + cast, bit-identical to Inductor's
        # a mechanics test of the held move: the holds are forced through
        # the decision's seam (priced, the suffix hold saves 4 MB on 26, a
        # launch's gap and the partials' re-read: under the margin, the
        # arbiter's row)
        seam = {"ST_FUSION_DECISION_BYPASS": "1", "ST_FUSION_DECISION_PREFER": "held"}
        with (
            self._declines() as declines,
            inductor_config.patch({"triton.schedule_tree_mode": "take_all"}),
            mock.patch.dict(os.environ, seam),
        ):
            try:
                self._check(fn, (x,), 2, 2, dict(rtol=0, atol=0))
            except AssertionError as e:
                raise AssertionError(f"{e}; declines: {declines}") from None
        rec = next(r for r in fusion.shadow_log if r.status == "tree_fused")
        self.assertIn("replicated=", rec.tree, rec.tree)
        self.assertGreaterEqual(rec.programs, 64, rec.tree)

    def test_held_candidates_offer_every_prefix(self):
        # case 7 (the config agent's note): the suffix holds were one, behind
        # the shortest prefix of about a wave of programs, so a program per
        # token holding heads x D was the only hold offered and the program
        # per token and head (D held) never reached the decision. Every
        # prefix from the first that reaches the target offers its suffix
        # hold (the last var as a (programs, rows) cut), shortest first;
        # the priced decision and the arbiter choose among them
        # a (T, H, D) member: the token axis alone is a wave or more (1024
        # programs), so the holds are "heads x D per token" and "D per token
        # and head" (the last var's cut, 128 rows, is under the chunk floor)
        x = torch.randn(1024, 32, 128, device=GPU_TYPE, dtype=torch.bfloat16)
        w = torch.randn(128, device=GPU_TYPE)

        def fn(x, w):
            return x.float() * w.sum()

        seen: list[list[dict[tuple[str, int], int]]] = []
        real = fusion._held_candidates

        def record(members, min_programs=1):
            out = real(members, min_programs)
            seen.append(out)
            return out

        with (
            unittest.mock.patch.object(fusion, "_held_candidates", record),
            inductor_config.patch({"triton.schedule_tree_mode": "take_all"}),
        ):
            torch.compile(fn)(x, w)
        # the contiguous [1024, 32, 128] member is one var (no access of the
        # kernel tells its dims apart), so the holds are cuts of that var:
        # the chunk at each program target the holds aim at and its double
        holds = [h for out in seen for h in out]
        self.assertTrue(holds)
        self.assertTrue(all(list(h) == [(next(iter(h))[0], 0)] for h in holds), holds)
        from torch._inductor.runtime.hints import DeviceProperties

        device = x.device
        sms = DeviceProperties.create(device).multi_processor_count
        numel = x.numel()
        offered = [next(iter(h.values())) for h in holds]
        for want in (None, 4 * sms, 2 * fusion.persistent_programs(device)):
            chunk = fusion.held_chunk(numel, device, 1, want)
            self.assertIn(chunk, offered, (want, holds))
            self.assertIn(2 * chunk, offered, (want, holds))  # the bracket's upper half
        self.assertEqual(sorted(set(offered)), sorted(offered))  # no duplicates
        self.assertTrue(all(numel % c == 0 for c in offered), offered)

    def test_held_replicated_declines_on_traffic(self):
        # negative control for the held move: the member without the cast's
        # atoms reads 4096 floats (16 KB); replicating it over ~4096 programs
        # adds 64 MB against a saved launch and a 4-byte scalar, so the pair
        # stays two kernels (Inductor's count)
        x = torch.randn(2048, 4096, device=GPU_TYPE, dtype=torch.bfloat16)
        w = torch.randn(4096, device=GPU_TYPE)

        def fn(x, w):
            return x.float() * w.sum()

        with (
            self._declines() as declines,
            inductor_config.patch({"triton.schedule_tree_mode": "take_all"}),
        ):
            self._check(fn, (x, w), 2, 2, dict(rtol=1e-3, atol=1e-2))
        # the hook prices the replicated reads per program: the held
        # candidate's bytes outgrow the sides', it stays under the margin
        self.assertTrue(
            any(
                "held" in m and ("under the margin" in m or "fails" in m)
                for m in declines
            ),
            declines,
        )

    @parametrize("pack", [1, 2])
    def test_inline_asm_elementwise_through_tree(self, pack):
        # ops.inline_asm_elementwise (the user-level HOP) in a tree kernel:
        # a rowwise fp8 cast whose conversion is cvt.rn.satfinite.e4m3x2.f32
        # on packed pairs (pack 2), or an fma (pack 1); the tree spells the op
        # through TritonKernel as any op, bit-identical to Inductor
        from torch._higher_order_ops import inline_asm_elementwise

        x = torch.randn(512, 2048, device=GPU_TYPE, dtype=torch.bfloat16) * 100

        def fn(x):
            s = 448.0 / x.float().abs().amax(-1, keepdim=True).clamp(min=1e-12)
            if pack == 2:
                q = inline_asm_elementwise(
                    (x.float() * s).contiguous(),
                    asm_str="cvt.rn.satfinite.e4m3x2.f32 $0, $2, $1;",
                    constraints="=h,r,r",
                    dtype=torch.float8_e4m3fn,
                    pack=2,
                )
            else:
                q = inline_asm_elementwise(
                    x.float(),
                    s.expand_as(x),
                    torch.zeros_like(x, dtype=torch.float32),
                    asm_str="fma.rn.f32 $0, $1, $2, $3;",
                    constraints="=f,f,f,f",
                    dtype=torch.float32,
                ).to(torch.float8_e4m3fn)
            return q.view(torch.uint8), s

        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref = torch.compile(fn, fullgraph=True)(x)
        s = 448.0 / x.float().abs().amax(-1, keepdim=True).clamp(min=1e-12)
        hand = (
            (x.float() * s).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
        )
        torch._dynamo.reset()
        with inductor_config.patch({"triton.schedule_tree_mode": "replace"}):
            self._check(fn, (x,), 1, 1, dict(rtol=0, atol=0), ref=ref)
        if pack == 2:
            self.assertEqual(ref[0], hand)

    def test_inline_asm_e4m3x2_edges(self):
        # cvt.rn.satfinite.e4m3x2.f32 through a tree kernel against torchao's
        # to_fp8_saturated (clamp to +-448, then cast): saturation, +-inf (clamp
        # makes them +-448, satfinite too), NaN, +-0, e4m3 subnormals (2^-9 is the
        # smallest, 2^-10 rounds to even), the max and the first value past it,
        # and rounding ties at every exponent
        from torch._higher_order_ops import inline_asm_elementwise

        E4 = torch.float8_e4m3fn
        special = [
            0.0,
            -0.0,
            2.0**-9,
            -(2.0**-9),
            2.0**-10,
            3 * 2.0**-10,
            2.0**-6,
            448.0,
            -448.0,
            464.0,
            480.0,
            1e30,
            -1e30,
            float("inf"),
            float("-inf"),
            float("nan"),
            1.0625,
            1.1875,
            2.125,
            2.375,
            255.0,
            256.0,
            1e-45,
            -1e-40,
        ]
        ties = [(1 + (2 * k + 1) / 16) * 2.0**e for e in range(-6, 9) for k in range(8)]
        vals = torch.tensor(special + ties, device=GPU_TYPE, dtype=torch.float32)
        rows = 64
        x = torch.cat(
            [vals, torch.randn(4096 - vals.numel(), device=GPU_TYPE) * 500]
        ).repeat(rows, 1)

        def fn(x):
            # a row reduction that stays finite with inf / nan in the row, scale one
            s = (
                x.nan_to_num(0.0, 0.0, 0.0).abs().clamp(max=1.0).amax(-1, keepdim=True)
                * 0
                + 1
            )
            q = inline_asm_elementwise(
                (x * s).contiguous(),
                asm_str="cvt.rn.satfinite.e4m3x2.f32 $0, $2, $1;",
                constraints="=h,r,r",
                dtype=E4,
                pack=2,
            )
            return q.view(torch.uint8)

        ref = x.clamp(-448.0, 448.0).to(E4).view(torch.uint8)
        with inductor_config.patch({"triton.schedule_tree_mode": "replace"}):
            self._check(fn, (x,), 1, 1, dict(rtol=0, atol=0), ref=ref)

    @unittest.mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_constant_store_under_lane_mask(self):
        # BB pointwise_9a63444680ea / pointwise_0e23e54703ef: a `full([1, 1])`
        # output fused with a gathered, padded clone. The constant's store runs
        # on the lanes x == 0 of the fused kernel; the pointer must take the
        # mask's shape, the scoped constant alone is [1, 1, 1] (Triton:
        # "Expected pointer argument to have shape [2, 1, 1] but got [1, 1, 1]")
        def fn(x):
            v = x.view(4, 64, 48).permute(0, 2, 1).contiguous()
            full = torch.full([1, 1], 0, dtype=torch.int64, device=x.device)
            idx = (
                torch.arange(64, device=x.device)[None, :]
                + torch.arange(9, device=x.device)[:, None]
            )
            padded = F.pad(v.unsqueeze(-1), (0, 0, 4, 4))
            g = padded[:, :, idx.unsqueeze(-1).unsqueeze(-1), full]
            return full, g.permute(0, 1, 2, 4, 3, 5).reshape(4, 48 * 9, 64).permute(
                0, 2, 1
            ).contiguous()

        x = torch.randn(256, 48, device=GPU_TYPE, dtype=torch.bfloat16)
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref = torch.compile(fn)(x)
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        out, codes = run_and_get_code(torch.compile(fn), x)
        self.assertEqual(out[0], ref[0])
        self.assertEqual(out[1], ref[1])

    @mock.patch.dict(
        os.environ, {"ST_FUSION_DECISION_BYPASS": "1"}
    )  # the hook declines it (occupancy)
    def test_three_nest_looped(self):
        # a looped kernel with three reduce trees (the lane c as a tile
        # constant, h and w as loops): Inductor names two, the realization
        # owns the configs (agent_space/CONFIG_DESIGN.md)
        N, C = 64, 640
        x = torch.randn(N, C, 9, 9, device=GPU_TYPE, dtype=torch.bfloat16)
        x = x.to(memory_format=torch.channels_last)
        w, b = (torch.randn(C, device=GPU_TYPE) for _ in range(2))

        def fn(x, w, b):
            m = x.mean((-1, -2)).float()
            return F.layer_norm(m, (C,), w, b, 1e-6).to(torch.bfloat16)

        with inductor_config.patch({"triton.schedule_tree_mode": "take_all"}):
            cfn = self._check(fn, (x, w, b), 1, 1, dict(rtol=2e-2, atol=2e-2))
        _, codes = run_and_get_code(cfn, x, w, b)
        src = codes[0]
        # the 9 x 9 spatial pair arrives as one var of 81 (the member join), so
        # the mean is one loop of 81 beside the channel tile, not two of 9
        self.assertIn("R0_BLOCK: tl.constexpr = 1024", src)
        self.assertIn("for r1_offset in tl.range(0, r1_numel, R1_BLOCK)", src)
        self.assertNotIn("r2_numel", src)
        self.assertNotIn("R0_BLOCK : tl.constexpr", src)
        rec = next(r for r in fusion.shadow_log if r.status == "tree_fused")
        fp = rec.fingerprint
        self.assertEqual(fp["tile_blocks"], {"r0_": 1024})
        self.assertTrue(fp["inductor_configs"])  # x, r0_, r1_: Inductor's shape
        self.assertEqual(fp["configs"][0]["XBLOCK"], 1)
        self.assertEqual(fp["configs"][1]["num_stages"], 2)
        self.assertNotIn("R0_BLOCK", fp["configs"][0])
        start = src.index("configs=[")
        listed = ast.literal_eval(
            src[start + len("configs=") : src.index("],", start) + 1]
        )
        # the default-mode list (triton_emit.default_list): the primary first
        # and Inductor's picks; the analysis's stage variant is max_autotune's
        self.assertEqual(listed[0], fp["configs"][0])
        for c in fp["inductor_configs"]:
            self.assertIn(c, listed)

    @parametrize("shape,own", [((256, 64), "persistent"), ((64, 8192), "looped")])
    def test_force_form_flips_a_reduction(self, shape, own):
        # ST_FORCE_FORM builds the reduction form the realization did not
        # choose: same numerics, the request in the plan record, and no trace
        # of the switch in the record when it is unset
        x = torch.randn(*shape, device=GPU_TYPE)

        def fn(x):
            return (x + 1).sum(-1)

        other = "looped" if own == "persistent" else "persistent"
        with inductor_config.patch({"triton.schedule_tree_mode": "take_all"}):
            self._check(fn, (x,), 1, 1)
            fp = fusion.shadow_log[0].fingerprint
            self.assertEqual(fp["persistent"], own == "persistent")
            self.assertNotIn("forced_form", fp)
            for asked in ("flip", other, own):
                torch._dynamo.reset()
                with mock.patch.dict(os.environ, {"ST_FORCE_FORM": asked}):
                    cfn = self._check(fn, (x,), 1, 1)
                    _, codes = run_and_get_code(cfn, x)
                fp = fusion.shadow_log[0].fingerprint
                form = other if asked == "flip" else asked
                self.assertEqual(fp["persistent"], form == "persistent")
                want = {"asked": asked, "form": form, "default": own}
                self.assertEqual(fp["forced_form"], want)
                self.assertEqual("for r0_offset in" in codes[0], form == "looped")

    def test_force_form_names_one_kernel(self):
        # FORM:KERNEL forces the kernel whose record nodes are named, and a
        # form that has no spelling declines by name: a dynamic extent has no
        # persistent block
        x = torch.randn(64, 96, device=GPU_TYPE)

        def fn(x):
            return (x + 1).sum(0)

        with inductor_config.patch({"triton.schedule_tree_mode": "take_all"}):
            with mock.patch.dict(os.environ, {"ST_FORCE_FORM": "looped:op1"}):
                self._check(fn, (x,), 1, 1)
            self.assertNotIn("forced_form", fusion.shadow_log[0].fingerprint)
            torch._dynamo.reset()
            with mock.patch.dict(os.environ, {"ST_FORCE_FORM": "looped:op0"}):
                self._check(fn, (x,), 1, 1)
            self.assertFalse(fusion.shadow_log[0].fingerprint["persistent"])
            torch._dynamo.reset()
            with mock.patch.dict(os.environ, {"ST_FORCE_FORM": "persistent"}):
                self._check(fn, (x,), 0, 1, dynamic_dim0=True)
            whys = [str(r.why) for r in fusion.shadow_log]
            self.assertIn(
                "forced form persistent: no static persistent RBLOCK", whys[0]
            )

    @parametrize("cols,builds", [(65536, True), (131072, False)])
    def test_force_form_persistent_above_max_block(self, cols, builds):
        # Inductor's persistent generator has no list for a block above
        # TRITON_MAX_BLOCK, and its own rule never asks for one: the forced
        # form declines by name and the kernel is today's
        x = torch.randn(4, cols, device=GPU_TYPE)

        def fn(x):
            return (x + 1).sum(-1)

        patch = {"triton.schedule_tree_mode": "take_all", "split_reductions": False}
        with (
            inductor_config.patch(patch),
            mock.patch.dict(os.environ, {"ST_FORCE_FORM": "persistent"}),
        ):
            self._check(fn, (x,), 1 if builds else 0, 1)
        rec = fusion.shadow_log[0]
        if builds:
            self.assertTrue(rec.fingerprint["persistent"])
        else:
            why = f"forced form persistent: a block of {cols} elements on r0_ is above"
            self.assertIn(why, str(rec.why))

    @mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    @parametrize("C,hw,roles", [(48, 3, ("tile", "tile")), (640, 9, ("tile", "seq"))])
    def test_force_form_generalized(self, C, hw, roles):
        # a generalized kernel's levels all take the forced role; a tile that
        # no persistent block holds declines by name and the sides stand
        x = torch.randn(64, C, hw, hw, device=GPU_TYPE, dtype=torch.bfloat16)
        x = x.to(memory_format=torch.channels_last)
        w, b = (torch.randn(C, device=GPU_TYPE) for _ in range(2))
        tol = dict(rtol=2e-2, atol=2e-2)

        def fn(x, w, b):
            m = x.mean((-1, -2)).float()
            return F.layer_norm(m, (C,), w, b, 1e-6).to(torch.bfloat16)

        own = "persistent" if "seq" not in roles else "looped"
        with inductor_config.patch({"triton.schedule_tree_mode": "take_all"}):
            with mock.patch.dict(os.environ, {"ST_FORCE_FORM": "looped"}):
                cfn = self._check(fn, (x, w, b), 1, 1, tol)
                _, codes = run_and_get_code(cfn, x, w, b)
            fp = next(
                r for r in fusion.shadow_log if r.status == "tree_fused"
            ).fingerprint
            self.assertFalse(fp["persistent"])
            self.assertEqual(fp["tile_blocks"], {})
            self.assertEqual(fp["forced_form"]["default"], own)
            self.assertEqual(tuple(fp["forced_form"]["default_roles"].values()), roles)
            for r in ("r0_", "r1_"):
                self.assertIn(f"for {r}offset in", codes[0])
            torch._dynamo.reset()
            with (
                mock.patch.dict(os.environ, {"ST_FORCE_FORM": "persistent"}),
                self._declines() as declines,
            ):
                self._check(fn, (x, w, b), *((1, 1) if C == 48 else (2, 2)), tol)
            fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
            if C == 48:
                self.assertTrue(fused[0].fingerprint["persistent"])
            else:
                self.assertFalse(fused)
                why = "forced form persistent: a tile of 131072 elements"
                self.assertTrue(any(why in d for d in declines), declines)

    def test_padded_tile_node_offers_the_walked_text(self):
        # ST_MULTI_TEXT: a kernel holding 12 as a padded tile of 16
        # lanes offers the walked text (what ST_ATOM_LOOP at the tile's extent
        # emits alone) as its second and the first call times the two, under
        # "check" on clones too; ST_WALK_TEXT=0 leaves the other reduction
        # form as the second. Controls: a tile of 16 has no padded lane and 48
        # (walked by the probe) is above fusion.WALK_REACH, so neither node
        # has a walked text; ST_WALK_TEXT=48 moves the bound and 48 gets one
        from torch._inductor.schedule_tree import launch

        define = r"(?:torch\._inductor\.schedule_tree\.launch\.alternate\(lambda: )?"
        kernels = rf"(?m)^triton_\w+ = {define}async_compile\.triton\('(\w+)', '''([\s\S]*?)'''"

        def fn(x):
            s = x.sum(-1)
            return s * 2, s.amax(-1)

        def texts(env, multi="", n=12):
            x = torch.randn(1024, n, 64, device=GPU_TYPE)
            torch._dynamo.reset()
            with mock.patch.dict(os.environ, {**env, "ST_MULTI_TEXT": multi}):
                out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), x)
            self._close(out, fn(x), dict(rtol=1e-3, atol=1e-2))
            found = re.findall(kernels, codes[0])
            return [body.replace(sub, "NAME") for sub, body in found]

        choices, choose = [], launch.TextChoice._choose

        def spy(self, args, kwargs):
            choices.append(self)
            return choose(self, args, kwargs)

        (padded,) = texts({})
        (walked,) = texts({"ST_ATOM_LOOP": "12"})
        self.assertNotEqual(padded, walked)
        said = []

        def record(kind, name, why, **more):
            said.append((kind, why))

        with (
            mock.patch.object(launch.TextChoice, "_choose", spy),
            mock.patch.object(fusion, "record_disposition", record),
        ):
            self.assertEqual(texts({}, "check"), [padded, walked])
        (why,) = [why for kind, why in said if kind == "codegen"]
        self.assertRegex(why, r"^walked: \w+ 12 by 4: second text$")
        (choice,) = choices
        self.assertEqual(choice.origin, "tuner")
        self.assertEqual(len(OrderedSet(choice.texts)), 2)
        self.assertNotIn(walked, texts({"ST_WALK_TEXT": "0"}, "on"))
        for n, walkable in ((16, False), (48, True)):
            alone = texts({"ST_ATOM_LOOP": str(n)}, n=n)
            self.assertEqual(alone != texts({}, n=n), walkable, n)
            self.assertEqual(texts({}, "on", n), texts({"ST_WALK_TEXT": "0"}, "on", n))
            past = texts({"ST_WALK_TEXT": "48"}, "on", n)
            self.assertEqual(alone[0] in past[1:], walkable, n)

    @mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    @parametrize("launched", ["timed", "first", "other"])
    def test_multi_text_node_times_both_forms(self, launched):
        # ST_MULTI_TEXT: a fused node's call runs a launch.TextChoice over the
        # plan's text and the ST_FORCE_FORM=flip text, each its own kernel;
        # the first call tunes and cross-checks both and launches one. The
        # numerics hold whichever launches
        from torch._inductor.schedule_tree import launch

        x = torch.randn(64, 48, 3, 3, device=GPU_TYPE, dtype=torch.bfloat16)
        x = x.to(memory_format=torch.channels_last)
        w, b = (torch.randn(48, device=GPU_TYPE) for _ in range(2))
        define = r"(?:torch\._inductor\.schedule_tree\.launch\.alternate\(lambda: )?"
        kernels = rf"(?m)^triton_\w+ = {define}async_compile\.triton\('(\w+)', '''([\s\S]*?)'''"

        def fn(x, w, b):
            m = x.mean((-1, -2)).float()
            return F.layer_norm(m, (48,), w, b, 1e-6).to(torch.bfloat16)

        def texts(env):
            torch._dynamo.reset()
            with mock.patch.dict(os.environ, env):
                out, codes = run_and_get_code(
                    torch.compile(fn, fullgraph=True), x, w, b
                )
            found = re.findall(kernels, codes[0])
            return out, codes[0], [body.replace(sub, "NAME") for sub, body in found]

        choices, choose = [], launch.TextChoice._choose

        def spy(self, args, kwargs):
            chosen = choose(self, args, kwargs)
            choices.append(self)
            return {"timed": chosen, "first": 0, "other": 1}[launched]

        ref = fn(x, w, b)
        with inductor_config.patch({"triton.schedule_tree_mode": "take_all"}):
            _, _, (own,) = texts({})
            _, _, (flipped,) = texts({"ST_FORCE_FORM": "flip"})
            self.assertNotEqual(own, flipped)
            with mock.patch.object(launch.TextChoice, "_choose", spy):
                out, code, both = texts({"ST_MULTI_TEXT": "check"})
        self.assertEqual(both, [own, flipped])
        self.assertEqual(
            code.count("launch.alternate(lambda: async_compile.triton("), 1
        )
        self.assertEqual(out, ref, rtol=2e-2, atol=2e-2)
        (name,) = kernel_names([code])
        self.assertTrue(name.endswith("_texts"), name)
        (choice,) = choices
        self.assertTrue(choice.check)
        self.assertEqual(choice.origin, "tuner")
        self.assertEqual(len(OrderedSet(choice.texts)), 2)
        self.assertIn(choice.choice, choice.texts)
        for text in choice.texts:
            rec = choice.record[text]
            self.assertEqual(len(rec["ms"]), 2, rec)
            self.assertIn("num_warps", rec["config"])
            self.assertIn(
                {k: rec[k] for k in ("n_regs", "n_spills")} | rec["config"],
                rec["cells"],
            )

    @mock.patch.dict(
        os.environ, {"ST_FUSION_DECISION_BYPASS": "1", "ST_MULTI_TEXT": "1"}
    )
    @parametrize("threads", [1, 4])
    def test_multi_text_node_other_text_does_not_compile(self, threads):
        # no config of the other text compiles, where its definition runs
        # (one compile thread) or where async_compile.wait resolves it: the
        # module loads, the node launches its first text and the launch
        # record says why
        from torch._inductor.runtime import triton_heuristics as th
        from torch._inductor.schedule_tree import launch

        x = torch.randn(64, 48, 3, 3, device=GPU_TYPE, dtype=torch.bfloat16)
        x = x.to(memory_format=torch.channels_last)
        w, b = (torch.randn(48, device=GPU_TYPE) for _ in range(2))

        def fn(x, w, b):
            m = x.mean((-1, -2)).float()
            return F.layer_norm(m, (48,), w, b, 1e-6).to(torch.bfloat16)

        choices, choose = [], launch.TextChoice._choose
        precompile, broken = th.CachingAutotuner.precompile, []

        def spy(self, args, kwargs):
            choices.append(self)
            return choose(self, args, kwargs)

        def no_configs(self, *args, **kwargs):
            if self.inductor_meta["kernel_name"] in broken:
                raise th.NoTritonConfigsError("No valid triton configs. OutOfResources")
            return precompile(self, *args, **kwargs)

        def run():
            torch._dynamo.reset()
            return run_and_get_code(torch.compile(fn, fullgraph=True), x, w, b)

        with (
            inductor_config.patch(
                {"triton.schedule_tree_mode": "take_all", "compile_threads": threads}
            ),
            mock.patch.object(launch.TextChoice, "_choose", spy),
            mock.patch.object(th.CachingAutotuner, "precompile", no_configs),
        ):
            alternates = r"(\w+) = \S+launch\.alternate\("
            _, (code,) = run()
            (other,) = re.findall(alternates, code)
            broken.append(other)
            out, (code,) = run()
        self.assertEqual(re.findall(alternates, code), [other])
        self.assertEqual(out, fn(x, w, b), rtol=2e-2, atol=2e-2)
        built, dropped = choices
        self.assertEqual((built.origin, len(built.texts)), ("tuner", 2))
        self.assertEqual((dropped.origin, len(dropped.texts)), ("alt_failed", 1))
        (why,) = (r["dropped"] for r in dropped.record.values() if "dropped" in r)
        self.assertIn("No valid triton configs", why)

    @mock.patch.dict(
        os.environ, {"ST_FUSION_DECISION_BYPASS": "1", "ST_MULTI_TEXT": "check"}
    )
    @parametrize(
        "dtype,shape,first,other",
        [
            (torch.bfloat16, (1024, 12, 64), "forwards", "rounded"),
            (torch.float32, (1024, 12, 64), "forwards", "exact"),
            (torch.bfloat16, (64, 8192, 12), "rounded", "rounded"),
        ],
    )
    def test_multi_text_node_reads_half_stores_alike(self, dtype, shape, first, other):
        # which text launches is a timing's outcome, so a pair is refused where
        # one text reads the node's bfloat16 sum back from memory (rounded) and
        # the other forwards it in float32. The same pair in float32 (the read
        # back is exact) and a bfloat16 pair whose texts both read the sum back
        # keep two texts, cross-checked at the first call
        from torch._inductor.schedule_tree import precision

        x = torch.randn(*shape, device=GPU_TYPE, dtype=dtype)

        def fn(x):
            s = x.sum(-1)
            return s, s - s.mean(-1, keepdim=True)

        whys, pairs, other_text = [], [], fusion._other_text

        def record(kind, name, why, **more):
            if kind == "codegen":
                whys.append(why)

        def read(prog):
            rounded = precision.read_back(prog)
            return "rounded" if rounded else "exact" if prog.reloads else "forwards"

        def spy(plan, ws_start, replan):
            made = []

            def keep():
                other, why = replan()
                if other is not None:
                    a, b = plan.emitter.p, other.emitter.p
                    same = precision.read_back(a) == precision.read_back(b)
                    made.append(((read(a), read(b)), same))
                return other, why

            took, why = other_text(plan, ws_start, keep)
            pairs.extend((*pair, took is not None) for pair in made)
            return took, why

        with (
            inductor_config.patch({"triton.schedule_tree_mode": "take_all"}),
            mock.patch.object(fusion, "record_disposition", record),
            mock.patch.object(fusion, "_other_text", spy),
        ):
            out, (code,) = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        # the walked pair first; whatever form takes the slot reads alike
        alike = (first, other) != ("forwards", "rounded")
        self.assertEqual(pairs[0], ((first, other), alike, alike))
        taken = [same for _, same, took in pairs if took]
        self.assertEqual(taken, [True] * code.count("launch.alternate("))
        (why,) = whys
        walked = why.split("; ")[0]
        if alike:
            self.assertRegex(walked, r"^walked: .*second text$")
        else:
            refused = r"^walked: buf\d+ reaches op\d+ rounded in one form only$"
            self.assertRegex(walked, refused)
        # the float32 sum, to a step of the stored bfloat16 one
        ref = fn(x.float())
        self.assertEqual(out, ref, rtol=1e-2, atol=0.25, exact_dtype=False)

    @parametrize("launched", ["first", "other"])
    def test_multi_text_node_runner_up(self, launched):
        # ST_MULTI_TEXT: the forms that passed the decision behind the taken
        # one stay on the post-pass plan and are offered as the node's second
        # text after the flipped form. The peeled fuse is taken here and the
        # uncut fuse is the runner-up; the probe order puts it in the slot.
        # The numerics hold whichever launches
        from torch._inductor.schedule_tree import launch

        B, H, S = 2, 4, 2048
        scores = torch.randn(B, H, S, S, device=GPU_TYPE, dtype=torch.bfloat16)
        sinks = torch.randn(H, device=GPU_TYPE, dtype=torch.bfloat16)
        define = r"(?:torch\._inductor\.schedule_tree\.launch\.alternate\(lambda: )?"
        kernels = rf"(?m)^triton_\w+ = {define}async_compile\.triton\('(\w+)', '''([\s\S]*?)'''"

        def fn(scores, sinks):
            sink = sinks.reshape(1, H, 1, 1).expand(B, H, S, 1)
            x = torch.cat([scores, sink], -1).float()
            return torch.softmax(x, -1)[..., :-1].to(scores.dtype)

        whys, runners_up, choices = [], [], []
        codegen, choose = fusion.codegen_tree_node, launch.TextChoice._choose

        def record(kind, name, why, **more):
            if kind == "codegen":
                whys.append(why)

        def codegen_spy(node, backend):
            runners_up.append(len(node.plan.runners_up))
            return codegen(node, backend)

        def choose_spy(self, args, kwargs):
            choose(self, args, kwargs)
            choices.append(self)
            return {"first": 0, "other": 1}[launched]

        def texts(env):
            torch._dynamo.reset()
            del whys[:], runners_up[:]
            with mock.patch.dict(os.environ, env):
                out, codes = run_and_get_code(
                    torch.compile(fn, fullgraph=True), scores, sinks
                )
            found = re.findall(kernels, codes[0])
            return out, [body.replace(sub, "NAME") for sub, body in found]

        ref = fn(scores, sinks)
        with (
            inductor_config.patch({"triton.schedule_tree_mode": "additive"}),
            mock.patch.object(fusion, "record_disposition", record),
            mock.patch.object(fusion, "codegen_tree_node", codegen_spy),
            mock.patch.object(launch.TextChoice, "_choose", choose_spy),
        ):
            _, (own,) = texts({})
            self.assertEqual((runners_up, whys), ([0], []))
            with mock.patch.object(fusion, "PARTITION_PROPOSER", None):
                _, (uncut,) = texts({})
            self.assertNotEqual(own, uncut)
            _, both = texts({"ST_MULTI_TEXT": "1"})
            self.assertEqual((runners_up, whys), ([1], ["second text"]))
            self.assertEqual(both[0], own)
            self.assertNotIn(uncut, both)
            env = {"ST_MULTI_TEXT": "check", "ST_RUNNER_UP_TEXT": "first"}
            out, both = texts(env)
        self.assertEqual((runners_up, whys), ([1], ["runner-up: second text"]))
        self.assertEqual(both, [own, uncut])
        self.assertEqual(out, ref, rtol=2e-2, atol=2e-2)
        choice = choices[-1]
        self.assertTrue(choice.check)
        self.assertEqual(len(OrderedSet(choice.texts)), 2)
        for text in choice.texts:
            self.assertEqual(len(choice.record[text]["ms"]), 2)

    @mock.patch.dict(
        os.environ, {"ST_FUSION_DECISION_BYPASS": "1", "ST_MULTI_TEXT": "check"}
    )
    @parametrize("writer", ["own", "another"])
    @parametrize("launched", ["first", "other"])
    def test_multi_text_node_in_place_update(self, writer, launched):
        # the layer norm stores over the mean, a buffer this node writes
        # whole in every launch: no text reads what another launch left
        # there, so the node has two texts ("own"; the text the call does not
        # launch runs on the call's buffers first). The product stores over
        # the matmul's buffer, which a second launch would read after the
        # first's store: that node keeps one text ("another")
        from torch._C import _cuda_getCurrentRawStream as get_raw_stream
        from torch._inductor.schedule_tree import launch

        x = torch.randn(64, 48, 3, 3, device=GPU_TYPE, dtype=torch.bfloat16)
        x = x.to(memory_format=torch.channels_last)
        w, b = (torch.randn(48, device=GPU_TYPE) for _ in range(2))
        a, u = torch.randn(64, 8, device=GPU_TYPE), torch.randn(8, 48, device=GPU_TYPE)

        def fn(x, w, b, a, u):
            m = x.mean((-1, -2)).float()
            if writer == "own":
                return F.layer_norm(m, (48,), w, b, 1e-6)
            return F.layer_norm(m, (48,), w, b, 1e-6) * (a @ u), m

        whys, choices, choose = [], [], launch.TextChoice._choose

        def record(kind, name, why, **more):
            if kind == "codegen":
                whys.append(why)

        def choose_spy(self, args, kwargs):
            choose(self, args, kwargs)
            choices.append(self)
            i = {"first": 0, "other": 1}[launched]
            take = self.takes[1 - i]
            before = args if take is None else launch._taken(take, args)
            self.thunks[1 - i]().run(*before, stream=get_raw_stream(0), **kwargs)
            return i

        # eager rounds the mean to bfloat16; a kernel keeps it in float32,
        # planner off too, as eager does of a float32 x
        ref, cfn = fn(x.float(), w, b, a, u), torch.compile(fn, fullgraph=True)
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            planner_off = cfn(x, w, b, a, u)
        torch._dynamo.reset()
        with (
            inductor_config.patch({"triton.schedule_tree_mode": "take_all"}),
            mock.patch.object(fusion, "record_disposition", record),
            mock.patch.object(launch.TextChoice, "_choose", choose_spy),
        ):
            out, codes = run_and_get_code(cfn, x, w, b, a, u)
        self.assertEqual(out, planner_off, rtol=1e-4, atol=1e-4)
        self.assertEqual(out, ref, rtol=1e-4, atol=1e-4)
        in_place = re.findall(r"(?m)^def triton_\w+\(in_out_ptr0, ", codes[0])
        self.assertEqual(len(in_place), 2 if writer == "own" else 1)
        if writer == "own":
            note = "written by this node in every launch before it is read"
            self.assertEqual(whys, [f"second text (in place: {note})"])
            (choice,) = choices
            self.assertTrue(choice.check)
            self.assertEqual(len(OrderedSet(choice.texts)), 2)
        else:
            # the flip, then each form that passed the decision behind it
            why = "an in-place update"
            (said,) = whys
            flip, *runners = said.split("; ")
            self.assertEqual(flip, f"one text: {why}")
            self.assertEqual(set(runners), {f"runner-up: {why}"})
            self.assertEqual((choices, codes[0].count("TextChoice")), ([], 0))

    @mock.patch.dict(
        os.environ,
        {
            "ST_FUSION_DECISION_BYPASS": "1",
            "ST_MULTI_TEXT": "check",
            "ST_RUNNER_UP_TEXT": "first",
        },
    )
    @parametrize("launched", ["first", "other"])
    def test_multi_text_node_own_reduces(self, launched):
        # the split text leaves 256 partials of the total and the x-kept text
        # one a row, in one workspace the call allocates at the larger size.
        # The wrapper's finalize reduces as the launched text does: the text
        # the call does not launch runs on the call's buffers first, so its
        # partials are what a reduce of the wrong text would read
        from torch._C import _cuda_getCurrentRawStream as get_raw_stream
        from torch._inductor.schedule_tree import launch

        N, C = 4096, 16
        x = torch.randn(N, C, device=GPU_TYPE, dtype=torch.bfloat16)
        w = torch.rand(C, device=GPU_TYPE) + 0.5

        def fn(x, w):
            xf = x.float()
            r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
            return r, (xf.abs() * r * w).to(x.dtype).sum()

        whys, choices, choose = [], [], launch.TextChoice._choose

        def record(kind, name, why, **more):
            if kind == "codegen":
                whys.append(why)

        def choose_spy(self, args, kwargs):
            choose(self, args, kwargs)
            choices.append(self)
            i = {"first": 0, "other": 1}[launched]
            take = self.takes[1 - i]
            before = args if take is None else launch._taken(take, args)
            self.thunks[1 - i]().run(*before, stream=get_raw_stream(0), **kwargs)
            return i

        ref, cfn = fn(x, w), torch.compile(fn, fullgraph=True)
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            planner_off = cfn(x, w)
        torch._dynamo.reset()
        with (
            inductor_config.patch({"triton.schedule_tree_mode": "take_all"}),
            mock.patch.object(fusion, "record_disposition", record),
            mock.patch.object(launch.TextChoice, "_choose", choose_spy),
        ):
            out, codes = run_and_get_code(cfn, x, w)
        # the total is stored as bfloat16: a step of it
        self.assertEqual(out, planner_off, rtol=1e-2, atol=1e-4)
        self.assertEqual(out, ref, rtol=1e-2, atol=1e-4)
        note = "written by this node in every launch before it is read"
        self.assertEqual(whys, [f"runner-up: second text (in place: {note})"])
        (choice,) = choices
        self.assertEqual([len(fs) for fs in choice.finalizes], [1, 1])
        for text in choice.texts:
            rec = choice.record[text]
            self.assertEqual((len(rec["ms"]), len(rec["reduce_ms"])), (2, 2))
        (define,) = re.findall(r"(?m)^\w+_texts = .*$", codes[0])
        self.assertEqual(re.findall(r"\.view\((\d+), 1\)", define), ["256", str(N)])
        self.assertRegex(codes[0], rf"workspace_\d+ = empty_strided_cuda\(\({N}, \)")
        finalize = r"(?m)^ +buf\d+ = \w+_texts\.finalize\(0, workspace_\d+\)$"
        self.assertRegex(codes[0], finalize)

    @mock.patch.dict(
        os.environ, {"ST_FUSION_DECISION_BYPASS": "1", "ST_MULTI_TEXT": "1"}
    )
    def test_multi_text_node_keeps_one_text(self):
        # a node whose other form has no spelling keeps its one kernel and
        # its call, and says why
        C = 640
        x = torch.randn(64, C, 9, 9, device=GPU_TYPE, dtype=torch.bfloat16)
        x = x.to(memory_format=torch.channels_last)
        w, b = (torch.randn(C, device=GPU_TYPE) for _ in range(2))

        def fn(x, w, b):
            m = x.mean((-1, -2)).float()
            return F.layer_norm(m, (C,), w, b, 1e-6).to(torch.bfloat16)

        whys = []

        def record(kind, name, why, **more):
            whys.append(why)

        with (
            inductor_config.patch({"triton.schedule_tree_mode": "take_all"}),
            mock.patch.object(fusion, "record_disposition", record),
        ):
            cfn = self._check(fn, (x, w, b), 1, 1, dict(rtol=2e-2, atol=2e-2))
            _, codes = run_and_get_code(cfn, x, w, b)
        self.assertNotIn("TextChoice", codes[0])
        self.assertTrue(
            any(w.startswith("one text: ") and "tile of" in w for w in whys), whys
        )

    @mock.patch.dict(
        os.environ, {"ST_FUSION_DECISION_BYPASS": "1", "ST_FORCE_FORM": "persistent"}
    )
    @parametrize("grid,floor", [((4,), 4), ((1024,), 32), ((256, 4), 32)])
    def test_force_form_persistent_counts_the_grid_floor(self, grid, floor):
        # the forced tile's bound is on what Triton compiles: one program
        # holds the 64 x 64 tile for each grid row of the floor min_blocks
        # puts on XBLOCK (16K elements at 4 rows, 128K at 32). The floor is
        # the flattened grid's: 256 x 4 floors at 32 although its lane is 4
        x = torch.randn(*grid[:-1], 64, 64, grid[-1], device=GPU_TYPE)
        w = torch.randn(grid[-1], device=GPU_TYPE)
        fits = floor == 4

        def fn(x, w):
            m = x.mean(-2)
            return ((m - m.mean(-2, keepdim=True)) ** 2).sum(-2) * w

        with (
            inductor_config.patch({"triton.schedule_tree_mode": "take_all"}),
            self._declines() as declines,
        ):
            cfn = self._check(fn, (x, w), *((1, 1) if fits else (2, 2)))
            _, codes = run_and_get_code(cfn, x, w)
        fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
        if fits:
            self.assertIn(f"'min_blocks': {{'XBLOCK': {floor}", codes[0])
            self.assertTrue(fused[0].fingerprint["persistent"])
            self.assertEqual(fused[0].fingerprint["forced_form"]["default"], "looped")
        else:
            self.assertFalse(fused)
            why = f"one program of 131072 elements (tile 4096 x grid floor {floor})"
            self.assertTrue(any(why in d for d in declines), declines)

    def _force_finalize(self, fn, args, env, kernels, dynamic=False, prefer="(split"):
        """`fn` compiled with the grid-reduce candidate `prefer` names taken
        and `env` set: the wrapper code, the tree kernel's record and the
        forced finalize's declines. Numerics against today's compiled kernels
        (a bf16 total)."""
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref = torch.compile(fn)(*args)
        torch._dynamo.reset()
        recs = []
        seam = {"ST_FUSION_DECISION_BYPASS": "1", "ST_FUSION_DECISION_PREFER": prefer}
        with (
            mock.patch.dict(os.environ, {**seam, **env}),
            mock.patch.object(
                fusion, "_write_record", lambda r, suffix="": recs.append(r)
            ),
        ):
            tol = dict(rtol=2e-2, atol=2e-2)
            cfn = self._check(fn, args, 1, kernels, tol, dynamic, ref=ref)
            _, codes = run_and_get_code(cfn, *args)
        rec = next(r for r in fusion.shadow_log if r.status == "tree_fused")
        whys = [r["why"] for r in recs if r.get("disposition") == "declined"]
        code = "\n".join(c.split("\n", 1)[1] for c in codes)  # less the AOT id line
        return code, rec, sorted({w for w in whys if "forced finalize" in w})

    @parametrize("form", ["node", "wrapper"])
    def test_force_finalize(self, form):
        # ST_FORCE_FINALIZE builds a kernel's grid-reduced finalize as a graph
        # node (the member split in the scheduler once the plan is taken: the
        # kernel stores its partials to their own buffer and an ordinary
        # reduction kernel is the second stage) or in the wrapper
        # (ST_WRAPPER_FINALIZE=1's text); the request is in the plan record
        # only when the node form was asked
        x = torch.randn(65536, 256, device=GPU_TYPE, dtype=torch.bfloat16)
        w = torch.randn(256, device=GPU_TYPE)

        def fn(x, w):
            r = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
            return r, (x * r * w).to(torch.bfloat16).sum()

        code, rec, declined = self._force_finalize(fn, (x, w), {}, 1)
        self.assertTrue(any(m.startswith("grid_reduce:") for m in rec.moves), rec.moves)
        self.assertNotIn("forced_finalize", rec.fingerprint)
        self.assertIn(".sum(dim=0)", code)
        env = {"ST_FORCE_FINALIZE": form}
        kernels = 2 if form == "node" else 1
        forced, rec, declined = self._force_finalize(fn, (x, w), env, kernels)
        self.assertFalse(declined)
        if form == "node":
            want = {"asked": "node", "form": "node"}
            self.assertEqual(rec.fingerprint["forced_finalize"], want)
            self.assertFalse(any(m.startswith("grid_reduce:") for m in rec.moves))
            self.assertNotIn(".sum(dim=0)", forced)
            self.assertNotIn("workspace", forced)
        else:
            self.assertNotIn("forced_finalize", rec.fingerprint)
            env = {"ST_WRAPPER_FINALIZE": "1"}
            old, _, _ = self._force_finalize(fn, (x, w), env, 1)
            self.assertEqual(forced, old)
            self.assertEqual(forced, code)
        torch._dynamo.reset()
        with mock.patch.dict(os.environ, {"ST_FORCE_FINALIZE": "graph"}):
            with self.assertRaisesRegex(Exception, "node or wrapper"):
                torch.compile(fn)(x, w)

    @parametrize(
        "case,why",
        [
            ("ragged", "rows are not a static multiple of the chunk"),
            ("dynamic", "rows are not a static multiple of the chunk"),
            ("pair", "the finalize of a lowering-split pair is absorbed"),
            ("chunked", "the chunked spelling"),
        ],
    )
    def test_force_finalize_node_declines(self, case, why):
        # a wrapper finalize the forced node form does not cover keeps its
        # kernel, text and all, and says why in the plan record and in a
        # disposition: never another form in silence
        rows = 65536 if case == "dynamic" else 65544
        x = torch.randn(rows, 256, device=GPU_TYPE)
        w = torch.randn(256, device=GPU_TYPE)

        def total(x, w):
            r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
            return r, (x * r * w).sum()

        fn = total if case in ("ragged", "dynamic") else t6_rms_col
        prefer = "(chunked" if case == "chunked" else "(split"
        kw = dict(dynamic=case == "dynamic", prefer=prefer)
        code, _, _ = self._force_finalize(fn, (x, w), {}, 1, **kw)
        env = {"ST_FORCE_FINALIZE": "node"}
        forced, rec, declined = self._force_finalize(fn, (x, w), env, 1, **kw)
        self.assertEqual(forced, code)
        self.assertEqual(len(declined), 1, declined)
        self.assertIn(why, declined[0])
        want = {"asked": "node", "form": "wrapper", "why": declined[0]}
        self.assertEqual(rec.fingerprint["forced_finalize"], want)

    def test_force_finalize_node_no_undo(self):
        # the split in the scheduler has no undo: members that no longer plan
        # after it (planted) stand unfused, by name, with the same numerics
        x = torch.randn(65536, 256, device=GPU_TYPE)
        w = torch.randn(256, device=GPU_TYPE)

        def fn(x, w):
            r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
            return r, (x * r * w).sum()

        split, plan = fusion.split_reduction_in_scheduler, fusion.plan_or_decline
        was_split = []

        def split_once(*a):
            was_split.append(a[1].get_name())
            return split(*a)

        def plan_after(*a, **kw):
            return (None, "planted") if was_split else plan(*a, **kw)

        recs = []
        fusion.shadow_log.clear()
        env = {"ST_FUSION_DECISION_BYPASS": "1", "ST_FUSION_DECISION_PREFER": "(split"}
        with (
            mock.patch.dict(os.environ, {**env, "ST_FORCE_FINALIZE": "node"}),
            mock.patch.object(
                fusion, "_write_record", lambda r, suffix="": recs.append(r)
            ),
            mock.patch.object(fusion, "split_reduction_in_scheduler", split_once),
            mock.patch.object(fusion, "plan_or_decline", plan_after),
        ):
            out, codes = run_and_get_code(torch.compile(fn), x, w)
        self.assertEqual(len(was_split), 1, was_split)
        self._close(out, fn(x, w), dict(rtol=1e-3, atol=1e-2))
        whys = [r["why"] for r in recs if r.get("disposition") == "declined"]
        planted = "after the split the members do not plan: planted"
        self.assertTrue(any(planted in why for why in whys), whys)
        self.assertFalse([r for r in fusion.shadow_log if r.status == "tree_fused"])
        self.assertGreater(len(kernel_names(codes)), 2)

    @mock.patch.dict(
        os.environ,
        {"ST_FUSION_DECISION_BYPASS": "1", "ST_FUSION_DECISION_PREFER": "split"},
    )
    @parametrize("max_autotune", [False, True])
    def test_configs_superset_of_inductor(self, max_autotune):
        # a tree-planned kernel whose hints Inductor's generator accepts: under
        # max_autotune it lists every config that generator produces (enforced
        # as the old path did); without, the list is no larger than Inductor's
        # own for the hints and leads with the analysis's primary
        # (triton_emit.default_list)
        bf = torch.bfloat16
        args = tuple(
            torch.randn(*shape, device=GPU_TYPE, dtype=bf)
            for shape in ((8191, 96), (8191, 96), (96,), (96,), (8191, 96), (8191, 96))
        )
        # a mechanics test of the generalized kernel's list: the split
        # spelling is forced through the decision's seam (the model ranks
        # the chunked spelling first on this tree; the arbiter's question)
        seam = {"ST_FUSION_DECISION_BYPASS": "1", "ST_FUSION_DECISION_PREFER": "split"}
        with (
            inductor_config.patch(
                {"triton.schedule_tree_mode": "take_all", "max_autotune": max_autotune}
            ),
            mock.patch.dict(os.environ, seam),
        ):
            cfn = torch.compile(stacked_rmsnorm_bwd, fullgraph=True)
            fusion.shadow_log.clear()
            _, codes = run_and_get_code(cfn, *args)
        recs = [
            r
            for r in fusion.shadow_log
            if r.fingerprint and r.fingerprint.get("configs")
        ]
        fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
        self.assertTrue(fused)
        if not recs:
            # the hook took a spelling whose configs are Inductor's (the
            # chunked one): nothing of the realization's to list
            for r in fused:
                self.assertTrue(r.fingerprint.get("inductor_configs"), r.kernel_name)
            return
        for rec in recs:
            fp = rec.fingerprint
            self.assertTrue(fp["inductor_configs"], rec.kernel_name)
            src = codes[0][codes[0].index(f"def {rec.kernel_name}") - 4000 :]
            start = src.index("configs=[")
            listed = ast.literal_eval(
                src[start + len("configs=") : src.index("],", start) + 1]
            )
            if max_autotune:
                for c in fp["inductor_configs"]:
                    self.assertIn(c, listed, rec.kernel_name)
            else:
                # the analysis's entries only: the primary, its warps-only
                # and single-halved-block neighbours, and Inductor's own
                primary = fp["configs"][0]
                self.assertEqual(listed[0], primary, rec.kernel_name)
                blocks = [k for k in primary if k.endswith("BLOCK")]
                for c in listed[1:]:
                    same_keys = set(c) == set(primary)
                    differ = [k for k in primary if c.get(k) != primary[k]]
                    warps_only = same_keys and differ == ["num_warps"]
                    half_block = (
                        same_keys
                        and len(differ) == 1
                        and differ[0] in blocks
                        and 2 * c[differ[0]] == primary[differ[0]]
                    )
                    self.assertTrue(
                        warps_only or half_block or c in fp["inductor_configs"],
                        (rec.kernel_name, c),
                    )
                for c in fp["inductor_configs"]:
                    self.assertIn(c, listed, rec.kernel_name)
            for c in listed:
                for k, v in fp["min_blocks"].items():
                    self.assertGreaterEqual(c.get(k, v), v, (rec.kernel_name, c))

    def test_t2_chunk(self):
        args = (
            torch.randn(2048, 8192, device=GPU_TYPE, dtype=torch.bfloat16),
            torch.randn(2048, 8192, device=GPU_TYPE, dtype=torch.bfloat16),
            torch.randn(8192, device=GPU_TYPE, dtype=torch.bfloat16),
        )
        # bf16 output: compare with today's compiled kernels (same fp32 math;
        # the autotuned lane block sets the fp32 summation order, one bf16 ulp)
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref = torch.compile(t2_chunk)(*args)
        torch._dynamo.reset()
        self._check(t2_chunk, args, 1, 1, ref=ref, tol=dict(rtol=1e-2, atol=2e-2))

    @parametrize("dynamic", [False, True])
    @parametrize("rows", [32768, 30001])  # 30001: ragged last row chunk
    def test_t6_rms_col(self, dynamic, rows):
        args = (
            torch.randn(rows, 768, device=GPU_TYPE),
            torch.randn(768, device=GPU_TYPE),
        )
        # static rows that are a multiple of the chunk take the node form
        # (MO2): the tree kernel and the finalize as a graph node; ragged or
        # dynamic rows the wrapper finalize (the lowering's split finalize
        # absorbed), one kernel
        node = not dynamic and rows == 32768
        cfn = self._check(t6_rms_col, args, 1, 2 if node else 1, dynamic_dim0=dynamic)
        if dynamic:
            alt = (args[0][:16000], args[1])  # not a multiple of the row chunk
            self._close(cfn(*alt), t6_rms_col(*alt), dict(rtol=1e-3, atol=1e-2))

    def test_t6_softmax_col(self):
        # three dependent passes (max, exp-sum, the column sum). The looped
        # split construction's second pass re-reads x on chip: priced at the
        # L2 rate it is under the margin (section 3f; forced it measured
        # 125 -> 95 us, the sides' own latency, which is not priced:
        # FABLE_CONSULT_3). The chunked persistent kernel (the columns in
        # registers, one pass) is taken as the node form (table8: 126 -> 69 us).
        x = torch.randn(32768, 768, device=GPU_TYPE)
        out, names, fused, _ = self._decision(t6_softmax_col, (x,))
        self.assertEqual((len(names), len(fused)), (2, 1), [r.estimate for r in fused])
        split = fused[0].estimate.split("(split 16): ", 1)[1].split("|")[0]
        # the looped split construction's re-read is priced at the realized
        # pick (the generator's primary: XBLOCK 16 x R0_BLOCK 32 at 16 warps,
        # 4 programs per SM, 528 resident, a 24.75 MB footprint on chip): ok;
        # the chunked node form (no re-read) is the take either way
        self.assertIn("ok saved", split)
        self.assertIn("re-reads 8.8 MB on chip", split)
        self.assertIn("node form: saved", fused[0].estimate)
        self._close(out, t6_softmax_col(x), dict(rtol=1e-3, atol=1e-2))

    def test_t6_rownorm_col(self):
        x = (
            torch.rand(32768, 768, device=GPU_TYPE) + 0.5
        )  # keep row sums away from zero
        self._check(t6_rownorm_col, (x,), 1, 2)  # the node form: + its finalize

    @inductor_config.patch(split_reductions=False)
    @parametrize("dynamic", [False, True])
    @parametrize("rows", [32768, 30001])  # 30001: ragged last row chunk
    def test_t6_split_move(self, dynamic, rows):
        # the lowering did not split the column sum: the tree does (grid part +
        # partial workspace), and the finalize is a wrapper-side reduction
        args = (
            torch.randn(rows, 768, device=GPU_TYPE),
            torch.randn(768, device=GPU_TYPE),
        )
        cfn = self._check(t6_rms_col, args, 1, 1, dynamic_dim0=dynamic)
        if dynamic:
            for n in (16000, 100):  # ragged, and fewer rows than one chunk
                alt = (args[0][:n], args[1])
                self._close(cfn(*alt), t6_rms_col(*alt), dict(rtol=1e-3, atol=1e-2))

    def test_node_form_refreshes_the_finalize_container(self):
        # ig_stories_tray 003 under the wave-time predicate: the node form
        # re-split a lowering-split pair in place (the finalize over 1024
        # parts), but the finalize sat in one of Inductor's fused nodes with
        # its epilogue, grouped at the lowering's 128 parts; Inductor's
        # codegen of that container split the finalize's ranges against the
        # stale group ("expected dynamic shapes when split fails"). Here the
        # column sum's finalize carries a pointwise epilogue (x 2 + 1) that
        # Inductor fuses into it; the node form is taken (32768 rows, a
        # multiple of the chunk) and the container is rebuilt
        args = (
            torch.randn(32768, 768, device=GPU_TYPE),
            torch.randn(768, device=GPU_TYPE),
        )
        fusion.shadow_log.clear()
        cfn = torch.compile(t6_rms_col_epilogue, fullgraph=True)
        out, codes = run_and_get_code(cfn, *args)
        self._close(out, t6_rms_col_epilogue(*args), dict(rtol=1e-3, atol=1e-2))
        tree = [r for r in fusion.shadow_log if r.status == "tree_fused"]
        self.assertTrue(tree, [(r.status, str(r.why)[:80]) for r in fusion.shadow_log])
        names = kernel_names(codes)
        self.assertEqual(len(names), 2, names)

    @parametrize("rows", [32768, 30001])
    def test_t6_presplit_column_sum(self, rows):
        # the lowering split the column sum (partial + finalize): the tree takes
        # the partial back as the unsplit reduction and re-splits it with its
        # own chunk (16 rows, Inductor's rsplit rule) in the chunked persistent
        # kernel: the 16 rows are the program's tile over the chunked grid dim
        # (x, XBLOCK pinned; Dim 6), the 768 columns are in registers (r0_, no
        # loop), one rsqrt. 32768 rows (a multiple of the chunk) take the node
        # form (MO2): the pair re-split in place to 2048 parts, the partial a
        # [2048, 768] buffer the kernel stores by program id and the finalize
        # an ordinary Triton reduction; the ragged 30001 keep the wrapper
        # finalize (the finalize absorbed, the partials in a workspace)
        args = (
            torch.randn(rows, 768, device=GPU_TYPE),
            torch.randn(768, device=GPU_TYPE),
        )
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            _, codes = run_and_get_code(torch.compile(t6_rms_col), *args)
        self.assertEqual(len(kernel_names(codes)), 3, kernel_names(codes))
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        cfn = torch.compile(t6_rms_col, fullgraph=True)
        out, codes = run_and_get_code(cfn, *args)
        names = kernel_names(codes)
        node = rows == 32768
        self.assertEqual(len(names), 2 if node else 1, names)
        tree = [r.kernel_name for r in fusion.shadow_log if r.status != "fallback"]
        self.assertEqual(names[:1], tree[:1], (names, tree))
        src = codes[0][codes[0].index(f"def {names[0]}") :]
        src = src[: src.index("\n\n\n")]
        self.assertEqual(src.count("for r0_offset in tl.range("), 0)
        self.assertIn("RSPLIT_SIZE : tl.constexpr", src)
        self.assertEqual(src.count("libdevice.rsqrt"), 1)
        self.assertEqual(".sum(dim=0)" in codes[0], not node)
        self.assertEqual("(2048, 768)" in codes[0], node)
        if node:
            self.assertIn("tl.program_id(0) + 0 * tl.num_programs(0)) * r0_numel", src)
            self.assertNotIn("ws_ptr", src)
        # the per-row rsqrt has one reader, the kernel's own column sum
        self.assertEqual(src.count("tl.store("), 1, src)
        self._close(out, t6_rms_col(*args), dict(rtol=1e-3, atol=1e-2))

    @parametrize("fn", [t6_rms_col, t6_rownorm_col])
    def test_t6_symbolic_rows_member_buffer_is_kernel_local(self, fn):
        # symbolic rows keep the wrapper finalize: the finalize is absorbed
        # and the partial is keyed by its output, not the column sum's. The
        # column sum is still one of the kernel's ops, so the per-row value it
        # alone reads is not allocated or stored
        args = [torch.rand(32768, 768, device=GPU_TYPE) + 0.5]
        if fn is t6_rms_col:
            args.append(torch.randn(768, device=GPU_TYPE))
        torch._dynamo.mark_dynamic(args[0], 0)
        out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        self.assertEqual(len(kernel_names(codes)), 1, kernel_names(codes))
        self.assertIn("ws_ptr", codes[0])
        self.assertEqual(codes[0].count("tl.store("), 1, codes[0])
        self.assertEqual(codes[0].count(f"= empty_strided_{GPU_TYPE}("), 1, codes[0])
        self._close(out, fn(*args), dict(rtol=1e-3, atol=1e-2))

    def test_split_partial_never_fuses_with_finalize(self):
        # colstat -> row: the only partner the split partial could take is its
        # own finalize (the row kernel depends on the finalize), so the tree
        # must leave today's three kernels alone
        def fn(x):
            return (x / x.sum(0, keepdim=True)).sum(1)

        args = (torch.rand(32768, 768, device=GPU_TYPE) + 0.5,)
        self._check(fn, args, 0, 3)

    @parametrize("bias", [False, True])
    @inductor_config.patch({"triton.mix_order_reduction": False})
    def test_split_partial_beside_a_row_reduction_of_equal_group(self, bias):
        # rmsnorm backward at 131072 x 1024 on H100: lowering split the weight
        # gradient's column sum into 128 chunks of 1024 rows, so the partial's
        # group (128 * 1024, 1024) equalled the row reduction's (131072, 1024)
        # and the post-pass skipped the pair as one Inductor had already seen.
        # With a bias (layernorm backward at 131072 x 512) there are two split
        # column sums, and Inductor fuses their partials with each other first
        from torch._inductor.choices import InductorChoices

        M, N, splits = 32768, 256, 128

        def split_factor(self, device, rnumel, numel, inner_reduction):
            return 1 if inner_reduction else splits

        def fn(x, w, gy):
            rms = torch.sqrt(torch.mean(x.square(), dim=-1, keepdim=True) + 1e-6)
            y = x / rms * w
            return torch.autograd.grad(y + b if bias else y, leaves, gy)

        x = torch.randn(M, N, device=GPU_TYPE, requires_grad=True)
        w = torch.randn(N, device=GPU_TYPE, requires_grad=True)
        b = torch.randn(N, device=GPU_TYPE, requires_grad=True)
        leaves = (x, w, b) if bias else (x, w)
        gy = torch.randn(M, N, device=GPU_TYPE)
        ref = fn(x, w, gy)
        said = []
        record = fusion.record_disposition

        def record_disposition(kind, name, why, **more):
            said.append((kind, name, why))
            record(kind, name, why, **more)

        with (
            mock.patch.object(InductorChoices, "reduction_split_factor", split_factor),
            mock.patch.object(fusion, "record_disposition", record_disposition),
        ):
            out, codes = run_and_get_code(torch.compile(fn), x, w, gy)
        self.assertNotIn("group", [why for _, _, why in said], said)
        self._close(out, ref, dict(rtol=1e-3, atol=1e-2))

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_sink_backward_unaligned_lane_segments_row_kernel(self):
        # GPT-OSS attention-sink softmax backward (the weird catalog's
        # A_sink_softmax_fwd_bwd form): the saved probabilities are fp32 with
        # a 1025-element row stride. The chunked spelling of the backward
        # measured a loss here (87.3 us against Inductor's 85.8 for the three
        # kernels it replaced) and was declined by the traffic term; the lane
        # spelling is the row kernel, one sink-grad partial per row: 112.6 us
        # against 235 + 22 + 17 us (H100 PCIe). The forward pair stays
        # Inductor's two kernels: the cat is saved for the backward, so its
        # breakpoint is not in the reducers' bodies and the fuse without a
        # cut is a sibling-tile kernel the issue term declines
        B, H, S = 2, 16, 1024

        def fn(scores, sinks, dp):
            x = torch.cat([scores, sinks.reshape(1, -1, 1, 1).expand(B, -1, S, 1)], -1)
            p = torch.softmax(x.float(), -1)[..., :-1].to(scores.dtype)
            return torch.autograd.grad(p, (scores, sinks), dp)

        scores = torch.randn(B, H, S, S, device=GPU_TYPE, dtype=torch.bfloat16)
        sinks = torch.randn(H, device=GPU_TYPE, dtype=torch.bfloat16)
        dp = torch.randn_like(scores)
        scores.requires_grad_()
        sinks.requires_grad_()
        args = (scores, sinks, dp)
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            _, off_codes = run_and_get_code(torch.compile(fn), *args)
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        # the lane spelling's codegen is the test, forced through the seam:
        # the model's default verdict on the first step (row sum + sink
        # partial) is a close call under the margin, not a take
        # (test_sink_row_kernel_default_verdict_is_a_close_call)
        with mock.patch.dict(os.environ, SINK_ROW_SEAM):
            out, codes = run_and_get_code(torch.compile(fn), *args)
        fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
        lanes = [
            r for r in fused if sum(m.startswith("grid_reduce:") for m in r.moves) == 2
        ]
        self.assertEqual(len(lanes), 1, [(r.kernel_name, r.moves) for r in fused])
        self.assertIn("softmax_backward", lanes[0].kernel_name)
        # Inductor's three backward kernels become the one row kernel; the
        # forward pair's own verdict (two kernels in default mode: the fuse
        # without a cut is a sibling-tile kernel the issue term declines) is
        # not asserted under the seam, which bypasses that term
        self.assertEqual(len(kernel_names(off_codes)), 5)
        bwd = [n for n in kernel_names(codes) if "softmax_backward" in n]
        self.assertEqual(len(bwd), 1, kernel_names(codes))
        self._close(out, fn(*args), dict(rtol=1e-2, atol=1e-2))

    @mock.patch.dict(
        os.environ,
        {"ST_FUSION_DECISION_BYPASS": "1", "ST_FUSION_DECISION_PREFER": "grid_reduce"},
    )
    def test_split_move_three_grid_trees_configure_zblock(self):
        # Longformer: a permuted clone and its column sum over (S, B). The
        # split move chunks S onto the grid; the clone's two column atoms (H,
        # D) are two more grid trees. Inductor's reduction generator names x
        # and y alone, which left ZBLOCK None in the signature; the
        # realization's own list names every grid block
        B, H, S, D = 8, 12, 1024, 64

        def fn(x):
            y = x.permute(2, 0, 1, 3).contiguous().view(S, B, H * D)
            return y, y.sum((0, 1), dtype=torch.float32)

        x = torch.randn(B, H, S, D, device=GPU_TYPE, dtype=torch.bfloat16)
        fusion.shadow_log.clear()
        out, codes = run_and_get_code(torch.compile(fn), x)
        fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
        self.assertTrue(fused, [(r.nodes, str(r.why)) for r in fusion.shadow_log])
        # the fused kernel's grid: the clone's two column atoms and the rows
        # (the hook picks the move; the three grid trees are what is checked)
        src = next(c for c in codes if f"def {fused[0].kernel_name}(" in c)
        if "ZBLOCK : tl.constexpr" in src:
            self.assertIn("'ZBLOCK': 1", src)
            self.assertEqual(fused[0].fingerprint["inductor_configs"], [])
        self._close(out, fn(x), dict(rtol=1e-2, atol=1e-2))

    @mock.patch.dict(
        os.environ,
        {"ST_FUSION_DECISION_BYPASS": "1", "ST_FUSION_DECISION_PREFER": "split"},
    )
    def test_split_move_pointwise_kernel_pins_the_chunk(self):
        # selu backward: a pointwise producer fused with the split partial of
        # its column sum. No loop dim, so the tree kernel takes Inductor's
        # pointwise heuristic; the partial store addresses the workspace by
        # program id along the chunked dim, so every autotune config has to
        # keep that dim's block at the chunk
        def selu_bwd(a, b):
            af, bf = a.float(), b.float()
            return torch.where(bf <= 0, af * 1.758 * torch.exp(bf), af * 1.0507)

        def fn(a, b):
            w = selu_bwd(a, b).to(torch.bfloat16)
            return w, w.sum(0, dtype=torch.float32)

        a = torch.randn(256, 512, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(256, 512, device=GPU_TYPE, dtype=torch.bfloat16)
        fusion.shadow_log.clear()
        out, codes = run_and_get_code(torch.compile(fn), a, b)
        src = next(c for c in codes if "ws_ptr" in c)
        self.assertIn("@tree_launch.pointwise(", src)
        # the chunk pin (and the lane floor on x) in the runtime's floors
        floors = ast.literal_eval(re.search(r"'min_blocks': (\{[^}]*\})", src).group(1))
        self.assertEqual(floors["YBLOCK"], 16, floors)
        # the kernel's autotuner, built here (compile workers keep theirs)
        pat = r"async_compile\.triton\('(\w+)', \'\'\'(.*?)\'\'\'"
        defs = re.findall(pat, src, re.DOTALL)
        name, ksrc = next(d for d in defs if "ws_ptr" in d[1])
        kernel = _load_triton_kernel_from_source(name, ksrc)
        self.assertEqual({c.kwargs["YBLOCK"] for c in kernel.configs}, {16})
        ref_w, ref_sum = fn(a, b)
        self._close(out[0], ref_w, dict(rtol=1e-2, atol=1e-2))
        # the fused kernel sums the fp32 values (Inductor's in-kernel bf16
        # cast is the upcast no-op), eager the bf16-rounded ones
        self._close(out[1], selu_bwd(a, b).sum(0), dict(rtol=1e-3, atol=1e-2))
        self._close(out[1], ref_sum, dict(rtol=1e-2, atol=0.5))

    @mock.patch.dict(
        os.environ,
        {"ST_FUSION_DECISION_BYPASS": "1", "ST_FUSION_DECISION_PREFER": "grid_reduce"},
    )
    @mock.patch.dict(
        os.environ,
        {"ST_FUSION_DECISION_BYPASS": "1", "ST_FUSION_DECISION_PREFER": "grid_reduce"},
    )
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_split_partial_slice_of_one_element(self):
        # rmsnorm rows with the total sum of the normalized output: the sum is
        # grid-reduced over the rows, and the partial of a program is one
        # element (every dim reduced), a [1, 1] tile stored at one address.
        # A mechanics test: the grid-reduce plan is forced through the
        # decision's seam (which plan the model ranks first is the
        # arbiter's question)
        def fn(x, w):
            xf = x.float()
            r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
            return r, (xf * r * w).to(torch.bfloat16).sum()

        x = torch.randn(32768, 512, device=GPU_TYPE, dtype=torch.bfloat16)
        w = torch.randn(512, device=GPU_TYPE)
        fusion.shadow_log.clear()
        out, codes = run_and_get_code(torch.compile(fn), x, w)
        fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
        self.assertTrue(any("grid_reduce:" in m for r in fused for m in r.moves), fused)
        self.assertTrue(any("ws_ptr" in c for c in codes))
        # the bf16 sum's partial is accumulated and stored in fp32, the
        # workspace's dtype (loopir.verify's rule); the finalize casts
        for r in fused:
            self.assertEqual(loopir.verify(r.program, parity=True), [])
        self.assertTrue(
            any("ws_ptr" in c and ".to(torch.bfloat16)" in c for c in codes)
        )
        self._close(out, fn(x, w), dict(rtol=1e-2, atol=1e-2))

    def test_split_partials_of_two_dtypes(self):
        # heldout DISTILBERT_CE_80X.md's second defect, every HF LM loss with
        # a mean cross entropy (28 of 60 held-out graphs): the pair of the
        # per-token online-softmax stats and the per-group NLL sum (fp32)
        # beside the `target != -100` count (int64); the grid-reduce split
        # form stores both as partials, and Emitter.declare asked
        # KernelArgs.workspace for a second workspace of the other dtype (one
        # workspace per kernel: its existing_arg assertion raised). Forced
        # through the seam (the decision is the arbiter's): one byte
        # workspace, each partial behind a pointer cast to its dtype
        def fn(logits, target):
            lf = logits.float()
            m = lf.amax(-1, keepdim=True)
            lse = (lf - m).exp().sum(-1, keepdim=True).log() + m
            picked = lf.gather(-1, target.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            valid = target != -100
            nll = torch.where(valid, lse.squeeze(-1) - picked, torch.zeros_like(picked))
            return nll.sum(-1), valid.sum(-1)

        G, T, Vv = 4, 8192, 1024
        logits = torch.randn(G, T, Vv, device=GPU_TYPE, dtype=torch.bfloat16)
        target = torch.randint(0, Vv, (G, T), device=GPU_TYPE)
        target[:, ::7] = -100
        seam = {"ST_FUSION_DECISION_BYPASS": "1", "ST_FUSION_DECISION_PREFER": "split"}
        with (
            inductor_config.patch({"triton.schedule_tree_mode": "take_all"}),
            mock.patch.dict(os.environ, seam),
        ):
            fusion.shadow_log.clear()
            out, codes = run_and_get_code(torch.compile(fn), logits, target)
        fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
        self.assertTrue(
            any("grid_reduce:" in m for r in fused for m in r.moves),
            [(r.status, r.moves, r.why) for r in fusion.shadow_log],
        )
        for r in fused:
            self.assertEqual(loopir.verify(r.program, parity=True), [])
        src = "\n".join(codes)
        self.assertIn("to(tl.pointer_type(tl.float32))", src)
        self.assertIn("to(tl.pointer_type(tl.int64))", src)
        self.assertIn(".view(torch.int64)", src)
        self._close(out, fn(logits, target), dict(rtol=1e-3, atol=1e-2))

    @mock.patch.dict(
        os.environ,
        {"ST_FUSION_DECISION_BYPASS": "1", "ST_FUSION_DECISION_PREFER": "grid_reduce"},
    )
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_consumer_of_absorbed_finalize_declines(self):
        # a channels-last batchnorm-like backward (sum_sum_c0554ca7f4d6): two
        # column sums whose lowering-split finalizes the tree absorbs (the
        # wrapper sums the partials after the kernel), then a pointwise
        # consumer of both sums. Fusing the consumer in would read, inside
        # the kernel, what the wrapper writes after it
        def fn(a0, a1, a2, a3, a4, a5):
            col = (1, 160, 1, 1)
            h = (a1 - a2) * a3 * a4.view(160, 1, 1) + a5.view(160, 1, 1)
            h = h.to(torch.bfloat16).float()
            sg = torch.sigmoid(h)
            y = (a0[:, 160:].float() * sg * (h * (1 - sg) + 1)).to(torch.bfloat16)
            y = y.float()
            s1 = y.sum((0, 2, 3))
            d = a1.float() - a2
            s2 = (y * d).sum((0, 2, 3))
            w3 = a3.view(160)
            c = d * (s2 * 2**-13 * w3 * w3).view(col) + (s1 * 2**-13).view(col)
            return s1, s2 * w3, ((y - c) * (w3 * a4).view(col)).to(torch.bfloat16)

        nhwc = dict(device=GPU_TYPE, dtype=torch.bfloat16)
        args = (
            torch.randn(128, 320, 8, 8, **nhwc).to(memory_format=torch.channels_last),
            torch.randn(128, 160, 8, 8, **nhwc).to(memory_format=torch.channels_last),
            torch.randn(1, 160, 1, 1, device=GPU_TYPE),
            torch.randn(1, 160, 1, 1, device=GPU_TYPE),
            torch.randn(160, device=GPU_TYPE),
            torch.randn(160, device=GPU_TYPE),
        )
        # mode off recomputes y from the bf16 h buffer inside the sum kernel
        # with the same elided bf16 cast as the tree kernel: the sums agree
        # with off to summation order, with eager to the rounding of y
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref = torch.compile(fn)(*args)
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        out, codes = run_and_get_code(torch.compile(fn), *args)
        # when the sums are grid-reduced, their finalizes are the wrapper's
        # and the consumer stays out of that kernel (try_fuse's absorbed
        # finalize check); on the integrated tree the realizer takes the
        # plain fusion for this channels-last pair, so the check's trigger
        # is the numerics against mode off
        src = next((c for c in codes if "ws_ptr" in c), None)
        if src is not None:
            self.assertIn(".sum(dim=0)", src)
        self._close(out, ref, dict(rtol=1e-3, atol=1e-2))
        self._close(out, fn(*args), dict(rtol=1e-2, atol=1.0))

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_masked_load_invariant_along_a_loop_axis(self):
        # GQA rope on rmsnormed q / k: the k path is
        # repeated over 2 query heads, a loop axis the fused kernel keeps
        # beside the 128-wide tile. The rotary half's predicated weight load
        # spans the tile alone, so TritonKernel keeps it [1, 1, R0_BLOCK] with
        # no x mask (invariant along the loop axis); the program's lanes agree.
        # bf16 results move with the launched config, so both compiles are
        # pinned to one listed config
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner

        S = 1000

        def rope(x, w, cos, sin, heads):
            xf = x.view(1, S, heads, 128).float()
            r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
            y = (w * (xf * r).to(torch.bfloat16)).permute(0, 2, 1, 3)
            rot = torch.cat([-y[..., 64:], y[..., :64]], -1)
            return y * cos.unsqueeze(1) + rot * sin.unsqueeze(1)

        def fn(q, wq, cos, sin, k, wk):
            yq = rope(q, wq, cos, sin, 16)
            yk = rope(k, wk, cos, sin, 8)
            rep = yk.unsqueeze(2).expand(1, 8, 2, S, 128)
            return yq, yk, rep.reshape(1, 16, S, 128)

        bf = dict(device=GPU_TYPE, dtype=torch.bfloat16)
        args = (
            torch.randn(S, 2048, **bf),
            torch.randn(128, **bf),
            torch.randn(1, S, 128, **bf),
            torch.randn(1, S, 128, **bf),
            torch.randn(S, 1024, **bf),
            torch.randn(128, **bf),
        )
        pinned = {}

        def bench(self, launcher, *args, **kwargs):
            cfg = launcher.config
            hit = (cfg.kwargs.get("XBLOCK"), cfg.num_warps) == (1, 2)
            pinned[self.fn.__name__] = pinned.get(self.fn.__name__, False) or hit
            return 2.0 - hit

        def reductions_pinned():
            got = [v for k, v in pinned.items() if k.startswith("triton_per_")]
            pinned.clear()
            return len(got) == 2 and all(got)

        with mock.patch.object(CachingAutotuner, "bench", bench):
            with inductor_config.patch({"triton.schedule_tree_fusion": False}):
                ref = torch.compile(fn)(*args)
            self.assertTrue(reductions_pinned())
            torch._dynamo.reset()
            fusion.shadow_log.clear()
            out, codes = run_and_get_code(torch.compile(fn), *args)
            self.assertTrue(reductions_pinned())
        fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
        self.assertTrue(fused, [(r.nodes, str(r.why)) for r in fusion.shadow_log])
        src = "\n".join(codes)
        masks = re.findall(r"\[1, 1, R0_BLOCK\]\)\), (\w+), eviction_policy", src)
        self.assertEqual(len(masks), 2)
        for m in masks:  # the cat predicate alone
            self.assertRegex(src, rf"\b{m} = \w+ (<|>=) \w+\n")
        ulp = torch.finfo(torch.bfloat16).eps
        for o, r in zip(out, ref):
            top = max(o.abs().max().item(), r.abs().max().item())
            atol = 2 * ulp * 2.0 ** math.floor(math.log2(top))
            self.assertEqual(o.float(), r.float(), rtol=0, atol=atol)
        self._close(out, fn(*args), dict(rtol=2e-2, atol=0.1))  # eager: bf16 ops

    @mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    def test_masked_gathered_load_lanes_under_two_reduction_dims(self):
        # one cat arm gathers a table through a per-row index, so the gathered
        # address is the index temporary alone and TritonKernel keeps the load
        # invariant along both reduction dims: its masks are the ones the
        # temporary carries (xmask from the index load along the per-program
        # grid dim, and the cat predicate), not the mask of the reduction dim
        # the predicate spans. The price declines this fuse, hence the bypass
        B, L, D, V = 37, 9, 48, 301

        def fn(tab, idx, y):
            t = torch.cat([tab[idx][:, None, None].expand(B, 3, D), y], 1)
            s = t.sum(-1)
            return s, s.sum(-1)

        args = (
            torch.randn(V, device=GPU_TYPE),
            torch.randint(0, V, (B,), device=GPU_TYPE),
            torch.randn(B, L, D, device=GPU_TYPE),
        )
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref = torch.compile(fn)(*args)
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        out, codes = run_and_get_code(torch.compile(fn), *args)
        fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
        self.assertTrue(fused, [(r.nodes, str(r.why)) for r in fusion.shadow_log])
        src = "\n".join(codes)
        gathered = re.findall(
            r"tl\.load\(in_ptr0 \+ \(tl\.broadcast_to\(\w+, \[1, R0_BLOCK\]\)\), (.+?), eviction_policy",
            src,
        )
        # one load a text: the padded one and, under ST_MULTI_TEXT, the walked
        self.assertTrue(gathered, src)
        for mask in gathered:
            self.assertRegex(mask, r"^(xmask & \w+|\w+ & xmask)$")
            self.assertNotIn("r0_mask", mask)
        self._close(out, ref, dict(rtol=1e-4, atol=1e-3))
        self._close(out, fn(*args), dict(rtol=1e-4, atol=1e-3))

    # ---- the hook: named terms per candidate (MIXORDER_FP_PLAN.md section 3);
    # every constant has a negative control that flips a known decision

    def _decision(
        self, fn, args, mode="take_all", attrs=None, patch=None, fullgraph=True
    ):
        """Compile in `mode` with the fusion decision's constants patched: the kernel
        names, the post-pass's fused records and its estimate declines."""
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        # the post-pass logs a declined pair (no record: the pair's nodes
        # keep their own kernels); the estimate is in that line
        logged = []
        handler = logging.Handler()
        handler.emit = lambda r: logged.append(r.getMessage())  # type: ignore[method-assign]
        logger = logging.getLogger("torch._inductor.schedule_tree.fusion")
        logger.addHandler(handler)
        level = logger.level
        logger.setLevel(logging.DEBUG)
        try:
            with (
                inductor_config.patch(
                    {
                        "triton.schedule_tree_mode": mode,
                        "force_disable_caches": True,
                        **(patch or {}),
                    }
                ),
                unittest.mock.patch.multiple(
                    cost, **(attrs or {"SECTOR": cost.SECTOR})
                ),
            ):
                out, codes = run_and_get_code(
                    torch.compile(fn, fullgraph=fullgraph), *args
                )
        finally:
            logger.removeHandler(handler)
            logger.setLevel(level)
        fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
        declined = [
            m
            for m in logged
            if "rejected" in m or "saving bound" in m or "no realization" in m
        ]
        return out, kernel_names(codes), fused, declined

    def test_guard_occupancy_q5(self):
        # Q5 (CENSUS_CATALOG 0.35x): fusing the grouped amax into the row sum
        # saves the amax's 16 KB re-read of the sums and nothing else, and
        # runs 64 programs where the sum had 4096: at 64 / 132 of the SMs the
        # 32 MB cost twice (and 64 programs cannot carry its round trips).
        # Control: the two guards that name it lifted (with the wave factor,
        # the occupancy guard's term) and the margin at even (the fusion
        # saves one launch on 32 MB, 6.6 MB at the measured bandwidth, under
        # the 1.2 margin on its own), and it fuses.
        x = torch.randn(4096, 4096, device=GPU_TYPE, dtype=torch.bfloat16)
        out, names, fused, declined = self._decision(q5_sum_group_amax, (x,))
        self.assertEqual((len(names), fused), (2, []))
        # the amax side runs under a wave too, so occupancy is not the
        # difference (the guard is relative, section 3g): the wave factor
        # the plain fusion holds the sum's 4096 rows inside the amax's 64
        # programs (a 64-row tile under the column loop): the planner names
        # that collapse ahead of the decision (realization.collapsed), so
        # only the grid-reduce candidate is priced, and declined
        self.assertTrue(declined, declined)
        self.assertIn("fuse: collapsed: 64 programs on", declined[0])
        self._close(out, q5_sum_group_amax(x), dict(rtol=1e-3, atol=1e-2))
        # the guards lifted and the margin at even: the collapse is not a
        # guard, so the plain fusion is still not realized; whatever fuses
        # is the grid-reduce move's
        out, names, fused, _ = self._decision(
            q5_sum_group_amax,
            (x,),
            attrs={"GUARDS": ("amplification", "state"), "MARGIN": 1.0},
        )
        plain = [r for r in fused if not any("grid_reduce:" in m for m in r.moves)]
        self.assertFalse(plain, [(r.programs, r.moves) for r in fused])

    def test_guard_occupancy_wave(self):
        # a row stat over 262144 columns and the column sum of the normalized
        # rows, 64 rows: the column sum grid-reduced across the 64 rows gives
        # 4 programs (the row stat cannot be grid-reduced: the column sum
        # reads it); at 4 / 132 of the SMs its bytes cost 33x and the fusion
        # loses. Its second pass re-reads x from DRAM (16 MB per program is
        # on no chip), so by bytes it saves nothing either: the control
        # lifts the occupancy guard (and with it the wave factor) and the
        # latency guard and the margin, and it fuses on 4 programs (the
        # state guard stays: the chunked construction holds the 262144
        # columns per program).
        x = torch.randn(64, 262144, device=GPU_TYPE)

        def f(x):
            return (x * torch.rsqrt(x.pow(2).mean(1, keepdim=True))).sum(0)

        # the row stat stays one node (the lowering would split it)
        patch = {"split_reductions": False}
        out, names, fused, declined = self._decision(f, (x,), "additive", patch=patch)
        self.assertEqual(fused, [], [r.estimate for r in fused])
        self.assertTrue(
            declined and "collapsed: 4 programs" in declined[0],
            declined,
        )
        self._close(out, f(x), dict(rtol=1e-3, atol=1e-1))
        # the forced collapse: the guards and the margin lifted, the planner's
        # collapse rule (realization.collapsed) out of the way, and the
        # emission invariant that restates it for a 4-program launch over
        # 262144 columns per member off, for this call alone; the decision
        # itself still picks the candidate (its forced mode would take the
        # first spelling, whose lowering is not this test's)
        with mock.patch.object(fusion, "collapsed", lambda *a: None):
            out, names, fused, _ = self._decision(
                f,
                (x,),
                "additive",
                patch={**patch, "triton.schedule_tree_invariants": False},
                attrs={"GUARDS": ("amplification", "state"), "MARGIN": 0.0},
            )
        self.assertEqual(len(fused), 1, [r.why for r in fusion.shadow_log])
        self.assertLess(fused[0].programs, 64)

    def test_repeated_pair_reuses_its_decline(self):
        # the internal corpus repeats a tower's pair hundreds of times per
        # graph, each re-planned to the same decline (TODO.md 5): two
        # independent copies of Q5 (the row sums and the grouped amax of
        # their results), sharing no buffer so Inductor's own fuser keeps
        # them apart. The first pair's plain spelling is declined by the
        # collapse rule on the structure's program count, before any
        # realization, and its grid-reduce spellings by the estimate; the
        # second pair has the first's key (the bodies with the buffers
        # renamed, dtypes, outputs) and reuses the decline
        x = torch.randn(4096, 4096, device=GPU_TYPE, dtype=torch.bfloat16)
        y = torch.randn(4096, 4096, device=GPU_TYPE, dtype=torch.bfloat16)

        def f(x, y):
            return q5_sum_group_amax(x), q5_sum_group_amax(y)

        keys, planned, realized = [], [], []
        orig_key, orig_try = fusion._pair_key, fusion._try_fuse
        orig_real = fusion.realize_inductor

        def spy_key(*a, **kw):
            key = orig_key(*a, **kw)
            keys.append(key)
            return key

        def spy_try(scheduler, a, b, *rest, **kw):
            planned.append((a.get_name(), b.get_name()))
            return orig_try(scheduler, a, b, *rest, **kw)

        def spy_real(kernel, *a, **kw):
            programs = realization.structure_programs(kernel)
            realized.append((len(kernel.members), programs))
            return orig_real(kernel, *a, **kw)

        with (
            mock.patch.object(fusion, "_pair_key", spy_key),
            mock.patch.object(fusion, "_try_fuse", spy_try),
            mock.patch.object(fusion, "realize_inductor", spy_real),
            mock.patch.object(realization, "realize_inductor", spy_real),
            self.assertLogs("torch._inductor.schedule_tree", level="DEBUG") as cm,
        ):
            out, names, fused, declined = self._decision(f, (x, y))
        self._close(out, f(x, y), dict(rtol=1e-3, atol=1e-2))
        self.assertEqual(fused, [], [r.estimate for r in fused])
        # two pairs keyed, one key, one planned: the second reused the decline
        self.assertEqual(len(keys), 2, keys)
        self.assertIsNotNone(keys[0])
        self.assertEqual(keys[0], keys[1])
        self.assertEqual(len(planned), 1, planned)
        reused = [m for m in cm.output if "rejected as" in m and " was: " in m]
        self.assertTrue(reused, [m[:200] for m in cm.output if "rejected" in m][:6])
        self.assertIn("collapsed: 64 programs", reused[0])
        # no pair's plain spelling under a wave was realized: its decline is
        # the structure's (a chunked spelling's count is the realization's)
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        under = [r for r in realized if r[0] >= 2 and r[1] is not None and r[1] < sms]
        self.assertFalse(under, realized)

    def test_grid_collapse_declines(self):
        # DistilBert's masked-LM loss (heldout DISTILBERT_CE_80X.md): the
        # row stats of the logits (32768 rows) and the NLL sum over the rows
        # in 4 groups. The plain fusion's grid is the one atom both share,
        # the 4 groups; the rows the NLL member reduces loop inside each
        # program, so the stats' logits stream through 4 of 132 SMs (80x
        # Inductor; the cost model's occupancy guard is relative to the
        # sides and the NLL side has 4 programs too). The realizer names the
        # collapse instead of realizing it, ahead of any decision; what
        # fuses, if anything, is the grid-reduce move's kernel, the rows
        # across programs
        from torch._inductor.runtime.hints import DeviceProperties

        x = torch.randn(4, 8192, 1024, device=GPU_TYPE, dtype=torch.bfloat16)
        idx = torch.randint(0, 1024, (4, 8192, 1), device=GPU_TYPE)

        def f(x, idx):
            lse = torch.logsumexp(x.float(), -1)
            picked = x.float().gather(-1, idx).squeeze(-1)
            return (lse - picked).sum(1)

        named = []
        orig = realization.collapsed

        def spy(*args):
            why = orig(*args)
            if why is not None:
                named.append(why)
            return why

        patch = {"split_reductions": False}
        with mock.patch.object(fusion, "collapsed", spy):
            out, names, fused, declined = self._decision(f, (x, idx), patch=patch)
        self.assertTrue(
            any(w.startswith("collapsed: 4 programs") for w in named), named
        )
        sms = DeviceProperties.create(x.device).multi_processor_count
        self.assertFalse([r.programs for r in fused if r.programs < sms])
        self._close(out, f(x, idx), dict(rtol=1e-3, atol=1e-1))

    @parametrize("seed", [161, 327, 523])
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_fuzz_welford_outputs_share_one_accumulator(self, seed):
        # the fuzzer's no_block1_loop seeds (st-ideal/invariants, 600-seed
        # sweep): var_mean is one scheduler node per output (mean, m2,
        # weight), each a welford member, and the live count took three
        # accumulator sets where the codegen carries one; the looped tree
        # was held at block 1 with 4 elements per thread while the budget
        # was spent on the phantom carries. The check is the invariant's:
        # no looped tree at block 1 in every candidate under 8 elements per
        # thread per step of the primary
        def s161(a0):
            t1 = torch.sigmoid(a0)
            t2_var, t2 = torch.var_mean(t1.float(), dim=[1, 2], keepdim=False)
            return (t1, t2)

        def s327(a0):
            t0_var, t0 = torch.var_mean(a0.float(), dim=[0], keepdim=True)
            t2_var, t2 = torch.var_mean(a0.float(), dim=[0], keepdim=True)
            return (t0, t2)

        def s523(a0, a1):
            t0 = torch.nn.functional.pad(a0, (2, 0))
            t1 = t0 * 2
            t3_var, t3 = torch.var_mean(t1.float(), dim=[0, 2], keepdim=False)
            return (t1, t3)

        bf, hf = torch.bfloat16, torch.float16
        cases = {
            161: (s161, (torch.randn(2, 256, 256, 2, device=GPU_TYPE).to(bf),)),
            327: (s327, (torch.randn(129, 33, device=GPU_TYPE).to(hf),)),
            523: (
                s523,
                (
                    torch.randn(96, 8, 256, device=GPU_TYPE),
                    torch.randn(96, 8, 258, device=GPU_TYPE),
                ),
            ),
        }
        fn, args = cases[seed]
        captured, shaped = [], []
        orig = realization.realize_inductor

        def hook(*a, **kw):
            real, why = orig(*a, **kw)
            if real is not None and real.inductor.configs is not None:
                captured.append(real.inductor.configs)
            elif real is not None:
                shaped.append(real)
            return real, why

        # the post-pass holds the name it imported
        with (
            mock.patch.object(realization, "realize_inductor", hook),
            mock.patch.object(fusion, "realize_inductor", hook),
        ):
            out = torch.compile(fn, fullgraph=True)(*args)
        self._close(out, fn(*args), dict(rtol=1e-2, atol=1e-2))
        if seed == 523 and not captured:
            # the planner's own candidates exist only where a store runs
            # across the kernel lane: Inductor's split of this welford (4
            # partials of [8] per output, a 4-byte run per program) on 132
            # SMs; Inductor's split heuristic reads the SM count, and on 148
            # SMs (B200) it keeps one unsplit looped welford, whose
            # realization is Inductor-shaped with Inductor's own config list
            # (configs None). Nothing to check there but that it was that
            self.assertTrue(shaped)
            self.assertTrue(all(r.inductor.store_lane is None for r in shaped))
            return
        self.assertTrue(captured)
        if seed == 161:
            # a split welford in up to three stages (reduce, combine,
            # combine) in one kernel: one accumulator set per stage and the
            # step's load, live 10 at most (28 with every output counted);
            # at the corrected count the 512-row tile fits a persistent
            # kernel, and looped it is budget-bound at block 1 on the
            # per-thread budget too (a doubled block is 8 x 10 per thread)
            live = max(n.live for i in captured for n in i.nests)
            self.assertLessEqual(live, 10, [str(i)[:160] for i in captured])
            return
        looped = [i for i in captured if not i.persistent and i.hints]
        self.assertTrue(looped, [str(i)[:120] for i in captured])

        def block(c, p):
            return c.get(f"{p.upper()}BLOCK", 1)

        for inp in looped:
            cands = configs.candidates(inp)
            c0 = cands[0]
            ge = math.prod(block(c0, p) for p, _, _ in inp.grid)
            threads = 32 * c0["num_warps"]
            for n in inp.nests:
                if not n.loops:
                    continue
                step = ge * n.tile * math.prod(block(c0, p) for p in n.loops)
                for p in [p for p in n.loops if inp.hints.get(p, 1) >= 2]:
                    held = all(block(c, p) == 1 for c in cands)
                    self.assertFalse(held and step / threads < 8, (inp, cands))

    def test_emit_every_kernel_reemits_with_inductors_list(self):
        # additive leaves a node no decision took to Inductor's codegen; under
        # the switch the tree re-emits it as Inductor's kernel, so its
        # realization does not ask for the tree's own config candidates, which
        # take_all (every node is the tree's to change) does
        def fn(x):
            return x.sum(dim=1)

        x = torch.randn(64, 4096, device=GPU_TYPE)
        modes = {
            "additive": {},
            "emit": {"triton.schedule_tree_emit_every_kernel": True},
            "take_all": {"triton.schedule_tree_mode": "take_all"},
        }
        calls, statuses = {}, {}
        for mode, flags in modes.items():
            torch._dynamo.reset()
            fusion.shadow_log.clear()
            orig = realization._inductor_shaped_configs
            with (
                mock.patch.object(
                    realization, "_inductor_shaped_configs", wraps=orig
                ) as shaped,
                inductor_config.patch(flags),
            ):
                out = torch.compile(fn, fullgraph=True)(x)
            self._close(out, fn(x), dict(rtol=1e-4, atol=1e-4))
            calls[mode] = shaped.call_count
            statuses[mode] = [r.status for r in fusion.shadow_log]
        self.assertEqual(
            statuses, {"additive": [], "emit": ["tree"], "take_all": ["tree"]}
        )
        self.assertEqual((calls["additive"], calls["emit"]), (0, 0))
        self.assertGreater(calls["take_all"], 0)

    @parametrize("dynamic", [False, True])
    def test_emit_every_kernel_launches_inductors_list(self, dynamic):
        # the list path of a re-emitted node, static and dynamic: the cells
        # the autotuner compiles are the ones of Inductor's own kernel
        # (additive without the switch), whatever cell a guard refuses.
        # Control: take_all, where the kernel is the tree's to change, moves
        # the refused cell behind the others. A site that shapes a re-emitted
        # kernel's list by the mode instead of InductorPlan.reemit fails here
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
        from torch._inductor.schedule_tree import cost

        def fn(x):
            return (x * 3).sum(dim=0)

        x = torch.randn(64, 65536, device=GPU_TYPE)
        stock, tune = cost.guards, CachingAutotuner.autotune_to_one_config

        def lists(flags, refuse=None):
            compiled = []

            def guards(k, dev):
                return ["refused"] if k.config == refuse else stock(k, dev)

            def tuned(tuner, *a, **kw):
                cells = [c.config for c in tuner.launchers]
                compiled.append([(c.kwargs, c.num_warps, c.num_stages) for c in cells])
                return tune(tuner, *a, **kw)

            torch._dynamo.reset()
            fusion.shadow_log.clear()
            if dynamic:
                torch._dynamo.mark_dynamic(x, 0)
                torch._dynamo.mark_dynamic(x, 1)
            with (
                inductor_config.patch({**flags, "force_disable_caches": True}),
                mock.patch.object(cost, "guards", guards),
                mock.patch.object(CachingAutotuner, "autotune_to_one_config", tuned),
            ):
                out, codes = run_and_get_code(torch.compile(fn), x)
            self._close(out, fn(x), dict(atol=1e-2, rtol=1e-2))
            pat = r"configs=(\[.*?\]),\n[^@]*@triton\.jit\ndef \w+\("
            texts = re.findall(pat, "\n".join(codes), re.DOTALL)
            emitted = [ast.literal_eval(t) for t in texts]
            return compiled, emitted, [r.status for r in fusion.shadow_log]

        emit = {"triton.schedule_tree_emit_every_kernel": True}
        take_all = {"triton.schedule_tree_mode": "take_all"}
        inductors, emitted, statuses = lists({})
        self.assertEqual((len(inductors), emitted, statuses), (1, [], []))
        self.assertGreater(len(inductors[0]), 1)
        compiled, (listed,), statuses = lists(emit)
        self.assertEqual((compiled, statuses), (inductors, ["tree"]))
        self.assertEqual(lists(emit, listed[0]), (inductors, [listed], ["tree"]))
        _, (whole,), _ = lists(take_all)
        self.assertGreater(len(whole), 1)
        self.assertEqual(lists(take_all, whole[0])[1][0][0], whole[1])

    @parametrize("dynamic", [False, True])
    def test_emit_every_kernel_keeps_inductors_rblock_twin(self, dynamic):
        # a re-emitted node compiles and times what Inductor's own kernel
        # does, the reduce block the runtime halves after the compile
        # included, and a launched twin reads origin "rblock". Control:
        # take_all, where the kernel is the tree's own and as eligible, does
        # not run the runtime's scaling
        from torch._inductor.runtime import triton_heuristics as th
        from torch._inductor.schedule_tree import launch

        def fn(x):
            return x.sum(dim=1)

        x = torch.randn(64, 4096, device=GPU_TYPE)
        tune = th.CachingAutotuner.autotune_to_one_config
        tree = launch.TreeAutotuner
        step = tree._dynamic_scale_rblock

        def cells(flags):
            compiled, origins, eligible, scaled = [], [], [], []

            def scaling(tuner):
                configs = [r.config for r in tuner.compile_results]
                twin = copy.deepcopy(min(configs, key=lambda c: c.kwargs["R0_BLOCK"]))
                twin.kwargs["R0_BLOCK"] //= 2
                scaled.append(twin.kwargs["R0_BLOCK"])
                tuner._ensure_kernel_loaded()
                yield twin

            def post_compile(tuner):
                eligible.append((tuner.reemit, tuner._could_rblock_scale))
                return step(tuner)

            def tuned(tuner, *a, **kw):
                configs = [c.config for c in tuner.launchers]
                compiled.extend((c.kwargs, c.num_warps) for c in configs)
                for one in tuner.launchers if hasattr(tuner, "declared") else ():
                    with mock.patch.object(tuner, "launchers", [one]):
                        origins.append(launch.launch_origin(tuner, tuner.declared))
                return tune(tuner, *a, **kw)

            torch._dynamo.reset()
            if dynamic:
                torch._dynamo.mark_dynamic(x, 0)
                torch._dynamo.mark_dynamic(x, 1)
            flags = {**flags, "triton.persistent_reductions": False}
            rblock = "_iter_rblock_scale_candidates"
            with (
                inductor_config.patch({**flags, "force_disable_caches": True}),
                mock.patch.object(th.CachingAutotuner, rblock, scaling),
                mock.patch.object(tree, "_dynamic_scale_rblock", post_compile),
                mock.patch.object(th.CachingAutotuner, "autotune_to_one_config", tuned),
            ):
                out = torch.compile(fn)(x)
            self._close(out, fn(x), dict(atol=1e-2, rtol=1e-2))
            return compiled, origins, eligible, scaled

        inductors, origins, eligible, (twin,) = cells({})
        self.assertEqual((origins, eligible), ([], []))
        self.assertEqual(inductors[-1][0]["R0_BLOCK"], twin)
        self.assertGreater(twin, 0)
        emit = cells({"triton.schedule_tree_emit_every_kernel": True})
        declared = ["declared"] * (len(inductors) - 1)
        expect = (inductors, [*declared, "rblock"], [(True, True)], [twin])
        self.assertEqual(emit, expect)
        _, origins, eligible, scaled = cells({"triton.schedule_tree_mode": "take_all"})
        self.assertEqual((eligible, scaled), ([(False, True)], []))
        self.assertNotIn("rblock", origins)

    def test_guard_amplification_q2b(self):
        # Q2b: the fused kernel (the column-group amax, then the fp8 cast of
        # the row re-read) reads x and writes the cast contiguous along the
        # rows (x) with the column lane r0_ the kernel's other tile axis.
        # Triton lays each load and store out along the axis it is
        # contiguous on (Astra, a_coal.txt: order [1, 2, 0], sizePerThread
        # [1, 4, 1] at the winning config), so the streams are sector-packed
        # along x: amplification 1, and the model's tile-coverage count says
        # the same; the pair is taken on the re-read's bytes (its measured
        # 28.3 us against 24.2 is not an amplification, an arbiter row).
        # Control: one lane along x (every candidate XBLOCK 1 and none of
        # Inductor's) leaves one element per sector along the rows and the
        # amplification guard names it
        x = torch.randn(4096, 4096, device=GPU_TYPE, dtype=torch.bfloat16)
        out, names, fused, declined = self._decision(q2b_colgroups128, (x,))
        self.assertEqual((len(names), len(fused)), (1, 1))
        self.assertIn("re-reads 2.9 MB on chip", fused[0].estimate)
        self._close(out, q2b_colgroups128(x), dict(rtol=0.5, atol=0.0))
        real_emitted = cost._emitted_configs

        def one_lane(*args):
            cfgs, why = real_emitted(*args)
            return [{**c, "XBLOCK": 1} for c in cfgs], why

        with unittest.mock.patch.object(cost, "_emitted_configs", one_lane):
            out, names, fused, declined = self._decision(q2b_colgroups128, (x,))
        self.assertEqual((len(names), fused), (2, []))
        self.assertTrue(declined and "amplification (" in declined[0], declined)

    def test_profitability_rereads_by_residency(self):
        # rmsnorm + block amax (T1 nestedoff, bf16 4096x4096, G=32): the fused
        # kernel is the looped generalized realization with a second nest
        # over the row, which reads x again. On chip (a program's 8 KB row
        # with 8 programs per SM at Inductor's warps) the re-read is charged
        # at the measured L2 rate (32 MB / 11) and adds no round trip: taken,
        # the forced win of the C1b table (27.5 vs 44.4 us). Control: a
        # device with no on-chip room prices it from DRAM (the full bytes and
        # its pass of round trips) and the pair is declined by name.
        def fn(x, w, G=32):
            var = x.pow(2).mean(-1, keepdim=True)
            y = x * (var + 1e-6).rsqrt() * w
            B, D = x.shape
            return y.view(B, D // G, G).abs().amax(-1)

        x = torch.randn(4096, 4096, device=GPU_TYPE, dtype=torch.bfloat16)
        w = torch.randn(4096, device=GPU_TYPE, dtype=torch.bfloat16)
        patch = {"triton.nested_reduction": False}
        # st-configs' per-thread persistence budget admits the 8 KB row as a
        # persistent tile: one nest, no re-read, taken on its bytes alone
        out, names, fused, _ = self._decision(fn, (x, w), patch=patch)
        self.assertEqual(
            (len(names), len(fused)), (1, 1), [r.why for r in fusion.shadow_log]
        )
        self.assertNotIn("re-reads", fused[0].estimate)
        self._close(out, fn(x, w), dict(rtol=5e-2, atol=5e-1))
        # the residency term's own case is the looped realization: under a
        # smaller per-thread register budget the 32-wide lane tile still fits
        # and the 128-wide row nest loops, re-reading the row (every level
        # looped would store the amax lane by lane: an amplification decline)
        no_room = mock.patch.object(configs, "REGS_PER_THREAD", 16)
        with no_room:
            out, names, fused, _ = self._decision(fn, (x, w), patch=patch)
        self.assertEqual(
            (len(names), len(fused)), (1, 1), [r.why for r in fusion.shadow_log]
        )
        self.assertIn("re-reads 2.9 MB on chip", fused[0].estimate)
        self._close(out, fn(x, w), dict(rtol=5e-2, atol=5e-1))
        real = cost.device_constants

        def tiny(device):
            return dataclasses.replace(real(device), l2_bytes=1, regfile_bytes=1)

        with no_room, mock.patch.object(cost, "device_constants", tiny):
            _, names, fused, declined = self._decision(fn, (x, w), patch=patch)
        self.assertEqual((len(names), fused), (2, []))
        self.assertIn("re-reads 32.0 MB from DRAM", declined[0])

    def test_profitability_ln_bwd_below_the_planners_threshold(self):
        # LN bwd 4096x1024 fp32 (4.2M elements): the planner declines on its
        # 5M-element rule; the terms fuse. The planner's threshold is not a
        # rule of the fusion decision: the candidate ships in node form and
        # is taken at that form's price (replayed 62 us -> 46 us on an H100)
        fn = layer_norm_fwd_bwd(4096, 1024, torch.float32)
        patch = {"triton.mix_order_reduction": False}
        _, names, fused, _ = self._decision(
            fn, (), "additive", patch=patch, fullgraph=False
        )
        self.assertEqual(len(fused), 1, [r.why for r in fusion.shadow_log])
        self.assertIn("finalize {'chunk': 'node'}", fused[0].tree)
        self.assertIn("(chunked 16): ok", fused[0].estimate)
        self.assertIn("2 finalize kernels", fused[0].estimate)
        self.assertTrue(
            any(m.startswith(("blocked:", "grid_reduce:")) for m in fused[0].moves),
            fused[0].moves,
        )
        # screened at the wrapper form's price (two eager finalizes) it is
        # inside the margin and declined, no hard guard names it
        with mock.patch.object(cost.KernelCost, "node_form", lambda self: self):
            _, _, fused, declined = self._decision(
                fn, (), "additive", patch=patch, fullgraph=False
            )
        self.assertEqual(fused, [], [r.estimate for r in fused])
        self.assertTrue(declined and "grid_reduce" in declined[0], declined)
        self.assertRegex(declined[0], r"\(chunked 16\): [^|]*2 finalizes")
        self.assertNotIn("fails amplification", declined[0])
        self.assertNotIn("fails state", declined[0])

    def test_profitability_l2_credit(self):
        # the sides' credit on hand-built kernels: a buffer the previous
        # kernel touched is read back at l2_credit for the part a window of
        # l2_credit_fraction x L2 still holds past the traffic since the touch
        # (l2_rate_bench.py `cross`: 1.2x within 16 MB, none from 24 MB); the
        # rest, and a re-read after a producer that moved more than the
        # window, at full cost; with no L2 at all nothing is discounted
        mb = 2**20
        # hand-built kernels of a few MB sit under the kernel floor; the
        # test reads the credit alone
        no_floor = dataclasses.replace(cost.H100, kernel_floor_seconds=0.0)
        dev = cost.Device(132, 60 * mb, k=no_floor)  # window 16 MB

        def kernel(name, loads, stores):
            # 8 whole waves of 132 SMs: no wave quantization in the bytes
            return cost.KernelCost(
                name,
                {b: (n * mb, 1.0) for b, n in loads.items()},
                {b: (n * mb, 1.0) for b, n in stores.items()},
                1056,
            )

        def extra(kernels):
            return (
                cost.base_bytes(kernels, dev)[0] - cost.base_bytes(kernels[:1], dev)[0]
            )

        # touched at 4 MB, 4 MB written since: 12 MB of room, the 4 MB re-read whole
        near = [kernel("producer", {"x": 4}, {"y": 4}), kernel("reread", {"x": 4}, {})]
        self.assertAlmostEqual(extra(near), 4 * mb / dev.k.l2_credit, delta=1)
        # 16 MB re-read with 8 MB of room: half credited, half from DRAM
        part = [
            kernel("producer", {"x": 16}, {"y": 8}),
            kernel("reread", {"x": 16}, {}),
        ]
        self.assertAlmostEqual(extra(part), 8 * mb / dev.k.l2_credit + 8 * mb, delta=1)
        far = [
            kernel("producer", {"x": 16}, {"y": 64}),
            kernel("reread", {"x": 16}, {}),
        ]
        self.assertEqual(extra(far), 16 * mb)
        with unittest.mock.patch.object(cost, "L2_BYTES", 1):
            cpu = cost.device_constants(torch.device("cpu"))
            none = dataclasses.replace(cpu, k=no_floor)
            total, _ = cost.base_bytes(near, none)
            base, _ = cost.base_bytes(near[:1], none)
        self.assertEqual(total - base, 4 * mb)

    def test_profitability_margin_and_chunk(self):
        # T6 fp32 fuses (1.5x measured) with the smallest chunk whose partials
        # the saving carries at the margin (not a pair of Inductor's mix-order
        # pass, so its chunk rule has no say); a margin no candidate clears
        # keeps Inductor's kernels
        args = (
            torch.randn(32768, 768, device=GPU_TYPE),
            torch.randn(768, device=GPU_TYPE),
        )
        _, names, fused, _ = self._decision(t6_rms_col, args)
        # the chunked kernel and its node finalize (MO2)
        self.assertEqual((len(names), len(fused)), (2, 1))
        self.assertIn("sides", fused[0].estimate)
        self.assertTrue(any(m.startswith("blocked:") for m in fused[0].moves))
        # k = 16: 12 MB of partials against ~100 MB saved; the planner's own k
        # sweep on RMS bwd 32768x768 measured k = 16 the fastest
        self.assertEqual(fused[0].programs, 2048)
        self.assertNotIn("Inductor's chunk", fused[0].estimate)
        _, names, fused, declined = self._decision(
            t6_rms_col, args, attrs={"MARGIN": 10.0}
        )
        self.assertEqual(fused, [])
        # the saving bound cannot reach a 10x margin: pruned before planning
        self.assertTrue(declined and "saving bound" in declined[0], declined)

    def test_guard_latency_in_flight(self):
        # Little's law in bytes on hand-built costs: a kernel whose resident
        # programs keep less in flight than the bandwidth-delay product
        # (saturation_inflight_bytes, 0.97 MB) streams at that
        # fraction. 64 programs of 4 KB steps (Q5's shape) have 256 KB in
        # flight, a 3.7x factor, and fail the guard; 1056 programs of 8 KB
        # steps at 4 warps keep 4 KB each (1 KB a warp outstanding) and
        # cover it; a cost with no step recorded keeps the register-state
        # estimate
        dev = cost.Device(132, 60 * 2**20)
        mb = 2**20

        def kernel(programs, step_kb, warps=4):
            # two fp32 live values per element: the step's state is 2 x bytes
            return cost.KernelCost(
                "k",
                {"x": (32 * mb, 1.0)},
                {"y": (2 * mb, 1.0)},
                programs,
                numel=16 * mb,
                live=2,
                realized_tile=step_kb * 256,
                realized_warps=warps,
                step_bytes=step_kb * 1024,
            )

        starved = kernel(64, 4)
        self.assertEqual(cost.resident_programs(starved, dev), 64)
        self.assertAlmostEqual(cost.in_flight_bytes(starved, dev) / 1024, 256)
        self.assertGreater(cost.starvation(starved, dev), 3)
        self.assertGreater(cost.latency_bytes(starved, dev), 3 * starved.bytes)
        fed = kernel(1056, 8)
        self.assertEqual(cost.resident_programs(fed, dev), 1056)
        self.assertAlmostEqual(cost.in_flight_bytes(fed, dev) / 2**20, 1056 * 4 / 1024)
        self.assertEqual(cost.starvation(fed, dev), 1.0)
        # a warp keeps 1 KB on the way: one warp's 8 KB step is 1 KB in flight
        self.assertAlmostEqual(
            cost.in_flight_bytes(kernel(1056, 8, warps=1), dev) / 2**20, 1056 / 1024
        )
        self.assertEqual(cost.latency_bytes(fed, dev), fed.bytes)
        self.assertIn(" starved: ", " ".join(cost.guards(starved, dev)))
        # tile quantization is in step_bytes (the active lanes' bytes); fill
        # is the issue price's factor and does not discount the flight again
        half = kernel(1056, 8)
        half.fill = 0.5
        self.assertEqual(
            cost.in_flight_bytes(half, dev), cost.in_flight_bytes(fed, dev)
        )
        # wave quantization on SMs: 128 programs pay 1.03, 140 pay 2 waves
        # (1.89), 64 under a wave pay 2.06; the occupancy guard is relative
        self.assertAlmostEqual(cost.wave(kernel(128, 8), dev), 132 / 128)
        self.assertAlmostEqual(cost.wave(kernel(140, 8), dev), 264 / 140)
        self.assertAlmostEqual(cost.wave(kernel(64, 8), dev), 132 / 64)
        d = cost.fusion_decision([kernel(4096, 8)], kernel(64, 8), dev)
        self.assertTrue(
            d.failed and d.failed[0].startswith("occupancy (64 programs: x2.06"),
            d.failed,
        )
        d = cost.fusion_decision([kernel(64, 8), kernel(64, 8)], kernel(64, 8), dev)
        self.assertFalse(any(g.startswith("occupancy") for g in d.failed), d.failed)
        self.assertFalse(any(g.startswith("latency") for g in cost.guards(fed, dev)))
        # the step's state bounds residency: a 64 KB state leaves 4 per SM
        heavy = kernel(4096, 8)
        heavy.realized_tile = 64 * 1024 // 8
        self.assertEqual(cost.resident_programs(heavy, dev), 4 * 132)

    def test_cost_allocated_state_vs_active_bytes(self):
        # Astra #4: the state a program holds is the lanes the candidate
        # allocates (a 32 x 9 fp32 tile sits in 32 x 16 lanes), the bytes it
        # keeps in flight are the active lanes', counted once (not discounted
        # by fill again): 1056 programs x 2 warps x 32 x 9 x 4 B of step
        dev = cost.Device(132, 60 * 2**20)
        k = cost.KernelCost(
            "k",
            {"x": (32 * 2**20, 1.0)},
            {},
            1056,
            live=10,
            realized_tile=32 * 16,
            realized_warps=2,
            step_bytes=32 * 9 * 4,
            fill=9 / 16,
        )
        self.assertEqual(k.realized_state, 32 * 16 * 10 * 4)
        self.assertEqual(cost.in_flight_bytes(k, dev), 1056 * 32 * 9 * 4)
        # the issue price alone sees the padded lanes
        d = cost.fusion_decision([k], dataclasses.replace(k, issue=1e-6), dev)
        self.assertAlmostEqual(d.added, dev.bytes_of(1e-6) / (9 / 16), delta=1)

    def test_cost_chunk_rung_launches_the_other_grid_dims_programs(self):
        # a split kernel's chunk ladder (KernelCost.with_chunk) moves the
        # chunked dim's program count only: an 8192 x 768 column sum split
        # 16 launches 512 chunks x 12 programs along the row, and a rung
        # priced as 512 programs alone pays the occupancy wave and the
        # latency guard of a kernel that is not launched (the H100 core
        # census priced bb:sum_42c6's 1536 programs as 8: 189 us for 6)
        seen: dict = {"cands": [], "kernels": []}
        decide, priced = cost.fusion_decision, cost.kernel_cost

        def decided(base, cand, dev, *args, **kwargs):
            seen["cands"].append(cand)
            return decide(base, cand, dev, *args, **kwargs)

        def kernel_cost(*args, **kwargs):
            seen["kernels"].append(priced(*args, **kwargs))
            return seen["kernels"][-1]

        x = torch.randn(8192, 768, device=GPU_TYPE)
        with (
            inductor_config.patch({"force_disable_caches": True}),
            mock.patch.object(cost, "fusion_decision", decided),
            mock.patch.object(cost, "kernel_cost", kernel_cost),
        ):
            torch.compile(lambda x: (x * 2, x.sum(0)))(x)

        # a rung is its realized kernel's cost at another chunk
        def key(k):
            return k.name, k.rows, tuple(sorted(k.config.items()))

        whole = {key(k): k for k in seen["kernels"] if k.chunk and k.rows}
        rungs = [c for c in seen["cands"] if c.chunk and c.rows and key(c) in whole]
        self.assertGreater(len({c.chunk for c in rungs}), 1)
        for c in rungs:
            k = whole[key(c)]
            across = k.programs // -(-k.rows // k.chunk)
            self.assertGreater(across, 1)
            self.assertEqual(c.programs, -(-c.rows // c.chunk) * across)
        # one grid dim: the chunk count is the program count, as before
        one = cost.KernelCost("k", {"x": (2**20, 1.0)}, {}, 8, rows=128, chunk=16)
        self.assertEqual(one.with_chunk(32).programs, 4)
        self.assertEqual(dataclasses.replace(one, chunk=0).with_chunk(32).programs, 4)

    def test_cost_live_components(self):
        # Astra #5: the fp32 values a reduction holds per element are its
        # accumulator's components: a welford's three, an argreduce's two,
        # one otherwise, none for a pointwise member
        self.assertEqual(cost._components("welford_reduce"), 3)
        self.assertEqual(cost._components("welford_combine"), 3)
        self.assertEqual(cost._components("argmax"), 2)
        self.assertEqual(cost._components("sum"), 1)
        self.assertEqual(cost._components(None), 0)

    def test_cost_chain_is_rounds_of_one_programs_trips(self):
        # plan 3aa group B, shadowed: a program's chain is its trips, once per
        # pass, each the fixed trip cost plus its step at one CTA's bandwidth;
        # the residents overlap, so the kernel pays rounds = programs over
        # the resident programs. 128 programs x 14 trips of 16.6 KB at 16
        # warps (mean_var_mean_dfa4): one round, 14 x (0.2 us + 16.6 KB /
        # 15.5 GB/s) = 17.8 us of chain against 7 us of bytes; 2048 programs
        # of 28 short trips (T6) are one round of 6 us under 44 of bytes. Off
        # unless CRITICAL_PATH or the shadow context says so.
        dev = cost.Device(132, 60 * 2**20)
        mb = 2**20
        few = cost.KernelCost(
            "k",
            {"x": (15 * mb, 1.0)},
            {},
            128,
            live=3,
            realized_tile=4096,
            realized_warps=16,
            trips=14,
            step_bytes=16.6 * 1024,
        )
        many = dataclasses.replace(
            few, loads={"x": (96 * mb, 1.0)}, programs=2048, trips=28, step_bytes=3072.0
        )
        self.assertEqual(cost.critical_path_bytes(few, dev), 0.0)
        with cost.shadow_chain():
            chain = cost.critical_path_bytes(few, dev) / dev.k.bandwidth
            self.assertAlmostEqual(
                chain * 1e6, 14 * (0.2 + 16.6 * 1024 / 15.5e3), delta=0.5
            )
            self.assertGreater(
                cost.time_bytes(few, dev), 2 * cost.total_bytes(few, dev)
            )
            self.assertEqual(
                cost.time_bytes(many, dev),
                cost.total_bytes(many, dev) * cost.wave(many, dev),
            )
            # a looped generalized kernel walks its trips once per pass
            passes = dataclasses.replace(few, phases=3)
            self.assertAlmostEqual(
                cost.critical_path_bytes(passes, dev),
                3 * cost.critical_path_bytes(few, dev),
            )
        self.assertEqual(cost.critical_path_bytes(few, dev), 0.0)

    def test_cost_program_floor_is_the_ctas_an_sm_retires(self):
        # plan 3as, shadowed: a kernel takes at least programs x t_CTA / SMs
        # whatever its bytes (cta_bench: 524288 programs of one 1 KB row, 320
        # us at 1-4 warps against 253 of bytes; 262144 programs of two rows
        # are the bytes' 253; 16 warps 213 ns). Through the pricing paths: the
        # candidate's time, a side's, and the decision; off unless the shadow
        # context or PROGRAM_FLOOR says so
        dev = cost.Device(132, 60 * 2**20)
        mb = 2**20
        one_row = cost.KernelCost(
            "k", {"x": (512 * mb, 1.0)}, {"y": (2 * mb, 1.0)}, 524288,
            live=2, realized_tile=512, realized_warps=4,
        )  # fmt: skip
        two_rows = dataclasses.replace(one_row, programs=262144, realized_tile=1024)
        with mock.patch.object(cost, "PROGRAM_FLOOR", False):
            self.assertEqual(cost.program_floor_bytes(one_row, dev), 0.0)
            self.assertEqual(
                cost.time_bytes(one_row, dev), cost.time_bytes(two_rows, dev)
            )
        with cost.shadow_programs():
            floor_us = cost.program_floor_bytes(one_row, dev) / dev.k.bandwidth * 1e6
            self.assertAlmostEqual(floor_us, 524288 * 80e-9 / 132 * 1e6, delta=0.5)
            bytes_us = cost.total_bytes(one_row, dev) / dev.k.bandwidth * 1e6
            self.assertGreater(floor_us, bytes_us)  # one row a program: bound
            self.assertEqual(
                cost.time_bytes(one_row, dev), cost.program_floor_bytes(one_row, dev)
            )
            self.assertEqual(  # two rows a program: the bytes
                cost.time_bytes(two_rows, dev),
                cost.total_bytes(two_rows, dev) * cost.wave(two_rows, dev),
            )
            wide = dataclasses.replace(one_row, realized_warps=16)
            self.assertAlmostEqual(
                cost.program_floor_bytes(wide, dev)
                / cost.program_floor_bytes(one_row, dev),
                213 / 80,
                delta=0.01,
            )
            # the sides are priced the same way: a side of a million tiny
            # programs is its floor, not its bytes
            total, lines = cost.base_bytes([one_row], dev)
            self.assertEqual(total, cost.program_floor_bytes(one_row, dev))
        # the decision: a candidate of 524288 one-row programs replacing a
        # 700 MB side of 4096 long programs saves 186 MB by the bytes (taken
        # with the floor off) and nothing once its floor (667 MB) is priced
        side = dataclasses.replace(
            one_row, loads={"x": (700 * mb, 1.0)}, programs=4096, realized_tile=65536
        )
        with mock.patch.object(cost, "PROGRAM_FLOOR", False):
            self.assertTrue(cost.fusion_decision([side], one_row, dev).profitable)
            with cost.shadow_programs():
                d = cost.fusion_decision([side], one_row, dev)
                self.assertIn("programs' floor", d.text)
                self.assertFalse(d.profitable, d.text)
            self.assertEqual(cost.program_floor_bytes(one_row, dev), 0.0)
        # live (PROGRAM_FLOOR): the same verdict without the shadow context
        d = cost.fusion_decision([side], one_row, dev)
        self.assertIn("programs' floor", d.text)
        self.assertFalse(d.profitable, d.text)

    def test_programs_shadow_reprices_the_sides_at_their_own_config(self):
        # Astra's over-credit shape for the per-program floor (plan 3bc): many
        # narrow rows (a row sum over 64 bf16 per row, 2^20 rows) feeding a
        # scalar sum. The side's row-sum kernel runs at an autotuned XBLOCK
        # that is bytes-bound; priced at the model's off-chosen XBLOCK 8
        # under the floor it looked 35 MB dearer and the split-16 fusion a
        # take (forced: 100.9 us against 76.0 off, a loss). The shadow
        # re-chooses the side's config under its term: the shadow declines
        x = torch.randn(1 << 20, 64, device=GPU_TYPE, dtype=torch.bfloat16)

        def fn(x):
            rows = x.float().sum(-1)
            return rows, (rows * rows).sum()

        _, names, fused, declined = self._decision(fn, (x,), "additive")
        self.assertFalse(fused, [r.nodes for r in fused])
        splits = [d for d in declined if "(split 16)" in d and "programs shadow" in d]
        self.assertTrue(splits, declined[:2])
        text = splits[0]
        head = text.split("(lanes)")[0]  # the split-16 clause and its notes
        self.assertIn("[programs shadow: decline", head, head[-600:])

    def test_grid_reduce_lanes_are_priced_with_the_pointwise_list(self):
        # BB sum_4a4493837e6e's shape: a pointwise product stored and summed
        # per channel. The grid_reduce "lanes" candidate has trees x, y and
        # no reduce tree: the emitter makes it a pointwise kernel with
        # Inductor's pointwise list though a member reduces. The model picked
        # the list by the members' kinds, the reduction heuristic threw, and
        # the kernel was priced with the empty config (every block 1: 25.7M
        # programs). Control: a kernel whose list is not known is counted and
        # named in the decision
        a = torch.randn(128, 16, 112, 112, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(128, 16, 112, 112, device=GPU_TYPE, dtype=torch.bfloat16)

        def fn(a, b):
            y = (a.float() * b.float().sigmoid()).to(torch.bfloat16)
            return y, y.sum((0, 2, 3)).float()

        seen = []
        real_costs = cost.kernel_costs

        def record(*args, **kwargs):
            out = real_costs(*args, **kwargs)
            seen.extend(out)
            return out

        cost.unlisted_kernels.clear()
        with unittest.mock.patch.object(cost, "kernel_costs", record):
            _, _, fused, declined = self._decision(fn, (a, b), "additive")
        lanes = [k for k in seen if "(lanes)" in k.name]
        self.assertTrue(lanes, [k.name for k in seen])
        self.assertEqual([k.name for k in seen if not k.config or k.unlisted], [])
        self.assertEqual(dict(cost.unlisted_kernels), {})
        self.assertLess(max(k.programs for k in lanes), 128 * 16 * 112 * 112)
        self.assertTrue(all("YBLOCK" in k.config for k in lanes), lanes[0].config)

        unknown = lambda *a: ([{}], "unknown")  # noqa: E731
        with unittest.mock.patch.object(cost, "_emitted_configs", unknown):
            _, _, fused, declined = self._decision(fn, (a, b), "additive")
        self.assertGreater(cost.unlisted_kernels["unknown"], 0)
        texts = [r.estimate for r in fused] + list(declined)
        self.assertTrue(any("no config list (unknown)" in t for t in texts), texts)
        cost.unlisted_kernels.clear()

    def test_priced_config_list_is_the_timed_list(self):
        # the list the model prices a tree kernel on against the list the
        # runtime times (CachingAutotuner's configs: the generator's, raised
        # to the meta's min_blocks, duplicates folded), for BB sum_84a4 and
        # sum_4a44 forced into their lanes form (Inductor's pointwise list on
        # a kernel with a reducing member) and as planned, T6's chunked node
        # form, T1's looped kernel and the tiny-member pair. Control: the
        # model's list without the floors step is not sum_84a4's timed list
        from torch._inductor.runtime import triton_heuristics as th

        def sum_84a4(x, m):
            y = (x.view(8192, 768) * m).to(torch.bfloat16)
            return y, y.sum(0, dtype=torch.float32)

        def sum_4a44(a, b):
            y = (a.float() * b.float().sigmoid()).to(torch.bfloat16)
            return y, y.sum((0, 2, 3)).float()

        def t1(x, w, G=32):
            var = x.pow(2).mean(-1, keepdim=True)
            y = x * (var + 1e-6).rsqrt() * w
            B, D = x.shape
            return y.view(B, D // G, G).abs().amax(-1)

        def tiny_member(x, s, m):
            s2 = s * 0.9 + m * 0.1
            return s2, x * s2.view(-1, 1, 1) + 1.0

        def key(config):
            # the decorator drops an XBLOCK the kernel does not take
            drop = {"num_stages": config.get("num_stages"), "XBLOCK": 1}
            return tuple(sorted((k, v) for k, v in config.items() if drop.get(k) != v))

        def differing(fn, args, env, costs=cost.kernel_costs):
            timed = {}
            init = th.CachingAutotuner.__init__

            def record(self, fn, *a, configs, **kw):
                timed[fn.__name__] = {
                    key({**c.kwargs, "num_warps": c.num_warps}) for c in configs
                }
                init(self, fn, *a, configs=configs, **kw)

            torch._dynamo.reset()
            fusion.shadow_log.clear()
            # one compile thread: the parent builds the autotuner
            patch = {
                "triton.schedule_tree_mode": "additive",
                "triton.nested_reduction": False,
            }
            with (
                inductor_config.patch(
                    {**patch, "force_disable_caches": True, "compile_threads": 1}
                ),
                mock.patch.dict(os.environ, env),
                mock.patch.object(th.CachingAutotuner, "__init__", record),
                mock.patch.object(cost, "kernel_costs", costs),
            ):
                run_and_get_code(torch.compile(fn), *args)
            priced = {
                r.kernel_name: {key(m["config"]) for m in r.model}
                for r in fusion.shadow_log
                if r.status in ("tree", "tree_fused") and r.model
            }
            self.assertTrue(priced, [r.why for r in fusion.shadow_log])
            return {
                n: (sorted(p), sorted(timed[n]))
                for n, p in priced.items()
                if p != timed[n]
            }

        forced = {"ST_FUSION_DECISION_BYPASS": "1"}
        bf16 = dict(device=GPU_TYPE, dtype=torch.bfloat16)
        cases = [
            (
                sum_84a4,
                (
                    torch.randn(4, 2048, 768, device=GPU_TYPE),
                    torch.rand(8192, 768, device=GPU_TYPE) > 0.5,
                ),
                forced,
            ),
            (
                sum_4a44,
                (
                    torch.randn(128, 16, 112, 112, **bf16),
                    torch.randn(128, 16, 112, 112, **bf16),
                ),
                forced,
            ),
            (
                t6_rms_col,
                (
                    torch.randn(32768, 768, device=GPU_TYPE),
                    torch.randn(768, device=GPU_TYPE),
                ),
                {},
            ),
            (t1, (torch.randn(4096, 4096, **bf16), torch.randn(4096, **bf16)), {}),
            (
                tiny_member,
                (
                    torch.randn(958, 64, 640, device=GPU_TYPE),
                    torch.randn(958, device=GPU_TYPE),
                    torch.randn(958, device=GPU_TYPE),
                ),
                forced,
            ),
        ]
        for fn, args, env in cases:
            self.assertEqual(differing(fn, args, env), {}, fn.__name__)
        # the planner's own pick for the two BB rows (the split 16 form)
        for fn, args, _ in cases[:2]:
            self.assertEqual(differing(fn, args, {}), {}, fn.__name__)
        real_costs = cost.kernel_costs

        def unfloored(*args, **kwargs):
            with mock.patch.object(
                th, "_enforce_reduction_config_block_minimums", lambda cfgs, *_: cfgs
            ):
                return real_costs(*args, **kwargs)

        self.assertNotEqual(differing(*cases[0], unfloored), {})

    def test_every_tree_kernel_launches_the_planners_list(self):
        # no tree kernel leaves its config list to Inductor's runtime: the
        # decorator of each (a split form the runtime sees as pointwise, a
        # chunked node form, a looped and a persistent reduction) is
        # launch's, its list is one `launch_configs` returned, TritonKernel's
        # decorator is never reached from an Adapter, and the config each
        # launches is one it declared.
        # Control: a rewrite of the warps hidden in cached_autotune fails the
        # first launch
        from torch._inductor.codegen.triton import TritonKernel
        from torch._inductor.runtime import triton_heuristics as th
        from torch._inductor.schedule_tree import launch, triton_emit

        def sum_84a4(x, m):
            y = (x.view(8192, 768) * m).to(torch.bfloat16)
            return y, y.sum(0, dtype=torch.float32)

        stock = TritonKernel.heuristics_decorator
        lists, origin = triton_emit.launch_configs, launch.launch_origin
        head = re.compile(
            r"@(\w+)\.(\w+)\(\n(.*?)\n\)\n@triton\.jit\ndef (\w+)\(", re.DOTALL
        )

        def not_from_a_tree(self, *args):
            if isinstance(self, triton_emit.Adapter):
                raise AssertionError("TritonKernel's decorator on a tree kernel")
            return stock(self, *args)

        def launched(fn, args, env, autotune=th.cached_autotune, **extra):
            returned, origins = [], {}

            def listed(*a, **kw):
                out = lists(*a, **kw)
                returned.append(out[1])
                return out

            def checked(tuner, declared):
                origins[tuner.fn.__name__] = origin(tuner, declared)
                return origins[tuner.fn.__name__]

            torch._dynamo.reset()
            fusion.shadow_log.clear()
            patch = {"triton.schedule_tree_mode": "additive", "compile_threads": 1}
            patch.update(extra)
            with (
                inductor_config.patch({**patch, "force_disable_caches": True}),
                mock.patch.dict(os.environ, env),
                mock.patch.object(
                    TritonKernel, "heuristics_decorator", not_from_a_tree
                ),
                mock.patch.object(triton_emit, "launch_configs", listed),
                mock.patch.object(launch, "launch_origin", checked),
                mock.patch.object(th, "cached_autotune", autotune),
            ):
                out, codes = run_and_get_code(torch.compile(fn), *args)
            self._close(out, fn(*args), dict(atol=1e-2, rtol=1e-2))
            heads = {m[3]: m for c in codes for m in head.findall(c)}
            kinds = []
            names = [
                r.kernel_name
                for r in fusion.shadow_log
                if r.status in ("tree", "tree_fused")
            ]
            self.assertTrue(names, [r.why for r in fusion.shadow_log])
            for name in names:
                module, kind, text, _ = heads[name]
                self.assertEqual(module, "tree_launch", name)
                emitted = re.search(r"configs=(\[.*?\]),\n", text).group(1)
                self.assertIn(ast.literal_eval(emitted), returned, name)
                self.assertEqual(origins[name], "declared", name)
                kinds.append(kind)
            return kinds

        forced = {"ST_FUSION_DECISION_BYPASS": "1"}
        # integers: the fused sum reads the product before its bf16 rounding
        x84 = torch.randint(-8, 8, (4, 2048, 768), device=GPU_TYPE).float()
        m84 = torch.rand(8192, 768, device=GPU_TYPE) > 0.5
        rms = (
            torch.randn(32768, 768, device=GPU_TYPE),
            torch.randn(768, device=GPU_TYPE),
        )
        row = (torch.randn(4096, 1025, device=GPU_TYPE),)
        softmax = lambda x: torch.softmax(x, -1)  # noqa: E731
        take = {"triton.schedule_tree_mode": "take_all"}
        looped = {**take, "triton.persistent_reductions": False}
        kinds = [
            launched(sum_84a4, (x84, m84), forced),
            launched(t6_rms_col, rms, {}),
            launched(softmax, row, {}, **take),
            launched(softmax, row, {}, **looped),
        ]
        expect = [["pointwise"], ["persistent_reduction"], ["persistent_reduction"]]
        self.assertEqual(kinds, [*expect, ["reduction"]])

        autotune = th.cached_autotune

        def other_warps(size_hints, configs, **kwargs):
            used = [c.num_warps for c in configs]
            for c in configs:
                c.num_warps = next(w for w in (2, 4, 8, 16, 1) if w not in used)
            return autotune(size_hints, configs, **kwargs)

        with self.assertRaisesRegex(AssertionError, "not in its declared list"):
            launched(sum_84a4, (x84, m84), forced, other_warps)

        # the runtime's occupancy scaling of the reduce block (halved twins
        # compiled beside the list) is not run on a tree kernel, here a
        # looped reduction the runtime holds eligible for it
        step, eligible, scaled = launch.TreeAutotuner._dynamic_scale_rblock, [], []

        def post_compile(tuner):
            eligible.append(tuner._could_rblock_scale)
            return step(tuner)

        def scaling(tuner):
            scaled.append(tuner.fn.__name__)
            return iter(())

        with (
            mock.patch.object(
                launch.TreeAutotuner, "_dynamic_scale_rblock", post_compile
            ),
            mock.patch.object(
                th.CachingAutotuner, "_iter_rblock_scale_candidates", scaling
            ),
        ):
            launched(softmax, row, {}, **looped)
        self.assertEqual((eligible, scaled), ([True], []))

        # deterministic mode: the declared list is what Inductor's filter
        # keeps of it. Control: the list of the default mode is not
        timed = []

        def recorded(size_hints, configs, **kwargs):
            timed.append((configs, kwargs["inductor_meta"]))
            return autotune(size_hints, configs, **kwargs)

        def kept(meta, configs):
            keep = th.filter_reduction_configs_for_determinism(meta, configs)
            return [str(c) for c in keep] == [str(c) for c in configs]

        launched(softmax, row, {}, recorded, **looped, deterministic=True)
        self.assertTrue(timed)
        for cfgs, meta in timed:
            self.assertTrue(meta["deterministic"] and kept(meta, cfgs), cfgs)
        launched(softmax, row, {}, recorded, **looped)
        cfgs, meta = timed[-1]
        self.assertFalse(kept({**meta, "deterministic": True}, cfgs), cfgs)

    def test_inflight_read_records_the_launched_binary(self):
        # switch on: the first launch of a tree kernel records the read of the
        # binary Triton's cache holds under the launcher's hash, and the plan
        # and the kernel text are the switch-off ones. Controls: switch off
        # reads no binary; no binary on hand records None
        from torch._inductor.schedule_tree import inflight, launch

        softmax = lambda x: torch.softmax(x, -1)  # noqa: E731
        row = (torch.randn(4096, 1025, device=GPU_TYPE),)
        real, binary = launch.TreeAutotuner._inflight_read, launch.launched_binary

        def launched(on, found=binary):
            rows, cubins = [], []

            def read(tuner):
                rows.append(real(tuner))
                return rows[-1]

            def looked(tuner):
                cubins.append(found(tuner))
                return cubins[-1]

            torch._dynamo.reset()
            patch = {"triton.schedule_tree_mode": "take_all", "compile_threads": 1}
            patch["triton.schedule_tree_inflight_read"] = on
            with (
                inductor_config.patch({**patch, "force_disable_caches": True}),
                mock.patch.object(launch.TreeAutotuner, "_inflight_read", read),
                mock.patch.object(launch, "launched_binary", looked),
            ):
                out, codes = run_and_get_code(torch.compile(softmax), *row)
            self._close(out, softmax(*row), dict(atol=1e-2, rtol=1e-2))
            return rows, cubins, [self._module_text(c) for c in codes]

        rows, cubins, codes = launched(True)
        self.assertTrue(rows)
        fields = [f.name for f in dataclasses.fields(inflight.InFlight)]
        self.assertEqual(fields, ["step_bytes", "waits", "loads", "instructions"])
        for r, cubin in zip(rows, cubins):
            self.assertEqual(cubin[:4], b"\x7fELF", r["kernel"])
            self.assertEqual(list(r), ["kernel", "origin", "config", "inflight"])
            self.assertIn(r["origin"], ("declared", "rblock"))
            self.assertEqual(list(r["inflight"]), fields, r["kernel"])
            self.assertGreater(r["inflight"]["step_bytes"], 0, r["kernel"])
        self.assertEqual(launched(False), ([], [], codes))
        rows, cubins, _ = launched(True, lambda tuner: None)
        self.assertEqual([r["inflight"] for r in rows], [None] * len(cubins))
        self.assertTrue(rows)

    def test_spill_adjust_replaces_a_list_whose_readings_all_spill(self):
        # by default every listed config of a looped kernel reading 40
        # spills at the ceiling (set on the launchers, so the tuner's own
        # spill line reads it too): the adjust compiles moves of the first
        # entry, the cell under the line launches with origin "adjust" and
        # the rows record each cell. The looped list is cut to its first
        # entry: the full one holds the moves' configs already. A persistent
        # kernel reading far under its ceiling has no move without a text
        # key: of a list the tuner would time none of, the first entry
        # launches, marked for an alternate text. Controls: a listed config
        # at the line, or the switch off, and the adjust compiles nothing
        from torch._inductor.schedule_tree import adjust, cost, launch, triton_emit

        origin, read = launch.launch_origin, launch.reading
        real, lists = launch.TreeAutotuner._spill_adjust, triton_emit.launch_configs
        states, timed, metas, tails, refuse = [], [], [], [], []
        guards = cost.guards

        def guarded(k, dev):
            return ["refused"] if k.config in refuse else guards(k, dev)

        def launched(fn, args, spills=40, entries=None, regs=255, clean=0, **extra):
            seen, listed = [], []

            def cut(*a, **kw):
                kind, configs, why = lists(*a, **kw)
                return kind, configs[:entries], why

            def checked(tuner, declared):
                config = launch.entry_of(tuner.launchers[0].config)
                seen.append((origin(tuner, declared), tuner.adjust_rows, config))
                states.append(tuner.autotune_cache_info["autotune_cache_state"])
                meta = tuner.inductor_meta
                metas.append(meta.get(adjust.META_KEY))
                tails.append((declared[-1], meta.get(adjust.REFUSED_KEY)))
                return seen[-1][0]

            def adjusted(tuner):
                # the last `clean` launchers keep their own compiled readings
                faked_n = len(tuner.launchers) - clean
                listed.extend(x.config for x in tuner.launchers[:faked_n])
                rows = real(tuner)
                timed.append([launch.entry_of(x.config) for x in tuner.launchers])
                return rows

            def faked(launcher):
                if any(launcher.config is c for c in listed):
                    launcher.n_regs, launcher.n_spills = regs, spills
                return read(launcher)

            torch._dynamo.reset()
            patch = {"triton.schedule_tree_mode": "take_all", "compile_threads": 1}
            patch.update(extra)
            with (
                inductor_config.patch({"force_disable_caches": True, **patch}),
                mock.patch.object(triton_emit, "launch_configs", cut),
                mock.patch.object(launch, "launch_origin", checked),
                mock.patch.object(launch.TreeAutotuner, "_spill_adjust", adjusted),
                mock.patch.object(launch, "reading", faked),
                mock.patch.object(cost, "guards", guarded),
            ):
                out = torch.compile(fn)(*args)
            self._close(out, fn(*args), dict(atol=1e-2, rtol=1e-2))
            [only] = seen
            return only

        on = {"triton.schedule_tree_spill_adjust": True}
        off = {"triton.schedule_tree_spill_adjust": False}
        looped = {"triton.persistent_reductions": False, "entries": 1}
        row = (torch.randn(4096, 1025, device=GPU_TYPE),)
        softmax = lambda x: torch.softmax(x, -1)  # noqa: E731
        how, rows, config = launched(softmax, row, **looped)
        self.assertEqual(how, "adjust", str(rows))
        self.assertEqual((rows[0]["move"], rows[0]["spills"]), ("entry", 40))
        [kept] = [r for r in rows if r["survivor"]]
        self.assertEqual(kept["config"], config)
        self.assertIn(kept["move"], ("half_r", "net"))
        self.assertLessEqual(kept["spills"], adjust.SPILL_LINE)
        self.assertLessEqual(len(rows), 1 + adjust.ATTEMPTS)
        self.assertEqual({r["policy"] for r in rows}, {adjust.POLICY})

        how, rows, config = launched(softmax, row, spills=16, **looped, **on)
        self.assertEqual((rows, how), ([], "declared"))
        how, rows, config = launched(softmax, row, **looped, **off)
        self.assertEqual((rows, how), (None, "declared"))
        # on by default with no key in the meta; off writes the key
        self.assertEqual((metas[0], metas[-1]), (None, False))

        # a clean second cell holds the adjust off when the guards pass it.
        # Refused by a cost guard it is the list's tail (adjust.REFUSED_KEY),
        # an estimate's refusal: still listed, but the adjust runs on the
        # first cell as if the tail were not there
        two = {"triton.persistent_reductions": False, "entries": 2, "clean": 1}
        how, rows, config = launched(softmax, row, **two)
        self.assertEqual((rows, how, tails[-1][1]), ([], "declared", None))
        refuse.append(tails[-1][0])
        how, rows, config = launched(softmax, row, **two)
        refuse.clear()
        self.assertEqual(tails[-1], (tails[-2][0], 1))
        self.assertEqual((rows[0]["move"], rows[0]["listed"]), ("entry", False))
        self.assertIn(tails[-1][0], timed[-1])

        rms = (
            torch.randn(32768, 768, device=GPU_TYPE),
            torch.randn(768, device=GPU_TYPE),
        )
        additive = {"triton.schedule_tree_mode": "additive"}
        how, rows, config = launched(t6_rms_col, rms, regs=100, **additive, **on)
        got = [(r["move"], r["note"], r["config"], r["survivor"]) for r in rows]
        self.assertEqual(got, [("entry", "needs alternate text", config, True)])
        self.assertEqual(how, "declared")

        # a persistent entry spilling under the tuner's line (8 of 16) is not
        # replaced by the cell made of it: both go to the tuner, and the one
        # its timing picks launches
        both = {**additive, "entries": 1, "spills": 8}
        how, rows, config = launched(t6_rms_col, rms, **both, **on)
        cells = [r["config"] for r in rows]
        self.assertEqual([r["move"] for r in rows], ["entry", "warps_up"])
        self.assertEqual(
            ([r["listed"] for r in rows], timed[-1]), ([True, True], cells)
        )
        self.assertEqual(how, "adjust" if config == cells[1] else "declared")
        self.assertIn(config, cells)

        # caches on: the lone launcher the adjust leaves is saved in the
        # autotune cache (opened for a one-entry persistent list, which stock
        # keeps none for), and the same text compiled as by a later process
        # reads it and runs no adjust. Neither survivor is a config stock's
        # scaling makes (looped far under its ceiling: the net cell;
        # persistent at it: twice the warps), so its origin is "adjust" again
        cached = {"force_disable_caches": False, "fx_graph_cache": False, **on}
        forced = torch.compiler.config._config["force_disable_caches"]
        runs = (
            (softmax, row, {**looped, "regs": 100}, "net"),
            (t6_rms_col, rms, {**additive, "entries": 1}, "warps_up"),
        )
        with fresh_cache(), mock.patch.object(forced, "env_value_force", False):
            for fn, args, kind, move in runs:
                how, rows, config = launched(fn, args, **kind, **cached)
                self.assertEqual(rows[-1]["survivor"] and rows[-1]["move"], move)
                clear_caches()
                again = launched(fn, args, **kind, **cached)
                self.assertEqual(again, ("adjust", None, config))
                self.assertEqual(states[-2:], ["miss", "hit"])
        # two cells timed: the tuner saves its winner as any autotune's, and
        # the later process launches that cell and runs no adjust
        with fresh_cache(), mock.patch.object(forced, "env_value_force", False):
            how, rows, config = launched(t6_rms_col, rms, **both, **cached)
            self.assertEqual([r["listed"] for r in rows], [True, True])
            clear_caches()
            again = launched(t6_rms_col, rms, **both, **cached)
            self.assertEqual(again, (how, None, config))
            self.assertEqual(states[-2:], ["miss", "hit"])

    def test_persistent_list_holds_each_planner_entry_at_one_warp(self):
        # warps are an axis of their own on a persistent kernel: outside
        # max_autotune its list is `default_list` plus each of the generator's
        # entries again at one warp, and a looped kernel's is `looped_list`.
        # Under the switch a persistent kernel launches `short_list` of
        # `default_list` (short) and a looped one `default_list` (step_a).
        # The list is what launches
        from torch._inductor.schedule_tree import triton_emit

        lists, made = triton_emit.launch_configs, triton_emit.config_lists
        short, kernel = triton_emit.short_list, triton_emit.Adapter
        decorator = kernel.heuristics_decorator
        owns, seen, shorts, sizes = [], [], [], []

        def recorded(*args):
            owns.append(made(*args))
            return owns[-1]

        def listed(*args, **kwargs):
            n = len(owns)
            out = lists(*args, **kwargs)
            if len(owns) > n:
                seen.append((out[0], *owns[-1], out[1]))
            return out

        def shortened(out, hints, inp):
            shorts.append((out, hints, short(out, hints, inp)))
            return shorts[-1][2]

        def decorated(self, size_hints, *args):
            n = len(shorts)
            out = decorator(self, size_hints, *args)
            sizes.extend((size_hints, hints) for _, hints, _ in shorts[n:])
            return out

        x = torch.randn(4096, 512, device=GPU_TYPE)
        y = torch.randn(8192, 24, device=GPU_TYPE)
        patch = {"triton.schedule_tree_mode": "take_all", "force_disable_caches": True}
        for rule in ("", "short", "step_a"):
            seen.clear()
            shorts.clear()
            sizes.clear()
            torch._dynamo.reset()
            with (
                inductor_config.patch(patch),
                mock.patch.dict(os.environ, {"ST_LIST_RULE": rule}),
                mock.patch.object(triton_emit, "config_lists", recorded),
                mock.patch.object(triton_emit, "launch_configs", listed),
                mock.patch.object(triton_emit, "short_list", shortened),
                mock.patch.object(kernel, "heuristics_decorator", decorated),
            ):
                torch.compile(lambda x: (x.sum(0), x.sum(1)))(x)
                torch.compile(lambda y: (y.sum(-1), y.amax(-1)))(y)
            added = looped = full = 0
            for kind, own, theirs, emitted, out in seen:
                want = triton_emit.default_list(own, theirs)
                n = len(want)
                if kind == "persistent_reduction" and rule == "short":
                    base, _, want = next(s for s in shorts if s[2] == emitted)
                    self.assertEqual(base, triton_emit.default_list(own, theirs))
                    keys = [{**c, "num_stages": 1} for c in base]
                    first = [c for i, c in enumerate(base) if keys[i] not in keys[:i]]
                    head = first[:3]
                    self.assertEqual(want[: len(head)], head)
                    full += len(want) - len(head)
                elif kind == "persistent_reduction":
                    want += [{**c, "num_warps": 1} for c in own]
                    want = [c for i, c in enumerate(want) if c not in want[:i]]
                    added += len(want) - n
                elif rule != "step_a":
                    want = triton_emit.looped_list(own, theirs)
                    looped += want != triton_emit.default_list(own, theirs)
                self.assertEqual(emitted, want)
                self.assertEqual(out, emitted)
            # the rule reads the emitted kernel's own size_hints
            self.assertEqual(bool(sizes), rule == "short")
            for size_hints, hints in sizes:
                self.assertEqual(size_hints, hints)
            self.assertEqual(full > 0, rule == "short")
            self.assertEqual(added > 0, rule != "short")
            self.assertEqual(looped > 0, rule != "step_a")

    def test_a_guard_refuses_a_cell_not_the_kernel(self):
        # the guards read every listed cell: while another listed cell passes
        # a refused cell is not priced and the first REFUSED_TAIL of them are
        # listed last, counted in the text's meta, and the kernel is still
        # the tree's. Controls: with no cell refused the list is whole and
        # the text has no count, with every cell refused the list stands (the
        # decision then refuses the form on its fastest cell), and a
        # re-emitted node (replace mode; additive under emit_every_kernel) is
        # priced on Inductor's list whole
        from torch._inductor.schedule_tree import cost

        def fn(x):
            return (x * 3).sum(dim=1), (x + 1).sum(dim=1)

        args = (torch.randn(4096, 512, device=GPU_TYPE),)
        priced = []
        real_costs = cost.kernel_costs

        def kernel_costs(*a):
            priced.append(real_costs(*a))
            return priced[-1]

        def lists(refuse):
            def guards(k, dev):
                return ["refused"] if refuse(k.config) else []

            torch._dynamo.reset()
            fusion.shadow_log.clear()
            patch = {"triton.schedule_tree_mode": "take_all", "compile_threads": 1}
            with (
                inductor_config.patch({**patch, "force_disable_caches": True}),
                mock.patch.object(cost, "guards", guards),
                mock.patch.object(cost, "kernel_costs", kernel_costs),
            ):
                out, codes = run_and_get_code(torch.compile(fn), *args)
            self._close(out, fn(*args), dict(atol=1e-2, rtol=1e-2))
            tree = ("tree", "tree_fused")
            recs = {r.kernel_name: r for r in fusion.shadow_log if r.status in tree}
            pat = r"configs=(\[.*?\]),\n([^@]*)@triton\.jit\ndef (\w+)\("
            heads = re.findall(pat, "\n".join(codes), re.DOTALL)
            emitted = {n: ast.literal_eval(c) for c, _, n in heads if n in recs}
            # the record carries the list the decorator names, and the model's
            # inputs of every cell on it with the guards the cell fails
            for n, cfgs in emitted.items():
                self.assertEqual(recs[n].fingerprint["launch_configs"], cfgs, n)
                marks = [bool(m["guards"]) for m in recs[n].model]
                self.assertEqual(marks, [refuse(c) for c in cfgs], n)
            tail = r"'schedule_tree_refused': (\d+)"
            tails = {n: re.findall(tail, meta) for _, meta, n in heads if n in recs}
            return emitted, {n: int(t[0]) for n, t in tails.items() if t}

        whole, tails = lists(lambda cfg: False)
        self.assertEqual(tails, {})
        name, listed = next((n, c) for n, c in whole.items() if len(c) > 2)
        costs = next(k for k in priced if [x.config for x in k] == listed)
        dev = cost.device_constants(args[0].device)
        fastest = min(costs, key=lambda k: cost.time_bytes(k, dev))
        drop = next(k.config for k in costs if k is not fastest)

        def under(refused, reemit=False):
            def guards(k, dev):
                return ["refused"] if refused(k) else []

            plan = types.SimpleNamespace(reemit=reemit)
            real = types.SimpleNamespace(inductor=plan)
            with (
                mock.patch.object(cost, "guards", guards),
                mock.patch.object(cost, "kernel_costs", lambda *a: costs),
                mock.patch.object(cost, "_device_of", lambda k: args[0].device),
            ):
                pick = cost.kernel_cost(name, None, real, None)
                return [k.config for k in cost.launched(costs, dev, reemit)], pick

        rest = [c for c in listed if c != drop]
        others = [k for k in costs if k is not fastest]
        second = min(others, key=lambda k: cost.time_bytes(k, dev))
        self.assertEqual(under(lambda k: False), (listed, fastest))
        self.assertEqual(under(lambda k: k.config == drop), (rest, fastest))
        self.assertEqual(
            under(lambda k: k is fastest), ([k.config for k in others], second)
        )
        self.assertEqual(under(lambda k: True), (listed, fastest))
        emitted, tails = lists(lambda cfg: cfg == drop)
        self.assertEqual((emitted[name], tails[name]), (rest + [drop], 1))
        self.assertEqual(under(lambda k: k.config == drop, True), (listed, fastest))
        # of two refused cells the first in listed order is the one listed
        cut = [k.config for k in others][:2]
        emitted, tails = lists(lambda cfg: cfg in cut)
        kept = [c for c in listed if c not in cut]
        self.assertEqual(cost.REFUSED_TAIL, 1)
        self.assertEqual((emitted[name], tails[name]), (kept + cut[:1], 1))

    def test_symbolic_reduction_list_does_not_count_size_symbols(self):
        # reduction() counts the "ks" names of a signature and, when there are
        # any, returns the one config of its num_dynamic branch. A tree
        # kernel's list is made with no names, so a kernel with symbolic sizes
        # launches the list the model priced (the static rule's), the cells
        # a guard refuses last. The branch only acts on an outer reduction
        # over more than 8 * 4096 outputs.
        # Control: the kernel has a ks argument, and the same call with one
        # name gives another list
        from torch._inductor.runtime import triton_heuristics as th

        def fn(x):
            return (x * 3).sum(dim=0)

        stock, calls = th.reduction, []
        stock_refused, refusals = cost.refused_configs, []

        def reduction(*args, **kwargs):
            out = stock(*args, **kwargs)
            if kwargs.get("return_configs"):
                calls.append((args, kwargs, out))
            return out

        def refused_configs(*args):
            refusals.append(stock_refused(*args))
            return refusals[-1]

        torch._dynamo.reset()
        fusion.shadow_log.clear()
        x = torch.randn(64, 65536, device=GPU_TYPE)
        patch = {"triton.schedule_tree_mode": "take_all", "compile_threads": 1}
        with (
            inductor_config.patch({**patch, "force_disable_caches": True}),
            mock.patch.object(th, "reduction", reduction),
            mock.patch.object(cost, "refused_configs", refused_configs),
        ):
            out, codes = run_and_get_code(torch.compile(fn, dynamic=True), x)
        self.assertEqual(out, fn(x), rtol=1e-4, atol=1e-3)
        tree = [r.kernel_name for r in fusion.shadow_log if r.status == "tree"]
        self.assertTrue(tree, [r.why for r in fusion.shadow_log])
        pat = rf"configs=(\[.*?\]),\n.*?def {tree[0]}\((.*?)\):"
        head = re.search(pat, "\n".join(codes), re.DOTALL)
        self.assertIn("ks0", head.group(2))
        self.assertTrue(calls)

        def listed(cfgs):
            return [{**c.kwargs, "num_warps": c.num_warps} for c in cfgs]

        for (hints, hint, triton_meta, *rest), kwargs, cfgs in calls:
            self.assertEqual(triton_meta["signature"], {})
            named = {**triton_meta, "signature": {"ks0": None}}
            counted = stock(hints, hint, named, *rest, **kwargs)
            self.assertNotEqual(listed(counted), listed(cfgs))

        def unstaged(cfgs):
            return [{k: v for k, v in c.items() if k != "num_stages"} for c in cfgs]

        emitted = unstaged(ast.literal_eval(head.group(1)))
        priced = [listed(th.unique_configs(call[-1])) for call in calls]
        refused = unstaged([c for r in refusals for c in r])

        def last(p):
            return [c for c in p if c not in refused] + [c for c in p if c in refused]

        self.assertIn(emitted, [last(p) for p in priced])

    def test_priced_partials_are_the_emitted_workspaces(self):
        # the partials the model prices (KernelCost.cols, partial_width and
        # partial_bytes under every config of the kernel's list) against the
        # ones the lowering allocates: a wrapper form's workspace [parts,
        # row] per partial (Program.partials), the node form's own [P, cols]
        # buffer. sum_84a4's split 16 form keeps the grid dim x (512 chunks
        # x 768 columns, 12 programs along x per chunk under XBLOCK 64),
        # sum_4a44's lane form has a row per lane, T6's node form 4 chunks
        # per program; an fp64 sum's elements are 8 B, a bf16 output's are
        # the fp32 it is accumulated in (a half's too), an int32 sum's the
        # int64 it promotes to; 8200 rows are 513 chunks of 16. The priced
        # element size is the member buffer's, the emitted one the renamed
        # final output's: asserted equal per partial. Control: the rule
        # before (a row of one element per reduced output, a row per
        # launched program) is not the split form's workspace
        def sum_84a4(x, m, dtype=None, cast=torch.bfloat16):
            y = (x.view(-1, 768) * m).to(cast)
            return y, y.sum(0, dtype=dtype)

        def sum_4a44(a, b, dtype=None):
            y = (a.float() * b.float().sigmoid()).to(torch.bfloat16)
            return y, y.sum((0, 2, 3), dtype=dtype)

        def partials(fn, args, env):
            seen = []
            record = fusion._shadow_tree_record

            def emitted(snodes, plan, *a, **kw):
                hint = V.graph.sizevars.optimization_hint
                bufs = [
                    b
                    for m in plan.kernel.members
                    if m.grid_reduced
                    for b in m.write_bufs
                ]
                finalize = plan.kernel.finalize.get("chunk")
                lanes = bool(plan.kernel.lane_reduced)
                form = "node" if finalize == "node" else "lanes" if lanes else "split"
                ws = [p.ws for p in plan.emitter.p.partials.values()]
                for b in bufs if ws else []:
                    out = plan.emitter.p.partials[plan.renames.get(b, b)]
                    self.assertEqual(partial_dtype(V.graph.get_dtype(b)), out.ws.dtype)
                shapes = [(hint(math.prod(w.shape[1:])), w.dtype.itemsize) for w in ws]
                nbytes = sum(hint(math.prod(w.shape)) * w.dtype.itemsize for w in ws)
                if bufs and not ws:
                    # the node form: the member's own [P, cols] buffer
                    for b in bufs:
                        size = [hint(n) for n in V.graph.get_buffer(b).get_size()]
                        itemsize = V.graph.get_dtype(b).itemsize
                        shapes.append((math.prod(size[1:]), itemsize))
                        nbytes += math.prod(size) * itemsize
                if bufs:
                    priced = cost.kernel_costs(
                        "k", plan.kernel, plan.real, V.graph.scheduler
                    )
                    member_bytes = sum(
                        hint(V.graph.get_numel(b)) * V.graph.get_dtype(b).itemsize
                        for b in bufs
                    )
                    seen.append((form, shapes, nbytes, priced, member_bytes))
                return record(snodes, plan, *a, **kw)

            torch._dynamo.reset()
            patch = {"triton.schedule_tree_mode": "additive", "compile_threads": 1}
            with (
                inductor_config.patch({**patch, "triton.nested_reduction": False}),
                mock.patch.dict(os.environ, env),
                mock.patch.object(fusion, "_shadow_tree_record", emitted),
            ):
                run_and_get_code(torch.compile(fn), *args)
            self.assertTrue(seen, fn)
            return seen

        forced = {"ST_FUSION_DECISION_BYPASS": "1"}
        bf16 = dict(device=GPU_TYPE, dtype=torch.bfloat16)
        args_84a4 = (
            torch.randn(4, 2048, 768, device=GPU_TYPE),
            torch.rand(8192, 768, device=GPU_TYPE) > 0.5,
        )
        args_4a44 = (
            torch.randn(128, 16, 112, 112, **bf16),
            torch.randn(128, 16, 112, 112, **bf16),
        )
        ragged = (
            torch.randn(8200, 768, device=GPU_TYPE),
            torch.rand(8200, 768, device=GPU_TYPE) > 0.5,
        )
        args_t6 = (
            torch.randn(32768, 256, device=GPU_TYPE),
            torch.randn(256, device=GPU_TYPE),
        )
        f64, f16, i32 = torch.float64, torch.float16, torch.int32
        cases = [
            (sum_84a4, (*args_84a4, torch.float32), forced, "split", [(768, 4)]),
            (sum_84a4, args_84a4, forced, "split", [(768, 4)]),
            (sum_84a4, (*args_84a4, f64), forced, "split", [(768, 8)]),
            (sum_84a4, (*args_84a4, None, f16), forced, "split", [(768, 4)]),
            (sum_84a4, (*args_84a4, None, i32), forced, "split", [(768, 8)]),
            (sum_84a4, ragged, forced, "split", [(768, 4)]),
            (sum_4a44, args_4a44, forced, "lanes", [(16, 4)]),
            (sum_4a44, (*args_4a44, f64), forced, "lanes", [(16, 8)]),
            (t6_rms_col, args_t6, {}, "node", [(256, 4)]),
        ]
        old_rule = []
        for fn, args, env, want_form, want in cases:
            for form, shapes, nbytes, priced, member in partials(fn, args, env):
                self.assertEqual(form, want_form, fn.__name__)
                self.assertEqual(shapes, want, fn.__name__)
                if args is ragged:
                    self.assertEqual(nbytes, 513 * 768 * 4)
                elems = sum(n for n, _ in shapes)
                width = sum(n * size for n, size in shapes) / elems
                # an eager finalize writes one row per partial; the member's
                # buffer (the absorbed split's [parts, row]) is not it
                row_bytes = 0 if form == "node" else round(elems * width)
                self.assertNotEqual(member, row_bytes)
                for k in priced:
                    self.assertEqual(k.finalize_out_bytes, row_bytes, fn.__name__)
                    self.assertEqual(k.cols, elems, (fn.__name__, k.config))
                    self.assertEqual(k.partial_width, width, (fn.__name__, k.config))
                    self.assertEqual(k.partial_bytes, nbytes, (fn.__name__, k.config))
                    if fn is sum_84a4:
                        old_rule.append(k.programs * len(shapes) * 4 == nbytes)
        self.assertEqual(old_rule, [False] * 18)

    def test_priced_stores_are_the_emitted_stores(self):
        # a persistent kernel holds every member's value over the whole row:
        # the softmax's division, after the amax and the sum fold, reads
        # neither back, and the text stores the output alone. The stores the
        # model prices are the text's (before: the amax and the sum were
        # priced as stored and read back, three stores against one)
        seen = []
        record = fusion._shadow_tree_record

        def emitted(snodes, plan, kernel_name, *a, **kw):
            kc = cost.kernel_cost("k", plan.kernel, plan.real, V.graph.scheduler)
            priced = sorted(plan.renames.get(b, b) for b in kc.stores)
            ptrs = plan.emitter.k.args.output_buffers
            seen.append((kernel_name, plan.real.inductor.persistent, priced, ptrs))
            return record(snodes, plan, kernel_name, *a, **kw)

        x = torch.randn(256, 12, 513, device=GPU_TYPE)
        torch._dynamo.reset()
        with (
            inductor_config.patch({"triton.schedule_tree_mode": "take_all"}),
            mock.patch.object(fusion, "_shadow_tree_record", emitted),
        ):
            fn = torch.compile(lambda x: torch.softmax(x, -1))
            out, codes = run_and_get_code(fn, x)
        ((name, persistent, priced, ptrs),) = seen
        self.assertTrue(persistent)
        text = codes[0][codes[0].index(f"def {name}") :]
        text = text[: text.index("'''")]
        buf_of = {ptr: buf for buf, ptr in ptrs.items()}
        stored = sorted({buf_of[p] for p in re.findall(r"tl\.store\((\w+)", text)})
        self.assertEqual(len(stored), 1)
        self.assertEqual(priced, stored)
        self.assertEqual(out, torch.softmax(x, -1))

    def test_cost_at_prices_a_config_from_the_facts(self):
        # kernel_costs is cost_at over the facts' list, price_cell is the
        # cell's time_bytes and guards, and the same facts price a config the
        # list does not hold. Control: twice the bandwidth moves a price
        def fn(x, w):
            var = x.pow(2).mean(-1, keepdim=True)
            y = x * (var + 1e-6).rsqrt() * w
            return y.view(4096, 128, 32).abs().amax(-1)

        x = torch.randn(4096, 4096, device=GPU_TYPE)
        w = torch.randn(4096, device=GPU_TYPE)
        seen = []
        real_costs = cost.kernel_costs

        def record(*args):
            seen.append((cost.kernel_facts(*args), real_costs(*args)))
            return seen[-1][1]

        with mock.patch.object(cost, "kernel_costs", record):
            self._decision(fn, (x, w))
        tree = [r for r in fusion.shadow_log if r.status in ("tree", "tree_fused")]
        self.assertTrue(tree and seen, [r.why for r in fusion.shadow_log])
        moved = 0
        for facts, costs in seen:
            dev = facts.dev
            fast = dataclasses.replace(dev.k, bandwidth=2 * dev.k.bandwidth)
            fast_dev = dataclasses.replace(dev, k=fast)
            self.assertTrue(costs == [cost.cost_at(facts, c) for c in facts.configs])
            us = 1e6 / dev.k.bandwidth
            for c, k in zip(facts.configs, costs):
                p = cost.price_cell(facts, c)
                self.assertTrue(p["time_us"] == cost.time_bytes(k, dev) * us)
                self.assertEqual(p["guards"], cost.guards(k, dev))
                moved += cost.price_cell(facts, c, fast_dev)["time_us"] != p["time_us"]
            off = {**facts.configs[0], "num_warps": 3}
            self.assertNotIn(off, facts.configs)
            k = cost.cost_at(facts, off)
            self.assertEqual((k.config, k.realized_warps), (off, 3))
            self.assertGreater(cost.price_cell(facts, off)["time_us"], 0)
        self.assertGreater(moved, 0)

    def test_kernel_costs_memo_is_the_fresh_pricing(self):
        # a kernel priced again on its realization (the shadows' re-pricing,
        # the record at codegen) is answered from the realization's memo:
        # every answer is the pricing made afresh under the caller's name,
        # and a move the kernel takes after it was priced is priced again
        def fn(x, m):
            y = (x.view(-1, 768) * m).to(torch.bfloat16)
            return y, y.sum(0)

        priced = cost.kernel_costs
        hits, after_move = [], []

        def checked(name, kernel, real, scheduler):
            n = len(real.priced)
            got = priced(name, kernel, real, scheduler)
            hits.append(n > 0 and len(real.priced) == n)
            if hits[-1] and not after_move:
                kernel.moves.append("a move")
                priced(name, kernel, real, scheduler)
                kernel.moves.pop()
                after_move.append(len(real.priced) - n)
            real.priced.clear()
            self.assertEqual(got, priced(name, kernel, real, scheduler))
            self.assertEqual([k.name for k in got], [name] * len(got))
            return got

        args = (
            torch.randn(4, 2048, 768, device=GPU_TYPE),
            torch.rand(8192, 768, device=GPU_TYPE) > 0.5,
        )
        torch._dynamo.reset()
        patch = {"triton.schedule_tree_mode": "additive", "compile_threads": 1}
        with (
            inductor_config.patch({**patch, "triton.nested_reduction": False}),
            mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"}),
            mock.patch.object(cost, "kernel_costs", checked),
        ):
            run_and_get_code(torch.compile(fn), *args)
        self.assertTrue(any(hits))
        self.assertEqual(after_move, [1])

    def test_eager_finalize_is_priced_with_the_device_table(self):
        # a wrapper candidate's partials are written at the stream's rate and
        # read back by the eager finalize at the device's measured rate, with
        # its fixed time per output; the node form's second stages read them
        # at the stream's rate, each a kernel under no less than a kernel's
        # floor, and pay launches. The B200 prices the same candidate with
        # its own two constants
        mb = 2**20
        side = cost.KernelCost("side", {"x": (64 * mb, 1.0)}, {}, 1024)
        wrapper = dataclasses.replace(
            side,
            partial_elems=mb,
            partial_width=4.0,
            finalizes=2,
            finalize_out_bytes=4096,
        )
        node = dataclasses.replace(
            wrapper, finalizes=0, finalize_out_bytes=0, finalize_launches=2
        )
        added = []
        for k in (cost.H100, cost.B200):
            dev = cost.Device(132, 60 * mb, k=k)
            d = cost.fusion_decision([side], wrapper, dev)
            read_back = dev.bytes_of(4 * mb / k.finalize_bandwidth)
            fixed = dev.bytes_of(2 * k.finalize_seconds)
            self.assertAlmostEqual(d.added, 4 * mb + read_back + 4096 + fixed, delta=1)
            self.assertGreater(read_back, 4 * mb)
            added.append(d.added)
            # 2 MB of partials a finalize kernel: the floor binds
            launches = 2 * cost.launch_bytes(dev)
            floors = 2 * cost.floor_bytes(dev)
            self.assertGreater(floors, 4 * mb)
            d = cost.fusion_decision([side], node, dev)
            self.assertAlmostEqual(d.added, 4 * mb + floors + launches, delta=1)
            # 8 MB a finalize kernel: its read does
            wide = dataclasses.replace(node, partial_elems=4 * mb)
            d = cost.fusion_decision([side], wide, dev)
            self.assertAlmostEqual(d.added, 32 * mb + launches, delta=1)
            # two partials of one shape, fp32 (3 MB) and int64 (6 MB): the
            # floor is each finalize kernel's and binds the fp32 one's read;
            # their sum is over two floors (flooring the sum charges neither)
            floor = cost.floor_bytes(dev)
            self.assertTrue(3 * mb < floor < 6 * mb and 9 * mb > 2 * floor, floor)
            mixed = dataclasses.replace(
                node, partial_elems=3 * mb // 2, partial_width=6.0
            )
            mixed = dataclasses.replace(mixed, member_shares=(1 / 3, 2 / 3))
            d = cost.fusion_decision([side], mixed, dev)
            self.assertAlmostEqual(d.added, 9 * mb + floor + 6 * mb + launches, delta=1)
        self.assertLess(added[0], added[1])

    def test_node_finalize_floor_is_each_kernels(self):
        # the same two partials from a region: fp32 and int64 over
        # [1024, 768], finalized by one kernel each. kernel_costs records
        # their shares and the fp32 kernel alone is charged the floor
        args = (
            torch.randn(16384, 768, device=GPU_TYPE),
            torch.randn(768, device=GPU_TYPE),
        )
        patch = {"triton.schedule_tree_mode": "additive"}
        fusion.shadow_log.clear()
        with self._priced() as priced, inductor_config.patch(patch):
            out, codes = run_and_get_code(torch.compile(rms_col_count), *args)
        ref = rms_col_count(*args)
        self.assertEqual(out[0], ref[0], rtol=1e-3, atol=1e-2)
        self.assertEqual(out[1], ref[1])
        fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
        self.assertEqual(len(fused), 1, [r.why for r in fusion.shadow_log])
        self.assertIn("finalize {'chunk': 'node'}", fused[0].tree)
        self.assertNotIn(".sum(dim=0)", "\n".join(codes))
        # every rung is priced; 16 rows per program is the one launched
        node = [t for t in priced if t[0].finalize_launches == 2 and t[0].chunk == 16]
        self.assertTrue(node)
        mb = 1 << 20
        for kc, d, dev in node:
            self.assertEqual(kc.partial_bytes, 9 * mb)
            self.assertEqual(kc.member_shares, (1 / 3, 2 / 3))
            floor, launches = cost.floor_bytes(dev), 2 * cost.launch_bytes(dev)
            self.assertTrue(3 * mb < floor < 6 * mb and 9 * mb > 2 * floor, floor)
            self.assertAlmostEqual(d.added, 9 * mb + floor + 6 * mb + launches, delta=1)

    def test_step_sectors_read_the_slot_divisor(self):
        # x[8] of 4-byte elements, 32-byte sectors: a stride-1 digit stays in
        # one sector, x // 2 at stride 8 is a sector per slot, and a constant
        # offset of half the stride lands in the sectors between
        fast = [(1, 1, None, [(1, "x", 1, 8)])]
        self.assertEqual(cost.step_sectors(fast, {"x": 8}, 0, 4), (OrderedSet([0]), 8))
        slow = [(8, 1, None, [(1, "x", 2, 4)])]
        per_slot = cost.step_sectors(slow, {"x": 8}, 0, 4)[0]
        self.assertEqual(per_slot, OrderedSet(range(4)))
        wide = [(16, 1, None, [(1, "x", 1, 2)])]
        self.assertEqual(cost.step_sectors(wide, {"x": 2}, 0, 4)[0], OrderedSet([0, 2]))
        self.assertEqual(cost.step_sectors(wide, {"x": 2}, 8, 4)[0], OrderedSet([1, 3]))

    def test_screen_prices_the_node_form(self):
        # the screen's mo2 branch (finalize_form: rows a static multiple of
        # the rung, the column member a pending lowering-split pair): select()
        # prices the rung as the node form that ships, the finalize a kernel
        # over the partials and no eager finalize, and the realized node form
        # gets the same price
        args = (
            torch.randn(16384, 256, device=GPU_TYPE),
            torch.randn(256, device=GPU_TYPE),
        )
        price = r"saved [\d.]+ MB, added [\d.]+ MB, ratio [\d.]+"
        _, _, fused, _ = self._decision(t6_rms_col, args, "additive")
        self.assertEqual(len(fused), 1)
        self.assertIn("finalize {'chunk': 'node'}", fused[0].tree)
        screen, node = fused[0].estimate.split("; node form: ")
        chunked = screen.split(" | ")[0]
        self.assertIn("(chunked 16): ok", chunked)
        self.assertIn("1 finalize kernels", chunked)
        self.assertNotIn("1 finalizes", chunked)
        self.assertEqual(re.search(price, chunked)[0], re.search(price, node)[0])
        # priced as the wrapper (the routing patched out), the same rung is
        # under the margin at the measured eager finalize and the region is
        # declined: the constants do not land without the routing
        with mock.patch.object(cost.KernelCost, "node_form", lambda self: self):
            _, _, fused, declined = self._decision(t6_rms_col, args, "additive")
        self.assertEqual(fused, [], [r.estimate for r in fused])
        priced = [m for m in declined if "(chunked 16)" in m]
        self.assertTrue(priced, declined)
        self.assertRegex(priced[0], r"\(chunked 16\): saved [^|]*under the margin")
        self.assertRegex(priced[0], r"\(chunked 16\): [^|]*1 finalizes")

    def test_screen_prices_the_wrapper_form(self):
        # the screen's wrapper branch: 30001 rows are not a multiple of any
        # rung, so the candidate is priced with its eager finalize, and that
        # is the form and the price that ship (no second decision). A control
        # for the routing: a screen that prices every candidate as the
        # wrapper passes it too; it fails when the screen prices the node
        # form where the take path cannot build it
        args = (
            torch.randn(30001, 768, device=GPU_TYPE),
            torch.randn(768, device=GPU_TYPE),
        )
        with self._priced() as priced:
            out, _, fused, _ = self._decision(t6_rms_col, args, "additive")
        self.assertEqual(out, t6_rms_col(*args), rtol=1e-3, atol=1e-2)
        self.assertEqual(len(fused), 1)
        self.assertIn("finalize {'chunk': 'wrapper'}", fused[0].tree)
        estimate = fused[0].estimate
        screen = estimate.split(" | ")[0]
        self.assertRegex(screen, r"\(chunked 16\): ok [^|]*1 finalizes")
        self.assertNotIn("finalize kernels", estimate)
        self.assertNotIn("node form:", estimate)
        self.assertNotIn("wrapper form:", estimate)
        # the recorded price is the eager finalize's, by hand
        took = [(kc, d, dev) for kc, d, dev in priced if d.text in screen]
        self.assertTrue(took, estimate)
        for kc, d, dev in took:
            self.assertAlmostEqual(d.added, self._wrapper_added(kc, dev), delta=1)

    def test_screen_prices_a_split_rung_on_its_own_realization(self):
        # Astra's review of the routing: a split chunk is a boundary of the
        # rows var, so each rung of the split spelling has its own grid.
        # 16384 rows over [1024 groups, 16]: split 16 falls on the atoms'
        # boundary (a chunked grid dim: the node form); split 32 adds one (no
        # chunked grid dim: the wrapper). The placeholder realization (16)
        # says node form for both; the screen prices each rung on its own
        args = (
            torch.randn(16384, 768, device=GPU_TYPE),
            torch.randn(768, device=GPU_TYPE),
            torch.rand(1024, 1, 1, device=GPU_TYPE) + 0.5,
        )
        ref = rms_flat_col(*args)
        real_select = fusion.select

        def run(size):
            seen = []

            def split_only(scheduler, base, realized, *rest, **kw):
                # the chunked spelling of the same candidate set aside: the
                # split one is what the take path gets
                realized = [(c, r) for c, r in realized if c.split is not None]
                scored, text = real_select(scheduler, base, realized, *rest, **kw)
                seen.extend(scored)
                return scored, text

            patch = {
                "triton.schedule_tree_mode": "additive",
                "triton.mix_order_reduction_split_size": size,
                "force_disable_caches": True,
            }
            torch._dynamo.reset()
            fusion.shadow_log.clear()
            with (
                mock.patch.object(fusion, "select", split_only),
                self._priced() as priced,
                self._declines() as declines,
                inductor_config.patch(patch),
            ):
                out, codes = run_and_get_code(torch.compile(rms_flat_col), *args)
            self.assertEqual(out, ref, rtol=1e-3, atol=1e-2)
            fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
            return seen, fused, "\n".join(codes), priced, declines

        # the placeholder's own rung: the node form, as realized
        seen, fused, code, _, _ = run(16)
        self.assertEqual([(s.cand.chunk, s.form[0]) for s in seen], [(16, "mo2")])
        self.assertEqual(len(fused), 1)
        self.assertIn("finalize {'chunk': 'node'}", fused[0].tree)
        self.assertNotIn(".sum(dim=0)", code)
        # rung 32 on its own realization: the wrapper, priced at the screen
        # with its eager finalize (by hand), no finalize kernel
        seen, fused, code, priced, declines = run(32)
        self.assertEqual(len(seen), 1)
        self.assertEqual((seen[0].cand.chunk, seen[0].form[0]), (32, "wrapper"))
        self.assertIn("no chunked grid dim", seen[0].form[1])
        rows = str(seen[0].realized_as)
        rung = [(kc, d, dev) for kc, d, dev in priced if kc.name == rows]
        self.assertTrue(rung)
        for kc, d, dev in rung:
            self.assertEqual((kc.chunk, kc.finalizes, kc.finalize_launches), (32, 1, 0))
            self.assertAlmostEqual(d.added, self._wrapper_added(kc, dev), delta=1)
        # this wrapper does not lower (its partial has no chunk slot): the
        # candidate is declined by name, with no node form attempted
        self.assertEqual(fused, [], [r.estimate for r in fused])
        self.assertTrue(any("partial over unchunked" in m for m in declines), declines)
        self.assertEqual([kc.name for kc, _, _ in priced if kc.finalize_launches], [])

    def test_changed_chunk_wrapper_records_its_realized_price(self):
        # a wrapper-form take at a chunk other than the one it was realized
        # at (the ladder pinned to 32; the wrapper forced as the gate's
        # control does): the chunk's own realization is priced again and
        # that decision, not the screen's on the placeholder's kernel, is
        # the plan's record, beside the eager finalize in the emitted code
        args = (
            torch.randn(32768, 768, device=GPU_TYPE),
            torch.randn(768, device=GPU_TYPE),
        )
        patch = {
            "triton.schedule_tree_mode": "additive",
            "triton.mix_order_reduction_split_size": 32,
            "force_disable_caches": True,
        }
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        with (
            self._cheap_eager_finalize(),
            self._priced() as priced,
            mock.patch.dict(os.environ, {"ST_WRAPPER_FINALIZE": "1"}),
            inductor_config.patch(patch),
        ):
            out, codes = run_and_get_code(torch.compile(t6_rms_col), *args)
        self.assertEqual(out, t6_rms_col(*args), rtol=1e-3, atol=1e-2)
        fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
        self.assertEqual(len(fused), 1, [r.why for r in fusion.shadow_log])
        self.assertIn("finalize {'chunk': 'wrapper'}", fused[0].tree)
        code = "\n".join(codes)
        self.assertIn("ws_ptr", code)
        self.assertEqual(code.count(".sum(dim=0)"), 1)
        self.assertIn("; wrapper form: ", fused[0].estimate)
        screen, own = fused[0].estimate.split("; wrapper form: ")
        self.assertRegex(screen, r" 32\): ok [^|]*1 finalizes")
        took = [(kc, d, dev) for kc, d, dev in priced if d.text == own]
        self.assertTrue(took, own)
        for kc, d, dev in took:
            # the kernel realized at 32, not the placeholder's re-chunked
            self.assertRegex(kc.name, r" 32\)$")
            self.assertAlmostEqual(d.added, self._wrapper_added(kc, dev), delta=1)

    def test_node_form_late_decline_reprices_the_wrapper(self):
        # the screen says node form and the take path declines it late: the
        # members are re-split and the node candidate then does not realize
        # (forced). The re-splits are undone, and the wrapper form that
        # stands in is priced again at its own price: declined at the
        # measured eager finalize; taken where that is cheap, the emitted
        # finalize the eager one and the recorded decision the wrapper's
        fn = layer_norm_fwd_bwd(8192, 768, torch.float32)

        def run():
            torch._dynamo.reset()
            fusion.shadow_log.clear()
            with (
                self._late_node_form_decline() as counts,
                inductor_config.patch({"triton.mix_order_reduction": False}),
                mock.patch.dict(os.environ, {"ST_WRAPPER_FINALIZE": "0"}),
                self._declines() as declines,
                self._priced() as priced,
            ):
                out, codes = run_and_get_code(torch.compile(fn))
            self._close(out, fn(), dict(rtol=1e-3, atol=1e-2))
            self.assertGreater(counts["declined"], 0)
            self.assertGreater(counts["resplit"], 0)
            self.assertEqual(counts["undone"], counts["resplit"])
            fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
            return fused, declines, "\n".join(codes), priced

        fused, declines, code, _ = run()
        self.assertEqual(fused, [], [r.estimate for r in fused])
        late = [m for m in declines if "do not realize" in m]
        self.assertTrue(late, declines)
        self.assertRegex(late[0], r"wrapper form: [^;|]*2 finalizes")
        self.assertNotIn("ws_ptr", code)
        with self._cheap_eager_finalize():
            fused, _, code, priced = run()
        self.assertEqual(len(fused), 1, [r.why for r in fusion.shadow_log])
        self.assertIn("finalize {'chunk': 'wrapper'}", fused[0].tree)
        self.assertIn("ws_ptr", code)
        self.assertEqual(code.count(".sum(dim=0)"), 2)
        screen, wrapper = fused[0].estimate.split("; wrapper form: ")
        self.assertIn("2 finalize kernels", screen)
        took = [(kc, d, dev) for kc, d, dev in priced if d.text == wrapper]
        self.assertTrue(took, wrapper)
        for kc, d, dev in took:
            self.assertEqual(kc.finalizes, 2)
            self.assertAlmostEqual(d.added, self._wrapper_added(kc, dev), delta=1)

    def test_arbiter_reroute_carries_the_wrapper_decision(self):
        # the same late decline under the arbiter: no node-form alternative;
        # the wrapper alternative is predicted at its own price, and when the
        # arbiter takes it the plan records the wrapper's decision and the
        # codegen emission is the measured wrapper kernel at its config
        import json
        import tempfile

        fn = layer_norm_fwd_bwd(8192, 768, torch.float32)
        measure, arbitrate = fusion._time_sequence, fusion.arbitrate
        offered, results = [], []

        def fixed_times(scheduler, launches, device, bound=None, inputs=None):
            # measured for real (the config that ran); the times fixed, the
            # default at 1 ms and a candidate at half of it
            t = fusion._as_timing(measure(scheduler, launches, device, None, inputs))
            default = any(launches is alts[0].launches for alts in offered)
            return (
                t
                if t.ms == float("inf")
                else dataclasses.replace(t, ms=1.0 if default else 0.5)
            )

        def noted(scheduler, alternatives, *args, **kwargs):
            offered.append(list(alternatives))
            results.append(arbitrate(scheduler, alternatives, *args, **kwargs))
            return results[-1]

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "arbiter.jsonl")
            torch._dynamo.reset()
            fusion.shadow_log.clear()
            with (
                self._late_node_form_decline() as counts,
                self._cheap_eager_finalize(),
                self._priced() as priced,
                inductor_config.patch(
                    {
                        **self.ARBITER_ON,
                        "triton.mix_order_reduction": False,
                        "triton.schedule_tree_arbiter_log": path,
                        "force_disable_caches": True,
                    }
                ),
                mock.patch.dict(os.environ, {"ST_WRAPPER_FINALIZE": "0"}),
                mock.patch.object(fusion, "_time_sequence", fixed_times),
                mock.patch.object(fusion, "arbitrate", noted),
            ):
                out, codes = run_and_get_code(torch.compile(fn))
            recs = [json.loads(ln) for ln in open(path)]
        self._close(out, fn(), dict(rtol=1e-3, atol=1e-2))
        self.assertGreater(counts["declined"], 0)
        self.assertEqual(counts["undone"], counts["resplit"])
        alts = [a for alts in offered for a in alts if a.payload is not None]
        self.assertTrue(alts)
        self.assertEqual([a.payload[0] for a in alts], ["wrapper"] * len(alts))
        chosen = [r.chosen for r in results if r.chosen is not None]
        self.assertEqual(len(chosen), 1, [r.why for r in results])
        chosen = chosen[0]
        self.assertEqual(chosen.payload[0], "wrapper")
        # predicted at the wrapper's own decision, not the screen's node form
        wrapper = [
            d for kc, d, _ in priced if kc.finalizes == 2 and -d.net == chosen.predicted
        ]
        node = [d for kc, d, _ in priced if kc.finalize_launches == 2]
        self.assertTrue(wrapper)
        self.assertTrue(node)
        self.assertNotIn(chosen.predicted, [-d.net for d in node])
        fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
        self.assertEqual(len(fused), 1, [r.why for r in fusion.shadow_log])
        self.assertIn("finalize {'chunk': 'wrapper'}", fused[0].tree)
        code = "\n".join(codes)
        self.assertIn("ws_ptr", code)
        self.assertEqual(code.count(".sum(dim=0)"), 2)
        self.assertIn("; wrapper form: ", fused[0].estimate)
        screen, own = fused[0].estimate.split("; wrapper form: ")
        self.assertIn("2 finalize kernels", screen)
        self.assertIn(own, [d.text for d in wrapper])
        # the pin: the emission is the measured wrapper kernel, frozen at
        # the config its timing ran
        timing = next(r for r in results if r.chosen is chosen).timings[chosen.name]
        pins = [r for r in recs if r.get("disposition") == "codegen"]
        self.assertEqual(len(pins), 1, pins)
        self.assertEqual(pins[0]["name"], chosen.name)
        self.assertTrue(pins[0]["pin_hit"], pins)
        self.assertTrue(timing.kernels[0]["config_dict"])
        self.assertEqual(pins[0]["frozen"], timing.kernels[0]["config_dict"])

    @parametrize("first", ("full", "padded"))
    def test_cost_fill_reads_the_padded_member_on_a_tie(self, first):
        # bb amax_sum_bf78's [op8, op9, op10]: two members allocate the same
        # lanes, one over 4 rows and one over 3 padded to 4. fill is the
        # in-bounds fraction of the widest member's step; where two members
        # are widest the one with fewer lanes in bounds sets it, whichever
        # comes first. Here: two softmaxes under one mask, 4 and 3 rows
        m = torch.randn(4096, device=GPU_TYPE)
        full = torch.randn(4096, 4, 100, device=GPU_TYPE)
        padded = torch.randn(4096, 3, 100, device=GPU_TYPE)
        order = (full, padded) if first == "full" else (padded, full)

        def fn(m, s0, s1):
            keep = m > 0
            return [
                torch.softmax(torch.where(keep[:, None, None], s, -1e4), -1)
                for s in (s0, s1)
            ]

        priced = []
        real_costs = cost.kernel_costs

        def costs(*a):
            priced.extend(ks := real_costs(*a))
            return ks

        # the guards and the margin out of the way
        with mock.patch.object(cost, "kernel_costs", costs):
            self._decision(
                fn, (m, *order), "additive", attrs={"GUARDS": (), "MARGIN": 0.0}
            )
        tied = []
        for k in priced:
            widest = max((t[1] for t in k.member_tiles), default=0)
            active = OrderedSet([t[2] for t in k.member_tiles if t[1] == widest])
            if len(active) > 1:
                tied.append(k)
                self.assertAlmostEqual(
                    k.fill, min(active) / widest, places=6, msg=k.member_tiles
                )
        self.assertTrue(tied, [k.member_tiles for k in priced])

    def test_cost_fill_steps_logs_the_loop_tail(self):
        # sum_281f's pair (a pointwise producer under a column sum over 1152
        # rows, st-integ/agent_space/sumfam/EVIDENCE.md): the fused kernel
        # loops its rows in steps of R0_BLOCK and the last step is a tail,
        # but fill reads the first step (1.0 for 1152 rows over 3 x 512).
        # fill_steps, logged for the dataset and not priced, is the mean
        # over the dim's steps; 1100 rows leave a tail under every
        # power-of-two block from 8 up
        rows = 1100
        x = torch.randn(16, rows, 1024, device=GPU_TYPE)

        def fn(x):
            return (x * 2.0 + 1.0).sum(1)

        self._decision(fn, (x,), "take_all")
        # Inductor fuses the producer into the reduction itself; the tree's
        # codegen record of that kernel carries the model entries
        recs = [r for r in fusion.shadow_log if r.status == "tree" and r.model]
        self.assertEqual(len(recs), 1, [(r.status, r.nodes) for r in fusion.shadow_log])
        entries = [e for e in recs[0].model if "R0_BLOCK" in e["config"]]
        self.assertTrue(entries, [e["config"] for e in recs[0].model])
        expected = {}
        for e in entries:
            r0 = int(e["config"]["R0_BLOCK"])
            expected[r0] = rows / (math.ceil(rows / r0) * r0)
            self.assertAlmostEqual(
                e["fill_steps"], expected[r0], places=6, msg=e["config"]
            )
            # fill, as priced, reads the first step: full under a block shorter
            # than the rows; the one step of a longer block is rows / block
            first = 1.0 if r0 < rows else rows / min(r0, 2048)
            self.assertAlmostEqual(e["fill"], first, places=6, msg=e["config"])
        # a tail somewhere in the list (R0_BLOCK 4 divides 1100: that entry
        # is rightly 1.0; from 8 up the last step is short)
        self.assertTrue(any(f < 0.995 for f in expected.values()), expected)

    def test_program_tile_is_the_product_of_the_trees_after_floors(self):
        # plan 3aa (a): the emitter allocates a program's tile as the product
        # of its range trees (RBLOCK = R0_BLOCK * R1_BLOCK * ...), so one
        # definition prices it everywhere: two sibling tiles of 2048 and
        # 1024 are a 2M-element program (the sink forward pair, 240 ms); a
        # 1024-tile beside loops of 8 and a floored 4 is 32K (the LN
        # backward one-program kernel). The generator sizes a loop with the
        # other loops at their floors and emits no candidate over the budget
        self.assertEqual(configs.program_tile(16, {"r0_": 1024}, {}), 16384)
        self.assertEqual(
            configs.program_tile(1, {"r0_": 1024}, {"r2_": 8, "r1_": 1}, {"r1_": 4}),
            32768,
        )
        self.assertFalse(
            configs.persistent_fits(
                configs.program_tile(1, {"r1_": 2048, "r0_": 1024}, {}), 2
            )
        )
        inp = configs.ConfigInputs(
            grid=[("x", 1, None)],
            nests=[configs.Nest(tile=1024, loops=("r1_", "r2_"), live=3, floor=1)],
            hints={"r1_": 16, "r2_": 256},
            lane=None,
            persistent=False,
            no_x_dim=True,
            programs=1,
            sms=132,
            floors={"r1_": 4},
        )
        cands = configs.candidates(inp)
        self.assertTrue(cands, cands)
        for c in cands:
            tile = configs.program_tile(
                1,
                {"r0_": 1024},
                {"r1_": c.get("R1_BLOCK", 1), "r2_": c.get("R2_BLOCK", 1)},
                inp.floors,
            )
            # at the primary's warps: the warps-axis alternates keep its state
            self.assertLessEqual(
                tile * 3,
                configs.LOOP_STATE_BUDGET_PER_THREAD * 32 * cands[0]["num_warps"],
                c,
            )
        # without the floor in the budget the same nest sized R2 to 8 beside R1 at 1
        loose = dataclasses.replace(inp, floors={})
        self.assertTrue(
            any(c.get("R2_BLOCK") == 8 for c in configs.candidates(loose)),
            configs.candidates(loose),
        )

    def test_invariant_tile_within_budget(self):
        # the invariant restates the generator's per-thread budget from the
        # emitted text: the body's tile constants times a config's block
        # kwargs (the LN backward's 1024 x 8 x 4 step at 3 live values is
        # 192 words a thread at 16 warps), one entry per failing config;
        # a persistent kernel's tile is modelcheck's to compare
        from types import SimpleNamespace

        from torch._inductor.schedule_tree import invariants, triton_emit

        members = [
            SimpleNamespace(rtype="sum", is_reduction=True),
            SimpleNamespace(rtype="sum", is_reduction=True),
        ]
        real = SimpleNamespace(inductor=SimpleNamespace(persistent=False, configs=None))
        head = "    configs=[{'XBLOCK': 1, 'R2_BLOCK': %d, 'R1_BLOCK': %d, 'num_warps': 16, 'num_stages': 1}],\n"
        body = "    XBLOCK: tl.constexpr = 1\n    R0_BLOCK: tl.constexpr = 1024\n"
        # the decorator of every tree kernel names a list; the budget is the
        # planner's, so a list that is Inductor's rule is not held to it
        over = head % (8, 4) + body
        with mock.patch.object(triton_emit, "rides_inductor", lambda real: True):
            riding = invariants.tile_within_budget(
                None, real, None, over, members, None
            )
        self.assertEqual(riding, [])
        with mock.patch.object(triton_emit, "rides_inductor", lambda real: False):
            bad = invariants.tile_within_budget(None, real, None, over, members, None)
            self.assertEqual(len(bad), 1, bad)
            self.assertIn(
                "32768 elements x 3 live per step, 192 words a thread over 128 (512 threads)",
                bad[0],
            )
            self.assertEqual(
                invariants.tile_within_budget(
                    None, real, None, head % (2, 4) + body, members, None
                ),
                [],
            )
            persistent = SimpleNamespace(
                inductor=SimpleNamespace(persistent=True, configs=None)
            )
            src = "    configs=[{'XBLOCK': 1, 'num_warps': 8, 'num_stages': 1}],\n    XBLOCK: tl.constexpr = 1\n    R1_BLOCK: tl.constexpr = 2048\n    R0_BLOCK: tl.constexpr = 1024\n"
            self.assertEqual(
                invariants.tile_within_budget(
                    None, persistent, None, src, members[:1], None
                ),
                [],
            )

    def test_candidates_alternates_meet_invariant_pairing(self):
        # tile_within_budget pairs the widest step with the largest live
        # count of any nest and refuses the kernel by any listed entry: a
        # 2048-element tile at 1 live beside a 16-wide loop at 7 live read the
        # sixteenth-block alternate at 2 warps as 2048 x 7 / 64 = 224 words a
        # thread, and a 4096-element tile at 4 live beside a 128-wide loop at
        # 1 live read the 4-warp alternate as 16384 x 4 / 128 = 512
        def cands(nests, hints):
            inp = configs.ConfigInputs(
                grid=[("x", 256, None)],
                nests=[configs.Nest(*n) for n in nests],
                hints=hints,
                lane=None,
                persistent=False,
                no_x_dim=True,
                programs=256,
                sms=148,
            )
            out = configs.candidates(inp)
            live = max(n.live for n in inp.nests)
            for c in out[1:]:
                step = max(
                    n.tile * math.prod(c.get(f"{p.upper()}BLOCK", 1) for p in n.loops)
                    for n in inp.nests
                )
                budget = configs.LOOP_STATE_BUDGET_PER_THREAD * 32 * c["num_warps"]
                self.assertLessEqual(step * live, budget, c)
            key = next(iter(hints)).upper() + "BLOCK"
            return [(c[key], c["num_warps"]) for c in out]

        self.assertEqual(
            cands([(2048, (), 1), (16, ("r3_",), 7)], {"r3_": 128}),
            [(128, 16), (128, 16), (64, 8), (32, 4), (128, 4)],
        )
        self.assertEqual(
            cands([(4096, (), 4), (128, ("r2_",), 1)], {"r2_": 128}),
            [(128, 16), (128, 16), (64, 16), (32, 16), (8, 8)],
        )
        # the primary is the priced entry: over the pairing it stands alone,
        # and the refusal is the invariant's
        alone = cands([(8192, (), 1), (1, ("r0_",), 9)], {"r0_": 64})
        self.assertEqual(alone, [(64, 2)])

    def test_cost_read_back_slab_times_resident_programs(self):
        # the on-chip credit for a buffer stored and read back in one kernel
        # is decided on the program's slab times the programs resident at
        # once, not on the slab alone: 64 MB fp32 stored by 256 programs of
        # 16 rows (256 KB each, all resident in one wave) is read back from
        # DRAM; the same 64 MB by 4096 one-row programs (16 KB each, ~1000
        # resident) stays in L2 (Q_ln_fp8 against Inductor's row kernel)
        dev = cost.Device(132, 60 * 2**20)
        mb = 2**20
        chunked = cost.KernelCost(
            "k",
            {"x": (32 * mb, 1.0)},
            {"y": (64 * mb, 1.0)},
            256,
            realized_warps=16,
            realized_tile=16 * 256,
            live=4,
            phases=3,
            reread_bytes=64 * mb,
            reread_footprint=64 * mb,
        )
        rows = dataclasses.replace(
            chunked, programs=4096, realized_warps=8, realized_tile=2048
        )
        self.assertEqual(cost.reread_cost(chunked, dev), (64 * mb, 3))
        charged, passes = cost.reread_cost(rows, dev)
        self.assertEqual(passes, 1)
        self.assertLess(charged, 8 * mb)
        self.assertGreater(
            cost.total_bytes(chunked, dev) - cost.total_bytes(rows, dev), 50 * mb
        )

    def test_read_back_of_a_chunked_grid_is_priced_from_dram(self):
        # Q_ln_fp8_row_and_col: LayerNorm feeding a rowwise and a colwise fp8
        # cast. The grid-reduce candidate (16-row chunks, 256 programs) stores
        # the normalized rows in fp32 (64 MB) and reads them back after the
        # row amax to quantize; its slab times its resident programs (256 KB
        # x 256, one wave) is the whole 64 MB, over L2: a DRAM re-read the
        # bytes must price (measured: the fused kernel 100 us against 58 for
        # Inductor's row kernel, whose 16 KB slabs stay in L2). The pair
        # declines; the sides keep Inductor's four kernels.
        e4 = torch.float8_e4m3fn

        def fn(x, w, b):
            y = F.layer_norm(x.float(), (x.shape[-1],), w, b, 1e-5)
            sr = y.abs().amax(1, keepdim=True) / 448
            sc = y.abs().amax(0, keepdim=True) / 448
            return (y / sr).to(e4), (y / sc).to(e4).t().contiguous()

        args = (
            torch.randn(4096, 4096, device=GPU_TYPE, dtype=torch.bfloat16),
            torch.randn(4096, device=GPU_TYPE),
            torch.randn(4096, device=GPU_TYPE),
        )
        with (
            inductor_config.patch({"triton.schedule_tree_mode": "additive"}),
            self.assertLogs("torch._inductor.schedule_tree", level="DEBUG") as logs,
        ):
            self._check(fn, args, 0, 4, tol=dict(rtol=0.5, atol=0.0), ref=fn(*args))
        rejected = [
            l for l in logs.output if "rejected" in l and "grid_reduce ['op6']" in l
        ]
        self.assertTrue(rejected, logs.output)
        self.assertIn("re-reads 96.0 MB from DRAM), 256 programs", rejected[0])
        # the shadowed chain's verdict rides along for the held-out run
        self.assertIn("[chain shadow: decline", rejected[0])

    def test_cost_unsure_band(self):
        # the MARGIN rule (no calibration): the ledger's band is the next test's
        ctx = mock.patch.object(cost, "_calibration", return_value=None)
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)
        # the arbiter's band (plan 4b', Elias): one quantity, the predicted
        # time ratio of the candidate to the sides, unsure inside the
        # model's error band either way; a clear win is sure, a close
        # candidate and a candidate under a wave (its wave factor in its
        # predicted time) are unsure by the ratio, a starved stream by its
        # round trips, a kernel the amplification guard declines is no
        # close call; the effects the model does not represent are the
        # caller's flags; the per-term breakdown (unsure_terms) is the
        # feedback record's
        mb = 2**20
        dev = cost.Device(132, 60 * mb)

        def kernel(programs, loads, stores, **kw):
            fields = dict(
                numel=16 * mb,
                live=2,
                realized_tile=4096,
                realized_warps=16,
                step_bytes=16384,
            )
            fields.update(kw)
            return cost.KernelCost(
                "k",
                {b: (n * mb, 1.0) for b, n in loads.items()},
                {b: (n * mb, 1.0) for b, n in stores.items()},
                programs,
                **fields,
            )

        base = [kernel(1056, {"x": 32}, {"y": 32}), kernel(1056, {"y": 32}, {"z": 32})]
        clear = kernel(1056, {"x": 32}, {"z": 32})
        self.assertLess(cost.predicted_ratio(base, clear, dev), 1 / cost.MARGIN)
        self.assertEqual(cost.unsure(base, clear, dev), [])
        band = (1 / cost.MARGIN, cost.MARGIN)

        def in_band(k):
            # the ratio flag, and the absolute band's flag exactly when the
            # predicted gain or loss is within a kernel's floor
            r = cost.predicted_ratio(base, k, dev)
            self.assertTrue(band[0] <= r <= band[1], r)
            flags = cost.unsure(base, k, dev)
            self.assertEqual(flags[0], f"ratio {r:.2f}", flags)
            sides = sum(cost.time_bytes(b, dev) for b in base) + cost.launch_bytes(dev)
            gain = abs(sides - r * sides) < cost.floor_bytes(dev)
            self.assertEqual(any(f.startswith("gain ") for f in flags), gain, flags)
            self.assertEqual(len(flags), 2 if gain else 1, flags)

        close = kernel(1056, {"x": 32}, {"z": 32, "w": 48})
        in_band(close)
        self.assertEqual(cost.unsure_terms(base, close, dev), ["bytes"])
        under = kernel(64, {"x": 32}, {"z": 32})
        in_band(under)
        self.assertIn("waves", cost.unsure_terms(base, under, dev))
        # a starved stream (one warp, 1 KB steps) predicted a clear win on
        # its bytes: sure by the one band (the round trip's spread, which
        # the breakdown names, is the band's calibration to come)
        starved = kernel(1056, {"x": 32}, {"z": 32}, realized_warps=1, step_bytes=1024)
        self.assertLess(cost.predicted_ratio(base, starved, dev), band[0])
        self.assertEqual(cost.unsure(base, starved, dev), [])
        self.assertIn("latency", cost.unsure_terms(base, starved, dev))
        flags = cost.unsure(
            base, clear, dev, plan_change=True, symbolic=True, novel=True
        )
        self.assertEqual(flags, ["plan change", "symbolic shapes", "no history"])
        amplified = cost.KernelCost(
            "k",
            {"x": (32 * mb, 1.0)},
            {"z": (32 * mb, 4.0)},
            1056,
            numel=16 * mb,
            live=2,
            realized_tile=4096,
            realized_warps=16,
            step_bytes=16384,
        )
        self.assertEqual(cost.unsure(base, amplified, dev), [])

    def test_cost_unsure_names_a_measured_guard_refusal(self):
        # measurement required: a decision only the latency and state guards
        # refuse is never sure (cost.unsure names the guards, whatever the
        # predicted ratio) and never the model's take; with another guard's
        # refusal beside them it stays a hard decline, sure as before
        ctx = mock.patch.object(cost, "_calibration", return_value=None)
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)
        mb = 2**20
        dev = cost.Device(132, 60 * mb)

        def kernel(programs=1056, amp=1.0, **kw):
            fields = dict(numel=16 * mb, live=2, realized_tile=4096)
            fields.update(realized_warps=16, step_bytes=16384)
            fields.update(kw)
            loads, stores = {"x": (32 * mb, 1.0)}, {"z": (32 * mb, amp)}
            return cost.KernelCost("k", loads, stores, programs, **fields)

        y = {"y": (32 * mb, 1.0)}
        base = [
            dataclasses.replace(kernel(), stores=y),
            dataclasses.replace(kernel(), loads=y),
        ]
        spilling = dict(realized_tile=65536)  # 512 KB of state per program
        starved = dict(realized_warps=1, step_bytes=64)
        for fields, names in (
            (spilling, ["state"]),
            (starved, ["latency"]),
            ({**spilling, **starved}, ["latency", "state"]),
        ):
            d = cost.fusion_decision(base, kernel(**fields), dev)
            self.assertEqual([f.split(" ")[0] for f in d.failed], names)
            self.assertEqual(cost.measurement_required(d), names)
            self.assertFalse(d.profitable)
            self.assertEqual(
                cost.unsure(base, kernel(**fields), dev), [f"{n} guard" for n in names]
            )
        for fields, names in (
            (dict(amp=4.0, **spilling), ["amplification", "state"]),
            (dict(programs=64, **spilling), ["occupancy", "state"]),
        ):
            d = cost.fusion_decision(base, kernel(**fields), dev)
            self.assertEqual([f.split(" ")[0] for f in d.failed], names)
            self.assertEqual(cost.measurement_required(d), [])
            self.assertFalse(d.profitable)
        self.assertEqual(cost.unsure(base, kernel(amp=4.0, **spilling), dev), [])
        clear = cost.fusion_decision(base, kernel(), dev)
        self.assertEqual((clear.failed, cost.measurement_required(clear)), ([], []))

    def test_calibrated_band_gates_on_the_model_fingerprint(self):
        # the ledger's band (BAND_PROPOSAL.md): cost.unsure routes a decision
        # whose predicted ratio is inside the calibrated band, the family's
        # own band when the ledger had min_family_n rows of it, else the
        # global one; a calibration fitted under another model's constants
        # (the fingerprint) is stale and the MARGIN rule stands
        mb = 2**20
        dev = cost.Device(132, 60 * mb)

        def kernel(programs, loads, stores, **kw):
            fields = dict(
                numel=16 * mb,
                live=2,
                realized_tile=4096,
                realized_warps=16,
                step_bytes=16384,
            )
            fields.update(kw)
            return cost.KernelCost(
                "k",
                {b: (n * mb, 1.0) for b, n in loads.items()},
                {b: (n * mb, 1.0) for b, n in stores.items()},
                programs,
                **fields,
            )

        base = [kernel(1056, {"x": 32}, {"y": 32}), kernel(1056, {"y": 32}, {"z": 32})]
        clear = kernel(1056, {"x": 32}, {"z": 32})
        ratio = cost.predicted_ratio(base, clear, dev)
        self.assertLess(ratio, 1 / cost.MARGIN)  # sure under the MARGIN rule
        # the ratio is logged in the decision's text (the ledger fits on it)
        d = cost.fusion_decision(base, clear, dev)
        self.assertEqual(d.ratio, ratio)
        self.assertIn(f"ratio {ratio:.3f}", d.text)
        wide = abs(math.log(ratio)) + 0.1
        table = {
            "fingerprint": cost.MODEL_FINGERPRINT,
            "min_family_n": 20,
            "global": wide,
            "families": {
                "sum_chain": {"band": 0.01, "n": 35},
                "amax": {"band": 9.0, "n": 3},
            },
        }
        with mock.patch.object(cost, "_calibration", return_value=table):
            self.assertEqual(cost.calibrated_band("pointwise"), wide)  # global
            self.assertEqual(cost.calibrated_band("sum_chain"), 0.01)  # its own
            self.assertEqual(cost.calibrated_band("amax"), wide)  # too few rows
            self.assertEqual(cost.calibrated_band(None), wide)
            routed = cost.unsure(base, clear, dev, family="pointwise")
            self.assertEqual(len(routed), 1, routed)
            self.assertIn(f"ratio {ratio:.2f} (band x{math.exp(wide):.2f})", routed)
            self.assertEqual(cost.unsure(base, clear, dev, family="sum_chain"), [])
        stale = dict(table, fingerprint="000000000000")
        cost._calibration.cache_clear()
        with mock.patch.dict(
            sys.modules,
            {
                "torch._inductor.schedule_tree.calibration": types.SimpleNamespace(
                    CALIBRATION=stale
                )
            },
        ):
            self.assertIsNone(cost.calibrated_band("pointwise"))
            self.assertEqual(cost.unsure(base, clear, dev, family="pointwise"), [])
        cost._calibration.cache_clear()
        with mock.patch.dict(
            sys.modules,
            {
                "torch._inductor.schedule_tree.calibration": types.SimpleNamespace(
                    CALIBRATION=table
                )
            },
        ):
            self.assertEqual(cost.calibrated_band("pointwise"), wide)
        cost._calibration.cache_clear()
        # the fingerprint follows the priced constants
        with mock.patch.object(cost, "MARGIN", 1.5):
            self.assertNotEqual(cost.model_fingerprint(), cost.MODEL_FINGERPRINT)
        self.assertEqual(cost.model_fingerprint(), cost.MODEL_FINGERPRINT)
        # and the device's table, its name included: a band fitted on an
        # H100's ledger is not a B200's where the B200 table copies H100's
        # (all but the eager finalize and the L2 share of a re-read, measured
        # on both, and the datasheet's bandwidth)
        own = dict(
            finalize_seconds=cost.H100.finalize_seconds,
            finalize_bandwidth=cost.H100.finalize_bandwidth,
            datasheet_bandwidth=cost.H100.datasheet_bandwidth,
            l2_fraction=cost.H100.l2_fraction,
        )
        names = dict(name="H100", device="H100")
        copied = dataclasses.replace(cost.B200, **names, **own)
        self.assertEqual(copied, cost.H100)
        self.assertNotEqual(dataclasses.replace(cost.B200, **names), cost.H100)
        self.assertNotEqual(cost.model_fingerprint(cost.B200), cost.MODEL_FINGERPRINT)
        b200 = dataclasses.replace(dev, k=cost.B200)
        self.assertEqual(cost.predicted_ratio(base, clear, b200), ratio)
        with mock.patch.dict(
            sys.modules,
            {
                "torch._inductor.schedule_tree.calibration": types.SimpleNamespace(
                    CALIBRATION=table
                )
            },
        ):
            self.assertIsNone(cost.calibrated_band("pointwise", cost.B200))
            self.assertEqual(cost.unsure(base, clear, b200, family="pointwise"), [])
            self.assertEqual(len(cost.unsure(base, clear, dev, family="pointwise")), 1)
        cost._calibration.cache_clear()
        slow = dataclasses.replace(cost.H100, kernel_floor_seconds=3.0e-6)
        self.assertNotEqual(cost.model_fingerprint(slow), cost.MODEL_FINGERPRINT)

    def test_constant_sets_name_each_field_source(self):
        # a device's table comes in named sets with a source per field, and
        # the set a build prices with is one switch (device.ACTIVE)
        from torch._inductor.schedule_tree import device as tables

        fields = [f.name for f in dataclasses.fields(tables.DeviceConstants)][2:]
        sources = (tables.MICRO, tables.CORPUS, tables.BORROWED, tables.NOMINAL)
        for name, s in tables.SETS.items():
            self.assertIs(getattr(tables, name), s.k)
            self.assertIn(s.k.device, tables.ACTIVE)
            for f in s.sources:
                self.assertIn(f, fields)
            for f in fields:
                self.assertIn(s.source(f), sources)
        self.assertIs(tables.constants("H100"), cost.H100)
        self.assertIs(tables.constants("B200"), cost.B200)
        self.assertEqual(tables.SETS["B200"].source("bandwidth"), "BORROWED")
        self.assertEqual(tables.SETS["B200"].source("l2_fraction"), "MICRO")
        self.assertEqual(tables.SETS["B200_MICRO"].source("bandwidth"), "MICRO")
        micro = tables.SETS["B200_MICRO"].k
        self.assertEqual(micro.device, "B200")
        self.assertNotEqual(micro.bandwidth, cost.B200.bandwidth)
        with mock.patch.dict(tables.ACTIVE, B200="B200_MICRO"):
            self.assertIs(tables.constants("B200"), micro)
            self.assertIs(tables.constants("H100"), cost.H100)
        self.assertIs(tables.constants("B200"), cost.B200)

    def test_saturation_inflight_bytes_is_one_derived_constant(self):
        # the bytes in flight a stream needs for the bandwidth are one derived
        # constant of the set (bandwidth x stream_round_seconds) with its
        # factors' source; the build's B200 borrows H100's and the measured
        # 3.5 MB is the candidate set's; starvation reads the set's value
        from torch._inductor.schedule_tree import device as tables

        name = "saturation_inflight_bytes"
        for s in tables.SETS.values():
            window = s.k.bandwidth * s.k.stream_round_seconds
            self.assertEqual(s.k.saturation_inflight_bytes, window)
        source = {n: s.source(name) for n, s in tables.SETS.items()}
        borrowed = {"H100": "MICRO", "B200": "BORROWED", "B200_MICRO": "MICRO"}
        self.assertEqual(source, borrowed)
        h100, micro = cost.H100, tables.B200_MICRO
        self.assertAlmostEqual(h100.saturation_inflight_bytes / 1e6, 0.968, places=3)
        self.assertEqual(cost.B200.saturation_inflight_bytes, 2.2e12 * 0.44e-6)
        self.assertAlmostEqual(micro.saturation_inflight_bytes / 1e6, 3.48, places=2)
        io = ({"x": (2**25, 1.0)}, {"y": (2**21, 1.0)})
        shape = {"numel": 2**24, "live": 2, "realized_tile": 1024, "realized_warps": 4}
        k = cost.KernelCost("k", *io, 64, step_bytes=4096, **shape)
        for consts in (h100, micro):
            dev = cost.Device(132, 60 * 2**20, k=consts)
            starved = consts.saturation_inflight_bytes / cost.in_flight_bytes(k, dev)
            self.assertGreater(starved, 1.0)
            self.assertEqual(cost.starvation(k, dev), starved)

    def test_datasheet_fields_and_bytes_in_flight_come_from_the_set(self):
        # retile's bandwidth is the analysis table's datasheet number, the
        # sector is one number for every set (it is counted before a device
        # is known), and the generator's bytes in flight per warp are the
        # device's, passed in ConfigInputs
        from torch._inductor.analysis.device_info import datasheet_dram_bw_gbs
        from torch._inductor.schedule_tree import device as tables

        for s in tables.SETS.values():
            gbs = datasheet_dram_bw_gbs(f"NVIDIA {s.k.device}")
            self.assertEqual(s.k.datasheet_bandwidth, gbs * 2**30)
            self.assertEqual(s.source("datasheet_bandwidth"), tables.NOMINAL)
            self.assertEqual(s.k.sector_bytes, tables.SECTOR)
        self.assertEqual(cost.SECTOR, tables.SECTOR)
        inp = configs.ConfigInputs(
            grid=[("x", 4096, None)],
            nests=[configs.Nest(tile=1, loops=("r0_",), live=2, floor=1)],
            hints={"r0_": 64},
            lane=None,
            persistent=False,
            no_x_dim=False,
            programs=4096,
            sms=132,
        )
        self.assertEqual(inp.warp_outstanding_bytes, cost.H100.warp_outstanding_bytes)
        self.assertEqual(configs.candidates(inp)[0]["XBLOCK"], 8)
        few = dataclasses.replace(inp, warp_outstanding_bytes=256)
        self.assertEqual(configs.candidates(few)[0]["XBLOCK"], 2)

    def test_audit_sample_is_deterministic_and_sparse(self):
        # a sure decision is still measured for AUDIT_FRACTION of the sequence
        # keys, the same keys every time (the ledger's labels where the model
        # is confident)
        keys = [("cuda:0", f"{i:08x}") for i in range(20000)]
        self.assertFalse(any(cost.audit_sample(k) for k in keys[:500]))  # off in setUp
        with mock.patch.object(cost, "AUDIT_FRACTION", 0.05):
            hits = [cost.audit_sample(k) for k in keys]
            self.assertEqual(hits, [cost.audit_sample(k) for k in keys])
            share = sum(hits) / len(keys)
            self.assertTrue(abs(share - 0.05) < 0.01, share)

    def test_decision_family_names_the_ledgers_families(self):
        # the band is per family: the ledger's families from the members'
        # reduction types (pointwise, sum_one, sum_chain, var_mean, amax)
        self.assertEqual(cost.decision_family([None, None]), "pointwise")
        self.assertEqual(cost.decision_family(["sum"]), "sum_one")
        self.assertEqual(cost.decision_family(["sum", None, "sum"]), "sum_chain")
        self.assertEqual(cost.decision_family(["welford_reduce", "sum"]), "var_mean")
        self.assertEqual(cost.decision_family(["sum", "amax"]), "amax")
        self.assertEqual(cost.decision_family(["prod", "xor_sum"]), "prod_xor_sum")

    def test_cost_reread_footprint_not_volume(self):
        # Astra #8: three passes over a 32 MiB buffer are 64 MiB of re-read
        # volume with a 32 MiB footprint; at one program per SM that
        # footprint sits in L2 (under l2_fraction x 60 MiB), charged at the
        # L2 rate with no DRAM pass; the volume read as the footprint
        # (a cost with none recorded) is from DRAM
        mb = 2**20
        dev = cost.Device(132, 60 * mb)
        k = cost.KernelCost(
            "k",
            {"x": (32 * mb, 1.0)},
            {},
            132,
            live=2,
            phases=3,
            realized_tile=4096,
            realized_warps=16,
            reread_bytes=64 * mb,
            reread_footprint=32 * mb,
        )
        self.assertEqual(cost.reread_cost(k, dev), (64 * mb / dev.k.l2_reread, 1))
        dram = dataclasses.replace(k, reread_footprint=0.0)
        self.assertEqual(cost.reread_cost(dram, dev), (64 * mb, 3))
        # the L2 share is the device's own: 64 MiB resident is past a B200's
        # plateau (0.38 of 126 MiB) and inside H100's share of the same L2
        b200 = cost.Device(148, 126 * mb, k=cost.B200)
        wide = dataclasses.replace(k, programs=148, reread_footprint=64 * mb)
        self.assertEqual(cost.reread_cost(wide, b200), (64 * mb, 3))
        h100_share = dataclasses.replace(cost.B200, l2_fraction=cost.H100.l2_fraction)
        borrowed = dataclasses.replace(b200, k=h100_share)
        self.assertEqual(cost.reread_cost(wide, borrowed)[1], 1)

    def test_coalescing_reads_the_slot_divisor(self):
        # BB sum_30fd5c612a69 (dm_nfnet_f0: a cropped channels-last product
        # with its channel sum; Astra's a_30fd): the realization flattens the
        # grid N x Hhi x C into x with the channel as the slowest digit
        # (x // 1024), so an XBLOCK of 64 walks batches at one channel, one
        # lane per 32-byte sector, 16x the sectors of every stream, and the
        # kernel ran 36x slower. The model credited the channel lanes as
        # contiguous from XBLOCK alone; it now reads the atom's slot divisor
        # within the dim, so that realization prices its loads and stores at
        # x16 and the amplification guard names it
        N, C, H, W = 16, 64, 97, 97

        def fn(a, b):
            crop = a[:, :, : H - 1, : W - 1] * 1.7015043497085571
            g = 0.5 * (1 + torch.erf(b.float() * 0.7071067811865476))
            g = (
                g
                + b.float()
                * torch.exp(-0.5 * b.float() * b.float())
                * 0.3989422804014327
            )
            y = (crop.float() * g).to(torch.bfloat16)
            return y, y.sum(dim=(0, 2, 3)).float()

        cl = torch.channels_last
        # drawn on the host: ATen's CUDA randn grid follows the SM count, so
        # a device draw differs by GPU at one seed, and on B200 it put a
        # near-zero channel where the sum's bf16 shift exceeds the tolerance
        a = torch.randn(N, C, H, W, dtype=torch.bfloat16).to(GPU_TYPE, memory_format=cl)
        b = torch.randn(N, C, H - 1, W - 1, dtype=torch.bfloat16).to(
            GPU_TYPE, memory_format=cl
        )
        out, names, fused, declined = self._decision(fn, (a, b), "additive")
        # as the 256-channel test below: the channel sums add 147456 bf16
        # products and Inductor keeps crop in fp32 where eager rounds it to
        # bf16, so about a quarter of y moves by an ulp and a small channel's
        # sum by a unit or two, off and tree alike (the kernels are identical)
        ref = fn(a, b)
        self._close(out[0], ref[0], dict(rtol=5e-2, atol=5e-1))
        self._close(out[1], ref[1], dict(rtol=5e-2, atol=8.0))
        texts = [r.estimate for r in fused] + list(declined)
        # the grid-reduce spellings whose channel is the slowest digit of x
        # are named by the amplification guard, or the planner names the
        # plain plan a collapse first (realization.collapsed); none is taken
        self.assertTrue(
            any("amplification (" in t or "collapsed:" in t for t in texts), texts
        )
        for r in fused:
            self.assertNotIn("grid_reduce", " ".join(r.moves), r.estimate)

    def test_coalescing_reads_the_slot_divisor_non_collapsing(self):
        # the same product-and-channel-sum shape with 256 channels: the plain
        # fusion has a program per channel (256, over the SMs), so the
        # collapse rule does not name it first and the estimate prices its
        # loads over x with the channel as the slowest digit (x // 1024):
        # a lane per sector, x16, the amplification guard's decline
        N, C, H, W = 16, 256, 97, 97

        def fn(a, b):
            crop = a[:, :, : H - 1, : W - 1] * 1.7015043497085571
            g = 0.5 * (1 + torch.erf(b.float() * 0.7071067811865476))
            g = (
                g
                + b.float()
                * torch.exp(-0.5 * b.float() * b.float())
                * 0.3989422804014327
            )
            y = (crop.float() * g).to(torch.bfloat16)
            return y, y.sum(dim=(0, 2, 3)).float()

        cl = torch.channels_last
        a = torch.randn(N, C, H, W, device=GPU_TYPE, dtype=torch.bfloat16).to(
            memory_format=cl
        )
        b = torch.randn(N, C, H - 1, W - 1, device=GPU_TYPE, dtype=torch.bfloat16).to(
            memory_format=cl
        )
        out, names, fused, declined = self._decision(fn, (a, b), "additive")
        # the channel sums add 147456 bf16 products: summation order moves
        # them by a few units against eager (Inductor's own kernels too)
        ref = fn(a, b)
        self._close(out[0], ref[0], dict(rtol=5e-2, atol=5e-1))
        self._close(out[1], ref[1], dict(rtol=5e-2, atol=8.0))
        texts = [r.estimate for r in fused] + list(declined)
        # priced, not named a collapse: this tip's planner lays the 256-channel
        # fusion out with the channel contiguous (2048 programs), so the
        # estimate sees no amplification; the slot-divisor arithmetic itself
        # is test_step_sectors_read_the_slot_divisor's
        self.assertFalse(any("unsplit: fuse: collapsed" in t for t in texts), texts)
        self.assertTrue(any("vs fuse:" in t for t in texts), texts)
        for r in fused:
            self.assertNotIn("grid_reduce", " ".join(r.moves), r.estimate)

    def test_node_form_declines_without_chunked_grid_dim(self):
        # integration's after-sweep: eleven BB repros raised StopIteration in
        # _take_node_form, which opened with next(g for g in real.grid if
        # g.chunk is not None) on a grid_reduce realized without a chunked
        # grid dim. The node form declines by name there and the wrapper
        # form stands. The shape is forced: the realization handed to the
        # take loses its chunk slots (a copy; the wrapper form keeps its own).
        # The screen priced the candidate as the node form (finalize_form on
        # the real realization), so the wrapper form that stands in is priced
        # again at its own price: declined with the measured eager finalize,
        # taken, the recorded price the wrapper's, when that finalize is cheap
        fn = layer_norm_fwd_bwd(8192, 768, torch.float32)
        real_take = fusion._take_node_form

        def unchunked(scheduler, snodes, cand, rz, *rest):
            grid = [loopir.GridDim(g.dim, None) for g in rz.real.grid]
            rz2 = dataclasses.replace(rz, real=dataclasses.replace(rz.real, grid=grid))
            return real_take(scheduler, snodes, cand, rz2, *rest)

        def run():
            torch._dynamo.reset()
            fusion.shadow_log.clear()
            with (
                unittest.mock.patch.object(fusion, "_take_node_form", unchunked),
                inductor_config.patch({"triton.mix_order_reduction": False}),
                mock.patch.dict(os.environ, {"ST_WRAPPER_FINALIZE": "0"}),
                self._declines() as declines,
            ):
                out, _ = run_and_get_code(torch.compile(fn))
            self._close(out, fn(), dict(rtol=1e-3, atol=1e-2))
            fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
            return fused, declines

        # the node form declined by name (no exception) and the wrapper form
        # in its place does not carry its own finalizes
        fused, declines = run()
        self.assertEqual(fused, [], [r.estimate for r in fused])
        priced = [m for m in declines if "no chunked grid dim" in m]
        self.assertTrue(priced, declines)
        self.assertRegex(priced[0], r"wrapper form: [^;|]*2 finalizes")
        with self._cheap_eager_finalize():
            fused, _ = run()
        self.assertTrue(fused, [r.why for r in fusion.shadow_log])
        self.assertIn("finalize {'chunk': 'wrapper'}", fused[0].tree)
        # the screen's text prices finalize kernels; what is recorded for the
        # emitted wrapper is the wrapper's own decision
        screen, wrapper = fused[0].estimate.split("; wrapper form: ")
        self.assertIn("finalize kernels", screen)
        self.assertIn("2 finalizes", wrapper)
        self.assertNotIn("finalize kernels", wrapper)

    def test_coalescing_keeps_the_constant_offset(self):
        # Astra's audit #3: the sector simulation started every address at
        # zero, so A[16 i] and A[16 i + 8] (fp32: a sector per lane each)
        # fused looked like one sector set and the pair's input priced at
        # half its sectors. Forced through the seam: the fused kernel's
        # amplification of the input is the sides' (8), not 4. Rows of 64
        # keep the sum unsplit (a split column sum fuses as the lane
        # spelling on st-integ, which reads column 0 twice: 16/3 by the
        # union rule, a second load of the same sectors being a hit)
        x = torch.randn(1 << 14, 64, 16, device=GPU_TYPE)

        def fn(x):
            return x[:, :, 0].sum(-1), x[:, :, 8] * 3

        with mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"}):
            _, _, fused, _ = self._decision(fn, (x,), "take_all")
        self.assertTrue(fused, "no fused record")
        amps = fused[0].model[0]["amps"]
        self.assertEqual(amps.get("arg0_1"), 8.0, (fused[0].estimate, amps))

    def test_step_bytes_are_each_loads_own_lanes(self):
        # Astra's audit #5: every load took the widest member's tile, so a
        # 128-lane row load beside nine per-row scalars was priced at ten
        # full tiles a step (5120 B per row instead of 548), 7.5x the bytes
        # in flight and no starvation. Each load now spans the lanes its
        # own address spans in a step
        n = 8192
        x = torch.randn(n, 128, device=GPU_TYPE)
        scalars = [torch.randn(n, device=GPU_TYPE) for _ in range(9)]

        def fn(x, *ss):
            y = x
            for s_ in ss:
                y = y * s_.view(-1, 1)
            return y

        _, names, _, _ = self._decision(fn, (x, *scalars), "replace")
        recs = [r for r in fusion.shadow_log if r.status == "tree" and r.model]
        self.assertTrue(recs, names)
        m = recs[0].model[0]
        rows = int(m["config"].get("YBLOCK", m["config"].get("XBLOCK", 1)))
        per_row = m["step_bytes"] / max(
            1, m["realized_tile"] / 128 if m["realized_tile"] >= 128 else rows
        )
        self.assertLess(
            per_row, 1024, (m["config"], m["step_bytes"], m["realized_tile"])
        )
        self.assertGreater(
            per_row, 512, (m["config"], m["step_bytes"], m["realized_tile"])
        )

    def test_model_inputs_match_compiled_kernels(self):
        # the cost model's inputs against the compiled kernel (plan 3o): for
        # the tree kernels of T6 (the chunked node form: Inductor's mix-order
        # list with RSPLIT_SIZE, 4 warps) and T1 nestedoff (the looped
        # generalized kernel), the winning autotune config is among the
        # model's candidates and the model's programs for it equal the
        # launch grid, its warps the config's; a spilling kernel the state
        # guard passed is a mismatch. Each of the input bugs of plan 3j
        # (lanes for programs, the primary for the pick, a tile's double
        # count) would have failed this, as would the two list gaps the
        # check found (Q2a's add_persistent_rblock config, the tiny-member
        # pair's list of Inductor's 2-D reduction blocks for a kernel the
        # emitter gives its own list with r0_ a tile constant); the
        # tiny-member kernel is forced through the decision's seam, its
        # decision being the arbiter's
        from torch._inductor.codecache import PyCodeCache
        from torch._inductor.schedule_tree import modelcheck

        def t1(x, w, G=32):
            var = x.pow(2).mean(-1, keepdim=True)
            y = x * (var + 1e-6).rsqrt() * w
            B, D = x.shape
            return y.view(B, D // G, G).abs().amax(-1)

        def tiny_member(x, s, m):
            s2 = s * 0.9 + m * 0.1
            return s2, x * s2.view(-1, 1, 1) + 1.0

        forced = {"ST_FUSION_DECISION_BYPASS": "1"}
        cases = [
            (
                t6_rms_col,
                (
                    torch.randn(32768, 768, device=GPU_TYPE),
                    torch.randn(768, device=GPU_TYPE),
                ),
                {},
            ),
            (
                t1,
                (
                    torch.randn(4096, 4096, device=GPU_TYPE, dtype=torch.bfloat16),
                    torch.randn(4096, device=GPU_TYPE, dtype=torch.bfloat16),
                ),
                {},
            ),
            (
                tiny_member,
                (
                    torch.randn(958, 64, 640, device=GPU_TYPE),
                    torch.randn(958, device=GPU_TYPE),
                    torch.randn(958, device=GPU_TYPE),
                ),
                forced,
            ),
        ]
        # Triton writes each kernel's TTGIR to its cache: the oracle's source
        cache = {
            "TRITON_CACHE_DIR": os.path.join(
                tempfile.gettempdir(), "modelcheck_triton_cache"
            )
        }
        for fn, args, env in cases:
            torch._dynamo.reset()
            fusion.shadow_log.clear()
            patch = {
                "triton.schedule_tree_mode": "additive",
                "triton.nested_reduction": False,
            }
            with (
                inductor_config.patch(patch),
                mock.patch.dict(os.environ, {**cache, **env}),
            ):
                _, codes = run_and_get_code(torch.compile(fn), *args)
            records = [
                r
                for r in fusion.shadow_log
                if r.status in ("tree", "tree_fused") and r.model
            ]
            self.assertTrue(records, [r.why for r in fusion.shadow_log])
            facts: dict[str, dict] = {}
            with mock.patch.dict(os.environ, cache):
                for code in codes:
                    if "async_compile.triton(" not in code:
                        continue
                    mod = PyCodeCache.load(code)
                    mod.benchmark_compiled_module(mod.get_args(), times=1, repeat=1)
                    torch.cuda.synchronize()
                    facts.update(modelcheck.compiled_facts(mod, records))
                self.assertTrue(facts, [r.kernel_name for r in records])
                mismatches = [
                    m
                    for m in modelcheck.compare(records, facts)
                    if not m.startswith("note:")
                ]
            self.assertFalse(mismatches, "\n".join(mismatches))

    def test_guard_latency_t6_bf16(self):
        # T6 in bf16 (32768 x 768): the looped split construction's bytes
        # halve against fp32 but its two dependent passes' round trips do not
        # (probe2: 43.7 us in bf16 against Inductor's 53; forced 73.0 in the
        # C1b table), so the latency guard (Little's law over the register
        # state the elements hold, against the bytes) declines it by name.
        # The chunked persistent kernel (the columns in registers, one pass)
        # has one phase's round trips and passes; taken as the node form it
        # measured 31.9 us against Inductor's 54.0 (remote H100, Dec 2).
        args = (
            torch.randn(32768, 768, device=GPU_TYPE, dtype=torch.bfloat16),
            torch.randn(768, device=GPU_TYPE, dtype=torch.bfloat16),
        )
        _, names, fused, _ = self._decision(t6_rms_col, args)
        self.assertEqual((len(names), len(fused)), (2, 1), [r.estimate for r in fused])
        # the looped construction's second pass re-reads x: on chip (16 rows
        # per program) it is priced at the L2 rate, no round trip, and the
        # construction is under the margin on those bytes (section 3f)
        split = fused[0].estimate.split("(split 16): ", 1)[1].split("|")[0]
        self.assertIn("ok saved", split)
        self.assertIn("re-reads 4.4 MB on chip", split)
        self.assertIn("node form: saved", fused[0].estimate)

    @unittest.skipUnless(IS_H100, "the sink backward's timings are H100's")
    def test_guard_state_sink_backward(self):
        # the GPT-OSS attention-sink softmax backward (B 2, H 16, S 1024,
        # D 64, bf16). With the realizer's lane floor the row sum over S+1
        # (32768 programs) beside the dS pointwise realizes as a 64-lane loop
        # with a 1024-wide tile per program, a 65536-element tile no
        # autotuner config fits: measured 11.8 ms against Inductor's 0.70 ms
        # (remote runner, one box) while the bytes predicted 1.66x. The hook
        # declines the realization by name (cost.unconfigured: pinned blocks
        # past the tile budget). Control: both limits lifted, the pair fuses.
        B, H, S, D = 2, 16, 1024, 64
        dt = torch.bfloat16

        def mk(*shape, g=False):
            return torch.randn(*shape, device=GPU_TYPE, dtype=dt, requires_grad=g)

        q, k, v = mk(B, H, S, D, g=True), mk(B, H, S, D, g=True), mk(B, H, S, D, g=True)
        sinks = mk(H, g=True)

        def attn(q, k, v, sinks):
            s = (q @ k.transpose(-1, -2)) * D**-0.5
            x = torch.cat([s, sinks.reshape(1, -1, 1, 1).expand(B, -1, S, 1)], -1)
            x = x - x.amax(-1, keepdim=True).detach()
            return torch.softmax(x, -1, dtype=x.dtype)[..., :-1] @ v

        def fwd_bwd():
            return torch.autograd.grad(
                attn(q, k, v, sinks).float().sum(), (q, k, v, sinks)
            )

        # on the integrated tree the realization owns a looped generalized
        # kernel's configs (per-nest budgets, the lane floor), so
        # `unconfigured` is not this pair's decline: the hook takes the row
        # sum beside the dS pointwise with owned configs (a decision the
        # catalog's A_sink_softmax_fwd_bwd times); every fused kernel here
        # carries the realization's config list
        _, names, fused, declined = self._decision(fwd_bwd, (), fullgraph=False)
        self.assertFalse(any("not configured yet" in m for m in declined), declined[:2])
        for r in fused:
            self.assertTrue(r.fingerprint.get("configs"), (r.nodes, r.fingerprint))

    def test_profitability_tiny_member_into_huge_pointwise(self):
        # BB_unet_bn_upsample_cat (catalog agent, Dec 1: 11 -> 5 kernels,
        # 0.31x): a 958-element per-channel update beside a 958 x 64 x 640
        # pointwise that reads it; fused, 958 programs each loop 64 x 640
        # elements. The fusion saves a launch of a tiny kernel against
        # 300 MB moved either way: the traffic term keeps Inductor's kernels.
        x = torch.randn(958, 64, 640, device=GPU_TYPE)
        s, m = torch.randn(958, device=GPU_TYPE), torch.randn(958, device=GPU_TYPE)

        def f(x, s, m):
            s2 = s * 0.9 + m * 0.1
            return s2, x * s2.view(-1, 1, 1) + 1.0

        out, names, fused, declined = self._decision(f, (x, s, m), "additive")
        self.assertEqual(fused, [], [r.estimate for r in fused])
        self.assertTrue(declined and "under the margin" in declined[0], declined)
        self._close(out, f(x, s, m), dict(rtol=1e-5, atol=1e-5))

    def test_node_form_declines_the_split_spelling(self):
        # a grid-reduce candidate realized in the split spelling has no
        # chunked grid dim; _take_node_form must decline by name, not raise
        # StopIteration (BB sum_03788f40c42f: a default-mode crash)
        from types import SimpleNamespace

        grid = [SimpleNamespace(chunk=None, dim=SimpleNamespace(name="l0"))]
        rz = SimpleNamespace(real=SimpleNamespace(grid=grid))
        cand = fusion.Candidate(
            "grid_reduce", ("op1",), ("l0",), None, {("op1", 0): 16}, {"op1": None}
        )
        pending = {object(): None}
        form, form_why = fusion.finalize_form(cand, rz, pending)
        self.assertEqual(form, "wrapper")
        self.assertIn("no chunked grid dim", form_why)
        plan, why, undo = fusion._take_node_form(None, [], cand, rz, [], {}, pending)
        self.assertIsNone(plan)
        self.assertEqual(why, f"node form: {form_why}")
        undo()
        # no lowering-split pair: the wrapper form, nothing to say
        self.assertEqual(fusion.finalize_form(cand, rz, {}), ("wrapper", ""))

    def test_mo2_split_reduction_in_scheduler(self):
        # MO2 step 1: a column sum split in the scheduler into a [16, 768]
        # fp32 partial node and the second stage in the original buffer;
        # Inductor's own codegen then emits the pair (no tree), the numerics
        # hold and the partial is an ordinary buffer
        from torch._inductor.scheduler import Scheduler

        x = torch.randn(4096, 768, device=GPU_TYPE)

        def fn(x):
            return (x * 2).sum(0)

        orig = Scheduler.fuse_nodes
        seen = []

        def fuse_nodes(self, nodes):
            for n in list(nodes):
                if n.is_reduction() and isinstance(n, SchedulerNode):
                    pnode = fusion.split_reduction_in_scheduler(self, n, 16)
                    nodes.insert(nodes.index(n), pnode)
                    seen.append((pnode.get_name(), n.get_name()))
                    break
            return orig(self, nodes)

        with (
            inductor_config.patch(
                {"split_reductions": False, "triton.schedule_tree_fusion": False}
            ),
            mock.patch.object(Scheduler, "fuse_nodes", fuse_nodes),
        ):
            out, codes = run_and_get_code(torch.compile(fn), x)
        self.assertEqual(len(seen), 1, seen)
        self._close(out, fn(x), dict(rtol=1e-4, atol=1e-3))
        self.assertEqual(len(kernel_names(codes)), 2, kernel_names(codes))
        self.assertIn("(16, 768)", codes[0])

    def test_mo2_resplit_lowering_pair(self):
        # MO2 step 1b: Inductor's own lowering-split pair (a column sum's
        # partial and its second stage) re-split in place to 512 parts at
        # fuse_nodes time; Inductor's codegen then emits the pair, the
        # numerics hold, and the partial is a [512, 768] fp32 buffer
        from torch._inductor.scheduler import Scheduler

        x = torch.randn(8192, 768, device=GPU_TYPE)

        def fn(x):
            return (x * 2).sum(0)

        orig = Scheduler.fuse_nodes
        seen = []

        def fuse_nodes(self, nodes):
            for n in list(nodes):
                if (
                    isinstance(n, SchedulerNode)
                    and (f := fusion.split_finalize(n)) is not None
                ):
                    fusion.resplit_lowering_pair(n, f, 512)
                    seen.append((n.get_name(), f.get_name()))
            return orig(self, nodes)

        with (
            inductor_config.patch({"triton.schedule_tree_fusion": False}),
            mock.patch.object(Scheduler, "fuse_nodes", fuse_nodes),
        ):
            out, codes = run_and_get_code(torch.compile(fn), x)
        self.assertEqual(len(seen), 1, seen)
        self._close(out, fn(x), dict(rtol=1e-4, atol=1e-2))
        self.assertEqual(len(kernel_names(codes)), 2, kernel_names(codes))
        self.assertIn("(512, 768)", codes[0])

    def test_mo2_node_form_ln_bwd(self):
        # MO2 step 2: LN bwd 8192x768 fp32 with the planner off. The take of
        # the grid-reduce candidate re-splits dw's and db's lowering pairs in
        # place to 512 parts and plans the chunked persistent kernel with the
        # partials stored to their own [512, 768] buffers by program id; the
        # finalizes are Inductor's own reduction kernels (no eager reduce in
        # the wrapper). Measured 61.5 us of GPU time against the wrapper
        # finalize's 78.2 and Inductor's 100.3 (remote H100, Dec 2).
        # Control: ST_WRAPPER_FINALIZE=1 keeps the wrapper form, which the
        # measured eager finalize declines and a cheap one takes.
        fn = layer_norm_fwd_bwd(8192, 768, torch.float32)
        ref = fn()

        def run(env, takes=1):
            torch._dynamo.reset()
            fusion.shadow_log.clear()
            with (
                inductor_config.patch({"triton.mix_order_reduction": False}),
                mock.patch.dict(os.environ, env),
            ):
                out, codes = run_and_get_code(
                    torch.compile(fn),
                )
            fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
            self.assertEqual(len(fused), takes, [r.why for r in fusion.shadow_log])
            if not takes:
                self._close(out, ref, dict(rtol=1e-3, atol=1e-2))
                return kernel_names(codes), None, "\n".join(codes)
            self.assertTrue(any(m.startswith("blocked:") for m in fused[0].moves))
            self._close(out, ref, dict(rtol=1e-3, atol=1e-2))
            return kernel_names(codes), fused[0], "\n".join(codes)

        # The node form against the split is the arbiter's row (plan 3m):
        # under the input fixes the latency guard names the node form's
        # chunked kernel (Inductor's persistent list offers it one warp:
        # x1.8 starved) and the split ranks first; with that soft guard
        # lifted (ordering, not a veto) the node form's larger net saving
        # ranks it first and the test checks the construction
        soft = tuple(g for g in cost.GUARDS if g != "latency")
        with unittest.mock.patch.object(cost, "GUARDS", soft):
            names, rec, code = run({"ST_WRAPPER_FINALIZE": "0"})
        self.assertEqual(len(names), 4, names)
        self.assertIn("finalize {'chunk': 'node'}", rec.tree)
        self.assertIn("2 finalize kernels", rec.estimate)
        self.assertEqual(
            code.count("tl.program_id(0) + 0 * tl.num_programs(0)) * r0_numel"), 2
        )
        # a pair of Inductor's mix-order pass: its kernel's rows per program
        # (16 here) launch, and the record keeps the price's own pick
        self.assertIn("[Inductor's chunk 16: ratio ", rec.estimate)
        self.assertIn("the price's pick: chunk ", rec.estimate)
        self.assertEqual(
            code.count("empty_strided_cuda((512, 768), (768, 1), torch.float32)"), 2
        )
        self.assertNotIn("ws_ptr", code)
        self.assertNotIn(".sum(dim=0)", code)
        with unittest.mock.patch.object(cost, "GUARDS", soft):
            names, _, code = run({"ST_WRAPPER_FINALIZE": "1"}, takes=0)
        self.assertNotIn("ws_ptr", code)
        with unittest.mock.patch.object(cost, "GUARDS", soft):
            with self._cheap_eager_finalize():
                names, rec, code = run({"ST_WRAPPER_FINALIZE": "1"})
        self.assertEqual(len(names), 2, names)
        self.assertIn("finalize {'chunk': 'wrapper'}", rec.tree)
        self.assertIn("2 finalizes", rec.estimate)
        self.assertIn("ws_ptr", code)
        self.assertIn(".sum(dim=0)", code)

    def test_wrapper_form_partial_is_no_inplace_target(self):
        # LN bwd 8192x768 whose dw column sum also reads X, a computed
        # [64, 768] intermediate with no other reader, at the address of the
        # lowering's partial. In the wrapper form the kernel stores dw's
        # partial to its workspace and the lowering's partial buffer is never
        # bound, so X's storage must not become it: the in-place decision
        # used to pass that unbound name to the kernel (NameError at run).
        # Control: a Partial that does not name its member, as before.
        from torch._inductor.schedule_tree import lower

        def fn(x, dy, w, u):
            xc = x - x.mean(1, keepdim=True)
            rstd = torch.rsqrt((xc * xc).mean(1, keepdim=True) + 1e-5)
            xhat = xc * rstd
            X = torch.cumsum(u, 0).view(64, 768).repeat_interleave(128, 0)
            dw = (dy * X * xhat).sum(0)
            dxhat = dy * w
            m1 = dxhat.mean(1, keepdim=True)
            m2 = (dxhat * xhat).mean(1, keepdim=True)
            return (dxhat - m1 - xhat * m2) * rstd, dw

        torch.manual_seed(0)
        shapes = [(8192, 768), (8192, 768), (768,), (49152,)]
        args = [torch.randn(s, device=GPU_TYPE) for s in shapes]
        args[3] *= 0.01
        emitters, orig = [], fusion._emit

        def emit(snodes, plan, *a, **kw):
            emitters.append(plan.emitter)
            return orig(snodes, plan, *a, **kw)

        def run():
            torch._dynamo.reset()
            emitters.clear()
            with (
                inductor_config.patch({**patch, "triton.mix_order_reduction": False}),
                mock.patch.dict(os.environ, {**seam, "ST_FUSION_DECISION_BYPASS": "1"}),
                mock.patch.object(fusion, "_emit", emit),
            ):
                return run_and_get_code(torch.compile(fn), *args)

        def unnamed(*a):
            return loopir.Partial(*a[:4])

        seam = {"ST_FUSION_DECISION_PREFER": "grid_reduce", "ST_WRAPPER_FINALIZE": "1"}
        patch = {"triton.schedule_tree_mode": "take_all"}
        with mock.patch.object(lower, "Partial", unnamed):
            self.assertRaises(NameError, run)
        out, codes = run()
        self._close(out, fn(*args), dict(rtol=1e-3, atol=1e-2))
        (em,) = [e for e in emitters if e.p.partials]
        renamed = OrderedSet(q.renamed for q in em.p.partials.values())
        self.assertNotIn(None, renamed)  # lowering-split pairs, wrapper form
        inplaced = em.k.args.inplace_buffers
        self.assertFalse(renamed & OrderedSet(inplaced), inplaced)
        self.assertIn(".sum(dim=0)", "\n".join(codes))

    def test_fusion_decision_adds_no_shape_guards(self):
        # the terms read hints: a dynamic-rows T6 has the same guard set
        # with the post-pass as without. Control: an evaluate_expr planted in
        # the traffic term adds one.
        from torch._inductor.graph import GraphLowering

        captured = []
        orig = GraphLowering.codegen

        def codegen(self_, *a, **kw):
            res = orig(self_, *a, **kw)
            captured.append(
                sorted(str(g.expr) for g in self_.sizevars.shape_env.guards)
            )
            return res

        def run(**kw):
            x = torch.randn(32768, 768, device=GPU_TYPE)
            torch._dynamo.mark_dynamic(x, 0)
            self._decision(t6_rms_col, (x, torch.randn(768, device=GPU_TYPE)), **kw)

        with unittest.mock.patch.object(GraphLowering, "codegen", codegen):
            run(patch={"triton.schedule_tree_fusion": False})
            run()
            self.assertEqual(captured[0], captured[1])
            real = cost.base_bytes

            def guarded(kernels, dev):
                sv = V.graph.sizevars
                syms = [s for s in sv.shape_env.var_to_val if str(s).startswith("s")]
                if syms:
                    sv.evaluate_expr(sympy.Ge(syms[0], 12345))
                return real(kernels, dev)

            with unittest.mock.patch.object(cost, "base_bytes", guarded):
                run()
            self.assertNotEqual(captured[1], captured[2])

    @mock.patch.dict(
        os.environ,
        {"ST_FUSION_DECISION_BYPASS": "1", "ST_FUSION_DECISION_PREFER": "grid_reduce"},
    )
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_split_partial_slice_over_reduced_dims(self):
        # GPT-OSS attention-sink softmax backward: the row sum runs over S+1
        # columns, the sink grad is a sum over (B, S) of column S. The post-pass
        # grid-reduces (B, S) without a chunk (the lane spelling): one partial
        # per row in the workspace, addressed by the Store's own index, and
        # the wrapper finalize sums the rows per head
        B, H, S = 2, 16, 1024

        def fn(scores, sinks, dy):
            x = torch.cat([scores, sinks.reshape(1, -1, 1, 1).expand(B, -1, S, 1)], -1)
            x = x - x.amax(-1, keepdim=True).detach()
            p = torch.softmax(x, -1, dtype=x.dtype)[..., :-1]
            return torch.autograd.grad((p * dy).float().sum(), (scores, sinks))

        scores = torch.randn(B, H, S, S, device=GPU_TYPE, dtype=torch.bfloat16)
        sinks = torch.randn(H, device=GPU_TYPE, dtype=torch.bfloat16)
        dy = torch.randn_like(scores)
        scores.requires_grad_()
        sinks.requires_grad_()
        args = (scores, sinks, dy)
        fusion.shadow_log.clear()
        # the fusion decision's guards and margin lifted (the realizer's
        # loop-tree limit is retired); its lane rule still declines the plain
        # fuse, so the grid-reduce spelling (the chunked partial store this
        # test pins) is the one taken
        with mock.patch.multiple(cost, GUARDS=(), MARGIN=0.0):
            out, codes = run_and_get_code(torch.compile(fn), *args)
        fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
        # the backward's record grid-reduces (B, S): two moves (the forward
        # graph's loss sum is a split pair the post-pass fuses too)
        counts = [sum(m.startswith("grid_reduce:") for m in r.moves) for r in fused]
        self.assertIn(2, counts, [r.moves for r in fused])
        src = next(c for c in codes if "softmax_backward" in c and "ws_ptr" in c)
        self.assertEqual(src.count("tl.store(ws_ptr + ("), 1)
        self.assertNotIn("tl.num_programs", src)
        self._close(out, fn(*args), dict(rtol=1e-2, atol=1e-2))

    def _close_as_eager(self, out, fn, args):
        """As near the fp64 result as eager is, per output: a softmax output
        is ~1e-3, so a fixed absolute bound above that passes a row shifted
        by a column."""
        ref = fn(*args)
        ref64 = fn(*[a.double() if a.is_floating_point() else a for a in args])
        outs = out if isinstance(out, (tuple, list)) else [out]
        refs = ref if isinstance(ref, (tuple, list)) else [ref]
        ref64s = ref64 if isinstance(ref64, (tuple, list)) else [ref64]
        for o, r, r64 in zip(outs, refs, ref64s):
            err = float((o.double() - r64).abs().max())
            eager = float((r.double() - r64).abs().max())
            self.assertLessEqual(err, 8 * eager + 1e-6)

    def _peel_case(self, fn, args, n_kernels=1, peeled=True):
        """take_all: the peel move on a looped piecewise row; numerics vs eager."""
        fusion.shadow_log.clear()
        out, codes = run_and_get_code(torch.compile(fn), *args)
        names = kernel_names(codes)
        self.assertEqual(len(names), n_kernels, names)
        moves = [m for r in fusion.shadow_log for m in r.moves]
        self.assertEqual(any(m.startswith("piece:") for m in moves), peeled, moves)
        self._close_as_eager(out, fn, args)
        return codes, moves

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_peel_softmax_sink_fwd(self):
        # GPT-OSS sink: cat([scores, sink]) makes the row 1025 wide, a looped
        # kernel re-streaming the row per pass; peeled at the cat boundary the
        # 1024 piece is one persistent tile and the sink a per-row fold
        B, H, S = 2, 4, 1024

        def fn(s, sinks):
            x = torch.cat([s, sinks.reshape(1, -1, 1, 1).expand(B, -1, S, 1)], -1)
            x = x - x.amax(-1, keepdim=True)
            return torch.softmax(x, -1, dtype=x.dtype)[..., :-1]

        s = torch.randn(B, H, S, S, device=GPU_TYPE, dtype=torch.bfloat16)
        sinks = torch.randn(H, device=GPU_TYPE, dtype=torch.bfloat16)
        codes, moves = self._peel_case(fn, (s, sinks))
        self.assertTrue(any("@[0:1024, 1024:1025]" in m for m in moves), moves)
        src = codes[0]
        self.assertIn("@tree_launch.persistent_reduction(", src)
        self.assertNotIn("for r0_offset", src)
        self.assertIn("triton_helpers.online_softmax_combine(", src)

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_peel_sink_first(self):
        # the small piece ahead of the large one: the main piece has an offset
        B, H, S = 2, 4, 1024

        def fn(s, sinks):
            x = torch.cat([sinks.reshape(1, -1, 1, 1).expand(B, -1, S, 1), s], -1)
            return torch.softmax(x, -1, dtype=x.dtype)[..., 1:]

        s = torch.randn(B, H, S, S, device=GPU_TYPE, dtype=torch.bfloat16)
        sinks = torch.randn(H, device=GPU_TYPE, dtype=torch.bfloat16)
        _, moves = self._peel_case(fn, (s, sinks))
        self.assertTrue(any("@[0:1, 1:1025]" in m for m in moves), moves)

    @contextlib.contextmanager
    def _canaries(self, pad=64):
        """Every buffer the compiled code allocates gets `pad` sentinel
        elements behind it, so a store past its end is seen by the test."""
        bases = []

        def alloc(size, stride, dtype):
            n = 1 + sum((sz - 1) * st for sz, st in zip(size, stride))
            base = torch.full((n + pad,), 77, dtype=dtype, device=GPU_TYPE)
            bases.append((base, n))
            return base[:n].as_strided(size, stride)

        guards = torch._C._dynamo.guards
        with mock.patch.object(guards, "_empty_strided_cuda", alloc):
            yield bases

    def _lead_peel_case(self, fn, mode, *more):
        """A leading side piece (main piece [1:1025)) on a row of 1024 beside
        other members on the cut atom. Compared at a tolerance a one-column
        shift cannot pass, with canaries behind every buffer; the inputs have
        room behind them so a shifted load is a wrong value, not a fault."""
        B, H, S = 2, 4, 1024
        n = B * H * S * S
        torch.manual_seed(0)
        s = torch.randn(n + 64, device=GPU_TYPE)[:n].view(B, H, S, S)
        args = (s, *(more or (torch.randn(H, device=GPU_TYPE),)))
        patch = inductor_config.patch({"triton.schedule_tree_mode": mode})
        capture = self.assertLogs("torch._inductor.schedule_tree", "DEBUG")
        with patch, self._canaries() as bases, capture as logs:
            out = torch.compile(fn)(*args)
        self.assertTrue(bases)
        for base, size in bases:
            self.assertTrue(bool((base[size:] == 77).all()), "store past a buffer")
        self._close_as_eager(out, fn, args)
        return logs.output

    @parametrize("mode", ("take_all", "additive"))
    def test_peel_lead_piece_uncut_member_mean(self, mode):
        def fn(s, sinks):
            x = torch.cat([sinks.reshape(1, -1, 1, 1).expand(2, -1, 1024, 1), s], -1)
            return (x - x.mean(-1, keepdim=True))[..., 1:] * 2.0

        logs = self._lead_peel_case(fn, mode)
        self.assertTrue(any("main piece starts at 1" in line for line in logs))

    @inductor_config.patch({"triton.schedule_tree_strict": False})
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_peel_lead_piece_uncut_member_lowers_without_the_refusal(self):
        # the plan-time refusal off: the piece's start is the cut member's
        # own (Leaf.exprs), so the uncut member on its atom is not shifted
        # and the kernel lowers (the case's canaries and tolerance check it)
        def fn(s, sinks):
            x = torch.cat([sinks.reshape(1, -1, 1, 1).expand(2, -1, 1024, 1), s], -1)
            return (x - x.mean(-1, keepdim=True))[..., 1:] * 2.0

        with mock.patch.object(structure, "_piece_offset_error", lambda *_: None):
            logs = self._lead_peel_case(fn, "take_all")
        self.assertFalse(any(line.startswith("WARNING") for line in logs), logs)
        self.assertTrue(any("fused op0 + op1" in line for line in logs), logs)

    @parametrize("mode", ("take_all", "additive"))
    def test_peel_lead_piece_uncut_member_amax(self, mode):
        def fn(s, sinks):
            x = torch.cat([sinks.reshape(1, -1, 1, 1).expand(2, -1, 1024, 1), s], -1)
            return x[..., 1:] - x.amax(-1, keepdim=True)

        logs = self._lead_peel_case(fn, mode)
        self.assertTrue(any("main piece starts at 1" in line for line in logs))

    @parametrize("mode", ("take_all", "additive"))
    def test_peel_lead_pieces_differ_in_sides(self, mode):
        # cat([sink, s]) is cut [0:1, 1:1025] and cat([sink, s, tail])
        # [0:1, 1:1025, 1025:1026]: one main piece, so one slot offset serves
        # both; the side pieces are each member's own replays
        def fn(s, sinks, tail):
            lead = sinks.reshape(1, -1, 1, 1).expand(2, -1, 1024, 1)
            last = tail.reshape(1, -1, 1, 1).expand(2, -1, 1024, 1)
            return (
                torch.cat([lead, s], -1).amax(-1),
                torch.cat([lead, s, last], -1).sum(-1),
            )

        # the sink is the amax of the rows of two heads; the tail moves every sum
        sinks = torch.tensor([5.0, -5.0, 6.0, -6.0], device=GPU_TYPE)
        tail = torch.tensor([40.0, -30.0, 20.0, 10.0], device=GPU_TYPE)
        logs = self._lead_peel_case(fn, mode, sinks, tail)
        fused = [line for line in logs if "fused op0 + op1" in line]
        self.assertTrue(fused, logs)
        self.assertIn("@[0:1, 1:1025]", fused[0])
        self.assertIn("@[0:1, 1:1025, 1025:1026]", fused[0])

    @parametrize("mode", ("take_all", "additive"))
    def test_peel_two_main_pieces_on_one_atom_refused(self, mode):
        # cat([sink, s]) keeps [1:1025) and cat([s, tail, tail]) keeps
        # [0:1024): two main pieces on the one row atom. Refused where the
        # atom's piece is recorded, with the offset check off
        def fn(s, sinks, tail):
            lead = sinks.reshape(1, -1, 1, 1).expand(2, -1, 1024, 1)
            last = tail.reshape(1, -1, 1, 1).expand(2, -1, 1024, 1)
            return (
                torch.cat([lead, s], -1).amax(-1),
                torch.cat([s, last, last], -1).sum(-1),
            )

        sinks = torch.tensor([5.0, -5.0, 6.0, -6.0], device=GPU_TYPE)
        tail = torch.tensor([40.0, -30.0, 20.0, 10.0], device=GPU_TYPE)
        with mock.patch.object(structure, "_piece_offset_error", lambda *_: None):
            logs = self._lead_peel_case(fn, mode, sinks, tail)
        refused = [line for line in logs if "has main piece" in line]
        self.assertTrue(refused, logs)
        self.assertIn("[0:1, 1:1025]", refused[0])
        self.assertIn("[0:1024, 1024:1025, 1025:1026]", refused[0])
        self.assertFalse(any("fused op0 + op1" in line for line in logs), logs)

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_peel_plain_row_pow2(self):
        # no cat, no predicate: a 1025-wide row peels at the power of two
        def fn(x):
            return torch.softmax(x, -1)

        x = torch.randn(4096, 1025, device=GPU_TYPE)
        codes, moves = self._peel_case(fn, (x,))
        self.assertTrue(any("@[0:1024, 1024:1025]" in m for m in moves), moves)
        self.assertIn("@tree_launch.persistent_reduction(", codes[0])

    @parametrize("op", sorted(_PIECE_REDUCTIONS))
    @parametrize("width", [9, 17])
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_peel_side_load_folds_onto_scalar_result(self, op, width):
        # 9 = 8 + 1 and 17 = 16 + 1 reduced once per program of a kernel with
        # no x dim: the main piece's result is 0-d, and a side piece that is a
        # bare load (every kind but var / prod / any / all, whose side value
        # is computed and 0-d) is a [1, 1, 1] tile Triton cannot broadcast to []
        def fn(p, y):
            r = _PIECE_REDUCTIONS[op](p)
            r = r[0] + r[1] if isinstance(r, tuple) else r
            return y * r[:, None, None]

        shapes = [(768, width), (768, width, 128)]
        args = [torch.randn(s, device=GPU_TYPE) for s in shapes]
        codes, moves = self._peel_case(fn, args)
        peel = f"@[0:{width - 1}, {width - 1}:{width}]"
        self.assertTrue(any(peel in m for m in moves), moves)
        self.assertIn("XBLOCK: tl.constexpr = 1", codes[0])

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_peel_side_value_with_extent_declines_the_peel(self):
        # a side value with a real extent onto a 0-d result: the emitter's
        # backstop behind the planner's decline of the one shape that builds
        # it (the next test), so the side tile is widened here. The peel is
        # declined at planning and the unpeeled candidate compiles
        from torch._inductor.schedule_tree import triton_emit

        orig, raised = triton_emit.Emitter.entering, []

        def entering(emitter, code, v, shape=None):
            if shape is not None and not tuple(shape) and getattr(v, "shape", None):
                v = type(v)(v.name, v.bounds, dtype=v.dtype, shape=("1", "8", "1"))
            try:
                return orig(emitter, code, v, shape)
            except NotImplementedError as e:
                raised.append(str(e))
                raise

        def fn(p, y):
            return y * p.sum(-1)[:, None, None]

        args = [torch.randn(s, device=GPU_TYPE) for s in [(768, 9), (768, 9, 128)]]
        # the x-kept form has no 0-d accumulator: the scalar form alone is shown
        with mock.patch.object(triton_emit.Emitter, "entering", entering):
            with self._scalar_fuse():
                self._peel_case(fn, args, peeled=False)
        self.assertIn("a ['1', '8', '1'] value into a [] accumulator", raised[0])

    @parametrize("op", ["sum", "amax", "var"])
    @parametrize("rows", [9, 17])
    @parametrize("mode", ["take_all", "additive"])
    @parametrize("bridge", [True, False])
    def test_peel_declined_on_one_of_two_reduction_vars(self, op, rows, mode, bridge):
        # a (rows, 16) view of a (rows, 32) tensor reduced whole: strides
        # (32, 1) keep two reduction vars, and the row peeled off the first
        # still spans the second (16 lanes), which the side lowering folds
        # onto the main result unreduced. `bridge` off is the kernel without
        # the 0-d result (a ROCm build, a Triton with no .item())
        from torch._inductor.schedule_tree import structure, triton_emit

        orig, bad = structure.Member.from_scheduler_node, []

        @staticmethod
        def member(*args, **kwargs):
            m = orig(*args, **kwargs)
            bad.append(m.bad or "")
            return m

        p = torch.randn(rows, 32, device=GPU_TYPE)[:, :16]
        with (
            inductor_config.patch({"triton.schedule_tree_mode": mode}),
            mock.patch.object(triton_emit, "_triton_has_item", lambda: bridge),
            mock.patch.object(structure.Member, "from_scheduler_node", member),
        ):
            self._peel_case(getattr(torch, op), (p,), peeled=False)
        # additive leaves a lone kernel to Inductor: no peel is proposed
        if mode == "take_all":
            self.assertTrue(any("spans reduction vars" in b for b in bad), bad)

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_peel_argmax_and_var(self):
        # argmax over the cat: exact through the global lane index (ties at
        # the sink column included); var_mean: the welford fold
        B, H, S = 2, 4, 1024

        def fn(s, sinks):
            x = torch.cat([s, sinks.reshape(1, -1, 1, 1).expand(B, -1, S, 1)], -1)
            v, m = torch.var_mean(x, -1)
            return x.argmax(-1), v, m

        s = torch.randn(B, H, S, S, device=GPU_TYPE)
        sinks = torch.full((H,), 100.0, device=GPU_TYPE)  # the sink wins every row
        s[0, 0, 0, 7] = 100.0  # a tie with the sink in one row: the lower index
        fusion.shadow_log.clear()
        out, _ = run_and_get_code(torch.compile(fn), s, sinks)
        moves = [m for r in fusion.shadow_log for m in r.moves]
        self.assertTrue(any(m.startswith("piece:") for m in moves), moves)
        self.assertEqual(out[0], fn(s, sinks)[0])
        self._close_as_eager(out[1:], lambda *a: fn(*a)[1:], (s, sinks))

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_peel_side_pieces(self):
        # every static breakpoint is cut: 512 + 1 (persistent either way),
        # 1536 + 1 (the same lanes, no select on the sink), 4096 + 1 (a
        # looped main piece); two 1024 halves are not yet (a side piece of
        # extent 1024 is not a constant: the next step)
        def halves(a, b):
            return torch.softmax(torch.cat([a, b], -1), -1)

        def small(a, sink):
            return torch.softmax(torch.cat([a, sink.expand(a.shape[0], 1)], -1), -1)

        a = torch.randn(512, 1024, device=GPU_TYPE)
        self._peel_case(halves, (a, a.clone()), peeled=False)
        sink = torch.randn(1, device=GPU_TYPE)
        for cols in (512, 1536, 4096):
            self._peel_case(small, (torch.randn(64, cols, device=GPU_TYPE), sink))

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_piece_store_read_in_kernel_resolves_by_index(self):
        # a partitioned pointwise member stores one piece per replay (the row
        # [0:1024], then the sink column [1024:1025]); a member of the same
        # kernel reading the row piece got the sink column's value (the
        # lowering kept one def per buffer, the last store, and the identity
        # recompute forwarded it): rel err 0.94 on the product at the tip.
        # The read resolves to the store at its own index
        B, H, S = 2, 4, 1024

        def exp_row(s, sinks):
            x = torch.cat([s, sinks.reshape(1, -1, 1, 1).expand(B, -1, S, 1)], -1)
            y = (x - x.amax(-1, keepdim=True)).exp()
            return y, y[..., :-1] * s

        def softmax_row(s, sinks):
            x = torch.cat([s, sinks.reshape(1, -1, 1, 1).expand(B, -1, S, 1)], -1)
            p = torch.softmax(x - x.amax(-1, keepdim=True), -1, dtype=x.dtype)
            return p, p[..., :-1] * s

        s = torch.randn(B, H, S, S, device=GPU_TYPE, dtype=torch.bfloat16)
        sinks = torch.randn(H, device=GPU_TYPE, dtype=torch.bfloat16)
        for fn in (exp_row, softmax_row):
            codes, _ = self._peel_case(fn, (s, sinks), n_kernels=2)
            # the row kernel's source alone (the wrapper holds the cat's too)
            kernel = next(
                k
                for k in re.split(r"async_compile\.triton\(", "\n".join(codes))
                if "1024 + 1025*" in k
            )
            stores = re.findall(r"tl\.store\((out_ptr\d+) \+ \((.*?)\),", kernel)
            self.assertEqual(
                len(stores), 3, stores
            )  # the row piece, the sink column, the product
            ((ptr, _),) = [(p, ix) for p, ix in stores if "1024 + 1025*" in ix]
            self.assertTrue(
                any(p == ptr and "r0_" in ix and "1025*" in ix for p, ix in stores),
                stores,
            )
            self.assertTrue(any(p != ptr and "1024*" in ix for p, ix in stores), stores)

    def test_wide_side_pieces_behind_the_switch(self):
        x = torch.randn(1024, 1456, device=GPU_TYPE)
        ints = torch.randint(0, 7, x.shape, device=GPU_TYPE, dtype=torch.int32)
        cases = [
            (False, x, 0.0, (16, 16), None),
            (True, x, 0.0, (16, 16), None),
            (True, ints, 3, (16, 16), None),
            (True, x > 0, True, (16, 16), None),
            (True, x, float("inf"), (16, 16), None),
            (True, x, float("nan"), (3, 29), None),
            (True, x, 2.5, (3, 29), "looped"),
            (True, ints, 3, (16, 0), "looped"),
        ]
        record = fusion.record_disposition
        for wide, value, fill, pad, form in cases:

            def fn(x):
                return F.pad(x, pad, value=fill), x.sum(dim=1)

            torch._dynamo.reset()
            fusion.shadow_log.clear()
            said = []

            def record_disposition(kind, name, why, **more):
                said.append((kind, why))
                record(kind, name, why, **more)

            with (
                inductor_config.patch({"triton.schedule_tree_wide_side_pieces": wide}),
                mock.patch.object(fusion, "record_disposition", record_disposition),
                mock.patch.dict(os.environ, {"ST_FORCE_FORM": form} if form else {}),
            ):
                out, codes = run_and_get_code(torch.compile(fn), value)
            self.assertEqual(out, fn(value), rtol=1e-4, atol=1e-4)
            off = [w for k, w in said if k == "skipped" and "pieces is off" in w]
            self.assertEqual(len(off), 0 if wide else 1, said)
            kernels = re.findall(r"def triton_\w+\(", codes[0])
            self.assertEqual(len(kernels), 1 if wide else 2)
            if wide:
                self.assertEqual([w for k, w in said if k == "declined"], [], said)
                taken = [r for r in fusion.shadow_log if r.status == "tree_fused"]
                self.assertEqual(len(taken), 1, fusion.shadow_log)
            if form == "looped":
                # only the main piece's store is under the loop
                lines = [ln for ln in codes[0].splitlines() if "tl.store(" in ln]
                depth = [len(ln) - len(ln.lstrip()) for ln in lines]
                sides = sum(p > 0 for p in pad)
                self.assertEqual(depth, [8] + [4] * (1 + sides), codes[0])

    def test_peel_sink_backward_row_kernel(self):
        # the sink attention backward (scores from q @ k^T, p @ v): the row
        # sum over S+1 (dP zero past S) is cut to S and shares its domain
        # with the dS pointwise, the sink grad grid-reduces (B, S) with one
        # partial per row (the lane spelling); Inductor's four backward
        # kernels become one row kernel plus the wrapper finalize
        B, H, S, D = 2, 4, 1024, 64

        def fn(q, k, v, sinks):
            s = (q @ k.transpose(-1, -2)) * D**-0.5
            x = torch.cat([s, sinks.reshape(1, -1, 1, 1).expand(B, -1, S, 1)], -1)
            x = x - x.amax(-1, keepdim=True).detach()
            p = torch.softmax(x, -1, dtype=x.dtype)[..., :-1]
            return torch.autograd.grad((p @ v).float().sum(), (q, k, v, sinks))

        def mk(*shape):
            return torch.randn(
                *shape, device=GPU_TYPE, dtype=torch.bfloat16, requires_grad=True
            )

        args = (mk(B, H, S, D), mk(B, H, S, D), mk(B, H, S, D), mk(H))
        fusion.shadow_log.clear()
        # the row kernel's codegen (the cut, two lane reductions, one
        # workspace store, dS in place) forced through the seam; the model's
        # default verdict is a close call under the margin
        with mock.patch.dict(os.environ, SINK_ROW_SEAM):
            out, codes = run_and_get_code(torch.compile(fn), *args)
        names = kernel_names(codes)
        bwd = [n for n in names if "softmax_backward" in n]
        self.assertEqual(len(bwd), 1, names)
        src = next(c for c in codes if "ws_ptr" in c)
        self.assertEqual(src.count("tl.store(ws_ptr + ("), 1)
        moves = [m for r in fusion.shadow_log for m in r.moves]
        self.assertTrue(any(m.startswith("piece:") for m in moves), moves)
        self.assertEqual(sum(m.startswith("grid_reduce:") for m in moves), 2, moves)
        self.assertIn(".sum(dim=0)", src)
        # dS is written in place over dP (as Inductor's lone dS kernel does):
        # the row kernel's only reads of dP are the elements it overwrites;
        # the sink grad's read of dP's pad column is dead
        wrapper = next(c for c in codes if "softmax_backward" in c and "def call" in c)
        self.assertEqual(wrapper.count("# reuse"), 1, wrapper)
        self.assertIn("in_out_ptr0", src)
        self._close_as_eager(out, fn, args)

    def _padded_row_backward(self, sink_reads_live_column):
        # the sink backward's shape without the attention: dp_pad is
        # slice_backward's zero column past N (the sink's dp), the row sum over
        # N+1 is cut to N and shares its domain with the ds pointwise, the
        # sink grad grid-reduces the rows. ds overwrites dp when the sink
        # grad's only read of dp is the pad column (a dead load of the next
        # row's first element); the control reads dp's first column live
        H, R, N = 4, 256, 1024

        def fn(a, b, p):
            dp = a @ b
            dp_pad = torch.ops.aten.slice_backward(dp, [H, R, N + 1], 2, 0, N, 1)
            delta = (p * dp_pad).sum(-1, keepdim=True)
            ds = p[..., :N] * (dp - delta)
            col = dp[..., 0] if sink_reads_live_column else dp_pad[..., N]
            return ds, (p[..., N] * (col - delta[..., 0])).sum(1)

        args = (
            torch.randn(H, R, 64, device=GPU_TYPE),
            torch.randn(64, N, device=GPU_TYPE),
            torch.randn(H, R, N + 1, device=GPU_TYPE),
        )
        with mock.patch.dict(os.environ, SINK_ROW_SEAM):
            out, codes = run_and_get_code(torch.compile(fn), *args)
        self._close_as_eager(out, fn, args)
        wrapper = next(c for c in codes if "def call" in c)
        # the kernel the in-place decision is made in: the cut row sum, the
        # ds epilogue and the sink grad's lane partial (the dead read sits
        # in the fused node, not in a kernel of its own)
        moves = [
            m for r in fusion.shadow_log if r.status == "tree_fused" for m in r.moves
        ]
        self.assertTrue(any(m.startswith("piece:") for m in moves), moves)
        self.assertTrue(any(m.startswith("grid_reduce:") for m in moves), moves)
        return wrapper.count("# reuse")

    def test_lanes_plan_records_the_finalize_sum_depth(self):
        # the lane spelling's kernel stores terms and the wrapper's finalize
        # (ATen's sum over the workspace) adds them: the kernel's own sum
        # depth reads nothing, and the record carries the finalize's apart
        from torch._inductor.schedule_tree import interpret

        def fn(x, d):
            x0, x1, x2, x3 = x[:, 0::4], x[:, 1::4], x[:, 2::4], x[:, 3::4]
            q = torch.where((x0 > x1) & (x2 < x3), x0, x2) / d.expand(x0.shape)
            return q.sum(0), q.reshape(-1, 2, 16).sum((0, 1))

        args = (
            torch.rand(4096, 64, device=GPU_TYPE),
            torch.rand(16, device=GPU_TYPE) + 1,
        )
        fusion.shadow_log.clear()
        with mock.patch.dict(os.environ, SINK_ROW_SEAM):
            out = torch.compile(fn)(*args)
        self._close_as_eager(out, fn, args)
        (rec,) = [r for r in fusion.shadow_log if "(lanes)" in r.estimate]
        self.assertEqual([i["sum_depth"] for i in rec.interp], [{}] * len(rec.interp))
        dev = cost.device_constants(args[0].device)
        depth = interpret.aten_sum_depth(4096, 16, dev.sms, 32 * dev.warp_slots)
        self.assertEqual(rec.finalize_depth_estimate, {"float32": depth})
        # 4 M rows of 16 on an H100 (132 SMs, 2048 threads each): 2112 blocks
        # an output, 32 threads of a block on it, 63 values a thread:
        # (16 + 3 + 5) in a block, then (66 + 5) across the blocks
        self.assertEqual(interpret.aten_sum_depth(4194304, 16, 132, 2048), 95)

    def test_sink_row_kernel_default_verdict_is_a_close_call(self):
        # the model's own verdict on the sink row kernel (plan 3ar, 3at): on
        # the padded-row backward the first step (row sum + sink partial as
        # the lane spelling with the cut) is declined by the margin alone --
        # no guard fails -- and the decision is flagged unsure (its ratio is
        # inside the band), the arbiter's row, not a take or a sure decline.
        # Measured: the row kernel form 117.5 us against the three-kernel form
        # 119.2 (fwd + bwd, graph replay); finalize_seconds alone (6 us against
        # 2.79 measured for this partial) errs by more than that gap
        H, R, N = 4, 256, 1024

        def fn(a, b, p):
            dp = a @ b
            dp_pad = torch.ops.aten.slice_backward(dp, [H, R, N + 1], 2, 0, N, 1)
            delta = (p * dp_pad).sum(-1, keepdim=True)
            ds = p[..., :N] * (dp - delta)
            return ds, (p[..., N] * (dp_pad[..., N] - delta[..., 0])).sum(1)

        args = (
            torch.randn(H, R, 64, device=GPU_TYPE),
            torch.randn(64, N, device=GPU_TYPE),
            torch.randn(H, R, N + 1, device=GPU_TYPE),
        )
        seen = []
        real = cost.fusion_decision

        def record(base, cand, dev):
            d = real(base, cand, dev)
            seen.append((base, cand, dev, d))
            return d

        with unittest.mock.patch.object(cost, "fusion_decision", record):
            torch.compile(fn)(*args)
        lanes = [x for x in seen if "(lanes) cut" in x[1].name]
        self.assertTrue(lanes, [x[1].name for x in seen])
        base, cand, dev, d = lanes[0]
        self.assertFalse(d.profitable, d.text)
        self.assertEqual(d.failed, [], d.text)
        self.assertIn("under the margin", d.text)
        terms = cost.unsure(base, cand, dev)
        self.assertTrue(any(t.startswith("ratio") for t in terms), (terms, d.text))

    def test_inplace_over_dead_pad_read(self):
        fusion.shadow_log.clear()
        self.assertEqual(self._padded_row_backward(False), 1)

    def test_no_inplace_over_live_column_read(self):
        fusion.shadow_log.clear()
        self.assertEqual(self._padded_row_backward(True), 0)

    def test_stacked_rmsnorm_bwd(self):
        # 8191 rows x 96 columns, bf16: the post-pass's chunked kernel (512
        # programs of 16 rows, two dw column partials) measured 24.5 us of
        # GPU time against Inductor's five kernels' 17.6 (probe2, H100): its
        # programs run four dependent steps each and its two outputs are
        # finalized by eager reductions of 6 us each on a 1.5 MB problem.
        # The latency and finalize floors keep Inductor's kernels; with both
        # at zero the chunked kernel is taken as before (its emitted form is
        # test_chunked_* and the parity suite's).
        bf = torch.bfloat16
        args = (
            torch.randn(8191, 96, device=GPU_TYPE, dtype=bf),
            torch.randn(8191, 96, device=GPU_TYPE, dtype=bf),
            torch.randn(96, device=GPU_TYPE, dtype=bf),
            torch.randn(96, device=GPU_TYPE, dtype=bf),
            torch.randn(8191, 96, device=GPU_TYPE, dtype=bf),
            torch.randn(8191, 96, device=GPU_TYPE, dtype=bf),
        )
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref = torch.compile(stacked_rmsnorm_bwd)(*args)
        out, names, fused, declined = self._decision(stacked_rmsnorm_bwd, args)
        self.assertEqual((len(names), fused), (5, []), [r.estimate for r in fused])
        self.assertTrue(declined and "under the margin" in declined[0], declined)
        self._close(out, ref, dict(rtol=2e-2, atol=2e-2))
        out, names, fused, _ = self._decision(
            stacked_rmsnorm_bwd, args, attrs={"GUARDS": (), "MARGIN": 0.0}
        )
        self.assertEqual(len(names), 3, names)
        self.assertEqual(
            [(r.realizer, r.programs) for r in fused], [("inductor-chunked", 512)]
        )
        self._close(out, ref, dict(rtol=2e-2, atol=2e-2))

    def _chunked_against_planner(
        self, make, n_cols=2, mode="replace", n_chunked=1, n_store=1
    ):
        """Compile `make()` flag-off (the planner) and with the tree in
        `mode` ("replace": the planner decides, the stage-1 hook emits;
        "additive": the post-pass fuses and codegen_tree_node re-plans), and
        pin the chunked kernel against the planner's: classify identical
        (text, inductor_meta), Inductor's entry names and order in the raw
        text, the moves, verify, the wrapper's workspace lines."""
        import os
        import sys

        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from test_schedule_tree_parity import canonicalize_wrapper, classify

        torch.manual_seed(0)
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref, codes0 = run_and_get_code(torch.compile(make()))
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        torch.manual_seed(0)
        # the text is pinned against the planner's, which does not narrow
        tree = {"triton.schedule_tree_mode": mode, "triton.schedule_tree_ks32": False}
        with inductor_config.patch(tree):
            out, codes1 = run_and_get_code(torch.compile(make()))
        k0, k1 = mix_order_kernel(codes0), mix_order_kernel(codes1)
        self.assertIsNotNone(k0)
        self.assertIsNotNone(k1)
        res = classify(k0, k1)
        self.assertTrue(res["head"], res["semantic"])
        self.assertEqual(dict(res["rules"]), {})
        self.assertEqual(res["semantic"], [])
        self.assertIn(f"'num_store': {n_store},", k1)
        # the same entries; their numbering is Inductor's for a merged body
        # (loop_ordering_after_fusion off: `x2 = xindex % 196, x3 = ...`),
        # where the OSS planner's unmerged node1 numbers them x4, x5
        rhs = lambda lines: sorted(l.split(" = ", 1)[1] for l in lines)  # noqa: E731
        self.assertEqual(rhs(entry_lines(k1)), rhs(entry_lines(k0)))
        recs = [r for r in fusion.shadow_log if r.realizer == "inductor-chunked"]
        self.assertEqual(len(recs), n_chunked, [r.why for r in fusion.shadow_log])
        rec = recs[0]
        self.assertEqual(sum(m.startswith("blocked:") for m in rec.moves), n_cols)
        self.assertFalse(
            any(m.startswith(("split:", "grid_reduce:")) for m in rec.moves)
        )
        self.assertEqual(loopir.verify(rec.program, parity=True), [])
        if rec.idempotent is not None:
            self.assertTrue(rec.idempotent)
        lines = [
            [
                re.sub(r"workspace_\d+", "W", l)
                for l in canonicalize_wrapper(c)
                if "workspace" in l
            ]
            for codes in (codes0, codes1)
            for c in codes
            if "MixOrderReductionGrid" in c
        ]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0], lines[1])
        self.assertEqual(sum(".sum(dim=0)" in l for l in lines[1]), n_cols)
        self._close(out, ref, dict(rtol=1e-3, atol=1e-2))
        return k0, k1, rec

    # "additive" keeps Inductor's mix-order pair on Inductor's codegen (the
    # purity test below); the tree's re-emission of the pair is replace mode's
    @parametrize("mode", ["replace"])
    @parametrize(
        "rows, cols, dtype, dynamic",
        [
            (8192, 768, torch.float32, False),
            (8191, 768, torch.float32, False),  # ragged: xmask in the loop
            (8192, 768, torch.float32, True),  # xnumel symbolic
            (4096, 4096, torch.bfloat16, False),  # Albert's shape: R0_BLOCK 4096
        ],
    )
    def test_mix_order_chunked_grid(self, rows, cols, dtype, dynamic, mode):
        # Inductor's mix-order kernel (FusedMixOrderReductions) from the
        # tree: the chunked-rows fact (one row atom: CHUNKED_ROWS.md's
        # one-atom instance) reproduces the planner's kernel text,
        # inductor_meta and wrapper finalize, through the stage-1 hook
        # (replace) and the post-pass with its codegen re-plan (additive)
        self._chunked_against_planner(
            lambda: layer_norm_fwd_bwd(rows, cols, dtype, dynamic), mode=mode
        )

    @unittest.mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    @inductor_config.patch({"triton.mix_order_reduction": False})
    def test_one_pass_dynamic_rows_under_the_partial_rows(self):
        # the tree's one-pass kernel with dynamic rows: the partial-row count
        # is the runtime ceil(rows / chunk) in the wrapper, so every program
        # has a row and stores its partial row; no partial row is read
        # unwritten when the rows fall under the 512 partial rows of the
        # compile (8192 rows), under one chunk, or off the chunk
        fwd = lambda x, w, b: F.layer_norm(x, (768,), w, b, 1e-5)  # noqa: E731
        sizes = (8192, 5000, 513, 100, 17, 15, 2)
        run = lambda cfn: [layer_norm_grads(cfn, rows, 768) for rows in sizes]  # noqa: E731
        outs, codes = run_and_get_code(run, torch.compile(fwd, dynamic=True))
        bwd = [c for c in codes if "native_layer_norm_backward" in c]
        self.assertTrue(bwd)
        for code in bwd:
            kernel = mix_order_kernel([code])
            self.assertIsNotNone(kernel)
            self.assertIn("tree_launch", kernel)
        for rows, out in zip(sizes, outs):
            ref = layer_norm_grads(fwd, rows, 768)
            self._close(out, ref, dict(rtol=1e-3, atol=1e-2))

    def test_additive_leaves_inductor_mix_order_pair_on_inductor_codegen(self):
        # the default mode is pure: a FusedMixOrderReductions Inductor's own
        # fuser formed is emitted by Inductor's mix-order codegen, never
        # re-planned by the tree (policy.codegen_mix_order answers False);
        # replace mode is where the tree spells the pair, and the pair keeps
        # Inductor's rblock scaling (reemit=True) only under the emit switch
        from torch._inductor.schedule_tree import policy

        make = lambda: layer_norm_fwd_bwd(8192, 768, torch.float32, False)  # noqa: E731
        torch.manual_seed(0)
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref, codes0 = run_and_get_code(torch.compile(make()))
        orig = policy.codegen_mix_order
        emit = "triton.schedule_tree_emit_every_kernel"
        arms = (("additive", False), ("replace", False), ("replace", True))
        for mode, switch in arms:
            torch._dynamo.reset()
            fusion.shadow_log.clear()
            torch.manual_seed(0)
            took = []

            def spy(*args):
                took.append(orig(*args))
                return took[-1]

            with (
                mock.patch.object(policy, "codegen_mix_order", spy),
                inductor_config.patch({"triton.schedule_tree_mode": mode}),
                inductor_config.patch({emit: switch}),
            ):
                out, codes1 = run_and_get_code(torch.compile(make()))
            self.assertTrue(took, mode)
            self.assertEqual(any(took), mode == "replace", (mode, took))
            k0, k1 = mix_order_kernel(codes0), mix_order_kernel(codes1)
            self.assertIsNotNone(k1, mode)
            self.assertEqual("reemit=True" in k1, switch, mode)
            if mode == "additive":
                self.assertEqual(k1, k0)
                self.assertFalse(
                    [r for r in fusion.shadow_log if r.realizer == "inductor-chunked"]
                )
            self._close(out, ref, dict(rtol=1e-3, atol=1e-2))

    @parametrize(
        "shape, consumer, dynamic",
        [
            ((64, 1370), "scale", ()),  # vit: the chunk (64) cuts inside 1370
            ((127, 1370), "scale", ()),  # ragged and inner-cutting at once
            ((64, 1370), "scale", (0,)),  # (s0, 1370)
            ((64, 1370), "scale", (1,)),  # (64, s1): a symbolic slot divisor
            ((128, 14, 14), "nchw", ()),  # convnextv2: NHWC rows, permuted x
        ],
    )
    def test_mix_order_chunked_rows(self, shape, consumer, dynamic):
        # several row atoms (CHUNKED_ROWS.md): every row atom a div / mod
        # slot of the chunked x dim, Inductor's entries inner first per node
        k0, k1, rec = self._chunked_against_planner(
            lambda: layer_norm_rows_fwd_bwd(
                shape, 768 if consumer == "scale" else 320, consumer, dynamic
            ),
            n_cols=2 if consumer == "scale" else 1,
        )
        self.assertGreaterEqual(len(entry_lines(k1)), 3)
        self.assertIn("x", rec.tree)

    def test_mix_order_chunked_bf16_region(self):
        # the internal census's record (dpa_product_ctr): a bf16 input, rows
        # ragged against the chunk, a consumer of the kernel's output outside
        self._chunked_against_planner(mix_order_bf16_rows, n_cols=2, n_store=2)

    def test_mix_order_chunked_epilogue(self):
        # 13440 columns (an internal kernel's): the column sums are not
        # lowering-split, so a bf16 cast of one sits in node2; the tree emits
        # the pair and node2's epilogue goes through the planner's own
        # _codegen_nodes, the same kernels as the planner's
        self._policy_against_planner(
            lambda: torch.compile(mix_order_bf16_rows(cols=13440, epilogue="cast")), 1
        )

    def _policy_against_planner(self, make, n_launch, n_defs=1, tol=None):
        """Compile flag-off (the planner decides and emits) and flag-on in
        replace mode (the policy decides at member granularity, the tree
        emits): the planner's codegen count, kernel count, mix-order launches
        and definitions, each mix-order kernel's text identical."""
        import os
        import sys

        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from test_schedule_tree_parity import classify

        def kernels(codes):
            out = []
            for c in codes:
                i = 0
                while (i := c.find("'grid_type': 'MixOrderReductionGrid'", i)) >= 0:
                    start = max(
                        c.rfind(m, 0, i) for m in ("@triton_heuristics", "@tree_launch")
                    )
                    out.append(c[start : c.find("'", c.find("device_str", start) - 4)])
                    i += 1
            return out

        torch.manual_seed(0)
        metrics.reset()
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref, codes0 = run_and_get_code(make())
        count0 = metrics.codegen_mix_order_reduction
        total0 = metrics.generated_kernel_count
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        torch.manual_seed(0)
        metrics.reset()
        with inductor_config.patch({"triton.schedule_tree_mode": "replace"}):
            out, codes1 = run_and_get_code(make())
        self.assertEqual(count0, n_launch)
        self.assertEqual(metrics.codegen_mix_order_reduction, count0)
        self.assertEqual(metrics.generated_kernel_count, total0)
        k0, k1 = kernels(codes0), kernels(codes1)
        self.assertEqual(len(k0), n_defs)
        self.assertEqual(len(k1), n_defs)
        for a, b in zip(k0, k1):
            res = classify(a, b)
            self.assertTrue(res["head"], res["semantic"])
            self.assertEqual((dict(res["rules"]), res["semantic"]), ({}, []))
        recs = [r for r in fusion.shadow_log if r.realizer == "inductor-chunked"]
        self.assertEqual(len(recs), n_launch, [r.why for r in fusion.shadow_log])
        self._close(out, ref, tol or dict(rtol=1e-3, atol=1e-2))
        return codes0, codes1

    @parametrize("kind", ["rms", "ln", "ln_bias"])
    def test_mix_order_policy_sharing_weights(self, kind):
        # the suite's sharing-weights scenarios: three pairs, one kernel
        # definition; the row sides come out of one container (member
        # granularity), the column sums of one or two others
        def make():
            return norms_sharing_weights(kind.split("_")[0], bias=kind == "ln_bias")

        self._policy_against_planner(make, 3)

    def test_mix_order_policy_producer_consumer(self):
        # test_dont_fuse_nodes_that_introduce_producer_consumer_rel: the
        # pointwise consumer of the column sum stays out of the pair
        x = torch.randn(32768, 768, device=GPU_TYPE)

        def f(x):
            return x.sum(dim=1), x.sum(dim=0, keepdim=True) + x

        self._policy_against_planner(lambda: lambda: torch.compile(f)(x), 1)

    def test_mix_order_policy_two_pairs(self):
        # test_multi_workspace_allocation: two unrelated pairs, two kernels
        x = torch.randn(4096 * 64, 32, device=GPU_TYPE)
        y = torch.randn(4098 * 64, 34, device=GPU_TYPE)

        def f(x, y):
            return x.sum(dim=0), x.sum(dim=1), y.sum(dim=0), y.sum(dim=1)

        with inductor_config.patch(split_reductions=False):
            self._policy_against_planner(
                lambda: lambda: torch.compile(f)(x, y), 2, n_defs=2
            )

    def test_mix_order_policy_tuned_chunk_keeps_finalize_absorbed(self):
        # the split-size autotune picks another chunk, so the pair is planned
        # a second time over column sums the first plan already cancelled:
        # they must still count as lowering-split (finalize absorbed, its
        # buffer the kernel's output)
        from torch._inductor.schedule_tree import policy

        x = torch.randn(32768, 768, device=GPU_TYPE)

        def f(x):
            return x.sum(dim=1), x.sum(dim=0)

        seen = []
        plan_pair = policy._plan_pair

        def spy(*args, **kwargs):
            out = plan_pair(*args, **kwargs)
            seen.append((out[0].real.inductor.chunk, [a.get_name() for a in out[1]]))
            return out

        def tuned(scheduler, snodes, plan, backend):
            return plan.real.inductor.chunk * 2

        metrics.reset()
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref = torch.compile(f)(x)
        total0 = metrics.generated_kernel_count
        torch._dynamo.reset()
        metrics.reset()
        fusion.shadow_log.clear()
        with (
            inductor_config.patch({"triton.schedule_tree_mode": "replace"}),
            unittest.mock.patch.object(policy, "_plan_pair", spy),
            unittest.mock.patch.object(policy, "_tune_chunk", tuned),
        ):
            out, codes = run_and_get_code(torch.compile(f), x)
        self._close(out, ref, dict(rtol=1e-3, atol=1e-2))
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[1][0], 2 * seen[0][0])
        self.assertEqual(len(seen[0][1]), 1)
        self.assertEqual(seen[1][1], seen[0][1])
        self.assertIn(f"'RSPLIT_SIZE': {seen[1][0]}", mix_order_kernel(codes))
        self.assertEqual(metrics.generated_kernel_count, total0)
        fallbacks = [r.why for r in fusion.shadow_log if r.status == "fallback"]
        self.assertEqual(fallbacks, [])

    def test_mix_order_policy_internal_error(self):
        # an error inside planning is a named decline, not a failed compile:
        # the pair stays the planner's kernel

        x = torch.randn(32768, 768, device=GPU_TYPE)

        def f(x):
            return x.sum(dim=1), x.sum(dim=0)

        def boom(*args, **kwargs):
            raise RuntimeError("injected")

        metrics.reset()
        fusion.shadow_log.clear()
        flags = {
            "triton.schedule_tree_mode": "replace",
            "triton.schedule_tree_strict": False,
        }
        with (
            inductor_config.patch(flags),
            unittest.mock.patch.object(realization, "_realize_chunked", boom),
        ):
            out, codes = run_and_get_code(torch.compile(f), x)
        self._close(out, f(x), dict(rtol=1e-3, atol=1e-2))
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        recs = [
            r
            for r in fusion.shadow_log
            if r.why.startswith("mix-order: internal error")
        ]
        self.assertEqual(len(recs), 1, [r.why for r in fusion.shadow_log])
        self.assertIn("injected", recs[0].why)
        self.assertFalse(
            any(r.realizer == "inductor-chunked" for r in fusion.shadow_log)
        )
        self.assertTrue(any("MixOrderReductionGrid" in c for c in codes))

    def test_mix_order_policy_dynamic_guards(self):
        # the policy's size gates are the planner's evaluate_expr calls: the
        # same guards on a dynamic-rows pair
        from torch._inductor.graph import GraphLowering

        captured = []
        orig = GraphLowering.codegen

        def codegen(self_, *args, **kwargs):
            res = orig(self_, *args, **kwargs)
            captured.append(
                sorted(str(g.expr) for g in self_.sizevars.shape_env.guards)
            )
            return res

        def f(x):
            return x.sum(dim=1), x.sum(dim=0)

        def make():
            x = torch.randn(32768, 768, device=GPU_TYPE)
            torch._dynamo.mark_dynamic(x, 0)
            return lambda: torch.compile(f)(x)

        with unittest.mock.patch.object(GraphLowering, "codegen", codegen):
            self._policy_against_planner(make, 1)
        self.assertEqual(len(captured), 2)
        self.assertEqual(captured[0], captured[1])
        self.assertTrue(any("s" in g for g in captured[1]), captured[1])

    @unittest.skipUnless(IS_H100, "device TMA")
    def test_mix_order_policy_tma_stays_planner(self):
        # until the Emitter spells descriptors the planner decides TMA pairs
        # under the flag: its kernel, no tree record
        x = torch.randn(32768, 768, device=GPU_TYPE)

        def f(x):
            return x.sum(dim=1), x.sum(dim=0)

        metrics.reset()
        fusion.shadow_log.clear()
        with inductor_config.patch(
            {
                "triton.schedule_tree_mode": "replace",
                "triton.use_tensor_descriptor": True,
            }
        ):
            out, codes = run_and_get_code(torch.compile(f), x)
        self._close(out, f(x), dict(rtol=1e-3, atol=1e-2))
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        self.assertFalse(
            any(r.realizer == "inductor-chunked" for r in fusion.shadow_log)
        )
        self.assertTrue(any("MixOrderReductionGrid" in c for c in codes))

    @parametrize(
        "rtype,dtype",
        [
            ("sum", torch.int8),
            ("sum", torch.uint8),
            ("sum", torch.int16),
            ("prod", torch.int16),
        ],
    )
    def test_mix_order_chunked_narrow_int_carry(self, rtype, dtype):
        # tl.sum widens a sub-32-bit int: the chunk loop's carry is declared
        # in TritonKernel's accumulator type and the chunk is cast to it
        from torch._inductor.codegen.triton import triton_acc_type

        torch.manual_seed(0)
        m = torch.rand(65536, 64, device=GPU_TYPE)
        x = (m < 5e-5).to(dtype) + (rtype == "prod")
        if dtype.is_signed:
            x = torch.where(m > 1 - 2e-4, -1, x).to(dtype)

        def f(x):
            s = getattr(x, rtype)(0, dtype=dtype)
            return x.float().sum(1), s, s.to(torch.int32) * 3 + 1

        fusion.shadow_log.clear()
        out, codes = run_and_get_code(torch.compile(f), x)
        self.assertTrue(
            any(r.realizer == "inductor-chunked" for r in fusion.shadow_log)
        )
        ref = f(x)
        self.assertGreater(ref[1].unique().numel(), 1)
        self.assertEqual(out, ref, exact_dtype=True)
        acc, code = triton_acc_type(dtype), "\n".join(codes)
        ident, fn = (0, "tl.sum") if rtype == "sum" else (1, "triton_helpers.prod")
        self.assertIn(f"accum0 = tl.full([R0_BLOCK], {ident}, {acc})", code)
        self.assertRegex(code, re.escape(fn) + r"\(tmp\d+, 0\)\.to\(" + re.escape(acc))

    @parametrize("name", ["all_true", "dense", "small"])
    def test_bool_sum_is_logical_or(self, name):
        # all_true and dense are rows where planner off differs from eager
        # (small is persistent and equal): TritonKernel adds a bool sum in an
        # int1 accumulator, two True values in one lane cancel. The tree's
        # chunked node form (both stages) and its re-emitted kernels or it
        torch.manual_seed(0)
        shape = (8, 64) if name == "small" else (65536, 64)
        x = torch.rand(shape, device=GPU_TYPE) < (0.5 if name == "dense" else 2.0)

        def f(x):
            s = x.sum(0, dtype=torch.bool)
            return x.float().sum(1), s, s.to(torch.int32) * 3 + 1

        def g(x):
            return x.sum(0, dtype=torch.bool)

        fusion.shadow_log.clear()
        out, codes = run_and_get_code(torch.compile(f), x)
        self.assertEqual(out, f(x), exact_dtype=True)
        if name != "small":
            realizers = [r.realizer for r in fusion.shadow_log]
            self.assertIn("inductor-chunked", realizers)
            self.assertIn("accum0 | ", "\n".join(codes))
        torch._dynamo.reset()
        with inductor_config.patch({"triton.schedule_tree_emit_every_kernel": True}):
            out, codes = run_and_get_code(torch.compile(g), x)
        self.assertEqual(out, g(x), exact_dtype=True)
        self.assertNotRegex("\n".join(codes), r"= _\w+ \+ tmp\d+\n")

    @parametrize("case", ["sum_int16", "sum_int8", "amax_int16"])
    def test_reemitted_looped_narrow_int_accumulator(self, case):
        # a re-emitted looped reduction carries in TritonKernel's accumulator
        # type (int32 for a narrow signed int), like the chunk loop's carry
        from torch._inductor.codegen.triton import triton_acc_type

        rtype, dtype = case.split("_")[0], getattr(torch, case.split("_")[1])
        torch.manual_seed(0)
        x = torch.randint(-1, 2, (64, 65536), device=GPU_TYPE).to(dtype)

        def f(x):
            return x.sum(1, dtype=dtype) if rtype == "sum" else x.amax(1)

        with inductor_config.patch({"triton.schedule_tree_emit_every_kernel": True}):
            out, codes = run_and_get_code(torch.compile(f), x)
        self.assertEqual(out, f(x), exact_dtype=True)
        # `_acc0` is the tree's name (TritonKernel's is `_tmp`)
        init = r"_acc0 = tl\.full\(\[XBLOCK, R0_BLOCK\], -?\d+, "
        self.assertRegex("\n".join(codes), init + re.escape(triton_acc_type(dtype)))

    @parametrize("case", ["sum_int16", "prod_int16", "sum_bool", "amax_int16"])
    def test_wrapper_finalize_keeps_integer_partial_dtype(self, case):
        # the wrapper's finalize of an integer or bool partial (lanes, taken
        # here only under the seam): torch's sum / prod would return int64
        rtype, dtype = case.split("_")[0], getattr(torch, case.split("_")[1])
        torch.manual_seed(0)
        x = torch.randint(-1, 2, (65536, 64), device=GPU_TYPE)
        x = (x > 0) if dtype is torch.bool else torch.where(x == 0, 1, x).to(dtype)

        def f(x):
            s = x.amax(0) if rtype == "amax" else getattr(x, rtype)(0, dtype=dtype)
            return x.float().sum(1), s, s.to(torch.int32) * 3 + 1

        with mock.patch.dict(os.environ, SINK_ROW_SEAM):
            out, codes = run_and_get_code(torch.compile(f), x)
        self.assertEqual(out, f(x), exact_dtype=True)
        keep = "" if rtype == "amax" else f", dtype={dtype}"
        self.assertIn(f".{rtype}(dim=0{keep}).view([64])", "\n".join(codes))

    def test_mix_order_chunked_rows_structure(self):
        # the kernel-level fact on hand-built members: rows (b, t) stay atoms
        # and Loops, the column member keeps them in `reduced` and lists them
        # in `grid_reduced`, there is no grid atom, legality sees them as
        # shared on every edge
        from torch._inductor.schedule_tree.realization import _chunked_shape
        from torch._inductor.schedule_tree.structure import Leaf, Loop

        rows = (d0, 128), (d1, 1370)

        def row_sum(name="op0"):
            return _node(
                name,
                rows,
                [(d2, 768)],
                [("x", 768 * (1370 * d0 + d1) + d2)],
                [("buf0", 1370 * d0 + d1)],
                "sum",
            )

        def col_sum(name="op1", order=(1370, 128)):
            if order == (1370, 128):
                rd, idx = [(d1, 128), (d2, 1370)], d0 + 768 * (1370 * d1 + d2)
            else:
                rd, idx = [(d1, 1370), (d2, 128)], d0 + 768 * (1370 * d2 + d1)
            return _node(name, [(d0, 768)], rd, [("x", idx)], [("buf1", d0)], "sum")

        def pointwise(read):
            return _node(
                "op2",
                [*rows, (d2, 768)],
                [],
                [("x", 768 * (1370 * d0 + d1) + d2), ("buf0", read)],
                [("buf2", 768 * (1370 * d0 + d1) + d2)],
            )

        with V.set_graph_handler(_FakeGraph()):
            k = Kernel(
                [row_sum(), col_sum(), pointwise(1370 * d0 + d1)],
                chunked=({"op1": [d1, d2]}, 64),
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(k.grid, [])
            R, chunk = k.chunked
            self.assertEqual((len(R), chunk), (2, 64))
            col = k.by_name["op1"]
            self.assertEqual(col.grid_reduced, R)
            self.assertEqual(OrderedSet(col.reduced), OrderedSet(R))
            self.assertEqual(k.finalize, {"chunk": "wrapper"})
            self.assertEqual(
                [m for m in k.moves if m.startswith("blocked:")],
                [f"blocked:op1.{{{', '.join(R)}}}"],
            )
            shape = _chunked_shape(k)
            self.assertIsNotNone(shape)
            self.assertEqual(shape[0], R)
            # a placement that leaves the consumer outside the row loops would
            # run another program's rows: declined, not silently accepted
            root = [
                Loop(
                    R[0],
                    [Loop(R[1], [Loop(shape[1], [Leaf(k.by_name["op0"]), Leaf(col)])])],
                ),
                Leaf(k.by_name["op2"]),
            ]
            k.replan([], root)
            self.assertIsNotNone(k.error)
            self.assertIn("chunked row loops", k.error)
            # a consumer reading the row stat one row over: declined
            k = Kernel(
                [row_sum(), col_sum(), pointwise(1370 * d0 + d1 + 1)],
                chunked=({"op1": [d1, d2]}, 64),
            )
            self.assertIsNotNone(k.error)
            # the column member holds the rows in the other order: its own
            # flattening (grid_reduced in its order), the kernel's stays R
            k = Kernel(
                [row_sum(), col_sum(order=(128, 1370))], chunked=({"op1": [d1, d2]}, 64)
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(k.chunked[0], R)
            self.assertEqual(k.by_name["op1"].grid_reduced, list(reversed(R)))
            # a second row member iterating the rows in the other order:
            # declined by name (the planner's node1 has one order)
            t_rows = (d0, 1370), (d1, 128)
            row_t = _node(
                "op3",
                t_rows,
                [(d2, 768)],
                [("x", 768 * (1370 * d1 + d0) + d2)],
                [("buf3", 1370 * d1 + d0)],
                "sum",
            )
            k = Kernel([row_sum(), row_t, col_sum()], chunked=({"op1": [d1, d2]}, 64))
            self.assertIn("out of flat order in op3", k.error or "")
            # a pointwise parallel along one row atom only: declined
            pw1 = _node(
                "op2",
                [(d0, 128), (d2, 768)],
                [],
                [("x", 768 * 1370 * d0 + d2)],
                [("buf2", 768 * d0 + d2)],
            )
            k = Kernel([row_sum(), col_sum(), pw1], chunked=({"op1": [d1, d2]}, 64))
            self.assertIn("op2 is not parallel along the chunked rows", k.error or "")
            # a reader of the column sum's result is named as its epilogue,
            # not as a member that fails to share the rows
            epi = _node("op2", [(d0, 768)], [], [("buf1", d0)], [("buf2", d0)])
            cols = {"op1": [d1, d2]}
            for form in ({"chunked": (cols, 64)}, {"grid_reduced": cols}):
                k = Kernel([row_sum(), col_sum(), epi], **form)
                self.assertIn("op2 is a pure epilogue of op1 (reads buf1)", k.error)
            tot = _node("op2", [], [(d0, 768)], [("buf1", d0)], [("buf2", 0)], "sum")
            k = Kernel([row_sum(), col_sum(), tot], chunked=(cols, 64))
            self.assertIn("op2 is an epilogue of op1 (reads buf1)", k.error)
            # a column member reducing one row atom: not the shape
            partial = _node(
                "op1",
                [(d0, 768), (d2, 1370)],
                [(d1, 128)],
                [("x", d0 + 768 * (1370 * d1 + d2))],
                [("buf1", d0 + 768 * d2)],
                "sum",
            )
            k = Kernel([row_sum(), partial], chunked=({"op1": [d1]}, 64))
            self.assertTrue(k.error or _chunked_shape(k) is None, k.error)

    def test_q1_mxfp4_pack(self):
        # one kernel (the base's 43.4 us against Inductor's 53.8), taken by
        # the model at measured inputs: the input is one stream (its 32-lane
        # group split 16 x 2 by the realizer; the two loads at 2i and 2i + 1
        # fill each sector between them, and the side kernels' single-reader
        # loads are priced the same way) and the two stores' amplification
        # (the scale, a byte per lane 128 apart; the packed bytes, 16 per
        # lane), real in the compiled layout, is priced at the measured
        # fraction of a completed sector (store_sector_completed). The
        # estimate names no amplification of the input; the numerics are
        # exact
        x = torch.randn(4096, 4096, device=GPU_TYPE, dtype=torch.bfloat16)
        out, names, fused, declined = self._decision(q1_mxfp4_pack, (x,), "additive")
        self.assertEqual((len(names), len(fused)), (1, 1), (names, declined))
        self.assertNotIn("arg0_1x", fused[0].estimate or "")
        self._close(out, q1_mxfp4_pack(x), dict(rtol=0, atol=0))

    @parametrize("dynamic", [False, True])
    def test_q2a_block128x128(self, dynamic):
        x = torch.randn(4096, 4096, device=GPU_TYPE, dtype=torch.bfloat16)
        fp8_ulp = dict(rtol=0.5, atol=0.0)
        cfn = self._check(
            q2a_block128x128, (x,), 1, 1, tol=fp8_ulp, dynamic_dim0=dynamic
        )
        if dynamic:
            self._close(cfn(x[:2048]), q2a_block128x128(x[:2048]), fp8_ulp)

    def test_q2b_colgroups128(self):
        # taken at the measured constants (the fused kernel's re-read of x is
        # on chip at 1/11 of its bytes); the open row of the decision table
        # (47 -> 49 us wall, within noise; 28.3 vs 24.2 us of GPU time, the
        # bytes-in-flight refinement of plan 3e), not a decline by name
        x = torch.randn(4096, 4096, device=GPU_TYPE, dtype=torch.bfloat16)
        self._check(q2b_colgroups128, (x,), 1, 1, tol=dict(rtol=0.5, atol=0.0))

    def test_q5_sum_group_amax(self):
        # 64 programs for 32 MB and nothing saved (CENSUS_CATALOG: 0.35x); the
        # hook keeps Inductor's two kernels (test_guard_occupancy_q5)
        x = torch.randn(4096, 4096, device=GPU_TYPE, dtype=torch.bfloat16)
        self._check(q5_sum_group_amax, (x,), 0, 2)

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_cache_hints_follow_the_program_reuse(self):
        # the MLA indexer (t7_mla): one generalized kernel whose LayerNorm
        # reads the row x in two nests (the stats, then the normalized rot /
        # pass outputs) and the weights and RoPE tables once per program. The
        # IR derives the hints (loopir.derive_cache_hints): every load of x but
        # the last evict_last (reuse is of the buffer), the per-program loads
        # evict_last (broadcast across the body's dims / shared across
        # programs), and the emitter spells the IR 1:1, so the kernel's text
        # carries exactly the derived policies; the small outputs stream
        # nothing
        from collections import Counter

        from torch._inductor.schedule_tree import lower

        def loads_of(stmts):
            for st in stmts:
                if isinstance(st, loopir.Load):
                    yield st
                elif isinstance(st, (loopir.Loop, loopir.Masked)):
                    yield from loads_of(st.body)

        derived = []
        orig = lower.derive_cache_hints

        def spy(prog, l2):
            orig(prog, l2)
            derived.append([(ld.buf.name, ld.eviction) for ld in loads_of(prog.body)])

        args = _mla_args(64)
        fusion.shadow_log.clear()
        with mock.patch.object(lower, "derive_cache_hints", spy):
            out, codes = run_and_get_code(torch.compile(t7_mla, fullgraph=True), *args)
        self._close(out, t7_mla(*args), dict(rtol=1e-3, atol=1e-3))
        self.assertTrue(derived, "no program was lowered through the tree")
        loads = derived[-1]  # the codegen emission's program
        by_buf = Counter(b for b, _ in loads)
        row = by_buf.most_common(1)[0][0]
        row_loads = [e for b, e in loads if b == row]
        self.assertGreaterEqual(len(row_loads), 2, loads)
        self.assertTrue(all(e == "evict_last" for e in row_loads[:-1]), loads)
        src = codes[0]
        kernel = src[src.index("@triton.jit") :]
        # a load along a tile in named halves is spelled once per half
        spelled = r"^(?! *\w+_[1-9]\d* = ).*eviction_policy='(\w+)'"
        self.assertEqual(
            Counter(re.findall(spelled, kernel, re.MULTILINE)),
            Counter(e for _, e in loads if e),
            (loads, kernel[:2000]),
        )
        self.assertNotIn("cache_modifier", src)

    def test_t7_mla_indexer(self):
        self._check(t7_mla, _mla_args(64), 1, 1, tol=dict(rtol=1e-3, atol=1e-3))

    def test_t7b_mla_indexer_96_160(self):
        fn = lambda *a: t7_mla(*a, split=(96, 160))  # noqa: E731
        self._check(fn, _mla_args(96), 1, 1, tol=dict(rtol=1e-3, atol=1e-3))

    def test_t7b_primary_warps_follow_the_nests_own_tile(self):
        # the config agent's probe (CANONICAL_TREES.md): T7b's three
        # persistent sibling trees (256, 128, 256) are separate tensors in
        # the emitted kernel, so the generator's primary is sized by the
        # largest nest's own tile (256 elements: 2 warps), not by the
        # kernel-wide product (2^23: 8 warps, 4.0 -> 4.4 us by replay)
        fn = lambda *a: t7_mla(*a, split=(96, 160))  # noqa: E731
        args = _mla_args(96)
        fusion.shadow_log.clear()
        out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        src = next(c for c in codes if "r2_" in c and "configs=[" in c)
        first = re.search(r"configs=\[\{([^}]*)\}", src).group(1)
        warps = int(re.search(r"'num_warps': (\d+)", first).group(1))
        self.assertEqual(warps, 2, first)
        self._close(out, fn(*args), dict(rtol=1e-3, atol=1e-3))

    def test_ao_blockwise_weight_128x128(self):
        w = torch.randn(4096, 4096, device=GPU_TYPE, dtype=torch.bfloat16)
        self._check(blockwise_weight_quant, (w,), 1, 1, tol=dict(rtol=0.5, atol=0.0))

    @parametrize("narrow_first", (True, False))
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_replay_under_two_predicates(self, narrow_first):
        # one member reads one address of the normalized row at a shift under
        # two pad masks (columns < 24, columns < 32). A replay loads on the
        # lanes of the mask in force; reused under the wider mask it left
        # columns 24..31 undefined (off by up to 5.6 at fc6c658690ce, narrow
        # mask first): the replayed value is cached per predicate
        def fn(x, w, b):
            mean = x.mean(-1, keepdim=True)
            var = ((x - mean) ** 2).mean(-1, keepdim=True)
            y = (x - mean) / torch.sqrt(var + 1e-5) * w + b
            narrow, wide = F.pad(y[:, 32:56], (0, 24)), F.pad(y[:, 32:64], (0, 16))
            return narrow + wide if narrow_first else wide + narrow

        x = torch.randn(4096, 128, device=GPU_TYPE)
        w, b = torch.randn(128, device=GPU_TYPE), torch.randn(128, device=GPU_TYPE)
        self._check(fn, (x, w, b), 1, 1)

    def _shifted_load_preds(self, shifts):
        """The distinct predicates the recorded programs' loads at a constant
        column shift in `shifts` sit under (None: under no ops.masked)."""
        from torch._inductor.schedule_tree import triton_emit

        def shift(index):
            plain = index.replace(
                lambda e: isinstance(e, Identity), lambda e: e.args[0]
            )
            return plain.as_coeff_Add()[0]

        scan = triton_emit.Emitter.loads_in_scope
        return OrderedSet(
            pred
            for r in fusion.shadow_log
            if r.program is not None
            for ld, (_, pred) in scan(r.program.body, (None, None))
            if shift(ld.index) in shifts
        )

    @parametrize(
        "name,dtype,emulate",
        [
            ("fp32", torch.float32, False),
            ("bf16", torch.bfloat16, False),
            ("bf16_emulate", torch.bfloat16, True),
        ],
        name_fn=lambda name, *_: name,
    )
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    @unittest.mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    def test_indexer_origin_spelling(self, name, dtype, emulate):
        # the cat's two masked reads of the normalized row, 32 columns to
        # either side, are proven on the columns their masks keep and the
        # normalization is replayed there: one kernel for Inductor's three
        # (the price is not this test's subject). Like any fused chain it
        # keeps the normalized value at compute precision, so it is held to
        # eager as Inductor's kernels are, not to their bits
        torch.manual_seed(0)
        shapes = ((8, 4096, 128), (128,), (128,), (8, 4096, 64), (8, 4096, 64))
        args = [torch.randn(*s, device=GPU_TYPE, dtype=dtype) for s in shapes]
        eager = indexer_keys(*args).float()
        with inductor_config.patch({"emulate_precision_casts": emulate}):
            with inductor_config.patch({"triton.schedule_tree_fusion": False}):
                off = torch.compile(indexer_keys, fullgraph=True)(*args)
            torch._dynamo.reset()
            fusion.shadow_log.clear()
            cfn = torch.compile(indexer_keys, fullgraph=True)
            out, codes = run_and_get_code(cfn, *args)
        self.assertEqual(len(kernel_names(codes)), 1)
        ours, theirs = (out.float() - eager).abs(), (off.float() - eager).abs()
        if emulate:
            n_ours, n_theirs = (ours > 0).sum().item(), (theirs > 0).sum().item()
            self.assertLessEqual(abs(n_ours - n_theirs), 10)
            self.assertLessEqual(ours.max().item(), 2 * theirs.max().item())
        else:
            for lo, hi in ((0, 32), (32, 64), (64, 128)):
                a, b = ours[..., lo:hi].max().item(), theirs[..., lo:hi].max().item()
                self.assertLessEqual(a, b, (lo, hi))
            self.assertLessEqual((ours > 0).sum(), 1.3 * (theirs > 0).sum())
        # every load at a shifted column sits under its mask
        shifted = self._shifted_load_preds((-32, 32))
        self.assertEqual(len(shifted), 2)
        self.assertNotIn(None, shifted)

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    @unittest.mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    def test_masked_shifted_read_with_two_readers(self):
        # k is an output, so it is a buffer the kernel stores and the rotation
        # reads it 32 columns to either side (inlined into its reader, the
        # shifted read would be of the input, which needs no proof). The
        # rotated value has two readers, the output and its row sum; all
        # values are small integers, so the kernel is held to eager's bits
        def fn(x, cos, sin):
            k = (x - x.amax(-1, keepdim=True))[:, :64]
            r = k * cos + rotate_half(k) * sin
            return k, r, r.sum(-1)

        x = torch.randint(-8, 8, (4096, 128), device=GPU_TYPE).float()
        cos = torch.randint(-4, 4, (4096, 64), device=GPU_TYPE).float()
        sin = torch.randint(-4, 4, (4096, 64), device=GPU_TYPE).float()
        self._check(fn, (x, cos, sin), 1, 1, tol=dict(rtol=0, atol=0))
        shifted = self._shifted_load_preds((-32, 32))
        self.assertEqual(len(shifted), 2)
        self.assertNotIn(None, shifted)

    @parametrize("narrow_first", (True, False))
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    @unittest.mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    def test_one_shifted_address_under_two_masks(self, narrow_first):
        # out[j] = where(j >= 64, k[j - 32], 0) + where(j >= 32, k[j - 32], 0)
        # with k an output, so a stored buffer: one address under two masks is
        # proven where either runs (columns 32 and up) and each replay loads
        # under its own mask. Small integers: a load reused under the narrower
        # mask changes bits
        def fn(x):
            k = x - x.amax(-1, keepdim=True)
            narrow, wide = F.pad(k[:, 32:64], (64, 0)), F.pad(k[:, :64], (32, 0))
            return k, narrow + wide if narrow_first else wide + narrow

        x = torch.randint(-8, 8, (4096, 128), device=GPU_TYPE).float()
        self._check(fn, (x,), 1, 1, tol=dict(rtol=0, atol=0))
        shifted = self._shifted_load_preds((-32,))
        self.assertEqual(len(shifted), 2)
        self.assertNotIn(None, shifted)

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    @unittest.mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    def test_pad_past_the_row_is_read_under_its_mask(self):
        # sum_6119d597d188's shape: a row statistic applied to its row, the
        # result padded along the row. The pad reads g at its own column
        # under j < 1027, the columns g has; judged on the pad's whole range
        # the read ran past the row and the pair was refused
        def fn(x, y):
            g = x - torch.exp(y) * x.sum(1, keepdim=True)
            return F.pad(g, (0, 3)), g

        x = torch.randn(2048, 1027, device=GPU_TYPE)
        self._check(fn, (x, torch.randn_like(x)), 1, 1)

    @parametrize("shift", (3, 32))
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_shifted_read_of_a_random_draw(self, shift):
        # a replay of y at another address draws again: the stored value only
        # when both draws are on one stream. Shift 32: both on Inductor's
        # four-per-round stream (rand4x_rows), one kernel, bitwise the
        # flag-off compile. Shift 3: the replay's offsets start off a multiple
        # of four and fell to tl.rand, one value per round, beside the stored
        # rand4x (126558 of 131072 elements differed at fc6c658690ce): the
        # Emitter refuses the text and the reader is a kernel of its own
        def fn(x, c):
            y = x * torch.rand_like(x)
            return y, y[:, shift : shift + 32] * c

        x = torch.randn(4096, 128, device=GPU_TYPE)
        c = torch.randn(4096, 32, device=GPU_TYPE)
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            torch.manual_seed(0)
            ref = torch.compile(fn, fullgraph=True)(x, c)
        torch._dynamo.reset()
        torch.manual_seed(0)
        with self._declines() as declines:
            (y, z), codes = run_and_get_code(torch.compile(fn, fullgraph=True), x, c)
        self.assertEqual(z, y[:, shift : shift + 32] * c)
        kernels = len(re.findall(r"def triton_\w+\(", "\n".join(codes)))
        if shift == 32:
            self.assertEqual(kernels, 1)
            self.assertTrue(torch.equal(y, ref[0]) and torch.equal(z, ref[1]))
        else:
            self.assertEqual(kernels, 2)
            why = "a replayed ops.rand is not on the stored draw's stream"
            self.assertTrue(any(why in d for d in declines), declines)

    @parametrize("shift", (3, 32))
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_shifted_reduction_read_of_a_random_draw(self, shift):
        # the reader is a reduction: its replay of y draws inside the
        # reduction's tile, with the producer's four-per-round flag. Shift 32:
        # one kernel, the replay on the stored draw's stream (another stream
        # is off by the order of the sum itself). Shift 3: refused as above
        def fn(x):
            y = x * torch.rand_like(x)
            return y, y[:, shift : shift + 32].sum(1)

        x = torch.randn(4096, 128, device=GPU_TYPE)
        with self._declines() as declines:
            (y, total), codes = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        want = y[:, shift : shift + 32].sum(1)
        self._close((total,), (want,), dict(rtol=1e-4, atol=1e-4))
        kernels = len(re.findall(r"def triton_\w+\(", "\n".join(codes)))
        self.assertEqual(kernels, 1 if shift == 32 else 2)
        why = "a replayed ops.rand is not on the stored draw's stream"
        self.assertEqual(any(why in d for d in declines), shift == 3, declines)

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    @inductor_config.patch(constant_and_index_propagation=False)
    def test_shifted_read_of_a_draw_past_a_scalar_stream_offset(self):
        # the stream offset is the address plus a scalar the index does not
        # absorb (index propagation off). rand4x floors it with a run's base
        # and rand4x_rows' one-element branch does not, so the replay of r in
        # the walked 31 columns was another stream (max diff 1.99 without the
        # refusal): no replay past a scalar offset
        philox, device = torch.ops.rngprims.philox_rand, torch.device(GPU_TYPE, 0)

        def fn(seed, zero):
            _, advance = philox([1], seed, zero, None, device, torch.float32)
            r, _ = philox([4096, 128], seed, advance, None, device, torch.float32)
            return r, r[:, 32:63] * 2.0

        seed, zero = torch.tensor(7, device=device), torch.tensor(0, device=device)
        with mock.patch.dict(os.environ, {"ST_ATOM_LOOP": "31"}):
            with self._declines() as declines:
                compiled = torch.compile(fn, fullgraph=True)
                (r, z), codes = run_and_get_code(compiled, seed, zero)
        self.assertEqual(z, r[:, 32:63] * 2.0)
        self.assertEqual(len(re.findall(r"def triton_\w+\(", "\n".join(codes))), 2)
        why = "a replayed ops.rand is not on the stored draw's stream"
        self.assertTrue(any(why in d for d in declines), declines)

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_shifted_read_of_a_producer_of_a_mutated_input(self):
        # x is overwritten in the kernel after y read it: a replay of y that
        # ran after the overwrite would read the new x (right at fc6c658690ce
        # by placement, with no check)
        def fn(x, w, b, c):
            y = x * w + b
            x.add_(1.0)
            return y, y[:, 32:64] * c

        x = torch.randn(4096, 128, device=GPU_TYPE)
        w, b = torch.randn(128, device=GPU_TYPE), torch.randn(128, device=GPU_TYPE)
        c = torch.randn(4096, 32, device=GPU_TYPE)
        ref_x = x.clone()
        ref = fn(ref_x, w, b, c)
        with self._declines() as declines:
            out = torch.compile(fn, fullgraph=True)(x, w, b, c)
        self._close(out, ref, dict(rtol=1e-5, atol=1e-5))
        self.assertEqual(x, ref_x)
        self.assertTrue(any("the kernel overwrites" in d for d in declines), declines)

    def test_whole_buffer_read_keeps_its_buffer_out_of_place(self):
        # every program binary-searches all of x: x + y may not take x's
        # storage in place (Inductor's StarDep on the boundaries)
        def fn(a, w, v, c):
            x = a @ w
            y = torch.bucketize(v, x.flatten())
            return x + y, y[:, 32:64] * c

        a = torch.arange(4096 * 128.0, device=GPU_TYPE).reshape(4096, 128)
        w = torch.eye(128, device=GPU_TYPE)
        v = torch.rand(4096, 128, device=GPU_TYPE) * a.numel()
        args = (a, w, v, torch.randint(0, 9, (4096, 32), device=GPU_TYPE))
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref = torch.compile(fn, fullgraph=True)(*args)
        for mode in ("take_all", "additive"):
            torch._dynamo.reset()
            with inductor_config.patch({"triton.schedule_tree_mode": mode}):
                out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
            code = "\n".join(codes)
            self.assertEqual(len(re.findall(r"def triton_\w+\(", code)), 1, mode)
            self.assertNotIn("in_out_ptr", code)
            self.assertEqual(out, ref, rtol=0, atol=0)

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_shifted_read_keeps_the_producers_input_out_of_place(self):
        # alone, y takes the matmul result's storage in place; a replay of y
        # at other columns reads that storage again
        def fn(x, w, c):
            y = (x @ w) * 2.0 + 1.0
            return y, y[:, 32:64] * c

        x = torch.randn(4096, 128, device=GPU_TYPE)
        w = torch.randn(128, 128, device=GPU_TYPE)
        args = (x, w, torch.randn(4096, 32, device=GPU_TYPE))
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref, off = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        torch._dynamo.reset()
        plans, plan_kernel = [], fusion.plan_kernel

        def planned(*a, **kw):
            plan, why = plan_kernel(*a, **kw)
            plans.append(plan)
            return plan, why

        with mock.patch.object(fusion, "plan_kernel", planned):
            out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        code = "\n".join(codes)
        self.assertIn("in_out_ptr", "\n".join(off))
        self.assertEqual(len(re.findall(r"def triton_\w+\(", code)), 1)
        self.assertNotIn("in_out_ptr", code)
        self.assertEqual(out, ref, rtol=0, atol=0)
        reads = [list(p.emitter.p.recompute_reads) for p in plans if p is not None]
        self.assertIn(["buf0"], reads)

    @parametrize("mode", ("take_all", "additive"))
    def test_replay_at_its_own_row_gives_up_the_reuse_not_the_kernel(self, mode):
        # the pad's replay of y loads x at x's own row again, under the pad
        # mask: one address to the single-index test. z does not take x's
        # storage (it may take another buffer's) and the kernel stays fused
        from torch._inductor.codegen.common import InplacedBuffer

        def fn(a, w, b):
            x = a @ w
            y = x + b
            q = F.pad(y[:, 32:64], (16, 0))
            return y, x + q.sum(1, keepdim=True)

        a = torch.randn(4096, 128, device=GPU_TYPE)
        args = (a, torch.randn(128, 1, device=GPU_TYPE), torch.randn_like(a))
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref = torch.compile(fn, fullgraph=True)(*args)
        torch._dynamo.reset()
        plans, plan_kernel = [], fusion.plan_kernel

        def planned(*a, **kw):
            plan, why = plan_kernel(*a, **kw)
            plans.append(plan)
            return plan, why

        with inductor_config.patch({"triton.schedule_tree_mode": mode}):
            with mock.patch.object(fusion, "plan_kernel", planned):
                out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        code = "\n".join(codes)
        self.assertEqual(len(re.findall(r"def triton_\w+\(", code)), 1)
        # the emission that decides in-place reuses (planning emitters do not)
        (e,) = [p.emitter for p in plans if p is not None and p.emitter.inplace]
        self.assertIn("buf0", e.p.recompute_reads)
        inplaced = e.k.args.inplace_buffers.values()
        reuses = [b for b in inplaced if isinstance(b, InplacedBuffer)]
        reused = OrderedSet(n for b in reuses for n in b.other_names)
        self.assertEqual(reused & e.p.recompute_reads, OrderedSet())
        self.assertEqual(out[0], ref[0], rtol=0, atol=0)
        self.assertEqual(out[1], ref[1], rtol=1e-5, atol=1e-3)

    @parametrize("op", ("rand", "bucketize"))
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_replay_records_a_seed_or_whole_buffer_read(self, op):
        # a replayed draw reads the seeds buffer again and a replayed
        # bucketize its boundaries; neither is a Load of the kernel program
        def fn(x, b, c):
            y = x * torch.rand_like(x) if op == "rand" else torch.bucketize(x, b) * 2
            return y, y[:, 32:64] * c

        x = torch.randn(4096, 128, device=GPU_TYPE)
        b = torch.linspace(-2, 2, 17, device=GPU_TYPE)
        c = torch.randn(4096, 32, device=GPU_TYPE)
        plans, plan_kernel = [], fusion.plan_kernel

        def planned(*a, **kw):
            plan, why = plan_kernel(*a, **kw)
            plans.append(plan)
            return plan, why

        with mock.patch.object(fusion, "plan_kernel", planned):
            _, codes = run_and_get_code(torch.compile(fn, fullgraph=True), x, b, c)
        self.assertEqual(len(re.findall(r"def triton_\w+\(", "\n".join(codes))), 1)
        (e,) = [p.emitter for p in plans if p is not None and p.emitter.inplace]
        # x and the seeds or the boundaries (c is the reader's own input)
        self.assertEqual(len(e.p.recompute_reads), 2)

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_gather_index_from_in_kernel_producer(self):
        # the index tensor is computed in the kernel (ids + 1, clamped) and
        # read by the gather member at its own coordinates: an ordinary
        # read-map edge; the set_indirect shim replays under recompute
        def fn(ids, emb):
            j = torch.clamp(ids + 1, max=999)
            return emb[j] * 2 + emb[ids]

        ids = torch.randint(0, 999, (8, 64), device=GPU_TYPE)
        emb = torch.randn(1000, 96, device=GPU_TYPE)
        self._check(fn, (ids, emb), 1, 1)

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    @unittest.mock.patch.multiple(cost, MARGIN=0.0, GUARDS=())
    def test_full_reduction_pair_without_grid_dim_compiles(self):
        # the fuzzer's find: a full reduction to a scalar offered to the tree
        # with its pointwise consumer has no grid atom; the generalized
        # realizer plans it as Inductor's xnumel = 1 (one program), never a
        # decline, where the tree's own realizer once failed _get_grid_type
        # (the fusion decision declines the one program on utilization and the fusion
        # on traffic, it saves nothing; both are off here)
        def fn(x):
            t = torch.exp(x)
            return t, (t * 2).sum(-1)

        x = torch.randn(2, device=GPU_TYPE)
        fusion.shadow_log.clear()
        out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        self._close(out, fn(x), dict(rtol=1e-3, atol=1e-2))
        recs = [r for r in fusion.shadow_log if r.status != "fallback"]
        self.assertEqual([r.status for r in recs], ["tree_fused"])
        self.assertEqual(recs[0].realizer, "inductor-generalized")
        self.assertIn("xnumel = 1", codes[0])
        self.assertEqual(loopir.verify(recs[0].program, parity=True), [])

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_one_program_serial_plan_declines(self):
        # the census's T4b_Q4_row_col_fp8_minprog1: fp8 row and column
        # scaling of one 4096 x 4096 matrix. With min_programs = 1 the
        # column amax and the row-scaled store plan as one program (no grid
        # atom) looping 4096 x 32 x 4096 with blocks of 1 along the two
        # non-lane trees: 25.7 ms against Inductor's 74 us. The realizer
        # names the collapse (the column amax's 4096 columns looped inside
        # one program) ahead of the hook's occupancy guard, which would
        # decline it by name too; Inductor's three kernels stay
        def fn(x):
            xf = x.float()
            sr = xf.abs().amax(1, keepdim=True) / 448
            sc = xf.abs().amax(0, keepdim=True) / 448
            e4 = torch.float8_e4m3fn
            return (xf / sr).to(e4), (xf / sc).to(e4).t().contiguous()

        x = torch.randn(4096, 4096, device=GPU_TYPE, dtype=torch.bfloat16)
        fusion.shadow_log.clear()
        with self.assertLogs("torch._inductor.schedule_tree", level="DEBUG") as cm:
            out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        # the planner names the one-program candidate a collapse before the
        # estimate (realization.collapsed)
        self.assertTrue(
            any("collapsed: 1 programs" in m for m in cm.output),
            [m[:300] for m in cm.output if "rejected" in m or "fused" in m][:4],
        )
        fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
        self.assertFalse(
            [(r.kernel_name, r.programs) for r in fused if r.programs < 64]
        )
        self.assertEqual(len(codes), 1)
        self.assertEqual(codes[0].count("@triton.jit"), 3)
        ref = fn(x)
        for a, b in zip(out, ref):
            self.assertEqual(a.float(), b.float(), rtol=0.0, atol=0.0)

    # the one-program plan is forced: schedule_tree_min_programs (st-configs'
    # lever) is gone, and the fusion decision declines a one-program kernel
    # by occupancy; the scan's own axis is what the plan exercises
    @mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_scan_off_the_last_axis_declines(self):
        # the census's S5_reduce_then_cumsum_minprog1: a row sum then a
        # cumsum over the rows, offered as one program. The generalized
        # layout puts the reduced columns (the lane) last and loops the
        # scanned rows beside them; TritonKernel.scan scans the last axis,
        # so the fused kernel scanned the columns (every output wrong,
        # 4e5 off) or failed to compile. The Emitter now scans the dim's
        # own axis; a looped scan off the last axis (its carry takes the
        # last lane along the last axis) is declined by name. Either way
        # the one-program plan is not taken wrong
        def fn(x):
            return torch.cumsum(x.sum(-1), 0)

        x = torch.randn(4096, 512, device=GPU_TYPE)
        fusion.shadow_log.clear()
        with self.assertLogs("torch._inductor.schedule_tree", level="DEBUG") as cm:
            out, codes = run_and_get_code(torch.compile(fn), x)
        # the Emitter scans the dim's own axis and the scan's result spans
        # no loop it sits outside of: the one-program plan is taken and
        # right (a looped scan off the last axis would be declined by name)
        fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
        declined = any("scan along r" in m and "last axis" in m for m in cm.output)
        self.assertTrue(
            declined or fused,
            [(r.status, str(r.why)[:120]) for r in fusion.shadow_log]
            + [m[:200] for m in cm.output][:3],
        )
        self.assertEqual(out, fn(x), rtol=1e-4, atol=1e-2)

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    @unittest.mock.patch.dict(
        os.environ,
        {"ST_FUSION_DECISION_BYPASS": "1", "ST_FUSION_DECISION_PREFER": "split"},
    )
    def test_rng_retile_bitwise(self):
        # the tree splits the row sum of a dropout and reduces across the grid;
        # the stream offset is index-derived, so a re-tiled rand draws the same
        # seed at the same offset: the dropout output is bitwise the unfused
        # compile's (the split sums differ by summation order only). The
        # emitted re-tile is this test's, not the decision (the fusion decision keeps
        # Inductor's kernels: the column sum's split leaves 32 programs under
        # a wave), so the guards and margin are lifted and the split plan is
        # preferred (the unsplit one-program plan is realizable since the
        # looped-tree stopgap retired; the guards decline it in practice).
        def fn(x):
            t = torch.nn.functional.dropout(x, 0.5, training=True)
            return t, t.sum(-1), t.sum(0)

        x = torch.randn(4096, 512, device=GPU_TYPE)
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            torch.manual_seed(0)
            ref = torch.compile(fn)(x)
        torch._dynamo.reset()
        torch.manual_seed(0)
        # one tree kernel: the dropout and both sums, the column sum reduced
        # across the row blocks, its finalize a wrapper graph node (MO2); with
        # the looped-tree limit retired the kernel loops the rows and the
        # column blocks (no finalize kernel), one kernel in all
        with mock.patch.multiple(cost, GUARDS=(), MARGIN=0.0):
            cfn = self._check(fn, (x,), 1, 1, ref=ref)
        torch.manual_seed(0)
        self.assertTrue(torch.equal(cfn(x)[0], ref[0]))
        rec = next(r for r in fusion.shadow_log if r.realizer != "inductor")
        self.assertEqual(rec.rng, 1)
        self.assertTrue(
            any(m.startswith(("split:", "blocked:")) for m in rec.moves), rec.moves
        )

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_rand_over_a_dense_tile_keeps_inductor_stream(self):
        # the weird catalog's Q_fp8_tensorwise_sr: a tensorwise scale (a
        # two-stage amax) and a stochastic-rounding cast drawing one random
        # per element. Inductor's cast kernel is 1-D and draws four values per
        # Philox round (rand4x); the tree fuses the second amax stage with the
        # cast as a 3-D tile, where TritonOverrides.rand falls back to one
        # value per round (77 vs 51 us for the fused kernel at 4096 x 4096).
        # The cast's offsets over the tile are one contiguous run, so the tree
        # draws rand4x over the flattened tile: the same stream, and the
        # output is bitwise the flag-off compile's
        def fn(x):
            amax = x.abs().amax()
            s = 448.0 / amax.clamp(min=1e-12)
            q = x * s
            ulp = torch.exp2(torch.floor(torch.log2(q.abs().clamp(min=2.0**-9))) - 3)
            r = torch.rand_like(q)
            return (q + (r - 0.5) * ulp).to(torch.float8_e4m3fn), s

        x = torch.randn(1024, 1024, device=GPU_TYPE)
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            torch.manual_seed(0)
            ref, off_codes = run_and_get_code(torch.compile(fn), x)
        self.assertIn("rand4x(", "\n".join(off_codes))
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        torch.manual_seed(0)
        out, codes = run_and_get_code(torch.compile(fn), x)
        fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
        self.assertTrue(fused, [(r.status, r.why) for r in fusion.shadow_log])
        src = "\n".join(codes)
        self.assertIn("rand4x(", src)
        self.assertNotIn("tl.rand(", src)
        self.assertTrue(torch.equal(out[0].view(torch.uint8), ref[0].view(torch.uint8)))
        self.assertEqual(out[1], ref[1])

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_rand_over_strided_rows_with_the_lane_mid_tile_keeps_inductor_stream(self):
        # the core set's pointwise_350819a7c609: two dropout masks over
        # [16, 128, 768] and the first row of each batch selected out. The
        # tree holds the 128 rows as r0 and splits the contiguous 768 over x
        # programs, so the tile is (y, x, r0) with the stride-1 dim in the
        # middle and x a grid block; TritonOverrides.rand there drew one
        # value per Philox round, twice the issue of Inductor's 1-D rand4x
        # kernel (15.0 vs 6.3 + 1.2 us). The row draw takes its bases at run
        # time (the row's least offset, the program offset included) and the
        # [rows, lane] draw is permuted into the tile, so the stream is
        # Inductor's and the outputs are bitwise the flag-off compile's
        def fn(a, b):
            m1 = torch.rand_like(a) > 0.1
            m2 = torch.rand_like(a) > 0.10009765625
            y = (
                m1.to(a.dtype)
                * (a + m2.to(a.dtype) * b.view(16, 128, 768).to(a.dtype) * (1 / 0.9))
                * (1 / 0.9)
            )
            return m1, m2, y.to(torch.bfloat16), y[:, 0, :].to(torch.bfloat16)

        a = torch.randn(16, 128, 768, device=GPU_TYPE)
        b = torch.randn(2048, 768, device=GPU_TYPE, dtype=torch.bfloat16)
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            torch.manual_seed(0)
            ref, off_codes = run_and_get_code(torch.compile(fn), a, b)
        self.assertIn("rand4x(", "\n".join(off_codes))
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        torch.manual_seed(0)
        out, codes = run_and_get_code(torch.compile(fn), a, b)
        fused = [r for r in fusion.shadow_log if r.status == "tree_fused"]
        self.assertTrue(fused, [(r.status, r.why) for r in fusion.shadow_log])
        src = "\n".join(codes)
        self.assertEqual(len(re.findall(r"def triton_\w+\(", src)), 1)
        self.assertIn("rand4x_rows(", src)
        self.assertIn("tl.permute(", src)
        self.assertNotIn("tl.rand(", src)
        for o, r in zip(out, ref):
            self.assertTrue(
                torch.equal(
                    o.contiguous().view(torch.uint8), r.contiguous().view(torch.uint8)
                )
            )

    def test_rand4x_rows_is_the_four_per_round_stream_at_any_lane(self):
        # rand4x_rows / randn4x_rows against Inductor's rand4x over one flat
        # block covering the same offsets: rows from any base, lane blocks of
        # 1 and 2 (the per-element path), of 16 (the joined path), and bases
        # beyond the int32 sign (the uint32 counter the helpers take)
        import triton
        import triton.language as tl

        from torch._inductor.runtime import triton_helpers

        @triton.jit
        def rows_kernel(
            bases_ptr,
            out_ptr,
            seed,
            ROWS: tl.constexpr,
            LANE: tl.constexpr,
            NORMAL: tl.constexpr,
        ):
            bases = tl.load(bases_ptr + tl.arange(0, ROWS))[:, None]
            if NORMAL:
                r = triton_helpers.randn4x_rows(seed, bases, LANE)
            else:
                r = triton_helpers.rand4x_rows(seed, bases, LANE)
            tl.store(
                out_ptr
                + tl.arange(0, ROWS)[:, None] * LANE
                + tl.arange(0, LANE)[None, :],
                r,
            )

        @triton.jit
        def flat_kernel(out_ptr, seed, base, BLOCK: tl.constexpr, NORMAL: tl.constexpr):
            offsets = base + tl.arange(0, BLOCK)
            if NORMAL:
                r = triton_helpers.randn4x(seed, offsets.to(tl.uint32), BLOCK)
            else:
                r = triton_helpers.rand4x(seed, offsets.to(tl.uint32), BLOCK)
            tl.store(out_ptr + tl.arange(0, BLOCK), r)

        seed = 1234567
        for normal in (False, True):
            for base0, lane, step in (
                (0, 16, 64),
                (8, 2, 6),
                (0, 1, 3),
                (2**31 - 8, 16, 64),
                (2**31 - 6, 2, 2),
            ):
                rows = 4
                bases = torch.tensor(
                    [base0 + i * step for i in range(rows)],
                    dtype=torch.int64,
                    device=GPU_TYPE,
                )
                out = torch.empty(rows, lane, device=GPU_TYPE)
                rows_kernel[(1,)](
                    bases.to(torch.int32),
                    out,
                    seed,
                    ROWS=rows,
                    LANE=lane,
                    NORMAL=normal,
                )
                flat = torch.empty(256, device=GPU_TYPE)
                first = (base0 // 4) * 4
                flat_kernel[(1,)](flat, seed, first, BLOCK=256, NORMAL=normal)
                want = torch.stack(
                    [flat[b - first : b - first + lane] for b in bases.tolist()]
                )
                self.assertTrue(
                    torch.equal(out.view(torch.int32), want.view(torch.int32)),
                    (normal, base0, lane, step, (out - want).abs().max().item()),
                )

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_scan_fused_with_consumer(self):
        # the tree fuses a scan with the pointwise reading its output at the
        # same lane (the legality admission of a write along the reduced
        # atom is load-bearing here, not Inductor's node set); the scan text
        # is the same tl.associative_scan, so the output is bitwise the
        # flag-off compile's
        def f(x):
            y = x.cumsum(1)
            return y * 2 + 1

        x = torch.randn(64, 512, device=GPU_TYPE)
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref = torch.compile(f)(x)
        torch._dynamo.reset()
        cfn = self._check(f, (x,), 1, 1, ref=ref)
        self.assertTrue(torch.equal(cfn(x), ref))
        rec = next(r for r in fusion.shadow_log if r.status != "fallback")
        self.assertIn("scan sum(", rec.program.text())

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_scan_shift_consumer_not_fused(self):
        # the shift reads the scan's output at another lane along the
        # scanned atom: legality declines the pair by name (the post-pass
        # logs a rejection, not a shadow record; assertLogs also fails when
        # the pair is never tried), two kernels, numerics equal
        def f(x):
            y = x.cumsum(1)
            return y[:, 1:] - y[:, :-1]

        x = torch.randn(64, 512, device=GPU_TYPE)
        with self.assertLogs(fusion.log, level="DEBUG") as cm:
            self._check(f, (x,), 2, 2)
        msgs = [r.getMessage() for r in cm.records if "rejected" in r.getMessage()]
        want = "op1 reads buf0 along op0's scanned atom l1 at another lane"
        self.assertTrue(any(want in m for m in msgs), msgs)

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_welford_looped(self):
        def f(x, w):
            mean = x.mean(-1, keepdim=True)
            var = x.var(-1, keepdim=True, unbiased=False)
            return (x - mean) * torch.rsqrt(var + 1e-5) * w

        x, w = (
            torch.randn(512, 6144, device=GPU_TYPE),
            torch.randn(6144, device=GPU_TYPE),
        )
        self._check(f, (x, w), 1, 1)

    def test_welford_across_tile_and_loop(self):
        # the ideal agent's N_layernorm_block_amax: layernorm stats (mean and
        # var: a welford) + block amax over 4096x4096 fp32, G=32. The fused
        # kernel loops the columns under a tile of rows, so the welford
        # reduces a tile dim and a loop dim at once: one running triple per
        # lane folded across the loop and combined once after it
        # (TritonKernel's _welford_loop). Taken at the measured constants
        # (MIXORDER_FP_PLAN.md 3h); the planner's own kernel is 46 us
        # against Inductor's two at 72 (NESTED_RETIRE.md section 2).
        def fn(x, G=32):
            B, D = x.shape
            mean = x.mean(dim=-1, keepdim=True)
            var = x.var(dim=-1, keepdim=True, correction=0)
            y = (x - mean) / torch.sqrt(var + 1e-6)
            return y.view(B, D // G, G).abs().amax(dim=-1)

        x = torch.randn(4096, 4096, device=GPU_TYPE)
        with inductor_config.patch({"triton.nested_reduction": False}):
            self._check(fn, (x,), 1, 1, tol=dict(rtol=1e-3, atol=1e-2))

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    @parametrize("cols", [512, 5408])
    def test_shared_reduction_one_carry(self, cols):
        # values and indices of torch.max are two scheduler nodes over one
        # reduction: record-time CSE merges their values, so the reduction
        # cache gives them one carry, as Inductor's reduction_cache does
        def f(x):
            return torch.max(x, -1)

        cfn = self._check(f, (torch.randn(64, cols, device=GPU_TYPE),), 1, 1)
        _, (code,) = run_and_get_code(cfn, torch.randn(64, cols, device=GPU_TYPE))
        self.assertEqual(code.count("maximum_with_index("), 0 if cols == 512 else 1)
        self.assertEqual(code.count("max_with_index("), 1)

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_hoisted_load_mask_before_loop(self):
        # a conjunction of root masks first wanted inside the reduction loop
        # is placed ahead of the loop, where the hoisted row-stat loads use it
        def f(scores, bias_qkh, mx, s, gp):
            bias = (
                bias_qkh.permute(2, 0, 1)[None]
                .expand(2, 8, 512, 1024)
                .reshape(16, 512, 1024)
            )
            e = torch.exp(scores + bias - mx) / s
            return e, (gp * e).sum(-1, keepdim=True)

        d = GPU_TYPE
        args = (
            torch.randn(16, 512, 1024, device=d),
            torch.randn(512, 1024, 8, device=d),
            torch.randn(16, 512, 1, device=d),
            torch.rand(16, 512, 1, device=d) + 1,
            torch.randn(16, 512, 1024, device=d),
        )
        self._check(f, args, 1, 1, tol=dict(rtol=1e-3, atol=1e-2))

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_welford_persistent(self):
        def f(x):
            return torch.var_mean(x, -1)

        self._check(f, (torch.randn(1000, 512, device=GPU_TYPE),), 1, 1)

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    @parametrize("cols", [512, 5408])
    def test_argreduce_ties_and_nan(self, cols):
        def f(x):
            values, indices = torch.max(x, -1)
            return x.argmax(-1), x.argmin(-1), values, indices, torch.min(x, -1).values

        x = torch.randn(64, cols, device=GPU_TYPE)
        x[3, cols // 2] = float("nan")
        x[5].fill_(2.0)
        x[7, cols - 1] = x[7].amax() + 1
        x[8].fill_(float("inf"))
        self._check(f, (x,), 1, 1, tol=dict(rtol=0, atol=0))

    @inductor_config.patch(
        {"triton.schedule_tree_mode": "take_all", "triton.scalar_accumulators": False}
    )
    def test_online_softmax_looped(self):
        def f(x):
            return torch.log_softmax(x, -1)

        self._check(f, (torch.randn(64, 8192, device=GPU_TYPE),), 1, 1)

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_online_softmax_scalar_accumulators(self):
        # Inductor's per-step carry (use_scalar_accumulators): the chunk is
        # reduced in the body, the sum beside it takes the same path
        def f(x):
            return torch.log_softmax(x, -1), x.sum(-1)

        self._check(f, (torch.randn(64, 8192, device=GPU_TYPE),), 1, 1)

    def test_seq_and_tile_reduce(self):
        # one member reduces a2 (tile) under the a1 loop, the other reduces a1
        # and a2: the a1 accumulator must not span the a2 axis, or the lanes
        # past a2's extent carry garbage into a broadcast store
        def f(t):
            return t.sum(2), t.sum((1, 2))

        t = torch.randn(1000, 128, 169, device=GPU_TYPE)
        # the emitted accumulator is this test's, not the decision: forced
        with mock.patch.multiple(cost, GUARDS=(), MARGIN=0.0):
            self._check(f, (t,), 1, 1, tol=dict(rtol=1e-3, atol=1e-1))

    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_post_pass_rejects_intermediate_dependency(self):
        # a and a*c share buf0 and have the same group, but a*c depends on a
        # through the matmul: fusing them would put the matmul both before
        # and after the kernel
        def f(x, w):
            a = torch.sin(x)
            c = torch.cos(a @ w)
            return a * c

        args = (
            torch.randn(256, 256, device=GPU_TYPE),
            torch.randn(256, 256, device=GPU_TYPE),
        )
        out = torch.compile(f, fullgraph=True)(*args)
        self.assertEqual(out, f(*args), rtol=1e-3, atol=1e-2)

    @inductor_config.patch({"triton.schedule_tree_mode": "additive"})
    def test_post_pass_declined_pair_is_recorded(self):
        # a row statistic applied to its row, the result gathered along the
        # row through a tensor index, so the pair is not fused, and the reason
        # is in the arbiter's records (it was only in the debug log). The pad
        # this test held is proven on its mask's columns now
        # (test_pad_past_the_row_is_read_under_its_mask)
        import json

        def f(x, y, idx):
            g = x - torch.exp(y) * x.sum(1, keepdim=True)
            return g[:, idx] * 2, g

        args = (
            torch.randn(2048, 1027, device=GPU_TYPE),
            torch.randn(2048, 1027, device=GPU_TYPE),
            torch.randint(0, 1027, (1030,), device=GPU_TYPE),
        )
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "arbiter.jsonl")
            with inductor_config.patch({"triton.schedule_tree_arbiter_log": path}):
                out = torch.compile(f, fullgraph=True)(*args)
            self.assertTrue(os.path.exists(path), "no arbiter record written")
            with open(path) as fh:
                recs = [json.loads(ln) for ln in fh]
        self.assertEqual(out, f(*args), rtol=1e-3, atol=1e-2)
        declined = [r for r in recs if r.get("disposition") == "declined"]
        self.assertEqual([r["name"] for r in declined], ["op0_op1 + op2"])
        self.assertEqual(declined[0]["kind"], "disposition")
        self.assertIn("gathered index", declined[0]["why"])
        # no candidate got a yes, so none is recorded as dropped after one
        self.assertEqual([r for r in recs if r.get("disposition") == "dropped"], [])

    @inductor_config.patch({"triton.schedule_tree_mode": "additive"})
    def test_post_pass_dropped_candidate_is_recorded(self):
        # sum_42c689cc9c14's shape: an output and its column sum, which
        # Inductor's lowering splits. The decision says yes to the split
        # candidate at the node form's price, the node form is refused and the
        # wrapper form does not pay: each step is a "dropped" record of its
        # own with the text uncut (the pair's one "declined" line joins every
        # why and is cut). Control: the declined pair of the test above
        import json

        from torch._inductor.schedule_tree import cost

        def f(x):
            y = torch.sin(x)
            return y, y.sum(0)

        x = torch.randn(8192, 768, device=GPU_TYPE, dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "arbiter.jsonl")
            log = inductor_config.patch({"triton.schedule_tree_arbiter_log": path})
            # the refused node form is the route recorded: its one starved
            # cell alone (test_starved_static_list_lists_larger_reduce_blocks)
            with log, mock.patch.object(cost, "less_starved_cells", lambda *a: []):
                out = torch.compile(f, fullgraph=True)(x)
            self.assertTrue(os.path.exists(path), "no arbiter record written")
            with open(path) as fh:
                recs = [json.loads(ln) for ln in fh]
        self.assertEqual(out, f(x), rtol=1e-2, atol=1e-1)
        dropped = [r for r in recs if r.get("disposition") == "dropped"]
        steps = [(r["step"], r["form"], r["priced"], r["ended"]) for r in dropped]
        node_step = ("node form", "node", "node", False)
        price_step = ("wrapper form price", "wrapper", "node", True)
        self.assertEqual(steps, [node_step, price_step], recs)
        for r in dropped:
            self.assertEqual(r["kind"], "disposition")
            self.assertIn("(split ", r["name"])
            self.assertEqual(r["members"], ["op0", "op1"])
            self.assertEqual(r["bases"], 3)
            self.assertEqual(r["why"], r["text"][:600])
        self.assertEqual(dropped[1]["why_kind"], "policy")
        self.assertIn("under the margin", dropped[1]["text"])
        declined = [r for r in recs if r.get("disposition") == "declined"]
        self.assertIn("op0 + op1", [r["name"] for r in declined])

    @inductor_config.patch({"triton.schedule_tree_mode": "additive"})
    def test_starved_static_list_lists_larger_reduce_blocks(self):
        # sum_42c689cc9c14's shape again. The fuse of the output into the
        # split column sum rides Inductor's static list, one cell
        # (XBLOCK 64, R0_BLOCK 8 at 4 warps) that the latency term prices as
        # starved, and the latency guard refused the form on it. The take now
        # lists, behind that cell and at its XBLOCK and warps, the smallest
        # reduce block the term stops pricing as starved and the block
        # covering the reduce extent: the form is priced on what it
        # launches, taken, and the tuner times all three. Controls: without
        # the cells the form is refused as before, a side priced as Inductor
        # emits it alone gets none, and neither does Inductor's one pick
        # under deterministic mode
        from torch._inductor.schedule_tree import cost

        def f(x):
            y = torch.sin(x)
            return y, y.sum(0)

        x = torch.randn(8192, 768, device=GPU_TYPE, dtype=torch.bfloat16)
        wide = torch.sin(x.float())
        dev = cost.device_constants(x.device)
        real_cells = cost.less_starved_cells
        seen = []

        def cells(facts, costs):
            seen.append((facts, list(costs), real_cells(facts, costs)))
            return seen[-1][2]

        def lists(cells, **patch):
            torch._dynamo.reset()
            fusion.shadow_log.clear()
            del seen[:]
            with (
                inductor_config.patch({"force_disable_caches": True, **patch}),
                mock.patch.object(cost, "less_starved_cells", cells),
            ):
                out, codes = run_and_get_code(torch.compile(f, fullgraph=True), x)
            # the fused sum reads sin before its bf16 store rounds it, where
            # eager sums the rounded values: the fp32 sum rounded once
            self.assertEqual(out[0], torch.sin(x))
            self.assertEqual(out[1].float(), wide.sum(0), atol=0.5, rtol=1e-2)
            recs = {
                r.kernel_name: r for r in fusion.shadow_log if r.status == "tree_fused"
            }
            pat = r"configs=(\[.*?\]),\n[^@]*@triton\.jit\ndef (\w+)\("
            heads = re.findall(pat, "\n".join(codes), re.DOTALL)
            return recs, {n: ast.literal_eval(c) for c, n in heads if n in recs}

        recs, emitted = lists(cells)
        self.assertEqual(
            len(emitted), 1, [(r.status, r.why) for r in fusion.shadow_log]
        )
        (name, listed), rec = next(iter(emitted.items())), next(iter(recs.values()))
        facts, costs, added = next(t for t in seen if t[2] and len(t[0].members) == 2)
        self.assertEqual(listed, [k.config for k in costs + added])
        self.assertEqual(rec.fingerprint["launch_configs"], listed)
        self.assertEqual([m["config"] for m in rec.model], listed)
        first = listed[0]
        self.assertEqual(len(costs), 1)
        self.assertGreater(cost.starvation(costs[0], dev), 1)
        self.assertIn("latency", " ".join(cost.guards(costs[0], dev)))
        blocks = [c["R0_BLOCK"] for c in listed]
        self.assertEqual(listed, [{**first, "R0_BLOCK": b} for b in blocks])
        self.assertEqual(len(blocks), 3)
        self.assertEqual(blocks, sorted(blocks))
        # the first added cell is the smallest block that is not starved, the
        # last covers the reduce extent
        self.assertEqual(cost.starvation(added[0], dev), 1)
        at_half = cost.cost_at(facts, {**first, "R0_BLOCK": blocks[1] // 2})
        self.assertGreater(cost.starvation(at_half, dev), 1)
        self.assertEqual(blocks[-1], facts.extents["r0_"])
        self.assertEqual([cost.guards(k, dev) for k in added], [[], []])
        alone = [t for t in seen if t[0].real.alone and "R0_BLOCK" in t[1][0].config]
        self.assertTrue(alone and all(cost.starvation(t[1][0], dev) > 1 for t in alone))
        self.assertEqual([t[2] for t in alone], [[]] * len(alone))

        recs, emitted = lists(lambda *a: [])
        self.assertEqual((recs, emitted), ({}, {}))
        recs, emitted = lists(cells, deterministic=True)
        self.assertEqual((recs, emitted), ({}, {}))
        self.assertEqual([t[2] for t in seen if t[2]], [])

    @inductor_config.patch(
        {
            "triton.schedule_tree_mode": "additive",
            "triton.cooperative_reductions": False,
        }
    )
    def test_post_pass_skipped_node_is_recorded(self):
        # Inductor's mix-order node beside the finalize of its split column
        # sum. With the node closed to the post-pass (the order before it was
        # opened) it is a node type the post-pass does not plan: the pair is
        # never tried and the skipped node is in the arbiter's records with
        # its type and the partner. Opened, the pair is tried and declined (a
        # partial never fuses with its own finalize) and the node that ships
        # as Inductor made it is a "baseline preserved" record. Control: with
        # Inductor's mix-order pass off there is no such node and no record
        import json

        def f(x):
            return x.sum(dim=-1), x.sum(dim=0)

        x = torch.randn(32768, 768, device=GPU_TYPE)
        found = {}
        for mix_order, opened in ((True, True), (True, False), (False, True)):
            torch._dynamo.reset()
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "arbiter.jsonl")
                flags = {
                    "triton.schedule_tree_arbiter_log": path,
                    "triton.mix_order_reduction": mix_order,
                }
                is_open = mock.patch.object(fusion, "OPEN_STOCK_PAIR", opened)
                with inductor_config.patch(flags), is_open:
                    out = torch.compile(f, fullgraph=True)(x)
                recs = []
                if os.path.exists(path):
                    with open(path) as fh:
                        recs = [json.loads(ln) for ln in fh]
            self.assertEqual(out, f(x), rtol=1e-3, atol=1e-2)
            kept = ("skipped", "baseline preserved")
            found[mix_order, opened] = [r for r in recs if r.get("disposition") in kept]
        self.assertEqual(found[False, True], [])
        self.assertEqual(len(found[True, False]), 1, found[True, False])
        rec = found[True, False][0]
        self.assertEqual(rec["kind"], "disposition")
        self.assertEqual(rec["disposition"], "skipped")
        self.assertEqual(rec["node_type"], "FusedMixOrderReductions")
        self.assertEqual(rec["why"], "node type FusedMixOrderReductions")
        ops = rec["name"].split("_")
        self.assertEqual(len(ops), 2, rec["name"])
        self.assertRegex(rec["partner"], r"^op\d+$")
        self.assertNotIn(rec["partner"], ops)
        self.assertEqual(len(found[True, True]), 1, found[True, True])
        preserved = found[True, True][0]
        self.assertEqual(preserved["disposition"], "baseline preserved")
        self.assertEqual(preserved["node_type"], "FusedMixOrderReductions")
        self.assertEqual(preserved["name"], rec["name"])
        self.assertEqual(preserved["partners"], [rec["partner"]])
        self.assertEqual(preserved["why"], "passing tree forms: 0")

    def _mix_order_node_arms(self, f, step, forced_decline=False):
        """`step(fn)` runs `f` or its compiled form. Compiled with Inductor's
        mix-order node open to the post-pass and closed: per arm the last
        graph's wrapper code, the kernel count, the shadow records and the
        arbiter's dispositions. `forced_decline`: every plan the post-pass
        lowers is refused."""
        import json

        ref = step(f)
        refused = (None, fusion.Decline("forced", "policy"))
        arms = {}
        for opened in (True, False):
            torch._dynamo.reset()
            metrics.reset()
            start = len(fusion.shadow_log)
            with contextlib.ExitStack() as stack:
                d = stack.enter_context(tempfile.TemporaryDirectory())
                path = os.path.join(d, "arbiter.jsonl")
                flags = {"triton.schedule_tree_arbiter_log": path}
                stack.enter_context(inductor_config.patch(flags))
                is_open = mock.patch.object(fusion, "OPEN_STOCK_PAIR", opened)
                stack.enter_context(is_open)
                if forced_decline:
                    seam = mock.patch.object(fusion, "plan_or_decline")
                    stack.enter_context(seam).return_value = refused
                out, codes = run_and_get_code(step, torch.compile(f, fullgraph=True))
                recs = []
                if os.path.exists(path):
                    with open(path) as fh:
                        recs = [json.loads(ln) for ln in fh]
            for o, r in zip(out, ref):
                tol = 2e-2 * float(r.abs().max())
                self.assertEqual(o.float(), r.float(), rtol=2e-2, atol=tol)
            code = [ln for ln in codes[-1].split("\n") if not ln.startswith("# AOT ID")]
            arms[opened] = types.SimpleNamespace(
                code="\n".join(code),
                kernels=metrics.generated_kernel_count,
                fused=[
                    r for r in fusion.shadow_log[start:] if r.status == "tree_fused"
                ],
                recs=[r for r in recs if r.get("kind") == "disposition"],
            )
        return arms

    def _swish_norm_backward(self, rows, forced_decline=False):
        """`_mix_order_node_arms` of the forward and backward of
        silu(layer_norm(x)) over rows x 256 bf16."""
        torch.manual_seed(0)
        leaves = [
            torch.randn(rows, 256, device=GPU_TYPE, dtype=torch.bfloat16),
            torch.randn(256, device=GPU_TYPE, dtype=torch.bfloat16),
            torch.randn(256, device=GPU_TYPE, dtype=torch.bfloat16),
        ]
        for t in leaves:
            t.requires_grad_(True)
        dy = torch.randn(rows, 256, device=GPU_TYPE, dtype=torch.bfloat16)

        def f(x, w, b):
            return F.silu(F.layer_norm(x, (256,), w, b))

        def step(fn):
            return torch.autograd.grad(fn(*leaves), leaves, dy)

        return self._mix_order_node_arms(f, step, forced_decline)

    def _assert_mix_order_node_opened(self, arms, rows):
        new, old = arms[True], arms[False]
        h = f"empty_strided_cuda(({rows}, 256), (256, 1), torch.float32)"
        self.assertIn(h, old.code)
        self.assertNotIn(h, new.code)
        self.assertEqual(old.fused, [])
        self.assertEqual(len(new.fused), 1, new.fused)
        self.assertEqual(len(new.fused[0].nodes), 7)
        self.assertIn("sides", new.fused[0].estimate)
        self.assertIn(" in 2 kernels [", new.fused[0].estimate)
        self.assertEqual(new.kernels, old.kernels - 1)
        kinds = [r["disposition"] for r in new.recs]
        self.assertNotIn("skipped", kinds)
        self.assertNotIn("baseline preserved", kinds)
        self.assertIn("skipped", [r["disposition"] for r in old.recs])

    @inductor_config.patch({"triton.schedule_tree_mode": "additive"})
    def test_post_pass_opens_mix_order_node(self):
        # y = silu(layer_norm(x) * w + b) backward. Inductor's fuser makes the
        # mix-order pair (the row side with both column sums) first and its
        # join rule keeps the pointwise producer h out (h feeds both sides),
        # so h is a kernel of its own that stores rows x 256 fp32. The
        # post-pass opens the node: h, the row side and both column sums are
        # one kernel priced against [the pair as the planner emits it, h], and
        # h has no buffer. Control: the node closed, where h is stored.
        # Inductor's pass fuses h into neither side, so its chunk for the pair
        # is not handed to the larger kernel: at that chunk the looped form
        # stores h and reads it back
        real, chunks = fusion.stock_mix_order_chunk, []

        def spy(a, b):
            chunks.append((type(a).__name__, type(b).__name__, real(a, b)))
            return chunks[-1][2]

        with mock.patch.object(fusion, "stock_mix_order_chunk", spy):
            arms = self._swish_norm_backward(32768)
        self._assert_mix_order_node_opened(arms, 32768)
        opened = [c for *sides, c in chunks if "FusedMixOrderReductions" in sides]
        self.assertTrue(opened)
        self.assertEqual(set(opened), {None})

    @inductor_config.patch({"triton.schedule_tree_mode": "additive"})
    def test_post_pass_opened_mix_order_node_keeps_inductor_chunk(self):
        # layer_norm backward of a broadcast dy: g.sum(-1) is a row sum only
        # the row side reads, left a kernel of its own beside the mix-order
        # node. Inductor's pass would fuse the pair with that sum inside the
        # row side, so the larger kernel keeps that pass's rows per program
        rows = 262144
        s = torch.randn((), device=GPU_TYPE, dtype=torch.bfloat16)
        w = torch.randn(256, device=GPU_TYPE)
        x = torch.randn(rows, 256, device=GPU_TYPE, dtype=torch.bfloat16)
        mean = torch.randn(rows, 1, device=GPU_TYPE)
        rstd = torch.rand(rows, 1, device=GPU_TYPE) + 0.5

        def f(s, w, x, mean, rstd):
            dy = s.float().expand(rows, 256)
            g = dy * w
            xhat = (x.float() - mean) * rstd
            inner = (g * xhat).sum(-1, keepdim=True)
            dx = rstd / 256 * (256 * g - g.sum(-1, keepdim=True) - xhat * inner)
            return dx.to(torch.bfloat16), (dy * xhat).sum(0)

        real, chunks = fusion.stock_mix_order_chunk, []

        def spy(a, b):
            chunks.append((type(a).__name__, type(b).__name__, real(a, b)))
            return chunks[-1][2]

        with mock.patch.object(fusion, "stock_mix_order_chunk", spy):
            arms = self._mix_order_node_arms(f, lambda fn: fn(s, w, x, mean, rstd))
        new, old = arms[True], arms[False]
        chunk = fusion.split_chunk(rows, x.device)
        self.assertGreater(chunk, fusion.CHUNKS[0])
        opened = [c for *sides, c in chunks if "FusedMixOrderReductions" in sides]
        self.assertEqual(set(opened), {chunk})
        self.assertEqual(old.fused, [])
        self.assertEqual(len(new.fused), 1, new.fused)
        self.assertEqual(len(new.fused[0].nodes), 4)
        self.assertIn(f"(chunked {chunk})", new.fused[0].estimate)
        row_sum = f"empty_strided_cuda(({rows}, 1)"
        self.assertIn(row_sum, old.code)
        self.assertNotIn(row_sum, new.code)

    @inductor_config.patch({"triton.schedule_tree_mode": "additive"})
    def test_post_pass_opens_mix_order_node_wrapper_form(self):
        # 32771 rows: no chunk divides them, so the kernel cannot be a node
        # with finalize kernels and ships in the wrapper form (the wrapper
        # sums the partials). The decision is forced, so the test does not
        # depend on the price of that form at this size
        env = {"ST_FUSION_DECISION_BYPASS": "1", "ST_FUSION_DECISION_PREFER": "chunked"}
        with mock.patch.dict(os.environ, env):
            arms = self._swish_norm_backward(32771)
        self._assert_mix_order_node_opened(arms, 32771)
        dropped = [r for r in arms[True].recs if r["disposition"] == "dropped"]
        self.assertIn("node form", [r["step"] for r in dropped], arms[True].recs)

    @inductor_config.patch({"triton.schedule_tree_mode": "additive"})
    def test_post_pass_opens_mix_order_node_producer_read_outside(self):
        # h is also an output: the kernel computes it once, stores it for the
        # outside reader and sums it by row and by column, where Inductor's
        # pair read back the h its own kernel stored
        x = torch.randn(32768, 256, device=GPU_TYPE)

        def f(x):
            h = torch.sin(x)
            return h, h.sum(-1), h.sum(0)

        arms = self._mix_order_node_arms(f, lambda fn: fn(x))
        new, old = arms[True], arms[False]
        h = "empty_strided_cuda((32768, 256), (256, 1), torch.float32)"
        self.assertIn("triton_poi_fused_sin_0.run(", old.code)
        self.assertNotIn("triton_poi_fused_sin_0.run(", new.code)
        self.assertIn(h, new.code)
        self.assertEqual(old.fused, [])
        self.assertEqual(len(new.fused), 1, new.fused)
        self.assertEqual(len(new.fused[0].nodes), 3)

    @inductor_config.patch({"triton.schedule_tree_mode": "additive"})
    def test_post_pass_declined_mix_order_node_ships_as_inductor_made_it(self):
        # the same pair with every lowered plan refused: the attempt cancels
        # the column sums' lowering splits, re-splits them for the node form,
        # and is dropped after the decision said yes. The node then ships exactly
        # as with the post-pass closed to it (the same wrapper and kernels),
        # recorded as preserved with the forms the decision had said yes to
        arms = self._swish_norm_backward(32768, forced_decline=True)
        new, old = arms[True], arms[False]
        self.assertEqual(new.code, old.code)
        self.assertEqual(new.kernels, old.kernels)
        self.assertEqual(new.fused, [])
        dropped = [r for r in new.recs if r["disposition"] == "dropped"]
        self.assertIn("node form", [r["step"] for r in dropped], new.recs)
        kept = [r for r in new.recs if r["disposition"] == "baseline preserved"]
        self.assertEqual(len(kept), 1, new.recs)
        self.assertEqual(kept[0]["node_type"], "FusedMixOrderReductions")
        passing = int(kept[0]["why"].removeprefix("passing tree forms: "))
        self.assertGreaterEqual(passing, 1)
        self.assertEqual([r for r in old.recs if r["disposition"] == "dropped"], [])

    @inductor_config.patch(
        {
            "triton.schedule_tree_mode": "replace",
            "triton.mix_order_reduction": True,
            "triton.cooperative_reductions": False,
        }
    )
    def test_replace_skips_ops_removed_by_mix_order_reduction(self):
        # the mix-order kernel folds the column sum's second stage into its
        # wrapper epilogue and marks that op removed; the tree must not emit it
        def f(x):
            return x.sum(dim=-1), x.sum(dim=0)

        x = torch.randn(32768, 768, device=GPU_TYPE)
        out = torch.compile(f, fullgraph=True)(x)
        self._close(out, f(x), dict(rtol=1e-3, atol=1e-2))

    @inductor_config.patch(
        {
            "triton.schedule_tree_mode": "replace",
            "triton.cooperative_reductions": True,
        }
    )
    def test_replace_declines_to_inductor_codegen(self):
        # an Inductor-grouped node the parity realization does not emit (a
        # cooperative reduction) goes to Inductor's codegen, never to the
        # tree's own realizer
        def f(x):
            return x.sum(-1)

        x = torch.randn(4, 1 << 20, device=GPU_TYPE)
        fusion.shadow_log.clear()
        out, codes = run_and_get_code(torch.compile(f, fullgraph=True), x)
        self.assertEqual(out, f(x), rtol=1e-3, atol=1e-2)
        self.assertEqual([r.status for r in fusion.shadow_log], ["fallback"])
        self.assertIn("cooperative", fusion.shadow_log[0].why)
        self.assertTrue(any("cooperative_reduction(" in c for c in codes), codes)
        self.assertFalse(any("schedule_tree(" in c for c in codes))

    @inductor_config.patch({"triton.schedule_tree_mode": "replace"})
    def test_two_reduce_atoms_one_loop(self):
        # w[p1] keeps the reduction ranges [32, 169]: two reduce atoms in one
        # r0_ dim, which must be a single flattened loop (the demucs #003 and
        # squeezenet #001 kernels of the sweep)
        def f(t, w):
            return (t * w[None, :, None]).sum((1, 2))

        t = torch.randn(1000, 32, 169, device=GPU_TYPE)
        w = torch.randn(32, device=GPU_TYPE)
        fusion.shadow_log.clear()
        out, codes = run_and_get_code(torch.compile(f, fullgraph=True), t, w)
        self.assertEqual(out, f(t, w), rtol=1e-3, atol=1e-1)
        self.assertEqual([r.realizer for r in fusion.shadow_log], ["inductor"])
        self.assertEqual(sum(c.count("for r0_offset") for c in codes), 1, codes)

    @inductor_config.patch({"triton.schedule_tree_mode": "replace"})
    def test_same_reduction_in_two_members(self):
        # two ops compute the same looped sum: the second hits the reduction
        # cache and must continue after the loop, where the result lives
        def f(x):
            return x.float().sum(0), x.to(torch.float32).sum(0) + 1

        x = torch.randn(4096, 384, device=GPU_TYPE, dtype=torch.bfloat16)
        fusion.shadow_log.clear()
        out = torch.compile(f, fullgraph=True)(x)
        self._close(out, f(x), dict(rtol=1e-3, atol=1e-1))
        self.assertTrue(all(r.realizer == "inductor" for r in fusion.shadow_log))

    @inductor_config.patch({"triton.schedule_tree_mode": "replace"})
    def test_masked_load_under_loop_not_hoisted(self):
        # the per-channel scale is read under the cat's predicate c >= 60,
        # computed in the reduction loop: loop-invariant address, but the
        # load must stay in the loop (Inductor never lifts a tmp-masked load)
        def f(a, b, s, t):
            c = torch.cat([a, b * s[None, :, None, None] + t[None, :, None, None]], 1)
            return c, c.float().mean((2, 3))

        a = torch.randn(4, 60, 40, 40, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(4, 60, 40, 40, device=GPU_TYPE, dtype=torch.bfloat16)
        s = torch.randn(60, device=GPU_TYPE, dtype=torch.bfloat16)
        t = torch.randn(60, device=GPU_TYPE, dtype=torch.bfloat16)
        fusion.shadow_log.clear()
        out = torch.compile(f, fullgraph=True)(a, b, s, t)
        self._close(out, f(a, b, s, t), dict(rtol=1e-2, atol=1e-1))
        self.assertTrue(all(r.realizer == "inductor" for r in fusion.shadow_log))

    @inductor_config.patch({"triton.schedule_tree_mode": "replace"})
    def test_view_reader_of_scattered_base_declines(self):
        # review probe A on a real graph: d reads the cat view buf0 (the row
        # sum, realized into the cat buffer: a pointwise cat input would be
        # folded into one buffer instead) under its own name while the
        # index_put scatters into the cat base. Inductor never fuses the pair
        # (fusable_weak_dep's TMP clause); the kernel is built by hand from
        # the scheduler's nodes, so the decline comes from
        # from_scheduler_node's storage resolution (the read name resolves to
        # the base through the graph's aliases), not from a name
        def f(x, idx, v):
            s1 = x.sum(1)
            c = torch.cat([s1, (x * 2).sum(1)])
            d = s1.flip(0) + 1
            c.index_put_([idx], v, accumulate=True)
            return c, d

        args = (
            torch.randn(2048, 64, device=GPU_TYPE),
            torch.randint(0, 4096, (64,), device=GPU_TYPE),
            torch.randn(64, device=GPU_TYPE),
        )
        found = []
        orig = fusion.plan_kernel

        def by_op(scheduler, op):
            return [
                s
                for n in scheduler.nodes
                for s in n.get_nodes()
                if any(op in str(o.target) for o in s.node.origins)
            ]

        def hook(scheduler, snodes, *a, **kw):
            if not found:
                (d,), (sc,) = by_op(scheduler, "rev"), by_op(scheduler, "index_put")
                members = [
                    Member.from_scheduler_node(d),
                    Member.from_scheduler_node(sc),
                ]
                k = Kernel(members)
                found.append((members, k.error))
            return orig(scheduler, snodes, *a, **kw)

        with unittest.mock.patch.object(fusion, "plan_kernel", hook):
            out = torch.compile(f, fullgraph=True)(*[a.clone() for a in args])
        # against Inductor's own code, not eager: Inductor schedules d after
        # the index_put_ (mark_buffer_mutated realizes the users of the cat
        # base, not of the views realized into it), so d reads the scattered
        # values; INDUCTOR_WEAKDEP_NOTE.md. Replace mode reproduces its order
        torch._dynamo.reset()
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            ref = torch.compile(f, fullgraph=True)(*[a.clone() for a in args])
        self._close(out, ref, dict(rtol=1e-3, atol=1e-2))
        (reader, scatter), err = found[0]
        base = next(iter(scatter.mutates.values()))
        view = next(iter(reader.read_alias))
        self.assertEqual(reader.read_real[view], base)
        self.assertIn(f"a scatter of {scatter.name}", err or "")

    @inductor_config.patch({"triton.schedule_tree_mode": "additive"})
    def test_post_pass_sibling_loops_predicated_load(self):
        # two pointwise members with no common atom land in two sibling
        # sequential loops (the generalized realization); the cat's
        # predicated load inside the first used to ask for the second loop's
        # mask (need_dense counted every seq dim of the program as an active
        # tree) and the lowering crashed with a KeyError on that dim
        def f(x, idx, v):
            c = torch.cat([x * 2, x * 3])
            d = (x * 2).flip(0) + 1
            c.index_put_([idx], v, accumulate=True)
            return c, d

        # 32768 elements: past the per-thread register budget at eight warps
        # (persistent_fits: 128 elements per thread), so each sibling level
        # is a loop, not a tile
        args = (
            torch.randn(32768, device=GPU_TYPE),
            torch.randint(0, 65536, (64,), device=GPU_TYPE),
            torch.randn(64, device=GPU_TYPE),
        )
        # the post-pass realizes the pair (the lowering crashed) and the hook
        # then keeps Inductor's kernels (one program), so the observable is
        # the realization itself: two seq dims, lowered and verified here
        plans = []
        orig = fusion.realize_candidate

        def hook(scheduler, snodes, *a, **kw):
            rz, why = orig(scheduler, snodes, *a, **kw)
            if rz is not None:
                loops = [d.name for d in rz.real.looped]
                plans.append(([s.get_name() for s in snodes], loops))
                if len(loops) >= 2:
                    # the mask it chose is in scope (the thing the fix is about)
                    plan, why2 = fusion.plan_kernel(scheduler, snodes, realized=rz)
                    self.assertIsNotNone(plan, why2)
                    self.assertEqual(loopir.verify(plan.emitter.p, parity=True), [])
            return rz, why

        # eager is the reference: a pointwise cat is one buffer, no view of
        # it is read after the mutation
        ref = f(*[a.clone() for a in args])
        torch._dynamo.reset()
        # the observable is the lowering of the one-program pair; the
        # planner's collapse rule (realization.collapsed: 1 program over
        # 65536) is skipped by the decision's forced mode and the emission
        # invariant that restates it is off, for this compile alone
        with (
            unittest.mock.patch.object(fusion, "realize_candidate", hook),
            unittest.mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"}),
            inductor_config.patch({"triton.schedule_tree_invariants": False}),
        ):
            out = torch.compile(f, fullgraph=True)(*[a.clone() for a in args])
        self._close(out, ref, dict(rtol=1e-5, atol=1e-5))
        two_loops = [p for p in plans if len(p[0]) >= 2 and len(p[1]) >= 2]
        self.assertTrue(two_loops, plans)

    def test_post_pass_static_split_declines_by_name(self):
        # fuzz case 155 (CORPUS_ERRORS.md, Nov 29): the post-pass offered
        # op0 + op1 + op2 to the Inductor-shaped realizer and Inductor's
        # coalescing analysis asserted (CantSplit 65 by 3 on static shapes),
        # an internal-error decline with a fallback; it is a named decline now
        from torch._inductor.codegen.simd import CantSplit

        def f(x):
            v = torch.relu(x)
            side = v
            v = v.permute(1, 2, 0)
            v = v * v
            return v.reshape(-1, v.shape[-1]), (side * 2).sum(-1)

        x = torch.randn(3, 3, 65, device=GPU_TYPE)
        ref = f(x)
        torch._dynamo.reset()
        with inductor_config.patch(
            {
                "triton.schedule_tree_mode": "take_all",
                "triton.coalesce_tiling_analysis": True,
            }
        ):
            out = torch.compile(f, fullgraph=True)(x)
        self._close(out, ref, dict(rtol=1e-5, atol=1e-5))
        # the wrapper itself, whichever candidate the post-pass tries: a
        # CantSplit (or its assertion) out of the analysis is the named decline
        torch._dynamo.reset()
        start = len(fusion.shadow_log)
        boom = unittest.mock.patch.object(
            realization,
            "analyze_memory_coalescing_for_nodes",
            side_effect=CantSplit(65, 3),
        )
        settings = {
            "triton.schedule_tree_fusion": True,
            "triton.schedule_tree_mode": "replace",
            "triton.coalesce_tiling_analysis": True,
            "force_disable_caches": True,
        }
        with boom, inductor_config.patch(settings):
            y = torch.randn(64, 97, device=GPU_TYPE)
            out = torch.compile(lambda t: torch.sin(t) * 3 + 1, fullgraph=True)(y)
        self.assertEqual(out, torch.sin(y) * 3 + 1)
        records = fusion.shadow_log[start:]
        self.assertTrue(records, "the tree planned nothing")
        self.assertFalse([r.why for r in records if r.kind == "internal"], records)
        # plan_kernel prefixes and tags the realization's reason
        named = [
            r for r in records if "tiling: Inductor's coalescing analysis" in str(r.why)
        ]
        self.assertTrue(named, [(r.status, r.why) for r in records])
        self.assertEqual({r.kind for r in named}, {"unsupported"})

    def test_flag_off_is_todays_code(self):
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            args = (
                torch.randn(32768, 768, device=GPU_TYPE),
                torch.randn(768, device=GPU_TYPE),
            )
            _, codes = run_and_get_code(torch.compile(t6_rms_col), *args)
            names = kernel_names(codes)
            self.assertEqual(len(names), 3)
            self.assertFalse(any("sch" in n.split("_")[1] for n in names), names)
            self.assertFalse(any("schedule_tree" in c for c in codes))
            x = torch.randn(4096, 4096, device=GPU_TYPE, dtype=torch.bfloat16)
            _, codes = run_and_get_code(torch.compile(q2a_block128x128), x)
            self.assertEqual(len(kernel_names(codes)), 2)

    # ------------------------------------------------------------ windows as reductions

    def _window_loads(self, fn, args, n_total=1, tol=None):
        """Compile fn through the tree; the one fused kernel's program's loads
        and reduces (window.py: a pool fused with its producer reads the plane
        once and reduces it in registers, no stored plane re-read per tap)."""
        self._check(fn, args, n_total, n_total, tol=tol)
        recs = [
            r for r in fusion.shadow_log if r.program is not None and len(r.nodes) > 1
        ]
        self.assertEqual(len(recs), 1, [(r.nodes, r.status) for r in fusion.shadow_log])
        stmts = list(loopir.walk(recs[0].program.body))
        loads = [st for st in stmts if isinstance(st, loopir.Load)]
        reds = [st for st in stmts if isinstance(st, loopir.Reduce)]
        self.assertTrue(
            all(ld.buf.name.startswith("arg") for ld in loads),
            [(ld.buf.name, str(ld.index)) for ld in loads],
        )
        return loads, reds

    @staticmethod
    def _bn_pool(pool, dims=(0, 2, 3)):
        def fn(x, w, b):
            var, mean = torch.var_mean(x.float(), dims, correction=0, keepdim=True)
            y = (x.float() - mean) * torch.rsqrt(var + 1e-5) * w.view(1, -1, 1, 1)
            return pool((y + b.view(1, -1, 1, 1)).clamp(0, 6)), var.flatten()

        return fn

    @staticmethod
    def _bn_args(n=96, c=512, hw=4):
        return (
            torch.randn(n, c, hw, hw, device=GPU_TYPE, dtype=torch.bfloat16),
            torch.randn(c, device=GPU_TYPE),
            torch.randn(c, device=GPU_TYPE),
        )

    def test_window_avg_pool_is_a_reduction(self):
        # BB var_mean_84dec355d0a4: BatchNorm-training stats, the normalize
        # and a 4x4 avg_pool of the normalized plane. The pool's body is 16
        # loads of the plane at constant offsets summed and scaled; as a
        # member it is a sum over the window, placed under the stats' tile
        # (one kernel, decided by the estimate at this shape), where the
        # recompute move re-ran the normalize per tap through 32 scalar
        # column loads (the kernel's time: 1.25x Inductor, now 0.65x)
        loads, reds = self._window_loads(
            self._bn_pool(lambda y: F.avg_pool2d(y, 4)), self._bn_args()
        )
        self.assertEqual(len(loads), 3, loads)  # x, w, b: the plane once
        self.assertEqual(sorted(r.rtype for r in reds), ["sum", "sum", "sum"], reds)

    @mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_window_max_pool_is_a_reduction(self):
        # a bf16 output: the cast after the combine is peeled off the store
        pool = lambda y: F.max_pool2d(y, 4).to(torch.bfloat16)  # noqa: E731
        loads, reds = self._window_loads(self._bn_pool(pool), self._bn_args(8))
        self.assertEqual(len(loads), 3, loads)
        self.assertIn("max", [r.rtype for r in reds], reds)

    @mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_window_2x2_pool_four_outputs(self):
        # four outputs per plane: the window {0, 1, 4, 5} is the lattice
        # (4, 2) x (1, 2), two reduce vars, and the outputs' index is strided.
        # Per-plane statistics: the plane splits into (oh, kh, ow, kw), four
        # levels under the lane; with the batch as a fifth level the
        # realization declines the window form and the plain form alike
        # ("5 loop nests on distinct atoms")
        fn = self._bn_pool(lambda y: F.avg_pool2d(y, 2), dims=(2, 3))
        loads, reds = self._window_loads(fn, self._bn_args(8))
        self.assertEqual(len(loads), 3, loads)
        self.assertIn("sum", [r.rtype for r in reds], reds)

    @mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_window_3x3_pool_inexact_weight(self):
        # a 3x3 window: the scale 1/9 is not a power of two, the weight is
        # applied per element inside the sum (numerics against eager)
        fn = self._bn_pool(lambda y: F.avg_pool2d(y, 3), dims=(2, 3))
        loads, reds = self._window_loads(fn, self._bn_args(8, 512, 6))
        self.assertEqual(len(loads), 3, loads)

    @mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def _window_forms(self, fn, args, tol=None, fused=True):
        """Compile fn with the candidates' members through window_reduction
        spied: the window forms taken, by node, and numerics against eager;
        `fused`: a tree kernel of several nodes was emitted (the window form
        ran, not Inductor's body on the lone path)."""
        seen = {}
        orig = window.window_reduction

        def spy(snode):
            res = orig(snode)
            seen[snode.get_name()] = None if res is None else res[1]
            return res

        ref = fn(*args)
        with mock.patch.object(structure, "window_reduction", spy):
            fusion.shadow_log.clear()
            out, _ = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        self._close(out, ref, tol or dict(rtol=1e-3, atol=1e-2))
        if fused:  # a windowed reader is in an emitted tree kernel of several nodes
            windowed = OrderedSet(n for n, f in seen.items() if f)
            fused_nodes = [
                r.nodes
                for r in fusion.shadow_log
                if r.status == "tree_fused" and len(r.nodes) > 1
            ]
            self.assertTrue(
                any(windowed & OrderedSet(ns) for ns in fused_nodes),
                (windowed, [(r.nodes, r.status, r.why) for r in fusion.shadow_log]),
            )
        return sorted(OrderedSet(seen.values()), key=str)

    @mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_window_product_of_taps_is_not_a_reduction(self):
        # two taps combined by mul (not a combine window.py spells; prod is a
        # TODO) and the pool beside it: window_reduction rebuilds the pool's
        # body only; the product reader keeps its own body (the recompute
        # path as before)
        def fn(x, w, b):
            var, mean = torch.var_mean(x.float(), (0, 2, 3), correction=0, keepdim=True)
            y = (
                (x.float() - mean) * torch.rsqrt(var + 1e-5) * w.view(1, -1, 1, 1)
                + b.view(1, -1, 1, 1)
            ).clamp(0, 6)
            return F.avg_pool2d(y, 4), y[:, :, 0, 0] * y[:, :, 3, 3], var.flatten()

        self.assertEqual(self._window_forms(fn, self._bn_args(8)), [None, "sum"])

    @mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_window_duplicate_taps_declined(self):
        # a 2x2 pool of an expanded plane: the four taps are two addresses
        # twice ({0, 1, 0, 1}); a window over the distinct addresses would
        # halve the mean (a_window.txt), so the body is not a window
        def fn(x, w, b):
            var, mean = torch.var_mean(x.float(), (0, 2, 3), correction=0, keepdim=True)
            y = (
                (x.float() - mean) * torch.rsqrt(var + 1e-5) * w.view(1, -1, 1, 1)
                + b.view(1, -1, 1, 1)
            ).clamp(0, 6)
            return F.avg_pool2d(y.expand(-1, -1, 2, -1), 2), var.flatten()

        x, w, b = self._bn_args(8)
        self.assertEqual(
            self._window_forms(fn, (x[:, :, :1], w, b), fused=False), [None]
        )

    @mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_window_epilogue_casts_replayed(self):
        # the casts after the combine (int then float: a truncation) are
        # replayed on the reduction's result, not peeled off (a_window.txt);
        # the pool is integer-valued, the tolerance is the stats' summation order
        pool = lambda y: F.max_pool2d(y, 4).int().float()  # noqa: E731
        forms = self._window_forms(
            self._bn_pool(pool), self._bn_args(8), tol=dict(rtol=0, atol=1e-5)
        )
        self.assertIn("max", forms, forms)

    @mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_window_int_source_scale_after_cast(self):
        # an int32 plane (an output, so a buffer): the max of four taps
        # (int32), the cast to float and the scale by 2 in that order; a scale
        # constant in the plane's dtype would be the integer 0 (a_window.txt)
        def fn(x):
            y = x - x.amin((0, 2), keepdim=True)
            return y.view(8, 512, 4, 4).amax(-1).float() / 2, y

        x = torch.randint(-1000, 1000, (8, 512, 16), device=GPU_TYPE, dtype=torch.int32)
        forms = self._window_forms(fn, (x,), tol=dict(rtol=0, atol=0))
        self.assertIn("max", forms, forms)

    @mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_window_small_float_plane_needs_the_upcast(self):
        # a bf16 plane: the pool's taps combine in fp32 under Inductor's
        # upcast and the window sums into fp32 (the form is taken); with the
        # upcast off the taps combine in bf16 while the emitter reduces in
        # fp32 (a_window2.txt), so the body is not a window
        fn = self._bn_pool(lambda y: F.avg_pool2d(y.to(torch.bfloat16), 4))
        tol = dict(rtol=2e-2, atol=2e-2)
        self.assertEqual(
            self._window_forms(fn, self._bn_args(8), tol=tol), [None, "sum"]
        )
        torch._dynamo.reset()
        with inductor_config.patch({"triton.codegen_upcast_to_fp32": False}):
            forms = self._window_forms(fn, self._bn_args(8), tol=tol, fused=False)
        self.assertEqual(forms, [None])

    @mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    @inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
    def test_window_scale_after_reduction_has_no_split_partial(self):
        # an avg pool of a whole plane beside a sum over the batch: one
        # candidate grid-reduces the pool's window, whose stored value is the
        # scaled sum (window.py's epilogue), not a reduction result. It is
        # declined by name (partial_target raised KeyError) and the planner
        # goes on to the candidate that grid-reduces the batch sum
        def fn(x, w, b):
            y = (x * w + b).clamp(0, 6)
            return F.avg_pool2d(y[None], 4), y.sum(0)

        args = (
            torch.randn(9, 4, 4, device=GPU_TYPE),
            torch.randn(4, device=GPU_TYPE),
            torch.randn(4, device=GPU_TYPE),
        )
        whys = []
        plan_kernel = fusion.plan_kernel

        def planned(*a, **kw):
            plan, why = plan_kernel(*a, **kw)
            whys.append(str(why))
            return plan, why

        with mock.patch.object(fusion, "plan_kernel", planned):
            self._check(fn, args, 1, 1, tol=dict(rtol=1e-5, atol=1e-5))
        self.assertTrue(any("after its reduction" in w for w in whys), whys)
        moves = [r.moves for r in fusion.shadow_log if r.status == "tree_fused"]
        self.assertEqual(moves, [["grid_reduce:op2.l2"]])

    def _lowered(self, fn, *args, **patch):
        from torch._inductor.graph import GraphLowering

        graphs = []
        orig = GraphLowering.__init__

        def init(self, *a, **k):
            orig(self, *a, **k)
            graphs.append(self)

        torch._dynamo.reset()
        with (
            inductor_config.patch(patch),
            mock.patch.object(GraphLowering, "__init__", init),
        ):
            torch.compile(fn)(*args)
        (g,) = graphs
        return g

    def test_lowering_records_its_reduction_splits(self):
        # GraphLowering.split_events: one record per split lowering made, the
        # nodes bound by identity; a block split carries its stage as lowering
        # resolved it (parts are SM-derived: nothing below names a count)
        def bound(g, e):
            for buf, node in zip(e.partials, e.partial_nodes):
                self.assertTrue(any(b is buf for b in g.buffers))
                self.assertIs(buf.data, node)
            for final in e.finals:
                hits = [b for b in g.buffers if b is final or b.data is final]
                self.assertEqual(len(hits), 1)

        def block(fn, *args):
            g = self._lowered(fn, *args)
            (e,) = g.split_events
            self.assertEqual(
                (e.kind, e.cls_name, e.children), ("block", "Reduction", ())
            )
            bound(g, e)
            s, (node,), (final,) = e.stage, e.partial_nodes, e.finals
            self.assertEqual(list(node.ranges), [*s.ranges, s.parts])
            self.assertEqual(list(node.reduction_ranges), [s.block])
            self.assertEqual(list(final.reduction_ranges), [s.parts])
            self.assertEqual(s.numel, math.prod(s.reduction_ranges))
            self.assertEqual(s.masked, s.parts * s.block != s.numel)
            self.assertGreaterEqual(s.parts * s.block, s.numel)
            return e

        x = torch.randn(4096, 4096, device=GPU_TYPE)
        e = block(lambda x: x.sum(), x)
        s = e.stage
        self.assertEqual((e.reduction_type, s.default, s.dense_dim), ("sum", 0, None))
        self.assertEqual((s.ranges, s.reduction_ranges), ((), (4096, 4096)))
        self.assertFalse(s.masked)
        # a ragged extent: the captured predicate is lowering's need_mask
        e = block(lambda x: x.sum(), torch.randn(4099, 4001, device=GPU_TYPE))
        self.assertTrue(e.stage.masked)
        # the output's dims stay in front of the parts
        e = block(lambda x: x.amax(dim=1), torch.randn(8, 1 << 21, device=GPU_TYPE))
        self.assertEqual((e.reduction_type, e.stage.ranges), ("max", (8,)))
        self.assertEqual(e.stage.default, float("-inf"))
        # half precision: partials in fp32, the final keeps the original src_dtype
        e = block(lambda x: x.sum(), x.to(torch.bfloat16))
        self.assertEqual(e.stage.dst_dtype, torch.bfloat16)
        self.assertEqual(e.partial_nodes[0].dtype, torch.float32)
        self.assertEqual(e.finals[0].src_dtype, torch.bfloat16)
        # a transposed read: the dense dim lowering moved innermost
        e = block(lambda x: x.t().sum(), x)
        self.assertEqual(e.stage.dense_dim, 0)
        self.assertIsNotNone(e.stage.reindex)

        # the other kinds are recorded without a stage; one record per split
        # lowering made (a ragged var's masked stage is the combine)
        kinds = [
            (lambda x: x.var(), x, "welford", "welford_reduce", 3),
            (
                lambda x: x.var(),
                torch.randn(4099, 4001, device=GPU_TYPE),
                "welford",
                "welford_combine",
                3,
            ),
            (
                lambda x: torch.softmax(x, 0),
                torch.randn(1 << 22, device=GPU_TYPE),
                "online_softmax",
                "online_softmax_reduce",
                2,
            ),
            (
                lambda x: (x * x.sum(1, keepdim=True)).sum(),
                x,
                "existing_ranges",
                "sum",
                1,
            ),
        ]
        for fn, arg, kind, rtype, n in kinds:
            g = self._lowered(fn, arg)
            (e,) = g.split_events
            self.assertEqual((e.kind, e.reduction_type, e.stage), (kind, rtype, None))
            self.assertEqual((len(e.partials), len(e.finals)), (n, n))
            bound(g, e)
        g = self._lowered(
            lambda x: torch.cumsum(x, 0), torch.randn(1 << 22, device=GPU_TYPE)
        )
        (e,) = g.split_events
        self.assertEqual((e.kind, e.partials, len(e.finals)), ("scan", (), 1))
        bound(g, e)

        # a split whose input lowering split again names the stage made under it
        y = torch.randn(1, 4096, device=GPU_TYPE)
        g = self._lowered(lambda x, y: (x[:, :, None] * y[:, None, :]).sum(), y, y)
        inner, outer = g.split_events
        self.assertEqual((outer.kind, outer.children), ("block", (inner,)))
        self.assertEqual((inner.kind, inner.children), ("block", ()))
        self.assertIs(inner.finals[0], outer.partial_nodes[0])
        for e in g.split_events:
            bound(g, e)

        # two splits of one graph are two records, neither under the other
        g = self._lowered(lambda x: (x.amax(), (x * 2).sum()), x)
        self.assertEqual(
            [(e.reduction_type, e.children) for e in g.split_events],
            [("max", ()), ("sum", ())],
        )

    def test_flag_off_lowering_records_nothing(self):
        # the sink exists only under the tree flag, mix-order on or off
        x = torch.randn(4096, 4096, device=GPU_TYPE)
        for mix_order in (False, True):
            patch = {
                "triton.schedule_tree_fusion": False,
                "triton.mix_order_reduction": mix_order,
            }
            for fn in (lambda x: x.sum(), lambda x: x.var()):
                self.assertIsNone(self._lowered(fn, x, **patch).split_events)

    def test_cancelled_split_member_keeps_mutation_rename(self):
        # the unsplit plan cancels the two column sums' lowering splits while
        # planning; each must still depend on the copy's version of the
        # buffer, or the joined node is ordered against the fill
        built = []
        init = fusion.ScheduleTreeFusedNode.__init__

        def spy(node, *args, **kwargs):
            init(node, *args, **kwargs)
            built.append(node)

        seam = {"ST_FUSION_DECISION_BYPASS": "1"}
        with (
            mock.patch.dict(os.environ, seam),
            mock.patch.object(fusion.ScheduleTreeFusedNode, "__init__", spy),
        ):
            torch.compile(fill_copy_col_sums)(*_fill_copy_args())
        node = built[-1]
        self.assertEqual(len(node.absorbed), 2, [n.get_name() for n in node.absorbed])
        renamed = [m for m in node.members if m.mutation_renames]
        self.assertEqual(len(renamed), 2, [m.get_name() for m in node.members])
        unmet = OrderedSet(d.name for d in node.unmet_dependencies)
        for m in renamed:
            (old, new), *rest = m.mutation_renames.items()
            self.assertFalse(rest, m.mutation_renames)
            self.assertIn(new, unmet)
            self.assertNotIn(old, unmet)

    def test_late_split_partial_follows_what_the_member_followed(self):
        # the node form splits a member again in the scheduler; the partial is
        # a new node and takes the member's mutation renames and its fake
        # deps (both planted here, on the member's first read)
        x = torch.randn(65536, 256, device=GPU_TYPE)
        w = torch.randn(256, device=GPU_TYPE)

        def fn(x, w):
            r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
            return r, (x * r * w).sum()

        split = fusion.split_reduction_in_scheduler
        seen = []

        def spy(scheduler, snode, parts):
            name = next(d.name for d in snode.unmet_dependencies)
            snode.mutation_renames = {"planted": name}
            snode.add_fake_dep(StarDep(name))
            pnode = split(scheduler, snode, parts)
            deps = [(type(d), d.name) for d in pnode.unmet_dependencies]
            seen.append((name, pnode.mutation_renames, deps))
            return pnode

        env = {"ST_FUSION_DECISION_BYPASS": "1", "ST_FUSION_DECISION_PREFER": "(split"}
        with (
            mock.patch.dict(os.environ, {**env, "ST_FORCE_FINALIZE": "node"}),
            mock.patch.object(fusion, "split_reduction_in_scheduler", spy),
        ):
            out = torch.compile(fn)(x, w)
        ((name, renames, deps),) = seen
        self.assertEqual(renames, {"planted": name})
        self.assertIn((StarDep, name), deps)
        self._close(out, fn(x, w), dict(rtol=1e-3, atol=1e-2))

    def test_order_check_raises_on_a_kernel_ahead_of_a_writer(self):
        # the check alone: with the recompute dropping the renames again, the
        # joined kernel sorts ahead of the copy. The pass raises, and the
        # planner-off retry lets the error through (not strict here)
        seam = {"ST_FUSION_DECISION_BYPASS": "1"}
        with (
            inductor_config.patch({"triton.schedule_tree_strict": False}),
            mock.patch.dict(os.environ, seam),
            mock.patch.object(fusion, "_keeping_deps", lambda snode, f: f()),
            self.assertRaisesRegex(Exception, "schedule_tree: order: op.* reads buf"),
        ):
            torch.compile(fill_copy_col_sums)(*_fill_copy_args())
        self.assertEqual(counters["inductor"][fallback.FALLBACK_COUNTER], 0)

    def test_order_check_sees_what_the_snapshot_and_the_reads_each_miss(self):
        # the two halves of the check, each alone on the same wrong order:
        # the entry snapshot (the members' reads no longer name the copy) and
        # the reads under the members' renames (no snapshot)
        seam = {"ST_FUSION_DECISION_BYPASS": "1"}
        check = fusion._check_order
        for half in ("snapshot", "reads"):

            def one_half(scheduler, nodes, entry_deps, half=half):
                if half == "reads":
                    return check(scheduler, nodes, {})
                for s in (s for n in nodes for s in n.get_nodes()):
                    s.mutation_renames = {}
                return check(scheduler, nodes, entry_deps)

            torch._dynamo.reset()
            with (
                mock.patch.dict(os.environ, seam),
                mock.patch.object(fusion, "_keeping_deps", lambda snode, f: f()),
                mock.patch.object(fusion, "_check_order", one_half),
                self.assertRaisesRegex(Exception, "schedule_tree: order: op"),
            ):
                torch.compile(fill_copy_col_sums)(*_fill_copy_args())

    def test_order_check_puts_a_member_ahead_of_its_kernels_finalize(self):
        # the wrapper writes an absorbed finalize's output after the launch:
        # a member that reads it (planted here) is not served by its kernel
        seam = {"ST_FUSION_DECISION_BYPASS": "1"}
        check = fusion._check_order
        raised = []

        def planted(scheduler, nodes, entry_deps):
            check(scheduler, nodes, entry_deps)
            node = next(n for n in nodes if getattr(n, "absorbed", None))
            member, out = node.members[0], node.absorbed[0].get_outputs()[0]
            entry_deps = {**entry_deps, member.get_name(): [out.get_name()]}
            try:
                check(scheduler, nodes, entry_deps)
            except fallback.OrderError as e:
                raised.append(str(e))

        with (
            mock.patch.dict(os.environ, seam),
            mock.patch.object(fusion, "_check_order", planted),
        ):
            torch.compile(fill_copy_col_sums)(*_fill_copy_args())
        self.assertEqual(len(raised), 1, raised)
        self.assertIn("by its wrapper finalize", raised[0])

    @parametrize("seam", ({"ST_FUSION_DECISION_BYPASS": "1"}, SINK_ROW_SEAM))
    def test_joined_kernel_launches_after_the_copy(self, seam):
        args = _fill_copy_args()
        with mock.patch.dict(os.environ, seam):
            out, codes = run_and_get_code(torch.compile(fill_copy_col_sums), *args)
        # the fill, the copy (with the later pointwise use), the joined kernel
        names = kernel_names(codes)
        self.assertEqual(len(names), 3, names)
        self.assertIn("full", names[0])
        self.assertIn("squeeze", names[1])
        self.assertIn("sum", names[2])
        self._close(out, fill_copy_col_sums(*args), dict(rtol=1e-4, atol=0))


# ---------------------------------------------------------------- legality (no compile)


class _FakeGraph:
    def __init__(self):
        self.sizevars = SizeVarAllocator(ShapeEnv())

    def get_dtype(self, name):
        return torch.float32


d0, d1, d2 = sympy.symbols("d0 d1 d2", integer=True, nonnegative=True)


def _node(name, pw, rd, reads, writes, rtype=None):
    return Member(name, dict(list(pw) + list(rd)), len(pw), reads, writes, rtype)


@instantiate_parametrized_tests
class TestScheduleTreeLegality(TestCase):
    def setUp(self):
        super().setUp()
        ctx = V.set_graph_handler(_FakeGraph())
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def _kernel(self, members):
        return Kernel(members)

    def test_atom_loop_order(self):
        # the atom-loop form's order places the levels it can walk outside or
        # inside a member's own loops; no placed loop moves. Outside, a member
        # does not enter a producer's loop over another level: it joins the
        # last nest over a walked level when they share a read, or opens its
        # own. Two reduced levels folded in another order: declined by name
        # for a reduce that cannot be split
        def both(rtype):
            x = 96 * (12 * d0 + d1) + d2
            pw, rd = [(d0, 128)], [(d1, 12), (d2, 96)]
            return [_node("op0", pw, rd, [("x", x)], [("out", d0)], rtype)]

        def heads():
            m, x, o = 128 * d0 + d2, 128 * (12 * d0 + d1) + d2, 12 * d0 + d1
            rows, cols, hd = (d0, 2048), (d2, 128), (d1, 12)
            reads = [("x", x), ("buf0", m)]
            used = reads + [("buf1", o), ("buf2", o)]
            return [
                _node("op0", [rows, cols], [], [("m", m)], [("buf0", m)]),
                _node("op1", [rows, hd], [cols], reads, [("buf1", o)], "max"),
                _node("op2", [rows, hd], [cols], reads, [("buf2", o)], "sum"),
                _node("op3", [rows, hd, cols], [], used, [("out", x)]),
            ]

        def placed(members, order):
            k = Kernel(members, atom_loop=structure.AtomLoop(26, 0, order))
            self.assertIsNone(k.error, k.error)
            paths = [[int(k.sizes[a]) for a in p] for _, p in k.paths()]
            return paths, [m for m in k.moves if m.startswith("atom_order:")]

        self.assertEqual(placed(both("sum"), "tree"), ([[12, 96]], []))
        self.assertEqual(placed(both("sum"), "outer"), ([[12, 96]], []))
        moved = ["atom_order:op0.{l1}:inner"]
        self.assertEqual(placed(both("sum"), "inner"), ([[96, 12]], moved))
        self.assertEqual(placed(both("argmax"), "outer"), ([[12, 96]], []))
        k = Kernel(both("argmax"), atom_loop=structure.AtomLoop(26, 0, "inner"))
        self.assertIn("op0 is argmax across the interchanged levels", k.error)
        tree = [[128], [128, 12], [128, 12], [12, 128]]
        self.assertEqual(placed(heads(), "tree"), (tree, []))
        inner = [*tree[:3], [128, 12]]
        self.assertEqual(
            placed(heads(), "inner"), (inner, ["atom_order:op3.{l2}:inner"])
        )
        moved = ["atom_order:op1.{l2}:outer", "atom_order:op2.{l2}:outer"]
        outer = [[128], [12, 128], [12, 128], [12, 128]]
        self.assertEqual(placed(heads(), "outer"), (outer, moved))
        k = Kernel(heads(), atom_loop=structure.AtomLoop(26, 0, "outer"))
        self.assertEqual(len(k.root), 2)

    def test_neighbour_read_rejected(self):
        k = self._kernel(
            [
                _node("op0", [(d0, 1024)], [], [("x", d0)], [("y", d0)]),
                _node(
                    "op1", [(d0, 1023)], [], [("y", d0), ("y", d0 + 1)], [("out", d0)]
                ),
            ]
        )
        self.assertIsNotNone(k.error)

    def test_window_read_rejected(self):
        k = self._kernel(
            [
                _node("op0", [(d0, 1024)], [], [("x", d0)], [("y", d0)]),
                _node(
                    "op1",
                    [(d0, 1000), (d1, 25)],
                    [],
                    [("y", d0 + d1)],
                    [("out", 25 * d0 + d1)],
                ),
            ]
        )
        self.assertIsNotNone(k.error)

    def test_reduction_result_read_at_next_row_rejected(self):
        k = self._kernel(
            [
                _node(
                    "op0",
                    [(d0, 64)],
                    [(d1, 128)],
                    [("x", 128 * d0 + d1)],
                    [("s", d0)],
                    "sum",
                ),
                _node(
                    "op1",
                    [(d0, 63), (d1, 128)],
                    [],
                    [("x", 128 * d0 + d1), ("s", d0 + 1)],
                    [("out", 128 * d0 + d1)],
                ),
            ]
        )
        self.assertIsNotNone(k.error)

    @parametrize("offset,extent,legal", [(96, 160, True), (200, 96, False)])
    def test_affine_subrange(self, offset, extent, legal):
        k = self._kernel(
            [
                _node(
                    "op0",
                    [(d0, 64)],
                    [(d1, 256)],
                    [("x", 256 * d0 + d1)],
                    [("s", d0)],
                    "sum",
                ),
                _node(
                    "op1",
                    [(d0, 64), (d1, 256)],
                    [],
                    [("x", 256 * d0 + d1), ("s", d0)],
                    [("y", 256 * d0 + d1)],
                ),
                _node(
                    "op2",
                    [(d0, 64), (d1, extent)],
                    [],
                    [("y", 256 * d0 + d1 + offset)],
                    [("out", extent * d0 + d1)],
                ),
            ]
        )
        self.assertEqual(k.error is None, legal, k.error)

    def _scan(self, consumer, rtype="custom"):
        # a cumsum over rows of 512: a reduction member whose write addresses
        # its reduce var (one element per lane)
        producer = _node(
            "op0",
            [(d0, 32)],
            [(d1, 512)],
            [("x", 512 * d0 + d1)],
            [("y", 512 * d0 + d1)],
            rtype,
        )
        return self._kernel([producer, consumer])

    def test_scan_write_identity_read(self):
        # the consumer reads the scan's output at its own lane: a reduced
        # write slot, identity maps, no recompute
        k = self._scan(
            _node(
                "op1",
                [(d0, 32), (d1, 512)],
                [],
                [("y", 512 * d0 + d1)],
                [("z", 512 * d0 + d1)],
            )
        )
        self.assertIsNone(k.error, k.error)
        p, rmaps = k.read_maps[("op1", "y")]
        self.assertTrue(all(identity_map(rm) for rm in rmaps.values()))
        self.assertNotIn("recompute:op1.y", k.moves)
        _, slots, _ = strided_write(p, 512 * d0 + d1, k.cmp)
        self.assertEqual([a for _, _, a in slots], ["l1", "l0"])

    def test_scan_write_shared_atom_pins_the_lane(self):
        # under Inductor's node schedule the consumer sits in the scan's loop
        # (the atom is shared): rule 3 pins the slot to the consumer's own
        # split, so a broadcast read of lane 5 declines
        k = self._scan(
            _node(
                "op1",
                [(d0, 32), (d1, 512)],
                [],
                [("y", 512 * d0 + 5)],
                [("z", 512 * d0 + d1)],
            )
        )
        shared = OrderedSet(["l0", "l1"])
        err, _ = check_edge(k.by_name["op1"], k.by_name["op0"], "y", shared, k.cmp)
        self.assertIn("at another program's coordinate on shared atom l1", err or "")
        ok = _node(
            "op2",
            [(d0, 32), (d1, 512)],
            [],
            [("y", 512 * d0 + d1)],
            [("z", 512 * d0 + d1)],
        )
        k = self._scan(ok)
        err, _ = check_edge(k.by_name["op2"], k.by_name["op0"], "y", shared, k.cmp)
        self.assertIsNone(err, err)

    @parametrize(
        "name,pw,index",
        [
            ("shift", [(d0, 32), (d1, 511)], 512 * d0 + d1 + 1),
            ("fixed_lane", [(d0, 32)], 512 * d0 + 5),
        ],
        name_fn=lambda name, pw, index: name,
    )
    def test_scan_write_other_lane_declines(self, name, pw, index):
        # the tree's own plan puts the consumer in a sibling loop (the atom is
        # not shared); a read at any lane but its own would recompute a scan
        write = d0 if len(pw) == 1 else 511 * d0 + d1
        k = self._scan(_node("op1", pw, [], [("y", index)], [("z", write)]))
        self.assertIn("along op0's scanned atom l1 at another lane", k.error or "")

    def _masked_reader(self, read, guard, cols=64):
        # a [2048, 128] producer under a row reduction (the row is the grid,
        # the column is in no program's coordinate) and a reader over `cols`
        # columns whose masks keep its read of y to `guard`
        x = 128 * d0 + d1
        pw = [(d0, 2048), (d1, 128)]
        mean = _node("op0", pw[:1], pw[1:], [("x", x)], [("m", d0)], "sum")
        producer = _node("op1", pw, [], [("x", x), ("m", d0)], [("y", x)])
        writes = [("z", cols * d0 + d1)]
        reader = _node("op2", [(d0, 2048), (d1, cols)], [], [("y", read)], writes)
        reader.read_guards = {("y", read): guard}
        return self._kernel([mean, producer, reader])

    @parametrize(
        "name,shift,guard,cols,expect",
        [
            ("minus32_from_32", -32, (32, 64), 64, -32),
            ("minus32_from_31", -32, (31, 64), 64, "at a negative offset -1"),
            ("minus32_unmasked", -32, None, 64, "at a negative offset -32"),
            ("minus32_in_its_loop", -32, (32, 64), 128, "at a negative offset -32"),
            ("plus96_below_32", 96, (0, 32), 64, 96),
            ("plus96_below_33", 96, (0, 33), 64, "past atom l1 of op1"),
            ("plus224_below_32", 224, (0, 32), 64, "past atom l0 of op1"),
        ],
        name_fn=lambda name, *_: name,
    )
    def test_masked_read_is_proven_on_its_interval(
        self, name, shift, guard, cols, expect
    ):
        # the address is proven on the columns the masks keep the read to,
        # not on the reader's whole range, and the producer is replayed at
        # the mapped column. One column more declines, and so does a reader
        # in the producer's column loop: a shared atom is read at the
        # program's own coordinate
        read = 128 * d0 + d1 + shift
        k = self._masked_reader(read, {d1: guard} if guard else {}, cols)
        if isinstance(expect, str):
            self.assertIn(expect, k.error or "")
            return
        self.assertIsNone(k.error, k.error)
        off, parts, _, mod = k.read_maps[("op2", "y")][1][read]["l1"]
        self.assertEqual((off, [c for _, c in parts], mod), (expect, [1], None))
        self.assertIn("recompute:op2.y", k.moves)

    @parametrize("shift", (-32, 0))
    def test_masked_read_of_a_scan_keeps_its_lane(self, shift):
        # masks that keep the read to lanes 32 and up do not move the lane a
        # scan is read at: 32 lanes back would recompute the scan, the own
        # lane stays the identity
        read = 512 * d0 + d1 + shift
        pw = [(d0, 32), (d1, 512)]
        reader = _node("op1", pw, [], [("y", read)], [("z", 512 * d0 + d1)])
        reader.read_guards = {("y", read): {d1: (32, 512)}}
        k = self._scan(reader)
        if shift:
            self.assertIn("along op0's scanned atom l1 at another lane", k.error or "")
            return
        self.assertIsNone(k.error, k.error)
        rmaps = k.read_maps[("op1", "y")][1]
        self.assertTrue(all(identity_map(rm) for rm in rmaps.values()))
        self.assertNotIn("recompute:op1.y", k.moves)

    @parametrize("shift", (-2, -1))
    def test_masked_read_of_a_strided_write(self, shift):
        # y[2 * i] is written; y[2 * j - 2] under j >= 1 is element j - 1, in
        # the write slot's units. One address on is between the strides
        pw = [(d0, 2048), (d1, 64)]
        producer = _node(
            "op0", pw, [], [("x", 64 * d0 + d1)], [("y", 128 * d0 + 2 * d1)]
        )
        read = 128 * d0 + 2 * d1 + shift
        pw = [(d0, 2048), (d1, 32)]
        reader = _node("op1", pw, [], [("y", read)], [("z", 32 * d0 + d1)])
        reader.read_guards = {("y", read): {d1: (1, 32)}}
        k = self._kernel([producer, reader])
        if shift == -1:
            self.assertIn("between the write's strides (offset 1)", k.error or "")
            return
        self.assertIsNone(k.error, k.error)
        off, parts, _, mod = k.read_maps[("op1", "y")][1][read]["l1"]
        self.assertEqual((off, [c for _, c in parts], mod), (-1, [1], None))

    @parametrize(
        "name,shift,guard,expect",
        [
            ("next_slot", 16, (48, 64), (-48, 1)),
            ("last_slot", 208, (0, 48), (16, 3)),
            ("past_the_last_slot", 208, (0, 49), "past atom l1 of op0"),
        ],
        name_fn=lambda name, *_: name,
    )
    def test_masked_read_carries_into_a_private_slot(self, name, shift, guard, expect):
        # a [2048, 4, 64] producer read at column v + shift of its first
        # slot by a [2048, 64] reader: on the masked columns the carry into
        # the 4-wide slot is one constant, in each slot's units
        pw = [(d0, 2048), (d1, 4), (d2, 64)]
        x = 256 * d0 + 64 * d1 + d2
        producer = _node("op0", pw, [], [("x", x)], [("y", x)])
        read = 256 * d0 + d2 + shift
        pw = [(d0, 2048), (d2, 64)]
        reader = _node("op1", pw, [], [("y", read)], [("z", 64 * d0 + d2)])
        reader.read_guards = {("y", read): {d2: guard}}
        k = self._kernel([producer, reader])
        if isinstance(expect, str):
            self.assertIn(expect, k.error or "")
            return
        self.assertIsNone(k.error, k.error)
        rm = k.read_maps[("op1", "y")][1][read]
        self.assertEqual((rm["l2"][0], rm["l1"][:2]), (expect[0], (expect[1], [])))
        self.assertTrue(all(mod is None for _, _, _, mod in rm.values()))

    @parametrize(
        "name,expect",
        [
            ("masked", (32, 64)),
            ("negated", (0, 32)),
            ("two_masks", (32, 64)),
            ("int8_wrap", None),
            ("int64", (0, 10)),
            ("never", None),
            ("unmasked", None),
        ],
        name_fn=lambda name, *_: name,
    )
    def test_read_guards_from_the_masks(self, name, expect):
        # peel.guards: the columns a load's masks keep it to. The same
        # address under two masks: where either runs. A compare through a
        # cast that does not hold the values (100 + column wraps in int8
        # from column 28), a mask that never runs and no mask: no entry,
        # the whole range
        from torch._inductor.loop_body import LoopBody
        from torch._inductor.schedule_tree import peel

        def col(c, dtype=torch.int64, plus=0):
            return V.ops.index_expr(c + plus, dtype)

        preds = {
            "masked": lambda c: [V.ops.ge(col(c), 32)],
            "negated": lambda c: [V.ops.logical_not(V.ops.ge(col(c), 32))],
            "two_masks": lambda c: [V.ops.ge(col(c), 48), V.ops.ge(col(c), 32)],
            "int8_wrap": lambda c: [V.ops.lt(col(c, torch.int8, 100), 110)],
            "int64": lambda c: [V.ops.lt(col(c, torch.int64, 100), 110)],
            "never": lambda c: [V.ops.ge(col(c), 64)],
            "unmasked": lambda c: [None],
        }[name]

        def fn(index, reduction_index):
            row, c = index
            load = lambda: V.ops.load("x", 64 * row + c - 32)  # noqa: E731
            value = 0.0
            for pred in preds(c):
                piece = load() if pred is None else V.ops.masked(pred, load, 0.0)
                value = V.ops.add(value, piece)
            return V.ops.store("y", 64 * row + c, value)

        with inductor_config.patch(constant_and_index_propagation=False):
            body = LoopBody(fn, ([d0, d1], []), {d0: 64, d1: 64}, [d0, d1], [])
        found = peel.guards(body)
        self.assertEqual(list(found.values()), [{d1: expect}] if expect else [])

    def test_reduction_write_has_no_reduced_slot(self):
        # a reduction's store addresses its parallel splits only
        k = self._kernel(
            [
                _node(
                    "op0",
                    [(d0, 32)],
                    [(d1, 512)],
                    [("x", 512 * d0 + d1)],
                    [("y", d0)],
                    "sum",
                ),
                _node(
                    "op1",
                    [(d0, 32), (d1, 512)],
                    [],
                    [("y", d0)],
                    [("z", 512 * d0 + d1)],
                ),
            ]
        )
        self.assertIsNone(k.error, k.error)
        _, slots, _ = strided_write(k.by_name["op0"], d0, k.cmp)
        self.assertEqual([a for _, _, a in slots], ["l0"])

    def _padded(self, consumer, write=5312 * d0 + d1):
        # a [204, 5304] intermediate at Inductor's padded stride 5312
        producer = _node(
            "op0", [(d0, 204), (d1, 5304)], [], [("x", 5304 * d0 + d1)], [("y", write)]
        )
        return self._kernel([producer, consumer])

    def test_overlapping_write_is_not_disjoint(self):
        # the producer writes y at 4*d0 + d1 with d1 of size 8: the rows
        # overlap (row r covers [4r, 4r+8)), so the write is not an injective
        # strided map and the edge must decline, whatever the reader does
        k = self._kernel(
            [
                _node(
                    "op0",
                    [(d0, 16), (d1, 8)],
                    [],
                    [("x", 8 * d0 + d1)],
                    [("y", 4 * d0 + d1)],
                ),
                _node(
                    "op1",
                    [(d0, 16), (d1, 8)],
                    [],
                    [("y", 4 * d0 + d1)],
                    [("z", 8 * d0 + d1)],
                ),
            ]
        )
        err = strided_write(k.by_name["op0"], 4 * d0 + d1, k.cmp)
        self.assertIsInstance(err, str)
        self.assertIn("not provably disjoint", err)
        self.assertIsNotNone(k.error)

    def test_cmp_clamp_and_positive_multiple(self):
        # Inductor spells dynamic sizes as Max(1, s // 128); with s >= 256 the
        # clamp is the identity and (s//128)/Max(1, s//128) is 1; a positive
        # multiple of d is at least d, so 1 <= s // 128 also follows from
        # 128 | s and s >= 1 alone, without a range
        from torch.utils._sympy.functions import Max as TMax

        with V.set_graph_handler(_FakeGraph()):
            cmp = Cmp()
            sv = cmp.sv
            s0 = sympy.Symbol("s0", integer=True, positive=True)
            sv.shape_env.var_to_range[s0] = ValueRanges(256, 2**31)
            q = FloorDiv(s0, 128)
            self.assertTrue(cmp.leq(1, q))
            self.assertEqual(cmp.norm(TMax(1, q)), q)
            self.assertTrue(cmp.eq(cmp.div(q, TMax(1, q)), 1))
            self.assertEqual(cmp.div(TMax(1, q), q), 1)
            # an unknown-range symbol: the clamp stays, the ratio stays symbolic
            s1 = sympy.Symbol("s1", integer=True, positive=True)
            sv.shape_env.var_to_range[s1] = ValueRanges(2, 2**31)
            q1 = FloorDiv(s1, 128)
            self.assertFalse(cmp.leq(1, q1))
            self.assertEqual(cmp.norm(TMax(1, q1)), TMax(1, q1))
            # the positive-multiple bound: 128 | s2 and s2 >= 1 gives s2 // 128 >= 1
            s2 = 128 * sympy.Symbol("m", integer=True, positive=True)
            self.assertTrue(cmp.divides(128, s2))
            self.assertTrue(cmp.leq(1, FloorDiv(s2, 128)))

    def test_cmp_relax_follows_the_sign_of_the_floordiv(self):
        # a = s - s//2 (= ceil(s/2)) and b = s - (s+1)//2 (= floor(s/2)): at
        # s = 3 they are 2 and 1, so a <= b is false; the old relaxation took
        # the upper bound s/2 of every FloorDiv and proved it. A FloorDiv under
        # a negative coefficient takes the other bound, and b <= a still holds
        with V.set_graph_handler(_FakeGraph()):
            cmp = Cmp()
            s = sympy.Symbol("s", integer=True, nonnegative=True)
            a = s - FloorDiv(s, 2)
            b = s - FloorDiv(s + 1, 2)
            self.assertEqual((a.subs(s, 3), b.subs(s, 3)), (2, 1))
            self.assertFalse(cmp.leq(a, b))
            self.assertFalse(cmp.lt(a, b))
            self.assertTrue(cmp.leq(b, a))
            # admissible: floor(s/2) <= floor(s/2) + 1 with the left spelled
            # as s - ceil(s/2), and positive occurrences as before
            self.assertTrue(cmp.leq(b, FloorDiv(s, 2) + 1))
            self.assertTrue(cmp.leq(FloorDiv(s, 2), s))
            self.assertTrue(cmp.leq(2 * FloorDiv(s, 2), s))
            self.assertFalse(cmp.leq(s, 2 * FloorDiv(s, 2)))

    def test_pair_key_folds_slice_offsets(self):
        # a tower's slice offset is folded to its alignment class; sizes
        # under a function and coefficients stay
        fold = fusion._fold_offsets
        self.assertEqual(
            fold("index0 = 240768*p0 + p1 + 1024"), "index0 = 240768*p0 + p1 + 0"
        )
        self.assertEqual(
            fold("index1 = 30818304*p0 + p1 + 240768*p2 + 512"),
            "index1 = 30818304*p0 + p1 + 240768*p2 + 0",
        )
        self.assertEqual(fold("index2 = p1 + 1536 + 7"), "index2 = p1 + 0 + 7")
        self.assertEqual(
            fold("index3 = 64*ModularIndexing(p0 + 256, 1, 256) + 2048"),
            "index3 = 64*ModularIndexing(p0 + 256, 1, 256) + 0",
        )
        self.assertEqual(fold("var_ranges = {p0: 2048}"), "var_ranges = {p0: 2048}")

    def test_cmp_relax_admissible_substitutions(self):
        with V.set_graph_handler(_FakeGraph()):
            cmp = Cmp()
            sv = cmp.sv
            s = sympy.Symbol("s", integer=True, nonnegative=True)
            u = sympy.Symbol("u", integer=True)
            d = sympy.Symbol("d", integer=True, nonnegative=True)
            half = sympy.Rational(1, 2)
            # a positive occurrence takes n/d above and (n - d + 1)/d below
            self.assertEqual(cmp._relax(FloorDiv(s, 2), True), s * half)
            self.assertEqual(cmp._relax(FloorDiv(s, 2), False), (s - 1) * half)
            # a negative one swaps them
            self.assertEqual(cmp._relax(-FloorDiv(s, 2), True), -(s - 1) * half)
            self.assertEqual(cmp._relax(s - FloorDiv(s, 2), False), s * half)
            # a non-negative factor keeps the direction, one of unknown sign
            # fails closed
            self.assertEqual(cmp._relax(s * FloorDiv(s, 2), True), s * s * half)
            self.assertIsNone(cmp._relax(u * FloorDiv(s, 2), True))
            # nested FloorDivs relax inside out
            self.assertEqual(cmp._relax(FloorDiv(FloorDiv(s, 2), 3), True), s / 6)
            # a denominator not proved >= 1 fails closed; with a range it is fine
            self.assertIsNone(cmp._relax(FloorDiv(s, d), True))
            sv.shape_env.var_to_range[d] = ValueRanges(1, 2**31)
            self.assertEqual(cmp._relax(FloorDiv(s, d), True), s / d)
            # Min / Max are monotone in their arguments; Mod and friends are
            # not handled
            self.assertEqual(cmp._relax(sympy.Max(s, FloorDiv(s, 2)), True), s)
            self.assertIsNone(
                cmp._relax(ModularIndexing(FloorDiv(s, 2) + 1, 1, 4), True)
            )
            self.assertIsNone(cmp._relax(FloorDiv(s, 2) ** 2, True))

    def test_cmp_max1_clamp_keeps_a_floordiv_of_unproved_sign(self):
        # x = 2s - 3 (s+1)//2 is -1 at s = 1 and 0 at s = 3; the old lower
        # bound s/2 dropped the Max(1, x) clamp for s >= 2
        from torch.utils._sympy.functions import Max as TMax

        with V.set_graph_handler(_FakeGraph()):
            cmp = Cmp()
            sv = cmp.sv
            s = sympy.Symbol("s", integer=True, positive=True)
            sv.shape_env.var_to_range[s] = ValueRanges(2, 2**31)
            x = 2 * s - 3 * FloorDiv(s + 1, 2)
            self.assertEqual(x.subs(s, 3), 0)
            self.assertFalse(cmp.leq(1, x))
            self.assertEqual(cmp.norm(TMax(1, x)), TMax(1, x))
            # x >= (s - 3)/2 >= 1 once s >= 5 (a second symbol: the sizevars
            # cache their verdicts per expression)
            s5 = sympy.Symbol("s5", integer=True, positive=True)
            sv.shape_env.var_to_range[s5] = ValueRanges(5, 2**31)
            x5 = 2 * s5 - 3 * FloorDiv(s5 + 1, 2)
            self.assertTrue(cmp.leq(1, x5))
            self.assertEqual(cmp.norm(TMax(1, x5)), x5)

    def test_derive_cache_hints_two_pass_program(self):
        # a synthetic program: pass 1 loads x[r, d] in a loop over d and keeps
        # a stat; pass 2 loads the same address again and stores a big
        # output; a second output is read back by a third pass. Rule: the
        # first load of a re-read address evict_last, its last load
        # evict_first, a never-re-read store above the L2 streams, the
        # read-back one does not; a buffer loaded once is a streamed input
        # (evict_first) in a program with body dims, nothing in a pointwise one
        from torch._inductor.schedule_tree.loopir import (
            derive_cache_hints,
            Dim,
            Load,
            Loop,
            Param,
            Program,
            Store,
            Value,
        )

        r, d = Dim("r", 8192), Dim("d", 50257)
        x = Param("x", "in", torch.bfloat16, [8192, 50257])
        w = Param("w", "in", torch.float32, [50257])
        big = Param("g", "out", torch.bfloat16, [8192, 50257])
        small = Param("s", "out", torch.float32, [8192])
        ir = sympy.Symbol("i_r", integer=True, nonnegative=True)
        idx = sympy.Symbol("i_d", integer=True, nonnegative=True)
        addr = ir * 50257 + idx
        v = [Value(i) for i in range(8)]
        l1 = Load(x, addr, None, 0.0, v[0])
        lw = Load(w, idx, None, 0.0, v[1])
        l2 = Load(x, addr, None, 0.0, v[2])
        lw2 = Load(w, idx, None, 0.0, v[3])
        s_small = Store(small, ir, v[4], None)
        s_big = Store(big, addr, v[5], None)
        l3 = Load(small, ir, None, 0.0, v[6])
        from torch._inductor.schedule_tree.loopir import GridDim, Index

        ixr, ixd = Index("r", r), Index("d", d)
        prog = Program(
            "p",
            [r, d],
            [x, w, big, small],
            indices=[ixr, ixd],
            body=[
                Loop(d, body=[l1, lw]),
                s_small,
                Loop(d, body=[l2, lw2, s_big]),
                l3,
            ],
            grid=[GridDim(r)],
        )
        derive_cache_hints(prog, 50 * 2**20)
        self.assertEqual((l1.eviction, l2.eviction), ("evict_last", "evict_first"))
        # the weight row's address has no grid dim: every program reads it,
        # so both its loads keep evict_last (cross-program reuse beats the
        # in-program last-read rule)
        self.assertEqual((lw.eviction, lw2.eviction), ("evict_last", "evict_last"))
        # the row's own slot, read once at the program's top: its address does
        # not move along the body's d (TritonKernel's broadcast rule): evict_last
        self.assertEqual(l3.eviction, "evict_last")
        # reuse is by buffer: a row read whole in one loop and in slices in
        # another (the MLA indexer) keeps the whole read, the partial last
        # read carries nothing; a load a loop does not move (its index has no
        # loop dim) is read every iteration and keeps too
        y = Param("y", "in", torch.bfloat16, [8192, 50257])
        c = Param("c", "in", torch.float32, [8192])
        ly1 = Load(y, addr, None, 0.0, Value(10))
        ly2 = Load(y, ir * 50257 + 64 + idx, None, 0.0, Value(11))
        lc = Load(c, ir, None, 0.0, Value(12))
        prog.body.extend([Loop(d, body=[ly1, lc]), Loop(d, body=[ly2])])
        derive_cache_hints(prog, 50 * 2**20)
        self.assertEqual(
            (ly1.eviction, ly2.eviction, lc.eviction),
            ("evict_last", None, "evict_last"),
        )
        del prog.body[-2:]
        # a buffer loaded once at an address that moves along the body's d:
        # nothing returns to its lines (TritonKernel's rule for the only load
        # of a buffer in a reduction); with d on the grid (a pointwise
        # program) the same load carries nothing
        lone = Load(y, addr, None, 0.0, Value(14))
        prog.body.append(Loop(d, body=[lone]))
        derive_cache_hints(prog, 50 * 2**20)
        self.assertEqual(lone.eviction, "evict_first")
        grid = [GridDim(r), GridDim(d)]
        poi = Program("q", [r, d], [y], indices=[ixr, ixd], body=[lone], grid=grid)
        derive_cache_hints(poi, 50 * 2**20)
        self.assertIsNone(lone.eviction)
        prog.body.pop()
        # a flattened grid of 32 rows x 128 batches whose address uses the
        # row slot alone: every batch re-reads the 32 rows, not a stream
        g, b = Dim("g", 128 * 32), Dim("b", 128)
        t = Param("t", "in", torch.float32, [32, 128])
        ig, ib = Index("g0", g, 1, 32), Index("b", b)
        part = Load(t, 128 * ig.sym + ib.sym, None, 0.0, Value(15))
        body = [Loop(b, body=[part])]
        rep = Program("u", [g, b], [t], indices=[ig, ib], body=body, grid=[GridDim(g)])
        derive_cache_hints(rep, 50 * 2**20)
        self.assertIsNone(part.eviction)
        ig.length = sympy.Integer(128 * 32)
        derive_cache_hints(rep, 50 * 2**20)
        self.assertEqual(part.eviction, "evict_first")
        # a sibling nest's dim the address does not move along (the MLA
        # indexer's weight loads beside the row's second nest): read again
        # along it, evict_last, whether the load sits in a loop or not
        e = Dim("e", 64)
        prog.dims.append(e)
        prog.indices.append(Index("e", e))
        lz = Load(c, ir + 1, None, 0.0, Value(13))
        prog.body.append(lz)
        derive_cache_hints(prog, 50 * 2**20)
        self.assertEqual(lz.eviction, "evict_last")
        prog.body.pop()
        prog.dims.pop()
        prog.indices.pop()
        # an address with no unit stride along any dim (a strided walk on
        # both) keeps evict_last on its own; one with unit stride along a
        # dim, even the grid's, is coalesced (TritonKernel's rule, derived)
        lcol = Load(x, idx * 8192 + ir * 2, None, 0.0, Value(9))
        prog.body.append(lcol)
        derive_cache_hints(prog, 50 * 2**20)
        self.assertEqual(lcol.eviction, "evict_last")
        prog.body.pop()
        derive_cache_hints(prog, 50 * 2**20)
        self.assertEqual(s_big.cache_modifier, ".cs")  # 823 MB, never loaded
        self.assertIsNone(s_small.cache_modifier)  # read back by the program
        # an output under the L2 streams nothing
        s_big.buf = Param("g2", "out", torch.bfloat16, [1024, 1024])
        derive_cache_hints(prog, 50 * 2**20)
        self.assertIsNone(s_big.cache_modifier)

    def test_padded_write_identity(self):
        # pyhpc / BERT: read back at the write's own index; identity map on
        # both slots, the padded split linked by the size default
        k = self._padded(
            _node(
                "op1",
                [(d0, 204), (d1, 5304)],
                [],
                [("y", 5312 * d0 + d1)],
                [("z", 5304 * d0 + d1)],
            )
        )
        self.assertIsNone(k.error, k.error)
        _, rmaps = k.read_maps[("op1", "y")]
        self.assertTrue(all(identity_map(rm) for rm in rmaps.values()))
        self.assertNotIn("recompute:op1.y", k.moves)

    @parametrize(
        "name,pw,index",
        [
            ("dense_view", [(d0, 204), (d1, 5304)], 5304 * d0 + d1),
            ("padded_width", [(d0, 204), (d1, 5312)], 5312 * d0 + d1),
            ("subrange_into_gap", [(d0, 204), (d1, 5300)], 5312 * d0 + d1 + 8),
            ("flat", [(d0, 204 * 5312)], d0),
        ],
        name_fn=lambda name, pw, index: name,
    )
    def test_padded_write_reads_gap(self, name, pw, index):
        # the gap is never written: a read decoded into it exceeds the slot
        # below the padded boundary, which no longer merges with the next
        write = d0 if len(pw) == 1 else pw[1][1] * d0 + d1
        k = self._padded(_node("op1", pw, [], [("y", index)], [("z", write)]))
        self.assertIn("reads y past atom l1", k.error or "")

    def test_padded_write_subrange(self):
        # columns [8, 5304) of the padded buffer: legal, a recompute map with
        # the offset on the column slot
        k = self._padded(
            _node(
                "op1",
                [(d0, 204), (d1, 5296)],
                [],
                [("y", 5312 * d0 + d1 + 8)],
                [("z", 5296 * d0 + d1)],
            )
        )
        self.assertIsNone(k.error, k.error)
        self.assertIn("recompute:op1.y", k.moves)
        _, rmaps = k.read_maps[("op1", "y")]
        (rm,) = rmaps.values()
        self.assertEqual(sorted(str(off) for off, _, _, _ in rm.values()), ["0", "8"])

    def _shifted_reader(self, producers):
        # op1 reads columns [8, 5304) of op0's y, as test_padded_write_subrange
        reader = _node(
            "op1",
            [(d0, 204), (d1, 5296)],
            [],
            [("y", 5312 * d0 + d1 + 8)],
            [("z", 5296 * d0 + d1)],
        )
        return self._kernel([*producers, reader])

    @parametrize("two_hop", (False, True))
    def test_shifted_read_refuses_a_producer_reading_a_mutated_storage(self, two_hop):
        # a read at other coordinates runs the producer's body again there
        # (and the pointwise members it reads from): the stored value only
        # when the body reads memory nothing in the kernel overwrites
        pw, x, y = [(d0, 204), (d1, 5304)], ("x", 5304 * d0 + d1), ("y", 5312 * d0 + d1)
        x2, w = ("x2", 5304 * d0 + d1), ("w", 5304 * d0 + d1)
        mutation = Member("op2", dict(pw), 2, [x], [x2], None, mutates={"x2": "x"})
        if two_hop:
            producers = [_node("op3", pw, [], [x], [w]), _node("op0", pw, [], [w], [y])]
        else:
            producers = [_node("op0", pw, [], [x], [y])]
        k = self._shifted_reader([*producers, mutation])
        why = f"{'op3' if two_hop else 'op0'} reads x, which the kernel overwrites"
        self.assertEqual(k.error, f"op1 reads y at other coordinates: {why}")

    def test_shifted_read_replays_a_producer_reading_a_fused_reduction(self):
        # the row's reduction is not replayed (its result is forwarded): a
        # producer reading it stays a function of its address, though the
        # kernel overwrites what the reduction read
        pw, x, v = [(d0, 204), (d1, 5304)], ("x", 5304 * d0 + d1), ("v", 5304 * d0 + d1)
        row = _node("op2", [(d0, 204)], [(d1, 5304)], [v], [("m", d0)], "sum")
        op0 = _node("op0", pw, [], [x, ("m", d0)], [("y", 5312 * d0 + d1)])
        v2 = ("v2", 5304 * d0 + d1)
        mutation = Member("op3", dict(pw), 2, [v], [v2], None, mutates={"v2": "v"})
        k = self._shifted_reader([row, op0, mutation])
        self.assertIsNone(k.error, k.error)
        self.assertIn("recompute:op1.y", k.moves)

    def test_shifted_read_of_a_store_with_a_mode(self):
        # no reader of a buffer stored with a mode is fused, at any coordinates
        pw, mode = [(d0, 204), (d1, 5304)], {"y": "atomic_add"}
        x, y = ("x", 5304 * d0 + d1), ("y", 5312 * d0 + d1)
        op0 = Member("op0", dict(pw), 2, [x], [y], None, store_modes=mode)
        k = self._shifted_reader([op0])
        self.assertEqual(k.error, "op1 reads y, a scatter of op0")

    def test_padded_write_flat_dense_merges(self):
        # the dense counterpart of the flat consumer: both slots merge
        k = self._padded(
            _node("op1", [(d0, 204 * 5304)], [], [("y", d0)], [("z", d0)]),
            write=5304 * d0 + d1,
        )
        self.assertIsNone(k.error, k.error)

    def test_padded_write_view3d(self):
        # demucs: a (4, 8, 1500) write at strides (12032, 1504, 1), the middle
        # boundary dense, read through a (32, 1500) view
        k = self._kernel(
            [
                _node(
                    "op0",
                    [(d0, 4), (d1, 8), (d2, 1500)],
                    [],
                    [("x", 12000 * d0 + 1500 * d1 + d2)],
                    [("y", 12032 * d0 + 1504 * d1 + d2)],
                ),
                _node(
                    "op1",
                    [(d0, 32), (d1, 1500)],
                    [],
                    [("y", 1504 * d0 + d1)],
                    [("z", 1500 * d0 + d1)],
                ),
            ]
        )
        self.assertIsNone(k.error, k.error)
        _, rmaps = k.read_maps[("op1", "y")]
        self.assertTrue(all(identity_map(rm) for rm in rmaps.values()))

    def test_padded_write_stride2(self):
        # a stride-2 innermost write: the same addresses decode, an odd offset
        # falls between the strides, a unit-stride read fits no slot
        def pair(read):
            return self._kernel(
                [
                    _node(
                        "op0",
                        [(d0, 64), (d1, 100)],
                        [],
                        [("x", 100 * d0 + d1)],
                        [("y", 256 * d0 + 2 * d1)],
                    ),
                    _node(
                        "op1",
                        [(d0, 64), (d1, 100)],
                        [],
                        [("y", read)],
                        [("z", 100 * d0 + d1)],
                    ),
                ]
            )

        self.assertIsNone(pair(256 * d0 + 2 * d1).error)
        self.assertIn(
            "between the write's strides (offset 1)", pair(256 * d0 + 2 * d1 + 1).error
        )
        k = self._kernel(
            [
                _node(
                    "op0",
                    [(d0, 64), (d1, 100)],
                    [],
                    [("x", 100 * d0 + d1)],
                    [("y", 256 * d0 + 2 * d1)],
                ),
                _node(
                    "op1",
                    [(d0, 64), (d1, 200)],
                    [],
                    [("y", 256 * d0 + d1)],
                    [("z", 200 * d0 + d1)],
                ),
            ]
        )
        self.assertIn("fits no write slot", k.error)

    def test_padded_write_overlap(self):
        # strides below the span of the lower slot: not injective, by name
        k = self._kernel(
            [
                _node(
                    "op0",
                    [(d0, 64), (d1, 8)],
                    [],
                    [("x", 8 * d0 + d1)],
                    [("y", 4 * d0 + d1)],
                ),
                _node(
                    "op1",
                    [(d0, 64), (d1, 8)],
                    [],
                    [("y", 4 * d0 + d1)],
                    [("z", 8 * d0 + d1)],
                ),
            ]
        )
        self.assertIn(
            "write strides not provably disjoint at loop var l0 (stride 4 below 8)",
            k.error,
        )

    def test_padded_write_symbolic(self):
        # a dynamic row of s columns padded to 32*ceil(s/32): identity legal,
        # the dense view declined, no guard added
        g, s = self._symbolic_graph()
        stride = 32 * FloorDiv(s + 31, 32)
        with V.set_graph_handler(g):
            for read, legal in ((stride * d0 + d1, True), (s * d0 + d1, False)):
                k = Kernel(
                    [
                        _node(
                            "op0",
                            [(d0, 64), (d1, s)],
                            [],
                            [("x", s * d0 + d1)],
                            [("y", stride * d0 + d1)],
                        ),
                        _node(
                            "op1",
                            [(d0, 64), (d1, s)],
                            [],
                            [("y", read)],
                            [("z", s * d0 + d1)],
                        ),
                    ]
                )
                self.assertEqual(k.error is None, legal, k.error)
        self.assertEqual(g.sizevars.shape_env.guards, [])

    def test_q4_column_cast_not_in_row_chunk_kernel(self):
        # col-amax partial over row chunks, its finalize, and the column cast:
        # legal with column-owning programs, illegal on the row-chunk grid
        # (the cast would read a column amax other programs have not finished)
        with V.set_graph_handler(_FakeGraph()):
            k = Kernel(
                [
                    _node(
                        "op2",
                        [(d0, 32), (d1, 4096)],
                        [(d2, 128)],
                        [("x", 524288 * d0 + d1 + 4096 * d2)],
                        [("buf2", 4096 * d0 + d1)],
                        "max",
                    ),
                    _node(
                        "op3",
                        [(d0, 4096)],
                        [(d1, 32)],
                        [("buf2", d0 + 4096 * d1)],
                        [("buf3", d0)],
                        "max",
                    ),
                    _node(
                        "op4",
                        [(d0, 4096), (d1, 4096)],
                        [],
                        [("x", d0 + 4096 * d1), ("buf3", d0)],
                        [("buf4", 4096 * d0 + d1)],
                    ),
                ]
            )
            self.assertIsNone(k.error, k.error)
            chunk = k.by_name["op2"].parallel[0]
            self.assertEqual(k.sizes[chunk], 32)
            k.replan([chunk])
            self.assertIsNotNone(k.error)

    def test_masked_split_static(self):
        # 1000 rows in chunks of 128: the lowering's split column sum covers
        # 8 * 128 = 1024 rows and masks the tail; every row member is refined
        # to (chunk, row) with the ceil top, including op2, which touches none
        # of the split member's buffers
        k = self._kernel(
            [
                _node(
                    "op0",
                    [(d0, 1000)],
                    [(d1, 96)],
                    [("x", 96 * d0 + d1)],
                    [("s", d0)],
                    "sum",
                ),
                _node(
                    "op1",
                    [(d0, 8), (d1, 96)],
                    [(d2, 128)],
                    [("x", 12288 * d0 + d1 + 96 * d2), ("s", 128 * d0 + d2)],
                    [("part", 96 * d0 + d1)],
                    "sum",
                ),
                _node(
                    "op2",
                    [(d0, 1000), (d1, 96)],
                    [],
                    [("s", d0), ("w", d1)],
                    [("y", 96 * d0 + d1)],
                ),
            ]
        )
        self.assertIsNone(k.error, k.error)
        self.assertEqual([k.sizes[a] for a in k.grid], [8])
        for name in ("op0", "op2"):
            m = k.by_name[name]
            self.assertEqual(list(m.bounded), [d0])
            self.assertEqual(m.var_splits[d0], [(1, 128), (128, 1024)])
        self.assertEqual(list(k.by_name["op1"].bounded), [])

    @parametrize("rows", [30001, None])  # None: dynamic
    def test_masked_split_move(self, rows):
        # the split move on an unsplit column sum: 64-row chunks with a ceil
        # top, static ragged and dynamic (where 64 < rows is not provable)
        g = _FakeGraph()
        if rows is None:
            rows = sympy.Symbol("s7", integer=True, positive=True)
            g.sizevars.shape_env.var_to_range[rows] = ValueRanges(2, 10**9)
        with V.set_graph_handler(g):
            k = Kernel(
                [
                    _node(
                        "op0",
                        [(d0, rows)],
                        [(d1, 768)],
                        [("x", 768 * d0 + d1)],
                        [("buf0", d0)],
                        "sum",
                    ),
                    _node(
                        "op1",
                        [(d0, 768)],
                        [(d1, rows)],
                        [("x", d0 + 768 * d1), ("buf0", d1)],
                        [("buf1", d0)],
                        "sum",
                    ),
                ],
                split={("op1", 1): 64},  # op1's var 1 is d1
                grid_reduced={"op1": d1},
            )
        self.assertIsNone(k.error, k.error)
        chunks = FloorDiv(rows + 63, 64)
        self.assertEqual(len(k.grid), 1)
        self.assertEqual(k.sizes[k.grid[0]], chunks)
        for name in ("op0", "op1"):
            m = k.by_name[name]
            v = d0 if name == "op0" else d1
            self.assertEqual(list(m.bounded), [v])
            self.assertEqual(m.var_splits[v], [(1, 64), (64, 64 * chunks)])
        self.assertEqual(k.by_name["op1"].grid_reduced, [k.grid[0]])
        self.assertEqual(k.finalize, {k.grid[0]: "wrapper"})
        if rows == 30001:
            self.assertExpectedInline(
                k.show(),
                """\
loop vars {'l0': 64, 'l1': 469, 'l2': 768} grid ['l1'] finalize {'l1': 'wrapper'}
moves ['split:op1.d1', 'grid_reduce:op1.l1']
split node var op1.d1 -> (l1[469], l0[64])
  loop l0[64]:
    loop l2[768]:
      op0 (sum; par=['l1', 'l0'] red=['l2'])
    loop l2[768]:
      op1 (sum; par=['l2'] red=['l0'] red@grid=['l1'])""",
            )

    def test_grid_reduce_levels_do_not_accumulate(self):
        # one member list unified for several candidates (sides, fuse, each
        # grid_reduce spelling): every Kernel starts from no grid level, so a
        # partial is priced on this candidate's levels only (BB sum_sum_sum
        # dynamic: five candidates left a 15-atom partial, 1e17 MB added)
        members = [
            _node(
                "op0",
                [(d0, 4096)],
                [(d1, 768)],
                [("x", 768 * d0 + d1)],
                [("buf0", d0)],
                "sum",
            ),
            _node(
                "op1",
                [(d0, 768)],
                [(d1, 4096)],
                [("x", d0 + 768 * d1), ("buf0", d1)],
                [("buf1", d0)],
                "sum",
            ),
        ]
        for _ in range(3):
            k = Kernel(members, split={("op1", 1): 64}, grid_reduced={"op1": d1})
            self.assertIsNone(k.error, k.error)
            self.assertEqual(k.by_name["op1"].grid_reduced, [k.grid[0]])
        k = Kernel(members)
        self.assertEqual(k.by_name["op1"].grid_reduced, [])

    def test_dynamic_ceil_split(self):
        # rows [s] against the lowering's 256-way split with a ceil block B
        g = _FakeGraph()
        s = sympy.Symbol("s77", integer=True, positive=True)
        g.sizevars.shape_env.var_to_range[s] = ValueRanges(2, 10**9)
        B = FloorDiv(s + 255, 256)
        with V.set_graph_handler(g):
            k = Kernel(
                [
                    _node(
                        "op0",
                        [(d0, s)],
                        [(d1, 768)],
                        [("x", 768 * d0 + d1)],
                        [("buf0", d0)],
                        "sum",
                    ),
                    _node(
                        "op1",
                        [(d0, 256), (d1, 768)],
                        [(d2, B)],
                        [
                            ("x", 768 * B * d0 + d1 + 768 * d2),
                            ("buf0", B * d0 + d2),
                            ("w", d1),
                        ],
                        [("buf1", 768 * d0 + d1)],
                        "sum",
                    ),
                ]
            )
        self.assertIsNone(k.error, k.error)
        self.assertEqual(len(k.grid), 1)
        self.assertEqual(k.sizes[k.grid[0]], 256)
        self.assertEqual(list(k.by_name["op0"].bounded), [d0])

    def _symbolic_graph(self):
        g = _FakeGraph()
        s = sympy.Symbol("s77", integer=True, positive=True)
        g.sizevars.shape_env.var_to_range[s] = ValueRanges(2, 10**9)
        return g, s

    def test_symbolic_radix_terms(self):
        # ModularIndexing(p0*s + p2, 1, 1225*s) with p2 < s never wraps: the
        # mod is the identity, proved on the sum of the spans, no guard added
        g, s = self._symbolic_graph()
        index = 384 * ModularIndexing(d0 * s + d2, 1, 1225 * s) + d1
        ranges = {d0: 1225, d1: 384, d2: s}
        with V.set_graph_handler(g):
            cmp = Cmp()
            ts, const = terms(index, [d0, d1, d2], ranges, cmp)
            self.assertEqual(const, 0)
            self.assertEqual(
                {t.var: t.stride for t in ts}, {d0: 384 * s, d1: 1, d2: 384}
            )
            self.assertEqual(
                _norm_div(FloorDiv(2 * d0 + 1, 2 * s), OrderedSet([d0]), cmp),
                FloorDiv(d0, s),
            )
            # a wrapped read of a ceil-chunked split reduction still declines
            chunk = FloorDiv(1225 * s + 9, 10)
            wrapped = ModularIndexing(d0 * chunk + d2, 1, 1225 * s)
            with self.assertRaisesRegex(NotImplementedError, "non-separable"):
                terms(wrapped, [d0, d2], {d0: 10, d2: chunk}, cmp)
        self.assertEqual(g.sizevars.shape_env.guards, [])

    def test_symbolic_mod_with_divisor_terms(self):
        # nvfp4's packed read: with p1 < 2048 the low terms 2*p1 + 1 never
        # carry into 4096, so ModularIndexing(4096*p0 + 2*p1 + 1, 4096, s) is
        # ModularIndexing(p0, 1, s), and p0 < s drops the mod (the tree used to
        # leave the read opaque and decline the fusion)
        g, s = self._symbolic_graph()
        packed = ModularIndexing(4096 * d0 + 2 * d1 + 1, 4096, s)
        with V.set_graph_handler(g):
            cmp = Cmp()
            ts, const = terms(
                2 * d1 + 4096 * packed + 1, [d0, d1], {d0: s, d1: 2048}, cmp
            )
            self.assertEqual(const, 1)
            self.assertEqual(
                {t.var: (t.lo, t.hi, t.stride) for t in ts},
                {d0: (1, None, 4096), d1: (1, None, 2)},
            )
            ts, _ = terms(
                FloorDiv(2 * d1 + 1, 16) + 256 * packed,
                [d0, d1],
                {d0: s, d1: 2048},
                cmp,
            )
            self.assertEqual(
                {t.var: (t.lo, t.stride) for t in ts}, {d0: (1, 256), d1: (8, 1)}
            )
            # a wrapping high part stays a bounded split of p0
            ts, _ = terms(packed, [d0, d1], {d0: 2 * s, d1: 2048}, cmp)
            self.assertEqual([(t.var, t.hi) for t in ts], [(d0, s)])
            # negative controls: a carry (p1 < 2049), a negative low term (the
            # truncating division differs from the floor) and a constant of d
            for index, rng in [
                (packed, {d0: s, d1: 2049}),
                (
                    ModularIndexing(4096 * d0 - 2 * d1 + 4095, 4096, s),
                    {d0: s, d1: 2048},
                ),
                (
                    ModularIndexing(4096 * d0 + 2 * d1 + 4096, 4096, s),
                    {d0: s, d1: 2048},
                ),
            ]:
                with self.assertRaisesRegex(NotImplementedError, "non-separable"):
                    terms(index, [d0, d1], rng, cmp)
        self.assertEqual(g.sizevars.shape_env.guards, [])

    def test_exact_division_under_view_guard(self):
        # x.view(M // 32, 32, N) leaves Eq(4096*s, 131072*(s//32)) in the shape
        # env, which does not record Mod(s, 32) == 0; the comparator proves the
        # divisions exact from it and keeps integer spellings
        g = _FakeGraph()
        env = g.sizevars.shape_env
        s = env.create_symbol(4096, ConstantSource("s77"))
        si = env.create_symintnode(s, hint=4096)
        self.assertTrue(bool(4096 * si == 131072 * (si // 32)))
        n_guards = len(env.guards)
        with V.set_graph_handler(g):
            cmp = Cmp()
            for a, b in [
                (FloorDiv(s + 31, 32), FloorDiv(s, 32)),
                (32 * FloorDiv(s, 32), s),
                (FloorDiv(128 * s + 4095, 4096), FloorDiv(s, 32)),
                (4096 * FloorDiv(128 * s + 4095, 4096), 128 * s),
            ]:
                self.assertTrue(cmp.eq(a, b), (a, b))
            self.assertEqual(cmp.canon_size(FloorDiv(s + 31, 32)), FloorDiv(s, 32))
            self.assertEqual(
                cmp.canon_size(4096 * FloorDiv(128 * s + 4095, 4096)), 128 * s
            )
            self.assertEqual(cmp.div(s, 32), FloorDiv(s, 32))
            self.assertTrue(cmp.divides(32, s))
            self.assertTrue(cmp.divides(16, s))  # through the guard's 32
            self.assertFalse(cmp.divides(64, s))
            # a proof-only rational never reaches an index or a size: under a
            # function the exact quotient keeps its FloorDiv spelling
            for e in [
                32 * d0 * FloorDiv(FloorDiv(s, 32) + 1, 2),
                cmp.div(sympy.Min(64, FloorDiv(s, 32)), 1),
            ]:
                out = normalize_index(e, {d0: 8}, OrderedSet([d0]), cmp)
                self.assertTrue(
                    all(r.is_Integer for r in out.atoms(sympy.Rational)), out
                )
        self.assertEqual(len(env.guards), n_guards)
        # negative control: the same questions without the view's guard
        g2 = _FakeGraph()
        t = g2.sizevars.shape_env.create_symbol(4096, ConstantSource("t"))
        with V.set_graph_handler(g2):
            cmp = Cmp()
            self.assertFalse(cmp.eq(FloorDiv(t + 31, 32), FloorDiv(t, 32)))
            self.assertFalse(cmp.eq(32 * FloorDiv(t, 32), t))
            self.assertFalse(cmp.divides(32, t))
            self.assertFalse(cmp.divides(16, t))
            self.assertEqual(cmp.canon_size(32 * FloorDiv(t, 32)), 32 * FloorDiv(t, 32))

    def test_symbolic_place_split(self):
        # a transpose through a symbolic radix: op1 splits d0 at place s and
        # legality rewrites in splits FloorDiv(d0, s) / ModularIndexing(d0, 1, s)
        g, s = self._symbolic_graph()
        with V.set_graph_handler(g):
            k = Kernel(
                [
                    _node("op0", [(d0, 8 * s)], [], [("x", d0)], [("y", d0)]),
                    _node(
                        "op1",
                        [(d0, 8 * s)],
                        [],
                        [("y", d0)],
                        [("z", 8 * ModularIndexing(d0, 1, s) + FloorDiv(d0, s))],
                    ),
                ]
            )
        self.assertIsNone(k.error, k.error)
        self.assertEqual(sorted(map(str, k.sizes.values()), key=str), ["8", "s77"])
        self.assertEqual(g.sizevars.shape_env.guards, [])

    def test_symbolic_stride_spread_over_terms(self):
        # (128*p0 + p1)*(A + 1)*(B + 1) + p2 expands to several monomials per
        # var; terms() keeps one stride per var (test_batch_norm_2d_2 dynamic)
        g, s = self._symbolic_graph()
        s2 = sympy.Symbol("s53", integer=True, positive=True)
        g.sizevars.shape_env.var_to_range[s2] = ValueRanges(2, 10**9)
        hw = (FloorDiv(s - 1, 2) + 1) * (FloorDiv(s2 - 1, 2) + 1)
        with V.set_graph_handler(g):
            ts, const = terms(
                (128 * d0 + d1) * hw + d2, [d0, d1, d2], {d0: s, d1: 128, d2: hw}, Cmp()
            )
        self.assertEqual(const, 0)
        self.assertEqual({t.var: t.stride for t in ts}, {d0: 128 * hw, d1: hw, d2: 1})

    def test_opaque_read_keeps_the_kernel(self):
        # a read that does not separate (a wrapped expression of two node vars
        # with a symbolic modulus) is opaque: no breakpoints, the node still
        # unifies on its other accesses; the same read of an in-kernel producer
        # is refused by name, and an opaque write declines the member
        g, s = self._symbolic_graph()
        wrapped = ModularIndexing(320 * d0 + d1, 1, s) + 1225 * FloorDiv(
            320 * d0 + d1, s
        )
        with V.set_graph_handler(g):
            m = _node(
                "op1",
                [(d0, 4), (d1, 320)],
                [],
                [("x", wrapped), ("w", d1)],
                [("y", 320 * d0 + d1)],
            )
            self.assertIsNone(m.bad)
            k = Kernel([m])
            self.assertIsNone(k.error, k.error)
            # single-member input reads are opaque whether or not they parse
            self.assertEqual([a.opaque for a in m.accesses], [True, True, False])
            self.assertEqual(list(m.inconsistent), [])
            self.assertEqual(sorted(map(str, k.sizes.values())), ["320", "4"])
            k2 = Kernel(
                [
                    _node(
                        "op0",
                        [(d0, 4), (d1, 320)],
                        [],
                        [("a", 320 * d0 + d1)],
                        [("x", 320 * d0 + d1)],
                    ),
                    _node(
                        "op1",
                        [(d0, 4), (d1, 320)],
                        [],
                        [("x", wrapped)],
                        [("y", 320 * d0 + d1)],
                    ),
                ]
            )
            self.assertIn("through an opaque index", k2.error or "")
            bad = _node("op2", [(d0, 4), (d1, 320)], [], [("x", d1)], [("y", wrapped)])
            self.assertIn("non-separable", bad.bad or "")
        self.assertEqual(g.sizevars.shape_env.guards, [])

    def test_only_linking_reads_are_parsed(self):
        # a read links members when its buffer is written in the kernel or
        # read by two or more of them (the mix-order pair through x); a
        # read only one member makes is opaque by construction
        with V.set_graph_handler(_FakeGraph()):
            k = Kernel(
                [
                    _node(
                        "op0",
                        [(d0, 1024)],
                        [(d1, 1024)],
                        [("x", 1024 * d1 + d0)],
                        [("a", d0)],
                        "sum",
                    ),
                    _node(
                        "op1",
                        [(d0, 1024)],
                        [(d1, 1024)],
                        [("x", 1024 * d0 + d1), ("w", d1)],
                        [("b", d0)],
                        "sum",
                    ),
                ]
            )
            self.assertIsNone(k.error, k.error)
            by = k.by_name
            self.assertEqual(
                [(a.buf, a.opaque) for a in by["op0"].accesses if not a.is_write],
                [("x", False)],
            )
            self.assertEqual(
                [(a.buf, a.opaque) for a in by["op1"].accesses if not a.is_write],
                [("x", False), ("w", True)],
            )

    def test_size_default_aligns_unlinked_members(self):
        # three split partials of a BN backward read their shared input through
        # opaque wrapped indices: no parsed link, so the size default renames
        # each member's private loop vars onto the first member's, iter to
        # iter and reduce to reduce; the group then has one grid and one loop
        g, s = self._symbolic_graph()
        chunk = FloorDiv(49 * s + 24, 25)
        wrapped = 2560 * ModularIndexing(d0 * chunk + d2, 1, 49 * s) + d1
        with V.set_graph_handler(g):
            ms = [
                _node(
                    f"op{i}",
                    [(d0, 25), (d1, 2560)],
                    [(d2, chunk)],
                    [("x", wrapped), (f"w{i}", d1)],
                    [(f"buf{i}", 2560 * d0 + d1)],
                    "sum",
                )
                for i in range(3)
            ]
            k = Kernel(ms)
        self.assertIsNone(k.error, k.error)
        self.assertEqual([m.parallel for m in ms], [ms[0].parallel] * 3)
        self.assertEqual([m.reduced for m in ms], [ms[0].reduced] * 3)
        self.assertEqual(len(k.sizes), 3)
        self.assertEqual(g.sizevars.shape_env.guards, [])

    def test_size_default_aligns_components(self):
        # REALIZER_SHAPES.md arm 1, GPT-J's rotary shape: two pointwise pairs,
        # each linked inside (op8 reads op5's buf5, op9 op7's buf7), linked to
        # each other only through the table read on the position var d1. The
        # k pair's three other atoms are held by two members, so they were
        # never "private"; the component takes the q pair's atoms through its
        # anchor op7, and the kernel is one grid
        from torch.utils._sympy.functions import ModularIndexing as MI

        def pair(q, a, b, c, tab_index):
            idx = 256 * d0 + 4096 * d1 + d2
            return [
                _node(
                    f"op{5 + 2 * q}",
                    [(d0, 16), (d1, 128), (d2, 256)],
                    [],
                    [(a, idx), ("tab", tab_index)],
                    [(b, idx)],
                ),
                _node(
                    f"op{8 + q}",
                    [(d0, 16), (d1, 128), (d2, 256)],
                    [],
                    [(b, idx)],
                    [(c, 32768 * d0 + 256 * d1 + d2)],
                ),
            ]

        with V.set_graph_handler(_FakeGraph()):
            tab = 64 * d1 + MI(d2, 2, 32)
            k = Kernel(
                pair(0, "buf4", "buf5", "buf8", tab)
                + pair(1, "buf6", "buf7", "buf9", tab)
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(
                sorted(m for m in k.moves if m.startswith("size_default")),
                ["size_default:op7", "size_default:op9"],
            )
            self.assertEqual(k.by_name["op7"].parallel, k.by_name["op5"].parallel)
            self.assertEqual(k.by_name["op9"].parallel, k.by_name["op8"].parallel)
            # Inductor's three node ranges: the table term no longer splits
            # the lane var (an input has no place of its own)
            self.assertEqual(len(k.grid), 3, k.show())
            # negative control: the k pair reads the table through d2 at the
            # position var's place (the shared atom sits elsewhere): no rename
            k = Kernel(
                pair(0, "buf4", "buf5", "buf8", tab)
                + pair(1, "buf6", "buf7", "buf9", 64 * d2 + MI(d1, 2, 32))
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(
                [m for m in k.moves if m.startswith("size_default")], [], k.show()
            )

    def test_size_default_pointwise_into_reduction(self):
        # REALIZER_SHAPES.md arm 2: a pointwise anchor whose flat chain is
        # the reference's iter chain followed by its reduce chain takes the
        # reduce loop var (Inductor's numel == numel * rnumel); no dependency
        # clause, placement decides inside-the-loop vs after it
        N, R = 512, 32000

        def sdm(k):
            return sorted(m for m in k.moves if m.startswith("size_default"))

        with V.set_graph_handler(_FakeGraph()):
            # LM loss: the pointwise's vocab split is linked by nothing
            k = Kernel(
                [
                    _node("op0", [(d0, N)], [(d1, R)], [("t", d0)], [("s", d0)], "sum"),
                    _node(
                        "op1",
                        [(d0, N), (d1, R)],
                        [],
                        [("lsm", R * d0 + d1), ("t", d0), ("s", d0)],
                        [("o", R * d0 + d1)],
                    ),
                ]
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(sdm(k), ["size_default:op1 (r)"])
            self.assertEqual(
                k.by_name["op1"].parallel,
                k.by_name["op0"].parallel + k.by_name["op0"].reduced,
            )
            # BERT #001: a numel * rnumel pointwise with no dependency on the
            # reduction, the padded stride leaving its x split unlinked
            k = Kernel(
                [
                    _node(
                        "op797",
                        [(d0, 20005), (d1, 2048)],
                        [],
                        [("buf1", d0 + 20032 * d1)],
                        [("buf797", 2048 * d0 + d1)],
                    ),
                    _node(
                        "op802",
                        [(d0, 20005)],
                        [(d1, 2048)],
                        [("buf1", d0 + 20032 * d1)],
                        [("buf802", d0)],
                        "sum",
                    ),
                    _node(
                        "op803", [(d0, 20005)], [], [("buf802", d0)], [("buf803", d0)]
                    ),
                ]
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(sdm(k), ["size_default:op797 (r)"])
            self.assertEqual(
                k.by_name["op797"].parallel,
                k.by_name["op802"].parallel + k.by_name["op802"].reduced,
            )
            # partial link (mobilenet_v3's shape): the outer reduce split linked
            # through w, the inner one private; matched by flat place
            k = Kernel(
                [
                    _node(
                        "op0",
                        [(d0, 672)],
                        [(d1, 32), (d2, 49)],
                        [("x", 1568 * d0 + 49 * d1 + d2), ("w", d1)],
                        [("s", d0)],
                        "sum",
                    ),
                    _node(
                        "op1",
                        [(d0, 672), (d1, 32), (d2, 49)],
                        [],
                        [("y", 1568 * d0 + 49 * d1 + d2), ("w", d1), ("s", d0)],
                        [("o", 1568 * d0 + 49 * d1 + d2)],
                    ),
                ]
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(sdm(k), ["size_default:op1 (r)"])
            self.assertEqual(
                k.by_name["op1"].parallel,
                k.by_name["op0"].parallel + k.by_name["op0"].reduced,
            )
            # negative: a transposed epilogue (R outer, N inner) with no shared
            # read; Inductor's is_compatible refuses it, so no rename at all
            k = Kernel(
                [
                    _node("op0", [(d0, N)], [(d1, R)], [("t", d0)], [("s", d0)], "sum"),
                    _node(
                        "op1",
                        [(d0, R), (d1, N)],
                        [],
                        [("w", N * d0 + d1), ("s", d1)],
                        [("o", N * d0 + d1)],
                    ),
                ]
            )
            self.assertEqual(sdm(k), [], k.show())
            # negative: the reference would need a split ((2N, R/2) against
            # (N | R)): the residual, no rename
            k = Kernel(
                [
                    _node("op0", [(d0, N)], [(d1, R)], [("t", d0)], [("s", d0)], "sum"),
                    _node(
                        "op1",
                        [(d0, 2 * N), (d1, R // 2)],
                        [],
                        [("w", (R // 2) * d0 + d1)],
                        [("o", (R // 2) * d0 + d1)],
                    ),
                ]
            )
            self.assertEqual(sdm(k), [], k.show())
            # negative: a symbolic place Cmp.eq cannot prove: no rename, no guard
            s0, s1 = sympy.symbols("s0 s1", integer=True, positive=True)
            k = Kernel(
                [
                    _node(
                        "op0", [(d0, N)], [(d1, s0)], [("t", d0)], [("s", d0)], "sum"
                    ),
                    _node(
                        "op1",
                        [(d0, N), (d1, s1)],
                        [],
                        [("w", s1 * d0 + d1), ("s", d0)],
                        [("o", s1 * d0 + d1)],
                    ),
                ]
            )
            self.assertEqual(sdm(k), [], k.show())
            self.assertEqual(V.graph.sizevars.shape_env.guards, [])

    def test_input_has_no_base_point(self):
        # INDEX_EXPR_DIGITS.md: a buffer written outside the kernel has no
        # intrinsic place 1, so a term on an input refines its var only where
        # another access put a place inside its span. The rotary table term
        # (lo 2, hi 64 on a 256 var) and two flat readers of scale[p // 16]
        # keep whole vars, as Inductor's range tree does; in-kernel buffers,
        # a partial link and an aligned partner still split and link as before
        from torch.utils._sympy.functions import FloorDiv as FD, ModularIndexing as MI

        p0, p1, q0, q1 = sympy.symbols("p0 p1 q0 q1", integer=True, nonnegative=True)

        def splits(k, name, v):
            return [(str(p), str(q)) for p, q in k.by_name[name].var_splits[v]]

        def sdm(k):
            return sorted(m for m in k.moves if m.startswith("size_default"))

        with V.set_graph_handler(_FakeGraph()):

            def tab(v0, v1):
                return [
                    ("tab", 64 * v0 + MI(v1, 2, 32)),
                    ("tab", 32 + 64 * v0 + MI(v1, 2, 32)),
                ]

            k = Kernel(
                [
                    _node(
                        "A",
                        [(p0, 128), (p1, 256)],
                        [],
                        tab(p0, p1),
                        [("oa", 256 * p0 + p1)],
                    ),
                    _node(
                        "B",
                        [(p0, 128), (p1, 256)],
                        [],
                        tab(p0, p1),
                        [("ob", 256 * p0 + p1)],
                    ),
                ]
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(splits(k, "A", p1), [("1", "256")])
            self.assertEqual(splits(k, "B", p1), [("1", "256")])
            self.assertEqual(sdm(k), ["size_default:B"])
            k = Kernel(
                [
                    _node(
                        "A",
                        [(p0, 256)],
                        [],
                        [("scale", FD(p0, 16)), ("xa", p0)],
                        [("oa", p0)],
                    ),
                    _node(
                        "B",
                        [(q0, 256)],
                        [],
                        [("scale", FD(q0, 16)), ("xb", q0)],
                        [("ob", q0)],
                    ),
                ]
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(splits(k, "A", p0), [("1", "256")])
            self.assertEqual(splits(k, "B", q0), [("1", "256")])
            self.assertEqual(sdm(k), ["size_default:B"])
            # negative controls: an in-kernel producer keeps its place 1, so
            # the consumer's p // 8 still splits p at 8
            k = Kernel(
                [
                    _node("P", [(q0, 32)], [], [("x", q0)], [("s", q0)]),
                    _node("C", [(p0, 256)], [], [("s", FD(p0, 8))], [("o", p0)]),
                ]
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(splits(k, "C", p0), [("1", "8"), ("8", "256")])
            # the partial link w[p % 64] against a (8, 32) partner: the partner's
            # point 32 splits p and links the inner splits
            k = Kernel(
                [
                    _node(
                        "A",
                        [(p0, 256)],
                        [],
                        [("w", MI(p0, 1, 64)), ("x", p0)],
                        [("oa", p0)],
                    ),
                    _node(
                        "B",
                        [(q0, 8), (q1, 32)],
                        [],
                        [("w", 32 * q0 + q1), ("x", 32 * q0 + q1)],
                        [("ob", 32 * q0 + q1)],
                    ),
                ]
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(
                k.by_name["A"].split_atom[(p0, sympy.S.One)],
                k.by_name["B"].split_atom[(q1, sympy.S.One)],
            )
            # the rotary term against a (128, 32) partner reading the table
            # densely: full alignment, the lane split at 2 linked to the partner's
            k = Kernel(
                [
                    _node(
                        "A",
                        [(p0, 128), (p1, 256)],
                        [],
                        tab(p0, p1),
                        [("oa", 256 * p0 + p1)],
                    ),
                    _node(
                        "B",
                        [(q0, 128), (q1, 32)],
                        [],
                        [("tab", 64 * q0 + q1)],
                        [("ob", 32 * q0 + q1)],
                    ),
                ]
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(
                k.by_name["A"].split_atom[(p1, sympy.Integer(2))],
                k.by_name["B"].split_atom[(q1, sympy.S.One)],
            )

    def test_size_default_split_seed(self):
        # REALIZER_SHAPES.md arm 3 (resnet18's max-pool + BN apply): op17's
        # read of buf14 as [16, 64, 3136] splits op14's p0 into 64 x 16;
        # op15 reads the same input but writes its own buffer, so its p0
        # stays one split of 1024. The default asks for the split at the
        # first reference boundary; re-unified, the pieces match by flat
        # place and the kernel is one grid
        taps = [-113, -112, -111, -1, 0, 1, 111, 112, 113]
        src = 12544 * d0 + 224 * d1 + 2 * d2
        pool = [(d0, 1024), (d1, 56), (d2, 56)]

        def members():
            return [
                _node(
                    "op14",
                    pool,
                    [],
                    [("buf13", src + t) for t in taps],
                    [("buf14", 3136 * d0 + 56 * d1 + d2)],
                ),
                _node(
                    "op15",
                    pool,
                    [],
                    [("buf13", src + t) for t in taps],
                    [("buf15", 3136 * d0 + 56 * d1 + d2)],
                ),
                _node(
                    "op17",
                    [(d0, 16), (d1, 64), (d2, 3136)],
                    [],
                    [("buf14", 200704 * d0 + 3136 * d1 + d2)],
                    [("buf17", 200704 * d0 + d1 + 64 * d2)],
                ),
            ]

        with V.set_graph_handler(_FakeGraph()):
            k = Kernel(members())
            self.assertEqual(k.wanted_split, {("op15", 0): 64}, k.show())
            self.assertEqual([m for m in k.moves if m.startswith("size_default")], [])
            k = Kernel(members(), k.wanted_split, None, OrderedSet(k.wanted_split))
            self.assertIsNone(k.error, k.error)
            self.assertEqual(k.wanted_split, {})
            self.assertEqual(
                sorted(m for m in k.moves if m.startswith("size_default")),
                ["size_default:op15", "size_default:op15 (split 1024=16x64)"],
            )
            self.assertEqual(k.by_name["op15"].parallel, k.by_name["op14"].parallel)
            self.assertEqual(len(k.grid), 4, k.show())

    def test_size_default_respects_roles_and_links(self):
        # mix-order sum(0)/sum(1): both vars are linked through the parsed read
        # of x, nothing private, the default does not fire; a lonely member
        # whose iter split has only a reduce-sized match stays apart (an iter
        # split never joins a reduce loop var)
        with V.set_graph_handler(_FakeGraph()):
            k = Kernel(
                [
                    _node(
                        "op0",
                        [(d0, 1024)],
                        [(d1, 1024)],
                        [("x", 1024 * d1 + d0)],
                        [("a", d0)],
                        "sum",
                    ),
                    _node(
                        "op1",
                        [(d0, 1024)],
                        [(d1, 1024)],
                        [("x", 1024 * d0 + d1)],
                        [("b", d0)],
                        "sum",
                    ),
                ]
            )
            self.assertIsNone(k.error, k.error)
            ps = [k.by_name["op0"].parallel[0], k.by_name["op1"].parallel[0]]
            self.assertNotEqual(ps[0], ps[1])
            self.assertEqual(k.by_name["op0"].parallel[0], k.by_name["op1"].reduced[0])
            k2 = Kernel(
                [
                    _node(
                        "op0",
                        [(d0, 64)],
                        [(d1, 512)],
                        [("x", 512 * d0 + d1)],
                        [("a", d0)],
                        "sum",
                    ),
                    _node(
                        "op1",
                        [(d0, 512)],
                        [(d1, 64)],
                        [("y", 64 * d0 + d1)],
                        [("b", d0)],
                        "sum",
                    ),
                ]
            )
            m0, m1 = k2.members[0], k2.members[1]
            self.assertNotEqual(m0.parallel, m1.parallel)
            self.assertNotEqual(m0.reduced, m1.reduced)

    def test_symbolic_offset_read_map(self):
        # a consumer reading a producer's columns [s, 2s) of a (64, 4s) buffer:
        # the offset s decomposes over the write strides (4s, 1) as (0, s)
        # through Cmp, the read map carries it, no guard is added
        g, s = self._symbolic_graph()
        with V.set_graph_handler(g):
            k = Kernel(
                [
                    _node(
                        "op0",
                        [(d0, 64), (d1, 4 * s)],
                        [],
                        [("x", 4 * s * d0 + d1)],
                        [("y", 4 * s * d0 + d1)],
                    ),
                    _node(
                        "op1",
                        [(d0, 64), (d1, s)],
                        [],
                        [("y", 4 * s * d0 + d1 + s)],
                        [("z", s * d0 + d1)],
                    ),
                ]
            )
            self.assertIsNone(k.error, k.error)
            # unify cut the producer's 4s columns into (4, s): the offset s is
            # one step of the 4-split, zero on the others
            _, rmaps = k.read_maps[("op1", "y")]
            (rm,) = rmaps.values()
            offs = sorted(str(off) for off, _, _, _ in rm.values())
            self.assertEqual(offs, ["0", "0", "1"])
            self.assertEqual(sorted(map(str, k.sizes.values())), ["4", "64", "s77"])
            # an offset the strides cannot absorb symbolically is refused by name
            k2 = Kernel(
                [
                    _node(
                        "op0",
                        [(d0, 64), (d1, 4 * s)],
                        [],
                        [("x", 4 * s * d0 + d1)],
                        [("y", 4 * s * d0 + d1)],
                    ),
                    _node(
                        "op1",
                        [(d0, 64), (d1, s)],
                        [],
                        [("y", 4 * s * d0 + d1 + 5 * s)],
                        [("z", s * d0 + d1)],
                    ),
                ]
            )
            self.assertIn("past atom", k2.error or "")
        self.assertEqual(g.sizevars.shape_env.guards, [])

    def test_gathered_reads(self):
        # a gather of an input is an opaque read with the gather named; a
        # gather of an in-kernel producer is refused by name; a gathered write
        # declines the member
        ind = sympy.Symbol("indirect0", integer=True, nonnegative=True)
        with V.set_graph_handler(_FakeGraph()):
            m = _node(
                "op0",
                [(d0, 64), (d1, 96)],
                [],
                [("ids", d0), ("emb", 96 * ind + d1)],
                [("y", 96 * d0 + d1)],
            )
            k = Kernel([m])
            self.assertIsNone(k.error, k.error)
            self.assertEqual(
                [(a.buf, a.opaque, a.indirect) for a in m.accesses if not a.is_write],
                [("ids", True, False), ("emb", True, True)],
            )
            k2 = Kernel(
                [
                    _node(
                        "op0",
                        [(d0, 1000), (d1, 96)],
                        [],
                        [("w", 96 * d0 + d1)],
                        [("emb", 96 * d0 + d1)],
                    ),
                    _node(
                        "op1",
                        [(d0, 64), (d1, 96)],
                        [],
                        [("ids", d0), ("emb", 96 * ind + d1)],
                        [("y", 96 * d0 + d1)],
                    ),
                ]
            )
            self.assertIn("through a gathered index", k2.error or "")
            # a gathered write is a scatter: an opaque write, not a decline
            sc = _node("op2", [(d0, 64)], [], [("x", d0)], [("y", ind)])
            self.assertIsNone(sc.bad)
            self.assertEqual(sc.scatters, {"y": None})
            self.assertTrue(sc.accesses[0].opaque and sc.accesses[0].indirect)

    def test_scatter_proofs(self):
        # a write through a gathered address is an opaque write whose proofs
        # are names: no reader of the storage under any name, one writer, a
        # store mode Inductor spells; a producer read at identity still fuses
        # ahead of it; the mutation rule refuses old-value readers of a
        # storage overwritten through a gathered index
        ind = sympy.Symbol("indirect0", integer=True, nonnegative=True)

        def member(name, reads, writes, mutates=None, store_modes=None):
            return Member(
                name,
                {d0: 64, d1: 512},
                2,
                reads,
                writes,
                None,
                mutates=mutates or {},
                store_modes=store_modes or {},
            )

        with V.set_graph_handler(_FakeGraph()):
            ok = Kernel(
                [
                    member("op0", [("x", 512 * d0 + d1)], [("v", 512 * d0 + d1)]),
                    member(
                        "op1",
                        [("v", 512 * d0 + d1), ("ids", d0)],
                        [("out", 512 * ind + d1)],
                        {"out": "z"},
                        {"out": "atomic_add"},
                    ),
                ]
            )
            self.assertIsNone(ok.error, ok.error)
            self.assertEqual(
                ok.scatter_proofs,
                {
                    "out": {
                        "writer": "op1",
                        "mode": "atomic_add",
                        "names": ["out", "z"],
                        "storage": "z",
                    }
                },
            )
            self.assertEqual([m.name for m in ok.members], ["op0", "op1"])
            reader = Kernel(
                [
                    member(
                        "op1",
                        [("ids", d0), ("x", 512 * d0 + d1)],
                        [("out", 512 * ind + d1)],
                        {},
                        {"out": None},
                    ),
                    member("op2", [("out", 512 * d0 + d1)], [("y", 512 * d0 + d1)]),
                ]
            )
            self.assertIn("a scatter of op1", reader.error or "")
            old_value = Kernel(
                [
                    member("op0", [("z", 512 * d0 + d1)], [("y", 512 * d0 + d1)]),
                    member(
                        "op1",
                        [("ids", d0), ("x", 512 * d0 + d1)],
                        [("out", 512 * ind + d1)],
                        {"out": "z"},
                        {"out": "atomic_add"},
                    ),
                ]
            )
            # the scatter proofs refuse it first (a read of the storage under
            # its real name); the mutation rule's `not indirect` clause backs it
            self.assertIn("a scatter of op1", old_value.error or "")
            two = Kernel(
                [
                    member(
                        "op1",
                        [("ids", d0), ("x", 512 * d0 + d1)],
                        [("out", 512 * ind + d1)],
                        {"out": "z"},
                        {"out": "atomic_add"},
                    ),
                    member(
                        "op2",
                        [("ids", d0), ("x", 512 * d0 + d1)],
                        [("out2", 512 * ind + d1)],
                        {"out2": "z"},
                        {"out2": "atomic_add"},
                    ),
                ]
            )
            self.assertIsNotNone(two.error)
            mode = Kernel(
                [
                    member(
                        "op1",
                        [("ids", d0), ("x", 512 * d0 + d1)],
                        [("out", 512 * ind + d1)],
                        {},
                        {"out": "atomic_max"},
                    )
                ]
            )
            self.assertIn("store mode atomic_max", mode.error or "")

    def test_atomic_affine_store_is_never_read_in_kernel(self):
        # an atomic add at an injective affine address is a scatter for the
        # reader rule: a consumer of the buffer in the same kernel declines
        # (Inductor's mode_requires_synchronization; the lowering's store
        # cache holds the added value, not the sum); alone next to a sibling
        # it plans
        def atomic(name, reads, writes):
            return Member(
                name,
                {d0: 1024},
                1,
                reads,
                writes,
                None,
                store_modes={writes[0][0]: "atomic_add"},
            )

        with V.set_graph_handler(_FakeGraph()):
            k = Kernel(
                [
                    atomic("op0", [("x", d0)], [("y", d0)]),
                    _node("op1", [(d0, 1024)], [], [("y", d0)], [("z", d0)]),
                ]
            )
            self.assertIn("reads y, a scatter of op0", k.error or "")
            k = Kernel(
                [
                    atomic("op0", [("x", d0)], [("y", d0)]),
                    _node("op1", [(d0, 1024)], [], [("x", d0)], [("z", d0)]),
                ]
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(k.scatter_proofs["y"]["mode"], "atomic_add")

    def test_alias_one_name_per_storage(self):
        # a cat input written through a view (alias_of): legal alone and next
        # to ordinary members; a reader of the base, a mutator of the base and
        # a sibling view of the same base in one kernel are refused by name;
        # an alias writer that is also the old-value reader of a mutation is
        # an ordinary mutation edge
        def member(name, reads, writes, mutates=None, alias_of=None):
            return Member(
                name,
                {d0: 64},
                1,
                reads,
                writes,
                None,
                mutates=mutates or {},
                alias_of=alias_of or {},
            )

        with V.set_graph_handler(_FakeGraph()):
            ok = Kernel(
                [
                    member(
                        "op0", [("x", d0)], [("buf0", d0)], alias_of={"buf0": "cat"}
                    ),
                    member("op1", [("x", d0)], [("y", d0)]),
                ]
            )
            self.assertIsNone(ok.error, ok.error)
            self.assertEqual(ok.members[0].alias_of, {"buf0": "cat"})
            reader = Kernel(
                [
                    member(
                        "op0", [("x", d0)], [("buf0", d0)], alias_of={"buf0": "cat"}
                    ),
                    member("op1", [("cat", d0)], [("y", d0)]),
                ]
            )
            self.assertIn("share storage cat", reader.error or "")
            sibling = Kernel(
                [
                    member(
                        "op0", [("x", d0)], [("buf0", d0)], alias_of={"buf0": "cat"}
                    ),
                    member(
                        "op1", [("x", d0)], [("buf1", d0)], alias_of={"buf1": "cat"}
                    ),
                ]
            )
            self.assertIn("share storage cat", sibling.error or "")
            # two views of one base are allowed when their layouts prove them
            # disjoint: the base's strides form a mixed radix, each view has
            # them, its offset decomposes into splits inside the base, and
            # some dim's ranges are disjoint (cat's slices along the cat dim)
            base = ([8, 32, 14, 14], [6272, 196, 14, 1])

            def view(name, buf, off, reads=None, stride=None, base_=base):
                return Member(
                    name,
                    {d0: 8, d1: 3136},
                    2,
                    reads or [("x", 3136 * d0 + d1)],
                    [(buf, 6272 * d0 + d1)],
                    None,
                    alias_of={buf: "cat"},
                    alias_layout={buf: (off, [8, 16, 14, 14], stride or base[1])},
                    base_layout={buf: base_},
                )

            disjoint = Kernel([view("op0", "buf0", 0), view("op1", "buf1", 3136)])
            self.assertIsNone(disjoint.error, disjoint.error)
            self.assertEqual(
                disjoint.alias_disjoint, {("buf0", "buf1"): 1, ("buf1", "buf0"): 1}
            )
            for bad in (
                [view("op0", "buf0", 0), view("op1", "buf1", 1960)],  # overlap
                [view("op0", "buf0", 0), view("op1", "buf1", 0)],  # same view
                [  # not the base's strides
                    view("op0", "buf0", 0),
                    view("op1", "buf1", 3136, stride=[6272, 14, 196, 1]),
                ],
                [  # a non-injective base proves nothing
                    view("op0", "buf0", 0, base_=([8, 32, 14, 14], [6272, 196, 14, 2])),
                    view(
                        "op1", "buf1", 3136, base_=([8, 32, 14, 14], [6272, 196, 14, 2])
                    ),
                ],
            ):
                self.assertIn("share storage cat", Kernel(bad).error or "")
            # a reader of a sibling view (resolved to the base) needs the same
            # proof: disjoint plans, a read of the base's own name declines
            reader = Member(
                "op1",
                {d0: 8, d1: 3136},
                2,
                [("buf1", 6272 * d0 + d1)],
                [("z", 3136 * d0 + d1)],
                None,
                read_real={"buf1": "cat"},
                read_alias=["buf1"],
                alias_layout={"buf1": (3136, [8, 16, 14, 14], base[1])},
                base_layout={"buf1": base},
            )
            ok2 = Kernel([view("op0", "buf0", 0), reader])
            self.assertIsNone(ok2.error, ok2.error)
            self.assertEqual(list(ok2.alias_disjoint), [("buf0", "buf1")])
            mutator = Kernel(
                [
                    member(
                        "op0", [("x", d0)], [("buf0", d0)], alias_of={"buf0": "cat"}
                    ),
                    member("op1", [("x", d0)], [("buf1", d0)], mutates={"buf1": "cat"}),
                ]
            )
            self.assertIn("share storage cat", mutator.error or "")
            both = Kernel(
                [
                    member(
                        "op0",
                        [("rm", d0), ("x", d0)],
                        [("buf0", d0)],
                        alias_of={"buf0": "cat"},
                    ),
                    member(
                        "op1", [("buf0", d0)], [("buf1", d0)], mutates={"buf1": "rm"}
                    ),
                ]
            )
            self.assertIsNone(both.error, both.error)
            self.assertEqual(list(both.mutation_edges), [("op0", "op1", "rm")])

    def test_non_injective_access_is_opaque(self):
        # two terms at one stride (an unfold's i + j, overlapping windows) are
        # not splits of the buffer: the access is opaque, the member keeps
        # its structure from its ranges; no member may read such a write; a
        # window read of an input shared by two members plans (opaque input);
        # a size-1 term at the same stride is injective and stays a split map
        window = FloorDiv(d0, 3) + ModularIndexing(d0, 1, 3)
        with V.set_graph_handler(_FakeGraph()):
            m = _node(
                "op1", [(d0, 4089)], [], [("w", FloorDiv(d0, 3))], [("y", window)]
            )
            self.assertIsNone(m.bad)
            k = Kernel([m])
            self.assertIsNone(k.error, k.error)
            self.assertEqual([a.opaque for a in m.accesses if a.is_write], [True])
            self.assertEqual(list(map(str, k.sizes.values())), ["4089"])
            self.assertNotIn("opaque", " ".join(k.moves))
            k = Kernel(
                [
                    _node(
                        "op1",
                        [(d0, 4089)],
                        [],
                        [("w", FloorDiv(d0, 3))],
                        [("y", window)],
                    ),
                    _node("op2", [(d0, 1365)], [], [("y", d0)], [("z", d0)]),
                ]
            )
            self.assertIn("reads y, an opaque write of op1", k.error or "")
            k = Kernel(
                [
                    _node("op0", [(d0, 1365)], [], [("x", d0)], [("y", d0)]),
                    _node("op1", [(d0, 4089)], [], [("y", window)], [("z", d0)]),
                ]
            )
            self.assertIn("through an opaque index", k.error or "")
            shared = Kernel(
                [
                    _node(
                        "op0",
                        [(d0, 1000), (d1, 25)],
                        [],
                        [("x", d0 + d1)],
                        [("y", 25 * d0 + d1)],
                    ),
                    _node(
                        "op1",
                        [(d0, 1000), (d1, 25)],
                        [],
                        [("x", d0 + d1)],
                        [("z", 25 * d0 + d1)],
                    ),
                ]
            )
            self.assertIsNone(shared.error, shared.error)
            m = _node(
                "op0",
                [(d0, 1363), (d1, 3)],
                [],
                [("x", 3 * d0 + d1)],
                [("y", 3 * d0 + d1)],
            )
            self.assertEqual([a.opaque for a in m.accesses if a.is_write], [False])
            m = _node(
                "op0", [(d0, 1024), (d1, 1)], [], [("x", d0 + d1)], [("y", d0 + d1)]
            )
            self.assertEqual([a.opaque for a in m.accesses if a.is_write], [False])

    def test_whole_read_is_opaque(self):
        # a buffer read whole (ops.bucketize's boundaries: a StarDep) is an
        # opaque read with no index: legal on an input, refused through the
        # opaque-index clause when a member writes or mutates its storage,
        # and a read of the storage for the scatter rule
        def reader(name="op0"):
            return Member(
                name, {d0: 3072}, 1, [("v", d0), ("bounds", WHOLE)], [("o", d0)], None
            )

        with V.set_graph_handler(_FakeGraph()):
            k = Kernel([reader()])
            self.assertIsNone(k.error, k.error)
            acc = [a for a in k.members[0].accesses if a.buf == "bounds"]
            self.assertEqual([(a.opaque, a.terms) for a in acc], [(True, [])])
            k = Kernel(
                [
                    _node("opb", [(d0, 9999)], [], [("x", d0)], [("bounds", d0)]),
                    reader(),
                ]
            )
            self.assertIn("reads bounds through an opaque index", k.error or "")
            k = Kernel(
                [
                    Member(
                        "opb",
                        {d0: 9999},
                        1,
                        [("x", d0)],
                        [("b2", d0)],
                        None,
                        mutates={"b2": "bounds"},
                    ),
                    reader(),
                ]
            )
            self.assertIsNotNone(k.error)
            ind = sympy.Symbol("indirect0", integer=True, nonnegative=True)
            scatter = Member(
                "sc",
                {d0: 64},
                1,
                [("idx", d0)],
                [("buf5", ind)],
                None,
                mutates={"buf5": "buf2"},
                store_modes={"buf5": "atomic_add"},
            )
            whole_view = Member(
                "op0",
                {d0: 3072},
                1,
                [("v", d0), ("buf0", WHOLE)],
                [("o", d0)],
                None,
                read_real={"buf0": "buf2"},
                read_alias=["buf0"],
            )
            k = Kernel([whole_view, scatter])
            self.assertIn("reads buf5, a scatter of sc", k.error or "")

    def test_storage_of_one_definition(self):
        # one resolver behind Member.storage (read_real) and Param.storage:
        # the alias chain to its base, then the mutated storage's real name;
        # a cycle ends; a buffer aliasing several inputs ends the chain and
        # from_scheduler_node declines a member reading through it
        class _Buf:
            def __init__(self, *aliases):
                self.node, self._aliases = self, list(aliases)

            def get_inputs_that_alias_output(self):
                return self._aliases

        buf = _Buf

        class _Sched:
            name_to_buf = {
                "base": buf(),
                "view": buf("base"),
                "view2": buf("view"),
                "cyc_a": buf("cyc_b"),
                "cyc_b": buf("cyc_a"),
                "two": buf("base", "other"),
                "through_two": buf("two"),
            }
            mutation_real_name = {"base": "base_real"}

        s = _Sched()
        self.assertEqual(structure.alias_chain("base", s), [])
        self.assertEqual(structure.alias_chain("view2", s), ["view", "base"])
        self.assertEqual(structure.alias_chain("arg0_1", s), [])
        self.assertEqual(structure.storage_of("arg0_1", s), "arg0_1")
        self.assertEqual(structure.storage_of("view", s), "base_real")
        self.assertEqual(structure.storage_of("view2", s), "base_real")
        self.assertEqual(structure.alias_chain("cyc_a", s), ["cyc_b"])
        self.assertEqual(structure.storage_of("through_two", s), "two")
        self.assertEqual(structure.storage_of("two", s), "two")
        self.assertEqual(structure.storage_of("view", None), "view")

    def test_storage_resolution_is_total(self):
        # every rule compares storages: a read through a view of a storage
        # (read_real / read_alias) or under an earlier mutation's name is a
        # read of that storage for the scatter rule and the mutation rule; an
        # old-value reader through a view has no same-index proof and
        # declines, one under a chained name is an ordinary mutation edge
        ind = sympy.Symbol("indirect0", integer=True, nonnegative=True)
        with V.set_graph_handler(_FakeGraph()):
            scatter = Member(
                "sc",
                {d0: 64},
                1,
                [("idx", d0)],
                [("buf5", ind)],
                None,
                mutates={"buf5": "buf2"},
                store_modes={"buf5": "atomic_add"},
            )
            view_reader = Member(
                "d",
                {d0: 2048},
                1,
                [("buf0", 2047 - d0)],
                [("buf3", d0)],
                None,
                read_real={"buf0": "buf2"},
                read_alias=["buf0"],
            )
            k = Kernel([view_reader, scatter])
            self.assertIn("reads buf5, a scatter of sc", k.error or "")
            k = Kernel(
                [
                    Member(
                        "d",
                        {d0: 2048},
                        1,
                        [("buf0", d0)],
                        [("buf3", d0)],
                        None,
                        read_real={"buf0": "buf2"},
                        read_alias=["buf0"],
                    ),
                    Member(
                        "wm",
                        {d0: 2048},
                        1,
                        [("buf3", d0)],
                        [("buf5", d0)],
                        None,
                        mutates={"buf5": "buf2"},
                    ),
                ]
            )
            self.assertIn(
                "reads the old value of buf2 through its view buf0", k.error or ""
            )
            k = Kernel(
                [
                    Member(
                        "r",
                        {d0: 1024},
                        1,
                        [("buf3", d0)],
                        [("y", d0)],
                        None,
                        read_real={"buf3": "arg"},
                    ),
                    Member(
                        "w",
                        {d0: 1024},
                        1,
                        [("y", d0)],
                        [("buf7", d0)],
                        None,
                        mutates={"buf7": "arg"},
                        store_modes={"buf7": "atomic_add"},
                    ),
                ]
            )
            self.assertIn("reads buf7, a scatter of w", k.error or "")
            r = Member(
                "op0",
                {d0: 64},
                1,
                [("buf5", d0), ("x", d0)],
                [("buf0", d0)],
                None,
                read_real={"buf5": "rm"},
            )
            w = Member(
                "op1",
                {d0: 64},
                1,
                [("buf0", d0)],
                [("buf1", d0)],
                None,
                mutates={"buf1": "rm"},
            )
            k = Kernel([r, w])
            self.assertIsNone(k.error, k.error)
            self.assertEqual(list(k.mutation_edges), [("op0", "op1", "rm")])
            r = Member(
                "op0",
                {d0: 64},
                1,
                [("buf5", d0 + 1), ("x", d0)],
                [("buf0", d0)],
                None,
                read_real={"buf5": "rm"},
            )
            w = Member(
                "op1",
                {d0: 64},
                1,
                [("buf0", d0)],
                [("buf1", d0)],
                None,
                mutates={"buf1": "rm"},
            )
            self.assertIsNotNone(Kernel([r, w]).error)

    def test_several_old_value_readers(self):
        # two readers of the old value, both at the writer's index: two
        # mutation edges (Inductor's "one reading node" is the fused node the
        # readers already form); one of them at another index declines
        def member(name, reads, writes, mutates=None):
            return Member(name, {d0: 64}, 1, reads, writes, None, mutates=mutates or {})

        with V.set_graph_handler(_FakeGraph()):
            r1 = member("op0", [("rm", d0), ("x", d0)], [("buf0", d0)])
            r2 = member("op2", [("rm", d0), ("buf0", d0)], [("buf2", d0)])
            w = member("op1", [("buf2", d0)], [("buf1", d0)], {"buf1": "rm"})
            k = Kernel([r1, r2, w])
            self.assertIsNone(k.error, k.error)
            self.assertEqual(
                sorted(k.mutation_edges), [("op0", "op1", "rm"), ("op2", "op1", "rm")]
            )
            r2 = member("op2", [("rm", d0 + 1), ("buf0", d0)], [("buf2", d0)])
            self.assertIsNotNone(Kernel([r1, r2, w]).error)

    def test_renamed_read_is_the_new_value(self):
        # a body load of a mutated storage under the name the scheduler
        # renames to the mutating buffer (SchedulerNode.mutation_renames) is a
        # read of the writer's output: a producer edge, the natural placement
        # orders writer before reader; the same read without the rename is an
        # old-value read, placed before the writer; two writers of one
        # storage still decline, whichever name a reader uses (the writer's
        # own-name exception rests on one writer per storage)
        def writer():
            return Member(
                "op1",
                {d0: 64},
                1,
                [("x", d0)],
                [("buf1", d0)],
                None,
                mutates={"buf1": "buf0"},
            )

        with V.set_graph_handler(_FakeGraph()):
            reader = Member(
                "op2",
                {d0: 64},
                1,
                [("buf1", d0), ("y", d0)],
                [("buf2", d0)],
                None,
                read_real={"buf1": "buf0"},
            )
            reader.renamed_reads = {"buf0": "buf1"}
            k = Kernel([reader, writer()])
            self.assertIsNone(k.error, k.error)
            self.assertEqual([m.name for m in k.members], ["op1", "op2"])
            self.assertEqual(list(k.read_maps), [("op2", "buf1")])
            self.assertEqual(k.mutation_edges, {})
            old = Member(
                "op2", {d0: 64}, 1, [("buf0", d0), ("y", d0)], [("buf2", d0)], None
            )
            k = Kernel([writer(), old])
            self.assertIsNone(k.error, k.error)
            self.assertEqual([m.name for m in k.members], ["op2", "op1"])
            self.assertEqual(list(k.mutation_edges), [("op2", "op1", "buf0")])
            w2 = Member(
                "op3",
                {d0: 64},
                1,
                [("buf2", d0)],
                [("buf3", d0)],
                None,
                mutates={"buf3": "buf0"},
            )
            r3 = Member(
                "op4",
                {d0: 64},
                1,
                [("buf3", d0)],
                [("buf4", d0)],
                None,
                read_real={"buf3": "buf0"},
            )
            k = Kernel([writer(), reader, w2, r3])
            # declines before the two-writer rule is reached: r3's read of
            # buf3 is an old-value read against op1 (buf3 is not op1's name)
            # that the placement puts after op1; either rule pins the exception
            self.assertTrue(
                k.error
                and (
                    "overwritten by op1 and op3" in k.error
                    or "reads the old value of buf0 after op1" in k.error
                ),
                k.error,
            )

    def test_size_default_seeds_the_chain_of_the_anchors_total(self):
        # REALIZER_SHAPES.md arm 3, the dropout mask over a softmax row: the
        # mask's flat 68248 (unlinked: its span does not divide the padded
        # stride 68256) has the total numel * rnumel, so the seed comes from
        # `iter ++ reduce` (split at 8, reduce innermost), not from the
        # reference's iter chain (8531); re-unified, the mask joins the
        # reference's loops
        def members():
            return [
                _node(
                    "op0",
                    [(d0, 92), (d1, 8531)],
                    [(d2, 8)],
                    [("arg0", 68248 * d0 + d1 + 8531 * d2)],
                    [("buf0", 8544 * d0 + d1)],
                    "sum",
                ),
                _node(
                    "op3", [(d0, 92), (d1, 68248)], [], [], [("buf3", 68256 * d0 + d1)]
                ),
                _node(
                    "op4",
                    [(d0, 92), (d1, 8531), (d2, 8)],
                    [],
                    [("buf3", 68256 * d0 + 8 * d1 + d2), ("buf0", 8544 * d0 + d1)],
                    [("buf4", 68248 * d0 + 8 * d1 + d2)],
                ),
            ]

        with V.set_graph_handler(_FakeGraph()):
            k = Kernel(members())
            self.assertEqual(k.wanted_split, {("op3", 1): 8}, k.show())
            k = Kernel(members(), k.wanted_split, None, OrderedSet(k.wanted_split))
            self.assertIsNone(k.error, k.error)
            # op4 (pointwise, total numel * rnumel, unlinked here) takes arm 2
            # once op3's pieces are in place
            self.assertEqual(
                sorted(m for m in k.moves if m.startswith("size_default")),
                [
                    "size_default:op3 (r)",
                    "size_default:op3 (split 68248=8531x8)",
                    "size_default:op4 (r)",
                ],
            )
            self.assertEqual(k.by_name["op3"].parallel, k.by_name["op4"].parallel)
            op0 = k.by_name["op0"]
            self.assertEqual(
                OrderedSet(k.by_name["op3"].parallel),
                OrderedSet(op0.parallel + op0.reduced),
            )

    def test_mutation_same_index_rule(self):
        # BN running stats: op0 reads the old running mean (rm) per channel and
        # writes the blend to buf0; op1 copies buf0 into rm's storage (buf1
        # mutates rm). Legal: one writer, one reader of the old value at the
        # writer's index, reader placed first. A neighbour read of the old
        # value, a second writer, and a read placed after the write are refused.
        def member(name, reads, writes, mutates=None):
            return Member(name, {d0: 64}, 1, reads, writes, None, mutates=mutates or {})

        with V.set_graph_handler(_FakeGraph()):
            ok = Kernel(
                [
                    member("op0", [("rm", d0), ("mean", d0)], [("buf0", d0)]),
                    member("op1", [("buf0", d0)], [("buf1", d0)], {"buf1": "rm"}),
                ]
            )
            self.assertIsNone(ok.error, ok.error)
            self.assertEqual(list(ok.mutation_edges), [("op0", "op1", "rm")])
            self.assertEqual([m.name for m in ok.members], ["op0", "op1"])
            neighbour = Kernel(
                [
                    member("op0", [("rm", d0 + 1), ("mean", d0)], [("buf0", d0)]),
                    member("op1", [("buf0", d0)], [("buf1", d0)], {"buf1": "rm"}),
                ]
            )
            self.assertIn("past atom", neighbour.error or "")
            # reversed: same extent, another program's element
            reversed_ = Kernel(
                [
                    member("op0", [("rm", 63 - d0), ("mean", d0)], [("buf0", d0)]),
                    member("op1", [("buf0", d0)], [("buf1", d0)], {"buf1": "rm"}),
                ]
            )
            self.assertIsNotNone(reversed_.error)
            self.assertIn("rm", reversed_.error)
            twice = Kernel(
                [
                    member("op0", [("mean", d0)], [("buf0", d0)], {"buf0": "rm"}),
                    member("op1", [("buf0", d0)], [("buf1", d0)], {"buf1": "rm"}),
                ]
            )
            self.assertIn("overwritten by op0 and op1", twice.error or "")
            # the writer does not read the reader's output: order comes from
            # the mutation alone (the scheduler's WeakDep)
            unlinked = Kernel(
                [
                    member("op1", [("mean", d0)], [("buf1", d0)], {"buf1": "rm"}),
                    member("op0", [("rm", d0), ("w", d0)], [("y", d0)]),
                ]
            )
            self.assertIsNone(unlinked.error, unlinked.error)
            self.assertEqual([m.name for m in unlinked.members], ["op0", "op1"])

    def test_zero_index_is_a_constant(self):
        # a scalar read (index 0) is a constant term, not a non-separable one
        with V.set_graph_handler(_FakeGraph()):
            self.assertEqual(terms(sympy.S.Zero, [d0], {d0: 8}, Cmp()), ([], 0))
            m = _node(
                "op0", [(d0, 1024)], [], [("c", sympy.S.Zero), ("x", d0)], [("y", d0)]
            )
        self.assertIsNone(m.bad)

    def test_structure_is_hint_free(self):
        # structure and legality must be hint-invariant and guard-free; only
        # the realizers' scoring may read hints, through optimization_hint
        banned = re.compile(
            r"\bsize_hints?\(|\bguard_\w+\(|\bevaluate_expr\(|guarding_hint"
        )
        for name in ("structure", "legality", "lower", "realization", "tiling"):
            mod = importlib.import_module(f"torch._inductor.schedule_tree.{name}")
            hits = [
                ln for ln in inspect.getsource(mod).splitlines() if banned.search(ln)
            ]
            self.assertEqual(hits, [], name)

    def _wide_pad(self):
        from torch._inductor.loop_body import LoopBody
        from torch._inductor.schedule_tree import peel

        def pad(index, reduction_index):
            row, col = index
            value = V.ops.index_expr(col, torch.int64)
            pred = V.ops.logical_and(V.ops.ge(value, 16), V.ops.lt(value, 1472))
            value = V.ops.masked(
                pred, lambda: V.ops.load("x", 1456 * row + col - 16), 0.0
            )
            return V.ops.store("padded", 1488 * row + col, value)

        with inductor_config.patch(constant_and_index_propagation=False):
            body = LoopBody(pad, ([d0, d1], []), {d0: 64, d1: 1488}, [d0, d1], [])
        spec = peel.scan(body, d1, 1488, wide=True)
        self.assertIsNotNone(spec)
        self.assertEqual(spec.cuts, [0, 16, 1472, 1488])
        output = mock.Mock()
        output.get_name.return_value = "padded"
        output.get_mutations.return_value = []
        output.get_aliases.return_value = []
        snode = mock.Mock(
            _body=body,
            mutation_renames={},
            scheduler=types.SimpleNamespace(),
            read_writes=types.SimpleNamespace(reads=[]),
        )
        snode.get_name.return_value = "pad"
        snode.is_reduction.return_value = False
        snode.is_split_scan.return_value = False
        snode.get_outputs.return_value = [output]
        return snode, spec

    @parametrize("wide", (False, True))
    @parametrize("reader", ("none", "direct", "alias", "whole"))
    def test_wide_piece_boxes_and_kernel_refusal(self, wide, reader):
        snode, spec = self._wide_pad()
        with inductor_config.patch({"triton.schedule_tree_wide_side_pieces": wide}):
            member = Member.from_scheduler_node(snode, {d1: spec})
            if not wide:
                self.assertEqual(
                    member.bad,
                    "partition: a side piece of extent > 1 [0:16, 16:1472, 1472:1488]",
                )
                self.assertEqual(member.partition, {})
                self.assertEqual(member.ranges, {d0: 64, d1: 1488})
                self.assertTrue(all(a.ranges is None for a in member.accesses))
                plain = Member.from_scheduler_node(snode)
                self.assertEqual(member.accesses, plain.accesses)
                self.assertFalse(member.wide_sides)
                k = Kernel([member])
                self.assertEqual(k.error, f"pad: {member.bad}")
                self.assertEqual(k.sizes, {"l0": 64, "l1": 1488})
                self.assertEqual((k.grid, k.root), ([], []))
                return
            self.assertIsNone(member.bad)
            member.link(OrderedSet(["x"]))
            reads = [a for a in member.accesses if not a.is_write]
            self.assertEqual([(a.buf, a.index) for a in reads], [("x", 1456 * d0 + d1)])
            writes = {a.piece: a for a in member.accesses if a.is_write}
            self.assertEqual(sorted(writes), [0, 1, 2])
            for i, (lo, hi) in enumerate(spec.pieces):
                access = writes[i]
                self.assertEqual(access.index, 1488 * d0 + d1 + lo)
                self.assertEqual(access.ranges or member.ranges, {d0: 64, d1: hi - lo})
                self.assertEqual(
                    {t.var: t.stride for t in access.terms}, {d0: 1488, d1: 1}
                )
            row_sum = _node(
                "sum",
                [(d0, 64)],
                [(d1, 1456)],
                [("x", 1456 * d0 + d1)],
                [("sum_out", d0)],
                "sum",
            )
            members = [member, row_sum]
            reason = None
            if reader != "none":
                buf = "view" if reader == "alias" else "padded"
                index = WHOLE if reader == "whole" else 1488 * d0 + d1
                consumer = _node(
                    "reader",
                    [(d0, 64), (d1, 1488)],
                    [],
                    [(buf, index)],
                    [("out", 1488 * d0 + d1)],
                )
                if reader == "alias":
                    consumer.read_real["view"] = "padded"
                    consumer.read_alias.add("view")
                members.append(consumer)
                reason = "partition: reader reads output of wide member pad"
            with (
                inductor_config.patch("triton.schedule_tree_wide_side_pieces", False),
                mock.patch.object(structure, "unify", wraps=structure.unify) as unify,
            ):
                self.assertEqual(Kernel(members).error, reason)
                if reader == "none":
                    unify.assert_called_once()
                else:
                    unify.assert_not_called()

    @parametrize("reverse", (False, True))
    @inductor_config.patch("triton.schedule_tree_wide_side_pieces", True)
    def test_wide_main_alignment_and_placements(self, reverse):
        snode, spec = self._wide_pad()
        pad = Member.from_scheduler_node(snode, {d1: spec})
        row_sum = _node(
            "sum",
            [(d0, 64)],
            [(d1, 1456)],
            [("x", 1456 * d0 + d1)],
            [("sum_out", d0)],
            "sum",
        )
        members = [pad, row_sum]
        k = Kernel(members[::-1] if reverse else members)
        reason = None
        self.assertEqual(k.error, reason)
        (row,) = pad.atoms_of(d0)
        (col,) = pad.atoms_of(d1)
        self.assertEqual(row_sum.atoms_of(d1), [col])
        self.assertEqual(k.sizes[col], 1456)
        self.assertEqual(k.grid, [row])
        self.assertEqual(len(k.root), 3)
        main, *sides = k.root
        self.assertEqual(main.atom, col)
        self.assertEqual(
            sorted(leaf.member.name for leaf in main.children), ["pad", "sum"]
        )
        self.assertTrue(all(leaf.piece is None for leaf in main.children))
        expected = members[::-1] if reverse else members
        self.assertEqual(k.members, expected)
        self.assertEqual(len(k.by_name), 2)
        self.assertEqual(len(k.paths()), 2)
        self.assertEqual(
            [m.name for m in structure.leaves(structure.Loop(row, k.root))],
            [m.name for m in k.members],
        )
        pieces = k.side_pieces["pad"]
        self.assertEqual([p.index for p in pieces], [0, 2])
        private = OrderedSet(p.atom for p in pieces)
        self.assertEqual(len(private), 2)
        self.assertFalse(private & OrderedSet(k.grid))
        self.assertFalse(private & OrderedSet(k.pieces))
        self.assertFalse(private & OrderedSet(structure.min_strides(k.members)))
        for side, piece in zip(sides, pieces):
            self.assertEqual(side.atom, piece.atom)
            self.assertEqual(piece.extent, 16)
            self.assertEqual(k.sizes[piece.atom], 16)
            self.assertEqual(len(side.children), 1)
            (leaf,) = side.children
            self.assertIs(leaf.member, pad)
            self.assertIs(leaf.piece, piece)
        shown = k.show()
        self.assertEqual(shown.count("pad (pw;"), 3)
        self.assertEqual(shown.count("sum (sum;"), 1)
        self.assertEqual(shown.count("piece=d1:"), 2)
        k.replan(k.grid)
        self.assertEqual(k.error, reason)
        self.assertEqual(k.show(), shown)
        for side, piece in zip(k.root[1:], pieces):
            self.assertIs(side.children[0].piece, piece)
        k.replan(k.grid, k.root)
        self.assertEqual(k.error, "partition: wide sides with an explicit root")

    @parametrize("reverse", (False, True))
    @inductor_config.patch("triton.schedule_tree_wide_side_pieces", True)
    def test_wide_main_alignment_checks_every_read(self, reverse):
        snode, spec = self._wide_pad()
        pad = Member.from_scheduler_node(snode, {d1: spec})
        row_sum = _node(
            "sum",
            [(d0, 64)],
            [(d1, 1456)],
            [("x", 1456 * d0 + d1)],
            [("sum_out", d0)],
            "sum",
        )
        shifted = _node(
            "shifted",
            [(d0, 64), (d1, 1456)],
            [],
            [("x", 1456 * d0 + d1), ("x", 1456 * d0 + d1 + 1)],
            [("shift_out", 1456 * d0 + d1)],
        )
        members = [pad, row_sum, shifted]
        k = Kernel(members[::-1] if reverse else members)
        self.assertTrue(
            k.error and k.error.startswith("partition: main alignment via x:"),
            k.error,
        )
        self.assertIn("shifted reads x past atom", k.error)
        self.assertEqual(shifted.atoms_of(d1), pad.atoms_of(d1))
        self.assertEqual(k.root, [])

    @parametrize("mode", ("chunked", "replicated", "grid"))
    @inductor_config.patch("triton.schedule_tree_wide_side_pieces", True)
    def test_wide_piece_unsupported_placements(self, mode):
        snode, spec = self._wide_pad()
        pad = Member.from_scheduler_node(snode, {d1: spec})
        k = Kernel([pad])
        self.assertIsNone(k.error)
        grid = list(k.grid)
        if mode == "chunked":
            k.chunked = (grid, 16)
            k._chunked_root()
            reason = "partition: wide sides under a chunked root"
            self.assertEqual(k.error, reason)
        elif mode == "replicated":
            pad.replicated = grid
            reason = "partition: wide sides with replicated members"
        else:
            grid += pad.atoms_of(d1)
            reason = "partition: a wide side axis in the launch grid"
        k.replan(grid)
        self.assertEqual(k.error, reason)

    @parametrize("wide", (False, True))
    def test_wide_switch_keeps_unpartitioned_structure(self, wide):
        with inductor_config.patch("triton.schedule_tree_wide_side_pieces", wide):
            members = [
                _node(
                    "pw",
                    [(d0, 64), (d1, 1456)],
                    [],
                    [("x", 1456 * d0 + d1)],
                    [("out", 1456 * d0 + d1)],
                ),
                _node(
                    "sum",
                    [(d0, 64)],
                    [(d1, 1456)],
                    [("x", 1456 * d0 + d1)],
                    [("sum_out", d0)],
                    "sum",
                ),
            ]
            k = Kernel(members)
            self.assertIsNone(k.error)
            self.assertExpectedInline(
                k.show(),
                """\
loop vars {'l0': 64, 'l1': 1456} grid ['l0']
  loop l1[1456]:
    pw (pw; par=['l0', 'l1'] red=[])
    sum (sum; par=['l0'] red=['l1'])""",
            )

    def test_partition_piece_shares_the_atom(self):
        # a 1025-wide row cut at 1024: the main piece is the member's var and
        # unifies with another member's 1024 var through the shared read
        P, main, side = "P", 1088 * d0 + d1, 1088 * d0 + 1024
        op0 = Member(
            "op0",
            {d0: 32768, d1: 1024},
            1,
            [(P, main), (P, side)],
            [("s", d0)],
            "sum",
            partition={d1: Partition([0, 1024, 1025], 0)},
            pieces_of={(P, main): 0, (P, side): 1},
        )
        op1 = _node(
            "op1",
            [(d0, 32768), (d2, 1024)],
            [],
            [(P, 1088 * d0 + d2), ("s", d0)],
            [("y", 1024 * d0 + d2)],
        )
        k = Kernel([op0, op1])
        self.assertIsNone(k.error)
        self.assertEqual(op0.atoms_of(d1), op1.atoms_of(d2))
        atom = op0.atoms_of(d1)[-1]
        self.assertEqual(k.pieces[atom].cuts, [0, 1024, 1025])
        self.assertEqual(k.pieces[atom].offset, 0)
        self.assertIn("piece:op0.d1@[0:1024, 1024:1025]", k.moves)

    def test_partition_offset_and_index(self):
        # the small piece first: the main piece starts at 1 (in the addresses);
        # the lowering's var value is offset + slot
        from torch._inductor.schedule_tree.loopir import Dim, Index
        from torch._inductor.schedule_tree.lower import Leaf as LowerLeaf

        op0 = Member(
            "op0",
            {d0: 32768, d1: 1024},
            1,
            [("P", 1088 * d0 + d1 + 1), ("P", 1088 * d0)],
            [("s", d0)],
            "sum",
            partition={d1: Partition([0, 1, 1025], 1)},
            pieces_of={("P", 1088 * d0 + d1 + 1): 1, ("P", 1088 * d0): 0},
        )
        k = Kernel([op0])
        self.assertIsNone(k.error)
        atom = op0.atoms_of(d1)[-1]
        self.assertEqual(k.pieces[atom].offset, 1)
        self.assertEqual(k.pieces[atom].sides(), [0])
        ix = Index("l1", Dim("r0_", 1024))
        leaf = LowerLeaf(op0, [(d0, 32768, []), (d1, 1024, [ix])])
        self.assertEqual(leaf.exprs()[1], ix.sym + 1)

    def test_partition_piece_writes_are_disjoint(self):
        # one member writes a buffer in two pieces (the tile and the constant
        # column); an in-kernel reader of the main piece proves against that
        # write alone. Without the piece tags the two writes decline.
        def writer(tagged):
            main, side = 1088 * d0 + d1, 1088 * d0 + 1024
            return Member(
                "op0",
                {d0: 32768, d1: 1024},
                2,
                [("x", 1024 * d0 + d1)],
                [("P", main), ("P", side)],
                None,
                partition={d1: Partition([0, 1024, 1025], 0)},
                pieces_of={("P", main): 0, ("P", side): 1} if tagged else {},
            )

        reader = _node(
            "op1",
            [(d0, 32768), (d2, 1024)],
            [],
            [("P", 1088 * d0 + d2)],
            [("y", 1024 * d0 + d2)],
        )
        self.assertIsNone(Kernel([writer(True), reader]).error)
        err = Kernel([writer(False), reader]).error
        self.assertIsNotNone(err)
        self.assertIn("writes P 2 times", err)

    def test_rotated_frame(self):
        # a roll of another member's rows reads (a digit group's composite +
        # shift) mod the group's span. Behind the switch the reader's group
        # vars stand for the digits of that rotated composite, where the
        # producer's element sits, and every other use of a group var is its
        # digit of the composite rotated back
        n, a, b, c, k = 2, 2, 3, 4, 1
        p0, p1, p2, p3 = sympy.symbols("p0:4", integer=True, nonnegative=True)
        rows, row = a * b, b * p1 + p2
        rolled = ModularIndexing(row + k, 1, rows)
        store = ((p0 * b + p2) * a + p1) * c + p3
        flat = c * d0 + d1

        def kernel(h, s, extra=(), rtype=None, tail=()):
            pw, rd = [(p0, n), (p1, a), (p2, b)], [(p3, c)]
            reads = [("buf0", c * (rows * p0 + h) + p3), ("buf1", rows * p0 + s)]
            out = [("out", store if rtype is None else (p0 * b + p2) * a + p1)]
            reader = (pw, rd) if rtype else (pw + rd, [])
            return Kernel(
                [
                    _node(
                        "op0",
                        [(d0, n * rows), (d1, c)],
                        [],
                        [("x", flat)],
                        [("buf0", flat)],
                    ),
                    _node(
                        "op1",
                        [(d0, n * rows)],
                        [(d1, c)],
                        [("buf0", flat)],
                        [("buf1", d0)],
                        "sum",
                    ),
                    _node("op2", *reader, [*reads, *extra], out, rtype),
                    *tail,
                ]
            )

        off = kernel(rolled, rolled)
        self.assertIn("op2 reads buf0 through an opaque index", off.error)
        self.assertEqual(off.members[2].rotations, [])
        with inductor_config.patch("triton.schedule_tree_rotated_frame", True):
            k_on = kernel(rolled, rolled, extra=[("w", row)])
            self.assertIsNone(k_on.error)
            m = k_on.members[2]
            (rot,) = m.rotations
            self.assertEqual(rot, structure.Rotation(rolled, (p1, p2), (b, 1), rows, k))
            by_buf = {acc.buf: acc for acc in m.accesses}
            self.assertEqual(
                [by_buf[buf].opaque for buf in ("buf0", "buf1")], [False] * 2
            )
            self.assertEqual(by_buf["buf0"].index, c * (rows * p0 + row) + p3)
            self.assertTrue(by_buf["w"].opaque and by_buf["out"].opaque)
            body = m.body_values(m.vars, m.vars)
            touched = []
            for f1, f2 in itertools.product(range(a), range(b)):
                at = {p1: f1, p2: f2}
                back = (b * f1 + f2 - k) % rows
                own = {p1: back // b, p2: back % b}
                self.assertEqual({v: body[v].xreplace(at) for v in own}, own)
                self.assertEqual(body[rolled].xreplace(at), rolled.xreplace(own))
                self.assertEqual(by_buf["w"].index.xreplace(at), back)
                for f0, f3 in itertools.product(range(n), range(c)):
                    touched.append(by_buf["out"].index.xreplace({**at, p0: f0, p3: f3}))
            self.assertEqual(sorted(touched), list(range(n * rows * c)))

            wider = ModularIndexing(row + k, 1, 2 * rows)
            shift = sympy.Symbol("s0", integer=True, nonnegative=True)
            for part in (wider, ModularIndexing(row + shift, 1, rows)):
                err = kernel(part, part).error
                self.assertIn("op2 reads buf0 through an opaque index", err)
            other = ModularIndexing(row + k + 1, 1, rows)
            reader = _node("op3", [(d0, n * rows * c)], [], [("out", d0)], [("z", d0)])
            for made, why in (
                (kernel(rolled, row), "op2 reads buf1 off its rotated frame"),
                (kernel(rolled, other), "op2 has a var in two rotated groups"),
                (kernel(rolled, rolled, rtype="sum"), "op2 is not pointwise"),
                (
                    kernel(rolled, rolled, tail=[reader]),
                    "op3 reads the output of rotated op2",
                ),
            ):
                self.assertEqual(made.error, f"rotation: {why}")


class TestWindow(TestCase):
    def test_combine_dtype(self):
        self.assertEqual(window._combine_dtype("sum", torch.bfloat16), torch.float32)
        self.assertEqual(window._combine_dtype("sum", torch.float32), torch.float32)
        self.assertEqual(window._combine_dtype("sum", torch.int32), torch.int32)
        self.assertEqual(window._combine_dtype("max", torch.float16), torch.float16)
        self.assertEqual(window._combine_dtype("max", torch.bool), torch.bool)
        self.assertIsNone(
            window._combine_dtype("sum", torch.bool)
        )  # tl.sum widens the bit
        with inductor_config.patch({"triton.codegen_upcast_to_fp32": False}):
            self.assertIsNone(window._combine_dtype("sum", torch.float16))
            self.assertIsNone(window._combine_dtype("max", torch.bfloat16))
            self.assertEqual(window._combine_dtype("sum", torch.float32), torch.float32)

    def test_lattice(self):
        self.assertEqual(window._lattice([0, 1, 4, 5]), [(4, 2), (1, 2)])
        self.assertEqual(window._lattice(list(range(16))), [(1, 16)])
        self.assertEqual(window._lattice([0, 2, 4]), [(2, 3)])
        self.assertEqual(window._lattice([0, 1, 2, 16, 17, 18]), [(16, 2), (1, 3)])
        self.assertEqual(window._lattice([0, 16, 32, 1, 17, 33]), [(16, 3), (1, 2)])
        self.assertIsNone(window._lattice([0, 1, 3]))  # a gap
        self.assertIsNone(window._lattice([1, 2]))  # not anchored at the base
        self.assertIsNone(window._lattice([0, 1, 4]))  # a partial row


class TestLoopIR(TestCase):
    def test_rtypes_match_inductor(self):
        from torch._inductor import ir

        for name, rt in loopir.RTYPES.items():
            ident = ir.Reduction.default_accumulator(name, torch.float32)
            n = len(ident) if isinstance(ident, (tuple, list)) else 1
            if name.endswith("_with_value"):
                n = 2  # ir gives the value component's identity; the index is -1
            self.assertEqual(rt.arity, n, name)
            self.assertEqual(rt.identity(torch.float32), ident, name)
        self.assertEqual(loopir.RTYPES["sum"].acc_dtypes(torch.float16), torch.float32)
        self.assertEqual(loopir.RTYPES["sum"].acc_dtypes(torch.int8), torch.int32)

    def test_scan_rtype_names_the_combine(self):
        # the lowering names a scan's combine by its trace against the rtype
        # table: cumsum's ops.add is `sum`, cumprod's ops.mul is `prod`;
        # logcumsumexp's helper and cummax's ties-right argmax are no entry
        from torch._inductor import ir
        from torch._inductor.schedule_tree.lower import scan_rtype
        from torch._inductor.virtualized import ops as vops

        self.assertEqual(scan_rtype(lambda a, b: (vops.add(a[0], b[0]),), 1), "sum")
        self.assertEqual(scan_rtype(lambda a, b: (vops.mul(a[0], b[0]),), 1), "prod")
        self.assertIsNone(scan_rtype(lambda a, b: (vops.add(vops.exp(a[0]), b[0]),), 1))
        argmax = ir.get_reduction_combine_fn(
            "argmax", torch.float32, arg_break_ties_left=False
        )
        self.assertIsNone(scan_rtype(argmax, 2))

    def test_verify_scan_keeps_its_axis(self):
        grid = loopir.Dim("x", 32)
        tile = loopir.Dim("r0_", 512)
        prog = loopir.Program("p", [grid, tile], grid=[loopir.GridDim(grid)])
        v, s, k, i, sk, si = (prog.value() for _ in range(6))
        for x in (v, s, k, i, sk, si):
            x.dtype, x.dims = torch.float32, (grid, tile)
        prog.body = [
            loopir.Op("constant", (1.0, torch.float32), {}, v),
            loopir.Scan("sum", v, tile, s),
            loopir.Op("constant", (2.0, torch.float32), {}, k),
            loopir.Op("constant", (3.0, torch.float32), {}, i),
            loopir.Sort((k, i), tile, (sk, si), False, False),
        ]
        self.assertEqual(loopir.verify(prog, parity=True), [])
        self.assertIn("scan sum(%1, axis r0_[512])", prog.text())
        s.dims = (grid,)  # a scan result that drops its axis is a Reduce
        self.assertEqual(
            loopir.verify(prog, parity=True),
            [
                "scan sum %2: %1 spans more than the result",
                "scan sum %2: result drops r0_[512]",
            ],
        )
        # a broadcast operand (x[:, None] scanned over r) is within the result
        s.dims, v.dims = (grid, tile), (grid,)
        self.assertEqual(loopir.verify(prog, parity=True), [])
        other = loopir.Dim("r1_", 8)
        v.dims = (grid, tile, other)
        self.assertEqual(
            loopir.verify(prog, parity=True),
            ["scan sum %2: %1 spans more than the result"],
        )
        v.dims = (grid, tile)
        prog.body[1] = loopir.Scan("welford_reduce", v, tile, s)
        self.assertEqual(
            loopir.verify(prog, parity=True), ["scan welford_reduce %2: arity 3"]
        )

    def test_ranges_replays_value_range_analysis(self):
        # IR_PRIMITIVES step 8: ranges(prog) is ValueRangeAnalysis over the
        # IR: an index symbol ranges over [0, length), a constant is itself,
        # an op combines its args, a load is unknown (absent)
        from torch.utils._sympy.value_ranges import ValueRanges

        d = loopir.Dim("a0", 64)
        ix = loopir.Index("l0", d)
        prog = loopir.Program("p", [d], indices=[ix], grid=[loopir.GridDim(d)])
        with V.set_graph_handler(_FakeGraph()):
            i, c, s, ld = (prog.value() for _ in range(4))
            buf = loopir.Param("in0", "in", torch.float32, [64], [1])
            prog.body = [
                loopir.Op("index_expr", (ix.sym, torch.int32), {}, i),
                loopir.Op("constant", (3, torch.int32), {}, c),
                loopir.Op("add", (i, c), {}, s),
                loopir.Load(buf, ix.sym, None, 0.0, ld),
            ]
            rs = loopir.ranges(prog)
        self.assertEqual(rs[i], ValueRanges(0, 63))
        self.assertEqual(rs[c], ValueRanges(3, 3))
        self.assertEqual(rs[s], ValueRanges(3, 66))
        self.assertNotIn(ld, rs)
        # BoundVars' dominance: minimum over a load is unknown (dominated),
        # minimum over an unknown but non-dominated value still has a range
        # (T5's relative-position bucket: minimum(bucket, 31) is [-oo, 31])
        with V.set_graph_handler(_FakeGraph()):
            m1, u, m2 = (prog.value() for _ in range(3))
            prog.body += [
                loopir.Op("minimum", (ld, 31), {}, m1),
                loopir.Op("mystery", (s,), {}, u),  # no VRA handler: unknown
                loopir.Op("minimum", (u, 31), {}, m2),
            ]
            rs = loopir.ranges(prog)
        self.assertNotIn(m1, rs)
        self.assertNotIn(u, rs)
        self.assertEqual(rs[m2].upper, 31)

    def test_ranges_reads_symbol_ranges_at_call_time(self):
        # a symbolic Index length takes the shape env's range when ranges() is
        # called: refined between two calls, the second call sees the
        # refinement (evaluated under the kernel's guards, as BoundVars is)
        from torch.utils._sympy.value_ranges import ValueRanges

        s0 = sympy.Symbol("s0", integer=True, positive=True)
        d = loopir.Dim("a0", s0)
        ix = loopir.Index("l0", d)
        prog = loopir.Program("p", [d], indices=[ix], grid=[loopir.GridDim(d)])
        i = prog.value()
        prog.body = [loopir.Op("index_expr", (ix.sym, torch.int64), {}, i)]
        with V.set_graph_handler(_FakeGraph()):
            env = V.graph.sizevars.shape_env
            env.var_to_range[s0] = ValueRanges(2, 1000)
            self.assertEqual(loopir.ranges(prog)[i], ValueRanges(0, 999))
            env.var_to_range[s0] = ValueRanges(2, 100)
            self.assertEqual(loopir.ranges(prog)[i], ValueRanges(0, 99))

    def test_loop_tail_is_a_mask_in_the_body(self):
        # a loop dim has a tail iff a Mask of it is in the loop's body (the
        # lowering writes one exactly when the realization says so); no
        # stored bounds, no size-var proof
        d = loopir.Dim("r", 96)
        lp = loopir.Loop(d)
        self.assertFalse(lp.tailed())
        lp.body.append(loopir.Mask(d, loopir.Value(1, torch.bool, (d,))))
        self.assertTrue(lp.tailed())

    def test_verify_catches_carry_and_tail_errors(self):
        seq = loopir.Dim("a1", 96)
        tile = loopir.Dim("a2", 256)
        prog = loopir.Program("p", [seq, tile])
        init, acc, v, out, res, red = (prog.value() for _ in range(6))
        init.dims = acc.dims = out.dims = res.dims = (tile,)
        v.dims = (seq, tile)
        red.dims = ()
        for x in (init, acc, v, out, res, red):
            x.dtype = torch.float32
        lp = loopir.Loop(seq, [acc], [init], [], [out], [res])
        lp.body = [loopir.Fold("sum", acc, v, out)]  # no mask: an unguarded fold
        prog.body = [
            loopir.Splat(0.0, [tile], init),
            lp,
            loopir.Reduce("sum", res, [tile], red),
        ]
        undefined = ["fold sum: %3 used before its definition"]
        self.assertEqual(loopir.verify(prog, parity=True), undefined)
        v.dims = (tile,)
        prog.body.insert(0, loopir.Op("constant", (1.0, torch.float32), {}, v))
        self.assertEqual(loopir.verify(prog, parity=True), [])
        # a tailed loop (a Mask of its dim in the body) needs a guard on a
        # yield spanning its dim
        out.dims = (seq, tile)
        problems = loopir.verify(prog, parity=True)
        self.assertTrue(any("dims" in p for p in problems), problems)
        acc.dims = init.dims = res.dims = (seq, tile)
        mask = prog.value()
        mask.dtype, mask.dims = torch.bool, (seq,)
        lp.body.insert(0, loopir.Mask(seq, mask))
        problems = loopir.verify(prog, parity=True)
        self.assertEqual(problems, ["loop a1[96]: %4 has no tail guard"])
        lp.body[1].mask = mask
        self.assertEqual(loopir.verify(prog, parity=True), [])
        # a loop dim's mask lives in that loop's body
        prog.body.insert(0, lp.body.pop(0))
        self.assertEqual(
            loopir.verify(prog, parity=True),
            ["mask %7: loop dim a1[96] outside its loop"],
        )
        lp.body.insert(0, prog.body.pop(0))
        self.assertEqual(loopir.verify(prog, parity=True), [])

    def test_block_minimums_per_prefix(self):
        # a tile level's block is pinned through inductor_meta["min_blocks"]
        # on any prefix; the two-entry spelling keeps its behaviour and the
        # tile budget is restored by shrinking the other blocks
        from triton import Config

        from torch._inductor.runtime.triton_heuristics import (
            _enforce_reduction_config_block_minimums as enforce,
        )

        hints = {"x": 1024, "r0_": 1024, "r1_": 32}
        cfg = Config({"XBLOCK": 4, "R0_BLOCK": 64, "R1_BLOCK": 2}, num_warps=4)
        (out,) = enforce([cfg], hints, {"min_blocks": {"R1_BLOCK": 32}})
        self.assertEqual(out.kwargs, {"XBLOCK": 4, "R0_BLOCK": 4, "R1_BLOCK": 32})
        cfg = Config({"XBLOCK": 2, "R0_BLOCK": 128}, num_warps=4)
        (out,) = enforce([cfg], hints, {"min_xblock": 8, "min_rblock": 16})
        self.assertEqual(out.kwargs, {"XBLOCK": 8, "R0_BLOCK": 32})
        cfg = Config({"XBLOCK": 2, "R0_BLOCK": 128}, num_warps=4)
        (out,) = enforce([cfg], hints, {})
        self.assertEqual(out.kwargs, {"XBLOCK": 2, "R0_BLOCK": 128})
        # a pointwise config: floored the same way, and untouched without a
        # floor (Inductor's own pointwise kernels carry none)
        hints = {"x": 512, "y": 16}
        cfg = Config({"XBLOCK": 1024, "YBLOCK": 1}, num_warps=4)
        (out,) = enforce([cfg], hints, {"min_blocks": {"YBLOCK": 16}})
        self.assertEqual(out.kwargs, {"XBLOCK": 64, "YBLOCK": 16})
        cfg = Config({"XBLOCK": 1024, "YBLOCK": 1}, num_warps=4)
        (out,) = enforce([cfg], hints, {})
        self.assertEqual(out.kwargs, {"XBLOCK": 1024, "YBLOCK": 1})

    def test_config_candidates(self):
        from torch._inductor.schedule_tree.configs import candidates, ConfigInputs, Nest

        # the GPT-OSS sink backward: grid x = H, y = the 16-row chunk, one
        # nest with the B = 2 tile and the 1025-column lane loop r0_ (floor
        # 64 at bf16), step live 3 (two sum carries and the step's loads)
        inp = ConfigInputs(
            grid=[("x", 16, None), ("y", 16, 16)],
            nests=[Nest(tile=2, loops=("r0_",), live=3, floor=64)],
            hints={"r0_": 2048},
            lane=None,
            persistent=False,
            no_x_dim=False,
            programs=1024,
            sms=132,
            elem_bytes=2,
        )
        cfgs = candidates(inp)
        self.assertTrue(all(c["YBLOCK"] == 16 for c in cfgs))
        self.assertTrue(all(c["R0_BLOCK"] >= 64 for c in cfgs))
        # the primary pick: the widest lane under the budget (16 * 2 * L * 3
        # <= 32768 -> L <= 341: 256, the measured best; 512 spills) at the
        # smallest grid block that keeps 16 KB in flight, then its
        # num_stages 2 twin, then the per-nest and per-grid alternates
        self.assertEqual((cfgs[0]["XBLOCK"], cfgs[0]["R0_BLOCK"]), (1, 256))
        self.assertEqual(cfgs[1], {**cfgs[0], "num_stages": 2})
        self.assertTrue(all(c["XBLOCK"] <= 2 for c in cfgs))  # two waves of programs
        # the split channel statistics (BB_SLOW_ROWS.md): a 16-row chunk
        # pinned on y, a 32-channel lane on x, two spatial loops of 28 under
        # them. The chunk is the grid's block, not the nest's tile: the
        # innermost loop gets a real block (the 512-element slab per step was
        # a 2 KB dependent load, 784 of them per CTA)
        split = ConfigInputs(
            grid=[("x", 2048, None), ("y", 16, 16)],
            nests=[Nest(tile=1, loops=("r0_", "r1_"), live=3, floor=1)],
            hints={"r0_": 32, "r1_": 32},
            lane=("x", 32),
            persistent=False,
            no_x_dim=False,
            programs=8192,
            sms=132,
            elem_bytes=4,
        )
        cfgs = candidates(split)
        self.assertGreaterEqual(cfgs[0]["R1_BLOCK"], 8, cfgs)
        # mix-order's forced-mode BB rows: a chunk pinned on a grid dim of
        # extent 1 (one program). check_config refuses any block but 1 at
        # numel 1 (TritonKernel spells the index as a scalar): no candidate
        # offers a block above the dim's extent, pinned or not
        one = dataclasses.replace(
            inp,
            grid=[("x", 1, 32)],
            hints={"r0_": 64, "r1_": 64},
            programs=1,
            nests=[
                Nest(tile=1, loops=("r0_",), live=2, floor=1),
                Nest(tile=1, loops=("r1_",), live=2, floor=1),
            ],
        )
        cfgs = candidates(one)
        self.assertTrue(cfgs)
        self.assertTrue(all(c["XBLOCK"] == 1 for c in cfgs), cfgs)
        # the GPT-OSS sink backward's split plan: the lane grid dim is H = 16
        # with a 64-row floor (and the sink-grad store's floor above it):
        # the block is the whole dim, never an empty candidate list
        short = dataclasses.replace(
            inp,
            grid=[("x", 16, None), ("y", 16, 16)],
            lane=("x", 64),
            store_floor=("x", 128),
        )
        cfgs = candidates(short)
        self.assertTrue(cfgs)
        self.assertTrue(all(c["XBLOCK"] == 16 for c in cfgs), cfgs)
        # the dim1 mxfp8 cast (DIM1_TARGET.md): grid y = 512 row groups,
        # x = 16384 columns (the lane, 64 bf16 per line), a persistent tile
        # of 32 rows; the transposed fp8 store runs 32 B per row group, so
        # the output lane floors YBLOCK at 4. Both floors hold in one
        # program: the [128 x 64] band, with 4 warps beside the 8 (8192
        # elements a program: no one-warp entry; no 16-warp double of 8)
        band = ConfigInputs(
            grid=[("y", 512, None), ("x", 16384, None)],
            nests=[Nest(tile=32, loops=(), live=2, floor=1)],
            hints={},
            lane=("x", 64),
            persistent=True,
            no_x_dim=False,
            programs=32768,
            sms=132,
            elem_bytes=2,
            store_floor=("y", 4),
        )
        cfgs = candidates(band)
        self.assertEqual((cfgs[0]["YBLOCK"], cfgs[0]["XBLOCK"]), (4, 64), cfgs)
        self.assertTrue(all(c["YBLOCK"] == 4 and c["XBLOCK"] >= 64 for c in cfgs), cfgs)
        self.assertEqual(sorted({c["num_warps"] for c in cfgs}), [4, 8], cfgs)
        # the flat-grid MX dual cast (AO_dim0_dim1_mxfp8_floor): x indexes
        # 32 x 32 tiles, the e8m0 scale store runs one byte per tile along x,
        # so the store floor asks for 128 tiles (128 K elements) per program;
        # at 19b4d21389c9 the 64-tile candidates spilled (724 -> 892 us). The
        # floor is cut to MAX_PROGRAM_ELEMS of tile per program
        flat = ConfigInputs(
            grid=[("x", 262144, None)],
            nests=[Nest(tile=1024, loops=(), live=2, floor=1)],
            hints={},
            lane=None,
            persistent=True,
            no_x_dim=False,
            programs=262144,
            sms=132,
            elem_bytes=2,
            store_floor=("x", 128),
        )
        cfgs = candidates(flat)
        self.assertTrue(all(c["XBLOCK"] * 1024 <= 8192 for c in cfgs), cfgs)
        self.assertEqual(cfgs[0]["XBLOCK"], 8, cfgs)
        # a store run of 48 bytes asks for 2.67 rows: the floor is a power of
        # two (the integration sweep's R1_BLOCK = 10 and R0_BLOCK = 3 crashed
        # in Triton), and the generator's exit asserts every block is
        from torch._inductor.schedule_tree.configs import store_floor_of

        self.assertEqual(store_floor_of(("YBLOCK", 48, 1)), ("y", 4))
        self.assertEqual(store_floor_of(("YBLOCK", 13, 1)), ("y", 16))
        odd = dataclasses.replace(
            inp, grid=[("x", 16, None), ("y", 64, None)], store_floor=("y", 10)
        )
        cfgs = candidates(odd)
        self.assertTrue(all(c["YBLOCK"] in (16, 64) for c in cfgs), cfgs)
        # the held tile (the catalog's _tiled_hold, notes section 7): a lane
        # of rows on every var the member touches contiguously, the innermost
        # doubled until about two waves of programs; a var with no
        # contiguous access gets one row
        from torch._inductor.schedule_tree.configs import held_tile, persistent_programs

        dev = torch.device(GPU_TYPE)
        rows = held_tile([4096, 4096], 4, dev)
        self.assertEqual(rows[0], 32)
        self.assertGreaterEqual(rows[1], 32)
        programs = (4096 // rows[0]) * (4096 // rows[1])
        self.assertLessEqual(programs, 2 * persistent_programs(dev))
        self.assertGreater(programs * 2, 2 * persistent_programs(dev) // 2)
        self.assertEqual(held_tile([4096, 2048, 16], 2, dev, [False, True, True])[0], 1)
        self.assertEqual(held_tile([8, 8], 4, dev), [8, 8])
        self.assertLessEqual(len(cfgs), 8)
        self.assertEqual(len({tuple(sorted(c.items())) for c in cfgs}), len(cfgs))
        # sibling nests do not add: the held move's replicated 1024-partial
        # finalize beside its 4096-column stream, each at its own widest
        # block (one shot for the finalize), the stream's budget untouched
        held = ConfigInputs(
            grid=[("x", 2048, None)],
            nests=[
                Nest(tile=1, loops=("r0_",), live=2, floor=32),
                Nest(tile=1, loops=("r1_",), live=2),
            ],
            hints={"r0_": 4096, "r1_": 1024},
            lane=None,
            persistent=False,
            no_x_dim=True,
            programs=2048,
            sms=132,
        )
        cfgs = candidates(held)
        self.assertEqual((cfgs[0]["R0_BLOCK"], cfgs[0]["R1_BLOCK"]), (2048, 1024))
        self.assertTrue(all(c["XBLOCK"] == 1 for c in cfgs))
        # a persistent kernel varies the grid block while the program fits
        # REGS_PER_THREAD at the tile's warps (1024 x 3 live: 4 rows of
        # 16 elements per thread at 8 warps are 48, 8 rows 96 are not), then
        # the primary at one warp
        per = ConfigInputs(
            grid=[("x", 4096, None)],
            nests=[Nest(tile=1024, loops=(), live=3)],
            hints={},
            lane=None,
            persistent=True,
            no_x_dim=False,
            programs=4096,
            sms=132,
        )
        cfgs = candidates(per)
        self.assertTrue(all("R0_BLOCK" not in c for c in cfgs))
        self.assertEqual([c["XBLOCK"] for c in cfgs], [1, 2, 4, 1])
        self.assertEqual([c["num_warps"] for c in cfgs], [8, 8, 8, 1])
        # three grid trees: every candidate names ZBLOCK (Inductor's reduction
        # generator never does, which left it None in a 3-D split-move kernel)
        three = dataclasses.replace(
            inp, grid=[("x", 64, None), ("y", 16, 16), ("z", 8, None)]
        )
        cfgs = candidates(three)
        self.assertTrue(all(c["ZBLOCK"] == 1 and c["YBLOCK"] == 16 for c in cfgs))
        # a scalar grid keeps XBLOCK 1; a nest without a lane floor takes its
        # innermost loop from 1 up: 2048 under the budget
        scalar = ConfigInputs(
            grid=[("x", 64, None)],
            nests=[Nest(tile=2, loops=("r0_",), live=3)],
            hints={"r0_": 2048},
            lane=None,
            persistent=False,
            no_x_dim=True,
            programs=64,
            sms=132,
        )
        cfgs = candidates(scalar)
        self.assertTrue(all(c["XBLOCK"] == 1 for c in cfgs))
        self.assertEqual(cfgs[0]["R0_BLOCK"], 2048)
        # a small-work step (2 x 2048 = 4096 elements) offers 1 / 2 / 4 warps
        # the warps axis offers the counts whose per-thread state fits the
        # budget (a 4096-element step of 3 live values at 1 warp is 384 words
        # a thread: not offered; at 4 warps 96: offered)
        warps = {c["num_warps"] for c in cfgs}
        self.assertIn(4, warps, cfgs)
        self.assertNotIn(1, warps, cfgs)
        step = max(
            cfgs[0].get("XBLOCK", 1)
            * cfgs[0].get("YBLOCK", 1)
            * cfgs[0].get("R0_BLOCK", 1),
            1,
        )
        for c in cfgs:
            self.assertLessEqual(
                step * 3, configs.LOOP_STATE_BUDGET_PER_THREAD * 32 * c["num_warps"], c
            )
        # the output lane floor: the mxfp8 dim1 cast's transposed fp8 store
        # writes 32 B per program along x; XBLOCK >= 4 fills a 128 B line
        from torch._inductor.schedule_tree.configs import store_floor_of

        self.assertEqual(store_floor_of(("XBLOCK", 32, 1)), ("x", 4))
        self.assertEqual(store_floor_of(("XBLOCK", 64, 2)), ("x", 2))
        self.assertIsNone(store_floor_of(("XBLOCK", 256, 2)))
        dim1 = ConfigInputs(
            grid=[("x", 512, None)],
            nests=[Nest(tile=32, loops=(), live=3)],
            hints={},
            lane=None,
            persistent=True,
            no_x_dim=False,
            programs=512,
            sms=132,
            store_floor=("x", 4),
        )
        cfgs = candidates(dim1)
        self.assertTrue(all(c["XBLOCK"] >= 4 for c in cfgs), cfgs)
        # the fuzzer's seed 523 (var_mean over (N, W) of a padded [96, 8, 258]
        # tensor, 8 programs, the 512-wide (N, W) tile and the r1_ / r2_ loops):
        # with the welford's three outputs counted as one accumulator set
        # (live 7, not 13) the inner loop takes block 8, eight elements per
        # thread at 16 warps; at 13 the budget held it at 4 (the
        # no_block1_loop invariant's finding)
        fuzz523 = ConfigInputs(
            grid=[("x", 8, None)],
            nests=[Nest(tile=512, loops=("r1_", "r2_"), live=7)],
            hints={"r1_": 4, "r2_": 32},
            lane=None,
            persistent=False,
            no_x_dim=True,
            programs=8,
            sms=132,
        )
        cfgs = candidates(fuzz523)
        self.assertEqual((cfgs[0]["R2_BLOCK"], cfgs[0]["num_warps"]), (8, 16), cfgs)
        # the device grid: a 2^33-wide x needs XBLOCK >= 4 for its programs to
        # fit the 2^31 - 1 blocks of grid.x, in every candidate (BB
        # sum_sum_f0e3bbdfb32f reached Inductor's generator with a grid it
        # asserts on); a y of 2^17 needs YBLOCK >= 2 under 65535
        wide = ConfigInputs(
            grid=[("x", 1 << 33, None)],
            nests=[Nest(tile=1, loops=("r0_",), live=2, floor=64)],
            hints={"r0_": 4096},
            lane=("x", 64),
            persistent=False,
            no_x_dim=False,
            programs=1 << 33,
            sms=132,
        )
        cfgs = candidates(wide)
        self.assertTrue(all(c["XBLOCK"] >= 4 for c in cfgs), cfgs)
        tall = ConfigInputs(
            grid=[("x", 64, None), ("y", 1 << 17, None)],
            nests=[Nest(tile=1, loops=("r0_",), live=2, floor=64)],
            hints={"r0_": 4096},
            lane=("x", 64),
            persistent=False,
            no_x_dim=False,
            programs=64 << 17,
            sms=132,
        )
        cfgs = candidates(tall)
        self.assertTrue(all(c["YBLOCK"] >= 2 for c in cfgs), cfgs)
        from torch._inductor.schedule_tree.realization import launch_exceeds

        self.assertIsNone(launch_exceeds([("x", 1 << 33)], {}))
        self.assertIn("x", launch_exceeds([("x", 262775289991200)], {}) or "")
        self.assertIsNone(launch_exceeds([("y", 1 << 17)], {}))
        self.assertIn("y", launch_exceeds([("y", 1 << 17)], {"y": 1}) or "")

    def test_persistent_candidates_offer_one_warp(self):
        # a persistent kernel's primary above one warp is also offered at one
        # warp up to 32 x REGS_PER_THREAD elements a program, whatever
        # elems / 32 x live says against REGS_PER_THREAD: that
        # estimate does not order kernels by ptxas' register count (of 14 dev
        # kernels it excluded, 9 at 80 to 448 compile to 44 to 255 registers
        # without a spill, and the spilling ones start at 320).
        # mean_sum_60b7's kernel: 512 x 5 live is 80 a thread on one warp, its
        # list was the 4-warp primary alone, and one warp is 1.37x faster on
        # H100 (708 vs 974 us) and 1.46x on B200
        from torch._inductor.schedule_tree import configs
        from torch._inductor.schedule_tree.configs import candidates, ConfigInputs, Nest

        b60 = ConfigInputs(
            grid=[("x", 2097152, None)],
            nests=[Nest(tile=512, loops=(), live=5, floor=1)],
            hints={},
            lane=None,
            persistent=True,
            no_x_dim=True,
            programs=1152000,
            sms=132,
            elem_bytes=2,
            store_floor=("x", 32),
        )
        self.assertGreater(-(-512 // 32) * 5, configs.REGS_PER_THREAD)
        cfgs = candidates(b60)
        self.assertEqual([c["num_warps"] for c in cfgs], [4, 1], cfgs)
        self.assertEqual({**cfgs[1], "num_warps": 4}, cfgs[0])
        # amax_sum_1b3d's kernel (2048 x 5 live, 320 a thread): offered too;
        # it spills at one warp and the autotuner drops it there
        nests = [Nest(tile=2048, loops=(), live=4), Nest(tile=2048, loops=(), live=5)]
        b1b = dataclasses.replace(
            b60,
            grid=[("x", 2048, None)],
            nests=nests,
            programs=2048,
            elem_bytes=4,
            store_floor=None,
            no_x_dim=False,
        )
        self.assertEqual([c["num_warps"] for c in candidates(b1b)], [8, 1, 4])
        # above 32 x REGS_PER_THREAD elements a program there is no one-warp
        # entry: every dev kernel there loses at one warp (4096 elements:
        # 1978 spills and 8.5 s of compile on the worst)
        big = dataclasses.replace(b60, nests=[Nest(tile=4096, loops=(), live=2)])
        self.assertEqual([c["num_warps"] for c in candidates(big)], [8, 4])
        # the program the runtime compiles counts: sum_sum_sum_81f's 512-row
        # tile is 8192 elements once XBLOCK is raised to its floor of 16
        floored = dataclasses.replace(
            b60,
            grid=[("x", 4096, None)],
            nests=[Nest(tile=512, loops=(), live=8)],
            programs=4096,
            no_x_dim=False,
            store_floor=None,
            floors={"x": 16},
        )
        self.assertNotIn(1, [c["num_warps"] for c in candidates(floored)])
        self.assertIn(
            1,
            [
                c["num_warps"]
                for c in candidates(dataclasses.replace(floored, floors={}))
            ],
        )
        # a one-warp primary is not repeated
        small = dataclasses.replace(b60, nests=[Nest(tile=64, loops=(), live=2)])
        cfgs = candidates(small)
        self.assertEqual(cfgs[0]["num_warps"], 1)
        self.assertEqual(sum(c == cfgs[0] for c in cfgs), 1)

    def test_explicit_configs_entry(self):
        # the runtime takes the realization's list in place of its generator
        from torch._inductor.runtime.hints import DeviceProperties, ReductionHint
        from torch._inductor.runtime.triton_heuristics import (
            persistent_reduction,
            reduction,
        )

        dev = DeviceProperties("cuda", 0, 132, 90, 9, 65536, 2048, 1024, 32)
        meta = {"signature": {"xnumel": "i32"}, "device": dev}
        given = [
            {"XBLOCK": 1, "R0_BLOCK": 256, "num_warps": 4, "num_stages": 1},
            {"XBLOCK": 2, "R0_BLOCK": 64, "num_warps": 2, "num_stages": 2},
        ]
        for entry in (reduction, persistent_reduction):
            out = entry(
                {"x": 64, "r0_": 2048},
                ReductionHint.INNER,
                meta,
                "f.py",
                {},
                return_configs=True,
                configs=given,
            )
            got = [
                {**c.kwargs, "num_warps": c.num_warps, "num_stages": c.num_stages}
                for c in out
            ]
            self.assertEqual(got, given, entry.__name__)

    def test_runtime_default_path_unchanged(self):
        # without a `configs` list the entry points are Inductor's generator,
        # config for config; only the tree's Adapter writes `configs=`
        from torch._inductor.runtime.hints import DeviceProperties, ReductionHint
        from torch._inductor.runtime.triton_heuristics import (
            _persistent_reduction_configs,
            _reduction_configs,
            persistent_reduction,
            reduction,
            unique_configs,
        )

        dev = DeviceProperties("cuda", 0, 132, 90, 9, 65536, 2048, 1024, 32)
        meta = {"signature": {"xnumel": "i32"}, "device": dev}
        for hints in ({"x": 4096, "r0_": 1024}, {"x": 64, "r0_": 128, "r1_": 32}):
            for hint in (ReductionHint.INNER, ReductionHint.DEFAULT):
                imeta = {"num_load": 2, "num_reduction": 1, "reduction_hint": hint}
                want = _reduction_configs(
                    size_hints=dict(hints), inductor_meta=dict(imeta), triton_meta=meta
                )
                got = reduction(
                    dict(hints), hint, meta, "f.py", dict(imeta), return_configs=True
                )
                self.assertEqual(
                    [str(c) for c in got], [str(c) for c in unique_configs(want)]
                )
                want = _persistent_reduction_configs(
                    dict(hints), hint, dict(imeta), meta
                )
                got = persistent_reduction(
                    dict(hints), hint, meta, "f.py", dict(imeta), return_configs=True
                )
                self.assertEqual(
                    [str(c) for c in got], [str(c) for c in unique_configs(want)]
                )
        with inductor_config.patch({"triton.schedule_tree_fusion": False}):
            torch._dynamo.reset()
            x = torch.randn(512, 1024, device=GPU_TYPE)
            _, codes = run_and_get_code(
                torch.compile(lambda x: (x.sum(1), x.softmax(1))), x
            )
        self.assertIn("@triton_heuristics.", codes[0])
        self.assertNotIn("configs=[", codes[0])
        self.assertNotIn("R2_", codes[0])

    def test_decline_kinds(self):
        # the kind is decided where the decline is made, not read off its text
        rec = fusion.ShadowRecord(["op0"], "fallback", "op0: ops.sort")
        self.assertEqual((rec.kind, rec.why), ("unsupported", "op0: ops.sort"))
        rec = fusion.ShadowRecord(["op0"], "fallback", fusion.Decline("x", "illegal"))
        self.assertEqual((rec.kind, rec.why), ("illegal", "x"))
        self.assertEqual(fusion.ShadowRecord(["op0"], "tree").kind, "")
        self.assertEqual(fusion.kind_of("plain text"), "unsupported")
        self.assertEqual(fusion.kind_of(fusion.Decline("e", "internal")), "internal")
        # the composite of a legality decline keeps its kind
        why = fusion.Decline("op1 reads y between the write's strides", "illegal")
        self.assertEqual(
            fusion.kind_of(fusion.Decline(f"{why}; split p1: no", fusion.kind_of(why))),
            "illegal",
        )
        # the producers: an injected planning error is internal, and raised
        # under strict
        boom = KeyError("r1_[2048]")
        planning = mock.patch.object(fusion, "plan_kernel", side_effect=boom)
        realizing = mock.patch.object(fusion, "realize_candidate", side_effect=boom)
        with planning, realizing:
            with inductor_config.patch({"triton.schedule_tree_strict": False}):
                for produce in (fusion.plan_or_decline, fusion.realize_or_decline):
                    plan, why = produce(None, [])
                    self.assertIsNone(plan)
                    self.assertEqual(fusion.kind_of(why), "internal")
                    self.assertTrue(str(why).startswith("internal error: KeyError"))
            with inductor_config.patch({"triton.schedule_tree_strict": True}):
                for produce in (fusion.plan_or_decline, fusion.realize_or_decline):
                    self.assertRaises(KeyError, produce, None, [])

    def test_verify_reload_after_loop(self):
        # a buffer stored inside a loop is complete for the program once the
        # loop closes: a later loop may read it back at another index (a
        # slice); while the loop is open only the same-index read-back is legal
        x = loopir.Dim("a0", 64)
        s1 = loopir.Dim("a1", 32)
        s2 = loopir.Dim("a2", 31)
        prog = loopir.Program("p", [x, s1, s2], grid=[loopir.GridDim(x)])
        buf = loopir.Param("buf0", "out", torch.float32, [64, 32], [32, 1])
        c, m1, m2, ld = (prog.value() for _ in range(4))
        c.dims, c.dtype = (x,), torch.float32
        ld.dims, ld.dtype = (x, s2), torch.float32
        m1.dims, m1.dtype = (s1,), torch.bool
        m2.dims, m2.dtype = (s2,), torch.bool
        i0, i1, i2 = (sympy.Symbol(f"i_l{k}") for k in range(3))
        l1 = loopir.Loop(
            s1, body=[loopir.Mask(s1, m1), loopir.Store(buf, 32 * i0 + i1, c, m1)]
        )
        l2 = loopir.Loop(
            s2,
            body=[
                loopir.Mask(s2, m2),
                loopir.Barrier(buf, 32 * i0 + i2 + 1, m2),
                loopir.Load(buf, 32 * i0 + i2 + 1, m2, 0.0, ld, False),
            ],
        )
        prog.body = [loopir.Op("constant", (1.0, torch.float32), {}, c), l1, l2]
        self.assertEqual(loopir.verify(prog, parity=True), [])
        self.assertIn("barrier buf0[32*i_l0 + i_l2 + 1], mask=%", prog.text())
        # a repeated read-back of the same value is a fence alone (the Load
        # is the record-time CSE's), here under an ops.masked predicate as
        # the second of two bodies under one pred (BARRIER_STATEMENT.md)
        pv, rv = prog.value(), prog.value()
        pv.dims, pv.dtype = (s2,), torch.bool
        rv.dims, rv.dtype = (x, s2), torch.float32
        l2.body.append(loopir.Op("constant", (True, torch.bool), {}, pv))
        fence = loopir.Barrier(buf, 32 * i0 + i2 + 1, m2)
        again = loopir.Masked(pv, [fence, loopir.Op("mul", (ld, c), {}, rv)], rv)
        l2.body.append(again)
        self.assertEqual(loopir.verify(prog, parity=True), [])
        # a fence for a read nobody makes (another mask), and a read-back
        # without its fence, are both reported
        again.body[0] = loopir.Barrier(buf, 32 * i0 + i2 + 1, m1)
        self.assertTrue(any("no read-back" in p for p in loopir.verify(prog)))
        l2.body.pop()
        l2.body.pop()
        del l2.body[1]  # the first read-back's fence
        self.assertTrue(any("read after" in p for p in loopir.verify(prog)))
        l2.body.insert(1, loopir.Barrier(buf, 32 * i0 + i2 + 1, m2))
        self.assertEqual(loopir.verify(prog, parity=True), [])
        # a load made in the loop body does not outlive the loop
        prog.body.append(loopir.Op("mul", (ld, c), {}, prog.value()))
        self.assertTrue(any("after the loop" in p for p in loopir.verify(prog)))
        prog.body.pop()
        l1.body.append(l2.body.pop())  # read back inside the storing loop, shifted
        prog.body.pop()
        l1.body.insert(1, loopir.Mask(s2, m2))
        self.assertTrue(
            any("read after" in p for p in loopir.verify(prog, parity=True))
        )

    def test_verify_masked_rules(self):
        # a value made in a Masked body is used later only as the result or
        # under the same predicate; a direct result is a Load carrying other;
        # a where-path body's loads keep the default other; no Loop inside
        x = loopir.Dim("a0", 64)
        prog = loopir.Program("p", [x], grid=[loopir.GridDim(x)])
        inp = loopir.Param("in0", "in", torch.float32, [64], [1])
        c, p0, ld, inner, out = (prog.value() for _ in range(5))
        for t in (c, ld, inner, out):
            t.dims, t.dtype = (x,), torch.float32
        p0.dims, p0.dtype = (x,), torch.bool
        i = sympy.Symbol("i_l0")
        m = loopir.Masked(p0, [loopir.Load(inp, i, None, 2.0, ld, False)], ld, True)
        prog.body = [
            loopir.Op("constant", (1.0, torch.float32), {}, c),
            loopir.Op("gt", (c, c), {}, p0),
            m,
            loopir.Op("add", (ld, c), {}, out),
        ]
        self.assertEqual(loopir.verify(prog, parity=True), [])
        self.assertIn("masked %2 direct -> %3:", str(prog))
        m.body.append(loopir.Op("neg", (ld,), {}, inner))
        prog.body.append(loopir.Op("add", (inner, c), {}, out))
        problems = loopir.verify(prog, parity=True)
        self.assertTrue(
            any("outside its masked scope" in p for p in problems), problems
        )
        prog.body.pop()
        prog.body.append(
            loopir.Masked(p0, [loopir.Op("add", (inner, c), {}, out)], out)
        )
        self.assertEqual(loopir.verify(prog, parity=True), [])  # same predicate: shared
        # a sibling body under a different predicate does not (TritonKernel's
        # CSE keys on the mask's name: no hit across predicates)
        q0 = prog.value()
        q0.dims, q0.dtype = (x,), torch.bool
        prog.body.append(loopir.Op("lt", (c, c), {}, q0))
        prog.body.append(loopir.Masked(q0, [loopir.Op("neg", (inner,), {}, out)], out))
        problems = loopir.verify(prog, parity=True)
        self.assertTrue(
            any("outside its masked scope" in p for p in problems), problems
        )
        prog.body.pop()
        prog.body.pop()
        # a body nested in the one that made the value sees it too
        p1 = prog.value()
        p1.dims, p1.dtype = (x,), torch.bool
        m.body.append(loopir.Op("and_", (p0, p0), {}, p1))
        m.body.append(loopir.Masked(p1, [loopir.Op("neg", (inner,), {}, out)], out))
        self.assertEqual(loopir.verify(prog, parity=True), [])
        m.body.pop()
        m.body.pop()
        # the inner value escapes once a Masked under the predicate returns it
        prog.body.append(loopir.Masked(p0, [], inner, True))
        prog.body.append(loopir.Op("add", (inner, c), {}, out))
        problems = loopir.verify(prog, parity=True)
        self.assertEqual([p for p in problems if "masked scope" in p], [])
        prog.body.pop()
        prog.body.pop()
        # the direct path's result must be a load (its `other` is the load's)
        m.result = c
        self.assertTrue(
            any("direct result" in p for p in loopir.verify(prog, parity=True))
        )
        m.result = ld
        m.body[0].other = 0.0
        m.direct = False
        self.assertEqual(loopir.verify(prog, parity=True), [])
        m.body[0].other = 2.0
        self.assertTrue(
            any("where-path load" in p for p in loopir.verify(prog, parity=True))
        )
        m.body[0].other = 0.0
        m.body.append(loopir.Loop(loopir.Dim("a1", 8)))
        self.assertTrue(
            any("a loop opens inside" in p for p in loopir.verify(prog, parity=True))
        )

    def test_verify_looped_scan(self):
        # a looped scan: a Loop carry (init nan, not the identity), the
        # block's Scan along the loop dim, its LastLane, the Step predicate
        # and the where-pair (result, yield); verify accepts it, and refuses
        # a Step outside its loop, a LastLane keeping its axis, and a Scan
        # along a loop dim outside that loop
        x = loopir.Dim("x", 64)
        r = loopir.Dim("r0_", 8192)
        prog = loopir.Program("p", [x, r], grid=[loopir.GridDim(x)])
        inp = loopir.Param("in", "in", torch.float32, [64, 8192], [8192, 1])
        out = loopir.Param("out", "out", torch.float32, [64, 8192], [8192, 1])
        i_x, i_r = sympy.Symbol("i_x"), sympy.Symbol("i_r0_")

        def val(dims, dtype=torch.float32):
            v = prog.value()
            v.dims, v.dtype = dims, dtype
            return v

        init, acc, mask, ld, partial, last, first = (
            val((x,)),
            val((x,)),
            val((r,), torch.bool),
            val((x, r)),
            val((x, r)),
            val((x,)),
            val((), torch.bool),
        )
        acc_next, full, result, carry, res = (
            val((x,)),
            val((x, r)),
            val((x, r)),
            val((x,)),
            val((x,)),
        )
        lp = loopir.Loop(r, [acc], [init], [], [carry], [res])
        lp.body = [
            loopir.Mask(r, mask),
            loopir.Load(inp, i_r + 8192 * i_x, mask, 0.0, ld, True),
            loopir.Scan("sum", ld, r, partial),
            loopir.LastLane(partial, r, last),
            loopir.Step(r, first),
            loopir.Op("add", (acc, last), {}, acc_next),
            loopir.Op("add", (acc, partial), {}, full),
            loopir.Op("where", (first, full, partial), {}, result),
            loopir.Op("where", (first, acc_next, last), {}, carry),
            loopir.Store(out, i_r + 8192 * i_x, result, mask),
        ]
        prog.body = [loopir.Splat(float("nan"), [x], init, scan=True), lp]
        self.assertEqual(loopir.verify(prog, parity=True), [])
        self.assertIn("step r0_", prog.text())
        # Step hoisted out of the loop
        step = lp.body.pop(4)
        prog.body.insert(1, step)
        self.assertTrue(any("outside its loop" in p for p in loopir.verify(prog)))
        prog.body.pop(1)
        lp.body.insert(4, step)
        # LastLane keeping the axis
        last.dims = (x, r)
        self.assertTrue(
            any("last lane" in p and "dims" in p for p in loopir.verify(prog))
        )
        last.dims = (x,)
        # the Scan lifted ahead of the loop
        scan = lp.body.pop(2)
        prog.body.insert(1, scan)
        self.assertTrue(
            any(
                "scan sum" in p and "outside its loop" in p for p in loopir.verify(prog)
            )
        )

    def test_print_store_mode(self):
        # the store-cache and scatter rules key on a Store's mode: the
        # printer shows it (an index_put accumulate is `mode=atomic_add`)
        ind = sympy.Symbol("indirect0", integer=True, nonnegative=True)
        x = loopir.Dim("a0", 64)
        prog = loopir.Program("p", [x], grid=[loopir.GridDim(x)])
        out = loopir.Param("out", "out", torch.float32, [1024], [1])
        idx, v, m = (prog.value() for _ in range(3))
        for t in (idx, v):
            t.dims, t.dtype = (x,), torch.float32
        m.dims, m.dtype = (x,), torch.bool
        prog.indirect[ind] = idx
        prog.body = [
            loopir.Op("constant", (1.0, torch.float32), {}, v),
            loopir.Op("indirect_indexing", (v,), {}, idx),
            loopir.Mask(x, m),
            loopir.Store(out, ind, v, m, "atomic_add"),
            loopir.Store(out, sympy.Symbol("i_l0"), v, None, None),
        ]
        lines = prog.text().splitlines()
        self.assertEqual(
            lines[-2].strip(), f"store out[indirect0] = {v}, mask={m}, mode=atomic_add"
        )
        self.assertEqual(lines[-1].strip(), f"store out[i_l0] = {v}")

    def test_verify_combo(self):
        # a combo kernel's cross-program rules: no storage written by two
        # sub-kernels, none written by one and read by another
        def prog(name, ins, outs):
            x = loopir.Dim("x", 64)
            p = loopir.Program(name, [x], grid=[loopir.GridDim(x)])
            p.params = [loopir.Param(b, "in", torch.float32, [64], [1]) for b in ins]
            p.params += [loopir.Param(b, "out", torch.float32, [64], [1]) for b in outs]
            return p

        ok = [prog("k0", ["a"], ["c"]), prog("k1", ["a", "b"], ["d"])]
        self.assertEqual(loopir.verify_combo(ok), [])
        twice = [prog("k0", ["a"], ["c"]), prog("k1", ["b"], ["c"])]
        self.assertTrue(
            any("written by k0 and k1" in p for p in loopir.verify_combo(twice))
        )
        raw = [prog("k0", ["a"], ["c"]), prog("k1", ["c"], ["d"])]
        self.assertTrue(
            any("written by k0, read by k1" in p for p in loopir.verify_combo(raw))
        )

    def test_verify_scatter_storage_rules(self):
        # a scattered storage (gathered address or a store mode) is never
        # loaded and stored exactly once; the mode is None or atomic_add
        ind = sympy.Symbol("indirect0", integer=True, nonnegative=True)
        x = loopir.Dim("a0", 64)
        prog = loopir.Program("p", [x], grid=[loopir.GridDim(x)])
        out = loopir.Param("out", "out", torch.float32, [1024], [1])
        idx, v, g = (prog.value() for _ in range(3))
        for t in (idx, v, g):
            t.dims, t.dtype = (x,), torch.float32
        prog.indirect[ind] = idx
        prog.body = [
            loopir.Op("constant", (1.0, torch.float32), {}, v),
            loopir.Op("indirect_indexing", (v,), {}, idx),
            loopir.Store(out, ind, v, None, "atomic_add"),
        ]
        self.assertEqual(loopir.verify(prog, parity=True), [])
        prog.body.append(loopir.Load(out, sympy.Symbol("i_l0"), None, 0.0, g, False))
        self.assertTrue(
            any("read after" in p for p in loopir.verify(prog, parity=True)),
            loopir.verify(prog, parity=True),
        )
        prog.body.pop()
        prog.body.insert(0, loopir.Load(out, sympy.Symbol("i_l0"), None, 0.0, g, False))
        self.assertTrue(
            any(
                "which the program loads" in p for p in loopir.verify(prog, parity=True)
            )
        )
        prog.body.pop(0)
        prog.body.append(loopir.Store(out, sympy.Symbol("i_l0"), v, None, None))
        self.assertTrue(
            any(
                "stored again after a scatter" in p
                for p in loopir.verify(prog, parity=True)
            )
        )
        prog.body.pop()
        prog.body[-1].mode = "atomic_max"
        self.assertTrue(
            any("mode atomic_max" in p for p in loopir.verify(prog, parity=True))
        )
        # an atomic add at an affine address, read back at that address behind
        # a fence: the memory holds the sum, so the read is a Load (the
        # lowering never serves it from its store cache) and verify flags it;
        # the same program with a plain store is the legal fenced read-back
        i = sympy.Symbol("i_l0")
        prog.body = [
            loopir.Op("constant", (1.0, torch.float32), {}, v),
            loopir.Store(out, i, v, None, "atomic_add"),
            loopir.Barrier(out, i, None),
            loopir.Load(out, i, None, 0.0, g, False),
        ]
        self.assertTrue(
            any("read after" in p for p in loopir.verify(prog, parity=True)),
            loopir.verify(prog, parity=True),
        )
        prog.body[1].mode = None
        self.assertEqual(loopir.verify(prog, parity=True), [])

    def test_verify_grid_rules(self):
        # Dim 4/4: what a dim is comes off the program. A Loop over a grid
        # dim needs its GridDim chunked; a Reduce over a grid dim needs the
        # chunk and a result not spanning it.
        x, r = loopir.Dim("x", 64), loopir.Dim("r0_", 8)
        prog = loopir.Program("p", [x, r], grid=[loopir.GridDim(x)])
        self.assertEqual([prog.kind(x), prog.kind(r)], ["grid", "block"])
        v, red = prog.value(), prog.value()
        v.dtype = red.dtype = torch.float32
        v.dims, red.dims = (x, r), (r,)
        prog.body = [
            loopir.Op("constant", (1.0, torch.float32), {}, v),
            loopir.Reduce("sum", v, [x], red),
        ]
        problems = loopir.verify(prog, parity=True)
        self.assertIn("sum %2: grid dim x[64] has no chunk", problems)
        prog.body.append(loopir.Loop(x))
        self.assertIn("loop x[64]: a grid dim with no chunk", loopir.verify(prog))
        prog.grid = [loopir.GridDim(x, 16)]
        self.assertEqual([prog.kind(x), prog.chunk_of(x)], ["grid", 16])
        self.assertEqual(prog.loop_dims(), OrderedSet([x]))
        ws = loopir.Param("buf0_partial", "workspace", torch.float32, [4, 8])
        prog.partials["buf0"] = loopir.Partial("buf0", ws, "sum", torch.float32)
        prog.body.append(loopir.Store(ws, sympy.Integer(0), red, None))
        problems = loopir.verify(prog, parity=True)
        self.assertFalse(any("grid dim" in p for p in problems), problems)
        red.dims = (x, r)
        self.assertIn(
            "sum %2: result spans grid dim x[64]", loopir.verify(prog, parity=True)
        )

    def test_verify_loop_store_and_slot_rules(self):
        # Dim 5: no Loop over d inside a Loop over d; an unmasked Store across
        # a dim the program masks; a workspace store carries the chunk slot;
        # a Reduce over a chunked grid dim reaches a store of the program's slice
        x, r = loopir.Dim("x", 64), loopir.Dim("r0_", 8)
        ix, ir = loopir.Index("x", x), loopir.Index("r0_", r)
        grid = [loopir.GridDim(x, 16)]
        prog = loopir.Program("p", [x, r], indices=[ix, ir], grid=grid)
        outer = loopir.Loop(x)
        outer.body.append(loopir.Loop(x))
        prog.body = [outer]
        self.assertIn("loop x[64]: nested in a loop over x[64]", loopir.verify(prog))
        m, v = prog.value(), prog.value()
        m.dtype, m.dims = torch.bool, (r,)
        v.dtype, v.dims = torch.float32, (r,)
        out = loopir.Param("buf0", "out", torch.float32, [8])
        st = loopir.Store(out, ir.sym, v, None)
        prog.body = [
            loopir.Mask(r, m),
            loopir.Op("constant", (1.0, torch.float32), {}, v),
            st,
        ]
        self.assertIn("store buf0: unmasked across tailed r0_[8]", loopir.verify(prog))
        st.mask = m
        self.assertFalse(any("unmasked" in p for p in loopir.verify(prog)))
        ws = loopir.Param("buf0_partial", "workspace", torch.float32, [4, 8])
        prog.body.append(loopir.Store(ws, ir.sym, v, m))
        self.assertIn(
            "store buf0_partial: no chunk slot i_x // 16", loopir.verify(prog)
        )
        prog.body[-1].index = ir.sym + 8 * FloorDiv(ix.sym, 16)
        self.assertFalse(any("chunk slot" in p for p in loopir.verify(prog)))
        red = prog.value()
        red.dtype, red.dims = torch.float32, (r,)
        v.dims = (x, r)
        prog.body[1:] = [loopir.Reduce("sum", v, [x], red)]
        problems = loopir.verify(prog)
        self.assertIn(f"sum {red}: over grid dim x[64] with no partial store", problems)
        # the program's slice reaches memory through a workspace slice or,
        # in the node form (MO2), the member's own [parts, cols] buffer at
        # the chunk slot
        own = loopir.Param("buf1", "out", torch.float32, [4, 8])
        prog.body.append(loopir.Store(own, ir.sym + 8 * FloorDiv(ix.sym, 16), red, m))
        self.assertFalse(any("partial store" in p for p in loopir.verify(prog)))
        prog.body.pop()
        prog.partials["buf0"] = loopir.Partial("buf0", ws, "sum", torch.float32)
        prog.body.append(loopir.Store(ws, ir.sym + 8 * FloorDiv(ix.sym, 16), red, m))
        self.assertFalse(any("partial store" in p for p in loopir.verify(prog)))

    def test_index_repr(self):
        d = loopir.Dim("a0", 64)
        self.assertEqual(repr(loopir.Index("x0", d)), "x0=a0")
        self.assertEqual(repr(loopir.Index("x1", d, 8, 4)), "x1=(a0//8)%4")

    def test_tuple_statements_print(self):
        tile = loopir.Dim("a2", 256)
        prog = loopir.Program("p", [tile])
        v = [prog.value() for _ in range(7)]
        acc, out = (v[0], v[1], v[2]), (v[3], v[4], v[5])
        prog.body = [
            loopir.Splat((0.0, 0.0, 0.0), [tile], acc),
            loopir.Reduce("welford_combine", acc, [tile], out),
        ]
        self.assertEqual(loopir.verify(prog, parity=True), [])
        line = "%4, %5, %6 = welford_combine(%1, %2, %3, tile axes [a2[256]])"
        self.assertIn(line, str(prog))

    def test_general_recurrence_is_expressible(self):
        # an EMA across the sequential dim: loop state that is not a reduction
        # fold (no Fold, no identity), carried as an explicit iter arg
        g, seq, tile = (
            loopir.Dim("a0", 64),  # no tensor axis: a scalar grid dim
            loopir.Dim("a1", 128),
            loopir.Dim("a2", 256),
        )
        ig, iseq, itile = (loopir.Index(d.name, d) for d in (g, seq, tile))
        x = loopir.Param("arg0_1", "in", torch.float32, [64, 128, 256])
        y = loopir.Param("buf0", "out", torch.float32, [64, 256])
        prog = loopir.Program(
            "ema", [g, seq, tile], [x, y], [ig, iseq, itile], grid=[loopir.GridDim(g)]
        )
        v = [prog.value() for _ in range(8)]
        lp = loopir.Loop(
            seq, iter_args=[v[1]], inits=[v[0]], yields=[v[5]], results=[v[6]]
        )
        lp.body = [
            loopir.Load(
                x, 256 * iseq.sym + 32768 * ig.sym + itile.sym, None, 0.0, v[2]
            ),
            loopir.Op("constant", (0.9, torch.float32), {}, v[3]),
            loopir.Op("mul", (v[1], v[3]), {}, v[4]),
            loopir.Op("add", (v[4], v[2]), {}, v[5]),
        ]
        prog.body = [
            loopir.Splat(0.0, [tile], v[0]),
            lp,
            loopir.Reduce("sum", v[6], [seq], v[7]),
            loopir.Store(y, 256 * ig.sym + itile.sym, v[7], None),
        ]
        self.assertExpectedInline(
            str(prog),
            """\
program ema grid [a0[64]] dims [a0[64], a1[128], a2[256]]
  in arg0_1: torch.float32[64, 128, 256]
  out buf0: torch.float32[64, 256]
  %1 = splat(0.0, dims [a2[256]])
  loop a1[128] iter(%2 = %1) -> %7:
    %3 = load arg0_1[32768*i_a0 + 256*i_a1 + i_a2]
    %4 = constant(0.9, torch.float32)
    %5 = mul(%2, %4)
    %6 = add(%5, %3)
    yield %6
  %8 = sum(%7, tile axes [a1[128]])
  store buf0[256*i_a0 + i_a2] = %8""",
        )
        n = loopir.uses(prog.body)
        self.assertEqual((n[v[0]], n[v[1]], n[v[5]], n[v[6]]), (1, 1, 1, 1))
        self.assertEqual(n[v[7]], 1)


class _FakeLauncher:
    def __init__(self, block, spills, ms, fill):
        self.config = types.SimpleNamespace(
            kwargs={"XBLOCK": block}, num_warps=4, num_stages=1
        )
        self.n_regs, self.n_spills, self.ms, self.fill = 32, spills, ms, fill

    def __call__(self, *args, stream):
        if isinstance(self.fill, Exception):
            raise self.fill
        args[-1].fill_(self.fill)


class _FakeText:
    """What launch.TextChoice asks of a text's tuner: `cells` are (blocks,
    spills, ms) per config, an ms that is an exception is one bench raises;
    precompile raises `broken`; a launch fills the last argument with `fill`
    or raises it."""

    triton_interpret = False
    _plugins = ()

    def __init__(self, name, cells, broken=None, fill=0.0, descent=None):
        self.kernel_hash, self.cells, self.broken, self.fill = name, cells, broken, fill
        # descent: the (block, spills, ms) cell coordinate descent finds
        self.inductor_meta = {"coordinate_descent_tuning": descent is not None}
        self.descent = descent
        self.fn = types.SimpleNamespace(
            __name__=f"triton_{name}", arg_names=["in_ptr0", "out_ptr0"]
        )
        self.launchers, self.runs, self.tunes, self.args = [], 0, 0, None

    def precompile(self):
        if self.broken is not None:
            raise self.broken
        self.launchers = [_FakeLauncher(*cell, self.fill) for cell in self.cells]

    def reset_to_zero_args(self, *args):
        pass

    def get_device_interface(self):
        return types.SimpleNamespace(
            get_raw_stream=lambda device: 0, current_device=lambda: 0
        )

    def autotune_to_one_config(self, *args, **kwargs):
        self.tunes += 1
        self.launchers = [min(self.launchers, key=lambda x: x.ms)]

    def coordinate_descent_tuning(self, launcher, *args, **kwargs):
        found = _FakeLauncher(*self.descent, self.fill)
        found.config.found_by_coordesc = True
        return found

    def bench(self, launcher, *args, **kwargs):
        self.args = args
        if isinstance(launcher.ms, Exception):
            raise launcher.ms
        return launcher.ms

    def run(self, *args, stream, **kwargs):
        self.runs += 1
        self.args = args
        return self.kernel_hash


@instantiate_parametrized_tests
class TestTextChoice(TestCase):
    """launch.TextChoice: the first call tunes every text and times them
    against each other; another text launches only when each of its timings
    beats each of the first's."""

    def _choice(self, *texts, **kwargs):
        from torch._inductor.schedule_tree.launch import TextChoice

        return TextChoice(*(lambda t=t: t for t in texts), **kwargs)

    def test_texts_are_compared_after_coordinate_descent(self):
        # the other text is behind on its listed cells and ahead once each
        # text has descended: descent runs on both before they are compared
        a = _FakeText("a", [(64, 0, 5.0), (32, 0, 2.0)], descent=(16, 0, 1.8))
        b = _FakeText("b", [(64, 0, 3.0)], descent=(8, 0, 1.0))
        choice = self._choice(a, b)
        self.assertEqual(choice.run(1, stream=0), "b")
        self.assertEqual(choice.record["a"]["config"]["XBLOCK"], 16)
        self.assertEqual(choice.record["b"]["ms"], [1.0, 1.0])

    @parametrize("other_ms,chosen", [(1.0, "b"), (2.0, "a"), (3.0, "a")])
    def test_other_text_wins_only_when_faster(self, other_ms, chosen):
        a = _FakeText("a", [(64, 0, 5.0), (32, 0, 2.0)])
        b = _FakeText("b", [(64, 3, other_ms)])
        choice = self._choice(a, b)
        self.assertEqual([choice.run(1, stream=0) for _ in range(3)], [chosen] * 3)
        self.assertEqual((choice.texts, choice.choice), (("a", "b"), chosen))
        self.assertEqual(choice.origin, "tuner")
        self.assertEqual((a.tunes, b.tunes), (1, 0))
        self.assertEqual(a.runs + b.runs, 3)
        config = {"XBLOCK": 32, "num_warps": 4, "num_stages": 1}
        self.assertEqual(choice.record["a"]["config"], config)
        self.assertEqual(choice.record["a"]["ms"], [2.0, 2.0])
        self.assertEqual([c["XBLOCK"] for c in choice.record["a"]["cells"]], [64, 32])
        self.assertEqual(choice.record["b"]["n_spills"], 3)

    @parametrize(
        "first_ms,other_ms,chosen",
        [(2.0, 1.95, "a"), (2.0, 1.9, "b"), (0.011, 0.0105, "a"), (0.011, 0.0095, "b")],
    )
    def test_other_text_must_clear_the_same_process_band(
        self, first_ms, other_ms, chosen
    ):
        # 3% of the first's timing or 1 us, the larger: inside it two fresh
        # processes would not agree on the text
        a, b = _FakeText("a", [(64, 0, first_ms)]), _FakeText("b", [(64, 0, other_ms)])
        choice = self._choice(a, b)
        self.assertEqual(choice.run(1, stream=0), chosen)
        self.assertEqual((choice.origin, choice.choice), ("tuner", chosen))

    def test_other_text_takes_its_own_arguments(self):
        # the second text's call: the first's buffers it reads or writes, a
        # buffer only it stores (allocated per call) and its own numels
        a, b = _FakeText("a", [(64, 0, 5.0)]), _FakeText("b", [(64, 0, 1.0)])
        made = []
        take = ((1, lambda: made.append("buf") or len(made), 0), (7, 9))
        choice = self._choice(a, b, takes=[take])
        self.assertEqual(choice.run("x", "y", 3, stream=0), "b")
        self.assertEqual((a.args, b.args), (("x", "y", 3), ("y", 2, "x", 7, 9)))
        choice.run("x", "y", 3, stream=0)
        self.assertEqual((a.runs, b.args), (0, ("y", 3, "x", 7, 9)))

    @parametrize("fill", [1.0, 2.0])
    def test_check_raises_where_the_texts_differ(self, fill):
        # `check` launches each text on a clone of the output and compares
        a = _FakeText("a", [(64, 0, 5.0)], fill=1.0)
        b = _FakeText("b", [(64, 0, 1.0)], fill=fill)
        choice = self._choice(a, b, check=True)
        x, out = torch.ones(4), torch.zeros(4)
        if fill == 1.0:
            self.assertEqual(choice.run(x, out, stream=0), "b")
        else:
            with self.assertRaisesRegex(
                AssertionError, "triton_b .b. differs from triton_a"
            ):
                choice.run(x, out, stream=0)
        self.assertEqual(out, torch.zeros(4))

    @parametrize(
        "dtype,steps,differs",
        [
            (torch.bfloat16, 1, False),
            (torch.bfloat16, 8, True),
            (torch.float32, 1, True),
        ],
    )
    def test_check_allows_a_rounding_step_of_the_dtype(self, dtype, steps, differs):
        # two summation orders may round a stored bf16 value to its neighbour
        # (1 / 64 at 3.0); the same distance apart in fp32 is a difference
        a = _FakeText("a", [(64, 0, 5.0)], fill=3.0)
        b = _FakeText("b", [(64, 0, 1.0)], fill=3.0 + steps / 64)
        choice = self._choice(a, b, check=True)
        x, out = torch.ones(4), torch.zeros(4, dtype=dtype)
        if differs:
            with self.assertRaisesRegex(AssertionError, "differs from triton_a"):
                choice.run(x, out, stream=0)
        else:
            self.assertEqual(choice.run(x, out, stream=0), "b")

    def test_other_text_that_does_not_build_is_dropped(self):
        a = _FakeText("a", [(64, 0, 5.0)])
        b = _FakeText("b", [], broken=RuntimeError("out of resources"))
        choice = self._choice(a, b)
        self.assertEqual(choice.run(1, stream=0), "a")
        self.assertEqual((choice.origin, choice.choice), ("alt_failed", "a"))
        self.assertIn("out of resources", choice.record["b"]["dropped"])
        self.assertNotIn("ms", choice.record["b"])

    def test_first_text_that_does_not_build_raises(self):
        a = _FakeText("a", [], broken=RuntimeError("out of resources"))
        choice = self._choice(a, _FakeText("b", [(64, 0, 1.0)]))
        with self.assertRaisesRegex(RuntimeError, "out of resources"):
            choice.run(1, stream=0)

    @parametrize("where", ["bench", "check"])
    def test_other_text_that_does_not_launch_is_dropped(self, where):
        # one config, so the other text's first launch is the cross-check's
        # or the head-to-head's: its failure there drops it too
        error = RuntimeError("out of resources")
        a = _FakeText("a", [(64, 0, 5.0)])
        if where == "bench":
            b = _FakeText("b", [(64, 0, error)])
        else:
            b = _FakeText("b", [(64, 0, 1.0)], fill=error)
        choice = self._choice(a, b, check=where == "check")
        x, out = torch.ones(4), torch.zeros(4)
        self.assertEqual(choice.run(x, out, stream=0), "a")
        self.assertEqual((choice.origin, choice.choice), ("alt_failed", "a"))
        self.assertIn("out of resources", choice.record["b"]["dropped"])

    @parametrize("where", ["bench", "check"])
    def test_first_text_that_does_not_launch_raises(self, where):
        error = RuntimeError("out of resources")
        b = _FakeText("b", [(64, 0, 1.0)])
        if where == "bench":
            a = _FakeText("a", [(64, 0, error)])
        else:
            a = _FakeText("a", [(64, 0, 5.0)], fill=error)
        choice = self._choice(a, b, check=where == "check")
        with self.assertRaisesRegex(RuntimeError, "out of resources"):
            choice.run(torch.ones(4), torch.zeros(4), stream=0)

    @parametrize("when", ["definition", "wait"])
    def test_other_text_that_does_not_compile_is_not_built(self, when):
        # launch.alternate, what the wrapper binds the other text to: a
        # compile that fails where the definition runs or in the future
        # async_compile.wait resolves leaves a NotBuilt, and the first text
        # launches
        from concurrent.futures import Future

        from torch._inductor.schedule_tree import launch

        error = RuntimeError("No valid triton configs")
        if when == "definition":
            b = launch.alternate(lambda: (_ for _ in ()).throw(error))
        else:
            future = Future()
            future.set_exception(error)
            b = launch.alternate(lambda: future)
            self.assertIsInstance(b, Future)
            b = b.result(timeout=None)
        self.assertIsInstance(b, launch.NotBuilt)
        a = _FakeText("a", [(64, 0, 5.0)])
        choice = self._choice(a, b)
        self.assertEqual(choice.run(1, stream=0), "a")
        self.assertEqual((choice.origin, choice.texts), ("alt_failed", ("a",)))
        (dropped,) = (r["dropped"] for r in choice.record.values() if "dropped" in r)
        self.assertIn("No valid triton configs", dropped)
        # where a later node's first text is this text, the error is its own
        with self.assertRaisesRegex(RuntimeError, "No valid triton configs"):
            self._choice(b, a).run(1, stream=0)
        with self.assertRaisesRegex(RuntimeError, "No valid triton configs"):
            b.run(1, stream=0)


class TestConfigLists(TestCase):
    """triton_emit.default_list: the default-mode autotune list is the primary,
    its warps-only neighbours, its single-halved-block neighbours and
    Inductor's picks, in that order, deduplicated; nothing else."""

    def _list(self, own, theirs):
        from torch._inductor.schedule_tree.triton_emit import default_list

        return default_list(own, theirs)

    def test_classes_in_order(self):
        p = {"XBLOCK": 64, "R0_BLOCK": 16, "num_warps": 16, "num_stages": 1}
        w8 = {**p, "num_warps": 8}
        w32 = {**p, "num_warps": 32}
        half_r = {**p, "R0_BLOCK": 8}
        half_x = {**p, "XBLOCK": 32}
        own = [
            p,
            {**p, "R0_BLOCK": 4},
            w8,
            {**p, "num_stages": 2},
            half_r,
            w32,
            {**p, "XBLOCK": 16},
            half_x,
            {**half_r, "num_warps": 8},
        ]
        theirs = [{"XBLOCK": 32, "R0_BLOCK": 8, "num_warps": 8, "num_stages": 1}]
        self.assertEqual(self._list(own, theirs), [p, w8, w32, half_r, half_x, *theirs])

    def test_no_invented_neighbours_and_dedup(self):
        p = {"XBLOCK": 1, "num_warps": 8, "num_stages": 1}
        w4 = {"num_stages": 1, "num_warps": 4, "XBLOCK": 1}  # keys reordered
        own = [p, w4, dict(w4), {**p, "num_warps": 4, "XBLOCK": 2}]
        theirs = [dict(p), {**p, "num_warps": 2}]
        self.assertEqual(self._list(own, theirs), [p, w4, {**p, "num_warps": 2}])

    def test_primary_alone_keeps_inductors(self):
        p = {"XBLOCK": 64, "R0_BLOCK": 32, "num_warps": 16, "num_stages": 1}
        theirs = [{"XBLOCK": 64, "R0_BLOCK": 8, "num_warps": 16, "num_stages": 1}]
        self.assertEqual(self._list([p], theirs), [p, *theirs])
        self.assertEqual(self._list([], [*theirs, dict(theirs[0])]), theirs)

    def test_looped_list_holds_the_generators_entries(self):
        # a looped kernel's list is the generator's entries, one per block and
        # warps setting, then Inductor's, six in all: the deeper cut at fewer
        # warps is listed, which `default_list` (one-field neighbours of the
        # primary) leaves out
        from torch._inductor.schedule_tree.triton_emit import looped_list

        p = dict(R0_BLOCK=1024, XBLOCK=16, YBLOCK=1, num_warps=16, num_stages=1)
        deep = {**p, "R0_BLOCK": 64, "num_warps": 8}
        own = [
            p,
            {**p, "num_stages": 2},
            {**p, "R0_BLOCK": 512},
            {**p, "R0_BLOCK": 256},
            deep,
        ]
        t = {"XBLOCK": 16, "num_stages": 1}
        theirs = [
            {**t, "R0_BLOCK": 32, "YBLOCK": 8, "num_warps": 8},
            {**t, "R0_BLOCK": 64, "YBLOCK": 1, "num_warps": 8},
            {**t, "R0_BLOCK": 4, "YBLOCK": 2, "num_warps": 2},
            {**t, "R0_BLOCK": 16, "YBLOCK": 8, "num_warps": 8},
        ]
        want = [own[0], own[2], own[3], deep, theirs[0], theirs[2]]
        self.assertEqual(looped_list(own, theirs), want)
        self.assertNotIn(deep, self._list(own, theirs[:1]))
        self.assertEqual(looped_list([], theirs), theirs)

    def test_short_list_adds_the_register_full_entries(self):
        # a persistent kernel's short list: the first three settings, then
        # the first entry's blocks at the largest X block whose program fits
        # a thread's registers (64 elements a thread) at one warp and at two
        from torch._inductor.schedule_tree.triton_emit import short_list

        SimpleNamespace = types.SimpleNamespace

        p = {"XBLOCK": 64, "num_warps": 8, "num_stages": 1}
        s2, w4 = {**p, "num_stages": 2}, {**p, "num_warps": 4}
        out = [p, s2, w4, {**p, "XBLOCK": 32}, {**p, "XBLOCK": 16}]
        hints = {"x": 4096, "r0_": 256, "r1_": 2}
        inp = SimpleNamespace(grid=[("x", 4096, None)], no_x_dim=False, floors={})
        w1, w2 = {**p, "XBLOCK": 4, "num_warps": 1}, {**p, "XBLOCK": 8, "num_warps": 2}
        self.assertEqual(short_list(out, hints, inp), [out[0], out[2], out[3], w1, w2])
        # the X floor holds, and the x hint caps the block
        inp.floors = {"x": 16}
        want = [{**p, "XBLOCK": 16, "num_warps": w} for w in (1, 2)]
        self.assertEqual(short_list(out, hints, inp)[3:], want)
        inp.grid, inp.floors = [("x", 4, None)], {}
        self.assertEqual(short_list(out, hints, inp)[3:], [w1, {**w1, "num_warps": 2}])
        # a block the first entry names counts as that block, not its hint
        r = {**p, "R0_BLOCK": 32}
        inp.grid = [("x", 4096, None)]
        got = short_list([r], hints, inp)
        self.assertEqual([c["XBLOCK"] for c in got], [64, 32, 64])
        # x pinned by the grid, or no x dim: the first entry's X block
        inp.grid = [("x", 4096, 64)]
        want = [out[0], out[2], out[3], {**p, "num_warps": 1}, {**p, "num_warps": 2}]
        self.assertEqual(short_list(out, hints, inp), want)
        n = {"num_warps": 2, "num_stages": 1}
        inp = SimpleNamespace(grid=[], no_x_dim=True, floors={})
        self.assertEqual(short_list([n], {"r0_": 512}, inp), [n, {**n, "num_warps": 1}])
        self.assertEqual(short_list([], hints, inp), [])

    def test_block_pins_checked(self):
        from torch._inductor.schedule_tree.triton_emit import check_block_pins

        pins, hints = {"x": 16}, {"x": 16, "r0_": 512}
        meta = {"min_blocks": {"XBLOCK": 16, "R0_BLOCK": 64}}
        c = {"XBLOCK": 16, "R0_BLOCK": 64, "num_warps": 8, "num_stages": 1}
        check_block_pins(pins, hints, meta, [c, {**c, "R0_BLOCK": 512}])
        check_block_pins(pins, hints, meta, None)
        check_block_pins(pins, hints, {**meta, "frozen_config": c}, [c])
        check_block_pins({}, {"x": 4096, "r0_": 512}, {}, [{**c, "XBLOCK": 64}])
        for bad in (
            (pins, hints, meta, [c, {**c, "XBLOCK": 64}]),
            (pins, hints, meta, [{"num_warps": 8, "num_stages": 1}]),
            (pins, {**hints, "x": 32768}, meta, [c]),
            (pins, hints, {"min_blocks": {"R0_BLOCK": 64}}, [c]),
            (pins, hints, {}, None),
            (pins, hints, meta, []),
            (pins, hints, {**meta, "frozen_config": {**c, "XBLOCK": 64}}, [c]),
        ):
            with self.assertRaisesRegex(AssertionError, "pinned to its chunk 16"):
                check_block_pins(*bad)


class TestSpillAdjust(TestCase):
    """adjust.next_move / survivor: the move table of the post-compile spill
    adjust on recorded readings; no compile, no device."""

    looped = {"XBLOCK": 64, "R0_BLOCK": 128, "num_warps": 8, "num_stages": 2}
    persistent = {"XBLOCK": 8, "num_warps": 8, "num_stages": 1}

    def _run(self, persistent, entry, readings, floors=None):
        """The moves made of `entry` when the compiles read `readings` in
        order, and the survivor's move."""
        from torch._inductor.schedule_tree import adjust

        top = adjust.ceiling(entry["num_warps"])
        cells = [adjust.Cell(entry, *readings[0], top)]
        while (move := adjust.next_move(persistent, cells, floors or {})) is not None:
            name, config = move
            top = adjust.ceiling(config["num_warps"])
            cells.append(adjust.Cell(config, *readings[len(cells)], top, name))
        made = [(c.move, c.config) for c in cells[1:]]
        return made, cells[adjust.survivor(persistent, cells)].move

    def test_ceiling_is_the_per_thread_share_capped_at_255(self):
        from torch._inductor.schedule_tree import adjust

        got = [adjust.ceiling(w) for w in (1, 8, 16, 32)]
        self.assertEqual(got, [255, 255, 128, 64])

    def test_looped_at_the_ceiling_halves_the_reduce_block_then_the_net(self):
        half = {**self.looped, "R0_BLOCK": 64}
        net = {**self.looped, "R0_BLOCK": 32, "num_stages": 1}
        spilling = [(255, 40), (255, 30), (255, 20)]
        made, keep = self._run(False, self.looped, [(255, 40), (250, 9)])
        self.assertEqual((made, keep), ([("half_r", half)], "half_r"))
        # at most two compiles; nothing under the line keeps the fewest
        # spills, not the fewest registers
        made, keep = self._run(False, self.looped, spilling)
        self.assertEqual((made, keep), ([("half_r", half), ("net", net)], "net"))
        made, keep = self._run(False, self.looped, [(255, 40), (90, 60), (255, 50)])
        self.assertEqual(keep, "entry")
        # at or under the tuner's line the entry stays, at the ceiling or not
        for kept in ((255, 16), (255, 0), (120, 3)):
            self.assertEqual(self._run(False, self.looped, [kept]), ([], "entry"))

    def test_no_step_halves_the_warps(self):
        # 16 warps at their ceiling of 128: half the reduce block, never 8
        # warps of the same block (255 registers each, half the threads)
        wide = {**self.looped, "num_warps": 16}
        for spills in (20, 40):
            made, _ = self._run(False, wide, [(128, spills), (110, 0)])
            self.assertEqual(made, [("half_r", {**wide, "R0_BLOCK": 64})])

    def test_under_eight_warps_the_step_is_twice_the_warps_at_the_same_block(self):
        # up to 8 warps the ceiling is the per-thread cap of 255: twice the
        # threads hold the same block under the same ceiling. Looped, the
        # net follows; a persistent kernel has that step and no block move
        thin = {**self.looped, "num_warps": 2}
        up = {**thin, "num_warps": 4}
        net = {**thin, "R0_BLOCK": 32, "num_warps": 8, "num_stages": 1}
        made, keep = self._run(False, thin, [(255, 26), (168, 0)])
        self.assertEqual((made, keep), ([("warps_up", up)], "warps_up"))
        made, keep = self._run(False, thin, [(255, 26), (255, 20), (120, 0)])
        self.assertEqual((made, keep), ([("warps_up", up), ("net", net)], "net"))
        made, _ = self._run(False, thin, [(150, 40), (120, 0)])
        self.assertEqual(made, [("net", net)])
        rows = {**self.persistent, "num_warps": 4}
        up = {**rows, "num_warps": 8}
        made, keep = self._run(True, rows, [(255, 26), (168, 0)])
        self.assertEqual((made, keep), ([("warps_up", up)], "warps_up"))
        self.assertEqual(self._run(True, rows, [(150, 26)]), ([], "entry"))

    def test_every_cell_the_tuner_would_time_stays_listed(self):
        # an entry spilling under the tuner's line and the cells made of it
        # are listed together, whichever spills less: the timing picks. A
        # cell over the line leaves; with none under it, the fewest spills
        from torch._inductor.schedule_tree import adjust

        def listed(*spills):
            cells = [adjust.Cell(self.persistent, 255, s, 255) for s in spills]
            return adjust.listed(cells)

        self.assertEqual(listed(8, 0), [0, 1])
        self.assertEqual(listed(8, 12), [0, 1])
        self.assertEqual(listed(40, 0, 16), [1, 2])
        self.assertEqual(listed(40, 30, 30), [1])
        self.assertEqual(listed(), [])

    def test_looped_far_under_the_ceiling_goes_to_the_net_at_once(self):
        net = {**self.looped, "R0_BLOCK": 32, "num_stages": 1}
        made, keep = self._run(False, self.looped, [(150, 40), (140, 44)])
        self.assertEqual((made, keep), ([("net", net)], "entry"))

    def test_a_block_at_its_floor_is_not_recompiled(self):
        one_stage = {**self.looped, "num_stages": 1}
        made, _ = self._run(False, one_stage, [(255, 40)], {"R0_BLOCK": 128})
        self.assertEqual(made, [])
        net = {**self.looped, "R0_BLOCK": 64, "num_stages": 1}
        made, _ = self._run(False, self.looped, [(255, 40)] * 3, {"R0_BLOCK": 64})
        self.assertEqual(
            made, [("half_r", {**self.looped, "R0_BLOCK": 64}), ("net", net)]
        )

    def test_persistent_at_eight_warps_has_the_text_keys_only(self):
        # any spill is over a persistent kernel's line; at 8 warps twice the
        # warps halves the ceiling, and no block move repairs it
        self.assertEqual(self._run(True, self.persistent, [(255, 3)]), ([], "entry"))
        keyed = {**self.persistent, "ACC_FIRST": 0, "REREAD": 0}
        first, second = {**keyed, "ACC_FIRST": 1}, {**keyed, "REREAD": 1}
        made, keep = self._run(True, keyed, [(255, 94), (251, 0)])
        self.assertEqual((made, keep), ([("acc_first", first)], "acc_first"))
        made, keep = self._run(True, keyed, [(255, 94), (251, 4), (208, 0)])
        moves = [("acc_first", first), ("reread", second)]
        self.assertEqual((made, keep), (moves, "reread"))
        # an entry already in its alternate form has no flip left
        made, _ = self._run(True, second, [(255, 9), (255, 9)])
        self.assertEqual(made, [("acc_first", {**second, "ACC_FIRST": 1})])


class TestLevelRoles(TestCase):
    """realization._level_roles: a reduce level's tile / seq role is decided
    from the final roles of the levels outside it, in every nest holding it,
    so it does not depend on the order the nests are visited in."""

    def test_shared_level_roles_do_not_follow_nest_order(self):
        # two nests sharing their outer level A (256): [A, B] with 2 live
        # values per element, [A, C] with 64. A loops (64 live values of a
        # 256 tile do not fit); B's own test then sees no tile outside it
        # and B is a tile; C (extent 1) is a tile. The running-product walk
        # this replaced gave B = seq when [A, B] was visited first (A still
        # counted as a tile at that moment) and B = tile the other way round
        sizes = {
            "l0": sympy.Integer(256),
            "l1": sympy.Integer(256),
            "l2": sympy.Integer(1),
        }
        nests = [(["l0", "l1"], 2, 1), (["l0", "l2"], 64, 1)]
        want = {"l0": "seq", "l1": "tile", "l2": "tile"}
        with inductor_config.patch({"triton.persistent_reductions": True}):
            for order in (nests, nests[::-1]):
                roles = realization._level_roles(
                    ["l0", "l1", "l2"], order, None, 1, sizes
                )
                self.assertEqual(roles, want, order)
            # the lane first: a lane level holding 2 values of 256 is a tile
            # and B, outside it in no nest, is tested against it
            nests2 = [(["l1", "l0"], 2, 1)]
            roles = realization._level_roles(["l0", "l1"], nests2, "l0", 1, sizes)
            self.assertEqual(roles, {"l0": "tile", "l1": "seq"})

    def test_levels_order_under_different_ancestors(self):
        # B sits under A in one nest and under C in another ([A, B], [C, B]):
        # the canonical order places A and C before B whichever nest comes
        # first, and B's role is decided after both (first appearance put B
        # before C when [A, B] was walked first)
        sizes = {a: sympy.Integer(n) for a, n in (("l0", 1), ("l1", 256), ("l2", 128))}
        paths = [["l0", "l1"], ["l2", "l1"]]
        members: list = []
        with unittest.mock.patch.object(
            realization, "_level_key", lambda a, m, e: (str(e),)
        ):
            for order in (paths, paths[::-1]):
                levels = realization._canonical_levels(
                    ["l0", "l1", "l2"], order, OrderedSet(), [], members, sizes
                )
                self.assertEqual(levels.index("l1"), 2, (order, levels))
            # cyclic precedence ([A, B] and [B, A]): the key (here the extent)
            # decides, whichever nest and level come first
            cyc = [["l1", "l2"], ["l2", "l1"]]
            one = realization._canonical_levels(
                ["l1", "l2"], cyc, OrderedSet(), [], members, sizes
            )
            two = realization._canonical_levels(
                ["l2", "l1"], cyc[::-1], OrderedSet(), [], members, sizes
            )
            self.assertEqual(one, two)

    def test_atom_loop_steps(self):
        # the atom-loop form walks a level whose small extent is not a power
        # of two, a tile or a loop, in steps of the largest power of two
        # dividing it unless the form names the step. A level a member stores
        # along inside a level it reduces keeps its role: the reduce would
        # have to carry across the walk
        AtomLoop = structure.AtomLoop
        extents = (("l0", 12), ("l1", 16), ("l2", 3), ("l3", 100), ("l4", 3))
        sizes = {a: sympy.Integer(n) for a, n in extents}
        nested = types.SimpleNamespace(parallel=["l2"], reduced=["l0", "l1"])
        flat = types.SimpleNamespace(parallel=["l4"], reduced=["l3"])
        placed = [(nested, ["l0", "l1", "l2"]), (flat, ["l4", "l3"])]

        def steps(form):
            args = (list(sizes), placed, OrderedSet(), sizes)
            return realization._atom_loop_steps(form, *args)

        self.assertEqual(steps(AtomLoop(26)), {"l0": 4, "l4": 1})
        self.assertEqual(steps(AtomLoop(26, 8)), {"l0": 8})
        self.assertEqual(steps(AtomLoop(26, 2)), {"l0": 2, "l4": 2})
        self.assertEqual(steps(AtomLoop(8)), {"l4": 1})
        with mock.patch.dict(os.environ, {"ST_ATOM_LOOP": "26:8"}):
            forced = realization._forced_form([], True)
            self.assertEqual(forced["atom_loop"], AtomLoop(26, 8))
            self.assertIsNone(forced["asked"])
        with mock.patch.dict(os.environ, {"ST_ATOM_LOOP": "26::inner"}):
            forced = realization._forced_form([], True)
            self.assertEqual(forced["atom_loop"], AtomLoop(26, 0, "inner"))
        with mock.patch.dict(os.environ, {"ST_ATOM_LOOP": "26:4:middle"}):
            with self.assertRaisesRegex(ValueError, "tree, outer or inner"):
                realization._forced_form([], True)
        with mock.patch.dict(os.environ, {"ST_ATOM_LOOP": ""}):
            self.assertIsNone(realization._forced_form([], True))


class TestSplitTile(TestCase):
    """split_tile.split_lanes on body text: all of a tree's statements in
    named halves, or None (the caller keeps its text)."""

    BODY = [
        "r0_index = tl.arange(0, R0_BLOCK)[None, :]",
        "r0_mask = r0_index < r0_numel",
        "_acc = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)",
        "for r1_offset in tl.range(0, r1_numel, R1_BLOCK):",
        "    tmp0 = tl.load(in_ptr0 + (r0_index + 49*r1_offset), r0_mask, other=0.0)",
        "    _acc = _acc + tmp0",
        "tmp1 = tl.sum(_acc, 1)[:, None]",
        "tl.store(out_ptr0 + (x0), tmp1, xmask)",
    ]

    DRAW = "tl.store(out_ptr0 + (x0), tl.rand(seed, r0_index), r0_mask)"

    def _split(self, lines, block=64, true_masks=()):
        res = split_tile.split_lanes(lines, "r0_", block, 1, true_masks)
        return res and ([ln for group in res[0] for ln in group], res[1])

    def test_halves_and_one_lane_reduce(self):
        text, reduces = self._split(self.BODY)
        self.assertEqual(reduces, 1)
        self.assertEqual(
            text,
            [
                "r0_index_0 = tl.arange(0, 32)[None, :]",
                "r0_index_1 = 32 + tl.arange(0, 32)[None, :]",
                "r0_mask_0 = r0_index_0 < r0_numel",
                "r0_mask_1 = r0_index_1 < r0_numel",
                "_acc_0 = tl.full([XBLOCK, 32], 0, tl.float32)",
                "_acc_1 = tl.full([XBLOCK, 32], 0, tl.float32)",
                "for r1_offset in tl.range(0, r1_numel, R1_BLOCK):",
                "    tmp0_0 = tl.load(in_ptr0 + (r0_index_0 + 49*r1_offset), r0_mask_0, other=0.0)",
                "    tmp0_1 = tl.load(in_ptr0 + (r0_index_1 + 49*r1_offset), r0_mask_1, other=0.0)",
                "    _acc_0 = _acc_0 + tmp0_0",
                "    _acc_1 = _acc_1 + tmp0_1",
                "tmp1 = tl.sum(_acc_0 + _acc_1, 1)[:, None]",
                "tl.store(out_ptr0 + (x0), tmp1, xmask)",
            ],
        )

    def test_a_tile_past_the_cap_is_kept(self):
        self.assertEqual(split_tile.MAX_HALVES, 2)
        self.assertIsNone(self._split(self.BODY, block=128))
        # the cap alone refuses it: the same text is halved once the cap allows
        with mock.patch.object(split_tile, "MAX_HALVES", 4):
            four = self._split(self.BODY, block=128)[0]
        self.assertIn("r0_index_3 = 96 + tl.arange(0, 32)[None, :]", four)
        self.assertIn(
            "tmp1 = tl.sum(_acc_0 + _acc_1 + _acc_2 + _acc_3, 1)[:, None]", four
        )

    def test_a_half_leaves_out_masks_that_are_all_true(self):
        lines = self.BODY[:2] + [
            "tmp0 = tl.load(in_ptr0 + (r0_index), r0_mask & r1_mask & xmask, other=0.0)",
            "tmp1 = tl.where(xmask & r0_mask, tmp0, 0)",
            "tmp2 = tl.where(r0_mask & (xmask), tmp1, 0)",
            "tl.store(out_ptr0 + (x0), tl.sum(tmp2, 1), r1_mask & xmask)",
        ]
        want = [
            "tmp0_0 = tl.load(in_ptr0 + (r0_index_0), r0_mask_0 & r1_mask, other=0.0)",
            "tmp1_0 = tl.where(r0_mask_0, tmp0_0, 0)",
            "tmp2_0 = tl.where(r0_mask_0 & (xmask), tmp1_0, 0)",
            "tl.store(out_ptr0 + (x0), tl.sum(tmp2_0 + tmp2_1, 1), r1_mask & xmask)",
        ]
        text, reduces = self._split(lines, true_masks=("xmask",))
        # half 0 of each statement, then the store (not a half: mask kept)
        self.assertEqual((text[4::2], reduces), (want, 1))
        kept = self._split(lines)[0]
        self.assertIn(want[0].replace("r1_mask", "r1_mask & xmask"), kept)

    def test_welford_states_are_combined_before_the_reduce(self):
        lines = self.BODY[:2] + [
            "m, m2, wt = triton_helpers.welford_reduce(tl.load(in_ptr0 + r0_index, r0_mask), 0, 0, 0, r0_mask, True)",
            "tmp1, tmp2, tmp3 = triton_helpers.welford(m, m2, wt, 1)",
        ]
        text, reduces = self._split(lines)
        self.assertEqual(reduces, 1)
        want = [
            "tmp1, tmp2, tmp3 = triton_helpers.welford_combine(m_0, m2_0, wt_0, m_1, m2_1, wt_1)",
            "tmp1, tmp2, tmp3 = triton_helpers.welford(tmp1, tmp2, tmp3, 1)",
        ]
        self.assertEqual(text[-2:], want)

    def test_text_it_cannot_halve_is_kept(self):
        # a statement form it does not know, a loop header over the tree, a
        # name an `_i` spelling would shadow, a read of the tile's element
        # count
        for bad in (
            self.BODY[:2] + ["if flag:", "    tmp1 = tl.sum(r0_mask, 1)"],
            self.BODY[:2]
            + ["for i in range(R0_BLOCK):", "    tmp1 = tl.sum(r0_mask, 1)"],
            self.BODY + ["_acc_0 = 1"],
            self.BODY[:2]
            + [
                "RBLOCK: tl.constexpr = R0_BLOCK",
                "tmp1 = tl.full([RBLOCK], 0, tl.int32)",
            ],
            # the same through a second constexpr
            self.BODY[:2]
            + [
                "A: tl.constexpr = R0_BLOCK",
                "B: tl.constexpr = A",
                "tmp1 = tl.full([B], 0, tl.int32)",
            ],
            # the block as a value, not a shape entry
            self.BODY[:2]
            + [
                "tmp0 = tl.full([XBLOCK, R0_BLOCK], R0_BLOCK, tl.float32)",
                "tmp1 = tl.sum(tmp0, 1)",
            ],
            # the block as a value inside a list that is not a shape
            self.BODY[:2]
            + [
                "tmp0 = tl.full([XBLOCK, R0_BLOCK], [R0_BLOCK][0], tl.float32)",
                "tmp1 = tl.sum(tmp0, 1)",
            ],
            # a statement that rebinds its own lane-reduce operand: half 1
            # would read half 0's new value
            self.BODY[:3] + ["_acc = _acc + tl.sum(_acc, 1)[:, None]"],
            # draws placed by the flat block (four a Philox round)
            self.BODY[:2] + [self.DRAW.replace("tl.rand", "triton_helpers.rand4x")],
        ):
            self.assertIsNone(self._split(bad), bad)
        # a draw per element by its own offset is halved
        half = "tl.store(out_ptr0 + (x0), tl.rand(seed, r0_index_1), r0_mask_1)"
        self.assertIn(half, self._split(self.BODY[:2] + [self.DRAW])[0])
        # a lane reduce it does not combine is not counted: the emitter holds
        # the count against the IR's reduces over the tree and keeps its text
        amax = self.BODY[:6] + ["tmp1 = triton_helpers.max2(_acc, 1)[:, None]"]
        self.assertEqual(self._split(amax)[1], 0)


class TestInvariants(TestCase):
    """The emission invariants (agent_space/INVARIANTS.md) on hand-built
    programs and realizations: each check fires on its class and stays quiet
    on a sound kernel."""

    def _prog(self, index, ws=None, ws_dtype=torch.float32):
        from torch._inductor.schedule_tree.loopir import (
            Dim,
            GridDim,
            Index,
            Load,
            Param,
            Partial,
            Program,
            Store,
            Value,
        )

        x = Dim("x", 4096)
        prog = Program("k", [x], grid=[GridDim(x, 64)])
        prog.indices = [Index("x0", x)]
        a = Param("in_ptr0", "in", torch.float32, [4096])
        out = Param("out_ptr0", "out", torch.float32, [4096])
        prog.params = [a, out]
        v = Value(1, torch.float32, (x,))
        prog.body = [
            Load(a, index, None, 0.0, v),
            Store(out, prog.indices[0].sym, v, None),
        ]
        if ws is not None:
            w = Param(ws, "workspace", ws_dtype, [64, 1])
            prog.params.append(w)
            prog.partials["buf1"] = Partial("buf1", w, "sum", torch.float32)
            prog.body.append(
                Store(w, prog.indices[0].sym, Value(2, torch.bfloat16, (x,)), None)
            )
        return prog

    def _real(self, **plan):
        from torch._inductor.schedule_tree.realization import InductorPlan, Realization

        ip = InductorPlan({"x": 4096}, {}, False, **plan)
        return Realization([], {}, 64, {}, ip, [], OrderedSet())

    def test_symbols_bound(self):
        from torch._inductor.schedule_tree import invariants

        with V.set_graph_handler(_FakeGraph()):
            prog = self._prog(sympy.Symbol("i_x0", integer=True, nonnegative=True))
            self.assertEqual(
                invariants.symbols_bound(
                    None, self._real(), prog, "x0 = xindex", [], None
                ),
                [],
            )
            leak = sympy.Symbol("i_l0", integer=True, nonnegative=True)
            bad = self._prog(prog.indices[0].sym + 672 * leak)
            found = invariants.symbols_bound(
                None, self._real(), bad, "tl.load(in_ptr1 + (x0 + 672*i_l0))", [], None
            )
            self.assertEqual(len(found), 2, found)
            self.assertIn("i_l0 is not bound", found[0])
            self.assertIn("['i_l0']", found[1])

    def test_aranges_pow2(self):
        from torch._inductor.schedule_tree import invariants

        with V.set_graph_handler(_FakeGraph()):
            prog = self._prog(sympy.Symbol("i_x0"))
            src = "    R0_BLOCK: tl.constexpr = 16\n    r0_index = tl.arange(0, R0_BLOCK)[None, :]\n    xindex = tl.arange(0, XBLOCK)\n"
            self.assertEqual(
                invariants.aranges_pow2(None, self._real(), prog, src, [], None), []
            )
            bad = "    R1_BLOCK: tl.constexpr = 10\n    tmp = tl.arange(0, 12)\n"
            self.assertEqual(
                invariants.aranges_pow2(None, self._real(), prog, bad, [], None),
                ["tl.arange(0, 12)", "R1_BLOCK = 10"],
            )

    def test_blocks_pow2(self):
        from torch._inductor.schedule_tree import invariants

        with V.set_graph_handler(_FakeGraph()):
            prog = self._prog(sympy.Symbol("i_x0"))
            self.assertEqual(
                invariants.blocks_pow2(
                    None, self._real(tile_blocks={"r1_": 16}), prog, "", [], None
                ),
                [],
            )
            found = invariants.blocks_pow2(
                None,
                self._real(tile_blocks={"r1_": 10}, min_blocks={"r0_": 3}),
                prog,
                "",
                [],
                None,
            )
            self.assertEqual(sorted(found), ["r0_ block 3", "r1_ block 10"])
            # a chunk off the powers of two: a multiple of the planner's step
            cases = ((128, []), (1952, []), (2047, ["chunk 2047"]), (48, ["chunk 48"]))
            for chunk, bad in cases:
                real = self._real(chunk=chunk)
                found = invariants.blocks_pow2(None, real, prog, "", [], None)
                self.assertEqual(found, bad)

    def test_storage_consistent(self):
        from torch._inductor.schedule_tree import invariants

        with V.set_graph_handler(_FakeGraph()):
            # a float32 partial (the helper's Partial dtype) in a bf16 workspace
            prog = self._prog(sympy.Symbol("i_x0"), ws="ws0", ws_dtype=torch.bfloat16)
            found = invariants.storage_consistent(
                None, self._real(), prog, "", [], None
            )
            self.assertTrue(
                any("not its partial's torch.float32" in f for f in found), found
            )
            # the fuzz-suite finding: a bf16 partial stored into the fp32 workspace
            prog = self._prog(sympy.Symbol("i_x0"), ws="ws0")
            found = invariants.storage_consistent(
                None, self._real(), prog, "", [], None
            )
            self.assertEqual(
                found, ["store ws0: torch.bfloat16 into a torch.float32 workspace"]
            )
            prog.params[0].storage = prog.params[1].storage = "buf9"
            prog.params[1].dtype = torch.bfloat16
            found = invariants.storage_consistent(
                None, self._real(), prog, "", [], None
            )
            self.assertTrue(any("storage buf9 is" in f for f in found), found)

    def test_check_declines_by_kind(self):
        # the hard checks decline every kernel; a layout check only a
        # generalized realization (an Inductor-shaped kernel is the baseline)
        from torch._inductor.schedule_tree import invariants

        with V.set_graph_handler(_FakeGraph()):
            prog = self._prog(sympy.Symbol("i_x0"))
            invariants.records.clear()
            checks = [
                ("blocks_pow2", lambda *a: ["x block 3"], True),
                ("symbols_bound", lambda *a: ["i_l0"], True),
                ("coalesced", lambda *a: ["lane"], False),
            ]
            with mock.patch.object(invariants, "CHECKS", checks):
                # without a Program only the realization checks run
                found = invariants.check(None, self._real(), None, "", [], None)
                self.assertEqual(found, ["blocks_pow2: x block 3"])
                found = invariants.check(None, self._real(), prog, "", [], None)
                self.assertEqual(found, ["symbols_bound: i_l0"])
                found = invariants.check(
                    None, self._real(generalized=True), prog, "", [], None
                )
                self.assertEqual(found, ["symbols_bound: i_l0", "coalesced: lane"])
            self.assertEqual(
                [r[3] for r in invariants.records], [True, True, False, True, True]
            )


def _leak_graph(x, acc, v):
    # blocks of 16 scaled by their amax: the tree planner's kernel, between a
    # pointwise kernel and two reductions that both lowerings emit with one
    # text; an in-place update of an input
    z = torch.sin(v) * 2
    M, N = x.shape
    b = x.float().view(M, N // 16, 16)
    s = (b.abs().amax(-1, keepdim=True) / 6.0).to(E4)
    q = (b / s.float().clamp(min=1e-12)).clamp(-6, 6)
    code = (q.abs() * 2).round().clamp(max=7).to(torch.uint8)
    code = code | ((q < 0).to(torch.uint8) << 3)
    code = code.view(M, N // 2, 2)
    acc.add_(s.view(M, N // 16).float().sum(0))
    return z, code[..., 0] | (code[..., 1] << 4), s.view(M, N // 16)


def _leak_args(rows):
    torch.manual_seed(0)
    x = torch.randn(rows, 1024, device=GPU_TYPE, dtype=torch.bfloat16)
    torch._dynamo.mark_dynamic(x, 0)
    return x, torch.zeros(64, device=GPU_TYPE), torch.randn(77, device=GPU_TYPE)


class _TraceSink(logging.Handler):
    """The (metadata, payload) of every trace_structured record while attached."""

    def __init__(self):
        super().__init__(logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append((record.metadata, getattr(record, "payload", None)))

    def artifacts(self, name):
        named = [(m["artifact"], p) for m, p in self.records if "artifact" in m]
        return [json.loads(p) for a, p in named if a["name"] == name]


class TestScheduleTreeFallback(TestCase):
    """config.triton.schedule_tree_strict off (suites and gates run it on): a
    lowering that raises with the planner on is run again with it off."""

    def setUp(self):
        super().setUp()
        flags = {
            "triton.schedule_tree_fusion": True,
            "triton.schedule_tree_strict": False,
        }
        ctx = inductor_config.patch(flags)
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)
        self.sink = _TraceSink()
        trace_log = logging.getLogger("torch.__trace")
        trace_log.addHandler(self.sink)
        self.addCleanup(trace_log.removeHandler, self.sink)

    def _fallbacks(self):
        return counters["inductor"][fallback.FALLBACK_COUNTER]

    def _lowering(self, raises):
        """A lowering block that leaves behind what a real one does: kernel
        counts, a counter, a bundler entry, and with the planner on a tree
        kernel whose future failed. `raises`: planner flag -> the error of the
        calls made under it. Returns the block and its list of calls (planner
        flag, futures in the table at entry)."""
        calls = []
        CompiledTritonKernels.cache_clear()
        failed = concurrent.futures.Future()
        failed.set_exception(RuntimeError("ptxas"))

        def lower():
            tree = inductor_config.triton.schedule_tree_fusion
            calls.append((tree, len(CompiledTritonKernels._cache)))
            n = 3 if tree else 5
            metrics.generated_kernel_count += n
            metrics.nodes_num_elem.extend([(None, n)] * n)
            counters["inductor"]["some_count"] += n
            TritonBundler._entries.append(f"entry tree={tree}")
            TritonBundler._static_autotuners.append(f"autotuner tree={tree}")
            if tree:
                CompiledTritonKernels._cache["tree kernel"] = failed
                fallback.note_tree_kernel("triton_tree_0", "the text", ["op0", "op1"])
            if tree in raises:
                raise raises[tree]
            return MockFXGraphCacheOutput()

        return lower, calls

    def _earlier_compiles(self):
        """Counts of compiles before the one under test: a restore that zeroed
        would lose them."""
        self.addCleanup(metrics.reset)
        self.addCleanup(CompiledTritonKernels.cache_clear)
        for name in ("_entries", "_static_autotuners"):
            patch = mock.patch.object(TritonBundler, name, ["earlier"])
            patch.__enter__()
            self.addCleanup(patch.__exit__, None, None, None)
        metrics.generated_kernel_count = 7
        metrics.nodes_num_elem.append((None, 7))
        counters["inductor"]["some_count"] = 7

    def test_fallback_retries_with_the_planner_off_from_the_state_before(self):
        self._earlier_compiles()
        lower, calls = self._lowering(
            {True: RuntimeError("no config compiles\nline 2")}
        )
        fallback.note_tree_kernel("triton_stale_9", "of an earlier lowering", ["op9"])
        out = fallback.lower_with_fallback(lower)
        # the retry starts with no future of the failed attempt in the table
        self.assertEqual(calls, [(True, 0), (False, 0)])
        self.assertTrue(inductor_config.triton.schedule_tree_fusion)
        self.assertTrue(out._schedule_tree_fallback)
        # earlier compiles + the retry; nothing of the failed attempt
        self.assertEqual(metrics.generated_kernel_count, 7 + 5)
        self.assertEqual(metrics.nodes_num_elem, [(None, 7)] + [(None, 5)] * 5)
        self.assertEqual(TritonBundler._entries, ["earlier", "entry tree=False"])
        self.assertEqual(
            TritonBundler._static_autotuners, ["earlier", "autotuner tree=False"]
        )
        want = {"some_count": 7 + 5, fallback.FALLBACK_COUNTER: 1}
        self.assertEqual(dict(counters["inductor"]), want)
        # the record: the first line of the error, and the tree kernels of
        # the failed attempt only, text digest -> decision id
        digest = hashlib.sha256(b"the text").hexdigest()[:16]
        kernel = {"name": "triton_tree_0", "digest": digest, "region": ["op0", "op1"]}
        want = {
            "error": "RuntimeError: no config compiles",
            "last_line": "line 2",
            "tree_kernels": [kernel],
        }
        self.assertEqual(self.sink.artifacts("schedule_tree_fallback"), [want])

    def test_fallback_counter_survives_a_restore(self):
        # a fallback counted while the failed attempt ran (a compile inside
        # the lowering) is not taken back with the attempt's other counts
        self._earlier_compiles()
        inner, _ = self._lowering({True: RuntimeError("inner")})
        lower, _ = self._lowering({True: RuntimeError("outer")})

        def outer():
            if inductor_config.triton.schedule_tree_fusion:
                fallback.lower_with_fallback(inner)
            return lower()

        fallback.lower_with_fallback(outer)
        self.assertEqual(self._fallbacks(), 2)
        self.assertEqual(counters["inductor"]["some_count"], 7 + 5)
        errors = [r["error"] for r in self.sink.artifacts("schedule_tree_fallback")]
        self.assertEqual(errors, ["RuntimeError: inner", "RuntimeError: outer"])

    def test_fallback_strict_raises_the_first_error_untouched(self):
        self._earlier_compiles()
        error = RuntimeError("no config compiles")
        lower, calls = self._lowering({True: error})
        with (
            inductor_config.patch({"triton.schedule_tree_strict": True}),
            mock.patch.object(fallback._Snapshot, "take") as take,
            self.assertRaises(RuntimeError) as raised,
        ):
            fallback.lower_with_fallback(lower)
        self.assertIs(raised.exception, error)
        self.assertIsNone(error.__cause__)
        self.assertEqual(calls, [(True, 0)])
        take.assert_not_called()
        self.assertEqual(self._fallbacks(), 0)
        self.assertEqual(self.sink.artifacts("schedule_tree_fallback"), [])

    def test_fallback_retry_also_fails_raises_it_chained_and_counts_nothing(self):
        self._earlier_compiles()
        first, second = RuntimeError("no config compiles"), ValueError("off too")
        lower, calls = self._lowering({True: first, False: second})
        with (
            self.assertLogs(fallback.log, level="ERROR") as logs,
            self.assertRaises(ValueError) as raised,
        ):
            fallback.lower_with_fallback(lower)
        self.assertIs(raised.exception, second)
        self.assertIs(second.__cause__, first)
        # the first error is logged with its traceback: InductorError keeps
        # only the error it wraps
        self.assertEqual([r.exc_info[1] for r in logs.records], [first])
        self.assertEqual(calls, [(True, 0), (False, 0)])
        self.assertEqual(self._fallbacks(), 0)
        self.assertEqual(self.sink.artifacts("schedule_tree_fallback"), [])

    def test_fallback_lets_compiler_control_flow_and_cancellation_through(self):
        self._earlier_compiles()
        passing = (
            SkipFrame("skip"),
            ShortenTraceback("shorten", first_useful_frame=None),
            KeyboardInterrupt(),
            # of a compile job (an Exception) and of a task (not one)
            concurrent.futures.CancelledError(),
            asyncio.CancelledError(),
        )
        for error in passing:
            with self.subTest(error=type(error).__name__):
                lower, calls = self._lowering({True: error})
                with self.assertRaises(type(error)) as raised:
                    fallback.lower_with_fallback(lower)
                self.assertIs(raised.exception, error)
                self.assertEqual(calls, [(True, 0)])
        # and out of the retry, unchained
        skip = SkipFrame("skip")
        lower, calls = self._lowering({True: RuntimeError("x"), False: skip})
        with self.assertRaises(SkipFrame) as raised:
            fallback.lower_with_fallback(lower)
        self.assertIs(raised.exception, skip)
        self.assertEqual(len(calls), 2)
        self.assertEqual(self._fallbacks(), 0)

    def _assert_no_fallback(self, lower, error, mode):
        # the error names the mode ahead of the first error's own text, and
        # keeps its traceback
        try:
            fallback.lower_with_fallback(lower)
        except RuntimeError as e:
            raised, frames = e, traceback.extract_tb(e.__traceback__)
        self.assertIs(raised.__cause__, error)
        want = f"schedule_tree: no fallback: {mode}\nRuntimeError: no config compiles"
        self.assertEqual(str(raised), want)
        self.assertEqual(frames[-1].name, "lower")

    def test_fallback_not_under_a_bundled_autograd_cache(self):
        # that cache stores the result whatever it is marked as (it does not
        # look at the FX graph cache key), so there the first error is raised
        self._earlier_compiles()
        modes = (
            torch._functorch.config.patch(bundled_autograd_cache=True),
            torch._dynamo.config.patch(caching_precompile=True),
        )
        for mode in modes:
            error = RuntimeError("no config compiles")
            lower, calls = self._lowering({True: error})
            reason = "a bundled autograd cache would store the result"
            with mode:
                self._assert_no_fallback(lower, error, reason)
            self.assertEqual(calls, [(True, 0)])
        self.assertEqual(self._fallbacks(), 0)

    def test_fallback_not_under_aot_runtime_constant_folding(self):
        # there the lowering block splits the constant graph off the graph
        # module in place: a second call would find the constants folded
        self._earlier_compiles()
        error = RuntimeError("no config compiles")
        lower, calls = self._lowering({True: error})
        folding = inductor_config.patch(
            {"aot_inductor.use_runtime_constant_folding": True}
        )
        reason = "runtime constant folding splits the graph in place"
        with V.set_aot_compilation(True), folding:
            self._assert_no_fallback(lower, error, reason)
        self.assertEqual(calls, [(True, 0)])
        self.assertEqual(self._fallbacks(), 0)
        # control flow is not wrapped
        lower, _ = self._lowering({True: SkipFrame("skip")})
        with V.set_aot_compilation(True), folding, self.assertRaises(SkipFrame):
            fallback.lower_with_fallback(lower)
        # either alone falls back
        for ctx in (V.set_aot_compilation(True), folding):
            lower, calls = self._lowering({True: error})
            with ctx:
                fallback.lower_with_fallback(lower)
            self.assertEqual(len(calls), 2)

    # ---- through the compiler, on a device

    def _leg(self, tree, clear=True):
        """_leak_graph compiled from a cold state with the caches on and more
        than one compile worker, run at a second row count, then compiled
        again from a cold Dynamo. tree: the planner on with the text of every
        tree kernel broken where it is emitted, so its compile job fails in
        the pool after the wrapper was generated. clear=False takes the
        future-table clear out of the fallback."""
        torch._dynamo.reset()
        metrics.reset()
        counters.clear()
        leg = types.SimpleNamespace(shape_envs=[], table=[])
        compile_graph = compile_fx.fx_codegen_and_compile

        def compile_and_read_shape_env(*args, **kwargs):
            out = compile_graph(*args, **kwargs)
            env = torch._guards.TracingContext.get().fake_mode.shape_env
            state = {
                "guards": [f"{g.expr} {g.sloc}" for g in env.guards],
                "replacements": {str(k): str(v) for k, v in env.replacements.items()},
                "ranges": {str(k): str(v) for k, v in env.var_to_range.items()},
                "deferred": {
                    str(k): [str(r.expr) for r in v]
                    for k, v in env.deferred_runtime_asserts.items()
                },
            }
            leg.shape_envs.append(state)
            return out

        class Table:
            @staticmethod
            def cache_clear():
                futures = [f.future for f in CompiledTritonKernels._cache.values()]
                failed = sum(f.done() and f.exception() is not None for f in futures)
                pending = sum(not f.done() for f in futures)
                if clear:
                    CompiledTritonKernels.cache_clear()
                left = len(CompiledTritonKernels._cache)
                leg.table.append((len(futures), failed, pending > 0, left))

        emit = fusion._emit

        def broken(snodes, plan, *args, **kwargs):
            self.assertIn("tl.store(", plan.src)
            plan.src = plan.src.replace("tl.store(", "tl.no_such_store(", 1)
            return emit(snodes, plan, *args, **kwargs)

        flags = {
            "triton.schedule_tree_fusion": tree,
            "force_disable_caches": False,
            "fx_graph_cache": True,
            # the kernels compile in the pool whatever the suite's thread cap is
            "compile_threads": max(4, inductor_config.compile_threads),
        }
        moved = ("fxgraph_cache_hit", "fxgraph_cache_miss", fallback.FALLBACK_COUNTER)

        def cache_counts():
            hits = {k: counters["inductor"][k] for k in moved}
            return {
                **hits,
                "autograd_cache_hit": counters["aot_autograd"]["autograd_cache_hit"],
            }

        with contextlib.ExitStack() as stack:
            stack.enter_context(fresh_cache())
            stack.enter_context(inductor_config.patch(flags))
            self.assertTrue(AsyncCompile.wait_process_pool_ready())
            # TORCHINDUCTOR_FORCE_DISABLE_CACHES (the suite's env) wins over
            # a patch: the leg's caches are its own, so it is taken off
            forced = torch.compiler.config._config["force_disable_caches"]
            stack.enter_context(mock.patch.object(forced, "env_value_force", False))
            spy = mock.patch.object(
                compile_fx, "fx_codegen_and_compile", compile_and_read_shape_env
            )
            stack.enter_context(spy)
            stack.enter_context(
                mock.patch.object(fallback, "CompiledTritonKernels", Table)
            )
            stack.enter_context(
                mock.patch.object(fusion, "_emit", broken if tree else emit)
            )
            args, eager_args = _leak_args(512), _leak_args(512)
            eager = _leak_graph(*eager_args)
            compiled = torch.compile(_leak_graph)
            out, codes = run_and_get_code(compiled, *args)
            # against eager the pointwise output and the in-place update of
            # the second input; a rounded output differs from eager at ties
            # and is compared between the legs
            self.assertEqual(out[0], eager[0], rtol=1e-5, atol=1e-5)
            self.assertEqual(args[1], eager_args[1], rtol=0.05, atol=0)
            leg.outs = [o.float() for o in out]
            leg.acc = args[1]
            # the AOT id counts the process's graphs
            leg.codes = [re.sub(r"(?m)^# AOT ID: .*\n", "", c) for c in codes]
            leg.kernels = metrics.generated_kernel_count
            leg.inductor = dict(counters["inductor"])
            leg.saved = counters["aot_autograd"]["autograd_cache_saved"]
            leg.left = len(CompiledTritonKernels._cache)
            entries = _debug_get_cache_entry_list(_leak_graph.__code__)
            leg.guards = [l for e in entries for l in str(e.guard_manager).splitlines()]
            # a second row count: served by the compiled code
            with torch._dynamo.config.patch(error_on_recompile=True):
                leg.outs += [o.float() for o in compiled(*_leak_args(256))]
            # the same graph from a cold Dynamo: what a cache holds, it serves
            torch._dynamo.reset()
            before = cache_counts()
            again = torch.compile(_leak_graph)(*_leak_args(512))
            leg.outs += [o.float() for o in again]
            leg.again = {k: v - before[k] for k, v in cache_counts().items()}
        return leg

    @unittest.skipUnless(HAS_GPU, "compiles Triton kernels")
    def test_fallback_leaves_what_a_planner_off_compile_leaves(self):
        """The leak test of record: a dynamic-shape graph with an in-place
        update, a failed and two unconsumed kernel futures in the table when
        the planner-on attempt fails, the FX graph cache on; against a
        planner-off compile of the same graph from the same cold state."""
        off = self._leg(tree=False)
        fell = self._leg(tree=True)
        # the planner-on attempt generated its wrapper: one tree kernel, and
        # three kernels whose names and texts the planner-off lowering has too
        self.assertEqual((len(off.codes), len(fell.codes)), (1, 2))
        tree_names = set(kernel_names(fell.codes[:1])) - set(kernel_names(off.codes))
        self.assertEqual(len(tree_names), 1, tree_names)
        self.assertEqual(
            len(set(kernel_names(fell.codes[:1])) & set(kernel_names(off.codes))), 3
        )
        self.assertEqual(off.table, [])
        # (b) when the attempt failed the table held three futures, the tree
        # kernel's failed and others still pending; the retry starts with none.
        # The second entry is the cold second invocation's fallback
        self.assertEqual(fell.table[0], (3, 1, True, 0))
        rest = [(n, bad, left) for n, bad, _, left in fell.table[1:]]
        self.assertEqual(rest, [(3, 1, 0)])
        self.assertEqual((off.left, fell.left), (0, 0))
        # equal generated code, wrapper and kernels, and what it computes
        # (the sum into the second input is in the order of the tuned config)
        self.assertEqual(fell.codes[1], off.codes[0])
        self.assertEqual(len(off.outs), 9)
        self.assertEqual(fell.outs, off.outs, rtol=0, atol=0)
        self.assertEqual(fell.acc, off.acc, rtol=1e-5, atol=0)
        # (c) equal kernel counts and counters, bar the fallback counter: the
        # compile-pool counts are those of a compile that reused no future
        self.assertEqual(fell.kernels, off.kernels)
        self.assertEqual(fell.inductor, {**off.inductor, fallback.FALLBACK_COUNTER: 1})
        self.assertGreater(off.inductor["async_compile_cache_miss"], 0)
        # (a) the ShapeEnv: equal replacements, ranges and deferred asserts.
        # A guard is not taken back: the guards are the planner-off compile's
        # plus index-width bounds of kernels the failed attempt lowered, so
        # the code is valid on no size the planner-off compile's is not
        env, off_env = fell.shape_envs[-1], off.shape_envs[-1]
        for part in ("replacements", "ranges", "deferred"):
            self.assertEqual(env[part], off_env[part], part)
        self.assertTrue(off_env["guards"])
        self.assertEqual([g for g in off_env["guards"] if g not in env["guards"]], [])
        added = [g for g in env["guards"] if g not in off_env["guards"]]
        self.assertGreater(len(added), 0)
        for guard in added:
            self.assertRegex(guard, r" <= 2147483647 .*in can_use_32bit_indexing\)$")
        # the same in Dynamo's guards
        self.assertEqual([l for l in off.guards if l not in fell.guards], [])
        dynamo_added = [l for l in fell.guards if l not in off.guards]
        self.assertEqual(len(dynamo_added), len(added), dynamo_added)
        for guard in dynamo_added:
            self.assertRegex(guard, r" <= 2147483647 .*in can_use_32bit_indexing\)")
        # (d) the planner-off compile was saved and a cold second invocation
        # is served by a cache; the fallback was not saved, compiles again
        # and is counted again
        self.assertEqual((off.saved, fell.saved), (1, 0))
        self.assertEqual(
            off.again["autograd_cache_hit"] + off.again["fxgraph_cache_hit"], 2
        )
        self.assertEqual(off.again[fallback.FALLBACK_COUNTER], 0)
        want = {
            "fxgraph_cache_hit": 0,
            "fxgraph_cache_miss": 1,
            "autograd_cache_hit": 0,
            fallback.FALLBACK_COUNTER: 1,
        }
        self.assertEqual(fell.again, want)
        self.assertEqual(len(self.sink.artifacts("schedule_tree_fallback")), 2)
        # an unrelated later compile, the planner on: its tree kernels ship
        # (take_all: the default mode takes no tree kernel for rms_sum)
        args = (
            torch.rand(30000, 512, device=GPU_TYPE) + 0.5,
            torch.rand(512, device=GPU_TYPE),
        )
        later = {"force_disable_caches": True, "triton.schedule_tree_mode": "take_all"}
        with inductor_config.patch(later):
            out = torch.compile(rms_sum)(*args)
        self.assertEqual(out, rms_sum(*args), rtol=1e-3, atol=1e-3)
        self.assertGreater(len(fallback.tree_kernels), 0)
        self.assertEqual(self._fallbacks(), 2)

    @unittest.skipUnless(HAS_GPU, "compiles Triton kernels")
    def test_fallback_without_the_clear_is_served_the_failed_attempts_futures(self):
        """The fail-before leg of the leak test: with the clear of the future
        table taken out of the fallback, the retry starts with the failed
        future of the tree kernel in the table and is served the futures of
        the failed attempt for the two texts it shares with it."""
        off = self._leg(tree=False)
        fell = self._leg(tree=True, clear=False)
        self.assertEqual(fell.table[0], (3, 1, True, 3))
        hits = "async_compile_cache_hit"
        self.assertEqual(fell.inductor[hits], off.inductor[hits] + 2)
        self.assertEqual(fell.codes[1], off.codes[0])

    @unittest.skipUnless(HAS_GPU, "compiles Triton kernels")
    def test_fallback_record_names_the_tree_kernel_without_the_shadow_log(self):
        texts = []
        emit = fusion._emit

        def broken(snodes, plan, *a, **kw):
            plan.src = plan.src.replace("tl.store(", "tl.no_such_store(", 1)
            texts.append((plan.src, [s.get_name() for s in snodes]))
            return emit(snodes, plan, *a, **kw)

        flags = {"triton.schedule_tree_shadow_log": False, "force_disable_caches": True}
        with inductor_config.patch(flags), mock.patch.object(fusion, "_emit", broken):
            _, codes = run_and_get_code(torch.compile(_leak_graph), *_leak_args(512))
        self.assertEqual(self._fallbacks(), 1)
        [(text, region)] = texts
        [record] = self.sink.artifacts("schedule_tree_fallback")
        self.assertIn("no_such_store", record["last_line"])
        [kernel] = record["tree_kernels"]
        self.assertIn(kernel["name"], kernel_names(codes[:1]))
        self.assertNotIn(kernel["name"], kernel_names(codes[1:]))
        self.assertEqual(
            kernel["digest"], hashlib.sha256(text.encode()).hexdigest()[:16]
        )
        self.assertEqual(kernel["region"], region)

    @unittest.skipUnless(HAS_GPU, "compiles Triton kernels")
    def test_fallback_strict_raises_through_the_compiler(self):
        emit = fusion._emit

        def broken(snodes, plan, *a, **kw):
            plan.src = plan.src.replace("tl.store(", "tl.no_such_store(", 1)
            return emit(snodes, plan, *a, **kw)

        flags = {"triton.schedule_tree_strict": True, "force_disable_caches": True}
        with inductor_config.patch(flags), mock.patch.object(fusion, "_emit", broken):
            with self.assertRaisesRegex(Exception, "no_such_store"):
                torch.compile(_leak_graph)(*_leak_args(512))
        self.assertEqual(self._fallbacks(), 0)
        self.assertEqual(self.sink.artifacts("schedule_tree_fallback"), [])

    @unittest.skipUnless(HAS_GPU, "compiles Triton kernels")
    def test_fallback_planner_off_never_enters_the_helper(self):
        args = (
            torch.rand(3000, 512, device=GPU_TYPE) + 0.5,
            torch.rand(512, device=GPU_TYPE),
        )
        flags = {"triton.schedule_tree_fusion": False, "force_disable_caches": True}
        entered = AssertionError("the planner is off")
        with inductor_config.patch(flags):
            with mock.patch.object(
                fallback, "lower_with_fallback", side_effect=entered
            ):
                out = torch.compile(rms_sum)(*args)
        self.assertEqual(out, rms_sum(*args), rtol=1e-3, atol=1e-3)
        # and the control: with the planner on the compile goes through it
        torch._dynamo.reset()
        with inductor_config.patch({"force_disable_caches": True}):
            with mock.patch.object(
                fallback, "lower_with_fallback", side_effect=entered
            ):
                with self.assertRaisesRegex(Exception, "the planner is off"):
                    torch.compile(rms_sum)(*args)

    @unittest.skipUnless(HAS_GPU, "compiles Triton kernels")
    def test_fallback_aot_compile(self):
        """The AOT branch of the lowering block: the main graph's lowering
        fails with the planner on and the retry builds the package."""

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.rand(512, device=GPU_TYPE))

            def forward(self, x):
                return rms_sum(x, self.w)

        model, x = Model(), torch.rand(3000, 512, device=GPU_TYPE) + 0.5
        lowered = []
        codegen = GraphLowering.codegen_with_cpp_wrapper

        def failing(graph):
            lowered.append(inductor_config.triton.schedule_tree_fusion)
            if lowered[-1]:
                raise RuntimeError("no config compiles")
            return codegen(graph)

        patch = mock.patch.object(GraphLowering, "codegen_with_cpp_wrapper", failing)
        with patch, tempfile.TemporaryDirectory() as d:
            program = torch.export.export(model, (x,))
            path = os.path.join(d, "model.pt2")
            torch._inductor.aoti_compile_and_package(program, package_path=path)
            self.assertEqual(lowered, [True, False])
            self.assertEqual(self._fallbacks(), 1)
            try:
                loaded = torch._inductor.aoti_load_package(path)
            except RuntimeError as e:
                if "Error in dlopen" not in str(e):
                    raise
                self.skipTest(f"the built package does not load on this host: {e}")
            out = loaded(x)
        self.assertEqual(out, model(x), rtol=1e-3, atol=1e-3)


def _acc(n=1000, e=64, init=None):
    """g = init (zeros when None); the accumulate tests scatter-add into it"""
    return torch.zeros(n, e, device=GPU_TYPE) if init is None else init


def _acc_plain(h, i, v):
    return h + _acc().index_put((i,), v, accumulate=True)


def _acc_swapped(h, i, v):
    return _acc().index_put((i,), v, accumulate=True) + h


def _acc_masked(h, i, v):
    mask = (i > 5).unsqueeze(-1)
    g = torch.ops.aten._unsafe_masked_index_put_accumulate(_acc(), mask, [i], v)
    return h + g


def _acc_two_scatters(h, i, v):
    g = _acc().index_put((i,), v, accumulate=True)
    return h + g.index_put((i + 1,), v * 2, accumulate=True)


def _acc_computed_init(h, i, v):
    return h + (h * 3).index_put((i,), v, accumulate=True)


def _acc_cloned_input(h, i, v):
    return h + torch.ops.aten._unsafe_index_put(h, [i], v, True)


def _acc_converted_h(h, i, v):
    return h.to(torch.int32).float() + _acc().index_put((i,), v, accumulate=True)


_ACC_FORMS = {
    f.__name__[5:]: f
    for f in (
        _acc_plain,
        _acc_swapped,
        _acc_masked,
        _acc_two_scatters,
        _acc_computed_init,
        _acc_cloned_input,
        _acc_converted_h,
    )
}
# one scatter into zeros: an element takes h + v either way, the same bits
_ACC_EXACT = ("plain", "swapped", "masked", "converted_h")


def _dec_two_readers(h, i, v):
    g = _acc().index_put((i,), v, accumulate=True)
    return h + g, g.sum()


def _dec_graph_output(h, i, v):
    g = _acc().index_put((i,), v, accumulate=True)
    return h + g, g


def _dec_view_output(h, i, v):
    g = _acc().index_put((i,), v, accumulate=True)
    return h + g, g[:10]


def _dec_extern_reader(h, i, v):
    return _acc().index_put((i,), v, accumulate=True) @ h.t()


def _dec_narrowing(h, i, v):
    g = _acc().index_put((i,), v, accumulate=True)
    return (h + g).to(torch.bfloat16)


def _dec_not_add(h, i, v):
    return h * _acc().index_put((i,), v, accumulate=True)


def _dec_h_reads_buf(h, i, v):
    g = _acc().index_put((i,), v, accumulate=True)
    return g * 2 + g


def _dec_other_element(h, i, v):
    return h + _acc().index_put((i,), v, accumulate=True).flip(0)


def _dec_broadcast(h, i, v):
    return h + _acc(e=1).index_put((i,), v[:, :1], accumulate=True)


def _dec_plain_write(h, i, v):
    g = _acc().index_put((i,), v, accumulate=True)
    return h + g.index_put((torch.arange(4, device=i.device),), v[:4])


_ACC_DECLINES = {
    "two_readers": (_dec_two_readers, "is read by"),
    "graph_output": (_dec_graph_output, "is a graph output"),
    "view_output": (_dec_view_output, "is a graph output"),
    "extern_reader": (_dec_extern_reader, "is not pointwise"),
    "narrowing": (_dec_narrowing, "post-add narrowing"),
    "not_add": (_dec_not_add, "is not buf"),
    "h_reads_buf": (_dec_h_reads_buf, "h reads buf"),
    "other_element": (_dec_other_element, "at another element"),
    "broadcast": (_dec_broadcast, "has another layout"),
    "plain_write": (_dec_plain_write, "not atomic_add"),
}


@instantiate_parametrized_tests
class TestAccumulateForwarding(TestCase):
    """schedule_tree/accumulate.py: buf = init; scatter_add(buf, v);
    out = buf + h becomes out = init + h; scatter_add(out, v) under
    config.triton.schedule_tree_accumulate_forwarding; with the switch off
    the region is only recorded."""

    def setUp(self):
        super().setUp()
        torch.manual_seed(0)
        self.h = torch.randn(1000, 64, device=GPU_TYPE)
        self.v = torch.randn(300, 64, device=GPU_TYPE)
        self.unique = torch.randperm(999, device=GPU_TYPE)[:300]
        self.duplicate = torch.randint(0, 40, (300,), device=GPU_TYPE)

    def _compile(self, fn, *args, on, dynamic=False, **patch):
        """(output, kernel names, the accumulate records)"""
        flags = {
            "triton.schedule_tree_fusion": True,
            "triton.schedule_tree_strict": True,
            "triton.schedule_tree_shadow_log": True,
            "triton.schedule_tree_accumulate_forwarding": on,
            "force_disable_caches": True,
            **patch,
        }
        accumulate.accumulate_log.clear()
        torch._dynamo.reset()
        with inductor_config.patch(flags):
            compiled = torch.compile(fn, dynamic=dynamic)
            out, codes = run_and_get_code(compiled, *args)
        return out, kernel_names(codes), list(accumulate.accumulate_log)

    @parametrize("form", list(_ACC_FORMS))
    def test_forwards(self, form):
        fn = _ACC_FORMS[form]
        args = (self.h, self.unique, self.v)
        off, off_kernels, (rec,) = self._compile(fn, *args, on=False)
        self.assertEqual((rec.decline, rec.forwarded), ("", False))
        self.assertEqual(rec.nbytes, 1000 * 64 * 4)
        on, on_kernels, (rec,) = self._compile(fn, *args, on=True)
        self.assertEqual((rec.decline, rec.forwarded), ("", True))
        # the init's launch is gone
        self.assertEqual(len(on_kernels), len(off_kernels) - 1)
        self.assertEqual(off, fn(*args))
        if form in _ACC_EXACT:
            self.assertEqual(on, off, rtol=0, atol=0)
        else:
            self.assertEqual(on, off, rtol=1e-5, atol=1e-5)
        # duplicates: the sum is reassociated, rounding only at these values
        args = (self.h, self.duplicate, self.v)
        on, _, (rec,) = self._compile(fn, *args, on=True)
        self.assertTrue(rec.forwarded)
        self.assertEqual(on, fn(*args), rtol=1e-4, atol=1e-4)
        self.assertNotEqual(on, self.h + 0, rtol=1e-4, atol=1e-4)

    def test_recognizer_alone_changes_no_text(self):
        args = (self.h, self.duplicate, self.v)

        def codes(on, recognizer=True):
            torch._dynamo.reset()
            flags = {
                "triton.schedule_tree_fusion": True,
                "triton.schedule_tree_strict": True,
                "triton.schedule_tree_accumulate_forwarding": on,
                "force_disable_caches": True,
            }
            if recognizer:
                target = accumulate.forward_accumulates
            else:
                target = mock.Mock(return_value=None)
            with (
                inductor_config.patch(flags),
                mock.patch.object(accumulate, "forward_accumulates", target),
            ):
                _, text = run_and_get_code(torch.compile(_acc_plain), *args)
            return [re.sub(r"(?m)^# AOT ID: .*\n", "", c) for c in text]

        without = codes(False, recognizer=False)
        self.assertEqual(codes(False), without)
        self.assertNotEqual(codes(True), without)

    def test_untouched_element_keeps_stock_sign_of_zero(self):
        # stock adds h to a zero buffer: -0.0 + 0.0 is +0.0, and forwarding
        # computes that same sum rather than h alone
        h = torch.full((1000, 64), -0.0, device=GPU_TYPE)
        v = torch.full((300, 64), -0.0, device=GPU_TYPE)
        args = (h, self.unique, v)
        self.assertTrue(torch.signbit(h).all())
        for fn in (_acc_plain, _acc_swapped):
            off, _, _ = self._compile(fn, *args, on=False)
            on, _, (rec,) = self._compile(fn, *args, on=True)
            self.assertTrue(rec.forwarded)
            self.assertFalse(torch.signbit(off).any())
            self.assertFalse(torch.signbit(on).any())

    def test_special_values_differ_where_an_update_lands(self):
        # the expected differences of the reassociation: stock overflows the
        # zero buffer before h is added; forwarded, h is added first
        inf = float("inf")
        h = torch.zeros(1000, 64, device=GPU_TYPE)
        h[0], h[1], h[2], h[3] = -3e38, -inf, -inf, 1.5
        i = torch.tensor([0, 0, 1, 1, 2], device=GPU_TYPE)
        v = torch.full((5, 64), 3e38, device=GPU_TYPE)
        off, _, _ = self._compile(_acc_plain, h, i, v, on=False)
        on, _, (rec,) = self._compile(_acc_plain, h, i, v, on=True)
        self.assertTrue(rec.forwarded)
        self.assertEqual(off, _acc_plain(h, i, v))
        self.assertEqual(off[:4, 0].tolist(), [inf, float("nan"), -inf, 1.5])
        self.assertEqual(on[0], torch.full((64,), 3e38, device=GPU_TYPE))
        self.assertEqual(on[1:4, 0].tolist(), [-inf, -inf, 1.5])
        self.assertEqual(on[2:], off[2:], rtol=0, atol=0)

    def test_readers_of_out_see_the_scattered_values(self):
        def fn(h, i, v):
            out = h + _acc().index_put((i,), v, accumulate=True)
            return out * 2, out.sum(0), out

        args = (self.h, self.duplicate, self.v)
        on, _, (rec,) = self._compile(fn, *args, on=True)
        self.assertTrue(rec.forwarded)
        ref = fn(*args)
        self.assertEqual(on, ref, rtol=1e-4, atol=1e-4)
        # non-vacuous: without the updates every output is far off
        for got, unscattered in zip(on, (self.h * 2, self.h.sum(0), self.h)):
            self.assertNotEqual(got, unscattered, rtol=1e-4, atol=1e-4)

    def test_fused_reader_reads_bf16_storage_when_forwarded(self):
        # out is bf16 and its reader is fused with the consumer. Inductor
        # hands the reader the float32 sum, before the store rounds it.
        # Forwarded, out is complete only after the scatter, so the reader is
        # its own kernel (no launch saved) and loads the rounded bf16 value:
        # eager's value, not Inductor's. Unique indices: one update a row
        h, v = self.h.to(torch.bfloat16), self.v.to(torch.bfloat16)
        hit = torch.zeros(1000, dtype=torch.bool, device=GPU_TYPE)
        hit[self.unique] = True

        def fn(h, i, v):
            out = h + torch.zeros_like(h).index_put((i,), v, accumulate=True)
            return out, out.float() * 3

        args = (h, self.unique, v)
        exact = fn(h.double(), self.unique, v.double())[0] * 3
        planner_off = {"triton.schedule_tree_fusion": False}
        (stock, stock_r), names, _ = self._compile(fn, *args, on=False, **planner_off)
        (off, off_r), off_names, (rec,) = self._compile(fn, *args, on=False)
        self.assertEqual((rec.decline, rec.forwarded), ("", False))
        (on, on_r), on_names, (rec,) = self._compile(fn, *args, on=True)
        self.assertEqual((rec.decline, rec.forwarded), ("", True))
        self.assertEqual([len(n) for n in (names, off_names, on_names)], [3, 3, 3])
        for out in (off, on, fn(*args)[0]):
            self.assertEqual(out, stock, rtol=0, atol=0, exact_dtype=True)
        self.assertEqual(off_r, stock_r, rtol=0, atol=0)
        # compute precision: the reader is the float64 sum to float32 rounding
        self.assertEqual(stock_r.double(), exact, rtol=1e-6, atol=0)
        self.assertNotEqual(stock_r[hit], stock[hit].float() * 3, rtol=0, atol=0)
        # storage precision: the reader is the stored bf16 value's, as eager's
        self.assertEqual(on_r, on.float() * 3, rtol=0, atol=0)
        self.assertEqual(on_r, fn(*args)[1], rtol=0, atol=0)
        self.assertEqual(on_r.double(), exact, rtol=2.0**-8, atol=0)
        # the control: at the float32 bound the forwarded reader fails
        with self.assertRaises(AssertionError):
            self.assertEqual(on_r.double(), exact, rtol=1e-6, atol=0)
        # rows no update lands on are exact in bf16 either way
        self.assertEqual(on_r[~hit], stock_r[~hit], rtol=0, atol=0)

    @parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_duplicate_updates_are_lost_when_forwarded(self, dtype):
        # What the switch does today, not a wanted result: forwarded, each
        # update is added into h on its own, and one of a quarter of h's unit
        # in the last place rounds away. Eager and Inductor sum the 100 updates
        # of row 0 in the zero buffer first. Nobody flips the default past this
        base = 4 / torch.finfo(dtype).eps
        h = torch.full((1000, 64), base, device=GPU_TYPE, dtype=dtype)
        v = torch.ones(100, 64, device=GPU_TYPE, dtype=dtype)
        i = torch.zeros(100, dtype=torch.int64, device=GPU_TYPE)

        def fn(h, i, v):
            return h + torch.zeros_like(h).index_put((i,), v, accumulate=True)

        eager, exact = fn(h, i, v), fn(h.double(), i, v.double())
        self.assertEqual(eager.double(), exact, rtol=0, atol=0)
        self.assertEqual(eager[0], h[0] + 100, rtol=0, atol=0)
        planner_off = {"triton.schedule_tree_fusion": False}
        stock, _, _ = self._compile(fn, h, i, v, on=False, **planner_off)
        off, _, (rec,) = self._compile(fn, h, i, v, on=False)
        self.assertEqual((rec.decline, rec.forwarded), ("", False))
        on, _, (rec,) = self._compile(fn, h, i, v, on=True)
        self.assertEqual((rec.decline, rec.forwarded), ("", True))
        for out in (stock, off):
            self.assertEqual(out, eager, rtol=0, atol=0, exact_dtype=True)
        # forwarded, all 100 are gone: the output is h, bit for bit
        self.assertEqual(on, h, rtol=0, atol=0, exact_dtype=True)
        self.assertNotEqual(on[0], eager[0], rtol=0, atol=99)

    def test_dynamic_shapes(self):
        def fn(h, i, v):
            return h + torch.zeros_like(h).index_put((i,), v, accumulate=True)

        args = (self.h, self.duplicate, self.v)
        on, _, (rec,) = self._compile(fn, *args, on=True, dynamic=True)
        self.assertEqual((rec.decline, rec.forwarded), ("", True))
        self.assertEqual(on, fn(*args), rtol=1e-4, atol=1e-4)

    @parametrize("case", list(_ACC_DECLINES))
    def test_declines(self, case):
        fn, words = _ACC_DECLINES[case]
        # unique indices: atomic adds onto one element land in any order
        args = (self.h, self.unique, self.v)
        off, off_kernels, _ = self._compile(fn, *args, on=False)
        on, on_kernels, records = self._compile(fn, *args, on=True)
        self.assertEqual(len(records), 1)
        self.assertFalse(records[0].forwarded)
        self.assertIn(words, records[0].decline)
        self.assertEqual(len(on_kernels), len(off_kernels))
        self.assertEqual(on, off, rtol=0, atol=0)
        self.assertEqual(on, fn(*args), rtol=1e-4, atol=1e-4)

    @parametrize(
        "patch,words",
        [
            ({"batch_invariant": True}, "batch-invariant mode"),
            ({"numerics": "strict"}, "numerics mode strict"),
        ],
    )
    def test_declines_numerics_modes(self, patch, words):
        args = (self.h, self.duplicate, self.v)
        on, _, records = self._compile(_acc_plain, *args, on=True, **patch)
        self.assertEqual([r.forwarded for r in records], [False])
        self.assertIn(words, records[0].decline)
        self.assertEqual(on, _acc_plain(*args), rtol=1e-4, atol=1e-4)

    def test_declines_input_mutation(self):
        # the scatter mutates the graph input itself: no init to move
        def fn(h, i, v):
            h.index_put_((i,), v, accumulate=True)

        outs = []
        for on in (False, True):
            h = self.h.clone()
            _, _, records = self._compile(fn, h, self.unique, self.v, on=on)
            self.assertEqual([r.forwarded for r in records], [False])
            self.assertIn("is not written by a pointwise init", records[0].decline)
            outs.append(h)
        ref = self.h.clone()
        fn(ref, self.unique, self.v)
        self.assertEqual(outs[0], ref, rtol=1e-4, atol=1e-4)
        self.assertEqual(outs[1], outs[0], rtol=0, atol=0)

    def test_inductor_deterministic_is_recorded_not_a_decline(self):
        args = (self.h, self.unique, self.v)
        off, _, (rec,) = self._compile(_acc_plain, *args, on=False)
        self.assertFalse(rec.deterministic)
        on, _, (rec,) = self._compile(_acc_plain, *args, on=True, deterministic=True)
        self.assertEqual((rec.forwarded, rec.deterministic), (True, True))
        self.assertEqual(on, off, rtol=0, atol=0)

    def test_cpu_region_is_recorded_not_rewritten(self):
        def fn(h, i, v):
            return h + torch.zeros(1000, 64).index_put((i,), v, accumulate=True)

        args = (self.h.cpu(), self.unique.cpu(), self.v.cpu())
        on, _, (rec,) = self._compile(fn, *args, on=True)
        self.assertEqual((rec.forwarded, rec.consumer != ""), (False, True))
        self.assertIn("is on cpu, not on a GPU", rec.decline)
        self.assertEqual(on, fn(*args), rtol=1e-5, atol=1e-5)

    def test_deterministic_algorithms_never_forward(self):
        args = (self.h, self.duplicate, self.v)
        with DeterministicGuard(True):
            on, _, records = self._compile(_acc_plain, *args, on=True)
            ref = _acc_plain(*args)
        self.assertFalse(any(r.forwarded for r in records))
        self.assertEqual(on, ref, rtol=1e-4, atol=1e-4)

    def test_full_coverage(self):
        from torch._inductor import ir

        device = torch.device("cpu")

        def fixed(size, stride, offset=0):
            return ir.FixedLayout(
                device, torch.float32, size, stride, sympy.Integer(offset)
            )

        self.assertTrue(accumulate.full_coverage(fixed([4, 8], [8, 1])))
        self.assertTrue(accumulate.full_coverage(fixed([4, 8], [1, 4])))
        # gapped, broadcast, offset: storage the write does not cover once
        self.assertFalse(accumulate.full_coverage(fixed([4, 8], [16, 1])))
        self.assertFalse(accumulate.full_coverage(fixed([4, 8], [8, 2])))
        self.assertFalse(accumulate.full_coverage(fixed([4, 8], [0, 1])))
        self.assertFalse(accumulate.full_coverage(fixed([4, 8], [8, 1], 8)))
        with V.set_graph_handler(_FakeGraph()):
            base = ir.Buffer(name="base", layout=fixed([32], [1]))
            view = ir.ReinterpretView(data=base, layout=fixed([4, 8], [8, 1]))
            self.assertFalse(accumulate.full_coverage(ir.NonOwningLayout(view)))
            self.assertFalse(
                accumulate.full_coverage(
                    ir.FlexibleLayout(device, torch.float32, [4, 8])
                )
            )
            # a mutation's destination: the buffer itself, never through a view
            box = ir.TensorBox(ir.StorageBox(base))
            self.assertIs(accumulate.storage_of(box), base)
            self.assertIsNone(accumulate.storage_of(ir.TensorBox(view)))
            self.assertIsNone(accumulate.storage_of(None))


if __name__ == "__main__":
    if HAS_GPU and IS_H100:
        run_tests()
    else:
        # the legality tests need no device
        unittest.main(defaultTest="TestScheduleTreeLegality")
