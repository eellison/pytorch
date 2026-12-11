# Owner(s): ["module: inductor"]
"""Property fuzzer for the schedule tree (INVARIANTS.md, part 2).

A seeded generator of small random graphs over the op families the tree
targets: reshape / permute / pad / cat / slice views, reductions over subsets
of dims (sum, amax, mean, var_mean, softmax), broadcasts, dtype casts,
channels-last strides and odd extents. Each graph is compiled with the tree
off and in take_all at small shapes; a case fails on a numerics mismatch
between the two compiles (eager agreeing with the off compile), an internal
error (an exception or a shadow record of kind `internal`), or an emission
invariant that declined a kernel (invariants.records). Failures are
minimized by dropping statements, and grouped into classes.

As a test (run_tests) it fuzzes SCHEDULE_TREE_FUZZ_CASES seeds (default 4,
a smoke) from SCHEDULE_TREE_FUZZ_SEED and fails on any class; as a script:

python test_schedule_tree_fuzz.py --cases 300 --seed 0 --out DIR [--repro SEED] [--family F]

Families (FAMILIES) seed each graph with the shapes the tree's spellings need
(sibling and nested reduce trees, the held move, row + column sums, gathers
and opaque views, cat / chunk offsets, a dynamic dim) before the op mix; a
case also compares the tree's outputs with eager (numerics-vs-eager) and
records the spellings taken (detail["taken"]: status, realizer, moves,
programs per tree record). Nightly: on the remote runner,
submit.sh WORKTREE BUNDLE "python $TORCH_ROOT/test/inductor/test_schedule_tree_fuzz.py --cases 600 --seed 0 --out $OUT".

Special values (SPECIAL, `--special CLASS`): the same graphs on inputs with a
line that is all -inf along every dim (a fully masked row), one +inf or one
NaN. Random normal inputs never reach a reduction's identity or a combine of
two non-finite partials (an all -inf piece of a partitioned online softmax
was NaN while every seed passed).
"""

import argparse
import json
import os
import random
import sys
import tempfile
import time
import traceback
import unittest.mock


# Triton's artifacts of every compiled kernel land here: the Triton audit
# (schedule_tree.triton_audit) reads the tree kernels' TTGIR / PTX back
os.environ.setdefault("TRITON_CACHE_DIR", tempfile.mkdtemp(prefix="st_fuzz_triton_"))

import torch
from torch._inductor import config as inductor_config
from torch._inductor.codecache import PyCodeCache
from torch._inductor.schedule_tree import fusion, invariants, triton_audit, triton_emit
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import run_tests, TestCase
from torch.testing._internal.inductor_utils import HAS_GPU
from torch.utils._ordered_set import OrderedSet


DEV = "cuda"
EXTENTS = [1, 2, 3, 5, 7, 8, 12, 14, 16, 28, 33, 64, 96, 100, 129, 256]
DTYPES = [torch.float32, torch.bfloat16, torch.float16]
UNARY = [
    "torch.exp",
    "torch.relu",
    "torch.sigmoid",
    "torch.abs",
    "torch.erf",
    "torch.neg",
]
BINARY = ["torch.add", "torch.mul", "torch.sub", "torch.maximum"]
REDUCE = ["sum", "amax", "mean", "var_mean", "softmax"]


FAMILIES = [
    "mix",  # the generic op mix below
    "sibling_reduce",  # reductions of one tensor over different dim subsets, consumed together
    "nested_reduce",  # a reduction of a reduction, the first kept too (nested range trees)
    "held",  # a whole-tensor statistic replicated into a large pointwise (the held move)
    "rowcol",  # row and column sums of one tensor (grid-reduce / split, workspace stores)
    "gather_view",  # gathers and opaque views: index_select, as_strided, pad + slice, flip
    "cat_chunk",  # cat and chunk offsets read by reductions and pointwise
    "piece_readback",  # a partitioned (cat + sink) pointwise store read by a slice in the same kernel
    "dynamic",  # a dim marked dynamic on the input
]
# asked for by name only: a seed's own pick stays over FAMILIES, so the
# nightly's seeds keep their graphs
EXTRA_FAMILIES = [
    "sink_softmax",  # softmax / log_softmax over cat([scores, sink]), the sink column kept or dropped
    "peel_slice",  # a reduction over cat([side, row]) / cat([row, side]) beside a leading / trailing slice of the cat
    "reduce_reentry",  # a row's keepdim reduction expanded over the row and reduced over it again
    "fallback_between",  # a fallback kernel on the path from a pointwise to one of two reductions fused ahead of it
]
# the peel_slice seeds of the smoke. 5 and 14: a leading side whose slice drops
# it, in both spellings (the sliced member is not cut; its accesses took the
# main piece's start: wrong values at 512 rows, a store past the buffer at
# 2048). 6: the same with a trailing side.
PEEL_SEEDS = [5, 6, 14]
# the fallback_between seeds whose extra steps keep the out-of-order take: an
# OrderError at compile before the turned intermediate check
BETWEEN_SEEDS = [4, 5, 6, 15]
# reduce_reentry: the reduction the row's value comes from ({c}: the row, {w}:
# 1 / its width), and the one that reduces its expansion ({m}: the value). The
# second counts lanes: an amax of the expanded value is the same over one lane
# as over the row, so a reduce that saw a single lane passes it (so does the
# var, 0 either way: it is here for the multi-accumulator combine)
REENTRY_INNER = {
    "sum": "{c}.sum(dim=-1, keepdim=True)",
    "mean": "{c}.mean(dim=-1, keepdim=True)",
    "amax": "{c}.amax(dim=-1, keepdim=True)",
    "amin": "{c}.amin(dim=-1, keepdim=True)",
    "prod": "({c} * {w} + 1.0).prod(dim=-1, keepdim=True)",
    "var": "{c}.var(dim=-1, keepdim=True)",
    "argmax": "{c}.argmax(dim=-1, keepdim=True).float()",
    "softmax": "torch.softmax({c}, dim=-1).amax(dim=-1, keepdim=True)",
    "logsumexp": "torch.logsumexp({c}, dim=-1, keepdim=True)",
}
REENTRY_OUTER = {
    "sum": "{m}.expand_as({c}).sum(dim=-1)",
    "mean": "{m}.expand_as({c}).mean(dim=-1)",
    "prod": "(torch.tanh({m}) * {w} + 1.0).expand_as({c}).prod(dim=-1)",
    "var": "{m}.expand_as({c}).var(dim=-1)",
}
# the plans a reduce_reentry seed is compiled in: (schedule_tree_mode, the
# decision seam's environment). The lanes plan is the row kernel with no x
# dimension, where a reduce result is one element
REENTRY_PLANS = {
    "take_all": ("take_all", {}),
    "lanes": (
        "additive",
        {"ST_FUSION_DECISION_BYPASS": "1", "ST_FUSION_DECISION_PREFER": "lanes"},
    ),
}
# (family, seed), the family asked for by name -> the wrong-rows ledger row
# of a known failure
FUZZ_KNOWN: dict[tuple[str, int], str] = {}
# input classes of special values (poison)
SPECIAL = ["ninf_lines", "pinf", "nan"]
# (family, seed, special) -> the wrong-rows ledger row of a known failure
SPECIAL_KNOWN: dict[tuple[str, int, str], str] = {}


class Gen:
    """Builds a graph as Python statements `tN = ...` over inputs `aK`; the
    seed picks a family (FAMILIES) whose template seeds the statements the
    tree's spellings need, then the generic op mix continues from them."""

    def __init__(self, seed, max_ops=6, max_elems=1 << 18, family=None):
        self.r = random.Random(seed)
        self.seed = seed
        self.max_ops = max_ops
        self.max_elems = max_elems
        self.inputs = []  # (name, shape, dtype, layout)
        self.shapes = {}
        self.dtypes = {}
        self.lines = []
        self.n = 0
        self.family = family or self.r.choice(FAMILIES)
        self.dynamic_dims = []  # (input name, dim) marked dynamic

    def pick_shape(self, ndim):
        for _ in range(50):
            s = tuple(self.r.choice(EXTENTS) for _ in range(ndim))
            if 2 <= torch.Size(s).numel() <= self.max_elems:
                return s
        return (8,) * ndim

    def new_input(self, shape=None, dtype=None, layout=None):
        name = f"a{len(self.inputs)}"
        shape = shape or self.pick_shape(self.r.choice([2, 2, 3, 3, 4]))
        dtype = dtype or self.r.choice(DTYPES)
        drawn = (
            "cl"
            if len(shape) == 4 and self.r.random() < 0.4
            else ("perm" if self.r.random() < 0.2 else "c")
        )
        layout = layout or drawn
        self.inputs.append((name, shape, dtype, layout))
        self.shapes[name] = shape
        self.dtypes[name] = dtype
        return name

    def emit(self, expr, shape, dtype):
        name = f"t{self.n}"
        self.n += 1
        self.lines.append(f"{name} = {expr}")
        self.shapes[name] = shape
        self.dtypes[name] = dtype
        return name

    def live(self):
        return [n for n in list(self.shapes) if torch.Size(self.shapes[n]).numel() > 1]

    def step(self):
        src = self.r.choice(self.live())
        shape, dtype = self.shapes[src], self.dtypes[src]
        kind = self.r.choice(
            [
                "unary",
                "binary",
                "cast",
                "reduce",
                "reduce",
                "view",
                "pad",
                "cat",
                "where",
                "slice",
            ]
        )
        nd = len(shape)
        if kind == "unary":
            return self.emit(f"{self.r.choice(UNARY)}({src})", shape, dtype)
        if kind == "cast":
            to = self.r.choice([d for d in DTYPES if d != dtype])
            return self.emit(f"{src}.to({to})", shape, to)
        if kind == "binary":
            # a broadcast operand: the same shape with some dims squeezed to 1
            bshape = tuple(1 if self.r.random() < 0.5 else e for e in shape)
            if self.r.random() < 0.5:
                other = self.new_input(bshape, dtype)
            else:
                other = (
                    self.emit(
                        f"{src}.amax(dim={[i for i, e in enumerate(bshape) if e == 1 and shape[i] != 1]}, keepdim=True)",
                        bshape,
                        dtype,
                    )
                    if any(e == 1 and shape[i] != 1 for i, e in enumerate(bshape))
                    else src
                )
            return self.emit(f"{self.r.choice(BINARY)}({src}, {other})", shape, dtype)
        if kind == "where":
            return self.emit(
                f"torch.where({src} > 0, {src}, torch.zeros((), device={src}.device, dtype={src}.dtype))",
                shape,
                dtype,
            )
        if kind == "reduce":
            op = self.r.choice(REDUCE)
            if op == "softmax":
                d = self.r.randrange(nd)
                return self.emit(
                    f"torch.softmax({src}.float(), dim={d}).to({dtype})", shape, dtype
                )
            dims = sorted(self.r.sample(range(nd), self.r.randint(1, max(1, nd - 1))))
            keep = self.r.random() < 0.3
            out_shape = (
                tuple(1 if i in dims else e for i, e in enumerate(shape))
                if keep
                else tuple(e for i, e in enumerate(shape) if i not in dims)
            )
            if op == "var_mean":
                v = self.emit(
                    f"torch.var_mean({src}.float(), dim={dims}, keepdim={keep})",
                    out_shape,
                    torch.float32,
                )
                self.lines[-1] = f"{v}_var, {v} = " + self.lines[-1].split(" = ", 1)[1]
                return v
            fdt = torch.float32 if op in ("mean",) else dtype
            return self.emit(
                f"{src}.float().{op}(dim={dims}, keepdim={keep})"
                if fdt == torch.float32
                else f"{src}.{op}(dim={dims}, keepdim={keep})",
                out_shape,
                fdt,
            )
        if kind == "view":
            choice = self.r.choice(["permute", "merge", "split", "expand"])
            if choice == "permute" and nd >= 2:
                perm = list(range(nd))
                self.r.shuffle(perm)
                return self.emit(
                    f"{src}.permute({perm}).contiguous()"
                    if self.r.random() < 0.5
                    else f"{src}.permute({perm})",
                    tuple(shape[i] for i in perm),
                    dtype,
                )
            if choice == "merge" and nd >= 2:
                i = self.r.randrange(nd - 1)
                ns = shape[:i] + (shape[i] * shape[i + 1],) + shape[i + 2 :]
                return self.emit(f"{src}.reshape({list(ns)})", ns, dtype)
            if choice == "split":
                i = self.r.randrange(nd)
                e = shape[i]
                fs = [f for f in (2, 3, 4, 7, 8) if e % f == 0 and e > f]
                if fs:
                    f = self.r.choice(fs)
                    ns = shape[:i] + (e // f, f) + shape[i + 1 :]
                    return self.emit(f"{src}.reshape({list(ns)})", ns, dtype)
            if choice == "expand":
                ones = [i for i, e in enumerate(shape) if e == 1]
                if ones:
                    i = self.r.choice(ones)
                    k = self.r.choice([2, 3, 8])
                    ns = shape[:i] + (k,) + shape[i + 1 :]
                    return self.emit(f"{src}.expand({list(ns)})", ns, dtype)
            return self.emit(f"{src} * 2", shape, dtype)
        if kind == "pad":
            i = nd - 1
            lo, hi = self.r.choice([(0, 1), (1, 1), (0, 3), (2, 0)])
            ns = shape[:i] + (shape[i] + lo + hi,)
            return self.emit(f"torch.nn.functional.pad({src}, ({lo}, {hi}))", ns, dtype)
        if kind == "cat":
            d = self.r.randrange(nd)
            other = self.new_input(
                shape[:d] + (self.r.choice([1, 2, shape[d]]),) + shape[d + 1 :], dtype
            )
            ns = shape[:d] + (shape[d] + self.shapes[other][d],) + shape[d + 1 :]
            return self.emit(f"torch.cat([{src}, {other}], dim={d})", ns, dtype)
        if kind == "slice":
            d = self.r.randrange(nd)
            if shape[d] >= 3:
                a = self.r.randrange(1, shape[d] - 1)
                ns = shape[:d] + (shape[d] - a,) + shape[d + 1 :]
                idx = ", ".join([":"] * d + [f"{a}:"])
                return self.emit(f"{src}[{idx}]", ns, dtype)
            return self.emit(f"{src} + 1", shape, dtype)
        return src

    def template(self):
        """The family's seed statements; the op mix continues from them."""
        r, fam = self.r, self.family
        if fam == "mix":
            self.new_input()
            return
        nd = r.choice([2, 3, 3, 4])
        a = self.new_input(
            self.pick_shape(nd), r.choice([torch.float32, torch.bfloat16])
        )
        shape, dtype = self.shapes[a], self.dtypes[a]

        def drop(dims):
            return tuple(e for i, e in enumerate(shape) if i not in dims)

        def keep1(dims):
            return tuple(1 if i in dims else e for i, e in enumerate(shape))

        if fam == "sibling_reduce":
            d1, d2 = r.sample(range(nd), 2)
            s1 = self.emit(f"{a}.float().sum(dim={d1})", drop({d1}), torch.float32)
            s2 = self.emit(f"{a}.float().amax(dim={d2})", drop({d2}), torch.float32)
            self.emit(f"{s1}.sum() + {s2}.sum()", (), torch.float32)
        elif fam == "nested_reduce":
            d1 = r.randrange(nd)
            s1 = self.emit(
                f"{a}.float().sum(dim={d1}, keepdim=True)", keep1({d1}), torch.float32
            )
            d2 = r.choice([i for i in range(nd) if i != d1])
            s2 = self.emit(
                f"{s1}.amax(dim={d2}, keepdim=True)", keep1({d1, d2}), torch.float32
            )
            self.emit(f"({a}.float() - {s2}) * {s1}", shape, torch.float32)
        elif fam == "held":
            stat = self.emit(f"{a}.float().abs().amax()", (), torch.float32)
            self.emit(f"({a}.float() / ({stat} + 1e-6)).to({dtype})", shape, dtype)
            if r.random() < 0.5:
                rowd = r.randrange(nd)
                rs = self.emit(
                    f"{a}.float().sum(dim={rowd}, keepdim=True)",
                    keep1({rowd}),
                    torch.float32,
                )
                self.emit(f"{a}.float() - {rs}", shape, torch.float32)
        elif fam == "rowcol":
            a2 = a
            if nd > 2:
                m = shape[0] * shape[1]
                a2 = self.emit(
                    f"{a}.reshape({m}, -1)", (m, torch.Size(shape[2:]).numel()), dtype
                )
            op = r.choice(["sum", "sum", "mean", "amax"])
            s0 = self.emit(
                f"{a2}.float().{op}(dim=0)", (self.shapes[a2][1],), torch.float32
            )
            s1 = self.emit(
                f"{a2}.float().sum(dim=1)", (self.shapes[a2][0],), torch.float32
            )
            if r.random() < 0.5:
                self.emit(
                    f"{a2}.float() * {s0} + {s1}[:, None]",
                    self.shapes[a2],
                    torch.float32,
                )
        elif fam == "gather_view":
            kind = r.choice(["index_select", "as_strided", "pad_slice", "flip"])
            if kind == "index_select":
                d = r.randrange(nd)
                n = r.choice([1, 3, 7, shape[d]])
                idx = self.new_input((n,), torch.int64)
                g = self.emit(
                    f"torch.index_select({a}, {d}, {idx})",
                    tuple(n if i == d else e for i, e in enumerate(shape)),
                    dtype,
                )
                self.emit(
                    f"{g}.float().sum(dim={d})",
                    tuple(e for i, e in enumerate(self.shapes[g]) if i != d),
                    torch.float32,
                )
            elif (
                kind == "as_strided" and torch.Size(shape).numel() >= 2 * shape[-1] + 2
            ):
                # a window at offset 2 of whole rows that fits the storage
                flat = torch.Size(shape).numel()
                rows = max(1, min(shape[0], (flat - 2) // max(1, shape[-1])))
                g = self.emit(
                    f"torch.as_strided({a}.contiguous(), ({rows}, {shape[-1]}), ({shape[-1]}, 1), 2)",
                    (rows, shape[-1]),
                    dtype,
                )
                self.emit(f"{g}.float() * 2", (rows, shape[-1]), torch.float32)
            elif kind == "pad_slice":
                lo, hi = r.choice([(1, 2), (0, 3), (2, 0)])
                p = self.emit(
                    f"torch.nn.functional.pad({a}, ({lo}, {hi}))",
                    shape[:-1] + (shape[-1] + lo + hi,),
                    dtype,
                )
                cut = r.randrange(1, 3)
                g = self.emit(
                    f"{p}[..., {cut}:]",
                    shape[:-1] + (shape[-1] + lo + hi - cut,),
                    dtype,
                )
                self.emit(f"{g}.float().sum(dim=-1)", shape[:-1], torch.float32)
            else:
                d = r.randrange(nd)
                g = self.emit(f"torch.flip({a}, [{d}])", shape, dtype)
                self.emit(f"{g}.float() + {a}.float()", shape, torch.float32)
        elif fam == "cat_chunk":
            d = r.randrange(nd)
            b = self.new_input(
                shape[:d] + (r.choice([1, 3, shape[d]]),) + shape[d + 1 :], dtype
            )
            cs = shape[:d] + (shape[d] + self.shapes[b][d],) + shape[d + 1 :]
            c = self.emit(f"torch.cat([{a}, {b}], dim={d})", cs, dtype)
            self.emit(
                f"{c}.float().sum(dim={d})",
                tuple(e for i, e in enumerate(cs) if i != d),
                torch.float32,
            )
            if shape[d] % 2 == 0 and shape[d] >= 2:
                self.emit(
                    f"{a}.chunk(2, dim={d})[1].float() * 3",
                    shape[:d] + (shape[d] // 2,) + shape[d + 1 :],
                    torch.float32,
                )
        elif fam == "piece_readback":
            # a sink row (the GPT-OSS attention shape): cat([scores, sink])
            # with the sink a per-head scalar expanded along the row, the
            # row's reduction, a pointwise over the cat (stored in pieces:
            # the row and the sink column) and a reader of the row piece
            # beside it in one kernel, which the lowering resolved to the
            # last piece's store. Rows of 256 / 512 / 1024 peel at the cat
            # boundary (1536 recomputes instead); exp(c - sum) overflows
            self.inputs.clear()
            self.shapes.clear()
            self.dtypes.clear()
            B, H, S = r.choice([1, 2]), r.choice([2, 4]), r.choice([256, 512, 1024])
            dtype = r.choice([torch.float32, torch.bfloat16])
            a = self.new_input((B, H, S, S), dtype)
            sink = self.new_input((H,), dtype)
            cs = (B, H, S, S + 1)
            c = self.emit(
                f"torch.cat([{a}, {sink}.reshape(1, -1, 1, 1).expand({B}, -1, {S}, 1)], dim=-1)",
                cs,
                dtype,
            )
            form = r.choice(["exp", "mul"])
            op = "amax" if form == "exp" else r.choice(["amax", "sum"])
            m = self.emit(
                f"{c}.float().{op}(dim=-1, keepdim=True)", (B, H, S, 1), torch.float32
            )
            y = self.emit(
                f"({c}.float() - {m}).exp()" if form == "exp" else f"{c}.float() * {m}",
                cs,
                torch.float32,
            )
            self.emit(f"{y}[..., :-1] * {a}.float()", (B, H, S, S), torch.float32)
        elif fam == "sink_softmax":
            # the sink row through softmax / log_softmax: the peel reduces
            # the scores piece on its own and folds the sink onto (max, sum).
            # Rows of 256 / 1024 keep the scores piece in registers (the
            # two-pass form), 2048 loops; the default mode takes the peel
            # when the consumer drops the sink column
            self.inputs.clear()
            self.shapes.clear()
            self.dtypes.clear()
            B, H, Q = r.choice([1, 2]), r.choice([2, 4]), r.choice([16, 64])
            S = r.choice([256, 1024, 2048])
            dtype = r.choice([torch.float32, torch.bfloat16])
            a = self.new_input((B, H, Q, S), dtype)
            sink = self.new_input((H,), dtype)
            # the cat stays unnamed: as an output it is stored whole and
            # nothing is peeled
            c = f"torch.cat([{a}, {sink}.reshape(1, -1, 1, 1).expand({B}, -1, {Q}, 1)], dim=-1)"
            op = r.choice(["softmax", "log_softmax"])
            p = self.emit(
                f"torch.{op}({c}.float(), dim=-1)", (B, H, Q, S + 1), torch.float32
            )
            if r.random() < 0.5:
                self.emit(f"{p}[..., :-1].to({dtype})", (B, H, Q, S), dtype)
        elif fam == "fallback_between":
            # a row sum and a column sum of one input fuse, and the kernel
            # stays at the row sum's position: ahead of the pointwise that
            # feeds the column sum through the matmul. The pointwise shares
            # an input with the kernel and may not join it (the matmul would
            # have to run both before and after)
            self.inputs.clear()
            self.shapes.clear()
            self.dtypes.clear()
            rows, cols = r.choice([4096, 8192]), r.choice([64, 256, 512])
            a, b = (self.new_input((rows, cols), torch.float32) for _ in range(2))
            w = self.new_input((cols, cols), torch.float32)
            self.emit(f"{a}.sum(dim=1)", (rows,), torch.float32)
            x = self.emit(f"{b} + 1.0", (rows, cols), torch.float32)
            y = self.emit(f"torch.mm({x}, {w})", (rows, cols), torch.float32)
            self.emit(f"({a} * {y} * {b}).sum(dim=0)", (cols,), torch.float32)
        elif fam == "peel_slice":
            # a row reduction over cat([side, row]) or cat([row, side])
            # beside a pointwise over a leading or trailing slice of the
            # cat: the reduction is cut at the seam (its main piece starts
            # above 0 when the side leads) and the sliced member, whose own
            # range is the slice, is not cut
            self.inputs.clear()
            self.shapes.clear()
            self.dtypes.clear()
            # enough rows of a long row for the tree to fuse the two
            B, H, Q = 2, r.choice([4, 8]), r.choice([64, 256])
            S, k = r.choice([256, 1024, 1024]), r.choice([1, 1, 2])
            dtype = r.choice([torch.float32, torch.bfloat16])
            # rows contiguous on the last dim: the cat's seam is on the
            # kernel's innermost atom
            a = self.new_input((B, H, Q, S), dtype, "c")
            side = self.new_input((H,), dtype)
            col = f"{side}.reshape(1, -1, 1, 1).expand({B}, -1, {Q}, {k})"
            lead = r.random() < 0.6
            parts = [col, a] if lead else [a, col]
            x = f"torch.cat([{parts[0]}, {parts[1]}], dim=-1).float()"
            m = f"{x}.{r.choice(['mean', 'amax', 'sum'])}(dim=-1, keepdim=True)"
            # mostly the slice that drops the side: no seam inside the
            # member's range, so nothing cuts it
            drop = (k, 0) if lead else (0, k)
            lo, hi = r.choice([drop, drop, drop, (k, 0), (0, k), (0, 1), (k, k)])
            sl = f"[..., {lo or ''}:{-hi or ''}]"
            shape = (B, H, Q, S + k - lo - hi)
            if r.random() < 0.5:
                self.emit(f"({x} - {m}){sl} * 2.0", shape, torch.float32)
            else:
                self.emit(f"{x}{sl} - {m}", shape, torch.float32)
        elif fam == "reduce_reentry":
            # a row's own keepdim reduction, expanded back over the row and
            # reduced over it a second time in the same kernel: the value
            # has no extent along the row, and the second reduce has to
            # count every lane of it. The seed walks the outer ops, then
            # power-of-two rows (no mask) and ragged ones (a masked tile,
            # and 1025: a peeled row)
            self.inputs.clear()
            self.shapes.clear()
            self.dtypes.clear()
            outers = list(REENTRY_OUTER)
            outer = outers[self.seed % len(outers)]
            ragged = (self.seed // len(outers)) % 2 == 1
            rows = r.choice([16, 64, 256])
            width = r.choice([300, 1000, 1025] if ragged else [256, 512, 1024])
            a = self.new_input((rows, width), torch.float32, "c")
            scale = self.new_input((width,), torch.float32, "c")
            c = self.emit(f"{a} * {scale}", (rows, width), torch.float32)
            inner = r.choice(list(REENTRY_INNER))
            m = REENTRY_INNER[inner].format(c=c, w=1.0 / width)
            m = self.emit(m, (rows, 1), torch.float32)
            if r.random() < 0.5:
                # computed from the result: placed outside the reduction
                m = self.emit(f"{m} * 0.5 + 1.0", (rows, 1), torch.float32)
            t = REENTRY_OUTER[outer].format(m=m, c=c, w=1.0 / width)
            if r.random() < 0.7:
                # beside a reduction that does read the row (a mean: a sum
                # of the row would swamp a wrong prod)
                t = f"({c} - {m}).abs().mean(dim=-1) + {t}"
            t = self.emit(t, (rows,), torch.float32)
            if r.random() < 0.75:
                # a consumer of every row: what the lanes plan fuses into
                self.emit(f"{t}.sum()", (), torch.float32)
        elif fam == "dynamic":
            d = r.randrange(nd)
            if shape[d] >= 2:
                self.dynamic_dims.append((a, d))
            red = r.randrange(nd)
            s1 = self.emit(
                f"{a}.float().sum(dim={red}, keepdim=True)", keep1({red}), torch.float32
            )
            self.emit(f"{a}.float() - {s1}", shape, torch.float32)

    def build(self):
        self.template()
        n_ops = self.r.randint(1, max(1, self.max_ops - len(self.lines)))
        for _ in range(n_ops):
            self.step()
        return self.source()

    def source(self, lines=None):
        lines = self.lines if lines is None else lines
        produced = [ln.split(" = ", 1)[0].split(", ")[-1] for ln in lines]
        consumed = set()
        for ln in lines:
            rhs = ln.split(" = ", 1)[1]
            for nm in produced + [i[0] for i in self.inputs]:
                if (
                    nm
                    in rhs.replace("(", " ").replace(")", " ").replace(",", " ").split()
                ):
                    consumed.add(nm)
        outs = [p for p in produced if p not in consumed] or produced[-1:]
        args = ", ".join(i[0] for i in self.inputs)
        body = "\n".join("    " + ln for ln in lines) or "    pass"
        return f"def fn({args}):\n{body}\n    return ({', '.join(outs)},)\n"


def poison(t, special):
    """One class of special values written into a float input: `ninf_lines`
    makes index 0 along every dim -inf, so a reduction over any one dim sees a
    line that is all -inf (a fully masked row) beside finite ones; `pinf` and
    `nan` are one element."""
    if special == "ninf_lines":
        for d in range(t.ndim):
            t.select(d, 0).fill_(float("-inf"))
    else:
        t[tuple(e // 2 for e in t.shape)] = float(special.replace("pinf", "inf"))


def make_inputs(gen, seed, special=None):
    g = torch.Generator(device=DEV).manual_seed(seed)
    out = []
    for name, shape, dtype, layout in gen.inputs:
        if dtype == torch.int64:
            # an index input: valid for every dim of the first input
            bound = max(1, min(gen.inputs[0][1]))
            out.append(torch.randint(0, bound, shape, device=DEV, generator=g))
            continue
        t = torch.randn(shape, device=DEV, dtype=torch.float32, generator=g).to(dtype)
        if special is not None:
            poison(t, special)
        if layout == "cl" and len(shape) == 4:
            t = t.to(memory_format=torch.channels_last)
        elif layout == "perm" and len(shape) >= 2:
            perm = list(range(len(shape)))
            perm[0], perm[-1] = perm[-1], perm[0]
            t = t.permute(perm).contiguous().permute(perm)
        out.append(t)
    names = [i[0] for i in gen.inputs]
    for name, d in gen.dynamic_dims:
        # a hint, not a constraint: the op mix may tie the dim to a concrete shape
        torch._dynamo.maybe_mark_dynamic(out[names.index(name)], d)
    return out


def compile_run(src, inputs, mode):
    ns = {"torch": torch}
    exec(src, ns)
    fn = ns["fn"]
    torch._dynamo.reset()
    fusion.shadow_log.clear()
    invariants.records.clear()
    # callers flip seams the FX graph cache key does not see (the decision
    # environment, a mocked _triton_has_item): a hit would skip the planner
    patch = {
        "triton.schedule_tree_fusion": mode != "off",
        "triton.schedule_tree_strict": True,
        "force_disable_caches": True,
    }
    if mode != "off":
        patch["triton.schedule_tree_mode"] = mode
        patch["triton.schedule_tree_shadow_log"] = True  # the spellings taken
    with inductor_config.patch(patch):
        cfn = torch.compile(fn, fullgraph=True, dynamic=False)
        out, codes = run_and_get_code(cfn, *inputs)
    torch.cuda.synchronize()
    internal = [
        r.why
        for r in fusion.shadow_log
        if getattr(r, "kind", "") == "internal"
        or "internal error" in str(getattr(r, "why", ""))
    ]
    declines = [(r[1], r[2]) for r in invariants.records if r[3]]
    observed = [(r[1], r[2]) for r in invariants.records if not r[3]]
    # the spellings taken: every tree record's status, realizer, moves, programs
    taken = [
        (r.status, r.realizer, list(getattr(r, "moves", []) or []), r.programs)
        for r in fusion.shadow_log
        if r.status != "fallback"
    ]
    # what Triton made of the kernels: wide layout conversions, shared memory
    # a reduce does not explain, spills (triton_audit); every kernel of the
    # compile, the tree's marked, so a hit kind Inductor's own spelling shows
    # is the graph's, not the tree's (evaluate compares the two compiles)
    tree = OrderedSet(
        r.kernel_name
        for r in fusion.shadow_log
        if r.status != "fallback" and r.kernel_name and r.realizer != "inductor"
    )
    # the generated modules by their text (PyCodeCache.modules does not list
    # a compile's wrapper); their autotuners picked their launchers in the call
    mods = [PyCodeCache.load(c) for c in codes if "async_compile.triton(" in c]
    launchers = triton_audit.launchers_of(mods)
    audit = triton_audit.audit(
        os.environ["TRITON_CACHE_DIR"], list(launchers), launchers
    )
    audit = (
        [m for m in audit if m.kernel in tree],
        [m for m in audit if m.kernel not in tree],
    )
    return [o.detach() for o in out], internal, declines, observed, taken, audit


def close(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    a, b = a.float(), b.float()
    # a NaN or an infinity is where the other has the same one; an infinite
    # scale would pass every finite element
    fin = a.isfinite()
    if not torch.equal(fin, b.isfinite()):
        return False
    if not ((a[~fin] == b[~fin]) | (a[~fin].isnan() & b[~fin].isnan())).all():
        return False
    a, b = a[fin], b[fin]
    scale = max(1.0, float(b.abs().max())) if b.numel() else 1.0
    return torch.allclose(a, b, rtol=2e-2, atol=2e-2 * scale)


def evaluate(src, gen, seed, special=None, mode="take_all"):
    """-> (classes: list[str], detail: dict)."""
    inputs = make_inputs(gen, seed, special)
    classes, detail = [], {"family": gen.family}
    ns = {"torch": torch}
    exec(src, ns)
    try:
        with torch.no_grad():
            eager = [o.detach() for o in ns["fn"](*inputs)]
    except Exception as e:
        return ["eager-error"], {"error": repr(e)[:300], "family": gen.family}
    try:
        ref, _, _, _, _, (_, off_audit) = compile_run(src, inputs, "off")
    except Exception as e:
        return ["off-compile-error"], {"error": repr(e)[:300], "family": gen.family}
    try:
        out, internal, declines, observed, taken, audit = compile_run(src, inputs, mode)
    except Exception as e:
        text = "".join(traceback.format_exception_only(type(e), e))
        # the Triton error sits at the end of a subprocess traceback: keep both ends
        detail["error"] = (
            text if len(text) <= 2000 else text[:600] + " ... " + text[-1400:]
        )
        return [f"{mode}-exception:{type(e).__name__}"], detail
    detail["taken"] = [f"{st} {rz} {mv} programs={pg}" for st, rz, mv, pg in taken][:8]
    bad_eager = [i for i, (a, b) in enumerate(zip(out, eager)) if not close(a, b)]
    if bad_eager and all(close(a, b) for a, b in zip(ref, eager)):
        classes.append("numerics-vs-eager")
        detail["numerics_vs_eager"] = bad_eager
    if internal:
        classes.append("internal")
        detail["internal"] = [str(w)[:300] for w in internal[:3]]
    for check, text in declines:
        classes.append(f"invariant:{check}")
        detail.setdefault("declines", []).append(f"{check}: {text}"[:300])
    detail["observed"] = [f"{c}: {t}"[:200] for c, t in observed[:5]]
    tree_audit, other_audit = audit
    for kernel, hit in triton_audit.new_hits(tree_audit, other_audit + off_audit):
        classes.append(
            "triton:" + hit.split(" x")[0].split(" at ")[0].strip("0123456789 ")
        )
        detail.setdefault("triton", []).append(f"{kernel[:60]}: {hit}")
    bad = [i for i, (a, b) in enumerate(zip(ref, out)) if not close(a, b)]
    if bad:
        classes.append("numerics")
        detail["numerics"] = bad
    return classes, detail


def minimize(gen, seed, classes, special=None):
    """Drop statements while one of `classes` still shows."""
    lines = list(gen.lines)
    target = set(classes)

    def still(ls):
        try:
            cl, _ = evaluate(gen.source(ls), gen, seed, special)
        except Exception:
            return False
        return bool(target & set(cl))

    i = len(lines) - 1
    tries = 0
    while i >= 0 and tries < 24:
        cand = lines[:i] + lines[i + 1 :]
        tries += 1
        if cand and still(cand):
            lines = cand
        i -= 1
    return gen.source(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-ops", type=int, default=6)
    ap.add_argument(
        "--repro", type=int, default=None, help="run one seed and print its source"
    )
    ap.add_argument("--no-minimize", action="store_true")
    ap.add_argument(
        "--family",
        default=None,
        help="one of FAMILIES or EXTRA_FAMILIES (default: the seed picks from FAMILIES)",
    )
    ap.add_argument("--special", default=None, choices=SPECIAL)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seeds = [a.repro] if a.repro is not None else range(a.seed, a.seed + a.cases)
    summary = {}
    log = open(os.path.join(a.out, "cases.jsonl"), "a")
    t0 = time.time()
    for seed in seeds:
        gen = Gen(seed, a.max_ops, family=a.family)
        src = gen.build()
        if a.repro is not None:
            print(src)
        t1 = time.time()
        classes, detail = evaluate(src, gen, seed, a.special)
        rec = {
            "seed": seed,
            "special": a.special,
            "classes": classes,
            "detail": detail,
            "secs": round(time.time() - t1, 1),
            "src": src,
        }
        if classes and not a.no_minimize:
            rec["min_src"] = minimize(gen, seed, classes, a.special)
        known = FUZZ_KNOWN.get((a.family, seed)) if a.special is None else None
        if known is not None:
            rec["known"] = known
            summary.setdefault("known:" + known, []).append(seed)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        for c in classes or ["ok"]:
            summary.setdefault(c, []).append(seed)
        summary.setdefault("family:" + gen.family, []).append(seed)
        print(
            f"seed {seed} [{gen.family}]: {classes or 'ok'} ({rec['secs']}s)",
            flush=True,
        )
    print(f"\n{len(list(seeds))} cases in {time.time() - t0:.0f}s")
    for c, ss in sorted(summary.items(), key=lambda kv: -len(kv[1])):
        print(f"  {c}: {len(ss)} {ss[:12]}")
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)


class TestScheduleTreeFuzz(TestCase):
    """The per-merge smoke: one seed per family (SCHEDULE_TREE_FUZZ_CASES
    seeds per family, from SCHEDULE_TREE_FUZZ_SEED), time-boxed by
    SCHEDULE_TREE_FUZZ_SECONDS (default 180). The full sweep is the script
    (`--cases 600`), meant for the remote runner."""

    def test_fuzz_smoke(self):
        if not HAS_GPU:
            self.skipTest("needs a GPU")
        per_family = int(os.environ.get("SCHEDULE_TREE_FUZZ_CASES", "1"))
        seed0 = int(os.environ.get("SCHEDULE_TREE_FUZZ_SEED", "0"))
        budget = float(os.environ.get("SCHEDULE_TREE_FUZZ_SECONDS", "180"))
        t0 = time.time()
        failures, ran = {}, 0
        # (family, seed): one seed per family, and the piece read-back family
        # at three (a wrong-answer class the suite missed once, a_piecefix.txt)
        cases = [(fam, seed0 + k) for k in range(per_family) for fam in FAMILIES]
        cases += [("piece_readback", seed0 + k) for k in range(per_family, 3)]
        for fam, seed in cases:
            if time.time() - t0 > budget:
                break
            gen = Gen(seed, family=fam)
            src = gen.build()
            classes, detail = evaluate(src, gen, seed)
            ran += 1
            if classes:
                failures[(fam, seed)] = (classes, detail, src)
        self.assertTrue(ran >= len(FAMILIES) // 2, f"only {ran} seeds ran in {budget}s")
        self.assertFalse(
            failures,
            "\n".join(
                f"{fam} seed {sd}: {c} {d.get('error', '')[:300]}\n{src}"
                for (fam, sd), (c, d, src) in failures.items()
            ),
        )

    def test_fuzz_extra_families(self):
        """The families a seed does not pick: one seed each, the peel beside
        a slice at PEEL_SEEDS and the fallback kernel between two fused
        reductions at BETWEEN_SEEDS. A case in FUZZ_KNOWN is an open row of
        the wrong-rows ledger: it must still fail."""
        if not HAS_GPU:
            self.skipTest("needs a GPU")
        seed0 = int(os.environ.get("SCHEDULE_TREE_FUZZ_SEED", "0"))
        cases = [(fam, seed0) for fam in EXTRA_FAMILIES]
        cases += [("peel_slice", seed0 + k) for k in PEEL_SEEDS]
        cases += [("fallback_between", seed0 + k) for k in BETWEEN_SEEDS]
        failures = {}
        for fam, seed in cases:
            gen = Gen(seed, family=fam)
            src = gen.build()
            classes, detail = evaluate(src, gen, seed)
            if classes:
                failures[(fam, seed)] = (classes, detail, src)
        fixed = [k for k in cases if k in FUZZ_KNOWN and k not in failures]
        self.assertFalse(fixed, f"pass now, drop from FUZZ_KNOWN: {fixed}")
        new = {k: v for k, v in failures.items() if k not in FUZZ_KNOWN}
        self.assertFalse(
            new,
            "\n".join(
                f"{fam} seed {sd}: {c} {d.get('error', '')[:300]}\n{src}"
                for (fam, sd), (c, d, src) in new.items()
            ),
        )

    def test_fuzz_reduce_reentry(self):
        """A keepdim reduction's value expanded over its row and reduced over
        it again, by each outer op on power-of-two and on ragged rows, in
        take_all (the kernel keeps x) and with the lanes plan forced through
        the decision seam (no x: the value is one element), each with the
        `.item()` bridge and without it (ROCm, an older Triton)."""
        if not HAS_GPU:
            self.skipTest("needs a GPU")
        seed0 = int(os.environ.get("SCHEDULE_TREE_FUZZ_SEED", "0"))
        n = int(os.environ.get("SCHEDULE_TREE_FUZZ_REENTRY", 2 * len(REENTRY_OUTER)))
        bridges = [True, False] if triton_emit._triton_has_item() else [False]
        failures, took = {}, dict.fromkeys(REENTRY_PLANS, 0)
        for seed in range(seed0, seed0 + n):
            gen = Gen(seed, family="reduce_reentry")
            src = gen.build()
            for plan, (mode, env) in REENTRY_PLANS.items():
                for bridge in bridges:
                    has_item = unittest.mock.patch.object(
                        triton_emit, "_triton_has_item", return_value=bridge
                    )
                    with unittest.mock.patch.dict(os.environ, env), has_item:
                        classes, detail = evaluate(src, gen, seed, mode=mode)
                    took[plan] += any(
                        (plan == "lanes") <= ("grid_reduce:" in t)
                        for t in detail.get("taken", [])
                    )
                    if env:
                        # the seam forces a plan past the decision's guards:
                        # what the invariants or the Triton audit say of a
                        # forced plan is not this family's subject
                        skip = ("invariant:", "triton:")
                        classes = [c for c in classes if not c.startswith(skip)]
                    if classes:
                        failures[(seed, plan, bridge)] = (classes, detail, src)
        # the tree took the row kernel: take_all on most seeds, the lanes
        # plan where the graph has a consumer of every row
        self.assertGreaterEqual(took["take_all"], n * len(bridges) // 2, took)
        self.assertGreaterEqual(took["lanes"], len(bridges), took)
        self.assertFalse(
            failures,
            "\n".join(
                f"seed {sd} {plan} bridge={br}: {c} {d.get('error', '')[:300]}\n{src}"
                for (sd, plan, br), (c, d, src) in failures.items()
            ),
        )

    def test_close_special_values(self):
        """An inf in the reference used to scale atol to inf: every finite
        mismatch in that tensor compared close."""
        for special in (float("inf"), float("-inf"), float("nan")):
            ref = torch.tensor([1.0, special, -2.0, 0.5])
            self.assertTrue(close(ref.clone(), ref))
            self.assertTrue(close(ref + 0.01, ref))
            planted = [(0, 5.0), (1, 3.0), (2, special)]
            if ref[1].isinf():
                planted.append((1, -special))
            for i, v in planted:
                out = ref.clone()
                out[i] = v
                self.assertFalse(close(out, ref), f"{special}: [{i}] = {v}")

    def test_fuzz_special_values(self):
        """Every family (and the sink softmax) on one class of special values
        each, the sink softmax on all three: SCHEDULE_TREE_FUZZ_SPECIAL=all
        runs every family on every class. A case in SPECIAL_KNOWN is an open
        row of the wrong-rows ledger: it must still fail with its classes."""
        if not HAS_GPU:
            self.skipTest("needs a GPU")
        seed0 = int(os.environ.get("SCHEDULE_TREE_FUZZ_SEED", "0"))
        fams = FAMILIES + EXTRA_FAMILIES
        if os.environ.get("SCHEDULE_TREE_FUZZ_SPECIAL") == "all":
            cases = [(fam, sp) for fam in fams for sp in SPECIAL]
        else:
            cases = [(fam, SPECIAL[i % len(SPECIAL)]) for i, fam in enumerate(fams)]
            cases += [("sink_softmax", sp) for sp in SPECIAL]
            cases += [("piece_readback", "ninf_lines")]
        failures = {}
        for fam, special in dict.fromkeys(cases):
            gen = Gen(seed0, family=fam)
            src = gen.build()
            classes, detail = evaluate(src, gen, seed0, special)
            if classes:
                failures[(fam, seed0, special)] = (classes, detail, src)
        known = {k: v for k, v in SPECIAL_KNOWN.items() if k[1] == seed0}
        fixed = [k for k in known if k[::2] in cases and k not in failures]
        self.assertFalse(fixed, f"pass now, drop from SPECIAL_KNOWN: {fixed}")
        new = {k: v for k, v in failures.items() if k not in known}
        self.assertFalse(
            new,
            "\n".join(
                f"{fam} seed {sd} {sp}: {c} {d.get('error', '')[:300]}\n{src}"
                for (fam, sd, sp), (c, d, src) in new.items()
            ),
        )


if __name__ == "__main__":
    if any(a.startswith("--cases") or a.startswith("--repro") for a in sys.argv[1:]):
        main()
    else:
        run_tests()
