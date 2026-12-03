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

python test_schedule_tree_fuzz.py --cases 300 --seed 0 --out DIR [--repro SEED]
"""

import argparse
import json
import os
import random
import sys
import time
import traceback

import torch
from torch._inductor import config as inductor_config
from torch._inductor.schedule_tree import fusion, invariants
from torch.testing._internal.common_utils import run_tests, TestCase
from torch.testing._internal.inductor_utils import HAS_GPU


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


class Gen:
    """Builds a graph as Python statements `tN = ...` over inputs `aK`."""

    def __init__(self, seed, max_ops=6, max_elems=1 << 18):
        self.r = random.Random(seed)
        self.max_ops = max_ops
        self.max_elems = max_elems
        self.inputs = []  # (name, shape, dtype, layout)
        self.shapes = {}
        self.dtypes = {}
        self.lines = []
        self.n = 0

    def pick_shape(self, ndim):
        for _ in range(50):
            s = tuple(self.r.choice(EXTENTS) for _ in range(ndim))
            if 2 <= torch.Size(s).numel() <= self.max_elems:
                return s
        return (8,) * ndim

    def new_input(self, shape=None, dtype=None):
        name = f"a{len(self.inputs)}"
        shape = shape or self.pick_shape(self.r.choice([2, 2, 3, 3, 4]))
        dtype = dtype or self.r.choice(DTYPES)
        layout = (
            "cl"
            if len(shape) == 4 and self.r.random() < 0.4
            else ("perm" if self.r.random() < 0.2 else "c")
        )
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

    def build(self):
        self.new_input()
        n_ops = self.r.randint(2, self.max_ops)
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


def make_inputs(gen, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    out = []
    for name, shape, dtype, layout in gen.inputs:
        t = torch.randn(shape, device=DEV, dtype=torch.float32, generator=g).to(dtype)
        if layout == "cl" and len(shape) == 4:
            t = t.to(memory_format=torch.channels_last)
        elif layout == "perm" and len(shape) >= 2:
            perm = list(range(len(shape)))
            perm[0], perm[-1] = perm[-1], perm[0]
            t = t.permute(perm).contiguous().permute(perm)
        out.append(t)
    return out


def compile_run(src, inputs, mode):
    ns = {"torch": torch}
    exec(src, ns)
    fn = ns["fn"]
    torch._dynamo.reset()
    fusion.shadow_log.clear()
    invariants.records.clear()
    patch = {"triton.schedule_tree_fusion": mode != "off"}
    if mode != "off":
        patch["triton.schedule_tree_mode"] = mode
    with inductor_config.patch(patch):
        cfn = torch.compile(fn, fullgraph=True, dynamic=False)
        out = cfn(*inputs)
    torch.cuda.synchronize()
    internal = [
        r.why
        for r in fusion.shadow_log
        if getattr(r, "kind", "") == "internal"
        or "internal error" in str(getattr(r, "why", ""))
    ]
    declines = [(r[1], r[2]) for r in invariants.records if r[3]]
    observed = [(r[1], r[2]) for r in invariants.records if not r[3]]
    return [o.detach() for o in out], internal, declines, observed


def close(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    a, b = a.float(), b.float()
    scale = max(1.0, float(b.abs().max())) if b.numel() else 1.0
    return torch.allclose(a, b, rtol=2e-2, atol=2e-2 * scale, equal_nan=True)


def evaluate(src, gen, seed):
    """-> (classes: list[str], detail: dict)."""
    inputs = make_inputs(gen, seed)
    classes, detail = [], {}
    try:
        ref, _, _, _ = compile_run(src, inputs, "off")
    except Exception as e:
        return ["off-compile-error"], {"error": repr(e)[:300]}
    try:
        out, internal, declines, observed = compile_run(src, inputs, "take_all")
    except Exception as e:
        detail["error"] = "".join(traceback.format_exception_only(type(e), e))[:400]
        return [f"take_all-exception:{type(e).__name__}"], detail
    if internal:
        classes.append("internal")
        detail["internal"] = [str(w)[:300] for w in internal[:3]]
    for check, text in declines:
        classes.append(f"invariant:{check}")
        detail.setdefault("declines", []).append(f"{check}: {text}"[:300])
    detail["observed"] = [f"{c}: {t}"[:200] for c, t in observed[:5]]
    bad = [i for i, (a, b) in enumerate(zip(ref, out)) if not close(a, b)]
    if bad:
        classes.append("numerics")
        detail["numerics"] = bad
    return classes, detail


def minimize(gen, seed, classes):
    """Drop statements while one of `classes` still shows."""
    lines = list(gen.lines)
    target = set(classes)

    def still(ls):
        try:
            cl, _ = evaluate(gen.source(ls), gen, seed)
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
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seeds = [a.repro] if a.repro is not None else range(a.seed, a.seed + a.cases)
    summary = {}
    log = open(os.path.join(a.out, "cases.jsonl"), "a")
    t0 = time.time()
    for seed in seeds:
        gen = Gen(seed, a.max_ops)
        src = gen.build()
        if a.repro is not None:
            print(src)
        t1 = time.time()
        classes, detail = evaluate(src, gen, seed)
        rec = {
            "seed": seed,
            "classes": classes,
            "detail": detail,
            "secs": round(time.time() - t1, 1),
            "src": src,
        }
        if classes and not a.no_minimize:
            rec["min_src"] = minimize(gen, seed, classes)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        for c in classes or ["ok"]:
            summary.setdefault(c, []).append(seed)
        print(f"seed {seed}: {classes or 'ok'} ({rec['secs']}s)", flush=True)
    print(f"\n{len(list(seeds))} cases in {time.time() - t0:.0f}s")
    for c, ss in sorted(summary.items(), key=lambda kv: -len(kv[1])):
        print(f"  {c}: {len(ss)} {ss[:12]}")
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)


class TestScheduleTreeFuzz(TestCase):
    def test_fuzz(self):
        if not HAS_GPU:
            self.skipTest("needs a GPU")
        n = int(os.environ.get("SCHEDULE_TREE_FUZZ_CASES", "4"))
        seed0 = int(os.environ.get("SCHEDULE_TREE_FUZZ_SEED", "0"))
        failures = {}
        for seed in range(seed0, seed0 + n):
            gen = Gen(seed)
            src = gen.build()
            classes, detail = evaluate(src, gen, seed)
            if classes:
                failures[seed] = (classes, detail, src)
        self.assertEqual(
            failures,
            {},
            "\n".join(f"seed {s}: {c}\n{src}" for s, (c, _, src) in failures.items()),
        )


if __name__ == "__main__":
    if any(a.startswith("--cases") or a.startswith("--repro") for a in sys.argv[1:]):
        main()
    else:
        run_tests()
