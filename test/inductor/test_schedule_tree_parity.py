# Owner(s): ["module: inductor"]
"""Codegen parity of the schedule tree (replace mode) with Inductor.

Each fixture is compiled with the flag off and in replace mode; kernels are
paired by node set, canonicalized and diffed, and every diff hunk must match a
named perf-neutral rewrite rule. The wrapper's call body is diffed too.
`classify` is importable by the corpus analysis."""

import collections
import difflib
import re
import unittest
from typing import Any

import torch
import torch._inductor.config as inductor_config
from torch._inductor.codegen.triton import TritonScheduling
from torch._inductor.schedule_tree import fusion
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU, IS_H100


# ---------------------------------------------------------------- canonical form

_SSA = re.compile(r"\b_?(?:tmp|acc)\d+\b")
_ENTRY = re.compile(r"^(?P<name>[xyz]\d+|r\d+_\d+) = (?P<rhs>.+)$")
_INDEX_NAMES = ("xindex", "yindex", "zindex", "r0_index", "r1_index", "rindex")
_SAMPLES = (
    {"xindex": 7, "yindex": 3, "zindex": 2, "r0_index": 5, "r1_index": 1},
    {"xindex": 1000, "yindex": 17, "zindex": 1, "r0_index": 999, "r1_index": 6},
    {"xindex": 54321, "yindex": 101, "zindex": 5, "r0_index": 4096, "r1_index": 13},
)


def _eval_index(expr: str) -> str | None:
    """Canonical form of an index expression: its values at fixed points."""
    names = set(re.findall(r"[A-Za-z_]\w*", expr))
    if not names <= set(_INDEX_NAMES) | {n for n in names if re.fullmatch(r"ks\d+", n)}:
        return None
    vals = []
    for pt in _SAMPLES:
        env = dict(pt, rindex=pt["r0_index"])
        env.update(
            {n: 97 + i for i, n in enumerate(sorted(names)) if n.startswith("ks")}
        )
        try:
            vals.append(int(eval(expr, {"__builtins__": {}}, env)))
        except Exception:
            return None
    return "idx" + str(tuple(vals))


def _name_key(name: str) -> list[Any]:
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", name)]


def _sorted_names(names: list[str]) -> list[str]:
    """Sorted by definition order: a CSE name's number, not its spelling
    (`tmp9` precedes `tmp11`)."""
    return sorted(names, key=_name_key)


def canonicalize_kernel(src: str) -> tuple[str, list[str]]:
    """(decorator + signature, body lines) with kernel names, hashes, index
    entries, SSA names, broadcast aliases and reduce-resize spellings
    normalized. The decorator/meta and the signature stay verbatim."""
    start = src.find("@triton_heuristics")
    jit = src.find("@triton.jit", start)
    head = src[start:jit]
    head = re.sub(r"'kernel_name': '[^']*'", "'kernel_name': K", head)
    head = re.sub(r"'backend_hash': '[A-F0-9]+'", "'backend_hash': H", head)
    rest = src[jit:]
    sig = re.sub(
        r"def triton_\w+\(", "def K(", rest[: rest.find("\n", rest.find("def "))]
    )
    body = rest[rest.find("\n", rest.find("def ")) + 1 :]
    lines = [l.rstrip() for l in body.splitlines() if l.strip()]
    entries: dict[str, str] = {}
    alias: dict[str, str] = {}
    defs: dict[str, tuple[str, int]] = {}  # rhs -> (name, indent of its block)
    out = []
    for l in lines:
        s = l.strip()
        indent = len(l) - len(l.lstrip())
        # a definition is visible in its block and the blocks nested in it,
        # not in a sibling loop body
        for rhs in [k for k, (_, d) in defs.items() if d > indent]:
            del defs[rhs]
        m = _ENTRY.match(s)
        if m and _eval_index(_subst(m.group("rhs"), entries)) is not None:
            entries[m.group("name")] = "(" + _subst(m.group("rhs"), entries) + ")"
            continue
        s = _subst(s, entries)
        s = _subst(s, alias)
        ma = re.match(r"^(\w+) = tl\.broadcast_to\((\w+), \[.*\]\)$", s)
        if ma:
            alias[ma.group(1)] = ma.group(2)
            continue
        mc = re.match(r"^(\w+) = (tl\.full\(\[(?:1, )*1\], [^,]+, tl\.\w+\))$", s)
        if mc:  # scalar constants are inlined, so an extra one shifts no names
            alias[mc.group(1)] = mc.group(2)
            continue
        # lanes outside the grid masks are never stored nor reduced over, so a
        # where on them alone is a no-op
        mw = re.match(
            r"^(\w+) = tl\.where\(((?:[xyz]mask(?: & )?)+), (\w+), [^,]+\)$", s
        )
        if mw:
            alias[mw.group(1)] = mw.group(3)
            continue
        md = re.match(r"^(\w+) = (.+)$", s)
        if md and md.group(2) in defs:  # textual CSE
            alias[md.group(1)] = defs[md.group(2)][0]
            continue
        if (
            md
            and "tl.load(" not in md.group(2)
            or (md and "tl.load(" in md.group(2) and "tmp" not in md.group(2))
        ):
            defs.setdefault(md.group(2), (md.group(1), indent)) if md else None
        s = _canon_pointers(s)
        # conjunction temporaries are spelled inline and sorted, as Inductor's
        mb = re.match(r"^(\w+) = (\w+(?: & \w+)+)$", s)
        if mb:
            alias[mb.group(1)] = " & ".join(_sorted_names(mb.group(2).split(" & ")))
            continue
        s = re.sub(
            r"(tl\.(?:load|store|where)\(.*?, |tl\.where\()([\w ]*&[\w &]*)(,|\))",
            lambda mm: mm.group(1)
            + " & ".join(_sorted_names(mm.group(2).split(" & ")))
            + mm.group(3),
            s,
        )
        s = re.sub(r"tl\.where\(((?:[xyz]mask & )+)", "tl.where(", s)
        s = re.sub(r"(tl\.where\([\w &]*?) & [xyz]mask(?=[, &])", r"\1", s)
        s = re.sub(r"tl\.full\(\[(?:1, )*1\], ([^,]+), tl\.\w+\)", r"\1", s)
        s = re.sub(r"(?<![\w.])0\.0(?![\w.])", "0", s)
        out.append((len(l) - len(l.lstrip())) // 4 * "    " + s)
    names: dict[str, str] = {}

    def ren(m: re.Match[str]) -> str:
        return names.setdefault(m.group(0), f"v{len(names)}")

    out = [_SSA.sub(ren, l) for l in out]
    return head + sig, out


def _canon_pointers(s: str) -> str:
    """Evaluate every `ptr + (EXPR)` pointer expression (balanced parens)."""
    # a broadcast around the address is shape plumbing, not arithmetic
    s = re.sub(r"tl\.broadcast_to\((.+?), \[[^\]]*\]\)", r"\1", s)
    out, i = [], 0
    while True:
        j = s.find(" + (", i)
        if j < 0:
            out.append(s[i:])
            return "".join(out)
        k, depth = j + 3, 0
        while k < len(s):
            depth += {"(": 1, ")": -1}.get(s[k], 0)
            if depth == 0:
                break
            k += 1
        expr = s[j + 4 : k]
        out.append(s[i : j + 4] + (_eval_index(expr) or expr))
        i = k


def _subst(s: str, table: dict[str, str]) -> str:
    for k, v in table.items():
        s = re.sub(rf"\b{re.escape(k)}\b", v, s)
    return s


def canonicalize_wrapper(code: str) -> list[str]:
    body = code[code.find("def call(") :]
    body = body[: body.find("\nrunner = ")] if "\nrunner = " in body else body
    names: dict[str, str] = {}
    body = re.sub(
        r"\btriton_\w+?_\d+\b",
        lambda m: names.setdefault(m.group(0), f"K{len(names)}"),
        body,
    )
    return [
        l.rstrip()
        for l in body.splitlines()
        if l.strip() and not l.strip().startswith("#")
    ]


# ---------------------------------------------------------------- rules


def _rule_reorder(minus: list[str], plus: list[str]) -> bool:
    return sorted(minus) == sorted(plus)


RULES = {
    "reorder": _rule_reorder,
}


def _hunks(a: list[str], b: list[str]) -> list[tuple[list[str], list[str]]]:
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    out = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            out.append(([l.strip() for l in a[i1:i2]], [l.strip() for l in b[j1:j2]]))
    return out


def classify(inductor_src: str, tree_src: str) -> dict[str, Any]:
    """{'head': bool (decorator+signature identical), 'rules': Counter,
    'semantic': [(minus, plus), ...]}"""
    h0, b0 = canonicalize_kernel(inductor_src)
    h1, b1 = canonicalize_kernel(tree_src)
    rules: collections.Counter[str] = collections.Counter()
    semantic = []
    hunks = _hunks(b0, b1)
    blind = lambda lines: sorted(_SSA.sub("v", l) for l in lines)  # noqa: E731
    if hunks and blind(b0) == blind(b1):
        hunks, rules["reorder"] = [], 1  # the same statements in another order
    for minus, plus in hunks:
        for name, rule in RULES.items():
            if rule(minus, plus):
                rules[name] += 1
                break
        else:
            semantic.append((minus, plus))
    if h0 != h1:
        a, b = h0.splitlines(), h1.splitlines()
        semantic.append(([l for l in a if l not in b], [l for l in b if l not in a]))
    return {"head": h0 == h1, "rules": rules, "semantic": semantic}


# ---------------------------------------------------------------- fixtures

KERNELS: list[tuple[str, tuple[str, ...], str]] = []
_orig_define_kernel = TritonScheduling.define_kernel


def _define_kernel(self, src, node_schedule, kernel):
    name = _orig_define_kernel(self, src, node_schedule, kernel)
    KERNELS.append(
        (
            name,
            tuple(n.get_name() for n in node_schedule if hasattr(n, "get_name")),
            src,
        )
    )
    return name


def ln(x, w, b):
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), w, b)


def _fixtures():
    d = GPU_TYPE
    r = torch.randn
    return {
        "pw1d": (lambda x: torch.sin(x) + 1, (r(4320, device=d),)),
        "pw1d_pow2": (lambda x: torch.sin(x) + 1, (r(4096, device=d),)),
        "pw2d_transpose": (lambda x: x.t().contiguous() + 1, (r(4096, 729, device=d),)),
        "pw3d_reshape": (
            lambda x, b: (x + b[None, :, None]).to(torch.bfloat16),
            (r(1225, 96, 128, device=d), r(96, device=d)),
        ),
        "pw_mod_access": (
            lambda x, w: x * w[None, :],
            (r(512, 32, device=d).view(-1, 32), r(32, device=d)),
        ),
        "maxpool_nchw": (
            lambda x: torch.nn.functional.max_pool2d(x, 3, 2),
            (r(8, 64, 55, 55, device=d),),
        ),
        "red_looped": (
            lambda y: (y.float() * 2).sum(-1).to(torch.bfloat16),
            (r(1000, 5408, device=d, dtype=torch.bfloat16),),
        ),
        "red_persistent": (lambda y: (y * 2).sum(-1), (r(1000, 512, device=d),)),
        "red_persistent_half": (
            lambda y: y.sum(-1),
            (r(1000, 512, device=d, dtype=torch.float16),),
        ),
        "red_outer": (lambda y: y.sum(0), (r(64, 8192, device=d),)),
        # the (32*p0)//2048 case: Inductor's suggested split tiles y by 64
        "red_suggested_split": (
            lambda p: p.clone(memory_format=torch.contiguous_format)
            .view(-1, 32)
            .amax(1),
            (r(2048, 4096, device=d, dtype=torch.bfloat16).permute(1, 0),),
        ),
        "red_two_atoms": (
            lambda t, w: (t * w[None, :, None]).sum((1, 2)),
            (r(1000, 32, 169, device=d), r(32, device=d)),
        ),
        "softmax": (lambda z: torch.softmax(z, -1), (r(1000, 512, device=d),)),
        "red_mean_then_use": (
            lambda x: (x - x.mean(-1, keepdim=True)) ** 2,
            (r(256, 3000, device=d),),
        ),
        "red_plus_pw_outside": (
            lambda x, c: x.sum(-1) * c + c,
            (r(1024, 1536, device=d), r(1024, device=d)),
        ),
        "layernorm_welford": (
            ln,
            (r(512, 6144, device=d), r(6144, device=d), r(6144, device=d)),
        ),
    }


@unittest.skipUnless(HAS_GPU and IS_H100, "H100 parity fixtures")
@instantiate_parametrized_tests
class TestScheduleTreeParity(TestCase):
    def setUp(self):
        super().setUp()
        TritonScheduling.define_kernel = _define_kernel
        self.addCleanup(setattr, TritonScheduling, "define_kernel", _orig_define_kernel)

    def _run(self, fn, args, on, dynamic=False):
        KERNELS.clear()
        fusion.shadow_log.clear()
        torch._dynamo.reset()
        if dynamic:
            torch._dynamo.mark_dynamic(args[0], 0)
        with inductor_config.patch(
            {
                "triton.unique_kernel_names": True,
                "triton.schedule_tree_fusion": on,
                "triton.schedule_tree_mode": "replace",
            }
        ):
            out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        torch.cuda.synchronize()
        return (
            out,
            {k[1]: k for k in KERNELS},
            codes,
            [
                (s.status, s.realizer, s.why, s.tiling_mismatch)
                for s in fusion.shadow_log
            ],
        )

    def _parity(self, fn, args, allowed=(), dynamic=False, expect_fallback=None):
        out0, k0, codes0, _ = self._run(fn, args, False, dynamic)
        out1, k1, codes1, shadow = self._run(fn, args, True, dynamic)
        self._close(out0, out1)
        if expect_fallback:
            self.assertTrue(
                all(s[0] == "fallback" and expect_fallback in s[2] for s in shadow),
                shadow,
            )
        else:
            self.assertTrue(all(s[1] == "inductor" for s in shadow), shadow)
            # the tiling selected from the tree's normalized accesses is
            # Inductor's (PARITY_DESIGN 2.5)
            self.assertEqual([s[3] for s in shadow], [None] * len(shadow))
        self.assertEqual(set(k0), set(k1), (list(k0), list(k1)))
        for nodes, (_, _, s0) in k0.items():
            res = classify(s0, k1[nodes][2])
            unexpected = set(res["rules"]) - set(allowed)
            self.assertFalse(unexpected, (nodes, res["rules"]))
            msg = "\n".join(
                f"{nodes} semantic hunk:\n  - "
                + "\n  - ".join(m)
                + "\n  + "
                + "\n  + ".join(p)
                for m, p in res["semantic"]
            )
            self.assertTrue(res["head"] and not res["semantic"], msg)
        w0 = [canonicalize_wrapper(c) for c in codes0]
        w1 = [canonicalize_wrapper(c) for c in codes1]
        self.assertEqual(w0, w1)

    def _close(self, a, b):
        for x, y in zip(
            torch.utils._pytree.tree_leaves(a), torch.utils._pytree.tree_leaves(b)
        ):
            self.assertEqual(x.float(), y.float(), rtol=1e-3, atol=1e-2)

    @parametrize("name", list(_fixtures()))
    def test_fixture(self, name):
        fn, args = _fixtures()[name]
        allowed = ()
        fallback = "welford" if name == "layernorm_welford" else None
        self._parity(fn, args, allowed, expect_fallback=fallback)

    def test_dynamic_shapes(self):
        fn, args = _fixtures()["red_looped"]
        self._parity(fn, args, dynamic=True)

    @inductor_config.patch({"triton.cooperative_reductions": True})
    def test_cooperative_fallback(self):
        self._parity(
            lambda x: x.sum(-1),
            (torch.randn(4, 1 << 20, device=GPU_TYPE),),
            expect_fallback="cooperative",
        )

    @inductor_config.patch({"triton.multi_kernel": 1})
    def test_multi_kernel_fallback(self):
        fn, args = _fixtures()["red_looped"]
        self._parity(fn, args, expect_fallback="multi-kernel")

    @inductor_config.patch({"nan_asserts": True})
    def test_nan_asserts_wrapper(self):
        fn, args = _fixtures()["pw1d"]
        self._parity(fn, args)


if __name__ == "__main__":
    run_tests()
