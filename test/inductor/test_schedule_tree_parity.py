# Owner(s): ["module: inductor"]
"""Codegen parity of the schedule tree (replace mode) with Inductor.

Each fixture is compiled with the flag off and in replace mode; kernels are
paired by node set, canonicalized and diffed, and every diff hunk must match a
named perf-neutral rewrite rule. The wrapper's call body is diffed too.
`classify` is importable by the corpus analysis."""

import ast
import collections
import contextlib
import difflib
import hashlib
import re
import unittest
import unittest.mock
from typing import Any

import sympy

import torch
import torch._inductor.config as inductor_config
import torch.nn.functional as F
from torch._inductor.codegen.triton import TritonScheduling
from torch._inductor.schedule_tree import fusion, loopir, triton_emit
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import run_and_get_code
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU, IS_H100
from torch.utils._ordered_set import OrderedSet


# ---------------------------------------------------------------- canonical form

_REDUCE_OP = re.compile(
    r"^((?:tl|triton_helpers)\.(?:sum|max|min|max2|min2|prod|any|xor_sum|welford\w*))\("
)
_SSA = re.compile(r"\b_?(?:tmp|acc)\d+(?:_\w+)?\b")  # incl. _index/_mean/_next suffixes
_ENTRY = re.compile(r"^(?P<name>[xyz]\d+|r\d+_\d+) = (?P<rhs>.+)$")
_INDEX_SYM = r"[xyz]index|rindex|r\d+_index|[xyz]\d+|r\d+_\d+"
_INDEX_COPY = re.compile(rf"^(\w+) = ({_INDEX_SYM})$")
_NOOP_INDEX_CAST = re.compile(rf"\(\(({_INDEX_SYM})\)\)\.to\(tl\.int(?:32|64)\)")
_INDEX_NAMES = ("xindex", "yindex", "zindex", "r0_index", "r1_index", "rindex")
# small, mid and large points (up to 2**31): a term with a large divisor or
# modulus must change the value at some point
_POINTS = (  # (xindex, yindex, zindex, r0_index, r1_index)
    (7, 3, 2, 5, 1),
    (1000, 17, 1, 999, 6),
    (54321, 101, 5, 4096, 13),
    (2**31 - 7, 2**20 + 3, 65537, 2**24 + 11, 4099),
    (3 * 65536 + 5, 2**31 - 1, 7, 2**31 - 13, 2**16 + 1),
    (2**26 + 1, 2**17 - 1, 2**30, 1, 2**31 - 1),
    (2**21 + 7, 2**21 - 7, 2**15 + 1, 2**27 + 9, 2**12 + 1),
)
_SAMPLES = tuple(dict(zip(_INDEX_NAMES[:5], pt)) for pt in _POINTS)
_KS = (131, 65539, 2**31 - 99, 1048583, 7, 2**24 + 13, 2**30 + 1)


def _eval_index(expr: str, temps: bool = False) -> str | None:
    """Canonical form of an index expression: its values at fixed points.
    With `temps`, SSA temporaries (`tmpN`) in it are opaque integers (a
    gathered address or a bounds check's expression)."""
    names = set(re.findall(r"[A-Za-z_]\w*", expr))
    free = {
        n
        for n in names
        if re.fullmatch(r"ks\d+", n) or (temps and re.fullmatch(r"tmp\d+", n))
    }
    if not names <= set(_INDEX_NAMES) | free:
        return None
    vals = []
    for k, pt in enumerate(_SAMPLES):
        env = dict(pt, rindex=pt["r0_index"])
        # by definition order (tmp99 before tmp100), as the SSA renaming: a
        # renumbering across a split boundary must not swap the opaque values
        env.update({n: _KS[k] + 7 * i for i, n in enumerate(_sorted_names(free))})
        try:
            vals.append(int(eval(expr, {"__builtins__": {}}, env)))
        except Exception:
            return None
    return "idx" + str(tuple(vals))


_LOAD_LANES = re.compile(
    r"^(tl\.load\(\w+ \+ \(idx\([^)]*\)\)), ([\w &]+)((?:, .*)?)\)$"
)


def _name_key(name: str) -> list[Any]:
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", name)]


def _sorted_names(names: list[str]) -> list[str]:
    """Sorted by definition order: a CSE name's number, not its spelling
    (`tmp9` precedes `tmp11`)."""
    return sorted(names, key=_name_key)


_OPS = re.compile(
    r"\b(tl\.load|tl\.store|tl\.atomic_\w+|tl\.(?:sum|max|min|prod|reduce|"
    r"associative_scan|cumsum|cumprod)|triton_helpers\.(?:max2|min2|any|prod|"
    r"\w*welford\w*|online_softmax_reduce|argmax|argmin|\w*reduce\w*|"
    r"\w*scan\w*))(?:_strict)?\("
)


def canonicalize_kernel(src: str) -> tuple[str, list[str], int, int, int, int]:
    """(decorator + signature + raw op counts, body lines, dead grid-mask
    wheres dropped, duplicate reductions merged, textual duplicate loads,
    repeated asserts) with kernel names, hashes, index entries, SSA names,
    broadcast aliases and reduce-resize spellings normalized. The
    decorator/meta and the signature stay verbatim; the counts of loads,
    stores, atomics and reductions in the raw text are part of the head, so
    no canonicalization can merge two of them away."""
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
    ops = collections.Counter(m.group(1) for m in _OPS.finditer(body))
    sig += f"\n# ops {sorted(ops.items())}"
    grid_wheres = 0
    lines = _join_statements(
        [
            l.rstrip()
            for l in body.splitlines()
            if l.strip() and not l.strip().startswith("# kernel path:")
        ]
    )
    # the tree's chunk step computes the next index at its top into
    # `xindex_next` and assigns it at the end; Inductor's `xindex += XBLOCK`
    # at the top is the same step (every entry reads this step's index)
    step = r"([xyz]index|r\d+_index)"
    nexts = {
        m.group(1)
        for l in lines
        if (m := re.match(rf"^\s*{step}_next = \1 \+ (\w+)$", l))
    }
    lines = [
        re.sub(rf"^(\s*){step}_next = \2 \+ (\w+)$", r"\1\2 += \3", l)
        for l in lines
        if not re.match(
            rf"^\s*({'|'.join(map(re.escape, nexts)) or 'NONE'}) = \1_next$", l
        )
    ]
    entries: dict[str, str] = {}
    alias: dict[str, str] = {}
    defs: dict[str, tuple[str, int]] = {}  # rhs -> (name, indent of its block)
    # a name assigned more than once is a loop carry: its definitions are
    # not pure values and take no part in the textual CSE
    assigned = collections.Counter(
        m.group(1) for l in lines if (m := re.match(r"^\s*(\w+) = ", l))
    )
    carried = {n for n, c in assigned.items() if c > 1}
    # names read by some later line: a `tl.where` on the grid masks whose
    # result nothing reads is dead text (Inductor's pre-mask of a persistent
    # welford value); a live one is a real select and stays visible
    used = collections.Counter(
        n for l in lines for n in re.findall(r"\b\w+\b", l.split(" = ", 1)[-1])
    )
    # loads spelled identically twice: Inductor's CSE never writes these, so
    # a side with one the other lacks is semantic
    text_dup_loads = 0
    merged_reductions: collections.Counter[str] = collections.Counter()
    # a loop-invariant assert Inductor writes once per segment (its CSE is
    # invalidated at each loop close); the tree's CSE is scoped by body, so
    # it writes the hoisted assert once: the counted rule respelled_assert
    # when Inductor alone repeats it; a repeat on the tree's side is semantic
    seen_asserts: set[str] = set()
    dup_asserts = 0
    stored_ptrs = set(re.findall(r"tl\.(?:store|atomic_\w+)\((\w+)", body))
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
        # an index symbol cast to the kernel's index dtype (index_expr's
        # spelling) is the symbol: every index symbol already has that dtype
        s = _NOOP_INDEX_CAST.sub(r"\1", s)
        mi = _INDEX_COPY.match(s)
        if mi:  # a copy of an index symbol is the symbol (rindex = r0_index)
            alias[mi.group(1)] = mi.group(2)
            continue
        ma = re.match(r"^(\w+) = tl\.broadcast_to\((\w+), (?:\[.*\]|\w+\.shape)\)$", s)
        if ma:
            alias[ma.group(1)] = ma.group(2)
            continue
        mc = re.match(r"^(\w+) = tl\.full\(\[(?:1, )*1\], ([^,]+), tl\.\w+\)$", s)
        if mc:  # scalar constants are inlined, so an extra one shifts no names
            alias[mc.group(1)] = mc.group(2)
            continue
        # a where on the grid masks alone whose result is never read is dead
        # text; dropping it is the counted rule grid_mask_where when Inductor
        # alone has it (TritonKernel.reduction masks a persistent welford
        # value before its fallback masks it again); a live one stays
        mw = re.match(
            r"^(\w+) = tl\.where\(((?:[xyz]mask(?: & )?)+), (\w+), [^,]+\)$", s
        )
        if mw and not used[mw.group(1)]:
            grid_wheres += 1
            continue
        md = re.match(r"^(\w+) = (.+)$", s)
        if md and md.group(1) in carried:
            md = None
        if md and md.group(2) in defs:  # textual CSE
            alias[md.group(1)] = defs[md.group(2)][0]
            # a reduction line Inductor spelled twice (its reduction cache
            # missed on a re-broadcast operand) is the counted rule
            # merged_duplicate_reduction when only one side has it
            mr = _REDUCE_OP.match(md.group(2))
            if mr:
                merged_reductions[mr.group(1)] += 1
            mdl = re.match(r"^tl\.load\((in_ptr\d+) \+", md.group(2))
            if mdl and mdl.group(1) not in stored_ptrs:
                text_dup_loads += 1
            continue
        if (
            md
            and "tl.load(" not in md.group(2)
            or (md and "tl.load(" in md.group(2) and "tmp" not in md.group(2))
        ):
            defs.setdefault(md.group(2), (md.group(1), indent)) if md else None
        s = _canon_pointers(s)
        s = _canon_assert(s)
        if s.startswith("tl.device_assert("):
            if s in seen_asserts:
                dup_asserts += 1
                continue
            seen_asserts.add(s)
        # conjunction temporaries are spelled inline, as Inductor's
        mb = re.match(r"^(\w+) = (\w+(?: & \w+)+)$", s)
        if mb:
            alias[mb.group(1)] = mb.group(2)
            continue
        s = re.sub(r"tl\.where\(((?:[xyz]mask & )+)", "tl.where(", s)
        s = re.sub(r"(tl\.where\([\w &]*?) & [xyz]mask(?=[, &])", r"\1", s)
        s = re.sub(r"tl\.full\(\[(?:1, )*1\], ([^,]+), tl\.\w+\)", r"\1", s)
        out.append((len(l) - len(l.lstrip())) // 4 * "    " + s)

    # SSA names by content: a value is named by the hash of its (already
    # renamed) definition, so two kernels that compute the same values in
    # another order spell them alike; a loop carry (assigned more than once)
    # is named in text order, as its definitions are not values
    def rename(preset: dict[str, str]) -> tuple[list[str], dict[str, str]]:
        names = dict(preset)
        renamed = []
        for l in out:
            body_line = l.strip()
            body_line = _SSA.sub(
                lambda m: names.get(
                    m.group(0), "CARRY" if m.group(0) in carried else m.group(0)
                ),
                body_line,
            )
            md = re.match(r"^([\w, ]+) = (.+)$", body_line)
            raw_targets = re.match(r"^([\w, ]+) = ", l.strip())
            if (
                raw_targets
                and all(_SSA.fullmatch(t) for t in raw_targets.group(1).split(", "))
                and md
            ):
                targets, rhs = raw_targets.group(1).split(", "), md.group(2)
                # the hint is not part of the value (and differs by design, G2a);
                # nor are a load's masks and dense marker: a lane difference
                # is the load line's own hunk, not every consumer's
                key = re.sub(r", eviction_policy='\w+'", "", rhs)
                key = _LOAD_LANES.sub(r"\1, MASK\3)", key.replace(" dense", ""))
                digest = hashlib.sha256(key.encode()).hexdigest()[:8]
                new = []
                for i, name in enumerate(targets):
                    if name in carried:
                        new.append(names.get(name, "CARRY"))
                    else:
                        suffix = f"_{i}" if len(targets) > 1 else ""
                        new.append(names.setdefault(name, f"v{digest}{suffix}"))
                body_line = f"{', '.join(new)} = {rhs}"
            # a name defined some other way (a helper's unpacking) keeps text order
            body_line = _SSA.sub(
                lambda m: names.get(m.group(0), "CARRY")
                if m.group(0) in carried
                else names.setdefault(m.group(0), f"p{len(names)}"),
                body_line,
            )
            renamed.append(l[: len(l) - len(l.lstrip())] + body_line)
        return renamed, names

    # a loop carry is named by its definitions (its init and every update,
    # itself written SELF), so two kernels carrying the same values in
    # another order name them alike; the pass runs twice, the second with
    # the carries named so their readers hash alike
    # pass one writes every carry as CARRY (their raw names differ by side);
    # a carry's signature is then its own definitions, in which it is SELF
    _, names1 = rename({})
    sigs: dict[str, list[str]] = {}
    for raw in out:
        md = re.match(r"^(\S+) = (.+)$", raw.strip())
        if md and md.group(1) in carried:
            me = md.group(1)
            # operands as pass one named them, the carry itself SELF, others CARRY
            rhs = _SSA.sub(
                lambda m: "SELF"
                if m.group(0) == me
                else "CARRY"
                if m.group(0) in carried
                else names1.get(m.group(0), m.group(0)),
                md.group(2),
            )
            sigs.setdefault(me, []).append(rhs)
    carry_names: dict[str, str] = {}
    taken: collections.Counter[str] = collections.Counter()
    for name, defs_ in sigs.items():
        h = hashlib.sha256("|".join(sorted(defs_)).encode()).hexdigest()[:8]
        carry_names[name] = f"c{h}" + (f"_{taken[h]}" if taken[h] else "")
        taken[h] += 1
    out, _ = rename(carry_names)
    # `&` on i1 commutes: a conjunction's operands are sorted by name
    out = [
        re.sub(
            r"\b\w+(?: & \w+)+\b",
            lambda m: " & ".join(sorted(m.group(0).split(" & "))),
            l,
        )
        for l in out
    ]
    for op_name, n in merged_reductions.items():
        sig = re.sub(
            rf"\('{re.escape(op_name)}', (\d+)\)",
            lambda m: f"('{op_name}', {int(m.group(1)) - n})",
            sig,
        )
    # num_reduction counts ops.reduction calls on both sides (a cache hit
    # is still a call), so it is not touched: only the raw op count was
    n_red = sum(merged_reductions.values())
    return head + sig, out, grid_wheres, n_red, text_dup_loads, dup_asserts


def _canon_assert(s: str) -> str:
    """`tl.device_assert(COND, "MSG")`: COND evaluated by value at the sample
    points (Inductor spells an address through its range-tree nodes, the tree
    through its own; temporaries are opaque integers, masks alternate), the
    message dropped (it is the condition's text again)."""
    m = re.match(r'^tl\.device_assert\((.*), "[^"]*"\)$', s)
    if not m:
        return s
    py = m.group(1).replace("~", " not ").replace("&", " and ").replace("|", " or ")
    names = set(re.findall(r"[A-Za-z_]\w*", py)) - {"and", "or", "not"}
    masks = {n for n in names if n.endswith("mask")}
    free = {n for n in names if re.fullmatch(r"tmp\d+|ks\d+", n)}
    if not names <= set(_INDEX_NAMES) | masks | free:
        return s
    vals = []
    for k, pt in enumerate(_SAMPLES):
        env: dict[str, Any] = dict(pt, rindex=pt["r0_index"])
        # by definition order (tmp99 before tmp100), as the SSA renaming: a
        # renumbering across a split boundary must not swap the opaque values
        env.update({n: _KS[k] + 7 * i for i, n in enumerate(_sorted_names(free))})
        env.update({n: bool(k % 2) for n in masks})
        try:
            vals.append(int(bool(eval(py, {"__builtins__": {}}, env))))
        except Exception:
            return s
    return f'tl.device_assert(cond{tuple(vals)} masks={sorted(masks)}, "index out of bounds")'


def _canon_pointers(s: str) -> str:
    """Evaluate every `ptr + (EXPR)` pointer expression (balanced parens). A
    broadcast around the address (TritonKernel.indexing's need_dense) is
    kept as the marker `dense`: it changes the load's tile shape, so a side
    spelling it alone is a hunk, not an alias."""
    s = re.sub(r"tl\.broadcast_to\((.+?), \[[^\]]*\]\)", r"\1 dense", s)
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
        dense = expr.endswith(" dense")
        expr = expr[: -len(" dense")] if dense else expr
        # temporaries in a gathered address are opaque integers
        canon = _eval_index(expr) or _eval_index(expr, temps=True) or expr
        out.append(s[i : j + 4] + canon + (" dense" if dense else ""))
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


# ---------------------------------------------------------------- classification


def _join_statements(lines: list[str]) -> list[str]:
    """A call spelled over several lines (a helper with many arguments) is
    one statement: its continuation lines are joined onto the first."""
    out: list[str] = []
    for l in lines:
        if out and out[-1].count("(") > out[-1].count(")"):
            out[-1] = out[-1].rstrip() + " " + l.strip()
        else:
            out.append(l)
    return out


def _order_free(lines: list[str]) -> list[str]:
    """The lines of each block (one indentation level between loop headers)
    sorted: the tree writes a body in program order, Inductor by section, so
    the statements of a block are compared as a set; the blocks keep their
    order."""
    out: list[str] = []
    block: list[str] = []
    indent = None
    for l in lines:
        ind = len(l) - len(l.lstrip())
        if l.strip().startswith("for "):
            out.extend(sorted(block))
            block, indent = [], None
            out.append(l)
            continue
        if ind != indent:
            out.extend(sorted(block))
            block, indent = [], ind
        block.append(l)
    out.extend(sorted(block))
    return out


def _hunks(a: list[str], b: list[str]) -> list[tuple[list[str], list[str]]]:
    a, b = _order_free(a), _order_free(b)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    out = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            out.append(([l.strip() for l in a[i1:i2]], [l.strip() for l in b[j1:j2]]))
    return out


def classify(inductor_src: str, tree_src: str) -> dict[str, Any]:
    """{'head': bool (decorator, signature and raw op counts identical),
    'rules': Counter (canonicalizations applied to one side only),
    'semantic': [(minus, plus), ...]}. There are no rewrite rules: any
    remaining hunk is semantic."""
    h0, b0, w0, r0, t0, a0 = canonicalize_kernel(inductor_src)
    h1, b1, w1, r1, t1, a1 = canonicalize_kernel(tree_src)
    rules: collections.Counter[str] = collections.Counter()
    semantic = list(_hunks(b0, b1))
    # Inductor's own dead text is the rule; dead text on the tree side is
    # the tree emitting dead code
    if w0 > w1:
        rules["grid_mask_where"] = w0 - w1
    elif w1 > w0:
        semantic.append(([], [f"dead grid-mask where x{w1 - w0}"]))
    if a0 > a1:
        rules["respelled_assert"] = a0 - a1
    elif a1 > a0:
        semantic.append(
            ([f"loop-invariant assert x{a0}"], [f"loop-invariant assert x{a1}"])
        )
    if r0 != r1:
        rules["merged_duplicate_reduction"] = abs(r0 - r1)
    # a load spelled identically twice on one side is a second load the other
    # side does not have
    if t0 != t1:
        semantic.append(
            ([f"duplicate load text x{t0}"], [f"duplicate load text x{t1}"])
        )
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


def _symbolic_radix(name="red"):
    """Reshape chains through an unrealized pointwise: the flat view of a
    (64*s, 384) or (s, 1225) node read back as (64, s, 384) or (1225, s)."""

    def red(x, b):
        return (x.reshape(-1, 384) + b).reshape(-1).reshape(64, -1, 384).sum(1)

    def pw(x, b):
        return (x.reshape(-1, 384) + b).reshape(-1).reshape(64, -1, 384) * 2

    def transpose(x):
        return (x * 2).reshape(-1).reshape(1225, -1).sum(1)

    def make(n):
        if name == "transpose":
            return (torch.randn(n, 1225, device=GPU_TYPE),)
        return (
            torch.randn(n, 64, 384, device=GPU_TYPE),
            torch.randn(384, device=GPU_TYPE),
        )

    return {"red": red, "pw": pw, "transpose": transpose}[name], make


def ln(x, w, b):
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), w, b)


def _logit_chain(t):
    t = torch.sigmoid(t + 0.5).clamp(1e-4, 0.9999)
    t = torch.where(t < 1e-6, 1e-6, torch.where(t > 0.999999, 0.999999, t))
    return torch.log(t / (1 - t))


def two_spellings(u, v, w):
    a = _logit_chain(u[:, None]) - _logit_chain(u[None, :])  # realized: 2 users
    g = ((v[:, None] * v[None, :]) > 0).float().view(-1) != 0
    s = (w[:, None] - w[None, :]).clamp(-8.1, 8.1).sigmoid().view(-1)
    p = (v[:, None] + v[None, :]).view(-1)
    out = (s - torch.sigmoid(a.view(-1))) * torch.where(g, 2.0, 3.0)
    return out * p + torch.sigmoid(a).view(-1)


def basis_reuse(x, b):
    # Inductor's #188180: the persistent reduction splits the pointwise
    # domain (1024, 96) for the bias read; the flat epilogue's load of x is
    # rewritten onto that split basis and CSEs with the body's load
    h = x + b
    m = h.mean(-1, keepdim=True)
    return (x - m).reshape(-1, 128) * 2


def tiling_overwrite(a, s, b, t):
    # kernel_91 of an ads full graph (INTERNAL_TEXT_PARITY item 2): two
    # looped reductions over one r=128, one over (16, 4096) reading s through
    # `x0 // 128`, one over (16, 32, 128) reading t through its own var. The
    # two raw reads normalize to one bucket whose buffer set Inductor's dict
    # overwrite keeps from the later member only; on the full graph scoring
    # both flipped the tiling to y/x (the wrapper's launch with it). The
    # overwrite itself is pinned by test_normalized_bucket_overwrite
    c = 0.0078125
    s4 = s.float()[:, :, :, None].expand(16, 128, 32, 128).reshape(16, 128, 4096)
    r1 = ((a + s4 * c) * b.float()).sum(1)
    r2 = (b.view(16, 128, 32, 128).float() * t[:, :, :, None]).sum(1)
    return r1, r2


def bn_bwd_epilogue(x, mean, invstd, w, b, g):
    # densenet's BatchNorm backward: per-channel loads hoisted ahead of the
    # reduction loop (evict_last: broadcast over r); the epilogue outside the
    # reduction reads invstd at x0 again, a line with no eviction policy, so
    # Inductor's text CSE loads it again; the tree keeps one Load per address
    # and the epilogue reads the hoisted value (_MERGED_LOADS)
    xm = x - mean[:, None]
    y = torch.relu(xm * invstd[:, None] * w[:, None] + b[:, None])
    gy = torch.where(y <= 0, 0.0, g * 0.0625)
    s1 = (gy * xm).sum(1)
    s2 = gy.sum(1)
    c = 0.00048828125
    out4 = (gy - xm * (s1 * c * invstd * invstd)[:, None] - (s2 * c)[:, None]) * (
        invstd * w
    )[:, None]
    return s2, s1 * invstd, out4


def two_var_mean_views(x, w, b):
    # convnextv2's layer norms: two var_mean members over one buffer, one
    # iterating the (128, 1296) split, one the flat 165888; their loads print
    # alike (combine_contiguous_dims), so Inductor has one load, one value
    # and a reduction-cache hit: num_reduction 4, not 6
    a = x.view(128, 1296, 160)
    f = x.view(-1, 160)
    m1, v1 = torch.var_mean(a, -1, correction=0, keepdim=True)
    m2, v2 = torch.var_mean(f, -1, correction=0, keepdim=True)
    return (a - m1) * torch.rsqrt(v1 + 1e-6) * w + b, (f - m2) * torch.rsqrt(v2 + 1e-6)


def gated_basis(x):
    # #188180's gated activation: the body splits the rows (1024, 96) for the
    # mean; the flat epilogue reads the sliced half as (98304, 128), i.e.
    # through `24576*(x3 // 96) + ((r + 128*x3) % 12288)`, a flat var
    # Inductor rewrites onto the body's split basis so the two loads are one
    a, b = x[:, :12288], x[:, 12288:]
    m = a.reshape(1024, 96, 128).mean(-1)
    return a.reshape(-1, 128) * torch.sigmoid(b.reshape(-1, 128)) - m.reshape(-1, 1)


def dead_entry(a, w):
    # a dim no index names (the repeat): its entry is never written, so its
    # symbolic product never becomes a precomputed size of the graph
    sm = torch.softmax(w.float(), -1)
    v = (a.view(-1, 2, 256) * sm.unsqueeze(-1).half()).sum(1)
    return v.repeat(23, 1, 1)


def t5_softmax_bwd(scores, bias_qkh, mx, s, gp):
    b, h, q, k = 2, 8, 512, 1024
    bias = (
        bias_qkh.permute(2, 0, 1).unsqueeze(0).expand(b, h, q, k).reshape(b * h, q, k)
    )
    e = torch.exp(scores + bias - mx) / s
    return e, (gp * e).sum(-1, keepdim=True)


def _scalar_cases():
    """Looped online-softmax kernels Inductor carries per step
    (use_scalar_accumulators): (fn, args, dynamic dims)."""
    d, bf = GPU_TYPE, torch.bfloat16
    r = torch.randn
    return {
        # the corpus kernel: softmax over the vocabulary of bf16 logits
        # (AlbertForMaskedLM / DistillGPT2 infer); xmask constant (8 * 512)
        "softmax_bf16_vocab": (
            lambda x: torch.softmax(x.float(), -1),
            (r(8, 512, 30000, device=d, dtype=bf),),
            False,
        ),
        # a symbolic batch and vocabulary: the loop extent is an argument
        "softmax_bf16_vocab_dynamic": (
            lambda x: torch.softmax(x.float(), -1),
            (r(8, 512, 30000, device=d, dtype=bf),),
            (0, 2),
        ),
        # the train graphs' kernel: log_softmax, the `log` node fused
        "log_softmax_bf16_vocab": (
            lambda x: torch.log_softmax(x.float(), -1),
            (r(2, 1024, 50265, device=d, dtype=bf),),
            False,
        ),
        # cross entropy over a sliced vocabulary (the `slice` kernels)
        "cross_entropy_bf16_slice": (
            lambda x, t: F.cross_entropy(x[:, :-1].float().reshape(-1, x.shape[-1]), t),
            (
                r(2, 1025, 32128, device=d, dtype=bf),
                torch.randint(0, 32128, (2048,), device=d),
            ),
            False,
        ),
        # plain reductions beside the softmax take the same per-step carry
        "log_softmax_and_sum": (
            lambda x: (torch.log_softmax(x, -1), x.sum(-1)),
            (r(64, 8192, device=d),),
            False,
        ),
        "log_softmax_and_amax": (
            lambda x: (torch.log_softmax(x, -1), x.amax(-1)),
            (r(64, 8192, device=d),),
            False,
        ),
        # a bf16 plain reduction beside the bf16 softmax: upcast at entry
        "bf16_sum_beside_softmax": (
            lambda x: (torch.log_softmax(x.float(), -1), x.sum(-1)),
            (r(64, 8192, device=d, dtype=bf),),
            False,
        ),
        # two online softmaxes in one kernel (Inductor's sweep admits 1 or 2)
        "two_online_softmax": (
            lambda x: (torch.log_softmax(x, -1), torch.log_softmax(2 * x, -1)),
            (r(64, 8192, device=d),),
            False,
        ),
        # rnumel % 65536 == 0: the step mask is xmask alone, the lane
        # weights span the value's dims
        "x_mask_only": (
            lambda x: torch.log_softmax(x, -1),
            (r(1000, 65536, device=d),),
            False,
        ),
        # (64, 65536): Inductor splits the reduction instead (full-tile path)
        "small_x_split": (
            lambda x: torch.log_softmax(x, -1),
            (r(64, 65536, device=d),),
            False,
        ),
    }


def _fixtures():
    d = GPU_TYPE
    r = torch.randn
    return {
        "pw1d": (lambda x: torch.sin(x) + 1, (r(4320, device=d),)),
        "pw1d_pow2": (lambda x: torch.sin(x) + 1, (r(4096, device=d),)),
        "pw_scalar_load": (
            lambda x, s: x * s + 1,
            (r(4320, device=d), r((), device=d)),
        ),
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
        "welford_persistent": (
            lambda x: torch.var_mean(x, -1),
            (r(1000, 512, device=d),),
        ),
        # the internal census's 280x256 fp16 var_mean (MRS): the same dead
        # where ahead of Inductor's welford fallback
        "welford_persistent_f16": (
            lambda x: torch.var_mean(x.float(), -1, correction=0),
            (r(280, 256, device=d, dtype=torch.float16),),
        ),
        # INTERNAL_TEXT_PARITY item 1: a realized (2048, 2048) node fused
        # with a flat consumer that reads broadcast views; the flat member
        # spells its loads `x2 // 2048` / `x2 % 2048` where the split one
        # spells `x1` / `x0`, and Inductor keeps both loads of in_ptr1 with
        # their own eviction policies (Load.spelled)
        "two_spellings": (
            two_spellings,
            tuple(r(2048, device=d) for _ in range(3)),
        ),
        "bn_bwd_epilogue": (
            bn_bwd_epilogue,
            (
                r(184, 2048, device=d),
                r(184, device=d),
                torch.rand(184, device=d) + 0.5,
                r(184, device=d),
                r(184, device=d),
                r(184, 2048, device=d),
            ),
        ),
        "two_var_mean_views": (
            two_var_mean_views,
            (
                r(165888, 160, device=d, dtype=torch.float16),
                r(160, device=d),
                r(160, device=d),
            ),
        ),
        "tiling_overwrite": (
            tiling_overwrite,
            (
                r(16, 128, 4096, device=d),
                r(16, 128, 32, device=d, dtype=torch.bfloat16),
                r(16, 128, 4096, device=d, dtype=torch.bfloat16),
                r(16, 128, 32, device=d),
            ),
        ),
        # item 4: gathered loads under a cat predicate downstream of a
        # tree-masked load (`tmp12 & xmask`, not `& xmask & xmask`)
        "cat_index": (
            lambda a, b, idx: torch.cat([a, b], -1)[idx],
            (
                r(1000, 128, device=d, dtype=torch.float16),
                r(1000, 128, device=d, dtype=torch.float16),
                torch.randint(0, 1000, (900,), device=d),
            ),
        ),
        "argmax_looped": (lambda y: y.argmax(-1), (r(1000, 5408, device=d),)),
        "argmax_persistent": (lambda y: y.argmax(-1), (r(1000, 512, device=d),)),
        "argmin_persistent_half": (
            lambda y: y.argmin(-1),
            (r(1000, 512, device=d, dtype=torch.float16),),
        ),
        "max_with_index_looped": (
            lambda y: torch.max(y, -1),
            (r(1000, 5408, device=d),),
        ),
        "min_with_index_persistent": (
            lambda y: torch.min(y, -1),
            (r(1000, 512, device=d),),
        ),
        # T5's position-bias softmax backward: the (q, k, heads) bias read
        # permuted tiles the grid in two dims; the row max and sum are
        # grid-only loads hoisted out of the k loop, and their mask is a
        # conjunction of root masks first wanted inside the loop
        "softmax_bwd_tiled_grid": (
            t5_softmax_bwd,
            (
                r(16, 512, 1024, device=d),
                r(512, 1024, 8, device=d),
                r(16, 512, 1, device=d),
                torch.rand(16, 512, 1, device=d) + 1,
                r(16, 512, 1024, device=d),
            ),
        ),
        "argmax_2d_logical_index": (
            lambda y: y.argmax(-1),
            (r(64, 128, 64, device=d).permute(0, 2, 1).contiguous().view(64, 8192),),
        ),
    }


_STORE = "tl.store(out_ptr0 + (xindex), tmp0, xmask)"


def _kernel(*body: str) -> str:
    head = "@triton_heuristics.pointwise(size_hints={'x': 1024})\n@triton.jit\n"
    sig = "def triton_poi_fused_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):\n"
    pre = "    xindex = xoffset + tl.arange(0, XBLOCK)[:]\n"
    pre += "    xmask = xindex < xnumel\n"
    return head + sig + pre + "".join(f"    {l}\n" for l in body)


class TestParityClassifier(TestCase):
    """The classifier's leniency is bounded: these differences stay visible."""

    def test_large_divisor_visible(self):
        a = _kernel("tmp0 = tl.load(in_ptr0 + (xindex // 65536), xmask)", _STORE)
        b = _kernel("tmp0 = tl.load(in_ptr0 + (0), xmask)", _STORE)
        c = _kernel("tmp0 = tl.load(in_ptr0 + (xindex // 1048576), xmask)", _STORE)
        self.assertTrue(classify(a, b)["semantic"])
        self.assertTrue(classify(a, c)["semantic"])
        self.assertFalse(classify(a, a)["semantic"])

    def test_duplicate_load_visible(self):
        two = _kernel(
            "tmp0 = tl.load(in_ptr0 + (xindex), xmask)",
            "tmp1 = tl.load(in_ptr0 + (xindex), xmask)",
            "tmp2 = tmp0 + tmp1",
            "tl.store(out_ptr0 + (xindex), tmp2, xmask)",
        )
        one = _kernel(
            "tmp0 = tl.load(in_ptr0 + (xindex), xmask)",
            "tmp1 = tmp0 + tmp0",
            "tl.store(out_ptr0 + (xindex), tmp1, xmask)",
        )
        r = classify(two, one)
        self.assertFalse(r["head"])
        self.assertTrue(r["semantic"])

    def test_duplicate_load_two_spellings_vs_one(self):
        # Inductor spells one address two ways and keeps both loads; a side
        # spelling the pair identically has a load Inductor's CSE would have
        # dropped: semantic (the former rule merged_duplicate_load is gone,
        # the tree spells each load as its member does)
        two_ways = _kernel(
            "tmp0 = tl.load(in_ptr0 + (2*xindex), xmask)",
            "tmp1 = tl.load(in_ptr0 + (xindex + xindex), xmask)",
            "tmp2 = tmp0 + tmp1",
            "tl.store(out_ptr0 + (xindex), tmp2, xmask)",
        )
        same = _kernel(
            "tmp0 = tl.load(in_ptr0 + (2*xindex), xmask)",
            "tmp1 = tl.load(in_ptr0 + (2*xindex), xmask)",
            "tmp2 = tmp0 + tmp1",
            "tl.store(out_ptr0 + (xindex), tmp2, xmask)",
        )
        r = classify(two_ways, same)
        self.assertEqual(dict(r["rules"]), {})
        self.assertTrue(r["semantic"], r["semantic"])
        self.assertFalse(classify(two_ways, two_ways)["semantic"])

    def test_conjunction_order_follows_text_order(self):
        # Inductor numbers a hoisted load at encounter (tmp11 written ahead
        # of the loop), the tree where it is written (tmp9): the same
        # conjunction sorts two ways by raw number, one way by text order
        a = _kernel(
            "tmp11 = tl.load(in_ptr1 + (xindex), xmask)",
            "tmp9 = tl.load(in_ptr0 + (xindex), xmask)",
            "tmp10 = tl.load(in_ptr0 + (1 + xindex), xmask)",
            "tmp12 = tmp9 & tmp10",
            "tmp13 = tmp12 & tmp11",
            "tl.store(out_ptr0 + (xindex), tmp13, xmask)",
        )
        b = _kernel(
            "tmp9 = tl.load(in_ptr1 + (xindex), xmask)",
            "tmp10 = tl.load(in_ptr0 + (xindex), xmask)",
            "tmp11 = tl.load(in_ptr0 + (1 + xindex), xmask)",
            "tmp12 = tmp10 & tmp11",
            "tmp13 = tmp12 & tmp9",
            "tl.store(out_ptr0 + (xindex), tmp13, xmask)",
        )
        c = _kernel(
            "tmp9 = tl.load(in_ptr1 + (xindex), xmask)",
            "tmp10 = tl.load(in_ptr0 + (xindex), xmask)",
            "tmp11 = tl.load(in_ptr0 + (1 + xindex), xmask)",
            "tmp12 = tmp10 & tmp11",
            "tmp13 = tmp12 & tmp10",
            "tl.store(out_ptr0 + (xindex), tmp13, xmask)",
        )
        self.assertFalse(classify(a, b)["semantic"], classify(a, b)["semantic"])
        self.assertTrue(classify(a, c)["semantic"])

    def test_other_zero_spelling_visible(self):
        # TritonKernel.load spells other=0.0 for every dtype; `other=0` is
        # a different line, not a normalized one
        a = _kernel("tmp0 = tl.load(in_ptr0 + (xindex), xmask, other=0.0)", _STORE)
        b = _kernel("tmp0 = tl.load(in_ptr0 + (xindex), xmask, other=0)", _STORE)
        self.assertTrue(classify(a, b)["semantic"])
        self.assertFalse(classify(a, a)["semantic"])

    def test_repeated_assert_is_a_rule_missing_assert_semantic(self):
        twice = _kernel(
            'tl.device_assert(xindex < 100, "index out of bounds: xindex < 100")',
            "tmp0 = tl.load(in_ptr0 + (xindex), xmask)",
            'tl.device_assert(xindex < 100, "index out of bounds: xindex < 100")',
            "tl.store(out_ptr0 + (xindex), tmp0, xmask)",
        )
        once = _kernel(
            'tl.device_assert(xindex < 100, "index out of bounds: xindex < 100")',
            "tmp0 = tl.load(in_ptr0 + (xindex), xmask)",
            "tl.store(out_ptr0 + (xindex), tmp0, xmask)",
        )
        never = _kernel(
            "tmp0 = tl.load(in_ptr0 + (xindex), xmask)",
            "tl.store(out_ptr0 + (xindex), tmp0, xmask)",
        )
        # Inductor repeats a loop-invariant assert per segment; the tree's
        # body-scoped CSE writes it once: the counted rule respelled_assert.
        # A repeat on the tree's side, or a missing assert, is semantic
        r = classify(twice, once)
        self.assertEqual(dict(r["rules"]), {"respelled_assert": 1})
        self.assertFalse(r["semantic"], r["semantic"])
        self.assertTrue(classify(once, twice)["semantic"])
        self.assertTrue(classify(once, never)["semantic"])
        self.assertTrue(classify(twice, never)["semantic"])

    def test_scalar_reload_after_loop_is_visible(self):
        # Inductor reloads a scalar input ahead of a second loop (the load
        # line leaves its CSE at the loop close; the broadcast stays); the
        # tree loads it once. A one-sided reload is a real difference the
        # test declares (merged_loads), not a counted rule
        twice = _kernel(
            "tmp0 = tl.load(in_ptr0 + (0))",
            "for r0_offset in tl.range(0, r0_numel, R0_BLOCK):",
            "    tmp1 = tl.load(in_ptr1 + (xindex), xmask)",
            "tmp2 = tl.load(in_ptr0 + (0))",
            "tl.store(out_ptr0 + (xindex), tmp2, xmask)",
        )
        once = _kernel(
            "tmp0 = tl.load(in_ptr0 + (0))",
            "for r0_offset in tl.range(0, r0_numel, R0_BLOCK):",
            "    tmp1 = tl.load(in_ptr1 + (xindex), xmask)",
            "tl.store(out_ptr0 + (xindex), tmp0, xmask)",
        )
        r = classify(twice, once)
        self.assertEqual(dict(r["rules"]), {})
        self.assertTrue(r["semantic"], r["semantic"])

    def test_grid_mask_where_counts_inductor_dead_text_only(self):
        # Inductor's dead `tl.where` on the grid masks (nothing reads tmp1)
        # is the rule; a live one is a select the other side lacks; a dead
        # one on the tree side is the tree emitting dead code
        dead = _kernel(
            "tmp0 = tl.load(in_ptr0 + (xindex), xmask)",
            "tmp1 = tl.where(xmask, tmp0, 0)",
            "tl.store(out_ptr0 + (xindex), tmp0, xmask)",
        )
        live = _kernel(
            "tmp0 = tl.load(in_ptr0 + (xindex), xmask)",
            "tmp1 = tl.where(xmask, tmp0, 0)",
            "tl.store(out_ptr0 + (xindex), tmp1, xmask)",
        )
        none = _kernel(
            "tmp0 = tl.load(in_ptr0 + (xindex), xmask)",
            "tl.store(out_ptr0 + (xindex), tmp0, xmask)",
        )
        r = classify(dead, none)
        self.assertEqual(dict(r["rules"]), {"grid_mask_where": 1})
        self.assertFalse(r["semantic"])
        self.assertEqual(dict(classify(dead, dead)["rules"]), {})
        r = classify(live, none)
        self.assertEqual(dict(r["rules"]), {})
        self.assertTrue(r["semantic"])
        r = classify(none, dead)
        self.assertEqual(dict(r["rules"]), {})
        self.assertTrue(r["semantic"])

    def test_default_other_is_inductors(self):
        # TritonKernel.load: `other=0.0` for every dtype, `other=0` only for a
        # float8_e4m3fn input stored as uint8 (CUDA before sm89), which this
        # GPU never takes: the rule is pinned through the helper's answer
        from torch._inductor.codegen import triton_utils

        for dt in (torch.float32, torch.int64, torch.bool, torch.float16):
            self.assertEqual(loopir.default_other(dt), 0.0)
        self.assertIsInstance(loopir.default_other(torch.int64), float)
        with unittest.mock.patch.object(
            triton_utils,
            "use_uint8_triton_storage_for_cuda_float8_e4m3fn",
            lambda dt, *a, **k: dt == torch.float8_e4m3fn,
        ):
            self.assertEqual(loopir.default_other(torch.float8_e4m3fn), 0)
            self.assertIsInstance(loopir.default_other(torch.float8_e4m3fn), int)
            self.assertEqual(loopir.default_other(torch.int64), 0.0)

    def test_normalized_bucket_overwrite(self):
        # Inductor's normalization (tiling_utils) keys a node's reads by the
        # mapped expression and simplifies the keys last, so two reads that
        # map differently but simplify alike keep the later one's buffers;
        # the tree scores through the same helpers, so the quirk is pinned
        # here on both sides at once (fixing it is one change in the helper)
        from torch._inductor import tiling_utils
        from torch._inductor.sizevars import SizeVarAllocator
        from torch._inductor.virtualized import V
        from torch.utils._sympy.functions import FloorDiv

        n0, n1 = sympy.symbols("n0 n1", integer=True, nonnegative=True)
        p = sympy.Symbol("p", integer=True, nonnegative=True)
        a = collections.defaultdict(OrderedSet)
        a[n0].add("buf_a")
        b = collections.defaultdict(OrderedSet)
        b[FloorDiv(p, 2048)].add("buf_b")
        reads: dict = collections.defaultdict(OrderedSet)
        tiling_utils.merge_normalized_accesses(a, {}, reads)
        tiling_utils.merge_normalized_accesses(b, {p: 2048 * n0 + n1}, reads)
        self.assertEqual(len(reads), 2)

        class G:
            sizevars = SizeVarAllocator()

        with V.set_graph_handler(G()):
            out, _ = tiling_utils.simplify_normalized_accesses(
                reads, {}, {n0: 2048, n1: 2048}
            )
        self.assertEqual({str(k): sorted(v) for k, v in out.items()}, {"n0": ["buf_b"]})

    def test_reorder_within_a_block_is_not_semantic(self):
        # the same values in another order (names by content, blocks as sets)
        a = _kernel(
            "tmp0 = tl.load(in_ptr0 + (xindex), xmask)",
            "tmp1 = tl.load(in_ptr0 + (1 + xindex), xmask)",
            "tmp2 = tmp0 + tmp1",
            "tl.store(out_ptr0 + (xindex), tmp2, xmask)",
        )
        b = _kernel(
            "tmp0 = tl.load(in_ptr0 + (1 + xindex), xmask)",
            "tmp1 = tl.load(in_ptr0 + (xindex), xmask)",
            "tmp2 = tmp1 + tmp0",
            "tl.store(out_ptr0 + (xindex), tmp2, xmask)",
        )
        self.assertFalse(classify(a, b)["semantic"])
        # swapped operands are another value
        c = _kernel(
            "tmp0 = tl.load(in_ptr0 + (xindex), xmask)",
            "tmp1 = tl.load(in_ptr0 + (1 + xindex), xmask)",
            "tmp2 = tmp1 + tmp0",
            "tl.store(out_ptr0 + (xindex), tmp2, xmask)",
        )
        self.assertTrue(classify(a, c)["semantic"])

    def test_move_across_a_loop_is_semantic(self):
        a = _kernel(
            "tmp0 = tl.load(in_ptr0 + (xindex), xmask)",
            "for r0_offset in tl.range(0, r0_numel, R0_BLOCK):",
            "    tl.store(out_ptr0 + (xindex), tmp0, xmask)",
        )
        b = _kernel(
            "for r0_offset in tl.range(0, r0_numel, R0_BLOCK):",
            "    tmp0 = tl.load(in_ptr0 + (xindex), xmask)",
            "    tl.store(out_ptr0 + (xindex), tmp0, xmask)",
        )
        self.assertTrue(classify(a, b)["semantic"])

    def test_suffixed_ssa_names_canonicalize(self):
        # Inductor's accumulator names carry suffixes; the tree's are _accN
        a = _kernel(
            "_tmp2_index = tl.full([XBLOCK], 0, tl.int32)",
            "tmp0 = tl.load(in_ptr0 + (xindex), xmask)",
            "tmp2_mean_next = _tmp2_index + tmp0",
            "tl.store(out_ptr0 + (xindex), tmp2_mean_next, xmask)",
        )
        b = _kernel(
            "_acc0 = tl.full([XBLOCK], 0, tl.int32)",
            "tmp0 = tl.load(in_ptr0 + (xindex), xmask)",
            "_acc0_next = _acc0 + tmp0",
            "tl.store(out_ptr0 + (xindex), _acc0_next, xmask)",
        )
        self.assertFalse(classify(a, b)["semantic"])

    def test_swapped_carries_visible(self):
        # two carries with the same init are not one value: swapping their
        # roles must stay visible (loop carries take no part in textual CSE)
        a = _kernel(
            "_acc0 = tl.full([XBLOCK], 0, tl.float32)",
            "_acc1 = tl.full([XBLOCK], 0, tl.float32)",
            "tmp0 = tl.load(in_ptr0 + (xindex), xmask)",
            "_acc0 = _acc0 + tmp0",
            "_acc1 = _acc1 * tmp0",
            "tl.store(out_ptr0 + (xindex), _acc0, xmask)",
            "tl.store(out_ptr1 + (xindex), _acc1, xmask)",
        )
        b = _kernel(
            "_acc0 = tl.full([XBLOCK], 0, tl.float32)",
            "_acc1 = tl.full([XBLOCK], 0, tl.float32)",
            "tmp0 = tl.load(in_ptr0 + (xindex), xmask)",
            "_acc1 = _acc1 + tmp0",
            "_acc0 = _acc0 * tmp0",
            "tl.store(out_ptr0 + (xindex), _acc0, xmask)",
            "tl.store(out_ptr1 + (xindex), _acc1, xmask)",
        )
        self.assertTrue(classify(a, b)["semantic"])
        self.assertFalse(classify(a, a)["semantic"])

    def test_noop_index_cast_is_the_symbol(self):
        # index_expr casts to the kernel's index dtype, which every index
        # symbol already has
        a = _kernel(
            "tmp0 = ((xindex)).to(tl.int32)",
            "tmp1 = tl.load(in_ptr0 + (xindex), xmask)",
            "tmp2 = tmp1 + tmp0",
            "tl.store(out_ptr0 + (xindex), tmp2, xmask)",
        )
        b = _kernel(
            "tmp1 = tl.load(in_ptr0 + (xindex), xmask)",
            "tmp2 = tmp1 + xindex",
            "tl.store(out_ptr0 + (xindex), tmp2, xmask)",
        )
        self.assertFalse(classify(a, b)["semantic"])


# fixtures whose kernel is Inductor's minus N loads: the lowering keeps one
# Load per address per region chain (phase 3), Inductor's text CSE keys on
# the printed line (spelling and eviction clause included)
_MERGED_LOADS = {"bn_bwd_epilogue": 1}
# fixtures where a member's spelling and the program address disagree under
# Inductor's text rule; the tree's hint is the IR's, one per address
# (two_spellings: the flat member's reads gain evict_last; tiling_overwrite:
# a read spelled with a dead `x // 128` term is broadcast over x, evict_last;
# softmax_bwd_tiled_grid: `(x + 512*y) % 8` spelled over a composite is unit
# stride in y on the program address, evict_first)
_EVICTION_BY_IR = {
    "two_spellings",
    "tiling_overwrite",
    "softmax_bwd_tiled_grid",
    "red_plus_pw_outside",
}
# fixtures with ops.masked bodies Inductor spells through its shortcut (the
# load carries `other`); the tree's one spelling adds a tl.where per body
_MASKED_WHERE: dict[str, int] = {}


def _size_bindings(src: str, code: str, name: str) -> dict[str, str]:
    """The kernel's `ks{n}` parameters -> the expression the wrapper passes
    for each (its def line paired with its `.run(` call by position)."""
    params = [
        a.strip() for a in re.search(r"def [\w.]+\((.*?)\):", src).group(1).split(",")
    ]
    m = re.search(rf"^\s*{re.escape(name)}\.run\((.*)\)\s*$", code, re.MULTILINE)
    if m is None:
        return {}
    args, depth, cur = [], 0, ""
    for ch in m.group(1):
        if ch == "," and depth == 0:
            args.append(cur.strip())
            cur = ""
            continue
        depth += (ch in "([{") - (ch in ")]}")
        cur += ch
    args.append(cur.strip())
    args = [a for a in args if "=" not in a.split("(")[0]]
    return {p: a for p, a in zip(params, args) if re.fullmatch(r"ks\d+", p)}


def _rename_sizes_by_binding(
    s0: str, s1: str, b0: dict[str, str], b1: dict[str, str]
) -> str:
    """s1 with its `ks{n}` renamed to the names s0 gives the same size
    expressions (a size-argument permutation undone: the signatures both
    read ks0, ks1, the bindings swap)."""
    by_expr = {e: p for p, e in b0.items()}
    pairs = [
        (p1, by_expr[e]) for p1, e in b1.items() if e in by_expr and by_expr[e] != p1
    ]
    if not pairs:
        return s1
    tmp = {b: f"__ks_{i}__" for i, (b, _) in enumerate(pairs)}
    out = re.sub(r"\bks\d+\b", lambda m: tmp.get(m.group(0), m.group(0)), s1)
    back = {tmp[b]: a for b, a in pairs}
    return re.sub(r"__ks_\d+__", lambda m: back[m.group(0)], out)


def _perm_norm(head: str) -> str:
    """A kernel head with the def's parameters and every flat dict's entries
    sorted: equal heads up to a size-argument permutation compare equal."""
    head = re.sub(
        r"def [\w.]+\((.*)\):",
        lambda m: "def K("
        + ", ".join(sorted(x.strip() for x in m.group(1).split(",")))
        + "):",
        head,
    )
    return re.sub(
        r"\{([^{}]*)\}",
        lambda m: "{"
        + ", ".join(sorted(x.strip() for x in m.group(1).split(", ")))
        + "}",
        head,
    )


def _is_head_hunk(hunk: tuple[list[str], list[str]]) -> bool:
    lines = hunk[0] + hunk[1]
    return bool(lines) and all(
        l.lstrip().startswith(
            (
                "def ",
                "# ops",
                "@triton_heuristics",
                "size_hints",
                "filename",
                "triton_meta",
                "inductor_meta",
                "min_elem_per_thread",
                "reduction_hint",
                "tile_hint",
            )
        )
        for l in lines
    )


def _sort_size_args(lines: list[str]) -> list[str]:
    """Launch lines with their plain size-symbol arguments (`s{n}`) sorted
    among themselves: a size-argument permutation compares equal."""
    out = []
    for l in lines:
        m = re.match(r"^(\s*\w+\.run\()(.*)(\)\s*)$", l)
        if not m:
            out.append(l)
            continue
        args = [a.strip() for a in m.group(2).split(",")]
        pos = [i for i, a in enumerate(args) if re.fullmatch(r"s\d+", a)]
        for i, a in zip(pos, sorted(args[i] for i in pos)):
            args[i] = a
        out.append(m.group(1) + ", ".join(args) + m.group(3))
    return out


@unittest.skipUnless(HAS_GPU and IS_H100, "H100 parity fixtures")
@instantiate_parametrized_tests
class TestScheduleTreeParity(TestCase):
    def setUp(self):
        super().setUp()
        TritonScheduling.define_kernel = _define_kernel
        self.addCleanup(setattr, TritonScheduling, "define_kernel", _orig_define_kernel)

    @contextlib.contextmanager
    def _replays(self):
        # the Emitter's ranges(prog), captured at emission (a dynamic size's
        # shape env is gone after the compile)
        seen = []

        def capture(prog):
            rs = loopir.ranges(prog)
            seen.append((prog, rs))
            return rs

        with unittest.mock.patch.object(triton_emit, "ranges", capture):
            yield seen

    def _run(self, fn, args, on, dynamic=False):
        KERNELS.clear()
        fusion.shadow_log.clear()
        torch._dynamo.reset()
        if dynamic:  # True: dim 0 of the first input; or the dims to mark
            for dim in (0,) if dynamic is True else dynamic:
                torch._dynamo.mark_dynamic(args[0], dim)
        with inductor_config.patch(
            {
                "triton.unique_kernel_names": True,
                "triton.schedule_tree_fusion": on,
                "triton.schedule_tree_mode": "replace",
            }
        ):
            torch.manual_seed(0)  # the rng fixtures draw their seeds at run time
            out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        torch.cuda.synchronize()
        self._programs = [s.program for s in fusion.shadow_log if s.program is not None]
        return (
            out,
            {k[1]: k for k in KERNELS},
            codes,
            [(s.status, s.realizer, s.why) for s in fusion.shadow_log],
        )

    def _parity(
        self,
        fn,
        args,
        allowed=(),
        dynamic=False,
        expect_fallback=None,
        bitwise=False,
        merged_loads=0,
        permuted_sizes=False,
        eviction_by_ir=False,
        masked_where=0,
        masked_merged=0,
        masked_lanes=0,
    ):
        out0, k0, codes0, _ = self._run(fn, args, False, dynamic)
        out1, k1, codes1, shadow = self._run(fn, args, True, dynamic)
        # bitwise: every output, or the listed ones (a looped reduction's
        # order follows the autotuned block, so its outputs compare close)
        leaves0 = torch.utils._pytree.tree_leaves(out0)
        leaves1 = torch.utils._pytree.tree_leaves(out1)
        exact = range(len(leaves0)) if bitwise is True else (bitwise or ())
        for i, (x, y) in enumerate(zip(leaves0, leaves1)):
            if i in exact:
                self.assertTrue(torch.equal(x, y), f"output {i} is not bitwise equal")
            else:
                self.assertEqual(x.float(), y.float(), rtol=1e-3, atol=1e-2)
        for prog in self._programs:
            self.assertEqual(loopir.verify(prog), [])
        # a bug is never an acceptable fallback, whatever the fixture expects
        self.assertFalse(
            [s for s in shadow if fusion.kind_of(s[2]) == "internal"], shadow
        )
        if expect_fallback:
            self.assertTrue(
                all(s[0] == "fallback" and expect_fallback in s[2] for s in shadow),
                shadow,
            )
        else:
            self.assertTrue(all(s[1] == "inductor" for s in shadow), shadow)
        self.assertEqual(set(k0), set(k1), (list(k0), list(k1)))
        merged = 0
        permuted = 0
        hinted = 0
        wheres = 0
        lanes = 0
        for nodes, (name0, _, s0) in k0.items():
            name1, _, s1 = k1[nodes]
            if permuted_sizes:
                # the tree names a size argument at its first spelling, Inductor
                # at its first record: the same sizes under swapped names (the
                # wrapper binds them); renamed by binding the kernels are identical
                b0 = _size_bindings(s0, "\n".join(codes0), name0)
                b1 = _size_bindings(s1, "\n".join(codes1), name1)
                renamed = _rename_sizes_by_binding(s0, s1, b0, b1)
                if renamed != s1:
                    # the signature and triton_meta then list the sizes in the
                    # tree's order: a permutation of Inductor's, nothing else
                    permuted += 1
                    h0, h1 = canonicalize_kernel(s0)[0], canonicalize_kernel(renamed)[0]
                    self.assertEqual(_perm_norm(h0), _perm_norm(h1), (nodes, h0, h1))
                    res = classify(s0, renamed)
                    body = [h for h in res["semantic"] if not _is_head_hunk(h)]
                    self.assertFalse(body, (nodes, body))
                    continue
            res = classify(s0, s1)
            unexpected = set(res["rules"]) - set(allowed)
            self.assertFalse(unexpected, (nodes, res["rules"]))
            msg = "\n".join(
                f"{nodes} semantic hunk:\n  - "
                + "\n  - ".join(m)
                + "\n  + "
                + "\n  + ".join(p)
                for m, p in res["semantic"]
            )
            if merged_loads and res["semantic"]:
                merged += self._merged_load_class(s0, k1[nodes][2], res, msg)
                continue
            if eviction_by_ir and res["semantic"]:
                # the hint is the IR's, one per address: Inductor's text rule
                # gave the member spellings of one address different hints
                hinted += self._eviction_only_class(res, msg)
                continue
            if masked_lanes and res["semantic"]:
                # a masked load's lanes are its address's dims' masks and the
                # predicate (G3-ii): Inductor's need_dense spelled every active
                # tree's mask and a dense broadcast of the address. The same
                # loads, each plus side's masks a subset of its minus side's
                self.assertTrue(res["head"], msg)
                lanes += self._lanes_class(res, msg)
                continue
            if masked_where and res["semantic"]:
                # one ops.masked spelling (G3a): where Inductor's shortcut put
                # the body's `other` on the load, the tree selects it after
                # the region, one more tl.where per body, unless the load's
                # `other` is the body's and the where folds (one fewer where
                # Inductor's where path kept one). Loads unchanged, as every
                # op but the where and its tile.
                # Bodies that loaded one address under different `other`s
                # now share the load (masked_merged counts those)
                ops = [re.search(r"# ops (\[.*\])", t) for t in (s0, s1)]
                counts = [dict(ast.literal_eval(m.group(1))) if m else {} for m in ops]
                for c in counts:
                    c.pop("tl.where", None)
                    c.pop("tl.full", None)
                self.assertEqual(counts[0], counts[1], msg)
                n = s0.count("tl.load(") - s1.count("tl.load(")
                if n:
                    self.assertTrue(masked_merged, msg)
                    counts = r"'num_load': \d+|\('tl\.load', \d+\)"
                    h0, h1 = canonicalize_kernel(s0)[0], canonicalize_kernel(s1)[0]
                    self.assertEqual(
                        re.sub(counts, "", h0), re.sub(counts, "", h1), msg
                    )
                    self.assertFalse(
                        any("tl.load(" in l for _, p in res["semantic"] for l in p), msg
                    )
                    merged += n
                else:
                    self.assertTrue(res["head"], msg)
                wheres += s1.count("tl.where(") - s0.count("tl.where(")
                continue
            self.assertTrue(res["head"] and not res["semantic"], msg)
        self.assertEqual(merged, merged_loads + masked_merged)
        if permuted_sizes:
            self.assertGreater(permuted, 0, "no size argument was permuted")
        if eviction_by_ir:
            self.assertGreater(hinted, 0, "no eviction hint differed")
        if masked_where:
            self.assertEqual(
                wheres,
                masked_where,
                "tl.where lines added by the single masked spelling",
            )
        if masked_lanes:
            self.assertEqual(lanes, masked_lanes, "masked loads whose lanes narrowed")
        w0 = [canonicalize_wrapper(c) for c in codes0]
        w1 = [canonicalize_wrapper(c) for c in codes1]
        if permuted_sizes:
            # the launch passes the sizes in the kernel's (permuted) order
            w0, w1 = [_sort_size_args(w) for w in w0], [_sort_size_args(w) for w in w1]
        self.assertEqual(w0, w1)
        return codes0, codes1

    def _eviction_only_class(self, res, msg):
        """Every hunk is a line pair equal up to its eviction_policy clause;
        returns the number of such lines."""
        strip = lambda l: re.sub(r", eviction_policy='\w+'", "", l)  # noqa: E731
        self.assertTrue(res["head"], msg)
        n = 0
        for minus, plus in res["semantic"]:
            self.assertEqual(len(minus), len(plus), msg)
            for a, b in zip(minus, plus):
                self.assertNotEqual(a, b, msg)
                self.assertEqual(strip(a), strip(b), msg)
                n += 1
        return n

    def _lanes_class(self, res, msg):
        """Every hunk line is a tl.load; minus and plus pair by address (the
        dense marker and the masks aside), the plus masks a subset of the
        minus masks. Returns the number of loads whose lanes narrowed."""
        load = re.compile(
            r"^\S+ = tl\.load\((\w+ \+ \(idx\([^)]*\))( dense)?\), ([\w &]+)(.*)$"
        )
        n = 0
        for m, p in res["semantic"]:
            mm = [load.match(l) for l in m]
            pp = [load.match(l) for l in p]
            self.assertTrue(all(mm) and all(pp) and len(mm) == len(pp), msg)
            by_addr = {x.group(1) + x.group(4): x for x in mm}
            for y in pp:
                x = by_addr.pop(y.group(1) + y.group(4), None)
                self.assertIsNotNone(x, msg)
                was, now = set(x.group(3).split(" & ")), set(y.group(3).split(" & "))
                self.assertTrue(
                    now <= was and (y.group(2) is None or y.group(2) == x.group(2)), msg
                )
                n += 1
            self.assertFalse(by_addr, msg)
        return n

    def _merged_load_class(self, s0, s1, res, msg):
        """Phase 3 (one Load per address per region chain): the tree's kernel
        is Inductor's minus N loads of an address it already holds. Returns
        N after checking the diff is exactly that: the head equal up to the
        load count, every hunk a dropped `tl.load` line (and the renamed use
        of its value), no load on the tree's side Inductor lacks."""
        n = s0.count("tl.load(") - s1.count("tl.load(")
        self.assertGreater(n, 0, msg)
        counts = r"'num_load': \d+|\('tl\.load', \d+\)"
        h0, h1 = canonicalize_kernel(s0)[0], canonicalize_kernel(s1)[0]
        self.assertEqual(re.sub(counts, "", h0), re.sub(counts, "", h1), msg)
        hunks = [
            (m, p)
            for m, p in res["semantic"]
            if not any("inductor_meta" in l or "# ops" in l for l in m + p)
        ]
        dropped = sum(sum("tl.load(" in l for l in m) for m, _ in hunks)
        # a scalar input reloaded ahead of a later loop is a textual
        # duplicate, which the canonicalizer counts rather than lists
        dup = re.compile(r"duplicate load text x(\d+)")
        for m, p in hunks:
            dm = [int(x.group(1)) for l in m if (x := dup.search(l))]
            dp = [int(x.group(1)) for l in p if (x := dup.search(l))]
            dropped += sum(dm) - sum(dp)
        self.assertEqual(dropped, n, msg)
        self.assertFalse(any("tl.load(" in l for _, p in hunks for l in p), msg)
        return n

    def _close(self, a, b):
        for x, y in zip(
            torch.utils._pytree.tree_leaves(a), torch.utils._pytree.tree_leaves(b)
        ):
            self.assertEqual(x.float(), y.float(), rtol=1e-3, atol=1e-2)

    @parametrize("name", list(_fixtures()))
    def test_fixture(self, name):
        fn, args = _fixtures()[name]
        # Inductor's welford fallback masks the first sum's value twice and
        # never reads the first copy: a dead grid-mask where
        welford = ("welford_persistent", "welford_persistent_f16")
        allowed = ("grid_mask_where",) if name in welford else ()
        self._parity(
            fn,
            args,
            allowed,
            merged_loads=_MERGED_LOADS.get(name, 0),
            eviction_by_ir=name in _EVICTION_BY_IR,
            masked_where=_MASKED_WHERE.get(name, 0),
        )

    def test_basis_reuse_merges_the_flat_spelling(self):
        # the body's split load and the epilogue's flat one of the same
        # address are one Load (the lowering's canonical address: what
        # Inductor's split-basis reuse, #188180, merges in text), so the text
        # has one tl.load of them with Inductor's count
        args = (torch.randn(1024, 24576, device=GPU_TYPE),)
        _, codes = self._parity(gated_basis, args)
        prog = self._programs[0]
        loads = [s for s in loopir.walk(prog.body) if isinstance(s, loopir.Load)]
        # a's split and flat reads are one address, so one Load (the flat
        # member's `24576*(l0 + l1 // 96) + ...` canonicalizes over the slot
        # ranges to the split member's); b's flat read is another
        self.assertEqual(len(loads), 2)
        self.assertEqual(len(re.findall(r"tl\.load\(in_ptr0 \+", codes[0])), 2)

    def test_dead_entry_is_not_written(self):
        a = torch.randn(280, 512, device=GPU_TYPE, dtype=torch.float16)
        w = torch.randn(280, 2, device=GPU_TYPE, dtype=torch.float16)
        torch._dynamo.mark_dynamic(w, 0)  # `dynamic` marks the first input
        _, codes = self._parity(dead_entry, (a, w), dynamic=True)
        self.assertNotIn("ps0", codes[0])

    @inductor_config.patch({"triton.scalar_accumulators": False})
    def test_online_softmax_looped(self):
        self._parity(
            lambda x: torch.log_softmax(x, -1),
            (torch.randn(64, 8192, device=GPU_TYPE),),
        )

    @parametrize("dynamic", [False, True])
    def test_scalar_accumulators(self, dynamic):
        # Inductor carries the online softmax per step here
        # (use_scalar_accumulators): a [XBLOCK, 1] carry, the step's tile
        # reduced in the body, the SCALAR_ACCUMULATORS hint
        self._parity(
            lambda x: torch.log_softmax(x, -1),
            (torch.randn(64, 8192, device=GPU_TYPE),),
            dynamic=dynamic,
        )
        prog = next(p for p in self._programs if loopir.verify(p) == [])
        loop = next(s for s in prog.body if isinstance(s, loopir.Loop) and s.yields)
        y = loop.yields[0]
        self.assertNotIn(loop.dim, y.dims)
        # the tail rule is vacuous for a per-step carry because its yields do
        # not span the loop dim; a yield that did would need a masked fold
        y.dims = (*y.dims, loop.dim)
        self.assertIn(f"loop {loop.dim}: {y} has no tail guard", loopir.verify(prog))

    @parametrize("name", list(_scalar_cases()))
    def test_scalar_accumulators_case(self, name):
        fn, args, dynamic = _scalar_cases()[name]
        self._parity(fn, args, dynamic=dynamic)

    def test_scalar_accumulators_argreduce_fallback(self):
        # scalar_argreduce reduces the chunk with the two-pass first-index
        # helper, which the chunk Reduce's rtype does not name: declined
        self._parity(
            lambda x: (torch.log_softmax(x, -1), x.argmax(-1)),
            (torch.randn(64, 8192, device=GPU_TYPE),),
            expect_fallback="per-step carry of an argreduce",
        )

    def test_scalar_accumulators_no_step_mask_fallback(self):
        # xnumel % 4096 == 0 and rnumel % 65536 == 0: no step mask at all;
        # Inductor's own kernel feeds a scalar `1.0` weight into
        # online_softmax_reduce (it compiles and runs, as this test shows)
        self._parity(
            lambda x: torch.softmax(x.float(), -1),
            (torch.randn(4096, 65536, device=GPU_TYPE, dtype=torch.bfloat16),),
            expect_fallback="per-step carry without a step mask",
        )

    def test_dynamic_shapes(self):
        fn, args = _fixtures()["red_looped"]
        self._parity(fn, args, dynamic=True)

    @parametrize("name", ["red", "pw", "transpose"])
    def test_dynamic_symbolic_radix(self, name):
        # a view chain through an unrealized pointwise reads
        # ModularIndexing(p0*s + p2, 1, 64*s): a mixed radix with a symbolic
        # radix, separated without a guard
        fn, make = _symbolic_radix(name)
        self._parity(fn, make(64), dynamic=True)

    @parametrize("name", ["pw_wrap", "red_ceil_chunk"])
    def test_dynamic_opaque_access(self, name):
        # reads that do not separate (a wrap with a symbolic modulus; the
        # wrapped read of a ceil-chunked split reduction) are emitted as
        # written and the kernel is still the tree's
        fns = {
            "pw_wrap": (lambda x: x.t().reshape(-1, x.shape[0] * 5) + 1, (64, 1225)),
            "red_ceil_chunk": (lambda x: x.sum((0, 1, 2)), (64, 7, 7, 2560)),
        }
        fn, shape = fns[name]
        self._parity(fn, (torch.randn(*shape, device=GPU_TYPE),), dynamic=True)

    def test_dynamic_split_partials_aligned_by_size(self):
        # a BN backward's split partials: two reductions over the same
        # ceil-chunked NHWC input, linked only through an opaque wrapped read;
        # the size default co-iterates them as Inductor's node schedule does
        def fn(g, x, m):
            return (g * (x.float() - m)).sum((0, 1, 2)), g.sum((0, 1, 2))

        g = torch.randn(64, 7, 7, 2560, device=GPU_TYPE)
        x = torch.randn(64, 7, 7, 2560, device=GPU_TYPE, dtype=torch.bfloat16)
        m = torch.randn(1, 1, 1, 2560, device=GPU_TYPE)
        torch._dynamo.mark_dynamic(x, 0)  # _parity marks g; x must match it
        self._parity(fn, (g, x, m), dynamic=True, masked_lanes=1)

    def test_static_split_reduction_masked_broadcast_read(self):
        # a split reduction whose masked body also reads a per-channel operand:
        # under the body's predicate Inductor's need_dense gives that load
        # every tree's mask and a dense address; the tree its own lanes
        def fn(g, x, m):
            return (g * (x.float() - m)).sum((0, 2, 3))

        g = torch.randn(128, 192, 71, 71, device=GPU_TYPE)
        x = torch.randn(128, 192, 71, 71, device=GPU_TYPE, dtype=torch.bfloat16)
        x = x.to(memory_format=torch.channels_last)
        m = torch.randn(1, 192, 1, 1, device=GPU_TYPE)
        self._parity(fn, (g, x, m), masked_lanes=1)

    @parametrize("name", ["avg_pool", "max_pool", "pad_value"])
    def test_masked_where_fold(self, name):
        # the masked where folds when the body is a load whose `other` is
        # the masked `other` (avg pool taps, a pad's load region): Inductor's
        # shortcut text; a max pool's -inf taps keep one where each
        x = torch.randn(2, 8, 16, 16, device=GPU_TYPE)
        fns = {
            "avg_pool": (lambda x: F.avg_pool2d(x, 3, 1, 1), 0),
            "max_pool": (lambda x: F.max_pool2d(x, 3, 1, 1), 9),
            "pad_value": (lambda x: F.pad(x, (0, 2), value=3.0), 0),
        }
        fn, wheres = fns[name]
        self._parity(fn, (x,), masked_where=wheres)

    def test_static_split_reduction_wrapped_read(self):
        # Inductor's split reduction of a numel its chunk does not divide reads
        # ModularIndexing(C*p0 + p2, 1, numel) under its own mask: opaque
        self._parity(lambda x: x.sum(), (torch.randn(128, 149, 149, device=GPU_TYPE),))

    @parametrize("name", ["pw", "red", "neg", "dyn", "two"])
    def test_gather(self, name):
        # data-dependent reads: the index value goes through CSEProxy
        # (wrap-negative where, device_assert) and the gathered load follows it
        # in the compute section, as TritonKernel spells it
        emb = torch.randn(1000, 96, device=GPU_TYPE)
        pos = torch.randn(64, 96, device=GPU_TYPE)
        ids = torch.randint(0, 1000, (8, 64), device=GPU_TYPE)
        if name == "neg":
            ids = ids - 1000  # negative indices wrap
        fns = {
            "pw": lambda i, e, p: e[i] + p[: i.shape[1]],
            "red": lambda i, e, p: e[i].sum(-1),
            "neg": lambda i, e, p: e[i] * 2,
            "dyn": lambda i, e, p: e[i] + p[: i.shape[1]],
            # two gathers through one index tensor: one indirect op, two symbols
            "two": lambda i, e, p: e[i] + e.flip(0)[i],
        }
        self._parity(fns[name], (ids, emb, pos), dynamic=name == "dyn")

    @parametrize(
        "name",
        [
            "dropout1d",
            "red_epilogue",
            "two_seeds",
            "looped",
            "dyn",
            "randint",
            "randn",
            "odd",
            "tiny",
        ],
    )
    def test_rng(self, name):
        # ops.load_seed is an Op on the seeds buffer (the index lifted to
        # load_seed_offset); rand's stream offset is index-derived and its
        # spelling (rand4x on 1-D tiles, tl.rand otherwise) follows the tile
        # rank recorded on the op; same seeds, so the streams match bitwise
        F = torch.nn.functional
        fns = {
            "dropout1d": lambda x: F.dropout(x, 0.5, training=True),
            "red_epilogue": lambda x: F.dropout(x.softmax(-1), 0.2, training=True),
            "two_seeds": lambda x: F.dropout(x, 0.5) + F.dropout(x, 0.3),
            "looped": lambda x: F.dropout(x, 0.5).sum(-1),
            "dyn": lambda x: F.dropout(x, 0.5, training=True),
            "randint": lambda x: x + torch.randint_like(x, 0, 10),
            "randn": lambda x: x + torch.randn_like(x),
            "odd": lambda x: F.dropout(x, 0.5, training=True),
            "tiny": lambda x: F.dropout(x, 0.5, training=True),
        }
        shapes = {
            "red_epilogue": (64, 512),
            "two_seeds": (64, 512),
            "looped": (64, 16384),
            "odd": (4095,),
            "tiny": (3,),
            "randint": (4096,),
            "randn": (4096,),
        }
        x = torch.randn(*shapes.get(name, (4096,)), device=GPU_TYPE)
        # a looped sum's order follows the autotuned block: close, not bitwise
        with self._replays() as replays:
            self._parity(
                fns[name], (x,), dynamic=name == "dyn", bitwise=name != "looped"
            )

        if name == "dyn":
            # the rand offset's value_expr under a dynamic size: the replay is
            # Inductor's own table, built after the kernel's int32-indexing
            # guard bounded the size (RANGES_SNAPSHOT.md)
            from torch.utils._sympy.value_ranges import ValueRanges

            seen = [
                rs[st.out]
                for prog, rs in replays
                for st in prog.body
                if isinstance(st, loopir.Op) and st.name == "value_expr"
            ]
            self.assertTrue(seen)
            for r in seen:
                self.assertEqual(r, ValueRanges(0, 2147483646))

    def test_rng_dyn_pre_guard_body_prep_is_harmless(self):
        # the ordering RANGES_SNAPSHOT.md found: a body prepared before the
        # kernel's index-dtype guard (the old order: once at the top of
        # plan_kernel, once in Member.from_scheduler_node; two preps, the
        # first's index_expr -> value_expr rewrite clears the body's cached
        # BoundVars, the second builds it again, pre-guard) left the size's
        # unguarded range [0, int_oo] in the member's table. The tree no
        # longer reads that table (ranges() runs in Emitter.source under the
        # guards), so the same early preps change nothing: the kernel is
        # realized and the replay is the guarded range
        from unittest import mock

        from torch._inductor.codegen.simd import SIMDScheduling
        from torch._inductor.schedule_tree import structure
        from torch.utils._sympy.value_ranges import ValueRanges

        orig = structure.Member.from_scheduler_node

        def early(snode):
            SIMDScheduling._prepare_loop_body(snode._body)
            SIMDScheduling._prepare_loop_body(snode._body)
            return orig(snode)

        x = torch.randn(4096, device=GPU_TYPE)
        prep = mock.patch.object(
            structure.Member, "from_scheduler_node", staticmethod(early)
        )
        with prep, self._replays() as replays:
            _, _, _, shadow = self._run(
                lambda x: F.dropout(x, 0.5, training=True), (x,), True, True
            )
        self.assertTrue(shadow and all(s[0] == "tree" for s in shadow), shadow)
        seen = [
            rs[st.out]
            for prog, rs in replays
            for st in prog.body
            if isinstance(st, loopir.Op) and st.name == "value_expr"
        ]
        self.assertTrue(seen)
        for r in seen:
            self.assertEqual(r, ValueRanges(0, 2147483646))

    @parametrize("name", ["persistent", "looped"])
    def test_rng_embedding_layer_norm(self, name):
        # GPT2/Deberta's embedding kernel: dropout(wte[ids] + wpe[pos]) saved
        # for backward, then layer_norm. Persistent: Inductor spells the wpe
        # address two ways (a split range var, an inline modulus) and loads
        # it twice, each with its own policy; so does the tree (Load.spelled).
        # Looped: the dropout output is stored in the first loop and read
        # back in the second with Inductor's barrier.
        H = 768 if name == "persistent" else 1536
        wte, wpe = (
            torch.randn(1000, H, device=GPU_TYPE),
            torch.randn(512, H, device=GPU_TYPE),
        )
        w, b = torch.randn(H, device=GPU_TYPE), torch.randn(H, device=GPU_TYPE)
        ids = torch.randint(0, 1000, (4, 512), device=GPU_TYPE)
        pos = torch.arange(512, device=GPU_TYPE).expand(4, 512)

        def fn(ids, pos, wte, wpe, w, b):
            d = F.dropout(wte[ids] + wpe[pos], 0.1, training=True)
            return d, F.layer_norm(d, (H,), w, b)

        with inductor_config.patch(
            {"triton.persistent_reductions": name == "persistent"}
        ):
            # the dropout output is bitwise; the looped layer_norm's order
            # follows the autotuned block
            self._parity(
                fn,
                (ids, pos, wte, wpe, w, b),
                bitwise=True if name == "persistent" else (0,),
            )

    @parametrize(
        "name",
        [
            "pair",
            "sibling_pw",
            "dyn",
            "two_views",
            "two_views_dyn",
            "two_views_dim0",
            "two_views_dim0_dyn",
        ],
    )
    def test_alias_cat(self, name):
        # cat inputs realized into the concatenated buffer (NonOwningLayout):
        # the kernel writes each through its own out_ptr with the base's
        # strides and no offset (the wrapper's reinterpret_tensor carries
        # it). pair: two single-member alias kernels; sibling_pw: an alias
        # writer fused horizontally with a pointwise sharing its read;
        # two_views: two views of one base fused horizontally decline by name
        a, b = (
            torch.randn(8, 16, 14, 14, device=GPU_TYPE),
            torch.randn(8, 16, 14, 14, device=GPU_TYPE),
        )
        b1 = torch.randn(16, 1, 1, device=GPU_TYPE)

        def pair(a, b, b1):
            return torch.cat([torch.relu(a + b1), F.max_pool2d(b, 3, 1, 1)], 1)

        def sibling_pw(a, b, b1):
            t = a + b1
            return torch.cat([torch.relu(t), F.max_pool2d(b, 3, 1, 1)], 1), t * 2

        def two_views(a, b, b1):
            return torch.cat([F.max_pool2d(b, 3, 1, 1), F.avg_pool2d(b, 3, 1, 1)], 1)

        def two_views_dim0(a, b, b1):
            # two reductions sharing a, realized into the cat along dim 0:
            # the second view's offset is the (symbolic) batch
            return torch.cat([a.sum((1, 2, 3)), (a * 2).sum((1, 2, 3))], 0)

        if name in ("dyn", "two_views_dyn"):
            torch._dynamo.mark_dynamic(b, 0)  # cat needs both inputs' dim 0 dynamic
        fns = {
            "pair": pair,
            "sibling_pw": sibling_pw,
            "dyn": pair,
            # two views of one base in one kernel: allowed once the layouts
            # prove them disjoint (symbolic batch; symbolic offset along the
            # cat dim for dim0_dyn)
            "two_views": two_views,
            "two_views_dyn": two_views,
            "two_views_dim0": two_views_dim0,
            "two_views_dim0_dyn": two_views_dim0,
        }
        wheres = {
            "pair": 9,
            "sibling_pw": 9,
            "dyn": 9,
            "two_views": 9,
            "two_views_dyn": 9,
        }
        # the max pool's -inf taps keep a where each; two_views: max and avg
        # pool load the same window, with one spelling the 9 loads are one set
        merged = 9 if name.startswith("two_views") and "dim0" not in name else 0
        dyn = name.endswith("dyn")
        self._parity(
            fns[name],
            (a, b, b1),
            dynamic=dyn,
            masked_where=wheres.get(name, 0),
            masked_merged=merged,
        )

    @parametrize(
        "name", ["plain", "plain_dyn", "sorter", "sorter_dyn", "red", "red_dyn"]
    )
    def test_bucketize(self, name):
        # ops.bucketize reads its boundaries (and sorter) whole: the
        # scheduler's StarDep, an opaque read with no index in the tree; the
        # op itself goes through TritonKernel.bucketize (in_ptr, size args,
        # the ONE_ELEMENT_PER_THREAD hint). red: the train shape, a bucketize
        # feeding a gather under a reduction
        v = torch.rand(3072, 1, device=GPU_TYPE, dtype=torch.float16)
        seq = torch.linspace(-9, 9, 9999, device=GPU_TYPE, dtype=torch.float16)
        table = torch.randn(10000, 512, device=GPU_TYPE, dtype=torch.float16)

        def logit(p):
            p = p.squeeze(-1).float()
            p = torch.where(p > 0.999999, 0.9999989867210388, p)
            p = torch.where(p < 1e-6, 9.999999974752427e-07, p)
            return torch.log(p / (1 - p)).half()

        def plain(v, seq, table):
            return torch.bucketize(logit(v), seq)

        def sorter(v, seq, table):
            return torch.searchsorted(seq, logit(v), sorter=torch.argsort(seq))

        def red(v, seq, table):
            return (table[torch.bucketize(logit(v), seq)] * 2).sum(-1)

        if name.endswith("dyn"):
            torch._dynamo.mark_dynamic(seq, 0)
        fns = {"plain": plain, "sorter": sorter, "red": red}
        # red: the epilogue's x-only loads take the hint rule (G3-iii)
        self._parity(
            fns[name.split("_")[0]],
            (v, seq, table),
            dynamic=name.endswith("dyn"),
            eviction_by_ir=name.startswith("red"),
        )

    @parametrize("name", ["simple", "chained"])
    def test_mutation_after_reader(self, name):
        # a mutator carries a WeakDep on every prior reader's output (an order
        # between nodes, not a read): its kernel plans; chained: the storage
        # was mutated before, the reader reads it under that mutation's name
        # the mutated tensor is a clone (the fixture runs twice on one input)
        def simple(x, y):
            x = x.clone()
            a = x + 1
            x.copy_(y * 2)
            return a, x

        def chained(x, y):
            x = x.clone()
            x.add_(1)
            a = x * 2
            x.copy_(y)
            return a, x

        fns = {"simple": simple, "chained": chained}
        self._parity(
            fns[name],
            (torch.randn(4096, device=GPU_TYPE), torch.randn(4096, device=GPU_TYPE)),
        )

    def test_copy_through_view_then_read(self):
        # a copy_ through an as_strided view of a buffer made in the graph,
        # fused with a later reader of that buffer under its old name: the
        # scheduler renames the read to the mutating buffer (the new value),
        # which the kernel serves from its store cache
        def fn(a, b, c):
            t = a + 1
            t.as_strided(t.shape, t.stride()).copy_(c * 2)
            return b * c + t * 1.0

        args = tuple(torch.randn(4096, device=GPU_TYPE) for _ in range(3))
        self._parity(fn, args)

    def test_read_after_fallback_mutation(self):
        # a boolean-mask index_put_ takes Inductor's fallback (its output is a
        # MutationOutput with no layout); the reader after it reads the
        # storage under that name (the scheduler's rename) and its Param is
        # described by the storage's real buffer
        def fn(x, m, v):
            t = x + 1
            t.index_put_((m,), v)
            return t * 2

        x = torch.randn(4096, device=GPU_TYPE)
        m = torch.rand(4096, device=GPU_TYPE) > 0.5
        v = torch.randn(int(m.sum()), device=GPU_TYPE)
        self._parity(fn, (x, m, v))

    @parametrize("name", ["static", "dyn"])
    def test_unfold_atomic(self, name):
        # index_put(accumulate) at unfold(iota) indices: Inductor folds the
        # index into the affine, non-injective x0 // 3 + x0 % 3 under
        # tl.atomic_add; two terms at one stride make the write opaque (no
        # splits), the member keeps its structure from its range
        n, w = 1365, 3

        def fn(a, c, base):
            m = base.shape[0]
            vals = (a[:, None] * c[None, :]).view(-1)
            idx = torch.arange(m, device=a.device, dtype=torch.int32)
            idx = idx.unfold(0, w, 1).clone().view(-1)
            return torch.index_put(base, [idx], vals, accumulate=True)

        args = (
            torch.randn(n - w + 1, device=GPU_TYPE),
            torch.randn(w, device=GPU_TYPE),
            torch.zeros(n, device=GPU_TYPE),
        )
        if name == "dyn":
            torch._dynamo.mark_dynamic(args[2], 0)
        # dyn: the size arguments are named at first spelling, which the
        # emitter's layout orders differently from Inductor's sections
        self._parity(fn, args, dynamic=name == "dyn", permuted_sizes=name == "dyn")

    def test_masked_dense_broadcast_no_tail(self):
        # inception's cat kernel: under the cat-branch predicate a per-column
        # load whose value misses the y grid dim is loaded on the dense tile
        # (the pointer broadcast, as Inductor's need_dense) although the y
        # tree has no tail: Inductor's text
        a, b = (
            torch.randn(1024, 384, device=GPU_TYPE),
            torch.randn(1024, 384, device=GPU_TYPE),
        )
        s1, s2 = torch.randn(384, device=GPU_TYPE), torch.randn(384, device=GPU_TYPE)
        fn = lambda a, b, s1, s2: torch.cat([a * s1, b * s2], 1).t().contiguous()  # noqa: E731
        self._parity(fn, (a, b, s1, s2))

    def test_masked_reduction_invariant_row_broadcast(self):
        # ghostnet's cat + mean kernel: inside the reduction, a per-channel
        # load under the cat-branch predicate is reduction-invariant, so
        # Inductor keeps its row shape, spelled tl.broadcast_to(x0, [XBLOCK, 1])
        # (_reduction_invariant_indexing_shape); the tree writes no broadcast
        N, C, H = 8, 32, 28
        a = torch.randn(N, C, H, H, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(N, C, H, H, device=GPU_TYPE, dtype=torch.bfloat16)
        m1, s1, m2, s2 = (torch.randn(C, 1, 1, device=GPU_TYPE) for _ in range(4))

        def fn(a, b, m1, s1, m2, s2):
            t = torch.cat(
                [torch.relu((a.float() - m1) * s1), torch.relu((b.float() - m2) * s2)],
                1,
            )
            t = t.to(torch.bfloat16)
            return t, t.float().mean((2, 3))

        self._parity(fn, (a, b, m1, s1, m2, s2), masked_lanes=4)

    def test_store_dense_broadcast_single_row(self):
        # GPT2's loss kernel (xnumel 1): a store inside the reduction whose
        # address spans only r sees every tree (TritonKernel.inside_reduction)
        # and is broadcast to the dense tile, although its value is one row
        x, t = torch.randn(1, 8, device=GPU_TYPE), torch.tensor([3], device=GPU_TYPE)
        fn = lambda x, t: (F.nll_loss(F.log_softmax(x, -1), t), F.log_softmax(x, -1))  # noqa: E731
        self._parity(fn, (x, t))

    @parametrize(
        "name",
        [
            "index_add",
            "index_put",
            "two_dims",
            "two_dims_acc",
            "masked_acc",
            "maxpool_bwd",
            "dyn",
        ],
    )
    def test_scatter(self, name):
        # a write through a gathered address (ir.Scatter): a plain tl.store or
        # tl.atomic_add(..., sem='relaxed') at the data-dependent address under
        # the dense mask, after Inductor's device asserts; the init (zeros) is
        # its own kernel. Exact where the indices are unique, close under
        # atomics with duplicates (arrival order)
        x = torch.randn(64, 512, device=GPU_TYPE)
        perm = torch.randperm(1024, device=GPU_TYPE)[:64]
        dup = torch.randint(0, 1024, (64,), device=GPU_TYPE)
        v = torch.randn(64, device=GPU_TYPE)
        ii, jj = (
            torch.randint(0, 1024, (64,), device=GPU_TYPE),
            torch.randint(0, 512, (64,), device=GPU_TYPE),
        )
        vals = torch.randn(256, 64, device=GPU_TYPE)
        idx = torch.randint(0, 1000, (256,), device=GPU_TYPE)
        mask = torch.rand(256, device=GPU_TYPE) > 0.3
        img, g = (
            torch.randn(4, 8, 32, 32, device=GPU_TYPE),
            torch.randn(4, 8, 16, 16, device=GPU_TYPE),
        )

        def zeros(*shape):
            return torch.zeros(*shape, device=GPU_TYPE)

        def maxpool_bwd(img, g):
            _, ind = F.max_pool2d(img, 3, 2, 1, return_indices=True)
            return torch.ops.aten.max_pool2d_with_indices_backward(
                g, img, [3, 3], [2, 2], [1, 1], [1, 1], False, ind
            )

        cases = {
            "index_add": (
                lambda x, i: zeros(1024, 512).index_add_(0, i, x.softmax(-1)),
                (x, dup),
                False,
            ),
            "index_put": (
                lambda x, i: zeros(1024, 512).index_put_((i,), x * 2),
                (x, perm),
                True,
            ),
            "two_dims": (
                lambda v, i, j: zeros(1024, 512).index_put_((i, j), v),
                (v, ii, jj),
                False,
            ),
            "two_dims_acc": (
                lambda v, i, j: zeros(1024, 512).index_put_((i, j), v, accumulate=True),
                (v, ii, jj),
                False,
            ),
            "masked_acc": (
                lambda vals, i, m: torch.ops.aten._unsafe_masked_index_put_accumulate(
                    zeros(1000, 64), m[:, None], [i, None], vals * 2
                ),
                (vals, idx, mask),
                False,
            ),
            "maxpool_bwd": (maxpool_bwd, (img, g), False),
            "dyn": (
                lambda x, i: zeros(1024, 512).index_put_((i,), x * 2),
                (x, perm),
                True,
            ),
        }
        fn, args, exact = cases[name]
        wheres = 8 if name == "maxpool_bwd" else 0
        self._parity(
            fn, args, dynamic=name == "dyn", bitwise=exact, masked_where=wheres
        )

    def test_bert_layer_norm_std(self):
        # BERT_pytorch's manual LayerNorm: x.mean() and x.std() (its own mean
        # inside) reduce x twice; Inductor's reduction cache misses on the
        # second node's re-broadcast operand and emits three tl.sum, the
        # tree's record-time CSE two: the counted rule merged_duplicate_reduction
        # (num_reduction counts the calls on both sides and agrees)
        x = torch.randn(2048, 768, device=GPU_TYPE)
        a, b = torch.randn(768, device=GPU_TYPE), torch.randn(768, device=GPU_TYPE)

        def fn(x, a, b):
            mean = x.mean(-1, keepdim=True)
            std = x.std(-1, keepdim=True)
            return a * (x - mean) / (std + 1e-6) + b

        self._parity(fn, (x, a, b), allowed=("merged_duplicate_reduction",))

    def test_embedding_layer_norm_infer(self):
        # hf inference embedding kernels: wte[ids] is gathered by the mean,
        # var and normalize members; one indirect symbol per index value keeps
        # the gather and the welford behind it CSE'd (num_reduction 4, not 6)
        wte, wpe = (
            torch.randn(1000, 768, device=GPU_TYPE),
            torch.randn(512, 768, device=GPU_TYPE),
        )
        w, b = torch.randn(768, device=GPU_TYPE), torch.randn(768, device=GPU_TYPE)
        ids = torch.randint(0, 1000, (4, 512), device=GPU_TYPE)

        def fn(ids, wte, wpe, w, b):
            return F.layer_norm(wte[ids] + wpe[: ids.shape[1]][None], (768,), w, b)

        self._parity(fn, (ids, wte, wpe, w, b))

    @parametrize(
        "name",
        [
            "epilogue_root_member",
            "welford_then_pointwise",
            "pointwise_then_welford",
            "reload_twice",
        ],
    )
    def test_section_order(self, name):
        # TritonKernel flushes loads / compute / stores per node-schedule
        # section and writes a loop section's hoisted loads and accumulator
        # inits to the body at encounter time: the tree's Loop.preamble, in
        # record order, emitted after the preceding segment's own statements.
        # epilogue_root_member: a root pointwise (x-only loads) between the
        # var_mean loop and the normalize loop; welford/pointwise: the order
        # of the accumulator inits and an x-only hoisted load within one loop
        # section; reload_twice: two members read back a stored buffer in the
        # second loop, a barrier ahead of each tl.load
        H = 6144
        x, res = (
            torch.randn(512, H, device=GPU_TYPE),
            torch.randn(512, H, device=GPU_TYPE),
        )
        w, b = torch.randn(H, device=GPU_TYPE), torch.randn(H, device=GPU_TYPE)
        c, d = torch.randn(512, device=GPU_TYPE), torch.randn(512, device=GPU_TYPE)

        def epilogue_root_member(x, res, w, b, c, d):
            v = x.var(-1, keepdim=True, unbiased=False)
            out = (x - x.mean(-1, keepdim=True)) * torch.rsqrt(v + 1e-5) * w + b
            return out, v.squeeze(-1) * c + d

        def welford_then_pointwise(x, res, w, b, c, d):
            v = x.var(-1, keepdim=True, unbiased=False)
            y = x * c[:, None]
            return v, y

        def pointwise_then_welford(x, res, w, b, c, d):
            y = x * c[:, None]
            v = x.var(-1, keepdim=True, unbiased=False)
            return y, v

        def reload_twice(x, res, w, b, c, d):
            h = x + res
            return h, F.layer_norm(h, (H,), w, b), h * 2

        fns = {
            "epilogue_root_member": epilogue_root_member,
            "welford_then_pointwise": welford_then_pointwise,
            "pointwise_then_welford": pointwise_then_welford,
            "reload_twice": reload_twice,
        }
        # epilogue_root_member: the root pointwise's x-only loads take the
        # hint rule after the reduction (G3-iii)
        self._parity(
            fns[name],
            (x, res, w, b, c, d),
            eviction_by_ir=name == "epilogue_root_member",
        )

    @parametrize(
        "name",
        [
            "pad_cat_bf16",
            "slice_of_producer",
            "two_other_paths",
            "unspec_scalar",
            "nested_pads",
            "const_index_under_pred",
            "recompute_inside",
        ],
    )
    def test_masked_need_where(self, name):
        # TritonKernel.masked returns the load with `other` only when the
        # body's output is a raw load of a buffer not produced in the kernel
        # (and not an unspec scalar); an upcast load or a read of an
        # in-kernel producer gets tl.where(mask, value, tl.full(...)) with the
        # inner loads on their default `other`
        a = torch.randn(4, 16, 14, 14, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(4, 16, 16, 14, device=GPU_TYPE, dtype=torch.bfloat16)
        x, y = (
            torch.randn(64, 512, device=GPU_TYPE),
            torch.randn(64, 512, device=GPU_TYPE),
        )
        s = torch.tensor(1.5)  # a 0-d CPU scalar: an unspec arg

        def pad_cat_bf16(a, b):
            return (
                torch.cat([F.pad(a, (0, 0, 1, 1)), b], 1)
                .permute(0, 2, 3, 1)
                .contiguous()
            )

        def slice_of_producer(x, y):
            h = x * y
            return h, torch.cat([h[:, :1], h[:, :-1]], 1)

        def two_other_paths(x, y):
            # the same address under the same predicate: a raw load (other 3.0)
            # and an upcast load (where path, inner load on the default other)
            return F.pad(x, (0, 2), value=3.0), F.pad(
                x.to(torch.bfloat16).float(), (0, 2), value=3.0
            )

        def unspec_scalar(x, s):
            return F.pad(x * s, (0, 2), value=2.0) + 1

        def nested_pads(x):
            # two levels of ops.masked (pyhpc's shape): the inner body's bounds
            # test is recomputed under the outer predicate (TritonKernel's CSE
            # is keyed by the mask) and the conjunction is (mask, prior)
            return F.pad(F.pad(x, (2, 0))[:, 1:], (0, 3))

        def const_index_under_pred(x, w):
            # a constant-index load inside a masked body takes the predicate
            # as its only mask: tl.where(pred, broadcast, 0) after the load
            return F.pad(x * w[25], (0, 2))

        def recompute_inside(x):
            # x + 1 at the root and again inside the masked body: no CSE hit
            # across the predicate, Inductor recomputes it under the mask
            y = x + 1
            return torch.where(x > 0, y, F.pad(y, (0, 2))[:, :-2])

        cases = {
            "pad_cat_bf16": (pad_cat_bf16, (a, b)),
            "slice_of_producer": (slice_of_producer, (x, y)),
            "two_other_paths": (two_other_paths, (x, y)),
            "unspec_scalar": (unspec_scalar, (x, s)),
            "nested_pads": (nested_pads, (x,)),
            "const_index_under_pred": (const_index_under_pred, (x, y[0])),
            "recompute_inside": (recompute_inside, (x,)),
        }
        fn, args = cases[name]
        # Inductor's where path wraps a load the identity folds: one fewer
        wheres = {"pad_cat_bf16": -1, "nested_pads": -1}
        self._parity(fn, args, masked_where=wheres.get(name, 0))

    def test_gather_under_cat_predicate_is_dense(self):
        # pytorch_unet's cat of a channels-last input with a gathered
        # upsample branch, two output layouts (a y/x kernel over channels and
        # pixels): the gather's own index spans y only, so TritonKernel
        # broadcasts it to the dense tile under the cat's predicate with every
        # tree's mask; the tree's loads keep their own lanes
        cl = torch.channels_last
        a = torch.randn(1, 64, 20, 31, device=GPU_TYPE, dtype=torch.bfloat16).to(
            memory_format=cl
        )
        b = torch.randn(1, 64, 10, 15, device=GPU_TYPE).to(memory_format=cl)
        c = torch.randn(1, 64, 20, 30, device=GPU_TYPE).to(memory_format=cl)
        i0 = torch.randint(0, 10, (20, 1), device=GPU_TYPE)
        i1 = torch.randint(0, 15, (30,), device=GPU_TYPE)

        def fn(a, b, c, i0, i1):
            y = torch.cat([a.float(), F.pad(c + b[:, :, i0, i1], (0, 1))], 1)
            y = y.to(torch.bfloat16)
            return y.contiguous(), y

        self._parity(fn, (a, b, c, i0, i1), masked_lanes=3)

    def test_outside_store_value_kept_across_loop_close(self):
        # LOOP_CLOSE_CSE.md's keep direction: `m * c` is a store's value
        # outside the reduction (TritonKernel.store's outside_loop_vars), so
        # Inductor keeps its CSE entry across the second loop and the last
        # node's `m * c + v` hits it: one mul line. The epilogue's load of c
        # takes the hint rule (evict_last: broadcast against the kernel's
        # trees), where Inductor's outside node writes none
        def fn(x, c):
            m = x.mean(-1, keepdim=True)
            y1 = m * c
            v = ((x - m) ** 2).mean(-1, keepdim=True)
            return y1, m * c + v

        x = torch.randn(512, 2048, device=GPU_TYPE)
        c = torch.randn(512, 1, device=GPU_TYPE)
        self._parity(fn, (x, c), eviction_by_ir=True)

    def test_gather_bounds_check_hoisted(self):
        # Blenderbot's position embedding under a symbolic row count: the row
        # index is a plain index_expr, so IndexPropagation leaves
        # check_bounds(x0, ks0) in both LayerNorm nodes; TritonKernel hoists
        # the loop-invariant assert ahead of each node's reduction loop (two
        # asserts, its CSE invalidated by the loop), the tree records the Op
        # once ahead of the first loop and writes it once: respelled_assert
        tok = torch.randn(4, 128, 2560, device=GPU_TYPE, dtype=torch.bfloat16)
        pos_table = torch.randn(130, 2560, device=GPU_TYPE, dtype=torch.bfloat16)
        w = torch.randn(2560, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(2560, device=GPU_TYPE, dtype=torch.bfloat16)
        torch._dynamo.mark_dynamic(pos_table, 0)

        def fn(tok, pos_table, w, b):
            pos = pos_table[torch.arange(128, device=tok.device)]
            return F.layer_norm((tok + pos).float(), (2560,), w.float(), b.float())

        self._parity(fn, (tok, pos_table, w, b), allowed=("respelled_assert",))

        def checks(stmts):
            return [
                s
                for s in stmts
                if isinstance(s, loopir.Op) and s.name == "check_bounds"
            ]

        hoisted, inside = [], []
        for prog in self._programs:
            hoisted += checks(prog.body)
            for s in prog.body:
                if isinstance(s, loopir.Loop):
                    inside += checks(s.body)
        self.assertEqual(len(hoisted), 1, "one check_bounds, ahead of the loops")
        self.assertEqual(inside, [], "a loop-invariant check left inside the loop")

    # Size arguments are named in record order (Emitter.name_sizes): three
    # shapes where the Emitter spells statements in another order than the
    # bodies recorded them, each with two symbolic sizes so the order shows
    # in the def line (`ks0, ks1`) and the wrapper call; _parity compares both

    def _two_sizes(self, codes):
        self.assertRegex("\n".join(codes), r"def triton_\w+\(.*\bks0, ks1\b")

    def test_size_args_gptneo_hoisted_check_after_gather(self):
        # GPTNeo infer: the token gather's bounds assert (in the loop) names
        # the vocab rows first, the hoisted position check the table rows
        # second
        ids = torch.randint(0, 1000, (4, 128), device=GPU_TYPE)
        wte = torch.randn(1000, 2560, device=GPU_TYPE, dtype=torch.bfloat16)
        wpe = torch.randn(130, 2560, device=GPU_TYPE, dtype=torch.bfloat16)
        w = torch.randn(2560, device=GPU_TYPE)
        b = torch.randn(2560, device=GPU_TYPE)
        torch._dynamo.mark_dynamic(wte, 0)
        torch._dynamo.mark_dynamic(wpe, 0)

        def fn(ids, wte, wpe, w, b):
            pos = wpe[torch.arange(128, device=ids.device)]
            return F.layer_norm((wte[ids] + pos).float(), (2560,), w, b)

        _, codes = self._parity(
            fn, (ids, wte, wpe, w, b), ("respelled_assert",), permuted_sizes=True
        )
        self._two_sizes(codes)

    def test_size_args_hoisted_load_after_loop_load(self):
        # a loop-invariant load with a symbolic stride (bias[:, :1] of a
        # [rows, k] table) recorded after the row's load, whose symbolic row
        # length is a stride: the tree hoists the bias load ahead of the loop
        # and still names its size second
        x = torch.randn(64, 4096, device=GPU_TYPE)
        bias = torch.randn(64, 48, device=GPU_TYPE)
        torch._dynamo.mark_dynamic(x, 1)
        torch._dynamo.mark_dynamic(bias, 1)

        def fn(x, bias):
            y = x + bias[:, :1]
            return y - y.mean(-1, keepdim=True)

        _, codes = self._parity(fn, (x, bias), permuted_sizes=True)
        self._two_sizes(codes)

    def test_size_args_entry_named_at_first_use(self):
        # a grid entry with a symbolic divisor (x0 = xindex % ks) is defined
        # up front by the tree but named by Inductor at the first address
        # using it; the first load here is reduction-only with a symbolic
        # stride, so that stride is ks0 (the per-batch scale keeps the two
        # grid dims apart: x1 = xindex // ks1)
        x = torch.randn(6, 10, 512, device=GPU_TYPE)
        w = torch.randn(512, 24, device=GPU_TYPE)
        c = torch.randn(6, device=GPU_TYPE)
        torch._dynamo.mark_dynamic(x, 1)
        torch._dynamo.mark_dynamic(w, 1)

        def fn(x, w, c):
            return (w[:, 0] * x * c[:, None, None]).sum(-1)

        _, codes = self._parity(fn, (x, w, c))
        self._two_sizes(codes)

    # `any` reductions (ANY_REDUCTION.md): an or-reduce over bool. Persistent
    # kernels need nothing beyond the rtype; a looped one casts its bool
    # accumulator to int8 ahead of the final reduce (TritonKernel.reduction's
    # src_dtype == torch.bool branch), the result var typed bool

    def _kernel_names(self, codes):
        return re.findall(r"def (triton_\w+)\(", "\n".join(codes))

    def test_any_safe_softmax_persistent(self):
        # the corpus's 48 kernels: aten._safe_softmax's decomposition
        # (Dynamo skips the op itself) with `all` as `~any(~x)`, the way the
        # corpus kernels spell it (any / eq / logical_not / where / full
        # beside prepare_softmax_online), in one persistent kernel
        def fn(x):
            out = torch.softmax(x, -1)
            live = (x == float("-inf")).logical_not().any(-1, keepdim=True)
            return torch.where(live.logical_not(), torch.zeros_like(out), out)

        for dynamic in (False, True):
            x = torch.randn(8, 12, 64, 512, device=GPU_TYPE)
            x[0, 0, 0] = float("-inf")
            x[1, 1, 1, ::2] = float("-inf")
            _, codes = self._parity(fn, (x,), dynamic=dynamic)
            names = self._kernel_names(codes)
            self.assertTrue(
                any("any" in n and "prepare_softmax_online" in n for n in names), names
            )

    def test_any_looped(self):
        def fn(x):
            return (x > 0).any(-1)

        self._parity(fn, (torch.randn(64, 8192, device=GPU_TYPE),))
        x = torch.randn(32, 2048, device=GPU_TYPE, dtype=torch.bfloat16)
        self._parity(fn, (x,))

    def test_any_and_sum_split(self):
        # two lowering-split reductions over one input: the tree keeps
        # Inductor's three kernels (its own re-split declines `any`)
        def fn(x):
            return (x > 0).any(-1), x.sum(-1)

        _, codes = self._parity(fn, (torch.randn(2, 1 << 20, device=GPU_TYPE),))
        self.assertEqual(len(self._kernel_names(codes)), 3, self._kernel_names(codes))

    def test_bool_amin_looped(self):
        # amin over bool decomposes to `any`; the `== 0` epilogue reads the
        # reduce var, which must be typed bool (no stray `(v != 0)`)
        def fn(x):
            return (x > 0).amin(-1)

        self._parity(fn, (torch.randn(64, 8192, device=GPU_TYPE),))

    def test_scan_pos_ids_corpus(self):
        # DistillGPT2 infer #000 op8 (triton_per_fused_cumsum_ne_slice_sub):
        # a persistent cumsum over int64, one node; static and dynamic as
        # the corpus class is
        def fn(ids):
            return torch.cumsum((ids[:, 1:] - ids[:, :-1]).ne(1), 1)

        for dynamic in (False, True):
            ids = torch.randint(0, 50257, (32, 513), device=GPU_TYPE)
            _, codes = self._parity(fn, (ids,), dynamic=dynamic, bitwise=True)
            names = self._kernel_names(codes)
            self.assertTrue(any("cumsum" in n for n in names), names)

    def test_scan_pos_ids_fused_epilogue(self):
        # the HF pattern: cumsum(ne(ids, pad)) - 1, the scan and its
        # pointwise consumer in one persistent kernel (the consumer reads the
        # scan's full output at its own lane, in place)
        def fn(ids):
            return torch.cumsum(ids.ne(0), 1) - 1

        ids = torch.randint(0, 5, (8, 1024), device=GPU_TYPE)
        _, codes = self._parity(fn, (ids,), bitwise=True)
        self.assertEqual(len(self._kernel_names(codes)), 1)

    def test_scan_persistent_dtypes(self):
        # fp32 and bf16 (computed and scanned in fp32, the store converts),
        # and cumprod (the second named combine, `prod`)
        self._parity(
            lambda x: x.cumsum(-1),
            (torch.randn(64, 1024, device=GPU_TYPE),),
            bitwise=True,
        )
        x = torch.randn(64, 1024, device=GPU_TYPE, dtype=torch.bfloat16)
        self._parity(lambda x: x.cumsum(-1), (x,), bitwise=True)
        self._parity(
            lambda x: x.cumprod(-1),
            (torch.randn(64, 1024, device=GPU_TYPE),),
            bitwise=True,
        )

    def test_scan_broadcast_operand(self):
        # the scanned value is [XBLOCK, 1] before TritonKernel.scan's
        # broadcast: the operand spans a subset of the result's dims
        def fn(x):
            return x[:, None].expand(64, 512).cumsum(1)

        self._parity(fn, (torch.randn(64, device=GPU_TYPE),), bitwise=True)

    def test_scan_two_in_one_kernel(self):
        # helpers are named per kernel in call order and deduped on text:
        # cumsum + cumprod -> _triton_helper_fn_add0 and _mul1; two cumsums
        # -> one _add0
        x = torch.randn(64, 1024, device=GPU_TYPE)
        _, codes = self._parity(
            lambda x: (x.cumsum(-1), x.cumprod(-1)), (x,), bitwise=True
        )
        src = "\n".join(codes)
        self.assertIn("_triton_helper_fn_add0", src)
        self.assertIn("_triton_helper_fn_mul1", src)
        _, codes = self._parity(
            lambda x: (x.cumsum(-1), (x * 2).cumsum(-1)), (x,), bitwise=True
        )
        src = "\n".join(codes)
        self.assertIn("_triton_helper_fn_add0", src)
        self.assertNotIn("_triton_helper_fn_add1", src)

    @parametrize(
        "name", ["large", "int64_row", "cumprod", "bf16", "epilogue", "dyn", "with_sum"]
    )
    def test_scan_looped(self, name):
        # Inductor's running-total carry across the reduction loop
        # (TritonKernel.scan, non-persistent): the block's partial scan, its
        # last lane, the carry's combine and the first-step select, with the
        # carry init nan / 0; with_sum: a looped reduction's Fold carry and
        # the scan's where-yield carry in one kernel
        x = torch.randn(64, 8192, device=GPU_TYPE)
        fns = {
            "large": (lambda t: t.cumsum(-1), (x,), True),
            "int64_row": (
                lambda t: t.cumsum(0),
                (torch.randint(0, 3, (2048,), device=GPU_TYPE, dtype=torch.int64),),
                True,
            ),
            "cumprod": (
                lambda t: t.cumprod(-1),
                (torch.rand(64, 8192, device=GPU_TYPE) + 0.5,),
                True,
            ),
            "bf16": (lambda t: t.cumsum(-1), (x.bfloat16(),), True),
            "epilogue": (lambda t: t.cumsum(-1) - 1, (x,), True),
            "dyn": (lambda t: t.cumsum(-1), (x,), True),
            "with_sum": (lambda t: (t.cumsum(-1), t.sum(-1)), (x,), (0,)),
        }
        fn, args, bitwise = fns[name]
        self._parity(
            fn, args, dynamic=(1,) if name == "dyn" else False, bitwise=bitwise
        )

    def _combo_src(self, codes):
        """The combo kernel's source (the one whose meta has a combo grid) in a
        wrapper code list."""
        for code in codes:
            for m in re.finditer(
                r"(triton_\w+) = async_compile\.triton\('\1', \'\'\'(.*?)\'\'\'",
                code,
                re.DOTALL,
            ):
                if "combo_grid_meta" in m.group(2):
                    return m.group(2)
        self.fail("no combo kernel in the generated code")

    @parametrize(
        "name",
        [
            "cat_1d",
            "cat_2d_shared",
            "cat_2d_four",
            "cat_2d_mixed",
            "foreach_add",
            "foreach_add_2d",
            "foreach_add_inplace",
            "foreach_dyn",
        ],
    )
    def test_combo(self, name):
        # ComboKernel stage 1 (COMBO_KERNELS.md): Inductor's ComboKernel keeps
        # the partition, dispatch, heuristics, meta and launch; the tree plans
        # each sub-kernel on the combo's shared args and the assembler takes
        # the bodies. The three captured forms: unaligned cat columns keep
        # per-branch bodies (cat_1d), aligned 2-D slices with constant masks
        # share one body (cat_2d_shared), and four aligned identical
        # sub-kernels stay per-branch because the trace's name sort puts x10
        # before x9 (cat_2d_four); plus mixed numels, _foreach ops (a y tree,
        # a mutation, dynamic shapes).
        dev = GPU_TYPE
        v = lambda *shape: torch.randn(*shape, device=dev)  # noqa: E731
        fns = {
            "cat_1d": (
                lambda a, b, c: torch.cat(
                    [a.unsqueeze(1), b.unsqueeze(1), c.unsqueeze(1)], 1
                ),
                (v(2048), v(2048), v(2048)),
            ),
            "cat_2d_shared": (
                lambda a, b, c: torch.cat([a, b, c], 1),
                (v(64, 128), v(64, 128), v(64, 128)),
            ),
            "cat_2d_four": (
                lambda a, b, c, d: torch.cat([a, b, c, d], 1),
                (v(64, 128), v(64, 128), v(64, 128), v(64, 128)),
            ),
            "cat_2d_mixed": (
                lambda a, b, c: torch.cat([a, b, c], 1),
                (v(64, 128), v(64, 256), v(64, 128)),
            ),
            "foreach_add": (
                lambda a, b, c, d: torch._foreach_add([a, b], [c, d]),
                (v(2048), v(4096), v(2048), v(4096)),
            ),
            "foreach_add_2d": (
                lambda a, b, c, d: torch._foreach_add([a, b], [c.t(), d.t()]),
                (v(64, 96), v(64, 96), v(96, 64), v(96, 64)),
            ),
            "foreach_add_inplace": (
                lambda a, b, c, d: torch._foreach_add_([a, b], [c, d]),
                (v(2048), v(2048), v(2048), v(2048)),
            ),
            "foreach_dyn": (
                lambda a, b, c, d: torch._foreach_add([a, b], [c, d]),
                (v(2048), v(4096), v(2048), v(4096)),
            ),
        }
        fn, args = fns[name]
        if name == "foreach_dyn":
            # both operands of the first add: one dynamic input alone would
            # be specialized to the other's static size
            torch._dynamo.mark_dynamic(args[0], 0)
            torch._dynamo.mark_dynamic(args[2], 0)
        # a cat of few inputs is Inductor's pointwise cat (one kernel); the
        # internal shape is ConcatKernel's copy-ins of graph inputs, which it
        # registers as a foreach list
        patches = (
            {"max_pointwise_cat_inputs": 0, "max_complex_pointwise_cat_inputs": 0}
            if name.startswith("cat_")
            else {}
        )
        with inductor_config.patch(patches):
            codes0, codes1 = self._parity(fn, args, bitwise=True)
        # _parity classified the texts; the form each side took is asserted
        # on both, so a form the tree missed cannot pass as a rename
        if name == "cat_2d_four":
            # Inductor's entry lines come in name-sorted first-use order, x10
            # ahead of x9 in sub-kernel 3 (the tree's come in slot order, a
            # rename the classifier canonicalizes as for every 2-D kernel);
            # the trace's name sort is what keeps the four bodies per-branch
            src0 = self._combo_src(codes0)
            self.assertLess(src0.index("x10 = "), src0.index("x9 = "))
        for src in (self._combo_src(codes0), self._combo_src(codes1)):
            self.assertIn("'grid_type': 'SequentialComboKernelGrid'", src)
            if name in ("cat_2d_shared", "foreach_add_inplace"):
                self.assertIn("foreach_arg0 = in_ptr0", src)
                self.assertGreaterEqual(
                    len(re.findall(r"foreach_arg0 = in_ptr\d", src)), 3
                )
            else:
                self.assertNotIn("foreach_arg", src)  # per-branch bodies
            if name == "cat_2d_mixed":
                self.assertIn("tl.full([XBLOCK], True, tl.int1)", src)
            elif name == "foreach_add_2d":
                self.assertIn("YBLOCK: tl.constexpr", src)
            elif name == "foreach_dyn":
                self.assertIn("xnumel_0", src)

    @parametrize("name", ["autotune", "mixed_sizes", "per_subkernel_blocks"])
    def test_combo_kernels_config(self, name):
        # the combo_kernels=True population: autotune (the pointwise
        # decorator with block arguments) and a custom partition with mixed
        # sizes are taken, the text being ComboKernel's; per-subkernel blocks
        # change the body (pid_cache, XBLOCK_k, noinline) and are declined
        patches = {"combo_kernels": True, "benchmark_combo_kernel": False}
        if name == "autotune":
            patches["combo_kernels_autotune"] = 2
        elif name == "mixed_sizes":
            patches["combo_kernel_allow_mixed_sizes"] = 2
        else:
            patches["combo_kernel_per_subkernel_blocks"] = True
        a, b = torch.randn(2048, device=GPU_TYPE), torch.randn(4096, device=GPU_TYPE)
        with inductor_config.patch(patches):
            if name == "per_subkernel_blocks":
                self._parity(
                    lambda a, b: (a.sin(), b.cos()),
                    (a, b),
                    expect_fallback="per-subkernel blocks",
                )
                return
            codes0, codes1 = self._parity(
                lambda a, b: (a.sin(), b.cos()), (a, b), bitwise=True
            )
        for src in (self._combo_src(codes0), self._combo_src(codes1)):
            # combo_kernels nodes autotune (combo_kernels_autotune > 0): the
            # pointwise decorator with block arguments, not foreach
            self.assertIn("@triton_heuristics.pointwise(", src)
            self.assertIn("XBLOCK : tl.constexpr", src)

    def test_scan_declines_by_name(self):
        # a split scan is another kernel type; a combine that is no table
        # rtype (cummax's ties-right argmax, logcumsumexp's helper) is named
        codes, _ = self._parity(
            lambda x: x.cumsum(-1),
            (torch.randn(4, 1 << 20, device=GPU_TYPE),),
            expect_fallback="TritonSplitScanKernel",
        )
        names = self._kernel_names(codes)
        self.assertTrue(any(n.startswith("triton_spl_") for n in names), names)
        self._parity(
            lambda x: torch.cummax(x, -1),
            (torch.randn(64, 1024, device=GPU_TYPE),),
            expect_fallback="ops.scan combine",
        )
        self._parity(
            lambda x: torch.logcumsumexp(x, -1),
            (torch.randn(64, 1024, device=GPU_TYPE),),
            expect_fallback="ops.scan combine",
        )

    def test_sort_argsort_rand(self):
        # demucs train #000: argsort of rand(4, 4) along dim 0 (load_seed,
        # rand, sort_with_index with rnumel since R0_BLOCK 4 < warp size,
        # the int16 -> int64 index epilogue)
        def fn(n):
            return torch.argsort(torch.rand(n, n, device=GPU_TYPE), dim=0)

        _, codes = self._parity(fn, (4,), bitwise=True)
        self.assertTrue(any("sort" in n for n in self._kernel_names(codes)))

    def test_sort_values_and_indices(self):
        self._parity(
            lambda x: torch.sort(x, -1),
            (torch.randn(32, 256, device=GPU_TYPE),),
            bitwise=True,
        )

    def _rotary(self, gathered):
        B, S, D, R = 16, 128, 256, 64

        def rot(x):
            x1, x2 = x[..., ::2], x[..., 1::2]
            return torch.stack((-x2, x1), -1).flatten(-2)

        def fn(q, k, sincos, pos):
            sc = sincos[pos] if gathered else sincos
            sin = sc[:, : R // 2].repeat_interleave(2, -1)[None]
            cos = sc[:, R // 2 :].repeat_interleave(2, -1)[None]

            def apply(x):
                xr, xp = x[..., :R], x[..., R:]
                return torch.cat([xr * cos + rot(xr) * sin, xp], -1)

            rq, rk = apply(q), apply(k)
            t = lambda x: x.permute(1, 0, 2).contiguous()  # noqa: E731
            return t(rq), t(rk), rq, rk

        q = torch.randn(B, S, D, device=GPU_TYPE, dtype=torch.bfloat16)
        k = torch.randn(B, S, D, device=GPU_TYPE, dtype=torch.bfloat16)
        sincos = torch.randn(S, R, device=GPU_TYPE, dtype=torch.bfloat16)
        pos = torch.arange(S, device=GPU_TYPE)
        self._parity(fn, (q, k, sincos, pos))
        self._moved("size_default")

    def test_rotary_positional_table(self):
        # INDEX_EXPR_DIGITS.md: the positional sin/cos table is an affine
        # linking read whose (p // 2) % 32 term used to split the lane var at
        # 2 through the buffer's base point, spelling the cat predicate
        # `x0 % 2` through the tree's splits (GPT-J's 224 hunks). An input
        # has no place of its own: the var stays whole, the text is Inductor's
        # (test_rotary_pairs_coiterate is the gathered-table variant)
        self._rotary(gathered=False)

    def test_rotary_pairs_coiterate(self):
        # REALIZER_SHAPES.md arm 1 (GPT-J's rotary): q and k rotated with one
        # gathered sin/cos table, each kept and copied transposed, so each
        # branch is a linked producer/consumer pair and the pairs share only
        # the position var through an opaque gather. The k pair's atoms are
        # held by two members (never "private"); the component takes the q
        # pair's through its anchor and Inductor's four-node pointwise kernel
        # comes out identical
        B, S, D, R = 16, 128, 256, 64

        def rot(x):
            x1, x2 = x[..., ::2], x[..., 1::2]
            return torch.stack((-x2, x1), -1).flatten(-2)

        def fn(q, k, sincos, pos):
            sc = sincos[pos]
            sin = sc[:, : R // 2].repeat_interleave(2, -1)[None]
            cos = sc[:, R // 2 :].repeat_interleave(2, -1)[None]

            def apply(x):
                xr, xp = x[..., :R], x[..., R:]
                return torch.cat([xr * cos + rot(xr) * sin, xp], -1)

            rq, rk = apply(q), apply(k)
            t = lambda x: x.permute(1, 0, 2).contiguous()  # noqa: E731
            return t(rq), t(rk), rq, rk

        q = torch.randn(B, S, D, device=GPU_TYPE, dtype=torch.bfloat16)
        k = torch.randn(B, S, D, device=GPU_TYPE, dtype=torch.bfloat16)
        sincos = torch.randn(S, R, device=GPU_TYPE, dtype=torch.bfloat16)
        pos = torch.arange(S, device=GPU_TYPE)
        self._parity(fn, (q, k, sincos, pos))
        moves = [
            m
            for s in fusion.shadow_log
            for m in s.tree.split("\n")
            if m.startswith("moves")
        ]
        self.assertTrue(any(m.count("size_default") == 2 for m in moves), moves)

    # REALIZER_SHAPES.md arm 2: a pointwise epilogue over the reduce var's
    # size that no access links to the reduction takes the reduce loop var
    # (Inductor's numel == numel * rnumel); Inductor's second loop over r0_
    # (looped) or the same tile (persistent) comes out identical

    def test_epilogue_lm_loss_looped(self):
        # the corpus's 20 LM-loss backward kernels: the epilogue re-iterates
        # the vocab through reads nothing links (t[x], scalars, lsm[x, r])
        N, Vb = 512, 32000
        lsm = torch.randn(N, Vb, device=GPU_TYPE)
        t = torch.randint(0, Vb, (N,), device=GPU_TYPE)
        t[::7] = -100
        g = torch.randn((), device=GPU_TYPE)

        def fn(lsm, t, g):
            valid = t != -100
            n = valid.sum()
            onehot = torch.arange(Vb, device=t.device)[None, :] == t[:, None]
            grad = torch.where(valid[:, None], onehot.float() * (-g / n), 0.0)
            return grad - torch.exp(lsm) * grad.sum(-1, keepdim=True)

        # Inductor reloads the two scalars (g, n) ahead of its second loop (its
        # CSE is invalidated at the loop close); the tree loads each once
        self._parity(fn, (lsm, t, g), merged_loads=2)
        self._moved("size_default", "(r)")

    def test_epilogue_embedding_layernorm(self):
        # GPT-J / OPT / T5 infer: the LayerNorm epilogue's only r-read is the
        # embedding gather (opaque), persistent and looped
        for H in (768, 4096):
            ids = torch.randint(0, 1000, (4, 32), device=GPU_TYPE)
            wte = torch.randn(1000, H, device=GPU_TYPE, dtype=torch.bfloat16)
            w = torch.randn(H, device=GPU_TYPE)
            b = torch.randn(H, device=GPU_TYPE)

            def fn(ids, wte, w, b):
                return F.layer_norm(wte[ids].float(), (H,), w, b)

            self._parity(fn, (ids, wte, w, b))
            self._moved("size_default", "(r)")

    def test_epilogue_pad_copy_inside_loop(self):
        # BERT_pytorch #001: a numel * rnumel pointwise (the transposed copy
        # of a padded-stride input) with no dependency on the sum beside it,
        # placed inside the reduction loop as Inductor does
        a = torch.randn(2048, 20032, device=GPU_TYPE, dtype=torch.bfloat16)

        def fn(a):
            v = a[:, :20005]
            return v.t().contiguous(), torch.exp(v.float().sum(0))

        _, codes = self._parity(fn, (a,))
        self._moved("size_default", "(r)")

    @parametrize(
        "name",
        ["bert", "pw_realized", "layer_norm_tokens", "layer_norm_live", "view3d"],
    )
    def test_nondense_write(self, name):
        # NONDENSE_WRITES.md: an intermediate at Inductor's padded stride
        # written by one member and read back at the same index by another;
        # Inductor fuses on index equality, legality decodes the padded write
        r = torch.randn
        d = GPU_TYPE
        if name == "bert":
            # BERT_pytorch #001 kernel 0: the softmax backward cast to bf16,
            # reshaped and padded for an mm (pad_mm's 4-entry pad realizes it,
            # the cat copies it into the pad buffer, both at stride 20032)
            x, s = r(16, 128, 20005, device=d), r(16, 128, 20005, device=d)
            w = r(20008, 768, device=d, dtype=torch.bfloat16)

            def fn(x, s, w):
                y = (x - torch.exp(s) * x.sum(-1, keepdim=True)).to(torch.bfloat16)
                return F.pad(y.reshape(2048, 20005), (0, 3, 0, 0)) @ w

            self._parity(fn, (x, s, w))
            self._moved("size_default", "(r)")
        elif name == "pw_realized":
            # pyhpc: a pointwise intermediate realized for an extern consumer
            # ([204, 5304] at stride 5312) read back by the pointwise beside it
            x, w = r(204, 5304, device=d), r(5304, 32, device=d)

            def fn(x, w):
                t = x * 2 + 1
                return t @ w, torch.sin(t)

            self._parity(fn, (x, w))
            self._moved("size_default")
        elif name in ("layer_norm_tokens", "layer_norm_live"):
            # vit / convnextv2: the layer norm's mean and rstd are [2, 1370]
            # at stride 1376, stored by the welford member and read back by
            # the apply; `live` feeds the mean to an mm so its padded store
            # stays in the kernel (a graph output would get eager's strides)
            x, w, b = r(2, 1370, 768, device=d), r(768, device=d), r(768, device=d)
            if name == "layer_norm_live":
                w2 = r(1370, 16, device=d)

                def fn(x, w, b, w2):
                    out, mean, _ = torch.native_layer_norm(x, (768,), w, b, 1e-5)
                    return out, mean.squeeze(-1) @ w2

                self._parity(fn, (x, w, b, w2))
            else:

                def fn(x, w, b):
                    return F.layer_norm(x, (768,), w, b)

                self._parity(fn, (x, w, b))
        else:
            # demucs: a (4, 8, 1500) reduction result at strides (12032, 1504,
            # 1), the middle boundary dense, read through a (32, 1500) view
            x, bias = r(4, 8, 1500, 64, device=d), r(8, device=d)

            def fn(x, bias):
                t = x.sum(-1) + bias[None, :, None]
                return torch.sigmoid(t.view(32, 1500))

            self._parity(fn, (x, bias))
            self._moved("size_default")

    def _moved(self, move, arm=""):
        moves = [
            m
            for s in fusion.shadow_log
            for m in (s.tree.split("\n") if s.tree else [])
            if m.startswith("moves")
        ]
        self.assertTrue(any(f"{move}:" in m and arm in m for m in moves), moves)

    def test_maxpool_offsets_split_seed(self):
        # REALIZER_SHAPES.md arm 3 (resnet18 / resnext50 / dp_cifar10): the
        # training max-pool's values and offsets nodes iterate (N*C, H, W)
        # while the channels-last copy of the values splits N*C into (N, C);
        # the offsets node shares no buffer with the copy, so its 1024 split
        # spans the reference's 64 x 16 at the same flat place: a split seed,
        # then the pieces align, and Inductor's (y 1024, x 3136) kernel comes
        # out identical
        x = torch.randn(16, 64, 112, 112, device=GPU_TYPE, requires_grad=True)

        def fn(x):
            v = F.max_pool2d(F.relu(x), 3, 2, 1)
            return v.permute(0, 2, 3, 1).contiguous()

        self._parity(fn, (x,))
        self._moved("size_default", "(split 1024=16x64)")

    def test_zz_gather_out_of_range_asserts(self):
        # the oracle cannot see a dropped assert (in-range inputs agree); a
        # position past the symbolic row count must trap in the tree's kernel
        # as it does in Inductor's. A device-side assert poisons the process,
        # so each run is a subprocess
        import subprocess
        import sys

        prog = """
import torch, torch.nn.functional as F, torch._inductor.config as cfg
tok = torch.randn(2, 128, 2560, device="cuda", dtype=torch.bfloat16)
pos_table = torch.randn(96, 2560, device="cuda", dtype=torch.bfloat16)  # 96 rows, positions reach 127
w = torch.randn(2560, device="cuda"); b = torch.randn(2560, device="cuda")
torch._dynamo.mark_dynamic(pos_table, 0)
def fn(tok, pos_table, w, b):
    pos = pos_table[torch.arange(128, device=tok.device)]
    return F.layer_norm((tok + pos).float(), (2560,), w, b)
with cfg.patch({"triton.schedule_tree_fusion": %s, "triton.schedule_tree_mode": "replace"}):
    out = torch.compile(fn, fullgraph=True)(tok, pos_table, w, b)
    torch.cuda.synchronize()
print("NO ASSERT")
"""
        for on in ("False", "True"):
            r = subprocess.run(
                [sys.executable, "-c", prog % on],
                capture_output=True,
                text=True,
                timeout=900,
            )
            text = r.stdout + r.stderr
            self.assertIn("device-side assert", text, (on, text[-1500:]))
            self.assertNotIn("NO ASSERT", r.stdout, on)

    @parametrize("name", ["upsample_bilinear", "positions_in_range", "unknown_sign"])
    def test_value_ranges(self, name):
        # Inductor's per-node ranges decide indirect_indexing's wrap-negative
        # select and its bounds assert; the tree replays them over the IR
        # (ranges) and hands them to TritonKernel's variables
        x = torch.randn(2, 3, 16, 16, device=GPU_TYPE)
        w = torch.randn(2050, 32, device=GPU_TYPE)
        idx = torch.randint(-5, 5, (64,), device=GPU_TYPE)

        def upsample_bilinear(x):
            # a clamped, non-negative index: no select, no assert (unet)
            return F.interpolate(
                x, scale_factor=2.0, mode="bilinear", align_corners=False
            )

        def positions_in_range(w):
            # a float round trip keeps the index indirect; its range [2, 2049]
            # is inside the table, so the assert is elided (OPT)
            pos = (torch.arange(2048, device=w.device).to(torch.float32) * 1.0).to(
                torch.int32
            )
            return w[pos + 2] * 2

        def unknown_sign(w, idx):
            return w[idx] + 1  # unknown range: the select and the assert stay

        cases = {
            "upsample_bilinear": (upsample_bilinear, (x,)),
            "positions_in_range": (positions_in_range, (w,)),
            "unknown_sign": (unknown_sign, (w, idx)),
        }
        fn, args = cases[name]
        with self._replays() as replays:
            self._parity(fn, args)

        # the range of each indirect index as the Emitter hands it to
        # TritonKernel (None: unknown, the select and the assert stay), and
        # the check_bounds flags Inductor decided from its own range
        ops = [
            (st, rs)
            for prog, rs in replays
            for st in loopir.walk(prog.body)
            if isinstance(st, loopir.Op)
        ]
        idx = [rs.get(st.args[0]) for st, rs in ops if st.name == "indirect_indexing"]
        checks = [
            (st.kwargs["lower"], st.kwargs["upper"])
            for st, _ in ops
            if st.name == "check_bounds"
        ]
        if name == "upsample_bilinear":
            self.assertTrue(idx)
            self.assertTrue(all(r is not None and r.lower >= 0 for r in idx), idx)
        elif name == "positions_in_range":
            # Inductor folded the arange round trip into a direct index: no
            # indirect_indexing, a check_bounds with both asserts elided
            self.assertEqual(idx, [])
            self.assertTrue(checks)
            self.assertEqual(checks, [(False, False)] * len(checks))
        else:
            self.assertTrue(idx)
            self.assertEqual(idx, [None] * len(idx))

    @parametrize("dynamic", [False, True])
    def test_batch_norm_training_mutation(self, dynamic):
        # BN training forward: the running-stat updates are copy_ nodes whose
        # output buffers mutate the graph inputs; the old value is read per
        # channel by the blend and overwritten at the same index (Inductor's
        # fusable_weak_dep), in one fused kernel with the var_mean
        def fn(x, w, b, rm, rv):
            return torch.nn.functional.batch_norm(x, rm, rv, w, b, training=True)

        x = torch.randn(32, 64, 56, 56, device=GPU_TYPE)
        w, b = torch.randn(64, device=GPU_TYPE), torch.randn(64, device=GPU_TYPE)
        rm, rv = torch.zeros(64, device=GPU_TYPE), torch.ones(64, device=GPU_TYPE)
        # the epilogue's running-stat loads take the hint rule (G3-iii)
        self._parity(
            fn, (x, w, b, rm.clone(), rv.clone()), dynamic=dynamic, eviction_by_ir=True
        )

    def test_dynamic_argreduce_flat_lane(self):
        # argmin over a sliced (s0 - 1, 4, 4) buffer with no logical index:
        # the lane is the node's flattened reduction position (Inductor's
        # physical rindex); a scalar output index (0) is a constant term
        fn = lambda x: (x.mean(-1)[1:].argmin(), x.mean(-1)[1:].argmax())  # noqa: E731
        self._parity(fn, (torch.randn(6, 4, 4, 8, device=GPU_TYPE),), dynamic=True)

    def _dynamic_gate(self, fn, make_args):
        """Guard-free and hint-invariant: the tree adds no ShapeEnv guard, and
        two example sizes under the same symbols give the same kernels (modulo
        size_hints) and the same census."""
        envs = []
        orig_init = ShapeEnv.__init__

        def init(env, *a, **kw):
            orig_init(env, *a, **kw)
            envs.append(env)

        texts, census = [], []
        # the second size would otherwise hit the FX graph cache of the first
        caches = inductor_config.patch({"force_disable_caches": True})
        with caches, unittest.mock.patch.object(ShapeEnv, "__init__", init):
            for n in (64, 96):
                guards = []
                for on in (False, True):
                    start = len(envs)
                    _, k, _, shadow = self._run(fn, make_args(n), on, dynamic=True)
                    guards.append(sum(len(e.guards) for e in envs[start:]))
                self.assertEqual(guards[0], guards[1], "the tree added a guard")
                # size_hints and tiling_scores are hint-derived by design
                hints = re.compile(r"size_hints=\{[^}]*\}|'tiling_scores': \{[^}]*\}")
                strip = lambda src: hints.sub("", src)  # noqa: E731
                texts.append({nodes: strip(k[nodes][2]) for nodes in k})
                census.append([s[:3] for s in shadow])
        self.assertEqual(texts[0], texts[1])
        self.assertEqual(census[0], census[1])

    def test_dynamic_gate_symbolic_radix(self):
        self._dynamic_gate(*_symbolic_radix())

    def test_dynamic_gate_red_looped(self):
        fn, _ = _fixtures()["red_looped"]
        self._dynamic_gate(fn, lambda n: (torch.randn(n, 8192, device=GPU_TYPE),))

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
