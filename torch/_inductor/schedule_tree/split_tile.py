"""Named halves: a tile tree padded past one warp of lanes, respelled in the
emitted text as tensors of one warp each.

Triton's blocked layout fills a warp along the last tensor axis and places
further warps on that axis while it is wider than a warp covers, so a reduce
along a 64-lane last axis crosses warps (shared memory and barriers). Here
every statement along the tree is written once per 32-lane half under `_i`
names and a sum / welford reduce along the axis combines the halves
elementwise before one reduce over a single warp of lanes. No value changes
rank: a half is the tile's own shape at 32 lanes."""

from __future__ import annotations

import ast

from torch.utils._ordered_set import OrderedSet


LANES = 32  # one warp
MAX_HALVES = 2  # 4 and 8 halves measured slower than the unsplit text on some tiles


def _is_call(n: ast.AST, mod: str, fn: str) -> bool:
    if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Attribute):
        return False
    base = n.func.value
    return n.func.attr == fn and isinstance(base, ast.Name) and base.id == mod


def _shape_arg(n: ast.Call) -> list[int]:
    """Position of the shape list among a tl call's arguments, if it has one."""
    at = {"full": 0, "zeros": 0, "broadcast_to": 1, "reshape": 1}
    return [i for fn, i in at.items() if _is_call(n, "tl", fn)]


def _draws_a_block(n: ast.AST) -> bool:
    """A triton_helpers rand* call: its draws are placed by the flat block
    (rand4x: four a Philox round over contiguous offsets), not lane by lane."""
    if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Attribute):
        return False
    base = n.func.value
    return (
        n.func.attr.startswith("rand")
        and isinstance(base, ast.Name)
        and base.id == "triton_helpers"
    )


def _reduces_lanes(n: ast.AST | None, fn: str, nargs: int, axis: int) -> bool:
    """`fn(name, ..., axis)` over `nargs` plain names."""
    if n is None or not _is_call(n, "tl" if fn == "sum" else "triton_helpers", fn):
        return False
    if not isinstance(n, ast.Call) or n.keywords or len(n.args) != nargs + 1:
        return False
    last = n.args[-1]
    return (
        all(isinstance(a, ast.Name) for a in n.args[:-1])
        and isinstance(last, ast.Constant)
        and last.value == axis
    )


class _Stmt:
    """A statement of the body outside any `for` header: the names it reads
    apart from a lane reduce's operands, and the names it binds."""

    def __init__(self, node: ast.stmt, axis: int) -> None:
        self.node = node
        self.names = [n for n in ast.walk(node) if isinstance(n, ast.Name)]
        plain = isinstance(node, ast.Assign) and all(
            isinstance(e, ast.Name)
            for t in node.targets
            for e in (t.elts if isinstance(t, ast.Tuple) else [t])
        )
        targets = [n for n in self.names if isinstance(n.ctx, ast.Store)]
        value = node.value if isinstance(node, ast.Assign) else None
        self.welford = (
            plain and len(targets) == 3 and _reduces_lanes(value, "welford", 3, axis)
        )
        calls = [value] if self.welford else []
        calls += [n for n in ast.walk(node) if _reduces_lanes(n, "sum", 1, axis)]
        # the operands of the statement's lane reduces, by node identity
        self.operands = OrderedSet(
            [id(a) for c in calls if isinstance(c, ast.Call) for a in c.args[:-1]]
        )
        store = isinstance(node, ast.Expr) and _is_call(node.value, "tl", "store")
        self.halvable = plain or store
        if self.halvable or isinstance(node, ast.AnnAssign):
            self.binds = OrderedSet([n.id for n in targets])
            self.reads = OrderedSet(
                [
                    n.id
                    for n in self.names
                    if isinstance(n.ctx, ast.Load) and id(n) not in self.operands
                ]
            )
        else:
            # anything else is opaque: every name it mentions is a read
            self.binds, self.reads = (
                OrderedSet(),
                OrderedSet([n.id for n in self.names]),
            )


def _collect(body: list[ast.stmt], out: list[ast.stmt], heads: list[ast.For]) -> None:
    for s in body:
        if isinstance(s, ast.For) and not s.orelse:
            heads.append(s)
            _collect(s.body, out, heads)
        else:
            out.append(s)


def split_lanes(
    lines: list[str], prefix: str, block: int, axis: int, true_masks: tuple[str, ...]
) -> tuple[list[list[str]], int] | None:
    """The body `lines` with the `prefix` tree (padded to `block` lanes on
    tensor axis `axis`) in named halves: the replacement of each line (a
    statement's lines are replaced at its first) and the number of lane
    reduces that now combine the halves. A half's mask conjunctions leave out
    `true_masks` (masks the caller knows are all true). None when some
    statement along the tree is not one this knows how to halve or the tile
    is past MAX_HALVES halves; the caller keeps its text."""
    halves = block // LANES
    if halves > MAX_HALVES:
        return None
    token, index = f"{prefix.upper()}BLOCK", f"{prefix}index"
    text = "\n".join(lines)
    if not text.isascii():
        return None
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    nodes: list[ast.stmt] = []
    heads: list[ast.For] = []
    _collect(tree.body, nodes, heads)
    stmts = [_Stmt(n, axis) for n in nodes]
    every = OrderedSet([n.id for n in ast.walk(tree) if isinstance(n, ast.Name)])

    split = OrderedSet([index])
    grew = True
    while grew:
        grew = False
        for s in stmts:
            if isinstance(s.node, ast.AnnAssign):
                continue
            if (s.reads & split or token in s.reads) and not s.binds <= split:
                split |= s.binds
                grew = True

    # a constexpr over the block (RBLOCK) stays as written; nothing may read it
    stale = OrderedSet()
    for s in stmts:
        if isinstance(s.node, ast.AnnAssign):
            if s.reads & split:
                return None
            if token in s.reads or s.reads & stale:
                stale |= s.binds
    for h in heads:
        head = [h.target, h.iter]
        used = OrderedSet(
            [n.id for e in head for n in ast.walk(e) if isinstance(n, ast.Name)]
        )
        if used & (split | stale | OrderedSet([token])):
            return None
    if any(f"{name}_{i}" in every for name in split for i in range(halves)):
        return None

    out: list[list[str]] = [[ln] for ln in lines]
    reduces = 0
    for s in stmts:
        node = s.node
        if isinstance(node, ast.AnnAssign):
            continue
        if s.reads & stale:
            return None
        operands = OrderedSet([n.id for n in s.names if id(n) in s.operands])
        if operands & split and not operands <= split:
            return None
        if operands & split & s.binds:
            return None  # a later half would read the earlier half's new value
        halved = bool(s.reads & split) or token in s.reads
        if s.binds & split and not halved:
            return None  # an init of a split name from an unsplit value
        if not halved and not operands & split:
            continue
        if halved and not s.halvable:
            return None
        if halved and any(_draws_a_block(n) for n in ast.walk(node)):
            return None
        end = node.end_lineno
        if end is None:
            raise AssertionError("statement without an end line")
        seg = lines[node.lineno - 1 : end]
        is_index = isinstance(node, ast.Assign) and s.binds == OrderedSet([index])
        arange = [n for n in ast.walk(node) if _is_call(n, "tl", "arange")]
        # the block is a count only as a shape entry (and the header's bound)
        calls = [n for n in ast.walk(node) if isinstance(n, ast.Call)]
        shapes = [a for c in calls for i in _shape_arg(c) for a in c.args[i : i + 1]]
        counts = [e for a in shapes if isinstance(a, ast.List) for e in a.elts]
        counts += [a for c in arange if isinstance(c, ast.Call) for a in c.args[1:2]]
        if any(n.id == token and all(n is not c for c in counts) for n in s.names):
            return None
        if is_index:
            # the tree's header: half i covers lanes [32 * i, 32 * i + 32)
            value = node.value if isinstance(node, ast.Assign) else None
            call = value.value if isinstance(value, ast.Subscript) else None
            if not (
                len(arange) == 1
                and arange[0] is call
                and isinstance(call, ast.Call)
                and len(call.args) == 2
                and isinstance(call.args[0], ast.Constant)
                and call.args[0].value == 0
                and isinstance(call.args[1], ast.Name)
                and call.args[1].id == token
            ):
                return None
        elif any(
            isinstance(n, ast.Name) and n.id == token
            for a in arange
            for n in ast.walk(a)
        ):
            return None

        def respell(i: int | None) -> list[str]:
            edits = []
            for n in s.names:
                if id(n) in s.operands:
                    if n.id not in split:
                        continue
                    new = " + ".join(f"{n.id}_{j}" for j in range(halves))
                elif n.id in split:
                    new = f"{n.id}_{i}"
                elif n.id == token:
                    new = str(LANES)
                else:
                    continue
                edits.append((n.lineno, n.col_offset, n.end_col_offset, new))
            if is_index and i and isinstance(node, ast.Assign):
                v = node.value
                edits.append((v.lineno, v.col_offset, v.col_offset, f"{LANES * i} + "))
            for n in ast.walk(node) if i is not None else ():
                if not isinstance(n, ast.BinOp) or not isinstance(n.op, ast.BitAnd):
                    continue
                a, b = n.left, n.right
                if isinstance(b, ast.Name) and b.id in true_masks:
                    cut = (a.end_lineno, a.end_col_offset, b.end_col_offset)
                elif isinstance(a, ast.Name) and a.id in true_masks:
                    cut = (a.lineno, a.col_offset, b.col_offset)
                else:
                    continue
                line, lo, hi = cut
                if line != b.lineno or line is None or lo is None or hi is None:
                    continue
                gap = seg[line - node.lineno][a.end_col_offset : b.col_offset]
                if gap == " & ":
                    edits.append((line, lo, hi, ""))
            res = list(seg)
            for line, lo, hi, new in sorted(edits, reverse=True):
                at = line - node.lineno
                if hi is None:
                    raise AssertionError("name without an end column")
                res[at] = res[at][:lo] + new + res[at][hi:]
            return res

        if s.welford and operands & split:
            # the halves' states combined lane-wise, then one reduce
            if halved or not isinstance(node, ast.Assign):
                return None
            call = node.value
            if not isinstance(call, ast.Call):
                raise AssertionError("welford statement without a call")
            ind = seg[0][: len(seg[0]) - len(seg[0].lstrip())]
            outs = ", ".join(n.id for n in s.names if isinstance(n.ctx, ast.Store))
            accs = [a.id for a in call.args[:3] if isinstance(a, ast.Name)]
            new = []
            for i in range(1, halves):
                left = outs if i > 1 else ", ".join(f"{a}_0" for a in accs)
                right = ", ".join(f"{a}_{i}" for a in accs)
                new.append(
                    f"{ind}{outs} = triton_helpers.welford_combine({left}, {right})"
                )
            new.append(f"{ind}{outs} = triton_helpers.welford({outs}, {axis})")
            reduces += 1
        else:
            reduces += len(
                OrderedSet([n.id for n in s.names if id(n) in s.operands]) & split
            )
            if halved:
                new = [ln for i in range(halves) for ln in respell(i)]
            else:
                new = respell(None)
        out[node.lineno - 1] = new
        for i in range(node.lineno, end):
            out[i] = []
    return out, reduces


__all__ = ["LANES", "MAX_HALVES", "split_lanes"]
