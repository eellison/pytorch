"""The bytes a thread of a compiled kernel has requested from memory before
it must wait, read from the kernel's binary. Record only: nothing in the
price reads it.

The disassembly is walked in program order, as an in-order warp runs it: a
global load is issued and does not block; the first instruction that reads a
register a pending load writes waits for that load. One trip of the loop that
loads the most bytes (the whole program when no loop loads) takes `waits`
memory latencies for `step_bytes`, so a thread keeps step_bytes / waits on
the way and a warp 32 times that.

The binary must be the one that launched. Triton specializes a launch on
16-byte aligned pointers (tt.divisibility), which keeps masked loads vector
loads; the same source compiled without it loads one predicated scalar at a
time and reads differently."""

from __future__ import annotations

import dataclasses
import re
import subprocess
import tempfile


@dataclasses.dataclass(frozen=True)
class InFlight:
    """One trip of the loaded loop, per thread."""

    step_bytes: int
    waits: float  # memory latencies in steady state
    loads: int
    instructions: int


@dataclasses.dataclass(frozen=True)
class _Ins:
    op: str
    target: str  # a branch's label
    dest: tuple[int, ...]
    src: tuple[int, ...]
    nbytes: int  # of a global load


_WIDTH = {"128": 16, "64": 8, "U8": 1, "S8": 1, "U16": 2, "S16": 2}
_REG = re.compile(r"\bR(\d+)(\.64)?\b")
_INS = re.compile(r"/\*[0-9a-f]{4,}\*/\s+(?:@!?P\d+\s+)?([A-Z0-9_.]+)\s*(.*?);")
_LABEL = re.compile(r"^(\.L_x_\d+):")
_NO_DEST = ("STG", "STS", "STL", "BRA", "EXIT", "RET", "NOP")
TIMEOUT_SECONDS = 30


def _regs(text: str) -> list[int]:
    out: list[int] = []
    for m in _REG.finditer(text):
        r = int(m.group(1))
        out += [r, r + 1] if m.group(2) else [r]
    return out


def _parse(sass: str) -> list[_Ins | str]:
    """Instructions and labels in program order."""
    prog: list[_Ins | str] = []
    for line in sass.splitlines():
        label = _LABEL.match(line)
        if label:
            prog.append(label.group(1))
            continue
        m = _INS.search(line)
        if not m:
            continue
        op, rest = m.group(1), m.group(2)
        base = op.split(".")[0]
        first, _, others = rest.partition(",")
        if base == "LDG":
            nbytes = next((_WIDTH[p] for p in op.split(".")[1:] if p in _WIDTH), 4)
            d = _regs(first)
            dest = tuple(range(d[0], d[0] + max(1, nbytes // 4))) if d else ()
            prog.append(_Ins(op, "", dest, tuple(_regs(others)), nbytes))
        elif base in _NO_DEST:
            target = re.search(r"\.L_x_\d+", rest) if base == "BRA" else None
            prog.append(
                _Ins(op, target.group(0) if target else "", (), tuple(_regs(rest)), 0)
            )
        else:
            prog.append(_Ins(op, "", tuple(_regs(first)), tuple(_regs(others)), 0))
    return prog


def _waits(body: list[_Ins], looped: bool) -> float:
    """Memory latencies one trip takes: a load returns one latency after its
    issue, instructions are free. The last of four trips for a loop (loads
    issued after a trip's last read are on the way at the next trip's first)."""
    t = 0.0
    pending: list[tuple[tuple[int, ...], float]] = []
    ends = [0.0]
    for _ in range(4 if looped else 1):
        for ins in body:
            due = [ret for regs, ret in pending if any(r in ins.src for r in regs)]
            t = max([t, *due])
            pending = [(regs, ret) for regs, ret in pending if ret > t]
            if ins.nbytes:
                pending.append((ins.dest, t + 1.0))
            elif ins.dest:
                pending = [p for p in pending if not any(r in ins.dest for r in p[0])]
        ends.append(t)
    return ends[-1] - ends[-2]


def read_text(sass: str) -> InFlight | None:
    """The reading of nvdisasm's text; None when nothing loads."""
    prog = _parse(sass)
    at = {e: i for i, e in enumerate(prog) if isinstance(e, str)}
    best: tuple[list[_Ins], bool] | None = None
    for i, e in enumerate(prog):
        if isinstance(e, str) or not e.op.startswith("BRA"):
            continue
        if at.get(e.target, i) < i:
            body = [x for x in prog[at[e.target] + 1 : i] if isinstance(x, _Ins)]
            step = sum(x.nbytes for x in body)
            if step and (best is None or step > sum(x.nbytes for x in best[0])):
                best = (body, True)
    if best is None:
        best = ([x for x in prog if isinstance(x, _Ins)], False)
    body, looped = best
    step = sum(x.nbytes for x in body)
    if not step:
        return None
    loads = sum(1 for x in body if x.nbytes)
    return InFlight(step, _waits(body, looped), loads, len(body))


def read_cubin(cubin: bytes) -> InFlight | None:
    """The reading of a compiled kernel's binary (Triton's bundled nvdisasm);
    None when the tool is missing or fails, or nothing loads."""
    try:
        from triton import knobs

        tool = knobs.nvidia.nvdisasm.path
    except Exception:
        return None
    if not tool:
        return None
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(cubin)
        f.flush()
        try:
            out = subprocess.run(
                [tool, "-c", "-sf", f.name],
                capture_output=True,
                text=True,
                timeout=TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
    if out.returncode != 0:
        return None
    return read_text(out.stdout)
