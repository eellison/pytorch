"""The cost model's inputs against the compiled kernel (plan 3o): for every
tree kernel of a compiled module, the winning autotune config, its launch
grid, registers and spills, beside the model's inputs for that candidate
(ShadowRecord.model: config, programs, allocated tile, warps, step bytes).
A mismatch is a wrong input of the decision, named.

    facts = compiled_facts(module, records)      # kernel name -> facts
    mismatches = compare(records, facts)         # [] when the model agrees
"""

from __future__ import annotations

import glob
import itertools
import math
import os
import re
from typing import Any

from torch.utils._ordered_set import OrderedSet

from ..runtime.triton_heuristics import CachingAutotuner, GridExpr


def compiled_facts(module: Any, records: list[Any]) -> dict[str, dict[str, Any]]:
    """kernel name -> the winning launcher's config (blocks, warps, stages),
    its registers, spills and shared memory, and the launch grid at the
    record's extents (GridExpr on the autotuner's inductor_meta). The module
    must have run once (the autotuner picked its launcher)."""
    by_name = {r.kernel_name: r for r in records if r.kernel_name}
    out: dict[str, dict[str, Any]] = {}
    for name, obj in vars(module).items():
        if not isinstance(obj, CachingAutotuner) or name not in by_name:
            continue
        if not obj.launchers:
            out[name] = {"error": "not launched"}
            continue
        launcher = obj.launchers[0]
        cfg = launcher.config
        rec = by_name[name]
        numels = {}
        for d in rec.dims:
            prefix = d["name"]
            if not prefix.startswith("r"):
                numels[f"{prefix}numel"] = int(d["extent"])
        try:
            grid = GridExpr.from_meta(obj.inductor_meta, cfg).eval_slow(numels)
            programs = math.prod(int(g) for g in grid)
        except Exception as e:  # a grid the record's extents cannot evaluate
            grid, programs = None, None
            numels["error"] = repr(e)
        out[name] = {
            "autotuner": obj,
            "launcher": launcher,
            "config": {
                **{k: int(v) for k, v in cfg.kwargs.items()},
                "num_warps": int(cfg.num_warps),
            },
            "num_stages": int(cfg.num_stages),
            "grid": grid,
            "programs": programs,
            "n_regs": getattr(launcher, "n_regs", None),
            "n_spills": getattr(launcher, "n_spills", None),
            "shared": getattr(launcher, "shared", None),
            "numels": numels,
        }
    return out


def _same_config(model: dict[str, Any], compiled: dict[str, Any]) -> bool:
    """The model's candidate names the compiled config: every block the
    compiled config has, at its value, and the warps (num_stages is not a
    model input)."""
    for k, v in compiled.items():
        if k == "num_warps":
            if int(model.get("num_warps", 0)) != int(v):
                return False
        elif k.endswith("BLOCK") and int(model.get(k, -1)) != int(v):
            return False
    return True


_LAYOUT_RE = re.compile(
    r"#(\w+) = #ttg\.blocked<\{sizePerThread = \[([^\]]*)\], threadsPerWarp = \[([^\]]*)\],"
    r" warpsPerCTA = \[([^\]]*)\], order = \[([^\]]*)\]"
)
_ACCESS_RE = re.compile(r"tt\.(load|store) (%[\w#]+)[^:\n]*: tensor<(.*)>")
_DEF_RE = re.compile(r"^\s*(%[\w#]+)(?::\d+)? = (\S+) (%[\w#]+)")
_ITEMSIZE = {
    "bf16": 2,
    "f16": 2,
    "f32": 4,
    "i32": 4,
    "i64": 8,
    "i8": 1,
    "i1": 1,
    "f8E4M3FN": 1,
    "f8E5M2": 1,
    "f8E4M3FNUZ": 1,
    "f64": 8,
    "i16": 2,
}


def _ints(text: str) -> list[int]:
    return [int(t) for t in text.split(",") if t.strip()]


def ttgir_text(autotuner: Any, launcher: Any) -> str:
    """The compiled kernel's TTGIR for the launcher's config: Inductor's
    compile result keeps the asm; else Triton's cache directory does."""
    for r in autotuner.compile_results:
        if getattr(r, "config", None) is launcher.config:
            asm = getattr(getattr(r, "kernel", None), "asm", None) or {}
            if asm.get("ttgir"):
                return asm["ttgir"]
    name = autotuner.fn.__name__
    root = os.path.expanduser(os.environ.get("TRITON_CACHE_DIR", "~/.triton/cache"))
    files = glob.glob(os.path.join(root, "*", name + ".ttgir"))
    return open(max(files, key=os.path.getmtime)).read() if files else ""


def ttgir_accesses(text: str) -> list[dict[str, Any]]:
    """The loads and stores of a TTGIR module: each with its base argument
    index (the pointer traced through addptr / splat / broadcast /
    expand_dims / convert_layout to %argN), tensor shape, element type and
    blocked layout (sizePerThread, threadsPerWarp, warpsPerCTA, order)."""
    layouts = {
        f"#{m.group(1)}": {
            "sizePerThread": _ints(m.group(2)),
            "threadsPerWarp": _ints(m.group(3)),
            "warpsPerCTA": _ints(m.group(4)),
            "order": _ints(m.group(5)),
        }
        for m in _LAYOUT_RE.finditer(text)
    }
    defs: dict[str, tuple[str, str]] = {}
    for line in text.splitlines():
        m = _DEF_RE.match(line)
        if m:
            defs[m.group(1)] = (m.group(2), m.group(3))
    through = (
        "tt.addptr",
        "tt.splat",
        "tt.broadcast",
        "tt.expand_dims",
        "ttg.convert_layout",
        "tt.reshape",
        "tt.trans",
    )

    def base_arg(name: str) -> str | None:
        """The function argument a pointer descends from: a value with no
        definition in the body (Inductor's TTGIR keeps the kernel's
        parameter names, %in_ptr0; a generic module's %argN is %argN)."""
        for _ in range(64):
            d = defs.get(name)
            if d is None:
                return name[1:].split("#")[0] if name.startswith("%") else None
            if d[0] not in through:
                return None
            name = d[1]
        return None

    out = []
    for m in _ACCESS_RE.finditer(text):
        kind, ptr, ty = m.group(1), m.group(2), m.group(3)
        shape = [int(t) for t in re.findall(r"(\d+)x", ty.split("!")[0])]
        elem_ty = re.search(r"!tt\.ptr<(\w+)>", ty)
        lay = re.search(r", (#\w+)\s*$", ty)
        layout = layouts.get(lay.group(1)) if lay else None
        if layout is None or elem_ty is None:
            continue
        out.append(
            {
                "kind": kind,
                "arg": base_arg(ptr),
                "shape": shape,
                "dtype": elem_ty.group(1),
                "layout": layout,
            }
        )
    return out


def warp_sectors(
    index: Any, syms: dict[int, list[Any]], access: dict[str, Any]
) -> float:
    """The sector amplification of one warp's issued instructions for an
    access under its blocked layout: lane l of warp 0 holds, along each
    tensor axis a, sizePerThread[a] consecutive elements at thread
    coordinate (l decomposed over threadsPerWarp in `order`); one
    instruction is one register tuple over the 32 lanes, a thread's
    elements along order[0] one vector. The addresses are the Program's
    index at those coordinates (the other slots at 0), distinct 32-byte
    sectors against the bytes requested, the mean over the instructions."""
    lay = access["layout"]
    spt, tpw, order = lay["sizePerThread"], lay["threadsPerWarp"], lay["order"]
    n = len(spt)
    if not order or len(tpw) != n:
        return 1.0
    itemsize = _ITEMSIZE.get(access["dtype"], 4)
    zero = dict.fromkeys(index.free_symbols, 0)
    vec = spt[order[0]]
    regs = [range(spt[a]) if a != order[0] else range(1) for a in range(n)]
    total_sectors = 0.0
    total_bytes = 0.0
    for reg in itertools.product(*regs):
        sectors: OrderedSet[int] = OrderedSet()
        for lane in range(32):
            coord = [0] * n
            rem = lane
            for a in order:
                coord[a] = rem % tpw[a]
                rem //= tpw[a]
            for v in range(vec):
                elem = {}
                for a in range(n):
                    e = coord[a] * spt[a] + (v if a == order[0] else reg[a])
                    for ix in syms.get(a, []):
                        elem[ix.sym] = (e // int(ix.divisor)) % int(ix.length)
                addr = index.subs({**zero, **elem})
                if not addr.is_number:
                    return 1.0
                sectors.add(int(addr) * itemsize // 32)
        total_sectors += len(sectors)
        total_bytes += 32 * vec * itemsize
    return max(1.0, total_sectors * 32 / max(total_bytes, 1))


def emitted_amps(record: Any, autotuner: Any, launcher: Any) -> dict[str, float]:
    """buf -> the sector amplification the compiled kernel issues for the
    buffer: the TTGIR's loads and stores of the buffer's argument, each
    counted by `warp_sectors` under its own blocked layout on the Program's
    address for that buffer; the smallest over the buffer's accesses."""
    from .loopir import Load, Store, walk

    prog = record.program
    fp = record.fingerprint or {}
    dims = [d for d in fp.get("dims", []) if d[3] is not None]
    if prog is None or not dims or not record.args:
        return {}
    text = ttgir_text(autotuner, launcher)
    if not text:
        return {}
    signature = autotuner.triton_meta.get("signature", {})
    positional = [a for a, ty in signature.items() if ty != "constexpr"]

    def param(arg: str | None) -> str | None:
        if arg is None:
            return None
        if arg.startswith("arg") and arg[3:].isdigit():
            n = int(arg[3:])
            return positional[n] if n < len(positional) else None
        return arg

    axis_of = {d[0]: int(d[3]) for d in dims}
    syms: dict[int, list[Any]] = {}
    for ix in prog.indices:
        a = axis_of.get(ix.dim.name)
        if a is not None:
            syms.setdefault(a, []).append(ix)
    spelling: dict[str, Any] = {}
    for stmt in walk(prog.body):
        if isinstance(stmt, (Load, Store)) and stmt.buf.name not in spelling:
            spelling[stmt.buf.name] = stmt.index
    out: dict[str, float] = {}
    for acc in ttgir_accesses(text):
        name = param(acc["arg"])
        buf = record.args.get(name) if name else None
        if buf is None or buf not in spelling:
            continue
        amp = warp_sectors(spelling[buf], syms, acc)
        out[buf] = min(out.get(buf, amp), amp)
    return out


def compare(records: list[Any], facts: dict[str, dict[str, Any]]) -> list[str]:
    """The mismatches between the model's inputs and the compiled kernels, as
    text: the winning config absent from the model's candidate list; the
    model's programs for that candidate against the launch grid; its warps
    against the config's; a spilling kernel the model's state guard passed
    (state under the register file) or a clean kernel it failed."""
    out = []
    for rec in records:
        f = facts.get(rec.kernel_name)
        if f is None or not rec.model:
            continue
        if "error" in f:
            out.append(f"{rec.kernel_name}: {f['error']}")
            continue
        cfg = f["config"]
        match = [m for m in rec.model if _same_config(m["config"], cfg)]
        if not match:
            out.append(
                f"{rec.kernel_name}: the winning config {cfg} is not among the model's"
                f" {[m['config'] for m in rec.model]}"
            )
            continue
        m = match[0]
        if f["programs"] is not None and m["programs"] != f["programs"]:
            out.append(
                f"{rec.kernel_name}: programs {m['programs']} (model) != {f['programs']}"
                f" (launch grid {f['grid']} at {f['numels']}) under {cfg}"
            )
        if m["realized_warps"] and m["realized_warps"] != cfg["num_warps"]:
            out.append(
                f"{rec.kernel_name}: warps {m['realized_warps']} (model) != {cfg['num_warps']}"
            )
        # coalescing: the model's amplification of a buffer against the
        # sectors the emitted index touches over the config's lanes
        # (sum_30fd: the model read the channel as contiguous where the
        # index walked batches, 16 sectors per 16 lanes)
        emitted = emitted_amps(rec, f["autotuner"], f["launcher"])
        big = [b for b, n in m.get("bytes", {}).items() if n >= 2**20]
        if big and not emitted:
            out.append(
                f"{rec.kernel_name}: no compiled layout read for {big} (the check is blind here)"
            )
        for buf, amp in m.get("amps", {}).items():
            e = emitted.get(buf)
            # a buffer under a megabyte (a per-row scalar) moves no bytes
            # the decision sees; its sectors are not an input
            if m.get("bytes", {}).get(buf, 0) < 2**20:
                continue
            # the compiled count is sectors per warp instruction, the model's
            # the sectors a tile step needs: a half-used sector completed by
            # the next instruction (a 16 x 2 digit split) reads 2 against 1
            # and is no wrong input; a lane per sector (x16) is
            if e is not None and not (0.5 <= amp / e <= 2.0):
                out.append(
                    f"{rec.kernel_name}: {buf} amplification {amp:g} (model) vs {e:.2g}"
                    f" (the compiled layout's sectors per warp instruction under {cfg})"
                )
        spills = f["n_spills"] or 0
        from . import cost

        regfile = cost.device_constants(
            __import__("torch").device("cuda")
        ).regfile_bytes
        if spills and m["state_bytes"] <= regfile:
            out.append(
                f"{rec.kernel_name}: {spills} spills, the model's state {m['state_bytes'] // 1024} KB"
                f" under the register file"
            )
    return out


__all__ = [
    "compare",
    "compiled_facts",
    "emitted_amps",
    "ttgir_accesses",
    "warp_sectors",
]
