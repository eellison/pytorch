"""The cost model's inputs against the compiled kernel (plan 3o): for every
tree kernel of a compiled module, the winning autotune config, its launch
grid, registers and spills, beside the model's inputs for that candidate
(ShadowRecord.model: config, programs, allocated tile, warps, step bytes).
A mismatch is a wrong input of the decision, named.

    facts = compiled_facts(module, records)      # kernel name -> facts
    mismatches = compare(records, facts)         # [] when the model agrees
"""

from __future__ import annotations

import base64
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


def _text(path: str) -> str:
    with open(path) as fh:
        return fh.read()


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
    if not files:
        return ""
    # the artifact of the launcher's own compiled kernel: the cache keeps
    # one directory per compiled config, named by the base32 of the
    # kernel's sha256 (Inductor's launcher carries it as cache_hash, the
    # compile result's kernel as hash); the newest file is some config's
    # (Q2b's losing R0_BLOCK 2048 candidate read as the winner, x16 on a
    # 2.5 TB/s kernel)
    digests = [getattr(launcher, "cache_hash", None)]
    for r in autotuner.compile_results:
        if getattr(r, "config", None) is launcher.config:
            digests.append(getattr(getattr(r, "kernel", None), "hash", None))
    for digest in digests:
        if not isinstance(digest, str) or len(digest) != 64:
            continue
        try:
            folder = base64.b32encode(bytes.fromhex(digest)).decode().rstrip("=")
        except ValueError:
            continue
        hit = [f for f in files if os.path.basename(os.path.dirname(f)) == folder]
        if hit:
            return _text(hit[0])
    # else the config's blocks: every tl.arange(0, BLOCK) is a make_range
    # whose end is that block, so an artifact with every block the config
    # names, and no other make_range end beyond them, is the config's
    blocks = OrderedSet(
        [int(v) for k, v in launcher.config.kwargs.items() if k.endswith("BLOCK")]
    )
    matched = []
    for f in files:
        text = _text(f)
        ends = OrderedSet(
            [int(e) for e in re.findall(r"tt\.make_range \{end = (\d+)", text)]
        )
        if (
            blocks
            and blocks <= ends | OrderedSet([1])
            and ends <= blocks | OrderedSet([1])
        ):
            matched.append(text)
    return matched[0] if len(matched) == 1 else ""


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
) -> float | None:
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
    if not order or len(tpw) != n or any(a >= n for a in syms):
        access["unbound"] = [f"layout rank {n} for axes {sorted(syms)}"]
        return None
    itemsize = _ITEMSIZE.get(access["dtype"])
    if itemsize is None:
        return None
    known = OrderedSet([ix.sym for axis in syms.values() for ix in axis])
    uniform = access.get("uniform", OrderedSet())
    unbound = [
        sym for sym in index.free_symbols if sym not in known and sym not in uniform
    ]
    symbolic = [
        f"{ix.sym}: {ix.divisor} % {ix.length}"
        for axis in syms.values()
        for ix in axis
        if not (ix.divisor.is_number and ix.length.is_number)
    ]
    access["unbound"] = unbound + symbolic
    if unbound or symbolic:
        # a size symbol the layout does not bind: no reading (the zero that
        # stood in for it read i * stride as one sector); a loop dim's or a
        # scalar grid dim's index is one value for the whole instruction and
        # reads as 0
        return None
    index = index.subs(dict.fromkeys(uniform, 0))
    fast = order[0]

    def address(point: dict[int, int]) -> Any:
        elem = {}
        for a in range(n):
            for ix in syms.get(a, []):
                elem[ix.sym] = (point.get(a, 0) // int(ix.divisor)) % int(ix.length)
        return index.subs(elem)

    # a thread's sizePerThread along the fastest axis is one vector
    # instruction only when the address runs contiguous along that axis
    # (the backend vectorizes on pointer contiguity, Astra); along a strided
    # axis each register element is its own instruction (Q2b: 8 rows a
    # thread along r0_ at 8 KB apart read as one 16-sector vector, x16)
    a0, a1 = address({}), address({fast: 1})
    if not (a0.is_number and a1.is_number):
        return None
    vec = spt[fast] if int(a1 - a0) == 1 else 1
    regs = [
        range(spt[a]) if not (a == fast and vec > 1) else range(1) for a in range(n)
    ]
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
                point = {
                    a: coord[a] * spt[a] + (v if (a == fast and vec > 1) else reg[a])
                    for a in range(n)
                }
                addr = address(point)
                if not addr.is_number:
                    return None
                try:
                    sectors.add(int(addr) * itemsize // 32)
                except TypeError:
                    # a number sympy cannot round (an unevaluated Add of
                    # Inductor functions, amax_sum_bf7830302e6d): blind
                    return None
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

    # the tensor axes as the realization numbers them; a dim the launcher's
    # config blocks at 1 (YBLOCK 1) Triton may keep as a size-1 axis (Q2b's
    # winner: tensor<1x64x32>) or fold away (a candidate of the same kernel
    # compiled rank 2): the layout's rank says which, per access
    kwargs = getattr(getattr(launcher, "config", None), "kwargs", {}) or {}
    full = sorted(dims, key=lambda d: int(d[3]))
    kept = [d for d in full if kwargs.get(f"{d[0].upper()}BLOCK", 2) != 1]

    def bind(order: list[Any]) -> tuple[dict[int, list[Any]], OrderedSet[Any]]:
        axis_of = {d[0]: i for i, d in enumerate(order)}
        syms: dict[int, list[Any]] = {}
        uniform: OrderedSet[Any] = OrderedSet()  # loops, a scalar grid, a folded axis
        for ix in prog.indices:
            a = axis_of.get(ix.dim.name)
            if a is not None:
                syms.setdefault(a, []).append(ix)
            else:
                uniform.add(ix.sym)
        return syms, uniform

    by_rank = {len(full): bind(full), len(kept): bind(kept)}
    spelling: dict[str, Any] = {}
    for stmt in walk(prog.body):
        if isinstance(stmt, (Load, Store)) and stmt.buf.name not in spelling:
            spelling[stmt.buf.name] = stmt.index
    out: dict[str, float] = {}
    unbound_of: dict[str, list[Any]] = {}
    for acc in ttgir_accesses(text):
        name = param(acc["arg"])
        buf = record.args.get(name) if name else None
        if buf is None or buf not in spelling:
            continue
        rank = len(acc["layout"]["sizePerThread"])
        syms, uniform = by_rank.get(rank, by_rank[len(full)])
        probe = {**acc, "uniform": uniform}
        amp = warp_sectors(spelling[buf], syms, probe)
        if amp is None:
            # an address the layout cannot be read on: the check names the
            # buffer as unread rather than counting it as one sector
            out.setdefault(buf, None)
            unbound_of[buf] = probe.get("unbound", [])
            continue
        prev = out.get(buf)
        out[buf] = amp if prev is None else min(prev, amp)
    record.blind_symbols = unbound_of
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
            if buf in emitted and e is None:
                syms_ = getattr(rec, "blind_symbols", {}).get(buf, [])
                out.append(
                    f"{rec.kernel_name}: no compiled layout read for {buf} (an address"
                    f" with symbols the layout does not bind: {syms_}; the check is blind here)"
                )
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

        dev = cost.device_constants(__import__("torch").device("cuda"))
        regfile = dev.regfile_bytes
        if spills and m["state_bytes"] <= regfile:
            out.append(
                f"{rec.kernel_name}: {spills} spills, the model's state {m['state_bytes'] // 1024} KB"
                f" under the register file"
            )
        # the interpreter's unique bytes beside the model's priced bytes
        # (plan 3w, shadow): a disagreement beyond 2x on a buffer of a
        # megabyte or more is a note for the residual table, not a verdict
        interp = (
            rec.interp[rec.model.index(m)] if rec.interp and m in rec.model else None
        )
        if interp:
            for buf, nbytes in m.get("bytes", {}).items():
                fact = interp["accesses"].get(buf)
                if fact is None or nbytes < 2**20 or not fact["unique_bytes"]:
                    continue
                ratio = nbytes / fact["unique_bytes"]
                if not (0.5 <= ratio <= 2.0):
                    out.append(
                        f"note: {rec.kernel_name}: {buf} priced at {nbytes / 2**20:.1f} MB,"
                        f" the interpreter's unique {fact['unique_bytes'] / 2**20:.1f} MB"
                        f" ({fact['provenance']}; {fact['bytes'] / 2**20:.1f} MB executed,"
                        f" {fact['sectors'] * 32 / 2**20:.1f} MB of sectors requested)"
                    )
        # the byte bound per access (the coordinator, Dec 3): a buffer's
        # priced bytes within its accesses' index domains (a gather of 8192
        # lanes from a 4 GB buffer is 8192 elements, not 4 GB), and a dense
        # access's within a small factor of its domain; the re-read factor
        # of a replicated member stays under the L2 rate (1 / 11 a copy)
        for buf, nbytes in m.get("bytes", {}).items():
            d = m.get("domains", {}).get(buf)
            if d is None or not d["bound"]:
                continue
            if nbytes > 1.1 * d["bound"] + nbytes / 11:
                out.append(
                    f"{rec.kernel_name}: {buf} priced at {nbytes / 2**20:.1f} MB beyond its"
                    f" index domain of {d['bound'] / 2**20:.1f} MB"
                    + (" (the whole buffer)" if nbytes >= d["buffer"] else "")
                )
            elif d["dense"] and nbytes < d["bound"] / 4:
                out.append(
                    f"{rec.kernel_name}: {buf} priced at {nbytes / 2**20:.1f} MB, a dense"
                    f" access of {d['bound'] / 2**20:.1f} MB"
                )
        # the programs an SM holds: the model's (its state against the
        # register file, its warps against the warp slots) against the
        # compiled kernel's (its registers per thread times its threads
        # against the register file): the in-flight term's input
        regs = f.get("n_regs") or 0
        warps = cfg.get("num_warps") or m["realized_warps"] or 1
        if regs and m["state_bytes"]:
            compiled = min(
                dev.blocks,
                max(1, dev.warp_slots // warps),
                max(1, (regfile // 4) // (regs * warps * 32)),
            )
            modeled = min(
                dev.blocks,
                max(1, dev.warp_slots // warps),
                max(1, regfile // m["state_bytes"]),
            )
            if not (0.5 <= modeled / compiled <= 2.0):
                # more programs than the registers hold hides starvation (a
                # mismatch); fewer is the state estimate's pessimism (a note:
                # SSA liveness, the IR migration)
                kind = "" if modeled > compiled else "note: "
                out.append(
                    f"{kind}{rec.kernel_name}: {modeled} programs per SM (model, state"
                    f" {m['state_bytes'] // 1024} KB) vs {compiled} (compiled: {regs} regs x"
                    f" {warps} warps)"
                )
    return out


__all__ = [
    "compare",
    "compiled_facts",
    "emitted_amps",
    "ttgir_accesses",
    "warp_sectors",
]
