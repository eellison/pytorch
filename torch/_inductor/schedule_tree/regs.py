"""A structural per-thread register prior of a lowered Program under one
config, and residency from compiled registers (plan 3ac; Astra a_regs_prior,
Fable f_regs_prior). The prior triages: it says which candidates to compile
for their real n_regs; it decides nothing on its own. Collection mode writes
every (prior, compiled) pair to the register dataset for the fit.

The prior is one live quantity plus the registers the IR does not name:
  live   the hoisted peak live words per thread (interpret._live_words with
         every load of a straight-line region defined at the region's top,
         as the emitter places loads before compute), at the ALLOCATED spans
         (a tile dim pads to its block / the next power of two);
  addr   one 64-bit offset per vector a thread holds of each distinct index
         expression (the contiguity-first layout's vector along the
         contiguous axis; a gather is one per element; the accesses of one
         expression share it);
  mask   one register per vector of each distinct mask value.
Carries (Loop.iter_args) and held values are Values and already in `live`.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import socket
import time
from typing import Any

import torch
from torch.utils._ordered_set import OrderedSet

from .interpret import (
    _dims_of,
    _flatten,
    _gathered,
    _live_words,
    _moved_dims,
    AccessFacts,
    contiguity_first_layout,
    Execution,
)
from .loopir import Load, Loop, Program, Store


log = logging.getLogger(__name__)


SCHEMA = 2
BAND = 1.4  # the prior's band for the verdict-sensitivity test (f_regs_prior)
REG_ALLOC_UNIT = 256  # registers, per warp
# the SM's warps-by-registers count rounds down to this (the occupancy
# calculator's warp allocation granularity); it is not a rounding of a CTA's
# warps: cuOccupancyMaxActiveBlocksPerMultiprocessor on H100 gives 32 CTAs/SM
# for a 1-warp CTA at 59 regs (the block cap), 4 for a 2-warp CTA at 180 regs
# (10 warps by registers, 8 after the rounding)
WARP_ALLOC_GRANULARITY = 4
REG_CEILING = 255


def _pow2(n: int) -> int:
    return 1 << max(0, (int(n) - 1).bit_length())


@dataclasses.dataclass
class Prior:
    regs: float  # per thread, the point estimate
    live: float  # hoisted peak live words per thread (allocated spans)
    live_plain: float  # the IR's own peak (interpret.live_words) per thread
    addr: float
    mask: float
    elems_per_thread: int  # the largest allocated tile over the threads
    threads: int
    warps: int
    persistent: bool
    n_loads: int
    n_stores: int
    n_gathers: int
    n_masked: int
    carries: int
    carry_words: float  # per thread
    vec: list[int]  # per access, in program order
    region_accesses: int  # accesses of the region the addresses are charged for
    alloc_blocks: dict[str, int]

    @property
    def band(self) -> tuple[float, float]:
        """The register band the census tests the verdict over (BAND either way)."""
        return (self.regs / BAND, self.regs * BAND)

    def as_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["band"] = list(self.band)
        return d


def _values(prog: Program) -> list[Any]:
    from .loopir import Value

    out: list[Any] = []
    for st in _flatten(prog.body):
        o = getattr(st, "out", None)
        for v in o if isinstance(o, (tuple, list)) else ([o] if o is not None else []):
            if isinstance(v, Value):
                out.append(v)
        if isinstance(st, Loop):
            out.extend(v for v in st.iter_args if isinstance(v, Value))
    return out


def allocated(prog: Program, exe: Execution, config: dict[str, Any]) -> Execution:
    """The execution at the allocated spans: a dim's block from the config
    where it names one (the clamp to the extent undone: r1 12 -> R1_BLOCK 16),
    the next power of two of its extent for a tile dim, as Triton allocates."""
    grid = OrderedSet([g.dim.name for g in prog.grid])
    looped = OrderedSet(
        [s.dim.name for s in _flatten(prog.body) if isinstance(s, Loop)]
    )
    blocks = {}
    for d, b in exe.blocks.items():
        cfg = config.get(f"{d.upper()}BLOCK")
        if cfg is not None:
            blocks[d] = int(cfg)
        elif d in grid or d in looped:
            blocks[d] = b
        else:
            blocks[d] = _pow2(b)
    return dataclasses.replace(exe, blocks=blocks)


def prior(prog: Program, exe: Execution, config: dict[str, Any]) -> Prior:
    """The structural register estimate of `prog` under `config` (the
    module docstring's terms): hoisted peak live words per thread at the
    allocated spans, one 64-bit offset per vector of each distinct index
    expression of the innermost region, one register per vector of each
    distinct mask value; the features the dataset keeps beside it."""
    alloc = allocated(prog, exe, config)
    warps = int(config.get("num_warps") or exe.warps or 4)
    threads = 32 * warps
    loops = [s for s in _flatten(prog.body) if isinstance(s, Loop)]
    # the region the addresses are charged for: the innermost loop body
    # (its loads are in flight together), the whole body when persistent
    region = loops[-1].body if loops else prog.body
    region_stmts = [s for s in _flatten(region) if isinstance(s, (Load, Store))]
    all_stmts = [s for s in _flatten(prog.body) if isinstance(s, (Load, Store))]
    vec, addr, mask, gathers, masked = [], 0.0, 0.0, 0, 0
    # offsets are shared by the accesses of one index expression (the
    # per-access pointer is base + offset, transient); a mask Value once
    seen_index: OrderedSet[str] = OrderedSet()
    seen_mask: OrderedSet[int] = OrderedSet()
    for s in all_stmts:
        if isinstance(s, Store) and s.buf.name in alloc.removed:
            continue
        dims = _dims_of(prog, s.index)
        moved = _moved_dims(s)
        lane_dims = [d for d in dims if d in moved]
        lanes = alloc.lanes(lane_dims)
        itemsize = s.buf.dtype.itemsize if s.buf.dtype is not None else 4
        gathered = _gathered(prog, s.index)
        if gathered:
            v = 1
        else:
            acc = AccessFacts(
                s.buf.name,
                "load",
                itemsize,
                s.index,
                dims,
                lanes,
                1,
                0,
                0,
                "exact",
                [],
                lane_dims,
            )
            lay = contiguity_first_layout(prog, alloc, acc)
            v = lay.size_per_thread[lay.order[0]] if lay.order else 1
        vec.append(v)
        if s in region_stmts:
            per_thread = max(1, -(-lanes // threads))
            vectors = -(-per_thread // v)
            key = str(s.index)
            if key not in seen_index:
                seen_index.add(key)
                addr += 2 * vectors
            gathers += gathered
            if s.mask is not None:
                masked += 1
                if id(s.mask) not in seen_mask:
                    seen_mask.add(id(s.mask))
                    mask += vectors
    live_hoisted = _live_words(prog, alloc, hoisted=True) / threads
    live_plain = _live_words(prog, exe) / threads
    carry_words = 0.0
    for lp in loops:
        for v in lp.iter_args:
            lanes = alloc.lanes([d.name for d in v.dims])
            carry_words += lanes * max(
                1, (v.dtype.itemsize if v.dtype is not None else 4) // 4
            )
    # the largest tensor a thread holds a share of: the widest value span
    # (sibling trees never form one tensor: their product is a numel, not a tile)
    spans = [alloc.lanes([d.name for d in v.dims]) for v in _values(prog)]
    tile = (
        max(spans) if spans else math.prod(alloc.blocks.get(d, 1) for d in alloc.axes)
    )
    return Prior(
        regs=round(live_hoisted + addr + mask, 1),
        live=round(live_hoisted, 1),
        live_plain=round(live_plain, 1),
        addr=addr,
        mask=mask,
        elems_per_thread=max(1, -(-tile // threads)),
        threads=threads,
        warps=warps,
        persistent=not loops,
        n_loads=sum(isinstance(s, Load) for s in all_stmts),
        n_stores=sum(isinstance(s, Store) for s in all_stmts),
        n_gathers=gathers,
        n_masked=masked,
        carries=sum(len(lp.iter_args) for lp in loops),
        carry_words=round(carry_words / threads, 1),
        vec=vec,
        region_accesses=len(region_stmts),
        alloc_blocks=dict(alloc.blocks),
    )


@dataclasses.dataclass
class DeviceLimits:
    regs_per_sm: int = 65536
    warps_per_sm: int = 64
    blocks_per_sm: int = 32
    smem_per_sm: int = 228 * 1024
    smem_reserved_per_block: int = 1024
    cc: tuple[int, int] = (9, 0)

    @staticmethod
    def of(device: torch.device | int | None = None) -> DeviceLimits:
        if not torch.cuda.is_available():
            return DeviceLimits()
        p = torch.cuda.get_device_properties(
            device if device is not None else torch.cuda.current_device()
        )
        blocks = (
            16
            if (p.major, p.minor) in ((8, 6), (8, 9))
            else 24
            if (p.major, p.minor) == (8, 7)
            else 32
        )
        return DeviceLimits(
            p.regs_per_multiprocessor,
            p.max_threads_per_multi_processor // 32,
            blocks,
            getattr(p, "shared_memory_per_multiprocessor", 228 * 1024),
            1024,
            (p.major, p.minor),
        )


def residency(
    regs: float, warps: int, shared: int = 0, dev: DeviceLimits | None = None
) -> tuple[int, str]:
    """The resource-limited maximum CTAs per SM at `regs` per thread (the
    occupancy calculator's rules: per-thread allocation in units of 8, a
    warp's registers in units of 256), with the warp and block slots and the
    shared memory; (ctas, the limiting resource). Checked against
    cuOccupancyMaxActiveBlocksPerMultiprocessor on H100 at 1 / 2 / 4 / 8
    warps, 31 to 180 registers (6 of 6)."""
    dev = dev or DeviceLimits()
    r = min(REG_CEILING, max(1, int(math.ceil(regs / 8.0)) * 8))
    per_warp = -(-(r * 32) // REG_ALLOC_UNIT) * REG_ALLOC_UNIT
    warps_by_regs = (
        (dev.regs_per_sm // per_warp) // WARP_ALLOC_GRANULARITY * WARP_ALLOC_GRANULARITY
    )
    by = {
        "regs": max(1, warps_by_regs // warps),
        "warps": max(1, dev.warps_per_sm // warps),
        "blocks": dev.blocks_per_sm,
    }
    if shared:
        by["smem"] = max(1, dev.smem_per_sm // (shared + dev.smem_reserved_per_block))
    limit = min(by, key=lambda k: by[k])
    return by[limit], limit


def census(
    base: list[Any], kc: Any, p: Prior, dev: Any, limits: DeviceLimits | None = None
) -> dict[str, Any]:
    """The verdict-sensitivity record of one candidate (Fable, f_regs_prior
    section 3): the model's verdict at its assumed residency, the verdict
    at every residency 1..slots (the compiled n_regs reads its own off this
    table later), the prior's band [res(prior x BAND), res(prior / BAND)]
    and whether the verdict flips or the ratio enters the margin inside it,
    or the prior is past the register ceiling. Shadow: nothing decides on it."""
    import dataclasses as dc

    from . import cost

    t0 = time.time()
    limits = limits or DeviceLimits()
    warps = p.warps
    launches = len(base) - 1 - sum(k.epilogue for k in base)
    sides = sum(cost.time_bytes(k, dev) for k in base)
    sides += launches * cost.launch_bytes(dev)

    def verdict(k: Any) -> tuple[bool, float]:
        # one fusion_decision per residency: predicted_ratio's reading of it
        d = cost.fusion_decision(base, k, dev)
        mine = max(d.bytes, cost.latency_bytes(k, dev)) + d.added
        return d.profitable, round(mine / max(sides, 1.0), 3)

    d0 = cost.fusion_decision(base, kc, dev)
    assumed = cost.resident_per_sm(kc, dev)
    by: dict[int, tuple[bool, float]] = {}
    slots = min(limits.blocks_per_sm, max(1, limits.warps_per_sm // max(1, warps)))
    for r in range(1, slots + 1):
        by[r] = verdict(dc.replace(kc, residency_pin=r))
    r_lo = residency(p.regs * BAND, warps, 0, limits)[0]  # the band's pessimistic end
    r_hi = residency(p.regs / BAND, warps, 0, limits)[0]
    r_pt = residency(p.regs, warps, 0, limits)[0]
    v_lo, v_hi = by.get(min(r_lo, slots)), by.get(min(r_hi, slots))
    inside = lambda ratio: 1 / cost.MARGIN <= ratio <= cost.MARGIN  # noqa: E731
    reasons = []
    if v_lo and v_hi and v_lo[0] != v_hi[0]:
        reasons.append("flip")
    if v_lo and v_hi and (inside(v_lo[1]) != inside(v_hi[1])):
        reasons.append("margin")
    if p.regs > REG_CEILING:
        reasons.append("ceiling")
    if d0.profitable and by.get(min(r_pt, slots), (True,))[0] != d0.profitable:
        reasons.append("prior-point-declines")
    return {
        "verdict": d0.profitable,
        "ratio": verdict(kc)[1],
        "census_s": round(time.time() - t0, 4),
        "assumed_residency": assumed,
        "prior_regs": p.regs,
        "prior_residency": r_pt,
        "band_residency": [r_lo, r_hi],
        "band_verdicts": [v_lo, v_hi],
        "by_residency": {str(r): v for r, v in by.items()},
        "slots": slots,
        "probe": reasons,
    }


def dataset_dir() -> str | None:
    """The register dataset's directory (ST_REGISTER_DATASET_DIR); None, no
    dataset, unless the environment names one."""
    return os.environ.get("ST_REGISTER_DATASET_DIR") or None


# writes append_row could not make (a_weekend15 (4)): counted, said once, read
# by the harness into the run's manifest
WRITE_FAILURES = 0


def append_row(row: dict[str, Any]) -> str | None:
    """One row per (kernel, config) to a per-process shard of the register
    dataset; the path, None when the directory is not writable (counted in
    WRITE_FAILURES, a warning the first time)."""
    global WRITE_FAILURES
    d = dataset_dir()
    if d is None:
        return None
    try:
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"rows_{socket.gethostname()}_{os.getpid()}.jsonl")
        row = {"schema": SCHEMA, "time": time.time(), **row}
        with open(path, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        return path
    except OSError as e:
        WRITE_FAILURES += 1
        if WRITE_FAILURES == 1:
            log.warning(
                "schedule_tree: the register dataset at %s is not writable: %s", d, e
            )
        return None


def versions() -> dict[str, Any]:
    out: dict[str, Any] = {"torch": torch.__version__, "cuda": torch.version.cuda}
    try:
        import triton

        out["triton"] = triton.__version__
    except Exception:
        pass
    try:
        import subprocess

        from triton import knobs

        path = knobs.nvidia.ptxas.path
        text = subprocess.run(
            [path, "--version"], capture_output=True, text=True, timeout=20
        ).stdout
        out["ptxas"] = text.strip().splitlines()[-1] if text.strip() else path
    except Exception:
        pass
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(torch.cuda.current_device())
        out["device"] = p.name
        out["cc"] = f"{p.major}.{p.minor}"
    return out


def execution_from_record(rec: Any, config: dict[str, Any]) -> Execution:
    """The Execution of a shadow record's kernel under a config the record did
    not price (the compiled winner outside the candidate list), from the
    record's dims (static extents) and its Program's grid; collection mode
    only (the graph is gone, interpret.execution_of needs its sizevars)."""
    import sympy

    prog: Program = rec.program
    grid = {g.dim.name: g for g in prog.grid}
    looped = OrderedSet(
        [s.dim.name for s in _flatten(prog.body) if isinstance(s, Loop)]
    )
    extents, blocks, chunks, axes = {}, {}, {}, []
    for d in rec.dims:
        name = d["name"]
        extents[name] = int(sympy.sympify(d["extent"]))
        cfg = config.get(f"{name.upper()}BLOCK")
        if name in grid:
            g = grid[name]
            if g.chunk is not None:
                chunks[name] = int(sympy.sympify(g.chunk))
            blocks[name] = int(cfg) if cfg is not None else 1
        elif name in looped:
            blocks[name] = int(cfg) if cfg is not None else 1
        else:
            blocks[name] = extents[name]
        blocks[name] = max(1, min(blocks[name], extents[name]))
    programs = 1
    for name in grid:
        programs *= -(-extents[name] // max(1, chunks.get(name, blocks[name])))
    axes = [
        d["name"]
        for d in sorted(
            (d for d in rec.dims if d.get("axis") is not None), key=lambda d: d["axis"]
        )
    ]
    emitted = OrderedSet(
        b for a, b in rec.args.items() if a.startswith(("out_ptr", "in_out_ptr"))
    )
    removed = OrderedSet(
        s.buf.name
        for s in _flatten(prog.body)
        if isinstance(s, Store)
        and s.buf.role != "workspace"
        and s.buf.name not in emitted
    )

    return Execution(
        blocks,
        axes,
        extents,
        programs,
        int(config.get("num_warps", 4) or 4),
        chunks,
        OrderedSet(removed),
    )


_PROBES: dict[tuple[str, str], dict[str, Any]] = {}


def _resource_usage(kernel: Any) -> dict[str, Any]:
    """REG / SHARED / LOCAL of a compiled kernel's cubin by cuobjdump
    (Triton's own binary dir, else the toolkit's); n_spills as Triton
    counts it, the local (spill) bytes over 4."""
    import re
    import shutil
    import subprocess
    import tempfile

    cubin = getattr(kernel, "cubin_raw", None)
    if cubin is None:
        cubin = (getattr(kernel, "asm", None) or {}).get("cubin")
    if not cubin:
        return {}
    tool = None
    try:
        from triton import knobs

        tool = os.path.join(os.path.dirname(knobs.nvidia.ptxas.path), "cuobjdump")
    except Exception:
        tool = None
    if not tool or not os.path.exists(tool):
        tool = shutil.which("cuobjdump")
    if not tool:
        return {}
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
        f.write(cubin)
        path = f.name
    try:
        text = subprocess.run(
            [tool, "-res-usage", path], capture_output=True, text=True, timeout=60
        ).stdout
    finally:
        os.unlink(path)
    m = re.search(r"REG:(\d+).*?SHARED:(\d+).*?LOCAL:(\d+)", text, re.DOTALL)
    if not m:
        return {}
    reg, shared, local = (int(x) for x in m.groups())
    return {
        "n_regs": reg,
        "static_shared": shared,
        "n_spills": local // 4,
        "local_bytes": local,
        "source": "cuobjdump",
    }


def pin_config(src: str, config: dict[str, Any]) -> str:
    """The kernel text with the config frozen into its inductor_meta
    (triton_heuristics reads `frozen_config`: one config, no lookup table,
    no coordinate descent, no R-block scaling)."""
    # every constexpr the priced config names (blocks, RSPLIT_SIZE, NUM_STAGES, ...)
    frozen = {
        k: int(v)
        for k, v in config.items()
        if isinstance(v, int) and not isinstance(v, bool)
    }
    frozen.setdefault("num_warps", 4)
    frozen.setdefault("num_stages", 1)
    marker = "inductor_meta={"
    if marker not in src:
        raise ValueError("no inductor_meta in the kernel text")
    # an earlier frozen choice (the arbiter's) gives way to this one
    src = unpin_config(src)
    return src.replace(marker, f"inductor_meta={{'frozen_config': {frozen!r}, ", 1)


def unpin_config(src: str) -> str:
    """The kernel text without a frozen config: the autotuner runs its list.
    The key may lead inductor_meta (pin_config) or end it (TritonKernel)."""
    import re

    def drop(m: re.Match[str]) -> str:
        return ", " if m.group(1) and m.group(2) else ""

    return re.sub(r"(, )?'frozen_config': \{[^{}]*\}(, ?)?", drop, src, count=1)


def probe(
    src: str, config: dict[str, Any], device: torch.device | None = None
) -> dict[str, Any]:
    """Compile one kernel at one config and read ptxas's registers, spills
    and shared memory: the kernel text pinned to the config, loaded as its
    own module, precompiled warm-cache-only (Triton's compile, no launcher,
    no CUDA context), the static launcher's metadata read off the result.
    Cached by (source hash, config) for the process. Never raises: an
    error is the record."""
    import hashlib
    import time as _time

    from ..codecache import PyCodeCache
    from ..utils import Placeholder

    key = (hashlib.sha256(src.encode()).hexdigest(), json.dumps(config, sort_keys=True))
    if key in _PROBES:
        return dict(_PROBES[key], cached=True)
    t0 = _time.time()
    rec: dict[str, Any] = {"config": dict(config), "src_hash": key[0][:16]}
    try:
        text = pin_config(src.replace(str(Placeholder.KERNEL_NAME), "triton_0"), config)
        mod = PyCodeCache.load(text)
        at = mod.triton_0
        at.precompile(warm_cache_only=True)
        results = list(getattr(at, "compile_results", []) or [])
        if len(results) != 1:
            raise RuntimeError(f"{len(results)} compile results for one frozen config")
        res = results[0]
        got = {
            **{k: int(v) for k, v in res.config.kwargs.items()},
            "num_warps": res.config.num_warps,
            "num_stages": res.config.num_stages,
        }
        want = {
            k: int(v)
            for k, v in config.items()
            if isinstance(v, int) and not isinstance(v, bool)
        }
        want.setdefault("num_warps", 4)
        want.setdefault("num_stages", 1)
        mismatch = {k: (want[k], got.get(k)) for k in want if got.get(k) != want[k]}
        if mismatch:
            raise RuntimeError(
                f"compiled config differs from the pinned one: {mismatch}"
            )
        k = res.kernel
        meta = getattr(k, "metadata", None)
        rec.update(
            n_regs=getattr(k, "n_regs", None),
            n_spills=getattr(k, "n_spills", None),
            # the launch's shared allocation (Triton's metadata; dynamic
            # shared included), what the residency rule reads
            shared=getattr(k, "shared", None)
            if getattr(k, "shared", None) is not None
            else getattr(meta, "shared", None),
            kernel_hash=getattr(k, "hash", None),
            compiled_config=got,
        )
        if rec["n_regs"] is None:
            # a plain CompiledKernel reads its counts at launch (a CUDA
            # context); cuobjdump reads registers and spills off the cubin,
            # and the cubin's static shared memory, kept apart from the launch's
            usage = _resource_usage(k)
            rec["n_regs"] = usage.get("n_regs")
            rec["n_spills"] = usage.get("n_spills")
            rec["static_shared"] = usage.get("static_shared")
            rec["local_bytes"] = usage.get("local_bytes")
            if rec["shared"] is None:
                rec["shared"] = usage.get("static_shared")
        if rec["n_regs"] is None:
            raise RuntimeError("the compile result carries no register count")
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    rec["probe_s"] = round(_time.time() - t0, 3)
    _PROBES[key] = rec
    return dict(rec, cached=False)
