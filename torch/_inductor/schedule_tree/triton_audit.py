"""What Triton made of a tree kernel: the compiled artifacts read for the
costs the tree's own text hides (mbl_feed's `_8`: a [1, 1, 1] value crossing
sibling trees made Triton convert 2048-wide broadcast operands through shared
memory, 1540 st.shared and 103 bar.sync for 4 and 7 in the scalar spelling,
13x the row). A standing check: wide ttg.convert_layout, shared-memory
allocation or stores a reduction does not explain, and register spills are
hits; a hit is a bug unless whitelisted with a reason. Read from Triton's
cache directory (TRITON_CACHE_DIR) after the kernel compiled.
"""

from __future__ import annotations

import dataclasses
import glob
import math
import os
import re
from pathlib import Path
from typing import Any

from torch.utils._ordered_set import OrderedSet


WIDE = (
    1024  # elements: a convert_layout of a tensor this wide moves through shared memory
)
# shared-memory stores a cross-warp reduce / scan / sort legitimately makes,
# per such op, before the count is a hit (a 4-warp reduce of one tile stores
# a few values per warp; mbl's conversions stored thousands)
SHARED_STORES_PER_REDUCE = 64


@dataclasses.dataclass
class Metrics:
    kernel: str
    wide_converts: int = 0  # ttg.convert_layout of a tensor of WIDE+ elements
    widest_convert: int = 0  # elements
    # the wide conversions whose result a tt.store writes: Triton lays a load
    # by the longest per-thread run any access of its order has (8 elements of
    # an f16 read) and a store by its own 128 bits (4 of f32), so a kernel
    # reading a narrower type than it stores converts every stored tile
    store_converts: int = 0
    converts: int = 0
    local_allocs: int = 0  # ttg.local_alloc
    reduces: int = 0  # tt.reduce + tt.scan + tt.sort (shared memory users)
    st_shared: int = 0  # PTX st.shared
    bar_sync: int = 0  # PTX bar.sync
    # tt.reduce over an axis that is not the layout's fastest and spans more
    # than one warp: a cross-warp reduce of a strided axis through shared
    # memory on every trip (908's 84a4 / 42c6: 2.6M wavefronts); Inductor's
    # kernel reduces such an axis in a register loop
    cross_warp_reduces: int = 0  # reduces of an axis no thread holds two elements of
    max_reduce_warps: int = 0  # the most warps such a reduce spans
    n_regs: int | None = None
    n_spills: int | None = None
    found: bool = True

    def hits(self, whitelist: dict[str, str] | None = None) -> list[str]:
        """The findings; a whitelisted kernel (name pattern -> reason) has none."""
        if whitelist:
            if any(re.search(pat, self.kernel) for pat in whitelist):
                return []
        out = []
        # a wide conversion a store writes is the store's own and one more is
        # a column reduce's (Inductor's own kernels have both); two or more of
        # the rest, or any with the shared-memory traffic of a per-element
        # conversion, is the mbl shape
        excess = self.st_shared > SHARED_STORES_PER_REDUCE * max(1, self.reduces)
        loose = self.wide_converts - self.store_converts
        if loose >= 2 or (self.wide_converts and excess):
            out.append(
                f"wide convert_layout x{self.wide_converts} (widest {self.widest_convert} elements, st.shared {self.st_shared})"
            )
        elif excess:
            out.append(f"st.shared x{self.st_shared} for {self.reduces} reduce ops")
        if self.local_allocs and not self.reduces:
            out.append(f"local_alloc x{self.local_allocs} with no reduce")
        if self.n_spills:
            out.append(f"{self.n_spills} spills at {self.n_regs} regs")
        if self.cross_warp_reduces and self.max_reduce_warps >= 8:
            # a row reduce across 4 warps is Inductor's own spelling; 8 or 16
            # warps meeting through shared memory on a strided axis every trip
            # is 908's 84a4 / 42c6 (new_hits drops it where Inductor's own
            # column reduce does the same)
            out.append(
                f"cross-warp reduce over a non-fastest axis x{self.cross_warp_reduces}"
                f" ({self.max_reduce_warps} warps)"
            )
        return out

    def kinds(self) -> OrderedSet[str]:
        """The hit kinds, for the comparison with Inductor's kernels of the
        same nodes: a kind both sides show is the nodes', not the tree's."""
        return OrderedSet(
            h.split(" x")[0].split(" at ")[0].strip("0123456789 ") for h in self.hits()
        )

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _roots(cache_dir: str | None) -> list[str]:
    """Where Triton's artifacts of this process can be: the given directory,
    TRITON_CACHE_DIR, and Inductor's cache root (force_disable_caches
    compiles under a fresh temp dir there, kept: compile_fx.with_fresh_cache_if_config)."""
    from ..runtime.cache_dir_utils import cache_dir as inductor_cache_dir

    out = [d for d in (cache_dir, os.environ.get("TRITON_CACHE_DIR")) if d]
    out.append(inductor_cache_dir())
    return list(dict.fromkeys(out))


def _artifact(
    cache_dir: str | None, name: str, ext: str, kernel_hash: str | None
) -> str | None:
    """The kernel's artifact: the compiled kernel's own hash directory when
    known, else the newest file of the name under the roots."""
    for root in _roots(cache_dir):
        if kernel_hash:
            exact = glob.glob(
                os.path.join(root, "**", kernel_hash, name + ext), recursive=True
            )
            if exact:
                return exact[0]
    if kernel_hash:
        # the winner is known but its artifact is not: no other compile of the
        # name stands in for it (a losing config's text would be audited
        # against the winner's registers)
        return None
    files = [
        f
        for root in _roots(cache_dir)
        for f in glob.glob(os.path.join(root, "**", name + ext), recursive=True)
    ]
    return max(files, key=os.path.getmtime) if files else None


def _tensor_numel(text: str) -> int:
    m = re.search(r"tensor<((?:\d+x)+)", text)
    if not m:
        return 1
    return math.prod(int(x) for x in m.group(1).split("x") if x)


def metrics_of(kernel: str, ttgir: str, ptx: str) -> Metrics:
    m = Metrics(kernel)
    stored = OrderedSet(re.findall(r"\btt\.store %[^,\s]+, (%[^,\s]+)", ttgir))
    for line in ttgir.splitlines():
        if "ttg.convert_layout" in line:
            m.converts += 1
            n = _tensor_numel(line)
            if n >= WIDE:
                m.wide_converts += 1
                m.widest_convert = max(m.widest_convert, n)
                m.store_converts += line.split("=")[0].strip() in stored
    m.local_allocs = len(re.findall(r"\bttg\.local_alloc\b", ttgir))
    m.reduces = len(re.findall(r"\btt\.(reduce|scan|sort)\b", ttgir))
    layouts = {
        name: (spt.split(","), tpw.split(","), warps.split(","))
        for name, spt, tpw, warps in re.findall(
            r"(#\w+) = #ttg\.blocked<\{sizePerThread = \[([^\]]*)\], threadsPerWarp = \[([^\]]*)\],"
            r" warpsPerCTA = \[([^\]]*)\]",
            ttgir,
        )
    }
    for axis, lay in re.findall(
        r'"tt\.reduce"\(.*?<\{axis = (\d+) : i32\}>.*?\}\) : \(tensor<[^>]*?, (#\w+)>',
        ttgir,
        re.DOTALL,
    ):
        spt, tpw, warps = layouts.get(lay, ([], [], []))
        a = int(axis)
        if len(warps) > a and len(tpw) > a and len(spt) > a:
            # the reduced axis holds one element per thread and one thread per
            # warp: every pair meets through shared memory, across the warps
            # (908's 84a4 / 42c6 at 16 warps); a row reduce lays the warp's
            # threads along the axis and combines in registers first
            n = int(warps[a].strip() or 1)
            if (
                n > 1
                and int(tpw[a].strip() or 1) == 1
                and int(spt[a].strip() or 1) == 1
            ):
                m.cross_warp_reduces += 1
                m.max_reduce_warps = max(m.max_reduce_warps, n)
    m.st_shared = len(re.findall(r"\bst\.shared", ptx))
    m.bar_sync = len(re.findall(r"\bbar\.sync", ptx))
    return m


def audit(
    cache_dir: str | None, kernels: list[str], launchers: dict[str, Any] | None = None
) -> list[Metrics]:
    """Metrics per kernel from Triton's artifacts (the winning compile's own
    directory when `launchers` names it, else the newest of the name);
    `launchers`: name -> (winning launcher, its kernel hash) from launchers_of."""
    out = []
    for name in kernels:
        l, h = (launchers or {}).get(name, (None, None))
        t, p = (
            _artifact(cache_dir, name, ".ttgir", h),
            _artifact(cache_dir, name, ".ptx", h),
        )
        if t is None or p is None:
            out.append(Metrics(name, found=False))
            continue
        m = metrics_of(name, Path(t).read_text(), Path(p).read_text())
        if l is not None:
            m.n_regs = getattr(l, "n_regs", None)
            m.n_spills = getattr(l, "n_spills", None)
        out.append(m)
    return out


def launchers_of(modules: list[Any]) -> dict[str, tuple[Any, str | None]]:
    """kernel name -> (winning launcher, the compiled kernel's hash) over
    loaded Inductor modules (the kernels must have run once: the autotuner
    picked its launcher)."""
    from ..runtime.triton_heuristics import CachingAutotuner

    out: dict[str, tuple[Any, str | None]] = {}
    for mod in modules:
        for name, obj in vars(mod).items():
            if not isinstance(obj, CachingAutotuner) or not getattr(
                obj, "launchers", None
            ):
                continue
            launcher = obj.launchers[0]
            # the winner's cache directory: the launcher's cache_hash (the
            # base32 path key Triton names the directory by), else the key of
            # its compile result's kernel hash
            h = getattr(launcher, "cache_hash", None)
            if not h:
                cfg = launcher.config
                results = [
                    r
                    for r in getattr(obj, "compile_results", [])
                    if getattr(r, "config", None) is cfg
                ]
                raw = (
                    getattr(getattr(results[0], "kernel", None), "hash", None)
                    if results
                    else None
                )
                if raw:
                    from ..runtime.runtime_utils import triton_hash_to_path_key

                    h = triton_hash_to_path_key(raw)
            out[name] = (launcher, h)
    return out


def new_hits(tree: list[Metrics], inductor: list[Metrics]) -> list[tuple[str, str]]:
    """(kernel, hit) of the tree's kernels whose hit kind no Inductor kernel
    of the same nodes shows: the bugs, or the whitelist's next entries."""
    seen: OrderedSet[str] = OrderedSet()
    for m in inductor:
        seen |= m.kinds()
    out = []
    for m in tree:
        for h in m.hits():
            kind = h.split(" x")[0].split(" at ")[0].strip("0123456789 ")
            if kind not in seen:
                out.append((m.kernel, h))
    return out


def report(tree: list[Metrics], inductor: list[Metrics]) -> str:
    """The tree's kernels beside Inductor's for the same nodes, one table."""
    rows = [
        "| kernel | side | wide converts | converts | local_alloc | reduces | st.shared | bar.sync | regs | spills | hits |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for side, ms in (("tree", tree), ("inductor", inductor)):
        for m in ms:
            rows.append(
                f"| {m.kernel[:60]} | {side} | {m.wide_converts} | {m.converts} | {m.local_allocs} | {m.reduces} | {m.st_shared} | {m.bar_sync} | {m.n_regs} | {m.n_spills} | {'; '.join(m.hits()) or '-'} |"
            )
    return "\n".join(rows)
