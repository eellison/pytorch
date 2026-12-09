"""Half-precision edges a tree kernel may not narrow.

Inductor computes fp16 / bf16 values in fp32, and a reader fused into its
writer's kernel takes the fp32 value (the store cache), never the rounding
at the buffer. A tree kernel hands such a reader the rounded buffer when it
cuts the edge (the reader left outside: a lowering-split finalize finished
by the wrapper's `.to(dtype)` or view `copy_`) or reads the buffer back from
a sibling region. The edge is protected by what the reader gets in
Inductor's own kernels (`feed`), not by the group and the dtype alone: a
reader Inductor already serves from memory (another kernel, an indirect
load, a cache invalidated at a loop's exit, stock mix-order's wrapper
finalize ahead of its epilogue) sees the rounding either way. Where
Inductor's kernel cannot be asked the edge is unknown, and unknown refuses:
conservative, not exact.
"""

from __future__ import annotations

import itertools
import logging
import weakref
from typing import Any, TYPE_CHECKING

import torch
from torch.utils._ordered_set import OrderedSet

from .. import config, metrics
from ..virtualized import V


if TYPE_CHECKING:
    from collections.abc import Iterable

    from ..scheduler import BaseSchedulerNode, Scheduler
    from .loopir import Program

log = logging.getLogger(__name__)

REASON = "narrows an internal edge"
HALF = (torch.float16, torch.bfloat16)

Loads = OrderedSet[tuple[str, str]]
# scheduler -> id(group) -> (the group, the (reader, buffer) memory loads of
# Inductor's kernel for it; None: the kernel could not be asked)
_loads: weakref.WeakKeyDictionary[Scheduler, dict[int, tuple[Any, Loads | None]]] = (
    weakref.WeakKeyDictionary()
)


def enabled() -> bool:
    # the forwarded value and the buffer differ only where a half value is
    # computed in fp32 and no cast is emulated (lower.forwarded)
    return config.triton.codegen_upcast_to_fp32 and not config.emulate_precision_casts


def _group(scheduler: Scheduler, name: str) -> Any:
    """Inductor's fusion group of a node: the post-pass's snapshot, or the
    scheduler's own where the post-pass did not run (replace mode)."""
    from .fusion import inductor_groups

    node = scheduler.name_to_node.get(name)
    group = inductor_groups.get(id(scheduler), {}).get(name)
    if group is None or all(s is not node for s in group.get_nodes()):
        group = scheduler.name_to_fused_node.get(name)
    return group


def _stock_loads(scheduler: Scheduler, group: Any) -> Loads | None:
    """The (reader node, buffer) memory loads of the kernel Inductor emits
    for a plain fused group (every TritonKernel.load; a store-cache hit is
    not one), from the kernel's body alone, built by a scheduling of the
    backend's type whose kernel records them. Asked before a member's body
    changes (fusion._try_fuse warms the pair's groups ahead of the unsplit
    attempt) and kept for the scheduler's life."""
    from ..scheduler import FusedSchedulerNode
    from .fusion import _loops_merged, _triton_backend
    from .realization import PlanningFeatures

    cache = _loads.setdefault(scheduler, {})
    hit = cache.get(id(group))
    if hit is not None and hit[0] is group:
        return hit[1]
    loads: Loads | None = None
    nodes = group.get_nodes()
    device = group.get_device()
    backend = _triton_backend(scheduler, group)
    plain = type(group) is FusedSchedulerNode and not config.triton.multi_kernel
    if plain and backend is not None and not any(n.is_template() for n in nodes):
        seen: Loads = OrderedSet()

        class Recording(backend.kernel_type):  # type: ignore[name-defined, misc]
            def __init__(self, tiling: Any, features: Any, **kwargs: Any) -> None:
                f = (features.node_schedule, features.numel, features.reduction_numel)
                planned = PlanningFeatures(*f, features.coalesce_analysis)
                super().__init__(tiling, features=planned, **kwargs)

            def load(self, name: str, index: Any) -> Any:
                seen.add((self.current_node.get_name(), name))
                return super().load(name, index)

        class Probe(type(backend)):  # type: ignore[misc]
            kernel_type = Recording

        count = metrics.generated_kernel_count
        ws_start = next(V.graph.workspace_id)
        try:
            with V.graph.set_current_device(device), _loops_merged(scheduler, group):
                Probe(scheduler).kernel_from_nodes(nodes)
            loads = seen
        except Exception:
            name = group.get_name()
            log.debug("schedule_tree: no Inductor body for %s", name, exc_info=True)
        finally:
            metrics.generated_kernel_count = count
            V.graph.workspace_id = itertools.count(ws_start)
    cache[id(group)] = (group, loads)
    return loads


def feed(scheduler: Scheduler, buf: str, reader: str) -> tuple[str, str]:
    """How Inductor's own kernels hand `buf` to the node `reader`: "memory"
    (the rounded buffer), "forwarded" (the compute-precision value) or
    "unknown"; with the name of the kernel that holds both ends."""
    from ..scheduler import FusedMixOrderReductions, MixOrderReduction

    sbuf = scheduler.name_to_buf.get(buf)
    writer = None if sbuf is None else sbuf.defining_op
    if writer is None:
        return "memory", ""
    group = _group(scheduler, writer.get_name())
    if group is None or group is not _group(scheduler, reader):
        return "memory", ""
    name = group.get_name()
    if isinstance(group, FusedMixOrderReductions):
        # node2's reductions are finished by the wrapper and its epilogue is
        # a kernel of its own (SIMDScheduling.codegen_mix_order_reduction)
        col = writer.is_reduction() and any(
            s is writer for s in group.node2.get_nodes()
        )
        return ("memory", "") if col else ("unknown", name)
    reads = [d.name for d in writer.read_writes.reads]
    first = scheduler.name_to_buf.get(reads[0]) if len(reads) == 1 else None
    stage1 = None if first is None else first.defining_op
    if stage1 is not None and MixOrderReduction.is_split_reduction(stage1):
        # stock mix-order drops a lowering-split pair's second stage and
        # binds its buffer in the wrapper: every reader loads it
        if isinstance(_group(scheduler, stage1.get_name()), FusedMixOrderReductions):
            return "memory", ""
    loads = _stock_loads(scheduler, group)
    if loads is None:
        return "unknown", name
    if (reader, buf) not in loads:
        return "forwarded", name
    # loaded and read at one address: that read is the load; several may mix
    deps = scheduler.name_to_node[reader].read_writes.reads
    return (
        ("memory", "") if sum(d.name == buf for d in deps) == 1 else ("unknown", name)
    )


def _half(name: str) -> torch.dtype | None:
    try:
        dtype = V.graph.get_dtype(name)
    except KeyError:
        return None
    return dtype if dtype in HALF else None


def _edge(scheduler: Scheduler, buf: str, reader: str, verb: str) -> str | None:
    dtype = _half(buf)
    if dtype is None or reader not in scheduler.name_to_node:
        return None
    how, kernel = feed(scheduler, buf, reader)
    if how == "memory":
        return None
    fed = (
        "forwarded at compute precision"
        if how == "forwarded"
        else "of unknown provenance"
    )
    return f"{REASON}: {buf} ({dtype}) {verb} {reader}, {fed} in Inductor's kernel {kernel}"


def read_back(prog: Program) -> list[tuple[str, str]]:
    """The (half buffer, member) reads of `prog` that take a store of the
    kernel back from memory: the member gets the rounded value there, the
    fp32 one in a text of the same node that forwards the store."""
    if not enabled():
        return []
    reloads = prog.reloads.items()
    return sorted((buf, r) for buf, readers in reloads if _half(buf) for r in readers)


def cut(
    scheduler: Scheduler, bufs: Iterable[str], inside: Iterable[str] = ()
) -> str | None:
    """The first protected edge from a buffer of `bufs` to a reader that is
    not one of `inside`: a kernel that writes the buffers and holds only
    those nodes leaves the reader the rounded buffer."""
    if not enabled():
        return None
    held = OrderedSet(inside)
    for buf in bufs:
        sbuf = scheduler.name_to_buf.get(buf)
        for u in () if sbuf is None else sbuf.users:
            if u.is_weak or u.get_name() in held:
                continue
            why = _edge(scheduler, buf, u.get_name(), "feeds")
            if why is not None:
                return why
    return None


def warm(scheduler: Scheduler, snodes: Iterable[BaseSchedulerNode]) -> None:
    """Ask Inductor's kernels for the half edges inside the groups of
    `snodes` now, while their bodies are Inductor's."""
    if not enabled():
        return
    for s in snodes:
        for out in s.get_outputs():
            for u in out.users:
                if not u.is_weak:
                    _edge(scheduler, out.get_name(), u.get_name(), "feeds")


def check(
    scheduler: Scheduler,
    snodes: list[BaseSchedulerNode],
    renames: dict[str, str],
    prog: Program,
) -> str | None:
    """A planned kernel's first narrowed edge: a buffer it writes (its own,
    or an absorbed finalize's through a rename: the wrapper's `.to(dtype)` /
    view `copy_`) with a protected reader outside it, or a buffer a member
    reads back from a sibling region where Inductor forwarded it."""
    if not enabled():
        return None
    inside = [s.get_name() for s in snodes]
    written = []
    for s in snodes:
        for out in s.get_outputs():
            name = renames.get(out.get_name(), out.get_name())
            sbuf = scheduler.name_to_buf.get(name)
            if sbuf is not None and sbuf.defining_op is not None:
                inside.append(sbuf.defining_op.get_name())
            written.append(name)
    why = cut(scheduler, written, inside)
    if why is not None:
        return why
    for buf, readers in prog.reloads.items():
        for reader in readers:
            why = _edge(scheduler, buf, reader, "is read back by")
            if why is not None:
                return why
    return None
