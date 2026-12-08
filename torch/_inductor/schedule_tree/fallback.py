"""A lowering that fails with the planner on is run again with it off, so a
kernel only the planner makes cannot turn a compile that works without it into
a user error. config.triton.schedule_tree_strict raises instead; every
fallback is counted and written to trace_structured."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
from concurrent.futures import CancelledError
from typing import TYPE_CHECKING

from torch._dynamo.exc import ShortenTraceback, SkipFrame
from torch._dynamo.utils import counters
from torch._logging import trace_structured

from .. import config, metrics
from ..async_compile import CompiledTritonKernels
from ..triton_bundler import TritonBundler
from ..virtualized import V


if TYPE_CHECKING:
    from collections import Counter
    from collections.abc import Callable

    from ..output_code import OutputCode

log = logging.getLogger(__name__)

FALLBACK_COUNTER = "schedule_tree_fallbacks"


class OrderError(AssertionError):
    """The planner's schedule has a kernel ahead of a writer it reads: a
    planner bug that gives a wrong result where it is not caught, so it is a
    compile error with or without schedule_tree_strict, never a retry."""


# compiler control flow and a cancelled compile job are no lowering failure
_PASS_THROUGH = (ShortenTraceback, SkipFrame, CancelledError, OrderError)


@dataclasses.dataclass
class TreeKernel:
    name: str
    # the shadow log's digest of the kernel text
    digest: str
    # the member node names: the decision id of the arbiter's records
    region: list[str]


# the tree kernels the lowering in flight has defined (the fallback record)
tree_kernels: list[TreeKernel] = []


def note_tree_kernel(name: str, src: str, region: list[str]) -> None:
    digest = hashlib.sha256(src.encode()).hexdigest()[:16]
    tree_kernels.append(TreeKernel(name, digest, region))


@dataclasses.dataclass
class _Snapshot:
    """The process-wide counts a failed attempt leaves behind. Restored, never
    zeroed: they also hold earlier compiles."""

    metric_ints: dict[str, int]
    metric_lists: dict[str, int]
    inductor_counters: Counter[str]
    bundler_entries: int
    bundler_autotuners: int

    @staticmethod
    def take() -> _Snapshot:
        fields = {k: v for k, v in vars(metrics).items() if not k.startswith("_")}
        return _Snapshot(
            {k: v for k, v in fields.items() if type(v) is int},
            {k: len(v) for k, v in fields.items() if type(v) is list},
            counters["inductor"].copy(),
            len(TritonBundler._entries or ()),
            len(TritonBundler._static_autotuners or ()),
        )

    def restore(self) -> None:
        for k, v in self.metric_ints.items():
            setattr(metrics, k, v)
        for k, n in self.metric_lists.items():
            del getattr(metrics, k)[n:]
        fallbacks = counters["inductor"][FALLBACK_COUNTER]
        counters["inductor"].clear()
        counters["inductor"].update(self.inductor_counters)
        if fallbacks:
            counters["inductor"][FALLBACK_COUNTER] = fallbacks
        if TritonBundler._entries is not None:
            del TritonBundler._entries[self.bundler_entries :]
        if TritonBundler._static_autotuners is not None:
            del TritonBundler._static_autotuners[self.bundler_autotuners :]


def _record(error: Exception) -> None:
    # a compile job's error is a traceback: its last line names the failure
    lines = [l for l in f"{type(error).__name__}: {error}".splitlines() if l.strip()]
    payload = json.dumps(
        {
            "error": lines[0][:600],
            "last_line": lines[-1][:600],
            "tree_kernels": [dataclasses.asdict(k) for k in tree_kernels],
        }
    )
    trace_structured(
        "artifact",
        metadata_fn=lambda: {"name": "schedule_tree_fallback", "encoding": "json"},
        payload_fn=lambda: payload,
    )
    log.warning("schedule_tree: planner-on lowering failed, retried off: %s", payload)


def lower_with_fallback(lower: Callable[[], OutputCode]) -> OutputCode:
    """`lower` builds a GraphLowering and compiles it; it must be safe to call
    twice (the FX passes that edit the graph module in place run before it)."""
    from torch._functorch._aot_autograd.autograd_cache import (
        should_bundle_autograd_cache,
    )

    tree_kernels.clear()
    if config.triton.schedule_tree_strict:
        return lower()
    no_fallback = None
    if should_bundle_autograd_cache():
        # it stores the result whatever it is marked as, and a fallback must
        # never be served from a cache
        no_fallback = "a bundled autograd cache would store the result"
    elif V.aot_compilation and config.aot_inductor.use_runtime_constant_folding:
        # split_const_gm, inside `lower`: a second call would find the
        # constants already folded
        no_fallback = "runtime constant folding splits the graph in place"
    snapshot = _Snapshot.take()
    try:
        return lower()
    except _PASS_THROUGH:
        raise
    except Exception as error:
        if no_fallback is not None:
            text = f"schedule_tree: no fallback: {no_fallback}\n{type(error).__name__}: {error}"
            raise RuntimeError(text).with_traceback(error.__traceback__) from error
        snapshot.restore()
        # a failed future is never removed and a pending one is of unknown
        # state: the retry submits its kernels afresh
        CompiledTritonKernels.cache_clear()
        try:
            with config.patch({"triton.schedule_tree_fusion": False}):
                output = lower()
        except _PASS_THROUGH:
            raise
        except Exception as retry_error:
            # InductorError keeps only the error it wraps
            log.error("schedule_tree: planner-on lowering failed first", exc_info=error)
            raise retry_error from error
        counters["inductor"][FALLBACK_COUNTER] += 1
        _record(error)
        output._schedule_tree_fallback = True
        return output
