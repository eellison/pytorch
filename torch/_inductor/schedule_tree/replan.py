"""Lone re-plan (config.triton.schedule_tree_lone_replan): a kernel the
regular fuser left as it is, re-planned by the tree. Only a kernel whose
Inductor-shaped program has a structural reason to change is planned past
the precheck (`repeated_passes`): more than one loop over the same dim, or a
read-back of a buffer stored in an earlier loop. Every other kernel keeps
Inductor's codegen at the cost of one lowering."""

from __future__ import annotations

import collections
import logging
from typing import Any, TYPE_CHECKING

from torch._dynamo.utils import counters
from torch.utils._ordered_set import OrderedSet

from .fusion import _ineligible, _members, plan_or_decline
from .loopir import Barrier, Loop, Program, walk


if TYPE_CHECKING:
    from ..scheduler import BaseSchedulerNode, Scheduler

log = logging.getLogger(__name__)


def repeated_passes(prog: Program) -> str | None:
    """Why the program is a re-plan candidate, or None: a dim looped over
    more than once (one pass over the data per loop), or a buffer read back
    from an earlier loop (TritonKernel's invalidated store, a Barrier)."""
    stmts = list(walk(prog.body))
    loops = collections.Counter(s.dim.name for s in stmts if isinstance(s, Loop))
    repeated = sorted(f"{d} x{n}" for d, n in loops.items() if n > 1)
    if repeated:
        return f"loops over {', '.join(repeated)}"
    reloads = sorted(OrderedSet([s.buf.name for s in stmts if isinstance(s, Barrier)]))
    if reloads:
        return f"reloads {', '.join(reloads)}"
    return None


def replan_lone(scheduler: Scheduler, node: BaseSchedulerNode, backend: Any) -> bool:
    """Emit `node` through the tree when a re-plan pays; False leaves it to
    the caller (Inductor's codegen, or the mode's own tree path)."""
    snodes = _members(node)
    if _ineligible(scheduler, node) is not None:
        return False
    if not any(s.is_reduction() for s in snodes):
        return False
    base, _ = plan_or_decline(scheduler, snodes, inductor_only=True)
    if base is None or base.emitter is None:
        return False
    reason = repeated_passes(base.emitter.p)
    if reason is None:
        counters["inductor"]["schedule_tree_lone_skipped"] += 1
        return False
    counters["inductor"]["schedule_tree_lone_candidate"] += 1
    log.debug("schedule_tree: lone %s: %s", node.get_name(), reason)
    return False


__all__ = ["repeated_passes", "replan_lone"]
