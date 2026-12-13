"""Additive post-pass over the scheduler's node list.

After the regular fuser is done, adjacent kernels that share data but were
kept apart for structural reasons (their (numel, rnumel) groups differ) are
offered to the schedule tree: structure, legality, realization and a dry-run
lowering all have to accept; otherwise everything stays exactly as it was.
Accepted candidates become a ScheduleTreeFusedNode, which is emitted through
the tree's own Triton emitter.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import gc
import itertools
import logging
import math
import os
import re
import string
import sys
import time
import traceback
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple, TYPE_CHECKING
from typing_extensions import Self

import sympy

import torch
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv, Identity, Mod, ModularIndexing

from .. import config, ir, metrics
from ..runtime.hints import DeviceProperties
from ..runtime.runtime_utils import next_power_of_2
from ..scheduler import (
    BaseSchedulerNode,
    FusedMixOrderReductions,
    FusedSchedulerNode,
    init_group_node,
    MixOrderReduction,
    NodeUser,
    NopKernelSchedulerNode,
    Scheduler,
    SchedulerNode,
    StarDep,
    WeakDep,
)
from ..utils import aggregate_origins, Placeholder, prefix_is_reduction, sympy_product
from ..virtualized import V
from . import cost, fallback, invariants, precision
from .configs import lane_floor, persistent_fits, persistent_programs
from .loopir import (
    defs,
    Fold,
    live_statements,
    Load,
    Loop,
    Masked,
    Op,
    or_of_bool_sum,
    Program,
    reads,
    Reduce,
    Store,
    verify_combo,
    walk,
)
from .lower import lower, RANDOM_OPS
from .realization import (
    _forced_finalize,
    _forced_form,
    _lane_accesses,
    _lane_atom,
    _lane_group,
    access_bytes,
    collapsed,
    inductor_shape_reason,
    PlanningFeatures,
    Realization,
    realize_inductor,
    split_chunk,
    structure_programs,
    tensor_axes,
    unconfigured,
)
from .regs import pin_config, unpin_config
from .retile import group_gain
from .structure import (
    alias_chain,
    AtomLoop,
    contiguous_atom,
    Kernel,
    Member,
    node_cuts,
    Partition,
    shared_cmp_memo,
    splittable,
)
from .triton_emit import Emitter, NO_INDEX_BOUNDS, TreeComboKernel


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from ..codegen.triton import TritonScheduling
    from ..dependencies import Dep
    from .cost import Decision, KernelCost

log = logging.getLogger(__name__)
WINDOW = 4  # how far ahead in the schedule a partner may be
# Interim: Inductor's mix-order node is a pair member of the post-pass, priced
# as the kernel the planner emits for it. It goes when the pair is a candidate
# of the post-pass like any other (st-astra/DESIGN_mixorder_order.md)
OPEN_STOCK_PAIR = True


@dataclasses.dataclass
class Plan:
    kernel: Kernel
    real: Realization
    # lowering-split partial buffer -> its finalize's output, which the tree's
    # own finalize produces instead (the partial buffer is never materialized)
    renames: dict[str, str] = dataclasses.field(default_factory=dict)
    emitter: Emitter | None = None  # the planning emission, reused at codegen
    src: str = ""
    estimate: str = ""  # the fusion decision's decision text (post-pass plans)
    # the decision's net saving of the taken candidate against the kernels it
    # replaces (post-pass plans; None where the arbiter's measurement took it)
    net: float | None = None
    # the config the arbiter measured the kernel at: every emission of this
    # plan (the codegen re-plan of a fused node included) writes it into
    # the kernel's text when the emission is the measured kernel
    frozen: FrozenConfig | None = None
    # the interpreter's facts for the sides the plan replaces (plan 3w,
    # shadow): one summary per side, from each side's own Program
    interp_sides: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    window: bool = False  # the members took windows of loads as reductions
    # MO2's node form: the lowering-split members re-split in the scheduler to
    # the chunk's parts, whose finalizes stay graph nodes (not absorbed)
    node_finalized: OrderedSet[str] = dataclasses.field(default_factory=OrderedSet)
    # the lowering-split pairs (partial, finalize) whose finalize stays a graph
    # node under this kernel, the chunked wrapper form's plan as it is
    # (`_node_finish`). Chosen at the take and carried through the kernel's
    # later rounds; the pairs' buffers are cut once, when the post pass has
    # no pair left for the kernel (`_cut_node_finish`)
    node_finish: list[tuple[SchedulerNode, SchedulerNode]] = dataclasses.field(
        default_factory=list
    )
    # the node form's finalizes where its price is lower with them as ONE
    # kernel over the partials, and that price against the price with a kernel
    # per finalize: the post pass plans the kernel after its pairs
    # (`_plan_finisher`). None: a kernel per finalize
    finisher: tuple[list[SchedulerNode], str] | None = None
    # this plan is such a finisher: a kernel of the node form's take, recorded
    # "tree_finisher" (no fusion take of its own)
    is_finisher: bool = False
    # the members' partitions the plan was made with (structure.Partition),
    # re-applied by the codegen and autotune re-plans
    partition: dict[str, dict[Any, Any]] = dataclasses.field(default_factory=dict)
    # the register prior's verdict-sensitivity record (regs.census) of the
    # taken candidate, collection mode (ST_REGISTER_CENSUS); shadow only
    register: dict[str, Any] | None = None
    # ST_FORCE_FINALIZE=node on a kernel with a wrapper finalize: the form
    # asked, the form built and, when it is not the node form, why
    forced_finalize: dict[str, str] | None = None
    # a second text of the same computation, made at codegen (_other_text):
    # the launch times it against this plan's (launch.TextChoice)
    other: Plan | None = None
    # on a second text: how its call takes the first's arguments, the source
    # of a launch.Takes ("" where it takes them as they are)
    takes: str = ""
    # text_hash of the post-pass plan a codegen re-plan stands for (shadow)
    planned_text: str = ""
    # ST_RUNNER_UP_TEXT (PROBE ONLY), on a post-pass plan: the other forms of
    # the same members that passed the decision and lowered to another text,
    # best price first. Codegen offers each as the node's second text after
    # the flipped form
    runners_up: list[Plan] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class Realized:
    """A candidate through structure, legality and realization; what the
    hook estimates and the lowering takes."""

    kernel: Kernel
    real: Realization
    members: list[Member]
    backend: TritonScheduling | None


@dataclasses.dataclass
class ShadowRecord:
    """One codegen decision in replace/take_all mode, for offline analysis."""

    nodes: list[str]
    # "tree" | "tree_fused" (post-pass fusion) | "tree_finisher" | "fallback"
    status: str
    why: str = ""
    # a fallback's kind: "unsupported" (the tree has no spelling yet) or
    # "illegal" (it could not prove the fusion); "unclassified" names a
    # reason the table below does not know, which the census reports
    kind: str = ""
    kernel_name: str = ""
    realizer: str = ""  # "inductor" (Inductor-shaped) | "inductor-generalized"
    # the realization's decisions, the parity golden: dims (name, extent,
    # kind, axis, blocked), tails, and for an Inductor plan its tiling,
    # persistent, no_x_dim, strict_rblock, cooperative and V.choices kwargs
    fingerprint: dict[str, Any] | None = None
    tree: str = ""
    program: Any = None  # the LoopIR Program (tests run loopir.verify on it)
    tails: dict[str, bool] = dataclasses.field(default_factory=dict)
    dims: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    programs: int = 0
    # lowering at codegen reproduced the fusion-time program text (None: the
    # kernel was lowered once)
    idempotent: bool | None = None
    opaque: int = 0  # accesses emitted as written (no sub-dims)
    mutations: int = 0  # members writing a second name of a graph buffer's storage
    aliases: int = 0  # members writing a view of another buffer (a cat input)
    scatters: int = 0  # members writing through a gathered address
    rng: int = 0  # members drawing random numbers (ops.rand family)
    gathers: int = 0  # of which data-dependent (indirect) reads
    moves: list[str] = dataclasses.field(default_factory=list)  # Kernel.moves
    # a kernel that recomputes: `points` and `chain` (Kernel.replay_reach,
    # the P and Q of structure.REPLAY_POINTS and REPLAY_CHAIN) and `copies`,
    # producer -> the copies of its body in the text (Program.replays)
    recompute: dict[str, Any] = dataclasses.field(default_factory=dict)
    estimate: str = ""  # the fusion decision's decision text, when the post-pass chose
    # the cost model's inputs per autotune candidate of this kernel, in launch
    # order (config, the guards it fails, programs, allocated tile, warps,
    # step bytes): what modelcheck compares with the compiled kernel's winning
    # config and launch
    model: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    # the LoopIR interpreter's facts per autotune candidate, in `model`'s
    # order (interpret.summary): bytes executed, unique bytes, requested
    # sectors, loops, live words, issue; shadow, no decision reads it
    interp: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    interp_sides: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    # the accumulation depth of the wrapper's finalize of the sum partials,
    # per dtype (interpret.finalize_depth_estimate): apart from interp's
    # sum_depth, which counts the kernel only; an estimate, no decision reads it
    finalize_depth_estimate: dict[str, int] = dataclasses.field(default_factory=dict)
    # the register prior per autotune candidate, in `model`'s order (regs.prior);
    # collection mode joins it with the compiled n_regs
    priors: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    register: dict[str, Any] | None = None  # Plan.register, the census record
    # kernel argument name -> graph buffer (in_ptr0 -> arg0_1): modelcheck
    # maps the compiled kernel's loads and stores back to the buffers
    args: dict[str, str] = dataclasses.field(default_factory=dict)
    # one entry per r dim of constant extent that is not a power of two
    # (_atom_facts): its form (padded tile or walked in steps), the lanes it
    # allocates and fills, what is reduced or stored along it; no decision
    # reads it
    atoms: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    # text_hash of the emitted kernel (`kernel_name`) and of the post-pass
    # plan it was fused as: a taken LoweredRecord's `text` is `planned_text`
    text: str = ""
    planned_text: str = ""

    def __post_init__(self) -> None:
        if self.status == "fallback" and not self.kind:
            self.kind = kind_of(self.why)


# a str subclass cannot declare a nonempty __slots__, and the attribute is the point
class Decline(str):  # noqa: SLOT000
    """A decline's reason with its kind, decided where the decline is made:
    `illegal` (structure / legality: a proof the tree could not make),
    `unsupported` (no spelling in the tree yet: ops, reduction types, carries,
    store modes, node kinds, realizations, the hooks' named declines) or
    `internal` (a Python error in planning, lowering or emission: a bug,
    counted by `plan_or_decline`, never silent; the suites fail on one and the
    clean census gate requires none). Composites keep the first decline's
    kind. A plain str where a Decline is expected reads as `unsupported`."""

    kind: str

    def __new__(cls, why: str, kind: str = "unsupported") -> Self:
        self = super().__new__(cls, why)
        self.kind = kind
        return self


def kind_of(why: Any) -> str:
    return getattr(why, "kind", "unsupported")


shadow_log: list[ShadowRecord] = []


@dataclasses.dataclass
class SkippedRegion:
    """A pair of the post-pass's scan that shares data and was dropped before
    a candidate was priced (no fusion_decision call), with where: `node` (a
    side the post-pass does not plan: why names it), `scan` (the pair checks:
    group, device, stream, mempool, cycle, intermediate; and the two pairs
    the scan does not reach: `alias`, the data shared under two buffer names,
    and `window`, a pair a node without a kernel puts past WINDOW), `far` (the
    same checks on a pair beyond WINDOW, _far_pairs), `pair` (try_fuse
    before a candidate: finalize, saving bound, a side with no realization
    alone), `own_finalize` (a split partial with its own finalize) or
    `candidates` (none realized or configured)."""

    nodes: list[str]
    stage: str
    why: str


@dataclasses.dataclass
class ScanRecord:
    """One post-pass scan, kept under the shadow log; no decision reads it.
    A scan that prices nothing says why in `no_decision`: `mix_order` (a
    stock mix-order kernel holds the region and no pair got past the node
    check), `one_kernel` (at most one Triton kernel: nothing to pair),
    `split_alone` (the only pairs sharing data are split partials with their
    own finalizes), `ineligible` (every pair sharing data was dropped for a
    named reason) or `other` (no pair within WINDOW shares data). `reason`
    counts the skipped pairs by stage and why."""

    nodes: int  # scheduler nodes at entry
    kernels: int  # of them Triton kernels
    mix_order: int  # of them stock mix-order kernels
    near: int  # pairs sharing data within WINDOW at entry
    far: int | None  # pairs sharing data beyond it at entry (None: not counted)
    proposed: int = 0  # fuse_candidates calls
    priced: int = 0  # of them with a candidate select prices
    fused: int = 0
    # a pair declined as a pair of its structure was -> that pair: skipped
    # too when that pair is in `skipped`, a priced decline otherwise
    reused: dict[str, str] = dataclasses.field(default_factory=dict)
    skipped: list[SkippedRegion] = dataclasses.field(default_factory=list)
    no_decision: str = ""
    reason: str = ""

    def marks(self) -> tuple[int, int, int]:
        return (self.proposed, self.priced, len(self.reused))

    def unpriced(self, marks: tuple[int, int, int]) -> str:
        """The stage a pair declined since `marks` stopped at; "" when a
        candidate of it was priced or it reused a decline."""
        if marks[1:] != self.marks()[1:]:
            return ""
        return "candidates" if self.proposed > marks[0] else "pair"

    def close(self) -> None:
        if self.priced:
            return
        whys: dict[str, int] = {}
        for r in self.skipped:
            key = f"{r.stage}: {r.why}"
            whys[key] = whys.get(key, 0) + 1
        dropped = "; ".join(f"{n} x {w}" for w, n in whys.items())
        if self.mix_order and all(r.stage == "node" for r in self.skipped):
            head = f"{self.mix_order} stock mix-order kernel of {self.kernels} kernels"
            self.no_decision = "mix_order"
            self.reason = f"{head}; {dropped}" if dropped else head
        elif self.kernels <= 1:
            self.no_decision = "one_kernel"
            self.reason = f"{self.kernels} Triton kernel of {self.nodes} nodes"
        elif not self.skipped:
            self.no_decision = "other"
            self.reason = f"no pair within {WINDOW} nodes shares data"
        else:
            alone = all(r.stage == "own_finalize" for r in self.skipped)
            self.no_decision = "split_alone" if alone else "ineligible"
            self.reason = dropped


scan_log: list[ScanRecord] = []
FAR_NODES = 64  # the pairs beyond WINDOW are counted up to this many nodes


@dataclasses.dataclass
class LoweredRecord:
    """Under ST_RECORD_LOWERED=1 and the shadow log, a kernel program the
    post-pass priced, lowered for the record alone (no decision reads it): a
    `candidate` of a fuse_candidates call, taken or not (`cand` is the name
    its decision calls carry, `chosen` the chunk select scored it at), or a
    `side` (a node as stock emits it, in the tree's own lowering). `text` is
    text_hash of the lowering, `prior` the register prior at `config`."""

    nodes: list[str]
    role: str  # "candidate" | "side"
    cand: str
    chosen: str = ""
    unsplit: bool = False  # the attempt with the lowering-split members unsplit
    scored: bool = False
    taken: bool = False
    text: str = ""
    why: str = ""  # why there is no text or no prior
    config: dict[str, int] = dataclasses.field(default_factory=dict)
    prior: dict[str, Any] | None = None

    def lowered(self, plan: Plan, real: Realization, kc: KernelCost) -> None:
        from . import interpret as _interpret, regs as _regs

        if plan.emitter is None:
            raise AssertionError("schedule_tree: plan was not emitted")
        self.text = text_hash(plan.src)
        self.config = dict(kc.config)
        prog = plan.emitter.p
        exe = _interpret.execution_of(prog, real, kc.config, _emitted_stores(plan))
        self.prior = _regs.prior(prog, exe, kc.config).as_dict()

    def take(self, plan: Plan) -> None:
        self.taken, self.text = True, text_hash(plan.src)


lowered_log: list[LoweredRecord] = []


def _record_lowered(scan: ScanRecord | None) -> bool:
    return scan is not None and os.environ.get("ST_RECORD_LOWERED") == "1"


@dataclasses.dataclass
class StockPriceRecord:
    """Under ST_RECORD_STOCK_PRICE=1 in additive mode, a kernel the post-pass
    left to Inductor, priced for the record alone (no decision reads it) from
    the tree's realization of it alone. `sources` are the FX names of its
    `Source Nodes` comment (the join to Inductor's emitted text), `earlier`
    whether a decision call priced it as a side, `why` the reason there is no
    price (not the post-pass's to plan, a realize decline, an error here).
    `configs` is the list named by `list_source`, not the list Inductor's
    autotuner launches: `base` is the KernelCost at its first config, `cells`
    cost.price at each (what price_cell returns for that cell), `picked`
    kernel_cost's pick (the fastest cell no guard refuses)."""

    nodes: list[str]
    sources: list[str]
    owner: str = "inductor"
    earlier: bool = False
    why: str = ""
    list_source: str = "tree list for the realization"
    configs: list[dict[str, int]] = dataclasses.field(default_factory=list)
    cells: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    picked: int = -1
    base: dict[str, Any] | None = None


stock_price_log: list[StockPriceRecord] = []


def _scan_record(scheduler: Scheduler, nodes: list[BaseSchedulerNode]) -> ScanRecord:
    kernels = [
        n
        for n in nodes
        if isinstance(n, (SchedulerNode, FusedSchedulerNode))
        and _triton_backend(scheduler, n) is not None
    ]
    counted = len(nodes) <= FAR_NODES
    reach = len(nodes) if counted else WINDOW
    shared = [
        j - i
        for i, a in enumerate(nodes)
        for j in range(i + 1, min(len(nodes), i + 1 + reach))
        if _shares_data(a, nodes[j])
    ]
    near = sum(d <= WINDOW for d in shared)
    rec = ScanRecord(
        len(nodes),
        len(kernels),
        sum(isinstance(n, FusedMixOrderReductions) for n in kernels),
        near,
        len(shared) - near if counted else None,
    )
    scan_log.append(rec)
    return rec


def _register_key(snodes: list[BaseSchedulerNode], src: str) -> tuple[Any, ...]:
    """A taken plan's identity for the register census: its node set and the
    hash of its kernel text (the candidate and config are in the record)."""
    import hashlib

    names = tuple(sorted(sn.get_name() for sn in snodes))
    return (names, hashlib.sha256(src.encode()).hexdigest()[:16])


def _register_census_table() -> dict[tuple[Any, ...], dict[str, Any]]:
    """The register census records of this graph's compile (regs.census,
    collection mode), per graph on the arbiter's state: the codegen re-plan
    rebuilds the Plan, the shadow record reads the census from here."""
    return _arbiter_state().setdefault("register", {})


def record_shadow(make: Callable[[], ShadowRecord]) -> ShadowRecord | None:
    """Append a decision's record (built only when asked for: a record holds
    the lowered Program) under config.triton.schedule_tree_shadow_log; None
    otherwise, so a production compile keeps no IR alive."""
    if not config.triton.schedule_tree_shadow_log:
        return None
    rec = make()
    shadow_log.append(rec)
    return rec


def _atom_facts(plan: Plan, prog: Program) -> list[dict[str, Any]]:
    """ShadowRecord.atoms. `useful` is extent / lanes allocated over the
    trips. A reduction along a walked dim carries `lanes` accumulator lanes
    across `trips` and reduces them after the loop (`carried`); along a
    padded tile it is one cross-lane reduce. `tile_reduced_inside` are the
    tiles a member reduces within every trip. `narrow` is a walked dim that is
    the contiguous axis of an access whose step covers under 16 bytes.
    `invariant` of the `body` statements of the dim's loops read neither the
    dim nor a carry: the emitter leaves them inside (no hoist)."""
    real, members = plan.real, plan.kernel.members
    steps = real.inductor.atom_steps
    looped = OrderedSet([d.name for d in real.looped])
    dim_of: dict[tuple[str, str | None], str] = {}
    for m in members:
        for a in m.loop_atoms:
            ix = real.member_indices.get((m.name, a)) or real.indices.get(a)
            if ix is not None:
                dim_of[m.name, a] = ix.dim.name
    walks = {m.name: [dim_of.get((m.name, a)) for a in m.loop_atoms] for m in members}
    reduces = {m.name: [dim_of.get((m.name, a)) for a in m.reduced] for m in members}
    out: list[dict[str, Any]] = []
    for d in real.dims:
        p = d.name
        if not (p.startswith("r") and d.extent.is_Integer):
            continue
        n = int(d.extent)
        if n & (n - 1) == 0 or (p in looped and p not in steps):
            continue
        lanes = steps.get(p, next_power_of_2(n))
        trips = -(-n // lanes)
        inside = [m for m in members if p in walks[m.name]]
        reduced = [m.name for m in inside if p in reduces[m.name]]
        elem = [
            V.graph.get_dtype(acc.buf).itemsize
            for m in inside
            for acc in _lane_accesses(m, True)
            if dim_of.get((m.name, contiguous_atom(m, acc))) == p
        ]
        tiles = OrderedSet([q for m in inside for q in reduces[m.name] if q and q != p])
        body = invariant = 0
        for lp in walk(prog.body):
            if not (isinstance(lp, Loop) and lp.dim.name == p):
                continue
            moving = OrderedSet(lp.iter_args)
            for st in lp.body:
                body += 1
                made = defs(st)
                if any(d in v.dims for v in made) or moving & OrderedSet(reads(st)):
                    moving.update(made)
                elif made:
                    invariant += 1
        out.append(
            {
                "dim": p,
                "extent": n,
                "form": "loop" if p in steps else "pad",
                "lanes": lanes,
                "trips": trips,
                "useful": round(n / (lanes * trips), 4),
                "reduced": reduced,
                "stored": [m.name for m in inside if m.name not in reduced],
                "carried": p in steps and bool(reduced),
                "tile_reduced_inside": sorted(q for q in tiles if q not in looped),
                "contiguous_bytes": min(elem, default=None),
                "narrow": p in steps and bool(elem) and lanes * min(elem) < 16,
                "body": body,
                "invariant": invariant,
            }
        )
    return out


def _shadow_tree_record(
    snodes: list[BaseSchedulerNode],
    plan: Plan,
    kernel_name: str,
    status: str,
    idempotent: bool | None = None,
) -> ShadowRecord:
    real = plan.real
    ip = real.inductor
    realizer = "inductor-generalized" if ip.generalized else "inductor"
    if ip.chunk is not None:
        realizer = "inductor-chunked"
    # Triton's tensor axis per dim is the Emitter's layout (tensor_axes); the
    # fifth entry was Dim.blocked, which is `axis is not None` for a grid dim
    # (a scalar grid dim has no tensor axis) and True otherwise
    axes = tensor_axes(real)
    if plan.emitter is None:
        raise AssertionError("schedule_tree: plan was not emitted")
    kinds = {d: plan.emitter.p.kind(d) for d in real.dims}
    fingerprint: dict[str, Any] = {
        "dims": [
            (
                d.name,
                str(d.extent),
                kinds[d],
                axes[d.name],
                axes[d.name] is not None or kinds[d] != "grid",
            )
            for d in real.dims
        ],
        "tails": sorted(real.tails.items()),
    }
    if ip is not None:
        fingerprint.update(
            tiling={k: str(v) for k, v in ip.tiling.items()},
            persistent=ip.persistent,
            no_x_dim=ip.no_x_dim,
            strict_rblock=ip.strict_rblock,
            cooperative=ip.cooperative,
            scalar_accumulators=ip.scalar_accumulators,
            kwargs={k: str(v) for k, v in ip.kernel_kwargs.items() if k != "features"},
            min_blocks=dict(ip.min_blocks),
            persistent_hint=ip.persistent_hint,
            generalized=ip.generalized,
            tile_blocks=dict(ip.tile_blocks),
            configs=plan.emitter.k.tree_configs,
            inductor_configs=plan.emitter.k.inductor_configs,
            launch_configs=plan.emitter.k.launch_list,
        )
        if ip.forced_form is not None:
            fingerprint["forced_form"] = ip.forced_form
        if ip.ordered_step is not None:
            fingerprint["ordered_step"] = ip.ordered_step
    if plan.forced_finalize is not None:
        fingerprint["forced_finalize"] = plan.forced_finalize
    args: dict[str, str] = {}
    k = plan.emitter.k
    for buf, arg in getattr(k.args, "input_buffers", {}).items():
        args[str(arg)] = buf
    for buf, arg in getattr(k.args, "output_buffers", {}).items():
        args[str(arg)] = buf
    for buf, arg in getattr(k.args, "inplace_buffers", {}).items():
        args[str(getattr(arg, "inner_name", arg))] = buf
    model: list[dict[str, Any]] = []
    scheduler = getattr(V.graph, "scheduler", None)
    # buf -> the bytes its accesses' index domains span (the product of the
    # extents of the vars in each index, the whole buffer at most), whether
    # some access is dense (every var of its member in its index, no
    # gather), and the buffer's own bytes: modelcheck's byte bound
    domains: dict[str, dict[str, Any]] = {}
    try:
        hint = V.graph.sizevars.optimization_hint
        for m in plan.kernel.members:
            for acc in m.accesses:
                numel = hint(V.graph.get_numel(acc.buf))
                itemsize = V.graph.get_dtype(acc.buf).itemsize
                vs = [v for v in m.vars if v in acc.index.free_symbols]
                span = math.prod(hint(m.ranges[v]) for v in vs) if vs else 1
                if acc.opaque and not acc.indirect:
                    span = numel
                d = domains.setdefault(
                    acc.buf, {"bound": 0, "dense": False, "buffer": numel * itemsize}
                )
                d["bound"] = min(numel * itemsize, d["bound"] + span * itemsize)
                if not acc.indirect and not acc.opaque and len(vs) == len(m.vars):
                    d["dense"] = True
    except Exception:
        log.debug("schedule_tree: no access domains for %s", kernel_name, exc_info=True)
    if scheduler is not None:
        try:
            dev = cost.device_constants(snodes[0].get_device() or torch.device("cpu"))
            costs, added = cost.listed_costs(kernel_name, plan.kernel, real, scheduler)
            model = [
                {
                    "config": dict(k.config),
                    "guards": cost.guards(k, dev),
                    "programs": k.programs,
                    "realized_tile": k.realized_tile,
                    "realized_warps": k.realized_warps,
                    "resident_per_sm": cost.resident_per_sm(k, dev),
                    "step_bytes": k.step_bytes,
                    "fill": k.fill,
                    "fill_steps": k.fill_steps,
                    "state_bytes": k.state_bytes,
                    "trips": k.trips,
                    "amps": {
                        b: k.raw_amps.get(b, a)
                        for b, (_, a) in {**k.loads, **k.stores}.items()
                    },
                    "bytes": {b: n for b, (n, _) in {**k.loads, **k.stores}.items()},
                    "domains": domains,
                }
                for k in cost.launch_order(costs, added, dev, ip.reemit)
            ]
        except Exception:
            log.debug(
                "schedule_tree: no model facts for %s", kernel_name, exc_info=True
            )
    interp: list[dict[str, Any]] = []
    priors: list[dict[str, Any]] = []
    finalize_depth: dict[str, int] = {}
    if model and plan.emitter is not None:
        try:
            from . import interpret as _interpret

            prog = plan.emitter.p
            numels = {
                prm.name: int(
                    V.graph.sizevars.optimization_hint(V.graph.get_numel(prm.name))
                )
                for prm in prog.params
                if prm.role in ("in", "out", "inout")  # codespell:ignore inout
            }
            emitted = OrderedSet(
                buf
                for arg, buf in args.items()
                if arg.startswith(("out_ptr", "in_out_ptr"))
            )
            from . import regs as _regs

            for entry in model:
                exe = _interpret.execution_of(prog, real, entry["config"], emitted)
                interp.append(_interpret.summary(prog, exe, numels))
                try:
                    priors.append(_regs.prior(prog, exe, entry["config"]).as_dict())
                except Exception:
                    log.debug(
                        "schedule_tree: no register prior for %s",
                        kernel_name,
                        exc_info=True,
                    )
                    priors.append({})
            finalize_depth = _interpret.finalize_depth_estimate(prog, dev)
        except Exception:
            log.debug(
                "schedule_tree: no interpreter facts for %s", kernel_name, exc_info=True
            )
            if os.environ.get("ST_COST_DEBUG"):
                traceback.print_exc()
    (points, chain), copies = plan.kernel.replay_reach, dict(plan.emitter.p.replays)
    reach = dict(points=points, chain=chain, copies=copies) if points or copies else {}
    return ShadowRecord(
        [s.get_name() for s in snodes],
        status,
        kernel_name=kernel_name,
        idempotent=idempotent,
        realizer=realizer,
        fingerprint=fingerprint,
        model=model,
        interp=interp,
        finalize_depth_estimate=finalize_depth,
        priors=priors,
        register=plan.register
        or _register_census_table().get(_register_key(snodes, plan.src)),
        interp_sides=list(plan.interp_sides),
        text=text_hash(plan.src),
        planned_text=plan.planned_text,
        args=args,
        atoms=_atom_facts(plan, plan.emitter.p),
        tree=plan.kernel.show(),
        program=plan.emitter.p,
        opaque=sum(a.opaque for m in plan.kernel.members for a in m.accesses),
        mutations=sum(bool(m.mutates) for m in plan.kernel.members),
        aliases=sum(bool(m.alias_of) for m in plan.kernel.members),
        scatters=sum(bool(m.scatters) for m in plan.kernel.members),
        rng=sum(
            1
            for m in plan.kernel.members
            if m.body is not None and m.body.has_op("load_seed")
        ),
        gathers=sum(a.indirect for m in plan.kernel.members for a in m.accesses),
        moves=list(plan.kernel.moves),
        recompute=reach,
        estimate=plan.estimate,
        tails=dict(real.tails),
        dims=[
            {
                "name": d.name,
                "extent": str(d.extent),
                "kind": kinds[d],
                "blocked": axes[d.name] is not None or kinds[d] != "grid",
                "axis": axes[d.name],
            }
            for d in real.dims
        ],
        programs=real.programs,
    )


class ScheduleTreeFusedNode(FusedSchedulerNode):
    """`members` are emitted by the tree kernel; `absorbed` are the finalizes
    of lowering-split members, whose outputs the tree's wrapper finalize writes."""

    def __init__(
        self,
        scheduler: Scheduler,
        members: list[BaseSchedulerNode],
        absorbed: list[SchedulerNode],
        plan: Plan,
    ) -> None:
        super().__init__(scheduler, members + absorbed)
        self.members = members
        self.absorbed = absorbed
        self.plan = plan

    def codegen_schedule_tree(self, backend: Any) -> None:
        codegen_tree_node(self, backend)


def _members(node: BaseSchedulerNode) -> list[BaseSchedulerNode]:
    if isinstance(node, ScheduleTreeFusedNode):
        return list(node.members)
    return list(node.get_nodes())


def _absorbed(node: BaseSchedulerNode) -> list[SchedulerNode]:
    return list(node.absorbed) if isinstance(node, ScheduleTreeFusedNode) else []


def _emitted_rtype(buf: ir.ComputedBuffer) -> str | None:
    # a bool sum's re-split second stage is an any (_two_stage): still a pair
    red = buf.data
    if not isinstance(red, ir.Reduction):
        return None
    return or_of_bool_sum(red.reduction_type, red.src_dtype, red.dtype)


def _adds_in_int1(f: SchedulerNode) -> bool:
    """TritonKernel emits this node's sum in an int1 accumulator: it wraps."""
    red = f.node.data if isinstance(f.node, ir.ComputedBuffer) else None
    if not isinstance(red, ir.Reduction):
        return False
    rtype = red.reduction_type
    return or_of_bool_sum(rtype, red.src_dtype, red.dtype) != rtype


def split_finalize(snode: BaseSchedulerNode) -> SchedulerNode | None:
    """The second-stage reduction over a lowering-split partial, when the tree
    can take it over: it is the partial's only user, reads nothing else, and
    is a plain same-type reduction into a fixed / flexible buffer or a cat
    input's view of one (the wrapper finalize writes through it)."""
    if (
        not isinstance(snode, SchedulerNode)
        or not isinstance(snode.node, ir.ComputedBuffer)
        or not MixOrderReduction.is_split_reduction(snode)
        or len(snode.get_outputs()) != 1
    ):
        return None
    out = snode.get_outputs()[0]
    users = [u for u in out.users if not u.is_weak]
    if len(users) != 1:
        return None
    f = users[0].node
    if (
        not isinstance(f, SchedulerNode)
        or not isinstance(f.node, ir.ComputedBuffer)
        or f.node._split_size is not None
        or _emitted_rtype(f.node) != _emitted_rtype(snode.node)
        or len(f.get_outputs()) != 1
        or type(f.node.layout)
        not in (ir.FixedLayout, ir.FlexibleLayout, ir.NonOwningLayout)
        or OrderedSet(d.name for d in f.read_writes.reads)
        != OrderedSet([out.get_name()])
    ):
        return None
    return f


def _cancel_split(snode: SchedulerNode) -> Callable[[], None]:
    """cancel_reduction_split() in place; returns the exact undo (the body is
    reverted, and the body cache on the buffer is cleared so a later recompute
    sees the split data again)."""
    saved = _node_state(snode)
    _keeping_deps(snode, snode.cancel_reduction_split)
    return lambda: _restore_node_state(snode, saved)


def _fake_deps(snode: SchedulerNode) -> OrderedSet[Dep]:
    return OrderedSet(
        d for d in snode.read_writes.reads if isinstance(d, (WeakDep, StarDep))
    )


def _keeping_deps(snode: SchedulerNode, recompute: Callable[[], None]) -> None:
    """`recompute` re-extracts the node's reads from its body, which loses
    what refresh_dependencies keeps: the WeakDep / StarDep reads and the
    mutation renames. The planner recomputes before its sort (Inductor
    cancels a split at codegen, after it), so a reader of a mutated buffer
    left without the rename is ordered after the buffer's first writer, not
    its last. The caches of the old body go, as there."""
    fake = _fake_deps(snode)
    recompute()
    if fake or snode.mutation_renames:
        reads = snode.read_writes.with_read(fake)
        snode.set_read_writes(reads.rename(snode.mutation_renames))
    snode.clear_loop_body_dependent_caches(need_clear_tiling_cache=True)


def _two_stage(
    buf: ir.ComputedBuffer,
    parts: int | sympy.Expr,
    chunk: int | sympy.Expr | None = None,
) -> tuple[
    ir.Reduction,
    ir.FixedLayout,
    Callable[[ir.ComputedBuffer], ir.Reduction],
    torch.dtype,
]:
    """The two stages of `buf`'s reduction split into `parts` chunks: the
    partial Reduction over `[parts, *ranges]` (fp32 for a half dtype; each
    program's partial one contiguous row; the chunk's tail masked by
    Inductor's own multilayer loader) with its layout, and a builder of the
    second stage (a plain reduction over `parts` with create_multilayer's
    dtypes and hint) over the buffer that holds the partials. A buffer
    already split by the lowering is split from its unsplit form. `chunk`:
    the rows of every part but a short last one (an ordered sum's aligned
    chunks), where the default is the rows spread evenly; a chunk known to
    divide the rows (`proven_recut`'s quotient, `parts` then symbolic) leaves
    no part short and the loader writes no mask."""
    red = buf.data
    if not isinstance(red, ir.Reduction):
        raise AssertionError(
            f"{buf.get_name()}: {type(red).__name__} is not a reduction"
        )
    orig_ranges, orig_rranges = buf._original_ranges, buf._original_reduction_ranges
    if (
        buf._original_inner_fn is not None
        and orig_ranges is not None
        and orig_rranges is not None
    ):
        inner_fn = buf._original_inner_fn
        ranges, rranges = list(orig_ranges), list(orig_rranges)
    else:
        inner_fn, ranges, rranges = (
            red.inner_fn,
            list(red.ranges),
            list(red.reduction_ranges),
        )
    device, rtype, dst_dtype = red.device, red.reduction_type, red.dtype
    numel = sympy_product(rranges)
    block = FloorDiv(numel + (parts - 1), parts) if chunk is None else chunk
    default = ir.Reduction.default_value(rtype, dst_dtype)
    # the loader masks when its `split` does not divide the rows: for fixed
    # chunks that is the chunk (a short last part), not the part count
    # a symbolic chunk is opaque to sympy while Inductor joins the digits of
    # the flat index: a chunk that is a multiple of an inner range is dropped
    # from that digit alone and the digits no longer join; normalize_index
    # drops the Identity
    spelled = block if chunk is None or isinstance(chunk, int) else Identity(block)
    wrapper = ir.Reduction._multilayer_wrap_loader(
        inner_fn, rranges, numel, parts if chunk is None else chunk, spelled, default
    )

    def partial_fn(index: Sequence[Any], rindex: Sequence[Any]) -> Any:
        # the partial's index is [part, *ranges]; the loader wants [*ranges, part]
        return wrapper([*index[1:], index[0]], rindex)

    inter_dtype = (
        torch.float32 if dst_dtype in (torch.float16, torch.bfloat16) else dst_dtype
    )
    partial = ir.Reduction(
        device=device,
        dtype=inter_dtype,
        inner_fn=partial_fn,
        ranges=[parts, *ranges],
        reduction_ranges=[block],
        reduction_type=rtype,
        src_dtype=red.src_dtype,
        reduction_hint=red.reduction_hint,
    )
    layout = ir.FixedLayout(device, inter_dtype, [parts, *ranges])
    hint = ir.Reduction._multilayer_second_step_hint(
        parts if isinstance(parts, int) else V.graph.sizevars.optimization_hint(parts),
        V.graph.sizevars.optimization_hint(sympy_product(ranges)),
        red.reduction_hint,
    )

    def second(pbuf: ir.ComputedBuffer) -> ir.Reduction:
        loader = pbuf.make_loader()
        return ir.Reduction(
            device=device,
            dtype=dst_dtype,
            inner_fn=lambda index, rindex: loader([rindex[0], *index]),
            ranges=ranges,
            reduction_ranges=[parts],
            # Inductor emits this stage: its bool sum adds in int1
            reduction_type=or_of_bool_sum(rtype, inter_dtype, dst_dtype),
            src_dtype=inter_dtype,
            reduction_hint=hint,
        )

    # the unsplit form stays on the buffer for a re-split with another `parts`
    buf._original_inner_fn, buf._original_ranges, buf._original_reduction_ranges = (
        inner_fn,
        ranges,
        rranges,
    )
    return partial, layout, second, inter_dtype


def _recompute(snode: SchedulerNode) -> None:
    buf = snode.node
    buf.get_default_sizes_body.clear_cache(buf)  # type: ignore[union-attr]
    _keeping_deps(snode, snode._compute_attrs)


def split_reduction_in_scheduler(
    scheduler: Scheduler,
    snode: SchedulerNode,
    parts: int,
    order: tuple[int, int] | None = None,
    chunk: int | None = None,
) -> SchedulerNode:
    """MO2: split a reduction node's reduction into `parts` chunks in the
    scheduler, the inverse of cancel_reduction_split (MIXORDER_FP_PLAN.md
    section 5). A new partial buffer gets its own SchedulerNode, registered
    with the graph and the scheduler and placed before `snode`; `snode`'s own
    buffer becomes the second stage in place, the same name, layout and
    consumers. No new node kind: the finalize fuses by the scheduler's rules
    (siblings horizontally, their casts as epilogues). Returns the partial's
    node; the caller puts it in its node list before `snode`. `order`: the
    stages' sum orders (ir.Reduction.strict_reduction_rblock of the partial
    and of the second stage), for a reduction that promises one; `chunk`:
    _two_stage's."""
    buf = snode.node
    if not isinstance(buf, ir.ComputedBuffer):
        raise AssertionError(f"{snode.get_name()}: not a ComputedBuffer")
    partial, layout, second, _ = _two_stage(buf, parts, chunk)
    if order is not None:
        partial = dataclasses.replace(partial, strict_reduction_rblock=order[0])
    pbuf = ir.ComputedBuffer(name=None, layout=layout, data=partial)
    pbuf.origins = OrderedSet(buf.origins)
    pbuf.origin_node = buf.origin_node
    name = V.graph.register_buffer(pbuf, set_name=True)
    V.graph.register_operation(pbuf)
    buf.data = second(pbuf)
    if order is not None:
        buf.data = dataclasses.replace(buf.data, strict_reduction_rblock=order[1])
    buf._split_size = None
    _recompute(snode)
    pnode = scheduler.create_scheduler_node(pbuf)
    if not isinstance(pnode, SchedulerNode):
        raise AssertionError(f"{name}: {type(pnode).__name__}")
    # the partial reads what `snode` read, the same mutation versions of it,
    # and follows what `snode` was made to follow
    pnode.mutation_renames = dict(snode.mutation_renames)
    reads = pnode.read_writes.with_read(_fake_deps(snode))
    pnode.set_read_writes(reads.rename(pnode.mutation_renames))
    scheduler.name_to_node[pnode.get_name()] = pnode
    scheduler.name_to_fused_node[pnode.get_name()] = pnode
    out = pnode.outputs[0]
    out.users = [NodeUser(snode, can_inplace=False, is_weak=False)]
    scheduler.name_to_buf[name] = out
    pnode.ancestors = OrderedSet(snode.ancestors)
    pnode.min_order = pnode.max_order = snode.min_order
    for n in scheduler.nodes:
        if n is snode or snode.get_name() in n.ancestors:
            n.ancestors.add(pnode.get_name())
    scheduler.node_to_stream[pnode] = scheduler.get_node_stream(snode)
    scheduler.node_to_mempool[pnode] = scheduler.node_to_mempool.get(snode)
    return pnode


# rows of one program's chunk of an ordered over-rows sum: a kernel of its
# own takes the largest up to COLUMN_CHUNK_MAX, the chunked grid kernel (the
# partial beside the row statements of its rows) holds COLUMN_CHUNK_FUSED rows
# as one step's tile
COLUMN_CHUNK_MAX = 256
COLUMN_CHUNK_FUSED = 16


def column_chunk(rows: int, batch: int, top: int = COLUMN_CHUNK_MAX) -> int | None:
    """The rows one program reduces of an ordered sum over `rows` rows whose
    order is a pair tree inside batches of `batch` rows (a power of two):
    the largest power of two up to `top` that divides the batch, so the
    chunks are aligned from row 0 and nest in the batches; the last chunk is
    short when it does not divide the rows (ragged_parts). None when that is
    under COLUMN_CHUNK_FUSED or leaves no second stage. A function of the
    shape alone: every such chunk gives the same bits (each level of the
    batch's tree pairs aligned power-of-two blocks)."""
    c = math.gcd(batch, top)
    if c < COLUMN_CHUNK_FUSED or ragged_parts(rows, c) < 2 or batch // c < 2:
        return None
    return c


def ragged_parts(rows: int, chunk: int) -> int:
    """The aligned chunks of `chunk` rows that cover `rows` rows, the last
    one short when the chunk does not divide them. The short chunk's missing
    rows read the sum's identity (the split loader's mask), which is the
    order's own padding of a short batch: under the leading `0.0 +` the bits
    are those of passing the present value through (a +0.0 added to a value
    changes only the sign of a zero, and the lead makes every zero +0.0)."""
    return -(-rows // chunk)


def _ordered_column(node: BaseSchedulerNode) -> tuple[int, int] | str | None:
    """(rows, batch) of a whole float sum over an outer dim whose node
    promises an order, why it is not split when it is one the split does
    not cover, None for any other node. Inductor's lowering orders only a
    DEFAULT / INNER sum (ir.Reduction.create), so nothing marks an OUTER sum
    today: the split is reached only by a node marked from outside."""
    buf = getattr(node, "node", None)
    red = getattr(buf, "data", None)
    if (
        not isinstance(node, SchedulerNode)
        or not isinstance(buf, ir.ComputedBuffer)
        or not isinstance(red, ir.Reduction)
        or red.strict_reduction_rblock is None
        or red.reduction_hint != ir.ReductionHint.OUTER
    ):
        return None
    if (
        red.reduction_type != "sum"
        or red.strict_reduction_multirow
        or red.src_dtype not in (torch.float32, torch.float64)
        or buf._split_size is not None
        or len(node.get_outputs()) != 1
        or len(red.reduction_ranges) != 1
    ):
        return f"not one whole float sum over one range ({red.reduction_type} of {red.src_dtype} over {list(red.reduction_ranges)})"
    if any(isinstance(d, WeakDep) for d in node.read_writes.reads):
        return "an ordering dependency the re-made body would drop"
    rows = V.graph.sizevars.simplify(red.reduction_ranges[0])
    if not rows.is_Integer:
        return f"{rows} rows are not static"
    return int(rows), int(red.strict_reduction_rblock)


def split_ordered_columns(
    scheduler: Scheduler, nodes: list[BaseSchedulerNode]
) -> tuple[list[BaseSchedulerNode], list[tuple[SchedulerNode, SchedulerNode]]]:
    """An ordered sum over rows as chunk partials and an ordered second
    stage: the node is split in the scheduler into the partial (programs of
    COLUMN_CHUNK_FUSED rows, one value per column, a pair tree over the
    chunk) and the second stage over the partials (a pair tree over each
    batch's partials, the batches folded left to right), each stage a sum
    with its own order on its node. The two are the node's order: the
    batch's tree pairs aligned power-of-two blocks at every level. Returns
    the nodes and the (partial, second stage) pairs: a pair no kernel took
    is re-split to column_chunk rows at the end (widen_ordered_columns)."""
    out: list[BaseSchedulerNode] = []
    pairs: list[tuple[SchedulerNode, SchedulerNode]] = []
    for node in nodes:
        found = _ordered_column(node)
        chunk = None
        if isinstance(found, tuple) and column_chunk(*found) is not None:
            chunk = COLUMN_CHUNK_FUSED
        if chunk is None:
            if found is not None:
                why = found if isinstance(found, str) else "under two chunks of rows"
                log.debug(
                    "schedule_tree: ordered column sum %s kept whole: %s",
                    node.get_name(),
                    why,
                )
            out.append(node)
            continue
        if not isinstance(node, SchedulerNode) or not isinstance(found, tuple):
            raise AssertionError(f"{node.get_name()}: {found}")
        rows, batch = found
        read = [
            scheduler.name_to_buf[d.name]
            for d in node.read_writes.reads
            if d.name in scheduler.name_to_buf
        ]
        order = (chunk, batch // chunk)
        parts = ragged_parts(rows, chunk)
        pnode = split_reduction_in_scheduler(scheduler, node, parts, order, chunk)
        for b in read:
            b.users = [
                NodeUser(pnode, u.can_inplace, u.is_weak) if u.node is node else u
                for u in b.users
            ]
        for n in nodes:
            if node.get_name() in n.ancestors:
                n.ancestors.add(pnode.get_name())
        _log_ordered_column(node, pnode, rows, batch, chunk)
        out += [pnode, node]
        pairs.append((pnode, node))
    return out, pairs


def _log_ordered_column(
    node: SchedulerNode, pnode: SchedulerNode, rows: int, batch: int, chunk: int
) -> None:
    log.debug(
        "schedule_tree: ordered column sum %s: %s rows in batches of %s as %s partials of %s rows%s (%s), then pairs of %s and a fold",
        node.get_name(),
        rows,
        batch,
        ragged_parts(rows, chunk),
        chunk,
        f" (the last of {rows % chunk})" if rows % chunk else "",
        pnode.get_name(),
        batch // chunk,
    )


def widen_ordered_columns(
    nodes: list[BaseSchedulerNode],
    pairs: list[tuple[SchedulerNode, SchedulerNode]],
    cache: dict[Any, Any],
) -> None:
    """An ordered column sum's partial and second stage that are still
    kernels of their own after the pass: re-split in place from the unsplit
    form to column_chunk rows a program (the same bits at every chunk; fewer
    programs and a shorter second stage). A stage some kernel took keeps the
    chunk that kernel was planned at."""
    for pnode, node in pairs:
        if not any(n is pnode for n in nodes) or not any(n is node for n in nodes):
            continue
        pbuf, buf = pnode.node, node.node
        if not isinstance(pbuf, ir.ComputedBuffer) or not isinstance(
            buf, ir.ComputedBuffer
        ):
            raise AssertionError(f"{pnode.get_name()} + {node.get_name()}")
        rows = buf._original_reduction_ranges
        if rows is None or not isinstance(pbuf.data, ir.Reduction):
            raise AssertionError(f"{node.get_name()}: no unsplit form")
        batch = COLUMN_CHUNK_FUSED * int(buf.data.strict_reduction_rblock)  # type: ignore[union-attr]
        chunk = column_chunk(int(rows[0]), batch)
        if chunk is None or chunk == COLUMN_CHUNK_FUSED:
            continue
        pbuf._original_inner_fn = buf._original_inner_fn
        pbuf._original_ranges = buf._original_ranges
        pbuf._original_reduction_ranges = rows
        parts = ragged_parts(int(rows[0]), chunk)
        data, layout, second, _ = _two_stage(pbuf, parts, chunk)
        pbuf.data = dataclasses.replace(data, strict_reduction_rblock=chunk)
        pbuf.layout = layout
        final = dataclasses.replace(
            second(pbuf), strict_reduction_rblock=batch // chunk
        )
        buf.data = final
        for n in (pnode, node):
            _recompute(n)
            for key in [
                k for k in cache if k == id(n) or (isinstance(k, tuple) and id(n) in k)
            ]:
                cache.pop(key)
        _log_ordered_column(node, pnode, int(rows[0]), batch, chunk)


def _refresh_container(snode: SchedulerNode) -> None:
    """A node whose body the tree rewrote in place (the node form's re-split
    of a lowering-split pair) may sit in one of Inductor's own fused nodes
    with an epilogue; that container keeps the group, dependencies and
    coalescing analysis it was built with. Inductor's codegen of the
    container then splits its members' ranges against a stale group
    (ig_stories_tray 003: the finalize re-split to 1024 parts inside a
    container grouped at 128: "expected dynamic shapes when split fails").
    Rebuild the container from its members, as its constructor does."""
    container = snode.scheduler.name_to_fused_node.get(snode.get_name())
    if not isinstance(container, FusedSchedulerNode) or container is snode:
        return
    init_group_node(container, container.scheduler, container.snodes)
    container.group = max(container.snodes, key=lambda x: int(x.is_reduction())).group
    type(container).get_coalesce_analysis.clear_cache(container)  # type: ignore[attr-defined]


def resplit_lowering_pair(
    partial: SchedulerNode,
    finalize: SchedulerNode,
    parts: int | sympy.Expr,
    chunk: sympy.Expr | None = None,
) -> Callable[[], None]:
    """MO2: a reduction the lowering split (its partial `partial`, its second
    stage `finalize`, as split_finalize pairs them) re-split into `parts`
    chunks in place: the partial's buffer becomes the `[parts, *ranges]`
    partial (its only consumer is the finalize), the finalize's buffer the
    second stage over it; names, consumers and the schedule unchanged.
    `chunk`: `_two_stage`'s. Returns the exact undo."""
    pbuf, fbuf = partial.node, finalize.node
    if not isinstance(pbuf, ir.ComputedBuffer) or not isinstance(
        fbuf, ir.ComputedBuffer
    ):
        raise AssertionError(
            f"{partial.get_name()} + {finalize.get_name()}: not ComputedBuffers"
        )
    saved = (pbuf.data, pbuf.layout, pbuf._split_size, fbuf.data)
    # the nodes' own state too: a partial restored by _cancel_split has the
    # unsplit body over the lowering-split buffer data
    states = [_node_state(partial), _node_state(finalize)]
    data, layout, second, _ = _two_stage(pbuf, parts, chunk)
    pbuf.data, pbuf.layout = data, layout
    pbuf._split_size = parts
    fbuf.data = second(pbuf)
    _recompute(partial)
    _recompute(finalize)
    _refresh_container(partial)
    _refresh_container(finalize)

    pb: ir.ComputedBuffer = pbuf
    fb: ir.ComputedBuffer = fbuf

    def undo() -> None:
        pb.data, pb.layout, pb._split_size, fb.data = saved
        for snode, state in zip((partial, finalize), states):
            _restore_node_state(snode, state)
        _refresh_container(partial)
        _refresh_container(finalize)

    return undo


# a re-cut's part count is taken within this ratio of lowering's at the hint
RECUT_NEAR = 2


def proven_recut(
    partial: SchedulerNode, finalize: SchedulerNode
) -> tuple[sympy.Expr, sympy.Expr, str] | str | None:
    """The late cut of a lowering-split pair over a dynamic row count whose
    parts lowering masks (its part count is not known to divide the rows, so
    every load of the first stage carries the tail's predicate): `(parts,
    block, text)`, the part count nearest lowering's at the hint among the
    products of the row count's own factors, taken within RECUT_NEAR of it,
    and the quotient as the block. `parts * block` is the row count factor by
    factor, and the shape env is asked the loader's own question with
    statically_known_true (no guard is installed), so every part is full and
    ir.Reduction._multilayer_wrap_loader writes no predicate at any size. The
    hint is read only for the nearness. Why the pair keeps lowering's cut
    when it is masked and dynamic and has no such count; None for any other
    pair (one already re-split among them)."""
    pbuf, fbuf = partial.node, finalize.node
    if (
        not isinstance(pbuf, ir.ComputedBuffer)
        or pbuf._original_reduction_ranges is None
    ):
        return None
    stage = next(
        (
            e.stage
            for e in V.graph.split_events or ()
            if e.kind == "block"
            and e.partials[0] is pbuf
            and e.partial_nodes[0] is pbuf.data
        ),
        None,
    )
    rranges = [sympy.sympify(r) for r in pbuf._original_reduction_ranges]
    numel = sympy_product(rranges)
    if stage is None or not stage.masked or not numel.free_symbols:
        return None
    if not isinstance(stage.parts, (int, sympy.Integer)):
        return None
    reds = (pbuf.data, getattr(fbuf, "data", None))
    if any(getattr(r, "strict_reduction_rblock", None) is not None for r in reds):
        return "an ordered sum keeps lowering's cut"
    if stage.dense_dim is not None:
        return "lowering reindexed the split to a dense dim"
    sv, lowering = V.graph.sizevars, int(stage.parts)
    # the factors in the ranges' order, outer first
    coeff, powers = sympy.Integer(1), []
    for r in rranges:
        c, factors = r.as_coeff_mul()
        coeff *= c
        powers += [f.as_base_exp() for f in factors]
    if coeff < 1 or any(not (e.is_Integer and e > 0) for _, e in powers):
        return f"{numel} rows are not a product of whole powers"
    hints = [sv.optimization_hint(b) for b, _ in powers]
    cands: dict[sympy.Expr, tuple[float, tuple[int, ...], int]] = {}
    for d in sympy.divisors(int(coeff)):
        for ks in itertools.product(*(range(int(e) + 1) for _, e in powers)):
            parts = sympy.Mul(d, *(b**k for (b, _), k in zip(powers, ks)))
            at = d * math.prod(h**k for h, k in zip(hints, ks))
            if parts == 1 or parts == numel or at < 1:
                continue
            # a tie goes to the count made of the outer ranges, whose block
            # keeps the inner ranges whole
            key = (max(at, lowering) / min(at, lowering), ks[::-1], d)
            if parts not in cands or key < cands[parts]:
                cands[parts] = key
    for parts, (near, _, _) in sorted(cands.items(), key=lambda c: c[1]):
        block = numel / parts
        if not block.is_integer or sympy.expand(parts * block - numel) != 0:
            continue
        if not all(
            sv.statically_known_geq(p, 1)
            and sv.statically_known_true(sympy.Eq(Mod(numel, p), 0))
            for p in (parts, block)
        ):
            continue
        text = f"{parts} parts of {block} rows, {near:.2f}x lowering's {lowering} at the hint"
        if near > RECUT_NEAR:
            return f"nearest proven cut is {text}: outside {RECUT_NEAR}x"
        return parts, block, text
    return f"no part count is proven to divide {numel} rows"


def _node_state(snode: SchedulerNode) -> tuple[Any, ...]:
    return (
        snode._body,
        snode._sizes,
        snode.group,
        snode.read_writes,
        snode.unmet_dependencies,
    )


def _restore_node_state(snode: SchedulerNode, state: tuple[Any, ...]) -> None:
    snode._body, snode._sizes, snode.group = state[:3]
    snode.read_writes, snode.unmet_dependencies = state[3:]
    snode.clear_loop_body_dependent_caches(need_clear_tiling_cache=True)
    snode.node.get_default_sizes_body.clear_cache(snode.node)  # type: ignore[union-attr]


def _triton_backend(
    scheduler: Scheduler, node: BaseSchedulerNode
) -> TritonScheduling | None:
    from ..codegen.cuda_combined_scheduling import CUDACombinedScheduling
    from ..codegen.triton import TritonScheduling

    device = node.get_device()
    if device is None or not node.is_gpu():
        return None
    backend = scheduler.get_backend(device)
    if isinstance(backend, CUDACombinedScheduling):
        backend = backend._triton_scheduling
    return backend if isinstance(backend, TritonScheduling) else None


def _ineligible(scheduler: Scheduler, node: BaseSchedulerNode) -> str | None:
    if type(node) not in (SchedulerNode, FusedSchedulerNode, ScheduleTreeFusedNode):
        return f"node type {type(node).__name__}"
    if _triton_backend(scheduler, node) is None:
        return "not a triton gpu node"
    for snode in node.get_nodes():
        if not isinstance(snode, SchedulerNode) or not isinstance(
            snode.node, ir.ComputedBuffer
        ):
            return f"{snode.get_name()}: not a ComputedBuffer"
        # a mutation (MutationLayoutSHOULDREMOVE: the output is a graph buffer
        # overwritten in place) is a write to a second name of that storage;
        # an alias is a cat input realized into the concatenated buffer
        # (ConcatKernel.realize_into: NonOwningLayout over a ReinterpretView
        # of the base's StorageBox), written as a plain strided buffer with
        # the offset in the wrapper; any other aliasing layout declines
        for b in snode.get_outputs():
            if not b.get_aliases():
                continue
            layout = b.node.layout
            if not (
                isinstance(layout, ir.NonOwningLayout)
                and isinstance(layout.view, ir.ReinterpretView)
                and isinstance(layout.view.data, ir.StorageBox)
            ):
                view = getattr(layout, "view", None)
                return f"{snode.get_name()}: aliasing output ({type(layout).__name__} of {type(view).__name__})"
        # the reads with no index (WeakDep, StarDep) are the Member's:
        # orders between nodes, the mutated storage, or a whole-buffer read
        body = snode._body
        exprs = list(body.var_ranges.values()) + list(body.indexing_exprs.values())
        if free_unbacked_symbols(exprs):
            return f"{snode.get_name()}: unbacked symbols"
    return None


def _eligible(scheduler: Scheduler, node: BaseSchedulerNode) -> bool:
    return _ineligible(scheduler, node) is None


def _stock_pair_ineligible(
    scheduler: Scheduler, node: FusedMixOrderReductions
) -> str | None:
    """Why the post-pass cannot take Inductor's mix-order node as a pair
    member: the cases its own emission (policy.codegen_mix_order) leaves to
    Inductor, and a column side with a pointwise epilogue (it reads the
    column sums the wrapper finalizes)."""
    if config.triton.use_tensor_descriptor:
        return "mix-order node: tensor descriptors"
    if any(not s.is_reduction() for s in node.node2.get_nodes()):
        return "mix-order node: the column side has an epilogue"
    return _ineligible(scheduler, node.node1) or _ineligible(scheduler, node.node2)


def _rows_chunk(rows_node: BaseSchedulerNode) -> int:
    rows = MixOrderReduction.get_numel_rnumel(rows_node)[0]
    hint = V.graph.sizevars.optimization_hint(rows)
    return split_chunk(hint, rows_node.get_device())


def _as_stock_pair(
    scheduler: Scheduler, node: FusedMixOrderReductions, fn: Callable[..., Any]
) -> Any:
    """`fn` (realize_or_decline, plan_or_decline) on Inductor's mix-order
    node as the planner emits it (policy._plan_pair): the chunked-rows plan
    at Inductor's split size, the column side's lowering splits cancelled
    for the call and restored after it."""
    cols = list(node.node2.get_nodes())
    is_split = MixOrderReduction.is_split_reduction
    restores = [_cancel_split(c) for c in cols if is_split(c)]
    try:
        members = [Member.from_scheduler_node(c) for c in cols]
        chunk = _rows_chunk(node.node1)
        chunked = ({m.name: list(m.reduce_vars) for m in members}, chunk)
        return fn(scheduler, _members(node), chunked=chunked, chunked_only=True)
    finally:
        for r in restores:
            r()


def _shares_data(a: BaseSchedulerNode, b: BaseSchedulerNode) -> bool:
    if (
        a.get_buffer_names() & b.used_buffer_names()
        or b.get_buffer_names() & a.used_buffer_names()
    ):
        return True
    reads_a = OrderedSet(d.name for d in a.read_writes.reads)
    reads_b = OrderedSet(d.name for d in b.read_writes.reads)
    return bool(reads_a & reads_b)


def _alias_shared(
    scheduler: Scheduler, a: BaseSchedulerNode, b: BaseSchedulerNode
) -> bool:
    """A buffer of one node is, under another name, a buffer of the other (a
    piece of a concat realized in place, read as the concat's base):
    `_shares_data` compares names and does not see the pair."""
    used = a.used_buffer_names(), b.used_buffer_names()
    return any(
        base in theirs
        for mine, theirs in (used, used[::-1])
        for name in mine
        for base in alias_chain(name, scheduler)
    )


def _has_intermediate(
    scheduler: Scheduler,
    a: BaseSchedulerNode,
    b: BaseSchedulerNode,
    absorbable: OrderedSet[str],
) -> bool:
    """b depends on a through a node outside the pair; fusing them would put
    that node both before and after the kernel (the regular fuser's
    'intermediate nodes between node1 & node2' check). Split finalizes the
    tree absorbs into the kernel are not intermediates."""
    names = a.get_operation_names()
    outside = b.ancestors - names - b.get_operation_names() - absorbable
    return any(
        bool(scheduler.name_to_fused_node[n].ancestors & names)
        for n in outside
        if n in scheduler.name_to_fused_node
    )


def _why(reason: str, members: list[Member], kind: str) -> Decline:
    """Decline reason, tagged when the members hold opaque or gathered
    accesses, draw random numbers, write aliases or scatter, so the census
    can tell declines such a member may explain."""
    counts = {
        "opaque": sum(a.opaque for m in members for a in m.accesses),
        "gathers": sum(a.indirect for m in members for a in m.accesses),
        "rng": sum(
            1 for m in members if m.body is not None and m.body.has_op("load_seed")
        ),
        "alias": sum(bool(m.alias_of) for m in members),
        "scatter": sum(bool(m.scatters) for m in members),
    }
    tags = [f"{k}={n}" for k, n in counts.items() if n]
    return Decline(f"{reason} [{', '.join(tags)}]" if tags else reason, kind)


def realize_candidate(
    scheduler: Scheduler,
    snodes: list[BaseSchedulerNode],
    split: dict[tuple[str, int], Any] | None = None,
    grid_reduced: dict[str, sympy.Symbol | list[sympy.Symbol]] | None = None,
    refined: OrderedSet[tuple[str, int]] | None = None,
    chunked: tuple[dict[str, list[sympy.Symbol]], int] | None = None,
    inductor_only: bool = False,
    chunked_only: bool = False,
    combo_mask: bool | None = None,
    held: dict[tuple[str, int], int] | None = None,
    partition: dict[str, dict[sympy.Symbol, Partition]] | None = None,
    retile: bool = False,
    generalized: bool = False,
    candidate: bool = False,
    window: bool = False,
    baseline_programs: int | None = None,
    x_kept: bool = False,
    atom_loop: AtomLoop | None = None,
    flip_form: bool = False,
    reemit: bool = False,
    emit: bool = False,
    index64: bool = False,
    own_realizer: bool = False,
) -> tuple[Realized | None, str]:
    """Structure -> legality -> realization, without a lowering: what the
    hook estimates. `candidate` (a fusion candidate of the planner's, from
    realize_or_decline): the collapse rule applies ahead of the estimate
    and the invariants; a lone kernel's launch is its own. One realizer: an Inductor-shaped kernel takes Inductor's
    own realization (refining atoms its tiling splits), any other tree shape
    Inductor's rules per loop path (`realize_inductor`'s generalized branch).
    `inductor_only` (an Inductor-grouped node in replace mode) declines the
    generalized branch, so the node goes to Inductor's codegen; `chunked_only`
    (the mix-order planner's pair, stage 1) takes the chunked-grid plan or
    declines. `retile`: a lone node may take the 2-D tiling its own accesses
    pay for (retile.py); `generalized` skips the Inductor-shaped attempt;
    `own_realizer`: Kernel's.
    `emit` (plan_kernel's codegen): the index width is Inductor's guarded
    read; a candidate's is read without a guard (PlanningFeatures)."""
    backend = _triton_backend(scheduler, snodes[0])
    partition = partition or {}
    # `window`: a fusion candidate's members take a window of loads as a
    # reduction (window.py); a node priced or emitted as Inductor runs it does not
    members = [
        Member.from_scheduler_node(s, partition[s.get_name()], window=window)
        if s.get_name() in partition
        else Member.from_scheduler_node(s, window=window)
        for s in snodes
    ]
    for m in members:
        if m.bad:
            return None, Decline(f"{m.name}: {m.bad}")
    split = dict(split or {})
    refined = OrderedSet(refined or ())
    args = (members, split, grid_reduced, refined, chunked, held)
    # the probe's loop order is a placement: the kernel is built with it
    probe = (_forced_form(snodes, True) or {}).get("atom_loop")
    if atom_loop is None and probe is not None and probe.order != "tree":
        atom_loop = probe
    forms = (x_kept, atom_loop, flip_form, index64, own_realizer)
    kernel = Kernel(*args, *forms)
    # the size default's third arm: a candidate split split at a reference
    # boundary, then unified again (REALIZER_SHAPES.md)
    for _ in range(4):
        if kernel.error or not kernel.wanted_split:
            break
        split.update(kernel.wanted_split)
        refined |= OrderedSet(kernel.wanted_split)
        kernel = Kernel(*args, *forms)
    if kernel.error:
        return None, _why(kernel.error, members, "illegal")
    if backend is None:
        return None, _why(
            "inductor realization: no triton backend", members, "unsupported"
        )
    device = snodes[0].get_device()
    if device is None:
        raise AssertionError(f"{snodes[0].get_name()}: no device")
    # the one collapse predicate (realization.collapsed) on the structure's
    # program count, before the realizer's work for any of the candidate's
    # spellings (the internal corpus's post-pass spent its time realizing
    # pairs it then declined as collapsed); the forced mode takes the plan
    forced = os.environ.get("ST_FUSION_DECISION_BYPASS") == "1"
    sms = DeviceProperties.create(device).multi_processor_count
    programs = structure_programs(kernel) if candidate and not forced else None
    if programs is not None:
        if (why := collapsed(members, kernel.sizes, programs, sms)) is not None:
            return None, Decline(why, "policy")
    try:
        with V.graph.set_current_device(device):
            real: Realization | None = None
            for _ in range(4):
                res, why = realize_inductor(
                    kernel,
                    snodes,
                    backend,
                    inductor_only,
                    chunked_only,
                    combo_mask,
                    retile,
                    generalized,
                    reemit,
                    emit,
                )
                if not isinstance(res, dict):
                    real = res
                    break
                split.update(res)
                kernel = Kernel(*args, *forms)
                if kernel.error:
                    return None, _why(kernel.error, members, "illegal")
            else:
                why = "tiling boundaries did not settle after 4 refinements"
            if inductor_only and real is not None and real.inductor.generalized:
                # replace mode emits Inductor-shaped kernels only; the
                # generalized branch is the post-pass's
                real, why = (
                    None,
                    f"not Inductor-shaped: {inductor_shape_reason(kernel)}",
                )
    except NotImplementedError as e:
        return None, _why(str(e), members, "unsupported")
    if real is None:
        return None, _why(f"inductor realization: {why}", members, "unsupported")
    # TritonKernel.reduce_tile names a strict reduction's order only in a
    # kernel that pins its strict block (one reduce prefix); in any other
    # kernel the text is a plain reduce and the order would be dropped
    strict = [s.get_name() for s in snodes if s.has_strict_reduction()]
    spelled = real.inductor.ordered_step is not None  # a chunked grid's column sums
    if strict and real.inductor.strict_rblock is None and not spelled:
        tiling = real.inductor.tiling.items()
        reds = ", ".join(f"{p}[{n}]" for p, n in tiling if prefix_is_reduction(p))
        why = f"strict reduction {strict[0]}: the kernel (reduce dims {reds}) pins no strict block, its order would be dropped"
        return None, _why(why, members, "unsupported")
    real.baseline_programs = baseline_programs
    if candidate and not forced:
        # the realization's own count, named before the estimate and the
        # invariants (the structure's count agrees; ST_COLLAPSE_CHECK logs
        # a disagreement)
        if os.environ.get("ST_COLLAPSE_CHECK") and programs is not None:
            if programs != real.programs:
                log.warning(
                    "schedule_tree: structure programs %s != realization %s for %s",
                    programs,
                    real.programs,
                    [m.name for m in members],
                )
        if (why := collapsed(members, kernel.sizes, real.programs, sms)) is not None:
            return None, Decline(why, "policy")
    # the realization checks, before anything reads the realization (the
    # post-pass costs it through autotune_candidates, where Inductor's
    # check_config asserts on a floor the scalar grid cannot take)
    bad = invariants.check(kernel, real, None, "", members, snodes[0].get_device())
    if bad:
        return None, Decline("invariant: " + "; ".join(bad), "invariant")
    return Realized(kernel, real, members, backend), ""


def plan_kernel(
    scheduler: Scheduler,
    snodes: list[BaseSchedulerNode],
    split: dict[tuple[str, int], Any] | None = None,
    grid_reduced: dict[str, sympy.Symbol | list[sympy.Symbol]] | None = None,
    renames: dict[str, str] | None = None,
    codegen: bool = False,
    inductor_only: bool = False,
    refined: OrderedSet[tuple[str, int]] | None = None,
    chunked_only: bool = False,
    chunked: tuple[dict[str, list[sympy.Symbol]], int] | None = None,
    combo: ComboSeam | None = None,
    realized: Realized | None = None,
    held: dict[tuple[str, int], int] | None = None,
    partition: dict[str, dict[sympy.Symbol, Partition]] | None = None,
    retile: bool = False,
    window: bool = False,
    generalized: bool = False,
    frozen: FrozenConfig | None = None,
    baseline_programs: int | None = None,
    recompute_reloads: bool = False,
    x_kept: bool = False,
    atom_loop: AtomLoop | None = None,
    flip_form: bool = False,
    reemit: bool = False,
    index64: bool = False,
    own_realizer: bool = False,
) -> tuple[Plan | None, str]:
    """realize_candidate (unless `realized` is given) then lowering +
    emission (kept for codegen). `combo` (a ComboKernel sub-kernel, stage 1)
    realizes with Inductor's combo kwargs and emits the body alone onto the
    combo's shared args. `frozen`: the config the arbiter measured this
    kernel at, written into the emission's text (no autotune at run) only
    when the emission is the kernel that was measured. `recompute_reloads`:
    a read-back of a buffer an earlier loop stored is recomputed from its
    pointwise producer where exact (lower.Lowering)."""
    if realized is None:
        realized, why = realize_candidate(
            scheduler,
            snodes,
            split,
            grid_reduced,
            refined,
            chunked,
            inductor_only,
            chunked_only,
            None if combo is None else combo.optimize_mask,
            held,
            partition,
            retile,
            generalized,
            window=window,
            baseline_programs=baseline_programs,
            x_kept=x_kept,
            atom_loop=atom_loop,
            flip_form=flip_form,
            reemit=reemit,
            emit=codegen,
            index64=index64,
            own_realizer=own_realizer,
        )
        if realized is None:
            return None, why
    kernel, real, members, backend = (
        realized.kernel,
        realized.real,
        realized.members,
        realized.backend,
    )
    planned = isinstance(real.inductor.kernel_kwargs["features"], PlanningFeatures)
    if codegen and planned:
        raise AssertionError("an emitted kernel has planning features: no size guard")
    renames = dict(renames or {})
    for m in members:
        if m.write_bufs & OrderedSet(renames) and not m.grid_reduced:
            return None, f"{m.name}: lowering-split member is not a split partial"
    device = snodes[0].get_device()
    if device is None:
        raise AssertionError(f"{snodes[0].get_name()}: no device")
    count = metrics.generated_kernel_count
    # a planning-time emission names no workspace of the graph: the
    # codegen emission numbers them as Inductor does, in kernel order
    ws_start = None if codegen else next(V.graph.workspace_id)
    if ws_start is not None:
        V.graph.workspace_id = itertools.count(ws_start)
    try:
        with V.graph.set_current_device(device):
            # Inductor rewrites the body right before its codegen (int32
            # strength reduction, index_expr -> value_expr where the value
            # reaches data) and after its kernel's index-dtype guard
            # (SIMDKernel.__init__ -> select_index_dtype, then
            # _prepare_loop_body): the same order here, so the body's
            # BoundVars and the narrowing see the guarded size ranges
            # (RANGES_SNAPSHOT_REVIEW.md); idempotent on a prepared body
            if backend is not None:
                for s in snodes:
                    if not isinstance(s, SchedulerNode):
                        raise AssertionError(f"{s.get_name()}: not a SchedulerNode")
                    backend._prepare_loop_body(s._body)
                for m in members:
                    if m.body is not None and m.body is not m.snode._body:
                        backend._prepare_loop_body(m.body)  # the joined body
            prog = lower(
                str(Placeholder.KERNEL_NAME), kernel, real, renames, recompute_reloads
            )
            refused: list[dict[str, int]] = []
            added: list[dict[str, int]] = []
            if combo is None:
                try:
                    name = snodes[0].get_name()
                    refused = cost.refused_configs(name, kernel, real, scheduler)
                    added = cost.added_configs(name, kernel, real, scheduler)
                except Exception:
                    log.debug("schedule_tree: no guard read", exc_info=True)
            config = frozen and frozen.config
            emitter = Emitter(prog, snodes, real, codegen, config, refused, added)
            if combo is None:
                src = emitter.source()
            else:
                # the shared argument namespace and entry / CSE counters,
                # installed between the Adapter's construction and emission
                combo.kernel.create_sub_kernel(emitter.k)
                src = emitter.source(body_only=True)
    except NotImplementedError as e:
        return None, _why(str(e), members, "unsupported")
    finally:
        metrics.generated_kernel_count = count
        if ws_start is not None:
            V.graph.workspace_id = itertools.count(ws_start)
    # every acceptance path plans here: not a check config can turn off
    narrow = precision.check(scheduler, snodes, renames, emitter.p)
    if narrow is not None:
        # a candidate refused at select does not get here
        names = [s.get_name() for s in snodes]
        log.warning("schedule_tree: %s refused where it is lowered: %s", names, narrow)
        record_disposition("legality", names[0], narrow, at="plan")
        return None, Decline(narrow, "illegal")
    bad = invariants.check(kernel, real, emitter.p, src, members, device)
    if bad:
        return None, Decline("invariant: " + "; ".join(bad), "invariant")
    if frozen is not None and not frozen.matches(src):
        # another kernel than the one measured (a codegen in-place decision,
        # another realization): its config is not a measured fact for this
        # text, which may not even take its block arguments
        src = unpin_config(src)
        record_disposition(
            "codegen",
            snodes[0].get_name(),
            "frozen config dropped: the emission is not the measured kernel",
            frozen=frozen.config,
        )
        frozen = None
    plan = Plan(
        kernel,
        real,
        renames,
        emitter,
        src,
        frozen=frozen,
        partition=dict(partition or {}),
        window=window,
    )
    return plan, ""


def plan_or_decline(
    scheduler: Scheduler, snodes: list[BaseSchedulerNode], *args: Any, **kwargs: Any
) -> tuple[Plan | None, str]:
    """plan_kernel for a caller that has a fallback (Inductor's own codegen
    in replace mode, an unfused pair in the post-pass): a Python error in
    planning, lowering or emission becomes a named decline of kind
    `internal`, with the innermost tree frame in the text, and a warning
    with the traceback; under config.triton.schedule_tree_strict it is
    raised. `_codegen_fused` has no fallback and calls plan_kernel itself,
    keeping the real traceback."""
    try:
        return plan_kernel(scheduler, snodes, *args, **kwargs)
    except Exception as e:
        if config.triton.schedule_tree_strict:
            raise
        names = [s.get_name() for s in snodes]
        log.warning("schedule_tree: internal error planning %s", names, exc_info=True)
        return None, Decline(_internal_text(e), "internal")


def _cost_alone(
    scheduler: Scheduler, node: BaseSchedulerNode, cache: dict[Any, Any]
) -> tuple[KernelCost | None, str]:
    """The estimate's inputs for a node as Inductor would emit it alone (a
    tree node: its plan; Inductor's mix-order node: the planner's chunked
    plan of the pair, never its two sides apart), or the reason the tree
    cannot realize it."""
    if id(node) not in cache:
        if isinstance(node, ScheduleTreeFusedNode):
            k, r, why = node.plan.kernel, node.plan.real, ""
        else:
            if isinstance(node, FusedMixOrderReductions):
                rz, why = _as_stock_pair(scheduler, node, realize_or_decline)
            else:
                rz, why = realize_or_decline(scheduler, _members(node))
            if rz is None:
                cache[id(node)] = (None, why)
                return cache[id(node)]
            k, r = rz.kernel, rz.real
            r.alone = True
        kc = cost.kernel_cost(node.get_name(), k, r, scheduler)
        if isinstance(node, ScheduleTreeFusedNode) and node.plan.node_finish:
            kc = kc.node_form()  # the plan is the wrapper form's
        cache[id(node)] = (kc, "")
        cache[("real", id(node))] = r
        cache[("kr", id(node))] = (k, r)
    return cache[id(node)]


def _program_alone(
    scheduler: Scheduler, node: BaseSchedulerNode, cache: dict[Any, Any]
) -> Program | None:
    """The node's lowered Program as it is (a tree node: its plan's), the
    issue term's input; lowered on first use, cached beside its cost."""
    key = ("program", id(node))
    if key not in cache:
        plan: Plan | None
        if isinstance(node, ScheduleTreeFusedNode):
            plan = node.plan
        elif isinstance(node, FusedMixOrderReductions):
            plan, _ = _as_stock_pair(scheduler, node, plan_or_decline)
        else:
            # as Inductor emits it: the generalized branch declined, an
            # Inductor-grouped node's Program is Inductor-shaped
            plan, _ = plan_or_decline(scheduler, _members(node), inductor_only=True)
        cache[key] = plan.emitter.p if plan is not None and plan.emitter else None
        cache[("plan", id(node))] = plan
    return cache[key]


def _emitted_stores(plan: Plan | None) -> OrderedSet[str] | None:
    """The buffers a planned kernel stores (its emitter's output and in-out
    arguments): the stores the emission kept; None when the plan was not
    emitted."""
    if plan is None or plan.emitter is None:
        return None
    args = plan.emitter.k.args
    return OrderedSet(getattr(args, "output_buffers", {}).keys()) | OrderedSet(
        getattr(args, "inplace_buffers", {}).keys()
    )


def _facts_alone(
    scheduler: Scheduler, node: BaseSchedulerNode, cache: dict[Any, Any]
) -> dict[str, Any] | None:
    """The interpreter's facts for a side as Inductor would emit it: its own
    Program (_program_alone, inductor_only) under its own realization and
    its fastest config (the cost's), the stores it emits read from its
    emitter's argument map; marked with its source (the tree's lowering of
    an Inductor-grouped node: the parity suite tolerates a duplicate
    reduction Inductor merges and a dead where on a grid mask, so the
    reduction count may differ by those, the loads do not). None when the
    side has no Program."""
    key = ("facts", id(node))
    if key in cache:
        return cache[key]
    from . import interpret as _interpret

    facts = None
    try:
        kc, _ = _cost_alone(scheduler, node, cache)
        prog = _program_alone(scheduler, node, cache)
        real = cache.get(("real", id(node)))
        plan = cache.get(("plan", id(node)))
        if kc is not None and prog is not None and real is not None:
            exe = _interpret.execution_of(prog, real, kc.config, _emitted_stores(plan))
            numels = {
                prm.name: int(
                    V.graph.sizevars.optimization_hint(V.graph.get_numel(prm.name))
                )
                for prm in prog.params
                if prm.role in ("in", "out", "inout")  # codespell:ignore inout
            }
            facts = _interpret.summary(prog, exe, numels)
            facts["node"] = node.get_name()
            facts["config"] = dict(kc.config)
            facts["source"] = (
                "plan"
                if isinstance(node, ScheduleTreeFusedNode)
                else "tree lowering, inductor_only"
            )
            facts["n_reductions"] = prog.n_reductions
    except Exception:
        log.debug(
            "schedule_tree: no interpreter facts for %s", node.get_name(), exc_info=True
        )
        if os.environ.get("ST_COST_DEBUG"):
            traceback.print_exc()
    cache[key] = facts
    return facts


def issue_elements(prog: Program, emitted: OrderedSet[str] | None = None) -> int:
    """Statement-elements a Program issues: every Op, Load, Store, Reduce and
    Fold that reaches a surviving store (loopir.live_statements; Triton's
    DCE drops the rest: Q_nvfp4_block's dead full-tile encode was 6 us of
    issue beyond the sides), times the extents of the dims it runs over
    (its value's own, the loops enclosing it, and the grid: every program
    runs it). `emitted`: the kernel's own output and in-out buffers."""
    sv = V.graph.sizevars
    grid = OrderedSet(g.dim for g in prog.grid)
    live = live_statements(prog, emitted)

    def span(dims: OrderedSet[Any]) -> int:
        n = 1
        for d in dims:
            n *= sv.optimization_hint(d.extent)
        return n

    def count(stmts: list[Any], loops: OrderedSet[Any]) -> int:
        total = 0
        for st in stmts:
            if isinstance(st, (Loop, Masked)):
                inner = loops | OrderedSet([st.dim]) if isinstance(st, Loop) else loops
                total += count(st.body, inner)
                continue
            if not isinstance(st, (Op, Load, Store, Reduce, Fold)):
                continue
            if id(st) not in live:
                continue
            vals = defs(st) or reads(st)
            dims = OrderedSet(d for v in vals for d in getattr(v, "dims", ()))
            total += span(dims | loops | grid)
        return total

    return count(prog.body, OrderedSet())


@dataclasses.dataclass
class Candidate:
    """One tree the move proposes: plain fusion, or `group` grid-reduced
    across the blocked atoms `rows` in `chunks` rows per program, spelled as
    the IR's `chunked` fact (the persistent realization) or as a split of the
    rows var with the chunk level grid-reduced (the looped one)."""

    kind: str  # "fuse" | "grid_reduce" | "held"
    group: tuple[str, ...] = ()
    rows: tuple[str, ...] = ()
    chunked: tuple[dict[str, list[sympy.Symbol]], int] | None = None
    split: dict[tuple[str, int], int] | None = None
    # the split spelling's bare var (its outermost atom the chunk slot), or
    # the lane spelling's list of vars every atom of which joins the grid
    # (no chunk: one partial per lane along the rows)
    grid_reduced: dict[str, sympy.Symbol | list[sympy.Symbol]] | None = None
    # the held move: (member, var position) -> rows kept inside the program
    held: dict[tuple[str, int], int] | None = None
    # the members' partitions the candidate is made on (a move's cut,
    # PARTITION_PROPOSER): None, the members whole
    partition: dict[str, dict[Any, Partition]] | None = None
    # the realization keeps x on the single grid atom where the default form
    # is one row a program (Kernel.x_kept): beside a chunkless grid_reduce
    # candidate, and beside a plain fuse the default realization built
    # persistent and scalar (the looped nest with x kept measured behind its
    # scalar form where the price put it first); ranked by the price
    x_kept: bool = False
    # the realization walks the tree's small padded tile levels in steps
    # (Kernel.atom_loop): a second form of the same tree
    atom_loop: AtomLoop | None = None
    # Kernel.own_realizer: the candidates of a late re-cut whose masked take
    # the tree realized, and of a node that holds such a plan
    own_realizer: bool = False

    @property
    def chunk(self) -> int:
        if self.chunked is not None:
            return self.chunked[1]
        return next(iter(self.split.values())) if self.split else 0

    def with_chunk(self, k: int) -> Candidate:
        chunked = (self.chunked[0], k) if self.chunked is not None else None
        split = dict.fromkeys(self.split, k) if self.split else None
        return dataclasses.replace(self, chunked=chunked, split=split)

    def __str__(self) -> str:
        cut = " cut" if self.partition else ""
        if self.atom_loop is not None:
            cut += f", {self.atom_loop}"
        if self.kind == "fuse":
            return ("fuse (x kept)" if self.x_kept else "fuse") + cut
        if self.kind == "held":
            return f"held {self.held}{cut}"
        if self.chunked is None and self.split is None:
            form = "lanes, x kept" if self.x_kept else "lanes"
        else:
            form = f"{'chunked' if self.chunked is not None else 'split'} {self.chunk}"
            form += ", x kept" if self.x_kept else ""
        return f"grid_reduce {list(self.group)} across {list(self.rows)} ({form}){cut}"


def propose(members: list[Member]) -> list[Candidate]:
    """The move's candidates on unified members (MIXORDER_FP_PLAN.md
    section 1): plain fusion, and for every set of splittable reductions
    over one atom set R that some other member is parallel along, R blocked
    across programs with those members grid-reduced (their partials
    finalized after the kernel), in both constructions the IR has: the
    `chunked` fact and, when one var spans R, the split of that var. The
    chunk is a placeholder the fusion decision replaces."""
    kernel = Kernel(members)  # unify, so atoms are comparable across members
    out = [Candidate("fuse")]
    # one group per atom set: a free-order sum over R is the same under any
    # one-to-one walk of R, so each column member keeps its own order of it
    groups: dict[tuple[str, ...], list[Member]] = {}
    for m in members:
        if m.is_reduction and m.snode is not None and splittable(m.rtype):
            groups.setdefault(tuple(sorted(m.reduced)), []).append(m)
    for group in groups.values():
        rows = tuple(group[0].reduced)
        one_order = all(tuple(m.reduced) == rows for m in group)
        row_set = OrderedSet(rows)
        others = [m for m in members if m not in group]
        if not rows or not all(any(a in o.parallel for o in others) for a in rows):
            continue
        col_vars: dict[str, list[sympy.Symbol]] = {}
        for m in group:
            vs = [
                v
                for v in m.reduce_vars
                if v in m.var_splits and OrderedSet(m.atoms_of(v)) <= row_set
            ]
            if OrderedSet(a for v in vs for a in m.atoms_of(v)) != row_set:
                break
            col_vars[m.name] = vs
        else:
            k = CHUNKS[0]
            for construction in ("chunked", "split"):
                if construction == "chunked":
                    cand = Candidate(
                        "grid_reduce", tuple(col_vars), rows, (col_vars, k)
                    )
                else:
                    spanning = {
                        m.name: v
                        for m in group
                        for v in col_vars[m.name]
                        if OrderedSet(m.atoms_of(v)) == row_set
                    }
                    if len(spanning) != len(group) or not one_order:
                        continue
                    m0 = group[0]
                    split = {(m0.name, m0.vars.index(spanning[m0.name])): k}
                    cand = Candidate(
                        "grid_reduce", tuple(col_vars), rows, None, split, spanning
                    )
                out.append(cand)
    out += _lane_candidates(members, kernel.sizes)
    # the x-kept form beside each chunkless grid_reduce candidate: the
    # reduced side's own kernel as Inductor emits it (its text, its X block
    # list) with the partials stored per lane
    out += [
        dataclasses.replace(c, x_kept=True)
        for c in out
        if c.kind == "grid_reduce" and c.chunked is None
    ]
    out += [Candidate("held", held=h) for h in _held_candidates(members)]
    return out


def _outer_run_holds(
    c: Member, members: list[Member], run: list[str], sizes: dict[str, Any]
) -> bool:
    """The two size-only checks of a shorter outer run (the grid keeps `run`,
    c reduces its other atoms inside the program), both refusals the
    realization would give later: the launch is not a collapse on the grid
    the structure picks (realization.collapsed), and what c iterates under
    its in-program reduce loops holds as a tile at the minimum of two live
    values (a carry cannot span a looped level)."""
    reducers = OrderedSet([o.name for o in members if any(a in run for a in o.reduced)])
    grid = OrderedSet(
        a
        for m in members
        for a in (*m.parallel, *run)
        if all(a in o.parallel or (a in run and o.name in reducers) for o in members)
    )
    hint = V.graph.sizevars.optimization_hint
    sms = DeviceProperties.create(c.snode.get_device()).multi_processor_count
    programs = math.prod(hint(sizes[a]) for a in grid)
    if collapsed(members, sizes, programs, sms) is not None:
        return False
    tile = [sizes[a] for a in c.parallel if a not in grid]
    if not all(e.is_Integer for e in tile):
        return False
    return persistent_fits(math.prod(next_power_of_2(int(e)) for e in tile), 2)


def _lane_candidates(members: list[Member], sizes: dict[str, Any]) -> list[Candidate]:
    """The grid-reduce move without a chunk: every reduce var of a column
    member whose atoms another member is parallel along joins the grid, one
    partial per lane along them, the finalize reducing the slots (a row
    kernel's shape: the sink grad's (B, S) under a row member over (B, H,
    S), where the chunked spelling kept B a 2-wide tile under the column
    loop). Every reduction member reducing those atoms grid-reduces them
    too. The partials (a slot per program) are priced by the decision: a
    column sum's would be the matrix again, and the chunked spelling wins.
    Each shorter outer run of those atoms is a candidate too where its sizes
    hold (_outer_run_holds): the atoms left out stay reduce loops of the
    column member inside the program, so they leave the grid for every
    member (a LayerNorm backward's column sums over (B, T) beside its row
    kernel: B on the grid, one partial per B instead of one per row)."""
    out: list[Candidate] = []
    for c in members:
        if not c.is_reduction or not splittable(c.rtype) or c.snode is None:
            continue
        elsewhere = OrderedSet(a for o in members if o is not c for a in o.parallel)
        # per reduce var, the outer run of its atoms parallel elsewhere: the
        # whole var, or a joined var's atoms at places >= a place (resolved by
        # Kernel after unify, so a split seed refining the var keeps them)
        atoms: OrderedSet[str] = OrderedSet()
        for v in c.reduce_vars:
            if v not in c.var_splits:
                continue
            for p, _ in reversed(c.var_splits[v]):  # outer to inner
                if c.split_atom[(v, p)] not in elsewhere:
                    break
                atoms.add(c.split_atom[(v, p)])
        if not atoms:
            continue
        runs = [list(atoms)]
        for k in range(len(atoms) - 1, 0, -1):
            if _outer_run_holds(c, members, list(atoms)[:k], sizes):
                runs.append(list(atoms)[:k])
        for run in runs:
            cand = _lane_candidate(members, run)
            if cand is not None and cand not in out:
                out.append(cand)
    return out


def _lane_candidate(members: list[Member], atoms: list[str]) -> Candidate | None:
    """The lane candidate grid-reducing `atoms`, or None when a reduction
    member holds them inside a var's chain or is not splittable."""
    by = {m.name: m for m in members}

    def selection(o: Member) -> list[Any] | None:
        """o's reduce vars holding the atoms, as whole vars and outer runs
        (var, place); None when the atoms sit inside a var's chain."""
        sel: list[Any] = []
        for u in o.reduce_vars:
            if u not in o.var_splits:
                continue
            places = [p for p, _ in reversed(o.var_splits[u])]
            held = [p for p in places if o.split_atom[(u, p)] in atoms]
            if not held:
                continue
            if held != places[: len(held)]:
                return None
            sel.append(u if len(held) == len(places) else (u, held[-1]))
        return sel

    levels: dict[str, Any] = {}
    for o in members:
        if not o.is_reduction:
            continue
        sel = selection(o)
        if sel is None:
            levels = {}
            break
        if sel:
            levels[o.name] = sel
    if not levels or not all(splittable(by[n].rtype) for n in levels):
        return None
    return Candidate("grid_reduce", tuple(levels), tuple(atoms), None, None, levels)


def _held_candidates(
    members: list[Member], min_programs: int = 1
) -> list[dict[tuple[str, int], int]]:
    """Held moves to try: a pointwise member whose atoms some other member
    does not iterate at all (today a loop, so the kernel has few programs)
    keeps rows of its vars inside the program; the quotients are the grid
    and the members without its atoms are replicated along them. The hold is
    a tile first (`_tiled_hold`: a lane of rows on every var, the innermost
    grown to about a wave of programs), then the suffix holds behind it for
    the members whose tile the realizer refuses. Candidates are structural
    guesses: Kernel and the realization decide their legality; the hook
    ranks them, and the tile wins a tie (it is proposed first). The members
    are the ones `propose` unified."""
    out: list[dict[tuple[str, int], int]] = []
    sv = V.graph.sizevars
    # a kernel drawing random values (in any member: Inductor realizes a
    # rand_like as its own node beside the cast that reads it) keeps the
    # layout the stream is drawn on: Inductor's four-per-round draw (rand4x)
    # wants the tile's offsets in one contiguous run, which the plain hold's
    # flattened tile gives and a [rows x lane] tile does not (tl.rand per
    # element then, and a different stream from the flag-off kernel's)
    draws = any(
        n.op == "call_method" and n.target in RANDOM_OPS
        for o in members
        if o.body is not None
        for n in o.body.get_nodes()
    )
    for m in members:
        if m.is_reduction or m.snode is None or not m.iter_vars:
            continue
        others = [o for o in members if o is not m]
        mine = OrderedSet(m.parallel)
        if not any(
            not (mine & OrderedSet(o.loop_atoms + o.grid_reduced)) for o in others
        ):
            continue
        if any(
            o.scatters or o.mutates
            for o in others
            if not (mine & OrderedSet(o.loop_atoms))
        ):
            continue
        # a replicated member runs once per program of the hold's grid: one
        # with a parallel extent of its own outside the held atoms (the BB
        # maxGridSize row: a 128100-column sum beside a pad member's 128104
        # columns, which unify as other atoms) would multiply the two into
        # the grid (x ~ 2.6e14). The hold replicates row statistics and
        # scalars, members parallel along the held atoms or none
        if any(
            OrderedSet(o.parallel) - mine
            for o in others
            if not (mine & OrderedSet(o.loop_atoms + o.grid_reduced))
        ):
            continue
        ranges = [sv.optimization_hint(m.ranges[v]) for v in m.iter_vars]
        tiled = (
            None
            if draws
            else _tiled_hold(m, ranges, persistent_programs(m.snode.get_device()))
        )
        if tiled is not None and tiled not in out:
            out.append(tiled)
        # the suffix holds behind the tile: every suffix of whole vars behind
        # a prefix of about a wave of programs or more (the shortest first:
        # the most rows held per program), and the last var cut into
        # (programs, rows). The realizer refuses the tile on some members (a
        # three-var member's tile is five loop nests), and there a suffix
        # hold is the fusion (Q_nvfp4_global's last step, 157 -> 47.5 us);
        # the longer prefixes are the alternatives the priced decision and
        # the arbiter choose among (case 7: one program per token holding
        # heads x D, or a program per token and head holding D)
        sms = DeviceProperties.create(m.snode.get_device()).multi_processor_count
        target = max(min_programs, 4 * sms)
        # the cuts, outermost first: a var's places (where another member's
        # access split it in unify: a joined var keeps its boundaries there,
        # not in its shape) ahead of the var's end
        numel = math.prod(ranges)
        for j, (v, r) in enumerate(zip(m.iter_vars, ranges)):
            behind = {(m.name, i): ranges[i] for i in range(j + 1, len(ranges))}
            places = OrderedSet(
                sv.optimization_hint(p) for p, _ in m.var_splits.get(v, [])
            )
            cuts = [
                {(m.name, j): p, **behind}
                for p in sorted(places, reverse=True)
                if 1 < p < r and r % p == 0
            ]
            cuts.append(behind)
            for held in cuts:
                rows = math.prod(held.values()) if held else 1
                if numel // rows < target:
                    continue
                if not held:
                    # the last var cut into (programs, rows), bracketing each
                    # program target the holds aim at (the chunk's sixteen per
                    # SM, the suffix hold's four, the tile hold's two waves):
                    # a joined var has no var boundary for a tile to stop at
                    device = m.snode.get_device()
                    wants = (None, target, 2 * persistent_programs(device))
                    for want in wants:
                        chunk = held_chunk(r, device, min_programs, want)
                        if chunk is None:
                            continue
                        for c in (chunk, 2 * chunk):
                            if (
                                r % c == 0
                                and r // c >= min_programs
                                and {(m.name, j): c} not in out
                            ):
                                out.append({(m.name, j): c})
                    break
                if held not in out:
                    out.append(held)
        log.debug("held: %s ranges %s -> %s", m.name, ranges, out[-2:])
    return out


def _tiled_hold(
    m: Member, ranges: list[int], wave: int
) -> dict[tuple[str, int], int] | None:
    """The hold as a tile: a lane of rows on every var of the member, since
    the kernel's members may read or write contiguously along any of them (a
    lane of 2 elements fetches a 32-byte sector for 4 bytes; a hold of the
    outermost var alone gave the Float8Linear casts 8x the sectors), and the
    innermost var grown until about a wave of programs remains. The rows are
    the generator's lane floor (configs.lane_floor) applied to the held
    member."""
    if len(ranges) < 2:
        return None
    elem = min(
        (V.graph.get_dtype(b).itemsize for b in m.read_bufs | m.write_bufs), default=4
    )
    rows = []
    for r in ranges:
        p = lane_floor(r, elem)
        while p > 1 and r % p:
            p //= 2
        rows.append(p)
    programs = 1
    for r, p in zip(ranges, rows):
        programs *= r // p
    last = len(ranges) - 1
    while (
        programs > 2 * wave
        and rows[last] * 2 <= ranges[last]
        and ranges[last] % (rows[last] * 2) == 0
    ):
        rows[last] *= 2
        programs //= 2
    if all(p == 1 for p in rows):
        return None
    return {(m.name, i): p for i, p in enumerate(rows) if p > 1}


# a move's partition proposal for a node's members: snodes -> {member name:
# {var: Partition}}; a move registers itself here (none in this commit)
PARTITION_PROPOSER: Callable[[list[Any]], dict[str, dict[Any, Partition]]] | None = None


def held_chunk(
    rows: int, device: torch.device, min_programs: int = 1, want: int | None = None
) -> int | None:
    """Rows per program for the held move: a power of two dividing `rows`
    that leaves about `want` programs, sixteen per SM by default (a streaming
    pointwise lane wants a few waves of programs, a replicated member wants
    few programs), at least 256 and at least `min_programs` programs."""
    sms = DeviceProperties.create(device).multi_processor_count
    chunk = 1 << max(0, (rows // max(want or 16 * sms, min_programs)).bit_length() - 1)
    while chunk >= 256 and rows % chunk:
        chunk //= 2
    if chunk < 256 or rows // chunk < min_programs:
        return None
    return chunk


def realize_or_decline(
    scheduler: Scheduler,
    snodes: list[BaseSchedulerNode],
    cand: Candidate | None = None,
    **kwargs: Any,
) -> tuple[Realized | None, str]:
    """realize_candidate for a candidate, a Python error a named `internal`
    decline (as plan_or_decline)."""
    try:
        if cand is None:
            return realize_candidate(scheduler, snodes, **kwargs)
        return realize_candidate(
            scheduler,
            snodes,
            cand.split,
            cand.grid_reduced,
            chunked=cand.chunked,
            held=cand.held,
            candidate=True,
            window=True,
            partition=cand.partition,
            x_kept=cand.x_kept,
            atom_loop=cand.atom_loop,
            own_realizer=cand.own_realizer,
        )
    except Exception as e:
        if config.triton.schedule_tree_strict:
            raise
        names = [s.get_name() for s in snodes]
        log.warning("schedule_tree: internal error realizing %s", names, exc_info=True)
        return None, Decline(_internal_text(e), "internal")


def _internal_text(e: Exception) -> str:
    site = ""
    for frame in reversed(traceback.extract_tb(e.__traceback__)):
        if "schedule_tree" in frame.filename:
            site = f" @ {os.path.basename(frame.filename)}:{frame.lineno}"
            break
    return f"internal error: {type(e).__name__}: {e}{site}"


CHUNKS = (16, 32, 64, 128, 256)  # rows per program the move tries, smallest first


def _repriced(
    scheduler: Scheduler,
    base: list[KernelCost],
    sources: list[tuple[str, Any, Any]] | None,
) -> list[KernelCost]:
    """The sides priced again under the active terms (a shadow context): each
    side's fastest config is re-chosen as `kernel_cost` would with the term
    on, instead of the config the live pricing cached -- a side priced at
    its off-chosen config under a floor it would have avoided over-credits
    the fusion (PERCTA_narrow_rows_scalar: XBLOCK 8 at 167 MB under the
    programs' floor where XBLOCK 32 is 132). The epilogue flag is the live
    base's."""
    if not sources or len(sources) != len(base):
        return base
    out = []
    for (n, k, r), b in zip(sources, base):
        kc = cost.kernel_cost(n, k, r, scheduler)
        if b.finalize_launches and not kc.finalize_launches:
            kc = kc.node_form()  # a side that carries a node finish
        out.append(dataclasses.replace(kc, epilogue=b.epilogue))
    return out


class Scored(NamedTuple):
    """A candidate `select` takes: at its chosen chunk, with the candidate it
    was realized as and that realization, its net saving negated, and the
    form its finalizes were priced in with why (`finalize_form`'s result on
    the chosen chunk's own realization: the take path builds that form, and
    prices the wrapper again when the node form declines)."""

    cand: Candidate
    realized_as: Candidate
    rz: Realized
    rank: float
    form: tuple[str, str]


def _split_sizes_agree(node: BaseSchedulerNode) -> bool:
    """What `MixOrderReduction.get_numel_rnumel` asserts of a node of split
    reductions: they share one (numel, rnumel) pair. `stock_mix_order_chunk`
    joins a neighbor to one side of Inductor's node, and a column sum joined
    to a column sum of another width is a node that helper cannot take."""
    if not MixOrderReduction.is_split_reduction(node):
        return True
    sv, sizes = V.graph.sizevars, []
    for s in node.get_nodes():
        buf = s.node if isinstance(s, SchedulerNode) and s.is_reduction() else None
        if not isinstance(buf, ir.ComputedBuffer):
            continue
        ranges, rranges = buf._original_ranges, buf._original_reduction_ranges
        if ranges is None or rranges is None:
            return False
        sizes.append([sv.simplify(sympy_product(r)) for r in (ranges, rranges)])
    same = sv.statically_known_equals
    return bool(sizes) and all(
        same(x, y) for o in sizes[1:] for x, y in zip(sizes[0], o)
    )


def stock_mix_order_chunk(a: BaseSchedulerNode, b: BaseSchedulerNode) -> int | None:
    """Rows per program of the mix-order kernel Inductor's own pass would
    launch for this pair (`realization.split_chunk`); None when that pass
    would not fuse the pair. Its node with a neighbor is asked as the pair
    that pass meets when the fuser joined the neighbor to one side first.
    That pass's size floors go through `evaluate_expr`: a chunk preference
    installs no guard, so they are read statically or at the hint here."""
    plain = (SchedulerNode, FusedSchedulerNode)
    pairs = [(a, b)]
    stock = [n for n in (a, b) if isinstance(n, FusedMixOrderReductions)]
    if len(stock) == 1 and any(type(n) in plain for n in (a, b)):
        n = stock[0]

        def joined(side: BaseSchedulerNode) -> BaseSchedulerNode:
            nodes = [s for x in (a, b) for s in (side if x is n else x).get_nodes()]
            return FusedSchedulerNode(n.scheduler, nodes)

        pairs = [(joined(n.node1), n.node2), (n.node1, joined(n.node2))]
    mix_on = config.patch({"triton.mix_order_reduction": True})
    with mix_on, V.graph.sizevars.shape_env.suppress_guards():
        for x, y in pairs:
            if any(type(s) not in plain for s in (x, y)):
                continue
            if not (_split_sizes_agree(x) and _split_sizes_agree(y)):
                continue
            if MixOrderReduction.can_fuse(x, y):
                return _rows_chunk(x if MixOrderReduction.is_contiguous_node(x) else y)
    return None


def select(
    scheduler: Scheduler,
    base: list[KernelCost],
    realized: list[tuple[Candidate, Realized]],
    device: torch.device,
    prune: bool = True,
    base_sources: list[tuple[str, Any, Any]] | None = None,
    pending: dict[BaseSchedulerNode, SchedulerNode] | None = None,
    realize: Callable[[Candidate], Realized | None] | None = None,
    stock_chunk: int | None = None,
    finish: str | None = None,
) -> tuple[list[Scored], str]:
    """The fusion decision (MIXORDER_FP_PLAN.md section 3; the profitability check and the feasibility guards): each realized candidate
    against the kernels it replaces (`base`: the sides as Inductor emits
    them and the split finalizes it absorbs) through `cost.fusion_decision`; a
    grid-reduce candidate takes `stock_chunk` (the pair is one Inductor's
    mix-order pass fuses: its kernel's rows per program) when the saving
    carries its partials, else the smallest chunk (the most programs) whose
    partials the saving carries, each chunk priced in the form it ships in
    (`finalize_form` on the chunk's own realization: the chunked spelling's
    chunks share the candidate's grid; a split chunk is a boundary of the
    rows var, so its grid is its own and `realize` makes it). The taken
    candidates, largest net saving first, each with the candidate it was
    realized as and the form it was priced in, and the decision text.
    `finish`: the one finish a round on a node-finished kernel is priced
    under, its sides in `base` priced the same: "node" offers the node form
    only, "wrapper" every form with its finalizes in the wrapper."""
    dev = cost.device_constants(device)
    bytes_base, base_lines = cost.base_bytes(base, dev)
    scored: list[Scored] = []
    notes = []
    chunks: tuple[int, ...] = CHUNKS
    if config.triton.mix_order_reduction_split_size is not None:
        chunks = (config.triton.mix_order_reduction_split_size,)
    # the gate's forced mode; under the arbiter (prune=False) the model only
    # orders the candidates, the measurement decides
    forced = os.environ.get("ST_FUSION_DECISION_BYPASS") == "1"
    bypass = not prune or forced
    # the sides under each shadow's term, their configs re-chosen there
    with cost.shadow_chain():
        base_chain = _repriced(scheduler, base, base_sources)
    with cost.shadow_programs():
        base_programs = _repriced(scheduler, base, base_sources)
    pairs = OrderedSet(s.get_name() for s in pending or ())
    # the wrapper form binds each pending finalize's buffer rounded: refused
    # here, ahead of the price, the forced mode and the arbiter, when a
    # reader took the unrounded value in Inductor's kernel; the node form
    # (the finalize stays a node, with that reader) is still priced
    narrow = precision.cut(
        scheduler, [f.get_outputs()[0].get_name() for f in (pending or {}).values()]
    )
    refused = 0
    for cand, rz in realized:
        if (gap := unconfigured(rz.real)) is not None:
            notes.append(f"{cand}: {gap}")
            continue
        # the split chunks' realizations, made only where the form reads
        # them (every column member a pair: `finalize_form`'s last limit)
        rungs: dict[int, Realized | None] = {cand.chunk: rz}
        own_rungs = (
            realize is not None
            and cand.split is not None
            and bool(pairs)
            and all(n in pairs for n in cand.group)
        )

        picks: list[str] = []

        def decide(
            base: list[KernelCost] = base,
        ) -> tuple[KernelCost, Decision, tuple[str, str]]:
            kc = cost.kernel_cost(str(cand), rz.kernel, rz.real, scheduler)
            options = [(kc, cand)]
            if cand.kind == "grid_reduce" and kc.rows and cand.chunk:
                ladder = [k for k in chunks if kc.rows >= 2 * k]
                options = [
                    (kc.with_chunk(k), cand.with_chunk(k)) for k in ladder
                ] or options
            # every offered chunk priced in its own form: Inductor's chunk
            # when the pair is its mix-order pass's and the saving carries its
            # partials, else the first (chunks ascending) whose partials the
            # saving carries, the first of all when none does or the decision
            # is forced (a forced text stays). The arbiter measures the chunk
            # the price ships
            priced = []
            for o, c in options:
                if own_rungs and c.chunk not in rungs:
                    rungs[c.chunk] = realize(c)  # type: ignore[misc]
                r = rungs.get(c.chunk, rz)
                form = ("wrapper", f"{c} does not realize")
                if r is not None:
                    form = finalize_form(c, r, pending)
                if finish == "wrapper" and form[0] == "mo2":
                    form = ("wrapper", "")
                if (narrow is not None or finish == "node") and form[0] != "mo2":
                    continue
                o = o.node_form() if form[0] == "mo2" else o
                t = (o, cost.fusion_decision(base, o, dev), form)
                if forced:
                    return t
                priced.append(t)
            if not priced:
                return (
                    options[0][0],
                    cost.fusion_decision(base, kc, dev),
                    ("refused", ""),
                )
            stock = [t for t in priced if t[0].chunk == stock_chunk]
            if stock and not picks:
                # what the price alone would have launched, for the offline table
                best = min(priced, key=lambda t: (not t[1].profitable, t[1].ratio or 0))
                picks.append(
                    f" [Inductor's chunk {stock_chunk}: ratio {stock[0][1].ratio or 0.0:.3f};"
                    f" the price's pick: chunk {best[0].chunk}, ratio {best[1].ratio or 0.0:.3f}]"
                )
            if stock and stock[0][1].profitable:
                return stock[0]
            return next((t for t in priced if t[1].profitable), priced[0])

        option, decision, form = decide()
        if narrow is not None and form[0] == "refused":
            notes.append(f"{cand}: {narrow}")
            refused += 1
            record_disposition("legality", str(cand), narrow, at="select")
            continue
        if form[0] == "refused":
            notes.append(f"{cand}: not a node finish")
            continue
        # the per-program chain's verdict, recorded beside the decision's
        # own while the term is off (the held-out run reads it out of sample)
        with cost.shadow_chain():
            _, shadow, _ = decide(base_chain)
        chain = f" [chain shadow: {'take' if shadow.profitable else 'decline'}, saved {shadow.saved / 2**20:.1f} MB, added {shadow.added / 2**20:.1f} MB]"
        # the per-program floor's verdict, recorded the same way (plan 3as)
        with cost.shadow_programs():
            _, shadow_p, _ = decide(base_programs)
        chain += f" [programs shadow: {'take' if shadow_p.profitable else 'decline'}, saved {shadow_p.saved / 2**20:.1f} MB]"
        chain += "".join(picks)
        if not (decision.profitable or bypass):
            notes.append(f"{cand}: {decision.text}{chain}")
            continue
        chosen = cand.with_chunk(option.chunk) if option.chunk else cand
        notes.append(
            f"{chosen}: {'forced' if bypass and not decision.profitable else 'ok'} {decision.text}{chain}"
        )
        scored.append(Scored(chosen, cand, rz, -decision.net, form))
    # the forced mode's test seam: candidates whose text names ST_FUSION_DECISION_PREFER
    # (a kind, or a spelling such as "split") rank first
    prefer = os.environ.get("ST_FUSION_DECISION_PREFER") if bypass else None
    scored.sort(
        key=lambda x: (prefer is not None and prefer not in str(x.cand), x.rank)
    )
    text = f"sides {bytes_base / 2**20:.1f} MB in {len(base)} kernels [{'; '.join(base_lines)}] vs {' | '.join(notes)}"
    # no candidate reached the price: the decline is the rule's, not the price's
    if 0 < refused == len(realized):
        return scored, Decline(text, "illegal")
    return scored, text


def _issue_decision(
    scheduler: Scheduler,
    base: list[KernelCost],
    cand: Candidate,
    rz: Realized,
    plan: Plan,
    side_programs: Callable[[], list[Program | None]] | None,
    device: torch.device,
) -> Decision | None:
    """The hook's decision once more, with the issue term, for a plan that
    recomputes a producer or replicates a member: the fused Program's
    statement-elements beyond the sides' own (a recompute re-evaluates the
    producer's body at the consumer's coordinates: torchao's mxfp4 pack ran
    a 67-statement body twice per byte, compute-bound at 0.89x; the held
    move runs a member without the grid's atoms whole in every program:
    mbl_feed's CE backward replicated a 1536-lane count into 1536 programs)
    at the issue rate, a cost the bytes terms cannot see (kernel_cost's L2
    re-read charge covers a replicated member's reads, not its statements).
    Counted on the lowered Programs, after the lowering's coordinate cache
    and ahead of Triton's CSE, so only once the plan is lowered. None when
    the plan stands; the failed decision otherwise."""
    moves = ("recompute:", "replicate:")
    if (
        side_programs is None
        or plan.emitter is None
        or not any(m.startswith(moves) for m in plan.kernel.moves)
    ):
        return None
    sides = side_programs()
    if any(p is None for p, _ in sides):
        return None
    fused = issue_elements(plan.emitter.p, _emitted_stores(plan))
    alone = sum(issue_elements(p, e) for p, e in sides if p is not None)
    dev = cost.device_constants(device)
    kc = cost.kernel_cost(str(cand), rz.kernel, rz.real, scheduler)
    kc = dataclasses.replace(kc, issue=cost.issue_seconds(max(0, fused - alone), dev))
    d = cost.fusion_decision(base, kc, dev)
    log.debug("schedule_tree: %s lowered, with issue: %s", cand, d.text)
    if d.profitable or os.environ.get("ST_FUSION_DECISION_BYPASS") == "1":
        return None
    return d


def _register_census(
    scheduler: Scheduler,
    snodes: list[BaseSchedulerNode],
    base: list[KernelCost],
    cand: Candidate,
    rz: Realized,
    plan: Plan,
    device: torch.device,
) -> None:
    """Collection mode (ST_REGISTER_CENSUS=1): the register prior of the
    taken plan at its priced config and the verdict's sensitivity to the
    residency the prior implies (regs.census), kept on the plan for the
    shadow record and the dataset; a shadow, the decision does not read it."""
    if os.environ.get("ST_REGISTER_CENSUS") != "1" or plan.emitter is None:
        return
    try:
        from . import interpret as _interpret, regs as _regs

        dev = cost.device_constants(device)
        kc = cost.kernel_cost(str(cand), rz.kernel, rz.real, scheduler)
        if cand.kind == "grid_reduce" and cand.chunk and kc.rows:
            kc = kc.with_chunk(cand.chunk)
        exe = _interpret.execution_of(
            plan.emitter.p, rz.real, kc.config, _emitted_stores(plan)
        )
        p = _regs.prior(plan.emitter.p, exe, kc.config)
        rec = _regs.census(base, kc, p, dev, _regs.DeviceLimits.of(device))
        rec["candidate"] = str(cand)
        rec["config"] = dict(kc.config)
        rec["prior"] = p.as_dict()
        # the costs the census priced (the offline recompute at the autotune
        # winner's config replaces the config-derived fields from the model entries)
        rec["kc"] = dataclasses.asdict(kc)
        rec["base"] = [dataclasses.asdict(b) for b in base]
        if rec["probe"] and os.environ.get("ST_REGISTER_PROBE") == "1" and plan.src:
            # the compile probe: ptxas's registers for the priced config, its
            # wall charged to the arbiter's budget
            st = _arbiter_state()
            t0 = time.time()
            rec["compiled"] = _regs.probe(plan.src, kc.config, device)
            st["wall_s"] += time.time() - t0
            comp = rec["compiled"]
            if comp.get("n_regs") is not None:
                limits = _regs.DeviceLimits.of(device)
                r, limit = _regs.residency(
                    comp["n_regs"], p.warps, comp.get("shared") or 0, limits
                )
                rec["residency_compiled"] = [r, limit]
                at = rec["by_residency"].get(str(min(r, rec["slots"])))
                rec["verdict_compiled"] = at[0] if at else None
                rec["ratio_compiled"] = at[1] if at else None
        plan.register = rec
        _register_census_table()[_register_key(snodes, plan.src)] = rec
        log.debug(
            "schedule_tree: register census %s: prior %.0f regs at %d warps -> residency %s (band %s), assumed %d, verdict %s, probe %s",
            cand,
            p.regs,
            p.warps,
            rec["prior_residency"],
            rec["band_residency"],
            rec["assumed_residency"],
            rec["verdict"],
            rec["probe"] or "no",
        )
    except Exception:
        log.debug("schedule_tree: register census failed for %s", cand, exc_info=True)


def finalize_form(
    cand: Candidate,
    rz: Realized,
    pending: dict[BaseSchedulerNode, SchedulerNode] | None,
) -> tuple[str, str]:
    """The form a candidate's finalizes ship in, which `select` prices and
    the take path builds: "mo2", the node form (`_take_node_form`), for a
    chunked grid-reduce candidate whose column members are all pending
    lowering-split pairs and whose rows are a static multiple of the chunk
    (the partial's loader has no tail); else "wrapper", with why a
    grid-reduce candidate that has pairs is not the node form. The node
    form can still decline on what only its own realization shows (the
    re-split members do not realize or plan, its price fails): the wrapper
    form then stands, re-screened at its own price."""
    wrapper = _forced_finalize() == "wrapper"  # the gate's control
    if cand.kind != "grid_reduce" or not pending or wrapper:
        return "wrapper", ""
    chunked = next((g for g in rz.real.grid if g.chunk is not None), None)
    if chunked is None:
        # the split spelling of a grid-reduce candidate has no chunked grid
        # dim (its chunk is a split level): the node form is the chunked
        # spelling's; the wrapper form stands (BB sum_03788f40c42f and ten
        # more rows raised StopIteration here in take_all, two in additive)
        grid = [g.dim.name for g in rz.real.grid]
        return "wrapper", f"no chunked grid dim in {grid} for {cand}"
    extent = V.graph.sizevars.simplify(chunked.dim.extent)
    if not extent.is_number or int(extent) % cand.chunk:
        return "wrapper", f"{extent} rows are not a multiple of {cand.chunk}"
    pairs = OrderedSet(s.get_name() for s in pending)
    if any(n not in pairs for n in cand.group):
        return "wrapper", "a column member is not a lowering-split pair"
    return "mo2", ""


def _take_node_form(
    scheduler: Scheduler,
    snodes: list[BaseSchedulerNode],
    cand: Candidate,
    rz: Realized,
    base: list[KernelCost],
    renames: dict[str, str],
    pending: dict[BaseSchedulerNode, SchedulerNode],
    gate: bool = True,
    frozen: FrozenConfig | None = None,
) -> tuple[Plan | None, str, Callable[[], None]]:
    """MO2: a taken grid-reduce candidate as the node form. Its column
    members, lowering-split pairs restored to their unsplit form for this
    attempt, are re-split in place to the chunk's parts (the partial a
    `[parts, cols]` buffer, the finalize an ordinary node the regular fuser
    takes with its epilogue), and the kernel is the chunked plan over the
    row members and the partials (`Kernel.finalize['chunk'] == 'node'`).
    Limits: `finalize_form`'s; otherwise the wrapper form stands. Undone on
    any decline; a plan comes with the undo
    of its re-splits (the arbiter captures a form, then undoes it). `gate`:
    the model's profitability check; off under the arbiter."""
    none = lambda: None  # noqa: E731
    form, why = finalize_form(cand, rz, pending)
    if form != "mo2":
        return None, f"node form: {why}", none
    chunked = next(g for g in rz.real.grid if g.chunk is not None)
    extent = V.graph.sizevars.simplify(chunked.dim.extent)
    by = {s.get_name(): s for s in snodes}
    pairs = [(by[n], pending.get(by[n])) for n in cand.group]  # type: ignore[union-attr]
    if any(f is None for _, f in pairs):
        return None, "node form: a column member is not a lowering-split pair", none
    undos = [resplit_lowering_pair(s, f, int(extent) // cand.chunk) for s, f in pairs]  # type: ignore[arg-type]

    def undo() -> None:
        for u in undos:
            u()

    members = [Member.from_scheduler_node(s, window=True) for s in snodes]
    col_vars = {m.name: list(m.reduce_vars) for m in members if m.name in cand.group}
    node_cand = Candidate(
        "grid_reduce",
        cand.group,
        cand.rows,
        (col_vars, cand.chunk),
        partition=cand.partition,
    )
    outs = OrderedSet(o.get_name() for s, _ in pairs for o in s.get_outputs())
    kept = {k: v for k, v in renames.items() if k not in outs}
    rz2, why = realize_or_decline(scheduler, snodes, node_cand)
    plan = None
    if rz2 is not None:
        device = snodes[0].get_device()
        kc = cost.kernel_cost(str(node_cand), rz2.kernel, rz2.real, scheduler)
        dev = cost.device_constants(device)  # type: ignore[arg-type]
        d = cost.fusion_decision(base, kc, dev)
        if (
            not gate
            or d.profitable
            or os.environ.get("ST_FUSION_DECISION_BYPASS") == "1"
        ):
            plan, why = plan_or_decline(
                scheduler,
                snodes,
                renames=kept,
                chunked=node_cand.chunked,
                realized=rz2,
                frozen=frozen,
                partition=node_cand.partition,
                window=True,
            )
            if plan is not None:
                plan.estimate = f"node form: {d.text}"
                plan.node_finalized = OrderedSet(cand.group)
                # the same form with its finalizes as one kernel, at the same
                # price with one finalize launch: asked for where that is the
                # lower price, else a kernel each
                one_kc = dataclasses.replace(kc, finalize_launches=1, member_shares=())
                one = cost.fusion_decision(base, one_kc, dev)
                if gate and len(pairs) > 1 and one.net > d.net:
                    price = f"{one.text} vs a kernel per finalize: {d.text}"
                    plan.finisher = ([f for _, f in pairs], price)  # type: ignore[misc]
                return plan, "", undo
        else:
            why = d.text
    undo()
    return None, f"node form: {why}", none


def _node_finish(
    scheduler: Scheduler,
    snodes: list[BaseSchedulerNode],
    cand: Candidate,
    rz: Realized,
    base: list[KernelCost],
    renames: dict[str, str],
    pending: dict[BaseSchedulerNode, SchedulerNode],
) -> tuple[Plan | None, str]:
    """A taken grid-reduce candidate with its finalizes as graph nodes. The
    first step is the chunked wrapper form's plan as it is (its realization,
    its shape tests, its partial address), priced as `select` priced the node
    form; the take records only the pairs (`Plan.node_finish`). Their buffers
    are cut once, to the parts of the chunk the kernel ended with, when the
    post pass has no pair left for it (`_cut_node_finish`): until then a
    later round plans the pairs again from their unsplit form, so there is no
    trial cut and no undo. Limits: `finalize_form`'s, and what the cut
    buffer's store needs, tested here: static parts over the pair's own
    ranges (sizevars.simplify only, no guard). Otherwise the wrapper form
    stands."""
    form, why = finalize_form(cand, rz, pending)
    if form != "mo2":
        return None, f"node form: {why}"
    by = {s.get_name(): s for s in snodes}
    pairs = [(by[n], pending[by[n]]) for n in cand.group]  # type: ignore[union-attr]
    kc = cost.kernel_cost(str(cand), rz.kernel, rz.real, scheduler).node_form()
    dev = cost.device_constants(snodes[0].get_device())  # type: ignore[arg-type]
    d = cost.fusion_decision(base, kc, dev)
    if not d.profitable and os.environ.get("ST_FUSION_DECISION_BYPASS") != "1":
        return None, f"node form: {d.text}"
    # the pairs under their own names: no wrapper binds a finalize's buffer
    outs = OrderedSet(s.get_outputs()[0].get_name() for s, _ in pairs)
    kept = {k: v for k, v in renames.items() if k not in outs}
    kw: dict[str, Any] = dict(renames=kept, chunked=cand.chunked, realized=rz)
    kw.update(partition=cand.partition, window=True)
    plan, why = plan_or_decline(scheduler, snodes, cand.split, cand.grid_reduced, **kw)
    if plan is None or plan.emitter is None:
        return None, f"node form: {why}"
    simplify = V.graph.sizevars.simplify
    for (_, f), buf in zip(pairs, outs):
        part = plan.emitter.p.partials.get(buf)
        if part is None or not simplify(part.ws.shape[0]).is_Integer:
            return None, f"node form: {buf}: no static partial"
        ranges = sympy_product(f.node.data.ranges)  # type: ignore[union-attr]
        if simplify(ranges - part.ws.shape[1]) != 0:
            held = f"partials of {part.ws.shape[1]}, not {ranges}"
            return None, f"node form: {buf}: {held}"
    plan.estimate = f"node form: {d.text}"
    plan.node_finish = pairs  # type: ignore[assignment]
    # the same form with its finalizes as one kernel, at the same price with
    # one finalize launch: asked for where that is the lower price
    one_kc = dataclasses.replace(kc, finalize_launches=1, member_shares=())
    one = cost.fusion_decision(base, one_kc, dev)
    if len(pairs) > 1 and one.net > d.net:
        price = f"{one.text} vs a kernel per finalize: {d.text}"
        plan.finisher = ([f for _, f in pairs], price)
    return plan, ""


def _replan(
    scheduler: Scheduler, snodes: list[BaseSchedulerNode], of: Plan, codegen: bool
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """plan_kernel's arguments for `of`'s kernel again: realization is a pure
    function of the tree, recomputed on the current bodies."""
    k = of.kernel
    args = (scheduler, snodes, k.split, _grid_reduced_vars(of), of.renames)
    kwargs: dict[str, Any] = dict(
        codegen=codegen,
        refined=k.refined,
        window=of.window,
        chunked=k.chunked_vars,
        held=k.held,
        frozen=of.frozen,
        partition=of.partition,
        x_kept=k.x_kept,
        atom_loop=k.atom_loop,
        own_realizer=k.own_realizer,
    )
    return args, kwargs


def _cut_node_finish(node: ScheduleTreeFusedNode) -> None:
    """A final kernel's node finishes made real: each pair's graph buffer is
    cut to the parts the kernel's partials have (`[parts, *ranges]`, the
    finalize the second stage over it, an ordinary node), the member keeps
    its unsplit body, and the kernel's lowering is made again so its partial
    store goes to that buffer (lower.partial_target reads `node_cuts`). The
    cut is not undone: the take tested what the store needs, so a plan that
    fails here is a planner bug, raised (the planner-off retry's)."""
    plan = node.plan
    if plan.emitter is None:
        raise AssertionError(f"{node.get_name()}: node finish without an emission")
    for s, f in plan.node_finish:
        buf = s.get_outputs()[0].get_name()
        ws = plan.emitter.p.partials[buf].ws
        parts = int(V.graph.sizevars.simplify(ws.shape[0]))
        resplit_lowering_pair(s, f, parts)
        _cancel_split(s)
        node_cuts(V.graph)[buf] = parts
    args, kwargs = _replan(node.scheduler, list(node.members), plan, codegen=False)
    cut, why = plan_or_decline(*args, **kwargs)
    if cut is None:
        raise AssertionError(f"schedule_tree: {node.get_name()}: node finish: {why}")
    plan.kernel, plan.real = cut.kernel, cut.real
    plan.emitter, plan.src = cut.emitter, cut.src


def _plan_finisher(
    scheduler: Scheduler, finalizes: list[SchedulerNode], price: str
) -> tuple[list[BaseSchedulerNode], Plan] | None:
    """The node form's finalizes as ONE kernel: second stages over partials
    of one shape (`[parts, cols]`), each in the kernel the regular fuser left
    it in (alone, or with the consumers Inductor fused into it); they share
    no buffer, so no fuser pairs them. Planned together as a plain fuse.
    None, said in the log, keeps a kernel per finalize: so does a finalize a
    later pair took. Called once the post pass has no pair left, so every
    pair met the kernel per finalize; the arbiter's attempts (which time
    each finalize's own kernel) do not come here, nor does a lone finalize."""
    by = scheduler.name_to_fused_node
    kernels = list(OrderedSet(by[f.get_name()] for f in finalizes))
    pairs = [(a, b) for a in kernels for b in kernels if a is not b]
    why = ""
    if len(kernels) < 2:
        why = "one kernel already"
    elif bad := [w for k in kernels if (w := _ineligible(scheduler, k))]:
        why = bad[0]
    elif any(isinstance(k, ScheduleTreeFusedNode) for k in kernels):
        why = "a finalize is in a kernel the planner took"
    elif len(OrderedSet(k.group for k in kernels)) != 1:
        why = f"groups differ: {[k.group for k in kernels]}"
    elif len(OrderedSet(scheduler.get_node_stream(k) for k in kernels)) != 1:
        why = "stream"
    elif len(OrderedSet(scheduler.node_to_mempool.get(k) for k in kernels)) != 1:
        why = "mempool"
    elif any(scheduler.will_fusion_create_cycle(a, b) for a, b in pairs):
        why = "cycle"
    elif any(_has_intermediate(scheduler, a, b, OrderedSet()) for a, b in pairs):
        why = "intermediate"
    plan = None
    if not why:
        members = [s for k in kernels for s in k.get_nodes()]
        plan, why = plan_or_decline(scheduler, members)
    if plan is None:
        names = [k.get_name() for k in kernels]
        log.debug("schedule_tree: finisher %s: a kernel each: %s", names, why)
        return None
    plan.estimate = f"the node form's finisher: {price}"
    plan.is_finisher = True
    return kernels, plan


# ---------------------------------------------------------------- the arbiter (MIXORDER_FP_PLAN.md 4b')
#
# The boundary every timing-dependent acceptance passes through: the fusion
# decision (fusion_alternatives) and a lone kernel's moves, the peel's cut
# (peel.py), the retile and the lane group (retile.py), through
# lone_kernel_alternatives; with the arbiter off each keeps its own rule.


@dataclasses.dataclass
class Launch:
    """One kernel of a sequence: its source as the codegen emits it (the
    KERNEL_NAME placeholder, no harness), its call arguments by graph name
    (KernelArgs.python_argdefs order), through which a sequence's kernels
    share buffers, each with the harness expression that makes it (a
    buffer at the hint sizes it has when the launch is captured: a node
    form's re-split partial is one shape inside the attempt and another
    after its undo), and `extra`, the literal trailing arguments some
    kernels take (numels)."""

    src: str
    args: list[str]
    values: list[str]
    extra: list[str] = dataclasses.field(default_factory=list)
    # per argument, the storage it shares (an in-place pair, a mutation's
    # real buffer, a view's base): the sequence allocates one tensor per
    # storage, so a consumer reads what its producer wrote; `views` names
    # the (size, stride, offset) of an argument that is a view of its base
    storage: list[str] | None = None
    views: dict[str, tuple[list[int], list[int], int]] = dataclasses.field(
        default_factory=dict
    )
    # the arguments the kernel mutates (in-place outputs), restored from a
    # snapshot before every rep, and the workspaces it expects zeroed
    mutated: list[str] = dataclasses.field(default_factory=list)
    zeroed: list[str] = dataclasses.field(default_factory=list)
    # eager statements the sequence runs after the kernel, as the wrapper
    # would (a split reduction's finalize of its partials): `{buffer}`
    # names an argument of the sequence and is rendered as its slot
    after: list[str] = dataclasses.field(default_factory=list)
    # the buffers the after-statements make, each with the local that holds
    # it: the wrapper binds the buffer's name to that tensor, so a later
    # kernel of the sequence that names the buffer's storage receives it
    makes: dict[str, str] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class Alternative:
    """One way to run a region: the complete sequence of kernels it needs
    (Inductor's kernels for the region with its finalizes and epilogues, or
    a tree kernel plus whatever it leaves to the graph), timed as a
    sequence over shared buffers, never as a sum of kernels; `predicted` is
    the model's cost (lower first), the order the budget admits candidates
    in; `payload` is what the caller gets back (None: the default)."""

    name: str
    launches: list[Launch]
    predicted: float
    payload: Any = None
    verdict: str = ""  # the model's own: "take" / "decline" (the default: "")
    # the candidate's plan in words, for a catastrophic dump: kernel tree,
    # dims, grid, moves, blocks
    describe: dict[str, Any] = dataclasses.field(default_factory=dict)
    # set when only the measured guards refuse it (`guard_call`): it is taken
    # on a valid winning comparison and on nothing else
    guard_call: dict[str, Any] | None = None


@dataclasses.dataclass
class Timing:
    """One sequence's measurement: the time (inf when it did not run),
    the most registers any kernel spills, whether the screen cut it short
    (a censored observation: never eligible to win), the failure text, and
    per kernel the compiled facts (config, registers, spills)."""

    ms: float
    spills: int = 0
    aborted: bool = False
    failed: str = ""
    kernels: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    # how the time was taken: "graph_replay" (the sequence captured once and
    # replayed under events: GPU time, no host enqueue in the sample) or
    # "do_bench" (events around the Python launches: the fallback)
    instrument: str = "do_bench"
    # why the replay was unavailable when the instrument is do_bench
    fallback_reason: str = ""
    # the region's input storages written before each replay (0: the
    # region reads nothing it did not write)
    rewrite_inputs: int = 0


def _as_timing(res: Any) -> Timing:
    if isinstance(res, Timing):
        return res
    ms, spills, *rest = res  # a test's timer: (ms, spills[, aborted])
    # a mocked timer stands for the measurement itself
    return Timing(ms, spills, bool(rest and rest[0]), instrument="graph_replay")


@dataclasses.dataclass
class Arbitration:
    chosen: Alternative | None
    times_ms: dict[str, float]
    spills: dict[str, int]
    why: str
    timings: dict[str, Timing] = dataclasses.field(default_factory=dict)


ARBITER_NOISE = 0.03  # two times within this of the fastest are a tie
# a candidate's first timed rep past this multiple of the best time so far
# ends its timing: it is the slower one either way
ARBITER_ABORT = 2.0
# a candidate the model prices past this multiple of the sides is not compiled
ARBITER_PREFILTER = 2.0
# a timed candidate at this multiple of the default (or more) is flagged
# catastrophic: almost always a realizer bug (a wrong grid, an uncoalesced
# lane, a block-1 loop), dumped next to the record for root cause
ARBITER_CATASTROPHIC = 2.0
# no early abort under this time: host launch latency dominates the sample
ARBITER_ABORT_FLOOR_MS = 0.2


def very_unsure(
    unsure: list[str], alternatives: list[Alternative], sides_bytes: float
) -> bool:
    """Not every unsure flag: the model is very unsure when two of its terms
    each flip the decision within their errors, or when its top two
    candidates are priced inside its error of each other ((MARGIN - 1) of
    the sides' bytes). Only then are more finalists timed, and only when
    schedule_tree_arbiter_unsure_finalists allows it (parked at 1; the
    same gate is meant for same-signature variants, VARIANTS_DESIGN.md)."""
    if len(unsure) >= 2:
        return True
    if len(alternatives) > 2 and unsure:
        band = (cost.MARGIN - 1) * sides_bytes
        return abs(alternatives[1].predicted - alternatives[2].predicted) <= band
    return False


def _arbiter_state() -> dict[str, Any]:
    """Per-compile (per graph) state on V.graph: the timings by sequence
    (source hashes, argument names and device: one compile has one
    compiler and config) and the budget spent. An alternative timed once
    serves every region it recurs in (a side against several partners, a
    pair the post-pass retries); the next compile starts afresh (the
    choice depends on this graph's hints)."""
    st = getattr(V.graph, "_schedule_tree_arbiter", None)
    if st is None:
        # spent: kernels compiled for timing (the budget's unit); timed:
        # sequences measured; offered: alternatives put to the arbiter;
        # pruned: candidates the model's prefilter kept from compile;
        # wall_s: seconds spent arbitrating; started: when the first
        # arbitration began (the compile so far caps the wall clock)
        st = {
            "cache": {},
            "spent": 0,
            "timed": 0,
            "offered": 0,
            "pruned": 0,
            "wall_s": 0.0,
            "started": None,
            "records": 0,
            "passing": 0,
            "side_checked": 0,
            "side_mismatch": 0,
            # the last decision record's disposition (a guard call's row reads it)
            "disposition": None,
        }
        V.graph._schedule_tree_arbiter = st
    return st


def _wall_cap_s(st: dict[str, Any]) -> float:
    """The arbiter's wall-clock cap for this graph: a fraction
    (schedule_tree_arbiter_wall_fraction) of the compile's elapsed time at
    the first arbitration (the lowering and scheduling so far, a proxy for
    the compile without the arbiter), at least 5 s."""
    if st["started"] is None:
        st["started"] = time.time()
    created = getattr(V.graph, "creation_time", st["started"])
    return max(
        5.0,
        config.triton.schedule_tree_arbiter_wall_fraction * (st["started"] - created),
    )


def has_wrapper_finalize(plan: Plan) -> bool:
    """A plan whose execution goes on after its kernel: partials the
    wrapper reduces (finalize_partials) or absorbed finalizes it writes.
    The arbiter's sequence carries the partials' finalize as after-statements
    of the plan's Launch (_finalize_statements); a rename alone is a
    rebinding with no work after the kernel."""
    p = plan.emitter.p if plan.emitter is not None else None
    return bool(plan.renames) or bool(p is not None and p.partials)


def arbiter_prefilter(d: Decision) -> str | None:
    """The model's prune ahead of the compile (it prunes and orders, the
    measurement decides): a candidate priced past ARBITER_PREFILTER of the
    sides in bytes, or failing a guard that names a wrong kernel
    (amplification, latency, state; occupancy is relative to the sides and
    measurable), is not compiled. A decision only the latency and state
    guards refuse (cost.measurement_required) is kept inside the same price
    bound: the measurement decides it. The reason, or None to keep it."""
    sides = d.bytes + d.saved
    modeled = (d.bytes + d.added) / sides if sides > 0 else float("inf")
    hard = [g for g in d.failed if g.startswith(("amplification", "latency", "state"))]
    if cost.measurement_required(d):
        hard = []
    if modeled > ARBITER_PREFILTER or hard:
        return f"prefilter: modeled {modeled:.2f}x the sides" + (
            f", fails {'; '.join(hard)}" if hard else ""
        )
    return None


def guard_call(d: Decision) -> dict[str, Any] | None:
    """The facts of a decision only the measured guards refuse
    (cost.measurement_required), at this form's own price: the guards, every
    guard's verdict (its text when it refuses), the price ratio (the candidate
    over the sides, in bytes) and the predicted time ratio. None for any
    other decision."""
    need = cost.measurement_required(d)
    if not need:
        return None
    sides = d.bytes + d.saved
    verdicts = {
        g: next((f for f in d.failed if f.startswith(g)), None) for g in cost.GUARDS
    }
    return {
        "guards": need,
        "verdicts": verdicts,
        "price_ratio": (d.bytes + d.added) / sides if sides > 0 else float("inf"),
        "predicted_ratio": d.ratio,
    }


def _sequence_key(
    launches: list[Launch], device: torch.device, inputs: Inputs | None = None
) -> tuple[str, str]:
    from ..codecache import code_hash

    text = "\n".join(
        f"{l.src}|{','.join(map(str, l.args))}|{','.join(l.extra)}|{';'.join(l.after)}|{sorted(l.makes.items())}"
        for l in launches
    )
    # a time is of a sequence behind its region's inputs: the same sequence
    # in a region with other inputs is another measurement
    return (str(device), code_hash(f"{text}\n{sorted((inputs or {}).items())}"))


def row_key(launches: list[Launch]) -> str:
    """The candidate dataset's row key: the sequence's kernels (their emitted
    source, with the KERNEL_NAME placeholder) and the launch arguments by
    POSITION, not by graph buffer name, so two compiles of one graph with
    renumbered buffers give one key and a different block size (in the source)
    a different one; the extras (numels) are part of it. Not the arbiter's
    in-compile cache key (_sequence_key keeps the buffer names: it must tell
    two sequences over different buffers apart within one compile). What else
    decides what a launch runs is part of it where the launch has any (so a
    launch with none keeps its key): an argument that shares another's
    storage (as the first argument of the sequence on that storage, so the
    key does not depend on which of them names it), an argument's view of
    its base (in argument order), a size argument's hint, the eager
    statements after the kernel (a sum and a max finalize of one kernel are
    two rows). Not part of it: `mutated` and `zeroed`, which decide what the
    harness restores and zeroes before a rep, outside the timed launches."""
    from ..codecache import code_hash

    names: dict[str, str] = {}
    # storage -> the first argument of the sequence on it
    first: dict[str, str] = {}

    def pos(a: Any) -> str:
        return names.setdefault(str(a), f"a{len(names)}")

    parts = []
    for l in launches:
        part = f"{l.src}|{','.join(map(pos, l.args))}|{','.join(l.extra)}"
        on = [
            (pos(a), first.setdefault(str(s), pos(a)))
            for a, s in zip(l.args, l.storage or l.args)
        ]
        shared = [f"{a}={rep}" for a, rep in on if a != rep]
        if stray := [a for a in l.views if a not in l.args]:
            raise AssertionError(
                f"row_key: a view of {stray}, no argument of its launch"
            )
        views = [f"{pos(a)}:{l.views[a]}" for a in l.args if a in l.views]
        hints = [
            f"{pos(a)}={v}"
            for a, v in zip(l.args, l.values)
            if re.fullmatch(r"-?\d+", v)
        ]
        after = [
            re.sub(r"\{(\w+)\}", lambda m: "{" + pos(m[1]) + "}", stmt)
            for stmt in l.after
        ]
        tagged = (
            ("storage", shared),
            ("views", views),
            ("hints", hints),
            ("after", after),
        )
        for tag, more in tagged:
            if more:
                part += f"|{tag}:{';'.join(more)}"
        parts.append(part)
    return code_hash("\n".join(parts))


def _harness_value(name: Any, sig: Any, device: torch.device) -> str:
    """The expression TritonKernel's benchmark harness makes an argument
    with: a buffer or constant as random data at hint sizes, a size its
    hint, a workspace zeroed. `name` is the call argument as
    KernelArgs.python_argdefs lists it: a buffer's name, or for a size the
    sympy expression itself (a symbol, or a literal such as One once a
    size simplified to a constant: BB amax_sum_1b3d54d2fe57, var_mean_168aa7e4d819),
    which is not a string to search."""
    from ..codegen.common import SizeArg, WorkspaceArg

    sv = V.graph.sizevars
    if not isinstance(name, str):
        if isinstance(sig, SizeArg):
            return str(sv.optimization_hint(sig.expr))
        raise NotImplementedError(
            f"arbiter: no harness value for {name!r} ({type(sig).__name__})"
        )
    buf = V.graph.try_get_buffer(name)
    if buf is not None:
        size = [sv.optimization_hint(x) for x in buf.get_size()]
        stride = [sv.optimization_hint(x) for x in buf.get_stride()]
        return f"rand_strided({size}, {stride}, device='{buf.get_device()}', dtype={buf.get_dtype()})"
    if name in V.graph.constants:
        t = V.graph.constants[name]
        return f"rand_strided({list(t.size())}, {list(t.stride())}, device='{t.device}', dtype={t.dtype})"
    if isinstance(sig, SizeArg):
        return "0" if "seed_offset" in name else str(sv.optimization_hint(sig.expr))
    if isinstance(sig, WorkspaceArg):
        return f"torch.zeros({sv.optimization_hint(sig.count)}, device='{device}', dtype={sig.dtype})"
    raise NotImplementedError(
        f"arbiter: no harness value for {name} ({type(sig).__name__})"
    )


def _base_value(name: str, device: torch.device) -> str | None:
    """The allocation of a buffer that is only a view's base in the sequence."""
    buf = V.graph.try_get_buffer(name)
    if buf is None:
        return None
    sv = V.graph.sizevars
    size = [sv.optimization_hint(x) for x in buf.get_size()]
    stride = [sv.optimization_hint(x) for x in buf.get_stride()]
    return f"rand_strided({size}, {stride}, device='{buf.get_device()}', dtype={buf.get_dtype()})"


def _storage_of(
    kernel: Any, name: str
) -> tuple[str, tuple[list[int], list[int], int] | None]:
    """The storage an argument shares and, for a view, its (size, stride,
    offset): an in-place pair's first name (KernelArgs.inplace_buffers), a
    mutation's real buffer (the scheduler's mutation_real_name), a
    NonOwningLayout's base. The offset is the view's own layout's (a
    NonOwningLayout's is always 0), in elements of its base, and a base
    that is a view itself is followed, the offsets adding as
    reinterpret_tensor's do. An error here is the caller's to report: a
    sequence timed without an alias is a time of other kernels."""
    key = name
    inplaced = getattr(getattr(kernel, "args", None), "inplace_buffers", {}).get(name)
    names = getattr(inplaced, "other_names", None)
    if names:
        key = names[0]
    real = getattr(getattr(V.graph, "scheduler", None), "mutation_real_name", {})
    key = real.get(key, key)
    hint = V.graph.sizevars.optimization_hint
    view, seen = None, [key]
    while True:
        buf = V.graph.try_get_buffer(key)
        layout = buf.get_layout() if buf is not None else None
        if not isinstance(layout, ir.NonOwningLayout):
            return key, view
        inner = layout.view.get_layout()
        if view is None:
            view = ([hint(x) for x in inner.size], [hint(x) for x in inner.stride], 0)
        view = (view[0], view[1], view[2] + hint(inner.offset))
        key = layout.view.data.get_name()  # type: ignore[union-attr]
        if key in seen:
            raise NotImplementedError(f"{name} is a view of itself through {seen}")
        seen.append(key)


# a storage's elements as [lo, hi); _WHOLE: every one of them
Interval = tuple[int, int]
_WHOLE: Interval = (0, sys.maxsize)
# a region's inputs: per storage, its allocation (for an alternative that does
# not name it) and the elements read before any kernel of the region wrote them
Inputs = dict[str, tuple[str, list[Interval]]]


@dataclasses.dataclass
class _Slots:
    """A sequence's tensors, one per storage: an argument that shares a
    producer's storage (an in-place pair, a mutation's real buffer, a
    view's base) reads what the producer wrote; a view is as_strided over
    its base."""

    of: dict[Any, int]  # argument -> its tensor
    defs: list[str]  # tensor -> the expression that makes it
    base_of: dict[str, int]  # storage -> the tensor that owns it
    # argument -> its storage and, for a view, its (size, stride, offset)
    where: dict[Any, tuple[str, tuple[list[int], list[int], int] | None]]


def _sequence_slots(launches: list[Launch], device: torch.device) -> _Slots:
    # what each launch tells of an argument's storage, joined over the
    # sequence before anything is allocated: kernel 0 writes B in place of
    # A and kernel 1 writes C in place of B, so C is A's tensor whichever
    # launch names it first; a view of a view adds the offsets
    told: dict[Any, tuple[str, tuple[list[int], list[int], int] | None]] = {}
    for l in launches:
        for name, key in zip(l.args, l.storage or l.args):
            fact = (key, l.views.get(name))
            if fact != (name, None) and told.setdefault(name, fact) != fact:
                raise NotImplementedError(
                    f"arbiter: {name} is told two storages, {told[name]} and {fact}"
                )
    slots = _Slots({}, [], {}, {})
    for l in launches:
        for name, value in zip(l.args, l.values):
            if name in slots.of:
                continue
            key, view, seen = name, None, [name]
            while key in told:
                key, outer = told[key]
                if outer is not None:
                    size, stride, offset = view or (outer[0], outer[1], 0)
                    view = (size, stride, offset + outer[2])
                if key in seen:
                    raise NotImplementedError(
                        f"arbiter: the storage of {name} is a cycle through {seen}"
                    )
                seen.append(key)
            slots.where[name] = (key, view)
            if key not in slots.base_of:
                slots.base_of[key] = len(slots.defs)
                base = value if view is None else _base_value(key, device) or value
                slots.defs.append(base)
            if view is None:
                slots.of[name] = slots.base_of[key]
            else:
                size, stride, offset = view
                slots.of[name] = len(slots.defs)
                slots.defs.append(
                    f"a{slots.base_of[key]}.as_strided({size}, {stride}, {offset})"
                )
    for i, l in enumerate(launches):
        for buf in l.makes:
            # the made tensor replaces the one of buf's storage from here on:
            # a view made in get_args, or an earlier kernel, has the old one
            views = [
                n for n, (key, v) in slots.where.items() if key == buf and v is not None
            ]
            early = [
                n for e in launches[:i] for n in e.args if slots.where[n][0] == buf
            ]
            if buf in told or views or early:
                raise NotImplementedError(
                    f"arbiter: the finalize's {buf} is not a storage of its own made before its readers ({told.get(buf)}, views {views}, earlier {early})"
                )
    return slots


def _arg_roles(launch: Launch) -> list[str]:
    """Per call argument, its name in the kernel's signature (in_ptr0,
    out_ptr1, in_out_ptr2, a workspace, a size): what the kernel does with
    it."""
    m = re.search(r"def [\w.]+\((.*?)\):", launch.src, re.DOTALL)
    if m is None:
        if launch.args:
            raise NotImplementedError(
                "arbiter: a kernel's signature did not parse, its inputs are unknown"
            )
        return []
    return [
        x.strip().split(":")[0].split("=")[0].strip() for x in m.group(1).split(",")
    ]


def _stores_only(launch: Launch, role: str) -> bool:
    """Whether a kernel's every use of a pointer is a store through it. An
    in_out_ptr is an in-place pair, and the kernel may have computed the
    pair's first buffer itself without storing it: then it reads nothing
    through the pointer, which is an output. Any other use (a load, an
    atomic, an alias) counts as a read."""
    m = re.search(r"def [\w.]+\(.*?\):", launch.src, re.DOTALL)
    uses = re.findall(rf"(tl\.store\()?\b{role}\b", launch.src[m.end() :] if m else "")
    return bool(uses) and all(uses)


def _view_extent(view: tuple[list[int], list[int], int]) -> tuple[int, int, bool]:
    """A view's elements of its storage as [lo, hi), and whether it names
    every one of them (it is contiguous in some order of its dims)."""
    # optimization hints: ints, or sympy Integers
    size, stride, offset = (
        [int(s) for s in view[0]],
        [int(s) for s in view[1]],
        int(view[2]),
    )
    if not all(size):
        return offset, offset, True
    hi = offset + 1 + sum((s - 1) * st for s, st in zip(size, stride))
    step, dense = 1, True
    for st, s in sorted((st, s) for s, st in zip(size, stride) if s != 1):
        dense, step = dense and st == step, st * s
    return offset, hi, dense


def _merged(intervals: list[Interval]) -> list[Interval]:
    out: list[Interval] = []
    for lo, hi in sorted(intervals):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def _sequence_inputs(
    launches: list[Launch], slots: _Slots
) -> dict[str, list[Interval]]:
    """Per storage, the elements the sequence reads before any of its
    kernels wrote them: what a producer outside the sequence wrote. A
    kernel reads from outside through an in_ptr, or an in_out_ptr it does
    more than store through, only; any other argument (an out_ptr, a
    workspace, a semaphore) is state it writes. A read (also an after-statement's operand) is the sequence's
    own only when an earlier kernel wrote the whole storage, the same view,
    or contiguous views that cover it; a read that only shares its storage
    with an earlier write (kernel 0 writes base[0:4], kernel 1 reads
    base[4:8]) is an input."""
    written: dict[str, list[Interval]] = {}
    written_views: list[tuple[str, Any]] = []
    inputs: dict[str, list[Interval]] = {}

    def read(name: Any) -> None:
        key, view = slots.where[name]
        lo, hi, _ = _view_extent(view) if view is not None else (*_WHOLE, True)
        if lo == hi or (key, view) in written_views:
            return
        for a, b in _merged(written.get(key, [])):
            if a <= lo < b:
                lo = b
        if lo < hi:
            inputs.setdefault(key, []).append((lo, hi))

    for l in launches:
        roles = list(zip(_arg_roles(l), l.args))
        for role, name in roles:
            in_out = role.startswith("in_out_ptr") and not _stores_only(l, role)
            if role.startswith("in_ptr") or in_out:
                read(name)
        for role, name in roles:
            if not role.startswith("in_ptr") or name in l.mutated:
                key, view = slots.where[name]
                lo, hi, dense = (
                    _view_extent(view) if view is not None else (*_WHOLE, True)
                )
                written_views.append((key, view))
                if dense:
                    written.setdefault(key, []).append((lo, hi))
        for stmt in l.after:
            for _, field, _, _ in string.Formatter().parse(stmt):
                if field in slots.where:
                    read(field)
        for buf in l.makes:
            written.setdefault(buf, []).append(_WHOLE)
            written_views.append((buf, None))
    return {key: _merged(spans) for key, spans in inputs.items()}


# a store's address spelled from iteration variables, sizes and integers (a
# partial's slot is its program id): no loaded value, so no scatter
_DENSE_ADDRESS = (
    r"(?:[xyz]\d+|r\d+_\d+|(?:[xyz]|r\d+_)(?:index|numel)|[\d+*() ]"
    r"|tl\.program_id\(\d\) \+ 0 \* tl\.num_programs\(\d\)"
    r"|tl\.full\(\[[\w, ]+\], 0, tl\.int32\))+"
)
_RANGE_MASKS = r"(?:None|(?:[xyz]|r\d+_)mask(?: & (?:[xyz]|r\d+_)mask)*)"


def _require_covering_stores(launches: list[Launch], slots: _Slots) -> None:
    """Refuse a sequence that reads a buffer after a store that may have
    kept some of its elements (a scatter, a data-dependent mask), or that
    writes one through an out pointer by other than a store (an atomic).
    _sequence_inputs takes a stored-through pointer as written whole, so
    the kept elements are neither region inputs nor restored: a later
    in-place write of them drifts over the repetitions. A store whose
    address holds no computed value, under range masks, is taken to cover:
    Inductor's indexer of a buffer that is no Scatter and the tree's
    dense-write rule (Member) write every element, and a view's extent is
    Launch.views. The text does not prove it."""
    kept: dict[str, str] = {}

    def read(name: Any) -> None:
        if (key := slots.where[name][0]) in kept:
            raise NotImplementedError(
                f"arbiter: {key} is read after a store that may not cover it ({kept[key]})"
            )

    for l in launches:
        m = re.search(r"def [\w.]+\(.*?\):", l.src, re.DOTALL)
        lines = [ln.strip() for ln in l.src[m.end() :].splitlines()] if m else []
        roles = list(zip(_arg_roles(l), l.args))
        for role, name in roles:
            in_out = role.startswith("in_out_ptr") and not _stores_only(l, role)
            if role.startswith("in_ptr") or in_out:
                read(name)
        for role, name in roles:
            if not role.startswith(("out_ptr", "in_out_ptr")):
                continue
            key, view = slots.where[name]
            uses = [ln for ln in lines if re.search(rf"(?<!tl\.load\()\b{role}\b", ln)]
            stores = [u for u in uses if u.startswith(f"tl.store({role} + ")]
            if role.startswith("out_ptr") and len(stores) < len(uses):
                other = next(u for u in uses if u not in stores)
                raise NotImplementedError(
                    f"arbiter: {key} is written by other than a store, which may not cover it ({other[:80]})"
                )
            covering = rf"tl\.store\({role} \+ {_DENSE_ADDRESS}, .*, {_RANGE_MASKS}(?:, cache_modifier='[.\w]*')?\)"
            odd = [u for u in uses if not re.fullmatch(covering, u)]
            if odd or (not uses and role.startswith("out_ptr")):
                kept[key] = odd[0][:80] if odd else "no store"
            elif uses and view is None:
                kept.pop(key, None)
        for stmt in l.after:
            for _, field, _, _ in string.Formatter().parse(stmt):
                if field in slots.where:
                    read(field)
        for buf in l.makes:
            kept.pop(buf, None)


def _region_inputs(alternatives: list[Alternative], device: torch.device) -> Inputs:
    """The inputs of a region, the same for every way to run it: the union
    of what each alternative's sequence reads before writing. Every
    alternative is timed behind the same write of them (`produce`), so an
    alternative with more kernels gets no more of its state made resident
    than one that fused them."""
    spans: dict[str, list[Interval]] = {}
    alloc: dict[str, str] = {}
    placed = []
    for a in alternatives:
        slots = _sequence_slots(a.launches, device)
        _require_covering_stores(a.launches, slots)
        placed.append((a.name, slots.where))
        for key, own in _sequence_inputs(a.launches, slots).items():
            spans.setdefault(key, []).extend(own)
            alloc.setdefault(key, slots.defs[slots.base_of[key]])
    # `produce` writes an input by its storage's name: an alternative that
    # names it inside another storage would read a tensor `produce` missed
    for name, where in placed:
        for key in spans:
            if where.get(key, (key, None)) != (key, None):
                raise NotImplementedError(
                    f"arbiter: the region input {key} is {where[key]} in {name}"
                )
    return {key: (alloc[key], _merged(spans[key])) for key in sorted(spans)}


def _sequence_source(
    launches: list[Launch], device: torch.device, inputs: Inputs | None = None
) -> str:
    """One benchmark module for a sequence of kernels: each kernel's own
    text (renamed triton_<i>; the function's text is the codegen's, so
    Triton's compile cache serves the final compile of a winner),
    `get_args` making every argument the sequence names once (random data
    at hint sizes), and `call` launching the kernels in order on one
    stream, each with its own arguments. The sequence runs as the region
    will: a finalize reads the partial its producer wrote, an epilogue its
    input, from the L2 state the previous kernel left. `produce` stands
    for the region's producers in the graph: it writes `inputs` (the
    region's, see _region_inputs; by default the sequence's own) in place,
    every bit unchanged."""
    ops = V.graph.device_ops
    head = [
        "from torch._dynamo.testing import rand_strided",
        ops.import_get_raw_stream_as("get_raw_stream"),
        "import torch",
    ]
    for i, l in enumerate(launches):
        head.append(l.src.replace(str(Placeholder.KERNEL_NAME), f"triton_{i}"))
    alloc = _sequence_slots(launches, device)
    slots, defs = alloc.of, alloc.defs
    own = _sequence_inputs(launches, alloc)
    if inputs is None:
        inputs = {k: (defs[alloc.base_of[k]], v) for k, v in own.items()}
    # the state a rep changes is put back before the next: a mutated
    # argument the sequence reads before writing from a snapshot taken once
    # (an output it only writes needs none), a workspace zeroed again
    restored = sorted(
        OrderedSet(
            [
                slots[n]
                for l in launches
                for n in l.mutated
                if n in slots and alloc.where[n][0] in own
            ]
        )
    )
    zeroed = sorted(
        OrderedSet([slots[n] for l in launches for n in l.zeroed if n in slots])
        - OrderedSet(restored)
    )
    # (tensor, lo, hi) per interval of the region's inputs; a storage this
    # sequence does not name is allocated, so `produce` is the same write
    # whichever alternative runs behind it
    produced: list[tuple[int, int, int]] = []
    named = dict(alloc.base_of)  # the storages this sequence's kernels name
    for key, (value, spans) in inputs.items():
        if key not in alloc.base_of:
            alloc.base_of[key] = len(defs)
            defs.append(value)
        produced += [(alloc.base_of[key], lo, hi) for lo, hi in spans]
    body = [
        "",
        "",
        "SNAP = {}",
        "SPANS = []",
        f"RESET = {bool(restored or zeroed)}",
        f"INPUTS = {produced}",
        "",
        "",
        "def storage_bytes(a, lo, hi):",
        "    # elements [lo, hi) of a's storage as bytes: an in-place write of",
        "    # them is exact for every dtype and layout (an expanded view too)",
        "    size, storage = a.element_size(), a.untyped_storage()",
        "    hi = min(hi * size, storage.nbytes())",
        "    span = torch.empty(0, dtype=torch.uint8, device=a.device)",
        "    return span.set_(storage, lo * size, (hi - lo * size,))",
        "",
        "",
        "def get_args():",
    ]
    body += [f"    a{i} = {d}" for i, d in enumerate(defs)]
    body += [f"    SNAP[{i}] = a{i}.clone()" for i in restored]
    body.append(
        f"    SPANS[:] = [{', '.join(f'storage_bytes(a{i}, {lo}, {hi})' for i, lo, hi in produced)}]"
    )
    body.append(f"    return [{', '.join(f'a{i}' for i in range(len(defs)))}]")
    body += ["", "", "def reset(args):"]
    body += [f"    args[{i}].copy_(SNAP[{i}])" for i in restored]
    body += [f"    args[{i}].zero_()" for i in zeroed]
    body.append("    pass")
    body += [
        "",
        "",
        "def produce():",
        "    for span in SPANS:",
        "        span.bitwise_or_(span)",
    ]
    body += ["", "", "def call(args):", f"    with {ops.device_guard(device.index)}:"]
    body += [
        f"        {ops.set_device(device.index)}",
        f"        stream = get_raw_stream({device.index})",
    ]
    for i, l in enumerate(launches):
        call_args = [f"args[{slots[n]}]" for n in l.args] + list(l.extra)
        body.append(f"        triton_{i}.run({', '.join(call_args)}, stream=stream)")
        for stmt in l.after:
            body.append(f"        {stmt.format_map(_SlotNames(slots))}")
        # as the wrapper's `buf = <reduce>`: no copy, the name is rebound
        body += [
            f"        args[{named[b]}] = {local}"
            for b, local in l.makes.items()
            if b in named
        ]
    return "\n".join(head + body) + "\n"


class _SlotNames(dict):  # type: ignore[type-arg]
    """`{buffer}` in a Launch's after-statement -> `args[slot]`; a buffer the
    sequence does not name is an error, not a NameError at replay."""

    def __missing__(self, name: str) -> str:
        raise AssertionError(f"arbiter: after-statement names {name}, not an argument")

    def __getitem__(self, name: str) -> str:
        if name not in self:
            return self.__missing__(name)
        return f"args[{dict.__getitem__(self, name)}]"


def _poisons_context(e: BaseException) -> bool:
    """An asynchronous device fault leaves the CUDA context unusable: no
    later measurement in this process can be trusted, so it is not a
    candidate's decline but the compile's error."""
    text = str(e)
    return any(
        m in text
        for m in (
            "illegal memory access",
            "device-side assert",
            "unspecified launch failure",
            "CUDA error",
            "misaligned address",
        )
    )


def _kernel_stats(autotuners: list[Any]) -> list[dict[str, Any]]:
    out = []
    for at in autotuners:
        launchers = getattr(at, "launchers", None) or []
        l = launchers[0] if launchers else None
        cfg = getattr(l, "config", None)
        out.append(
            {
                "kernel": getattr(getattr(at, "fn", None), "__name__", ""),
                "config": str(cfg) if cfg is not None else None,
                "config_dict": (
                    {
                        **cfg.kwargs,
                        "num_warps": cfg.num_warps,
                        "num_stages": cfg.num_stages,
                    }
                    if cfg is not None and hasattr(cfg, "kwargs")
                    else None
                ),
                "n_regs": getattr(l, "n_regs", None),
                "n_spills": getattr(l, "n_spills", None),
                "size_hints": getattr(at, "size_hints", None),
            }
        )
    return out


@dataclasses.dataclass(frozen=True)
class FrozenConfig:
    """A config a measurement chose, bound to the function text of the
    kernel it was measured on: it is written into a kernel's text only when
    that kernel is the measured one."""

    config: dict[str, Any]
    text: str

    def matches(self, src: str) -> bool:
        return kernel_text(src) == self.text

    def pin(self, src: str, name: str) -> str:
        """src with the config frozen in when src is the measured kernel;
        otherwise src as it is (it autotunes). The comparison is recorded
        either way (the measured side's text against the shipped one) and
        counted in the compile's totals: report-only."""
        import hashlib

        hit = self.matches(src)
        st = _arbiter_state()
        st["side_checked"] += 1
        st["side_mismatch"] += not hit
        measured, shipped = (
            hashlib.sha256(t.encode()).hexdigest()[:16]
            for t in (self.text, kernel_text(src))
        )
        record_disposition(
            "codegen",
            name,
            "side hit: the codegen emission is the measured kernel"
            if hit
            else "frozen config dropped: the emission is not the measured kernel",
            side_hit=hit,
            measured_text=measured,
            shipped_text=shipped,
            side_checked=st["side_checked"],
            side_mismatch=st["side_mismatch"],
            frozen=self.config,
        )
        return pin_config(src, self.config) if hit else src


def frozen_of(
    timing: Timing | None, launches: list[Launch], index: int = 0
) -> FrozenConfig | None:
    """The config a measured sequence's kernel ran at, bound to that
    kernel's text, to freeze into its codegen emission; None when the
    sequence was not timed or the kernel has no config (a mocked timing)."""
    if timing is None or index >= min(len(timing.kernels), len(launches)):
        return None
    cfg = timing.kernels[index].get("config_dict")
    if not cfg:
        return None
    return FrozenConfig(cfg, kernel_text(launches[index].src))


def kernel_text(src: str) -> str:
    """A kernel source's function text (from @triton.jit on), the part the
    measurement and the codegen must share."""
    i = src.find("@triton.jit")
    return src[i:] if i >= 0 else src


def text_hash(src: str) -> str:
    """The hash of a kernel's function text, its name still the placeholder:
    what joins a planned kernel to the one emitted."""
    from ..codecache import code_hash

    return code_hash(kernel_text(src))


def _replay_ms(
    mod: Any,
    args: list[Any],
    reset: Callable[..., Any] | None,
    device: torch.device,
    reps: int,
) -> float:
    """The sequence's GPU time: `call` captured once in a CUDA graph after a
    warmup and replayed under events, the median of `reps`. Before every
    replay, outside the events, the mutated state is put back (`reset`) and
    the region's inputs are written in place (`produce`, a captured graph
    too: the producer's write the region runs behind). Events around the Python
    launches (do_bench) time the host's enqueue for a sequence of
    microsecond kernels, so fewer launches looked faster whatever the GPU
    did (BB arbiter rows: a 2 -> 1 kernel "win" of 0.72-0.86x by do_bench,
    0.93-1.00x by replay, the graph unchanged); the replay has no host
    enqueue in the sample. Raises when the sequence does not capture: the
    caller falls back to do_bench."""
    import statistics

    produce = mod.produce if getattr(mod, "INPUTS", None) else None
    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            if reset is not None:
                reset(args)
            if produce is not None:
                produce()
            mod.call(args)
    torch.cuda.current_stream(device).wait_stream(side)
    torch.cuda.synchronize(device)

    def captured(fn: Callable[[], Any]) -> torch.cuda.CUDAGraph:
        graph = torch.cuda.CUDAGraph()
        # A collection inside the capture finalizes the kernels the tuning sweeps
        # dropped; unloading their modules (Triton's CompiledKernel.__del__,
        # StaticallyLaunchedTritonKernel.__del__) is refused on a capturing stream
        # and invalidates the capture. With the collector off they stay pending
        # until after it; collecting them here first costs 0.25-0.33 s per replay.
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            with torch.cuda.graph(graph, stream=side):
                fn()
        finally:
            if gc_was_enabled:
                gc.enable()
        torch.cuda.synchronize(device)
        return graph

    graph = captured(lambda: mod.call(args))
    produced = captured(produce) if produce is not None else None
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(reps):
        if reset is not None:
            reset(args)
        if produced is not None:
            produced.replay()
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize(device)
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def _time_sequence(
    scheduler: Scheduler,
    launches: list[Launch],
    device: torch.device,
    bound: float | None = None,
    inputs: Inputs | None = None,
) -> Timing:
    """GPU time of a sequence (its module's `call`, do_bench over the whole
    sequence), the whole attempt (module load, allocation, compile, warmup,
    timing, synchronization) under the sequence's device guard and one
    try: a recoverable failure (an OOM, a compile error) is a Timing of
    inf with the text; a fault that poisons the context is raised. With
    `bound` (ms) the sequence is screened first on each kernel's primary
    config (the autotuner's first), with a short do_bench of the same
    protocol as the final measurement, before any autotune sweep: past the
    bound (and above ARBITER_ABORT_FLOOR_MS) the timing ends there,
    censored. Each kernel's autotuned config is pinned in
    config.autotune_lookup_table under Inductor's name-agnostic key (size
    hints + function text), so the final codegen of the same kernel, in
    this process or its compile workers, runs the config that was measured
    instead of autotuning again."""
    from torch._dynamo.device_interface import get_interface_for_device

    from ..codecache import PyCodeCache
    from ..runtime.benchmarking import benchmarker
    from ..runtime.triton_heuristics import generate_lookup_hash_from_source_code

    iface = get_interface_for_device(device.type)
    index = device.index if device.index is not None else iface.current_device()
    mod: Any = None
    try:
        with iface.device(index), V.graph.set_current_device(device):
            mod = PyCodeCache.load(_sequence_source(launches, device, inputs))
            args = mod.get_args()
            n_inputs = len(getattr(mod, "INPUTS", []))
            autotuners = [getattr(mod, f"triton_{i}") for i in range(len(launches))]

            reset = (
                getattr(mod, "reset", None) if getattr(mod, "RESET", False) else None
            )

            def run() -> None:
                # the restore of mutated state is part of the rep (do_bench
                # times the whole callable); its own cost is measured apart
                # and taken out below, as Inductor's benchmark_fused_nodes
                # does for its clones
                if reset is not None:
                    reset(args)
                mod.call(args)

            def restore_ms(fn: Callable[[], float]) -> float:
                return fn() if reset is not None else 0.0

            instrument = "do_bench"
            fallback_reason = ""

            def timed(reps: int, short: bool) -> float:
                """GPU time of the sequence: the replay, else do_bench (a
                sequence that does not capture: a device without graphs, an
                unsupported op), the restore's own cost taken out there."""
                nonlocal instrument, fallback_reason
                # the replay is for the sequence modules this file generates
                # (they carry INPUTS / produce); any other callable
                # (a test's host-side fake) is timed as before
                if device.type != "cuda":
                    fallback_reason = f"no CUDA graphs on {device.type}"
                elif not hasattr(mod, "produce"):
                    fallback_reason = "not a generated sequence module"
                else:
                    try:
                        ms = _replay_ms(mod, args, reset, device, reps)
                        instrument = "graph_replay"
                        return ms
                    except Exception as e:
                        if _poisons_context(e):
                            raise
                        fallback_reason = f"{type(e).__name__}: {str(e)[:120]}"
                        log.debug(
                            "schedule_tree: arbiter: replay unavailable (%s): do_bench",
                            e,
                        )
                        torch.cuda.synchronize(device)
                instrument = "do_bench"
                if short:
                    return benchmarker.benchmark_gpu(run, warmup=1, rep=5) - restore_ms(
                        lambda: benchmarker.benchmark_gpu(
                            lambda: reset(args), warmup=1, rep=5
                        )  # type: ignore[misc]
                    )
                return benchmarker.benchmark(run, device=device) - restore_ms(
                    lambda: benchmarker.benchmark(lambda: reset(args), device=device)  # type: ignore[misc]
                )

            if bound is not None:
                for at in autotuners:
                    if hasattr(at, "precompile"):
                        at.precompile()
                full = [list(getattr(at, "launchers", []) or []) for at in autotuners]
                for at, ls in zip(autotuners, full):
                    if len(ls) > 1:
                        at.launchers = ls[:1]
                try:
                    run()
                    iface.synchronize(index)
                    screen = timed(reps=5, short=True)
                finally:
                    for at, ls in zip(autotuners, full):
                        if len(ls) > 1:
                            at.launchers = ls
                            # the screen's one-launcher run() cached the
                            # primary launcher as run()'s fast path; left
                            # there, every later call (the autotune, the
                            # timing, the pin below) runs the primary config
                            at._cached_launcher = None
                if screen > bound and screen >= ARBITER_ABORT_FLOOR_MS:
                    return Timing(
                        screen,
                        _max_spills(autotuners),
                        aborted=True,
                        kernels=_kernel_stats(autotuners),
                        instrument=instrument,
                        fallback_reason=fallback_reason,
                        rewrite_inputs=n_inputs,
                    )
            run()  # compiles and autotunes the survivors
            iface.synchronize(index)
            ms = timed(reps=40, short=False)
            iface.synchronize(index)
    except Exception as e:
        if _poisons_context(e):
            raise
        log.debug("schedule_tree: arbiter: a sequence does not run: %s", e)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return Timing(float("inf"), 0, failed=_internal_text(e)[:300])
    finally:
        # PyCodeCache keeps the module for the life of the process: the
        # tensors its globals hold would stay allocated with it
        for held in (getattr(mod, "SPANS", None), getattr(mod, "SNAP", None)):
            if held:
                held.clear()
    for at in autotuners:
        launchers = getattr(at, "launchers", None) or []
        if launchers and hasattr(at, "fn"):
            cfg = launchers[0].config
            key = generate_lookup_hash_from_source_code(str(at.size_hints), at.fn.src)
            config.autotune_lookup_table.setdefault(
                key,
                {
                    **cfg.kwargs,
                    "num_warps": cfg.num_warps,
                    "num_stages": cfg.num_stages,
                },
            )
    return Timing(
        ms,
        _max_spills(autotuners),
        kernels=_kernel_stats(autotuners),
        instrument=instrument,
        fallback_reason=fallback_reason,
        rewrite_inputs=n_inputs,
    )


def _max_spills(autotuners: list[Any]) -> int:
    spills = 0
    for at in autotuners:
        launchers = getattr(at, "launchers", None) or []
        if launchers:
            spills = max(spills, int(getattr(launchers[0], "n_spills", 0) or 0))
    return spills


def arbitrate(
    scheduler: Scheduler,
    alternatives: list[Alternative],
    reason: str = "",
    device: torch.device | None = None,
    unsure: list[str] | None = None,
    family: str | None = None,
    audit: bool = False,
    region: list[str] | None = None,
) -> Arbitration:
    """Pick among alternatives by measuring them, the first being the
    caller's default. Under config.triton.schedule_tree_arbiter and the
    per-graph budgets (schedule_tree_arbiter_budget kernels compiled for
    timing, and a wall-clock cap), the default is timed first; each
    candidate is screened on its primary config against ARBITER_ABORT of
    the default's time and, surviving, timed in full; a sequence timed once
    per compile (a cached one costs no budget). Of the eligible (ran, not
    censored) the fastest wins; times within ARBITER_NOISE of it are a tie
    the earliest in position takes; the default is re-timed after the
    candidates and keeps its place when its two times disagree beyond the
    noise (interference). Spills are diagnostic, not a veto. `chosen` is
    None, with the reason, when the arbiter is off, in deterministic mode,
    when the default was not admitted and timed (a budget never selects
    without it), when the default failed (no comparison), when the
    baseline was unstable, or in record-only mode. Every disposition is
    recorded (the model's feedback), timed or not."""
    unsure = list(unsure or [])
    if not config.triton.schedule_tree_arbiter:
        return Arbitration(None, {}, {}, "arbiter off")
    if len(alternatives) < 2:
        return Arbitration(
            alternatives[0] if alternatives else None, {}, {}, "one alternative"
        )
    if config.deterministic:
        return Arbitration(
            None, {}, {}, f"arbiter: deterministic mode, {alternatives[0].name} stands"
        )
    st = _arbiter_state()
    t_start = time.time()
    device = device or scheduler.current_device or V.graph.get_current_device_or_throw()
    default = alternatives[0]
    hashes = {
        a.name: row_key(a.launches) for a in alternatives
    }  # the record's row keys
    st["offered"] += len(alternatives)

    def declined(why: str, disposition: str) -> Arbitration:
        log.debug("schedule_tree: %s", why)
        _record_decision(
            device,
            st,
            reason,
            unsure,
            alternatives,
            [],
            {},
            None,
            disposition,
            why,
            family=family,
            audit=audit,
            keys=hashes,
            region=region,
        )
        st["wall_s"] += time.time() - t_start
        return Arbitration(None, {}, {}, why)

    try:
        inputs = _region_inputs(alternatives, device)
    except NotImplementedError as e:
        return declined(f"{e}: {default.name} stands", "unmeasurable")
    keys = {a.name: _sequence_key(a.launches, device, inputs) for a in alternatives}
    budget = config.triton.schedule_tree_arbiter_budget
    cap_s = _wall_cap_s(st)
    if st["wall_s"] > cap_s:
        return declined(
            f"arbiter: wall clock of {cap_s:.0f} s spent ({st['wall_s']:.0f} s): {default.name} stands",
            "budget",
        )
    room = budget - st["spent"]
    cost_of = {
        a.name: (0 if keys[a.name] in st["cache"] else len(a.launches))
        for a in alternatives
    }
    if cost_of[default.name] > room:
        return declined(
            f"arbiter: budget of {budget} kernels spent ({st['spent']} used): {default.name} not timed, stands",
            "budget",
        )
    room -= cost_of[default.name]
    admitted = [default]
    for a in sorted(
        alternatives[1:], key=lambda a: (a.predicted, alternatives.index(a))
    ):
        if cost_of[a.name] > room:
            continue
        room -= cost_of[a.name]
        admitted.append(a)
    if len(admitted) < 2:
        return declined(
            f"arbiter: budget of {budget} kernels spent ({st['spent']} used): {default.name} stands",
            "budget",
        )
    timings: dict[str, Timing] = {}

    def measure(a: Alternative, bound: float | None) -> Timing:
        if keys[a.name] not in st["cache"]:
            st["cache"][keys[a.name]] = _as_timing(
                _time_sequence(scheduler, a.launches, device, bound, inputs)
            )
            st["spent"] += len(a.launches)
            st["timed"] += 1
        return st["cache"][keys[a.name]]

    timings[default.name] = measure(default, None)
    t_default = timings[default.name].ms
    if t_default == float("inf"):
        failed = timings[default.name].failed or "did not run"
        why = (
            f"arbiter: {default.name} did not run ({failed}): no comparison, it stands"
        )
        log.debug("schedule_tree: %s", why)
        _record_decision(
            device,
            st,
            reason,
            unsure,
            alternatives,
            admitted,
            timings,
            None,
            "default failed",
            why,
            family=family,
            audit=audit,
            keys=hashes,
            region=region,
        )
        st["wall_s"] += time.time() - t_start
        return Arbitration(None, {}, {}, why)
    for a in admitted[1:]:
        timings[a.name] = measure(a, ARBITER_ABORT * t_default)
    # a decision is made on one instrument: a sequence timed by do_bench (the
    # replay unavailable: a capture the device or the kernels refused) is
    # logged for the record but never compared, since do_bench times the
    # host's enqueue for short sequences (the launch-count bias the replay
    # removed) and two instruments do not compare; the default stands
    not_replayed = [
        a
        for a in admitted
        if timings[a.name].ms != float("inf")
        and timings[a.name].instrument != "graph_replay"
    ]
    if not_replayed:
        reasons = "; ".join(
            f"{a.name}: {timings[a.name].fallback_reason or 'do_bench'}"
            for a in not_replayed
        )
        why = f"arbiter: unmeasurable: replay unavailable ({reasons}): {default.name} stands"
        log.debug("schedule_tree: %s", why)
        _record_decision(
            device,
            st,
            reason,
            unsure,
            alternatives,
            admitted,
            timings,
            None,
            "unmeasurable",
            why,
            family=family,
            audit=audit,
            keys=hashes,
            region=region,
        )
        st["wall_s"] += time.time() - t_start
        times = {n: t.ms for n, t in timings.items()}
        spills = {n: t.spills for n, t in timings.items()}
        return Arbitration(None, times, spills, why, timings)
    eligible = [
        a
        for a in admitted
        if timings[a.name].ms != float("inf") and not timings[a.name].aborted
    ]
    best = min(timings[a.name].ms for a in eligible)
    chosen = next(
        a for a in eligible if timings[a.name].ms <= best * (1 + ARBITER_NOISE)
    )
    unstable = ""
    if chosen is not default:
        # bracket: the default once more after the candidates; a baseline
        # that moved beyond the noise names interference, and stands
        again_t = _as_timing(
            _time_sequence(scheduler, default.launches, device, None, inputs)
        )
        again = again_t.ms
        if again_t.instrument != "graph_replay" and again != float("inf"):
            unstable = f"{default.name} re-timed without the replay ({again_t.fallback_reason or 'do_bench'}): unmeasurable, it stands"
            chosen = default
        elif again == float("inf") or abs(again - t_default) > ARBITER_NOISE * min(
            again, t_default
        ):
            unstable = f"{default.name} re-timed {again * 1e3:.1f} us against {t_default * 1e3:.1f}: unstable, it stands"
            chosen = default
    log.debug(
        "schedule_tree: arbiter: %d sequences timed of %d alternatives offered this graph, %d candidates pruned by the model",
        st["timed"],
        st["offered"],
        st["pruned"],
    )
    times = {n: t.ms for n, t in timings.items()}
    spills = {n: t.spills for n, t in timings.items()}
    text = ", ".join(
        f"{a.name} {'>= ' if timings[a.name].aborted else ''}{timings[a.name].ms * 1e3:.1f} us"
        + (" (aborted)" if timings[a.name].aborted else "")
        + (f" (failed: {timings[a.name].failed})" if timings[a.name].failed else "")
        + (f" ({timings[a.name].spills} spills)" if timings[a.name].spills else "")
        for a in alternatives
        if a in admitted
    )
    if skipped := [a.name for a in alternatives if a not in admitted]:
        text += f"; not timed (budget): {', '.join(skipped)}"
    if unstable:
        text += f"; {unstable}"
    why = f"arbiter{(' (' + reason + ')') if reason else ''}: {text} -> {chosen.name}"
    log.debug("schedule_tree: %s", why)
    # an unstable baseline stays "unstable" in record mode too: the ledger must
    # not read it as a valid comparison (Astra a_band2.txt)
    disposition = "unstable" if unstable else "timed"
    if config.triton.schedule_tree_arbiter_mode == "record" and not unstable:
        disposition = "record-only"
    _record_decision(
        device,
        st,
        reason,
        unsure,
        alternatives,
        admitted,
        timings,
        chosen,
        disposition,
        why,
        family=family,
        audit=audit,
        keys=hashes,
        region=region,
    )
    st["wall_s"] += time.time() - t_start
    if unstable:
        return Arbitration(None, times, spills, why, timings)
    if config.triton.schedule_tree_arbiter_mode == "record":
        return Arbitration(
            None, times, spills, f"{why} (record-only: not applied)", timings
        )
    return Arbitration(chosen, times, spills, why, timings)


def _record_decision(
    device: torch.device,
    st: dict[str, Any],
    reason: str,
    unsure: list[str],
    alternatives: list[Alternative],
    admitted: list[Alternative],
    timings: dict[str, Timing],
    chosen: Alternative | None,
    disposition: str,
    why: str,
    family: str | None = None,
    audit: bool = False,
    keys: dict[str, str] | None = None,
    region: list[str] | None = None,
) -> None:
    """One structured record per arbitrated region, the feedback the model
    is tuned on (the arbiter is a safety net and a data source, not the
    decision maker), timed or not (`disposition`: timed, record-only,
    unstable, budget, default failed; the prefilter and the shortlist write
    their own through `record_disposition`, so no outcome is survivor
    biased): the alternatives in the model's order with its verdicts and
    predicted costs, the measured times (censored and failed ones marked),
    the winner, the model's own choice (its first "take", else the
    default), whether it agreed and by how much it was wrong when it did
    not (beyond MARGIN of the winner's time), the regret terms (the missed
    speedup when the model's choice lost, the regression the winner would
    be over the default), every candidate timed at ARBITER_CATASTROPHIC of
    the default or more flagged `catastrophic` and dumped beside the record
    (its plan in words, kernel sources, compiled config / registers /
    spills: a ready root-cause list per sweep), the unsure terms and the
    compile's running totals. Written to trace_structured (artifact
    "schedule_tree_arbiter", one JSON line each) and, under
    config.triton.schedule_tree_arbiter_log, appended to that file."""
    from ..codecache import code_hash

    default = alternatives[0]
    model = next((a for a in alternatives[1:] if a.verdict == "take"), default)
    times = {n: t.ms for n, t in timings.items()}
    agreed = chosen is model if chosen is not None else None
    wrong_by = None
    if (
        chosen is not None
        and not agreed
        and model.name in times
        and times[model.name] != float("inf")
        and times[chosen.name] > 0
    ):
        wrong_by = round(times[model.name] / times[chosen.name], 3)
    beyond = wrong_by is not None and wrong_by > cost.MARGIN
    t_default = times.get(default.name)
    finite_default = (
        t_default is not None and t_default != float("inf") and t_default > 0
    )
    catastrophic = [
        a.name
        for a in alternatives[1:]
        if a.name in times
        and finite_default
        and times[a.name] != float("inf")
        and times[a.name] >= ARBITER_CATASTROPHIC * t_default
    ]
    tot = st.setdefault(
        "totals",
        {
            "regions": 0,
            "timed": 0,
            "unsure": 0,
            "agreed": 0,
            "wrong_beyond_margin": 0,
            "catastrophic": 0,
            "budget": 0,
        },
    )
    tot["regions"] += 1
    tot["timed"] += disposition in ("timed", "record-only", "unstable")
    tot["unsure"] += bool(unsure)
    tot["agreed"] += bool(agreed)
    tot["wrong_beyond_margin"] += beyond
    tot["catastrophic"] += len(catastrophic)
    tot["budget"] += disposition == "budget"
    st["records"] += 1
    st["disposition"] = disposition
    missed = None
    if (
        chosen is not None
        and model.name in times
        and chosen.name in times
        and times[chosen.name] > 0
        and times[model.name] != float("inf")
    ):
        missed = round(times[model.name] / times[chosen.name], 3)
    over_default = None
    if (
        chosen is not None
        and finite_default
        and chosen.name in times
        and times[chosen.name] != float("inf")
    ):
        over_default = round(times[chosen.name] / t_default, 3)
    rec = {
        "kind": "decision",
        "disposition": disposition,
        "reason": reason,
        "why": why[:600],
        "unsure": list(unsure),
        # the calibration's keys: the decision's family, whether the audit
        # sample routed it, and the model the record was made under
        "family": family,
        "audit": audit,
        "fingerprint": cost.model_fingerprint(cost.device_constants(device).k),
        # the region's node names: the dataset's stable decision id (joined by
        # name, not by position: Astra a_weekend15 (1))
        "region": list(region) if region else None,
        "default": default.name,
        "model_choice": model.name,
        "chosen": chosen.name if chosen is not None else None,
        "model_agreed": agreed,
        "model_wrong_by": wrong_by,
        "model_wrong_beyond_margin": beyond,
        # regret: the speedup the model's choice missed (its time over the
        # winner's), and the winner's time over the default's
        "missed_speedup": missed,
        "winner_over_default": over_default,
        "catastrophic": catastrophic,
        "alternatives": [
            {
                "name": a.name,
                "predicted": a.predicted,
                "verdict": a.verdict,
                "timed": a in admitted,
                "time_ms": times.get(a.name),
                "spills": timings[a.name].spills if a.name in timings else None,
                "aborted": timings[a.name].aborted if a.name in timings else False,
                "failed": timings[a.name].failed if a.name in timings else "",
                "kernels": timings[a.name].kernels if a.name in timings else [],
                "instrument": timings[a.name].instrument if a.name in timings else None,
                "fallback_reason": timings[a.name].fallback_reason
                if a.name in timings
                else None,
                "rewrite_inputs": timings[a.name].rewrite_inputs
                if a.name in timings
                else None,
                # the candidate dataset's row key (the sequence's code hash) and
                # the interpreter's facts of a tree alternative at the priced config
                "key": keys.get(a.name) if keys else None,
                # each kernel's own text: two trees' records of one region are
                # of one program only when these agree
                "texts": [code_hash(kernel_text(l.src)) for l in a.launches],
                "summary": a.describe.get("summary") if a.describe else None,
            }
            for a in alternatives
        ],
        "budget": {k: st[k] for k in ("spent", "timed", "offered", "pruned")},
        "wall_s": round(st["wall_s"], 2),
        "compile_totals": dict(tot),
    }
    _write_record(rec)
    for a in alternatives:
        if a.name in catastrophic:
            dump = {
                "kind": "catastrophic",
                "record": st["records"],
                "reason": reason,
                "name": a.name,
                "verdict": a.verdict,
                "predicted": a.predicted,
                "time_ms": times[a.name],
                "default_ms": t_default,
                "ratio": round(times[a.name] / t_default, 2),
                "aborted": timings[a.name].aborted,
                "plan": a.describe,
                "compiled": timings[a.name].kernels,
                "sources": [l.src for l in a.launches],
                "args": [l.args for l in a.launches],
            }
            _write_record(
                dump,
                suffix=f".catastrophic.{st['records']}.{alternatives.index(a)}.json",
            )


def record_disposition(kind: str, name: str, why: str, **more: Any) -> None:
    """A candidate's fate outside a timing: pruned by the model's prefilter,
    shortlisted out, declined by the model (the gate), excluded as not
    comparable, a node the post-pass skipped as not its to plan, or a
    candidate dropped after the decision said yes; one line each, so the
    feedback is not survivor biased."""
    st = _arbiter_state()
    st["records"] += 1
    _write_record(
        {
            "kind": "disposition",
            "disposition": kind,
            "name": name,
            "why": why[:600],
            **more,
        }
    )


def record_guard_call(
    region: list[str],
    name: str,
    form: str,
    facts: dict[str, Any],
    reason: str,
    why: str,
    applied: str = "sides",
    **measured: Any,
) -> None:
    """One row per form of a fusion decision that only the measured guards
    refuse (`guard_call`: the form's own price ratio, predicted time ratio
    and guard verdicts), measured or not, so no outcome is survivor biased.
    `reason` is "timed" for a comparison the arbiter made (`_guard_arms`),
    else why there was none; `applied` is "fused" only after a valid winning
    comparison ("other": another form of the call won it)."""
    _arbiter_state()["records"] += 1
    _write_record(
        {
            "kind": "guard_call",
            "region": region,
            "name": name,
            "form": form,
            **facts,
            "reason": reason,
            "why": why[:600],
            "applied": applied,
            **measured,
        }
    )


def _guard_arms(
    arb: Arbitration, fused: Alternative, default: Alternative, sides: Sides
) -> tuple[str, dict[str, Any]]:
    """A guard call put to the arbiter: the reason (the decision record's
    disposition; a form the budget skipped, one that failed and one the
    screen cut short are named, and are no comparison) and both arms: the
    sequence's row key, its kernels' texts, its time and the kept config of
    each kernel with its registers and spills (kept among the cells its tuner
    timed, which the spill adjust can make fewer than the list declares: a
    row compares kept configs, not lists); the sides also by node, since
    a side may be a tree kernel taken earlier; the measured ratio (fused over
    sides), the winner of the two at the arbiter's noise, and the arbiter's
    choice among everything it timed (None: inconclusive, or record mode)."""
    from ..codecache import code_hash

    def arm(a: Alternative) -> dict[str, Any]:
        t = arb.timings.get(a.name)
        return {
            "name": a.name,
            "key": row_key(a.launches),
            "texts": [code_hash(kernel_text(l.src)) for l in a.launches],
            "time_ms": t.ms if t else None,
            "kernels": t.kernels if t else [],
        }

    reason = _arbiter_state()["disposition"]
    if reason is None:  # the arbiter returned ahead of its record
        reason = "deterministic" if config.deterministic else "not recorded"
    t, ratio, winner = arb.timings.get(fused.name), None, None
    if reason in ("timed", "record-only"):
        if t is None:
            reason = "budget"
        elif t.ms == float("inf"):
            reason = f"failed: {t.failed}"[:200]
        elif t.aborted:
            reason = "aborted"
        else:
            ratio = t.ms / arb.timings[default.name].ms
            winner = "fused" if ratio * (1 + ARBITER_NOISE) < 1 else "sides"
    side = arm(default)
    side["nodes"] = [
        {
            "names": [s.get_name() for s in n.get_nodes()],
            "tree": isinstance(n, ScheduleTreeFusedNode),
        }
        for n in sides.nodes
    ]
    return reason, {
        "fused": arm(fused),
        "sides": side,
        "measured_ratio": ratio,
        "winner": winner,
        "chosen": arb.chosen.name if arb.chosen is not None else None,
    }


def _write_record(rec: dict[str, Any], suffix: str = "") -> None:
    import json

    from torch._logging import trace_structured

    line = json.dumps(rec, default=str)
    name = "schedule_tree_arbiter" + ("_catastrophic" if suffix else "")
    trace_structured(
        "artifact",
        metadata_fn=lambda: {"name": name, "encoding": "json"},
        payload_fn=lambda: line,
    )
    if path := config.triton.schedule_tree_arbiter_log:
        if suffix:
            with open(path + suffix, "w") as f:
                f.write(line + "\n")
        else:
            with open(path, "a") as f:
                f.write(line + "\n")


def _launch_of(kernel: Any, src: str, device: torch.device) -> Launch:
    _, call_args, signature, _ = kernel.args.python_argdefs()
    values = [_harness_value(n, sig, device) for n, sig in zip(call_args, signature)]
    arg_defs, _, _, _ = kernel.args.python_argdefs()
    inner_to_call = {a.name: c for a, c in zip(arg_defs, call_args)}
    try:
        placed = [_storage_of(kernel, n) for n in call_args]
        _, _, mutated_inner = kernel.kernel_signature()
    except Exception as e:
        # timed without an alias or a mutation the sequence is another
        # program: the candidate is excluded, with the reason
        raise NotImplementedError(
            f"arbiter: a kernel's storage or mutation facts were not captured ({type(e).__name__}: {e})"
        ) from e
    storage = [key for key, _ in placed]
    views = {n: view for n, (_, view) in zip(call_args, placed) if view is not None}
    mutated = [inner_to_call[m] for m in mutated_inner if m in inner_to_call]
    from ..codegen.common import WorkspaceArg, WorkspaceZeroMode

    zeroed = [
        n
        for n, sig in zip(call_args, signature)
        if isinstance(sig, WorkspaceArg)
        and sig.zero_mode != WorkspaceZeroMode.UNINITIALIZED
    ]
    return Launch(
        src,
        list(call_args),
        values,
        list(kernel.kernel_benchmark_extra_args()),
        storage,
        views,
        mutated,
        zeroed,
    )


@contextlib.contextmanager
def _loops_merged(scheduler: Scheduler, node: BaseSchedulerNode) -> Iterator[None]:
    """node's members as codegen will see them: Scheduler.merge_loops runs
    after the post-pass, and merged loops can change the kernel (a
    reduction's deps turn contiguous, its hint INNER, the kernel
    persistent). Scheduler.merge_loops itself, on this node alone, applied to
    the nodes and undone on exit rather than to copies: a kernel's in-place
    decisions compare a buffer's users with its nodes by identity. On exit
    every attribute of the node, its members and their groups is the object
    it was (loop state, deps, memos), so nothing computed from the merged
    loops stays."""
    members = [s for s in node.get_nodes() if isinstance(s, SchedulerNode)]
    states = [s.snapshot_loop_state() for s in members]
    # the group the scheduler has for a member holds the coalescing analysis
    # the kernel build asks for (analyze_memory_coalescing_for_nodes)
    groups = [scheduler.name_to_fused_node.get(s.get_name()) for s in members]
    owners = {id(n): n for n in (node, *members, *groups) if n is not None}.values()
    attrs = [dict(vars(n)) for n in owners]
    nodes = scheduler.nodes
    try:
        scheduler.nodes = [node]
        try:
            scheduler.merge_loops()
        finally:
            scheduler.nodes = nodes
        yield
    finally:
        merged = [
            (s, state)
            for s, state in zip(members, states)
            if any(a is not b for a, b in zip(s.snapshot_loop_state(), state))
        ]
        for s, state in merged:
            # also drops the tilings cached from the merged loops
            s.restore_loop_state(state)
        for n, had in zip(owners, attrs):
            vars(n).clear()
            vars(n).update(had)


def _inductor_launch(scheduler: Scheduler, node: BaseSchedulerNode) -> Launch:
    """A node as Inductor emits it (one kernel for a fused node), from the
    loop bodies codegen will have (`_loops_merged`)."""
    backend = _triton_backend(scheduler, node)
    nodes = node.get_nodes()
    if backend is None or any(n.is_template() for n in nodes):
        raise NotImplementedError(f"arbiter: {node.get_name()} is not a Triton kernel")
    device = node.get_device()
    if device is None:
        raise AssertionError(f"{node.get_name()}: no device")
    count = metrics.generated_kernel_count
    try:
        with V.graph.set_current_device(device), _loops_merged(scheduler, node):
            kernel, _, patches = backend.kernel_from_nodes(nodes)
            with config.patch(**patches), V.set_kernel_handler(kernel):
                return _launch_of(kernel, kernel.codegen_kernel(), device)
    finally:
        metrics.generated_kernel_count = count


def _finalize_statements(plan: Plan) -> dict[str, str] | None:
    """The wrapper's finalize of a plan's partials for the arbiter's
    sequence: per output buffer, the expression the wrapper binds it to
    (triton_emit.partial_reduces, the wrapper's own spelling at hint
    sizes), `{buffer}` the workspace, an argument of the kernel; None when
    a partial cannot be spelled (its workspace is not an argument, a
    reduction without a finalize op, an output written through a view with
    a copy_ of its own), the candidate staying excluded."""
    from .structure import FINALIZE_OPS

    emitter = plan.emitter
    if emitter is None:
        return None
    for part in emitter.p.partials.values():
        if part.rtype not in FINALIZE_OPS or part.ws not in emitter.workspace:
            return None
    hint = V.graph.sizevars.optimization_hint
    args = OrderedSet(emitter.k.args.python_argdefs()[1])
    out: dict[str, str] = {}
    for part, reduced, through_view in emitter.partial_reduces(
        lambda x: str(hint(x)), "{{{}}}".format
    ):
        if through_view or emitter.workspace[part.ws][1] not in args:
            return None
        out[part.buf] = reduced
    return out


def _plan_launch(plan: Plan, device: torch.device) -> Launch:
    """A plan's kernel, from the planning emission (no second lowering),
    with the wrapper's finalize of its partials as after-statements."""
    if plan.emitter is None:
        raise AssertionError("arbiter: a plan without its emission")
    made = _finalize_statements(plan)
    if made is None:
        raise NotImplementedError(
            "arbiter: the plan carries finalize work the sequence cannot spell"
        )
    with V.graph.set_current_device(device):
        launch = _launch_of(plan.emitter.k, plan.src, device)
        launch.makes = {buf: f"_fin{i}" for i, buf in enumerate(made)}
        launch.after = [
            f"_fin{i} = {reduced}" for i, reduced in enumerate(made.values())
        ]
        return launch


class Sides:
    """Inductor's kernels for a pair: the two nodes and the finalizes an
    unsplit attempt would absorb (in the containers the regular fuser put
    them in), in the order they ship (`_shipped_order`: a container another
    reads runs first). Emitted on first use and kept, so try_fuse captures
    them before the attempt changes a body (`_cancel_split`); lazy when
    nothing changes."""

    def __init__(self, scheduler: Scheduler, nodes: list[BaseSchedulerNode]) -> None:
        self.scheduler = scheduler
        self.nodes = nodes
        self._launches: list[Launch] | None = None

    def launches(self) -> list[Launch]:
        if self._launches is None:
            sch = self.scheduler
            stock: dict[int, list[Launch]] = {}
            gone: list[SchedulerNode] = []
            for n in self.nodes:
                if isinstance(n, FusedMixOrderReductions):
                    launch, absorbed = _stock_pair_launch(sch, n)
                    stock[id(n)] = [launch]
                    gone += absorbed
            nodes = self.nodes
            if gone:  # the absorbed finalizes leave their containers
                rest = [n if id(n) in stock else _without(sch, n, gone) for n in nodes]
                nodes = [n for n in rest if n is not None]
            # nodes stay aligned with their launches (_freeze_sides)
            self.nodes = _shipped_order(sch, nodes)
            self._launches = [
                l
                for n in self.nodes
                for l in stock.get(id(n)) or _incumbent_launches(sch, n)
            ]
        return self._launches


def _shipped_order(
    scheduler: Scheduler, nodes: list[BaseSchedulerNode]
) -> list[BaseSchedulerNode]:
    """Nodes in the order fuse_post_pass ships them (its re-sort after a
    take): no node ahead of one whose output it reads."""
    return scheduler.topological_sort_schedule(sorted(nodes, key=lambda n: n.min_order))


def _containers(
    scheduler: Scheduler, finalizes: Iterable[SchedulerNode]
) -> list[BaseSchedulerNode]:
    """The nodes the regular fuser put the finalizes in, each once."""
    return list(
        dict.fromkeys(scheduler.name_to_fused_node[f.get_name()] for f in finalizes)
    )


def _residual_launches(
    scheduler: Scheduler,
    members: list[BaseSchedulerNode],
    finalizes: Iterable[SchedulerNode],
    absorbed: list[SchedulerNode],
) -> tuple[list[Launch], list[Launch]]:
    """What ships beside a tree kernel over `members` that absorbs some of a
    pair's pending finalizes: each finalize's container as Inductor emits
    it, without the absorbed ones (`_without`, the take's own drop), as the
    launches before the tree kernel and those after it in the shipped
    order. The kernel fused with an absorbed finalize outlives it and reads
    what the wrapper's finalize made (Launch.makes); one the members read
    runs first."""
    rests = [
        r
        for c in _containers(scheduler, finalizes)
        if (r := _without(scheduler, c, absorbed)) is not None
    ]
    if not rests:
        return [], []
    # stands for the take's node in the sort; never scheduled
    tree = FusedSchedulerNode(scheduler, [*members, *absorbed])
    order = _shipped_order(scheduler, [tree, *rests])
    at = next(i for i, n in enumerate(order) if n is tree)
    launches = [_inductor_launch(scheduler, n) for n in order if n is not tree]
    return launches[:at], launches[at:]


def _stock_pair_launch(
    scheduler: Scheduler, node: FusedMixOrderReductions
) -> tuple[Launch, list[SchedulerNode]]:
    """Inductor's mix-order node as the planner ships it (policy._plan_pair):
    the pair's chunked plan with the column side's split finalizes absorbed,
    each the wrapper's finalize of its partial (an after-statement bound to
    the finalize's output), and those finalizes. Not comparable where the
    pair stays Inductor's own emission."""
    why = _stock_pair_ineligible(scheduler, node)
    members = node.get_nodes()
    names = OrderedSet(s.get_name() for s in members)
    absorbed: list[SchedulerNode] = []
    renames: dict[str, str] = {}
    for c in node.node2.get_nodes():
        if why is not None or not MixOrderReduction.is_split_reduction(c):
            continue
        f = split_finalize(c)
        if f is None or f.get_name() in names:
            why = f"{c.get_name()}: split partial without an absorbable finalize"
        elif any(f.get_name() in s.ancestors for s in members):
            why = f"{f.get_name()}: finalize ahead of a member"
        else:
            renames[c.get_outputs()[0].get_name()] = f.get_outputs()[0].get_name()
            absorbed.append(f)
    device = node.get_device()
    plan = None
    if why is None and device is not None:
        plan, why = _as_stock_pair(
            scheduler, node, functools.partial(plan_or_decline, renames=renames)
        )
    if plan is None or device is None:
        raise NotImplementedError(
            f"arbiter: the mix-order node {node.get_name()} ships as Inductor emits it ({why})"
        )
    return _plan_launch(plan, device), absorbed


def _incumbent_launches(scheduler: Scheduler, node: BaseSchedulerNode) -> list[Launch]:
    """A side as it will execute: a node the tree already fused in an
    earlier round runs its own plan (ScheduleTreeFusedNode.plan), not
    Inductor's codegen of its member nodes, its partials' finalize (the
    finalizes it absorbed among them) as the launch's after-statements; a
    plan whose finalize the sequence cannot spell is not comparable
    (declined, the incumbent stands); any other node runs as Inductor emits
    it."""
    if isinstance(node, ScheduleTreeFusedNode):
        if node.plan.emitter is None:
            raise NotImplementedError(
                f"arbiter: the incumbent {node.get_name()} carries finalize work the sequence cannot spell"
            )
        device = node.get_device()
        if device is None:
            raise AssertionError(f"{node.get_name()}: no device")
        return [_plan_launch(node.plan, device)]  # NotImplementedError when unspellable
    return [_inductor_launch(scheduler, node)]


def fusion_alternatives(
    scheduler: Scheduler,
    snodes: list[BaseSchedulerNode],
    base: list[KernelCost],
    renames: dict[str, str],
    pending: dict[BaseSchedulerNode, SchedulerNode] | None,
    sides: Sides,
    scored: list[Scored],
    device: torch.device,
) -> tuple[list[Alternative], list[str], list[str]]:
    """The fusion decision's alternatives for the arbiter: Inductor's kernels
    first (the default), then each candidate that plans, in the model's
    order; a grid-reduce candidate with lowering-split members as its node
    form (the tree kernel plus the re-split finalizes as Inductor emits
    them) and as its wrapper form. A node form is undone once its launches
    are captured (one re-split at a time); the winner's is re-made. The
    payload is (form, cand, rz, plan), the verdict the model's own. Also
    the declines of the candidates that did not plan, and the terms the
    model is unsure of over the candidates offered (cost.unsure, the
    mix-order agent's definition; [] when none, or on a tree without it).
    A form only the measured guards refuse carries `guard_call` (its facts,
    with its own unsure terms) and writes a guard-call row when it ends here."""
    alts = [Alternative("inductor", sides.launches(), 0.0, None)]
    whys: list[str] = []
    unsure: list[str] = []
    unsure_fn = getattr(cost, "unsure", None)
    by = {s.get_name(): s for s in snodes}
    # the calibration family of this decision (the band is per family)
    family = cost.decision_family(
        s.node.get_reduction_type() if s.is_reduction() else None for s in snodes
    )
    record_all = _record_all()
    # the wrapper form absorbs every pending finalize: what is left of their
    # containers, emitted once for all candidates
    residual: tuple[list[Launch], list[Launch]] | None = None
    dev = cost.device_constants(device)
    symbolic = any(
        not sympy.sympify(size).is_number for s in snodes for size in s.group[1]
    )

    def unmeasured(name: str, form: str, d: Decision, reason: str, why: str) -> None:
        # a guard call that ends ahead of the arbiter keeps its row
        if (facts := guard_call(d)) is not None:
            record_guard_call(list(by), name, form, facts, reason, why)

    def offered(name: str, form: str, d: Decision) -> str | None:
        """The model's verdict of an alternative priced `d`; None, recorded,
        when the arbiter is not offered it."""
        # the candidate dataset (record mode, record_all): no prefilter, every
        # candidate the legality admits is timed and recorded
        pruned = None if record_all else arbiter_prefilter(d)
        if pruned is not None:
            _arbiter_state()["pruned"] += 1
            whys.append(f"{name}: {pruned}")
            record_disposition("pruned", name, pruned, decision=d.text)
            unmeasured(name, form, d, "prefilter", pruned)
            return None
        if not d.profitable and symbolic and not record_all:
            # confirm-only on symbolic shapes: a hint-size measurement is
            # no proof over the guarded domain, so the arbiter may confirm
            # the model's take, never override its decline
            why = "declined by the model; confirm-only on symbolic shapes"
            whys.append(f"{name}: {why}")
            record_disposition("confirm-only", name, why, decision=d.text)
            unmeasured(name, form, d, "confirm-only", why)
            return None
        return "take" if d.profitable else "decline"

    def note_unsure(kc: KernelCost, facts: dict[str, Any] | None) -> None:
        if unsure_fn is None:
            return
        terms = unsure_fn(base, kc, dev, family=family)
        if facts is not None:
            # a guard's refusal is its alternative's own requirement, not a
            # doubt over the model's other verdicts
            facts["unsure"] = terms
        else:
            unsure.extend(t for t in terms if t not in unsure)

    for cand, realized_as, rz, predicted, (form, form_why) in scored:
        if cand.chunk != realized_as.chunk:
            rz, why = realize_or_decline(scheduler, snodes, cand)
            if rz is None:
                whys.append(f"{cand}: {why}")
                continue
        kc = cost.kernel_cost(str(cand), rz.kernel, rz.real, scheduler)
        if cand.kind == "grid_reduce" and cand.chunk and kc.rows:
            kc = kc.with_chunk(cand.chunk)
        d = cost.fusion_decision(base, kc, dev)
        describe = _describe(cand, rz)
        if form_why:
            whys.append(f"{cand}: node form: {form_why}")
        # each form at its own price: the node form's alternative, and the
        # wrapper form's beside it
        node_kc = kc.node_form()
        node_d = cost.fusion_decision(base, node_kc, dev)
        node_name = f"{cand} node form"
        verdict = offered(node_name, "node", node_d) if form == "mo2" else None
        if verdict is not None:
            node_facts = guard_call(node_d)
            note_unsure(node_kc, node_facts)
            plan, why, undo = _take_node_form(
                scheduler, snodes, cand, rz, base, renames, pending, gate=False
            )
            if plan is not None:
                node_why = None
                try:
                    kept = [pending[by[n]] for n in cand.group]
                    absorbed = [
                        f for f in pending.values() if all(f is not k for k in kept)
                    ]
                    tree = _plan_launch(plan, device)
                    before, after = _residual_launches(
                        scheduler, snodes, pending.values(), absorbed
                    )
                    launches = before + [tree] + after
                    # the summary inside the attempt: the re-split partials'
                    # sizes, which undo() restores (Astra a_dataset.txt)
                    node_summary = (
                        _plan_summary(plan, rz, node_kc) if record_all else None
                    )
                except NotImplementedError as e:
                    # this form alone is excluded; the wrapper form is still tried
                    node_why = str(e)
                finally:
                    undo()
                if node_why is not None:
                    whys.append(f"{node_name}: {node_why}")
                    record_disposition("excluded", node_name, node_why)
                    unmeasured(node_name, "node", node_d, "excluded", node_why)
                else:
                    alts.append(
                        Alternative(
                            node_name,
                            launches,
                            -node_d.net,
                            ("node", cand, rz, None),
                            verdict,
                            dict(
                                describe,
                                form="node",
                                kernel=plan.kernel.show(),
                                moves=list(plan.kernel.moves),
                                summary=node_summary,
                            ),
                            node_facts,
                        )
                    )
            else:
                whys.append(f"{cand}: {why}")
                unmeasured(node_name, "node", node_d, "does not plan", why)
        verdict = offered(str(cand), "wrapper", d)
        if verdict is None:
            continue
        facts = guard_call(d)
        note_unsure(kc, facts)
        plan, why = plan_or_decline(
            scheduler,
            snodes,
            cand.split,
            cand.grid_reduced,
            renames=renames,
            chunked=cand.chunked,
            realized=rz,
            partition=cand.partition,
            window=True,
        )
        if plan is None:
            whys.append(f"{cand}: {why}")
            unmeasured(str(cand), "wrapper", d, "does not plan", why)
            continue
        if form == "mo2":
            # the screen priced the node form: the wrapper alternative's own
            # decision is what its plan records if the arbiter takes it
            plan.estimate = f"wrapper form: {d.text}"
        try:
            launch = _plan_launch(plan, device)
            if residual is None:
                finalizes = list((pending or {}).values())
                residual = _residual_launches(scheduler, snodes, finalizes, finalizes)
            before, after = residual
        except NotImplementedError as e:
            # the wrapper reduces its partials after the kernel in a form the
            # sequence cannot spell (no finalize op, a workspace that is not
            # an argument, a destination written through a view), or what
            # it leaves of a finalize's container is no Triton kernel: excluded
            why = str(e)
            whys.append(f"{cand}: {why}")
            record_disposition("excluded", str(cand), why)
            unmeasured(str(cand), "wrapper", d, "excluded", why)
            continue
        alts.append(
            Alternative(
                str(cand),
                before + [launch] + after,
                -d.net if form == "mo2" else predicted,
                ("wrapper", cand, rz, plan),
                verdict,
                dict(
                    describe,
                    form="wrapper",
                    residual=len(before) + len(after),
                    kernel=plan.kernel.show(),
                    moves=list(plan.kernel.moves),
                    summary=_plan_summary(plan, rz, kc) if record_all else None,
                ),
                facts,
            )
        )
    return alts, whys, unsure, family


def _record_all() -> bool:
    """The candidate dataset's collection (record mode only): every tree
    alternative timed, the prefilter and the finalist shortlist skipped."""
    return (
        config.triton.schedule_tree_arbiter_mode == "record"
        and config.triton.schedule_tree_arbiter_record_all
    )


def _plan_summary(plan: Plan, rz: Realized, kc: KernelCost) -> dict[str, Any] | None:
    """The interpreter's facts of a plan's program at the model's priced
    config (interpret.summary: bytes, unique bytes, requested sectors per
    buffer, loops, live words, issue), for the record's alternative; None when
    the plan has no emission or the interpreter declines it."""
    if plan.emitter is None:
        return None
    try:
        from . import interpret as _interpret

        prog = plan.emitter.p
        numels = {
            prm.name: int(
                V.graph.sizevars.optimization_hint(V.graph.get_numel(prm.name))
            )
            for prm in prog.params
            if prm.role in ("in", "out", "inout")  # codespell:ignore inout
        }
        exe = _interpret.execution_of(prog, rz.real, kc.config, _emitted_stores(plan))
        return _interpret.summary(prog, exe, numels)
    except Exception:
        log.debug(
            "schedule_tree: no interpreter summary for %s", plan.kernel, exc_info=True
        )
        return None


def _describe(cand: Candidate, rz: Realized) -> dict[str, Any]:
    """A candidate's realization in words, for the feedback and the
    catastrophic dump: dims with extents, the grid (and chunks), the
    looped dims, the lane, the blocks."""
    real = rz.real
    out: dict[str, Any] = {"candidate": str(cand)}
    try:
        out["dims"] = [(d.name, str(d.extent)) for d in real.dims]
        out["grid"] = [(g.dim.name, str(g.dim.extent), g.chunk) for g in real.grid]
        out["looped"] = [d.name for d in real.looped]
        ind = getattr(real, "inductor", None)
        out["blocks"] = dict(getattr(ind, "tile_blocks", {}) or {})
        out["lane"] = str(getattr(ind, "lane", None))
        out["generalized"] = getattr(ind, "generalized", None)
    except Exception as e:  # a description must never fail a decision
        out["error"] = str(e)[:200]
    return out


# the supplier of a fusion decision's alternatives; the decision's owner may rebind it
FUSION_ALTERNATIVES = fusion_alternatives


def _arbitrated(
    scheduler: Scheduler,
    snodes: list[BaseSchedulerNode],
    base: list[KernelCost],
    renames: dict[str, str],
    pending: dict[BaseSchedulerNode, SchedulerNode] | None,
    sides: Sides,
    scored: list[Scored],
    text: str,
    whys: list[str],
    device: torch.device,
) -> tuple[Plan | None, str]:
    """The fusion decision by measurement (MIXORDER_FP_PLAN.md 4b'): the
    model's finalist, its first candidate that plans, against Inductor's
    kernels for the region, or its top few when it is unsure; the model only
    shortlisted, and every decision is recorded as its feedback.
    Inductor's kernels stand when the budget is spent, the decline naming
    it, and when a side is no Triton kernel the arbiter can run. A form only
    the measured guards refuse is taken on a valid winning comparison and on
    nothing else (measurement required), each such form's outcome a row."""
    try:
        res = FUSION_ALTERNATIVES(
            scheduler, snodes, base, renames, pending, sides, scored, device
        )
        alts, more, unsure = res[0], res[1], res[2]
        family = res[3] if len(res) > 3 else None  # the tests' fakes return three
    except NotImplementedError as e:
        return None, Decline(f"{e}; estimate: {text}; {'; '.join(whys)}", "policy")
    whys = whys + more
    if len(alts) < 2:
        return None, Decline(
            f"estimate: {text}; {'; '.join(whys)}", kind_of(whys and whys[0])
        )
    # measurement required: a call the model takes no form of, with a form only
    # the measured guards refuse (Alternative.guard_call). Its cheapest such
    # form is timed against the sides whatever the gate says; a guard call is
    # never the model's to take, so only the arbiter's winner below takes one
    guarded = [a for a in alts[1:] if a.guard_call is not None]
    model = next(
        (a for a in alts[1:] if a.verdict == "take" and a.guard_call is None), None
    )
    region = [s.get_name() for s in snodes]
    required = None
    if guarded and model is None:
        required = min(guarded, key=lambda a: a.guard_call["price_ratio"])  # type: ignore[index]
    if guarded and not _record_all():
        alts = [a for a in alts if a.guard_call is None]
        for a in guarded:
            if a is not required:
                other = model or required
                why = f"{other.name} is the call's form"  # type: ignore[union-attr]
                record_guard_call(
                    region, a.name, a.payload[0], a.guard_call, "another form", why
                )
    gate = config.triton.schedule_tree_arbiter_gate
    # the audit sample: a sure decision measured anyway (cost.audit_sample), the
    # ledger's labels where the model is confident; metadata beside the unsure
    # terms (record mode and the gate "always" measure everything regardless)
    audit = (
        gate == "unsure"
        and not unsure
        and config.triton.schedule_tree_arbiter_mode != "record"
        and cost.audit_sample(_sequence_key(alts[0].launches, device))
    )
    sure = (
        gate == "unsure"
        and not unsure
        and not audit
        and config.triton.schedule_tree_arbiter_mode != "record"
    )
    if sure and len(alts) > 1:
        # the gate: a decision the model is sure of is the model's; the
        # arbiter measures only where cost.unsure names a flipping term
        record_disposition(
            "model",
            model.name if model else "inductor",
            "the model is sure",
            verdicts={a.name: a.verdict for a in alts[1:]},
        )
    if sure and required is None:
        if model is None:
            return None, Decline(
                f"model (sure): declined; estimate: {text}; {'; '.join(whys)}", "policy"
            )
        chosen = model
        arb_why = f"model (sure): {model.name}"
    else:
        if sure:
            alts = alts[
                :1
            ]  # the model's sure declines stand; the required form is timed
        # one finalist unless the model is very unsure; then its top
        # schedule_tree_arbiter_unsure_finalists (parked at 1 until the
        # feedback shows hint-time shape decisions wrong)
        sides_bytes = (
            cost.base_bytes(base, cost.device_constants(device))[0] if base else 0.0
        )
        k = config.triton.schedule_tree_arbiter_unsure_finalists
        keep = 1 + (k if very_unsure(unsure, alts, sides_bytes) else 1)
        if _record_all():
            keep = len(alts)  # the candidate dataset: no shortlist
        if len(alts) > keep:
            out = ", ".join(a.name for a in alts[keep:])
            whys.append(f"shortlisted out: {out}")
            for a in alts[keep:]:
                record_disposition(
                    "shortlisted out",
                    a.name,
                    f"kept {keep - 1} finalist(s)",
                    verdict=a.verdict,
                    predicted=a.predicted,
                )
            alts = alts[:keep]
        if required is not None and required not in alts:
            alts.append(required)
            unsure = unsure + required.guard_call.get("unsure", [])  # type: ignore[union-attr]
        reason = (
            "fusion decision"
            + (f", unsure of {', '.join(unsure)}" if unsure else "")
            + (", audit sample" if audit else "")
        )
        st = _arbiter_state()
        st["disposition"] = None
        t_arb = time.time()
        arb = arbitrate(
            scheduler,
            alts,
            reason,
            device,
            unsure,
            family=family,
            audit=audit,
            region=region,
        )
        record = config.triton.schedule_tree_arbiter_mode == "record"
        taken = model if record else arb.chosen
        for a in alts[1:]:
            if a.guard_call is not None:
                code, arms = _guard_arms(arb, a, alts[0], sides)
                kept = taken is None or taken.payload is None
                applied = "sides" if kept else "fused" if a is taken else "other"
                arms["wall_s"] = round(time.time() - t_arb, 3)
                record_guard_call(
                    region,
                    a.name,
                    a.payload[0],
                    a.guard_call,
                    code,
                    arb.why,
                    applied,
                    **arms,
                )
        if record:
            # record-only: timed and logged, the decision the model's own
            if model is None:
                return None, Decline(
                    f"{arb.why}; model: declined; estimate: {text}; {'; '.join(whys)}",
                    "policy",
                )
            chosen, arb_why = model, f"{arb.why}; model: {model.name}"
        else:
            if arb.chosen is not None and arb.chosen.payload is None:
                # Inductor's kernels won by measurement: they run the configs
                # they were measured at, frozen by node set for their codegen
                _freeze_sides(sides, arb.timings.get(arb.chosen.name))
            if arb.chosen is None or arb.chosen.payload is None:
                # an inconclusive arbitration (the budget spent, an unstable
                # baseline, a replay the harness could not capture, the default
                # failed) keeps Inductor's kernels, the disposition logged: a
                # routed decision is one the model's error does not support, so
                # it is not taken unmeasured (the coordinator, Dec 5; to revisit
                # once the calibration and the candidate dataset exist)
                return None, Decline(
                    f"{arb.why}; estimate: {text}; {'; '.join(whys)}", "policy"
                )
            chosen, arb_why = arb.chosen, arb.why
    form, cand, rz, plan = chosen.payload
    timing = arb.timings.get(chosen.name) if "arb" in locals() else None
    frozen = frozen_of(timing, chosen.launches)
    if form == "node":
        plan, why, _ = _take_node_form(
            scheduler,
            snodes,
            cand,
            rz,
            base,
            renames,
            pending,
            gate=False,  # type: ignore[arg-type]
            frozen=frozen,
        )
        if plan is None:
            raise AssertionError(f"arbiter: {cand} node form does not re-plan: {why}")
        plan.estimate = f"{arb_why}; {text}; {plan.estimate}"
    else:
        # the alternative's own decision, where the screen priced another form
        own = f"; {plan.estimate}" if plan.estimate else ""
        if frozen is not None:
            # the wrapper form re-made as a codegen emission with its frozen config
            remade, why = plan_or_decline(
                scheduler,
                snodes,
                cand.split,
                cand.grid_reduced,
                renames=renames,
                chunked=cand.chunked,
                realized=rz,
                frozen=frozen,
                partition=cand.partition,
                window=True,
            )
            if remade is not None:
                plan = remade
        plan.estimate = f"{arb_why}; {text}{own}"
    _pin_check(chosen, plan, frozen)
    return plan, ""


def _freeze_sides(sides: Sides, timing: Timing | None) -> None:
    """Inductor's kernels, the arbiter's default, won: each side node's
    kernel is frozen at the config it was measured at, by node set
    (V.graph.frozen_node_configs, read by SIMDScheduling.codegen_node_schedule
    and by the tree's parity emission), so both sides of a decision run
    the measured identity. One launch per side node (an incumbent plan's
    node is one launch too), so the kernels align with the nodes."""
    if timing is None or len(timing.kernels) != len(sides.nodes):
        return
    table = getattr(V.graph, "frozen_node_configs", None)
    if table is None:
        return
    launches = sides.launches()
    if len(launches) != len(sides.nodes):
        return
    for i, node in enumerate(sides.nodes):
        if isinstance(node, FusedMixOrderReductions):
            continue  # the planner's emission of the pair tunes its own chunk
        frozen = frozen_of(timing, launches, i)
        if frozen is not None:
            table[frozenset(n.get_name() for n in node.get_nodes())] = frozen


def frozen_for_nodes(snodes: list[BaseSchedulerNode]) -> FrozenConfig | None:
    table = getattr(V.graph, "frozen_node_configs", None) or {}
    return table.get(frozenset(s.get_name() for s in snodes))


def _pin_check(chosen: Alternative, plan: Plan, frozen: FrozenConfig | None) -> None:
    """The measured kernel against the one that will run: the codegen
    emission's function text must be the measured launch's (then the
    frozen config is the measured identity); a miss (in-place reuse the
    planning emission did not take, another emission) is recorded as the
    feedback's `pin_hit` and logged, never raised."""
    if not chosen.launches or plan.emitter is None:
        return
    measured = kernel_text(chosen.launches[0].src)
    final = kernel_text(plan.src)
    hit = measured == final
    record_disposition(
        "codegen",
        chosen.name,
        "pin hit: the codegen emission is the measured kernel"
        if hit
        else "pin miss: the codegen emission differs from the measured kernel",
        pin_hit=hit,
        frozen=frozen and frozen.config,
    )
    if not hit:
        log.debug(
            "schedule_tree: arbiter: %s: the codegen emission differs from the measured kernel",
            chosen.name,
        )


def _lower_candidates(
    scheduler: Scheduler,
    snodes: list[BaseSchedulerNode],
    renames: dict[str, str],
    realized: list[tuple[Candidate, Realized]],
    scored: list[Scored],
    unsplit: bool,
) -> dict[int, LoweredRecord]:
    """ST_RECORD_LOWERED=1: every realized candidate of a fuse_candidates
    call lowered as the take path lowers one (the wrapper form, at the chunk
    select scored it at), after the decision is made. The records by the
    candidate's id, for the take to mark its own."""
    chosen = {id(sc.realized_as): sc.cand for sc in scored}
    names = [s.get_name() for s in snodes]
    recs: dict[int, LoweredRecord] = {}
    for cand, rz in realized:
        c = chosen.get(id(cand), cand)
        took = id(cand) in chosen
        at_chunk = str(c) if took else ""
        rec = LoweredRecord(names, "candidate", str(cand), at_chunk, unsplit, took)
        recs[id(cand)] = rec
        lowered_log.append(rec)
        try:
            if (gap := unconfigured(rz.real)) is not None:
                rec.why = f"unconfigured: {gap}"
                continue
            at = rz
            if c.chunk != cand.chunk:
                again, why = realize_or_decline(scheduler, snodes, c)
                if again is None:
                    rec.why = str(why)
                    continue
                at = again
            plan, why = plan_or_decline(
                scheduler,
                snodes,
                c.split,
                c.grid_reduced,
                renames=renames,
                chunked=c.chunked,
                realized=at,
                partition=c.partition,
                window=True,
            )
            if plan is None:
                rec.why = str(why)
                continue
            kc = cost.kernel_cost(str(c), at.kernel, at.real, scheduler)
            if c.kind == "grid_reduce" and c.chunk and kc.rows:
                kc = kc.with_chunk(c.chunk)
            rec.lowered(plan, at.real, kc)
        except Exception as e:
            rec.why = f"record: {type(e).__name__}: {e}"
    return recs


def _lower_side(
    scheduler: Scheduler, node: BaseSchedulerNode, cache: dict[Any, Any]
) -> None:
    """ST_RECORD_LOWERED=1: a node as stock emits it alone, once per node:
    the tree's lowering of it (_program_alone) at the cost's config."""
    key = ("lowered", id(node))
    if key in cache or isinstance(node, ScheduleTreeFusedNode):
        return
    cache[key] = True
    names = [s.get_name() for s in node.get_nodes()]
    rec = LoweredRecord(names, "side", node.get_name())
    lowered_log.append(rec)
    try:
        kc, why = _cost_alone(scheduler, node, cache)
        _program_alone(scheduler, node, cache)
        plan = cache.get(("plan", id(node)))
        if kc is None or plan is None:
            rec.why = str(why) or "no program alone"
            return
        rec.lowered(plan, cache[("real", id(node))], kc)
    except Exception as e:
        rec.why = f"record: {type(e).__name__}: {e}"


def _record_stock_prices(
    scheduler: Scheduler, nodes: list[BaseSchedulerNode], cache: dict[Any, Any]
) -> None:
    """ST_RECORD_STOCK_PRICE=1: a StockPriceRecord per kernel the post-pass
    left to Inductor, a decline and an error here included."""
    for n in nodes:
        if isinstance(n, ScheduleTreeFusedNode):
            continue
        # the names of the kernel's Source Nodes comment (get_kernel_metadata)
        origins = aggregate_origins(list(n.get_nodes()))
        fx = [o for o in origins if o.op == "call_function"]
        named = [o.meta["from_node"][0].name for o in fx if "from_node" in o.meta]
        rest = [o for o in fx if "from_node" not in o.meta]
        back = [o.name for o in rest if o.meta.get("partitioner_tag") == "is_backward"]
        names = [s.get_name() for s in n.get_nodes()]
        sources = sorted(OrderedSet(named + back))
        rec = StockPriceRecord(names, sources, earlier=id(n) in cache)
        stock_price_log.append(rec)
        try:
            why = _ineligible(scheduler, n)
            if why is not None:
                rec.why = f"post-pass: {why}"
                continue
            kr = cache.get(("kr", id(n)))
            if kr is None:
                rz, why = realize_candidate(scheduler, _members(n))
                if rz is None:
                    rec.why = str(why)
                    continue
                rz.real.alone = True
                kr = (rz.kernel, rz.real)
            costs = cost.kernel_costs(n.get_name(), kr[0], kr[1], scheduler)
            dev = cost.device_constants(n.get_device() or torch.device("cpu"))
            pick = min(cost.launched(costs, dev), key=lambda k: cost.time_bytes(k, dev))
            rec.configs = [dict(k.config) for k in costs]
            rec.cells = [cost.price(k, dev) for k in costs]
            rec.picked = next(i for i, k in enumerate(costs) if k is pick)
            rec.base = dataclasses.asdict(costs[0])
        except Exception as e:
            rec.why = f"record: {type(e).__name__}: {e}"


def fuse_candidates(
    scheduler: Scheduler,
    snodes: list[BaseSchedulerNode],
    base: list[KernelCost],
    renames: dict[str, str],
    pending: dict[BaseSchedulerNode, SchedulerNode] | None = None,
    side_programs: Callable[[], list[Program | None]] | None = None,
    sides: Sides | None = None,
    base_sources: list[tuple[str, Any, Any]] | None = None,
    stock_chunk: int | None = None,
    scan: ScanRecord | None = None,
    floor: float | None = None,
    finish: str | None = None,
    interim: str | None = None,
    own_realizer: bool = False,
) -> tuple[Plan | None, str]:
    """propose -> realize each candidate -> select -> lower the best that
    lowers (and, lowered, still passes with the issue term). The decline
    carries every candidate's reason or the estimate. `pending` (a
    lowering-split member -> its finalize) lets a grid-reduce take be the
    node form (`_take_node_form`); the wrapper form otherwise. With `sides`
    (Inductor's kernels for the pair) under the arbiter, the measurement
    decides among every candidate that plans (`_arbitrated`). `floor`: the
    net saving at which the as-is attempt planned over the same nodes; a
    candidate priced under it is dropped. `finish`: `select`'s. `interim`
    (Inductor's mix-order pass is on; goes with the default's flip): a
    grid-reduce take is `_take_node_form`'s node form as before; "first"
    offers `_node_finish` once no candidate planned in any form, "only"
    never (an as-is plan may still stand for the pair). `own_realizer`: every
    candidate's (Candidate.own_realizer)."""
    if scan is not None:
        scan.proposed += 1
    members = [Member.from_scheduler_node(s, window=True) for s in snodes]
    for m in members:
        if m.bad:
            return None, Decline(f"{m.name}: {m.bad}")
    if not config.triton.schedule_tree_rotated_frame:
        written = OrderedSet(b for m in members for b in m.write_bufs)
        rolled = [m.name for m in members if m.rotated_reads(written - m.write_bufs)]
        if rolled:
            why = f"rotated reads {rolled}: schedule_tree_rotated_frame is off"
            record_disposition("skipped", "+".join(rolled), why)
    device = snodes[0].get_device()
    if device is None:
        raise AssertionError(f"{snodes[0].get_name()}: no device")
    realized: list[tuple[Candidate, Realized]] = []
    whys: list[str] = []
    # a move's cut of the members first (the peel: a looped piecewise row cut
    # so its largest piece is one tile, which then shares its domain with a
    # pointwise member over the row), then the members whole; the decision
    # ranks the candidates of both
    proposals: list[tuple[dict[str, dict[Any, Partition]] | None, list[Member]]] = []
    proposed = PARTITION_PROPOSER(snodes) if PARTITION_PROPOSER else {}
    if proposed:
        cut = [
            Member.from_scheduler_node(s, proposed.get(s.get_name()), window=True)
            for s in snodes
        ]
        bad = [f"{m.name}: {m.bad}" for m in cut if m.bad]
        if bad:
            whys.append(f"cut {proposed}: {'; '.join(bad)}")
        else:
            proposals.append((proposed, cut))
    proposals.append((None, members))
    arbiter_on = config.triton.schedule_tree_arbiter and sides is not None
    for part, ms in proposals:
        marks = dict(partition=part, own_realizer=own_realizer)
        cands = [dataclasses.replace(c, **marks) for c in propose(ms)]
        while cands:
            cand = cands.pop(0)
            rz, why = realize_or_decline(scheduler, snodes, cand)
            if rz is None:
                if cand.x_kept and kind_of(why) != "internal":
                    continue  # the default form keeps x itself: no second form
                whys.append(f"{cand}: {why}")
                if kind_of(why) == "internal":
                    return None, Decline("; ".join(whys), "internal")
                continue
            realized.append((cand, rz))
            # a plain fuse built persistent, one row a program: its x-kept form, last
            one_row = rz.real.inductor.persistent and rz.real.inductor.no_x_dim
            if cand.kind == "fuse" and not cand.x_kept and one_row:
                cands.append(dataclasses.replace(cand, x_kept=True))
    if not realized:
        return None, Decline("; ".join(whys), kind_of(whys and whys[0]))
    if scan is not None and any(unconfigured(rz.real) is None for _, rz in realized):
        scan.priced += 1
    scored, text = select(
        scheduler,
        base,
        realized,
        device,
        prune=not arbiter_on,
        base_sources=base_sources,
        pending=pending,
        realize=lambda c: realize_or_decline(scheduler, snodes, c)[0],
        stock_chunk=stock_chunk,
        finish=finish,
    )
    recs: dict[int, LoweredRecord] = {}
    if _record_lowered(scan) and not arbiter_on:
        recs = _lower_candidates(
            scheduler, snodes, renames, realized, scored, bool(pending)
        )
    if not scored:
        kind = "illegal" if kind_of(text) == "illegal" else "policy"
        return None, Decline(f"estimate: {text}; {'; '.join(whys)}", kind)
    _arbiter_state()["passing"] += len(scored)
    if arbiter_on:
        return _arbitrated(
            scheduler,
            snodes,
            base,
            renames,
            pending,
            sides,
            scored,
            text,
            whys,
            device,  # type: ignore[arg-type]
        )
    names = [s.get_name() for s in snodes]

    def drop(cand: Candidate, priced: str, form: str, step: str, why: Any) -> None:
        # a candidate the decision said yes to (in the `priced` form) and a
        # later step dropped (working on `form`): its own record with the text
        # uncut. The pair's one "declined" line joins every candidate's why
        # and is cut, so only the first survived there. A refused node form
        # leaves the wrapper form to try, so it does not end the candidate,
        # and neither does a step that leaves its node finish to try
        more: dict[str, Any] = {"step": step, "form": form, "priced": priced}
        waits = any(c is cand for c, *_ in later)
        more.update(ended=step != "node form" and not waits, why_kind=kind_of(why))
        more.update(text=str(why), members=names)
        record_disposition("dropped", str(cand), str(why), bases=len(base), **more)

    def wrapper_form(
        cand: Candidate, rz: Realized, form: str, rechunked: bool
    ) -> tuple[Plan | None, str, Any]:
        # a candidate the decision passed, in the wrapper form: its plan, or
        # the step that dropped it and why
        estimate = text
        if rechunked or form == "mo2":
            # the chunk was priced on another chunk's kernel, or at the node
            # form's price: the wrapper form realized at the chunk must
            # itself pass (its blocks, tile and amplification, its finalizes),
            # and that decision is the one recorded
            kc = cost.kernel_cost(str(cand), rz.kernel, rz.real, scheduler)
            d = cost.fusion_decision(base, kc, cost.device_constants(device))
            if not d.profitable and os.environ.get("ST_FUSION_DECISION_BYPASS") != "1":
                at = "wrapper form" if form == "mo2" else "realized"
                return None, f"{at} price", Decline(d.text, "policy")
            estimate = f"{text}; wrapper form: {d.text}"
        plan, why = plan_or_decline(
            scheduler,
            snodes,
            cand.split,
            cand.grid_reduced,
            renames=renames,
            chunked=cand.chunked,
            realized=rz,
            partition=cand.partition,
            window=True,
        )
        if plan is None:
            return None, "lowering", why
        d = _issue_decision(scheduler, base, cand, rz, plan, side_programs, device)
        if d is not None:
            return None, "lowered price", Decline(d.text, "policy")
        plan.estimate = estimate
        return plan, "", ""

    later: list[tuple[Candidate, Candidate, Realized, float]] = []
    for at_scored, (cand, realized_as, rz, rank, (form, why)) in enumerate(scored):
        priced = "node" if form == "mo2" else "wrapper"
        if floor is not None and -rank < floor:
            under = f"net saving {-rank / 2**20:.1f} MB, under the as-is attempt's {floor / 2**20:.1f} MB"
            whys.append(f"{cand}: {under}")
            drop(cand, priced, priced, "attempts", Decline(under, "policy"))
            continue
        rechunked = cand.chunk != realized_as.chunk
        if rechunked:
            rz, miss = realize_or_decline(scheduler, snodes, cand)
            if rz is None:
                whys.append(f"{cand}: {miss}")
                drop(cand, priced, priced, "realize at the chunk", miss)
                continue
        if form == "mo2":
            args = (scheduler, snodes, cand, rz, base, renames, pending)
            if interim is None:
                plan, why = _node_finish(*args)  # type: ignore[arg-type]
            else:
                plan, why, _ = _take_node_form(*args)  # type: ignore[arg-type]
            if plan is not None:
                plan.estimate, plan.net = f"{text}; {plan.estimate}", -rank
                if recs:
                    recs[id(realized_as)].take(plan)
                return plan, ""
            if interim == "first":
                later.append((cand, realized_as, rz, rank))
        if why:
            whys.append(f"{cand}: {why if form == 'mo2' else f'node form: {why}'}")
            drop(cand, priced, "node", "node form", why)
        if finish == "node":
            continue  # the wrapper finish is the round's other pricing
        plan, step, why = wrapper_form(cand, rz, form, rechunked)
        if plan is None:
            at = "" if step == "lowering" else f" {step.removesuffix(' price')}"
            whys.append(f"{cand}{at}: {why}")
            drop(cand, priced, "wrapper", step, why)
            continue
        _register_census(scheduler, snodes, base, cand, rz, plan, device)
        if recs:
            recs[id(realized_as)].take(plan)
        if whys:
            log.debug("schedule_tree: %s taken; declined: %s", cand, "; ".join(whys))
        if os.environ.get("ST_RUNNER_UP_TEXT"):  # PROBE ONLY
            # the forms the decision ranked behind the taken one, through the
            # same steps; none of them recomputes a member's reads (the node
            # form's re-split does, and a runner-up never enters it)
            texts = [plan.src]
            for c, priced_as, r, _, (f, _) in scored[at_scored + 1 :]:
                moved = c.chunk != priced_as.chunk
                at_chunk = realize_or_decline(scheduler, snodes, c)[0] if moved else r
                if at_chunk is None:
                    continue
                other = wrapper_form(c, at_chunk, f, moved)[0]
                if other is not None and other.src not in texts:
                    texts.append(other.src)
                    plan.runners_up.append(other)
        plan.net = -rank
        return plan, ""
    while later:
        cand, realized_as, rz, rank = later.pop(0)
        plan, why = _node_finish(scheduler, snodes, cand, rz, base, renames, pending)  # type: ignore[arg-type]
        if plan is None:
            whys.append(f"{cand}: {why}")
            drop(cand, "node", "node", "node finish", why)
            continue
        plan.estimate, plan.net = f"{text}; {plan.estimate}", -rank
        if recs:
            recs[id(realized_as)].take(plan)
        return plan, ""
    return None, Decline("; ".join(whys), kind_of(whys and whys[0]))


def _dep_bytes(node: BaseSchedulerNode) -> tuple[dict[str, int], dict[str, int]]:
    """buffer -> bytes for a node's reads and its writes (hints)."""
    sv = V.graph.sizevars

    def size(name: str) -> int:
        try:
            return (
                sv.optimization_hint(V.graph.get_numel(name))
                * V.graph.get_dtype(name).itemsize
            )
        except KeyError:
            return 0

    reads = {d.name: size(d.name) for d in node.read_writes.reads}
    writes = {d.name: size(d.name) for d in node.read_writes.writes}
    return reads, writes


def _fold_offsets(line: str) -> str:
    """An index expression's top-level constant term reduced modulo 128
    elements: a tower's slice of a shared buffer differs from the next
    tower's by its offset alone (oba_optout 003: 176 pairs of one shape,
    keyed apart by `+ 512` against `+ 1024`), and the decision reads an
    offset only through its alignment, which 128 elements preserve for
    every element size up to 128 bytes. Constants under a function
    (ModularIndexing's modulus, a FloorDiv's divisor) are sizes and stay."""
    name, _, rhs = line.partition(" = ")
    if not rhs:
        return line
    terms, depth, start = [], 0, 0
    for i, ch in enumerate(rhs):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and rhs.startswith(" + ", i):
            terms.append(rhs[start:i])
            start = i + 3
    terms.append(rhs[start:])
    folded = [str(int(t) % 128) if t.strip().isdigit() else t for t in terms]
    return f"{name} = {' + '.join(folded)}"


def _pair_key(
    scheduler: Scheduler,
    a: BaseSchedulerNode,
    b: BaseSchedulerNode,
    pending: list[tuple[BaseSchedulerNode, SchedulerNode]],
    cache: dict[Any, Any],
) -> tuple[Any, ...] | None:
    """The structure of a pair, independent of its buffer names: what the
    planner's decision is a function of. Per node, its members' bodies
    (LoopBody.debug_str: ranges, index expressions, ops) with every buffer
    renamed in order of first appearance, the reduction type, the group and
    the mutation renames; per buffer, its dtype, whether it is a graph
    output and whether a node outside the pair reads it (kernel_cost's
    intermediate rule); the pending finalizes the unsplit attempt would
    absorb, likewise. None when the pair is not keyed: a tree-fused side
    (costed by its plan), a random draw (lower.inductor_draws_4x reads
    Inductor's groups), a template or an opaque body. Pairs with one key
    decide alike (TODO.md 5): the internal corpus repeats a tower's pair
    hundreds of times per graph, each re-planned to the same decline."""
    sides = [a, b] + [f for _, f in pending]
    unkeyed = (ScheduleTreeFusedNode, FusedMixOrderReductions)
    if any(isinstance(n, unkeyed) for n in sides):
        return None
    snodes = [s for n in sides for s in _members(n)]
    bodies = []
    for s in snodes:
        body = getattr(s, "_body", None)
        if body is None or body.has_op("load_seed"):
            return None
        # a node sits in every pair of its window: its text once per body
        text_key = ("body_text", id(body))
        if text_key not in cache:
            cache[text_key] = body.debug_str()
        bodies.append(cache[text_key])
    text = "\n".join(
        _fold_offsets(line) if line.startswith("index") else line
        for body in bodies
        for line in body.split("\n")
    )
    names: list[str] = []
    for s in snodes:
        for d in list(s.read_writes.reads) + list(s.read_writes.writes):
            if d.name not in names:
                names.append(d.name)
        for out in s.get_outputs():
            if out.get_name() not in names:
                names.append(out.get_name())
    names.sort(key=lambda n: (text.find(n) if n in text else len(text), n))
    rename = {n: f"b{i}" for i, n in enumerate(names)}
    canon = (
        re.sub(
            r"\b("
            + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
            + r")\b",
            lambda m: rename[m.group(1)],
            text,
        )
        if names
        else text
    )
    outputs = OrderedSet(V.graph.get_output_names())
    pair_names = OrderedSet(s.get_name() for s in snodes)
    bufs = []
    for n in names:
        sb = scheduler.name_to_buf.get(n)
        dtype = None
        try:
            dtype = V.graph.get_dtype(n)
        except Exception:  # an input or a removed buffer: no dtype to key
            dtype = None
        outside = (
            any(not u.is_weak and u.node.get_name() not in pair_names for u in sb.users)
            if sb is not None
            else None
        )
        bufs.append((rename[n], str(dtype), n in outputs, outside))
    nodes = tuple(
        (
            type(s).__name__,
            str(s.node.get_reduction_type()) if s.is_reduction() else None,
            tuple(str(g) for g in s.group[1])
            if isinstance(s.group, tuple)
            else str(s.group),
            tuple(
                sorted(
                    (rename.get(k, k), rename.get(v, v))
                    for k, v in dict(getattr(s, "mutation_renames", {})).items()
                )
            ),
        )
        for s in snodes
    )
    split = tuple(len(_members(n)) for n in sides)
    # how Inductor's kernels feed a finalize's readers is not in the bodies
    outs = [f.get_outputs()[0].get_name() for _, f in pending]
    narrow = tuple(precision.cut(scheduler, [out]) is not None for out in outs)
    return (canon, tuple(bufs), nodes, split, str(a.get_device()), narrow)


def try_fuse(
    scheduler: Scheduler,
    a: BaseSchedulerNode,
    b: BaseSchedulerNode,
    cache: dict[Any, Any],
    finalizes: dict[BaseSchedulerNode, SchedulerNode] | None = None,
    scan: ScanRecord | None = None,
) -> tuple[Plan, list[SchedulerNode]] | None:
    """Plan a + b against the estimate of a and b as they are. Members that
    lowering split are first tried as their original unsplit reductions
    (their finalizes absorbed, the move re-splitting them); if that fails
    they are restored and tried as-is. A split partial never fuses with its
    own finalize."""
    members = _members(a) + _members(b)
    absorbed = _absorbed(a) + _absorbed(b)
    finalizes = finalizes or {}
    member_names = OrderedSet(s.get_name() for s in members)
    # the wrapper writes an absorbed finalize's output after the kernel: a
    # member downstream of one would read it inside the kernel
    taken = OrderedSet(f.get_name() for f in absorbed)
    for m in members:
        if reads := taken & m.ancestors:
            why = f"{m.get_name()} reads absorbed finalize {', '.join(sorted(reads))}"
            log.debug(
                "schedule_tree: %s + %s rejected: %s", a.get_name(), b.get_name(), why
            )
            cache["last_why"] = why
            return None
    pending: list[tuple[BaseSchedulerNode, SchedulerNode]] = []
    for s in members:
        f = finalizes.get(s)
        if f is None or f in absorbed:
            continue
        if f.get_name() in member_names:
            cache["last_why"] = "finalize"
            return None
        container = scheduler.name_to_fused_node.get(f.get_name())
        if type(container) not in (SchedulerNode, FusedSchedulerNode):
            continue
        if any(f.get_name() in m.ancestors for m in members):
            cache["last_why"] = "finalize"
            return None
        pending.append((s, f))
    # Inductor's mix-order kernel sums its split columns in the wrapper: a
    # take that left one split would make that sum a kernel nothing priced
    unsplit = [s for s, _ in pending]
    for s in _stock_pair_members(a, b):
        if MixOrderReduction.is_split_reduction(s) and s not in unsplit:
            cache["last_why"] = f"mix-order node: {s.get_name()} stays split"
            return None
    # a pair whose saving bound (shared reads, intermediates, launches of
    # tiny sides) cannot reach the margin is not realized at all
    dev = cost.device_constants(a.get_device() or torch.device("cpu"))
    bound, smaller = cost.saving_bound(*_dep_bytes(a), *_dep_bytes(b), dev)
    if bound < (cost.MARGIN - 1) * smaller:
        why = f"saving bound {bound / 2**20:.1f} MB below the margin"
        log.debug("schedule_tree: %s + %s: %s", a.get_name(), b.get_name(), why)
        cache["last_why"] = why
        return None
    # a pair of the structure of one already declined decides alike: its
    # decline is reused, with the first pair's reason (a taken plan is its
    # nodes' and is planned again)
    key = _pair_key(scheduler, a, b, pending, cache)
    memo = cache.setdefault("declined", {})
    if key is not None and key in memo:
        first, why = memo[key]
        log.debug(
            "schedule_tree: %s + %s rejected as %s was: %s",
            a.get_name(),
            b.get_name(),
            first,
            why,
        )
        cache["last_why"] = why
        if scan is not None:
            scan.reused[f"{a.get_name()} + {b.get_name()}"] = first
        return None
    result = _try_fuse(
        scheduler, a, b, cache, finalizes, members, absorbed, pending, scan
    )
    why = cache.get("last_why", "")
    # a decline that reads an access's absolute offset (a read past an
    # atom's extent, a negative offset) or how Inductor's kernels feed a
    # half edge is the pair's own, not its shape's
    if result is None and key is not None and not OWN_DECLINES.search(why):
        memo[key] = (f"{a.get_name()} + {b.get_name()}", why)
    return result


OWN_DECLINES = re.compile(f"past atom|negative offset|{precision.REASON}")


def _stock_pair_members(*nodes: BaseSchedulerNode) -> list[BaseSchedulerNode]:
    """The members of the sides that are Inductor's mix-order nodes."""
    stock = [n for n in nodes if isinstance(n, FusedMixOrderReductions)]
    return [s for n in stock for s in n.get_nodes()]


def _try_fuse(
    scheduler: Scheduler,
    a: BaseSchedulerNode,
    b: BaseSchedulerNode,
    cache: dict[Any, Any],
    finalizes: dict[BaseSchedulerNode, SchedulerNode],
    members: list[BaseSchedulerNode],
    absorbed: list[SchedulerNode],
    pending: list[tuple[BaseSchedulerNode, SchedulerNode]],
    scan: ScanRecord | None = None,
) -> tuple[Plan, list[SchedulerNode]] | None:
    # Inductor's choice, costed before any body changes: the two sides as
    # they are, then the finalizes the unsplit attempt would absorb
    base = [_cost_alone(scheduler, n, cache) for n in (a, b)]
    stock_chunk = stock_mix_order_chunk(a, b)
    # the finalizes of Inductor's mix-order node are sums in its wrapper,
    # not kernels of the base
    own = _stock_pair_members(a, b)
    # nor is the finalize of a pair that already chose the node finish: its
    # side is priced with it, and the pair has no as-is form left
    carriers = [n for n in (a, b) if isinstance(n, ScheduleTreeFusedNode)]
    chose = [s for n in carriers for s, _ in n.plan.node_finish]
    carried = [(s, f) for s, f in pending if s in chose]
    kernels = [f for s, f in pending if s not in own + chose]
    for f in kernels:
        c, why = _cost_alone(scheduler, f, cache)
        if c is not None:
            # a consumer Inductor fuses into the finalize (a bf16 dw's cast)
            # outlives the eager finalize as a kernel of its own
            out = f.get_outputs()[0].get_name()
            buf = scheduler.name_to_buf.get(out)
            users = [] if buf is None else [u for u in buf.users if not u.is_weak]
            consumed = any(
                isinstance(u.node, (SchedulerNode, FusedSchedulerNode)) for u in users
            )
            c = dataclasses.replace(c, epilogue=consumed)
        base.append((c, why))
    costs = [c for c, _ in base if c is not None]
    sources = [
        (n.get_name(), *cache[("kr", id(n))])
        for n in [a, b] + kernels
        if ("kr", id(n)) in cache
    ]
    if len(costs) < len(base):
        why = "; ".join(w for c, w in base if c is None)
        log.debug(
            "schedule_tree: %s + %s: no realization alone: %s",
            a.get_name(),
            b.get_name(),
            why,
        )
        cache["last_why"] = f"no realization alone: {why}"
        return None
    renames = {
        next(iter(f.read_writes.reads)).name: f.get_outputs()[0].get_name()
        for f in absorbed
    }

    def side_programs() -> list[tuple[Program | None, OrderedSet[str] | None]]:
        out = []
        for n in (a, b):
            prog = _program_alone(scheduler, n, cache)
            out.append((prog, _emitted_stores(cache.get(("plan", id(n))))))
        return out

    # a node that holds a re-cut the tree realized keeps the tree's realizer
    # when it grows: Inductor's node schedule refused the masked members
    keeps = any(n.plan.kernel.own_realizer for n in carriers)

    def as_is(
        costs: list[KernelCost], finish: str | None, own_realizer: bool = keeps
    ) -> tuple[Plan | None, str]:
        # a pair that chose the node finish keeps the choice (its body is
        # the unsplit one since its take): the splits left as they are are
        # the other pairs'
        kept = dict(renames)
        for s, f in carried:
            kept[s.get_outputs()[0].get_name()] = f.get_outputs()[0].get_name()
        finalizes = _containers(scheduler, (f for _, f in carried))
        return fuse_candidates(
            scheduler,
            members,
            costs[:2],
            kept,
            dict(carried) or None,
            side_programs=side_programs,
            sides=Sides(scheduler, [a, b] + finalizes),
            base_sources=sources[:2],
            stock_chunk=stock_chunk,
            scan=scan,
            finish=finish,
            own_realizer=own_realizer,
        )

    forced = os.environ.get("ST_FUSION_DECISION_BYPASS") == "1"
    arbiter = config.triton.schedule_tree_arbiter

    def attempt(
        costs: list[KernelCost], finish: str | None
    ) -> tuple[Plan, list[SchedulerNode], list[Callable[[], None]]] | None:
        # the round at one pricing of its sides: the plan, the finalizes it
        # absorbs and the undo of the splits cancelled for it
        why = ""
        split: tuple[Plan | None, str] | None = None
        if pending:
            sides = Sides(
                scheduler, [a, b] + _containers(scheduler, (f for _, f in pending))
            )
            if arbiter:
                try:
                    sides.launches()  # Inductor's kernels, before the bodies change
                except NotImplementedError as e:
                    log.debug(
                        "schedule_tree: %s + %s: %s", a.get_name(), b.get_name(), e
                    )
                    cache["last_why"] = str(e)
                    return None
            # Inductor's kernels for the half edges, before the bodies change
            precision.warm(scheduler, [s for n in (a, b) for s in _members(n)])
            precision.warm(scheduler, [f for _, f in pending])
            # no order between the two attempts. Where lowering's split may stay
            # (no member is Inductor's mix-order node) it is planned as it is
            # first, on the bodies untouched, and the unsplit attempt then takes
            # only at a net saving no lower: each net is against the kernels its
            # attempt replaces, so over the same nodes this compares the as-is
            # kernel with the finalizes it leaves against the unsplit kernel, and
            # a tie is unsplit's. The arbiter's measurement and the forced mode
            # keep unsplit first, and so does a finalize the as-is attempt would
            # leave to TritonKernel as a sum it adds in int1 (or_of_bool_sum)
            int1 = any(_adds_in_int1(f) for _, f in pending)
            stays = bool(kernels) and len(kernels) + len(carried) == len(pending)
            if stays and not (arbiter or forced or int1):
                split = as_is(costs, finish)
            floor = None if split is None or split[0] is None else split[0].net
            # Inductor's pass is on and no side carries a node finish: the
            # node form is `_take_node_form`'s as before, and the node finish
            # is offered only where no as-is plan stands or is still to try
            interim = None
            if config.triton.mix_order_reduction and not carried:
                last = floor is None and (split is not None or not stays)
                interim = "first" if last else "only"
            restores = [_cancel_split(s) for s, _ in pending]  # type: ignore[arg-type]
            trial = dict(renames)
            for s, f in pending:
                trial[s.get_outputs()[0].get_name()] = f.get_outputs()[0].get_name()
            plan, why = fuse_candidates(
                scheduler,
                members,
                costs,
                trial,
                dict(pending),
                side_programs,
                sides=sides,
                base_sources=sources,
                stock_chunk=stock_chunk,
                scan=scan,
                floor=floor,
                finish=finish,
                interim=interim,
            )
            if plan is not None:
                if floor is not None and plan.net is not None:
                    over = f"as-is attempt: net saving {floor / 2**20:.1f} MB, not above the unsplit attempt's {plan.net / 2**20:.1f} MB"
                    names = [m.get_name() for m in members]
                    more: dict[str, Any] = {
                        "step": "attempts",
                        "ended": True,
                        "bases": 2,
                    }
                    more.update(why_kind="policy", text=over, members=names)
                    record_disposition("dropped", "+".join(names), over, **more)
                # a node-form member's finalize stays a graph node, and the pair
                # is no longer a lowering split the next round would restore
                for s, _ in pending:
                    if s.get_name() in plan.node_finalized:
                        finalizes.pop(s, None)
                kept = plan.node_finalized | OrderedSet(
                    s.get_name() for s, _ in plan.node_finish
                )
                absorbs = absorbed + [f for s, f in pending if s.get_name() not in kept]
                return plan, absorbs, restores
            for r in restores:
                r()
            if not stays:
                # left split, the node's wrapper sums would become kernels (or
                # every pair chose the node finish: no split is left to keep)
                cache["last_why"] = f"unsplit: {why}"
                return None
            why = f"unsplit: {why}; split: "
        plan, why2 = split or as_is(costs, finish)
        if plan is None:
            log.debug(
                "schedule_tree: %s + %s rejected: %s%s",
                a.get_name(),
                b.get_name(),
                why,
                why2,
            )
            cache["last_why"] = f"{why}{why2}"
            return None
        # a pair the as-is plan did not node-finish again is the kernel's whole
        still = OrderedSet(s.get_name() for s, _ in plan.node_finish)
        return plan, absorbed + [f for s, f in carried if s.get_name() not in still], []

    def recut_at_take(plan: Plan) -> Plan:
        # the cut is decided here, at the take: a pair lowering masked over a
        # dynamic row count is re-cut to parts the dims prove full, and the take
        # is the plan over the re-cut bodies when that plans. A pair that chose the
        # node finish has no cut of lowering's left and is not asked; while a side
        # carries a node finish the other pairs keep lowering's cut, by name
        cuts = [(s, f, proven_recut(s, f)) for s, f in pending if s not in chose]  # type: ignore[arg-type]
        names = "+".join(m.get_name() for m in members)
        for s, _, cut in cuts:
            if isinstance(cut, str):
                record_disposition(
                    "recut", names, cut, applied=False, partial=s.get_name()
                )
        recuts = [(s, f, cut) for s, f, cut in cuts if isinstance(cut, tuple)]
        if recuts and (arbiter or carried):
            text = "the arbiter measured lowering's cut"
            text = text if arbiter else "a side carries the node finish"
            record_disposition("recut", names, text, applied=False)
            recuts = []
        if recuts:
            side_programs()  # the sides as lowered, before the bodies change
            undos = [resplit_lowering_pair(s, f, *cut[:2]) for s, f, cut in recuts]  # type: ignore[arg-type]
            # the cut changes, not the form: the realizer of the masked take stays
            recut, why3 = as_is(costs, None, keeps or plan.real.inductor.generalized)
            text = "; ".join(cut[2] for _, _, cut in recuts)
            if recut is None:
                for u in reversed(undos):
                    u()
                text = f"{text}: the re-cut bodies do not plan: {why3}"
            else:
                plan = recut
                # the finalizes are other kernels now: their prices go
                fs = [f for _, f, _ in recuts]
                for n in fs + _containers(scheduler, fs):
                    for key in [
                        k
                        for k in cache
                        if k == id(n) or (isinstance(k, tuple) and id(n) in k)
                    ]:
                        cache.pop(key)
            record_disposition("recut", names, text, applied=recut is not None)
        return plan

    if not carried or forced or arbiter:
        got = attempt(costs, None)
        if got is None:
            return None
        # nothing to restore: the as-is plan stands, on lowering's splits
        return (got[0] if got[2] else recut_at_take(got[0])), got[1]
    # a finish is a whole alternative for a kernel that carries the node
    # finish: the round is priced under each, its sides and its forms at that
    # finish, each on the bodies as they are. It is taken if either passes,
    # at the finish whose kernel after the round is the lower price (as the
    # next round prices it as a side), node on a tie; the cut is still made
    # once, at the end, for the finish the kernel ends with
    dev = cost.device_constants(a.get_device())  # type: ignore[arg-type]
    at_wrapper = list(costs)
    for i, n in enumerate((a, b)):
        if isinstance(n, ScheduleTreeFusedNode) and n.plan.node_finish:
            at_wrapper[i] = cost.kernel_cost(
                n.get_name(), *cache[("kr", id(n))], scheduler
            )
    passed = []
    whys = []
    for finish, priced in (("node", costs), ("wrapper", at_wrapper)):
        got = attempt(priced, finish)
        if got is None:
            whys.append(f"{finish} finish: {cache['last_why']}")
            continue
        for r in got[2]:
            r()
        kc = cost.kernel_cost(a.get_name(), got[0].kernel, got[0].real, scheduler)
        kc = kc.node_form() if got[0].node_finish else kc
        after = cost.time_bytes(kc, dev) + cost.held_bytes(kc, dev)[1]
        passed.append((after, finish, got))
    if not passed:
        cache["last_why"] = "; ".join(whys)
        return None
    after, finish, (plan, absorbs, restores) = min(passed, key=lambda t: t[0])
    if restores:
        for s, _ in pending:
            _cancel_split(s)  # type: ignore[arg-type]
    else:
        recut_at_take(plan)  # declined by name: a side carries the node finish
    others = [
        f"the {f} finish's {p / 2**20:.1f} MB" for p, f, _ in passed if f != finish
    ]
    against = "; ".join(others + whys)
    plan.estimate = f"{plan.estimate}; {finish} finish: the kernel after the round {after / 2**20:.1f} MB, against {against}"
    return plan, absorbs


def _without(
    scheduler: Scheduler, container: BaseSchedulerNode, absorbed: list[SchedulerNode]
) -> BaseSchedulerNode | None:
    """A container without the finalizes a take absorbs (None: nothing is
    left). The take's drop and the arbiter's sequence both come here, so
    the residual kernel that is timed is the one that ships."""
    rest = [s for s in container.get_nodes() if all(s is not f for f in absorbed)]
    if len(rest) == len(container.get_nodes()):
        return container
    if not rest:
        return None
    return rest[0] if len(rest) == 1 else FusedSchedulerNode(scheduler, rest)


def _drop_from_container(
    scheduler: Scheduler, nodes: list[BaseSchedulerNode], f: SchedulerNode
) -> list[BaseSchedulerNode]:
    """Remove an absorbed finalize from the schedule; whatever the regular
    fuser had fused it with stays, as a smaller node."""
    container = scheduler.name_to_fused_node[f.get_name()]
    i = nodes.index(container)
    node = _without(scheduler, container, [f])
    if node is None:
        return nodes[:i] + nodes[i + 1 :]
    for s in node.get_nodes():
        scheduler.name_to_fused_node[s.get_name()] = node
    scheduler.node_to_stream[node] = scheduler.get_node_stream(container)
    scheduler.node_to_mempool[node] = scheduler.node_to_mempool.get(container)
    return nodes[:i] + [node] + nodes[i + 1 :]


# scheduler id -> Inductor's fusion groups (name -> fused node) as they stood
# when the post-pass began, for the members' "Inductor's kernel" questions
inductor_groups: dict[int, dict[str, Any]] = {}


def _far_pairs(
    scheduler: Scheduler, nodes: list[BaseSchedulerNode]
) -> list[tuple[int, BaseSchedulerNode, BaseSchedulerNode]]:
    """The scheduler's own fusion candidates more than WINDOW apart, in its
    score order, each with its first node's position. Its can_fuse has
    declined every pair still unfused, so for this one enumeration it answers
    by device (its priority read asserts one device a pair) and by its
    distance rule (peak memory), and the scan's pair checks and price judge
    the pair. The mix-order arm of its score is off: that arm guards."""
    if len(nodes) <= WINDOW + 1:
        return []
    at = {id(n): i for i, n in enumerate(nodes)}

    def near_on_one_device(a: BaseSchedulerNode, b: BaseSchedulerNode, *_: Any) -> bool:
        same = a.get_device() == b.get_device()
        return same and not scheduler.are_long_distant_nodes(a, b)

    scheduler.can_fuse = near_on_one_device  # type: ignore[method-assign]
    try:
        with config.patch({"triton.mix_order_reduction": False}):
            pairs = scheduler.get_possible_fusions(nodes, False)
    finally:
        del scheduler.can_fuse
    return [(at[id(a)], a, b) for a, b in pairs if at[id(b)] - at[id(a)] > WINDOW]


def fuse_post_pass(
    scheduler: Scheduler, nodes: list[BaseSchedulerNode]
) -> list[BaseSchedulerNode]:
    # Inductor's own fusion groups, before the tree's replace them: what
    # Inductor's kernel for a member would have been (the random draw's
    # four-per-round rule reads it, lower.inductor_draws_4x)
    inductor_groups.setdefault(id(scheduler), dict(scheduler.name_to_fused_node))
    with shared_cmp_memo():
        return _fuse_post_pass(scheduler, nodes)


def _fuse_post_pass(
    scheduler: Scheduler, nodes: list[BaseSchedulerNode]
) -> list[BaseSchedulerNode]:
    cache: dict[Any, Any] = {}
    take_all = config.triton.schedule_tree_mode == "take_all"
    forced_finalize = _forced_finalize()
    nodes, ordered_columns = split_ordered_columns(scheduler, nodes)
    # what each node follows, before a plan recomputes any member's reads
    entry_deps = {
        s.get_name(): OrderedSet(d.name for d in s.unmet_dependencies)
        for n in nodes
        for s in n.get_nodes()
    }
    finalizes = {s: f for n in nodes for s in n.get_nodes() if (f := split_finalize(s))}
    # a pair declined in one scan is declined in the next while both nodes
    # are the same objects and their members' pending finalizes the same:
    # a taken fusion replaces its two nodes and leaves every other pair as
    # it was (TODO.md 5: the scan restarts after each fusion; ig_stories's
    # 9 fusions re-planned 230 pairs for 67 distinct ones)
    tried: OrderedSet[tuple[Any, ...]] = OrderedSet()

    def pair_id(a: BaseSchedulerNode, b: BaseSchedulerNode) -> tuple[Any, ...]:
        pending = tuple(
            f.get_name() for n in (a, b) for s in _members(n) if (f := finalizes.get(s))
        )
        return (id(a), id(b), pending)

    # a node the post-pass cannot plan (_ineligible) next to one it shares
    # data with is a pair never tried: said once per node, never silent. Every
    # such node is a "skipped" disposition with its type (Inductor's mix-order
    # node and a concat's nop node sat between kernels the post-pass then
    # never paired, and nothing recorded why). A Triton node it has no
    # spelling for is in the log and the shadow log too (B200
    # sum_36d65d977cea under dynamic shapes: an unbacked row count left the
    # static plan's fusion unplanned)
    noted: OrderedSet[int] = OrderedSet()

    def note_ineligible(n: BaseSchedulerNode, why: str, by: BaseSchedulerNode) -> None:
        if id(n) in noted:
            return
        noted.add(id(n))
        more = {"node_type": type(n).__name__, "partner": by.get_name()}
        record_disposition("skipped", n.get_name(), why, **more)
        # an extern kernel, template, nop or non-Triton node is not the
        # post-pass's to plan: only a Triton node it has no spelling for is
        foreign = why.startswith(("node type", "not a triton"))
        if foreign or why.endswith("not a ComputedBuffer"):
            return
        names = [s.get_name() for s in n.get_nodes()]
        log.debug("schedule_tree: %s is not planned by the post-pass: %s", names, why)
        record_shadow(
            lambda: ShadowRecord(names, "fallback", Decline(f"post-pass: {why}"))
        )

    # a pair that shares data and is not fused says why once, in the
    # arbiter's records: the debug log alone left nothing to count
    said: OrderedSet[tuple[int, int, str]] = OrderedSet()

    scan = None
    if config.triton.schedule_tree_shadow_log:
        scan = _scan_record(scheduler, nodes)
    skips: OrderedSet[tuple[str, str, str]] = OrderedSet()

    def skip(a: BaseSchedulerNode, b: BaseSchedulerNode, stage: str, why: str) -> None:
        key = (a.get_name(), b.get_name(), why)
        if scan is not None and key not in skips:
            skips.add(key)
            scan.skipped.append(SkippedRegion(list(key[:2]), stage, str(why)))

    def note_pair(
        a: BaseSchedulerNode, b: BaseSchedulerNode, why: str, stage: str
    ) -> None:
        if (id(a), id(b), why) not in said:
            said.add((id(a), id(b), why))
            record_disposition("declined", f"{a.get_name()} + {b.get_name()}", why)
        if stage:
            skip(a, b, stage, why)

    def ineligible(n: BaseSchedulerNode) -> str | None:
        if OPEN_STOCK_PAIR and isinstance(n, FusedMixOrderReductions):
            return _stock_pair_ineligible(scheduler, n)
        return _ineligible(scheduler, n)

    # Inductor's mix-order node -> each partner tried with it and the tree
    # forms of that pair the decision said yes to
    stock_pairs: dict[BaseSchedulerNode, list[tuple[str, int]]] = {}
    # the taken node forms' `Plan.finisher`, planned after the pairs
    finishers: list[tuple[list[SchedulerNode], str]] = []
    # the kernels whose node finishes are cut (`_cut_node_finish`): the
    # buffers are the graph's now, so no later pair re-plans one
    final: OrderedSet[int] = OrderedSet()
    st = _arbiter_state()

    Row = tuple[int, BaseSchedulerNode, str | None, list[BaseSchedulerNode], str]

    def rows() -> Iterator[Row]:
        for i, a in enumerate(nodes):
            why_a = ineligible(a)
            # the scan compares buffer names within WINDOW: the pairs a concat
            # realized in place hides from it are recorded here
            end = i + 1 + WINDOW
            nops = sum(
                isinstance(n, NopKernelSchedulerNode) for n in nodes[i + 1 : end]
            )
            for b in nodes[end : end + nops]:
                if _shares_data(a, b) or _alias_shared(scheduler, a, b):
                    note_pair(a, b, "window", "scan")
            yield i, a, why_a, nodes[i + 1 : end], "scan"
        # no pair within WINDOW fused: the scheduler's pairs beyond it
        for i, a, b in _far_pairs(scheduler, nodes):
            yield i, a, ineligible(a), [b], "far"

    fused_any = False
    changed = True
    while changed:
        changed = False
        # the finalizes of the node finishes not cut yet: the cut changes
        # their bodies, so a pair with one waits for it
        carriers = [n for n in nodes if isinstance(n, ScheduleTreeFusedNode)]
        carriers = [n for n in carriers if n.plan.node_finish and id(n) not in final]
        carried = OrderedSet(f for n in carriers for _, f in n.plan.node_finish)
        waits = False
        for i, a, why_a, partners, where in rows():
            for b in partners:
                if not _shares_data(a, b):
                    if _alias_shared(scheduler, a, b):
                        note_pair(a, b, "alias", where)
                    continue
                why_b = ineligible(b)
                if why_a:
                    note_ineligible(a, why_a, b)
                if why_b:
                    note_ineligible(b, why_b, a)
                if why_n := why_a or why_b:
                    bad = a if why_a else b
                    if not why_n.startswith(bad.get_name()):
                        why_n = f"{bad.get_name()}: {why_n}"
                    skip(a, b, "node", why_n)
                    continue
                # equal groups mean Inductor's own fusion had its turn on the
                # pair as one iteration. A lowering-split partial's group is
                # the split's (chunks x columns, rows per chunk): it can equal
                # the group of a node that walks none of its ranges (a row
                # reduction's (rows, columns)), a pair Inductor never had. So
                # can the group of partials Inductor fused with each other
                partials = [
                    (_members(p), o)
                    for p, o in ((a, b), (b, a))
                    if all(m in finalizes for m in _members(p))
                ]
                apart = any(
                    all(s._sizes != m._sizes for s in o.get_nodes() for m in ms)
                    for ms, o in partials
                )
                # nor did Inductor's fusion have its turn on a pair with its
                # mix-order node as one iteration
                stock = [n for n in (a, b) if isinstance(n, FusedMixOrderReductions)]
                # nor on a pair of reductions with an ordered member: it ended
                # on "reduction fusion does not preserve strict reduction
                # ordering" before the loops. The tree spells each member's
                # order in the fused kernel or declines by name (lower.sum_order,
                # Emitter.pair_tree, the realizers)
                strict = (
                    (a.has_strict_reduction() or b.has_strict_reduction())
                    and a.is_reduction()
                    and b.is_reduction()
                )
                if a.group == b.group and not (take_all or apart or stock or strict):
                    # nor did its turn reach the loops of a pair that shares
                    # only buffers both sides read and that its memory score
                    # puts at 0: it ended on "no shared data". The score reads
                    # hints; its mix-order arm is off, that arm guards
                    fed = a.get_buffer_names() & b.used_buffer_names()
                    fed = fed or b.get_buffer_names() & a.used_buffer_names()
                    if fed or scheduler.score_fusion_memory(
                        a, b, allow_mix_order_reduction=False
                    ):
                        note_pair(a, b, "group", where)
                        continue
                if a.get_device() != b.get_device():
                    note_pair(a, b, "device", where)
                    continue
                if scheduler.get_node_stream(a) != scheduler.get_node_stream(b):
                    note_pair(a, b, "stream", where)
                    continue
                if scheduler.node_to_mempool.get(a) != scheduler.node_to_mempool.get(b):
                    note_pair(a, b, "mempool", where)
                    continue
                absorbable = OrderedSet(
                    f.get_name() for s in _members(a) if (f := finalizes.get(s))
                )
                if scheduler.will_fusion_create_cycle(a, b):
                    note_pair(a, b, "cycle", where)
                    continue
                if _has_intermediate(scheduler, a, b, absorbable):
                    note_pair(a, b, "intermediate", where)
                    continue
                # a take stays at its first node's position until the final
                # sort, so a later node can be its ancestor: the same check, turned
                behind = OrderedSet(
                    f.get_name() for s in _members(b) if (f := finalizes.get(s))
                )
                if _has_intermediate(scheduler, b, a, behind):
                    note_pair(a, b, "intermediate", where)
                    continue
                if any(m in carried for n in (a, b) for m in n.get_nodes()):
                    waits = True
                    continue
                key = pair_id(a, b)
                if key in tried:
                    continue
                if id(a) in final or id(b) in final:
                    # said for a pair that waited on the cut: one declined
                    # before it keeps its reason
                    if not any(k[:2] == (id(a), id(b)) for k in said):
                        note_pair(a, b, "node finish: final", where)
                    continue
                marks = scan.marks() if scan is not None else (0, 0, 0)
                passed = st["passing"]
                result = try_fuse(scheduler, a, b, cache, finalizes, scan)
                why = cache.pop("last_why", "")
                passing = st["passing"] - passed
                for n in stock:
                    o = b if n is a else a
                    stock_pairs.setdefault(n, []).append((o.get_name(), passing))
                if _record_lowered(scan):
                    _lower_side(scheduler, a, cache)
                    _lower_side(scheduler, b, cache)
                if result is None:
                    tried.add(key)
                    stage = scan.unpriced(marks) if scan else ""
                    ms = _members(a) + _members(b)
                    if why == "finalize" and any(finalizes.get(s) in ms for s in ms):
                        stage = "own_finalize"
                    note_pair(a, b, why, stage)
                    continue
                if scan is not None:
                    scan.fused += 1
                plan, absorbed = result
                # the sides' facts from their own Programs, read by the shadow
                # record only (plan 3w): None for a side with no Program
                if config.triton.schedule_tree_shadow_log:
                    plan.interp_sides = [
                        f
                        for n in (a, b)
                        if (f := _facts_alone(scheduler, n, cache)) is not None
                    ]
                node3 = ScheduleTreeFusedNode(
                    scheduler, _members(a) + _members(b), absorbed, plan
                )
                log.debug(
                    "schedule_tree: fused %s + %s:\n%s\ndecision: %s",
                    a.get_name(),
                    b.get_name(),
                    plan.kernel.show(),
                    plan.estimate,
                )
                nodes = [n for n in nodes if n is not a and n is not b]
                for f in absorbed:
                    if f not in _absorbed(a) and f not in _absorbed(b):
                        nodes = _drop_from_container(scheduler, nodes, f)
                scheduler.name_to_fused_node.update(
                    {n.get_name(): node3 for n in node3.get_nodes()}
                )
                scheduler.node_to_stream[node3] = scheduler.get_node_stream(a)
                scheduler.node_to_mempool[node3] = scheduler.node_to_mempool.get(a)
                nodes.insert(i, node3)
                if plan.finisher is not None and not plan.node_finish:
                    finishers.append(plan.finisher)
                fused_any = changed = True
                break
            if changed:
                break
        if changed:
            continue
        # no pair left for any kernel: the node finishes chosen are cut, at
        # the parts their kernels ended with, and the pairs that waited
        # get their turn
        for n in carriers:
            _cut_node_finish(n)
            for s, _ in n.plan.node_finish:
                finalizes.pop(s, None)
            if n.plan.finisher is not None:
                finishers.append(n.plan.finisher)
            final.add(id(n))
        changed = waits
    for finalizes_of, price in finishers:
        made = _plan_finisher(scheduler, finalizes_of, price)
        if made is None:
            continue
        # the final sort places it
        ks, fplan = made
        ms = [s for k in ks for s in k.get_nodes()]
        node4 = ScheduleTreeFusedNode(scheduler, ms, [], fplan)
        log.debug("schedule_tree: finisher %s: %s", node4.get_name(), fplan.estimate)
        nodes = [n for n in nodes if all(n is not k for k in ks)]
        scheduler.name_to_fused_node.update({s.get_name(): node4 for s in ms})
        scheduler.node_to_stream[node4] = scheduler.get_node_stream(ks[0])
        scheduler.node_to_mempool[node4] = scheduler.node_to_mempool.get(ks[0])
        nodes.append(node4)
    widen_ordered_columns(nodes, ordered_columns, cache)
    # a mix-order node no pair replaced ships as Inductor made it
    for n, tries in stock_pairs.items():
        if n in nodes:
            why = f"passing tree forms: {sum(passing for _, passing in tries)}"
            more = {"node_type": type(n).__name__, "partners": [o for o, _ in tries]}
            record_disposition("baseline preserved", n.get_name(), why, **more)
    if fused_any:
        if forced_finalize == "node":
            nodes = _force_node_finalize(scheduler, nodes, entry_deps)
        nodes = sorted(nodes, key=lambda x: x.min_order)
        nodes = scheduler.topological_sort_schedule(nodes)
        _check_order(scheduler, nodes, entry_deps)
        scheduler.prune_redundant_deps(nodes)
    if scan is not None:
        scan.close()
    if _record_lowered(scan) and len(nodes) <= FAR_NODES:
        # the kernels no pair tried, a lone stock kernel among them
        for n in nodes:
            if _ineligible(scheduler, n) is None:
                _lower_side(scheduler, n, cache)
    stock_price = os.environ.get("ST_RECORD_STOCK_PRICE") == "1"
    if stock_price and config.triton.schedule_tree_mode == "additive":
        _record_stock_prices(scheduler, nodes, cache)
    return nodes


def _node_form_split(node: ScheduleTreeFusedNode) -> tuple[SchedulerNode, int] | str:
    """The member whose wrapper finalize ST_FORCE_FINALIZE=node rebuilds as a
    graph node and the parts its reduction is split into, or why the kernel
    has no such form yet. Covered: the split spelling of one plain reduction
    over one static range the chunk divides (the partial's loader has no
    tail), the member whole and not itself a lowering-split partial."""
    plan, kernel = node.plan, node.plan.kernel
    if kernel.chunked is not None:
        return "the chunked spelling (finalize_form chooses its node form)"
    if node.absorbed or plan.renames:
        return "the finalize of a lowering-split pair is absorbed"
    reduced = [m for m in kernel.members if m.grid_reduced]
    if len(reduced) != 1:
        return f"{len(reduced)} grid-reduced members"
    m = reduced[0]
    if kernel.held or kernel.refined or plan.partition or len(kernel.split) != 1:
        return f"not one split level alone (split {dict(kernel.split)})"
    (name, pos), chunk = next(iter(kernel.split.items()))
    if name != m.name or len(m.grid_reduced) != 1:
        return f"{m.name} is grid-reduced along {m.grid_reduced}, not a split's chunk level"
    s = next(n for n in node.members if n.get_name() == m.name)
    buf = s.node
    if (
        not isinstance(s, SchedulerNode)
        or not isinstance(buf, ir.ComputedBuffer)
        or not isinstance(buf.data, ir.Reduction)
        or buf._split_size is not None
        or len(s.get_outputs()) != 1
    ):
        return f"{m.name} is not one whole reduction"
    if any(isinstance(d, WeakDep) for d in s.read_writes.reads):
        return f"{m.name} has an ordering dependency the re-made body would drop"
    # the scheduler's split is of the flat reduction: the split var is all of it
    rows = V.graph.sizevars.simplify(sympy_product(buf.data.reduction_ranges))
    if len(m.reduce_vars) != 1 or rows != m.ranges[m.vars[pos]]:
        return f"{m.name} reduces {list(buf.data.reduction_ranges)}, not the split var alone"
    if not rows.is_Integer or int(rows) % int(chunk):
        return f"{rows} rows are not a static multiple of the chunk {chunk}"
    return s, int(rows) // int(chunk)


def _check_order(
    scheduler: Scheduler,
    nodes: list[BaseSchedulerNode],
    entry_deps: dict[str, OrderedSet[str]],
) -> None:
    """Legality of the order the post-pass ships, whatever made it wrong:
    every name a node reads (under its mutation renames) and every name it
    depended on when the pass began (before a plan recomputed any member's
    reads) is a graph input or has its writer in the schedule, no later than
    the node. Inside a tree kernel the wrapper writes an absorbed finalize's
    output after the launch, so a member is ahead of it. Conservative: an
    entry dependency that became redundant during the pass still counts.
    The takes are committed by now and their undo is gone, so a violation is
    an OrderError, which the planner-off retry lets through."""
    leaves = [
        (s, (i, any(s is f for f in _absorbed(n))))
        for i, n in enumerate(nodes)
        for s in n.get_nodes()
    ]
    at = {s.get_name(): here for s, here in leaves}
    bad = []
    for s, here in leaves:
        name = s.get_name()
        deps = OrderedSet(
            s.mutation_renames.get(d.name, d.name) for d in s.read_writes.reads
        )
        for dep in deps | OrderedSet(entry_deps.get(name, ())):
            if dep in scheduler.available_buffer_names:
                continue
            buf = scheduler.name_to_buf.get(dep)
            there = at.get(buf.defining_op_name()) if buf is not None else None
            if there is None:
                bad.append(f"{name} reads {dep}, which no node in the schedule writes")
            elif there > here:
                by = " by its wrapper finalize" if there[1] else ""
                bad.append(
                    f"{name} in kernel {here[0]} reads {dep}, written in kernel {there[0]}{by}"
                )
    if bad:
        why = "; ".join(bad)
        raise fallback.OrderError(
            f"schedule_tree: order: {why} (the test is conservative: a dependency that became redundant still counts)"
        )


def _force_node_finalize(
    scheduler: Scheduler,
    nodes: list[BaseSchedulerNode],
    entry_deps: dict[str, OrderedSet[str]],
) -> list[BaseSchedulerNode]:
    """ST_FORCE_FINALIZE=node, a probe switch: every kernel the post-pass
    took with a wrapper finalize is rebuilt in the node form, the
    grid-reduced member split in the scheduler into a partial the kernel
    keeps (a store to its own [parts] buffer) and the second stage, an
    ordinary graph node after the kernel. It runs once, after the plans are
    committed: no price, guard or decision reads the form, and there is no
    undo. A kernel the form does not cover keeps its wrapper finalize and
    says why in its plan record and in a disposition; one whose members no
    longer plan after the split stands unfused, by name."""
    out: list[BaseSchedulerNode] = []
    for node in nodes:
        if (
            not isinstance(node, ScheduleTreeFusedNode)
            or node.plan.node_finish
            or "wrapper" not in node.plan.kernel.finalize.values()
        ):
            out.append(node)
            continue
        names = "+".join(sorted(s.get_name() for s in node.members))
        found = _node_form_split(node)
        if isinstance(found, str):
            why = f"forced finalize node: {found}"
            node.plan.forced_finalize = {"asked": "node", "form": "wrapper", "why": why}
            record_disposition("declined", f"{names} node form", why)
            out.append(node)
            continue
        s, parts = found
        read = [
            scheduler.name_to_buf[d.name]
            for d in s.read_writes.reads
            if d.name in scheduler.name_to_buf
        ]
        pnode = split_reduction_in_scheduler(scheduler, s, parts)
        entry_deps[pnode.get_name()] = entry_deps[s.get_name()]
        # the partial reads what the member read; the member reads the partial
        for b in read:
            b.users = [
                NodeUser(pnode, u.can_inplace, u.is_weak) if u.node is s else u
                for u in b.users
            ]
        for n in nodes:
            if s.get_name() in n.ancestors:
                n.ancestors.add(pnode.get_name())
        members = [pnode if n is s else n for n in node.members]
        plan, why = plan_or_decline(scheduler, members, window=node.plan.window)
        if plan is None:
            why = (
                f"forced finalize node: after the split the members do not plan: {why}"
            )
            record_disposition("declined", f"{names} node form", why)
            for n in [*members, s]:
                scheduler.name_to_fused_node[n.get_name()] = n
                scheduler.node_to_stream[n] = scheduler.get_node_stream(node)
                scheduler.node_to_mempool[n] = scheduler.node_to_mempool.get(node)
            out += [*members, s]
            continue
        plan.estimate = node.plan.estimate
        plan.forced_finalize = {"asked": "node", "form": "node"}
        node2 = ScheduleTreeFusedNode(scheduler, members, [], plan)
        scheduler.name_to_fused_node.update(
            {n.get_name(): node2 for n in node2.get_nodes()}
        )
        scheduler.name_to_fused_node[s.get_name()] = s
        for n in (node2, s):
            scheduler.node_to_stream[n] = scheduler.get_node_stream(node)
            scheduler.node_to_mempool[n] = scheduler.node_to_mempool.get(node)
        out += [node2, s]
    return out


def codegen_tree_node(node: ScheduleTreeFusedNode, backend: Any) -> None:
    from ..codegen.cuda_combined_scheduling import CUDACombinedScheduling

    if isinstance(backend, CUDACombinedScheduling):
        backend = backend._triton_scheduling
    snodes = list(node.members)
    if node.plan.kernel.chunked_vars is not None:
        # the planner's codegen count: one per emitted mix-order kernel
        metrics.codegen_mix_order_reduction += 1

    replan_of = functools.partial(_replan, node.scheduler, snodes, codegen=True)
    args, kwargs = replan_of(node.plan)
    ws_start = next(V.graph.workspace_id)
    V.graph.workspace_id = itertools.count(ws_start)
    plan, why = plan_kernel(*args, **kwargs)
    if plan is None:
        raise AssertionError(f"schedule_tree: plan no longer valid at codegen: {why}")
    plan.estimate = node.plan.estimate
    plan.interp_sides = list(node.plan.interp_sides)
    plan.forced_finalize = node.plan.forced_finalize
    if _texts_mode(snodes) != "off":
        # one slot: the walked form, the flipped reduction form, the walk
        # outside the member's other loops (in the tree's order a level a
        # reduction is carried across stays a padded tile), then the forms
        # that passed the decision behind the taken one (ST_RUNNER_UP_TEXT);
        # the first the contract accepts
        walk, said = _walk_form(plan), []
        forms: list[tuple[str, dict[str, Any]]] = [("", {"flip_form": True})]
        if walk is not None:
            forms.insert(0, ("walked: ", {"atom_loop": walk}))
            outside = {"atom_loop": walk._replace(order="outer")}
            forms.append(("walked outside: ", outside))
        slot = [(h, args, {**kwargs, **f}) for h, f in forms]
        slot += [("runner-up: ", *replan_of(of)) for of in node.plan.runners_up]
        if os.environ.get("ST_RUNNER_UP_TEXT") == "first":  # PROBE ONLY
            slot = slot[len(forms) :] + slot[: len(forms)]
        for head, form_args, form_kwargs in slot:
            replan = functools.partial(plan_or_decline, *form_args, **form_kwargs)
            plan.other, why = _other_text(plan, ws_start, replan)
            if plan.other is None and NO_INDEX_BOUNDS in why:
                # the same form, its bounded tile indexed in 64 bits
                said.append(head + NO_INDEX_BOUNDS)
                replan = functools.partial(replan, index64=True)
                plan.other, why = _other_text(plan, ws_start, replan)
            if plan.other is not None:
                extents = {d.name: d.extent for d in plan.other.real.dims}
                steps = plan.other.real.inductor.atom_steps.items()
                head += "".join(f"{a} {extents[a]} by {n}: " for a, n in steps)
            why = why.removeprefix("one text: ") if head else why
            said.append(head + (why or "second text"))
            if plan.other is not None:
                break
        if plan.other is not None and _reused_buffers(plan.other.emitter.k):
            note = "written by this node in every launch before it is read"
            said[-1] += f" (in place: {note})"
        record_disposition("texts", snodes[0].get_name(), "; ".join(said))
    if config.triton.schedule_tree_shadow_log:
        plan.planned_text = text_hash(node.plan.src)
    plan.is_finisher = node.plan.is_finisher
    before, after = node.plan.emitter, plan.emitter
    same = before is not None and after is not None and str(before.p) == str(after.p)
    status = "tree_finisher" if plan.is_finisher else "tree_fused"
    _emit(snodes, plan, backend, status, idempotent=same)


# the devices whose fused nodes get a second text where the config entry is
# unset: an H100's core and wide rows are read with it; a B200 keeps one text
# until its own rows are
TEXT_DEVICES = ("H100",)


def _texts_mode(snodes: list[BaseSchedulerNode]) -> str:
    """config.triton.schedule_tree_multi_text, or the device's default."""
    mode = config.triton.schedule_tree_multi_text
    if mode is not None:
        return mode
    dev = cost.device_constants(snodes[0].get_device() or torch.device("cpu"))
    return "on" if dev.k.device in TEXT_DEVICES else "off"


# Provisional (st-astra/INHERITED.md): the bound the walk was timed against the
# padded tile at (ST_ATOM_LOOP=31 on H100). Past it every persistent reduction
# of a constant extent off the powers of two would pay a second compile and
# four timed launches at first call over a range nobody timed; it says nothing
# about where the walk wins. Collected rows of the walked form past 31 replace it.
WALK_REACH = 31


def _walk_form(plan: Plan) -> AtomLoop | None:
    """The atom-loop form of a plan holding a padded tile within WALK_REACH (a
    reduce dim of constant extent off the powers of two that no loop opens),
    None when it has none or is itself the walked form. Neither form wins
    everywhere, so the walked text is such a node's second text (the other
    reduction form's where the walk declines) and the launch times the two.
    ST_WALK_TEXT is the probe switch: a bound in WALK_REACH's place (how a
    sweep times the form past it), 0 for the other reduction form alone."""
    walked = plan.kernel.atom_loop is not None or plan.real.inductor.atom_steps
    reach = int(os.environ.get("ST_WALK_TEXT", WALK_REACH))
    if walked or reach == 0:
        return None
    form, looped = AtomLoop(reach), [d.name for d in plan.real.looped]
    reduced = [d for d in plan.real.dims if d.name.startswith("r")]
    tiles = [d.extent for d in reduced if d.name not in looped]
    return form if any(form.walks(n) for n in tiles) else None


def _reused_buffers(k: Any) -> list[str]:
    """The buffers of every storage kernel `k` updates in place."""
    from ..codegen.common import RemovedArg

    groups = k.args.inplace_buffers.values()
    return [b for g in groups if not isinstance(g, RemovedArg) for b in g.other_names]


def _other_text(
    plan: Plan, ws_start: int, replan: Callable[[], tuple[Plan | None, str]]
) -> tuple[Plan | None, str]:
    """config.triton.schedule_tree_multi_text (st-astra/DESIGN_multi_text.md):
    a fused node's second text, `replan`'s (the codegen plan in its walked
    form, _walk_form, with the other reduction form, or of another form that
    passed the decision, `Plan.runners_up`), or why the node keeps one. The
    launch times the second against `plan`'s on the first call, so it is made
    only where a first call tunes and the wrapper is Python's, and only where
    it can take the first's place at the call: sizes the first's call
    passes (a text of tiles bounded under a dynamic extent,
    InductorPlan.tile_bounds, is right up to its blocks: the launch tests
    them on every call; a first text that is a twin, or an ordered reduction
    under dynamic sizes, keeps one text), the same workspaces
    (`ws_start`: the first id the codegen plan took) and finalizes, no in-place
    update of a storage with a buffer another node wrote (a text may read an
    input after another text's store to the buffer that reuses it; a storage
    whose every buffer this node writes whole is written in every launch
    before it is read), and buffers the first's call has or the launch can
    allocate (`Plan.takes`): a buffer the first text removed, so one no other
    kernel reads, that the second stores and reads back. The texts read the
    same half-precision stores of the node back (precision.read_back)."""
    from ..codegen.common import WorkspaceArg, WorkspaceZeroMode

    graph = V.graph
    if graph.cpp_wrapper or graph.fx_wrapper or graph.aot_mode:
        return None, "one text: not the Python wrapper"
    if config.triton.autotune_at_compile_time or config.deterministic:
        return None, "one text: the first call does not tune"
    if plan.frozen is not None or os.environ.get("ST_FORCE_FORM"):
        return None, "one text: the config or the form is fixed"
    if plan.emitter is None:
        raise AssertionError("schedule_tree: plan was not emitted")
    k = plan.emitter.k
    if k.divisible_twin is not None:
        # a twin launches one of two builds by its own test of the sizes
        return None, "one text: the first text is a twin"
    sizes = [*k.args.sizevars, *(t.numel for t in k.range_trees)]
    snodes = [m.snode for m in plan.kernel.members if m.snode is not None]
    ordered = any(s.has_strict_reduction() for s in snodes)
    if ordered and any(sympy.sympify(x).free_symbols for x in sizes):
        # the texts' orders agree at the sizes compiled for only
        return None, "one text: an ordered reduction under dynamic sizes"
    ws_end = next(graph.workspace_id)
    graph.workspace_id = itertools.count(ws_start)
    try:
        other, why = replan()
        ws_other = next(graph.workspace_id)
    finally:
        graph.workspace_id = itertools.count(ws_end)
    if other is None:
        return None, f"one text: {why}"
    if other.src == plan.src:
        return None, "one text: the kernel has one reduction form"
    if ws_other != ws_end:
        return None, "one text: the forms take different workspaces"
    calls = []
    for of in (plan, other):
        emitter = of.emitter
        if emitter is None:
            raise AssertionError("schedule_tree: plan was not emitted")
        k = emitter.k
        # the second text is one build, the one right at every size
        k.divisible_twin = None
        # a buffer updated in place holds another launch's store by the time
        # a text launches: no text reads what it finds there only where this
        # node writes every buffer of the storage, whole, before it reads it
        writer = {b: m for m in of.kernel.members for b in m.write_bufs}
        for b in _reused_buffers(k):
            m = writer.get(b)
            if m is None or b in m.mutates or b in m.alias_of or b in m.scatters:
                return None, "one text: an in-place update"
        _, call_args, signature, arg_types = k.args.python_argdefs()
        # an argument is a buffer in a role: a mutated input is passed
        # twice, as what is read and as what is written
        inner = [
            a.inner_name if isinstance(a, WorkspaceArg) else a.name for a in signature
        ]
        roles = [
            (re.sub(r"\d+$", "", n), getattr(a, "dtype", None))
            for n, a in zip(inner, signature)
        ]
        numels: list[Any] = []
        k.add_numel_to_call_args("", numels, [])
        numels = [sympy.sympify(getattr(n, "inner_expr", n)) for n in numels]
        partials = list(emitter.partial_reduces(str))
        calls.append(
            {
                "buffers": list(zip(call_args, roles, arg_types)),
                "numels": numels,
                "dynamic": bool(k.args.sizevars) or any(n.free_symbols for n in numels),
                "bounded": bool(k.real.inductor.tile_bounds),
                "reduces": [r for _, r, _ in partials],
                "removed": k.removed_buffers,
                "read_back": precision.read_back(emitter.p),
                "workspaces": k.args.workspace_args,
                "finalizes": [
                    (q.buf, q.rtype, q.dtype, q.ws.dtype, v) for q, _, v in partials
                ],
            }
        )
    own, alt = calls
    # the texts may size a workspace differently (the call allocates the
    # larger) and each reduces its partials by its own expression (the launch
    # reduces as the launched text does, _define_text_choice): the same
    # workspaces otherwise and the same buffers finalized by the same reduce
    own_ws, alt_ws = own["workspaces"], alt["workspaces"]
    unsized = [[dataclasses.replace(w, count=0) for w in ws] for ws in (own_ws, alt_ws)]
    if unsized[0] != unsized[1]:
        return None, "one text: the forms' workspaces differ"
    if own["finalizes"] != alt["finalizes"]:
        return None, "one text: the forms' finalizes differ"
    zeroed = [w.zero_mode != WorkspaceZeroMode.UNINITIALIZED for w in own_ws]
    if any(zeroed) and own_ws != alt_ws:
        # zeroed once a call at the larger size: a text would launch on what
        # the other's timing left
        return None, "one text: a zeroed workspace"
    names, buffers = [[a[0] for a in c["buffers"]] for c in calls], []
    for arg in alt["buffers"]:
        name = arg[0]
        scratch = name in own["removed"] and name in graph.name_to_buffer
        if arg in own["buffers"]:
            buffers.append(str(own["buffers"].index(arg)))
        elif scratch and names[1].count(name) == 1:
            buf = graph.name_to_buffer[name]
            if any(sympy.sympify(n).free_symbols for n in buf.get_size()):
                # the launch allocates it outside the call, where no size is
                return None, "one text: a buffer of a dynamic size one form stores"
            alloc = graph.wrapper_code.make_buffer_allocation(buf)
            buffers.append("lambda: " + alloc.split(" = ", 1)[1])
        else:
            return None, "one text: the forms' arguments differ"
    if any(n not in names[1] and n not in alt["removed"] for n in names[0]):
        return None, "one text: the forms' arguments differ"
    # the node keeps its place in the schedule whichever text launches: the
    # same members, reading and writing the same buffers outside the node
    scratch = own["removed"] | alt["removed"]
    outside = [
        OrderedSet([a[:2] for a in c["buffers"] if a[0] not in scratch]) for c in calls
    ]
    members = [[m.name for m in p.kernel.members] for p in (plan, other)]
    if outside[0] != outside[1] or members[0] != members[1]:
        return None, "one text: the forms' reads or writes outside the node differ"
    # which text launches is a timing's outcome, so the result may not hang
    # on it: a half store one text reads back rounded and the other forwards
    # at compute precision differs by a step of the dtype
    a, b = own["read_back"], alt["read_back"]
    if a != b:
        buf, member = next(e for e in a + b if e not in a or e not in b)
        return None, f"one text: {buf} reaches {member} rounded in one form only"
    # under dynamic sizes a numel is the call's: each of the second text's is
    # one the first's call passes, taken by position. A text of bounded tiles
    # (InductorPlan.tile_bounds) is never the first: the launch tests each
    # call against the bounds its metadata carries
    at = {n: len(own["buffers"]) + i for i, n in enumerate(own["numels"])}
    if own["bounded"]:
        raise AssertionError("schedule_tree: a first text of bounded tiles")
    if any(n.free_symbols and n not in at for n in alt["numels"]):
        return None, "one text: the forms' dynamic sizes differ"
    if (own["dynamic"] or alt["dynamic"]) and own["reduces"] != alt["reduces"]:
        # each text's reduces are the choice's, defined outside the call
        return None, "one text: the forms' reduces differ under dynamic sizes"
    numels = [f"({at[n]},)" if n.free_symbols else n for n in alt["numels"]]
    if alt["buffers"] != own["buffers"] or alt["numels"] != own["numels"]:
        tuples = ("".join(f"{x}, " for x in xs) for xs in (buffers, numels))
        other.takes = "(({}), ({}))".format(*tuples)
    return other, ""


def _tune_chunk(
    scheduler: Scheduler, snodes: list[BaseSchedulerNode], plan: Plan, backend: Any
) -> int:
    """The planner's split-size autotune (simd.py _codegen_mix_order_reduction)
    at emission, for a chunked plan: the chunk is not a decision the
    structure or legality sees, so the plan is re-made per candidate here,
    each benchmarked through TritonKernel's harness; a candidate that does
    not plan scores infinite."""
    chunk_vars, chunk = plan.kernel.chunked_vars  # type: ignore[misc]
    if (
        config.deterministic
        or config.triton.mix_order_reduction_split_size is not None
        or not (
            config.triton.mix_order_reduction_autotune_split_size
            or config.max_autotune
            or config.coordinate_descent_tuning
        )
    ):
        return chunk
    from ..codecache import PyCodeCache
    from ..runtime.coordinate_descent_tuner import CoordescTuner

    def bench(candidate: int) -> float:
        with config.patch(benchmark_kernel=True):
            cand, why = plan_or_decline(
                scheduler,
                snodes,
                plan.kernel.split,
                _grid_reduced_vars(plan),
                plan.renames,
                refined=plan.kernel.refined,
                chunked=(chunk_vars, candidate),
                partition=plan.partition,
            )
        if cand is None:
            log.debug("schedule_tree: split size %d does not plan: %s", candidate, why)
            return float("inf")
        mod = PyCodeCache.load(
            cand.src.replace(str(Placeholder.KERNEL_NAME), "triton_")
        )
        ms, _ = backend.benchmark_codegened_module(mod)
        return ms

    return CoordescTuner.autotune_single_field(bench, chunk, 8)


def reemits() -> bool:
    """Whether the tree emits a node no decision took (codegen_node_via_tree,
    the fuser's mix-order pair, a ComboKernel's sub-kernels) or leaves it to
    Inductor's codegen: always in replace and take_all, in additive under
    config.triton.schedule_tree_emit_every_kernel."""
    return (
        config.triton.schedule_tree_mode != "additive"
        or config.triton.schedule_tree_emit_every_kernel
    )


def codegen_node_via_tree(
    scheduler: Scheduler, node: BaseSchedulerNode, backend: Any
) -> bool:
    """Emit a regular (fused) node through the tree, keeping its grouping.
    False means the caller falls back to the regular codegen."""
    from ..codegen.cuda_combined_scheduling import CUDACombinedScheduling

    if not reemits():
        return False
    if isinstance(backend, CUDACombinedScheduling):
        backend = backend._triton_scheduling
    # ops the mix-order reduction codegen already folded into another kernel
    snodes = [s for s in node.get_nodes() if s.get_name() not in scheduler.removed_ops]
    if not snodes:
        return True
    names = [s.get_name() for s in snodes]
    why = _ineligible(scheduler, node)
    plan = None
    take_all = config.triton.schedule_tree_mode == "take_all"
    if why is None and take_all and config.triton.schedule_tree_arbiter:
        # the moves' candidates (the peel's cut, the retile, the lane group)
        # against Inductor's own tiling, by measurement; the rules below
        # decide only when there is no candidate or the arbiter is off
        plan, why_lone = _arbitrated_lone(scheduler, snodes, names)
        if plan is None and why_lone:
            log.debug(
                "schedule_tree: %s: the arbiter's winner does not re-plan: %s",
                names,
                why_lone,
            )
    if why is None and plan is None and take_all:
        # a move that partitions a var (structure.Partition) plans the node
        # as a generalized kernel of the tree's own
        proposed = PARTITION_PROPOSER(snodes) if PARTITION_PROPOSER else {}
        if proposed:
            # Inductor's own launch for the node: the cut's collapse baseline
            base, _ = plan_or_decline(scheduler, snodes, inductor_only=True)
            plan, why_part = plan_or_decline(
                scheduler,
                snodes,
                codegen=True,
                inductor_only=False,
                partition=proposed,
                baseline_programs=base.real.programs if base is not None else None,
            )
            if plan is None:
                log.debug(
                    "schedule_tree: partition of %s declined: %s", names, why_part
                )
    if why is None and plan is None:
        # the retile and the lane group change the kernel from Inductor's
        # text, which only take_all may do; otherwise the lone kernel is
        # re-emitted Inductor-shaped (parity: realizer "inductor")
        plan, why = plan_or_decline(
            scheduler,
            snodes,
            codegen=True,
            inductor_only=True,
            retile=take_all,
            frozen=frozen_for_nodes(snodes),
            reemit=not take_all,
        )
        if plan is None and take_all and precision.REASON in why:
            # the retile narrowed an edge: Inductor's own tiling stays in the set
            frozen = frozen_for_nodes(snodes)
            plan, why = plan_or_decline(
                scheduler, snodes, codegen=True, inductor_only=True, frozen=frozen
            )
        if (
            take_all
            and plan is not None
            and not any(m.startswith("retile:") for m in plan.kernel.moves)
        ):
            plan = _retile_through_digit_split(scheduler, snodes, names, plan)
    if plan is None:
        record_shadow(lambda: ShadowRecord(names, "fallback", why or "no plan"))
        return False
    _emit(snodes, plan, backend)
    return True


def _digit_candidates(
    scheduler: Scheduler,
    snodes: list[BaseSchedulerNode],
    names: list[str],
    members: list[Member],
    codegen: bool,
) -> Iterator[tuple[Plan, dict[str, Any], list[str]]]:
    """A lone kernel whose own accesses carry x % C and x // C on one flat
    var: the digit split x = C*a + b (the size default's algebra, seeded from
    the member itself) gives the retile term the two atoms; failing that, the
    generalized realizer tiles the lane group (a stride-1 digit and the
    reduce atom that continues its run) innermost, taken when the roofline
    over the split's atoms says it pays (retile.group_gain). Yields each
    candidate the rules accept, in order, with the plan_or_decline keywords
    that re-make it and the moves to add to a re-made plan."""
    for split in _digit_splits(members):
        kw: dict[str, Any] = dict(
            split=split, refined=OrderedSet(split), inductor_only=True, retile=True
        )
        cand, why2 = plan_or_decline(scheduler, snodes, codegen=codegen, **kw)
        if cand is not None and any(m.startswith("retile:") for m in cand.kernel.moves):
            log.debug(
                "schedule_tree: %s re-tiled through the digit split %s", names, split
            )
            yield cand, kw, []
            continue
        log.debug(
            "schedule_tree: %s digit split %s: %s", names, split, why2 or "no retile"
        )
        kw = dict(
            split=split,
            refined=OrderedSet(split),
            inductor_only=False,
            generalized=True,
        )
        gen, why3 = plan_or_decline(scheduler, snodes, codegen=codegen, **kw)
        lane = _lane_atom(gen.kernel.members, inputs=True) if gen is not None else None
        if gen is not None and log.isEnabledFor(logging.DEBUG):
            for m in gen.kernel.members:
                for acc in m.accesses:
                    log.debug(
                        "schedule_tree: lane vote %s %s contiguous %s bytes %s terms %s",
                        m.name,
                        acc.buf,
                        contiguous_atom(m, acc),
                        access_bytes(m, acc),
                        [
                            (str(t.var), str(t.lo), str(t.hi), str(t.stride))
                            for t in acc.terms
                        ],
                    )
        group = (
            _lane_group(
                gen.kernel.members, lane[0], inputs=True, grid=list(gen.kernel.grid)
            )
            if gen is not None and lane is not None
            else []
        )
        dims = (
            [(d.name, str(d.extent)) for d in gen.real.dims]
            if gen is not None
            else None
        )
        if gen is None or len(group) < 2:
            log.debug(
                "schedule_tree: %s generalized on %s: %s (lane %s, group %s, dims %s)",
                names,
                split,
                why3 or "no lane group",
                lane,
                group,
                dims,
            )
            continue
        device = snodes[0].get_device() or torch.device("cpu")
        gain, text = group_gain(gen, group, device)
        log.debug("schedule_tree: %s %s; dims %s", names, text, dims)
        if gain:
            move = f"retile:lane{'x'.join(group)}"
            gen.kernel.moves.append(move)
            yield gen, kw, [move]


def _retile_through_digit_split(
    scheduler: Scheduler, snodes: list[BaseSchedulerNode], names: list[str], plan: Plan
) -> Plan:
    """The rule path (arbiter off): the first digit-split candidate the
    rules accept, else the plan as it is. A lone kernel's tiling against
    Inductor's 1-D one, not a fusion: the hook has no part."""
    for cand, _, _ in _digit_candidates(
        scheduler, snodes, names, plan.kernel.members, True
    ):
        return cand
    return plan


def lone_kernel_alternatives(
    scheduler: Scheduler,
    snodes: list[BaseSchedulerNode],
    names: list[str],
    device: torch.device,
) -> tuple[list[Alternative], str]:
    """A lone node's ways to run (take_all) for the arbiter: Inductor's own
    tiling first (the default), then the candidates the rules accept today,
    in their order: the peel's cut (PARTITION_PROPOSER), the 2-D retile, a
    digit split's retile or lane group. Planning emissions (no in-place
    decision, which a loser must not make); each payload is the
    plan_or_decline keywords that re-make it for codegen and the moves to
    add. The rules order; under the arbiter they no longer decide."""
    base, why = plan_or_decline(scheduler, snodes, inductor_only=True)
    if base is None:
        return [], why
    alts: list[Alternative] = []

    def offer(name: str, plan: Plan, payload: Any, verdict: str = "") -> bool:
        try:
            launch = _plan_launch(plan, device)
        except NotImplementedError as e:  # not comparable: excluded, with the reason
            record_disposition("excluded", name, str(e))
            return False
        alts.append(Alternative(name, [launch], 0.0, payload, verdict))
        return True

    if not offer("inductor", base, ({"inductor_only": True}, [])):
        return [], ""
    proposed = PARTITION_PROPOSER(snodes) if PARTITION_PROPOSER else {}
    if proposed:
        kw: dict[str, Any] = {
            "inductor_only": False,
            "partition": proposed,
            "baseline_programs": base.real.programs,
        }
        cut, why_part = plan_or_decline(scheduler, snodes, **kw)
        if cut is not None:
            offer("cut", cut, (kw, []), "take")
        else:
            log.debug("schedule_tree: partition of %s declined: %s", names, why_part)
    kw = {"inductor_only": True, "retile": True}
    retiled, _ = plan_or_decline(scheduler, snodes, **kw)
    if retiled is not None and any(
        m.startswith("retile:") for m in retiled.kernel.moves
    ):
        offer("retile", retiled, (kw, []), "take")
    else:
        for cand, kw2, moves in _digit_candidates(
            scheduler, snodes, names, base.kernel.members, False
        ):
            offer(moves[0] if moves else "digit retile", cand, (kw2, moves), "take")
    return alts, ""


# the supplier of a lone kernel's alternatives; the moves' owners may rebind it
LONE_ALTERNATIVES = lone_kernel_alternatives


def _arbitrated_lone(
    scheduler: Scheduler, snodes: list[BaseSchedulerNode], names: list[str]
) -> tuple[Plan | None, str]:
    """A lone node's tiling by measurement: the rules' candidates against
    Inductor's own tiling (`arbitrate`, the budget shared with the fusion
    decisions); the winner re-made as a codegen emission. (None, "") when
    there is nothing to decide (no candidate) and the rule path stands."""
    device = snodes[0].get_device()
    if device is None:
        raise AssertionError(f"{snodes[0].get_name()}: no device")
    alts, why = LONE_ALTERNATIVES(scheduler, snodes, names, device)
    if len(alts) < 2:
        return None, ""
    arb = arbitrate(scheduler, alts, "lone kernel", device, region=list(names))
    chosen = arb.chosen or alts[0]
    kw, moves = chosen.payload
    frozen = frozen_of(arb.timings.get(chosen.name), chosen.launches)
    plan, why = plan_or_decline(scheduler, snodes, codegen=True, frozen=frozen, **kw)
    if plan is None:
        return None, why
    plan.kernel.moves.extend(m for m in moves if m not in plan.kernel.moves)
    plan.estimate = arb.why
    _pin_check(chosen, plan, frozen)
    return plan, ""


def _digit_splits(members: list[Member]) -> list[dict[tuple[str, int], Any]]:
    """The digit splits a member's own accesses ask for: every
    ModularIndexing(v, d, m) (places d and d*m) and FloorDiv(v, d) (place d)
    on one of its vars, static and dividing the var's range, collected per var
    into one split at all its places (the finest: the lane may be a middle
    digit, as T5's size-8 head digit between 1024 and 8192)."""
    sv = V.graph.sizevars
    places: dict[tuple[str, int], OrderedSet[int]] = {}
    for m in members:
        for acc in m.accesses:
            for f in acc.index.atoms(ModularIndexing, FloorDiv):
                v = f.args[0]
                if v not in m.vars:
                    continue
                cands = []
                if isinstance(f, ModularIndexing):
                    d, mod = f.args[1], f.args[2]
                    if isinstance(d, (int, sympy.Integer)) and int(d) > 1:
                        cands.append(int(d))
                    if isinstance(d, (int, sympy.Integer)) and isinstance(
                        mod, (int, sympy.Integer)
                    ):
                        cands.append(int(d) * int(mod))
                elif isinstance(f.args[1], (int, sympy.Integer)):
                    cands.append(int(f.args[1]))
                r = sv.optimization_hint(m.ranges[v])
                for c in cands:
                    if 1 < c < r and r % c == 0:
                        key = (m.name, m.vars.index(v))
                        places.setdefault(key, OrderedSet()).add(c)
    return [{key: tuple(sorted(ps))} for key, ps in places.items()]


def _emit(
    snodes: list[BaseSchedulerNode],
    plan: Plan,
    backend: Any,
    status: str = "tree",
    idempotent: bool | None = None,
    free: bool = True,
) -> None:
    emitter = plan.emitter
    if emitter is None:
        raise AssertionError("schedule_tree: plan was not emitted")
    prog = emitter.p
    log.debug("schedule_tree program:\n%s", prog)
    kernel = emitter.k
    kernel.removed_buffers |= OrderedSet(plan.renames)
    # one generated kernel, as TritonKernel.__init__ counts it flag-off; the
    # planning-time kernels were discounted in plan_kernel
    metrics.generated_kernel_count += 1
    kernel_name = backend.define_kernel(plan.src, snodes, kernel)
    kernel.kernel_name = kernel_name
    fallback.note_tree_kernel(kernel_name, plan.src, [s.get_name() for s in snodes])
    call_name, own_reduces = kernel_name, False
    if plan.other is not None and plan.other.emitter is not None:
        call_name, own_reduces = _define_text_choice(snodes, kernel_name, plan, backend)
    record_shadow(
        lambda: _shadow_tree_record(snodes, plan, kernel_name, status, idempotent)
    )
    # a lowering-split partial renamed to its finalize's output is never
    # materialized; an unsplit member's output is allocated as usual and the
    # wrapper finalize rebinds it (the mix-order planner's wrapper)
    removed = OrderedSet(plan.renames)
    with V.set_kernel_handler(kernel):
        for snode in snodes:
            if not (snode.get_buffer_names() & removed):
                snode.mark_run()
    backend.codegen_comment(snodes, kernel_name)
    with V.graph.wrapper_code.kernel_profile_scope(kernel_name, snodes):
        emitter.call_kernel(call_name, own_reduces)
    if config.nan_asserts:
        kernel.codegen_nan_check()
    if config.warn_mix_layout:
        kernel.warn_mix_layout(kernel_name)
    V.graph.removed_buffers |= kernel.removed_buffers
    V.graph.inplaced_to_remove |= kernel.inplaced_to_remove
    if free:
        backend.free_buffers_in_scheduler()


def _define_text_choice(
    snodes: list[BaseSchedulerNode], first: str, plan: Plan, backend: Any
) -> tuple[str, bool]:
    """Define the kernel of `plan.other` beside `plan`'s, `first`, and, under
    the name returned, the launch.TextChoice the node's call runs: each text
    is its own module, compile, autotune cache entry and tuner, as a text
    emitted alone is. The call allocates each workspace at the larger text's
    size. Returned True: the texts reduce their partials by different
    expressions, the choice holds each text's and the call's finalize lines
    ask it."""
    from ..codegen.common import WorkspaceArg
    from ..codegen.wrapper import KernelDefinitionLine
    from . import launch

    other = plan.other
    if plan.emitter is None or other is None or other.emitter is None:
        raise AssertionError("schedule_tree: a text was not emitted")
    emitters, wrapper = (plan.emitter, other.emitter), V.graph.wrapper_code
    args, larger = plan.emitter.k.args, WorkspaceArg.maximum
    if not wrapper.imports.contains(f"import {launch.__name__}"):
        wrapper.imports.writeline(f"import {launch.__name__}")
    # a second text's list compiles in stages (launch.TreeAutotuner._compile_held)
    src = launch.staged(other.src)
    known = src in wrapper.src_to_kernel
    name = backend.define_kernel(src, snodes, other.emitter.k)
    other.emitter.k.kernel_name = name
    if not known:
        # a text only a TextChoice names: where its definition does not
        # compile it is dropped (launch.alternate), the module still loads
        line = wrapper.lines[-1]
        if not isinstance(line, KernelDefinitionLine) or line.kernel_name != name:
            raise AssertionError(f"schedule_tree: {name} is not the last definition")
        define = line.kernel_body.strip()
        line.kernel_body = f"{launch.__name__}.alternate(lambda: {define})\n"
    fallback.note_tree_kernel(name, src, [s.get_name() for s in snodes])
    check = _texts_mode(snodes) == "check"
    cls = f"{launch.__name__}.{launch.TextChoice.__name__}"
    takes = other.takes or None
    sizes = zip(args.workspace_args, other.emitter.k.args.workspace_args)
    args.workspace_args = [a if a == b else larger(a, b) for a, b in sizes]
    sv, finalizes = wrapper.codegen_python_sizevar, ""
    own, alt = ([r for _, r, _ in e.partial_reduces(sv)] for e in emitters)
    if own != alt:
        ws = ", ".join(w.outer_name for w in args.workspace_args)
        per_text = ("".join(f"lambda {ws}: {r}, " for r in rs) for rs in (own, alt))
        finalizes = ", finalizes=[({}), ({})]".format(*per_text)
    body = f"{cls}(lambda: {first}, lambda: {name}, takes=[{takes}], check={check}{finalizes})\n"
    if body not in wrapper.src_to_kernel:
        wrapper.src_to_kernel[body] = f"{first}_texts"
        wrapper.define_kernel(f"{first}_texts", body)
    return wrapper.src_to_kernel[body], own != alt


def _grid_reduced_vars(plan: Plan) -> dict[str, Any]:
    """The plan's grid levels as plan_kernel takes them: member -> the var
    whose outermost atom is grid-reduced (the split spelling, a bare var),
    or the vars every atom of which is (the lane spelling, a list)."""
    out: dict[str, Any] = {}
    if plan.kernel.chunked is not None:
        return out  # the chunked-rows fact carries its own members
    for m in plan.kernel.members:
        if not m.grid_reduced:
            continue
        full, outer = [], None
        for v in m.reduce_vars + m.iter_vars:
            atoms = m.atoms_of(v)
            if atoms and all(a in m.grid_reduced for a in atoms):
                full.append(v)
            elif atoms and atoms[0] in m.grid_reduced:
                outer = v
        lanes = plan.kernel.lane_reduced
        runs: list[Any] = []  # (var, place): the var's atoms at places >= place
        for v in m.reduce_vars + m.iter_vars:
            if v in full or v not in m.var_splits:
                continue
            splits = list(reversed(m.var_splits[v]))  # outer to inner
            run = [p for p, _ in splits if m.split_atom[(v, p)] in m.grid_reduced]
            if (
                run
                and run == [p for p, _ in splits[: len(run)]]
                and all(m.split_atom[(v, p)] in lanes for p in run)
            ):
                runs.append((v, run[-1]))
        if full or runs:
            # the lane spelling: whole vars and outer runs of joined vars
            out[m.name] = [*full, *runs]
        elif outer is not None:
            out[m.name] = outer  # the split spelling (a bare var)
    return out


@dataclasses.dataclass
class ComboSeam:
    """What a combo sub-kernel's plan needs from its ComboKernel: the kernel
    whose shared KernelArgs and counters the Adapter joins, and the
    optimize_mask Inductor gives every sub-kernel (`not mixed_sizes`)."""

    kernel: TreeComboKernel
    optimize_mask: bool


def combo_via_tree(
    backend: Any,
    fusion_pns: list[BaseSchedulerNode],
    node_schedule_map: dict[Any, Any],
    enable_autotune: bool,
    mixed_sizes: bool,
    per_subkernel_blocks: bool,
    only_gen_src_code: bool,
) -> TreeComboKernel | None:
    """Stage 1 of COMBO_KERNELS.md, at SIMDScheduling._build_combo_kernel:
    Inductor's ComboKernel keeps the partition, dispatch, heuristics, meta
    and launch; the tree plans each sub-kernel as a program on the combo's
    shared args and the assembler takes the bodies. All or nothing per
    ComboKernel: any decline returns None under one fallback record and
    Inductor builds its own."""
    if not reemits():
        return None
    scheduler = fusion_pns[0].scheduler
    removed = getattr(scheduler, "removed_ops", ())
    names = [n.get_name() for pn in fusion_pns for n in pn.get_nodes()]
    count = metrics.generated_kernel_count

    def decline(why: str) -> None:
        # the ComboKernel below counted itself; Inductor's will count again
        metrics.generated_kernel_count = count
        # the pair stays the planner's: no tree spelling, whatever the inner reason
        record_shadow(lambda: ShadowRecord(names, "fallback", Decline(f"combo: {why}")))
        return None

    if config.triton.use_tensor_descriptor:
        return decline("the device TMA spelling stays with the planner")
    if per_subkernel_blocks:
        return decline(
            "per-subkernel blocks change the body (pid_cache, XBLOCK_k, noinline)"
        )
    kernel = TreeComboKernel(
        triton_kernel_cls=backend.kernel_type,
        enable_autotune=enable_autotune,
        mixed_sizes=mixed_sizes,
        per_subkernel_blocks=per_subkernel_blocks,
    )
    seam = ComboSeam(kernel, not mixed_sizes)
    plans: list[tuple[list[BaseSchedulerNode], Plan]] = []
    for pn in fusion_pns:
        snodes = [s for s in pn.get_nodes() if s.get_name() not in removed]
        if not snodes:
            continue
        why = _ineligible(scheduler, pn)
        if why is None:
            plan, why = plan_or_decline(
                scheduler,
                snodes,
                codegen=True,
                inductor_only=True,
                combo=seam,
                reemit=config.triton.schedule_tree_mode != "take_all",
            )
        else:
            plan = None
        if plan is None:
            return decline(f"{pn.get_name()}: {why or 'no plan'}")
        plans.append((snodes, plan))
    progs = [plan.emitter.p for _, plan in plans if plan.emitter is not None]
    problems = verify_combo(progs)
    if problems:
        return decline(problems[0])
    for snodes, plan in plans:
        emitter = plan.emitter
        if emitter is None:
            raise AssertionError("schedule_tree: plan was not emitted")
        if not only_gen_src_code:
            with V.set_kernel_handler(emitter.k):
                for snode in snodes:
                    snode.mark_run()
        V.graph.removed_buffers |= emitter.k.removed_buffers
        V.graph.inplaced_to_remove |= emitter.k.inplaced_to_remove
    kernel.record = record_shadow(
        lambda: _shadow_tree_record(
            [s for ss, _ in plans for s in ss], plans[0][1], "", "tree"
        )
    )
    return kernel


__all__ = [
    "Candidate",
    "Plan",
    "Realized",
    "ScheduleTreeFusedNode",
    "Decline",
    "kind_of",
    "ShadowRecord",
    "codegen_node_via_tree",
    "codegen_tree_node",
    "fuse_post_pass",
    "plan_kernel",
    "propose",
    "realize_candidate",
    "select",
    "try_fuse",
]

from . import peel as _peel  # noqa: F401  registers the move with the post-pass
