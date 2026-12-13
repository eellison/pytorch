"""loopir.Program -> Triton source and wrapper calls, through a thin adapter
over Inductor's TritonKernel.

Reused from TritonKernel as-is: the ops handler (TritonKernelOverrides via
CSEProxy), CSE, KernelArgs, range-tree entries (`tree.lookup`, so index
expressions simplify and print exactly as Inductor's), `indexing()` (pointer
expression and broadcast; the program's mask is passed as the override),
the per-dim header, signature, meta and decorator helpers, printers and
imports. Owned here: the kernel's layout (prologue per dim, loops with iter
args, tile reductions, loads and stores with the program's explicit mask,
Env-scoped code buffers and CSE caches) and its assembly.

The realization decides what the Adapter is built from. Inductor's
realization gives Inductor's own numels, tensor and grid dims, features and
kernel kwargs, so the kernel is the one Inductor emits, heuristics decorator
included. The tree's realization gives its dims and configs, and the kernel
takes the schedule_tree decorator.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import logging
import math
import os
from typing import Any, cast, NamedTuple, TYPE_CHECKING

import sympy

import torch
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv, ModularIndexing
from torch.utils._sympy.value_ranges import ValueRanges
from torch.utils._triton import get_triton_version

from .. import config, ir
from ..codegen.common import (
    ArgName,
    ConstexprArg,
    CSEVariable,
    DeferredLine,
    RemovedArg,
    SizeArg,
)
from ..codegen.simd import CantSplit, constant_repr, IterationRangesRoot
from ..codegen.triton import (
    _ARG_ROOT_OPS,
    ARG_REDUCTION_TYPES,
    is_sympy_integer_like,
    TritonKernel,
    TritonOverrides,
    TritonSymbols,
    upcast_compute_type,
    update_constant_dtype,
)
from ..codegen.triton_combo_kernel import ComboKernel
from ..codegen.triton_utils import config_of, should_unwrap_unspec_arg
from ..dependencies import Dep, MemoryDep, ReadWrites, StarDep
from ..runtime.hints import AutotuneHint
from ..runtime.runtime_utils import is_power_of_2, next_power_of_2
from ..shape_propagation import get_broadcasted_shape
from ..utils import (
    DeferredLineBase,
    IndentedBuffer,
    prefix_is_reduction,
    ScopedDict,
    triton_type,
)
from ..virtualized import V
from .adjust import META_KEY as SPILL_ADJUST_KEY, REFUSED_KEY
from .configs import candidates, ConfigInputs, REGS_PER_THREAD
from .cost import REFUSED_TAIL
from .launch import FITS_KEY, MAX_BLOCKS_KEY, over_bound
from .loopir import (
    _acc_upcast,
    active_dims,
    Barrier,
    defs,
    Dim,
    Fold,
    gathered,
    GridDim,
    Index,
    IR_KWARGS,
    LastLane,
    Load,
    Loop,
    Mask,
    Masked,
    materialized,
    Op,
    PairTree,
    Param,
    Partial,
    Program,
    ranges,
    reads,
    Reduce,
    Scan,
    Sort,
    Splat,
    Step,
    Store,
    uses,
    Value,
    values,
    walk,
)
from .realization import SiblingNestFeatures, tensor_axes
from .split_tile import LANES, split_lanes
from .structure import Cmp, FINALIZE_OPS, node_cuts, storage_of
from .tiling import unguarded_split


log = logging.getLogger(__name__)


def _spans(v: Any, axis: int) -> bool:
    """Whether a value's tile extends along a tensor axis: a 0-d value (the
    scalar bridge) spans none."""
    shape = getattr(v, "shape", None)
    return bool(shape) and axis < len(shape) and str(shape[axis]) != "1"


def _triton_has_item() -> bool:
    """tensor.item (tt.unsplat) exists: Triton 3.8's spelling of a 0-d value
    from a one-element tensor (tl.reshape(x, []) only works by routing to it)."""
    try:
        import triton.language as tl

        return hasattr(tl.tensor, "item")
    except Exception:
        return False


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from .realization import Realization


@dataclasses.dataclass(eq=False)
class Env:
    """One nesting level of the kernel body: the top level or a loop body.
    Owns the code of that level, TritonKernel's per-body buffers (combine:
    the finals of a loop just closed, its post_loop_combine; header: index
    entries, masks, reduction stores and whatever precedes a loop; then
    loads, compute, stores, post), the CSE scope over the parent's, and the
    dims bound here. A value is defined in one env and used from it or its
    ancestors."""

    parent: Env | None
    loop: Loop | None = None  # the loop this env is the body of
    code: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    combine: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    header: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    loads: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    compute: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    stores: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    post: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    scope: Any = None  # CSE cache, scoped over the parent's
    masks: dict[Dim, Any] = dataclasses.field(default_factory=dict)  # bound here
    emitted: OrderedSet[Any] = dataclasses.field(default_factory=OrderedSet)  # entries

    def __post_init__(self) -> None:
        if self.scope is None:
            self.scope = {} if self.parent is None else ScopedDict(self.parent.scope)

    def buffers(self) -> tuple[IndentedBuffer, ...]:
        """The env's own sections, the ones the Emitter splices."""
        sections = (self.header, self.loads, self.compute, self.stores)
        return (*sections, self.combine, self.post, self.code)

    def chain(self) -> Iterator[Env]:
        """This env and its ancestors, innermost first."""
        e: Env | None = self
        while e is not None:
            yield e
            e = e.parent

    def mask_names(self) -> OrderedSet[str]:
        """The range-tree masks bound in this env and its ancestors."""
        return OrderedSet(str(m) for e in self.chain() for m in e.masks.values())

    def is_tree_mask(self, v: Any) -> bool:
        """A bound mask or a conjunction of bound masks (TritonKernel's own
        mask strings, which need no `other` and are spelled inline)."""
        return v is not None and all(
            n in self.mask_names() for n in str(v).split(" & ")
        )

    def flush(self) -> None:
        bufs = (
            self.combine,
            self.header,
            self.loads,
            self.compute,
            self.stores,
            self.post,
        )
        for b in bufs:
            self.code.splice(b)
            b.clear()


def kernel_meta_for_configs(
    real: Realization, n_load: int, n_red: int
) -> dict[str, Any]:
    """The inductor_meta Inductor's config generators read, from the
    realization alone (before the kernel exists): TritonKernel's common meta
    (the autotune flags of config) and the per-kernel keys the lists depend
    on, the reduction hint at the plan's tiling scores, the load and
    reduction counts (the callers' own: the Program's at emission, the
    members' at the decision), the scalar-accumulator hint, the chunked
    spelling's RSPLIT_SIZE, the tiling scores, the block floors, the strict
    rblock, and whether a persistent-RBLOCK config joins the list
    (TritonKernel.wants_persistent_rblock on the plan's tiling)."""
    plan = real.inductor
    features = plan.kernel_kwargs.get("features")
    scores = plan.kernel_kwargs.get("tiling_scores")
    meta: dict[str, Any] = {
        **TritonKernel.inductor_meta_common(),
        "reduction_hint": features.get_reduction_hint(scores) if features else None,
        "num_load": n_load,
        "num_reduction": n_red,
        "autotune_hints": (
            (AutotuneHint.SCALAR_ACCUMULATORS,) if plan.scalar_accumulators else ()
        ),
        "no_x_dim": bool(plan.generalized and plan.no_x_dim),
    }
    chunk = next((g.chunk for g in real.grid if g.chunk is not None), None)
    if chunk is not None and plan.kernel_kwargs.get("mix_order_reduction"):
        meta["RSPLIT_SIZE"] = int(chunk)
    if scores:
        meta["tiling_scores"] = scores
    if plan.min_blocks:
        meta["min_blocks"] = dict(plan.min_blocks)
    if plan.strict_rblock is not None:
        meta["strict_reduction_rblock"] = plan.strict_rblock
    if features is not None:
        args = (features, plan.tiling, scores, plan.persistent)
        try:
            with unguarded_split():
                persistent_rblock = TritonKernel.wants_persistent_rblock(*args)
        except Exception:
            # the rule reads Inductor's memory stats of the tiling, which a
            # tiling of the tree's own (a peeled 1025-wide piece under a
            # 1024 tile: CantSplit) does not have; no persistent-RBLOCK
            # config then, as for the kernels Inductor's generator refuses
            persistent_rblock = False
        if persistent_rblock:
            meta["add_persistent_rblock"] = True
    return meta


def floored_candidates(plan: Any) -> list[dict[str, int]]:
    """The config generator's candidates as the runtime runs them: every
    block raised to the plan's floors (_enforce_reduction_config_block_
    minimums on inductor_meta's min_blocks and the tile constants), the
    tile keys dropped, duplicates folded. var_mean_84dec355d0a4: a
    candidate of R1_BLOCK 4 under a lane floor of 16 was priced at 4 and
    run at 16, a config in neither list."""
    if plan.configs is None:
        return []
    tiles = {f"{p.upper()}BLOCK": b for p, b in plan.tile_blocks.items()}
    floors = {**plan.min_blocks, **tiles}
    # an ordered sum's step is the one R0_BLOCK its text is spelled at
    # (triton_heuristics._reduction_configs pins Inductor's list the same way)
    pin = {} if plan.strict_rblock is None else {"R0_BLOCK": plan.strict_rblock}
    out: list[dict[str, int]] = []
    seen: OrderedSet[tuple[tuple[str, int], ...]] = OrderedSet()
    for c in candidates(plan.configs):
        floored = {
            k: pin.get(k, max(v, floors[k]) if k in floors else v)
            for k, v in c.items()
            if k not in tiles
        }
        key = tuple(sorted(floored.items()))
        if key not in seen:
            seen.add(key)
            out.append(floored)
    return out


def block_pins(grid: list[GridDim], looped: OrderedSet[Dim]) -> dict[str, int]:
    """Prefix -> the one block the kernel is correct at. A chunked grid dim
    held as the program's tile reduces its chunk inside the tile and stores
    the partial at slot `program id` of `ceil(extent / chunk)` slots: a wider
    block leaves slots unwritten, a narrower one writes past them. A Loop over
    the dim (Inductor's mix-order kernel) walks its RSPLIT_SIZE rows at any
    block."""
    return {
        g.dim.name: int(g.chunk)
        for g in grid
        if g.chunk is not None and g.dim not in looped
    }


def check_block_pins(
    pins: dict[str, int],
    size_hints: dict[str, int],
    inductor_meta: dict[str, Any],
    configs: list[dict[str, int]] | None,
) -> None:
    """Raise unless every config the runtime can run keeps the pinned blocks:
    the size hint caps the runtime's generators and coordinate descent, the
    min_blocks floor holds them from below, and an explicit list (floored by
    the runtime, never capped) or a frozen config (run as written) names the
    pin in every entry."""
    floors = inductor_meta.get("min_blocks") or {}
    frozen = inductor_meta.get("frozen_config")
    ran = (configs or []) + ([frozen] if frozen else [])
    for prefix, pin in pins.items():
        block = f"{prefix.upper()}BLOCK"
        hint, floor = size_hints.get(prefix), floors.get(block)
        off = [c for c in ran if c.get(block) != pin]
        if hint != pin or floor != pin or off or configs == []:
            raise AssertionError(
                f"schedule_tree: {block} is pinned to its chunk {pin} (one partial "
                f"slot per program): size hint {hint}, floor {floor}, configs {off}"
            )


def config_lists(
    real: Realization, device: Any, n_load: int, n_red: int
) -> tuple[list[dict[str, int]], list[dict[str, int]], list[dict[str, int]]]:
    """(the generator's candidates, Inductor's own configs for the hints,
    the list the kernel is emitted with). Inductor's: its reduction or
    persistent reduction generator on `kernel_meta_for_configs`, put through
    the plan's floors (min_blocks and the tile constants, as the runtime
    enforces them) with the tile kwargs dropped; [] when its generator does
    not name the kernel's trees (a z grid, a third reduce tree). The emitted
    list is the union under max_autotune; otherwise `default_list` on a
    persistent kernel and `looped_list` on a looped one. On a persistent
    kernel each of the generator's entries follows again at one warp.
    ST_LIST_RULE is a probe switch: `short` emits a persistent kernel's list
    as `short_list` of `default_list`, `step_a` puts looped kernels back on
    `default_list`.
    `device` is a DeviceProperties or a torch device."""
    from ..runtime.hints import DeviceProperties
    from ..runtime.triton_heuristics import (
        _enforce_reduction_config_block_minimums,
        _persistent_reduction_configs,
        _reduction_configs,
    )

    plan = real.inductor
    tiles = {f"{p.upper()}BLOCK": b for p, b in plan.tile_blocks.items()}
    floors = {**plan.min_blocks, **tiles}
    pins = block_pins(real.grid, real.looped)
    pin_blocks = {f"{p.upper()}BLOCK": b for p, b in pins.items()}

    def pinned(cfgs: list[dict[str, int]]) -> list[dict[str, int]]:
        return [c for c in cfgs if all(c.get(k) == b for k, b in pin_blocks.items())]

    own = pinned(floored_candidates(plan))
    full_list = plan.configs is None or plan.configs.max_autotune
    rule = os.environ.get("ST_LIST_RULE")
    short = not full_list and plan.persistent and rule == "short"
    sv = V.graph.sizevars
    hints = {
        d.name: next_power_of_2(int(sv.optimization_hint(d.extent))) for d in real.dims
    }
    # Inductor's generator on the tile the kernel is emitted with (the
    # Adapter's size hint), not the dim's extent: its x blocks stop at the hint
    hints.update(pins)
    # the kernel's size_hints (Adapter.size_hints), before the persistent
    # generator's one r0_ hint replaces the reduce trees
    sizes = {**hints, **{p: next_power_of_2(b) for p, b in pins.items()}}
    if plan.persistent_hint is not None:
        for p in [p for p in hints if prefix_is_reduction(p)]:
            hints.pop(p)
        hints["r0_"] = plan.persistent_hint
    # Inductor's reduction generator names x and y blocks and r0_ / r1_
    # (never ZBLOCK): with a z tree there is no list to be a superset of
    if "z" in hints or any(
        prefix_is_reduction(p) and p not in ("r0_", "r1_") for p in hints
    ):
        return own, [], short_list(own, sizes, plan.configs) if short else own
    meta = kernel_meta_for_configs(real, n_load, n_red)
    if meta.get("no_x_dim"):
        hints["x"] = 1
    if not isinstance(device, DeviceProperties):
        device = DeviceProperties.create(device)
    triton_meta = {"device": device, "signature": {}}
    if plan.persistent:
        cfgs = _persistent_reduction_configs(
            hints, meta["reduction_hint"], meta, triton_meta
        )
    else:
        cfgs = _reduction_configs(
            size_hints=hints, inductor_meta=meta, triton_meta=triton_meta
        )
    enforced: list[Any] = _enforce_reduction_config_block_minimums(
        copy.deepcopy(cfgs), hints, {"min_blocks": floors}
    )
    theirs = [
        {
            **{k: v for k, v in c.kwargs.items() if k not in tiles},
            "num_warps": c.num_warps,
            "num_stages": c.num_stages,
        }
        for c in enforced
    ]
    theirs = pinned(theirs)
    seen = OrderedSet([tuple(sorted(c.items())) for c in own])
    union = own + [c for c in theirs if tuple(sorted(c.items())) not in seen]
    out = union
    if not full_list:
        looped = not plan.persistent and rule != "step_a"
        out = looped_list(own, theirs) if looped else default_list(own, theirs)
    if short:
        return own, theirs, short_list(out, sizes, plan.configs)
    if plan.persistent:
        # warps are an axis of their own on a persistent kernel: every
        # block setting the planner lists is offered again at one warp
        for c in own:
            if (one := {**c, "num_warps": 1}) not in out:
                out = [*out, one]
    return own, theirs, out


def short_list(
    out: list[dict[str, int]], hints: dict[str, int], inp: ConfigInputs
) -> list[dict[str, int]]:
    """A persistent kernel's list under ST_LIST_RULE=short:
    `out`'s first three block and warps settings, then the first entry's
    blocks at the register-full X block at one warp and at two. Register-full:
    the largest power-of-two X block, from the X floor up to the x hint, whose
    program is REGS_PER_THREAD elements a thread or under; another dim counts
    the block the first entry names for it, its size hint (`hints`, the
    kernel's size_hints) without one. The first entry's X block when the grid
    pins x or the kernel has no x dim. The tuner compiles every entry at first
    call."""

    def key(c: dict[str, int]) -> tuple[tuple[str, int], ...]:
        return tuple(sorted((k, v) for k, v in c.items() if k != "num_stages"))

    out = [c for i, c in enumerate(out) if key(c) not in map(key, out[:i])]
    if not out:
        return out
    first = out[0]
    blocks = {k: v for k, v in first.items() if k.endswith("BLOCK") and k != "XBLOCK"}
    named = OrderedSet(k[: -len("BLOCK")].lower() for k in blocks)
    rest = math.prod(blocks.values()) * math.prod(
        n for p, n in hints.items() if p != "x" and p not in named
    )
    x_hint = next((hint for p, hint, pin in inp.grid if p == "x" and pin is None), 0)
    listed = out[:3]
    for warps in (1, 2):
        full = {**first, "num_warps": warps, "num_stages": 1}
        if "XBLOCK" in first and x_hint and not inp.no_x_dim:
            x = min(inp.floors.get("x") or 1, x_hint)
            while x * 2 <= x_hint and x * 2 * rest <= REGS_PER_THREAD * 32 * warps:
                x *= 2
            full["XBLOCK"] = x
        if all(key(c) != key(full) for c in listed):
            listed.append(full)
    return listed


def default_list(
    own: list[dict[str, int]], theirs: list[dict[str, int]]
) -> list[dict[str, int]]:
    """The autotune list without max_autotune, for the kernels config_lists
    routes here: the entries the analysis names rather than the generator's
    enumeration. The primary first (every nest at its widest block under the
    floors and the per-thread budget, the grid block by bytes in flight);
    then the ones in `own` that differ from it in what matters: the warps
    axis alone, or one block at half with the warps kept; then Inductor's own
    picks for these hints. The generator's full alternates (a quarter and a
    sixteenth, every grid block, stages) only under max_autotune. Not capped
    at Inductor's list length: Inductor offers one config under a reduction
    hint, and a one-entry tree list left 19 of 109 BB rows 1.1x-1.6x behind
    coordinate descent (agent_space/LIST_POLICY_CD.md); this list closes 15 of
    them. The list is only as complete as `own`: configs.candidates keeps six
    persistent / eight looped entries ahead of this selection, a generated
    half-block variant may recompute its warps (then it is not a one-field
    neighbour), and kernels config_lists cannot name (a z grid, an unsupported
    reduction tree) keep the generator's list (TODO.md 5). The runtime
    compiles every entry at first call: on the internal corpus a 13-entry
    list on one tree kernel cost ~2 s of compile over Inductor's."""
    primary = own[0] if own else None

    def differs_only_in(c: dict[str, int], keys: tuple[str, ...]) -> bool:
        return (
            c != primary
            and all(c.get(k) == v for k, v in primary.items() if k not in keys)
            and OrderedSet(c) == OrderedSet(primary)
        )

    def halves_a_block(c: dict[str, int]) -> bool:
        blocks = [k for k in primary if k.endswith("BLOCK")]
        return (
            differs_only_in(c, tuple(blocks))
            and sum(c[k] != primary[k] for k in blocks) == 1
            and any(2 * c[k] == primary[k] for k in blocks)
        )

    ranked = (
        ([primary] if primary else [])
        + [c for c in own[1:] if differs_only_in(c, ("num_warps",))]
        + [c for c in own[1:] if halves_a_block(c)]
        + list(theirs)
    )
    out: list[dict[str, int]] = []
    seen: OrderedSet[tuple[tuple[str, int], ...]] = OrderedSet()
    for c in ranked:
        key = tuple(sorted(c.items()))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def looped_list(
    own: list[dict[str, int]], theirs: list[dict[str, int]]
) -> list[dict[str, int]]:
    """A looped kernel's autotune list without max_autotune: the generator's
    entries, one per block and warps setting, then Inductor's picks not yet
    listed, six in all. `default_list` keeps of the generator's entries only
    one-field neighbours of the primary, and a looped kernel's best cell is
    often a deeper cut of the reduction block at other warps (BB
    sum_281f473c7326 on H100: R0_BLOCK 64 at 8 warps 55 us against 71 us at
    the best entry `default_list` names; scored on the stored cells of the
    core looped kernels in st-cfg2 agent_space/t07/looplist)."""
    out: list[dict[str, int]] = []
    seen: OrderedSet[tuple[tuple[str, int], ...]] = OrderedSet()
    for c in own + theirs:
        key = tuple(sorted((k, v) for k, v in c.items() if k != "num_stages"))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out[:6]


def rides_inductor(real: Realization) -> bool:
    """The kernel's launch list is Inductor's static rule (`launch_configs`):
    it has no config inputs or no reduce tree (TritonKernel's
    inside_reduction: a kernel with reduce trees, whatever its members'
    kinds)."""
    sv = V.graph.sizevars
    reduce_trees = any(
        prefix_is_reduction(d.name) and int(sv.optimization_hint(d.extent)) != 1
        for d in real.dims
    )
    return real.inductor.configs is None or not reduce_trees


class BodyFacts(NamedTuple):
    """What Inductor's generators read of a kernel that exists only once its
    body is emitted. The priced list is made without them, so a kernel riding
    Inductor's rule with any of them set can launch a config the model did
    not price (st-astra/INHERITED.md)."""

    min_elem_per_thread: int = 0  # the fp8 cast's legality floor
    # the emitted body's hints (a carry read after its loop, a bucketize's one
    # per thread); None before emission: the plan's scalar-accumulator estimate
    autotune_hints: tuple[AutotuneHint, ...] | None = None
    # a re-emitted node only (InductorPlan.reemit: Inductor's text, list
    # included): the signature's names, of which Inductor's reduction rule
    # counts the size symbols
    signature: tuple[str, ...] = ()
    # the emitted body's load statements (TritonKernel.num_load); None before
    # emission: the caller's count of loaded buffers
    num_load: int | None = None


def launch_configs(
    real: Realization,
    device: Any,
    n_load: int,
    n_red: int,
    pointers: int,
    body: BodyFacts = BodyFacts(),
) -> tuple[str, list[dict[str, Any]], str]:
    """(kind, list, why): the configs a tree kernel is launched with, for
    every kind. The decorator (launch.kernel) names this list and the cost
    model prices it; no heuristic of Inductor's runtime runs on the way. A
    kernel with config inputs and reduce trees: `config_lists`. Any other
    (pointwise, an Inductor-shaped reduction, the mix-order plan) rides
    Inductor's static rule for now (st-astra/INHERITED.md): its generator on
    the realization's hints and `kernel_meta_for_configs`, the square-tile
    test on `pointers` buffers, raised to the plan's floors. What the runtime's
    wrappers did to a list is done here: the mix-order split's blocks, and
    in deterministic mode Inductor's one pick. `body` is the emitter's; the
    cost model prices the list without it. ([], why) when the generator does
    not name the kernel's trees or raises."""
    from ..codegen.triton_utils import select_tile_hint
    from ..runtime import triton_heuristics as th
    from ..runtime.hints import DeviceProperties

    plan = real.inductor
    sv = V.graph.sizevars
    extents = {d.name: int(sv.optimization_hint(d.extent)) for d in real.dims}
    reduce_trees = any(prefix_is_reduction(p) and n != 1 for p, n in extents.items())
    heuristic = "pointwise"
    if reduce_trees:
        heuristic = "persistent_reduction" if plan.persistent else "reduction"
    if not rides_inductor(real):
        out = config_lists(real, device, n_load, n_red)[2]
        cfgs = th._explicit_configs(out)
        meta = kernel_meta_for_configs(real, n_load, n_red)
        kept = OrderedSet(
            id(c) for c in th.filter_reduction_configs_for_determinism(meta, cfgs)
        )
        return heuristic, [e for e, c in zip(out, cfgs) if id(c) in kept], ""
    # TritonKernel's size_hints: the reduce trees only inside a reduction,
    # a pinned grid dim's its chunk (Adapter.size_hints)
    hints = {
        p: next_power_of_2(n)
        for p, n in extents.items()
        if reduce_trees or not prefix_is_reduction(p)
    }
    pins = block_pins(real.grid, real.looped)
    hints.update({p: next_power_of_2(b) for p, b in pins.items() if p in hints})
    if plan.persistent_hint is not None:
        hints = {p: n for p, n in hints.items() if not prefix_is_reduction(p)}
        hints["r0_"] = plan.persistent_hint
    rtrees = [p for p in hints if prefix_is_reduction(p)]
    if (rtrees and "z" in hints) or any(p not in ("r0_", "r1_") for p in rtrees):
        why = f"Inductor's generators do not name the trees {sorted(hints)}"
        return heuristic, [], why
    try:
        meta = kernel_meta_for_configs(real, n_load, n_red)
        if body.autotune_hints is not None:
            meta["autotune_hints"] = body.autotune_hints
        if body.num_load is not None:
            meta["num_load"] = body.num_load
        hint = meta["reduction_hint"]
        if meta.get("no_x_dim"):
            hints["x"] = 1
        if not isinstance(device, DeviceProperties):
            device = DeviceProperties.create(device)
        # no size-symbol names for a decision's take: reduction() counts them
        # into num_dynamic, a register workaround the tree's list does not ride
        names = dict.fromkeys(body.signature)
        triton_meta = {"device": device, "signature": names}
        if heuristic == "persistent_reduction":
            cfgs = th.persistent_reduction(
                hints, hint, triton_meta, None, meta, return_configs=True
            )
        elif heuristic == "reduction":
            cfgs = th.reduction(
                hints, hint, triton_meta, None, meta, return_configs=True
            )
        else:
            # the signature's non-constexpr args: the buffers and the numels
            tile = select_tile_hint(hints, [None] * (pointers + len(hints)))
            cfgs = th.pointwise(
                hints,
                triton_meta,
                tile,
                min_elem_per_thread=body.min_elem_per_thread,
                inductor_meta=meta,
                return_configs=True,
            )
        # the generators return before cached_autotune, which raises the list
        # to the meta's floors and folds its duplicates before it times it
        floors = th._enforce_reduction_config_block_minimums
        timed = th.unique_configs(floors(cfgs, hints, meta))
    except Exception as e:
        log.debug("schedule_tree: Inductor's generator raised", exc_info=True)
        why = f"Inductor's generator raised {type(e).__name__}: {e}"[:160]
        return heuristic, [], why
    out = [
        {**c.kwargs, "num_warps": c.num_warps, "num_stages": c.num_stages}
        for c in timed
    ]
    return heuristic, out, ""


# the decline of a bounded tile whose 32-bit index width has no bounds to
# test a call against: codegen_tree_node makes the form again in 64 bits
NO_INDEX_BOUNDS = "no int32 bounds on a bounded tile's index arithmetic"


class Adapter(TritonKernel):
    """TritonKernel hosting the ops handler, CSE, args and indexing for a
    Program; its range trees are the Program's dims, and its prologue, body
    and assembly are the Emitter's."""

    def __init__(self, prog: Program, real: Realization) -> None:
        self.prog = prog
        self.real = real
        # Inductor-shaped: Inductor's text (its section order, flattened
        # reduction index, store placement); the generalized branch takes
        # Inductor's dims, kwargs and decorator with the tree's body rules
        self.parity = not real.inductor.generalized
        # a dims-less Value (a whole tree's reduce, a constant, a scalar load,
        # anything derived from them) as a 0-d Triton value in a generalized
        # kernel: a [1, 1, 1] tensor carries the layout of the tree that made
        # it and a sibling tree's consumer converts the broadcast operand
        # through shared memory, 2048 wide (mbl_feed's `_8`: 159 -> 15 us).
        # CUDA only (Inductor keeps shape=[] off ROCm), Triton with
        # tensor.item (3.8: tl.reshape(x, []) routes to it)
        self.active: OrderedSet[str] = OrderedSet()  # prefixes live in the region
        self.tree_env: Env | None = None  # the env being emitted
        self.root: Env | None = None
        # dims are named by Inductor's prefixes; numels and kwargs are the
        # realization's (Inductor's own, or its rules per loop path)
        # Triton's tensor axis per dim (None: a scalar grid dim), from the
        # dim names and the plan: the IR does not carry it
        self.axis = {d: tensor_axes(real)[d.name] for d in prog.dims}
        numels, kwargs = real.inductor.tiling, real.inductor.kernel_kwargs
        if config.triton.enable_pdl:
            # TritonKernel writes the PDL wait and launch into buffers the
            # Emitter does not bind (body, post_loop_combine); their place
            # among the tree's sections is not designed
            raise NotImplementedError(
                "schedule_tree: programmatic dependent launch (PDL) placement"
            )
        super().__init__(numels, **kwargs)
        # a bounded tile's 32-bit width rests on the launch's test of the
        # call's sizes (SiblingNestFeatures): every index expression the text
        # prints is recorded in ks32_sites, and the decorator hands the test
        # the bounds none of them leaves int32 under
        features = kwargs["features"]
        tested = isinstance(features, SiblingNestFeatures) and features.index_tested()
        self.index_tested = tested
        if real.inductor.generalized:
            self.no_x_dim = real.inductor.no_x_dim
            self.min_blocks = dict(real.inductor.min_blocks)
        # the shadow record's lists: the generator's own, the ones Inductor's
        # generator would have produced, and the one the decorator names
        self.tree_configs: list[dict[str, int]] | None = None
        self.inductor_configs: list[dict[str, int]] | None = None
        self.launch_list: list[dict[str, Any]] | None = None
        # the listed configs a guard refuses (cost.refused_configs): listed last
        self.refused: list[dict[str, int]] = []
        # the cells listed behind the list (cost.added_configs)
        self.added: list[dict[str, int]] = []
        # the kernel spells an ordered float sum's adds (Emitter.pair_tree):
        # the decorator turns Triton's fp fusion off
        self.keeps_order = False
        chunk = next((g.chunk for g in prog.grid if g.chunk is not None), None)
        if chunk is not None and kwargs.get("mix_order_reduction"):
            # the chunked grid dim's rows per program: TritonKernel's
            # RSPLIT_SIZE spellings (header, signature, inductor_meta, grid)
            self.rsplit_size = int(chunk)
        # the Emitter's root buffer, until codegen_body splices it
        self.tree_body: IndentedBuffer | None = None
        # a combo sub-kernel's op trace names a buffer by the argument its
        # line spelled; the Emitter declares every param up front, so
        # KernelArgs.input would hand back the out_ptr of a storage the kernel
        # also writes where Inductor's load, recorded before the store, got
        # an in_ptr
        self.trace_ptr: dict[str, str] = {}

    def construct_range_trees(
        self, pid_cache, inside_reduction, is_reduction, numels, no_x_dim
    ):
        trees = []
        for i, d in enumerate(self.prog.dims):
            prefix = d.name
            grid = self.prog.grid_dims
            grid_dim = grid.index(d) if d in grid else None
            trees.append(
                IterationRangesRoot(
                    f"{prefix}index",
                    d.extent,
                    prefix,
                    i if grid_dim is None else grid_dim,
                    self,
                    pid_cache or {},
                    is_loop=self.prog.is_loop(d),
                    tensor_dim=self.axis[d],
                    grid_dim=grid_dim,
                    has_zdim="z" in numels,
                )
            )
        if self.real.inductor.combo and not any(
            prefix_is_reduction(d.name) for d in self.prog.dims
        ):
            # a combo sub-kernel keeps Inductor's unit r tree: ComboKernel
            # writes `r0_numel = 1` from it (codegen_static_numels_sub_kernel
            # has no inside_reduction guard); no program dim spans it
            trees.append(
                IterationRangesRoot(
                    "r0_index",
                    sympy.S.One,
                    "r0_",
                    len(trees),
                    self,
                    pid_cache or {},
                    is_loop=False,
                    tensor_dim=None,
                    grid_dim=None,
                    has_zdim="z" in numels,
                )
            )
        return trees

    @property
    def loop_prefixes(self) -> OrderedSet[str]:
        """Not cached: a LoopIR pass may run between construction and emission
        (the range trees' is_loop is the one thing fixed at construction)."""
        return OrderedSet(d.name for d in self.prog.loop_dims())

    def get_load_buffer(self, indexing: Any) -> IndentedBuffer:
        """TritonKernel's section for a load or a bounds check: after the mask
        or index value it depends on (compute), else with the loads. Hoisting
        out of a loop is the program's decision (the Lowering's anchor), not
        a buffer's: TritonKernel's `body` stays unbound here, and the Emitter
        checks it empty."""
        if indexing.has_indirect() or indexing.has_tmpmask():
            return self.compute
        return self.loads

    def create_constant_mask(self, entry: Any) -> str:
        """A scalar grid dim's all-true mask as a broadcastable [1, ..., 1]
        tile on the generalized branch: sibling nests' tiles multiply into
        the dense tile Inductor spells it over (MLA's three tiles exceed
        Triton's tensor numel), and the mask's lanes are all true either way."""
        if self.real.inductor.generalized and entry.tensor_dim is None:
            ones = ", ".join(["1"] * self.triton_tensor_ndim())
            return f"{entry.mask_name()} = tl.full([{ones}], True, tl.int1)"
        return super().create_constant_mask(entry)

    @property  # TritonKernel's is a cached_property
    def add_persistent_rblock(self) -> bool:
        """Inductor's 2-D looped-reduction heuristic simulates its node
        schedule over the kernel's tiling; a member whose rows are the grid
        (the split move's column sum) has no such mapping: the flag stays off."""
        try:
            with unguarded_split():
                return super().add_persistent_rblock
        except CantSplit:
            return False

    def size_hints(self) -> dict[str, int]:
        hints = super().size_hints()
        for g in self.prog.grid:
            if g.chunk is not None and g.dim not in self.prog.loop_dims():
                # the tile over the dim is its chunk: hint cap + min_blocks floor
                hints[g.dim.name] = next_power_of_2(int(g.chunk))
        return hints

    def _tile_constants(self) -> dict[str, int]:
        return {
            f"{p.upper()}BLOCK": b for p, b in self.real.inductor.tile_blocks.items()
        }

    def kernel_signature(self) -> tuple[list[ArgName], list[Any], list[str]]:
        """A looped generalized kernel's tile blocks are body constants
        (codegen_static_numels), not constexpr arguments."""
        argdefs, signature, mutated = super().kernel_signature()
        consts = self._tile_constants()
        if consts:
            argdefs = [a for a in argdefs if a.name not in consts]
            signature = [
                a
                for a in signature
                if not (isinstance(a, ConstexprArg) and a.name in consts)
            ]
        return argdefs, signature, mutated

    def _implied_divisible(self, signature: list[Any]) -> tuple[int, ...]:
        """Size args the shape env's guards already make multiples of 16 but
        the sizevars cannot see: a view's x.view(s // 32, 32, ...) guards
        s == 32*(s//32), never Mod(s, 32) == 0, so config_of leaves a
        transposed store's stride ks0 unhinted. The tree's comparator proves
        it; no guard is added. A parity kernel keeps Inductor's metadata."""
        if self.parity:
            return ()
        sv, cmp = V.graph.sizevars, Cmp()
        return tuple(
            i
            for i, arg in enumerate(signature)
            if isinstance(arg, SizeArg)
            and isinstance(arg.expr, sympy.Expr)
            and arg.expr.free_symbols
            and not sv.statically_known_multiple_of(arg.expr, 16)
            and cmp.divides(16, arg.expr)
        )

    def ks32_enabled(self) -> bool:
        return config.triton.ks32 or config.triton.schedule_tree_ks32

    def index_to_str(self, index: sympy.Expr) -> str:
        if self.index_tested and not isinstance(index, list):
            self.ks32_sites.append(self.rename_indexing(index))
        return super().index_to_str(index)

    def narrow_index_str(self, index: sympy.Expr, address: bool = False) -> str | None:
        if self.index_tested and address:
            # the whole address, ahead of the part TritonKernel records and
            # entry_def_lines reads back as the last site
            self.ks32_sites.append(self.rename_indexing(index))
        return super().narrow_index_str(index, address)

    def codegen_kernel(self, name: str | None = None) -> str:
        src = super().codegen_kernel(name)
        if self.index_tested:
            # one build, the 32-bit one: its bounds are the launch's test
            self.divisible_twin = None
            for size in self._ks32_names():
                generic = f"{size}_32 = {size}\n"
                if src.count(generic) != 1:
                    raise AssertionError(
                        f"schedule_tree: {size}_32 defined {src.count(generic)} times"
                    )
                src = src.replace(generic, f"{size}_32 = {size}.to(tl.int32)\n")
        return src

    def _get_persistent_reduction_block(self, rnumel: Any) -> int:
        bounds = self.real.inductor.tile_bounds
        for tree in self.range_trees if bounds else ():
            if tree.prefix in bounds and tree.numel == rnumel:
                return bounds[tree.prefix]
        return super()._get_persistent_reduction_block(rnumel)

    def codegen_static_numels(self, code: IndentedBuffer) -> None:
        super().codegen_static_numels(code)
        for name, block in self._tile_constants().items():
            if self.real.inductor.wide_side_pieces and self.persistent_reduction:
                continue  # TritonKernel already declared the persistent blocks.
            code.writeline(f"{name}: tl.constexpr = {block}")

    def heuristics_decorator(
        self,
        size_hints: dict[str, int],
        signature: list[Any],
        triton_meta: Any,
        inductor_meta: dict[str, Any],
    ) -> str:
        """Every tree kernel's decorator names its configs: `launch_configs`,
        the list the cost model prices. TritonKernel's decorator, which
        leaves the list to Inductor's runtime, is never reached; the runtime
        keeps its floors, cache and tuning, and its rblock scaling only for a
        re-emitted node (launch.py)."""
        if self.keeps_order:
            # LLVM's contraction would fold a multiply into an add of the
            # sum (one rounding where eager has two); the switch is the
            # compile's, so every float op of the kernel keeps its rounding
            triton_meta["enable_fp_fusion"] = False
        extra = self._implied_divisible(signature)
        if extra:
            triton_meta["configs"] = [
                config_of(
                    signature,
                    skip_cpp_wrapper_input_tensor_alignment=True,
                    pointer_range_override=self.pointer_range_override(),
                    divisible_by_16_extra=extra,
                )
            ]
        plan = self.real.inductor
        if plan.tile_bounds:
            # the text is right only on a call within its tiles: the test
            # travels with it, on its own numel arguments (launch.FITS_KEY)
            fits: dict[str, Any] = {f"{p}numel": b for p, b in plan.tile_bounds.items()}
            passed = [a.name for a in signature if isinstance(a, SizeArg)]
            if any(n not in passed for n in fits):
                raise AssertionError(f"schedule_tree: {fits} not among {passed}")
            if self.index_tested:
                # the box over the symbolic sizes and numels inside which no
                # recorded expression, nor a product or sum within one, leaves
                # int32 (_ks32_interval): a size is tested on both sides (it
                # divides), a numel from zero up to its tile at most
                ranges = self._ks32_ranges(signature)
                if not ranges:
                    raise NotImplementedError(NO_INDEX_BOUNDS)
                if any(n not in ranges for n in fits):
                    raise AssertionError(f"schedule_tree: {fits} not among {ranges}")
                fits = {
                    n: (lo, hi) if n.startswith("ks") else (0, min(hi, fits.get(n, hi)))
                    for n, (lo, hi) in ranges.items()
                }
                # the prologue's rnumel, the numels' product, is no site
                reduced = [t for t in self.range_trees if t.is_reduction]
                most = [
                    fits[n][1] if (n := f"{t.prefix}numel") in fits else int(t.numel)
                    for t in reduced
                ]
                if math.prod(most) > torch.iinfo(torch.int32).max:
                    raise NotImplementedError(NO_INDEX_BOUNDS)
            inductor_meta[FITS_KEY] = fits
        pins = block_pins(self.prog.grid, self.prog.loop_dims())
        loads = OrderedSet(
            s.buf.name for s in walk(self.prog.body) if isinstance(s, Load)
        )
        device, n_red = triton_meta["device"], self.prog.n_reductions
        # the buffers: the square-tile rule counts them, not the symbol args
        buffers = sum(not isinstance(a, (SizeArg, ConstexprArg)) for a in signature)
        hints, n_stmts = tuple(self.autotune_hints), inductor_meta["num_load"]
        names = tuple(triton_meta["signature"]) if plan.reemit else ()
        body = BodyFacts(self.min_elem_per_thread, hints, names, n_stmts)
        heuristic, configs, why = launch_configs(
            self.real, device, len(loads), n_red, buffers, body
        )
        bounds, added = plan.max_blocks, self.added
        if bounds:
            if size_hints.get("x") != bounds["XBLOCK"]:
                # coordinate descent caps a block at its size hint
                raise AssertionError(
                    f"schedule_tree: x bound {bounds} is not the hint {size_hints}"
                )
            # the kernel carries its bound: no config whose block does not
            # divide it is listed, and the tuner refuses one of any other origin
            inductor_meta[MAX_BLOCKS_KEY] = dict(bounds)
            configs = [c for c in configs if not over_bound(c, bounds)]
            added = [c for c in added if not over_bound(c, bounds)]
        refused = [c for c in configs if c in self.refused]
        tail: list[dict[str, Any]] = []
        if 0 < len(refused) < len(configs):
            # a guard is an estimate: the first cells it refuses follow the
            # feasible ones and are still compiled and timed
            tail = refused[:REFUSED_TAIL]
            configs = [c for c in configs if c not in refused]
            if tail:
                inductor_meta[REFUSED_KEY] = len(tail)
        if heuristic != self._get_heuristic() or not configs:
            raise AssertionError(
                f"schedule_tree: no launch list for a {self._get_heuristic()} "
                f"kernel: the planner's is {heuristic} {configs} ({why})"
            )
        # the list stands as it is, in its order; the added cells follow it
        configs = configs + [c for c in added if c not in configs + tail] + tail
        self.launch_list = configs
        if (step := plan.ordered_step) is not None:
            # the text's adds are spelled at one row step: a list with any
            # other XBLOCK is not this kernel's
            off = [c for c in configs if c.get("XBLOCK") != step]
            if off:
                raise NotImplementedError(
                    f"schedule_tree: a pair tree over {plan.chunk} rows in steps of {step}: launch configs {off}"
                )
        if plan.configs is not None and self.inside_reduction:
            # the fingerprint: the generator's list and Inductor's, whatever
            # the emitted list keeps of each
            own, theirs, _ = config_lists(self.real, device, len(loads), n_red)
            self.tree_configs, self.inductor_configs = own, theirs
        check_block_pins(pins, size_hints, inductor_meta, configs)
        tma = inductor_meta.get("tma_min_block_sizes") or {}
        if any(c.get(k, n) < n for c in configs for k, n in tma.items()):
            raise AssertionError(
                f"schedule_tree: a launch config under the TMA minimums {tma}: {configs}"
            )
        hint = ""
        if self.inside_reduction:
            hint = self.features.get_reduction_hint(self.tiling_scores)
            hint = f"reduction_hint={hint},"
        if plan.reemit and config.triton.schedule_tree_emit_every_kernel:
            hint += " reemit=True,"
        if not config.triton.schedule_tree_spill_adjust:
            # written only when off: a default build's text carries no key
            inductor_meta[SPILL_ADJUST_KEY] = False
        return f"""
            from torch._inductor.schedule_tree import launch as tree_launch
            @tree_launch.{heuristic}(
                size_hints={size_hints!r}, {hint}
                configs={configs!r},
                filename=__file__,
                triton_meta={triton_meta!r},
                inductor_meta={inductor_meta!r}
            )
            @triton.jit
        """

    # TritonKernel writes rnumel/RBLOCK and the range-tree headers when it is
    # constructed; here Emitter.prologue writes them, per dim, into its Env.
    def codegen_range_tree(self):
        pass

    def codegen_body(self) -> None:
        """The Emitter's root buffer is the kernel body (TritonKernel.codegen_kernel
        and ComboKernel's sub-kernel codegen call this after the prologue, which
        the Emitter leaves empty)."""
        if self.tree_body is not None:
            self.body.splice(self.tree_body)
            self.tree_body = None

    def codegen_reduction_numels(self, buffer):
        pass

    def emit_entry(self, entry):
        # Inductor's entry emission: at an entry's first use, the symbols of
        # each index name-sorted (SIMDKernel.codegen_indexing, which also
        # replaces precomputed sizes); once per Env that binds its dim: a
        # loop-dim entry in each loop body that uses it, the rest at the top
        if self.tree_env is None or self.root is None:
            raise AssertionError("entries are emitted inside an Env")
        env = self.tree_env if entry.prefix in self.loop_prefixes else self.root
        if entry in env.emitted:
            return
        env.emitted.add(entry)
        for line in self.entry_def_lines(entry):
            env.header.writeline(line)

    def active_range_trees(self):
        return [t for t in self.range_trees if t.prefix in self.active]

    def _trace_kernel_arg(self, name, *, store):
        return self.trace_ptr.get(name) or super()._trace_kernel_arg(name, store=store)

    def _has_constant_mask(self, tree):
        # a combo sub-kernel's unit r tree is no program dim: masked (as
        # TritonKernel answers for it under is_combo_kernel), never asked
        return not self.real.tails.get(tree.prefix, True)


def _full(shape: str, val: Any, dtype: str) -> str:
    # Triton builds every literal equal to zero as the null value, so a
    # "-0.0" literal reads +0.0; the product keeps the sign
    if isinstance(val, float) and val == 0.0 and math.copysign(1.0, val) < 0:
        return f"(tl.full({shape}, 0.0, {dtype}) * -1.0)"
    return f"tl.full({shape}, {constant_repr(val)}, {dtype})"


class Emitter:
    """Walks a Program and drives the Adapter: writes the prologue per dim,
    binds index entries and masks, emits loops with carried accumulators,
    tile reductions and masked regions through TritonKernel's ops handler,
    assembles the kernel around the body, and emits the wrapper-side call."""

    def __init__(
        self,
        prog: Program,
        nodes: list[Any],
        real: Realization,
        inplace: bool = False,
        frozen: dict[str, Any] | None = None,
        refused: list[dict[str, int]] | None = None,
        added: list[dict[str, int]] | None = None,
    ) -> None:
        if real.inductor.wide_side_pieces:
            if real.inductor.combo:
                raise NotImplementedError("partition: wide sides in a combo kernel")
            if prog.partials:
                raise NotImplementedError("partition: wide sides with partials")
            if any(g.chunk is not None for g in prog.grid):
                raise NotImplementedError("partition: wide sides with a chunked grid")
            sides = real.inductor.wide_side_pieces
            private = OrderedSet(real.indices[a].dim for a in sides)
            if (
                not real.inductor.generalized
                or not private
                or any(
                    d in prog.grid_dims
                    or prog.is_loop(d)
                    or not isinstance(d.extent, (int, sympy.Integer))
                    or real.inductor.tile_blocks.get(d.name)
                    != next_power_of_2(int(d.extent))
                    for d in private
                )
            ):
                raise NotImplementedError("partition: non-fixed private tiles")
            for lp in walk(prog.body):
                if not isinstance(lp, Loop):
                    continue
                for st in walk(lp.body):
                    dims = OrderedSet(
                        d for v in (*defs(st), *reads(st)) for d in v.dims
                    )
                    if isinstance(st, (Load, Store)):
                        dims.update(prog.index_dims(st.index))
                    if private & dims:
                        raise NotImplementedError(
                            "partition: private tile under a sequential loop"
                        )
        self.p = prog
        # TritonKernel's outside_loop_vars: the CSE entries a loop close keeps
        # (every load's final var, a store's value outside the reduction, a
        # reduction's results); close_loop_cse drops every other entry
        self.outside: OrderedSet[Any] = OrderedSet()
        self.nodes = list(nodes)
        self.real = real
        self.inplace = inplace  # decide in-place updates (codegen, not planning)
        self.k = Adapter(prog, real)
        # the config the arbiter measured this kernel at, frozen into its
        # text (inductor_meta["frozen_config"]) for the codegen emission
        self.k.frozen_config = frozen
        self.k.refused = list(refused or [])
        self.k.added = list(added or [])
        # an ordered sum's adds are in the text (pair_tree): a multiply
        # contracted into one of them would round once where eager rounds twice
        ordered = (
            isinstance(s, Reduce) and s.order is not None for s in walk(prog.body)
        )
        self.k.keeps_order = any(ordered)
        self.tree_of = dict(zip(prog.dims, self.k.range_trees))
        self.inner = [d for d in prog.dims if d not in prog.grid_dims]
        # the chunked grid dim, if any (Inductor's mix-order kernel): its
        # loop, carries and partial stores take codegen_body's spellings
        self.chunked = next((g.dim for g in prog.grid if g.chunk is not None), None)
        self.posts: OrderedSet[Any] = OrderedSet()  # statements of chunk_posts()
        self.step_tail: tuple[Env, str] | None = None  # chunk step's increment
        # Inductor's flattened reduction index (rbase, roffset, rindex) is
        # part of its kernels; nothing here reads it, and the tree's tiles
        # may exceed Triton's tensor numel, so the tree's kernels omit it
        self.rflat = self.k.parity and bool(self.inner)
        self.val: dict[Any, Any] = {}
        self.entry: dict[Index, Any] = {}  # program slot -> range-tree entry
        # Loads of a buffer the program loads again later (the eviction rule)
        self.loaded_later: OrderedSet[int] = OrderedSet()
        self.producer: dict[Value, Any] | None = None  # value -> defining statement
        # seed -> [a replayed draw seen, a draw off the four-per-round helpers seen]
        self.draws: dict[Any, list[bool]] = {}
        self.ptr: dict[Param, str] = {}  # param -> kernel argument name
        self.sub: dict[sympy.Symbol, sympy.Symbol] = {}
        self.workspace: dict[
            Param, tuple[str, str, int]
        ] = {}  # workspace param -> (ptr arg, outer name, element offset)
        # the pooled byte workspace of partials of several dtypes: param ->
        # (byte offset, bytes), and the prologue's pointer casts
        self.ws_bytes: dict[Param, tuple[sympy.Expr, sympy.Expr]] = {}
        self.ws_casts: list[str] = []
        # loop-carried slots: the iter arg (and its init, when nothing else
        # reads it) are emitted under one `_accN` name; a Fold that is the
        # slot's yield and the iter arg's only use is written in place
        self.acc_name: dict[Value, str] = {}
        self.nacc = 0
        self.inplace_folds: OrderedSet[Value] = OrderedSet()
        # an ordered chunk loop's carry (its name) -> the levels of the pair
        # tree across the loop's steps
        self.tree_carries: dict[str, int] = {}
        self.inplace_yields: dict[Value, Value] = {}  # an Op yield -> its iter arg
        self.reduction_carries: OrderedSet[Value] = OrderedSet()  # Fold yields' results
        self.n_uses: Any = None
        self.entered: OrderedSet[Any] = (
            OrderedSet()
        )  # values broadcast on reduction entry

    # ---------------------------------------------------------------- kernel

    def block_name(self, d: Dim) -> str:
        return f"{d.name.upper()}BLOCK"

    @staticmethod
    def loads_in_scope(
        stmts: list[Any], scope: tuple[Any, Any]
    ) -> Iterator[tuple[Load, tuple[Any, Any]]]:
        """Every Load under `stmts` with its (enclosing Loop, enclosing Masked
        predicate), program order."""
        for st in stmts:
            if isinstance(st, Load):
                yield st, scope
            elif isinstance(st, Loop):
                yield from Emitter.loads_in_scope(st.body, (st, scope[1]))
            elif isinstance(st, Masked):
                yield from Emitter.loads_in_scope(st.body, (scope[0], st.pred))

    def address(self, s: Load | Store) -> sympy.Expr:
        """The address in the program's indices, indirect symbols bound."""
        return s.index.xreplace(self.sub)

    @contextlib.contextmanager
    def _ir_reads(self) -> Iterator[None]:
        """The in-place decision sees the lowered reads: a member's deps are
        the input addresses its body loads (Program.reads, in program slots,
        so two members' reads of one address compare equal), and a member
        that loads none of a buffer is not one of its pending users. The
        scheduler's deps would also count the loads the lowering decided
        dead (a partition piece outside its predicate: the pad column of a
        padded row), and a dead read of another address is what keeps a
        buffer from being overwritten in place by the row it covers. A
        whole-buffer dep (bucketize boundaries) stays: its loads go through a
        pointer the program does not record, and none is ever decided dead."""
        saved = {n: n.read_writes for n in self.nodes}
        users: dict[Any, list[Any]] = {}
        sched = self.nodes[0].scheduler
        for n, rw in saved.items():
            live: OrderedSet[Dep] = OrderedSet(
                MemoryDep(name, index, (), ())
                for name, index in self.p.reads.get(n.get_name(), ())
            )
            live |= (d for d in rw.reads if isinstance(d, StarDep))
            n.read_writes = ReadWrites(
                live, rw.writes, rw.index_exprs, rw.range_vars, rw.var_ranges
            )
            live_names = OrderedSet(d.name for d in live)
            for d in rw.reads:
                buf = sched.name_to_buf.get(d.name)
                if buf is None or d.name in live_names:
                    continue
                users.setdefault(buf, buf.users)
                buf.users = [u for u in buf.users if u.node is not n]
        try:
            yield
        finally:
            for n, rw in saved.items():
                n.read_writes = rw
            for buf, us in users.items():
                buf.users = us

    @contextlib.contextmanager
    def _replay_reads_kept(self) -> Iterator[None]:
        """A replay or a recomputed producer loads its inputs again, at any
        point of the text and under any predicate: no name of a storage one
        of them stands for is offered as an output's storage in this kernel."""
        sched = self.nodes[0].scheduler
        named = {**sched.name_to_buf, **sched.name_to_donated_buffer}
        kept = OrderedSet(storage_of(n, sched) for n in self.p.recompute_reads)
        held = [b for n, b in named.items() if kept and storage_of(n, sched) in kept]
        saved = [(b, b.users) for b in held]
        for b, users in saved:
            b.users = [dataclasses.replace(u, can_inplace=False) for u in users]
        try:
            yield
        finally:
            for b, users in saved:
                b.users = users

    def source(self, body_only: bool = False) -> str:
        """The kernel's text; `body_only`: a combo sub-kernel, whose root
        buffer the ComboKernel assembler takes (TreeComboKernel), the
        decorator, signature, static numels and blocks being its own."""
        k, p = self.k, self.p
        with k:
            if self.inplace:
                # a partial's member buffer is not this kernel's to store: the
                # wrapper finalize binds it after the launch (a renamed lowering
                # partial is never bound), so no input's storage can become it
                finalized = OrderedSet(q.renamed or b for b, q in p.partials.items())
                # a parity kernel takes Inductor's decisions on Inductor's deps
                ir_reads = contextlib.nullcontext() if k.parity else self._ir_reads()
                with self._replay_reads_kept(), ir_reads:
                    for n in self.nodes:
                        if not (n.get_buffer_names() & finalized):
                            n.decide_inplace_update()
                # backstop: a replay-read storage on either side of a reuse
                sched = self.nodes[0].scheduler
                kept = OrderedSet(storage_of(n, sched) for n in p.recompute_reads)
                inplaced = k.args.inplace_buffers.values()
                reuses = [b for b in inplaced if not isinstance(b, RemovedArg)]
                names = OrderedSet(n for b in reuses for n in b.other_names)
                hit = sorted(n for n in names if storage_of(n, sched) in kept)
                if hit:
                    raise NotImplementedError(
                        f"schedule_tree: in-place reuse of {hit}, read by a recomputed producer"
                    )
            for ix in p.indices:
                e = self.tree_of[ix.dim].lookup(ix.divisor, ix.length)
                self.entry[ix], self.sub[ix.sym] = e, e.symbol()
            k.active = OrderedSet(d.name for d in p.dims if not p.is_loop(d))
            k.num_reduction = p.n_reductions
            k.must_keep_buffers |= materialized(p)
            # a partial is its member's store (CSEProxy.store_reduction names
            # the buffer in Inductor's mix-order kernel): the member is one of
            # the kernel's ops, so a buffer only it reads is kernel-local; the
            # partial's own buffer is the wrapper finalize's to write. With an
            # absorbed split finalize the partial is keyed by the finalize's
            # output, whose op is not the member: name the member too
            ops = [n for q in p.partials.values() for n in (q.buf, q.renamed or q.buf)]
            k.store_buffer_names.update(ops)
            k.must_keep_buffers.update(ops)
            # inputs first: a read of a storage the kernel also overwrites
            # (mutation) must get its own in_ptr, as it does in Inductor where
            # the reader node is codegen'd before the writer; KernelArgs.input
            # would otherwise hand back the out_ptr registered for the write
            for prm in sorted(p.params, key=lambda q: q.role != "in"):
                self.declare(prm)
            self.plan_loops(p.body, uses(p.body))
            self.posts = self.chunk_posts()
            # Inductor's value ranges, replayed over the IR once, here, under
            # the kernel's guards (TritonKernel.__init__ has picked the index
            # dtype, as before BoundVars in Inductor): what CSEProxy's
            # indirect_indexing / check_bounds / masked read off
            # TritonKernel's variables under the Emitter
            self.rs = ranges(self.p)
            # a Load counts as "again" only when it is another load: the same
            # buffer at the same address, mask and other in the same CSE
            # scope (the enclosing loop and ops.masked predicate) is the line
            # Inductor's CSE merges (its count is net of hits); past a loop
            # close or under another predicate Inductor loads anew
            loads = list(self.loads_in_scope(p.body, (None, None)))
            self.loaded_later = OrderedSet(
                [
                    id(st)
                    for i, (st, scope) in enumerate(loads)
                    if any(
                        o.buf is st.buf
                        and not (
                            o.index == st.index
                            and o.mask is st.mask
                            and o.other == st.other
                            and o_scope == scope
                        )
                        for o, o_scope in loads[i + 1 :]
                    )
                ]
            )
            root = Env(None)
            k.root = k.tree_env = root
            self.prologue(root)
            self.region(root, p.body)
            k.tree_env = None
            # the per-step carries the lowering built (the hint is read off
            # them) against the decision TritonKernel takes on the same
            # features: a full-tile carry under use_scalar_accumulators, or
            # the reverse, is caught here, not by the census
            hinted = AutotuneHint.SCALAR_ACCUMULATORS in k.autotune_hints
            if k.parity and hinted != (k.use_scalar_accumulators and p.scalar_eligible):
                raise AssertionError(
                    f"schedule_tree: per-step carries {hinted}, "
                    f"use_scalar_accumulators {k.use_scalar_accumulators}"
                )
        # kernel-local buffers were removed on exit; the signature follows
        with V.set_kernel_handler(k):
            k.active = OrderedSet(d.name for d in p.dims)
            if not body_only:
                self.name_halves(root.code)
            k.tree_body = root.code
            if body_only and k.index_tested:
                raise AssertionError(
                    "schedule_tree: a tested index width, no decorator"
                )
            return root.code.getvalue() if body_only else k.codegen_kernel()

    def name_halves(self, code: IndentedBuffer) -> None:
        """A tile whose lane tree (the last tensor axis) is padded past one
        warp and reduced along it by sum or welford only is rewritten in
        `code` as named halves (split_tile); any other kernel, and a body
        split_tile does not know how to halve, keeps its text. Inductor's
        own kernels (parity) and combo sub-kernels are not respelled."""
        k, p = self.k, self.p
        last = k.triton_tensor_ndim() - 1
        lane = [d for d in self.inner if k.axis[d] == last and not p.is_loop(d)]
        if k.parity or not lane or not lane[0].extent.is_Integer:
            return
        (d,) = lane
        block = next_power_of_2(int(d.extent))
        if block <= LANES:
            return
        stmts = list(walk(p.body))
        reduces = [s for s in stmts if isinstance(s, Reduce) and d in s.axes]
        rtypes = ("sum", "welford_reduce", "welford_combine")
        if not reduces or any(s.rtype not in rtypes for s in reduces):
            return
        if any(v.dtype == torch.bool for s in reduces for v in values(s.value)):
            return  # tl.sum widens an int1 operand; the halves' `+` would not
        if any(isinstance(s, (Scan, Sort, LastLane)) for s in stmts):
            return
        lines = [li() if isinstance(li, DeferredLineBase) else li for li in code._lines]
        text = [t for li in lines if isinstance(li, str) for t in li.split("\n")]
        # a scalar grid dim's mask is all true (its block is the constant 1)
        true = [self.tree_of[g].mask_name() for g in p.grid_dims if k.axis[g] is None]
        res = split_lanes(text, d.name, block, last, tuple(true))
        if res is None or res[1] != len(reduces):
            return
        halved = iter(res[0])
        code._lines = [
            t
            for li in lines
            if li is not None
            for t in (
                [n for _ in li.split("\n") for n in next(halved)]
                if isinstance(li, str)
                else [li]
            )
        ]

    def declare_workspaces(self) -> None:
        """One KernelArgs.workspace call for every partial of the kernel
        (Inductor holds one workspace per kernel: a second spec cannot join
        it and its existing_arg assertion raises; each call names a new
        workspace_N and the planner's wrapper numbers them once). Partials
        of one dtype share a workspace of that dtype at element offsets;
        partials of several dtypes (a mean cross entropy's fp32 loss sum
        beside its int64 count, every HF LM loss) share a byte workspace,
        each at a 16-byte-aligned byte offset behind a pointer the prologue
        casts to its element type."""
        k = self.k
        ws = [q for q in self.p.params if q.role == "workspace"]
        if any(q.dtype is None for q in ws):
            raise AssertionError(f"workspace without a dtype among {ws}")
        if len(OrderedSet(q.dtype for q in ws)) == 1:
            total = sympy.Add(*[sympy.Mul(*q.shape) for q in ws])
            ptr, outer, off = k.args.workspace(total, False, dtype=ws[0].dtype)
            for q in ws:
                self.workspace[q] = (ptr, outer, off)
                off = off + sympy.Mul(*q.shape)
            return
        slots: list[tuple[Param, sympy.Expr, sympy.Expr]] = []
        off = sympy.S.Zero
        for q in ws:
            nbytes = sympy.Mul(*q.shape) * cast(torch.dtype, q.dtype).itemsize
            slots.append((q, off, nbytes))
            off = FloorDiv(off + nbytes + 15, 16) * 16
        ptr, outer, base = k.args.workspace(off, False, dtype=torch.uint8)
        for i, (q, boff, nbytes) in enumerate(slots):
            name = f"{ptr}_{i}"
            at = k.index_to_str(base + boff)
            tt = triton_type(cast(torch.dtype, q.dtype))
            self.ws_casts.append(f"{name} = ({ptr} + {at}).to(tl.pointer_type({tt}))")
            self.workspace[q] = (name, outer, 0)
            self.ws_bytes[q] = (base + boff, nbytes)

    def prologue(self, env: Env) -> None:
        """TritonKernel's prologue, per dim: rnumel and RBLOCK, each dim's
        index and mask (a seq dim's base; its index is the loop body's), then
        the flattened reduction index."""
        k = self.k
        for line in self.ws_casts:
            env.header.writeline(line)
        if self.inner:
            TritonKernel.codegen_reduction_numels(k, env.header)
        for d in self.p.dims:
            tree = self.tree_of[d]
            if self.p.is_loop(d):
                base = k.iteration_ranges_ranges_code(tree)
                env.header.writeline(f"{d.name}base = {base}")
            else:
                k.iteration_ranges_codegen_header(tree, env.header)
        if not self.rflat:
            return
        if any(self.p.is_loop(d) for d in self.p.dims):
            bases = k._get_reduction_symbols("base", integer=True, nonnegative=True)
            rbase = k.index_to_str(k._flatten_reduction_indices(bases))
            env.header.splice(f"rbase = {rbase}")
        else:
            k.codegen_reduction_indices(env.header)

    def declare(self, prm: Param) -> None:
        # the argument a param is spelled with is fixed here: a read of a
        # storage the kernel also overwrites (mutation) keeps its in_ptr even
        # after the write registered an out_ptr for the same storage, as in
        # Inductor where the reader node is codegen'd before the writer
        k = self.k
        if prm.role == "in":
            self.ptr[prm] = k.args.input(prm.name)
        elif prm.role in ("out", "inout"):  # codespell:ignore inout
            self.ptr[prm] = k.args.output(prm.name)
        elif prm.role == "workspace":
            if prm not in self.workspace:
                self.declare_workspaces()
        elif prm.role == "size":
            pass  # rename_indexing registers size symbols on use, as TritonKernel
        else:
            raise NotImplementedError(f"schedule_tree: {prm.role} param {prm.name}")

    def plan_loops(self, stmts: list[Any], n_uses: Any) -> None:
        # accumulators are named in program order (`_acc{n}`): walk is
        # pre-order, a loop ahead of the loops nested in it
        self.n_uses = n_uses
        for s in walk(stmts):
            if not isinstance(s, Loop):
                continue
            folds = {o: f for f in s.body if isinstance(f, Fold) for o in values(f.out)}
            ops = {o.out: (i, o) for i, o in enumerate(s.body) if isinstance(o, Op)}
            slots = zip(s.iter_args, s.inits, s.yields, s.results)
            for i, (arg, init, y, res) in enumerate(slots):
                if self.p.chunk_of(s.dim) is not None:
                    name = f"accum{i}"  # codegen_body's mix-order carries
                else:
                    name = f"_acc{self.nacc}"
                    self.nacc += 1
                self.acc_name[arg] = name
                if n_uses[init] == 1:
                    self.acc_name[init] = name
                f = folds.get(y)
                if f is not None:
                    self.reduction_carries.add(res)
                if f is not None and arg in values(f.acc) and n_uses[arg] == 1:
                    self.inplace_folds.add(y)
                elif y in ops and n_uses[y] == 1:
                    # an Op yield rebinds the accumulator in place when no
                    # later statement of the body reads the old value
                    # (TritonKernel.scan's `acc = tl.where(...)`)
                    i, _ = ops[y]
                    later = [
                        u
                        for t in s.body[i + 1 :]
                        for u in [t, *walk(getattr(t, "body", []))]
                    ]
                    if not any(arg in reads(u) for u in later):
                        self.inplace_yields[y] = arg

    def chunk_posts(self) -> OrderedSet[Any]:
        """The statements codegen_body's mix-order branch writes after a
        step's stores: a chunked grid loop's per-step chunk reduce, the
        identity guard feeding it and the fold into the carry."""
        from .loopir import defs, reads

        out: OrderedSet[Any] = OrderedSet()
        for lp in walk(self.p.body):
            if not isinstance(lp, Loop) or self.p.chunk_of(lp.dim) is None:
                continue
            by_out = {o: s for s in lp.body for o in defs(s)}
            users: dict[Any, list[Any]] = {}
            for s in walk(lp.body):
                for v in reads(s):
                    users.setdefault(v, []).append(s)
            carried = OrderedSet(lp.iter_args)
            guards = []
            for s in lp.body:
                if isinstance(s, Reduce) and any(d is lp.dim for d in s.axes):
                    out.add(s)
                    guards += [by_out.get(v) for v in values(s.value)]
                elif isinstance(s, Fold) and any(a in carried for a in values(s.acc)):
                    out.add(s)
            # the identity guard goes with its chunk reduce unless a row
            # reduce shares it (one CSE'd where feeding both)
            for g in guards:
                if (
                    isinstance(g, Op)
                    and g.name == "where"
                    and all(u in out for u in users.get(g.out, []))
                ):
                    out.add(g)
        return out

    def call_kernel(self, name: str, own_reduces: bool = False) -> None:
        self.k.call_kernel(name, deallocate_ws=False)
        self.finalize_partials(name if own_reduces else None)
        self.k.deallocate_workspaces()

    def finalize_partials(self, choice: str | None = None) -> None:
        """The cross-program half of a split reduction: reduce the per-program
        partials in the wrapper (as the mix-order path does). `choice`: the
        launch.TextChoice the call ran, where its texts reduce their partials
        by different expressions; it reduces as the launched text does."""
        wrapper = V.graph.wrapper_code
        workspaces = ", ".join(w.outer_name for w in self.k.args.workspace_args)
        reduces = self.partial_reduces(wrapper.codegen_python_sizevar)
        for i, (part, reduced, through_view) in enumerate(reduces):
            if choice is not None:
                reduced = f"{choice}.finalize({i}, {workspaces})"
            if through_view:
                # a view into another buffer's storage (a cat destination):
                # write through it; copy_ converts from the workspace dtype
                wrapper.codegen_allocation(V.graph.get_buffer(part.buf))
                wrapper.writeline(f"{part.buf}.copy_({reduced})")
                continue
            wrapper.writeline(f"{part.buf} = {reduced}")
            wrapper.allocated.add(part.buf)

    def partial_reduces(
        self, sv: Callable[[sympy.Expr], str], ws: Callable[[str], str] = str
    ) -> Iterator[tuple[Partial, str, bool]]:
        """Each live partial with the expression that reduces it and whether
        its output is a view written with copy_. `sv` spells a size and `ws`
        the workspace's name: the wrapper's, or the arbiter's sequence's
        (fusion._finalize_statements), which times this same expression."""
        # one reduce per partial, spelled as the mix-order planner spells it
        # (a pooled `.view(n, S, R).op(dim=1)` is a different ATen reduce
        # configuration and need not be bitwise equal)
        for buf, part in self.p.partials.items():
            if buf in V.graph.removed_buffers:
                continue
            _, outer, off = self.workspace[part.ws]
            size = sympy.Mul(*part.ws.shape)
            parts, numel = (sv(x) for x in part.ws.shape)
            op = FINALIZE_OPS[part.rtype]
            if part.ws in self.ws_bytes:
                # the pooled byte workspace: the partial's bytes as its dtype
                boff, nbytes = self.ws_bytes[part.ws]
                slab = f"{ws(outer)}[{sv(boff)} : {sv(boff + nbytes)}].view({part.ws.dtype})"
            else:
                nth = V.graph.sizevars.simplify(off / size)
                if nth.is_Integer:
                    lo = f"{nth} * ({parts}) * ({numel})"
                    hi = f"({nth} + 1) * ({parts}) * ({numel})"
                else:
                    lo, hi = sv(off), sv(off + size)
                slab = f"{ws(outer)}[{lo} : {hi}]"
            # torch's sum / prod of an integer or bool slab returns int64
            widens = op in ("sum", "prod") and not part.ws.dtype.is_floating_point
            keep = f", dtype={part.ws.dtype}" if widens else ""
            reduced = f"{slab}.view({parts}, {numel}).{op}(dim=0{keep})"
            buffer = V.graph.get_buffer(part.buf)
            if not isinstance(buffer, ir.Buffer):
                raise AssertionError(f"partial output {part.buf} is {type(buffer)}")
            shape = [sv(s) for s in buffer.get_layout().size]
            reduced += f".view([{', '.join(shape)}])"
            spec = buffer.get_output_spec()
            through_view = isinstance(spec, ir.NonOwningLayout)
            if not through_view:
                if type(spec) not in (ir.FixedLayout, ir.FlexibleLayout):
                    raise NotImplementedError(
                        f"schedule_tree: partial output spec {type(spec).__name__}"
                    )
                if part.dtype != part.ws.dtype:
                    reduced += f".to({part.dtype})"
            yield part, reduced, through_view

    # ---------------------------------------------------------------- dims / masks

    @property
    def scalar_bridge(self) -> bool:
        return not self.k.parity and torch.version.hip is None and _triton_has_item()

    def _scalarize(self, code: IndentedBuffer, out: Value, v: Any) -> Any:
        """A Value spanning no tensor axis (dims-less, or along scalar grid
        dims only) as the 0-d value instead of its [1, ..., 1] tensor
        (`.item()`, tt.unsplat); its mask vars and bounds kept. Accumulators
        and in-place rebinds keep their tiles. `v` back when nothing applies."""
        shape = getattr(v, "shape", None)
        if (
            not self.scalar_bridge
            or any(self.k.axis[d] is not None for d in out.dims)
            or not isinstance(v, CSEVariable)
            or not shape
            or any(str(x) != "1" for x in shape)
            or self.acc_name.get(out) is not None
            or out in self.inplace_yields
        ):
            return v
        nv = self.k.cse.generate(code, f"{v}.item()", dtype=v.dtype, shape=())
        nv.mask_vars = OrderedSet(getattr(v, "mask_vars", ()))
        if getattr(v, "bounds", None) is not None:
            nv.bounds = v.bounds
        self.val[out] = nv
        return nv

    def tile_shape(self, dims: list[Dim]) -> tuple[str, ...]:
        shape = ["1"] * self.k.triton_tensor_ndim()
        for d in dims:
            axis = self.k.axis[d]
            if axis is not None:
                shape[axis] = self.block_name(d)
        return tuple(shape)

    def mask(self, env: Env, s: Mask) -> None:
        """Bind the dim's mask (defined by its header) in the env that binds
        the dim."""
        d, k = s.dim, self.k
        var = k.create_cse_var(
            self.tree_of[d].mask_name(),
            ValueRanges.unknown(),
            torch.bool,
            self.tile_shape([d]),
        )
        env.masks[d] = var
        self.val[s.out] = var

    # ---------------------------------------------------------------- statements

    def arg(self, a: Any) -> Any:
        if isinstance(a, (tuple, list)):
            return type(a)(self.arg(x) for x in a)
        if isinstance(a, sympy.Expr) and not isinstance(a, sympy.Number):
            return a.xreplace(self.sub)
        return self.val.get(a, a)

    def bind(self, env: Env, ordered: bool = False) -> None:
        """Point the kernel's buffers and CSE scope at `env`. `ordered`: every
        statement goes to the header in program order (what precedes a loop at
        the top level is written straight to TritonKernel's body)."""
        k = self.k
        k.tree_env = env
        k.cse._cache = env.scope
        if ordered:
            k.loads = k.compute = k.stores = env.header
        else:
            k.loads, k.compute, k.stores = env.loads, env.compute, env.stores

    def region(self, env: Env, stmts: list[Any]) -> None:
        """TritonKernel's layout per body: index entries and masks, then loads,
        compute, stores, post; a nested loop flushes what precedes it. A load
        under a computed predicate stays in compute order."""
        looped = bool(self.p.loop_dims())
        ordered = env.parent is None and looped  # until the first loop
        nxt: Loop | None = None  # the next loop of this region, if any
        for i, s in enumerate(stmts):
            if isinstance(s, Loop):
                self.flush(env)
                self.loop(env, s)
                ordered, nxt = False, None
                continue
            if nxt is None:
                nxt = next((x for x in stmts[i:] if isinstance(x, Loop)), None)
            if nxt is not None and s.loc > nxt.loc:
                # recorded after the next loop opened and placed ahead of it
                # (a hoisted load or check, an accumulator splat, a mask
                # conjunction): the loop's section, in record order, after
                # the segment's own loads / compute / stores (TritonKernel's
                # body writes while walking the loop's section)
                if (
                    i == 0
                    or stmts[i - 1].loc < nxt.loc
                    or isinstance(stmts[i - 1], Loop)
                ):
                    self.flush(env)
                self.bind(env, True)
                self._stmt(env, s)
                continue
            self.bind(env, ordered)
            self._stmt(env, s)
        self.flush(env)

    def flush(self, env: Env) -> None:
        """Flush the env's sections, having checked that TritonKernel wrote
        nothing into a buffer the Emitter does not splice: every
        IndentedBuffer of the kernel's Env that is not one of this env's own
        (by identity), and the kernel's prologue, must be empty. A non-empty
        one is text already lost, an error."""
        if self.step_tail is not None and self.step_tail[0] is env:
            env.header.writeline(self.step_tail[1])
            self.step_tail = None
        k = self.k
        own = OrderedSet(id(b) for b in env.buffers())
        unbound = [(f.name, getattr(k.env, f.name)) for f in dataclasses.fields(k.env)]
        unbound.append(("prologue", k.prologue))
        for name, buf in unbound:
            if (
                isinstance(buf, IndentedBuffer)
                and id(buf) not in own
                and buf.getvalue()
            ):
                raise AssertionError(
                    f"schedule_tree: TritonKernel wrote to its unbound {name} buffer: "
                    f"{buf.getvalue()[:200]!r}"
                )
        env.flush()

    def load_section(self, env: Env, index: Any, mask: Any) -> IndentedBuffer:
        """TritonKernel.get_load_buffer: a read under a computed mask or an
        ops.masked predicate follows the mask (the tmpmask case), a gather
        its index value (indirect_load); `loads` otherwise. A hoisted read
        is placed ahead of its loop by the lowering and bound to the env's
        header, where the three sections are one."""
        k = self.k
        pure = mask is None or env.is_tree_mask(self.val[mask])
        pure = pure and k._load_mask is None
        return k.loads if pure and not gathered(index, self.p) else k.compute

    def _stmt(self, env: Env, s: Any) -> None:
        self._emit(env, s)

    def _emit(self, env: Env, s: Any) -> None:
        k = self.k
        if s in self.posts and k.compute is not env.post:
            # after the step's stores (codegen_body's accumulate block)
            saved = k.compute
            k.compute = env.post
            try:
                self._emit(env, s)
            finally:
                k.compute = saved
            return
        if isinstance(s, Op):
            self.op(s)
        elif isinstance(s, Load):
            self.load(self.load_section(env, s.index, s.mask), s)
        elif isinstance(s, Barrier):
            # TritonKernel's read-after-write fence, in the section of the
            # read it guards (TritonKernel.load writes it to load_buffer)
            code = self.load_section(env, s.index, s.mask)
            code.writeline(DeferredLine(s.buf.name, "tl.debug_barrier()"))
        elif isinstance(s, Masked):
            self.masked(env, s)
        elif isinstance(s, Store):
            # TritonKernel's post_loop_store: a reduction node's store comes
            # last in a persistent kernel and right after the post-loop
            # reduces (before the outside nodes) in a looped one
            buf = k.stores
            if s.reduction and k.parity:
                buf = env.post if k.persistent_reduction else env.header
            self.store(buf, s)
        elif isinstance(s, Mask):
            self.mask(env, s)
        elif isinstance(s, Splat):
            self.splat(k.compute, s)
        elif isinstance(s, Reduce):
            # a loop's results are reduced right after the loop (TritonKernel's
            # post_loop_combine), before the reduction stores and this
            # region's loads; a whole tile (a persistent row, a per-step
            # chunk inside the loop over its dim) with the compute
            self.reduce(env, s)
        elif isinstance(s, Fold):
            self.fold(env, k.compute, s)
        elif isinstance(s, (Scan, Sort)):
            self.along(s)
        elif isinstance(s, LastLane):
            self.last_lane(s)
        elif isinstance(s, Step):
            self.step(s)
        else:
            raise AssertionError(f"unknown statement {s!r}")

    def masked(self, env: Env, s: Masked) -> None:
        """TritonKernel.mask_loads: the body's statements see the predicate
        as `_load_mask` (their CSE key, need_dense, the integer-index mask and
        the `other` of a scalar load); `_load_other` stays None, `other` is
        each Load's own. TritonKernel.masked then drops the predicate from
        the result's mask_vars (the where path's result does it in `op`)."""
        k, pv = self.k, self.val[s.pred]
        saved = k._load_mask
        k._load_mask = pv
        try:
            for st in s.body:
                self._stmt(env, st)
        finally:
            k._load_mask = saved
        if s.direct:
            r = self.val[s.result]
            r.mask_vars = OrderedSet(
                m for m in r.mask_vars if m is not pv and str(m) != str(pv)
            )

    def op(self, s: Op) -> None:
        """One ops-handler call through TritonKernel; the IR's own forms
        (barrier, load_seed, indirect_indexing, a reduction identity or
        ops.masked `where`, a tree-mask conjunction) are spelled here. The
        dense tile TritonKernel spells a constant, a splat or an index over
        is the statement's own: the grid dims, the loops it sits in and the
        dims its value spans (a sibling nest's tile or loop is a size-1
        axis), so a nest's carries and broadcasts never take another nest's
        block."""
        k = self.k
        scope = OrderedSet(d.name for d in self.p.grid_dims)
        scope |= OrderedSet(p for p in k.active if p in self.loop_prefixes_now)
        scope |= OrderedSet(d.name for v in values(s.out) for d in v.dims)
        with self.active(scope):
            self._op(s)

    @property
    def loop_prefixes_now(self) -> OrderedSet[str]:
        return OrderedSet(d.name for d in self.p.loop_dims())

    def _op(self, s: Op) -> None:
        args = [self.arg(a) for a in s.args]
        if s.name == "load_seed":
            # CSEProxy.load_seed: tl.load(in_ptr + load_seed_offset), the index
            # lifted to a kernel argument; not counted in num_load
            self.val[s.out] = V.ops.load_seed(s.args[0].name, s.kwargs["offset"])
            return
        if s.name == "indirect_indexing":
            # through the kernel's CSEProxy: Inductor's wrap-negative where,
            # bounds-driven device_assert and TMP symbol
            kw = s.kwargs
            sym = V.ops.indirect_indexing(
                args[0], kw["size"], kw["check"], kw["wrap_neg"]
            )
            # two gathers through one index tensor CSE to one Op: every body
            # symbol bound to it spells the same TMP symbol
            for body_sym, v in self.p.indirect.items():
                if v is s.out:
                    self.sub[body_sym] = sym
            self.val[s.out] = sym
            return
        if s.kwargs.get("draws4x") and len(getattr(args[1], "shape", ()) or ()) > 1:
            # Inductor's kernel for the member is 1-D and draws four randoms
            # per Philox round (rand4x: lane offset % 4 of round offset // 4,
            # a stream independent of the block). A tile whose offsets are
            # one contiguous run draws the same stream flattened, where
            # TritonOverrides.rand would fall back to one value per round
            tile = self.rand_tile(s)
            if tile is not None:
                self.draw(s, True)
                rows, lane, dense, inner_axis = tile
                seed, off = args[0], args[1]
                shape = ", ".join(map(str, off.shape))
                if dense:
                    # adjacent rows: one run, Inductor's rand4x over the flat block
                    helper = "rand4x" if s.name == "rand" else "randn4x"
                    n = f"{rows}*{lane}" if rows != "1" else lane
                    draw = f"triton_helpers.{helper}({seed}, tl.reshape({off}, [{n}]), {n})"
                else:
                    # strided rows: each row's draw from its first offset, the
                    # row's least as the uint32 counter it is (a contiguous
                    # run; a grid or loop block's program offset included; a
                    # signed min would misplace a run across the int32 sign)
                    helper = "rand4x_rows" if s.name == "rand" else "randn4x_rows"
                    bases = f"tl.reshape(tl.min({off}.to(tl.uint32), axis={inner_axis}, keep_dims=True), [{rows}, 1])"
                    draw = f"triton_helpers.{helper}({seed}, {bases}, {lane})"
                    after = [
                        str(x) for x in off.shape[inner_axis + 1 :] if str(x) != "1"
                    ]
                    if after:
                        # the lane dim is not the tile's innermost: the draw
                        # is [rows, lane] with the rows after the lane dim
                        # fastest; move the lane past them
                        before = [
                            str(x) for x in off.shape[:inner_axis] if str(x) != "1"
                        ]
                        a, b = "*".join(before) or "1", "*".join(after)
                        draw = f"tl.permute(tl.reshape({draw}, [{a}, {b}, {lane}]), (0, 2, 1))"
                self.val[s.out] = self.k.cse.generate(
                    self.k.compute,
                    f"tl.reshape({draw}, [{shape}])",
                    dtype=torch.float32,
                    shape=tuple(off.shape),
                )
                return
        if s.name in ("rand", "randn"):
            self.draw(s, False)
        if s.kwargs.get("full"):
            # ops.masked's other (a constant), as TritonKernel.masked
            v = args[1]
            if v.bounds.is_bool:
                args[2] = bool(args[2])
            args[2] = self.k.cse.generate(
                self.k.compute,
                f"tl.full({v}.shape, {constant_repr(args[2])}, {v}.dtype)",
                dtype=v.dtype,
                shape=v.shape,
            )
        elif "identity_dtype" in s.kwargs:
            # a reduction identity (a constant), inline as TritonKernel.reduction
            v = args[1]
            if isinstance(v, CSEVariable):
                v = self.entering(self.k.compute, v)
                dtype, shape = v.dtype, v.shape
            else:
                # a literal lane weight (where_cond("1.0", "0.0")), the
                # value's shape and dtype as the lowering typed it
                dtype, shape = s.out.dtype, self.tile_shape(list(s.out.dims))
                v = constant_repr(v)
            if dtype is None:
                raise AssertionError(f"reduction identity for {s.out} has no dtype")
            c = update_constant_dtype(args[2], s.kwargs["identity_dtype"], dtype)
            fill = constant_repr(c)
            if fill == "-0.0":
                fill = _full(f"[{', '.join(map(str, shape))}]", c, triton_type(dtype))
            self.val[s.out] = self.k.cse.generate(
                self.k.compute,
                f"tl.where({args[0]}, {v}, {fill})",
                dtype=dtype,
                shape=shape,
            )
            self.entered.add(self.val[s.out])
            return
        env = self.k.tree_env
        if (
            s.name == "and_"
            and env is not None
            and all(env.is_tree_mask(a) for a in args)
        ):
            # TritonKernel spells a conjunction of range-tree masks inline
            a, b = args
            names = OrderedSet(str(a).split(" & ")) | OrderedSet(str(b).split(" & "))
            shape = get_broadcasted_shape(tuple(a.shape), tuple(b.shape))
            self.val[s.out] = self.k.create_cse_var(
                " & ".join(sorted(names)), ValueRanges.unknown(), torch.bool, shape
            )
            return
        kwargs = {kk: self.arg(v) for kk, v in s.kwargs.items() if kk not in IR_KWARGS}
        if s.out in self.inplace_yields:
            # the accumulator's rebind, in place and in order (the ops
            # handler's expression text under the accumulator's name)
            acc = self.val[self.inplace_yields[s.out]]
            expr = getattr(TritonOverrides, s.name)(*args, **kwargs)
            self.k.compute.writeline(f"{acc} = {expr}")
            self.val[s.out] = self.k.create_cse_var(
                str(acc), ValueRanges.unknown(), acc.dtype, acc.shape
            )
            return
        self.val[s.out] = getattr(V.ops, s.name)(*args, **kwargs)
        v = self.val[s.out]
        r = self.rs.get(s.out)
        if r is not None and isinstance(v, CSEVariable):
            # the replayed range reaches TritonKernel's variable before
            # indirect_indexing / check_bounds / masked read it (CSEProxy's
            # _bound_variable finds no node under the Emitter)
            v.bounds = v.bounds.tighten(r)
        if s.kwargs.get("full"):
            # TritonKernel.masked: the predicate is not a mask of the result
            # (it would otherwise ride along into every address computed from
            # it: a gathered store's or a bounds check's mask)
            self.val[s.out].mask_vars.discard(args[0])
            self.val[s.out].mask_vars.discard(str(args[0]))
        if s.name != "constant":
            # a constant stays a splat: Triton does not fold .item() of one,
            # so a mask compared against it is no longer provably constant
            # along a thread's elements and the loads under it go scalar
            self._scalarize(self.k.compute, s.out, self.val[s.out])

    def draw(self, s: Op, helper: bool) -> None:
        """A replayed draw (the lowering's second run of a producer's body,
        at the reader's address) is the stored value only when both are
        spelled on one stream. rand4x over a rand_tile and rand4x_rows give
        element o component o % 4 of round o // 4 under any block and config;
        TritonOverrides.rand gives that or tl.rand's one value per round, by
        the kernel's shape and block. So a seed that has a replayed draw has
        every draw of this text on the helpers, or the text is refused (the
        planner declines the fuse; every emission of a plan checks again)."""
        if self.producer is None:
            self.producer = {v: st for st in walk(self.p.body) for v in defs(st)}
        seed = self.producer.get(s.args[0])
        loaded = isinstance(seed, Op) and seed.name == "load_seed"
        key = (seed.args[0].name, seed.kwargs["offset"]) if loaded else None
        seen = self.draws.setdefault(key, [False, False])
        seen[0] |= bool(s.kwargs.get("replay"))
        seen[1] |= not helper
        if all(seen):
            why = f"a replayed ops.{s.name} is not on the stored draw's stream"
            raise NotImplementedError(f"schedule_tree: {why}")

    def rand_tile(self, s: Op) -> tuple[str, str, bool, int] | None:
        """A random op's tile as (rows, lane, dense, lane_axis): rows and lane
        are products of block names, when each row of its stream offsets is
        one contiguous run from a multiple of four: the offset is linear in
        the tile's indices, the lane dim (the stride-1 one; the innermost
        tile dim when it qualifies) is a whole power-of-two persistent tile
        or a grid or loop block (a power-of-two block of at least four, the
        helper's compile-time check), and every other coefficient and the
        constant are multiples of four. `dense`: the lane dim is innermost
        and persistent and the rows are adjacent too (the coefficients, inner
        to outer, are those of a row-major walk of whole persistent tiles),
        one run over the flat block. `lane_axis` is the lane dim's tile axis.
        Else None."""
        off = s.args[1]
        if not isinstance(off, Value):
            return None
        if self.producer is None:
            self.producer = {v: st for st in walk(self.p.body) for v in defs(st)}
        expr, v = None, off
        while expr is None:
            st = self.producer.get(v)
            if not isinstance(st, Op):
                return None
            if st.name == "to_dtype":
                v = st.args[0]
            elif st.name == "add":
                # Inductor's rand offset: the element's position plus a
                # scalar stream offset
                spanned = [
                    a for a in st.args if not (isinstance(a, Value) and not a.dims)
                ]
                if len(spanned) != 1 or not isinstance(spanned[0], Value):
                    return None
                if s.kwargs.get("replay"):
                    # a run's helper floors the scalar with its base, a lone
                    # element's does not: no replay past one (Emitter.draw)
                    return None
                v = spanned[0]
            elif st.name in ("index_expr", "value_expr"):
                # value_expr: Inductor's pre-codegen rewrite of an index_expr
                # whose value reaches data (convert_index_expr_to_value_expr)
                expr = sympy.expand(sympy.sympify(st.args[0]))
            else:
                return None
        axis = self.k.axis
        order = {d: a for d in off.dims if (a := axis[d]) is not None}
        dims = sorted(order, key=order.__getitem__)
        if not dims:
            return None
        sv = V.graph.sizevars
        syms = [ix.sym for ix in self.p.indices if expr.has(ix.sym)]
        const = expr.subs(dict.fromkeys(syms, 0))
        if not sv.statically_known_multiple_of(const, 4):
            return None
        coeff: dict[Any, Any] = {}
        for ix in self.p.indices:
            if ix.sym not in syms:
                continue
            c = expr.coeff(ix.sym)
            if (expr - c * ix.sym).has(ix.sym):
                return None
            coeff[ix] = c

        grid = self.p.grid_dims

        def blocked(d: Dim) -> bool:
            return d in grid or self.p.is_loop(d)

        def whole_lane(d: Dim) -> bool:
            # the stride-1 dim: one index, undivided, the whole extent; a
            # persistent tile must be a power of two of at least four (a grid
            # or loop block's size is the helper's compile-time check)
            e = d.extent
            ixs = [ix for ix in coeff if ix.dim is d]
            return (
                len(ixs) == 1
                and ixs[0].divisor == 1
                and ixs[0].length == e
                and coeff[ixs[0]] == 1
                and (
                    blocked(d)
                    or (e.is_Integer and int(e) >= 4 and is_power_of_2(int(e)))
                )
            )

        lanes = [d for d in dims if whole_lane(d)]
        if not lanes:
            return None
        # the innermost tile dim when it qualifies (the dense case is open to
        # it); else the stride-1 dim wherever the tile holds it, as in a tile
        # whose innermost dim is the strided rows (x in the middle, r0 last)
        inner = dims[-1] if dims[-1] in lanes else lanes[0]
        e = inner.extent
        for ix, c in coeff.items():
            if ix.dim is not inner and not sv.statically_known_multiple_of(c, 4):
                return None
        rows = "*".join(self.block_name(d) for d in dims if d is not inner) or "1"
        lane_axis = axis[inner]
        if inner is not dims[-1] or blocked(inner):
            return rows, self.block_name(inner), False, lane_axis
        dense, stride = True, e
        for d in reversed(dims[:-1]):
            ixs = [ix for ix in self.p.indices if ix.dim is d and ix.sym in syms]
            whole = (
                len(ixs) == 1
                and ixs[0].divisor == 1
                and ixs[0].length == d.extent
                and sv.statically_known_equals(expr.coeff(ixs[0].sym), stride)
            )
            if not whole:
                dense = False
                break
            x = d.extent
            if (
                d in grid
                or self.p.is_loop(d)
                or not (x.is_Integer and is_power_of_2(int(x)))
            ):
                # the outermost dim may be a grid or loop block: its rows
                # are adjacent whatever its block; an inner one must be whole
                dense = d is dims[0]
                break
            stride = stride * x
        return rows, self.block_name(inner), dense, lane_axis

    @contextlib.contextmanager
    def active(self, prefixes: Iterable[str]) -> Iterator[None]:
        """TritonKernel's active range trees for one statement."""
        k = self.k
        saved, k.active = k.active, OrderedSet(prefixes)
        try:
            yield
        finally:
            k.active = saved

    def load(self, code: IndentedBuffer, s: Load) -> None:
        """TritonKernel.load minus its mask inference: the program's mask is the
        operand, `other` is the program's. Eviction policy follows TritonKernel:
        evict_last for broadcast or uncoalesced loads, else evict_first unless
        the buffer is loaded again later in the kernel."""
        k, name = self.k, s.buf.name
        ptr = self.ptr[s.buf]
        # CSEProxy.load counts a fresh load, but hands a gather to indirect_load
        # before counting it
        if not gathered(s.index, self.p):
            k.num_load += 1
        counts = k._load_counts
        counts[name] += 1
        dtype = V.graph.get_dtype(name)
        index = self.address(s)
        mask = None if s.mask is None else self.val[s.mask]
        # as TritonKernel: outside nodes see only the grid trees; loads of the
        # reduction (hoisted ones included) see every tree
        with self.active(d.name for d in active_dims(self.p, s.in_reduction)):
            self._load(code, s, ptr, name, dtype, index, mask)

    def _member_var(self, ixs: list[Index]) -> sympy.Expr:
        """A member var over the range trees: its slot's entry, or for a var
        joined over several slots the expression of the entry TritonKernel
        gives it (IterationRangesRoot.lookup), no entry created."""
        if len(ixs) == 1:
            return self.sub[ixs[0].sym]
        tree, divisor = self.tree_of[ixs[0].dim], ixs[-1].divisor
        length = sympy.Mul(*[ix.length for ix in ixs])
        if V.graph.sizevars.statically_known_equals(divisor * length, tree.numel):
            return FloorDiv(tree.index_sym(), divisor)
        return ModularIndexing(tree.index_sym(), divisor, length)

    def _load(self, code, s, ptr, name, dtype, index, mask) -> None:
        k = self.k
        is_gathered = gathered(s.index, self.p)
        scalar = is_sympy_integer_like(index)
        unspec = should_unwrap_unspec_arg(name)
        pred = k._load_mask
        tree_mask = k.tree_env is not None and k.tree_env.is_tree_mask(mask)
        if (
            pred is not None
            and not scalar
            and not unspec
            and (mask is None or tree_mask)
        ):
            # under an ops.masked predicate TritonKernel.indexing takes its
            # own need_dense / reduction-invariant path (a layout spelling)
            # and adds the predicate to the range-tree masks of the address;
            # the masks it picks must be the program's lanes
            indexing = k.indexing(
                index, block_ptr=False, allow_reduction_invariant_indexing=True
            )
            self._check_lanes(s, name, index, mask, pred, indexing)
        else:
            indexing = k.indexing(index, override_mask=mask, block_ptr=False)
        rindex = indexing.has_rindex()
        # as TritonKernel: `other` only when a reduction index or a predicate
        # beyond the range trees' own masks is involved
        other = ""
        if indexing.has_mask() and (rindex or not tree_mask or pred is not None):
            other = f", other={constant_repr(s.other)}"
        # the hint is the IR's (Load.eviction, derived from the program's own
        # reuse by loopir.derive_cache_hints), spelled 1:1. A parity kernel
        # (Inductor's own grouping re-emitted, text-compared against its
        # codegen) keeps TritonKernel's rule instead: a broadcast or
        # uncoalesced address is kept (evict_last); inside a reduction's
        # iteration space a buffer loaded again later in the program is kept,
        # the last load of it is not (evict_first); outside, no hint
        # the unit-stride test reads the address TritonKernel.load reads: in
        # a pointwise kernel the member's own spelling (it rewrites a
        # whole-range var onto an earlier load's split basis in a reduction
        # only: _reuse_load_index_basis). With symbolic sizes the split
        # spelling does not prove the unit stride the member's one var does
        address = strided = s.index.xreplace(self.sub)
        if k.parity and s.spelled is not None and not k.features.is_reduction():
            own, slots = s.spelled
            entries = {v: self._member_var(ixs) for v, ixs in slots.items()}
            strided = own.xreplace(entries)
        coalesced = any(st == 1 for st in k.get_strides_of_load(strided).values())
        if unspec:
            # as TritonKernel.load: an unspec 0-d tensor is the scalar argument
            # itself (passed as float32 when half: triton_utils.signature_of)
            line, shape = ptr, ()
            if dtype in (torch.float16, torch.bfloat16):
                if config.triton.codegen_upcast_to_fp32:
                    dtype = torch.float32
                else:
                    line += f".to({triton_type(dtype)})"
        elif scalar:
            # as TritonKernel.load: a constant index loads a scalar, broadcast below
            line, shape = f"tl.load({ptr} + ({index}))", ()
        else:
            if not k.parity:
                ep = f", eviction_policy='{s.eviction}'" if s.eviction else ""
            elif k.is_broadcasted(address) or not coalesced:
                ep = ", eviction_policy='evict_last'"
            elif (
                s.in_reduction
                and k.inside_reduction
                and (
                    k.persistent_reduction
                    or k.range_trees[-1].is_loop
                    or k.loop_prefixes
                )
            ):
                again = id(s) in self.loaded_later and (rindex or is_gathered)
                ep = f", eviction_policy='{'evict_last' if again else 'evict_first'}'"
            else:
                ep = ""
            line = f"tl.load({ptr} + ({indexing.index_str}), {indexing.mask_str}{ep}{other})"
            shape = indexing.expand_shape or TritonSymbols.get_block_shape(
                indexing.index
            )
            shape = k._broadcast_shape_with_masks(shape, indexing.mask_vars)
            flat = None if k.parity else self._chain_flat(code, s, indexing)
            if flat is not None:
                flat_index, flat_mask = flat
                flat_other = other if flat_mask != "None" else ""
                line = (
                    f"tl.reshape(tl.load({ptr} + ({flat_index}), {flat_mask}{ep}"
                    f"{flat_other}), [{', '.join(map(str, shape))}])"
                )
        if (
            dtype in (torch.float16, torch.bfloat16)
            and config.triton.codegen_upcast_to_fp32
        ):
            line, dtype = line + ".to(tl.float32)", torch.float32
        if dtype == torch.bool and torch.version.hip is None and not unspec:
            line += ".to(tl.int1)"
        k._handle_pdl_before_access(code, name)
        # one Load, one line: the IR's identity decides loads, not the text
        # (the line is still registered so an identical line hits it)
        v = k.cse.newvar(dtype=dtype, shape=shape)
        if k.current_node:
            k.current_node.codegen_originating_info(code, only_once=True)
        code.writeline(f"{v} = {line}")
        k.cse.put(line, v)
        k._handle_pdl_after_load(code, v)
        # TritonKernel names a range-tree mask by its string; the program's
        # bound mask var (the override) would ride along as an object and
        # meet its own name again through a gathered index (`xmask & xmask`)
        v.mask_vars = OrderedSet()
        for m in indexing.mask_vars:
            if k.tree_env is not None and k.tree_env.is_tree_mask(m):
                v.mask_vars.update(str(m).split(" & "))
            else:
                v.mask_vars.add(m)
        if (
            scalar
            and not unspec
            and self.scalar_bridge
            and not any(k.axis[d] is not None for d in s.out.dims)
        ):
            # the 0-d load stays 0-d (a scalar pointer's load); a masked one
            # keeps TritonKernel's where
            v.shape = ()
            if indexing.mask_vars:
                zero = {torch.bool: "True"}.get(
                    dtype, "0.0" if dtype.is_floating_point else "0"
                )
                fill = constant_repr(s.other) if s.other else zero
                line = f"tl.where({indexing.mask_str}, {v}, {fill})"
                shape = k._broadcast_shape_with_masks(v.shape, indexing.mask_vars)
                v = k.cse.generate(code, line, dtype=dtype, shape=shape)
                v = self._scalarize(code, s.out, v)
        elif scalar and not unspec:
            line = f"tl.broadcast_to({v}, {indexing.expand_str})"
            v = k.cse.generate(code, line, dtype=dtype, shape=indexing.expand_shape)
            if indexing.mask_vars:
                zero = {torch.bool: "True"}.get(
                    dtype, "0.0" if dtype.is_floating_point else "0"
                )
                fill = constant_repr(s.other) if s.other else zero
                line = f"tl.where({indexing.mask_str}, {v}, {fill})"
                shape = k._broadcast_shape_with_masks(v.shape, indexing.mask_vars)
                v = k.cse.generate(code, line, dtype=dtype, shape=shape)
        self.val[s.out] = v
        self.outside.add(v)  # TritonKernel.load's result_var (5425-5426)
        k.trace_ptr[name] = ptr
        k.record_op_trace("load", (name, index), {}, v)  # as CSEProxy.load

    def _chain_flat(
        self, code: IndentedBuffer, s: Load, indexing: Any
    ) -> tuple[str, str] | None:
        """A load dense across a chain of tile axes (stride 1 on d1, extent(d1)
        on d2, ...; the axes adjacent in stride-descending order, each block
        its power-of-two extent, so no tail): Triton's per-axis contiguity
        sees only d1's run and vectorizes by it (a [X, 8, 2] bf16 tile loads
        4 bytes a lane). Issued over the chain flattened onto d1's axis the
        run is whole, and the tile is a register-only reshape of it (a
        row-major split of a power-of-two axis stays a blocked layout).
        Returns the flattened address and mask texts, or None."""
        k, p = self.k, self.p
        if k._load_mask is not None:
            # a predicate's lanes are the tile's, not the flattened run's
            return None
        whole: dict[sympy.Symbol, Any] = {}
        for ix, e in self.entry.items():
            d = ix.dim
            if (
                k.axis[d] is None
                or d in p.grid_dims
                or p.is_loop(d)
                or ix.divisor != 1
                or ix.length != d.extent
                or not d.extent.is_Integer
                or not is_power_of_2(int(d.extent))
            ):
                continue
            whole[e.symbol()] = d
        # the prepared address (TritonKernel.indexing's simplification, the
        # one index_str is printed from): its entries are the kernel's
        address = indexing.index
        syms = OrderedSet(whole)
        if any(f.free_symbols & syms for f in address.atoms(FloorDiv, ModularIndexing)):
            return None
        addr = sympy.expand(address)
        strides = []
        for sym, d in whole.items():
            st = addr.coeff(sym)
            if addr.has(sym) and st.is_Integer and st > 0:
                strides.append((int(st), d, sym))
        strides.sort(key=lambda t: t[0])
        chain: list[tuple[Any, sympy.Symbol]] = []
        run = 1
        for st, d, sym in strides:
            if st != run or (chain and k.axis[d] != k.axis[chain[-1][0]] - 1):
                break
            chain.append((d, sym))
            run *= int(d.extent)
        if len(chain) < 2:
            return None
        ndim = k.triton_tensor_ndim()
        axis = k.axis[chain[0][0]]
        blocks = "*".join(self.block_name(d) for d, _ in chain)
        shape = ["1"] * ndim
        shape[axis] = blocks
        brackets = ", ".join(":" if i == axis else "None" for i in range(ndim))
        flat = k.cse.generate(
            code,
            f"tl.arange(0, {blocks})[{brackets}]",
            dtype=torch.int32,
            shape=tuple(shape),
        )
        subs: dict[sympy.Symbol, Any] = {sym: sympy.S.Zero for _, sym in chain}
        subs[chain[0][1]] = sympy.Symbol(str(flat), integer=True, nonnegative=True)
        # the chain's masks are whole (block == extent); the others are the
        # tile's range-tree masks, which broadcast against the flattened run
        own = OrderedSet(self.tree_of[d].mask_name() for d, _ in chain)
        trees = OrderedSet(t.mask_name() for t in self.tree_of.values())
        names = OrderedSet(n for m in indexing.mask_vars for n in str(m).split(" & "))
        if names - trees:
            return None
        masks = sorted(names - own)
        return k.index_to_str(address.xreplace(subs)), " & ".join(masks) or "None"

    def _check_lanes(self, s, name, index, mask, pred, indexing) -> None:
        """TritonKernel.indexing's masks for a load under a predicate against
        the program's lanes(mask, pred). A disagreement is an Emitter
        inference contradicting the IR, an error rather than a decline."""
        want = OrderedSet(str(mask).split(" & ")) if mask is not None else OrderedSet()
        want.add(str(pred))
        got = OrderedSet(str(m) for m in indexing.mask_vars)
        if got != want:
            raise AssertionError(
                f"schedule_tree: load {name}[{index}]: TritonKernel.indexing masks "
                f"{sorted(got)} vs program {sorted(want)}"
            )

    def store(self, code: IndentedBuffer, s: Store) -> None:
        """TritonKernel.store / store_reduction for a Store statement: the
        active trees per Inductor's rules, a workspace store by element
        offset (by program id and count in a chunked-grid kernel)."""
        k, v = self.k, self.val[s.value]
        if k.tree_env is not None and k.tree_env.loop is None:
            self.outside.add(v)  # TritonKernel.store's outside value (5528-5529)
        # A store is as dense as its value: hide dims the value does not vary
        # along so indexing() does not broadcast the pointer to the tile. A
        # dim the address spans stays active whatever the value spans (a
        # dims-less constant stored across a tile: the pointer takes the tile
        # and Triton broadcasts the value; hidden, indexing() broadcast the
        # address to the value's [1, 1] with the tile's index tensors inside)
        spans = OrderedSet(
            d for d in self.p.dims if k.axis[d] is not None and _spans(v, k.axis[d])
        )
        spans.update(d for d in self.p.index_dims(s.index) if k.axis[d] is not None)
        # and a dim only the mask spans (a replicated member's owner predicate
        # `x == 0` over a store addressed by r alone): the pointer must take
        # the mask's shape too, else Triton refuses the store
        mask_v = None if s.mask is None else self.val[s.mask]
        if mask_v is not None and getattr(mask_v, "shape", None) is not None:
            spans.update(
                d
                for d in self.p.dims
                if k.axis[d] is not None and _spans(mask_v, k.axis[d])
            )
        saved = k.active
        if k.parity:
            # as TritonKernel: a store inside the reduction sees every tree (an
            # address that does not span them all is broadcast, dense_indexing),
            # a store outside it and a reduction's own store the grid trees
            grid_only = s.reduction or not s.in_reduction
            prefixes = [
                d.name
                for d in self.p.dims
                if (d in self.p.grid_dims or not grid_only) and d.name in saved
            ]
        else:
            prefixes = [
                d.name
                for d in self.p.dims
                if d.name in saved and (k.axis[d] is None or d in spans)
            ]
        with self.active(prefixes):
            index = self.address(s)
            mask = None if s.mask is None else self.val[s.mask]
            slots: list[Any] = []
            chunked, chunk = self.chunked, None
            if chunked is not None:
                chunk = self.p.chunk_of(chunked)
                syms = OrderedSet(
                    self.sub[ix.sym] for ix in self.p.indices if ix.dim is chunked
                )
                slots = [
                    f
                    for f in index.atoms(FloorDiv)
                    if f.args[0] in syms and f.args[1] == chunk
                ]
            if slots and chunked is not None and s.buf.role in ("workspace", "out"):
                # codegen_body's mix-order partial store. The IR addresses
                # slot (i_chunked // chunk) of the partial's own [parts, numel]
                # layout (a pooled workspace slice `nth` at an offset, or the
                # member's own buffer: MO2's node form); that slot is the
                # program id along the chunked dim's launch axis
                if s.buf.role == "workspace":
                    ptr, _, off = self.workspace[s.buf]
                else:
                    ptr, off = self.ptr[s.buf], sympy.S.Zero
                    k.num_store += 1
                    k.store_buffer_names.add(s.buf.name)
                parts, numel = s.buf.shape[0], sympy.Mul(*s.buf.shape[1:])
                nth = V.graph.sizevars.simplify(off / (parts * numel))
                if not nth.is_Integer:
                    raise NotImplementedError(
                        f"schedule_tree: partial {s.buf.name} not at a slice boundary"
                    )
                axis = self.p.grid_dims.index(chunked)
                inner = index.xreplace(dict.fromkeys(slots, sympy.S.Zero))
                if s.buf.role == "out" and len(slots) == 1:
                    # the member's own buffer is laid out as Inductor decided
                    # (a partial the lowering split is [*ranges, parts] in its
                    # own stride order): a program's row is the slot's stride
                    numel = sympy.expand(index - inner).coeff(slots[0])
                if (
                    len(slots) != 1
                    or sympy.expand(index - inner - numel * slots[0]) != 0
                ):
                    raise AssertionError(
                        f"schedule_tree: partial {s.buf.name} index {index} is not "
                        f"slot {chunk} of [{parts}, {numel}]"
                    )
                # Inductor spells the slice by the dims the address spans: a
                # whole-dim entry as the dim's index, its extent as the numel
                # argument, the mask as the dim's mask
                spanned = OrderedSet(self.p.index_dims(s.index)) | OrderedSet(
                    s.value.dims
                )
                dims = [
                    d for d in self.p.dims if d in spanned and d is not self.chunked
                ]
                whole = {
                    e.symbol(): self.tree_of[ix.dim].index_sym()
                    for ix, e in self.entry.items()
                    if e.expr == self.tree_of[ix.dim].index_sym()
                }
                inner_s = k.index_to_str(inner.xreplace(whole))
                if not dims:
                    # one element per program: the value is a tile of ones,
                    # and Triton stores a tile through a tile of pointers
                    ones = ", ".join(["1"] * k.triton_tensor_ndim())
                    inner_s = f"tl.full([{ones}], {inner_s}, tl.int32)"
                extent = sympy.Mul(*[d.extent for d in dims])
                if V.graph.sizevars.statically_known_equals(extent, numel):
                    numel_s = " * ".join(f"{d.name}numel" for d in dims) or "1"
                else:
                    numel_s = k.index_to_str(numel)
                mask = " & ".join(self.tree_of[d].mask_name() for d in dims) or "None"
                if k.index_tested:
                    # the program's slice offset below is no recorded site
                    raise NotImplementedError(NO_INDEX_BOUNDS)
                pid = f"tl.program_id({axis}) + {nth} * tl.num_programs({axis})"
                code.writeline(
                    f"tl.store({ptr} + ({pid}) * {numel_s} + {inner_s}, {v}, {mask})"
                )
                return
            to_node = s.buf.name in node_cuts(V.graph)
            if (s.buf.role == "workspace" or to_node) and chunked is not None:
                # a partial under a batch outside the chunked rows: its address
                # holds the chunked dim only as div / mod of whole chunks, which
                # are the program's
                per_program = {
                    f: f.func(
                        sympy.Symbol("x_chunk_pid", integer=True, nonnegative=True),
                        sympy.Integer(int(f.args[1]) // int(chunk)),
                        *f.args[2:],
                    )
                    for f in index.atoms(FloorDiv, ModularIndexing)
                    if f.args[0] in syms
                    and f.args[1].is_Integer
                    and int(f.args[1]) % int(chunk) == 0
                }
                if per_program:
                    if to_node:
                        ptr, off = self.ptr[s.buf], sympy.S.Zero
                        k.num_store += 1
                        k.store_buffer_names.add(s.buf.name)
                    else:
                        ptr, _, off = self.workspace[s.buf]
                    gen = (index + off).xreplace(per_program)
                    if gen.free_symbols & syms:
                        raise NotImplementedError(
                            f"schedule_tree: partial {s.buf.name} index {index} is not a program's"
                        )
                    spanned = OrderedSet(self.p.index_dims(s.index)) | OrderedSet(
                        s.value.dims
                    )
                    dims = [
                        d for d in self.p.dims if d in spanned and d is not self.chunked
                    ]
                    whole = {
                        e.symbol(): self.tree_of[ix.dim].index_sym()
                        for ix, e in self.entry.items()
                        if e.expr == self.tree_of[ix.dim].index_sym()
                    }
                    gen_s = k.index_to_str(gen.xreplace(whole))
                    if not dims:
                        ones = ", ".join(["1"] * k.triton_tensor_ndim())
                        gen_s = f"tl.full([{ones}], {gen_s}, tl.int32)"
                    mask = (
                        " & ".join(self.tree_of[d].mask_name() for d in dims) or "None"
                    )
                    code.writeline(
                        f"x_chunk_pid = tl.program_id({self.p.grid_dims.index(chunked)})"
                    )
                    code.writeline(f"tl.store({ptr} + ({gen_s}), {v}, {mask})")
                    return
            if s.buf.role == "workspace":
                ptr, _, off = self.workspace[s.buf]
                index = index + off
            else:
                ptr = self.ptr[s.buf]
                k.num_store += 1
                k.store_buffer_names.add(s.buf.name)
            indexing = k.indexing(
                index,
                dense_indexing=True,
                override_mask=mask,
                block_ptr=False,
                mask_constant_index=s.mode == "atomic_add",
            )
            index_str = indexing.index_str
            mask_str = indexing.mask_str
            if mask is not None and is_sympy_integer_like(index):
                # TritonKernel.indexing drops override_mask for a constant
                # address (no tree is spanned); the IR's mask still applies
                # (a replicated member's owner predicate)
                mask_str = str(mask) if mask_str == "None" else f"{mask_str} & {mask}"
            if is_sympy_integer_like(index) and k.is_combo_kernel:
                # TritonKernel.store in a combo kernel: the pointer takes the
                # dense tile shape, whatever the value's
                index_str += f".broadcast_to({k.dense_size_str()})"
            elif is_sympy_integer_like(index) and v.shape is not None:
                # as TritonKernel.store: a constant pointer takes the value's
                # shape, joined with the mask's (Triton broadcasts the value and
                # the mask to the pointer; a scoped constant stored under the
                # lanes `x == 0` is [1, 1, 1] while its mask spans x)
                shape = list(v.shape)
                mshape = getattr(mask, "shape", None) if mask is not None else None
                if mshape is not None and mshape:
                    shape = list(get_broadcasted_shape(tuple(shape), tuple(mshape)))
                # a 0-d value under a tensor mask: Triton wants the pointer a
                # tensor of the mask's shape (a scalar pointer takes no tensor mask)
                if shape and (
                    not all(str(x) == "1" for x in shape) or (not v.shape and mshape)
                ):
                    index_str += f".broadcast_to({', '.join(map(str, shape))})"
            if s.mode == "atomic_add":
                # TritonKernel.store's atomic_add: bool accumulates with OR
                k.atomic_add_found = True
                op_name = "atomic_or" if s.buf.dtype == torch.bool else "atomic_add"
                line = f"tl.{op_name}({ptr} + ({index_str}), {v}, {mask_str}, sem='relaxed')"
            else:
                cm = (
                    f", cache_modifier='{s.cache_modifier}'"
                    if s.cache_modifier and not k.parity
                    else ""
                )
                line = f"tl.store({ptr} + ({index_str}), {v}, {mask_str}{cm})"
            if s.buf.role == "workspace":
                code.writeline(line)
            else:
                if s.buf.name in k.args.inplace_buffers and k.is_broadcasted(index):
                    # triton#1615: a broadcast load may see a later in-place store
                    code.writeline(DeferredLine(s.buf.name, "tl.debug_barrier()"))
                k._handle_pdl_before_access(code, s.buf.name, consider_reads=True)
                code.writeline(DeferredLine(s.buf.name, line))
                # a combo sub-kernel's op trace (CSEProxy.store records it on
                # Inductor's path; the shared-body decision compares it)
                k.trace_ptr[s.buf.name] = ptr
                k.record_op_trace("store", (s.buf.name, index, v, s.mode), {})

    def entering(self, code: IndentedBuffer, v: Any, shape: Any = None) -> Any:
        """A value entering a reduction is broadcast once to the dense tile (a
        fold: to its accumulator's shape, the dense tile in an Inductor-shaped
        kernel), as TritonKernel.reduction does before masking and reducing: a
        constant or a sub-tile value would otherwise reduce to a single lane."""
        k = self.k
        vshape = getattr(v, "shape", None)
        if v in self.entered and (shape is None or (vshape != () and len(shape))):
            return v
        if shape is None:
            if not k.parity:
                # a generalized kernel's dense tile spans sibling loops' dims
                return v
            shape = k.dense_size_list()
        shape = tuple(shape)
        if all(str(x) == "1" for x in shape):
            # a rank-1 kernel's reduce result (0-d through the scalar bridge,
            # [1] without it) has no tile to broadcast to
            if any(str(x) != "1" for x in vshape or ()):
                raise NotImplementedError(
                    f"schedule_tree: a {list(vshape)} value into a {list(shape)} accumulator"
                )
            if not shape and not vshape:
                return v
        # a 0-d accumulator stays 0-d across the combine: Triton broadcasts a
        # 0-d value to [], not a [1, ..., 1] tile (a peeled side load)
        dims = ", ".join(map(str, shape))
        expr = f"tl.broadcast_to({v}, [{dims}])" if shape else f"{v}.item()"
        out = k.cse.generate(code, expr, dtype=v.dtype, shape=shape)
        self.entered.add(out)
        return out

    def _upcast(self, v: Any) -> Any:
        if v.dtype in (torch.float16, torch.bfloat16):
            return V.ops.to_dtype(v, torch.float32)
        return v

    def collapses(self, env: Env, s: Reduce) -> bool:
        """A Reduce over a loop dim placed after that loop collapses its
        results; one inside the loop (a per-step chunk) or over tile dims
        reduces a whole tile."""
        inside = [e.loop.dim for e in env.chain() if e.loop is not None]
        return any(self.p.is_loop(d) and d not in inside for d in s.axes)

    def reduce(self, env: Env, s: Reduce) -> None:
        """TritonKernel.reduce_tile per axis, innermost first; a small-float
        reduction is computed and returned in float32 (the store converts).
        A whole-tile reduce casts to the result dtype inline and is when an
        argreduce's two-pass helper pays off."""
        from ..codegen.triton import ARG_REDUCTION_TYPES, get_triton_reduction_function

        k = self.k
        whole = not self.collapses(env, s)
        code = k.compute if whole else env.combine
        vals = [self._upcast(self.val[v]) for v in values(s.value)]
        outs = values(s.out)
        step = env.loop is not None and env.loop.dim is self.chunked
        chunked = self.chunked
        if step and chunked is not None and any(d is chunked for d in s.axes):
            # the per-step chunk of a chunked grid loop, as codegen_body
            # spells it: the plain reduce along the chunk axis, unbroadcast
            # and uncast (the carry is [1, R0_BLOCK], the fold broadcasts);
            # the split move's tile reduce takes the whole-tile path
            (v,), (out,), axis = vals, outs, self.k.axis[chunked]
            if s.order is not None:
                res = self.pair_tree(code, s, vals, v.dtype, True)
                self.val[out] = res
                self.entered.add(res)
                return
            fn = get_triton_reduction_function(s.rtype)
            shape = tuple(x for i, x in enumerate(v.shape) if i != axis)
            expr, dt = f"{fn}({v}, {axis})", v.dtype
            if not dt.is_floating_point and dt.itemsize < 4:
                # TritonKernel's scalar loop: tl.sum widens sub-32-bit ints,
                # the chunk is cast to the loop-carried accumulator type
                dt = _acc_upcast(out.dtype)
                expr = f"{expr}.to({triton_type(dt)})"
            res = k.cse.generate(code, expr, dtype=dt, shape=shape)
            self.val[out] = res
            self.entered.add(res)
            return
        if whole:
            tile = self.tile_shape(list(s.axes))
            for i, v in enumerate(vals):
                if getattr(v, "shape", None) == ():
                    vals[i] = self.entering(code, v, tile)
                    continue
                vals[i] = v = self.entering(code, v)
                shape = getattr(v, "shape", None)
                if shape is None or len(shape) != len(tile):
                    continue
                rec = tuple(map(str, shape))
                want = tuple(t if x == "1" else x for x, t in zip(rec, tile))
                if want != rec:
                    # a value with no extent along a reduced axis (the row's
                    # own reduce result, expanded and reduced again) would
                    # reduce over one lane: entering() leaves a reduce result
                    # and a generalized kernel's values as they are, and the
                    # dense tile of a value placed outside the reduction has
                    # no reduced axis
                    expr = f"tl.broadcast_to({v}, [{', '.join(want)}])"
                    vals[i] = k.cse.generate(code, expr, dtype=v.dtype, shape=want)
        out_dtypes = [
            torch.float32 if o.dtype in (torch.float16, torch.bfloat16) else o.dtype
            for o in outs
        ]
        arg = s.rtype in ARG_REDUCTION_TYPES
        if arg and whole and vals[1].shape != vals[0].shape:
            # tl.reduce wants equal shapes: the lane index spans the reduced
            # dims only (TritonKernel's tl.broadcast_to(rindex, value.shape))
            v, i = vals
            expr = f"tl.broadcast_to({i}, {v}.shape)"
            vals[1] = k.cse.generate(code, expr, dtype=i.dtype, shape=v.shape)
        # a reduced dim is a tile axis (the realization gives it one)
        dims = sorted(s.axes, key=lambda d: -cast(int, k.axis[d]))
        if s.order is not None:
            vals, dims = [self.pair_tree(code, s, vals, out_dtypes[0])], []
        for d in dims:
            last = d is dims[-1]
            # TritonKernel's final_reduction casts the result inline
            dtype = out_dtypes[0] if (last and whole) or len(outs) > 1 else None
            out = None
            src_dtype = vals[0].dtype
            shape = tuple(
                "1" if i == k.axis[d] else x for i, x in enumerate(vals[0].shape)
            )
            if arg and last:
                out = tuple(k.cse.newvar(dtype=dt, shape=shape) for dt in out_dtypes)
            elif src_dtype is torch.bool and not whole:
                # TritonKernel.reduction's `src_dtype == torch.bool` branch: a
                # bool loop accumulator is cast to int8 ahead of its final
                # reduce (tl.reduce once refused int1) and the result var is
                # typed bool, so no conversion follows; a spelling, not a move
                if arg or len(vals) != 1:
                    raise NotImplementedError(
                        f"schedule_tree: bool loop result of {s.rtype}"
                    )
                acc = k.cse.generate(
                    code,
                    f"{vals[0]}.to(tl.int8)",
                    dtype=torch.int8,
                    shape=vals[0].shape,
                )
                vals, out = [acc], (k.cse.newvar(dtype=torch.bool, shape=shape),)
            res = k.reduce_tile(
                code, s.rtype, src_dtype, tuple(vals), dtype, k.axis[d], out, whole
            )
            for r in res:
                # TritonKernel.reduction_resize_and_shape records the unreduced
                # shape in a rank-1 kernel; a Store addresses what its value
                # spans (a parity kernel keeps Inductor's record and its text)
                if not k.parity and _spans(r, cast(int, k.axis[d])):
                    r.shape = shape
            vals = list(res)
        for o, v, dt in zip(outs, vals, out_dtypes):
            if dt is None:
                raise AssertionError(f"reduce result {o} has no dtype")
            # a loop's collapsed result stays in TritonKernel's accumulator
            # type (int32 for a narrow signed int): the store converts
            keep = v.dtype in (dt, _acc_upcast(dt))
            self.val[o] = v if keep else V.ops.to_dtype(v, dt)
            # a whole tree's reduce (every axis gone) crosses to a sibling tree
            # as a 0-d value, reduced along its axes in their order first
            self._scalarize(code, o, self.val[o])
            self.outside.add(self.val[o])  # TritonKernel.reduction's results (6504)
            # a reduce result is never re-broadcast (a per-step chunk enters
            # its Fold as is, TritonKernel folds the chunk unbroadcast)
            self.entered.add(self.val[o])

    def pair_tree(
        self,
        code: IndentedBuffer,
        s: Reduce,
        vals: list[Any],
        dtype: torch.dtype,
        step: bool = False,
    ) -> Any:
        """An ordered sum (loopir.PairTree) as its adds: log2(chunk) steps,
        each the tile reshaped to [.., w/2, 2] and summed over the size-2
        axis (a sum of two elements has one order), then the leading
        identity. tl.sum over a longer axis names no order; these adds are
        the same whatever the launch config. The chunk is the tile's
        block along the axis, which the kernel pins (InductorPlan.strict_rblock:
        the persistent block, or the loop's block through
        inductor_meta["strict_reduction_rblock"]), lanes past the extent
        already at the identity; a kernel that pins no such block declines.
        `step`: one step of a chunked grid loop, the row axis of its
        [XBLOCK, R0_BLOCK] tile, XBLOCK the plan's ordered_step on every
        launch config: the tile is transposed, the same adds pair adjacent
        rows, and the step's partial enters the pair tree across the steps
        unbroadcast (Emitter.fold, chunk_loop: no identity is added)."""
        k, plan, order = self.k, self.real.inductor, cast(PairTree, s.order)
        (d,), (v,) = s.axes, vals
        shape = tuple(map(str, v.shape))
        if step:
            pinned = plan.ordered_step
            placed = len(shape) == 2 and k.axis[d] == 0 and not order.lead
            placed = placed and dtype == v.dtype
        else:
            pinned, placed = plan.strict_rblock, k.axis[d] == len(shape) - 1
        if (
            not k.parity
            or pinned != order.chunk
            or not placed
            or order.chunk & (order.chunk - 1)
            or v.dtype not in (torch.float32, torch.float64)
        ):
            raise NotImplementedError(
                f"schedule_tree: {order} along {d.name} of a {list(shape)} {v.dtype} tile"
            )
        t, w = v, order.chunk
        if step:
            shape = shape[::-1]
            if w > 1:
                expr = f"tl.permute({v}, (1, 0))"
                t = k.cse.generate(code, expr, dtype=v.dtype, shape=shape)
        lead = shape[:-1]
        sub = shape
        while w > 1:
            w //= 2
            sub = (*lead, str(w))
            expr = f"tl.sum(tl.reshape({t}, [{', '.join((*sub, '2'))}]), {len(sub)})"
            t = k.cse.generate(code, expr, dtype=v.dtype, shape=sub)
        if step:
            expr = f"tl.reshape({t}, [{lead[0]}])"
            return k.cse.generate(code, expr, dtype=v.dtype, shape=lead)
        expr = str(t) if dtype == v.dtype else f"{t}.to({triton_type(dtype)})"
        if order.lead:
            expr = f"0.0 + ({expr})"
        if expr == str(t):
            return t
        return k.cse.generate(code, expr, dtype=dtype, shape=sub)

    def splat(self, code: IndentedBuffer, s: Splat) -> None:
        k, shape = self.k, self.tile_shape(s.dims)
        outs = values(s.out)
        # the init constants, one per accumulator component
        consts: tuple[Any, ...] = (
            tuple(s.value) if isinstance(s.value, (tuple, list)) else (s.value,)
        )
        for out, val in zip(outs, consts):
            dt = out.dtype
            if dt is None:
                raise AssertionError(f"accumulator {out} has no dtype")
            if s.scan:
                expr = k.scan_acc_init_expr(dt)
            else:
                expr = _full(f"[{', '.join(shape)}]", val, triton_type(dt))
            name = self.acc_name.get(out)
            if (
                name is not None
                and self.chunked is not None
                and self.k.axis[self.chunked] == 0
                and len(shape) == 2
                and shape[0] == "1"
            ):
                # codegen_body's mix-order carry init
                expr = _full(f"[{shape[1]}]", val, triton_type(dt)) + "[None, :]"
            if name is None:
                self.val[out] = k.cse.generate(code, expr, dtype=dt, shape=tuple(shape))
            else:
                code.writeline(f"{name} = {expr}")
                self.val[out] = k.create_cse_var(
                    name, ValueRanges.unknown(), dt, tuple(shape)
                )

    def fold(self, env: Env, code: IndentedBuffer, s: Fold) -> None:
        """TritonKernel.fold rebinds the accumulators in place, which is what
        a Fold that is its slot's yield and the iter arg's only use means; a
        plain Fold read elsewhere gets a fresh value."""
        k = self.k
        accs = tuple(self.val[a] for a in values(s.acc))
        vals = tuple(
            self.entering(code, self._upcast(self.val[v]), accs[0].shape)
            for v in values(s.value)
        )
        outs = values(s.out)
        mask = None if s.mask is None else str(self.val[s.mask])
        if s.order is not None:
            # the pair tree across the steps of a chunked grid loop: the
            # lowest level's carry is the step's value on its first trip;
            # chunk_loop writes the trips and closes the levels above
            (acc,), (v,) = accs, vals
            if str(acc) not in self.tree_carries:
                raise NotImplementedError(f"schedule_tree: {s.order} outside its loop")
            low = acc if self.tree_carries[str(acc)] == 1 else f"{acc}_p0"
            code.writeline(f"{low} = tl.where(_t0 == 0, {v}, {low} + {v})")
            self.val[s.out] = acc
            return
        if all(o in self.inplace_folds for o in outs):
            first = None
            if s.rtype == "welford_reduce":
                loop = env.loop
                if loop is None:
                    raise AssertionError("welford_reduce fold outside a loop")
                # Inductor's flattened loop offset when the kernel defines it
                offset = "roffset" if self.rflat else f"{loop.dim.name}offset"
                first = f"{offset} == 0"
            res = k.fold(code, s.rtype, vals[0].dtype, accs, vals, mask, first=first)
            for o, r in zip(outs, res):
                self.val[o] = r
            return
        if len(accs) != 1:
            # a partition's fold of a side piece onto a reduction result: the
            # carry's helper, into fresh values
            acc_args, val_args = ", ".join(map(str, accs)), ", ".join(map(str, vals))
            if s.rtype in ARG_REDUCTION_TYPES:
                fn, args = (
                    f"{_ARG_ROOT_OPS[s.rtype]}imum_with_index",
                    f"{acc_args}, {val_args}",
                )
            elif s.rtype == "welford_combine":
                fn, args = "welford_combine", f"{acc_args}, {val_args}"
            elif s.rtype == "online_softmax_reduce":
                fn = "online_softmax_combine" + ("_with_sum" if len(vals) == 2 else "")
                args = f"{acc_args}, {val_args}, {config.use_fast_math}, {config.strict_signed_zero}"
            else:
                raise NotImplementedError(f"schedule_tree: plain fold of {s.rtype}")
            news = [k.cse.newvar(dtype=a.dtype, shape=tuple(a.shape)) for a in accs]
            code.writeline(f"{', '.join(map(str, news))} = triton_helpers.{fn}({args})")
            for o, nv in zip(outs, news):
                self.val[o] = nv
            return
        (acc,), (v,) = accs, vals
        # a string, or the ops handler's variable (then generate returns it)
        expr: Any = ir.get_reduction_combine_fn(s.rtype, v.dtype)(acc, v)
        shape = get_broadcasted_shape(tuple(acc.shape), tuple(v.shape))
        if mask is not None:
            # TritonKernel's spelling: combine, then keep acc off the mask
            new = k.cse.generate(code, expr, dtype=acc.dtype, shape=shape)
            expr = f"tl.where({mask}, {new}, {acc})"
        self.val[s.out] = k.cse.generate(code, expr, dtype=acc.dtype, shape=shape)

    def along(self, s: Scan | Sort) -> None:
        """TritonKernel.scan / sort (they write to the kernel's compute
        buffer): the scan's combine is the rtype's table combine, the raw fn
        the lowering's cumsum / cumprod pass, so _lift_helper spells the same
        helper."""
        k = self.k
        vals = tuple(self.val[v] for v in values(s.value))
        if any(o.dtype is None for o in values(s.out)):
            raise AssertionError(f"{type(s).__name__} result without a dtype")
        dtypes: tuple[torch.dtype, ...] = tuple(
            cast(torch.dtype, o.dtype) for o in values(s.out)
        )
        if isinstance(s, Scan):
            fn = ir.REDUCTION_COMBINE_FN[s.rtype]

            def combine(a: Any, b: Any) -> Any:
                return tuple(fn(x, y) for x, y in zip(a, b))

            # TritonKernel.scan's partial scan alone: the carry of a looped
            # scan is the IR's (a Loop slot, LastLane, Step, two wheres)
            dtypes = tuple(upcast_compute_type(dt) for dt in dtypes)
            masks = k.scan_masks()
            if k._load_mask:
                raise AssertionError("ops.scan not supported inside ops.masked")
            wide = [k.scan_broadcast(v, dt) for v, dt in zip(vals, dtypes)]
            # the scanned dim's own tensor axis: TritonKernel's default is
            # its first reduction axis, which a tree kernel with two reduce
            # trees scanning the second does not want
            res = k.scan_partial(dtypes, combine, wide, masks, dim=k.axis[s.axis])
        else:
            # TritonKernel.sort takes no axis: it sorts the first reduction
            # axis, and triton_helpers.sort_with_index sorts the last tensor
            # axis only; the two agree on a kernel with one reduce tree whose
            # sorted dim is that tree. A tree kernel sorting beside a second
            # reduce tree has no spelling: declined by name, not sorted along
            # the wrong axis
            last = k.triton_tensor_ndim() - 1
            if k.num_reduction_dims != 1 or k.axis[s.axis] != last:
                raise NotImplementedError(
                    f"schedule_tree: sort along {s.axis.name} beside another reduce tree"
                )
            res = k.sort(dtypes, vals, s.stable, s.descending)
        for o, r in zip(values(s.out), res):
            self.val[o] = r

    def last_lane(self, s: LastLane) -> None:
        """TritonKernel.scan's select of the block's last lane; the base and
        block names are the flattened ones in a parity kernel, the dim's own
        otherwise (the rflat rule)."""
        p = s.axis.name
        base, block = (
            ("rbase", "RBLOCK") if self.rflat else (f"{p}base", f"{p.upper()}BLOCK")
        )
        self.val[s.out] = self.k.scan_last_lane(self.val[s.value], base, block)

    def step(self, s: Step) -> None:
        """The loop's iteration predicate, spelled inline where it is read
        (`roffset > 0`, as TritonKernel.scan writes it): a variable named by
        its text, no line."""
        offset = "roffset" if self.rflat else f"{s.dim.name}offset"
        self.val[s.out] = self.k.create_cse_var(
            f"{offset} > 0", ValueRanges.unknown(), torch.bool, ()
        )

    def close_loop_cse(self, env: Env) -> None:
        """TritonKernel's loop close: cse.invalidate(outside_loop_vars) keeps
        the entries whose variable is a load's result, a store's value outside
        the reduction or a reduction's result, and drops every other one (a
        constant, a hoisted check_bounds assert, an outside member's op), so
        a later segment spells them again. The lowering already records such
        statements again per segment; here their text leaves every enclosing
        scope's CSE so the Emitter spells them again rather than hitting the
        first. A scalar load's raw tl.load var is not its final var and goes;
        its broadcast stays, inert (its key names the dropped var)."""
        e: Env | None = env
        while e is not None:
            d = e.scope.new_items if isinstance(e.scope, ScopedDict) else e.scope
            for key in [key for key, v in d.items() if v not in self.outside]:
                del d[key]
            e = e.parent

    def loop(self, env: Env, lp: Loop) -> None:
        """The loop body is built in a child env and spliced after the parent
        flushes, so anything the body defines in the parent (an entry of a
        top-level dim, as TritonKernel writes to its body) precedes the loop."""
        k, d = self.k, lp.dim
        p, block, tree = d.name, self.block_name(d), self.tree_of[d]
        inits = IndentedBuffer()
        for arg, init in zip(lp.iter_args, lp.inits):
            name, v = self.acc_name[arg], self.val[init]
            if str(v) != name:
                inits.writeline(f"{name} = {v}")
                v = k.create_cse_var(name, ValueRanges.unknown(), v.dtype, v.shape)
            self.val[arg] = v
        if self.p.chunk_of(d) is not None:
            self.chunk_loop(env, lp, inits)
            return
        child = Env(env, lp)
        k.active.add(p)
        self.bind(child)
        k.iteration_ranges_codegen_header(tree, child.header)
        if self.rflat and d is self.inner[-1]:
            k.codegen_reduction_indices(child.header)
        self.region(child, lp.body)
        self.close_loop_cse(env)
        for arg, y in zip(lp.iter_args, lp.yields):
            if str(self.val[y]) != str(self.val[arg]):
                child.code.writeline(f"{self.val[arg]} = {self.val[y]}")
        k.active.discard(p)
        self.flush(env)
        env.code.splice(inits)
        stages = ""
        if torch.version.hip and get_triton_version() > (3, 2):
            stages = ", num_stages = 2"
        env.code.writeline(f"for {p}offset in tl.range(0, {p}numel, {block}{stages}):")
        with env.code.indent():
            env.code.splice(child.code)
        self.bind(env)
        for arg, r in zip(lp.iter_args, lp.results):
            v = self.val[arg]
            if d not in r.dims and self.n_uses[r] > 0:
                # a per-step carry that is read after the loop: TritonKernel
                # names it there (post_loop_combine's `result = acc`, in
                # reduction order; a full-tile Reduce's lines would follow in
                # loc order, but no kernel mixes the two under the scalar
                # gate); a reduction's carry hints the autotuner (a looped
                # scan's carry is read by nothing and hints nothing); a
                # full-tile carry feeds its Reduce by name
                out = k.cse.newvar(dtype=v.dtype, shape=v.shape)
                env.combine.writeline(f"{out} = {v}")
                # (an ordered sum's carry is per step under either rule)
                if (
                    r in self.reduction_carries
                    and self.real.inductor.scalar_accumulators
                ):
                    k.autotune_hints.add(AutotuneHint.SCALAR_ACCUMULATORS)
                v = out
            self.val[r] = v

    def chunk_loop(self, env: Env, lp: Loop, inits: IndentedBuffer) -> None:
        """The loop over the program's chunk of a chunked grid dim, as
        codegen_body's mix-order branch spells it: the dim's tail mask, its
        entries (at first use) and `xindex += XBLOCK` open each step; the
        carries are final after the loop (no post-loop combine, no
        scalar-accumulator hint).
        With an ordered carry (Fold.order) every program walks its whole
        chunk (the rows a short last chunk is missing are steps under the
        tail mask, each adding the sum's identity) and the chunk / step
        steps are walked as nested two-trip loops, one per level
        of the pair tree across the steps: level l's carry is its first
        trip's value, then that plus the second's, and is the value of level
        l + 1's trip. A free-order carry beside it adds every step as before."""
        d = lp.dim
        p, block, tree = d.name, self.block_name(d), self.tree_of[d]
        plan = self.real.inductor
        ordered = [s for s in lp.body if isinstance(s, Fold) and s.order is not None]
        levels = 0
        if ordered:
            step, chunk = plan.ordered_step, ordered[0].order.chunk
            # a short last chunk walks its missing rows under the tail mask
            whole = sympy.Eq(sympy.Mod(d.extent, chunk), 0)
            sv = V.graph.sizevars
            masked = self.real.tails[d.name] or sv.statically_known_true(whole)
            if step is None or not masked or plan.chunk != chunk:
                raise NotImplementedError(
                    f"schedule_tree: {ordered[0].order} across {p} in steps of {step}"
                )
            levels = (chunk // step).bit_length() - 1
            for s in ordered:
                self.tree_carries[str(self.val[s.acc])] = levels
        child = Env(env, lp)
        self.bind(child)
        if self.real.tails[d.name]:
            child.header.writeline(f"{tree.mask_name()} = {tree.name} < {p}numel")
        # the dim's entries are written at first use by codegen_indexing
        # (emit_entry), as Inductor's chunk loop writes them; the increment
        # closes the step's header when it is first flushed
        self.step_tail = (child, f"{tree.name} += {block}")
        self.region(child, lp.body)
        # codegen_body's mix-order branch never invalidates the CSE at the
        # chunk loop's close (triton.py 7093-7183), unlike the reduction
        # branch; nothing is recorded ahead of this loop, so nothing to keep
        for arg, y in zip(lp.iter_args, lp.yields):
            if str(self.val[y]) != str(self.val[arg]):
                child.code.writeline(f"{self.val[arg]} = {self.val[y]}")
        self.flush(env)
        env.code.splice(inits)
        carries = [str(self.val[s.acc]) for s in ordered]

        def trips(l: int) -> None:
            stages = "" if l else ", num_stages=NUM_STAGES"
            env.code.writeline(f"for _t{l} in tl.range(0, 2{stages}):")
            with env.code.indent():
                if l == 0:
                    env.code.splice(child.code)
                    return
                trips(l - 1)
                for c in carries:
                    up, low = c if l == levels - 1 else f"{c}_p{l}", f"{c}_p{l - 1}"
                    env.code.writeline(
                        f"{up} = tl.where(_t{l} == 0, {low}, {up} + {low})"
                    )

        if ordered:
            # the lower carries take the top one's type; no value of theirs
            # is read before a first trip writes it
            for c in carries:
                for l in range(levels - 1):
                    env.code.writeline(f"{c}_p{l} = {c}")
            if len(carries) * (levels - 1) != plan.ordered_carries:
                raise AssertionError(
                    f"schedule_tree: {len(carries)} ordered carries of {levels} levels, the plan priced {plan.ordered_carries} more"
                )
            trips(levels - 1)
        else:
            env.code.writeline(f"split_size = min(RSPLIT_SIZE, {p}numel - {p}offset)")
            env.code.writeline(
                f"for _ in tl.range(0, split_size, {block}, num_stages=NUM_STAGES):"
            )
            with env.code.indent():
                env.code.splice(child.code)
        self.bind(env)
        for arg, r in zip(lp.iter_args, lp.results):
            self.val[r] = self.val[arg]


class TreeComboKernel(ComboKernel):
    """Inductor's ComboKernel over the tree's Adapters: partition, dispatch,
    heuristics, meta, static numels, block baking, the shared-body form and
    the launch are its own code; each sub-kernel's body is the Emitter's
    root buffer, spliced by `Adapter.codegen_body` when ComboKernel asks
    for it (`Emitter.source(body_only=True)` leaves it on the Adapter).
    `call_kernel` names the shadow record the hook appended."""

    record: Any = None

    def call_kernel(self, name: str) -> None:
        if self.record is not None:
            self.record.kernel_name = name
        super().call_kernel(name)


__all__ = ["Adapter", "Emitter", "TreeComboKernel"]
