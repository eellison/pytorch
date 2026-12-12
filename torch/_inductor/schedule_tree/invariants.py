"""Emission invariants: static checks on every planned tree kernel, run by
plan_kernel after lowering and emission (agent_space/INVARIANTS.md). Each
check is a class of loss or crash a real graph showed first; a failed check
declines the kernel by name (`invariant: <check>: <text>`, kind `invariant`,
the caller falls back to Inductor) and is logged. The checks read sizes,
slots, the realization's blocks and the emitted text: no timing.

The three layout checks (wave, coalesced, block-1 loop) decline a generalized
realization only: an Inductor-shaped kernel is Inductor's own layout, the
parity baseline, and there they are logged as observations.
"""

from __future__ import annotations

import logging
import math
import os
import re
from typing import Any

import sympy

import torch
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv

from .. import config
from ..runtime.hints import DeviceProperties
from ..utils import sympy_product
from ..virtualized import V
from . import configs
from .loopir import Load, Program, Store
from .lower import partial_dtype
from .realization import _lane_accesses, Realization, WAVE_LANES
from .structure import contiguous_atom, Kernel, Member


log = logging.getLogger(__name__)

# every decline and observation, for the suites and the fuzzer:
# (node names, check, text, declined)
records: list[tuple[list[str], str, str, bool]] = []

LARGE_FRACTION = 4  # an access is large at >= 1/4 of the kernel's largest access
LARGE_MIN_BYTES = 1 << 16
INDEX_PREFIX = (
    "i_"  # Index.sym names; a structure atom's symbol the program never bound
)


def check(
    kernel: Kernel,
    real: Realization,
    prog: Program | None,
    src: str,
    members: list[Member],
    device: torch.device,
) -> list[str]:
    """The failed checks' texts (empty: the kernel passes). Without a
    Program (before lowering and emission) only the realization checks run:
    Inductor's own config assertions fire inside the emission (a block floor
    of 10 reached TritonKernel.indexing's check_config from inductor_meta
    before any post-emission check could see it), so what reads the
    realization alone is checked first. A check that raises fails closed, as
    a failure of its own."""
    if not config.triton.schedule_tree_invariants:
        return []
    names = [m.name for m in members]
    layout = bool(real.inductor.generalized)
    # the decision's forced mode (the gate's and the tests' seam) takes a
    # plan as it is: the layout checks, performance refusals, observe there
    # as on an Inductor-shaped kernel; the hard checks decline regardless
    forced = os.environ.get("ST_FUSION_DECISION_BYPASS") == "1"
    out: list[str] = []
    for name, fn, hard in CHECKS:
        if (prog is None) != (name in REALIZATION_CHECKS):
            continue
        try:
            found = fn(kernel, real, prog, src, members, device)
        except Exception as e:
            found = [f"check error {type(e).__name__}: {e}"]
        for text in found:
            declined = hard or (layout and not forced)
            records.append((names, name, text, declined))
            if declined:
                out.append(f"{name}: {text}")
            else:
                log.debug(
                    "schedule_tree invariant (observed, %s) %s: %s: %s",
                    "forced" if layout else "inductor-shaped",
                    names,
                    name,
                    text,
                )
    if out:
        log.warning("schedule_tree invariant declines %s: %s", names, "; ".join(out))
    return out


def _hint(e: Any) -> int:
    return V.graph.sizevars.optimization_hint(sympy.sympify(e))


def _statements(stmts: list[Any]) -> Any:
    for s in stmts:
        yield s
        body = getattr(s, "body", None)
        if isinstance(body, list):
            yield from _statements(body)


def _prefix(key: str) -> str:
    # 'XBLOCK' -> 'x', 'R0_BLOCK' -> 'r0_'
    return key[: -len("BLOCK")].lower()


def _blocks(real: Realization) -> dict[str, list[int]]:
    """prefix -> the blocks the realization names for it: the candidates'
    (a generalized looped kernel), the tile blocks, the floors."""
    out: dict[str, list[int]] = {}
    plan = real.inductor
    if plan.configs is not None:
        for c in configs.candidates(plan.configs):
            for k, v in c.items():
                if k.endswith("BLOCK"):
                    out.setdefault(_prefix(k), []).append(int(v))
    for p, b in plan.tile_blocks.items():
        out.setdefault(p, []).append(int(b))
    for p, b in plan.min_blocks.items():
        out.setdefault(p, []).append(int(b))
    return out


def _pinned_to_one(real: Realization, prefix: str) -> bool:
    plan = real.inductor
    if plan.no_x_dim and prefix == "x":
        return True
    if plan.configs is not None:
        return any(p == prefix and pin == 1 for p, _, pin in plan.configs.grid)
    return False


# ---------------------------------------------------------------- the checks


def blocks_pow2(
    kernel: Kernel,
    real: Realization,
    prog: Program,
    src: str,
    members: list[Member],
    device: Any,
) -> list[str]:
    """Every block Triton is given is a power of two (tl.arange, the
    integration sweep's R1_BLOCK = 10 / R0_BLOCK = 3)."""
    out = []
    for p, bs in _blocks(real).items():
        for b in bs:
            if b < 1 or b & (b - 1):
                out.append(f"{p} block {b}")
    # a chunk is a loop bound and the grid's divisor, no block: off the
    # powers of two its step has to divide it, and the planner's step
    # (apply_rsplit_size's XBLOCK) is 16 from 512 rows up
    chunks = [real.inductor.chunk, *(g.chunk for g in real.grid)]
    for c in chunks:
        if isinstance(c, int) and (c < 1 or (c & (c - 1) and (c < 512 or c % 16))):
            out.append(f"chunk {c}")
    return out


def floors_fit(
    kernel: Kernel,
    real: Realization,
    prog: Any,
    src: str,
    members: list[Member],
    device: Any,
) -> list[str]:
    """No block floor above its tree's extent or on the scalar grid (no_x_dim:
    XBLOCK is 1 by construction; the fuzzer's seeds 57 / 235: the lane group's
    second-atom line floor landed on it as XBLOCK 8 and Inductor's
    check_config asserted inside the post-pass's costing)."""
    plan = real.inductor
    out = []
    for key, b in {
        **plan.min_blocks,
        **{f"{p.upper()}BLOCK": v for p, v in plan.tile_blocks.items()},
    }.items():
        p = _prefix(key)
        if int(b) <= 1:
            continue
        if plan.no_x_dim and p == "x":
            out.append(f"{key} floor {b} on the scalar grid")
        elif p in plan.tiling and int(b) > _next_pow2(_hint(plan.tiling[p])):
            out.append(f"{key} floor {b} above the {p} extent {plan.tiling[p]}")
    return out


def _next_pow2(n: int) -> int:
    return 1 << max(0, (int(n) - 1).bit_length())


def aranges_pow2(
    kernel: Kernel,
    real: Realization,
    prog: Program,
    src: str,
    members: list[Member],
    device: Any,
) -> list[str]:
    """Every literal a tl.arange spans and every block constant the text
    declares is a power of two (Triton: "arange's range must be a power of
    2"; the BB gate's var_mean_mean_3a94a106616a / 3f4aa90365fa): the text
    is the one place every source of a tile extent meets, whatever named it."""
    out = []
    for lit in re.findall(r"tl\.arange\(\s*0\s*,\s*(\d+)\s*\)", src):
        n = int(lit)
        if n < 1 or n & (n - 1):
            out.append(f"tl.arange(0, {n})")
    for name, lit in re.findall(
        r"^\s*(\w*BLOCK)\s*:\s*tl\.constexpr\s*=\s*(\d+)", src, re.MULTILINE
    ):
        n = int(lit)
        if n < 1 or n & (n - 1):
            out.append(f"{name} = {n}")
    return out


def symbols_bound(
    kernel: Kernel,
    real: Realization,
    prog: Program,
    src: str,
    members: list[Member],
    device: Any,
) -> list[str]:
    """No load or store index names an index symbol the program does not
    bind, and the emitted text names none (the i_l0 leak of a split member's
    second read, MOD_TILING.md 5b)."""
    bound: OrderedSet[sympy.Symbol] = OrderedSet(ix.sym for ix in prog.indices)
    bound.update(p.sym for p in prog.params if p.sym is not None)
    bound.update(prog.indirect)
    out = []
    for s in _statements(prog.body):
        index = getattr(s, "index", None)
        if index is None:
            continue
        for sym in sympy.sympify(index).free_symbols:
            if sym.name.startswith(INDEX_PREFIX) and sym not in bound:
                out.append(
                    f"{type(s).__name__.lower()} {s.buf.name}: {sym} is not bound"
                )
    leaked = sorted(OrderedSet(re.findall(rf"\b{INDEX_PREFIX}[A-Za-z]\w*\b", src)))
    if leaked:
        out.append(f"emitted text names {leaked}")
    return out


def storage_consistent(
    kernel: Kernel,
    real: Realization,
    prog: Program,
    src: str,
    members: list[Member],
    device: Any,
) -> list[str]:
    """Params of one storage agree on the dtype; a split's workspace is its
    partial's accumulation dtype (lower.partial_dtype: fp32 for a half
    output, else the output's; a mean cross entropy's int64 count keeps
    int64) and every store into or load from it carries that dtype; its
    parts are the split grid dim's program count."""
    out = []
    by_storage: dict[str, OrderedSet[torch.dtype]] = {}
    for p in prog.params:
        if p.storage is not None and p.dtype is not None:
            by_storage.setdefault(p.storage, OrderedSet()).add(p.dtype)
    for st, dts in by_storage.items():
        if len(dts) > 1:
            out.append(f"storage {st} is {sorted(str(d) for d in dts)} across params")
    for name, part in prog.partials.items():
        ws = part.ws
        if ws.role != "workspace":
            out.append(f"{name}'s partial buffer {ws.name} has role {ws.role}")
        want = partial_dtype(part.dtype)
        if ws.dtype != want:
            out.append(
                f"{name}'s workspace {ws.name} is {ws.dtype}, not its partial's {want}"
            )
        chunked = [g for g in prog.grid if g.chunk is not None]
        if ws.shape and chunked:
            g = chunked[0]
            parts = -(-_hint(g.dim.extent) // _hint(g.chunk))
            # the programs of one chunk across a batch outside the rows share
            # a slot: the slots divide the programs
            if parts % _hint(ws.shape[0]):
                out.append(
                    f"{ws.name} has {ws.shape[0]} parts for {parts} programs of {g.dim.name}"
                )
    for s in _statements(prog.body):
        if isinstance(s, Store) and s.buf.role == "workspace":
            if s.value.dtype not in (None, s.buf.dtype):
                out.append(
                    f"store {s.buf.name}: {s.value.dtype} into a {s.buf.dtype} workspace"
                )
        if isinstance(s, Load) and s.buf.role == "workspace":
            if s.out.dtype not in (None, s.buf.dtype):
                out.append(
                    f"load {s.buf.name}: {s.out.dtype} from a {s.buf.dtype} workspace"
                )
    return out


def grid_not_collapsed(
    kernel: Kernel,
    real: Realization,
    prog: Program,
    src: str,
    members: list[Member],
    device: Any,
) -> list[str]:
    """The launch is not under one program per SM while a member's own grid
    (one program per parallel element of a reduction, per WAVE_LANES of a
    pointwise) is a wave or more and each program holds more than one of
    them: the restatement of realization.collapsed, the planner's rule,
    kept apart so it stays a check (DistilBert's 80x, the 4-program column
    sum of test_guard_occupancy_wave)."""
    sms = DeviceProperties.create(device).multi_processor_count
    programs = max(1, real.programs)
    if programs >= sms:
        return []
    if real.baseline_programs is not None and programs >= real.baseline_programs:
        return []  # no fewer programs than Inductor's own kernel for these members
    for m in members:
        par = _hint(sympy_product(kernel.sizes[a] for a in m.parallel))
        own = par if m.is_reduction else par // WAVE_LANES
        if own >= sms and own // programs >= 2:
            return [
                f"{programs} programs on {sms} SMs while {m.name} is parallel over {par} ({own} programs of its own)"
            ]
    return []


def coalesced(
    kernel: Kernel,
    real: Realization,
    prog: Program,
    src: str,
    members: list[Member],
    device: Any,
) -> list[str]:
    """Each large access's stride-1 atom is the fastest digit of its dim
    (divisor 1), and that dim has a block above one (Astra's rule, a_coal.txt:
    a stride-1 coefficient on x // 1024 makes no run; BB sum_30fd5c612a69,
    MODS_sum_sum_0bad56ceb78f)."""
    grid = OrderedSet(prog.grid_dims)
    looped = prog.loop_dims()
    blocks = _blocks(real)
    accs: list[tuple[Member, Any, int]] = []
    for m in members:
        for a in _lane_accesses(m, True):
            if not a.terms or a.opaque or a.indirect:
                continue
            try:
                elem = V.graph.get_dtype(a.buf).itemsize
            except KeyError:
                continue
            spans = [
                (t.hi if t.hi is not None else m.ranges[t.var]) / t.lo for t in a.terms
            ]
            accs.append((m, a, _hint(sympy_product(spans)) * elem))
    if not accs:
        return []
    top = max(b for _, _, b in accs)
    out = []
    seen: OrderedSet[str] = OrderedSet()
    for m, a, b in accs:
        if b * LARGE_FRACTION < top or b < LARGE_MIN_BYTES or a.buf in seen:
            continue
        atom = contiguous_atom(m, a)
        if atom is None:
            continue  # no stride-1 term: no layout coalesces this stream
        ix = real.indices.get(atom)
        if ix is None or _hint(ix.length) == 1:
            continue
        seen.add(a.buf)
        where = f"{a.buf}'s stride-1 atom {atom} ({b >> 10} KB)"
        if _hint(ix.divisor) != 1:
            out.append(
                f"{where} is {ix.name} = {ix.dim.name} // {ix.divisor}, not the fastest digit"
            )
        elif ix.dim in grid and _pinned_to_one(real, ix.dim.name):
            out.append(f"{where} is on grid tree {ix.dim.name}, pinned to block 1")
        elif (
            ix.dim in looped
            and blocks.get(ix.dim.name)
            and max(blocks[ix.dim.name]) == 1
        ):
            out.append(
                f"{where} is on looped tree {ix.dim.name} at block 1 in every candidate"
            )
    return out


def no_block1_loop(
    kernel: Kernel,
    real: Realization,
    prog: Program,
    src: str,
    members: list[Member],
    device: Any,
) -> list[str]:
    """No looped reduce tree at block 1 in every candidate while a block of
    2 still fits the generator's own per-program state budget at the primary
    grid block (configs._nest_state with the nest's live count: f2eb6784cabb's
    784 one-row steps, BB_SLOW_ROWS.md 2). A nest whose live count fills the
    budget at block 1 (a three-stage split welford, live 10, the fuzzer's
    seed 161) is right at block 1 and passes."""
    inp = real.inductor.configs
    if inp is None or inp.persistent or not inp.nests:
        return []
    cands = configs.candidates(inp)
    if not cands:
        return []
    c0 = cands[0]
    ge = math.prod(c0.get(f"{p.upper()}BLOCK", 1) for p, _, _ in inp.grid)
    out = []
    for n in inp.nests:
        if not n.loops:
            continue
        # the generator widens a nest's innermost seq tree alone; its outer
        # loops are block 1 by construction
        p = n.loops[-1]
        key = f"{p.upper()}BLOCK"
        if inp.hints.get(p, 1) < 2 or any(c.get(key, 1) > 1 for c in cands):
            continue
        state = configs._nest_state(ge, n, {p: 2}, inp)
        if state <= configs.LOOP_STATE_BUDGET:
            out.append(
                f"looped tree {p} (extent hint {inp.hints.get(p)}) at block 1 in every candidate while block 2 fits the state budget ({state} of {configs.LOOP_STATE_BUDGET} at grid block {ge}, live {n.live})"
            )
    return out


# the checks that read the realization alone, run before lowering and emission
def tile_within_budget(
    kernel: Kernel,
    real: Realization,
    prog: Any,
    src: str,
    members: list[Member],
    device: Any,
) -> list[str]:
    """A looped kernel's emitted step fits the generator's per-thread budget,
    restated from the other end: the step is the widest tensor the Program
    materializes (a load's out or a store's value at the blocks of the dims
    it spans: the emitter keeps every value at its own span, so a sibling
    tree's block does not multiply in), the blocks are the emitted text's
    tile constants and each config's kwargs (the runtime's floors applied),
    the live values per element the generator's own per-nest estimate (the
    plan's config inputs; configs.step_live without them), the budget
    LOOP_STATE_BUDGET at the config's own warps. The LN backward one-program kernel's {R2 8, R1 4} step (1024 x 8
    x 4 x 3 live: 192 words a thread at 16 warps) fails it; T7's steps span
    two of its four trees at a time and pass. A persistent kernel's tile is
    not declined here: its policy (configs.persistent_fits with the model's
    live estimate) names kernels ptxas compiles cleanly (a welford's three
    components are not three tiles to it), so that comparison is
    modelcheck's note until the register probe replaces the estimate."""
    plan = real.inductor
    if plan.persistent:
        return []
    consts = {
        m.group(1).lower(): int(m.group(2))
        for m in re.finditer(
            r"^\s*([XYZR]\w*BLOCK): tl\.constexpr = (\d+)\s*$", src, re.MULTILINE
        )
    }
    m = re.search(r"configs=\[(.*?)\],\n", src, re.DOTALL)
    cfgs: list[dict[str, Any]] = []
    if m is not None:
        try:
            cfgs = list(eval("[" + m.group(1) + "]"))  # the decorator's literal list
        except Exception:
            cfgs = []
    from .triton_emit import config_lists, rides_inductor

    # a list that is Inductor's static rule is not the generator's offer: the
    # text's tile constants alone are checked
    if not cfgs or rides_inductor(real):
        cfgs = [{}]
    # Inductor's own configs for these hints are not the generator's offer.
    # On an Inductor-shaped kernel (not generalized) they are the configs
    # Inductor emits for the same loops anyway, so they are not a reason to
    # decline the tree's kernel (CE backward: Inductor's R0_BLOCK 8192 at 4
    # warps); a generalized emission's steps are the tree's own and stay
    # held to the budget
    theirs: list[dict[str, Any]] = []
    if prog is not None and plan.configs is not None and not plan.generalized:
        loads = OrderedSet(
            st.buf.name for st in _statements(prog.body) if isinstance(st, Load)
        )
        theirs = config_lists(real, device, len(loads), prog.n_reductions)[1]
    # the live values per element the generator budgeted the nests with
    # (one source for the two readings: the tile is restated here, the live
    # count is the generator's own); a plan without config inputs falls back
    # to the members' carries plus the step's loads
    if plan.configs is not None and plan.configs.nests:
        live = max(n.live for n in plan.configs.nests)
    else:
        rtypes = [mm.rtype for mm in members if mm.is_reduction]
        live = configs.step_live(rtypes)
    spans: list[list[str]] = []
    if prog is not None:
        chunked = next((g for g in real.grid if g.chunk is not None), None)
        for st in _statements(prog.body):
            if isinstance(st, (Load, Store)):
                moved = st.value if isinstance(st, Store) else st.out
                # the address's dims as the emitter reads them: simplified
                # with the indices' ranges (i // 16 with i < 16 spans nothing)
                addressed = OrderedSet([d.name for d in prog.index_dims(st.index)])
                dims = OrderedSet([d.name for d in moved.dims]) & addressed
                if isinstance(st, Store):
                    # a store's tensor is its value's dims and every tree its
                    # address spans (the emitter keeps those active: a value
                    # stored across a tile is written by every lane; a
                    # constant address takes the mask's), except a chunked
                    # dim a partial's address reads only through its slot
                    if not addressed and st.mask is not None:
                        addressed = OrderedSet([d.name for d in st.mask.dims])
                    dims = OrderedSet([d.name for d in moved.dims])
                    own: dict[str, list[Any]] = {}
                    for ix in prog.indices:
                        own.setdefault(ix.dim.name, []).append(ix.sym)
                    for d in addressed:
                        if chunked is not None and d == chunked.dim.name:
                            syms = own.get(d, [])
                            slots = [
                                FloorDiv(sym, chunked.chunk)
                                for sym in syms
                                if st.index.has(FloorDiv(sym, chunked.chunk))
                            ]
                            if slots and st.buf.role in ("workspace", "out"):
                                # the partial's row, when no index of the dim
                                # (every digit) and no gathered value spanning
                                # it remains beside the slot
                                rest = st.index
                                for slot in slots:
                                    rest = rest.subs(slot, sympy.Dummy("slot"))
                                through_gather = any(
                                    d in (dd.name for dd in prog.indirect[s2].dims)
                                    for s2 in rest.free_symbols
                                    if s2 in prog.indirect
                                )
                                if (
                                    not any(sym in rest.free_symbols for sym in syms)
                                    and not through_gather
                                ):
                                    continue
                        dims.add(d)
                spans.append([d.lower() + "block" for d in dims])
    out = []
    for c in cfgs:
        if c in theirs:
            continue
        blocks = {k.lower(): int(v) for k, v in c.items() if k.endswith("BLOCK")}
        all_blocks = {**consts, **blocks}
        if spans:
            elems = max(
                (math.prod(all_blocks.get(k, 1) for k in span) for span in spans),
                default=0,
            )
        else:
            elems = math.prod(all_blocks.values()) if all_blocks else 0
        if not elems:
            continue
        threads = 32 * int(c.get("num_warps", 4))
        words = -(-elems * live // threads)
        if words > configs.LOOP_STATE_BUDGET_PER_THREAD:
            out.append(
                f"{elems} elements x {live} live per step, {words} words a thread"
                f" over {configs.LOOP_STATE_BUDGET_PER_THREAD} ({threads} threads)"
                f" under {c or consts}"
            )
            break
    return out


REALIZATION_CHECKS = (
    "blocks_pow2",
    "floors_fit",
    "grid_not_collapsed",
    "no_block1_loop",
)

# (name, check, hard): a hard check declines every kernel; the others decline
# a generalized realization and are observed on an Inductor-shaped one
CHECKS: list[tuple[str, Any, bool]] = [
    ("blocks_pow2", blocks_pow2, True),
    ("floors_fit", floors_fit, True),
    ("aranges_pow2", aranges_pow2, True),
    ("symbols_bound", symbols_bound, True),
    ("storage_consistent", storage_consistent, True),
    ("tile_within_budget", tile_within_budget, True),
    ("grid_not_collapsed", grid_not_collapsed, False),
    ("coalesced", coalesced, False),
    ("no_block1_loop", no_block1_loop, False),
]
