# Schedule-tree fusion: open work

Status as of 2026-12-01. The pipeline is scheduler IR -> schedule tree ->
realization -> LoopIR -> Triton emission (flag
`torch._inductor.config.triton.schedule_tree_fusion`). Modes: `replace`
(Inductor's grouping, every kernel emitted by the tree) and `take_all` (plus a
post-pass that fuses pairs Inductor kept apart).

Principles every item below follows:

- Moves generate candidates, legality comes from IR dependencies, and one small
  selection hook picks. No per-pattern gates, no planner thresholds kept as
  rules, no FX rewrites for a single case.
- Decisions read size hints only, never guards (no recompiles).
- No slowdowns versus Inductor. A non-Inductor choice is taken only when the
  hook predicts a win beyond its error margin.
- The realization owns structure; the autotuner owns configs (block sizes,
  warps, stages).
- Fusion (which nodes share a kernel) and codegen (how one kernel is
  realized: structure, tiling, blocks, persistent vs looped, peel) are
  evaluated separately. Codegen is measured with Inductor's grouping held
  fixed; fusion by kernel set and bytes saved. A fusion is priced with the
  codegen it will actually get.

Branches below are on github.com/eellison/pytorch; side branches start from
`2b36b7a9106f`.

## In progress

1. Phase 3: delete parity-forced code (branch `eellison/schedule-tree`).
   Done: G0, G1a, G4, G1c, G2b, G2a (eviction hint from the IR, Inductor's
   rule), G1b (addresses print in the program's slots). Next: G2c (emitter
   body from LoopIR), G3 (delete lowering emulation), then a full milestone
   run.
2. Realization-owned configs (`eellison/st-configs`). Tree-planned kernels
   generate their own config candidates (per-nest blocks, lane block >= one
   128-byte line, occupancy and register budget) and pass an explicit list to
   the runtime autotuner. This removes the two-reduce-tree limit of looped
   kernels and the copied 1024 persistent cutoff. The candidate set must be a
   superset of Inductor's on Inductor-shaped kernels.
3. Peel: split a reduction range at piecewise-read boundaries (cat, pad,
   slice-backward), any number of pieces, any combine (sum, max, argmax,
   Welford, online softmax), forward and backward (`eellison/st-gptoss-sink`).
   Motivating case: GPT-OSS attention sinks, a 1025-wide softmax row at 212 us
   against a 59.6 us hand-written kernel. The primitive: an atom partitioned
   into pieces (`Kernel.pieces`; a piece is a Dim with `Index.offset`, or a
   constant; combined by Fold); chunk, peel, split and combo are one notion.
4. Mix-order from first principles (`eellison/st-mixorder-fp`). Replace
   `MixOrderReduction` / `FusedMixOrderReductions` and the tree's
   `_plan_pair` / `_chunk_candidate` / `_mix_order_declined` with one move
   (blocked grid dim + loop carry + partial + finalize), one legality rule (no
   in-kernel reader of a grid-reduced output) and the selection hook. Steps:
   C1 hook in the post-pass, C2 RMS-bwd reduction hint, C3 the move at the
   fuser position, C4 delete the planner, MO2 the finalize as an ordinary
   reduction kernel.
5. Compile time (gate: <= 1.1x Inductor's). `eellison/st-postpass`
   (2026-12-04): the collapse predicate runs on the structure's program
   count before any realization, a pair with the structure of one already
   declined reuses its decline (fusion._pair_key), and Cmp memoizes its
   symbolic questions per graph; heavyweight_ctr_instagram full_graph_003's
   post-pass went 232 s -> 10 s (compile 282 -> 59 s against 53 s off).
   Then: a pair of unchanged nodes is not re-planned after a taken fusion
   (the identity set in fuse_post_pass), a tower's slice offset is folded
   out of the pair key, and the cost model enumerates a step's sectors
   once per access shape (ig_stories 003: the post-pass's 60%). Still
   open: a taken plan's structure is not reused across identical towers
   (a plan is its nodes'; a structural plan template would need
   re-binding). A tree kernel's autotune list compiled at first call
   (omni_retrieval 037: a 13-entry list on one kernel, ~2 s over off) is
   the default-mode list policy (triton_emit.default_list: the analysis's
   primary, its warps-only and single-halved-block neighbours, Inductor's
   own picks; the generator's full alternates under max_autotune only).
   The first form capped the list at Inductor's length (one under a
   reduction hint) and left 19 of 109 BB rows 1.1x-1.6x behind coordinate
   descent (agent_space/LIST_POLICY_CD.md, Astra a_listA.txt); without the
   cap 4 remain, the fast set matches the full union (0.851) and the ten
   graphs compile at or under the full union on eight. Still open there:
   the policy is only as complete as the generator's list (configs.candidates
   keeps six persistent / eight looped entries ahead of the selection; a
   half-block variant may recompute its warps and then is not a one-field
   neighbour; a z grid or an unsupported reduction tree bypasses the
   selection), a doubled grid block and a deeper downward warps ladder are
   not generated (pointwise_527d, var_mean_f7f8), and a same-box compile
   comparison of capped / revised / full union is still owed.

6. Windows as reductions (`eellison/st-trees`, 2026-12-05; window.py,
   agent_space/DESIGN_84dec.md, Astra a_window.txt). A fusion candidate's
   member whose body is n loads of one buffer at a lattice of constant
   offsets combined by add / maximum / minimum (Inductor's pool lowerings
   unrolled) is a reduction over the window; var_mean_84dec went from 1.25x
   to 0.65x of Inductor. Still open: a plain-form fallback when the window
   form declines where the plain form fused (an overlapping window, stride 1
   over a width-16 row: the window's equal-stride terms make the access
   opaque, the plain taps are a recompute; a retry must rebuild the plain
   members and proposals, not re-run realize_candidate, and `Realized` must
   carry the form into `Plan`); `mul -> prod` (the tree spells prod; the
   product test is the negative until then); the peel proposals take their
   vars from `joined_body(s._body)` while a window member's are new (align
   before a peel and a window combine); the tests should trace the pool's
   store to its reduce and assert the reduced extent (16, 2x2, 9), the exact
   input set and a bf16 / channels-last plane.

## Stopgaps still standing (eellison/st-cfg2, 2026-12-02)

Named declines the per-nest budgets do not replace; each goes when the
arbiter (`eellison/st-arbiter`) prices the plan it holds back. No threshold
is to be invented in their place.

- `realization._realize_generalized_levels`'s "N sibling levels of pointwise
  members (no cost model)" is gone (MIXORDER_FP_PLAN.md 3ag): A_rope with it
  lifted is a 1.07x win on this tip (105.7 against 107.3 us); the 106 -> 3985
  us of st-cfg2 val1 was a kernel-wide state price (262144 x live for tensors
  of 8192 and 2048), which the per-value contract no longer charges. Its
  other candidates are refused by the collapse rule or the estimate.
- The serial-steps cap (> 1024 dependent loop steps per program) retired
  on the integration branch into the cost model's latency term
  (cost.py `latency_bytes`, GUARDS "latency"); T4b_Q4_row_col_fp8_minprog1
  stays declined there. Nothing of it remains in the realizer.
- `realization.unconfigured`'s looped-tree arms are retired (every looped
  tree has an owned block); its one-program pinned arm stays for plans of
  another realizer's (this realizer caps every floor at the extent).
- `realization.launch_exceeds` declines a grid dim the device cannot launch
  (BB sum_sum_f0e3bbdfb32f / aad9b35ce285: a held plan replicated the
  column sum along the pad members' column atoms, 128100 x 128104 x 16013
  programs). The decline is right on any device; the plan itself is the
  held / replicate planner's to refuse (a pure member replicated along
  atoms another member's padded view of the same axis names), on the
  fusion side.

## Not started

7. Delete the other planners the same way: combo kernels, split/sub-parent
   reductions, nested reductions. `FusedNestedReductions` currently bypasses
   the tree entirely.
8. The selection hook as one estimated time per candidate (bytes with
   coalescing amplification, L2 reuse, occupancy from grid and per-program
   state, launch cost), with constants from device properties only. Do this
   after item 2 lands, so the model is not fitted to borrowed configs.
   Validate rankings on the BB corpus; when one is wrong, name the missing
   physical effect.
9. Fusion classes still declined on the BB corpus (counts from 500 repros):
   independent kernels with no shared data, e.g. a constant fill (16); reads
   past an atom's extent (7); more grid atoms than Inductor's tiling names
   (7); reads at a negative offset (6); gathered or opaque indices (7).
10. In-kernel code quality. On most BB repros the reference kernel wins with
    the same kernel count: padding of non-power-of-two rows, persistent vs
    looped, block shape. This is realization work, not fusion work.
11. Known gaps: read maps for strided reads under a split (nvfp4); global
    amax; split scans; re-partitioning (T4b); cooperative reductions are
    fenced; the tree declines under `cpp_wrapper`; TMA mix-order stays on the
    planner; an emitter bug with `r1_mask` in reduce-then-cumsum (S5).
12. Testing: keep the BB corpus as a standing gate (kernel set, numerics
    against eager/fp64, time, compile time). Add model-shaped cases forward
    and backward, e.g. GPT-OSS sinks, interleaved SwiGLU, MoE routing.
13. Quant suite: block-local amax / nvfp4 scales (uniform partition), nvfp4
    packing (read map for a stride-2 read under a split), global amax ->
    scale -> cast (grid reduction + finalize, then a dependent pass), fp8
    row+column scaling (Q2b: store-aware block shapes), row and column quant
    together (T4b: re-partitioning via the partition primitive).
14. Upstreaming: rebase `eellison/schedule-tree-stack` onto main. Four
    Inductor bug fixes in that stack (commits 2-5) need review on their own.

15. One collapse predicate (eellison/st-collapse): realization.collapsed,
    device-derived (programs under the SM count while a member's own grid,
    one program per parallel element of a reduction or per WAVE_LANES of a
    pointwise, is a wave or more and each program holds more than one of
    them), called by the planner on every fusion candidate ahead of the
    estimate (fusion.realize_candidate, the forced mode's bypass there);
    invariants.grid_not_collapsed restates the same rule independently as
    the backstop. st-weird4's _collapsed / COLLAPSED_WORK and st-cfg2's
    grid_collapse are gone.

16. Arbiter sequence fidelity (after the fast set): the isolated sequence is
    not yet the graph's region. On BB sum_84a4b14c240d Inductor's two-kernel
    sequence replays at 24.4 us where the whole graph in mode off replays at
    18.1 us, and the tree's 0.76x there does not move the graph: the module's
    random inputs at hint sizes (an 8192x768 bool mask into a `where`, random
    bits where the graph's mask is not), allocation / alignment, and what the
    graph's other kernels absorb. The instrument is settled (CUDA-graph
    replay); the inputs and placement are the next step.

17. The store-span readers (interpret, interpret_check, invariants.tile_within_budget)
    follow the emitter's generalized store branch (plan 3au-3av): a store's lanes
    are its value's dims plus every tensor axis its address walks, less a
    partial's chunk slot. Not modeled yet: a parity-mode store inside a
    reduction, which the emitter broadcasts over every active tree
    (triton_emit's parity branch), and a load whose mask spans a dim its
    address does not (the mask-only axis), and a store whose mask spans a dim
    its non-constant address does not (the readers take the mask's dims only
    for a constant address; the emitter's spans ignore the mask too, Triton
    broadcasts to the mask's shape -- st-maskspan fixed the emitter side,
    the readers are to be checked against it). All need a naturally lowered
    fixture before a rule.

18. The issue term's sides are the Inductor-shaped lowering's statement count,
    which can exceed the tree's for the same work (mbl_feed: 110.9M against
    59.0M, plan 3am): a pricing asymmetry to revisit by counting both sides
    from one spelling.

19. The launch credit (2.1 us floor + 0.45 us) declines pointwise_bd36's
    1 us win on a launch-bound 8-10 us graph (saved 5.1 MB against the margin
    of its 31 MB; plan 3au): calibration's / the arbiter's row, with the
    size-dependent finalize (finalize_bench: 32 KB 2.8 us ... 6 MB 8-17) and
    step_bytes' missing sector amplification as the measured-input fixes
    behind it.

20. The generator's primary warps for a persistent kernel follow the largest
    nest's own tile (3aw); the config agent's items: the primary from the
    live tile rather than the step, and the member order deciding which
    split gets which range tree (T7b), to be canonicalized.

21. After the member join (`eellison/st-axisjoin`; agent_space/AXIS_JOIN.md,
    Astra a_axisjoin.txt / a_axisjoin2.txt, Fable f_axisjoin.txt). A member
    is built from `LoopBody.merge_loops()` of its node's body, so joined
    vars carry their structure in unify's chain, not in their shape. Open:
    a partition (peel) carried across the node form's re-split names the
    old body's var (`_take_node_form` keeps `cand.partition` while
    `resplit_lowering_pair` replaces the body; Astra's pin: row and column
    reductions over [8192, 513], the column member's partition on p0=513,
    re-split to 32 parts -> [p0=32, p1=513, p2=256]); a rectangular 2-D hold
    on a joined pointwise var is spelled as a 1-D run (`_tiled_hold` skips
    rank one; the Float8 tensorwise case measured better that way, 37.3 vs
    38.6 us, not a universal result); the channels_last 9x9 mean + layer_norm
    going from three loop nests to two is a structural claim, untimed under
    the test's exact config.

22. The per-program floor (plan 3as-3bi): the shadows re-price the sides under each shadow
    context (fusion._repriced: two extra kernel_cost passes per side per select call on the
    live path); gate them behind the shadow records or cache per shadow kind. Tests still
    owed: a side-driven decline -> take decision and a config-ranking check through
    time_bytes with the floor on; amax_sum_bf78's op8 + op9 pair measured in isolation at the
    re-priced configs. Measurements to extend: t_CTA at 16 warps rests on one bench point
    (213 ns); the mean_sum production kernel implies 111 ns against the bench body's 81 (a
    residual the table states as a lower bound).

22. The band's follow-ups (Astra a_band.txt, non-blocking): the q60 and
    n >= 20 choices were made on the same 91 rows the leave-one-out
    summarizes; freeze them and evaluate on a held-out set (the internal
    sample's next shards) with the compile cost and the residual losses
    beside; the audit key is the default sequence's raw source hash (a
    canonical identity would de-correlate repeats; a live-gated fit would
    need the 100% in-band vs 5% out-of-band inclusion corrected: record
    mode and the gate "always" avoid it); integration tests run with the
    audit off: a mode x gate x audit routing test, a failed-replay test
    and a family / logged-ratio round trip are owed. The fallback on an inconclusive
    arbitration (Inductor stands) is to be revisited once the calibration and
    the candidate dataset exist; the batch report counts the routed decisions
    that end inconclusive and why.

23. (22 is the per-CTA floor's list on `eellison/st-percta-on`.) The arbiter's
    sequence spells the wrapper's finalize of a plan's partials (plan 3bk:
    `_finalize_statements` mirrors `finalize_partials`), so a grid_reduce in
    wrapper form is timed instead of excluded. Still excluded: a partial whose
    output is a NonOwningLayout view (the wrapper reduces into a temporary and
    `copy_`s through the view: two statements the sequence does not spell yet),
    a workspace that is no argument of the kernel, a reduction without a
    finalize op, and an absorbed finalize (`node.absorbed`). The one real
    capture in test_arbiter_measures_the_wrapper_finalize is a run, not a
    comparison against the wrapper's own time of the same finalize. The
    spellability pre-pass sees removed partials too (the wrapper skips them),
    so a removed partial with no finalize op excludes a plan it need not.
