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
   rule), G1b (addresses print in the program's slots), G2c-1 (the body in
   program order, one buffer per env; full milestone at eb1507309772 clean:
   0 oracle mismatches on 56k kernels, fallbacks unchanged, timing tail
   re-measured at 1.00x), its fix ac7db9166664 (a segment's index entries at
   its head; the milestone's one slowdown, r2a train_dyn
   `..._full_mul_slice_29` 1.17x with spills 34 -> 82, back to 1.007x with
   Inductor's registers), G3a (one ops.masked spelling, where(pred, body,
   other), folded by one identity when the body is a load whose `other` is
   the masked `other`; the direct-load shortcut and its body-graph
   inspection are gone), G3-i (one record-time CSE scope per region chain;
   the segment-scoped op_cache and verify's segment rule are gone), G3-ii
   (a masked load's lanes are its address's dims' masks and the predicate;
   the need_dense emulation and `_Recorder.invariant` are gone), G3-iii (a
   statement's trees are the kernel's structure, a store as dense as its
   value; the in_reduction / reduction flags, `active_dims` and the
   grid-only store rule are gone), its amendment (a masked load missing a
   grid dim on the dense tile), G3-iv (entering broadcasts only a value
   narrower than the reduce tile). Milestone m2_g3 PASS (MILESTONE_G3.md).
   Phase 3 done: agent_space/shadow/PHASE3_DONE.md lists what remains
   parity-forced and who owns it.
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
5. Compile time (`eellison/st-compiletime`). `fuse_post_pass` re-plans too
   much: 145 s vs 16 s on a 90-kernel graph. Worklist re-planning, plan memo
   by member set, cheap legality and zero-benefit checks before realization.
   Target: <= 1.2x Inductor's compile time. Parked (2026-12-01): the
   post-pass re-plans every window pair after each fusion with no memo; the
   plan is in `eellison/st-compiletime`'s agent_space notes.
6. Correctness fixes from the BetterBenchmark sweep (`eellison/st-bbfix`):
   split-reduction workspace store indexing, 3D pointwise grid without ZBLOCK,
   a column-sum finalize producing wrong values, an illegal memory access,
   load-mask mismatches.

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
15. Emit through Helion (eventually): the Inductor-to-Helion backend lives
    in pytorch/helion#4488 (hook #204025, InductorChoices.use_native_matmul),
    and Helion itself can target Triton or CuteDSL. The realization
    corresponds to Helion's tile strategy, so LoopIR could be emitted as
    Helion and reuse its autotuning and, through its CuteDSL backend,
    Blackwell features (TMA, warp specialization). It is also a performance
    yardstick: the same structure in Helion shows whether a gap is structure
    or codegen.
16. Layout-independent, vectorized RNG. Today rand4x (4 values per Philox
    round) applies only to 1-D blocks (TritonOverrides._can_use_4x_random
    requires triton_tensor_ndim() == 1); other block shapes fall back to
    per-element tl.rand, and the random stream depends on the kernel's
    spelling, so the tree copies Inductor's tiling for RNG members (lower.py
    rng tiling query). Wanted: each value a pure function of (seed, global
    element index), with the Philox round shared across 4 consecutive lane
    elements for any block shape, so RNG ops can be re-tiled and fused freely
    and still run fast (ideally matching eager's stream, cf.
    align_random_eager).
17. In-kernel top-k for short rows. DeepSeek-V3's grouped top-k router
    (8192 x 256, k=8) spends 300 of 326 us in aten::topk (130x off the
    bound); a hand kernel doing iterated argmax in registers with a carried
    mask runs at 20.1 us (16x). In the tree: top-k as k reductions with a
    carried mask (no extern), so it fuses with the router's softmax/grouping.
    Reference: /data/users/eellison/st-ideal/kernels/c9_grouped_topk.py. Not
    immediate.
18. Inductor-side follow-up (from phase 3 G3-i, Dec 8): `dynamic_scale_rblock`
    replaces a reduction config's largest R block at a hard register
    threshold (n_regs > regs_per_SM / max_threads, 32 on H100) instead of
    keeping both shapes as autotune candidates; at the edge it can keep the
    slower one. Seen on the LM-loss backward kernel of DebertaV2 (dynamic):
    the tree's kernel, two scalar reloads lighter than Inductor's, sits at
    exactly 32 registers, keeps R0_BLOCK=2048 and runs 1.157x slower than
    Inductor's halved 1024 block (29 registers); the same kernel static runs
    0.953x. Any lighter Inductor kernel can land there too. No runtime change
    in phase 3; raised with Elias.
19. Narrow load then broadcast vs dense load, as a priced choice (from the
    G3 milestone, Dec 8). A load under a predicate whose value misses a dim
    of the kernel's tile can be loaded narrow (one row / column) and
    broadcast after, or loaded on the dense tile (the pointer broadcast, as
    Inductor's need_dense). Measured both ways on the corpus: narrow won
    0.75x on dpa_product `..._repeat_sub_sum_view_676` (five instances) and
    lost 1.25x on ads_prospector `..._var_mean_71` and 1.26x on mtml_ctr
    `..._slice_sub_192` (the broadcast of a loaded tensor is a layout
    conversion, inside the loop when the load is). The G3-ii amendment
    fixed the dense tile for a value missing a grid dim (the row shape stays
    for a value missing reduce dims alone, Inductor's reduction-invariant
    rule). The realizer should price the two spellings per kernel (bytes
    saved vs the conversion) instead of a fixed rule; `_view_676` is the
    test case for the win, `var_mean_71` for the loss.
