"""Schedule-tree fusion: an explicit loop structure shared by fusion and codegen.

Layers (one module each):
  structure   dims with symbolic extents, split/merge unification per candidate
              kernel, roles, the tree and the placement rule
  legality    exact per-edge check on the real indices (arithmetic, no solver)
  realization grid / tile / seq per dim, constraints, enumeration and cost;
              recomputed from the tree, never committed during fusion
  loopir      the transient per-kernel form the tree lowers to
  lower       tree + LoopBodys -> loopir.Program
  triton_emit loopir.Program -> Triton source through a TritonKernel adapter
  fusion      the additive post-pass over the scheduler's node list
  peel        the peel move: a looped piecewise row cut into pieces

Importing the package imports none of them: an emitted kernel imports
`launch`, the runtime side, in every compile worker.
"""
