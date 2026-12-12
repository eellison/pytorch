# Owner(s): ["module: inductor"]
"""A dims-less value crossing sibling trees of a generalized kernel is a 0-d
Triton value (triton_emit.Emitter._scalarize): mbl_feed's `_8` kernel held
plan, whose [1, 1, 1] bridges made Triton convert 2048-wide broadcast operands
through shared memory (159 us against 15). The checks are structural and
cannot pass vacuously: the replicating plan must be taken and run, the
bridges must be `.item()` values the stores consume, the compiled kernel must
have no wide convert_layout and no shared-memory stores, and the outputs must
match eager.

A reduce result of a rank-1 generalized kernel (one row per program, the row
its only tile dim) is recorded at its reduced shape, so its Store's pointer is
as wide as the value: TritonKernel.reduction_resize_and_shape records the
unreduced shape there, and the store addressed one element through a row of
identical pointers (var_mean_sum_53c8: 512 stores per output element). One
case per reduction kind: sum, prod, amax, amin and any fail without the
record fix, on the printed pointer and on the compiled one; argmax and argmin
are controls (an arg reduce's result was always allocated at its reduced
shape). A row-shaped consumer of the result keeps its lane-by-lane store.

That result is then a 0-d value (the bridge above), and a peeled row (1025 =
1024 + 1) folds its remainder element into it: Emitter.entering reads a
[1, ..., 1] element as a scalar (`.item()`), since a 0-d accumulator has no
tile (`tl.broadcast_to(v, [])` does not compile) and stays 0-d across the
combine. Without the record fix the
remainder was broadcast to the row and stored 1024 times. Without the bridge
the result is a [1] tensor, and a remainder element that is printed row-wide
(it reads a constant address) has no spelling there: the peel declines.

A value that does not span the axis a whole-tile reduce runs over (the row's
mean summed over the row again) is broadcast along it first, as
TritonKernel.reduction broadcasts to the dense tile: a 0-d value always was,
a [1] tensor (the same result where the bridge is off) reduced over its one
lane, a wrong sum."""

import os
import re
import tempfile
import unittest
from types import SimpleNamespace

import torch
from torch._inductor import config
from torch._inductor.codegen.triton import TritonCSEVariable
from torch._inductor.schedule_tree import fusion, triton_audit, triton_emit
from torch._inductor.schedule_tree.loopir import values
from torch._inductor.schedule_tree.triton_emit import _triton_has_item, Emitter
from torch._inductor.utils import IndentedBuffer, run_and_get_code
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)
from torch.testing._internal.inductor_utils import HAS_CUDA_AND_TRITON
from torch.utils._sympy.value_ranges import ValueRanges


def mbl_ce_bwd_manual(x, a, b):
    """The `_8` body as forward ops: the valid-label count, the per-token
    grad scale from it, the onehot grad's row sum, the softmax backward."""
    n, c = x.shape
    labels = torch.arange(n, device=x.device)
    valid = labels != -100
    count = valid.sum()
    g = torch.where(valid, (a + b) * 0.1 / count.to(torch.float32), 0.0)
    lab = torch.where(valid, labels, 0)
    onehot = torch.where(
        lab[:, None] == torch.arange(c, device=x.device)[None, :], -1.0, 0.0
    )
    go = onehot * g[:, None]
    lsm = torch.log_softmax(x, -1)
    return go - lsm.exp() * go.sum(-1, keepdim=True), count


ROW_REDUCES = {
    "sum": lambda t: t.abs().sum(-1),
    "prod": lambda t: (t * 0.01 + 1).prod(-1),
    "amax": lambda t: t.amax(-1),
    "amin": lambda t: t.amin(-1),
    "argmax": lambda t: t.argmax(-1).float(),
    "argmin": lambda t: t.argmin(-1).float(),
    "any": lambda t: (t > 2.5).any(-1),
}
# each over the row centered on its mean (abs: that sum would cancel).
# argmax and argmin are controls: an arg reduce allocates its result at the
# reduced shape (Emitter.reduce's `out`), so their stores never had the wide
# pointer. The cast keeps the cross-row partial's dtype the workspace's.
# The row kernel with a cross-row partial per program (the lane spelling),
# forced through the decision seam as test_schedule_tree_fusion's
# SINK_ROW_SEAM: the model's own verdict on it depends on the device
LANES_SEAM = {"ST_FUSION_DECISION_BYPASS": "1", "ST_FUSION_DECISION_PREFER": "lanes"}
_PTR_SPLAT = r"(%[\w.]+) = tt\.splat %[\w.]+ : !tt\.ptr<\w+> -> tensor<(\d+)x"
_TT_STORE = r"tt\.store (%[\w.]+), .* : tensor<(\d+)x!tt\.ptr"


@unittest.skipUnless(HAS_CUDA_AND_TRITON, "CUDA and Triton")
@unittest.skipIf(torch.version.hip, "the 0-d spelling is CUDA only")
@instantiate_parametrized_tests
class TestScheduleTreeScalarBridge(TestCase):
    def setUp(self):
        super().setUp()
        # each test reads the planner's records of its own compile: an FX
        # graph cache hit (a second run on one cache directory) leaves none.
        # Strict: a planner-on raise fails the test, not a planner-off retry.
        flags = {"force_disable_caches": True, "triton.schedule_tree_strict": True}
        caches = config.patch(flags)
        caches.__enter__()
        self.addCleanup(caches.__exit__, None, None, None)

    def _call(self, code, name):
        """The wrapper's call of the plan's kernel: NAME.run, or NAME_texts.run
        where the node has a second text (launch.TextChoice)."""
        call = re.search(rf"\b{name}(?:_texts)?\.run\((.*)\)", code)
        self.assertIsNotNone(call, code[-2000:])
        return call

    def _lanes_row_kernel(self, fn, x, w, dynamic=False):
        """fn compiled under the lanes seam: the row kernel's stores."""
        cache = tempfile.mkdtemp(prefix="st_rank1_store_")
        ref = fn(x, w)
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        patch = {
            "triton.schedule_tree_fusion": True,
            "triton.schedule_tree_mode": "additive",
            "triton.schedule_tree_shadow_log": True,
            # the seam and a mocked _triton_has_item are not in the FX graph
            # cache key: a hit would return the other arm's kernel, unplanned
            "force_disable_caches": True,
        }
        env = {"TRITON_CACHE_DIR": cache, **LANES_SEAM}
        if dynamic:
            torch._dynamo.mark_dynamic(x, 0)
        with unittest.mock.patch.dict(os.environ, env), config.patch(patch):
            out, (code,) = run_and_get_code(torch.compile(fn), x, w)
        # the row kernel is the decision and it ran
        rows = [
            s
            for s in fusion.shadow_log
            if s.status == "tree_fused"
            and any(m.startswith("grid_reduce:") for m in s.moves)
        ]
        self.assertEqual(len(rows), 1, [(s.status, s.moves) for s in fusion.shadow_log])
        name = rows[0].kernel_name
        call = self._call(code, name)
        if dynamic:
            self.assertRegex(call.group(1), r"\bs\d+\b")
        # rank 1: one row per program, the row its only tile dim
        head = code[: code.find(f"def {name}(")]
        head = head[head.rfind("@tree_launch") :]
        self.assertIn("@tree_launch.persistent_reduction(", head)
        self.assertIn("'no_x_dim': True", head)
        for o, r in zip(out, ref):
            self.assertEqual(o, r, atol=1e-4, rtol=1e-4)
        return self._stores(code, name, cache)

    def _stores(self, code, name, cache):
        """The kernel's source stores and its compiled stores as (pointer
        width, width of the splat the pointer is, 0 if it is not one). A
        pointer that is a splat wider than 1 stores every lane to the same
        address."""
        src = code[code.find(f"def {name}(") :]
        src = src[: src.find("''', device_str")]
        stores = re.findall(r"^\s+tl\.store\((.*)\)$", src, re.MULTILINE)
        from torch._inductor.codecache import PyCodeCache

        launchers = triton_audit.launchers_of([PyCodeCache.load(code)])
        self.assertIn(name, launchers)
        path = triton_audit._artifact(cache, name, ".ttir", launchers[name][1])
        self.assertIsNotNone(path, "no artifact of the winning compile")
        with open(path) as f:
            ttir = f.read()
        splat = dict(re.findall(_PTR_SPLAT, ttir))
        tt = re.findall(_TT_STORE, ttir)
        compiled = [(int(n), int(splat.get(p, 0))) for p, n in tt]
        self.assertEqual(len(compiled), len(stores), ttir[:2000])
        return stores, compiled

    @parametrize("kind", tuple(ROW_REDUCES))
    def test_rank1_reduce_result_is_stored_at_its_own_shape(self, kind):
        # two passes over the row (the reduce reads the row centered on its
        # mean): the form that keeps the row resident, one row per program
        def fn(x, w):
            c = x * w
            r = ROW_REDUCES[kind](c - c.mean(-1, keepdim=True))
            return r, r.sum()

        torch.manual_seed(0)
        x = torch.randn(64, 512, device="cuda")
        w = torch.rand(512, device="cuda") + 0.5
        stores, compiled = self._lanes_row_kernel(fn, x, w)
        self.assertGreaterEqual(len(stores), 2, stores)
        with self.subTest("printed pointer"):
            self.assertEqual([s for s in stores if "broadcast_to" in s], [])
        with self.subTest("compiled pointer"):
            self.assertEqual([c for c in compiled if c[1] > 1], [])

    @parametrize("dynamic", (False, True))
    def test_rank1_row_shaped_store_keeps_the_row(self, dynamic):
        # a row-shaped consumer of the reduce result beside the result's own
        # stores, on a row with a masked tail (500 of 512 lanes)
        def fn(x, w):
            z = x * w
            r = z.sum(-1, keepdim=True)
            return z + r, r, r.sum()

        torch.manual_seed(0)
        x = torch.randn(64, 500, device="cuda")
        w = torch.rand(500, device="cuda") + 0.5
        stores, compiled = self._lanes_row_kernel(fn, x, w, dynamic=dynamic)
        # the row, addressed lane by lane; the result and its partial, once
        self.assertEqual(sorted(compiled), [(1, 1), (1, 1), (512, 0)])
        self.assertEqual(len([s for s in stores if "r0_mask" in s]), 1, stores)
        self.assertEqual([s for s in stores if "broadcast_to" in s], [])

    @parametrize("kind", ("softmax", "logsumexp"))
    def test_peeled_remainder_folds_into_a_0d_reduce_result(self, kind):
        # a 1025-wide row peels at the power of two: the 1024 piece is the
        # kernel's only tile, so its reduce result is a 0-d value and the
        # remainder element folds into it with no tile to broadcast to
        def fn(x):
            return getattr(torch, kind)(x, -1)

        cache = tempfile.mkdtemp(prefix="st_peel_store_")
        torch.manual_seed(0)
        x = torch.randn(4096, 1025, device="cuda")
        ref = fn(x)
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        patch = {
            "triton.schedule_tree_fusion": True,
            "triton.schedule_tree_mode": "take_all",
            "triton.schedule_tree_shadow_log": True,
        }
        with (
            unittest.mock.patch.dict(os.environ, {"TRITON_CACHE_DIR": cache}),
            config.patch(patch),
        ):
            out, (code,) = run_and_get_code(torch.compile(fn), x)
        peeled = [
            s for s in fusion.shadow_log if any(m.startswith("piece:") for m in s.moves)
        ]
        self.assertEqual(
            len(peeled), 1, [(s.status, s.moves) for s in fusion.shadow_log]
        )
        name = peeled[0].kernel_name
        self._call(code, name)
        head = code[: code.find(f"def {name}(")]
        head = head[head.rfind("@tree_launch") :]
        self.assertIn("@tree_launch.persistent_reduction(", head)
        self.assertEqual(out, ref, atol=1e-6, rtol=1e-5)
        stores, compiled = self._stores(code, name, cache)
        # the row's result or the remainder element, once; the 1024 piece
        # of a softmax lane by lane
        row = [(1024, 0)] if kind == "softmax" else []
        self.assertEqual(sorted(compiled), [(1, 1)] + row)
        self.assertEqual([s for s in stores if "broadcast_to" in s], [])

    @parametrize("bridge", (True, False))
    def test_row_result_reduced_over_the_row_again(self, bridge):
        # the row's mean, one element, summed over the row a second time
        # counts once per lane. Without the 0-d bridge (ROCm, a Triton with no
        # `.item()`) the mean is a [1] tensor and reduced over its one lane
        def fn(x, w):
            c = x * w
            m = c.mean(-1, keepdim=True)
            t = (c - m).abs().sum(-1) + m.expand_as(c).sum(-1)
            return t, t.sum()

        if bridge and not _triton_has_item():
            self.skipTest("this Triton has no tensor.item")
        torch.manual_seed(0)
        x = torch.randn(64, 512, device="cuda") + 1
        w = torch.rand(512, device="cuda") + 0.5
        has_item = unittest.mock.patch.object(
            triton_emit, "_triton_has_item", return_value=bridge
        )
        with has_item:
            stores, compiled = self._lanes_row_kernel(fn, x, w)
        self.assertEqual([c for c in compiled if c[1] > 1], [])

    @parametrize("scaled", (False, True))
    def test_row_result_reduced_over_the_row_again_keeping_x(self, scaled):
        # the same in a kernel of Inductor's shape (rows in x): the result
        # itself, which entering() never re-broadcasts, and arithmetic on it,
        # placed outside the reduction where the dense tile is [XBLOCK, 1]
        def fn(x, w):
            c = x * w
            m = c.mean(-1, keepdim=True)
            v = m * 2 + 1 if scaled else m
            return (c - m).abs().sum(-1) + v.expand_as(c).sum(-1)

        torch.manual_seed(0)
        x = torch.randn(64, 512, device="cuda") + 1
        w = torch.rand(512, device="cuda") + 0.5
        ref = fn(x, w)
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        patch = {
            "triton.schedule_tree_fusion": True,
            "triton.schedule_tree_mode": "take_all",
            "triton.schedule_tree_shadow_log": True,
        }
        with config.patch(patch):
            out, (code,) = run_and_get_code(torch.compile(fn), x, w)
        trees = [s for s in fusion.shadow_log if s.status == "tree"]
        self.assertEqual(len(trees), 1, [(s.status, s.why) for s in fusion.shadow_log])
        name = trees[0].kernel_name
        self._call(code, name)
        src = code[code.find(f"def {name}(") :]
        self.assertRegex(src[: src.find("\n")], r"XBLOCK ?: tl\.constexpr")
        self.assertEqual(out, ref, atol=1e-4, rtol=1e-4)

    def test_value_entering_a_0d_accumulator(self):
        # a 0-d accumulator stays 0-d across the combine: a single element is
        # read as a scalar. A tile has no spelling in a 0-d accumulator or in
        # a [1] one (the same reduce result without the bridge), and that
        # emission declines rather than print a broadcast Triton rejects

        def var(shape):
            return TritonCSEVariable(
                "tmp0", ValueRanges.unknown(), torch.float32, shape
            )

        def generate(code, expr, dtype, shape):
            code.writeline(expr)
            return TritonCSEVariable("tmp1", ValueRanges.unknown(), dtype, shape)

        k = SimpleNamespace(cse=SimpleNamespace(generate=generate))
        em = SimpleNamespace(k=k, entered=set())
        v = var(())
        self.assertIs(Emitter.entering(em, IndentedBuffer(), v, ()), v)
        for shape in (("1",), ("1", "1")):
            for entered in (False, True):
                v, code = var(shape), IndentedBuffer()
                em.entered = {v} if entered else set()
                out = Emitter.entering(em, code, v, ())
                self.assertEqual((out.shape, code.getvalue()), ((), "tmp0.item()\n"))
                self.assertIn(out, em.entered)
        v = var(("R0_BLOCK",))
        for target in ((), ("1",)):
            em.entered = {v} if target == () else set()
            msg = (
                f"schedule_tree: a ['R0_BLOCK'] value into a {list(target)} accumulator"
            )
            with self.assertRaisesRegex(NotImplementedError, re.escape(msg)):
                Emitter.entering(em, IndentedBuffer(), v, target)

    @parametrize("kind", ("sum", "amax", "argmax"))
    @parametrize("persistent", (True, False))
    def test_side_load_folds_onto_a_0d_result_as_a_scalar(self, kind, persistent):
        # 9 = 8 + 1 reduced once per program of a kernel with no x dim: the
        # peeled element is a [1, 1, 1] load folded onto the 8-wide piece's
        # result (sum and amax: the one-accumulator combine; argmax: the
        # (value, index) helper). Persistent, that result is 0-d and the load
        # reaches the combine through `.item()` only; looped, the result
        # keeps its tile. Either way no fold changes its accumulator's shape,
        # and no 0-d accumulator is carried by a loop (a carry starts from a
        # Splat tile and _scalarize skips it). Integer-valued inputs: equal
        # bits with the planner off
        def fn(p, y):
            return y * getattr(torch, kind)(p, -1)[:, None, None]

        torch.manual_seed(0)
        args = [
            torch.randint(-8, 8, s, device="cuda").float()
            for s in [(768, 9), (768, 9, 128)]
        ]
        folds, fold = [], Emitter.fold

        def spy(self, env, code, s):
            accs, outs = values(s.acc), values(s.out)
            before = [self.val[a].shape for a in accs]
            carried = any(self.acc_name.get(a) is not None for a in accs)
            fold(self, env, code, s)
            after = [self.val[o].shape for o in outs]
            folds.append((before, after, carried or env.loop is not None))

        def run(on):
            torch._dynamo.reset()
            fusion.shadow_log.clear()
            patch = {
                "triton.schedule_tree_fusion": on,
                "triton.schedule_tree_mode": "take_all",
                "triton.schedule_tree_shadow_log": True,
                "triton.persistent_reductions": persistent,
            }
            cache = tempfile.mkdtemp(prefix="st_fold_0d_")
            with (
                unittest.mock.patch.dict(os.environ, {"TRITON_CACHE_DIR": cache}),
                unittest.mock.patch.object(Emitter, "fold", spy),
                config.patch(patch),
            ):
                return run_and_get_code(torch.compile(fn), *args)

        ref, _ = run(False)
        takes = [s.status for s in fusion.shadow_log if s.status != "fallback"]
        self.assertEqual(takes, [])
        self.assertEqual(folds, [])
        out, (code,) = run(True)
        peeled = [
            s
            for s in fusion.shadow_log
            if any(
                m.startswith("piece:") and m.endswith("@[0:8, 8:9]") for m in s.moves
            )
        ]
        self.assertEqual(
            len(peeled), 1, [(s.status, s.moves) for s in fusion.shadow_log]
        )
        self._call(code, peeled[0].kernel_name)
        self.assertTrue(torch.equal(out, ref))
        self.assertTrue(folds)
        for before, after, in_loop in folds:
            self.assertEqual(before, after)
            self.assertFalse(in_loop and () in before, folds)
        scalar = [f for f in folds if () in f[0]]
        self.assertEqual(bool(scalar), persistent, folds)
        # each text of the module in its own form: a persistent node's second
        # text (launch.TextChoice) is its looped form
        uses = {}
        for text in re.finditer(r"@tree_launch\.(\w+)\(", code):
            src = code[text.start() :]
            src = src[: src.find("''', device_str")]
            side = re.search(r"(tmp\d+) = tl\.load\(in_ptr0 \+ \(8 \+ 9\*x0\)", src)
            self.assertIsNotNone(side, src)
            uses[text.group(1)] = re.findall(rf"\b{side.group(1)}\b(\.item\(\))?", src)
        self.assertIn("persistent_reduction" if persistent else "reduction", uses)
        if not persistent:
            self.assertEqual(list(uses), ["reduction"])
        for form, used in uses.items():
            item = ".item()" if form == "persistent_reduction" else ""
            self.assertEqual(used, ["", item], form)

    @parametrize("weighted", (False, True))
    def test_peeled_remainder_without_the_bridge(self, weighted):
        # without `.item()` the 1024 piece's reduce result is a [1] tensor.
        # A remainder element read from the row alone folds into it; one that
        # also reads a constant address (w[1024]) is printed as a row-wide
        # broadcast, which has no spelling in a [1] accumulator: the peeled
        # kernel declines and the row is compiled unpeeled
        def fn(x, w):
            c = x * w if weighted else x
            return (c - c.var(-1, keepdim=True)).abs().mean(-1)

        torch.manual_seed(0)
        x = torch.randn(256, 1025, device="cuda")
        w = torch.rand(1025, device="cuda") + 0.5
        ref = fn(x, w)
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        patch = {
            "triton.schedule_tree_fusion": True,
            "triton.schedule_tree_mode": "take_all",
            "triton.schedule_tree_shadow_log": True,
        }
        declines, entering = [], Emitter.entering

        def spy(self, code, v, shape=None):
            try:
                return entering(self, code, v, shape)
            except NotImplementedError as e:
                declines.append(str(e))
                raise

        has_item = unittest.mock.patch.object(
            triton_emit, "_triton_has_item", return_value=False
        )
        spied = unittest.mock.patch.object(Emitter, "entering", spy)
        with has_item, spied, config.patch(patch):
            out, (code,) = run_and_get_code(torch.compile(fn), x, w)
        self.assertEqual(out, ref, atol=1e-5, rtol=1e-4)
        self.assertNotIn(".item()", code)
        log = [(s.status, s.moves, s.kernel_name) for s in fusion.shadow_log]
        peeled = [s for s in log if any(m.startswith("piece:") for m in s[1])]
        if weighted:
            why = r"schedule_tree: a \['R0_BLOCK'\] value into a \['1'\] accumulator"
            self.assertTrue(declines)
            for d in declines:
                self.assertRegex(d, why)
            self.assertEqual(peeled, [], log)
        else:
            self.assertEqual(declines, [])
            self.assertEqual(len(peeled), 1, log)
            name = peeled[0][2]
            self._call(code, name)
            head = code[: code.find(f"def {name}(")]
            self.assertIn("'no_x_dim': True", head[head.rfind("@tree_launch") :])

    def test_held_plan_bridges_cross_tree_scalars_as_0d_values(self):
        if not _triton_has_item():
            self.skipTest("this Triton has no tensor.item")
        cache = tempfile.mkdtemp(prefix="st_scalar_bridge_")
        torch.manual_seed(0)
        x = torch.randn(1536, 1536, device="cuda")
        a, b = torch.randn((), device="cuda"), torch.randn((), device="cuda")
        ref = mbl_ce_bwd_manual(x, a, b)
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        patch = {
            "triton.schedule_tree_fusion": True,
            "triton.schedule_tree_strict": True,
            "triton.schedule_tree_mode": "additive",
            "triton.schedule_tree_shadow_log": True,
        }
        with (
            unittest.mock.patch.dict(os.environ, {"TRITON_CACHE_DIR": cache}),
            config.patch(patch),
        ):
            out, (code,) = run_and_get_code(torch.compile(mbl_ce_bwd_manual), x, a, b)
        # the held plan is the decision, and its kernel ran (the outputs come from it)
        held = [
            s
            for s in fusion.shadow_log
            if s.status.startswith("tree")
            and any(m.startswith(("held:", "replicate:")) for m in s.moves)
        ]
        self.assertTrue(held, [(s.status, s.moves) for s in fusion.shadow_log])
        name = held[0].kernel_name
        self._call(code, name)
        self.assertEqual(out[1], ref[1])
        self.assertEqual(out[0], ref[0], atol=1e-5, rtol=1e-5)
        # the bridges: the whole-tree reduces leave as 0-d values, consumed by
        # the other trees' rows (the chain is live: it reaches the stores)
        src = code[code.find(f"def {name}(") :]
        src = src[: src.find("''', device_str")]
        items = re.findall(r"^\s+(\w+) = (\w+)\.item\(\)$", src, re.MULTILINE)
        reduced = [
            var
            for var, of in items
            if re.search(
                rf"^\s+{of} = (tl\.expand_dims\()?(tl\.sum|triton_helpers\.\w+)\(",
                src,
                re.MULTILINE,
            )
        ]
        self.assertGreaterEqual(len(reduced), 2, src[:2000])
        for var in reduced:
            uses = re.findall(rf"^\s+\w+ = [^\n]*\b{var}\b", src, re.MULTILINE)
            self.assertTrue(uses, f"{var} is not consumed")
        # the compiled kernel: no layout conversion of a wide tensor (the
        # [1, 1, 1] bridges made Triton convert the 2048-wide broadcast
        # operands through shared memory: 1540 st.shared, 103 bar.sync)
        # (under force_disable_caches the compile runs in a fresh Triton cache
        # under Inductor's cache root: triton_audit finds the artifact there)
        from torch._inductor.codecache import PyCodeCache

        launchers = triton_audit.launchers_of([PyCodeCache.load(code)])
        self.assertIn(name, launchers)
        (m,) = triton_audit.audit(cache, [name], launchers)
        self.assertTrue(m.found, "no artifact of the winning compile")
        path = triton_audit._artifact(cache, name, ".ttgir", launchers[name][1])
        with open(path) as f:
            ttgir = f.read()
        wide = [
            l
            for l in ttgir.splitlines()
            if "convert_layout" in l and re.search(r"tensor<[^>]*(2048|1536)x", l)
        ]
        self.assertEqual(wide, [])
        # the row reduces across warps store a few values each (4 in the
        # scalar spelling); the [1, 1, 1] bridges stored 1540
        self.assertLessEqual(m.st_shared, 16)
        self.assertEqual(m.hits(), [])

    @parametrize("stored", [True, False])
    def test_audit_wide_convert_a_store_writes_is_the_stores(self, stored):
        # a fused softmax reading f16 and storing f32 in each of its two
        # loops (fuzz mix seed 0 once taken, a 16x128x2 tile at 16 warps):
        # Triton converts each stored tile from the read's layout, as it does
        # in Inductor's own cast kernel; the same two conversions feeding
        # anything else stay a hit
        conv = "%{0} = ttg.convert_layout %t{0} : tensor<16x128x2xf32, #blocked1> -> tensor<16x128x2xf32, #blocked>"
        store = "tt.store %p{0}, %{1}, %m : tensor<16x128x2x!tt.ptr<f32>, #blocked>"
        lines = [conv.format(d) for d in (4, 7)]
        lines += [store.format(d, d if stored else f"t{d}") for d in (4, 7)]
        m = triton_audit.metrics_of("k", "\n".join(lines), "")
        self.assertEqual((m.wide_converts, m.store_converts), (2, 2 * stored))
        self.assertEqual(bool(m.hits()), not stored)

    @unittest.mock.patch.dict(os.environ, {"ST_FUSION_DECISION_BYPASS": "1"})
    def test_constant_stays_a_splat(self):
        # a cat fused into the column sum over it (bb:sum_e936): its range
        # masks compare the column index with constants. Triton does not fold
        # .item() of a constant, so through the bridge no mask was provably
        # constant along a thread's elements and the three loads went scalar
        def fn(a, b, c):
            y = torch.cat([a, b, c], 1)
            return y, y.sum(0)

        cache = tempfile.mkdtemp(prefix="st_const_splat_")
        torch.manual_seed(0)
        a, b, c = (torch.randn(4096, 256, device="cuda") for _ in range(3))
        ref = fn(a, b, c)
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        patch = {
            "triton.schedule_tree_fusion": True,
            "triton.schedule_tree_mode": "additive",
            "triton.schedule_tree_shadow_log": True,
        }
        env = unittest.mock.patch.dict(os.environ, {"TRITON_CACHE_DIR": cache})
        with env, config.patch(patch):
            out, (code,) = run_and_get_code(torch.compile(fn), a, b, c)
        log = [(s.status, s.moves) for s in fusion.shadow_log]
        fused = [s for s in fusion.shadow_log if s.status == "tree_fused"]
        self.assertEqual(len(fused), 1, log)
        name = fused[0].kernel_name
        self._call(code, name)
        for o, r in zip(out, ref):
            self.assertEqual(o, r, atol=1e-4, rtol=1e-4)
        src = code[code.find(f"def {name}(") :]
        src = src[: src.find("''', device_str")]
        const_re = r"^\s+(\w+) = tl\.full\(\[[1, ]*\], \d+, tl\.int64\)$"
        consts = re.findall(const_re, src, re.MULTILINE)
        self.assertGreaterEqual(len(consts), 2, src[:2000])
        for var in consts:
            self.assertNotIn(f"{var}.item()", src)
        mask_re = rf"^\s+(\w+) = \w+ <=? (?:{'|'.join(consts)})$"
        masks = re.findall(mask_re, src, re.MULTILINE)
        loads = re.findall(r"tl\.load\(in_ptr\d+ \+ [^\n]*?\), ([^,\n]*),", src)
        self.assertEqual(len(loads), 3, src[:2000])
        self.assertTrue(set(loads[0].split(" & ")) & set(masks), loads)
        from torch._inductor.codecache import PyCodeCache

        launchers = triton_audit.launchers_of([PyCodeCache.load(code)])
        self.assertIn(name, launchers)
        path = triton_audit._artifact(cache, name, ".ptx", launchers[name][1])
        self.assertIsNotNone(path, "no artifact of the winning compile")
        with open(path) as f:
            ptx = f.read()
        loads = re.findall(r"ld\.global\S*", ptx)
        self.assertTrue(loads)
        for ld in loads:
            self.assertRegex(ld, r"\.v[24]\.", loads)


if __name__ == "__main__":
    run_tests()
