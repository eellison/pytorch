# Owner(s): ["module: inductor"]
"""A dims-less value crossing sibling trees of a generalized kernel is a 0-d
Triton value (triton_emit.Emitter._scalarize): mbl_feed's `_8` kernel held
plan, whose [1, 1, 1] bridges made Triton convert 2048-wide broadcast operands
through shared memory (159 us against 15). The checks are structural and
cannot pass vacuously: the replicating plan must be taken and run, the
bridges must be `.item()` values the stores consume, the compiled kernel must
have no wide convert_layout and no shared-memory stores, and the outputs must
match eager.

A value entering a 0-d accumulator (such a bridge, or a whole tree's reduce
result a peeled side piece folds onto) is read as a scalar: Emitter.entering
prints a [1, ..., 1] element as `.item()`, since a 0-d accumulator has no
tile (`tl.broadcast_to(v, [])` does not compile) and stays 0-d across the
combine. A value with a real extent has no spelling there, nor into a [1]
accumulator (the same result where the bridge is off): the plan declines."""

import os
import re
import tempfile
import unittest
from types import SimpleNamespace

import torch
from torch._inductor import config
from torch._inductor.codegen.triton import TritonCSEVariable
from torch._inductor.schedule_tree import fusion, triton_audit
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


@unittest.skipUnless(HAS_CUDA_AND_TRITON, "CUDA and Triton")
@unittest.skipIf(torch.version.hip, "the 0-d spelling is CUDA only")
@instantiate_parametrized_tests
class TestScheduleTreeScalarBridge(TestCase):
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
        self.assertIn(f"{peeled[0].kernel_name}.run(", code)
        self.assertTrue(torch.equal(out, ref))
        self.assertTrue(folds)
        for before, after, in_loop in folds:
            self.assertEqual(before, after)
            self.assertFalse(in_loop and () in before, folds)
        scalar = [f for f in folds if () in f[0]]
        side = re.search(r"(tmp\d+) = tl\.load\(in_ptr0 \+ \(8 \+ 9\*x0\)", code)
        self.assertIsNotNone(side)
        uses = re.findall(rf"\b{side.group(1)}\b(\.item\(\))?", code)
        if persistent:
            self.assertTrue(scalar, folds)
            self.assertEqual(uses, ["", ".item()"])
        else:
            self.assertEqual(scalar, [])
            self.assertNotIn(".item()", uses)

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
        self.assertIn(f"{name}.run(", code)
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


if __name__ == "__main__":
    run_tests()
