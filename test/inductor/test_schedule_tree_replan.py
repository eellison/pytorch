# Owner(s): ["module: inductor"]
"""Lone re-plan (config.triton.schedule_tree_lone_replan): the tree re-plans a
kernel the fuser left alone when its Inductor-shaped program makes repeated
passes or reads back a buffer it stored in an earlier loop."""

from unittest.mock import patch

import torch
import torch._inductor.config as inductor_config
import torch.nn.functional as F
from torch._dynamo.utils import counters
from torch._inductor import metrics, virtualized
from torch._inductor.schedule_tree import replan
from torch._inductor.scheduler import BaseSchedulerNode
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU


ADDITIVE = {
    "triton.schedule_tree_fusion": True,
    "triton.schedule_tree_strict": True,
    "triton.schedule_tree_mode": "additive",
    "force_disable_caches": True,
}


def _ce(x, t):
    return F.cross_entropy(x.float(), t, label_smoothing=0.1)


@instantiate_parametrized_tests
class TestLoneReplan(TestCase):
    def _ce_inputs(self, T=1024, V=32000):
        torch.manual_seed(0)
        x = torch.randn(T, V, device=GPU_TYPE, dtype=torch.bfloat16)
        t = torch.randint(0, V, (T,), device=GPU_TYPE)
        t[::7] = -100
        return x, t

    def _ce_step(self, x, t):
        x = x.detach().requires_grad_()
        loss = torch.compile(_ce)(x, t)
        loss.backward()
        return loss, x.grad

    def test_precheck_finds_repeated_passes(self):
        # CE forward makes three passes over each row (two online softmaxes
        # and the label-smoothing sum), CE backward two (it stores an fp32
        # row in its first loop and reads it back in the second): both are
        # candidates. A single-pass row sum is not, and with the flag off
        # nothing is planned. (At T=256 Inductor splits these reductions
        # into single-pass kernels; T=1024 keeps the model's grouping.)
        x, t = self._ce_inputs()
        ref_loss = _ce(x, t)
        xr = x.detach().requires_grad_()
        _ce(xr, t).backward()
        ref_grad = xr.grad
        for flag, want in ((True, 2), (False, 0)):
            counters.clear()
            torch._dynamo.reset()
            with inductor_config.patch(
                {**ADDITIVE, "triton.schedule_tree_lone_replan": flag}
            ):
                loss, grad = self._ce_step(x, t)
            self.assertEqual(loss, ref_loss, atol=1e-4, rtol=1e-4)
            self.assertEqual(grad, ref_grad, atol=1e-5, rtol=2e-2)
            self.assertEqual(
                counters["inductor"]["schedule_tree_lone_candidate"], want, flag
            )
        counters.clear()
        torch._dynamo.reset()
        y = torch.randn(1024, 32000, device=GPU_TYPE)
        with inductor_config.patch(
            {**ADDITIVE, "triton.schedule_tree_lone_replan": True}
        ):
            out, _ = run_and_get_code(torch.compile(lambda y: y.sum(1)), y)
        self.assertEqual(out, y.sum(1), atol=1e-2, rtol=1e-4)
        self.assertEqual(counters["inductor"]["schedule_tree_lone_candidate"], 0)
        self.assertEqual(counters["inductor"]["schedule_tree_lone_skipped"], 1)

    def test_ce_backward_recomputes_the_stored_row(self):
        # CE backward stores an fp32 [T, V] row (index and per-row scalars
        # only) in its first loop and reads it back in its second: the
        # re-plan recomputes it there, the store loses its only reader and
        # the temp is not allocated (393 -> 131 MB in the Program at this
        # shape, 12.6 -> 4.2 GB at llama3's T=8192, V=128256)
        x, t = self._ce_inputs()
        xr = x.detach().requires_grad_()
        _ce(xr, t).backward()
        counters.clear()
        torch._dynamo.reset()
        with inductor_config.patch(
            {**ADDITIVE, "triton.schedule_tree_lone_replan": True}
        ):
            xc = x.detach().requires_grad_()
            _, codes = run_and_get_code(lambda: torch.compile(_ce)(xc, t).backward())
        self.assertEqual(xc.grad, xr.grad, atol=1e-5, rtol=2e-2)
        self.assertEqual(counters["inductor"]["schedule_tree_lone_recompute"], 1)
        bwd = codes[-1]
        self.assertNotIn("debug_barrier", bwd)
        self.assertNotIn("(1024, 32000), (32000, 1), torch.float32)", bwd)

    def _row(self, mode, V, x, t, s):
        # a realized pointwise row (realize_opcount_threshold) summed in one
        # loop and read back in the next
        dt = torch.bfloat16 if mode in ("bf16_temp", "bf16_emulated") else torch.float32
        n = x.shape[1] if mode == "dynamic" else V
        idx = torch.arange(n, device=x.device)
        sd = s.to(dt)  # bf16: the realized row itself is bf16
        v = torch.where(idx[None, :] == t[:, None], -1.0, 0.0).to(dt) * sd[:, None]
        if mode == "costly_producer":
            v = torch.tanh(torch.sin(v))
        v = v - (1e-7 * sd)[:, None]
        r = v.sum(1, keepdim=True)
        out = (v - torch.exp(x.float() - 3.0) * r).to(torch.bfloat16)
        if mode == "outside_reader":
            return out, v
        if mode == "mutation":
            s.add_(r.squeeze(1))
        return (out,)

    def _compile_row(self, mode, patches=None, **kwargs):
        T, V = 1024, 32000
        torch.manual_seed(0)
        x = torch.randn(T, V, device=GPU_TYPE, dtype=torch.bfloat16)
        t = torch.randint(0, V, (T,), device=GPU_TYPE)
        s0 = torch.rand(T, device=GPU_TYPE) + 0.5

        def g(x, t, s):
            return self._row(mode, V, x, t, s)

        s_ref = s0.clone()
        ref = g(x, t, s_ref)
        counters.clear()
        torch._dynamo.reset()
        s = s0.clone()
        cfg = {
            **ADDITIVE,
            "triton.schedule_tree_lone_replan": True,
            "realize_opcount_threshold": 10,
            **(patches or {}),
        }
        with (
            inductor_config.patch(cfg),
            self.assertLogs("torch._inductor.schedule_tree", "DEBUG") as logs,
        ):
            out, codes = run_and_get_code(torch.compile(g, **kwargs), x, t, s)
        for a, b in zip(out, ref):
            self.assertEqual(a, b, atol=2e-2, rtol=2e-2)
        self.assertEqual(s, s_ref)
        self.assertEqual(counters["inductor"]["schedule_tree_lone_candidate"], 1)
        return codes[0], "\n".join(logs.output)

    @parametrize("mode", ["taken", "bf16_emulated"])
    def test_recompute_taken(self, mode):
        # taken when the recompute is exact and the store dies; a bf16 row
        # when emulate_precision_casts rounds the forwarded value as the
        # store did
        patches = {"emulate_precision_casts": True} if mode == "bf16_emulated" else None
        code, logs = self._compile_row(mode, patches)
        self.assertEqual(counters["inductor"]["schedule_tree_lone_recompute"], 1)
        self.assertNotIn("debug_barrier", code)
        self.assertIn("recompute taken", logs)

    @parametrize(
        "mode,reason",
        [
            # the store stays, so the recompute alone does not pay (262 of 393 MB)
            ("outside_reader", "bytes, not taken"),
            # the producer reads an input the kernel mutates
            ("mutation", "written in this kernel"),
            # a bf16 temp: its read-back rounds, a recompute would not
            ("bf16_temp", "the read-back is rounded"),
            # the same store and reload removed, at two transcendentals an element
            ("costly_producer", "a recompute per read is not cheap"),
        ],
    )
    def test_recompute_refused(self, mode, reason):
        code, logs = self._compile_row(mode)
        self.assertEqual(counters["inductor"]["schedule_tree_lone_recompute"], 0)
        self.assertIn("debug_barrier", code)
        self.assertIn(reason, logs)

    def test_symbolic_row_keeps_inductor_codegen(self):
        # the interpreter does not evaluate a symbolic index length, so the
        # candidate has no byte count: it is not taken and the compile goes on
        code, logs = self._compile_row("dynamic", dynamic=True)
        self.assertEqual(counters["inductor"]["schedule_tree_lone_uncosted"], 1)
        self.assertEqual(counters["inductor"]["schedule_tree_lone_recompute"], 0)
        self.assertIn("debug_barrier", code)

    def test_recompute_refused_under_inplace_reuse(self):
        # an input a recomputed producer reads must not be reused in place
        # for an output (the second loop would read the overwritten value):
        # the emission is refused and the kernel keeps Inductor's codegen
        original = BaseSchedulerNode.decide_inplace_update
        injected = []

        def force_alias(node):
            original(node)
            prog = getattr(virtualized.V.kernel, "prog", None)
            if prog is not None and prog.recompute_reads and not injected:
                name = next(iter(prog.recompute_reads))
                out = node.get_outputs()[0].get_name()
                virtualized.V.kernel.args.make_inplace(name, out)
                injected.append((name, out))

        with patch.object(BaseSchedulerNode, "decide_inplace_update", force_alias):
            code, logs = self._compile_row("taken")
        self.assertEqual(len(injected), 1)
        self.assertEqual(counters["inductor"]["schedule_tree_lone_recompute"], 0)
        self.assertIn("debug_barrier", code)
        self.assertIn("in-place reuse of", logs)

    def test_op_folded_into_a_mix_order_kernel_is_left_to_inductor(self):
        # Inductor's mix-order codegen folds the finalize of a split reduction
        # into its kernel (removed_ops) and removes the partial it reads: the
        # finalize has nothing to plan, and planning it reads a missing buffer
        def g(x):
            return x.sum(-1), x.sum(0)

        # integer-valued floats: both sums are exact in fp32
        x = torch.randint(0, 4, (32768, 768), device=GPU_TYPE).float()
        ref = g(x)
        offered = []
        original = replan.replan_lone

        def record(scheduler, node, backend):
            removed = scheduler.removed_ops
            offered.append(any(s.get_name() in removed for s in node.get_nodes()))
            return original(scheduler, node, backend)

        cfg = {
            **ADDITIVE,
            "triton.schedule_tree_lone_replan": True,
            "triton.mix_order_reduction": True,
            "triton.cooperative_reductions": False,
            "triton.force_cooperative_reductions": False,
            "split_reductions": True,
        }
        torch._dynamo.reset()
        metrics.reset()
        with (
            inductor_config.patch(cfg),
            patch.object(replan, "replan_lone", record),
            self.assertNoLogs("torch._inductor.schedule_tree", "WARNING"),
        ):
            out, _ = run_and_get_code(torch.compile(g), x)
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        self.assertEqual(offered, [True])
        self.assertEqual(out, ref, atol=0, rtol=0)


if __name__ == "__main__":
    if HAS_GPU:
        run_tests()
