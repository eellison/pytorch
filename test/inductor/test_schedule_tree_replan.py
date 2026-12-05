# Owner(s): ["module: inductor"]
"""Lone re-plan (config.triton.schedule_tree_lone_replan): the tree re-plans a
kernel the fuser left alone when its Inductor-shaped program makes repeated
passes or reads back a buffer it stored in an earlier loop."""

import os
from unittest.mock import patch

import torch
import torch._inductor.config as inductor_config
import torch.nn.functional as F
from torch._dynamo.utils import counters
from torch._inductor import metrics, virtualized
from torch._inductor.codegen.multi_kernel import MultiKernelCall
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

    @inductor_config.patch(
        {"triton.cooperative_reductions": False, "split_reductions": True}
    )
    def test_op_folded_by_mix_order_reduction_is_not_planned(self):
        # the mix-order reduction codegen folds the second stage of a split
        # reduction into its own kernel and removes the buffer between the
        # stages; the folded op still reaches the hook, with nothing to plan
        def f(x):
            return x.sum(dim=-1), x.sum(dim=0)

        folded = []
        replan_lone = replan.replan_lone

        def hook(scheduler, node, backend):
            folded.extend(
                s.get_name()
                for s in node.get_nodes()
                if s.get_name() in scheduler.removed_ops
            )
            return replan_lone(scheduler, node, backend)

        x = torch.randn(32768, 768, device=GPU_TYPE)
        metrics.reset()
        with (
            inductor_config.patch(ADDITIVE),
            inductor_config.patch({"triton.schedule_tree_lone_replan": True}),
            patch.object(replan, "replan_lone", hook),
            self.assertNoLogs("torch._inductor.schedule_tree", "WARNING"),
        ):
            out = torch.compile(f)(x)
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        self.assertGreaterEqual(len(folded), 1)
        self.assertEqual(out, f(x), atol=1e-3, rtol=1e-4)

    def _sink(self, w, sinks, mask):
        # the HF gpt-oss spelling: the per-head sink column cat onto the
        # masked scores, the row max subtracted (its indices kept, as
        # autograd keeps them), softmax, the sink dropped
        w = (w * 0.125).masked_fill(mask, float("-inf"))
        col = sinks.reshape(1, -1, 1, 1).expand(*w.shape[:3], 1).to(w.dtype)
        logits = torch.cat([w, col], -1)
        mx, idx = logits.max(-1, keepdim=True)
        return F.softmax(logits - mx, -1, dtype=logits.dtype)[..., :-1], idx

    def _compile_sink(self, S, pick=None, patches=None):
        H, Q = 4, 64
        torch.manual_seed(0)
        w = (torch.randn(1, H, Q, S, device=GPU_TYPE) * 4).to(torch.bfloat16)
        sinks = torch.randn(H, device=GPU_TYPE).to(torch.bfloat16)
        mask = torch.rand(Q, S, device=GPU_TYPE) < 0.3
        mask[0] = True  # every score masked: the sink alone
        mask[1:4, :16] = False
        w[0, 0, 1, 5] = w[0, 0, 1, 9] = 400.0  # a tie inside the row
        w[0, 1, 2, 7] = sinks[1] * 8  # a tie with the sink
        w[0, 1, 2, :7] = w[0, 1, 2, 8:] = -400.0
        w[0, 2, 3, 11] = float("inf")
        ref = self._sink(w, sinks, mask)
        counters.clear()
        torch._dynamo.reset()
        cfg = {**ADDITIVE, "triton.schedule_tree_lone_replan": True, **(patches or {})}
        bench = MultiKernelCall.benchmark_sub_kernels
        if pick is not None:
            bench = lambda *args, **kwargs: [float(i != pick) for i in range(2)]  # noqa: E731
        with (
            inductor_config.patch(cfg),
            patch.dict(os.environ, {"TORCHINDUCTOR_DISABLE_MULTI_KERNEL_CACHE": "1"}),
            patch.object(MultiKernelCall, "benchmark_sub_kernels", bench),
        ):
            out, codes = run_and_get_code(torch.compile(self._sink), w, sinks, mask)
        self.assertEqual(out[0], ref[0], atol=4e-3, rtol=0, equal_nan=True)
        self.assertEqual(out[1], ref[1])
        return codes[0]

    @parametrize("pick", [0, 1, None])
    def test_borderline_tile_emits_both_forms(self, pick):
        # the peeled 2048-wide piece held in registers estimates 80 words a
        # thread over a budget of 64, within BORDERLINE_SLACK: the persistent
        # and the looped kernel are both emitted behind one call, and each
        # is right when it is the one picked
        code = self._compile_sink(2048, pick)
        self.assertEqual(counters["inductor"]["schedule_tree_lone_both"], 1)
        self.assertIn("multi_kernel_0.run(", code)
        kernels = code.split("async_compile.triton(")[1:]
        per = [k for k in kernels if "@triton_heuristics.persistent_reduction" in k]
        self.assertEqual(len(per), 1)
        self.assertEqual(sum("@triton_heuristics.reduction" in k for k in kernels), 1)
        # one pass over the scores, the row max and its index reduced once
        self.assertEqual(per[0].count("max_with_index("), 1)
        self.assertEqual(per[0].count("tl.load(in_ptr1"), 1)

    def test_peeled_tile_within_budget(self):
        # a 1024-wide piece fits the budget: one persistent kernel, no pair,
        # and the all-masked row's piece folds as (-inf, 0), not nan
        code = self._compile_sink(1024)
        self.assertEqual(counters["inductor"]["schedule_tree_lone_peel"], 1)
        self.assertNotIn("multi_kernel", code)
        self.assertIn("@triton_heuristics.persistent_reduction", code)

    def test_tile_over_slack_stays_inductor(self):
        # with no slack over the budget the peel stays looped, moving nearly
        # the bytes of Inductor's own kernel, and is not taken
        with patch.object(replan, "BORDERLINE_SLACK", 1):
            code = self._compile_sink(2048)
        self.assertEqual(counters["inductor"]["schedule_tree_lone_candidate"], 1)
        self.assertEqual(counters["inductor"]["schedule_tree_lone_both"], 0)
        self.assertEqual(counters["inductor"]["schedule_tree_lone_peel"], 0)
        self.assertNotIn("multi_kernel", code)

    def test_borderline_tile_without_persistent_reductions(self):
        patches = {"triton.persistent_reductions": False}
        code = self._compile_sink(2048, patches=patches)
        self.assertEqual(counters["inductor"]["schedule_tree_lone_both"], 0)
        self.assertNotIn("multi_kernel", code)

    def test_sink_flag_off(self):
        patches = {"triton.schedule_tree_lone_replan": False}
        with patch.object(replan, "replan_lone", side_effect=AssertionError):
            code = self._compile_sink(2048, patches=patches)
        self.assertNotIn("multi_kernel", code)


if __name__ == "__main__":
    if HAS_GPU:
        run_tests()
