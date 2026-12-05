# Owner(s): ["module: inductor"]
"""Lone re-plan (config.triton.schedule_tree_lone_replan): the tree re-plans a
kernel the fuser left alone when its Inductor-shaped program makes repeated
passes or reads back a buffer it stored in an earlier loop."""

import torch
import torch._inductor.config as inductor_config
import torch.nn.functional as F
from torch._dynamo.utils import counters
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU


ADDITIVE = {
    "triton.schedule_tree_fusion": True,
    "triton.schedule_tree_mode": "additive",
    "force_disable_caches": True,
}


def _ce(x, t):
    return F.cross_entropy(x.float(), t, label_smoothing=0.1)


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


if __name__ == "__main__":
    if HAS_GPU:
        run_tests()
