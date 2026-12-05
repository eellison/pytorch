# Owner(s): ["module: inductor"]
"""A dims-less value crossing sibling trees of a generalized kernel is a 0-d
Triton value (triton_emit.Emitter._scalarize): mbl_feed's `_8` kernel held
plan, whose [1, 1, 1] bridges made Triton convert 2048-wide broadcast operands
through shared memory (159 us against 15). The checks are structural and
cannot pass vacuously: the replicating plan must be taken and run, the
bridges must be `.item()` values the stores consume, the compiled kernel must
have no wide convert_layout and no shared-memory stores, and the outputs must
match eager."""

import os
import re
import tempfile
import unittest

import torch
from torch._inductor import config
from torch._inductor.schedule_tree import fusion, triton_audit
from torch._inductor.schedule_tree.triton_emit import _triton_has_item
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import run_tests, TestCase
from torch.testing._internal.inductor_utils import HAS_CUDA_AND_TRITON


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
class TestScheduleTreeScalarBridge(TestCase):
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
