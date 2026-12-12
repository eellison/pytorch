# Owner(s): ["module: inductor"]
"""The unsplit view (schedule_tree/unsplit.py): a block split lowering made is
presented to the scheduler as the one reduction lowering started from."""

import os
from unittest import mock

import torch
import torch._inductor.config as inductor_config
from torch._inductor import async_compile
from torch._inductor.graph import GraphLowering
from torch._inductor.schedule_tree import unsplit
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.virtualized import V
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU


TREE = {
    "triton.schedule_tree_fusion": True,
    "triton.schedule_tree_mode": "additive",
    "triton.schedule_tree_shadow_log": True,
    "triton.schedule_tree_strict": True,
    "force_disable_caches": True,
}


def _rmsnorm(x, w):
    xf = x.float()
    return (xf / torch.sqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * w).to(x.dtype)


class TestUnsplitView(TestCase):
    def _compile(self, fn, *args, forced=False, **patch):
        """(output, kernel texts with the name masked, view records, graph)"""
        texts, graphs = [], []
        orig_triton = async_compile.AsyncCompile.triton
        orig_init = GraphLowering.__init__

        def triton(self, kernel_name, source_code, *a, **k):
            texts.append(source_code.replace(kernel_name, "KNAME"))
            return orig_triton(self, kernel_name, source_code, *a, **k)

        def init(self, *a, **k):
            orig_init(self, *a, **k)
            graphs.append(self)

        unsplit.view_log.clear()
        torch._dynamo.reset()
        env = {"ST_FORCE_UNSPLIT": "1" if forced else "0"}
        with (
            inductor_config.patch({**TREE, **patch}),
            mock.patch.dict(os.environ, env),
            mock.patch.object(async_compile.AsyncCompile, "triton", triton),
            mock.patch.object(GraphLowering, "__init__", init),
        ):
            out = torch.compile(fn)(*args)
        (g,) = graphs
        # a warm compile pool sees each text twice (define_kernel, then the wrapper)
        return out, sorted(set(texts)), list(unsplit.view_log), g

    def _check(self, fn, *args):
        # the view's kernels are the ones the same planner emits when lowering
        # never split; the default arm keeps the split (the control)
        out, forced, (rec,), _ = self._compile(fn, *args, forced=True)
        ref, unsplit_texts, none, _ = self._compile(fn, *args, split_reductions=False)
        _, default, (seen,), _ = self._compile(fn, *args)
        self.assertEqual((rec.kind, rec.skip, rec.built), ("block", "", True))
        self.assertEqual((seen.kind, seen.skip, seen.built), ("block", "", False))
        self.assertEqual(none, [])
        self.assertEqual(forced, unsplit_texts)
        self.assertNotEqual(forced, default)
        self.assertGreater(len(default), len(forced))
        self.assertEqual(out, ref, atol=0, rtol=0)
        return rec

    def test_lone_block_pair(self):
        x = torch.randn(4096, 4096, device=GPU_TYPE)
        rec = self._check(lambda x: x.sum(), x)
        self.assertEqual((rec.partial, rec.final), ("buf0", "buf1"))

    def test_block_pair_with_its_consumer(self):
        # 16 long rows: lowering splits the mean on every device
        x = torch.randn(16, 262144, device=GPU_TYPE, dtype=torch.bfloat16)
        w = torch.randn(262144, device=GPU_TYPE)
        self._check(_rmsnorm, x, w)

    def test_other_kinds_keep_their_split(self):
        x = torch.randn(4096, 4096, device=GPU_TYPE)
        out, forced, recs, _ = self._compile(lambda x: x.var(), x, forced=True)
        _, default, _, _ = self._compile(lambda x: x.var(), x)
        self.assertTrue(recs)
        self.assertTrue(all(r.skip and not r.built for r in recs), recs)
        self.assertIn("kind welford", [r.skip for r in recs])
        self.assertEqual(forced, default)
        self.assertEqual(out, x.var(), rtol=1e-4, atol=0)

    def test_partial_with_a_second_reader_falls_back(self):
        x = torch.randn(4096, 4096, device=GPU_TYPE)
        _, _, _, g = self._compile(lambda x: x.sum(), x)
        (event,) = g.split_events
        (pbuf,) = event.partials
        final = event.finals[0]
        (fbuf,) = [op for op in g.operations if getattr(op, "data", None) is final]
        with V.set_graph_handler(g):
            skip = unsplit._skip(event, fbuf, {"buf0": [fbuf]})
            self.assertEqual(skip, "")
            skip = unsplit._skip(event, fbuf, {"buf0": [fbuf, pbuf]})
            self.assertEqual(skip, "partial buf0 is read by buf0, buf1")
            with mock.patch.object(g, "get_output_names", lambda: ["buf0"]):
                skip = unsplit._skip(event, fbuf, {"buf0": [fbuf]})
            self.assertEqual(skip, "partial buf0 is a graph output")


if __name__ == "__main__":
    if HAS_GPU:
        run_tests()
