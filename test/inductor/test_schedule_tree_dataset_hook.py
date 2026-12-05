# Owner(s): ["module: inductor"]
"""The passive dataset's hooks in shared Inductor code (the autotuner's slow
path, the Triton codegen's define_kernel): with
TORCHINDUCTOR_SCHEDULE_TREE_DATASET unset a plain Inductor compile is
untouched; set, every benchmarked config of a plain Inductor kernel is a row
that links to the kernel's source and scheduler IR."""

import glob
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

from torch._inductor.schedule_tree import dataset
from torch.testing._internal.common_utils import run_tests, TestCase
from torch.testing._internal.inductor_utils import HAS_CUDA_AND_TRITON


SCRIPT = textwrap.dedent(
    """
    import json, sys
    import torch
    import torch._inductor.config as cfg
    from torch._inductor.runtime import triton_heuristics
    x = torch.randn(2048, 2048, device="cuda")
    def fn(x):
        return (x.sin() * 2).sum(-1), x.cos() + 1
    with cfg.patch({"coordinate_descent_tuning": True}):
        torch.compile(fn)(x)
    bench = triton_heuristics.CachingAutotuner.bench
    print("RESULT " + json.dumps({
        "env": triton_heuristics._SCHEDULE_TREE_DATASET,
        "wrapped": bool(getattr(bench, "_schedule_tree_dataset", False)),
        "dataset_state": len(getattr(sys.modules.get("torch._inductor.schedule_tree.dataset"), "_state", {})),
    }))
    """
)


def _rows(d, kind):
    out = []
    for f in sorted(glob.glob(os.path.join(d, f"{kind}.*.jsonl"))):
        with open(f) as fh:
            out += [json.loads(line) for line in fh if line.strip()]
    return out


@unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
class TestScheduleTreeDatasetHook(TestCase):
    def _run(self, d, sink):
        env = {
            **os.environ,
            "TORCHINDUCTOR_FORCE_DISABLE_CACHES": "1",
            "TORCHINDUCTOR_CACHE_DIR": os.path.join(d, "cache"),
        }
        env.pop(dataset.ENV, None)
        if sink:
            env[dataset.ENV] = sink
        proc = subprocess.run(
            [sys.executable, "-c", SCRIPT],
            capture_output=True,
            text=True,
            timeout=900,
            env=env,
        )
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
        self.assertTrue(lines, proc.stderr[-3000:])
        return json.loads(lines[0][len("RESULT ") :])

    def test_unset_the_autotuner_is_untouched(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._run(d, None)
            # the same compile autotunes (coordinate descent benches configs):
            # the class is not wrapped and the recorder holds no state
            self.assertEqual(r, {"env": None, "wrapped": False, "dataset_state": 0})
            self.assertEqual(os.listdir(d), ["cache"])

    def test_set_plain_inductor_configs_are_rows_with_source_and_ir(self):
        with tempfile.TemporaryDirectory() as d:
            sink = os.path.join(d, "sink")
            r = self._run(d, sink)
            self.assertEqual((r["env"], r["wrapped"]), (sink, True))
            (counts,) = glob.glob(os.path.join(sink, "counts.*.json"))
            with open(counts) as fh:
                c = json.load(fh)
            self.assertEqual(c["written"], c["attempted"])
            self.assertEqual(c["failed"], {})
            kernels = _rows(sink, "kernels")
            configs = _rows(sink, "configs")
            ir = _rows(sink, "ir")
            self.assertGreaterEqual(len(kernels), 1)
            ir_keys = {row["kernel_key"] for row in ir}
            for k in kernels:
                with open(os.path.join(sink, "src", k["src"] + ".py")) as fh:
                    text = fh.read()
                self.assertEqual(
                    hashlib.sha256(text.encode()).hexdigest()[:32], k["src"]
                )
                self.assertEqual(dataset.kernel_key(text), k["kernel_key"])
                self.assertIn(k["kernel_key"], ir_keys)
                self.assertTrue(k["size_hints"])
            self.assertTrue(all(row["nodes"] and row["nodes"][0] for row in ir))
            benches = [row for row in configs if row["event"] == "bench"]
            self.assertGreaterEqual(len(benches), 4)
            by_tuner = {k["tuner"]: k for k in kernels}
            for b in benches:
                self.assertEqual(b["kernel_key"], by_tuner[b["tuner"]]["kernel_key"])
                self.assertIn(b["phase"], ("exhaustive", "coordesc", "combo"))
                self.assertTrue(b["config"])
                if b["outcome"] == "timed":
                    self.assertGreater(b["time_ms"], 0)
                    self.assertGreater(b["n_regs"], 0)
                    self.assertTrue(b["cache_hash"])
                    # the benchmarker's per-iteration timings; the autotuner
                    # compared their minimum
                    self.assertEqual(b["time_ms"], min(b["est_ms"] + b["samples_ms"]))
                else:
                    self.assertIsNone(b["time_ms"])
            for tuner, search in {(b["tuner"], b["search"]) for b in benches}:
                rows = [
                    b for b in benches if (b["tuner"], b["search"]) == (tuner, search)
                ]
                orders = [b["order"] for b in rows]
                self.assertEqual(orders, sorted(set(orders)))
                (sel,) = [
                    row
                    for row in configs
                    if row["event"] == "selected"
                    and (row["tuner"], row["search"]) == (tuner, search)
                ]
                # the search's winner is one of the configs it timed
                self.assertIn(
                    (json.dumps(sel["config"], sort_keys=True), sel["cache_hash"]),
                    {
                        (json.dumps(b["config"], sort_keys=True), b["cache_hash"])
                        for b in rows
                        if b["outcome"] == "timed"
                    },
                )
                self.assertTrue(sel["device_before"] and sel["device_after"])


if __name__ == "__main__":
    run_tests()
