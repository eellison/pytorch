# Owner(s): ["module: inductor"]
"""The passive dataset sink (schedule_tree/dataset.py) and the arbiter's
contract rows: what a reader needs to tie a time to a config, a binary, a
source and a numerics verdict is asserted from the files, not from flags."""

import glob
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest
from unittest import mock

from torch._inductor.schedule_tree import dataset
from torch.testing._internal.common_utils import run_tests, TestCase
from torch.testing._internal.inductor_utils import HAS_CUDA_AND_TRITON


def _rows(d, kind):
    out = []
    for f in sorted(glob.glob(os.path.join(d, f"{kind}.*.jsonl"))):
        with open(f) as fh:
            out += [json.loads(line) for line in fh if line.strip()]
    return out


KERNEL = """
import triton

@triton_heuristics.pointwise(size_hints={'x': 1024})
@triton.jit
def NAME(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    x0 = tl.program_id(0)
    tl.store(out_ptr0 + x0, tl.load(in_ptr0 + x0))

def call(args):
    pass
"""


class TestScheduleTreeDataset(TestCase):
    def setUp(self):
        super().setUp()
        dataset._state.pop(os.getpid(), None)
        dataset.set_context()

    def tearDown(self):
        dataset._state.pop(os.getpid(), None)
        dataset.set_context()
        super().tearDown()

    def test_no_sink_writes_nothing(self):
        with mock.patch.dict(os.environ):
            os.environ.pop(dataset.ENV, None)
            self.assertIsNone(dataset.sink())
            self.assertFalse(dataset.append("configs", {"a": 1}))
            self.assertIsNone(dataset.put_source("text"))
            self.assertEqual(dataset.counts()["attempted"], {})

    def test_rows_are_numbered_and_counted(self):
        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch.dict(os.environ, {dataset.ENV: d}),
        ):
            dataset.set_context(case="c", mode="m")
            for i in range(3):
                self.assertTrue(dataset.append("configs", {"i": i}))
            self.assertTrue(dataset.append("kernels", {"k": 1}))
            # no exit, no flush: the counts on disk follow every row (a
            # forked worker or a killed process leaves no atexit)
            rows = _rows(d, "configs")
            self.assertEqual([r["n"] for r in rows], [1, 2, 3])
            self.assertEqual([r["i"] for r in rows], [0, 1, 2])
            self.assertEqual(rows[0]["ctx"], {"case": "c", "mode": "m"})
            self.assertEqual(rows[0]["schema"], dataset.SCHEMA)
            (counts,) = glob.glob(os.path.join(d, "counts.*.json"))
            with open(counts) as fh:
                c = json.load(fh)
            self.assertEqual(c["attempted"], {"configs": 3, "kernels": 1})
            self.assertEqual(c["written"], c["attempted"])
            self.assertEqual(c["failed"], {})
            (prov,) = glob.glob(os.path.join(d, "prov.*.json"))
            with open(prov) as fh:
                p = json.load(fh)
            for key in ("host", "pid", "torch_file", "tree_hash", "inductor_hash"):
                self.assertTrue(p.get(key), key)
            # the three files of one process share its tag
            tag = os.path.basename(counts)[len("counts.") : -len(".json")]
            self.assertEqual(os.path.basename(prov), f"prov.{tag}.json")

    def test_rows_from_threads_are_numbered_in_file_order(self):
        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch.dict(os.environ, {dataset.ENV: d}),
        ):

            def work(i):
                for j in range(50):
                    dataset.append("configs", {"i": i, "j": j})
                    dataset.put_source(f"text {j}")

            threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual([r["n"] for r in _rows(d, "configs")], list(range(1, 401)))
            c = dataset.counts()
            self.assertEqual(c["written"], {"configs": 400, "src": 50})
            self.assertEqual(c["failed"], {})

    def test_a_failed_write_is_counted(self):
        # the sink under a regular file: every write fails, nothing raises,
        # and the counts say so (attempted != written, failed by kind)
        with (
            tempfile.NamedTemporaryFile() as f,
            mock.patch.dict(os.environ, {dataset.ENV: os.path.join(f.name, "sink")}),
            mock.patch.object(dataset, "_warned", False),
            mock.patch.object(sys, "stderr"),
        ):
            self.assertFalse(dataset.append("configs", {"i": 0}))
            self.assertFalse(dataset.append("configs", {"i": 1}))
            c = dataset.counts()
            self.assertEqual(c["attempted"], {"configs": 2})
            self.assertEqual(c["written"], {})
            self.assertEqual(c["failed"], {"configs": 2})

    def test_kernel_key_ignores_the_name_and_the_module(self):
        a = KERNEL.replace("NAME", "triton_poi_fused_add_0")
        b = KERNEL.replace("NAME", "triton_3").replace("def call", "def other")
        self.assertEqual(dataset.kernel_key(a), dataset.kernel_key(b))
        self.assertNotIn("triton_3", dataset.kernel_text(b))
        self.assertNotIn("def other", dataset.kernel_text(b))
        c = a.replace("in_ptr0 + x0", "in_ptr0 + x0 + 1")
        self.assertNotEqual(dataset.kernel_key(a), dataset.kernel_key(c))

    def test_sources_are_stored_under_their_hash(self):
        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch.dict(os.environ, {dataset.ENV: d}),
        ):
            key = dataset.put_source("some text")
            self.assertEqual(key, dataset.put_source("some text"))
            self.assertEqual(key, hashlib.sha256(b"some text").hexdigest()[:32])
            with open(os.path.join(d, "src", f"{key}.py")) as fh:
                self.assertEqual(fh.read(), "some text")

    def test_the_recorder_wraps_and_unwraps_the_autotuner(self):
        class Launcher:
            n_regs, n_spills, shared, cache_hash, config = 7, 0, 0, "H", None

        class Config:
            kwargs = {"XBLOCK": 8}
            num_stages = 1

            def __init__(self, num_warps):
                self.num_warps = num_warps

        class Tuner:
            launchers: list = []
            benchmark_failure_reasons: dict = {}

            def bench(self, launcher):
                return 1.5 if launcher.cache_hash == "H" else float("inf")

            def autotune_to_one_config(self):
                for l in list(self.launchers):
                    self.bench(l)
                self.launchers = self.launchers[:1]

            def _precompile_config(self, cfg):
                if cfg.num_warps == 64:
                    raise RuntimeError("no such config")
                return cfg

            def _coordinate_descent_tuning(self, launcher):
                self._precompile_config(Config(64))
                return launcher

            def _combo_sequential_autotune(self, launcher):
                return launcher

        original = Tuner.bench
        with tempfile.TemporaryDirectory() as d:
            dataset.install(Tuner)
            dataset.install(Tuner)  # idempotent
            try:
                with mock.patch.dict(os.environ):
                    os.environ.pop(dataset.ENV, None)
                    at = Tuner()
                    self.assertEqual(at.bench(Launcher()), 1.5)
                    self.assertEqual(os.listdir(d), [])
                with mock.patch.dict(os.environ, {dataset.ENV: d}):
                    at = Tuner()
                    bad = Launcher()
                    bad.cache_hash = "X"
                    at.launchers = [Launcher(), bad]
                    at.autotune_to_one_config()
                    self.assertEqual(dataset.record_tuned(at), 1)
                    # a config whose compile raises, and the search it ends
                    with self.assertRaisesRegex(RuntimeError, "no such config"):
                        at._coordinate_descent_tuning(at.launchers[0])
            finally:
                dataset.uninstall(Tuner)
            self.assertIs(Tuner.bench, original)
            rows = _rows(d, "configs")
            self.assertEqual(
                [(r["event"], r.get("outcome"), r.get("order")) for r in rows],
                [
                    ("bench", "timed", 1),
                    ("bench", "inf", 2),
                    ("selected", None, None),
                    ("tuned", None, None),
                    ("bench", "compile_error", 3),
                    ("selected", None, None),
                ],
            )
            self.assertEqual(rows[4]["config"]["num_warps"], 64)
            self.assertEqual(rows[4]["phase"], "coordesc")
            self.assertIn("no such config", rows[5]["error"])
            self.assertIsNone(rows[5]["config"])
            self.assertIsNone(rows[2]["error"])
            self.assertEqual((rows[0]["time_ms"], rows[0]["n_regs"]), (1.5, 7))
            self.assertIsNone(rows[1]["time_ms"])
            self.assertEqual({r["phase"] for r in rows[:3]}, {"exhaustive"})
            self.assertEqual(len(rows[2]["candidates"]), 2)
            self.assertEqual((rows[2]["cache_hash"], rows[2]["benched"]), ("H", 2))
            self.assertEqual((rows[3]["n_launchers"], rows[3]["searches"]), (1, 1))
            self.assertEqual(len(_rows(d, "kernels")), 1)

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    def test_arbiter_rows_bind_time_config_binary_numerics_and_source(self):
        # one arbitrated region (a softmax with a sink column) in record mode
        # with every alternative timed and coordinate descent on, in its own
        # process (the recorder wraps the autotuner class for the process)
        script = textwrap.dedent(
            """
            import torch
            import torch._inductor.config as cfg
            x = torch.randn(2, 16, 2048, 2048, device="cuda", dtype=torch.bfloat16)
            s = torch.randn(16, device="cuda", dtype=torch.bfloat16)
            def fn(scores, sinks):
                B, H, S, _ = scores.shape
                t = torch.cat([scores, sinks.reshape(1, H, 1, 1).expand(B, H, S, 1)], -1)
                return torch.softmax(t.float(), -1)[..., :-1].to(scores.dtype)
            patch = {"triton.schedule_tree_fusion": True, "triton.schedule_tree_mode": "additive",
                     "triton.schedule_tree_arbiter": True, "triton.schedule_tree_arbiter_gate": "always",
                     "triton.schedule_tree_arbiter_mode": "record", "triton.schedule_tree_arbiter_budget": 64,
                     "triton.schedule_tree_arbiter_record_all": True, "coordinate_descent_tuning": True}
            with cfg.patch(patch):
                torch.compile(fn)(x, s)
            """
        )
        with tempfile.TemporaryDirectory() as d:
            env = {
                **os.environ,
                dataset.ENV: os.path.join(d, "sink"),
                "TORCHINDUCTOR_FORCE_DISABLE_CACHES": "1",
                "TORCHINDUCTOR_CACHE_DIR": os.path.join(d, "cache"),
            }
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                timeout=900,
                env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
            sink = env[dataset.ENV]
            (counts,) = glob.glob(os.path.join(sink, "counts.*.json"))
            with open(counts) as fh:
                c = json.load(fh)
            self.assertEqual(c["written"], c["attempted"])
            self.assertEqual(c["failed"], {})
            for kind in ("decisions", "configs", "kernels"):
                rows = _rows(sink, kind)
                self.assertEqual([r["n"] for r in rows], list(range(1, len(rows) + 1)))
                self.assertEqual(len(rows), c["written"][kind])
            configs = _rows(sink, "configs")
            decisions = _rows(sink, "decisions")
            self.assertGreaterEqual(len(decisions), 1)
            timed_candidates = 0
            for dec in decisions:
                alts = dec["alternatives"]
                self.assertEqual(len({a["alt_id"] for a in alts}), len(alts))
                for a in alts:
                    self.assertTrue(a["alt_id"].startswith(dec["decision_id"] + ":"))
                    self.assertIn(
                        a["outcome"],
                        ("timed", "censored", "failed", "unmeasurable", "not timed"),
                    )
                    with open(os.path.join(sink, "src", a["src"] + ".py")) as fh:
                        text = fh.read()
                    self.assertEqual(
                        hashlib.sha256(text.encode()).hexdigest()[:32], a["src"]
                    )
                    if a["outcome"] != "timed":
                        continue
                    self.assertEqual(len(a["samples"]), 40)
                    # the timed kernels are the stored sequence's kernels
                    starts = [
                        m.start()
                        for m in re.finditer(r"^def triton_\d+\(", text, re.MULTILINE)
                    ]
                    self.assertEqual(
                        [dataset.kernel_key(text[i:]) for i in starts],
                        [k["kernel_key"] for k in a["kernels"]],
                    )
                    self.assertEqual(a["time_ms"], statistics.median(a["samples"]))
                    for k in a["kernels"]:
                        # the kernel was tuned down to the one launcher the
                        # record describes, and that launcher is the one its
                        # last search selected (the screen leaves no stale
                        # fast-path launcher behind)
                        self.assertEqual(k["n_launchers"], 1, a["name"])
                        mine = [r for r in configs if r["tuner"] == k["tuner"]]
                        tuned = [r for r in mine if r["event"] == "tuned"]
                        self.assertTrue(tuned, a["name"])
                        self.assertEqual(tuned[-1]["config"], k["config_dict"])
                        self.assertEqual(tuned[-1]["cache_hash"], k["cache_hash"])
                        selected = [r for r in mine if r["event"] == "selected"]
                        self.assertTrue(selected, a["name"])
                        self.assertEqual(selected[-1]["config"], k["config_dict"])
                        self.assertEqual(selected[-1]["cache_hash"], k["cache_hash"])
                        benches = [r for r in mine if r["event"] == "bench"]
                        self.assertTrue(
                            any(
                                r["config"] == k["config_dict"]
                                and r["outcome"] == "timed"
                                and r["n_regs"] == k["n_regs"]
                                for r in benches
                            ),
                            a["name"],
                        )
                        # a timed config keeps the benchmarker's per-iteration
                        # timings; its time is their minimum
                        for r in benches:
                            if r["outcome"] == "timed":
                                raw = r["est_ms"] + r["samples_ms"]
                                self.assertEqual(r["time_ms"], min(raw), a["name"])
                    if a is alts[0]:
                        continue
                    timed_candidates += 1
                    num = a["numerics"]
                    self.assertEqual(num["status"], "ok", num)
                    self.assertTrue(num["same_binary"], num)
                    self.assertFalse(num["unmatched_inputs"], num)
                    self.assertTrue(all(r["numel"] > 0 for r in num["outputs"]), num)
                if alts[0]["outcome"] == "timed" and len(alts) > 1:
                    self.assertEqual(len(dec["bracket"]["samples"]), 40)
                self.assertTrue(dec["device_before"] and dec["device_after"])
            self.assertGreaterEqual(timed_candidates, 1)


if __name__ == "__main__":
    run_tests()
