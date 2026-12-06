# Owner(s): ["module: inductor"]
"""Lone re-plan (config.triton.schedule_tree_lone_replan): the tree re-plans a
kernel the fuser left alone when its Inductor-shaped program makes repeated
passes or reads back a buffer it stored in an earlier loop."""

import copy
import os
from unittest.mock import patch

import torch
import torch._inductor.config as inductor_config
import torch.nn.functional as F
from torch._dynamo.utils import counters
from torch._inductor import metrics, virtualized
from torch._inductor.codegen.multi_kernel import MultiKernelCall
from torch._inductor.runtime.triton_heuristics import CachingAutotuner, PTXASError
from torch._inductor.schedule_tree import replan
from torch._inductor.schedule_tree.triton_emit import FORM_FLAG
from torch._inductor.scheduler import BaseSchedulerNode
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import fresh_cache, run_and_get_code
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


TRITON_LAUNCHER = {"use_static_cuda_launcher": False}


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

    def _compile_sink(self, S, pick=None, patches=None, mech="flag", choose=None):
        """The sink at row width S, checked against eager; the wrapper code.
        pick: the form made to win, 0 persistent, 1 looped (None: timed).
        choose(tuner): the launcher made to win a flagged kernel's tuning.
        self.tuned collects the config each flagged kernel's tuning kept."""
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
        time_configs = CachingAutotuner.benchmark_all_configs
        self.tuned = []

        def bench_configs(tuner, *args, **kwargs):
            forms = [ln.config.kwargs.get(FORM_FLAG) for ln in tuner.launchers]
            if None in forms:
                return time_configs(tuner, *args, **kwargs)
            if choose is not None:
                best = choose(tuner)
            elif pick is not None:
                best = tuner.launchers[forms.index(1 - pick)]
            else:
                timings = time_configs(tuner, *args, **kwargs)
                self.tuned.append(dict(min(timings, key=timings.get).config.kwargs))
                return timings
            self.tuned.append(dict(best.config.kwargs))
            return {ln: float(ln is not best) for ln in tuner.launchers}

        env = {"TORCHINDUCTOR_DISABLE_MULTI_KERNEL_CACHE": "1", "ST_FORM_MECH": mech}
        with (
            inductor_config.patch(cfg),
            patch.dict(os.environ, env),
            patch.object(MultiKernelCall, "benchmark_sub_kernels", bench),
            patch.object(CachingAutotuner, "benchmark_all_configs", bench_configs),
        ):
            out, codes = run_and_get_code(torch.compile(self._sink), w, sinks, mask)
        self.assertEqual(out[0], ref[0], atol=4e-3, rtol=0, equal_nan=True)
        self.assertEqual(out[1], ref[1])
        return codes[0]

    @parametrize("mech", ["flag", "pair"])
    @parametrize("pick", [0, 1, None])
    def test_borderline_tile_emits_both_forms(self, mech, pick):
        # the peeled 2048-wide piece held in registers estimates 80 words a
        # thread over a budget of 64, within BORDERLINE_SLACK: the persistent
        # and the looped form are both emitted, as two bodies of one kernel
        # under a config flag or as two kernels behind one call, and each is
        # right when it is the one picked
        code = self._compile_sink(2048, pick, mech=mech)
        self.assertEqual(counters["inductor"]["schedule_tree_lone_both"], 1)
        kernels = code.split("async_compile.triton(")[1:]
        self.assertEqual(sum("@triton_heuristics.reduction" in k for k in kernels), 1)
        if mech == "pair":
            self.assertIn("multi_kernel_0.run(", code)
            per = [k for k in kernels if "@triton_heuristics.persistent_reduction" in k]
            self.assertEqual(len(per), 1)
            per = per[0]
        else:
            self.assertNotIn("multi_kernel", code)
            self.assertNotIn("@triton_heuristics.persistent_reduction", code)
            flagged = [k for k in kernels if f"{FORM_FLAG} : tl.constexpr" in k]
            self.assertEqual(len(flagged), 1)
            self.assertIn(f"'{FORM_FLAG}': 0", flagged[0])
            self.assertIn(f"'{FORM_FLAG}': 1", flagged[0])
            per, looped = flagged[0].split("\n    else:\n")
            self.assertIn(f"    if {FORM_FLAG}:\n", per)
            self.assertIn("for r0_offset in ", looped)
            self.assertNotIn("for r0_offset in ", per)
            self.assertEqual(len(self.tuned), 1)
            if pick is not None:
                self.assertEqual(self.tuned[0][FORM_FLAG], 1 - pick)
        # one pass over the scores, the row max and its index reduced once
        self.assertEqual(per.count("max_with_index("), 1)
        self.assertEqual(per.count("tl.load(in_ptr1"), 1)

    def test_flagged_persistent_form_ignores_r_block(self):
        # every config names R0_BLOCK and the runtime may halve it under any
        # of them (dynamic_scale_rblock, coordinate descent): the persistent
        # body bakes its row block and does not read the config's
        ttir = []

        def halved(tuner):
            per = next(ln for ln in tuner.launchers if ln.config.kwargs[FORM_FLAG])
            cfg = copy.deepcopy(per.config)
            cfg.kwargs["R0_BLOCK"] //= 2
            tuner._ensure_kernel_loaded()
            result = tuner._precompile_config(cfg)
            ttir.append(tuner._precompile_config(per.config).kernel.asm["ttir"])
            ttir.append(result.kernel.asm["ttir"])
            tuner.compile_results.append(result)
            return result.make_launcher()

        # Triton's own launcher keeps the IR of what it compiled
        self._compile_sink(2048, choose=halved, patches=TRITON_LAUNCHER)
        self.assertEqual(self.tuned, [{"XBLOCK": 1, "R0_BLOCK": 1024, FORM_FLAG: 1}])
        self.assertIn("2048", ttir[0])
        self.assertEqual(ttir[0], ttir[1])

    def test_flagged_looped_form_reads_r_block(self):
        # the control for the test above: the looped body's text follows it
        ttir = []

        def halved(tuner):
            loop = next(ln for ln in tuner.launchers if not ln.config.kwargs[FORM_FLAG])
            cfg = copy.deepcopy(loop.config)
            cfg.kwargs["R0_BLOCK"] //= 2
            tuner._ensure_kernel_loaded()
            result = tuner._precompile_config(cfg)
            ttir.append(tuner._precompile_config(loop.config).kernel.asm["ttir"])
            ttir.append(result.kernel.asm["ttir"])
            tuner.compile_results.append(result)
            return result.make_launcher()

        # Triton's own launcher keeps the IR of what it compiled
        self._compile_sink(2048, choose=halved, patches=TRITON_LAUNCHER)
        self.assertEqual(self.tuned[0][FORM_FLAG], 0)
        self.assertNotEqual(ttir[0], ttir[1])

    @parametrize("form", [0, 1])
    def test_flagged_form_fails_to_compile(self, form):
        # ptxas rejecting every config of one form leaves the other's
        compile_config = CachingAutotuner._precompile_config

        def failing(tuner, cfg, **kwargs):
            if cfg.kwargs.get(FORM_FLAG) == form:
                raise PTXASError("forced")
            return compile_config(tuner, cfg, **kwargs)

        with (
            inductor_config.patch({"compile_threads": 1}),
            patch.object(CachingAutotuner, "_precompile_config", failing),
        ):
            code = self._compile_sink(2048)
        self.assertIn(f"{FORM_FLAG} : tl.constexpr", code)
        self.assertEqual([t[FORM_FLAG] for t in self.tuned], [1 - form])

    @parametrize("pick", [0, 1])
    def test_flagged_cpp_wrapper(self, pick):
        self._compile_sink(2048, pick, patches={"cpp_wrapper": True})
        self.assertEqual(counters["inductor"]["schedule_tree_lone_both"], 1)
        self.assertEqual([t[FORM_FLAG] for t in self.tuned], [1 - pick])

    @parametrize("pick", [0, 1])
    def test_flagged_cache_reload(self, pick):
        # a warm start loads the config the cold tuning kept and times nothing
        loaded = []
        run = CachingAutotuner.run

        def recording(tuner, *args, **kwargs):
            out = run(tuner, *args, **kwargs)
            loaded.extend(dict(ln.config.kwargs) for ln in tuner.launchers)
            return out

        caches = {"force_disable_caches": False}
        with inductor_config.patch(caches):
            if inductor_config.force_disable_caches:
                self.skipTest("TORCHINDUCTOR_FORCE_DISABLE_CACHES is set")
        with fresh_cache():
            self._compile_sink(2048, pick, patches=caches)
            cold = self.tuned
            self.assertEqual([t[FORM_FLAG] for t in cold], [1 - pick])
            with patch.object(CachingAutotuner, "run", recording):
                self._compile_sink(2048, 1 - pick, patches=caches)
        self.assertEqual(self.tuned, [])
        self.assertEqual([c for c in loaded if FORM_FLAG in c], cold)

    def test_single_form_text_is_unflagged(self):
        # a tile with one eligible form: the same text under either mechanism
        codes = [self._compile_sink(1024, mech=mech) for mech in ("flag", "pair")]
        self.assertNotIn(FORM_FLAG, codes[0])
        texts = [
            [ln for ln in c.split("\n")[1:] if "# kernel path" not in ln] for c in codes
        ]
        self.assertEqual(*texts)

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
