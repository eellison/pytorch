# Owner(s): ["module: inductor"]

from unittest import skipUnless
from unittest.mock import patch

import torch
from torch._inductor import config
from torch._inductor.runtime.triton_heuristics import CachingAutotuner, DivisibleTwin
from torch._inductor.test_case import run_tests, TestCase
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU_AND_TRITON


def pointwise(x):
    return x.sin() + 1


def reduction(x):
    return (x.sin() + 1).sum(-1)


# kernel -> input of size n; only n varies, every other size stays a multiple of 16
CASES = {
    "pointwise": (pointwise, lambda n: torch.randn(n)),
    "reduction": (reduction, lambda n: torch.randn(64, n)),
}
M, N = 4096, 4099


def facts(kernel: CachingAutotuner) -> frozenset[int]:
    cfg = kernel.triton_meta["configs"][0]
    return frozenset(k[0] for k, v in cfg.items() if ["tt.divisibility", 16] in v)


@skipUnless(HAS_GPU_AND_TRITON, "requires a GPU and Triton")
class TestDivisibleTwin(TestCase):
    def run_sizes(self, case: str, sizes: list[int], **opts):
        """One torch.compile object called at `sizes`. Returns the outputs,
        the (size, kernel) pairs CachingAutotuner.run saw and, per
        DivisibleTwin, the launcher counts (fast, generic) around its first
        call."""
        fn, make = CASES[case]
        calls, twins = [], []
        size = [0]
        real_run, real_first = CachingAutotuner.run, DivisibleTwin._first_run

        def run(kernel, *args, **kwargs):
            calls.append((size[0], kernel))
            return real_run(kernel, *args, **kwargs)

        def first_run(twin, *args):
            fast, generic = twin.thunks[0](), twin.thunks[1]()
            before = (len(fast.launchers), len(generic.launchers))
            out = real_first(twin, *args)
            twins.append((twin, before, (len(fast.launchers), len(generic.launchers))))
            return out

        torch._dynamo.reset()
        outs = []
        # every build tunes its own configs: nothing is read from an earlier one
        with (
            config.patch({"autotune_local_cache": False, **opts}),
            patch.object(CachingAutotuner, "run", run),
            patch.object(DivisibleTwin, "_first_run", first_run),
        ):
            compiled = torch.compile(fn, dynamic=True)
            for n in sizes:
                size[0] = n
                torch.manual_seed(n)
                outs.append(compiled(make(n).to(GPU_TYPE)))
        return outs, calls, twins

    def check_dispatch(self, calls, twin: DivisibleTwin) -> None:
        self.assertTrue(facts(twin.generic) < facts(twin.fast))
        for n, kernel in calls:
            self.assertIs(kernel, twin.fast if n % 16 == 0 else twin.generic)

    def check_outputs(self, sizes, outs, ref) -> None:
        for n, out, expect in zip(sizes, outs, ref):
            if n % 16 == 0:
                self.assertEqual(out, expect)
            else:
                self.assertTrue(torch.equal(out, expect))

    def cached_module(self, case: str) -> None:
        """Leaves a module compiled at M in the FX graph cache: loading it is
        how a first call lands on a size that is not a multiple."""
        if config.force_disable_caches or not config.fx_graph_cache:
            self.skipTest("requires the FX graph cache")
        self.run_sizes(case, [M], **{"triton.divisible_twin": True})

    @parametrize("case", list(CASES))
    def test_first_call_multiple(self, case):
        sizes = [M, N, M, N + 2, M // 2, N]
        ref, ref_calls, ref_twins = self.run_sizes(case, sizes)
        self.assertEqual(ref_twins, [])
        self.assertEqual(len({id(k) for _, k in ref_calls}), 1)

        outs, calls, twins = self.run_sizes(
            case, sizes, **{"triton.divisible_twin": True}
        )
        ((twin, _, after),) = twins
        self.assertEqual(after, (1, 1))
        self.assertEqual(len(calls), len(sizes))
        self.check_dispatch(calls, twin)
        self.check_outputs(sizes, outs, ref)

    @parametrize("case", list(CASES))
    def test_first_call_not_multiple(self, case):
        self.cached_module(case)
        sizes = [N, M, N + 2, M, N, M // 2]
        ref_sizes = [M, N, N + 2, M // 2]
        ref, _, _ = self.run_sizes(case, ref_sizes)
        ref = [ref[ref_sizes.index(n)] for n in sizes]
        # the generic twin runs first and the fast twin is never tuned
        outs, calls, twins = self.run_sizes(
            case, sizes, **{"triton.divisible_twin": True}
        )
        ((twin, _, after),) = twins
        self.assertEqual(after, (1, 1))
        self.check_dispatch(calls, twin)
        self.check_outputs(sizes, outs, ref)

    def test_fast_twin_takes_generic_config(self):
        self.cached_module("pointwise")
        opts = {"triton.divisible_twin": True}
        _, calls, twins = self.run_sizes("pointwise", [N, M], **opts)
        ((twin, before, after),) = twins
        # more than one candidate config, or the check below shows nothing
        self.assertGreater(before[0], 1)
        self.assertEqual(after, (1, 1))
        self.assertEqual(
            str(twin.fast.launchers[0].config), str(twin.generic.launchers[0].config)
        )
        self.check_dispatch(calls, twin)

    def test_budget(self):
        opts = {"triton.divisible_twin": True, "triton.divisible_twin_budget": 0}
        _, calls, twins = self.run_sizes("pointwise", [M, N], **opts)
        self.assertEqual(twins, [])
        self.assertEqual(len({id(k) for _, k in calls}), 1)


instantiate_parametrized_tests(TestDivisibleTwin)

if __name__ == "__main__":
    run_tests()
