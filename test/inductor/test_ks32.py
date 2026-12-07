# Owner(s): ["module: inductor"]

from unittest import skipUnless
from unittest.mock import patch

import sympy

import torch
from torch._inductor import config
from torch._inductor.codegen.triton import _ks32_interval, _Ks32NoFit
from torch._inductor.runtime.triton_heuristics import (
    CachingAutotuner,
    DivisibleTwin,
    triton_config_to_hashable,
)
from torch._inductor.test_case import run_tests, TestCase
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU_AND_TRITON
from torch.utils._sympy.functions import FloorDiv, ModularIndexing


def transposed(x, y):
    return x + y.t() + torch.roll(x, 3, 1)


def reduction(x, y):
    return (x + y.t()).sum()


def middle(x, y):
    return (x[:, :, None] + y[None, :, :]).sum(1)


def column(x, y):
    return x + y[:, 0]


def repeated(x, y):
    return (x.repeat(1, 2) + y.t().repeat(1, 2)).sum(1)


CASES = {f.__name__: f for f in (transposed, reduction, middle, column, repeated)}
DISPATCH_CASES = ["transposed", "reduction"]
# (n, m) of x; the first is the hint, the fourth and sixth are outside the
# bounds of "transposed" (a product of two sizes); the 32-bit sites of
# "reduction" are quotients of the loop's index, in bounds at every size here
SIZES = [(64, 48), (37, 129), (64, 48), (40, 100000), (5, 7), (100000, 40), (64, 48)]


class TestKs32Interval(TestCase):
    def setUp(self):
        super().setUp()
        self.ks0, self.ks1, self.ks2, self.xindex, self.x0, self.x1 = sympy.symbols(
            "ks0 ks1 ks2 xindex x0 x1", integer=True, nonnegative=True
        )
        self.defs = {
            "x0": ModularIndexing(self.xindex, 1, self.ks0),
            "x1": FloorDiv(self.xindex, self.ks0),
        }
        self.address = self.x0 * self.ks1 + self.x1

    def box(self, size: int) -> dict[str, tuple[int, int]]:
        return {
            "ks0": (1, size),
            "ks1": (1, size),
            "ks2": (1, size),
            "xindex": (0, size * size),
        }

    def test_bounds(self):
        box = self.box(128)
        self.assertEqual(_ks32_interval(self.address, box, self.defs), (0, 32640))
        self.assertEqual(box["x0"], (0, 127))
        self.assertEqual(box["x1"], (0, 128 * 128))

    def test_product_of_independent_bounds(self):
        # x1 is bounded without ks0's lower bound, so x1 * ks1 is as large as
        # numel * ks1: the check is an interval check, not a proof about numel
        _ks32_interval(self.x1 * self.ks1, self.box(1024), self.defs)
        with self.assertRaises(_Ks32NoFit):
            _ks32_interval(self.x1 * self.ks1, self.box(2048), self.defs)

    def test_partial_sums(self):
        # the terms cancel, but a sum is checked in any order of evaluation
        expr = sympy.Add(
            self.ks0 * self.ks1, -self.ks0 * self.ks2, self.x0, evaluate=False
        )
        _ks32_interval(expr, self.box(1 << 14), self.defs)
        with self.assertRaises(_Ks32NoFit):
            _ks32_interval(expr, self.box(1 << 16), self.defs)

    def test_three_factors(self):
        expr = self.ks0 * self.ks1 * self.ks2 * self.x0
        with self.assertRaises(_Ks32NoFit):
            _ks32_interval(expr, self.box(256), self.defs)

    def test_power(self):
        # ks1**2 prints as ks1*ks1
        expr = self.ks1**2 * self.x0
        bounds = _ks32_interval(expr, self.box(256), self.defs)
        self.assertEqual(bounds, (0, 256**2 * 255))
        with self.assertRaises(_Ks32NoFit):
            _ks32_interval(expr, self.box(2048), self.defs)
        with self.assertRaises(_Ks32NoFit):
            _ks32_interval(self.x0 / self.ks1, self.box(16), self.defs)

    def test_not_bounded(self):
        tmp = sympy.Symbol("tmp0", integer=True)
        for expr in (self.x0 + tmp, sympy.Max(self.x0, 1), self.x0 * 0.5):
            with self.assertRaises(_Ks32NoFit):
                _ks32_interval(expr, self.box(16), self.defs)
        with self.assertRaises(_Ks32NoFit):
            _ks32_interval(self.x1, {"ks0": (0, 16), "xindex": (0, 16)}, self.defs)


@skipUnless(HAS_GPU_AND_TRITON, "requires a GPU and Triton")
class TestKs32(TestCase):
    def run_sizes(self, case: str, sizes=SIZES, **opts):
        """One torch.compile object called at `sizes`. Returns the outputs, the
        (kernel, args) pairs CachingAutotuner.run saw, the twins and, for each
        lazy build of a generic twin, the number of calls before it and the
        number of configs it was compiled at."""
        calls, twins, builds = [], [], []
        real_run, real_first = CachingAutotuner.run, DivisibleTwin._first_run
        real_build = DivisibleTwin._build_generic

        def run(kernel, *args, **kwargs):
            calls.append((kernel, args))
            return real_run(kernel, *args, **kwargs)

        def first_run(twin, *args):
            twins.append(twin)
            return real_first(twin, *args)

        def build_generic(twin):
            generic = real_build(twin)
            builds.append((len(calls), len(generic.launchers)))
            return generic

        torch._dynamo.reset()
        outs = []
        with (
            config.patch({"autotune_local_cache": False, **opts}),
            patch.object(CachingAutotuner, "run", run),
            patch.object(DivisibleTwin, "_first_run", first_run),
            patch.object(DivisibleTwin, "_build_generic", build_generic),
        ):
            compiled = torch.compile(CASES[case], dynamic=True)
            for n, m in sizes:
                torch.manual_seed(n)
                x = torch.randn(n, m, device=GPU_TYPE)
                y = torch.randn(m, n, device=GPU_TYPE)
                outs.append(compiled(x, y))
        return outs, calls, twins, builds

    @parametrize("case", DISPATCH_CASES)
    def test_dispatch(self, case):
        ref, ref_calls, ref_twins, _ = self.run_sizes(case)
        self.assertEqual(ref_twins, [])
        self.assertEqual(len({id(k) for k, _ in ref_calls}), 1)

        outs, calls, (twin,), _ = self.run_sizes(case, **{"triton.ks32": True})
        self.assertEqual(twin.tests, ())
        self.assertGreater(len(twin.ranges), 1)
        kinds = []
        for kernel, args in calls:
            inside = all(lo <= args[i] <= hi for i, lo, hi in twin.ranges)
            self.assertIs(kernel, twin.fast if inside else twin.generic)
            kinds.append(inside)
        outside = (3, 5) if case == "transposed" else ()
        self.assertEqual(kinds, [i not in outside for i in range(len(SIZES))])
        for out, expect in zip(outs, ref):
            self.assertTrue(torch.equal(out, expect))

    @parametrize("lazy", [True, False])
    def test_lazy_generic(self, lazy):
        opts = {"triton.ks32": True, "triton.ks32_lazy": lazy}
        _, _, (twin,), builds = self.run_sizes("transposed", **opts)
        # SIZES[3] is the first call outside the bounds; one config, so no tuning
        self.assertEqual(builds, [(3, 1)] if lazy else [])
        if lazy:
            (fast,), (generic,) = twin.fast.launchers, twin.generic.launchers
            self.assertEqual(
                triton_config_to_hashable(generic.config),
                triton_config_to_hashable(fast.config),
            )

    @parametrize("case", DISPATCH_CASES)
    def test_twin_text(self, case):
        opts = {"triton.ks32": True, "triton.ks32_lazy": False}
        _, _, (twin,), _ = self.run_sizes(case, SIZES[:3], **opts)
        fast, generic = twin.fast.fn.src, twin.generic.fn.src
        self.assertIn("ks0_32 = ks0.to(tl.int32)\n", fast)
        self.assertIn("ks0_32 = ks0\n", generic)
        self.assertEqual(fast.replace(".to(tl.int32)\n", "\n"), generic)
        # the size arguments are int64 in both builds
        for kernel in (twin.fast, twin.generic):
            signature = kernel.triton_meta["signature"]
            self.assertEqual(signature["ks0"], "i64")

    def test_tree_default(self):
        # on for the kernels the tree emits, off for Inductor's own
        mode = "triton.schedule_tree_mode"
        tree = {"triton.schedule_tree_fusion": True, mode: "take_all"}
        ref, _, ref_twins, _ = self.run_sizes("reduction", SIZES[:3])
        self.assertEqual(ref_twins, [])
        outs, _, twins, _ = self.run_sizes("reduction", SIZES[:3], **tree)
        self.assertGreater(len(twins), 0)
        for twin in twins:
            self.assertIn("ks0_32 = ks0.to(tl.int32)\n", twin.fast.fn.src)
        for out, expect in zip(outs, ref):
            self.assertEqual(out, expect)
        off = {**tree, "triton.schedule_tree_ks32": False}
        self.assertEqual(self.run_sizes("reduction", SIZES[:3], **off)[2], [])

    def test_loop_term(self):
        ref, _, _, _ = self.run_sizes("middle", SIZES[:3])
        on = {"triton.ks32": True}
        outs, _, (twin,), _ = self.run_sizes("middle", SIZES[:3], **on)
        fast = twin.fast.fn.src
        # an address with the loop's index prints as it does without the switch
        self.assertRegex(fast, r"in_ptr\d \+ \(x0 \+ ks\d\*r0_2\), ")
        self.assertRegex(fast, r"in_ptr\d \+ \(r0_2 \+ ks\d\*x1\), ")
        # and the remainder it reads is a 64-bit difference of 32-bit quotients
        wide = "(xindex).to(tl.int64) - (xindex // ks0_32).to(tl.int64) * ks0"
        self.assertIn(f"x0_32 = (xindex % ks0_32)\n    x0 = {wide}\n", fast)
        for out, expect in zip(outs, ref):
            self.assertTrue(torch.equal(out, expect))

    def test_pointwise_remainder(self):
        ref, _, _, _ = self.run_sizes("column", SIZES[:3])
        on = {"triton.ks32": True}
        outs, _, (twin,), _ = self.run_sizes("column", SIZES[:3], **on)
        # no loop to fold into: the remainder stays one 32-bit operation
        narrow = "x0_32 = (xindex % ks0_32)\n    x0 = x0_32.to(tl.int64)\n"
        self.assertIn(narrow, twin.fast.fn.src)
        for out, expect in zip(outs, ref):
            self.assertTrue(torch.equal(out, expect))

    def test_loop_under_remainder(self):
        ref, _, _, _ = self.run_sizes("repeated", SIZES[:3])
        on = {"triton.ks32": True}
        outs, _, (twin,), _ = self.run_sizes("repeated", SIZES[:3], **on)
        fast = twin.fast.fn.src
        # the loop's index only under a remainder: the address stays 32-bit
        self.assertRegex(fast, r"in_ptr\d \+ \(ks0_32\*x0 \+ \(\(r0_1 % ks0_32\)\)\), ")
        self.assertRegex(fast, r"in_ptr\d \+ \(x0 \+ ks1_32\*\(\(r0_1 % ks0_32\)\)\), ")
        for out, expect in zip(outs, ref):
            self.assertTrue(torch.equal(out, expect))


instantiate_parametrized_tests(TestKs32)

if __name__ == "__main__":
    run_tests()
