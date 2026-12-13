# Owner(s): ["module: inductor"]
"""Half-precision internal edges (schedule_tree.precision): a tree kernel may
not hand a reader the rounded fp16 / bf16 buffer where Inductor's own kernel
forwards the fp32 value."""

import ast
import contextlib
import itertools
import os
import pathlib
import re
import types
import unittest
from unittest import mock

import sympy

import torch
import torch._inductor.config as inductor_config
import torch.nn.functional as F
from torch._dynamo.utils import counters
from torch._inductor.graph import GraphLowering
from torch._inductor.schedule_tree import fusion, policy, precision, replan
from torch._inductor.scheduler import FusedMixOrderReductions, MixOrderReduction
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU, IS_H100
from torch.utils._ordered_set import OrderedSet


class _Op:
    def __init__(self, name, reads=(), reduction=False):
        self.name, self.reduction = name, reduction
        deps = [types.SimpleNamespace(name=r) for r in reads]
        self.read_writes = types.SimpleNamespace(reads=deps)
        self.out = types.SimpleNamespace(name="buf" + name[2:], defining_op=self)
        self.out.get_name = lambda: self.out.name
        self.out.users = []
        self.ancestors = OrderedSet()

    def get_device(self):
        return torch.device("cpu")

    def get_name(self):
        return self.name

    def is_reduction(self):
        return self.reduction

    def get_nodes(self):
        return [self]

    def get_outputs(self):
        return [self.out]


class _Group:
    def __init__(self, *ops):
        self.snodes = list(ops)
        self.scheduler = None

    def get_device(self):
        return torch.device("cpu")

    def get_nodes(self):
        return self.snodes

    def get_name(self):
        return "_".join(s.get_name() for s in self.snodes)


def _mix_order(node1, node2):
    group = object.__new__(FusedMixOrderReductions)
    group.node1, group.node2 = node1, node2
    group.snodes = [*node1.get_nodes(), *node2.get_nodes()]
    return group


class _Scheduler:
    def __init__(self, *groups):
        ops = [s for g in groups for s in g.get_nodes()]
        self.name_to_node = {s.get_name(): s for s in ops}
        self.name_to_fused_node = {
            s.get_name(): g for g in groups for s in g.get_nodes()
        }
        self.name_to_buf = {s.out.name: s.out for s in ops}
        self.removed_ops = OrderedSet()
        for s in ops:
            for d in s.read_writes.reads:
                user = types.SimpleNamespace(node=s, is_weak=False, get_name=s.get_name)
                self.name_to_buf[d.name].users.append(user)


class _Graph:
    cpp_wrapper = fx_wrapper = aot_mode = False

    def __init__(self, **dtypes):
        self.dtypes = dtypes
        self.workspace_id = itertools.count()
        self.sizevars = types.SimpleNamespace(
            simplify=sympy.Integer, optimization_hint=int
        )

    def get_dtype(self, name):
        return self.dtypes[name]


def _loads(*pairs):
    return mock.patch.object(precision, "_stock_loads", lambda s, g: OrderedSet(pairs))


FORWARDED = "narrows an internal edge: buf0 (torch.bfloat16) feeds op1, forwarded at compute precision in Inductor's kernel op0_op1"


class TestEdgeProvenance(TestCase):
    """precision.feed / cut / check on mocked schedulers: no device."""

    def _pair(self, reads=("buf0",)):
        w, r = _Op("op0"), _Op("op1", reads)
        return w, r

    def test_another_kernel_reads_memory(self):
        w, r = self._pair()
        s = _Scheduler(_Group(w), _Group(r))
        self.assertEqual(precision.feed(s, "buf0", "op1"), ("memory", ""))
        # an input has no writer
        self.assertEqual(precision.feed(s, "arg0", "op1"), ("memory", ""))

    def test_same_kernel_by_its_loads(self):
        w, r = self._pair()
        s = _Scheduler(_Group(w, r))
        with _loads():
            self.assertEqual(precision.feed(s, "buf0", "op1"), ("forwarded", "op0_op1"))
        with _loads(("op1", "buf0")):
            self.assertEqual(precision.feed(s, "buf0", "op1"), ("memory", ""))
        # another reader's load says nothing about this one
        with _loads(("op2", "buf0")):
            self.assertEqual(precision.feed(s, "buf0", "op1"), ("forwarded", "op0_op1"))
        with mock.patch.object(precision, "_stock_loads", lambda s, g: None):
            self.assertEqual(precision.feed(s, "buf0", "op1"), ("unknown", "op0_op1"))

    def test_a_reader_with_two_reads_of_a_loaded_buffer_is_unknown(self):
        # one read may be the load (an indirect one) and the other forwarded
        w, r = self._pair(("buf0", "buf0"))
        s = _Scheduler(_Group(w, r))
        with _loads(("op1", "buf0")):
            self.assertEqual(precision.feed(s, "buf0", "op1"), ("unknown", "op0_op1"))
        with _loads():
            self.assertEqual(precision.feed(s, "buf0", "op1"), ("forwarded", "op0_op1"))

    def test_the_post_pass_snapshot_is_the_group(self):
        # the scheduler's group is the tree's by now; Inductor's is the snapshot
        w, r = self._pair()
        s = _Scheduler(_Group(w), _Group(r))
        stock = _Group(w, r)
        snapshot = {id(s): {"op0": stock, "op1": stock}}
        with mock.patch.dict(fusion.inductor_groups, snapshot), _loads():
            self.assertEqual(precision.feed(s, "buf0", "op1"), ("forwarded", "op0_op1"))
        # a snapshot of another scheduler at a reused id names other nodes
        stale = _Group(*self._pair())
        snapshot = {id(s): {"op0": stale, "op1": stale}}
        with mock.patch.dict(fusion.inductor_groups, snapshot):
            self.assertEqual(precision.feed(s, "buf0", "op1"), ("memory", ""))

    def test_stock_mix_order_finishes_its_columns_in_the_wrapper(self):
        row, col = _Op("op0", reduction=True), _Op("op1", reduction=True)
        epilogue = _Op("op2", ("buf1", "buf0"))
        s = _Scheduler(_mix_order(_Group(row), _Group(col, epilogue)))
        # the column sum reaches its epilogue through the wrapper's finalize
        self.assertEqual(precision.feed(s, "buf1", "op2"), ("memory", ""))
        self.assertEqual(precision.feed(s, "buf0", "op2"), ("unknown", "op0_op1_op2"))

    def test_stock_mix_order_binds_a_split_second_stage_in_the_wrapper(self):
        row, stage1 = _Op("op0", reduction=True), _Op("op1", reduction=True)
        stage2, reader = _Op("op2", ("buf1",), reduction=True), _Op("op3", ("buf2",))
        split = mock.patch.object(
            MixOrderReduction, "is_split_reduction", lambda n: n is stage1
        )
        # the second stage is a removed op: its group's kernel loads the buffer
        s = _Scheduler(_mix_order(_Group(row), _Group(stage1)), _Group(stage2, reader))
        with split:
            self.assertEqual(precision.feed(s, "buf2", "op3"), ("memory", ""))
        # outside a mix-order group the second stage's kernel forwards
        s = _Scheduler(_Group(row), _Group(stage1), _Group(stage2, reader))
        with split, _loads():
            self.assertEqual(precision.feed(s, "buf2", "op3"), ("forwarded", "op2_op3"))

    def test_cut_names_the_edge(self):
        w, r = self._pair()
        s = _Scheduler(_Group(w, r))
        with (
            V.set_graph_handler(_Graph(buf0=torch.bfloat16, buf1=torch.float32)),
            _loads(),
        ):
            self.assertEqual(precision.cut(s, ["buf0"]), FORWARDED)
            self.assertEqual(precision.cut(s, ["buf9", "buf1", "buf0"]), FORWARDED)
            # the reader inside the kernel, a weak user, a buffer that is not half
            self.assertIsNone(precision.cut(s, ["buf0"], ["op1"]))
            self.assertIsNone(precision.cut(s, ["buf1"]))
            w.out.users[0].is_weak = True
            self.assertIsNone(precision.cut(s, ["buf0"]))
            w.out.users[0].is_weak = False
            # the buffer and the forwarded value agree where casts are emulated
            # or nothing is computed wider
            with inductor_config.patch(emulate_precision_casts=True):
                self.assertIsNone(precision.cut(s, ["buf0"]))
            with inductor_config.patch({"triton.codegen_upcast_to_fp32": False}):
                self.assertIsNone(precision.cut(s, ["buf0"]))
        with V.set_graph_handler(_Graph(buf0=torch.float16)):
            with mock.patch.object(precision, "_stock_loads", lambda s, g: None):
                why = precision.cut(s, ["buf0"])
            self.assertEqual(
                why,
                "narrows an internal edge: buf0 (torch.float16) feeds op1, of unknown provenance in Inductor's kernel op0_op1",
            )
            with _loads(("op1", "buf0")):
                self.assertIsNone(precision.cut(s, ["buf0"]))

    def test_check_covers_a_renamed_finalize_and_a_reload(self):
        # stage1 (op0) is in the kernel; its finalize (op1, half) is absorbed
        # through the rename and written by the wrapper; op2 is left outside
        stage1, fin = _Op("op0", reduction=True), _Op("op1", ("buf0",), reduction=True)
        reader = _Op("op2", ("buf1",))
        s = _Scheduler(_Group(stage1), _Group(fin, reader))
        prog = types.SimpleNamespace(reloads={})
        graph = _Graph(buf0=torch.float32, buf1=torch.bfloat16, buf2=torch.float32)
        split = mock.patch.object(
            MixOrderReduction, "is_split_reduction", lambda n: False
        )
        with V.set_graph_handler(graph), split:
            with _loads():
                why = precision.check(s, [stage1], {"buf0": "buf1"}, prog)
                self.assertEqual(
                    why,
                    "narrows an internal edge: buf1 (torch.bfloat16) feeds op2, forwarded at compute precision in Inductor's kernel op1_op2",
                )
                # unrenamed, the kernel writes only the fp32 partial
                self.assertIsNone(precision.check(s, [stage1], {}, prog))
                # the reader in the kernel takes the value there
                self.assertIsNone(precision.check(s, [fin, reader], {}, prog))
                # read back from a sibling region
                prog.reloads = {"buf1": OrderedSet(["op2"])}
                why = precision.check(s, [fin, reader], {}, prog)
                self.assertEqual(
                    why,
                    "narrows an internal edge: buf1 (torch.bfloat16) is read back by op2, forwarded at compute precision in Inductor's kernel op1_op2",
                )
            # Inductor's kernel reads it back as well
            with _loads(("op2", "buf1")):
                self.assertIsNone(precision.check(s, [fin, reader], {}, prog))
                self.assertIsNone(precision.check(s, [stage1], {"buf0": "buf1"}, prog))

    def test_an_integer_edge_is_outside_the_rule(self):
        # an inferred concern, no rule: Inductor's fused reader of an int16
        # sum takes the kernel's wider accumulator (it differs from eager
        # where the sum overflows), and no tree kernel is known to fail on it
        w, r = self._pair()
        s = _Scheduler(_Group(w, r))
        with V.set_graph_handler(_Graph(buf0=torch.int16)), _loads():
            self.assertEqual(precision.feed(s, "buf0", "op1"), ("forwarded", "op0_op1"))
            self.assertIsNone(precision.cut(s, ["buf0"]))

    def test_a_precision_decline_is_the_pairs_own(self):
        # never memoized by the pair's shape (fusion._try_fuse's caller)
        self.assertTrue(
            fusion.OWN_DECLINES.search(f"unsplit: {FORWARDED}; split: no plan")
        )
        self.assertFalse(
            fusion.OWN_DECLINES.search("unsplit: registers; split: no plan")
        )


REFUSED = fusion.Decline(FORWARDED, "illegal")


@instantiate_parametrized_tests
class TestAcceptancePaths(TestCase):
    """Every path that accepts a tree kernel plans it through
    fusion.plan_kernel, where precision.check reads what lowering produced.
    With plan_kernel mocked to that refusal, each path leaves the region out
    of the refused kernel and names why. No device."""

    def setUp(self):
        super().setUp()
        self.shadows = []
        patches = [
            mock.patch.object(fusion, "plan_kernel", lambda *a, **kw: (None, REFUSED)),
            mock.patch.object(fusion, "_ineligible", lambda s, n: None),
            mock.patch.object(policy, "_ineligible", lambda s, n: None),
            mock.patch.object(replan, "_ineligible", lambda s, n: None),
            mock.patch.object(fusion, "record_shadow", self._shadow),
            mock.patch.object(policy, "record_shadow", self._shadow),
            mock.patch.object(fusion, "PARTITION_PROPOSER", None),
            inductor_config.patch({"triton.schedule_tree_arbiter": False}),
            V.set_graph_handler(_Graph()),
        ]
        for p in patches:
            p.__enter__()
            self.addCleanup(p.__exit__, None, None, None)

    def _shadow(self, make):
        rec = make()
        self.shadows.append((rec.nodes, rec.status, str(rec.why), rec.kind))

    def test_plan_kernel_makes_every_plan_and_checks_it(self):
        # the one place a kernel is lowered, emitted and made a Plan; the
        # check sits in its body under no condition, between the two
        made, body = [], []
        for path in sorted(pathlib.Path(fusion.__file__).parent.glob("*.py")):
            for fn in ast.walk(ast.parse(path.read_text())):
                if not isinstance(fn, ast.FunctionDef):
                    continue
                calls = [c.func for c in ast.walk(fn) if isinstance(c, ast.Call)]
                names = [f.id for f in calls if isinstance(f, ast.Name)]
                made += [
                    (path.name, fn.name, n) for n in names if n in ("Plan", "Emitter")
                ]
                if (path.name, fn.name) == ("fusion.py", "plan_kernel"):
                    body = [ast.unparse(stmt).split("\n")[0] for stmt in fn.body]
        where = ("fusion.py", "plan_kernel")
        self.assertEqual(sorted(made), [(*where, "Emitter"), (*where, "Plan")])
        check = body.index(
            "narrow = precision.check(scheduler, snodes, renames, emitter.p)"
        )
        self.assertEqual(body[check + 1], "if narrow is not None:")
        plan = next(i for i, line in enumerate(body) if line.startswith("plan = Plan("))
        self.assertLess(check, plan)

    @parametrize("mode", ("replace", "take_all"))
    def test_a_lone_node_falls_back_by_name(self, mode):
        op = _Op("op0")
        s = _Scheduler(_Group(op))
        frozen = mock.patch.object(fusion, "frozen_for_nodes", lambda snodes: None)
        with inductor_config.patch({"triton.schedule_tree_mode": mode}), frozen:
            self.assertFalse(fusion.codegen_node_via_tree(s, _Group(op), object()))
        self.assertEqual(self.shadows, [(["op0"], "fallback", FORWARDED, "illegal")])

    def test_a_refused_retile_keeps_inductors_tiling(self):
        # take_all: the lone node's plan with the tree's retile is refused;
        # Inductor's own tiling is planned in its place, not a fallback
        op = _Op("op0")
        s = _Scheduler(_Group(op))
        kept, asked = types.SimpleNamespace(kernel=types.SimpleNamespace(moves=[])), []

        def plan(scheduler, snodes, **kw):
            asked.append(kw.get("retile", False))
            return (None, REFUSED) if kw.get("retile") else (kept, "")

        patches = [
            mock.patch.object(fusion, "plan_kernel", plan),
            mock.patch.object(fusion, "frozen_for_nodes", lambda snodes: None),
            mock.patch.object(
                fusion, "_retile_through_digit_split", lambda s, n, names, plan: plan
            ),
            inductor_config.patch({"triton.schedule_tree_mode": "take_all"}),
        ]
        with mock.patch.object(fusion, "_emit") as emit:
            for p in patches:
                p.__enter__()
                self.addCleanup(p.__exit__, None, None, None)
            self.assertTrue(fusion.codegen_node_via_tree(s, _Group(op), object()))
        self.assertEqual(asked, [True, False])
        self.assertIs(emit.call_args.args[1], kept)
        self.assertEqual(self.shadows, [])

    def test_a_refused_lone_re_plan_leaves_the_node(self):
        op = _Op("op0", reduction=True)
        s = _Scheduler(_Group(op))
        base = types.SimpleNamespace(emitter=types.SimpleNamespace(p="base"))
        asked = []

        def plan(scheduler, snodes, **kw):
            asked.append(kw)
            return (None, REFUSED) if kw.get("recompute_reloads") else (base, "")

        passes = mock.patch.object(replan, "repeated_passes", lambda p: "reloads buf0")
        with mock.patch.object(fusion, "plan_kernel", plan), passes:
            with mock.patch.object(replan, "_emit") as emit:
                self.assertFalse(replan.replan_lone(s, _Group(op), object()))
        self.assertEqual(
            asked,
            [
                {"inductor_only": True},
                {"inductor_only": True, "recompute_reloads": True},
            ],
        )
        emit.assert_not_called()

    def test_the_final_emission_does_not_emit_a_refused_plan(self):
        node = mock.MagicMock(members=[_Op("op0")])
        node.plan.kernel.chunked_vars = None
        with mock.patch.object(fusion, "_grid_reduced_vars", lambda plan: {}):
            with mock.patch.object(fusion, "_emit") as emit:
                with self.assertRaises(AssertionError) as raised:
                    fusion.codegen_tree_node(node, object())
        self.assertIn(
            f"plan no longer valid at codegen: {FORWARDED}", str(raised.exception)
        )
        emit.assert_not_called()

    def test_a_refused_alternate_text_keeps_one_text(self):
        ns = types.SimpleNamespace
        k = ns(divisible_twin=None, args=ns(sizevars=[]), range_trees=[])
        plan = ns(frozen=None, src="first", emitter=ns(k=k), kernel=ns(members=[]))
        config = {"triton.autotune_at_compile_time": False, "deterministic": False}
        with inductor_config.patch(config):
            other = fusion._other_text(plan, 0, lambda: (None, REFUSED))
        self.assertEqual(other, (None, f"one text: {FORWARDED}"))

    def test_a_refused_sub_kernel_leaves_the_combo_kernel(self):
        pns = [_Group(_Op("op0")), _Group(_Op("op1"))]
        pns[0].scheduler = _Scheduler(*pns)
        backend = types.SimpleNamespace(kernel_type=None)
        kernel = mock.patch.object(fusion, "TreeComboKernel")
        with inductor_config.patch({"triton.schedule_tree_mode": "take_all"}), kernel:
            out = fusion.combo_via_tree(backend, pns, {}, False, False, False, False)
        self.assertIsNone(out)
        self.assertEqual(
            self.shadows,
            [(["op0", "op1"], "fallback", f"combo: op0: {FORWARDED}", "unsupported")],
        )

    def test_a_refused_mix_order_pair_stays_stock_mix_orders(self):
        # the tree's replacement of stock mix-order: the pair's split column
        # is restored and the pair is left to Inductor's own codegen
        row, col = _Op("op0", reduction=True), _Op("op1", reduction=True)
        fin, epilogue = _Op("op2", ("buf1",), reduction=True), _Op("op3", ("buf2",))
        pair = _mix_order(_Group(row), _Group(col, epilogue))
        s = _Scheduler(pair, _Group(fin))
        restored, asked = [], []

        def plan(scheduler, snodes, **kw):
            asked.append(([n.get_name() for n in snodes], kw["renames"]))
            return None, REFUSED

        def member(n):
            return types.SimpleNamespace(name=n.get_name(), reduce_vars=[])

        patches = [
            mock.patch.object(fusion, "plan_kernel", plan),
            mock.patch.object(
                MixOrderReduction, "is_split_reduction", lambda n: n is col
            ),
            mock.patch.object(
                MixOrderReduction, "get_numel_rnumel", lambda n: (64, 64)
            ),
            mock.patch.object(policy, "split_finalize", lambda c: fin),
            mock.patch.object(
                policy, "_cancel_split", lambda c: lambda: restored.append(c)
            ),
            mock.patch.object(policy.Member, "from_scheduler_node", member),
            mock.patch.object(policy, "split_chunk", lambda rows, device: 16),
        ]
        mode = inductor_config.patch({"triton.schedule_tree_mode": "take_all"})
        with mock.patch.object(policy, "_emit") as emit, mode:
            for p in patches:
                p.__enter__()
                self.addCleanup(p.__exit__, None, None, None)
            self.assertFalse(policy.codegen_mix_order(s, pair, object()))
        emit.assert_not_called()
        self.assertEqual(asked, [(["op0", "op1"], {"buf1": "buf2"})])
        self.assertEqual(restored, [col])
        self.assertEqual(len(s.removed_ops), 0)
        self.assertEqual(
            self.shadows,
            [(["op0", "op1"], "fallback", f"mix-order: {FORWARDED}", "unsupported")],
        )

    def test_a_refused_node_form_undoes_its_re_split(self):
        # the take path then plans the wrapper form through plan_kernel too
        row, col = _Op("op0", reduction=True), _Op("op1", reduction=True)
        fin = _Op("op2", ("buf1",), reduction=True)
        s = _Scheduler(_Group(row), _Group(col), _Group(fin))
        cand = fusion.Candidate("grid_reduce", ("op1",), ("l0",), ({"op1": []}, 16))
        dim = types.SimpleNamespace(extent=64)
        rz = mock.MagicMock()
        rz.real.grid = [types.SimpleNamespace(chunk=16, dim=dim)]
        undone, asked = [], []

        def plan(scheduler, snodes, **kw):
            asked.append(kw["renames"])
            return None, REFUSED

        def member(n, window=False):
            return types.SimpleNamespace(name=n.get_name(), reduce_vars=[])

        patches = [
            mock.patch.object(fusion, "plan_kernel", plan),
            mock.patch.object(
                fusion,
                "resplit_lowering_pair",
                lambda c, f, parts: lambda: undone.append((c, f, parts)),
            ),
            mock.patch.object(fusion.Member, "from_scheduler_node", member),
            mock.patch.object(
                fusion, "realize_or_decline", lambda s, n, c: (mock.MagicMock(), "")
            ),
            mock.patch.object(fusion, "cost"),
        ]
        for p in patches:
            p.__enter__()
            self.addCleanup(p.__exit__, None, None, None)
        renames = {"buf1": "buf2", "buf9": "buf10"}
        plan, why, _ = fusion._take_node_form(
            s, [row, col], cand, rz, [], renames, {col: fin}, gate=False
        )
        self.assertIsNone(plan)
        self.assertEqual(why, f"node form: {FORWARDED}")
        # the node form's own plan binds no finalize of its columns
        self.assertEqual(asked, [{"buf9": "buf10"}])
        self.assertEqual(undone, [(col, fin, 4)])

    def test_a_precision_decline_is_not_memoized_by_the_pairs_shape(self):
        a, b = _Group(_Op("op0")), _Group(_Op("op1"))
        s = _Scheduler(a, b)
        cache = {}

        def declined(why):
            def _try_fuse(scheduler, a, b, cache, *rest):
                cache["last_why"] = why

            return mock.patch.object(fusion, "_try_fuse", _try_fuse)

        patches = [
            mock.patch.object(fusion, "_dep_bytes", lambda n: ({}, {})),
            mock.patch.object(fusion.cost, "saving_bound", lambda *a: (1.0, 0.0)),
            mock.patch.object(fusion.cost, "device_constants", lambda d: None),
            mock.patch.object(fusion, "_pair_key", lambda *a: "shape"),
        ]
        for p in patches:
            p.__enter__()
            self.addCleanup(p.__exit__, None, None, None)
        with declined(f"unsplit: {FORWARDED}; split: no plan"):
            self.assertIsNone(fusion.try_fuse(s, a, b, cache))
        self.assertEqual(cache["declined"], {})
        with declined("unsplit: registers; split: no plan"):
            self.assertIsNone(fusion.try_fuse(s, a, b, cache))
        self.assertEqual(list(cache["declined"]), ["shape"])


# the planner's probe seam: every candidate is taken at its first priced
# form, the lanes spelling first
SEAM = {"ST_FUSION_DECISION_BYPASS": "1", "ST_FUSION_DECISION_PREFER": "lanes"}
TREE = {
    "triton.schedule_tree_fusion": True,
    "triton.schedule_tree_strict": True,
    "triton.schedule_tree_shadow_log": True,
}
HALVES = (torch.float16, torch.bfloat16)


def _terms(M, C, dtype):
    # column sums of a few thousand: far from a half value's grid points
    g = torch.Generator(device=GPU_TYPE).manual_seed(1234)
    sign = torch.randint(0, 2, (M, C), device=GPU_TYPE, generator=g) * 2 - 1
    x = (torch.rand(M, C, device=GPU_TYPE, generator=g) * 1.5 + 0.5) * sign
    w = torch.rand(C, device=GPU_TYPE, generator=g) * 1.5 + 0.5
    return x.to(dtype), w


# Inductor splits the half column reduction and fuses its second stage (op2)
# with the fp32 reader (op3), which takes the fp32 accumulator
def _col_sum(x, w):
    s = (x.float() * w).to(x.dtype).sum(0)
    return x.float().sum(1), s, s.float() * w + 1.0


def _col_mean(x, w):
    s = (x.float() * w).to(x.dtype).mean(0)
    return x.float().sum(1), s, s.float() * w + 1.0


def _col_sum_cat(x, w):
    # the sum is a cat input: its buffer is a view of the cat's
    s = (x.float() * w).to(x.dtype).sum(0)
    both = torch.cat([s, s.float().mul(2.0).to(x.dtype)])
    return x.float().sum(1), both, s.float() * w + 1.0


# the half row (op0) is realized and read by its sum (op1) and by the output
# (op2): forwarded in a persistent kernel, read back after a looped one's loop
def _row(x, t, s, dt=torch.bfloat16):
    idx = torch.arange(x.shape[1], device=x.device)
    sd = s.to(dt)
    v = torch.where(idx[None, :] == t[:, None], -1.0, 0.0).to(dt) * sd[:, None]
    v = v - (1e-7 * sd)[:, None]
    return ((v - torch.exp(x.float() - 3.0) * v.sum(1, keepdim=True)).to(dt),)


def _row_sum(y):
    return (y.sum(1),)


def _sin_cos(a, b):
    return a.sin(), b.cos()


def _row_terms(T, C):
    g = torch.Generator(device=GPU_TYPE).manual_seed(0)
    x = torch.randn(T, C, device=GPU_TYPE, generator=g).to(torch.bfloat16)
    t = torch.randint(0, C, (T,), device=GPU_TYPE, generator=g)
    return x, t, torch.rand(T, device=GPU_TYPE, generator=g) + 0.5


ROW_OFF = {"realize_opcount_threshold": 10}
TAKE_ALL = {"triton.schedule_tree_mode": "take_all"}
ROW = {**TAKE_ALL, **ROW_OFF}
ROW_NODES = ["op0", "op1", "op2", "op3"]
# realization's probe seam: the kernel's form, whatever Inductor's is
LOOPED = {"ST_FORCE_FORM": "looped"}


def kernel_names(codes):
    return [name for src in codes for name in re.findall(r"def (triton_\w+)\(", src)]


def _attempts(real, took, unsplit_only):
    """Test-side wrapper of fuse_candidates: records what each attempt
    returned. `unsplit_only` declines the as-is attempt planned ahead of the
    first unsplit attempt (the call that carries a floor)."""

    def attempts(*a, **kw):
        kind = "unsplit" if "floor" in kw else "as_is"
        asked = any(k == "unsplit" for k, _ in took)
        if unsplit_only and kind == "as_is" and not asked:
            return None, "as-is attempt declined by the test"
        plan, why = real(*a, **kw)
        took.append((kind, plan is not None))
        return plan, why

    return attempts


def _refusal(buf, dtype, reader, kernel, verb="feeds"):
    return f"narrows an internal edge: {buf} ({dtype}) {verb} {reader}, forwarded at compute precision in Inductor's kernel {kernel}"


@unittest.skipUnless(HAS_GPU and IS_H100, "the forms are the H100's")
@instantiate_parametrized_tests
class TestInternalEdge(TestCase):
    def _run(self, fn, args, env=None, rule=True, dynamic=None, off=None, **cfg):
        """Planner off, then on: the outputs and the generated code of each,
        the planner's legality records, how precision.feed answered and the
        shadow records. `rule=False` mocks the rule away (a control)."""
        torch._dynamo.reset()
        with inductor_config.patch(
            {"triton.schedule_tree_fusion": False, **(off or {})}
        ):
            ref, ref_codes = run_and_get_code(torch.compile(fn, dynamic=dynamic), *args)
        torch._dynamo.reset()
        fusion.shadow_log.clear()
        recs, feeds, kinds = [], OrderedSet(), OrderedSet()
        real_feed, real_fuse = precision.feed, fusion.fuse_candidates

        def feed(scheduler, buf, reader):
            how = real_feed(scheduler, buf, reader)
            feeds.add((buf, reader, how[0]))
            return how

        def fuse(*a, **kw):
            plan, why = real_fuse(*a, **kw)
            if plan is None and precision.REASON in str(why):
                kinds.add(fusion.kind_of(why))
            return plan, why

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.dict(os.environ, env or {}))
            stack.enter_context(
                mock.patch.object(
                    fusion, "_write_record", lambda r, suffix="": recs.append(r)
                )
            )
            stack.enter_context(mock.patch.object(precision, "feed", feed))
            stack.enter_context(mock.patch.object(fusion, "fuse_candidates", fuse))
            if not rule:
                stack.enter_context(
                    mock.patch.object(precision, "enabled", lambda: False)
                )
            stack.enter_context(inductor_config.patch({**TREE, **cfg}))
            cfn = torch.compile(fn, dynamic=dynamic)
            out, codes = run_and_get_code(cfn, *args)
        refused = [
            (r["why"], r.get("at")) for r in recs if r.get("disposition") == "legality"
        ]
        shadow = [(r.status, r.nodes) for r in fusion.shadow_log]
        return types.SimpleNamespace(
            fn=cfn,
            ref=ref,
            out=out,
            ref_src="\n".join(ref_codes),
            src="\n".join(codes),
            refused=refused,
            feeds=list(feeds),
            kinds=list(kinds),
            shadow=shadow,
        )

    def _reader(self, r, w):
        """The reader's distance from planner-off, the benchmark check's
        fp32 tolerance at its size, and how far the reader of the rounded
        sum is (the input's control)."""
        tol = 4e-5 * float(r.ref[2].abs().max())
        err = float((r.out[2].double() - r.ref[2].double()).abs().max())
        narrowed = r.ref[1][: w.numel()].float() * w + 1.0
        gap = float((narrowed.double() - r.ref[2].double()).abs().max())
        return err, tol, gap

    def setUp(self):
        super().setUp()
        patch = inductor_config.patch(force_disable_caches=True)
        patch.__enter__()
        self.addCleanup(patch.__exit__, None, None, None)

    @parametrize("dtype", HALVES)
    @parametrize("M,form", [(4096, "per"), (65536, "red")])
    def test_a_cut_edge_is_refused(self, dtype, M, form):
        x, w = _terms(M, 64, dtype)
        r = self._run(_col_sum, (x, w), SEAM)
        # Inductor's second-stage kernel, persistent or looped, holds the reader
        self.assertIn(f"def triton_{form}_fused__to_copy_add_mul_sum_1(", r.ref_src)
        self.assertEqual(r.feeds, [("buf2", "op3", "forwarded")])
        # every form that finishes the sum in the wrapper, ahead of the seam
        why = _refusal("buf2", dtype, "op3", "op2_op3")
        self.assertGreater(len(r.refused), 0)
        self.assertEqual(set(r.refused), {(why, "select")})
        # the tree still takes the region: the split partial as it is, the
        # second stage and its reader in the kernel
        self.assertEqual(r.shadow, [("tree_fused", ["op0", "op1", "op2", "op3"])])
        self.assertNotIn("buf2 = workspace", r.src)
        err, tol, gap = self._reader(r, w)
        self.assertLessEqual(err, tol)
        self.assertGreater(gap, 2 * tol)

    @parametrize("view", (False, True))
    def test_the_wrapper_finish_is_the_cut(self, view):
        fn = _col_sum_cat if view else _col_sum
        x, w = _terms(4096, 64, torch.bfloat16)
        # control, the rule mocked away: the wrapper finishes the sum and
        # rounds it (`.to`, or a view's `copy_`), and the reader, now a
        # kernel of its own, loads the rounded buffer
        r = self._run(fn, (x, w), SEAM, rule=False)
        self.assertEqual(r.refused, [])
        self.assertEqual(r.shadow, [("tree_fused", ["op0", "op1"])])
        lines = [line.strip() for line in r.src.splitlines() if "workspace_0[" in line]
        total = "workspace_0[0 * (4096) * (64) : (0 + 1) * (4096) * (64)].view(4096, 64).sum(dim=0).view([64])"
        finish = "buf2.copy_({})" if view else "buf2 = {}.to(torch.bfloat16)"
        spelled = finish.format(total)
        self.assertEqual(lines, [spelled])
        err, tol, _ = self._reader(r, w)
        self.assertGreater(err, 10 * tol)
        # the rule: no wrapper finish of the sum, the reader fed in the kernel
        r = self._run(fn, (x, w), SEAM)
        # the fp32 row sum is still the wrapper's to finish; the half sum is not
        lines = [line.strip() for line in r.src.splitlines() if "workspace_0[" in line]
        self.assertEqual([line[:4] for line in lines], ["buf0"])
        self.assertIn(("buf2", "op3", "forwarded"), r.feeds)
        self.assertGreater(len(r.refused), 0)
        err, tol, _ = self._reader(r, w)
        self.assertLessEqual(err, tol)

    def test_a_reader_in_another_kernel_is_not_protected(self):
        # the cat's copy of the sum is a kernel of its own in Inductor
        x, w = _terms(65536, 64, torch.bfloat16)
        r = self._run(_col_sum_cat, (x, w), SEAM)
        self.assertIn(("buf2", "op4", "memory"), r.feeds)
        why = _refusal("buf2", torch.bfloat16, "op3", "op2_op3_op5")
        self.assertEqual(set(r.refused), {(why, "select")})

    @parametrize("dtype", HALVES)
    def test_a_mean_has_no_half_edge_to_cut(self, dtype):
        # the lowering sums a half mean in fp32 and divides: the absorbed
        # second stage writes fp32 and the half value is the division's
        x, w = _terms(65536, 64, dtype)
        r = self._run(_col_mean, (x, w), SEAM)
        self.assertEqual(r.refused, [])
        self.assertEqual(r.feeds, [])
        self.assertEqual(r.shadow, [("tree_fused", ["op0", "op1"])])
        err, tol, _ = self._reader(r, w)
        self.assertLessEqual(err, tol)

    def test_a_sibling_reload_is_refused(self):
        args = _row_terms(8192, 512)
        # control, the rule mocked away: the looped form of the kernel
        # Inductor emits persistent stores the row and reads it back
        r = self._run(_row, args, LOOPED, rule=False, off=ROW_OFF, **ROW)
        self.assertIn("def triton_per_fused", r.ref_src)
        self.assertIn("def triton_red_fused", r.src)
        self.assertIn("debug_barrier", r.src)
        self.assertEqual(r.shadow, [("tree", ROW_NODES)])
        tol = 4e-5 * float(r.ref[0].abs().max())
        self.assertGreater(
            float((r.out[0].double() - r.ref[0].double()).abs().max()), 10 * tol
        )
        # the rule: the plan is refused where it is lowered, and with the one
        # form the seam leaves the node is Inductor's own
        r = self._run(_row, args, LOOPED, off=ROW_OFF, **ROW)
        why = _refusal(
            "buf0", torch.bfloat16, "op2", "op0_op1_op2_op3", "is read back by"
        )
        self.assertEqual(r.feeds, [("buf0", "op2", "forwarded")])
        self.assertEqual(set(r.refused), {(why, "plan")})
        self.assertEqual(r.shadow, [("fallback", ROW_NODES)])
        self.assertEqual(fusion.shadow_log[0].why, why)
        self.assertNotIn("def triton_red_fused", r.src)
        self.assertEqual(r.out[0], r.ref[0])

    def test_a_row_inductor_reads_back_is_not_protected(self):
        # Inductor's own kernel is looped here: its reader loads the row
        args = _row_terms(1024, 32000)
        r = self._run(_row, args, off=ROW_OFF, **ROW)
        self.assertIn("def triton_red_fused", r.ref_src)
        self.assertEqual(r.feeds, [("buf0", "op2", "memory")])
        self.assertEqual(r.refused, [])
        self.assertEqual(r.shadow, [("tree", ROW_NODES)])
        self.assertIn("debug_barrier", r.src)
        self.assertEqual(r.out[0], r.ref[0])
        # asking Inductor's kernel changes no text: the rule mocked away
        # (nothing asked, no body built) emits the same source
        control = self._run(_row, args, rule=False, off=ROW_OFF, **ROW)
        # two comment lines differ between two compiles
        texts = [re.sub("# (AOT ID|kernel path): .*", "", t.src) for t in (control, r)]
        self.assertEqual(texts[0], texts[1])

    @parametrize("mode", ("replace", "take_all"))
    def test_stock_mix_orders_edge_is_already_rounded(self, mode):
        # the safe control: stock mix-order finishes the sum in the wrapper
        # and its reader is a kernel of its own, so the tree's replacement of
        # the pair, finished the same way, narrows nothing
        x, w = _terms(32768, 768, torch.bfloat16)
        r = self._run(_col_sum, (x, w), **{"triton.schedule_tree_mode": mode})
        finish = "buf2 = workspace_0[0 * (2048) * (768) : (0 + 1) * (2048) * (768)].view(2048, 768).sum(dim=0).view([768]).to(torch.bfloat16)"
        for src in (r.ref_src, r.src):
            self.assertEqual(
                [line.strip() for line in src.splitlines() if "workspace_0[" in line],
                [finish],
            )
        self.assertEqual(r.feeds, [("buf2", "op3", "memory")])
        self.assertEqual(r.refused, [])
        self.assertEqual(r.shadow, [("tree", ["op0", "op1"]), ("tree", ["op3"])])
        err, tol, gap = self._reader(r, w)
        self.assertEqual(err, 0.0)
        # Inductor's reader already sees the rounded sum
        self.assertLessEqual(gap, tol)

    @parametrize("attempt", ("unsplit", "as_is"))
    def test_the_node_form_keeps_the_second_stage_with_its_reader(self, attempt):
        # no seam in the product: the unsplit attempt's forms that finish the
        # sum in the wrapper are refused and it takes the pair in node form,
        # the second stage and its reader Inductor's kernel. The pair reaches
        # that where its as-is attempt declines; at its own price the as-is
        # attempt takes, lowering's split kept, and what the refusals leave
        # of the unsplit attempt saves less
        x, w = _terms(32768, 768, torch.bfloat16)
        unmixed = {"triton.mix_order_reduction": False}
        took = []
        wrapper = _attempts(fusion.fuse_candidates, took, attempt == "unsplit")
        with mock.patch.object(fusion, "fuse_candidates", wrapper):
            r = self._run(_col_sum, (x, w), off=unmixed, **unmixed)
        if attempt == "as_is":
            self.assertEqual(took, [("as_is", True), ("unsplit", False)])
        else:
            self.assertIn(("unsplit", True), took)
            self.assertNotIn(("as_is", True), took)
        self.assertIn(("buf2", "op3", "forwarded"), r.feeds)
        why = _refusal("buf2", torch.bfloat16, "op3", "op2_op3")
        self.assertGreater(len(r.refused), 0)
        self.assertEqual(set(r.refused), {(why, "select")})
        self.assertEqual(r.shadow, [("tree_fused", ["op0", "op1"])])
        self.assertIn("def triton_red_fused__to_copy_add_mul_sum_1(", r.src)
        self.assertNotIn("buf2 = workspace", r.src)
        err, tol, gap = self._reader(r, w)
        self.assertLessEqual(err, tol)
        self.assertGreater(gap, 2 * tol)

    def test_dynamic_shapes(self):
        x, w = _terms(65536, 64, torch.bfloat16)
        guards, codegen, feed = [], GraphLowering.codegen, precision.feed

        def capture(self_, *a, **kw):
            res = codegen(self_, *a, **kw)
            guards.append(sorted(str(g.expr) for g in self_.sizevars.shape_env.guards))
            return res

        def guarded(scheduler, buf, reader):
            sv = V.graph.sizevars
            sv.evaluate_expr(sympy.Ge(next(iter(sv.shape_env.var_to_val)), 12345))
            return feed(scheduler, buf, reader)

        with mock.patch.object(GraphLowering, "codegen", capture):
            r = self._run(_col_sum, (x, w), SEAM, dynamic=True)
            # the rule adds no guard (planner off, then on) and one graph
            # serves other sizes; a guard planted in the rule's read shows
            graphs = counters["stats"]["unique_graphs"]
            for M, C in ((4099, 64), (1000, 48)):
                r.fn(*_terms(M, C, torch.bfloat16))
            self.assertEqual(counters["stats"]["unique_graphs"], graphs)
            with mock.patch.object(precision, "feed", guarded):
                self._run(_col_sum, (x, w), SEAM, dynamic=True)
        self.assertEqual(guards[0], guards[1])
        self.assertNotEqual(guards[1], guards[3])
        self.assertEqual(r.feeds, [("buf2", "op3", "forwarded")])
        why = _refusal("buf2", torch.bfloat16, "op3", "op2_op3")
        self.assertGreater(len(r.refused), 0)
        self.assertEqual(set(r.refused), {(why, "select")})
        # no form of the pair reached the price: the rule's decline, not the price's
        self.assertEqual(r.kinds, ["illegal"])
        self.assertNotIn("buf2 = workspace", r.src)
        err, tol, gap = self._reader(r, w)
        self.assertLessEqual(err, tol)
        self.assertGreater(gap, 2 * tol)


MOCKED = f"{precision.REASON}: a mocked verdict"
BYPASS = {"ST_FUSION_DECISION_BYPASS": "1"}
TWO_TEXTS = {**TAKE_ALL, "triton.schedule_tree_multi_text": "on"}
UNMIXED = {"triton.mix_order_reduction": False}


def _row_fp32(x, t, s):
    return _row(x, t, s, torch.float32)


def _layer_norm(x, w, b):
    m = x.mean((-1, -2)).float()
    return F.layer_norm(m, (48,), w, b, 1e-6).to(torch.bfloat16)


@unittest.skipUnless(HAS_GPU and IS_H100, "the forms are the H100's")
@instantiate_parametrized_tests
class TestAcceptancePathsOnDevice(TestCase):
    """The real paths, compile only: precision.check answers a mocked refusal
    while one path runs (its `nth` plan there; with `after`, every plan from
    the path's first call on) and nothing else is mocked. Each path leaves
    the region out of the refused kernel, under a record that names why."""

    def setUp(self):
        super().setUp()
        patch = inductor_config.patch(force_disable_caches=True)
        patch.__enter__()
        self.addCleanup(patch.__exit__, None, None, None)

    def _path(
        self,
        fn,
        args,
        path,
        env=None,
        nth=None,
        after=False,
        off=None,
        raises=None,
        **cfg,
    ):
        module, name = path
        real = getattr(module, name)
        depth, plans, entered = [0], [0], []
        returned, fired, recs = [], [], []
        torch._dynamo.reset()
        with inductor_config.patch(
            {"triton.schedule_tree_fusion": False, **(off or {})}
        ):
            ref, ref_codes = run_and_get_code(torch.compile(fn), *args)
        torch._dynamo.reset()
        counters.clear()
        fusion.shadow_log.clear()

        def spy(*a, **kw):
            depth[0] += 1
            plans[0] = 0
            entered.append(name)
            try:
                out = real(*a, **kw)
            finally:
                depth[0] -= 1
            returned.append(out)
            return out

        def check(scheduler, snodes, renames, prog):
            plans[0] += depth[0] > 0
            inside = depth[0] > 0 and nth in (None, plans[0])
            if not inside and not (after and entered):
                return None
            fired.append("inside" if depth[0] else "after")
            return MOCKED

        out, codes = None, []
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.dict(os.environ, env or {}))
            stack.enter_context(
                mock.patch.object(
                    fusion, "_write_record", lambda r, suffix="": recs.append(r)
                )
            )
            stack.enter_context(mock.patch.object(module, name, spy))
            stack.enter_context(mock.patch.object(precision, "check", check))
            stack.enter_context(inductor_config.patch({**TREE, **cfg}))
            if raises is None:
                out, codes = run_and_get_code(torch.compile(fn), *args)
            else:
                with self.assertRaisesRegex(Exception, raises):
                    torch.compile(fn)(*args)
        by = {}
        for r in recs:
            by.setdefault(r.get("disposition"), []).append(
                (r["name"], r["why"], r.get("at"))
            )
        return types.SimpleNamespace(
            ref=ref,
            out=out,
            ref_kernels=kernel_names(ref_codes),
            kernels=kernel_names(codes),
            src="\n".join(codes),
            returned=returned,
            fired=fired,
            refused=by.get("legality", []),
            texts=by.get("texts", []),
            shadow=[(r.status, r.nodes, str(r.why)) for r in fusion.shadow_log],
        )

    @parametrize("mode", ("replace", "take_all"))
    def test_a_lone_node_stays_inductors(self, mode):
        y = torch.randn(4096, 512, device=GPU_TYPE)
        lone = (fusion, "codegen_node_via_tree")
        r = self._path(_row_sum, (y,), lone, **{"triton.schedule_tree_mode": mode})
        self.assertEqual(r.returned, [False])
        # take_all plans its retile, then Inductor's own tiling
        asked = 2 if mode == "take_all" else 1
        self.assertEqual(r.refused, [("op0", MOCKED, "plan")] * asked)
        self.assertEqual(r.shadow, [("fallback", ["op0"], MOCKED)])
        self.assertEqual(r.kernels, r.ref_kernels)
        self.assertEqual(r.out, r.ref)

    @parametrize("nth", (2, 3))
    def test_a_lone_re_plan_stays_inductors(self, nth):
        # the recompute's plan (2), then its codegen emission (3)
        cfg = {"triton.schedule_tree_lone_replan": True, **ROW_OFF}
        args = _row_terms(1024, 32000)
        path = (replan, "replan_lone")
        r = self._path(_row_fp32, args, path, nth=nth, off=ROW_OFF, **cfg)
        self.assertEqual(r.returned, [False])
        self.assertEqual(r.refused, [("op0", MOCKED, "plan")])
        self.assertEqual(counters["inductor"]["schedule_tree_lone_candidate"], 1)
        self.assertEqual(counters["inductor"]["schedule_tree_lone_recompute"], 0)
        # Inductor's own kernel: the row is stored and read back
        self.assertIn("debug_barrier", r.src)
        self.assertEqual(r.kernels, r.ref_kernels)
        self.assertEqual(r.out, r.ref)

    def test_the_final_emission_raises(self):
        # a fused node's members are merged and its planning text is not a
        # codegen text: no form is left to emit, so the compile fails by name
        x, w = _terms(32768, 768, torch.bfloat16)
        why = f"plan no longer valid at codegen: {MOCKED}"
        final = (fusion, "codegen_tree_node")
        r = self._path(_col_sum, (x, w), final, off=UNMIXED, raises=why, **UNMIXED)
        self.assertEqual(r.fired, ["inside"])
        self.assertEqual(r.refused[-1], ("op0", MOCKED, "plan"))

    def test_an_alternate_text_keeps_the_first(self):
        # the multi-text probe seam: every form the slot offers (the flipped
        # form, then the runners-up) is refused, the node keeps the text that
        # passed and the record says why of each
        torch.manual_seed(0)
        x = torch.randn(64, 48, 3, 3, device=GPU_TYPE, dtype=torch.bfloat16)
        x = x.to(memory_format=torch.channels_last)
        args = (x, torch.randn(48, device=GPU_TYPE), torch.randn(48, device=GPU_TYPE))
        path = (fusion, "_other_text")
        r = self._path(_layer_norm, args, path, BYPASS, **TWO_TEXTS)
        self.assertGreater(len(r.returned), 0)
        self.assertEqual(set(r.returned), {(None, f"one text: {MOCKED}")})
        self.assertEqual(r.refused, [("op0", MOCKED, "plan")] * len(r.returned))
        heads = ["one text: "] + ["runner-up: "] * (len(r.returned) - 1)
        why = "; ".join(head + MOCKED for head in heads)
        self.assertIn(("op0", why, None), r.texts)
        self.assertEqual([status for status, _, _ in r.shadow], ["tree_fused"])
        self.assertEqual(len(r.kernels), 1)
        self.assertEqual(r.out, r.ref)

    def test_a_combo_kernel_stays_inductors(self):
        a, b = torch.randn(2048, device=GPU_TYPE), torch.randn(4096, device=GPU_TYPE)
        combo = {
            "combo_kernels": True,
            "benchmark_combo_kernel": False,
            "combo_kernels_autotune": 2,
        }
        path = (fusion, "combo_via_tree")
        r = self._path(_sin_cos, (a, b), path, off=combo, **combo, **TAKE_ALL)
        self.assertEqual(r.returned, [None])
        self.assertEqual(r.refused, [("op0", MOCKED, "plan")])
        why = f"combo: op0: {MOCKED}"
        self.assertEqual(r.shadow, [("fallback", ["op0", "op1"], why)])
        self.assertEqual(r.kernels, r.ref_kernels)
        self.assertEqual(r.out, r.ref)

    def test_stock_mix_order_stays_inductors(self):
        x, w = _terms(32768, 768, torch.float32)
        path = (policy, "codegen_mix_order")
        r = self._path(_col_sum, (x, w), path, **TAKE_ALL)
        self.assertEqual(r.returned, [False])
        self.assertEqual(r.refused, [("op0", MOCKED, "plan")])
        why = f"mix-order: {MOCKED}"
        self.assertEqual(r.shadow[0], ("fallback", ["op0", "op1"], why))
        self.assertEqual(r.kernels, r.ref_kernels)
        self.assertEqual(r.out, r.ref)

    @parametrize("attempt", ("unsplit", "as_is"))
    def test_the_wrapper_form_after_a_node_form_is_checked(self, attempt):
        # the node form is refused, then the wrapper form the take path
        # plans in its place: the pair stays unfused. Both are forms of the
        # unsplit attempt, which the pair reaches where its as-is attempt
        # declines; at its own price the as-is attempt is taken (planned
        # first: the mocked verdict answers only once the node form's path
        # is entered, and it is not) and neither form is asked
        x, w = _terms(32768, 768, torch.float32)
        path = (fusion, "_take_node_form")
        took = []
        wrapper = _attempts(fusion.fuse_candidates, took, attempt == "unsplit")
        with mock.patch.object(fusion, "fuse_candidates", wrapper):
            kw = dict(after=True, off=UNMIXED, **UNMIXED)
            r = self._path(_col_sum, (x, w), path, **kw)
        if attempt == "as_is":
            self.assertEqual(took, [("as_is", True), ("unsplit", False)])
            self.assertEqual((r.returned, r.fired), ([], []))
            self.assertEqual([status for status, _, _ in r.shadow], ["tree_fused"])
            # another order of fp32 adds than Inductor's kernels: _reader's
            # tolerance at each output's size
            for out, ref in zip(r.out, r.ref):
                err = float((out.double() - ref.double()).abs().max())
                self.assertLessEqual(err, 4e-5 * float(ref.abs().max()))
            return
        self.assertGreater(len(r.returned), 0)
        for plan, why, _ in r.returned:
            self.assertIsNone(plan)
            self.assertEqual(str(why), f"node form: {MOCKED}")
        self.assertEqual(r.fired[:2], ["inside", "after"])
        self.assertEqual(set(r.refused), {("op0", MOCKED, "plan")})
        self.assertEqual(len(r.refused), len(r.fired))
        self.assertEqual(r.shadow, [])
        self.assertEqual(r.kernels, r.ref_kernels)
        self.assertEqual(r.out, r.ref)


if __name__ == "__main__":
    run_tests()
