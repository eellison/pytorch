# Owner(s): ["module: inductor"]
"""The LoopIR interpreter's facts on hand-built Programs (plan 3w): the
expectations are computed by hand from the IR's meaning, not by the
interpreter's formulas, so the two cannot agree on one bug."""

import ast
import contextlib
import importlib
import math
import os
import re
import types
from unittest import mock

import sympy

import torch
from torch._inductor import config
from torch._inductor.schedule_tree import interpret as I
from torch._inductor.schedule_tree.loopir import (
    Dim,
    Fold,
    GridDim,
    Index,
    Load,
    Loop,
    Mask,
    Masked,
    Op,
    Param,
    Program,
    Reduce,
    Splat,
    Store,
    Value,
)
from torch._inductor.virtualized import V
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import ModularIndexing


def _value(prog, dtype, dims):
    return Value(prog.tick(), dtype, tuple(dims))


class TestScheduleTreeInterpret(TestCase):
    def test_even_odd_loads_request_every_sector_once_each(self):
        # Q1's pack: two loads at 2i and 2i + 1 of a bf16 buffer of 2048
        # elements over x[1024] (block 128, 8 programs). Each executes 1024
        # lanes and touches 1024 distinct elements; under a layout with the
        # 32 lanes along x each instruction spans 32 x 2 x 2 B = 128 B, 4
        # sectors for 64 B requested: requested sectors twice the unique
        # ones per load, and the pair together requests 256 sectors for the
        # buffer's 128.
        x = Dim("x", 1024)
        prog = Program("k", [x], grid=[GridDim(x)])
        ix = Index("x0", x)
        prog.indices = [ix]
        a = Param("A", "in", torch.bfloat16, [2048])
        b = Param("B", "out", torch.float32, [1024])
        v0, v1 = _value(prog, torch.bfloat16, [x]), _value(prog, torch.bfloat16, [x])
        s = _value(prog, torch.float32, [x])
        prog.body = [
            Load(a, 2 * ix.sym, None, 0.0, v0),
            Load(a, 2 * ix.sym + 1, None, 0.0, v1),
            Op("add", (v0, v1), {}, s),
            Store(b, ix.sym, s, None),
        ]
        exe = I.Execution(
            blocks={"x": 128}, axes=["x"], extents={"x": 1024}, programs=8
        )
        facts = I.interpret(prog, exe, numels={"A": 2048, "B": 1024})
        loads = [f for f in facts.accesses if f.kind == "load"]
        self.assertEqual([f.executions for f in loads], [1024, 1024])
        self.assertEqual([f.unique for f in loads], [1024, 1024])
        self.assertEqual([f.provenance for f in loads], ["exact", "exact"])
        self.assertEqual([f.bytes for f in loads], [2048, 2048])
        lay = I.contiguity_first_layout(prog, exe, loads[0])
        # a stride-2 address: no contiguous axis, no vector, 32 lanes along x
        self.assertEqual((lay.size_per_thread, lay.threads_per_warp), ([1], [32]))
        per, instructions = I.requested_sectors(prog, exe, loads[0], lay)
        self.assertEqual(
            (per, instructions), (4.0, 4)
        )  # 128 lanes: 4 warps, 4 sectors each
        total = I.total_requested_sectors(prog, exe, facts)
        self.assertEqual(
            total["A"], 2 * 4 * 4 * 8
        )  # two loads x 4 instr x 4 sectors x 8 programs
        self.assertEqual(sum(f.unique_bytes for f in loads) // I.SECTOR, 128)
        store = next(f for f in facts.accesses if f.kind == "store")
        self.assertEqual(
            (store.executions, store.unique, store.bytes), (1024, 1024, 4096)
        )
        self.assertEqual(
            total["B"], 4 * 4 * 8
        )  # 32 lanes x 4 B = 128 B = 4 sectors an instruction

    def test_gather_runs_per_lane_whatever_the_allocation(self):
        # A[index[i]]: the address holds no index symbol of x, only the
        # indirect one bound to a value over x; it executes once per lane and
        # its distinct addresses are the data's: unknown, bounded by the
        # lanes, and the allocation's size changes nothing but the bound.
        x = Dim("x", 1024)
        prog = Program("k", [x], grid=[GridDim(x)])
        ix = Index("x0", x)
        prog.indices = [ix]
        idx = _value(prog, torch.int64, [x])
        ind = sympy.Symbol("indirect0", integer=True)
        prog.indirect = {ind: idx}
        a = Param("A", "in", torch.float32, [1 << 30])
        v = _value(prog, torch.float32, [x])
        prog.body = [Load(a, ind, None, 0.0, v)]
        exe = I.Execution(
            blocks={"x": 256}, axes=["x"], extents={"x": 1024}, programs=4
        )
        for numel in (1 << 20, 1 << 30):
            f = I.interpret(prog, exe, numels={"A": numel}).accesses[0]
            self.assertEqual((f.dims, f.lanes, f.executions), (["x"], 256, 1024))
            self.assertEqual((f.unique, f.provenance), (1024, "unknown"))

    def test_loop_trips_steps_repeats_and_live_words(self):
        # a row kernel: x[128] one row per program (a scalar grid dim, no
        # tensor axis), r[500] looped in blocks of 64 (the one tensor axis).
        # The row load A[500 x + r] executes 64000 elements, 64000 distinct;
        # the per-row scalar S[x] inside the loop executes once per trip
        # (8 trips) per row: 1024 times for 128 distinct. The loop: 8 trips,
        # a 256-byte step, one carry. Issue: 64 + 1 + 64 + 64 a trip, x8,
        # plus the store of the carry. Live words at the multiply: the carry (64), the
        # row tile (64), the scalar (1) and the product (64): 193.
        x, r = Dim("x", 128), Dim("r", 500)
        prog = Program("k", [x, r], grid=[GridDim(x)])
        ix, ir = Index("x0", x), Index("r0", r)
        prog.indices = [ix, ir]
        a = Param("A", "in", torch.float32, [128, 500])
        sc = Param("S", "in", torch.float32, [128])
        b = Param("B", "out", torch.float32, [128])
        init = _value(prog, torch.float32, [r])
        acc = _value(prog, torch.float32, [r])
        v = _value(prog, torch.float32, [r])
        s = _value(prog, torch.float32, [])
        m = _value(prog, torch.float32, [r])
        acc2 = _value(prog, torch.float32, [r])
        res = _value(prog, torch.float32, [r])
        body = [
            Load(a, 500 * ix.sym + ir.sym, None, 0.0, v),
            Load(sc, ix.sym, None, 0.0, s),
            Op("mul", (v, s), {}, m),
            Fold("sum", acc, m, acc2),
        ]
        prog.body = [
            Loop(r, [acc], [init], body, [acc2], [res]),
            Store(b, ix.sym, res, None),
        ]
        exe = I.Execution(
            blocks={"x": 1, "r": 64},
            axes=["r"],
            extents={"x": 128, "r": 500},
            programs=128,
        )
        facts = I.interpret(prog, exe, numels={"A": 64000, "S": 128, "B": 128})
        row, scalar = facts.accesses[0], facts.accesses[1]
        self.assertEqual(
            (row.executions, row.unique, row.provenance), (64000, 64000, "exact")
        )
        self.assertEqual((row.lanes, row.trips), (64, 8))
        self.assertEqual(
            (scalar.executions, scalar.unique, scalar.lanes), (1024, 128, 1)
        )
        self.assertEqual(
            (
                facts.loops[0].dim,
                facts.loops[0].trips,
                facts.loops[0].step_bytes,
                facts.loops[0].carries,
            ),
            ("r", 8, 256 + 4, 1),
        )
        # the store writes the 64-lane carry: 64 lanes issued, not one
        self.assertEqual(facts.issue, (64 + 1 + 64 + 64) * 8 + 64)
        self.assertEqual(facts.live_words, 193)

    def test_floor_div_index_of_a_chunked_row_tile(self):
        # T6's node form spells a row's address with Inductor's FloorDiv:
        # 768 * (x // 16) + r for 16 rows a program (x the chunk slot digit),
        # over x[32768] in programs of 16 rows and r[768] in blocks of 64.
        # One program's load covers its 16 rows x 768 columns, 49152
        # elements, distinct; the kernel's 32768 x 768, exact.
        # Inductor wraps a term in Identity to keep it from simplifying; a
        # sympy printer writes it as the matrix I (amax_sum_bf7830302e6d)
        from torch.utils._sympy.functions import FloorDiv, Identity

        x, r = Dim("x", 32768), Dim("r", 768)
        prog = Program("k", [x, r], grid=[GridDim(x, 16)])
        ix, ir = Index("x0", x), Index("r0", r)
        prog.indices = [ix, ir]
        a = Param("A", "in", torch.float32, [32768, 768])
        v = _value(prog, torch.float32, [x, r])
        prog.body = [
            Load(
                a,
                768 * FloorDiv(ix.sym, 16) * 16 + 768 * Identity(ix.sym % 16) + ir.sym,
                None,
                0.0,
                v,
            )
        ]
        exe = I.Execution(
            blocks={"x": 16, "r": 64},
            axes=["x", "r"],
            extents={"x": 32768, "r": 768},
            programs=2048,
            chunks={"x": 16},
        )
        facts = I.interpret(prog, exe, numels={"A": 32768 * 768})
        f = facts.accesses[0]
        self.assertEqual((f.lanes, f.executions), (16 * 64, 32768 * 768))
        self.assertEqual(f.provenance, "bound")  # 25M addresses: beyond the enumeration
        lay = I.contiguity_first_layout(prog, exe, f)
        self.assertEqual((lay.size_per_thread, lay.threads_per_warp), ([1, 4], [2, 16]))
        per, instructions = I.requested_sectors(prog, exe, f, lay)
        # 16 lanes x 4 fp32 contiguous along r (256 B, 8 sectors) on each of
        # 2 rows: 16 sectors for 512 B, no amplification; the tile's 1024
        # lanes are 8 such instructions a trip, and r's 768 in blocks of 64
        # is the range tree's own loop of 12 trips (no Loop statement)
        self.assertEqual((per, instructions), (16.0, 8 * 12))

    def test_inductor_shaped_reduction_loops_implicitly(self):
        # Inductor's own column sum (T6's side): x[768] grid in blocks of 64,
        # r[32768] a reduce dim in blocks of 8 with no Loop statement (the
        # range tree's loop is the kernel's); the load A[768 r + x] executes
        # the whole matrix once, and a program issues its 64 x 8 tile 4096
        # times: with 16 lanes x 4 fp32 along x per instruction (and 2 rows),
        # 4 instructions a trip (512 lanes over 128 a warp), 16384 a program,
        # 16 sectors each.
        x, r = Dim("x", 768), Dim("r", 32768)
        prog = Program("k", [x, r], grid=[GridDim(x)])
        ix, ir = Index("x0", x), Index("r0", r)
        prog.indices = [ix, ir]
        a = Param("A", "in", torch.float32, [32768, 768])
        v = _value(prog, torch.float32, [x, r])
        prog.body = [Load(a, 768 * ir.sym + ix.sym, None, 0.0, v)]
        exe = I.Execution(
            blocks={"x": 64, "r": 8},
            axes=["x", "r"],
            extents={"x": 768, "r": 32768},
            programs=12,
        )
        facts = I.interpret(prog, exe, numels={"A": 32768 * 768})
        f = facts.accesses[0]
        self.assertEqual((f.lanes, f.trips, f.executions), (512, 4096, 32768 * 768))
        self.assertEqual([(lp.dim, lp.trips) for lp in facts.loops], [("r", 4096)])
        lay = I.contiguity_first_layout(prog, exe, f)
        per, instructions = I.requested_sectors(prog, exe, f, lay)
        self.assertEqual((per, instructions), (16.0, 4 * 4096))
        self.assertEqual(
            I.total_requested_sectors(prog, exe, facts)["A"] * 32, 32768 * 768 * 4
        )

    def test_sum_depth_counts_steps_then_the_fold(self):
        # a row sum, r[500] looped in blocks of 64: a lane adds once a trip
        # (8), then the 64 lanes fold in 6 levels: 14. In blocks of 4: 125
        # trips and 2 levels. The accumulator of a bf16 row is fp32; an
        # integer sum does not round and has no depth.
        def row_sum(src):
            x, r = Dim("x", 128), Dim("r", 500)
            prog = Program("k", [x, r], grid=[GridDim(x)])
            ix, ir = Index("x0", x), Index("r0", r)
            prog.indices = [ix, ir]
            a = Param("A", "in", src, [128, 500])
            b = Param("B", "out", src, [128])
            acc_dtype = torch.float32 if src == torch.bfloat16 else src
            init, acc, acc2, res = (_value(prog, acc_dtype, [r]) for _ in range(4))
            v, out = _value(prog, src, [r]), _value(prog, src, [])
            load = Load(a, 500 * ix.sym + ir.sym, None, 0.0, v)
            body = [load, Fold("sum", acc, v, acc2)]
            prog.body = [
                Loop(r, [acc], [init], body, [acc2], [res]),
                Reduce("sum", res, [r], out),
                Store(b, ix.sym, out, None),
            ]
            return prog

        def exe(block):
            return I.Execution({"x": 1, "r": block}, ["r"], {"x": 128, "r": 500}, 128)

        self.assertEqual(I.sum_depth(row_sum(torch.float32), exe(64)), {"float32": 14})
        self.assertEqual(I.sum_depth(row_sum(torch.float32), exe(4)), {"float32": 127})
        self.assertEqual(I.sum_depth(row_sum(torch.bfloat16), exe(64)), {"float32": 14})
        self.assertEqual(I.sum_depth(row_sum(torch.int64), exe(64)), {})

    def test_sum_depth_of_a_per_step_reduce_and_an_implicit_loop(self):
        # the scalar-carry form: each step folds its 64 lanes (6 levels) and
        # adds the result to one carry, 8 trips: 6 + 8, not 8 x 7
        x, r = Dim("x", 128), Dim("r", 500)
        prog = Program("k", [x, r], grid=[GridDim(x)])
        ix, ir = Index("x0", x), Index("r0", r)
        prog.indices = [ix, ir]
        a = Param("A", "in", torch.float32, [128, 500])
        b = Param("B", "out", torch.float32, [128])
        v = _value(prog, torch.float32, [r])
        init, acc, step, acc2, res = (_value(prog, torch.float32, []) for _ in range(5))
        body = [
            Load(a, 500 * ix.sym + ir.sym, None, 0.0, v),
            Reduce("sum", v, [r], step),
            Fold("sum", acc, step, acc2),
        ]
        loop = Loop(r, [acc], [init], body, [acc2], [res])
        prog.body = [loop, Store(b, ix.sym, res, None)]
        exe = I.Execution({"x": 1, "r": 64}, ["r"], {"x": 128, "r": 500}, 128)
        self.assertEqual(I.sum_depth(prog, exe), {"float32": 14})
        summary = I.summary(prog, exe, {"A": 64000, "B": 128})
        self.assertEqual(summary["sum_depth"], {"float32": 14})
        # Inductor's own column sum, no Loop statement: r[32768] in blocks of
        # 8 is 4096 additions a lane and 3 levels; the whole column in one
        # tile is 15 levels and no step
        x, r = Dim("x", 768), Dim("r", 32768)
        prog = Program("k", [x, r], grid=[GridDim(x)])
        ix, ir = Index("x0", x), Index("r0", r)
        prog.indices = [ix, ir]
        a = Param("A", "in", torch.float32, [32768, 768])
        b = Param("B", "out", torch.float32, [768])
        v, out = _value(prog, torch.float32, [x, r]), _value(prog, torch.float32, [x])
        prog.body = [
            Load(a, 768 * ir.sym + ix.sym, None, 0.0, v),
            Reduce("sum", v, [r], out),
            Store(b, ix.sym, out, None),
        ]
        ext = {"x": 768, "r": 32768}
        looped = I.Execution({"x": 64, "r": 8}, ["x", "r"], ext, 12)
        tile = I.Execution({"x": 1, "r": 32768}, ["x", "r"], ext, 768)
        self.assertEqual(I.sum_depth(prog, looped), {"float32": 4099})
        self.assertEqual(I.sum_depth(prog, tile), {"float32": 15})

    def test_dead_statements_do_not_issue(self):
        # a load and an op whose only consumer is a store the emission drops
        # (Q_nvfp4_block's dead full-tile encode) issue nothing; the live
        # chain (load, op, store) does: 3 statements x 256 lanes
        from torch.utils._ordered_set import OrderedSet

        x = Dim("x", 1024)
        prog = Program("k", [x], grid=[GridDim(x)])
        ix = Index("x0", x)
        prog.indices = [ix]
        a = Param("A", "in", torch.float32, [1024])
        b = Param("B", "out", torch.float32, [1024])
        dead = Param("D", "out", torch.float32, [1024])
        v, w = _value(prog, torch.float32, [x]), _value(prog, torch.float32, [x])
        v2, w2 = _value(prog, torch.float32, [x]), _value(prog, torch.float32, [x])
        prog.body = [
            Load(a, ix.sym, None, 0.0, v),
            Op("exp", (v,), {}, w),
            Store(b, ix.sym, w, None),
            Load(a, 2 * ix.sym, None, 0.0, v2),
            Op("sin", (v2,), {}, w2),
            Store(dead, ix.sym, w2, None),
        ]
        exe = I.Execution(
            blocks={"x": 256}, axes=["x"], extents={"x": 1024}, programs=4
        )
        facts = I.interpret(prog, exe, numels={"A": 1024, "B": 1024, "D": 1024})
        self.assertEqual(facts.issue, 6 * 256)
        exe.removed = OrderedSet(["D"])
        facts = I.interpret(prog, exe, numels={"A": 1024, "B": 1024, "D": 1024})
        self.assertEqual(facts.issue, 3 * 256)
        self.assertEqual([f.buf for f in facts.accesses], ["A", "B", "A"])

    def test_workspace_store_roots_the_live_chain(self):
        # a grid-reduce partial is stored to the workspace, not to a kernel
        # output: the chain feeding it is live (the finalize reads it after
        # the kernel) even when the emitted outputs are given
        from torch._inductor.schedule_tree.loopir import live_statements
        from torch.utils._ordered_set import OrderedSet

        x = Dim("x", 1024)
        prog = Program("k", [x], grid=[GridDim(x)])
        ix = Index("x0", x)
        prog.indices = [ix]
        a = Param("A", "in", torch.float32, [1024])
        ws = Param("P_partial", "workspace", torch.float32, [1024])
        v, w = _value(prog, torch.float32, [x]), _value(prog, torch.float32, [x])
        prog.body = [
            Load(a, ix.sym, None, 0.0, v),
            Op("exp", (v,), {}, w),
            Store(ws, ix.sym, w, None),
        ]
        self.assertEqual(len(live_statements(prog, OrderedSet())), 3)
        self.assertEqual(len(live_statements(prog, OrderedSet(["other"]))), 3)


class TestScheduleTreeInterpretCheck(TestCase):
    """The interpreter against the small-domain checker (interpret_check:
    the IR executed lane by lane, nothing shared): executions, distinct
    elements and sectors per warp instruction must agree on shapes the
    checker can enumerate."""

    def _agree(self, prog, exe, numels, indirect=None, tol=0.0):
        from torch._inductor.schedule_tree import interpret_check as C

        facts = I.interpret(prog, exe, numels)
        layouts = {}

        def layout_for(st):
            key = (st.buf.name, st.loc)
            if key not in layouts:
                acc = next(
                    f
                    for f in facts.accesses
                    if f.buf == st.buf.name and f.index == st.index
                )
                layouts[key] = I.contiguity_first_layout(prog, exe, acc)
            return layouts[key]

        touched = C.run(prog, exe, layout_for, indirect)
        for acc in facts.accesses:
            t = next(
                (
                    t
                    for (buf, kind, _), t in touched.items()
                    if buf == acc.buf and kind == acc.kind
                ),
                None,
            )
            self.assertIsNotNone(t, acc.buf)
            # under a data-dependent predicate the interpreter counts every
            # lane: a bound on the lanes the predicate lets through
            predicated = any("predicate" in n for n in acc.notes)
            (self.assertGreaterEqual if predicated else self.assertEqual)(
                acc.executions, t.executions, (acc.buf, "executions")
            )
            if acc.provenance == "exact":
                self.assertEqual(acc.unique, t.unique, (acc.buf, "unique"))
            else:
                self.assertGreaterEqual(acc.unique, t.unique, (acc.buf, "bound"))
            lay = I.contiguity_first_layout(prog, exe, acc)
            per, instructions = I.requested_sectors(prog, exe, acc, lay)
            # the interpreter's figure is a full warp instruction's; a tail
            # instruction (lanes past the extent) requests fewer sectors
            tail = any(n % exe.blocks.get(d, n) for d, n in exe.extents.items())
            gathered = I._gathered(prog, acc.index)  # a sector a lane: a bound
            bound = tail or predicated or gathered
            (self.assertGreaterEqual if bound else self.assertEqual)(
                per, t.sectors(), (acc.buf, "sectors per instruction")
            )
            self.assertEqual(
                instructions * exe.programs,
                len(t.per_instruction),
                (acc.buf, "instructions"),
            )
        return facts, touched

    def test_even_odd_pair_agrees(self):
        x = Dim("x", 256)
        prog = Program("k", [x], grid=[GridDim(x)])
        ix = Index("x0", x)
        prog.indices = [ix]
        a = Param("A", "in", torch.bfloat16, [512])
        b = Param("B", "out", torch.float32, [256])
        v0, v1, s = (
            _value(prog, torch.bfloat16, [x]),
            _value(prog, torch.bfloat16, [x]),
            _value(prog, torch.float32, [x]),
        )
        prog.body = [
            Load(a, 2 * ix.sym, None, 0.0, v0),
            Load(a, 2 * ix.sym + 1, None, 0.0, v1),
            Op("add", (v0, v1), {}, s),
            Store(b, ix.sym, s, None),
        ]
        exe = I.Execution(blocks={"x": 64}, axes=["x"], extents={"x": 256}, programs=4)
        self._agree(prog, exe, {"A": 512, "B": 256})

    def test_tail_agrees(self):
        # an extent not a multiple of its block: the last program's lanes
        # past the extent touch nothing
        x = Dim("x", 200)
        prog = Program("k", [x], grid=[GridDim(x)])
        ix = Index("x0", x)
        prog.indices = [ix]
        a = Param("A", "in", torch.float32, [200])
        b = Param("B", "out", torch.float32, [200])
        v = _value(prog, torch.float32, [x])
        prog.body = [Load(a, ix.sym, None, 0.0, v), Store(b, ix.sym, v, None)]
        exe = I.Execution(blocks={"x": 64}, axes=["x"], extents={"x": 200}, programs=4)
        facts, touched = self._agree(prog, exe, {"A": 200, "B": 200})
        self.assertEqual(facts.accesses[0].executions, 200)

    def test_implicit_loop_and_floor_div_agree(self):
        from torch.utils._sympy.functions import FloorDiv, Identity

        x, r = Dim("x", 32), Dim("r", 48)
        prog = Program("k", [x, r], grid=[GridDim(x, 8)])
        ix, ir = Index("x0", x), Index("r0", r)
        prog.indices = [ix, ir]
        a = Param("A", "in", torch.float32, [32 * 48])
        v = _value(prog, torch.float32, [x, r])
        prog.body = [
            Load(
                a,
                48 * FloorDiv(ix.sym, 8) * 8 + 48 * Identity(ix.sym % 8) + ir.sym,
                None,
                0.0,
                v,
            )
        ]
        exe = I.Execution(
            blocks={"x": 8, "r": 16},
            axes=["x", "r"],
            extents={"x": 32, "r": 48},
            programs=4,
            chunks={"x": 8},
        )
        self._agree(prog, exe, {"A": 32 * 48})

    def test_constant_offsets_agree(self):
        # A[16 x] and A[16 x + 8]: two strided loads whose constant offsets
        # keep them disjoint; one sector per lane for each
        x = Dim("x", 128)
        prog = Program("k", [x], grid=[GridDim(x)])
        ix = Index("x0", x)
        prog.indices = [ix]
        a = Param("A", "in", torch.float32, [2048])
        v0, v1 = _value(prog, torch.float32, [x]), _value(prog, torch.float32, [x])
        prog.body = [
            Load(a, 16 * ix.sym, None, 0.0, v0),
            Load(a, 16 * ix.sym + 8, None, 0.0, v1),
        ]
        exe = I.Execution(blocks={"x": 32}, axes=["x"], extents={"x": 128}, programs=4)
        facts, touched = self._agree(prog, exe, {"A": 2048})
        t0, t1 = touched.values()
        self.assertEqual(len(set(t0.addresses) | set(t1.addresses)), 256)
        self.assertEqual([a.unique for a in facts.accesses], [128, 128])
        self.assertEqual(t0.sectors(), 32.0)

    def test_masked_predicate_agrees(self):
        # a load under ops.masked's predicate x < 100: the checker runs the
        # predicate and sees 100 lanes touch memory; the interpreter counts
        # all 128 and says so
        x = Dim("x", 128)
        prog = Program("k", [x], grid=[GridDim(x)])
        ix = Index("x0", x)
        prog.indices = [ix]
        a = Param("A", "in", torch.float32, [128])
        i, c = _value(prog, torch.int32, [x]), _value(prog, torch.int32, [])
        p, v = _value(prog, torch.bool, [x]), _value(prog, torch.float32, [x])
        prog.body = [
            Op("index_expr", (ix.sym, torch.int32), {}, i),
            Op("constant", (100, torch.int32), {}, c),
            Op("lt", (i, c), {}, p),
            Masked(p, [Load(a, ix.sym, None, 0.0, v)], v),
        ]
        exe = I.Execution(blocks={"x": 32}, axes=["x"], extents={"x": 128}, programs=4)
        facts, touched = self._agree(prog, exe, {"A": 128})
        t = next(iter(touched.values()))
        self.assertEqual((t.executions, t.unique), (100, 100))
        self.assertEqual(
            (facts.accesses[0].executions, facts.accesses[0].provenance),
            (128, "unknown"),
        )

    def test_a_load_spelled_twice_agrees(self):
        # the same address loaded by two statements: two accesses, each
        # executed and each requesting its sectors
        x = Dim("x", 256)
        prog = Program("k", [x], grid=[GridDim(x)])
        ix = Index("x0", x)
        prog.indices = [ix]
        a = Param("A", "in", torch.float32, [256])
        b = Param("B", "out", torch.float32, [256])
        v0, v1, s = (_value(prog, torch.float32, [x]) for _ in range(3))
        prog.body = [
            Load(a, ix.sym, None, 0.0, v0),
            Load(a, ix.sym, None, 0.0, v1),
            Op("add", (v0, v1), {}, s),
            Store(b, ix.sym, s, None),
        ]
        exe = I.Execution(blocks={"x": 64}, axes=["x"], extents={"x": 256}, programs=4)
        facts, touched = self._agree(prog, exe, {"A": 256, "B": 256})
        self.assertEqual([t.executions for t in touched.values()], [256, 256, 256])
        self.assertEqual(len(touched), 3)

    def test_replicated_reads_agree(self):
        # a weight W[r] read by every row program: 128 x 64 executions of
        # 64 distinct elements, and the interpreter knows it exactly
        x, r = Dim("x", 128), Dim("r", 64)
        prog = Program("k", [x, r], grid=[GridDim(x)])
        ix, ir = Index("x0", x), Index("r0", r)
        prog.indices = [ix, ir]
        w = Param("W", "in", torch.float32, [64])
        a = Param("A", "in", torch.float32, [128, 64])
        b = Param("B", "out", torch.float32, [128, 64])
        wv, av, m = (_value(prog, torch.float32, [r]) for _ in range(3))
        prog.body = [
            Load(w, ir.sym, None, 0.0, wv),
            Load(a, 64 * ix.sym + ir.sym, None, 0.0, av),
            Op("mul", (wv, av), {}, m),
            Store(b, 64 * ix.sym + ir.sym, m, None),
        ]
        exe = I.Execution(
            blocks={"x": 1, "r": 64},
            axes=["r"],
            extents={"x": 128, "r": 64},
            programs=128,
        )
        facts, touched = self._agree(prog, exe, {"W": 64, "A": 8192, "B": 8192})
        w_facts = facts.accesses[0]
        self.assertEqual(
            (w_facts.executions, w_facts.unique, w_facts.provenance),
            (8192, 64, "exact"),
        )

    def test_broadcast_store_writes_every_lane_of_the_tile(self):
        # a per-program value stored across a tile axis (storebcast: the
        # emitter keeps every tree the address spans active, Triton
        # broadcasts the value): B[x] = c over x blocks of 128 is written by
        # every lane, 8 programs x 128 = 1024 executions of 1024 addresses,
        # and the checker agrees; the value's dims alone would say 8
        x = Dim("x", 1024)
        prog = Program("k", [x], grid=[GridDim(x)])
        ix = Index("x0", x)
        prog.indices = [ix]
        a = Param("A", "in", torch.float32, [1024])
        b = Param("B", "out", torch.float32, [1024])
        v, m = _value(prog, torch.float32, [x]), _value(prog, torch.float32, [])
        prog.body = [
            Load(a, ix.sym, None, 0.0, v),
            Reduce("max", v, [x], m),
            Store(b, ix.sym, m, None),
        ]
        exe = I.Execution(
            blocks={"x": 128}, axes=["x"], extents={"x": 1024}, programs=8
        )
        facts, touched = self._agree(prog, exe, {"A": 1024, "B": 1024})
        store = next(t for t in touched.values() if t.kind == "store")
        self.assertEqual((store.executions, store.unique), (1024, 1024))
        part = facts.accesses[1]
        self.assertEqual(
            (part.executions, part.unique, part.lanes, part.provenance),
            (1024, 1024, 128, "exact"),
        )

    def test_workspace_scalar_store_spans_its_address(self):
        # the exemption Astra's round 2 caught: a workspace partial whose
        # value is a per-program scalar stored at P[r + 256 (x // 16)] is
        # emitted r-wide (the address walks r; the slot x // 16 is uniform):
        # 4 programs x 4 trips x 64 = 1024 executions, not 16
        from torch.utils._sympy.functions import FloorDiv

        x, r = Dim("x", 64), Dim("r", 256)
        prog = Program("k", [x, r], grid=[GridDim(x, 16)])
        ix, ir = Index("x0", x), Index("r0", r)
        prog.indices = [ix, ir]
        a = Param("A", "in", torch.float32, [64, 256])
        p = Param("P", "workspace", torch.float32, [4, 256])
        v, m = _value(prog, torch.float32, [x, r]), _value(prog, torch.float32, [])
        body = [
            Load(a, 256 * ix.sym + ir.sym, None, 0.0, v),
            Reduce("max", v, [x, r], m),
            Store(p, ir.sym + 256 * FloorDiv(ix.sym, 16), m, None),
        ]
        prog.body = [Loop(r, [], [], body, [], [])]
        exe = I.Execution(
            blocks={"x": 16, "r": 64},
            axes=["x", "r"],
            extents={"x": 64, "r": 256},
            programs=4,
            chunks={"x": 16},
        )
        facts, touched = self._agree(prog, exe, {"A": 64 * 256, "P": 1024})
        store = next(t for t in touched.values() if t.kind == "store")
        self.assertEqual((store.executions, store.unique), (1024, 1024))
        part = facts.accesses[1]
        self.assertEqual((part.executions, part.lanes), (1024, 64))

    def test_uniform_slot_is_not_a_zero_substitution(self):
        from torch.utils._sympy.functions import FloorDiv

        x = Dim("x", 64)
        prog = Program("k", [x], grid=[GridDim(x, 16)])
        ix = Index("x0", x)
        prog.indices = [ix]
        exe = I.Execution(
            blocks={"x": 16},
            axes=["x"],
            extents={"x": 64},
            programs=4,
            chunks={"x": 16},
        )
        self.assertTrue(I._uniform_slot(prog, 256 * FloorDiv(ix.sym, 16), "x", exe))
        self.assertFalse(I._uniform_slot(prog, ix.sym * FloorDiv(ix.sym, 16), "x", exe))
        self.assertFalse(I._uniform_slot(prog, ix.sym + FloorDiv(ix.sym, 16), "x", exe))

    def test_gathered_store_writes_the_gathers_lanes(self):
        # B[g[x, r]] = v[x]: the address holds no index symbol of r, only
        # the gathered value over (x, r); the emitter keeps every tree the
        # address spans active, so the store writes x * r lanes a program:
        # 8 programs x 512 = 4096 executions (the value's dims said 32)
        x, r = Dim("x", 256), Dim("r", 16)
        prog = Program("k", [x, r], grid=[GridDim(x)])
        ix, ir = Index("x0", x), Index("r0", r)
        prog.indices = [ix, ir]
        idx = _value(prog, torch.int64, [x, r])
        ind = sympy.Symbol("indirect0", integer=True)
        prog.indirect = {ind: idx}
        a = Param("A", "in", torch.float32, [256])
        b = Param("B", "out", torch.float32, [4096])
        v = _value(prog, torch.float32, [x])
        prog.body = [Load(a, ix.sym, None, 0.0, v), Store(b, ind, v, None)]
        exe = I.Execution(
            blocks={"x": 32, "r": 16},
            axes=["x", "r"],
            extents={"x": 256, "r": 16},
            programs=8,
        )
        facts, touched = self._agree(
            prog,
            exe,
            {"A": 256, "B": 4096},
            indirect={ind: lambda at: 16 * at["x"] + at["r"]},
        )
        store = next(t for t in touched.values() if t.kind == "store")
        self.assertEqual(store.executions, 4096)
        st = facts.accesses[1]
        self.assertEqual((st.executions, st.lanes), (4096, 512))

    def test_inout_slot_store_keeps_its_lanes(self):
        # B[x // 16] += c on an in-out buffer: the emitter rewrites a chunk
        # slot to the program id only for a partial (workspace / out); an
        # in-out store keeps the slot's pointer across the tile, 64 lanes a
        # program, 4 programs x 64 = 256 executions of 4 addresses
        from torch.utils._sympy.functions import FloorDiv

        x = Dim("x", 256)
        prog = Program("k", [x], grid=[GridDim(x, 64)])
        ix = Index("x0", x)
        prog.indices = [ix]
        b = Param("B", "inout", torch.float32, [4])
        c = _value(prog, torch.float32, [])
        prog.body = [Store(b, FloorDiv(ix.sym, 64), c, None, mode="atomic_add")]
        exe = I.Execution(
            blocks={"x": 64},
            axes=["x"],
            extents={"x": 256},
            programs=4,
            chunks={"x": 64},
        )
        facts, touched = self._agree(prog, exe, {"B": 4})
        store = next(t for t in touched.values() if t.kind == "store")
        self.assertEqual((store.executions, store.unique), (256, 4))
        self.assertEqual(
            (facts.accesses[0].executions, facts.accesses[0].lanes), (256, 64)
        )

    def test_constant_address_store_takes_the_masks_lanes(self):
        # B[0] = c under the lanes' mask over x: the emitter broadcasts the
        # value to the mask's shape (a constant pointer takes the value's
        # shape joined with the mask's): 64 lanes, one address
        x = Dim("x", 64)
        prog = Program("k", [x], grid=[GridDim(x)])
        ix = Index("x0", x)
        prog.indices = [ix]
        b = Param("B", "out", torch.float32, [1])
        c, m = _value(prog, torch.float32, []), _value(prog, torch.bool, [x])
        prog.body = [Mask(x, m), Store(b, sympy.Integer(0), c, m)]
        exe = I.Execution(blocks={"x": 64}, axes=["x"], extents={"x": 64}, programs=1)
        facts, touched = self._agree(prog, exe, {"B": 1})
        store = next(t for t in touched.values() if t.kind == "store")
        self.assertEqual((store.executions, store.unique), (64, 1))
        self.assertEqual(facts.accesses[0].lanes, 64)

    def test_slot_with_a_gather_is_no_uniform_slot(self):
        # B[1024 (x // 32) + g[x, r]] = c on an out buffer: the chunk slot is
        # present, but the gathered value spans x, so the store is not the
        # partial's one row per program; it writes x * r lanes a program:
        # 2 programs x 1024 = 2048 executions of 2048 addresses
        from torch.utils._sympy.functions import FloorDiv

        x, r = Dim("x", 64), Dim("r", 32)
        prog = Program("k", [x, r], grid=[GridDim(x, 32)])
        ix, ir = Index("x0", x), Index("r0", r)
        prog.indices = [ix, ir]
        idx = _value(prog, torch.int64, [x, r])
        ind = sympy.Symbol("indirect0", integer=True)
        prog.indirect = {ind: idx}
        b = Param("B", "out", torch.float32, [2, 1024])
        c = _value(prog, torch.float32, [])
        prog.body = [Store(b, 1024 * FloorDiv(ix.sym, 32) + ind, c, None)]
        exe = I.Execution(
            blocks={"x": 32, "r": 32},
            axes=["x", "r"],
            extents={"x": 64, "r": 32},
            programs=2,
            chunks={"x": 32},
        )
        facts, touched = self._agree(
            prog,
            exe,
            {"B": 2048},
            indirect={ind: lambda at: 32 * (at["x"] % 32) + at["r"]},
        )
        store = next(t for t in touched.values() if t.kind == "store")
        self.assertEqual(store.executions, 2048)
        self.assertEqual(
            (facts.accesses[0].executions, facts.accesses[0].lanes), (2048, 1024)
        )
        self.assertFalse(I._uniform_slot(prog, prog.body[0].index, "x", exe))

    def test_slot_beside_a_second_digit_of_the_dim_is_no_uniform_slot(self):
        # two indices on x (lo = x % 32, whole = x): B[1024 (whole // 32) +
        # 32 lo + r] = c on an out buffer carries the slot, but the other
        # digit of x still walks the tile, so the store is x * r lanes a
        # program: 2 programs x 1024 = 2048 executions of 2048 addresses
        from torch.utils._sympy.functions import FloorDiv

        x, r = Dim("x", 64), Dim("r", 32)
        prog = Program("k", [x, r], grid=[GridDim(x, 32)])
        lo, whole, ir = Index("lo", x, 1, 32), Index("whole", x), Index("r0", r)
        prog.indices = [lo, whole, ir]
        b = Param("B", "out", torch.float32, [2, 1024])
        c = _value(prog, torch.float32, [])
        prog.body = [
            Store(b, 1024 * FloorDiv(whole.sym, 32) + 32 * lo.sym + ir.sym, c, None)
        ]
        exe = I.Execution(
            blocks={"x": 32, "r": 32},
            axes=["x", "r"],
            extents={"x": 64, "r": 32},
            programs=2,
            chunks={"x": 32},
        )
        facts, touched = self._agree(prog, exe, {"B": 2048})
        store = next(t for t in touched.values() if t.kind == "store")
        self.assertEqual((store.executions, store.unique), (2048, 2048))
        self.assertEqual(
            (facts.accesses[0].executions, facts.accesses[0].lanes), (2048, 1024)
        )
        self.assertFalse(I._uniform_slot(prog, prog.body[0].index, "x", exe))

    def test_partial_store_of_a_chunked_grid_agrees(self):
        # Q_ln_fp8's column partial: the program's 16-row chunk is the tile's
        # x, r is looped in blocks of 64, and the x-reduced [r] value is
        # stored at P[r + 256 (x // 16)], a program-uniform slot. The store
        # moves 64 lanes a trip (the value's dims), not the tile's 16 x 64:
        # 4 programs x 4 trips x 64 = 1024 executions of 1024 addresses
        from torch.utils._sympy.functions import FloorDiv

        x, r = Dim("x", 64), Dim("r", 256)
        prog = Program("k", [x, r], grid=[GridDim(x, 16)])
        ix, ir = Index("x0", x), Index("r0", r)
        prog.indices = [ix, ir]
        a = Param("A", "in", torch.float32, [64, 256])
        p = Param("P", "workspace", torch.float32, [4, 256])
        v, m = _value(prog, torch.float32, [x, r]), _value(prog, torch.float32, [r])
        body = [
            Load(a, 256 * ix.sym + ir.sym, None, 0.0, v),
            Reduce("max", v, [x], m),
            Store(p, ir.sym + 256 * FloorDiv(ix.sym, 16), m, None),
        ]
        prog.body = [Loop(r, [], [], body, [], [])]
        exe = I.Execution(
            blocks={"x": 16, "r": 64},
            axes=["x", "r"],
            extents={"x": 64, "r": 256},
            programs=4,
            chunks={"x": 16},
        )
        facts, touched = self._agree(prog, exe, {"A": 64 * 256, "P": 1024})
        store = next(t for t in touched.values() if t.kind == "store")
        self.assertEqual(
            (store.executions, store.unique, store.sectors()), (1024, 1024, 8.0)
        )
        load, part = facts.accesses
        self.assertEqual(
            (load.executions, load.unique, load.lanes), (16384, 16384, 1024)
        )
        self.assertEqual(
            (part.executions, part.unique, part.lanes, part.provenance),
            (1024, 1024, 64, "exact"),
        )

    def test_mixed_dtypes_agree(self):
        # an fp32 row and an int64 row of the same lanes: 16-byte vectors
        # seat 32 threads at 2 elements each for both, 8 and 16 sectors an
        # instruction
        x = Dim("x", 256)
        prog = Program("k", [x], grid=[GridDim(x)])
        ix = Index("x0", x)
        prog.indices = [ix]
        a = Param("A", "in", torch.float32, [256])
        j = Param("J", "in", torch.int64, [256])
        va, vj = _value(prog, torch.float32, [x]), _value(prog, torch.int64, [x])
        prog.body = [Load(a, ix.sym, None, 0.0, va), Load(j, ix.sym, None, 0, vj)]
        exe = I.Execution(blocks={"x": 64}, axes=["x"], extents={"x": 256}, programs=4)
        facts, touched = self._agree(prog, exe, {"A": 256, "J": 256})
        self.assertEqual([t.sectors() for t in touched.values()], [8.0, 16.0])

    def test_a_piece_offset_is_in_the_address_once(self):
        # the main piece [3, 67) of a var cut over 70: the lowering writes
        # the piece start into the address (Leaf.exprs) and the slot's symbol
        # stays in [0, 64), so the checker must not add the start again
        x = Dim("x", 64)
        prog = Program("k", [x], grid=[GridDim(x)])
        ix = Index("x0", x)
        prog.indices = [ix]
        a = Param("A", "in", torch.float32, [70])
        b = Param("B", "out", torch.float32, [70])
        v = _value(prog, torch.float32, [x])
        addr = ix.sym + 3
        prog.body = [Load(a, addr, None, 0.0, v), Store(b, addr, v, None)]
        exe = I.Execution(blocks={"x": 32}, axes=["x"], extents={"x": 64}, programs=2)
        _, touched = self._agree(prog, exe, {"A": 70, "B": 70})
        self.assertEqual(len(touched), 2)
        for t in touched.values():
            self.assertEqual(sorted(t.addresses), list(range(3, 67)), t.buf)

    def test_gather_agrees_with_a_concrete_index(self):
        x = Dim("x", 128)
        prog = Program("k", [x], grid=[GridDim(x)])
        ix = Index("x0", x)
        prog.indices = [ix]
        idx = _value(prog, torch.int64, [x])
        ind = sympy.Symbol("indirect0", integer=True)
        prog.indirect = {ind: idx}
        a = Param("A", "in", torch.float32, [1 << 20])
        v = _value(prog, torch.float32, [x])
        prog.body = [Load(a, ind, None, 0.0, v)]
        exe = I.Execution(blocks={"x": 32}, axes=["x"], extents={"x": 128}, programs=4)
        facts = I.interpret(prog, exe, {"A": 1 << 20})
        from torch._inductor.schedule_tree import interpret_check as C

        # the data: every lane reads the same 7 addresses (x % 7): 128
        # executions, 7 distinct; the interpreter knows the executions and
        # bounds the distinct ones by the lanes
        touched = C.run(prog, exe, None, {ind: lambda at: at["x"] % 7})
        t = next(iter(touched.values()))
        self.assertEqual((t.executions, t.unique), (128, 7))
        self.assertEqual(facts.accesses[0].executions, 128)
        self.assertGreaterEqual(facts.accesses[0].unique, 7)
        self.assertEqual(facts.accesses[0].provenance, "unknown")


class _WideGraph:
    def __init__(self, dtype, width, rows=64):
        from torch._inductor import ir
        from torch._inductor.sizevars import SizeVarAllocator
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        self.sizevars = SizeVarAllocator(ShapeEnv())
        self.removed_buffers = OrderedSet()
        self.inplaced_to_remove = OrderedSet()
        self.unaligned_buffers = OrderedSet()
        self.graph_inputs = {}
        self.constants = {}
        self.is_inference = True
        self.is_backward = False
        self.cpp_wrapper = False
        self.fx_wrapper = False
        self.aot_mode = False
        self.graph_id = 0
        self.wrapper_code = mock.Mock()
        self.scheduler = types.SimpleNamespace(
            mutation_real_name={},
            mutation_renames={},
            name_to_buf={},
            removed_operations=OrderedSet(),
            can_buffer_be_removed_through_fusion=lambda *args: False,
            get_buffer_layout=lambda name: self.buffers[name].layout,
        )
        self.buffers = {}
        total = torch.float32 if dtype.is_floating_point else torch.int64
        for name, ty, size, stride in (
            ("x", dtype, [rows, 1456], [1456, 1]),
            ("padded", dtype, [rows, 1456 + 2 * width], [1456 + 2 * width, 1]),
            ("sum_out", total, [rows], [1]),
        ):
            layout = ir.FixedLayout(torch.device("cpu"), ty, size, stride)
            self.buffers[name] = ir.Buffer(name=name, layout=layout)

    def get_dtype(self, name):
        return self.buffers[name].get_dtype()

    def get_buffer(self, name):
        return self.buffers[name]

    def get_numel(self, name):
        return sympy.prod(self.buffers[name].get_size())

    def try_get_buffer(self, name):
        return self.buffers.get(name)

    def is_unspec_arg(self, name):
        return False

    def get_current_device_or_throw(self):
        return torch.device("cuda", 0)

    def get_output_names(self):
        return ["padded", "sum_out"]


class _RealizedCase(TestCase):
    def setUp(self):
        super().setUp()
        from torch._inductor.schedule_tree import cost, lower, realization

        importlib.import_module("torch._inductor.lowering")
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(
            mock.patch.dict(os.environ, ST_FORCE_FORM="", ST_ATOM_LOOP="")
        )
        device = types.SimpleNamespace(multi_processor_count=132)
        self.stack.enter_context(
            mock.patch.object(
                realization.DeviceProperties, "create", return_value=device
            )
        )
        self.stack.enter_context(
            mock.patch.object(realization, "get_warp_size", return_value=32)
        )
        features = self.stack.enter_context(
            mock.patch.object(realization, "SIMDKernelFeatures")
        )
        features.return_value.select_index_dtype.return_value = torch.int64
        self.features = features
        self.stack.enter_context(
            mock.patch.object(realization, "PlanningFeatures", features)
        )
        self.stack.enter_context(
            mock.patch.object(
                cost,
                "device_constants",
                return_value=types.SimpleNamespace(
                    k=types.SimpleNamespace(warp_outstanding_bytes=4096)
                ),
            )
        )
        self.stack.enter_context(
            mock.patch.object(lower, "l2_cache_bytes", return_value=50 * 2**20)
        )

    def _realize(self, kernel):
        from torch._inductor.schedule_tree import realization

        self.assertIsNone(kernel.error)
        real, why = realization.realize_inductor(
            kernel, [m.snode for m in kernel.members], None, inductor_only=False
        )
        self.assertEqual(why, "")
        self.assertIsNotNone(real)
        return real

    def _run_values(self, prog, blocks, buffers):
        dims = prog.dims
        values, coords, addresses = {}, {}, {}
        for axis, dim in enumerate(dims):
            shape = [1] * len(dims)
            shape[axis] = blocks[dim.name]
            coords[dim] = torch.arange(blocks[dim.name]).reshape(shape)

        def index(expr):
            if expr.is_Integer:
                return int(expr)
            if expr.is_Symbol:
                ix = next(ix for ix in prog.indices if ix.sym == expr)
                return (coords[ix.dim] // int(ix.divisor)) % int(ix.length)
            if expr.is_Add:
                return sum(index(arg) for arg in expr.args)
            if expr.is_Mul:
                return math.prod(index(arg) for arg in expr.args)
            if isinstance(expr, ModularIndexing):
                base, div, mod = (index(arg) for arg in expr.args)
                return (base // div) % mod
            self.fail(f"unsupported index {expr}")

        def run(stmts):
            for st in stmts:
                if isinstance(st, Loop):
                    carry = [values[v] for v in st.inits]
                    base = coords[st.dim]
                    for start in range(0, int(st.dim.extent), blocks[st.dim.name]):
                        coords[st.dim] = base + start
                        values.update(zip(st.iter_args, carry))
                        run(st.body)
                        carry = [values[v] for v in st.yields]
                    values.update(zip(st.results, carry))
                    coords[st.dim] = base
                elif isinstance(st, Mask):
                    values[st.out] = coords[st.dim] < int(st.dim.extent)
                elif isinstance(st, Op):
                    args = [values[a] if isinstance(a, Value) else a for a in st.args]
                    if st.name == "constant":
                        value = torch.tensor(args[0], dtype=st.out.dtype)
                    elif st.name == "index_expr":
                        value = torch.as_tensor(index(args[0]), dtype=st.out.dtype)
                    elif st.name == "to_dtype":
                        value = args[0].to(args[1])
                    else:
                        name = "logical_and" if st.name == "and_" else st.name
                        value = getattr(torch, name)(*args)
                    values[st.out] = value
                elif isinstance(st, Splat):
                    shape = [blocks[d.name] if d in st.dims else 1 for d in dims]
                    values[st.out] = torch.full(shape, st.value, dtype=st.out.dtype)
                elif isinstance(st, Fold):
                    self.assertEqual(st.rtype, "sum")
                    acc = values[st.acc]
                    value = acc + values[st.value]
                    values[st.out] = (
                        value
                        if st.mask is None
                        else torch.where(values[st.mask], value, acc)
                    )
                elif isinstance(st, Reduce):
                    self.assertEqual(st.rtype, "sum")
                    axes = tuple(dims.index(d) for d in st.axes)
                    values[st.out] = values[st.value].sum(axes, keepdim=True)
                elif isinstance(st, (Load, Store)):
                    addr = torch.as_tensor(index(st.index), dtype=torch.int64)
                    mask = torch.tensor(True) if st.mask is None else values[st.mask]
                    if isinstance(st, Store):
                        addr, mask, value = torch.broadcast_tensors(
                            addr, mask, values[st.value]
                        )
                    else:
                        addr, mask = torch.broadcast_tensors(addr, mask)
                    addresses.setdefault(st, []).extend(addr[mask].tolist())
                    buf = buffers[st.buf.name].view(-1)
                    if isinstance(st, Load):
                        value = torch.full(addr.shape, st.other, dtype=st.out.dtype)
                        value[mask] = buf[addr[mask]]
                        values[st.out] = value
                    else:
                        buf[addr[mask]] = value[mask].to(buf.dtype)
                else:
                    self.fail(f"unsupported statement {st}")

        (grid,) = prog.grid
        self.assertEqual(blocks[grid.dim.name], 1)
        base = coords[grid.dim]
        for row in range(int(grid.dim.extent)):
            coords[grid.dim] = base + row
            run(prog.body)
        return addresses


@instantiate_parametrized_tests
class TestWideSidePieces(_RealizedCase):
    def setUp(self):
        super().setUp()
        self.stack.enter_context(
            config.patch("triton.schedule_tree_wide_side_pieces", True)
        )

    def _kernel(self, dtype=torch.float32, fill=0.0, width=16, rows=64):
        from torch._inductor.loop_body import LoopBody
        from torch._inductor.schedule_tree import peel, structure

        graph = _WideGraph(dtype, width, rows)
        self.stack.enter_context(V.set_graph_handler(graph))
        row, col = sympy.symbols("d0 d1", integer=True, nonnegative=True)
        size = 1456 + 2 * width

        def pad(index, reduction_index):
            r, c = index
            value = V.ops.index_expr(c, torch.int64)
            pred = V.ops.logical_and(
                V.ops.ge(value, width), V.ops.lt(value, 1456 + width)
            )
            value = V.ops.masked(
                pred, lambda: V.ops.load("x", 1456 * r + c - width), fill
            )
            return V.ops.store("padded", size * r + c, value)

        def row_sum(index, reduction_index):
            (r,), (c,) = index, reduction_index
            value = V.ops.load("x", 1456 * r + c)
            total = graph.get_dtype("sum_out")
            value = V.ops.to_dtype(value, total)
            value = V.ops.reduction(total, total, "sum", value)
            return V.ops.store_reduction("sum_out", r, value)

        with config.patch(constant_and_index_propagation=False):
            body = LoopBody(
                pad, ([row, col], []), {row: rows, col: size}, [row, col], []
            )
            summed = LoopBody(
                row_sum, ([row], [col]), {row: rows, col: 1456}, [row], [col]
            )
        spec = peel.scan(body, col, size, wide=True) if width else None
        members = []
        bodies = (("pad", body, "padded", None), ("sum", summed, "sum_out", "sum"))
        for name, loop_body, output, rtype in bodies:
            out = mock.Mock()
            out.get_name.return_value = output
            out.get_mutations.return_value = []
            out.get_aliases.return_value = []
            node = mock.Mock(
                _body=loop_body,
                mutation_renames={},
                scheduler=types.SimpleNamespace(),
                read_writes=types.SimpleNamespace(reads=[]),
            )
            node.get_name.return_value = name
            node.is_reduction.return_value = rtype is not None
            node.is_split_scan.return_value = False
            node.get_outputs.return_value = [out]
            node.node.get_reduction_type.return_value = rtype
            partition = {col: spec} if name == "pad" and spec is not None else None
            members.append(structure.Member.from_scheduler_node(node, partition))
        return structure.Kernel(members)

    @parametrize("width", (15, 16))
    @parametrize("looped", (False, True))
    def test_layout(self, width, looped):
        from torch._inductor.schedule_tree import realization

        kernel = self._kernel(width=width)
        with (
            config.patch("triton.persistent_reductions", not looped),
            mock.patch.object(realization, "_inductor_shape") as shape,
            mock.patch.object(realization, "_inductor_tree") as rebuild,
            mock.patch.object(realization, "select_tiling") as select,
        ):
            real = self._realize(kernel)
        shape.assert_not_called()
        rebuild.assert_not_called()
        select.assert_not_called()
        pad = kernel.members[0]
        main = real.indices[pad.atoms_of(pad.vars[1])[0]].dim
        sides = [real.indices[p.atom].dim for p in kernel.side_pieces["pad"]]
        self.assertEqual([int(d.extent) for d in [main, *sides]], [1456, width, width])
        self.assertEqual(len(OrderedSet(d.name for d in [main, *sides])), 3)
        self.assertEqual(main.name, "r0_")
        self.assertEqual(main in real.looped, looped)
        self.assertTrue(all(d not in real.looped for d in sides))
        self.assertEqual([real.inductor.tile_blocks[d.name] for d in sides], [16, 16])
        self.assertTrue(all(real.tails[d.name] for d in sides))
        nests = real.inductor.configs.nests
        self.assertEqual([n.tile for n in nests], [1 if looped else 2048, 16, 16])
        self.assertEqual([n.loops for n in nests], [("r0_",) if looped else (), (), ()])
        self.assertEqual(self.features.call_args.args[2], 1456)
        placed = realization._placement_paths(kernel)
        self.assertEqual(
            [realization.loaded_tiles([m]) for m, _ in placed], [1, 1, 0, 0]
        )
        for (m, _), piece in zip(placed[2:], kernel.side_pieces["pad"]):
            self.assertEqual(realization._lane_atom([m])[0], piece.atom)
        self.assertEqual(
            [realization.access_bytes(m, a) for m, _ in placed[2:] for a in m.accesses],
            [64 * width * 4, 64 * width * 4],
        )

    def test_forced_loop_keeps_side_tiles(self):
        kernel = self._kernel()
        with mock.patch.dict(os.environ, ST_FORCE_FORM="looped"):
            real = self._realize(kernel)
        self.assertEqual([d.name for d in real.looped], ["r0_"])
        self.assertEqual(real.inductor.tile_blocks, {"r1_": 16, "r2_": 16})

    @parametrize("shape", ("levels", "chunked", "atom_loop", "forced_atom_loop"))
    def test_refusal(self, shape):
        from torch._inductor.schedule_tree import realization, structure

        kernel = self._kernel()
        if shape == "levels":
            kernel.root = [
                structure.Loop("extra0", [structure.Loop("extra1", kernel.root)])
            ]
            kernel.sizes.update(extra0=sympy.Integer(2), extra1=sympy.Integer(2))
            reason = "partition: wide sides exceed four realization levels"
        elif shape == "chunked":
            kernel.chunked = (kernel.grid, 16)
            reason = "partition: wide sides with a chunked realization"
        else:
            if shape == "atom_loop":
                kernel.atom_loop = structure.AtomLoop(2048, 16, "tree")
            else:
                self.stack.enter_context(
                    mock.patch.dict(os.environ, ST_ATOM_LOOP="2048:16:outer")
                )
            reason = "partition: wide sides with an atom-loop form"
        real, why = realization.realize_inductor(kernel, [], None)
        self.assertIsNone(real)
        self.assertEqual(why, reason)

    def _emit(self, real, prog):
        from torch._inductor.runtime.hints import DeviceProperties, ReductionHint
        from torch._inductor.schedule_tree import triton_emit

        features = mock.Mock(numel=1024, reduction_numel=1456)
        features.select_index_dtype.return_value = "tl.int64"
        features.is_reduction.return_value = True
        features.get_reduction_hint.return_value = ReductionHint.DEFAULT
        features.get_mutations.return_value = OrderedSet()
        features.contains_op.return_value = False
        features.strict_reduction_rblock.return_value = None
        features.has_strict_multirow_reduction.return_value = False
        real.inductor.kernel_kwargs["features"] = features
        device = DeviceProperties("cuda", 0, 132, 90, warp_size=32)
        frozen = (
            {"XBLOCK": 1, "R0_BLOCK": 128, "num_warps": 4, "num_stages": 1}
            if real.looped
            else None
        )
        with (
            mock.patch.object(DeviceProperties, "create", return_value=device),
            mock.patch(
                "torch.utils._triton.triton_hash_with_backend", return_value="text"
            ),
        ):
            emitter = triton_emit.Emitter(prog, [], real, frozen=frozen)
            src = emitter.source().replace("Placeholder.KERNEL_NAME", "triton_wide")
        return emitter, src

    @parametrize("width", (15, 16))
    @parametrize("looped", (False, True))
    @parametrize(
        "dtype,fill",
        (
            (torch.float32, 0.0),
            (torch.int32, 3),
            (torch.bool, True),
            (torch.float32, float("inf")),
            (torch.float32, float("nan")),
        ),
    )
    def test_emission(self, width, looped, dtype, fill):
        from torch._inductor.runtime import hints
        from torch._inductor.schedule_tree import fusion, invariants, launch, lower
        from torch._inductor.wrapper_benchmark import get_kernel_category_by_source_code

        # a row count no block divides: the side stores keep the x tail mask
        kernel = self._kernel(dtype, fill, width, rows=1000)
        with config.patch("triton.persistent_reductions", not looped):
            real = self._realize(kernel)
        prog = lower.lower("wide", kernel, real)
        emitter, src = self._emit(real, prog)
        module = ast.parse(src)
        (fn,) = [n for n in module.body if isinstance(n, ast.FunctionDef)]
        self.assertEqual(fn.name, "triton_wide")
        loops = [n for n in ast.walk(fn) if isinstance(n, ast.For)]
        self.assertEqual(len(loops), int(looped))
        stores = [
            n
            for n in ast.walk(fn)
            if isinstance(n, ast.Expr)
            and isinstance(n.value, ast.Call)
            and ast.unparse(n.value.func) == "tl.store"
        ]
        self.assertEqual(len(stores), 4)
        self.assertEqual(src.count("tl.load("), 1)
        assigns = {
            n.targets[0].id: n.value
            for n in fn.body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
        }
        sides = [real.indices[p.atom].dim for p in kernel.side_pieces["pad"]]
        for dim in sides:
            prefix, block = dim.name, f"{dim.name.upper()}BLOCK"
            self.assertEqual(src.count(f"{block}: tl.constexpr = 16"), 1)
            self.assertNotIn(block, [a.arg for a in fn.args.args])
            self.assertIn(f"{prefix}index = tl.arange(0, {block})", src)
            self.assertIn(f"{prefix}mask = {prefix}index < {prefix}numel", src)
            (store,) = [n for n in stores if f"{prefix}mask" in ast.unparse(n)]
            self.assertIn(store, fn.body)
            self.assertIn("xmask", ast.unparse(store))
            self.assertIn("x0", ast.unparse(store.value.args[0]))
            value = assigns[store.value.args[1].id]
            self.assertEqual(ast.unparse(value.func), "tl.full")
            if looped:
                self.assertGreater(store.lineno, loops[0].end_lineno)
        if looped:
            self.assertEqual(loops[0].target.id, "r0_offset")
            self.assertEqual(
                ast.unparse(loops[0].iter),
                "tl.range(0, r0_numel, R0_BLOCK)",
            )
            self.assertGreater(1456 / emitter.k.frozen_config["R0_BLOCK"], 1)
        self.assertEqual((emitter.k.num_load, emitter.k.num_store), (1, 4))
        self.assertEqual(
            invariants.check(
                kernel, real, prog, src, kernel.members, torch.device("cuda")
            ),
            [],
        )
        kind = "reduction" if looped else "persistent_reduction"
        self.assertEqual(get_kernel_category_by_source_code(src), kind)
        (decorator,) = [d for d in fn.decorator_list if isinstance(d, ast.Call)]
        meta = {
            kw.arg: eval(
                compile(ast.Expression(kw.value), "<metadata>", "eval"),
                {
                    **vars(hints),
                    "__file__": "wide.py",
                },
            )
            for kw in decorator.keywords
        }
        signature = meta["triton_meta"]["signature"]
        numels, arg_types = [], []
        emitter.k.add_numel_to_call_args("triton_wide", numels, arg_types)
        self.assertEqual(numels, [d.extent for d in prog.dims])
        self.assertEqual(
            [n for n in signature if n.endswith("numel")],
            [f"{d.name}numel" for d in prog.dims],
        )
        for dim in sides:
            block = f"{dim.name.upper()}BLOCK"
            self.assertNotIn(block, signature)
            self.assertTrue(all(block not in c for c in meta["configs"]))
            self.assertEqual(meta["size_hints"][dim.name], 16)
        with mock.patch.object(launch.th, "cached_autotune") as tune:
            launch.kernel(kind, **meta)
        self.assertEqual(tune.call_args.args[0]["x"], 1)
        self.assertEqual(tune.call_args.kwargs["inductor_meta"]["num_store"], 4)
        self.assertEqual(prog.params[1].shape, [1000, 1456 + 2 * width])
        with V.set_kernel_handler(emitter.k):
            call = fusion._launch_of(emitter.k, src, torch.device("cuda", 0))
        self.assertEqual(call.extra, list(map(str, numels)))
        padded = call.values[call.args.index("padded")]
        self.assertIn(f"[1000, {1456 + 2 * width}]", padded)
        plan = fusion.Plan(kernel, real, {}, emitter, src)
        self.assertEqual(fusion._finalize_statements(plan), {})
        self.assertEqual(
            [c for c in emitter.k.launch_list if "R1_BLOCK" in c or "R2_BLOCK" in c],
            [],
        )

    def test_cost_keeps_the_main_placement(self):
        from torch._inductor.schedule_tree import cost, lower

        kernel = self._kernel(rows=1024)
        with config.patch("triton.persistent_reductions", False):
            real = self._realize(kernel)
        prog = lower.lower("wide", kernel, real)
        emitter, _ = self._emit(real, prog)
        cfg = emitter.k.frozen_config
        exe = I.execution_of(prog, real, cfg)
        numels = {p.name: V.graph.get_numel(p.name) for p in prog.params}
        interpreted = I.interpret(prog, exe, numels)
        loads = [a for a in interpreted.accesses if a.kind == "load"]
        stores = [a for a in interpreted.accesses if a.kind == "store"]
        self.assertEqual(len(loads), 1)
        self.assertEqual([a.trips for a in stores], [12, 1, 1, 1])
        with (
            mock.patch.object(
                cost, "device_constants", return_value=cost.Device(132, 50 * 2**20)
            ),
            mock.patch(
                "torch.utils._triton.triton_hash_with_backend", return_value="text"
            ),
        ):
            facts = cost.kernel_facts("wide", kernel, real, V.graph.scheduler)
            priced = cost.cost_at(facts, cfg)
        self.assertEqual(facts.nest_of["pad"], facts.nest_of["sum"])
        self.assertEqual(priced.loads["x"][0], loads[0].bytes)
        for name in ("padded", "sum_out"):
            moved = sum(a.bytes for a in stores if a.buf == name)
            self.assertEqual(priced.stores[name][0], moved)
        self.assertEqual(priced.trips, loads[0].trips)
        self.assertEqual(priced.reread_bytes, 0)

    @parametrize("scalar", (False, True))
    def test_row_value_side_store(self, scalar):
        from torch._inductor.schedule_tree import lower

        kernel = self._kernel(rows=1000)
        with config.patch("triton.persistent_reductions", False):
            real = self._realize(kernel)
        real.inductor.no_x_dim = scalar
        prog = lower.lower("wide", kernel, real)
        row = next(ix for ix in prog.indices if ix.dim in prog.grid_dims)
        value = _value(prog, torch.float32, prog.grid_dims)
        prog.body.insert(0, Op("index_expr", (row.sym, torch.float32), {}, value))
        for st in prog.body:
            if isinstance(st, Store) and st.buf.name == "padded":
                st.value = value
        _, src = self._emit(real, prog)
        self.assertIn("(x0).to(tl.float32)", src)
        row = re.search(r"(tmp\d+) = \(x0\)\.to\(tl\.float32\)", src).group(1)
        if scalar:
            row = re.search(rf"(tmp\d+) = {row}\.item\(\)", src).group(1)
        for mask in ("r1_mask", "r2_mask"):
            self.assertRegex(src, rf"tl\.store\(out_ptr0 .*, {row}, {mask} & xmask\)")

    @parametrize("shape", ("combo", "partials", "chunked", "non_fixed", "nested"))
    def test_emission_refusal(self, shape):
        from torch._inductor.schedule_tree import lower, triton_emit

        kernel = self._kernel()
        with config.patch("triton.persistent_reductions", False):
            real = self._realize(kernel)
        prog = lower.lower("wide", kernel, real)
        if shape == "combo":
            real.inductor.combo = True
            reason = "partition: wide sides in a combo kernel"
        elif shape == "partials":
            prog.partials["padded"] = mock.Mock()
            reason = "partition: wide sides with partials"
        elif shape == "chunked":
            prog.grid[0].chunk = 16
            reason = "partition: wide sides with a chunked grid"
        elif shape == "non_fixed":
            real.inductor.tile_blocks.clear()
            reason = "partition: non-fixed private tiles"
        else:
            side = next(
                st
                for st in prog.body
                if isinstance(st, Store) and st.buf.name == "padded"
            )
            prog.body.remove(side)
            lp = next(st for st in prog.body if isinstance(st, Loop))
            lp.body.append(side)
            reason = "partition: private tile under a sequential loop"
        with (
            mock.patch.object(triton_emit, "Adapter") as adapter,
            self.assertRaisesRegex(NotImplementedError, reason),
        ):
            triton_emit.Emitter(prog, [], real)
        adapter.assert_not_called()

    def test_switch_off(self):
        from torch._inductor.schedule_tree import lower, realization

        texts, layouts, emitted = [], [], []
        for wide in (False, True):
            with config.patch("triton.schedule_tree_wide_side_pieces", wide):
                kernel = self._kernel(width=0)
                with mock.patch.object(realization, "select_tiling", return_value=None):
                    real, why = realization.realize_inductor(
                        kernel, [], None, generalized=True
                    )
                self.assertEqual(why, "")
                self.assertFalse(real.inductor.wide_side_pieces)
                prog = lower.lower("plain", kernel, real)
                texts.append(prog.text())
                emitted.append(self._emit(real, prog)[1])
                layouts.append(
                    (real.inductor.tiling, real.tails, realization.tensor_axes(real))
                )
        self.assertEqual(texts[0], texts[1])
        self.assertEqual(layouts[0], layouts[1])
        self.assertEqual(emitted[0], emitted[1])
        with config.patch("triton.schedule_tree_wide_side_pieces", False):
            kernel = self._kernel()
        self.assertEqual(
            kernel.error,
            "pad: partition: a side piece of extent > 1 [0:16, 16:1472, 1472:1488]",
        )

    @parametrize(
        "dtype,fill",
        (
            (torch.float32, 0.0),
            (torch.int32, 3),
            (torch.bool, True),
            (torch.float32, float("-inf")),
            (torch.float32, float("nan")),
        ),
    )
    @parametrize("reverse", (False, True))
    def test_values_and_touches(self, dtype, fill, reverse):
        from torch._inductor.schedule_tree import loopir, lower, realization, structure

        kernel = self._kernel(dtype, fill)
        if reverse:
            kernel = structure.Kernel(kernel.members[::-1])
        with config.patch("triton.persistent_reductions", False):
            real = self._realize(kernel)
        with mock.patch.object(lower._Recorder, "begin_piece") as replay:
            prog = lower.lower("wide", kernel, real)
        replay.assert_not_called()
        self.assertEqual(loopir.verify(prog), [])
        (loop,) = [st for st in prog.body if isinstance(st, Loop)]
        loads = [st for st in loop.body if isinstance(st, Load)]
        self.assertEqual(len(loads), 1)
        (load,) = loads
        self.assertEqual(load.out.dtype, dtype)
        main = [
            st for st in loop.body if isinstance(st, Store) and st.buf.name == "padded"
        ]
        self.assertEqual(len(main), 1)
        self.assertIs(main[0].value, load.out)
        sides = [
            st for st in prog.body if isinstance(st, Store) and st.buf.name == "padded"
        ]
        self.assertEqual(len(sides), 2)
        blocks = {"x": 1, loop.dim.name: 128, **real.inductor.tile_blocks}
        axes = realization.tensor_axes(real)
        exe = I.Execution(
            blocks=blocks,
            axes=[d.name for d in real.dims if axes[d.name] is not None],
            extents={d.name: int(d.extent) for d in real.dims},
            programs=64,
        )
        facts = I.interpret(prog, exe, {"x": 93184, "padded": 95232, "sum_out": 64})
        padded = [a for a in facts.accesses if a.kind == "store" and a.buf == "padded"]
        self.assertEqual([a.executions for a in padded], [93184, 1024, 1024])
        self.assertEqual([a.trips for a in padded], [12, 1, 1])
        self.assertEqual(
            [(a.buf, a.executions) for a in facts.accesses if a.kind == "load"],
            [("x", 93184)],
        )
        x = (torch.arange(93184).reshape(64, 1456) % 7).to(dtype)
        buffers = {
            "x": x,
            "padded": torch.empty(64, 1488, dtype=dtype),
            "sum_out": torch.empty(64, dtype=V.graph.get_dtype("sum_out")),
        }
        touched = self._run_values(prog, blocks, buffers)
        stores = [main[0], *sides]
        self.assertEqual([len(touched[st]) for st in stores], [93184, 1024, 1024])
        all_stores = [a for st in stores for a in touched[st]]
        self.assertEqual(sorted(all_stores), list(range(64 * 1488)))
        self.assertEqual(sorted(touched[load]), list(range(93184)))
        expected = torch.nn.functional.pad(x, (16, 16), value=fill)
        self.assertEqual(buffers["padded"], expected)
        self.assertEqual(buffers["sum_out"], x.sum(dim=1))


class _RollGraph(_WideGraph):
    def __init__(self, dtype, sizes):
        from torch._inductor import ir

        super().__init__(dtype, 0)
        self.buffers = {}
        for name, size in sizes.items():
            ty = torch.int64 if name in ("s", "out") else dtype
            stride = ir.FlexibleLayout.contiguous_strides(size)
            layout = ir.FixedLayout(torch.device("cpu"), ty, size, stride)
            self.buffers[name] = ir.Buffer(name=name, layout=layout)

    def get_output_names(self):
        return ["h", "out"]


@instantiate_parametrized_tests
class TestRotatedFrame(_RealizedCase):
    N, A, B, C, K = 2, 2, 3, 8, 2

    def _kernel(self, dtype):
        from torch._inductor.loop_body import LoopBody
        from torch._inductor.schedule_tree import structure

        n, a, b, c, k = self.N, self.A, self.B, self.C, self.K
        rows = a * b
        sizes = {"x": [n, rows, c], "r": [n, rows, c], "h": [n, rows, c]}
        sizes.update(s=[n, rows], out=[n, b, a, c])
        self.stack.enter_context(V.set_graph_handler(_RollGraph(dtype, sizes)))
        d0, d1, d2, d3 = sympy.symbols("d0:4", integer=True, nonnegative=True)

        def add(index, reduction_index):
            q, ch = index
            value = V.ops.bitwise_xor(
                V.ops.load("x", c * q + ch), V.ops.load("r", c * q + ch)
            )
            return V.ops.store("h", c * q + ch, value)

        def total(index, reduction_index):
            (q,), (ch,) = index, reduction_index
            value = V.ops.to_dtype(V.ops.load("h", c * q + ch), torch.int64)
            value = V.ops.reduction(torch.int64, torch.int64, "sum", value)
            return V.ops.store_reduction("s", q, value)

        # out[i, w, g] = (3 * h - s) rolled by -k over its rows, windowed
        def rolled(index, reduction_index):
            i, w, g, ch = index
            row = rows * i + ModularIndexing(b * g + w + k, 1, rows)
            value = V.ops.to_dtype(V.ops.load("h", c * row + ch), torch.int64)
            value = V.ops.mul(value, V.ops.constant(3, torch.int64))
            value = V.ops.sub(value, V.ops.load("s", row))
            return V.ops.store("out", ((i * b + w) * a + g) * c + ch, value)

        window = [(d0, n), (d1, b), (d2, a), (d3, c)]
        bodies = (
            ("add", add, [(d0, n * rows), (d1, c)], [], "h", None),
            ("total", total, [(d0, n * rows)], [(d1, c)], "s", "sum"),
            ("rolled", rolled, window, [], "out", None),
        )
        members = []
        for name, fn, pw, rd, output, rtype in bodies:
            ivars, rvars = [v for v, _ in pw], [v for v, _ in rd]
            with config.patch(constant_and_index_propagation=False):
                body = LoopBody(fn, (ivars, rvars), dict(pw + rd), ivars, rvars)
            out = mock.Mock()
            out.get_name.return_value = output
            out.get_mutations.return_value = []
            out.get_aliases.return_value = []
            node = mock.Mock(
                _body=body,
                mutation_renames={},
                scheduler=types.SimpleNamespace(),
                read_writes=types.SimpleNamespace(reads=[]),
            )
            node.get_name.return_value = name
            node.is_reduction.return_value = rtype is not None
            node.is_split_scan.return_value = False
            node.get_outputs.return_value = [out]
            node.node.get_reduction_type.return_value = rtype
            members.append(structure.Member.from_scheduler_node(node, None))
        return structure.Kernel(members)

    @parametrize("dtype", (torch.int32, torch.bool))
    def test_values_and_touches(self, dtype):
        from torch._inductor.schedule_tree import loopir, lower, realization

        n, a, b, c, k = self.N, self.A, self.B, self.C, self.K
        rows = a * b
        off = self._kernel(dtype)
        self.assertIn("rolled reads h through an opaque index", off.error)
        # mock nodes carry no Inductor group: the tree's own realization
        shape = mock.patch.object(
            realization, "_inductor_shape", return_value=(None, "")
        )
        with config.patch("triton.schedule_tree_rotated_frame", True), shape:
            kernel = self._kernel(dtype)
            real = self._realize(kernel)
            prog = lower.lower("rolled", kernel, real)
        self.assertEqual(loopir.verify(prog), [])

        def walk(stmts):
            for st in stmts:
                yield st
                if isinstance(st, Loop):
                    yield from walk(st.body)

        stmts = list(walk(prog.body))
        loads = [st for st in stmts if isinstance(st, Load)]
        self.assertEqual(sorted(st.buf.name for st in loads), ["r", "x"])
        stores = {st.buf.name: st for st in stmts if isinstance(st, Store)}
        self.assertEqual(sorted(stores), ["h", "out", "s"])
        x = (torch.arange(n * rows * c).reshape(n, rows, c) % 7).to(dtype)
        r = (torch.arange(n * rows * c).reshape(n, rows, c) % 5 % 3).to(dtype)
        buffers = {"x": x, "r": r, "h": torch.empty_like(x)}
        buffers["s"] = torch.empty(n, rows, dtype=torch.int64)
        buffers["out"] = torch.empty(n, b, a, c, dtype=torch.int64)
        grid = [g.dim for g in prog.grid]
        blocks = {d.name: 1 if d in grid else c for d in prog.dims}
        touched = self._run_values(prog, blocks, buffers)
        self.assertEqual(sorted(touched[stores["out"]]), list(range(n * rows * c)))
        self.assertEqual(sorted(touched[stores["h"]]), list(range(n * rows * c)))
        h = x ^ r
        self.assertEqual(buffers["h"], h)
        self.assertEqual(buffers["s"], h.sum(-1))
        y = torch.roll(3 * h.to(torch.int64) - h.sum(-1, keepdim=True), -k, dims=1)
        self.assertEqual(buffers["out"], y.view(n, a, b, c).permute(0, 2, 1, 3))


if __name__ == "__main__":
    run_tests()
