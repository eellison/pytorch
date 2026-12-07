# Owner(s): ["module: inductor"]
"""The LoopIR interpreter's facts on hand-built Programs (plan 3w): the
expectations are computed by hand from the IR's meaning, not by the
interpreter's formulas, so the two cannot agree on one bug."""

import sympy

import torch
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
    Store,
    Value,
)
from torch.testing._internal.common_utils import run_tests, TestCase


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
        ix = Index("x0", x, offset=3)
        prog.indices = [ix]
        a = Param("A", "in", torch.float32, [70])
        b = Param("B", "out", torch.float32, [70])
        v = _value(prog, torch.float32, [x])
        addr = ix.sym + ix.offset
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


if __name__ == "__main__":
    run_tests()
