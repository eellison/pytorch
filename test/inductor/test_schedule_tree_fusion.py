# Owner(s): ["module: inductor"]

import unittest

import sympy

import torch
from torch._inductor.schedule_tree import loopir
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.virtualized import V
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.testing._internal.inductor_utils import HAS_GPU, IS_H100
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.value_ranges import ValueRanges


class _FakeGraph:
    def __init__(self):
        self.sizevars = SizeVarAllocator(ShapeEnv())

    def get_dtype(self, name):
        return torch.float32


class TestLoopIR(TestCase):
    def test_rtypes_match_inductor(self):
        from torch._inductor import ir

        for name, rt in loopir.RTYPES.items():
            ident = ir.Reduction.default_accumulator(name, torch.float32)
            n = len(ident) if isinstance(ident, (tuple, list)) else 1
            if name.endswith("_with_value"):
                n = 2  # ir gives the value component's identity; the index is -1
            self.assertEqual(rt.arity, n, name)
            self.assertEqual(rt.identity(torch.float32), ident, name)
        self.assertEqual(loopir.RTYPES["sum"].acc_dtypes(torch.float16), torch.float32)
        self.assertEqual(loopir.RTYPES["sum"].acc_dtypes(torch.int8), torch.int32)

    def test_verify_scan_keeps_its_axis(self):
        grid = loopir.Dim("x", 32)
        tile = loopir.Dim("r0_", 512)
        prog = loopir.Program("p", [grid, tile], grid=[loopir.GridDim(grid)])
        v, s, k, i, sk, si = (prog.value() for _ in range(6))
        for x in (v, s, k, i, sk, si):
            x.dtype, x.dims = torch.float32, (grid, tile)
        prog.body = [
            loopir.Op("constant", (1.0, torch.float32), {}, v),
            loopir.Scan("sum", v, tile, s),
            loopir.Op("constant", (2.0, torch.float32), {}, k),
            loopir.Op("constant", (3.0, torch.float32), {}, i),
            loopir.Sort((k, i), tile, (sk, si), False, False),
        ]
        self.assertEqual(loopir.verify(prog, parity=True), [])
        self.assertIn("scan sum(%1, axis r0_[512])", prog.text())
        s.dims = (grid,)  # a scan result that drops its axis is a Reduce
        self.assertEqual(
            loopir.verify(prog, parity=True),
            [
                "scan sum %2: %1 spans more than the result",
                "scan sum %2: result drops r0_[512]",
            ],
        )
        # a broadcast operand (x[:, None] scanned over r) is within the result
        s.dims, v.dims = (grid, tile), (grid,)
        self.assertEqual(loopir.verify(prog, parity=True), [])
        other = loopir.Dim("r1_", 8)
        v.dims = (grid, tile, other)
        self.assertEqual(
            loopir.verify(prog, parity=True),
            ["scan sum %2: %1 spans more than the result"],
        )
        v.dims = (grid, tile)
        prog.body[1] = loopir.Scan("welford_reduce", v, tile, s)
        self.assertEqual(
            loopir.verify(prog, parity=True), ["scan welford_reduce %2: arity 3"]
        )

    def test_ranges_replays_value_range_analysis(self):
        # IR_PRIMITIVES step 8: ranges(prog) is ValueRangeAnalysis over the
        # IR: an index symbol ranges over [0, length), a constant is itself,
        # an op combines its args, a load is unknown (absent)
        from torch.utils._sympy.value_ranges import ValueRanges

        d = loopir.Dim("a0", 64)
        ix = loopir.Index("l0", d)
        prog = loopir.Program("p", [d], indices=[ix], grid=[loopir.GridDim(d)])
        with V.set_graph_handler(_FakeGraph()):
            i, c, s, ld = (prog.value() for _ in range(4))
            buf = loopir.Param("in0", "in", torch.float32, [64], [1])
            prog.body = [
                loopir.Op("index_expr", (ix.sym, torch.int32), {}, i),
                loopir.Op("constant", (3, torch.int32), {}, c),
                loopir.Op("add", (i, c), {}, s),
                loopir.Load(buf, ix.sym, None, 0.0, ld),
            ]
            rs = loopir.ranges(prog)
        self.assertEqual(rs[i], ValueRanges(0, 63))
        self.assertEqual(rs[c], ValueRanges(3, 3))
        self.assertEqual(rs[s], ValueRanges(3, 66))
        self.assertNotIn(ld, rs)
        # BoundVars' dominance: minimum over a load is unknown (dominated),
        # minimum over an unknown but non-dominated value still has a range
        # (T5's relative-position bucket: minimum(bucket, 31) is [-oo, 31])
        with V.set_graph_handler(_FakeGraph()):
            m1, u, m2 = (prog.value() for _ in range(3))
            prog.body += [
                loopir.Op("minimum", (ld, 31), {}, m1),
                loopir.Op("mystery", (s,), {}, u),  # no VRA handler: unknown
                loopir.Op("minimum", (u, 31), {}, m2),
            ]
            rs = loopir.ranges(prog)
        self.assertNotIn(m1, rs)
        self.assertNotIn(u, rs)
        self.assertEqual(rs[m2].upper, 31)

    def test_ranges_reads_symbol_ranges_at_call_time(self):
        # a symbolic Index length takes the shape env's range when ranges() is
        # called: refined between two calls, the second call sees the
        # refinement (evaluated under the kernel's guards, as BoundVars is)
        from torch.utils._sympy.value_ranges import ValueRanges

        s0 = sympy.Symbol("s0", integer=True, positive=True)
        d = loopir.Dim("a0", s0)
        ix = loopir.Index("l0", d)
        prog = loopir.Program("p", [d], indices=[ix], grid=[loopir.GridDim(d)])
        i = prog.value()
        prog.body = [loopir.Op("index_expr", (ix.sym, torch.int64), {}, i)]
        with V.set_graph_handler(_FakeGraph()):
            env = V.graph.sizevars.shape_env
            env.var_to_range[s0] = ValueRanges(2, 1000)
            self.assertEqual(loopir.ranges(prog)[i], ValueRanges(0, 999))
            env.var_to_range[s0] = ValueRanges(2, 100)
            self.assertEqual(loopir.ranges(prog)[i], ValueRanges(0, 99))

    def test_loop_tail_is_a_mask_in_the_body(self):
        # a loop dim has a tail iff a Mask of it is in the loop's body (the
        # lowering writes one exactly when the realization says so); no
        # stored bounds, no size-var proof
        d = loopir.Dim("r", 96)
        lp = loopir.Loop(d)
        self.assertFalse(lp.tailed())
        lp.body.append(loopir.Mask(d, loopir.Value(1, torch.bool, (d,))))
        self.assertTrue(lp.tailed())

    def test_verify_catches_carry_and_tail_errors(self):
        seq = loopir.Dim("a1", 96)
        tile = loopir.Dim("a2", 256)
        prog = loopir.Program("p", [seq, tile])
        init, acc, v, out, res, red = (prog.value() for _ in range(6))
        init.dims = acc.dims = out.dims = res.dims = (tile,)
        v.dims = (seq, tile)
        red.dims = ()
        for x in (init, acc, v, out, res, red):
            x.dtype = torch.float32
        lp = loopir.Loop(seq, [acc], [init], [], [out], [res])
        lp.body = [loopir.Fold("sum", acc, v, out)]  # no mask: an unguarded fold
        prog.body = [
            loopir.Splat(0.0, [tile], init),
            lp,
            loopir.Reduce("sum", res, [tile], red),
        ]
        undefined = ["fold sum: %3 used before its definition"]
        self.assertEqual(loopir.verify(prog, parity=True), undefined)
        v.dims = (tile,)
        prog.body.insert(0, loopir.Op("constant", (1.0, torch.float32), {}, v))
        self.assertEqual(loopir.verify(prog, parity=True), [])
        # a tailed loop (a Mask of its dim in the body) needs a guard on a
        # yield spanning its dim
        out.dims = (seq, tile)
        problems = loopir.verify(prog, parity=True)
        self.assertTrue(any("dims" in p for p in problems), problems)
        acc.dims = init.dims = res.dims = (seq, tile)
        mask = prog.value()
        mask.dtype, mask.dims = torch.bool, (seq,)
        lp.body.insert(0, loopir.Mask(seq, mask))
        problems = loopir.verify(prog, parity=True)
        self.assertEqual(problems, ["loop a1[96]: %4 has no tail guard"])
        lp.body[1].mask = mask
        self.assertEqual(loopir.verify(prog, parity=True), [])
        # a loop dim's mask lives in that loop's body
        prog.body.insert(0, lp.body.pop(0))
        self.assertEqual(
            loopir.verify(prog, parity=True),
            ["mask %7: loop dim a1[96] outside its loop"],
        )
        lp.body.insert(0, prog.body.pop(0))
        self.assertEqual(loopir.verify(prog, parity=True), [])

    def test_block_minimums_per_prefix(self):
        # a tile level's block is pinned through inductor_meta["min_blocks"]
        # on any prefix; the two-entry spelling keeps its behaviour and the
        # tile budget is restored by shrinking the other blocks
        from triton import Config

        from torch._inductor.runtime.triton_heuristics import (
            _enforce_reduction_config_block_minimums as enforce,
        )

        hints = {"x": 1024, "r0_": 1024, "r1_": 32}
        cfg = Config({"XBLOCK": 4, "R0_BLOCK": 64, "R1_BLOCK": 2}, num_warps=4)
        (out,) = enforce([cfg], hints, {"min_blocks": {"R1_BLOCK": 32}})
        self.assertEqual(out.kwargs, {"XBLOCK": 4, "R0_BLOCK": 4, "R1_BLOCK": 32})
        cfg = Config({"XBLOCK": 2, "R0_BLOCK": 128}, num_warps=4)
        (out,) = enforce([cfg], hints, {"min_xblock": 8, "min_rblock": 16})
        self.assertEqual(out.kwargs, {"XBLOCK": 8, "R0_BLOCK": 32})
        cfg = Config({"XBLOCK": 2, "R0_BLOCK": 128}, num_warps=4)
        (out,) = enforce([cfg], hints, {})
        self.assertEqual(out.kwargs, {"XBLOCK": 2, "R0_BLOCK": 128})

    def test_verify_reload_after_loop(self):
        # a buffer stored inside a loop is complete for the program once the
        # loop closes: a later loop may read it back at another index (a
        # slice); while the loop is open only the same-index read-back is legal
        x = loopir.Dim("a0", 64)
        s1 = loopir.Dim("a1", 32)
        s2 = loopir.Dim("a2", 31)
        prog = loopir.Program("p", [x, s1, s2], grid=[loopir.GridDim(x)])
        buf = loopir.Param("buf0", "out", torch.float32, [64, 32], [32, 1])
        c, m1, m2, ld = (prog.value() for _ in range(4))
        c.dims, c.dtype = (x,), torch.float32
        ld.dims, ld.dtype = (x, s2), torch.float32
        m1.dims, m1.dtype = (s1,), torch.bool
        m2.dims, m2.dtype = (s2,), torch.bool
        i0, i1, i2 = (sympy.Symbol(f"i_l{k}") for k in range(3))
        l1 = loopir.Loop(
            s1, body=[loopir.Mask(s1, m1), loopir.Store(buf, 32 * i0 + i1, c, m1)]
        )
        l2 = loopir.Loop(
            s2,
            body=[
                loopir.Mask(s2, m2),
                loopir.Barrier(buf, 32 * i0 + i2 + 1, m2),
                loopir.Load(buf, 32 * i0 + i2 + 1, m2, 0.0, ld, False),
            ],
        )
        prog.body = [loopir.Op("constant", (1.0, torch.float32), {}, c), l1, l2]
        self.assertEqual(loopir.verify(prog, parity=True), [])
        self.assertIn("barrier buf0[32*i_l0 + i_l2 + 1], mask=%", prog.text())
        # a repeated read-back of the same value is a fence alone (the Load
        # is the record-time CSE's), here under an ops.masked predicate as
        # the second of two bodies under one pred (BARRIER_STATEMENT.md)
        pv, rv = prog.value(), prog.value()
        pv.dims, pv.dtype = (s2,), torch.bool
        rv.dims, rv.dtype = (x, s2), torch.float32
        l2.body.append(loopir.Op("constant", (True, torch.bool), {}, pv))
        fence = loopir.Barrier(buf, 32 * i0 + i2 + 1, m2)
        again = loopir.Masked(pv, [fence, loopir.Op("mul", (ld, c), {}, rv)], rv)
        l2.body.append(again)
        self.assertEqual(loopir.verify(prog, parity=True), [])
        # a fence for a read nobody makes (another mask), and a read-back
        # without its fence, are both reported
        again.body[0] = loopir.Barrier(buf, 32 * i0 + i2 + 1, m1)
        self.assertTrue(any("no read-back" in p for p in loopir.verify(prog)))
        l2.body.pop()
        l2.body.pop()
        del l2.body[1]  # the first read-back's fence
        self.assertTrue(any("read after" in p for p in loopir.verify(prog)))
        l2.body.insert(1, loopir.Barrier(buf, 32 * i0 + i2 + 1, m2))
        self.assertEqual(loopir.verify(prog, parity=True), [])
        # a load made in the loop body does not outlive the loop
        prog.body.append(loopir.Op("mul", (ld, c), {}, prog.value()))
        self.assertTrue(any("after the loop" in p for p in loopir.verify(prog)))
        prog.body.pop()
        l1.body.append(l2.body.pop())  # read back inside the storing loop, shifted
        prog.body.pop()
        l1.body.insert(1, loopir.Mask(s2, m2))
        self.assertTrue(
            any("read after" in p for p in loopir.verify(prog, parity=True))
        )

    def test_verify_masked_rules(self):
        # a value made in a Masked body is used later only as the result or
        # under the same predicate; a direct result is a Load carrying other;
        # a where-path body's loads keep the default other; no Loop inside
        x = loopir.Dim("a0", 64)
        prog = loopir.Program("p", [x], grid=[loopir.GridDim(x)])
        inp = loopir.Param("in0", "in", torch.float32, [64], [1])
        c, p0, ld, inner, out = (prog.value() for _ in range(5))
        for t in (c, ld, inner, out):
            t.dims, t.dtype = (x,), torch.float32
        p0.dims, p0.dtype = (x,), torch.bool
        i = sympy.Symbol("i_l0")
        m = loopir.Masked(p0, [loopir.Load(inp, i, None, 2.0, ld, False)], ld, True)
        prog.body = [
            loopir.Op("constant", (1.0, torch.float32), {}, c),
            loopir.Op("gt", (c, c), {}, p0),
            m,
            loopir.Op("add", (ld, c), {}, out),
        ]
        self.assertEqual(loopir.verify(prog, parity=True), [])
        self.assertIn("masked %2 direct -> %3:", str(prog))
        m.body.append(loopir.Op("neg", (ld,), {}, inner))
        prog.body.append(loopir.Op("add", (inner, c), {}, out))
        problems = loopir.verify(prog, parity=True)
        self.assertTrue(
            any("outside its masked scope" in p for p in problems), problems
        )
        prog.body.pop()
        prog.body.append(
            loopir.Masked(p0, [loopir.Op("add", (inner, c), {}, out)], out)
        )
        self.assertEqual(loopir.verify(prog, parity=True), [])  # same predicate: shared
        # a sibling body under a different predicate does not (TritonKernel's
        # CSE keys on the mask's name: no hit across predicates)
        q0 = prog.value()
        q0.dims, q0.dtype = (x,), torch.bool
        prog.body.append(loopir.Op("lt", (c, c), {}, q0))
        prog.body.append(loopir.Masked(q0, [loopir.Op("neg", (inner,), {}, out)], out))
        problems = loopir.verify(prog, parity=True)
        self.assertTrue(
            any("outside its masked scope" in p for p in problems), problems
        )
        prog.body.pop()
        prog.body.pop()
        # a body nested in the one that made the value sees it too
        p1 = prog.value()
        p1.dims, p1.dtype = (x,), torch.bool
        m.body.append(loopir.Op("and_", (p0, p0), {}, p1))
        m.body.append(loopir.Masked(p1, [loopir.Op("neg", (inner,), {}, out)], out))
        self.assertEqual(loopir.verify(prog, parity=True), [])
        m.body.pop()
        m.body.pop()
        # the inner value escapes once a Masked under the predicate returns it
        prog.body.append(loopir.Masked(p0, [], inner, True))
        prog.body.append(loopir.Op("add", (inner, c), {}, out))
        problems = loopir.verify(prog, parity=True)
        self.assertEqual([p for p in problems if "masked scope" in p], [])
        prog.body.pop()
        prog.body.pop()
        # the direct path's result must be a load (its `other` is the load's)
        m.result = c
        self.assertTrue(
            any("direct result" in p for p in loopir.verify(prog, parity=True))
        )
        m.result = ld
        m.body[0].other = 0.0
        m.direct = False
        self.assertEqual(loopir.verify(prog, parity=True), [])
        m.body[0].other = 2.0
        self.assertTrue(
            any("where-path load" in p for p in loopir.verify(prog, parity=True))
        )
        m.body[0].other = 0.0
        m.body.append(loopir.Loop(loopir.Dim("a1", 8)))
        self.assertTrue(
            any("a loop opens inside" in p for p in loopir.verify(prog, parity=True))
        )

    def test_verify_looped_scan(self):
        # a looped scan: a Loop carry (init nan, not the identity), the
        # block's Scan along the loop dim, its LastLane, the Step predicate
        # and the where-pair (result, yield); verify accepts it, and refuses
        # a Step outside its loop, a LastLane keeping its axis, and a Scan
        # along a loop dim outside that loop
        x = loopir.Dim("x", 64)
        r = loopir.Dim("r0_", 8192)
        prog = loopir.Program("p", [x, r], grid=[loopir.GridDim(x)])
        inp = loopir.Param("in", "in", torch.float32, [64, 8192], [8192, 1])
        out = loopir.Param("out", "out", torch.float32, [64, 8192], [8192, 1])
        i_x, i_r = sympy.Symbol("i_x"), sympy.Symbol("i_r0_")

        def val(dims, dtype=torch.float32):
            v = prog.value()
            v.dims, v.dtype = dims, dtype
            return v

        init, acc, mask, ld, partial, last, first = (
            val((x,)),
            val((x,)),
            val((r,), torch.bool),
            val((x, r)),
            val((x, r)),
            val((x,)),
            val((), torch.bool),
        )
        acc_next, full, result, carry, res = (
            val((x,)),
            val((x, r)),
            val((x, r)),
            val((x,)),
            val((x,)),
        )
        lp = loopir.Loop(r, [acc], [init], [], [carry], [res])
        lp.body = [
            loopir.Mask(r, mask),
            loopir.Load(inp, i_r + 8192 * i_x, mask, 0.0, ld, True),
            loopir.Scan("sum", ld, r, partial),
            loopir.LastLane(partial, r, last),
            loopir.Step(r, first),
            loopir.Op("add", (acc, last), {}, acc_next),
            loopir.Op("add", (acc, partial), {}, full),
            loopir.Op("where", (first, full, partial), {}, result),
            loopir.Op("where", (first, acc_next, last), {}, carry),
            loopir.Store(out, i_r + 8192 * i_x, result, mask),
        ]
        prog.body = [loopir.Splat(float("nan"), [x], init, scan=True), lp]
        self.assertEqual(loopir.verify(prog, parity=True), [])
        self.assertIn("step r0_", prog.text())
        # Step hoisted out of the loop
        step = lp.body.pop(4)
        prog.body.insert(1, step)
        self.assertTrue(any("outside its loop" in p for p in loopir.verify(prog)))
        prog.body.pop(1)
        lp.body.insert(4, step)
        # LastLane keeping the axis
        last.dims = (x, r)
        self.assertTrue(
            any("last lane" in p and "dims" in p for p in loopir.verify(prog))
        )
        last.dims = (x,)
        # the Scan lifted ahead of the loop
        scan = lp.body.pop(2)
        prog.body.insert(1, scan)
        self.assertTrue(
            any(
                "scan sum" in p and "outside its loop" in p for p in loopir.verify(prog)
            )
        )

    def test_print_store_mode(self):
        # the store-cache and scatter rules key on a Store's mode: the
        # printer shows it (an index_put accumulate is `mode=atomic_add`)
        ind = sympy.Symbol("indirect0", integer=True, nonnegative=True)
        x = loopir.Dim("a0", 64)
        prog = loopir.Program("p", [x], grid=[loopir.GridDim(x)])
        out = loopir.Param("out", "out", torch.float32, [1024], [1])
        idx, v, m = (prog.value() for _ in range(3))
        for t in (idx, v):
            t.dims, t.dtype = (x,), torch.float32
        m.dims, m.dtype = (x,), torch.bool
        prog.indirect[ind] = idx
        prog.body = [
            loopir.Op("constant", (1.0, torch.float32), {}, v),
            loopir.Op("indirect_indexing", (v,), {}, idx),
            loopir.Mask(x, m),
            loopir.Store(out, ind, v, m, "atomic_add"),
            loopir.Store(out, sympy.Symbol("i_l0"), v, None, None),
        ]
        lines = prog.text().splitlines()
        self.assertEqual(
            lines[-2].strip(), f"store out[indirect0] = {v}, mask={m}, mode=atomic_add"
        )
        self.assertEqual(lines[-1].strip(), f"store out[i_l0] = {v}")

    def test_verify_scatter_storage_rules(self):
        # a scattered storage (gathered address or a store mode) is never
        # loaded and stored exactly once; the mode is None or atomic_add
        ind = sympy.Symbol("indirect0", integer=True, nonnegative=True)
        x = loopir.Dim("a0", 64)
        prog = loopir.Program("p", [x], grid=[loopir.GridDim(x)])
        out = loopir.Param("out", "out", torch.float32, [1024], [1])
        idx, v, g = (prog.value() for _ in range(3))
        for t in (idx, v, g):
            t.dims, t.dtype = (x,), torch.float32
        prog.indirect[ind] = idx
        prog.body = [
            loopir.Op("constant", (1.0, torch.float32), {}, v),
            loopir.Op("indirect_indexing", (v,), {}, idx),
            loopir.Store(out, ind, v, None, "atomic_add"),
        ]
        self.assertEqual(loopir.verify(prog, parity=True), [])
        prog.body.append(loopir.Load(out, sympy.Symbol("i_l0"), None, 0.0, g, False))
        self.assertTrue(
            any("read after" in p for p in loopir.verify(prog, parity=True)),
            loopir.verify(prog, parity=True),
        )
        prog.body.pop()
        prog.body.insert(0, loopir.Load(out, sympy.Symbol("i_l0"), None, 0.0, g, False))
        self.assertTrue(
            any(
                "which the program loads" in p for p in loopir.verify(prog, parity=True)
            )
        )
        prog.body.pop(0)
        prog.body.append(loopir.Store(out, sympy.Symbol("i_l0"), v, None, None))
        self.assertTrue(
            any(
                "stored again after a scatter" in p
                for p in loopir.verify(prog, parity=True)
            )
        )
        prog.body.pop()
        prog.body[-1].mode = "atomic_max"
        self.assertTrue(
            any("mode atomic_max" in p for p in loopir.verify(prog, parity=True))
        )
        # an atomic add at an affine address, read back at that address behind
        # a fence: the memory holds the sum, so the read is a Load (the
        # lowering never serves it from its store cache) and verify flags it;
        # the same program with a plain store is the legal fenced read-back
        i = sympy.Symbol("i_l0")
        prog.body = [
            loopir.Op("constant", (1.0, torch.float32), {}, v),
            loopir.Store(out, i, v, None, "atomic_add"),
            loopir.Barrier(out, i, None),
            loopir.Load(out, i, None, 0.0, g, False),
        ]
        self.assertTrue(
            any("read after" in p for p in loopir.verify(prog, parity=True)),
            loopir.verify(prog, parity=True),
        )
        prog.body[1].mode = None
        self.assertEqual(loopir.verify(prog, parity=True), [])

    def test_verify_grid_rules(self):
        # Dim 4/4: what a dim is comes off the program. A Loop over a grid
        # dim needs its GridDim chunked; a Reduce over a grid dim needs the
        # chunk and a result not spanning it.
        x, r = loopir.Dim("x", 64), loopir.Dim("r0_", 8)
        prog = loopir.Program("p", [x, r], grid=[loopir.GridDim(x)])
        self.assertEqual([prog.kind(x), prog.kind(r)], ["grid", "tile"])
        v, red = prog.value(), prog.value()
        v.dtype = red.dtype = torch.float32
        v.dims, red.dims = (x, r), (r,)
        prog.body = [
            loopir.Op("constant", (1.0, torch.float32), {}, v),
            loopir.Reduce("sum", v, [x], red),
        ]
        problems = loopir.verify(prog, parity=True)
        self.assertIn("sum %2: grid dim x[64] has no chunk", problems)
        prog.body.append(loopir.Loop(x))
        self.assertIn("loop x[64]: a grid dim with no chunk", loopir.verify(prog))
        prog.grid = [loopir.GridDim(x, 16)]
        self.assertEqual([prog.kind(x), prog.chunk_of(x)], ["grid", 16])
        self.assertEqual(prog.loop_dims(), OrderedSet([x]))
        ws = loopir.Param("buf0_partial", "workspace", torch.float32, [4, 8])
        prog.partials["buf0"] = loopir.Partial("buf0", ws, "sum", torch.float32)
        prog.body.append(loopir.Store(ws, sympy.Integer(0), red, None))
        problems = loopir.verify(prog, parity=True)
        self.assertFalse(any("grid dim" in p for p in problems), problems)
        red.dims = (x, r)
        self.assertIn(
            "sum %2: result spans grid dim x[64]", loopir.verify(prog, parity=True)
        )

    def test_verify_loop_store_and_slot_rules(self):
        # Dim 5: no Loop over d inside a Loop over d; an unmasked Store across
        # a dim the program masks; a workspace store carries the chunk slot;
        # a Reduce over a chunked grid dim reaches a Partial
        x, r = loopir.Dim("x", 64), loopir.Dim("r0_", 8)
        ix, ir = loopir.Index("x", x), loopir.Index("r0_", r)
        grid = [loopir.GridDim(x, 16)]
        prog = loopir.Program("p", [x, r], indices=[ix, ir], grid=grid)
        outer = loopir.Loop(x)
        outer.body.append(loopir.Loop(x))
        prog.body = [outer]
        self.assertIn("loop x[64]: nested in a loop over x[64]", loopir.verify(prog))
        m, v = prog.value(), prog.value()
        m.dtype, m.dims = torch.bool, (r,)
        v.dtype, v.dims = torch.float32, (r,)
        out = loopir.Param("buf0", "out", torch.float32, [8])
        st = loopir.Store(out, ir.sym, v, None)
        prog.body = [
            loopir.Mask(r, m),
            loopir.Op("constant", (1.0, torch.float32), {}, v),
            st,
        ]
        self.assertIn("store buf0: unmasked across tailed r0_[8]", loopir.verify(prog))
        st.mask = m
        self.assertFalse(any("unmasked" in p for p in loopir.verify(prog)))
        ws = loopir.Param("buf0_partial", "workspace", torch.float32, [4, 8])
        prog.body.append(loopir.Store(ws, ir.sym, v, m))
        self.assertIn(
            "store buf0_partial: no chunk slot i_x // 16", loopir.verify(prog)
        )
        prog.body[-1].index = ir.sym + 8 * FloorDiv(ix.sym, 16)
        self.assertFalse(any("chunk slot" in p for p in loopir.verify(prog)))
        red = prog.value()
        red.dtype, red.dims = torch.float32, (r,)
        v.dims = (x, r)
        prog.body[1:] = [loopir.Reduce("sum", v, [x], red)]
        problems = loopir.verify(prog)
        self.assertIn(f"sum {red}: over grid dim x[64] with no Partial", problems)
        prog.partials["buf0"] = loopir.Partial("buf0", ws, "sum", torch.float32)
        prog.body.append(loopir.Store(ws, ir.sym + 8 * FloorDiv(ix.sym, 16), red, m))
        self.assertFalse(any("Partial" in p for p in loopir.verify(prog)))

    def test_index_repr(self):
        d = loopir.Dim("a0", 64)
        self.assertEqual(repr(loopir.Index("x0", d)), "x0=a0")
        self.assertEqual(repr(loopir.Index("x1", d, 8, 4)), "x1=(a0//8)%4")

    def test_tuple_statements_print(self):
        tile = loopir.Dim("a2", 256)
        prog = loopir.Program("p", [tile])
        v = [prog.value() for _ in range(7)]
        acc, out = (v[0], v[1], v[2]), (v[3], v[4], v[5])
        prog.body = [
            loopir.Splat((0.0, 0.0, 0.0), [tile], acc),
            loopir.Reduce("welford_combine", acc, [tile], out),
        ]
        self.assertEqual(loopir.verify(prog, parity=True), [])
        line = "%4, %5, %6 = welford_combine(%1, %2, %3, tile axes [a2[256]])"
        self.assertIn(line, str(prog))

    def test_general_recurrence_is_expressible(self):
        # an EMA across the sequential dim: loop state that is not a reduction
        # fold (no Fold, no identity), carried as an explicit iter arg
        g, seq, tile = (
            loopir.Dim("a0", 64),  # no tensor axis: a scalar grid dim
            loopir.Dim("a1", 128),
            loopir.Dim("a2", 256),
        )
        ig, iseq, itile = (loopir.Index(d.name, d) for d in (g, seq, tile))
        x = loopir.Param("arg0_1", "in", torch.float32, [64, 128, 256])
        y = loopir.Param("buf0", "out", torch.float32, [64, 256])
        prog = loopir.Program(
            "ema", [g, seq, tile], [x, y], [ig, iseq, itile], grid=[loopir.GridDim(g)]
        )
        v = [prog.value() for _ in range(8)]
        lp = loopir.Loop(
            seq, iter_args=[v[1]], inits=[v[0]], yields=[v[5]], results=[v[6]]
        )
        lp.body = [
            loopir.Load(
                x, 256 * iseq.sym + 32768 * ig.sym + itile.sym, None, 0.0, v[2]
            ),
            loopir.Op("constant", (0.9, torch.float32), {}, v[3]),
            loopir.Op("mul", (v[1], v[3]), {}, v[4]),
            loopir.Op("add", (v[4], v[2]), {}, v[5]),
        ]
        prog.body = [
            loopir.Splat(0.0, [tile], v[0]),
            lp,
            loopir.Reduce("sum", v[6], [seq], v[7]),
            loopir.Store(y, 256 * ig.sym + itile.sym, v[7], None),
        ]
        self.assertExpectedInline(
            str(prog),
            """\
program ema grid [a0[64]] dims [a0[64], a1[128], a2[256]]
  in arg0_1: torch.float32[64, 128, 256]
  out buf0: torch.float32[64, 256]
  %1 = splat(0.0, dims [a2[256]])
  loop a1[128] iter(%2 = %1) -> %7:
    %3 = load arg0_1[32768*i_a0 + 256*i_a1 + i_a2]
    %4 = constant(0.9, torch.float32)
    %5 = mul(%2, %4)
    %6 = add(%5, %3)
    yield %6
  %8 = sum(%7, tile axes [a1[128]])
  store buf0[256*i_a0 + i_a2] = %8""",
        )
        n = loopir.uses(prog.body)
        self.assertEqual((n[v[0]], n[v[1]], n[v[5]], n[v[6]]), (1, 1, 1, 1))
        self.assertEqual(n[v[7]], 1)


if __name__ == "__main__":
    if HAS_GPU and IS_H100:
        run_tests()
    else:
        # the LoopIR tests need no device
        unittest.main(defaultTest="TestLoopIR")
