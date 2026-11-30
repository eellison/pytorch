# Owner(s): ["module: inductor"]

import importlib
import inspect
import re
import unittest

import sympy

import torch
from torch._inductor.schedule_tree import loopir, structure
from torch._inductor.schedule_tree.legality import (
    check_edge,
    identity_map,
    strided_write,
)
from torch._inductor.schedule_tree.structure import (
    _norm_div,
    Cmp,
    Kernel,
    Member,
    terms,
    WHOLE,
)
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.virtualized import V
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.inductor_utils import HAS_GPU, IS_H100
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv, ModularIndexing
from torch.utils._sympy.value_ranges import ValueRanges


# ---------------------------------------------------------------- legality (no compile)


class _FakeGraph:
    def __init__(self):
        self.sizevars = SizeVarAllocator(ShapeEnv())

    def get_dtype(self, name):
        return torch.float32


d0, d1, d2 = sympy.symbols("d0 d1 d2", integer=True, nonnegative=True)


def _node(name, pw, rd, reads, writes, rtype=None):
    return Member(name, dict(list(pw) + list(rd)), len(pw), reads, writes, rtype)


@instantiate_parametrized_tests
class TestScheduleTreeLegality(TestCase):
    def setUp(self):
        super().setUp()
        ctx = V.set_graph_handler(_FakeGraph())
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def _kernel(self, members):
        return Kernel(members)

    def test_neighbour_read_rejected(self):
        k = self._kernel(
            [
                _node("op0", [(d0, 1024)], [], [("x", d0)], [("y", d0)]),
                _node(
                    "op1", [(d0, 1023)], [], [("y", d0), ("y", d0 + 1)], [("out", d0)]
                ),
            ]
        )
        self.assertIsNotNone(k.error)

    def test_window_read_rejected(self):
        k = self._kernel(
            [
                _node("op0", [(d0, 1024)], [], [("x", d0)], [("y", d0)]),
                _node(
                    "op1",
                    [(d0, 1000), (d1, 25)],
                    [],
                    [("y", d0 + d1)],
                    [("out", 25 * d0 + d1)],
                ),
            ]
        )
        self.assertIsNotNone(k.error)

    def test_reduction_result_read_at_next_row_rejected(self):
        k = self._kernel(
            [
                _node(
                    "op0",
                    [(d0, 64)],
                    [(d1, 128)],
                    [("x", 128 * d0 + d1)],
                    [("s", d0)],
                    "sum",
                ),
                _node(
                    "op1",
                    [(d0, 63), (d1, 128)],
                    [],
                    [("x", 128 * d0 + d1), ("s", d0 + 1)],
                    [("out", 128 * d0 + d1)],
                ),
            ]
        )
        self.assertIsNotNone(k.error)

    @parametrize("offset,extent,legal", [(96, 160, True), (200, 96, False)])
    def test_affine_subrange(self, offset, extent, legal):
        k = self._kernel(
            [
                _node(
                    "op0",
                    [(d0, 64)],
                    [(d1, 256)],
                    [("x", 256 * d0 + d1)],
                    [("s", d0)],
                    "sum",
                ),
                _node(
                    "op1",
                    [(d0, 64), (d1, 256)],
                    [],
                    [("x", 256 * d0 + d1), ("s", d0)],
                    [("y", 256 * d0 + d1)],
                ),
                _node(
                    "op2",
                    [(d0, 64), (d1, extent)],
                    [],
                    [("y", 256 * d0 + d1 + offset)],
                    [("out", extent * d0 + d1)],
                ),
            ]
        )
        self.assertEqual(k.error is None, legal, k.error)

    def _scan(self, consumer, rtype="custom"):
        # a cumsum over rows of 512: a reduction member whose write addresses
        # its reduce var (one element per lane)
        producer = _node(
            "op0",
            [(d0, 32)],
            [(d1, 512)],
            [("x", 512 * d0 + d1)],
            [("y", 512 * d0 + d1)],
            rtype,
        )
        return self._kernel([producer, consumer])

    def test_scan_write_identity_read(self):
        # the consumer reads the scan's output at its own lane: a reduced
        # write slot, identity maps, no recompute
        k = self._scan(
            _node(
                "op1",
                [(d0, 32), (d1, 512)],
                [],
                [("y", 512 * d0 + d1)],
                [("z", 512 * d0 + d1)],
            )
        )
        self.assertIsNone(k.error, k.error)
        p, rmaps = k.read_maps[("op1", "y")]
        self.assertTrue(all(identity_map(rm) for rm in rmaps.values()))
        self.assertNotIn("recompute:op1.y", k.moves)
        _, slots, _ = strided_write(p, 512 * d0 + d1, k.cmp)
        self.assertEqual([a for _, _, a in slots], ["l1", "l0"])

    def test_scan_write_shared_atom_pins_the_lane(self):
        # under Inductor's node schedule the consumer sits in the scan's loop
        # (the atom is shared): rule 3 pins the slot to the consumer's own
        # digit, so a broadcast read of lane 5 declines
        k = self._scan(
            _node(
                "op1",
                [(d0, 32), (d1, 512)],
                [],
                [("y", 512 * d0 + 5)],
                [("z", 512 * d0 + d1)],
            )
        )
        shared = OrderedSet(["l0", "l1"])
        err, _ = check_edge(k.by_name["op1"], k.by_name["op0"], "y", shared, k.cmp)
        self.assertIn("at another program's coordinate on shared atom l1", err or "")
        ok = _node(
            "op2",
            [(d0, 32), (d1, 512)],
            [],
            [("y", 512 * d0 + d1)],
            [("z", 512 * d0 + d1)],
        )
        k = self._scan(ok)
        err, _ = check_edge(k.by_name["op2"], k.by_name["op0"], "y", shared, k.cmp)
        self.assertIsNone(err, err)

    @parametrize(
        "name,pw,index",
        [
            ("shift", [(d0, 32), (d1, 511)], 512 * d0 + d1 + 1),
            ("fixed_lane", [(d0, 32)], 512 * d0 + 5),
        ],
        name_fn=lambda name, pw, index: name,
    )
    def test_scan_write_other_lane_declines(self, name, pw, index):
        # the tree's own plan puts the consumer in a sibling loop (the atom is
        # not shared); a read at any lane but its own would recompute a scan
        write = d0 if len(pw) == 1 else 511 * d0 + d1
        k = self._scan(_node("op1", pw, [], [("y", index)], [("z", write)]))
        self.assertIn("along op0's scanned atom l1 at another lane", k.error or "")

    def test_reduction_write_has_no_reduced_slot(self):
        # a reduction's store addresses its parallel digits only
        k = self._kernel(
            [
                _node(
                    "op0",
                    [(d0, 32)],
                    [(d1, 512)],
                    [("x", 512 * d0 + d1)],
                    [("y", d0)],
                    "sum",
                ),
                _node(
                    "op1",
                    [(d0, 32), (d1, 512)],
                    [],
                    [("y", d0)],
                    [("z", 512 * d0 + d1)],
                ),
            ]
        )
        self.assertIsNone(k.error, k.error)
        _, slots, _ = strided_write(k.by_name["op0"], d0, k.cmp)
        self.assertEqual([a for _, _, a in slots], ["l0"])

    def _padded(self, consumer, write=5312 * d0 + d1):
        # a [204, 5304] intermediate at Inductor's padded stride 5312
        producer = _node(
            "op0", [(d0, 204), (d1, 5304)], [], [("x", 5304 * d0 + d1)], [("y", write)]
        )
        return self._kernel([producer, consumer])

    def test_padded_write_identity(self):
        # pyhpc / BERT: read back at the write's own index; identity map on
        # both slots, the padded digit linked by the size default
        k = self._padded(
            _node(
                "op1",
                [(d0, 204), (d1, 5304)],
                [],
                [("y", 5312 * d0 + d1)],
                [("z", 5304 * d0 + d1)],
            )
        )
        self.assertIsNone(k.error, k.error)
        _, rmaps = k.read_maps[("op1", "y")]
        self.assertTrue(all(identity_map(rm) for rm in rmaps.values()))
        self.assertNotIn("recompute:op1.y", k.moves)

    @parametrize(
        "name,pw,index",
        [
            ("dense_view", [(d0, 204), (d1, 5304)], 5304 * d0 + d1),
            ("padded_width", [(d0, 204), (d1, 5312)], 5312 * d0 + d1),
            ("subrange_into_gap", [(d0, 204), (d1, 5300)], 5312 * d0 + d1 + 8),
            ("flat", [(d0, 204 * 5312)], d0),
        ],
        name_fn=lambda name, pw, index: name,
    )
    def test_padded_write_reads_gap(self, name, pw, index):
        # the gap is never written: a read decoded into it exceeds the slot
        # below the padded boundary, which no longer merges with the next
        write = d0 if len(pw) == 1 else pw[1][1] * d0 + d1
        k = self._padded(_node("op1", pw, [], [("y", index)], [("z", write)]))
        self.assertIn("reads y past atom l1", k.error or "")

    def test_padded_write_subrange(self):
        # columns [8, 5304) of the padded buffer: legal, a recompute map with
        # the offset on the column slot
        k = self._padded(
            _node(
                "op1",
                [(d0, 204), (d1, 5296)],
                [],
                [("y", 5312 * d0 + d1 + 8)],
                [("z", 5296 * d0 + d1)],
            )
        )
        self.assertIsNone(k.error, k.error)
        self.assertIn("recompute:op1.y", k.moves)
        _, rmaps = k.read_maps[("op1", "y")]
        (rm,) = rmaps.values()
        self.assertEqual(sorted(str(off) for off, _, _, _ in rm.values()), ["0", "8"])

    def test_padded_write_flat_dense_merges(self):
        # the dense counterpart of the flat consumer: both slots merge
        k = self._padded(
            _node("op1", [(d0, 204 * 5304)], [], [("y", d0)], [("z", d0)]),
            write=5304 * d0 + d1,
        )
        self.assertIsNone(k.error, k.error)

    def test_padded_write_view3d(self):
        # demucs: a (4, 8, 1500) write at strides (12032, 1504, 1), the middle
        # boundary dense, read through a (32, 1500) view
        k = self._kernel(
            [
                _node(
                    "op0",
                    [(d0, 4), (d1, 8), (d2, 1500)],
                    [],
                    [("x", 12000 * d0 + 1500 * d1 + d2)],
                    [("y", 12032 * d0 + 1504 * d1 + d2)],
                ),
                _node(
                    "op1",
                    [(d0, 32), (d1, 1500)],
                    [],
                    [("y", 1504 * d0 + d1)],
                    [("z", 1500 * d0 + d1)],
                ),
            ]
        )
        self.assertIsNone(k.error, k.error)
        _, rmaps = k.read_maps[("op1", "y")]
        self.assertTrue(all(identity_map(rm) for rm in rmaps.values()))

    def test_padded_write_stride2(self):
        # a stride-2 innermost write: the same addresses decode, an odd offset
        # falls between the strides, a unit-stride read fits no slot
        def pair(read):
            return self._kernel(
                [
                    _node(
                        "op0",
                        [(d0, 64), (d1, 100)],
                        [],
                        [("x", 100 * d0 + d1)],
                        [("y", 256 * d0 + 2 * d1)],
                    ),
                    _node(
                        "op1",
                        [(d0, 64), (d1, 100)],
                        [],
                        [("y", read)],
                        [("z", 100 * d0 + d1)],
                    ),
                ]
            )

        self.assertIsNone(pair(256 * d0 + 2 * d1).error)
        self.assertIn(
            "between the write's strides (offset 1)", pair(256 * d0 + 2 * d1 + 1).error
        )
        k = self._kernel(
            [
                _node(
                    "op0",
                    [(d0, 64), (d1, 100)],
                    [],
                    [("x", 100 * d0 + d1)],
                    [("y", 256 * d0 + 2 * d1)],
                ),
                _node(
                    "op1",
                    [(d0, 64), (d1, 200)],
                    [],
                    [("y", 256 * d0 + d1)],
                    [("z", 200 * d0 + d1)],
                ),
            ]
        )
        self.assertIn("fits no write slot", k.error)

    def test_padded_write_overlap(self):
        # strides below the span of the lower slot: not injective, by name
        k = self._kernel(
            [
                _node(
                    "op0",
                    [(d0, 64), (d1, 8)],
                    [],
                    [("x", 8 * d0 + d1)],
                    [("y", 4 * d0 + d1)],
                ),
                _node(
                    "op1",
                    [(d0, 64), (d1, 8)],
                    [],
                    [("y", 4 * d0 + d1)],
                    [("z", 8 * d0 + d1)],
                ),
            ]
        )
        self.assertIn(
            "write strides not provably disjoint at loop var l0 (stride 4 below 8)",
            k.error,
        )

    def test_padded_write_symbolic(self):
        # a dynamic row of s columns padded to 32*ceil(s/32): identity legal,
        # the dense view declined, no guard added
        g, s = self._symbolic_graph()
        stride = 32 * FloorDiv(s + 31, 32)
        with V.set_graph_handler(g):
            for read, legal in ((stride * d0 + d1, True), (s * d0 + d1, False)):
                k = Kernel(
                    [
                        _node(
                            "op0",
                            [(d0, 64), (d1, s)],
                            [],
                            [("x", s * d0 + d1)],
                            [("y", stride * d0 + d1)],
                        ),
                        _node(
                            "op1",
                            [(d0, 64), (d1, s)],
                            [],
                            [("y", read)],
                            [("z", s * d0 + d1)],
                        ),
                    ]
                )
                self.assertEqual(k.error is None, legal, k.error)
        self.assertEqual(g.sizevars.shape_env.guards, [])

    def test_q4_column_cast_not_in_row_chunk_kernel(self):
        # col-amax partial over row chunks, its finalize, and the column cast:
        # legal with column-owning programs, illegal on the row-chunk grid
        # (the cast would read a column amax other programs have not finished)
        with V.set_graph_handler(_FakeGraph()):
            k = Kernel(
                [
                    _node(
                        "op2",
                        [(d0, 32), (d1, 4096)],
                        [(d2, 128)],
                        [("x", 524288 * d0 + d1 + 4096 * d2)],
                        [("buf2", 4096 * d0 + d1)],
                        "max",
                    ),
                    _node(
                        "op3",
                        [(d0, 4096)],
                        [(d1, 32)],
                        [("buf2", d0 + 4096 * d1)],
                        [("buf3", d0)],
                        "max",
                    ),
                    _node(
                        "op4",
                        [(d0, 4096), (d1, 4096)],
                        [],
                        [("x", d0 + 4096 * d1), ("buf3", d0)],
                        [("buf4", 4096 * d0 + d1)],
                    ),
                ]
            )
            self.assertIsNone(k.error, k.error)
            chunk = k.by_name["op2"].parallel[0]
            self.assertEqual(k.sizes[chunk], 32)
            k.replan([chunk])
            self.assertIsNotNone(k.error)

    def test_masked_split_static(self):
        # 1000 rows in chunks of 128: the lowering's split column sum covers
        # 8 * 128 = 1024 rows and masks the tail; every row member is refined
        # to (chunk, row) with the ceil top, including op2, which touches none
        # of the split member's buffers
        k = self._kernel(
            [
                _node(
                    "op0",
                    [(d0, 1000)],
                    [(d1, 96)],
                    [("x", 96 * d0 + d1)],
                    [("s", d0)],
                    "sum",
                ),
                _node(
                    "op1",
                    [(d0, 8), (d1, 96)],
                    [(d2, 128)],
                    [("x", 12288 * d0 + d1 + 96 * d2), ("s", 128 * d0 + d2)],
                    [("part", 96 * d0 + d1)],
                    "sum",
                ),
                _node(
                    "op2",
                    [(d0, 1000), (d1, 96)],
                    [],
                    [("s", d0), ("w", d1)],
                    [("y", 96 * d0 + d1)],
                ),
            ]
        )
        self.assertIsNone(k.error, k.error)
        self.assertEqual([k.sizes[a] for a in k.grid], [8])
        for name in ("op0", "op2"):
            m = k.by_name[name]
            self.assertEqual(list(m.bounded), [d0])
            self.assertEqual(m.var_digits[d0], [(1, 128), (128, 1024)])
        self.assertEqual(list(k.by_name["op1"].bounded), [])

    @parametrize("rows", [30001, None])  # None: dynamic
    def test_masked_split_move(self, rows):
        # the split move on an unsplit column sum: 64-row chunks with a ceil
        # top, static ragged and dynamic (where 64 < rows is not provable)
        g = _FakeGraph()
        if rows is None:
            rows = sympy.Symbol("s7", integer=True, positive=True)
            g.sizevars.shape_env.var_to_range[rows] = ValueRanges(2, 10**9)
        with V.set_graph_handler(g):
            k = Kernel(
                [
                    _node(
                        "op0",
                        [(d0, rows)],
                        [(d1, 768)],
                        [("x", 768 * d0 + d1)],
                        [("buf0", d0)],
                        "sum",
                    ),
                    _node(
                        "op1",
                        [(d0, 768)],
                        [(d1, rows)],
                        [("x", d0 + 768 * d1), ("buf0", d1)],
                        [("buf1", d0)],
                        "sum",
                    ),
                ],
                split={("op1", 1): 64},  # op1's var 1 is d1
                grid_reduced={"op1": d1},
            )
        self.assertIsNone(k.error, k.error)
        chunks = FloorDiv(rows + 63, 64)
        self.assertEqual(len(k.grid), 1)
        self.assertEqual(k.sizes[k.grid[0]], chunks)
        for name in ("op0", "op1"):
            m = k.by_name[name]
            v = d0 if name == "op0" else d1
            self.assertEqual(list(m.bounded), [v])
            self.assertEqual(m.var_digits[v], [(1, 64), (64, 64 * chunks)])
        self.assertEqual(k.by_name["op1"].grid_reduced, [k.grid[0]])
        self.assertEqual(k.finalize, {k.grid[0]: "wrapper"})
        if rows == 30001:
            self.assertExpectedInline(
                k.show(),
                """\
loop vars {'l0': 64, 'l1': 469, 'l2': 768} grid ['l1'] finalize {'l1': 'wrapper'}
moves ['split:op1.d1', 'grid_reduce:op1.l1']
split node var op1.d1 -> (l1[469], l0[64])
  loop l0[64]:
    loop l2[768]:
      op0 (sum; par=['l1', 'l0'] red=['l2'])
    loop l2[768]:
      op1 (sum; par=['l2'] red=['l0'] red@grid=['l1'])""",
            )

    def test_dynamic_ceil_split(self):
        # rows [s] against the lowering's 256-way split with a ceil block B
        g = _FakeGraph()
        s = sympy.Symbol("s77", integer=True, positive=True)
        g.sizevars.shape_env.var_to_range[s] = ValueRanges(2, 10**9)
        B = FloorDiv(s + 255, 256)
        with V.set_graph_handler(g):
            k = Kernel(
                [
                    _node(
                        "op0",
                        [(d0, s)],
                        [(d1, 768)],
                        [("x", 768 * d0 + d1)],
                        [("buf0", d0)],
                        "sum",
                    ),
                    _node(
                        "op1",
                        [(d0, 256), (d1, 768)],
                        [(d2, B)],
                        [
                            ("x", 768 * B * d0 + d1 + 768 * d2),
                            ("buf0", B * d0 + d2),
                            ("w", d1),
                        ],
                        [("buf1", 768 * d0 + d1)],
                        "sum",
                    ),
                ]
            )
        self.assertIsNone(k.error, k.error)
        self.assertEqual(len(k.grid), 1)
        self.assertEqual(k.sizes[k.grid[0]], 256)
        self.assertEqual(list(k.by_name["op0"].bounded), [d0])

    def _symbolic_graph(self):
        g = _FakeGraph()
        s = sympy.Symbol("s77", integer=True, positive=True)
        g.sizevars.shape_env.var_to_range[s] = ValueRanges(2, 10**9)
        return g, s

    def test_symbolic_radix_terms(self):
        # ModularIndexing(p0*s + p2, 1, 1225*s) with p2 < s never wraps: the
        # mod is the identity, proved on the sum of the spans, no guard added
        g, s = self._symbolic_graph()
        index = 384 * ModularIndexing(d0 * s + d2, 1, 1225 * s) + d1
        ranges = {d0: 1225, d1: 384, d2: s}
        with V.set_graph_handler(g):
            cmp = Cmp()
            ts, const = terms(index, [d0, d1, d2], ranges, cmp)
            self.assertEqual(const, 0)
            self.assertEqual(
                {t.var: t.stride for t in ts}, {d0: 384 * s, d1: 1, d2: 384}
            )
            self.assertEqual(
                _norm_div(FloorDiv(2 * d0 + 1, 2 * s), OrderedSet([d0]), cmp),
                FloorDiv(d0, s),
            )
            # a wrapped read of a ceil-chunked split reduction still declines
            chunk = FloorDiv(1225 * s + 9, 10)
            wrapped = ModularIndexing(d0 * chunk + d2, 1, 1225 * s)
            with self.assertRaisesRegex(NotImplementedError, "non-separable"):
                terms(wrapped, [d0, d2], {d0: 10, d2: chunk}, cmp)
        self.assertEqual(g.sizevars.shape_env.guards, [])

    def test_symbolic_place_split(self):
        # a transpose through a symbolic radix: op1 splits d0 at place s and
        # legality digitizes FloorDiv(d0, s) / ModularIndexing(d0, 1, s)
        g, s = self._symbolic_graph()
        with V.set_graph_handler(g):
            k = Kernel(
                [
                    _node("op0", [(d0, 8 * s)], [], [("x", d0)], [("y", d0)]),
                    _node(
                        "op1",
                        [(d0, 8 * s)],
                        [],
                        [("y", d0)],
                        [("z", 8 * ModularIndexing(d0, 1, s) + FloorDiv(d0, s))],
                    ),
                ]
            )
        self.assertIsNone(k.error, k.error)
        self.assertEqual(sorted(map(str, k.sizes.values()), key=str), ["8", "s77"])
        self.assertEqual(g.sizevars.shape_env.guards, [])

    def test_symbolic_stride_spread_over_terms(self):
        # (128*p0 + p1)*(A + 1)*(B + 1) + p2 expands to several monomials per
        # var; terms() keeps one stride per var (test_batch_norm_2d_2 dynamic)
        g, s = self._symbolic_graph()
        s2 = sympy.Symbol("s53", integer=True, positive=True)
        g.sizevars.shape_env.var_to_range[s2] = ValueRanges(2, 10**9)
        hw = (FloorDiv(s - 1, 2) + 1) * (FloorDiv(s2 - 1, 2) + 1)
        with V.set_graph_handler(g):
            ts, const = terms(
                (128 * d0 + d1) * hw + d2, [d0, d1, d2], {d0: s, d1: 128, d2: hw}, Cmp()
            )
        self.assertEqual(const, 0)
        self.assertEqual({t.var: t.stride for t in ts}, {d0: 128 * hw, d1: hw, d2: 1})

    def test_opaque_read_keeps_the_kernel(self):
        # a read that does not separate (a wrapped expression of two node vars
        # with a symbolic modulus) is opaque: no breakpoints, the node still
        # unifies on its other accesses; the same read of an in-kernel producer
        # is refused by name, and an opaque write declines the member
        g, s = self._symbolic_graph()
        wrapped = ModularIndexing(320 * d0 + d1, 1, s) + 1225 * FloorDiv(
            320 * d0 + d1, s
        )
        with V.set_graph_handler(g):
            m = _node(
                "op1",
                [(d0, 4), (d1, 320)],
                [],
                [("x", wrapped), ("w", d1)],
                [("y", 320 * d0 + d1)],
            )
            self.assertIsNone(m.bad)
            k = Kernel([m])
            self.assertIsNone(k.error, k.error)
            # single-member input reads are opaque whether or not they parse
            self.assertEqual([a.opaque for a in m.accesses], [True, True, False])
            self.assertEqual(list(m.inconsistent), [])
            self.assertEqual(sorted(map(str, k.sizes.values())), ["320", "4"])
            k2 = Kernel(
                [
                    _node(
                        "op0",
                        [(d0, 4), (d1, 320)],
                        [],
                        [("a", 320 * d0 + d1)],
                        [("x", 320 * d0 + d1)],
                    ),
                    _node(
                        "op1",
                        [(d0, 4), (d1, 320)],
                        [],
                        [("x", wrapped)],
                        [("y", 320 * d0 + d1)],
                    ),
                ]
            )
            self.assertIn("through an opaque index", k2.error or "")
            bad = _node("op2", [(d0, 4), (d1, 320)], [], [("x", d1)], [("y", wrapped)])
            self.assertIn("non-separable", bad.bad or "")
        self.assertEqual(g.sizevars.shape_env.guards, [])

    def test_only_linking_reads_are_parsed(self):
        # a read links members when its buffer is written in the kernel or
        # read by two or more of them (the mix-order pair through x); a
        # read only one member makes is opaque by construction
        with V.set_graph_handler(_FakeGraph()):
            k = Kernel(
                [
                    _node(
                        "op0",
                        [(d0, 1024)],
                        [(d1, 1024)],
                        [("x", 1024 * d1 + d0)],
                        [("a", d0)],
                        "sum",
                    ),
                    _node(
                        "op1",
                        [(d0, 1024)],
                        [(d1, 1024)],
                        [("x", 1024 * d0 + d1), ("w", d1)],
                        [("b", d0)],
                        "sum",
                    ),
                ]
            )
            self.assertIsNone(k.error, k.error)
            by = k.by_name
            self.assertEqual(
                [(a.buf, a.opaque) for a in by["op0"].accesses if not a.is_write],
                [("x", False)],
            )
            self.assertEqual(
                [(a.buf, a.opaque) for a in by["op1"].accesses if not a.is_write],
                [("x", False), ("w", True)],
            )

    def test_size_default_aligns_unlinked_members(self):
        # three split partials of a BN backward read their shared input through
        # opaque wrapped indices: no parsed link, so the size default renames
        # each member's private loop vars onto the first member's, iter to
        # iter and reduce to reduce; the group then has one grid and one loop
        g, s = self._symbolic_graph()
        chunk = FloorDiv(49 * s + 24, 25)
        wrapped = 2560 * ModularIndexing(d0 * chunk + d2, 1, 49 * s) + d1
        with V.set_graph_handler(g):
            ms = [
                _node(
                    f"op{i}",
                    [(d0, 25), (d1, 2560)],
                    [(d2, chunk)],
                    [("x", wrapped), (f"w{i}", d1)],
                    [(f"buf{i}", 2560 * d0 + d1)],
                    "sum",
                )
                for i in range(3)
            ]
            k = Kernel(ms)
        self.assertIsNone(k.error, k.error)
        self.assertEqual([m.parallel for m in ms], [ms[0].parallel] * 3)
        self.assertEqual([m.reduced for m in ms], [ms[0].reduced] * 3)
        self.assertEqual(len(k.sizes), 3)
        self.assertEqual(g.sizevars.shape_env.guards, [])

    def test_size_default_aligns_components(self):
        # REALIZER_SHAPES.md arm 1, GPT-J's rotary shape: two pointwise pairs,
        # each linked inside (op8 reads op5's buf5, op9 op7's buf7), linked to
        # each other only through the table read on the position var d1. The
        # k pair's three other atoms are held by two members, so they were
        # never "private"; the component takes the q pair's atoms through its
        # anchor op7, and the kernel is one grid
        from torch.utils._sympy.functions import ModularIndexing as MI

        def pair(q, a, b, c, tab_index):
            idx = 256 * d0 + 4096 * d1 + d2
            return [
                _node(
                    f"op{5 + 2 * q}",
                    [(d0, 16), (d1, 128), (d2, 256)],
                    [],
                    [(a, idx), ("tab", tab_index)],
                    [(b, idx)],
                ),
                _node(
                    f"op{8 + q}",
                    [(d0, 16), (d1, 128), (d2, 256)],
                    [],
                    [(b, idx)],
                    [(c, 32768 * d0 + 256 * d1 + d2)],
                ),
            ]

        with V.set_graph_handler(_FakeGraph()):
            tab = 64 * d1 + MI(d2, 2, 32)
            k = Kernel(
                pair(0, "buf4", "buf5", "buf8", tab)
                + pair(1, "buf6", "buf7", "buf9", tab)
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(
                sorted(m for m in k.moves if m.startswith("size_default")),
                ["size_default:op7", "size_default:op9"],
            )
            self.assertEqual(k.by_name["op7"].parallel, k.by_name["op5"].parallel)
            self.assertEqual(k.by_name["op9"].parallel, k.by_name["op8"].parallel)
            # Inductor's three node ranges: the table term no longer splits
            # the lane var (an input has no place of its own)
            self.assertEqual(len(k.grid), 3, k.show())
            # negative control: the k pair reads the table through d2 at the
            # position var's place (the shared atom sits elsewhere): no rename
            k = Kernel(
                pair(0, "buf4", "buf5", "buf8", tab)
                + pair(1, "buf6", "buf7", "buf9", 64 * d2 + MI(d1, 2, 32))
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(
                [m for m in k.moves if m.startswith("size_default")], [], k.show()
            )

    def test_size_default_pointwise_into_reduction(self):
        # REALIZER_SHAPES.md arm 2: a pointwise anchor whose flat chain is
        # the reference's iter chain followed by its reduce chain takes the
        # reduce loop var (Inductor's numel == numel * rnumel); no dependency
        # clause, placement decides inside-the-loop vs after it
        N, R = 512, 32000

        def sdm(k):
            return sorted(m for m in k.moves if m.startswith("size_default"))

        with V.set_graph_handler(_FakeGraph()):
            # LM loss: the pointwise's vocab digit is linked by nothing
            k = Kernel(
                [
                    _node("op0", [(d0, N)], [(d1, R)], [("t", d0)], [("s", d0)], "sum"),
                    _node(
                        "op1",
                        [(d0, N), (d1, R)],
                        [],
                        [("lsm", R * d0 + d1), ("t", d0), ("s", d0)],
                        [("o", R * d0 + d1)],
                    ),
                ]
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(sdm(k), ["size_default:op1 (r)"])
            self.assertEqual(
                k.by_name["op1"].parallel,
                k.by_name["op0"].parallel + k.by_name["op0"].reduced,
            )
            # BERT #001: a numel * rnumel pointwise with no dependency on the
            # reduction, the padded stride leaving its x digit unlinked
            k = Kernel(
                [
                    _node(
                        "op797",
                        [(d0, 20005), (d1, 2048)],
                        [],
                        [("buf1", d0 + 20032 * d1)],
                        [("buf797", 2048 * d0 + d1)],
                    ),
                    _node(
                        "op802",
                        [(d0, 20005)],
                        [(d1, 2048)],
                        [("buf1", d0 + 20032 * d1)],
                        [("buf802", d0)],
                        "sum",
                    ),
                    _node(
                        "op803", [(d0, 20005)], [], [("buf802", d0)], [("buf803", d0)]
                    ),
                ]
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(sdm(k), ["size_default:op797 (r)"])
            self.assertEqual(
                k.by_name["op797"].parallel,
                k.by_name["op802"].parallel + k.by_name["op802"].reduced,
            )
            # partial link (mobilenet_v3's shape): the outer reduce digit linked
            # through w, the inner one private; matched by flat place
            k = Kernel(
                [
                    _node(
                        "op0",
                        [(d0, 672)],
                        [(d1, 32), (d2, 49)],
                        [("x", 1568 * d0 + 49 * d1 + d2), ("w", d1)],
                        [("s", d0)],
                        "sum",
                    ),
                    _node(
                        "op1",
                        [(d0, 672), (d1, 32), (d2, 49)],
                        [],
                        [("y", 1568 * d0 + 49 * d1 + d2), ("w", d1), ("s", d0)],
                        [("o", 1568 * d0 + 49 * d1 + d2)],
                    ),
                ]
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(sdm(k), ["size_default:op1 (r)"])
            self.assertEqual(
                k.by_name["op1"].parallel,
                k.by_name["op0"].parallel + k.by_name["op0"].reduced,
            )
            # negative: a transposed epilogue (R outer, N inner) with no shared
            # read; Inductor's is_compatible refuses it, so no rename at all
            k = Kernel(
                [
                    _node("op0", [(d0, N)], [(d1, R)], [("t", d0)], [("s", d0)], "sum"),
                    _node(
                        "op1",
                        [(d0, R), (d1, N)],
                        [],
                        [("w", N * d0 + d1), ("s", d1)],
                        [("o", N * d0 + d1)],
                    ),
                ]
            )
            self.assertEqual(sdm(k), [], k.show())
            # negative: the reference would need a split ((2N, R/2) against
            # (N | R)): the residual, no rename
            k = Kernel(
                [
                    _node("op0", [(d0, N)], [(d1, R)], [("t", d0)], [("s", d0)], "sum"),
                    _node(
                        "op1",
                        [(d0, 2 * N), (d1, R // 2)],
                        [],
                        [("w", (R // 2) * d0 + d1)],
                        [("o", (R // 2) * d0 + d1)],
                    ),
                ]
            )
            self.assertEqual(sdm(k), [], k.show())
            # negative: a symbolic place Cmp.eq cannot prove: no rename, no guard
            s0, s1 = sympy.symbols("s0 s1", integer=True, positive=True)
            k = Kernel(
                [
                    _node(
                        "op0", [(d0, N)], [(d1, s0)], [("t", d0)], [("s", d0)], "sum"
                    ),
                    _node(
                        "op1",
                        [(d0, N), (d1, s1)],
                        [],
                        [("w", s1 * d0 + d1), ("s", d0)],
                        [("o", s1 * d0 + d1)],
                    ),
                ]
            )
            self.assertEqual(sdm(k), [], k.show())
            self.assertEqual(V.graph.sizevars.shape_env.guards, [])

    def test_input_has_no_base_point(self):
        # INDEX_EXPR_DIGITS.md: a buffer written outside the kernel has no
        # intrinsic place 1, so a term on an input refines its var only where
        # another access put a place inside its span. The rotary table term
        # (lo 2, hi 64 on a 256 var) and two flat readers of scale[p // 16]
        # keep whole vars, as Inductor's range tree does; in-kernel buffers,
        # a partial link and an aligned partner still split and link as before
        from torch.utils._sympy.functions import FloorDiv as FD, ModularIndexing as MI

        p0, p1, q0, q1 = sympy.symbols("p0 p1 q0 q1", integer=True, nonnegative=True)

        def digits(k, name, v):
            return [(str(p), str(q)) for p, q in k.by_name[name].var_digits[v]]

        def sdm(k):
            return sorted(m for m in k.moves if m.startswith("size_default"))

        with V.set_graph_handler(_FakeGraph()):

            def tab(v0, v1):
                return [
                    ("tab", 64 * v0 + MI(v1, 2, 32)),
                    ("tab", 32 + 64 * v0 + MI(v1, 2, 32)),
                ]

            k = Kernel(
                [
                    _node(
                        "A",
                        [(p0, 128), (p1, 256)],
                        [],
                        tab(p0, p1),
                        [("oa", 256 * p0 + p1)],
                    ),
                    _node(
                        "B",
                        [(p0, 128), (p1, 256)],
                        [],
                        tab(p0, p1),
                        [("ob", 256 * p0 + p1)],
                    ),
                ]
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(digits(k, "A", p1), [("1", "256")])
            self.assertEqual(digits(k, "B", p1), [("1", "256")])
            self.assertEqual(sdm(k), ["size_default:B"])
            k = Kernel(
                [
                    _node(
                        "A",
                        [(p0, 256)],
                        [],
                        [("scale", FD(p0, 16)), ("xa", p0)],
                        [("oa", p0)],
                    ),
                    _node(
                        "B",
                        [(q0, 256)],
                        [],
                        [("scale", FD(q0, 16)), ("xb", q0)],
                        [("ob", q0)],
                    ),
                ]
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(digits(k, "A", p0), [("1", "256")])
            self.assertEqual(digits(k, "B", q0), [("1", "256")])
            self.assertEqual(sdm(k), ["size_default:B"])
            # negative controls: an in-kernel producer keeps its place 1, so
            # the consumer's p // 8 still splits p at 8
            k = Kernel(
                [
                    _node("P", [(q0, 32)], [], [("x", q0)], [("s", q0)]),
                    _node("C", [(p0, 256)], [], [("s", FD(p0, 8))], [("o", p0)]),
                ]
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(digits(k, "C", p0), [("1", "8"), ("8", "256")])
            # the partial link w[p % 64] against a (8, 32) partner: the partner's
            # point 32 splits p and links the inner digits
            k = Kernel(
                [
                    _node(
                        "A",
                        [(p0, 256)],
                        [],
                        [("w", MI(p0, 1, 64)), ("x", p0)],
                        [("oa", p0)],
                    ),
                    _node(
                        "B",
                        [(q0, 8), (q1, 32)],
                        [],
                        [("w", 32 * q0 + q1), ("x", 32 * q0 + q1)],
                        [("ob", 32 * q0 + q1)],
                    ),
                ]
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(
                k.by_name["A"].digit_atom[(p0, sympy.S.One)],
                k.by_name["B"].digit_atom[(q1, sympy.S.One)],
            )
            # the rotary term against a (128, 32) partner reading the table
            # densely: full alignment, the lane digit at 2 linked to the partner's
            k = Kernel(
                [
                    _node(
                        "A",
                        [(p0, 128), (p1, 256)],
                        [],
                        tab(p0, p1),
                        [("oa", 256 * p0 + p1)],
                    ),
                    _node(
                        "B",
                        [(q0, 128), (q1, 32)],
                        [],
                        [("tab", 64 * q0 + q1)],
                        [("ob", 32 * q0 + q1)],
                    ),
                ]
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(
                k.by_name["A"].digit_atom[(p1, sympy.Integer(2))],
                k.by_name["B"].digit_atom[(q1, sympy.S.One)],
            )

    def test_size_default_split_seed(self):
        # REALIZER_SHAPES.md arm 3 (resnet18's max-pool + BN apply): op17's
        # read of buf14 as [16, 64, 3136] splits op14's p0 into 64 x 16;
        # op15 reads the same input but writes its own buffer, so its p0
        # stays one digit of 1024. The default asks for the split at the
        # first reference boundary; re-unified, the pieces match by flat
        # place and the kernel is one grid
        taps = [-113, -112, -111, -1, 0, 1, 111, 112, 113]
        src = 12544 * d0 + 224 * d1 + 2 * d2
        pool = [(d0, 1024), (d1, 56), (d2, 56)]

        def members():
            return [
                _node(
                    "op14",
                    pool,
                    [],
                    [("buf13", src + t) for t in taps],
                    [("buf14", 3136 * d0 + 56 * d1 + d2)],
                ),
                _node(
                    "op15",
                    pool,
                    [],
                    [("buf13", src + t) for t in taps],
                    [("buf15", 3136 * d0 + 56 * d1 + d2)],
                ),
                _node(
                    "op17",
                    [(d0, 16), (d1, 64), (d2, 3136)],
                    [],
                    [("buf14", 200704 * d0 + 3136 * d1 + d2)],
                    [("buf17", 200704 * d0 + d1 + 64 * d2)],
                ),
            ]

        with V.set_graph_handler(_FakeGraph()):
            k = Kernel(members())
            self.assertEqual(k.wanted_split, {("op15", 0): 64}, k.show())
            self.assertEqual([m for m in k.moves if m.startswith("size_default")], [])
            k = Kernel(members(), k.wanted_split, None, OrderedSet(k.wanted_split))
            self.assertIsNone(k.error, k.error)
            self.assertEqual(k.wanted_split, {})
            self.assertEqual(
                sorted(m for m in k.moves if m.startswith("size_default")),
                ["size_default:op15", "size_default:op15 (split 1024=16x64)"],
            )
            self.assertEqual(k.by_name["op15"].parallel, k.by_name["op14"].parallel)
            self.assertEqual(len(k.grid), 4, k.show())

    def test_size_default_respects_roles_and_links(self):
        # mix-order sum(0)/sum(1): both vars are linked through the parsed read
        # of x, nothing private, the default does not fire; a lonely member
        # whose iter digit has only a reduce-sized match stays apart (an iter
        # digit never joins a reduce loop var)
        with V.set_graph_handler(_FakeGraph()):
            k = Kernel(
                [
                    _node(
                        "op0",
                        [(d0, 1024)],
                        [(d1, 1024)],
                        [("x", 1024 * d1 + d0)],
                        [("a", d0)],
                        "sum",
                    ),
                    _node(
                        "op1",
                        [(d0, 1024)],
                        [(d1, 1024)],
                        [("x", 1024 * d0 + d1)],
                        [("b", d0)],
                        "sum",
                    ),
                ]
            )
            self.assertIsNone(k.error, k.error)
            ps = [k.by_name["op0"].parallel[0], k.by_name["op1"].parallel[0]]
            self.assertNotEqual(ps[0], ps[1])
            self.assertEqual(k.by_name["op0"].parallel[0], k.by_name["op1"].reduced[0])
            k2 = Kernel(
                [
                    _node(
                        "op0",
                        [(d0, 64)],
                        [(d1, 512)],
                        [("x", 512 * d0 + d1)],
                        [("a", d0)],
                        "sum",
                    ),
                    _node(
                        "op1",
                        [(d0, 512)],
                        [(d1, 64)],
                        [("y", 64 * d0 + d1)],
                        [("b", d0)],
                        "sum",
                    ),
                ]
            )
            m0, m1 = k2.members[0], k2.members[1]
            self.assertNotEqual(m0.parallel, m1.parallel)
            self.assertNotEqual(m0.reduced, m1.reduced)

    def test_symbolic_offset_read_map(self):
        # a consumer reading a producer's columns [s, 2s) of a (64, 4s) buffer:
        # the offset s decomposes over the write strides (4s, 1) as (0, s)
        # through Cmp, the read map carries it, no guard is added
        g, s = self._symbolic_graph()
        with V.set_graph_handler(g):
            k = Kernel(
                [
                    _node(
                        "op0",
                        [(d0, 64), (d1, 4 * s)],
                        [],
                        [("x", 4 * s * d0 + d1)],
                        [("y", 4 * s * d0 + d1)],
                    ),
                    _node(
                        "op1",
                        [(d0, 64), (d1, s)],
                        [],
                        [("y", 4 * s * d0 + d1 + s)],
                        [("z", s * d0 + d1)],
                    ),
                ]
            )
            self.assertIsNone(k.error, k.error)
            # unify cut the producer's 4s columns into (4, s): the offset s is
            # one step of the 4-digit, zero on the others
            _, rmaps = k.read_maps[("op1", "y")]
            (rm,) = rmaps.values()
            offs = sorted(str(off) for off, _, _, _ in rm.values())
            self.assertEqual(offs, ["0", "0", "1"])
            self.assertEqual(sorted(map(str, k.sizes.values())), ["4", "64", "s77"])
            # an offset the strides cannot absorb symbolically is refused by name
            k2 = Kernel(
                [
                    _node(
                        "op0",
                        [(d0, 64), (d1, 4 * s)],
                        [],
                        [("x", 4 * s * d0 + d1)],
                        [("y", 4 * s * d0 + d1)],
                    ),
                    _node(
                        "op1",
                        [(d0, 64), (d1, s)],
                        [],
                        [("y", 4 * s * d0 + d1 + 5 * s)],
                        [("z", s * d0 + d1)],
                    ),
                ]
            )
            self.assertIn("past atom", k2.error or "")
        self.assertEqual(g.sizevars.shape_env.guards, [])

    def test_gathered_reads(self):
        # a gather of an input is an opaque read with the gather named; a
        # gather of an in-kernel producer is refused by name; a gathered write
        # declines the member
        ind = sympy.Symbol("indirect0", integer=True, nonnegative=True)
        with V.set_graph_handler(_FakeGraph()):
            m = _node(
                "op0",
                [(d0, 64), (d1, 96)],
                [],
                [("ids", d0), ("emb", 96 * ind + d1)],
                [("y", 96 * d0 + d1)],
            )
            k = Kernel([m])
            self.assertIsNone(k.error, k.error)
            self.assertEqual(
                [(a.buf, a.opaque, a.indirect) for a in m.accesses if not a.is_write],
                [("ids", True, False), ("emb", True, True)],
            )
            k2 = Kernel(
                [
                    _node(
                        "op0",
                        [(d0, 1000), (d1, 96)],
                        [],
                        [("w", 96 * d0 + d1)],
                        [("emb", 96 * d0 + d1)],
                    ),
                    _node(
                        "op1",
                        [(d0, 64), (d1, 96)],
                        [],
                        [("ids", d0), ("emb", 96 * ind + d1)],
                        [("y", 96 * d0 + d1)],
                    ),
                ]
            )
            self.assertIn("through a gathered index", k2.error or "")
            # a gathered write is a scatter: an opaque write, not a decline
            sc = _node("op2", [(d0, 64)], [], [("x", d0)], [("y", ind)])
            self.assertIsNone(sc.bad)
            self.assertEqual(sc.scatters, {"y": None})
            self.assertTrue(sc.accesses[0].opaque and sc.accesses[0].indirect)

    def test_scatter_proofs(self):
        # a write through a gathered address is an opaque write whose proofs
        # are names: no reader of the storage under any name, one writer, a
        # store mode Inductor spells; a producer read at identity still fuses
        # ahead of it; the mutation rule refuses old-value readers of a
        # storage overwritten through a gathered index
        ind = sympy.Symbol("indirect0", integer=True, nonnegative=True)

        def member(name, reads, writes, mutates=None, store_modes=None):
            return Member(
                name,
                {d0: 64, d1: 512},
                2,
                reads,
                writes,
                None,
                mutates=mutates or {},
                store_modes=store_modes or {},
            )

        with V.set_graph_handler(_FakeGraph()):
            ok = Kernel(
                [
                    member("op0", [("x", 512 * d0 + d1)], [("v", 512 * d0 + d1)]),
                    member(
                        "op1",
                        [("v", 512 * d0 + d1), ("ids", d0)],
                        [("out", 512 * ind + d1)],
                        {"out": "z"},
                        {"out": "atomic_add"},
                    ),
                ]
            )
            self.assertIsNone(ok.error, ok.error)
            self.assertEqual(
                ok.scatter_proofs,
                {
                    "out": {
                        "writer": "op1",
                        "mode": "atomic_add",
                        "names": ["out", "z"],
                        "storage": "z",
                    }
                },
            )
            self.assertEqual([m.name for m in ok.members], ["op0", "op1"])
            reader = Kernel(
                [
                    member(
                        "op1",
                        [("ids", d0), ("x", 512 * d0 + d1)],
                        [("out", 512 * ind + d1)],
                        {},
                        {"out": None},
                    ),
                    member("op2", [("out", 512 * d0 + d1)], [("y", 512 * d0 + d1)]),
                ]
            )
            self.assertIn("a scatter of op1", reader.error or "")
            old_value = Kernel(
                [
                    member("op0", [("z", 512 * d0 + d1)], [("y", 512 * d0 + d1)]),
                    member(
                        "op1",
                        [("ids", d0), ("x", 512 * d0 + d1)],
                        [("out", 512 * ind + d1)],
                        {"out": "z"},
                        {"out": "atomic_add"},
                    ),
                ]
            )
            # the scatter proofs refuse it first (a read of the storage under
            # its real name); the mutation rule's `not indirect` clause backs it
            self.assertIn("a scatter of op1", old_value.error or "")
            two = Kernel(
                [
                    member(
                        "op1",
                        [("ids", d0), ("x", 512 * d0 + d1)],
                        [("out", 512 * ind + d1)],
                        {"out": "z"},
                        {"out": "atomic_add"},
                    ),
                    member(
                        "op2",
                        [("ids", d0), ("x", 512 * d0 + d1)],
                        [("out2", 512 * ind + d1)],
                        {"out2": "z"},
                        {"out2": "atomic_add"},
                    ),
                ]
            )
            self.assertIsNotNone(two.error)
            mode = Kernel(
                [
                    member(
                        "op1",
                        [("ids", d0), ("x", 512 * d0 + d1)],
                        [("out", 512 * ind + d1)],
                        {},
                        {"out": "atomic_max"},
                    )
                ]
            )
            self.assertIn("store mode atomic_max", mode.error or "")

    def test_atomic_affine_store_is_never_read_in_kernel(self):
        # an atomic add at an injective affine address is a scatter for the
        # reader rule: a consumer of the buffer in the same kernel declines
        # (Inductor's mode_requires_synchronization; the lowering's store
        # cache holds the added value, not the sum); alone next to a sibling
        # it plans
        def atomic(name, reads, writes):
            return Member(
                name,
                {d0: 1024},
                1,
                reads,
                writes,
                None,
                store_modes={writes[0][0]: "atomic_add"},
            )

        with V.set_graph_handler(_FakeGraph()):
            k = Kernel(
                [
                    atomic("op0", [("x", d0)], [("y", d0)]),
                    _node("op1", [(d0, 1024)], [], [("y", d0)], [("z", d0)]),
                ]
            )
            self.assertIn("reads y, a scatter of op0", k.error or "")
            k = Kernel(
                [
                    atomic("op0", [("x", d0)], [("y", d0)]),
                    _node("op1", [(d0, 1024)], [], [("x", d0)], [("z", d0)]),
                ]
            )
            self.assertIsNone(k.error, k.error)
            self.assertEqual(k.scatter_proofs["y"]["mode"], "atomic_add")

    def test_alias_one_name_per_storage(self):
        # a cat input written through a view (alias_of): legal alone and next
        # to ordinary members; a reader of the base, a mutator of the base and
        # a sibling view of the same base in one kernel are refused by name;
        # an alias writer that is also the old-value reader of a mutation is
        # an ordinary mutation edge
        def member(name, reads, writes, mutates=None, alias_of=None):
            return Member(
                name,
                {d0: 64},
                1,
                reads,
                writes,
                None,
                mutates=mutates or {},
                alias_of=alias_of or {},
            )

        with V.set_graph_handler(_FakeGraph()):
            ok = Kernel(
                [
                    member(
                        "op0", [("x", d0)], [("buf0", d0)], alias_of={"buf0": "cat"}
                    ),
                    member("op1", [("x", d0)], [("y", d0)]),
                ]
            )
            self.assertIsNone(ok.error, ok.error)
            self.assertEqual(ok.members[0].alias_of, {"buf0": "cat"})
            reader = Kernel(
                [
                    member(
                        "op0", [("x", d0)], [("buf0", d0)], alias_of={"buf0": "cat"}
                    ),
                    member("op1", [("cat", d0)], [("y", d0)]),
                ]
            )
            self.assertIn("share storage cat", reader.error or "")
            sibling = Kernel(
                [
                    member(
                        "op0", [("x", d0)], [("buf0", d0)], alias_of={"buf0": "cat"}
                    ),
                    member(
                        "op1", [("x", d0)], [("buf1", d0)], alias_of={"buf1": "cat"}
                    ),
                ]
            )
            self.assertIn("share storage cat", sibling.error or "")
            # two views of one base are allowed when their layouts prove them
            # disjoint: the base's strides form a mixed radix, each view has
            # them, its offset decomposes into digits inside the base, and
            # some dim's ranges are disjoint (cat's slices along the cat dim)
            base = ([8, 32, 14, 14], [6272, 196, 14, 1])

            def view(name, buf, off, reads=None, stride=None, base_=base):
                return Member(
                    name,
                    {d0: 8, d1: 3136},
                    2,
                    reads or [("x", 3136 * d0 + d1)],
                    [(buf, 6272 * d0 + d1)],
                    None,
                    alias_of={buf: "cat"},
                    alias_layout={buf: (off, [8, 16, 14, 14], stride or base[1])},
                    base_layout={buf: base_},
                )

            disjoint = Kernel([view("op0", "buf0", 0), view("op1", "buf1", 3136)])
            self.assertIsNone(disjoint.error, disjoint.error)
            self.assertEqual(
                disjoint.alias_disjoint, {("buf0", "buf1"): 1, ("buf1", "buf0"): 1}
            )
            for bad in (
                [view("op0", "buf0", 0), view("op1", "buf1", 1960)],  # overlap
                [view("op0", "buf0", 0), view("op1", "buf1", 0)],  # same view
                [  # not the base's strides
                    view("op0", "buf0", 0),
                    view("op1", "buf1", 3136, stride=[6272, 14, 196, 1]),
                ],
                [  # a non-injective base proves nothing
                    view("op0", "buf0", 0, base_=([8, 32, 14, 14], [6272, 196, 14, 2])),
                    view(
                        "op1", "buf1", 3136, base_=([8, 32, 14, 14], [6272, 196, 14, 2])
                    ),
                ],
            ):
                self.assertIn("share storage cat", Kernel(bad).error or "")
            # a reader of a sibling view (resolved to the base) needs the same
            # proof: disjoint plans, a read of the base's own name declines
            reader = Member(
                "op1",
                {d0: 8, d1: 3136},
                2,
                [("buf1", 6272 * d0 + d1)],
                [("z", 3136 * d0 + d1)],
                None,
                read_real={"buf1": "cat"},
                read_alias=["buf1"],
                alias_layout={"buf1": (3136, [8, 16, 14, 14], base[1])},
                base_layout={"buf1": base},
            )
            ok2 = Kernel([view("op0", "buf0", 0), reader])
            self.assertIsNone(ok2.error, ok2.error)
            self.assertEqual(list(ok2.alias_disjoint), [("buf0", "buf1")])
            mutator = Kernel(
                [
                    member(
                        "op0", [("x", d0)], [("buf0", d0)], alias_of={"buf0": "cat"}
                    ),
                    member("op1", [("x", d0)], [("buf1", d0)], mutates={"buf1": "cat"}),
                ]
            )
            self.assertIn("share storage cat", mutator.error or "")
            both = Kernel(
                [
                    member(
                        "op0",
                        [("rm", d0), ("x", d0)],
                        [("buf0", d0)],
                        alias_of={"buf0": "cat"},
                    ),
                    member(
                        "op1", [("buf0", d0)], [("buf1", d0)], mutates={"buf1": "rm"}
                    ),
                ]
            )
            self.assertIsNone(both.error, both.error)
            self.assertEqual(list(both.mutation_edges), [("op0", "op1", "rm")])

    def test_non_injective_access_is_opaque(self):
        # two terms at one stride (an unfold's i + j, overlapping windows) are
        # not digits of the buffer: the access is opaque, the member keeps
        # its structure from its ranges; no member may read such a write; a
        # window read of an input shared by two members plans (opaque input);
        # a size-1 term at the same stride is injective and stays a digit map
        window = FloorDiv(d0, 3) + ModularIndexing(d0, 1, 3)
        with V.set_graph_handler(_FakeGraph()):
            m = _node(
                "op1", [(d0, 4089)], [], [("w", FloorDiv(d0, 3))], [("y", window)]
            )
            self.assertIsNone(m.bad)
            k = Kernel([m])
            self.assertIsNone(k.error, k.error)
            self.assertEqual([a.opaque for a in m.accesses if a.is_write], [True])
            self.assertEqual(list(map(str, k.sizes.values())), ["4089"])
            self.assertIn("opaque:op1.y", k.moves)
            k = Kernel(
                [
                    _node(
                        "op1",
                        [(d0, 4089)],
                        [],
                        [("w", FloorDiv(d0, 3))],
                        [("y", window)],
                    ),
                    _node("op2", [(d0, 1365)], [], [("y", d0)], [("z", d0)]),
                ]
            )
            self.assertIn("reads y, an opaque write of op1", k.error or "")
            k = Kernel(
                [
                    _node("op0", [(d0, 1365)], [], [("x", d0)], [("y", d0)]),
                    _node("op1", [(d0, 4089)], [], [("y", window)], [("z", d0)]),
                ]
            )
            self.assertIn("through an opaque index", k.error or "")
            shared = Kernel(
                [
                    _node(
                        "op0",
                        [(d0, 1000), (d1, 25)],
                        [],
                        [("x", d0 + d1)],
                        [("y", 25 * d0 + d1)],
                    ),
                    _node(
                        "op1",
                        [(d0, 1000), (d1, 25)],
                        [],
                        [("x", d0 + d1)],
                        [("z", 25 * d0 + d1)],
                    ),
                ]
            )
            self.assertIsNone(shared.error, shared.error)
            m = _node(
                "op0",
                [(d0, 1363), (d1, 3)],
                [],
                [("x", 3 * d0 + d1)],
                [("y", 3 * d0 + d1)],
            )
            self.assertEqual([a.opaque for a in m.accesses if a.is_write], [False])
            m = _node(
                "op0", [(d0, 1024), (d1, 1)], [], [("x", d0 + d1)], [("y", d0 + d1)]
            )
            self.assertEqual([a.opaque for a in m.accesses if a.is_write], [False])

    def test_whole_read_is_opaque(self):
        # a buffer read whole (ops.bucketize's boundaries: a StarDep) is an
        # opaque read with no index: legal on an input, refused through the
        # opaque-index clause when a member writes or mutates its storage,
        # and a read of the storage for the scatter rule
        def reader(name="op0"):
            return Member(
                name, {d0: 3072}, 1, [("v", d0), ("bounds", WHOLE)], [("o", d0)], None
            )

        with V.set_graph_handler(_FakeGraph()):
            k = Kernel([reader()])
            self.assertIsNone(k.error, k.error)
            acc = [a for a in k.members[0].accesses if a.buf == "bounds"]
            self.assertEqual([(a.opaque, a.terms) for a in acc], [(True, [])])
            self.assertIn("opaque:op0.bounds", k.moves)
            k = Kernel(
                [
                    _node("opb", [(d0, 9999)], [], [("x", d0)], [("bounds", d0)]),
                    reader(),
                ]
            )
            self.assertIn("reads bounds through an opaque index", k.error or "")
            k = Kernel(
                [
                    Member(
                        "opb",
                        {d0: 9999},
                        1,
                        [("x", d0)],
                        [("b2", d0)],
                        None,
                        mutates={"b2": "bounds"},
                    ),
                    reader(),
                ]
            )
            self.assertIsNotNone(k.error)
            ind = sympy.Symbol("indirect0", integer=True, nonnegative=True)
            scatter = Member(
                "sc",
                {d0: 64},
                1,
                [("idx", d0)],
                [("buf5", ind)],
                None,
                mutates={"buf5": "buf2"},
                store_modes={"buf5": "atomic_add"},
            )
            whole_view = Member(
                "op0",
                {d0: 3072},
                1,
                [("v", d0), ("buf0", WHOLE)],
                [("o", d0)],
                None,
                read_real={"buf0": "buf2"},
                read_alias=["buf0"],
            )
            k = Kernel([whole_view, scatter])
            self.assertIn("reads buf5, a scatter of sc", k.error or "")

    def test_storage_of_one_definition(self):
        # one resolver behind Member.storage (read_real) and Param.storage:
        # the alias chain to its base, then the mutated storage's real name;
        # a cycle ends; a buffer aliasing several inputs ends the chain and
        # from_scheduler_node declines a member reading through it
        class _Buf:
            def __init__(self, *aliases):
                self.node, self._aliases = self, list(aliases)

            def get_inputs_that_alias_output(self):
                return self._aliases

        buf = _Buf

        class _Sched:
            name_to_buf = {
                "base": buf(),
                "view": buf("base"),
                "view2": buf("view"),
                "cyc_a": buf("cyc_b"),
                "cyc_b": buf("cyc_a"),
                "two": buf("base", "other"),
                "through_two": buf("two"),
            }
            mutation_real_name = {"base": "base_real"}

        s = _Sched()
        self.assertEqual(structure.alias_chain("base", s), [])
        self.assertEqual(structure.alias_chain("view2", s), ["view", "base"])
        self.assertEqual(structure.alias_chain("arg0_1", s), [])
        self.assertEqual(structure.storage_of("arg0_1", s), "arg0_1")
        self.assertEqual(structure.storage_of("view", s), "base_real")
        self.assertEqual(structure.storage_of("view2", s), "base_real")
        self.assertEqual(structure.alias_chain("cyc_a", s), ["cyc_b"])
        self.assertEqual(structure.storage_of("through_two", s), "two")
        self.assertEqual(structure.storage_of("two", s), "two")
        self.assertEqual(structure.storage_of("view", None), "view")

    def test_storage_resolution_is_total(self):
        # every rule compares storages: a read through a view of a storage
        # (read_real / read_alias) or under an earlier mutation's name is a
        # read of that storage for the scatter rule and the mutation rule; an
        # old-value reader through a view has no same-index proof and
        # declines, one under a chained name is an ordinary mutation edge
        ind = sympy.Symbol("indirect0", integer=True, nonnegative=True)
        with V.set_graph_handler(_FakeGraph()):
            scatter = Member(
                "sc",
                {d0: 64},
                1,
                [("idx", d0)],
                [("buf5", ind)],
                None,
                mutates={"buf5": "buf2"},
                store_modes={"buf5": "atomic_add"},
            )
            view_reader = Member(
                "d",
                {d0: 2048},
                1,
                [("buf0", 2047 - d0)],
                [("buf3", d0)],
                None,
                read_real={"buf0": "buf2"},
                read_alias=["buf0"],
            )
            k = Kernel([view_reader, scatter])
            self.assertIn("reads buf5, a scatter of sc", k.error or "")
            k = Kernel(
                [
                    Member(
                        "d",
                        {d0: 2048},
                        1,
                        [("buf0", d0)],
                        [("buf3", d0)],
                        None,
                        read_real={"buf0": "buf2"},
                        read_alias=["buf0"],
                    ),
                    Member(
                        "wm",
                        {d0: 2048},
                        1,
                        [("buf3", d0)],
                        [("buf5", d0)],
                        None,
                        mutates={"buf5": "buf2"},
                    ),
                ]
            )
            self.assertIn(
                "reads the old value of buf2 through its view buf0", k.error or ""
            )
            k = Kernel(
                [
                    Member(
                        "r",
                        {d0: 1024},
                        1,
                        [("buf3", d0)],
                        [("y", d0)],
                        None,
                        read_real={"buf3": "arg"},
                    ),
                    Member(
                        "w",
                        {d0: 1024},
                        1,
                        [("y", d0)],
                        [("buf7", d0)],
                        None,
                        mutates={"buf7": "arg"},
                        store_modes={"buf7": "atomic_add"},
                    ),
                ]
            )
            self.assertIn("reads buf7, a scatter of w", k.error or "")
            r = Member(
                "op0",
                {d0: 64},
                1,
                [("buf5", d0), ("x", d0)],
                [("buf0", d0)],
                None,
                read_real={"buf5": "rm"},
            )
            w = Member(
                "op1",
                {d0: 64},
                1,
                [("buf0", d0)],
                [("buf1", d0)],
                None,
                mutates={"buf1": "rm"},
            )
            k = Kernel([r, w])
            self.assertIsNone(k.error, k.error)
            self.assertEqual(list(k.mutation_edges), [("op0", "op1", "rm")])
            r = Member(
                "op0",
                {d0: 64},
                1,
                [("buf5", d0 + 1), ("x", d0)],
                [("buf0", d0)],
                None,
                read_real={"buf5": "rm"},
            )
            w = Member(
                "op1",
                {d0: 64},
                1,
                [("buf0", d0)],
                [("buf1", d0)],
                None,
                mutates={"buf1": "rm"},
            )
            self.assertIsNotNone(Kernel([r, w]).error)

    def test_several_old_value_readers(self):
        # two readers of the old value, both at the writer's index: two
        # mutation edges (Inductor's "one reading node" is the fused node the
        # readers already form); one of them at another index declines
        def member(name, reads, writes, mutates=None):
            return Member(name, {d0: 64}, 1, reads, writes, None, mutates=mutates or {})

        with V.set_graph_handler(_FakeGraph()):
            r1 = member("op0", [("rm", d0), ("x", d0)], [("buf0", d0)])
            r2 = member("op2", [("rm", d0), ("buf0", d0)], [("buf2", d0)])
            w = member("op1", [("buf2", d0)], [("buf1", d0)], {"buf1": "rm"})
            k = Kernel([r1, r2, w])
            self.assertIsNone(k.error, k.error)
            self.assertEqual(
                sorted(k.mutation_edges), [("op0", "op1", "rm"), ("op2", "op1", "rm")]
            )
            r2 = member("op2", [("rm", d0 + 1), ("buf0", d0)], [("buf2", d0)])
            self.assertIsNotNone(Kernel([r1, r2, w]).error)

    def test_renamed_read_is_the_new_value(self):
        # a body load of a mutated storage under the name the scheduler
        # renames to the mutating buffer (SchedulerNode.mutation_renames) is a
        # read of the writer's output: a producer edge, the natural placement
        # orders writer before reader; the same read without the rename is an
        # old-value read, placed before the writer; two writers of one
        # storage still decline, whichever name a reader uses (the writer's
        # own-name exception rests on one writer per storage)
        def writer():
            return Member(
                "op1",
                {d0: 64},
                1,
                [("x", d0)],
                [("buf1", d0)],
                None,
                mutates={"buf1": "buf0"},
            )

        with V.set_graph_handler(_FakeGraph()):
            reader = Member(
                "op2",
                {d0: 64},
                1,
                [("buf1", d0), ("y", d0)],
                [("buf2", d0)],
                None,
                read_real={"buf1": "buf0"},
            )
            reader.renamed_reads = {"buf0": "buf1"}
            k = Kernel([reader, writer()])
            self.assertIsNone(k.error, k.error)
            self.assertEqual([m.name for m in k.members], ["op1", "op2"])
            self.assertEqual(list(k.read_maps), [("op2", "buf1")])
            self.assertEqual(k.mutation_edges, {})
            old = Member(
                "op2", {d0: 64}, 1, [("buf0", d0), ("y", d0)], [("buf2", d0)], None
            )
            k = Kernel([writer(), old])
            self.assertIsNone(k.error, k.error)
            self.assertEqual([m.name for m in k.members], ["op2", "op1"])
            self.assertEqual(list(k.mutation_edges), [("op2", "op1", "buf0")])
            w2 = Member(
                "op3",
                {d0: 64},
                1,
                [("buf2", d0)],
                [("buf3", d0)],
                None,
                mutates={"buf3": "buf0"},
            )
            r3 = Member(
                "op4",
                {d0: 64},
                1,
                [("buf3", d0)],
                [("buf4", d0)],
                None,
                read_real={"buf3": "buf0"},
            )
            k = Kernel([writer(), reader, w2, r3])
            # declines before the two-writer rule is reached: r3's read of
            # buf3 is an old-value read against op1 (buf3 is not op1's name)
            # that the placement puts after op1; either rule pins the exception
            self.assertTrue(
                k.error
                and (
                    "overwritten by op1 and op3" in k.error
                    or "reads the old value of buf0 after op1" in k.error
                ),
                k.error,
            )

    def test_size_default_seeds_the_chain_of_the_anchors_total(self):
        # REALIZER_SHAPES.md arm 3, the dropout mask over a softmax row: the
        # mask's flat 68248 (unlinked: its span does not divide the padded
        # stride 68256) has the total numel * rnumel, so the seed comes from
        # `iter ++ reduce` (split at 8, reduce innermost), not from the
        # reference's iter chain (8531); re-unified, the mask joins the
        # reference's loops
        def members():
            return [
                _node(
                    "op0",
                    [(d0, 92), (d1, 8531)],
                    [(d2, 8)],
                    [("arg0", 68248 * d0 + d1 + 8531 * d2)],
                    [("buf0", 8544 * d0 + d1)],
                    "sum",
                ),
                _node(
                    "op3", [(d0, 92), (d1, 68248)], [], [], [("buf3", 68256 * d0 + d1)]
                ),
                _node(
                    "op4",
                    [(d0, 92), (d1, 8531), (d2, 8)],
                    [],
                    [("buf3", 68256 * d0 + 8 * d1 + d2), ("buf0", 8544 * d0 + d1)],
                    [("buf4", 68248 * d0 + 8 * d1 + d2)],
                ),
            ]

        with V.set_graph_handler(_FakeGraph()):
            k = Kernel(members())
            self.assertEqual(k.wanted_split, {("op3", 1): 8}, k.show())
            k = Kernel(members(), k.wanted_split, None, OrderedSet(k.wanted_split))
            self.assertIsNone(k.error, k.error)
            # op4 (pointwise, total numel * rnumel, unlinked here) takes arm 2
            # once op3's pieces are in place
            self.assertEqual(
                sorted(m for m in k.moves if m.startswith("size_default")),
                [
                    "size_default:op3 (r)",
                    "size_default:op3 (split 68248=8531x8)",
                    "size_default:op4 (r)",
                ],
            )
            self.assertEqual(k.by_name["op3"].parallel, k.by_name["op4"].parallel)
            op0 = k.by_name["op0"]
            self.assertEqual(
                OrderedSet(k.by_name["op3"].parallel),
                OrderedSet(op0.parallel + op0.reduced),
            )

    def test_mutation_same_index_rule(self):
        # BN running stats: op0 reads the old running mean (rm) per channel and
        # writes the blend to buf0; op1 copies buf0 into rm's storage (buf1
        # mutates rm). Legal: one writer, one reader of the old value at the
        # writer's index, reader placed first. A neighbour read of the old
        # value, a second writer, and a read placed after the write are refused.
        def member(name, reads, writes, mutates=None):
            return Member(name, {d0: 64}, 1, reads, writes, None, mutates=mutates or {})

        with V.set_graph_handler(_FakeGraph()):
            ok = Kernel(
                [
                    member("op0", [("rm", d0), ("mean", d0)], [("buf0", d0)]),
                    member("op1", [("buf0", d0)], [("buf1", d0)], {"buf1": "rm"}),
                ]
            )
            self.assertIsNone(ok.error, ok.error)
            self.assertEqual(list(ok.mutation_edges), [("op0", "op1", "rm")])
            self.assertEqual([m.name for m in ok.members], ["op0", "op1"])
            neighbour = Kernel(
                [
                    member("op0", [("rm", d0 + 1), ("mean", d0)], [("buf0", d0)]),
                    member("op1", [("buf0", d0)], [("buf1", d0)], {"buf1": "rm"}),
                ]
            )
            self.assertIn("past atom", neighbour.error or "")
            # reversed: same extent, another program's element
            reversed_ = Kernel(
                [
                    member("op0", [("rm", 63 - d0), ("mean", d0)], [("buf0", d0)]),
                    member("op1", [("buf0", d0)], [("buf1", d0)], {"buf1": "rm"}),
                ]
            )
            self.assertIsNotNone(reversed_.error)
            self.assertIn("rm", reversed_.error)
            twice = Kernel(
                [
                    member("op0", [("mean", d0)], [("buf0", d0)], {"buf0": "rm"}),
                    member("op1", [("buf0", d0)], [("buf1", d0)], {"buf1": "rm"}),
                ]
            )
            self.assertIn("overwritten by op0 and op1", twice.error or "")
            # the writer does not read the reader's output: order comes from
            # the mutation alone (the scheduler's WeakDep)
            unlinked = Kernel(
                [
                    member("op1", [("mean", d0)], [("buf1", d0)], {"buf1": "rm"}),
                    member("op0", [("rm", d0), ("w", d0)], [("y", d0)]),
                ]
            )
            self.assertIsNone(unlinked.error, unlinked.error)
            self.assertEqual([m.name for m in unlinked.members], ["op0", "op1"])

    def test_zero_index_is_a_constant(self):
        # a scalar read (index 0) is a constant term, not a non-separable one
        with V.set_graph_handler(_FakeGraph()):
            self.assertEqual(terms(sympy.S.Zero, [d0], {d0: 8}, Cmp()), ([], 0))
            m = _node(
                "op0", [(d0, 1024)], [], [("c", sympy.S.Zero), ("x", d0)], [("y", d0)]
            )
        self.assertIsNone(m.bad)

    def test_structure_is_hint_free(self):
        # structure and legality must be hint-invariant and guard-free; only
        # the realizers' scoring may read hints, through optimization_hint
        banned = re.compile(
            r"\bsize_hints?\(|\bguard_\w+\(|\bevaluate_expr\(|guarding_hint"
        )
        for name in ("structure", "legality", "lower", "realization", "tiling"):
            mod = importlib.import_module(f"torch._inductor.schedule_tree.{name}")
            hits = [
                ln for ln in inspect.getsource(mod).splitlines() if banned.search(ln)
            ]
            self.assertEqual(hits, [], name)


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

    def test_scan_rtype_names_the_combine(self):
        # the lowering names a scan's combine by its trace against the rtype
        # table: cumsum's ops.add is `sum`, cumprod's ops.mul is `prod`;
        # logcumsumexp's helper and cummax's ties-right argmax are no entry
        from torch._inductor import ir
        from torch._inductor.schedule_tree.lower import scan_rtype
        from torch._inductor.virtualized import ops as vops

        self.assertEqual(scan_rtype(lambda a, b: (vops.add(a[0], b[0]),), 1), "sum")
        self.assertEqual(scan_rtype(lambda a, b: (vops.mul(a[0], b[0]),), 1), "prod")
        self.assertIsNone(scan_rtype(lambda a, b: (vops.add(vops.exp(a[0]), b[0]),), 1))
        argmax = ir.get_reduction_combine_fn(
            "argmax", torch.float32, arg_break_ties_left=False
        )
        self.assertIsNone(scan_rtype(argmax, 2))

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
        # the legality tests need no device
        unittest.main(defaultTest="TestScheduleTreeLegality")
