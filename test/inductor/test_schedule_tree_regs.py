# Owner(s): ["module: inductor"]
"""The register prior and the residency rule on hand-built Programs: the
expectations are computed from the terms' definitions, not by the prior's
own code."""

import torch
from torch._inductor.schedule_tree import inflight, interpret as I, regs
from torch._inductor.schedule_tree.loopir import (
    Dim,
    Fold,
    GridDim,
    Index,
    Load,
    Loop,
    Mask,
    Op,
    Param,
    Program,
    Reduce,
    Store,
    Value,
)
from torch.testing._internal.common_utils import run_tests, TestCase
from torch.utils._triton import has_triton_package


def _value(prog, dtype, dims):
    return Value(prog.tick(), dtype, tuple(dims))


class TestScheduleTreeRegs(TestCase):
    def test_residency_follows_the_occupancy_calculator(self):
        dev = regs.DeviceLimits()  # H100: 64K regs, 64 warps, 32 blocks
        # 168 regs x 32 lanes = 5376 per warp (a multiple of 256), 8 warps:
        # 43008 per CTA, one CTA in 65536
        self.assertEqual(regs.residency(168, 8, 0, dev), (1, "regs"))
        # 48 regs: 1536 per warp, 12288 per CTA, five CTAs
        self.assertEqual(regs.residency(48, 8, 0, dev), (5, "regs"))
        # 32 regs at 4 warps: the register file holds 16 CTAs, the warp slots 16
        self.assertEqual(regs.residency(32, 4, 0, dev)[0], 16)
        # 300 regs cap at the ceiling (255 -> 256 per thread, 8192 per warp)
        self.assertEqual(regs.residency(300, 4, 0, dev), (2, "regs"))
        # shared memory: 100 KB a CTA fits twice in 228 KB
        self.assertEqual(regs.residency(32, 4, 100 * 1024, dev), (2, "smem"))
        # a 1-warp CTA at 59 regs (64 x 32 = 2048 per CTA): the block cap, as
        # cuOccupancyMaxActiveBlocksPerMultiprocessor reports on H100
        self.assertEqual(regs.residency(59, 1, 512, dev)[0], 32)
        # 2 warps at 32 regs: 2048 per CTA, the block cap again
        self.assertEqual(regs.residency(32, 2, 512, dev)[0], 32)
        # 2 warps at 180 regs: 6144 per warp, 10 warps by registers, 8 after
        # the warp allocation granularity: 4 CTAs (the API's number)
        self.assertEqual(regs.residency(180, 2, 2048, dev), (4, "regs"))
        # 8 warps at 64 regs: 2048 per warp, 32 warps: 4 CTAs
        self.assertEqual(regs.residency(64, 8, 8192, dev)[0], 4)

    def _pack(self):
        # Q1's pack: two loads at 2i and 2i + 1 (bf16, stride 2: no vector)
        # and a contiguous fp32 store over x[1024], block 128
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
        return prog, exe

    def test_prior_counts_offsets_per_distinct_expression_and_vector(self):
        prog, exe = self._pack()
        p = regs.prior(prog, exe, {"XBLOCK": 128, "num_warps": 4})
        # 128 lanes over 128 threads: one element a thread
        self.assertEqual(p.elems_per_thread, 1)
        # the strided loads vectorize to 1, the contiguous fp32 store to 4
        self.assertEqual(p.vec, [1, 1, 4])
        # three distinct index expressions, one vector each, 64-bit: 6 regs; no masks
        self.assertEqual((p.addr, p.mask), (6.0, 0.0))
        # at the add both bf16 loads and its own result are live: a word each
        self.assertEqual(p.live, 3.0)
        self.assertTrue(p.persistent)
        self.assertEqual(p.regs, 9.0)

    def test_prior_shares_a_mask_and_hoists_a_loop_body(self):
        # a row sum over r[64] in a loop of block 16 under one mask shared by
        # two loads: the mask counts once; hoisted, both loads are live at
        # the body's top beside the carry
        x, r = Dim("x", 256), Dim("r", 64)
        prog = Program("k", [x, r], grid=[GridDim(x)])
        ix, ir = Index("x0", x), Index("r0", r)
        prog.indices = [ix, ir]
        a = Param("A", "in", torch.float32, [256, 64])
        b = Param("B", "in", torch.float32, [256, 64])
        o = Param("O", "out", torch.float32, [256])
        acc0 = _value(prog, torch.float32, [x, r])
        m = _value(prog, torch.bool, [r])
        v0, v1 = (
            _value(prog, torch.float32, [x, r]),
            _value(prog, torch.float32, [x, r]),
        )
        s = _value(prog, torch.float32, [x, r])
        carry, acc1 = (
            _value(prog, torch.float32, [x, r]),
            _value(prog, torch.float32, [x, r]),
        )
        res = _value(prog, torch.float32, [x, r])
        out = _value(prog, torch.float32, [x])
        prog.body = [
            Op("splat", (0.0,), {}, acc0),
            Loop(
                r,
                iter_args=[carry],
                inits=[acc0],
                body=[
                    Mask(r, m),
                    Load(a, 64 * ix.sym + ir.sym, m, 0.0, v0),
                    Load(b, 64 * ix.sym + ir.sym, m, 0.0, v1),
                    Op("add", (v0, v1), {}, s),
                    Fold("sum", carry, s, m, acc1),
                ],
                yields=[acc1],
                results=[res],
            ),
            Reduce("sum", res, [r], out),
            Store(o, ix.sym, out, None),
        ]
        exe = I.Execution(
            blocks={"x": 8, "r": 16},
            axes=["x", "r"],
            extents={"x": 256, "r": 64},
            programs=32,
        )
        cfg = {"XBLOCK": 8, "R_BLOCK": 16, "num_warps": 4}
        p = regs.prior(prog, exe, cfg)
        self.assertFalse(p.persistent)
        self.assertEqual(p.carries, 1)
        # one index expression for both loads (2 regs x one vector of a
        # [8 x 16] tile over 128 threads) and the mask once
        self.assertEqual((p.addr, p.mask), (2.0, 1.0))
        # hoisted: v0, v1 and the carry live together at the body's top
        self.assertGreaterEqual(p.live, 3.0)
        self.assertGreaterEqual(p.live, p.live_plain)


class TestScheduleTreeRegsProbe(TestCase):
    def setUp(self):
        super().setUp()
        if not torch.cuda.is_available():
            self.skipTest("the probe compiles for the current device")

    def test_probe_reads_the_registers_of_a_frozen_config(self):
        # a kernel's text as the codegen emits it, pinned to one config and
        # compiled without a launcher: the static launcher's metadata gives
        # ptxas's registers, spills and shared memory
        import re

        from torch._inductor.utils import Placeholder, run_and_get_code

        def f(x):
            return (x.float() * 2 + 1).sum(1)

        # a looped reduction: XBLOCK and R0_BLOCK are config kwargs (a
        # persistent one has R0_BLOCK as a body constant, not pinnable)
        x = torch.randn(512, 65536, device="cuda", dtype=torch.bfloat16)
        torch._dynamo.reset()
        _, (code,) = run_and_get_code(torch.compile(f), x)
        quote = "'" * 3
        m = re.search(
            r"async_compile\.triton\('(\w+)', "
            + quote
            + r"(.*?)"
            + quote
            + r", device_str",
            code,
            re.DOTALL,
        )
        self.assertIsNotNone(m)
        name, src = m.group(1), m.group(2)
        self.assertTrue(name.startswith("triton_red_"), name)
        cfg = {"XBLOCK": 32, "R0_BLOCK": 64, "num_warps": 4, "num_stages": 1}
        # the text as the planning emission keeps it: the kernel named by the placeholder
        ph = str(Placeholder.KERNEL_NAME)
        src = src.replace(f"def {name}(", f"def {ph}(").replace(
            f"'kernel_name': '{name}'", f"'kernel_name': '{ph}'"
        )
        pinned = regs.pin_config(src, cfg)
        self.assertIn(
            "'frozen_config': {'XBLOCK': 32, 'R0_BLOCK': 64, 'num_warps': 4, 'num_stages': 1}",
            pinned,
        )
        # unpinning restores the text wherever the key sits: leading
        # inductor_meta (pin_config) or ending it (TritonKernel's spelling)
        self.assertEqual(regs.unpin_config(pinned), src)
        self.assertEqual(regs.unpin_config(regs.pin_config(pinned, cfg)), src)
        tail = "inductor_meta={'a': 1, 'frozen_config': {'XBLOCK': 2}}"
        self.assertEqual(regs.unpin_config(tail), "inductor_meta={'a': 1}")
        mid = "inductor_meta={'a': 1, 'frozen_config': {'XBLOCK': 2}, 'b': 2}"
        self.assertEqual(regs.unpin_config(mid), "inductor_meta={'a': 1, 'b': 2}")
        rec = regs.probe(src, cfg)
        self.assertIsNone(rec.get("error"), rec)
        self.assertEqual(rec["compiled_config"], cfg)
        self.assertGreater(rec["n_regs"], 0)
        self.assertGreaterEqual(rec["n_spills"], 0)
        self.assertTrue(regs.probe(src, cfg)["cached"])


def _sass(*lines):
    # nvdisasm's layout: a label starts its line, an instruction follows its address
    out = []
    for i, x in enumerate(lines):
        out.append(
            x
            if x.endswith(":")
            else f"        /*{16 * i:04x}*/                   {x} ;"
        )
    return "\n".join(out)


class TestScheduleTreeInFlight(TestCase):
    def test_read_text_counts_the_waits_of_a_trip(self):
        step = ("IADD3 R2, P0, R2, 0x8, RZ", "BRA `(.L_x_1)")
        # both loads are issued before the add that reads them: one latency a trip
        together = _sass(
            ".L_x_1:",
            "LDG.E R4, [R2.64]",
            "LDG.E R5, [R2.64+0x4]",
            "FADD R6, R4, R5",
            *step,
        )
        self.assertEqual(inflight.read_text(together), inflight.InFlight(8, 1.0, 2, 4))
        # the same bytes with a read between the loads: two latencies
        chained = _sass(
            ".L_x_1:",
            "LDG.E R4, [R2.64]",
            "FADD R6, R6, R4",
            "LDG.E R5, [R2.64+0x4]",
            "FADD R6, R6, R5",
            *step,
        )
        self.assertEqual(inflight.read_text(chained), inflight.InFlight(8, 2.0, 2, 5))
        # a 16-byte load writes four registers (a UR base register is not one of them)
        wide = _sass(
            ".L_x_1:", "@!P0 LDG.E.128 R8, desc[UR8][R2.64]", "FADD R6, R6, R11", *step
        )
        self.assertEqual(inflight.read_text(wide), inflight.InFlight(16, 1.0, 1, 3))
        # a load issued after the trip's last read is on the way at the next trip's first
        late = _sass(".L_x_1:", "FADD R6, R6, R4", "LDG.E R4, [R2.64]", *step)
        self.assertEqual(inflight.read_text(late), inflight.InFlight(4, 1.0, 1, 3))
        # the loop that loads the most bytes is the one read
        two = (
            _sass(".L_x_1:", "LDG.E R4, [R2.64]", "FADD R6, R6, R4", "BRA `(.L_x_1)")
            + "\n"
            + together.replace("L_x_1", "L_x_2")
        )
        self.assertEqual(inflight.read_text(two), inflight.InFlight(8, 1.0, 2, 4))
        # no loop: the program is the trip; nothing loaded: no reading
        flat = _sass(
            "LDG.E R4, [R2.64]",
            "LDG.E R5, [R2.64+0x4]",
            "FADD R6, R4, R5",
            "STG.E [R8.64], R6",
            "EXIT",
        )
        self.assertEqual(inflight.read_text(flat), inflight.InFlight(8, 1.0, 2, 5))
        self.assertIsNone(inflight.read_text(_sass("FADD R6, R4, R5", "EXIT")))

    def test_read_cubin_needs_the_launched_binary(self):
        # negative control: the same source compiled without the alignment a
        # launch specializes on loads scalars, and reads differently
        if not has_triton_package():
            self.skipTest("compiles with Triton (no GPU)")
        import triton
        import triton.language as tl
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource

        @triton.jit
        def k_sum(x, out, n, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            lanes = tl.arange(0, BLOCK)
            acc = tl.zeros([BLOCK], tl.float32)
            for start in range(pid * BLOCK, n, tl.num_programs(0) * BLOCK):
                offs = start + lanes
                acc += tl.load(x + offs, mask=offs < n, other=0.0)
            tl.store(out + pid, tl.sum(acc, axis=0))

        def read(attrs):
            # 4 warps, 512 lanes: 4 fp32 a thread a trip
            sig = {"x": "*fp32", "out": "*fp32", "n": "i32"}
            src = ASTSource(
                fn=k_sum, signature=sig, constexprs={"BLOCK": 512}, attrs=attrs
            )
            options = {"num_warps": 4, "num_stages": 1}
            return inflight.read_cubin(
                triton.compile(
                    src, target=GPUTarget("cuda", 90, 32), options=options
                ).asm["cubin"]
            )

        launched = read({(i,): [["tt.divisibility", 16]] for i in range(3)})
        plain = read({})
        self.assertEqual((launched.step_bytes, launched.loads), (16, 1))
        self.assertEqual((plain.step_bytes, plain.loads), (16, 4))
        self.assertEqual(launched.waits, 1.0)
        self.assertIsNone(inflight.read_cubin(b"not a binary"))


if __name__ == "__main__":
    run_tests()
