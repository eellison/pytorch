"""The fusion decision's measured constants, one table per device (cost.py
prices with the table of the device it decides for: `cost.Device.k`).

Data only: times in seconds and rates in bytes per second as measured; the
conversion to the decision's bytes currency is `cost.Device.bytes_of`. A
field is a microbenchmark's number, cited where it is set. Policy (the
margin, the guards, the register budgets) and geometry the device reports
(SMs, L2, register file) are not here. A device's field takes its own value
only when both devices were measured by one method; until then it keeps
H100's (st-astra/DEVICE_CONSTANTS.md).
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class DeviceConstants:
    name: str
    bandwidth: float  # bytes per second a streaming kernel moves
    round_seconds: float  # a dependent round trip under the kernel's own traffic
    stream_round_seconds: float  # one load's round trip in a streaming program
    warp_outstanding_bytes: int  # bytes a warp keeps on the way
    kernel_floor_seconds: float  # a kernel's least time
    launch_seconds: float  # one more launch in a sequence, above the floor
    trip_fixed_seconds: float  # a looped program's trip, less its bytes
    cta_bandwidth_1warp: float  # bytes per second one CTA of one warp streams
    sm_share_bandwidth: float  # bytes per second one SM streams
    t_cta_seconds: tuple[
        tuple[int, float], ...
    ]  # (warps, seconds an SM retires a CTA in)
    finalize_seconds: float  # the eager finalize's fixed time per output
    finalize_bandwidth: float  # bytes per second the eager finalize reads partials at
    l2_reread: float  # the in-kernel L2-resident re-read rate over the DRAM rate
    l2_fraction: (
        float  # the share of L2 an in-kernel re-read footprint stays resident in
    )
    l2_credit: float  # the speedup of a kernel reading what the previous one touched
    l2_credit_fraction: float  # the share of L2 that credit holds within
    store_sector_completed: float  # an amplified store sector the kernel completes
    store_completed_bytes: int  # the buffer size that discount was measured to


H100 = DeviceConstants(
    name="H100",
    # the bytes currency's rate: what a streaming kernel moves per second on an
    # H100 (l2_rate_bench.py: a read stream 2.25 TB/s, torch copy_ 2.18 TB/s
    # moved, torch.sum 2.20; Inductor's T6 row kernel 50 MB in 22.6 us = 2.2;
    # peak is 3.35)
    bandwidth=2.2e12,
    # one dependent global-memory round trip as a streaming kernel's programs
    # see it. agent_space/remote_bundle/latency_bench.py bounds it on an H100: a
    # pointer chase alone is 0.16-0.36 us a hop, a chase starved beside a
    # bandwidth-bound kernel on another stream 2-10 us depending on the overlap;
    # a kernel's own loads queue behind its own traffic, and the table's kernels
    # put that at about 2 us (T6 bf16's fused kernel: 43.7 us for 23.3
    # register-file rounds x 2 passes; the LN bwd row kernel, the stacked
    # rmsnorm). The one constant the kernels set within the bench's bounds.
    round_seconds=2.0e-6,
    # one load's round trip as a streaming program sees it, and what a warp
    # keeps on the way: agent_space/remote_bundle/persm_bench.py (an H100, 1 GB
    # read once; 448 rows of programs x warps x block x stages, none of which
    # spills by Triton's n_spills: persm_spills.py) fits
    # rate = min(bandwidth, resident x min(step, warps x W) / L0) at L0 0.44 us
    # and W 1 KB (32 B a thread): median error 5%, mean 14%; the step alone (no
    # per-warp cap) is wrong by 13x at its worst, and num_stages changes no row
    # (the loop is not pipelined). The 2x misses are the 1-2 warp rows at 256 B
    # a thread (80 registers, the loads serialized under the budget): register
    # pressure is the realizer's per-thread budget and the state guard's, not
    # this term's. L0 holds from 14% to 100% of the bandwidth: the full rate
    # needs 0.95 MB in flight, 7 KB an SM.
    stream_round_seconds=0.44e-6,
    warp_outstanding_bytes=1024,
    # a kernel's fixed costs, measured (agent_space/microbench/launch_gap.py,
    # H100, do_bench of k back-to-back copy kernels, k = 1 .. 8): a kernel takes
    # 2.1 us at least (64 KB: 5.26 us for one, +2.10 per extra; 1 MB: +2.27),
    # and above that floor one more launch in a sequence costs 0.45 us (8 MB:
    # +4.20 us per kernel of 3.8 us of bytes). The 3.0 us credit per launch
    # saved (T7's three ~6 us kernels, near the floor) over-priced the fusion
    # of a launch-bound pair (18 of the primary gate's 25 taken-and-slower rows
    # are under 100 us): a side under the floor is priced at the floor, and the
    # launch saved at the gap
    kernel_floor_seconds=2.1e-6,
    launch_seconds=0.45e-6,
    # a looped program's trip (a step's loads, the fold, the next step),
    # measured on synthetic kernels (agent_space/microbench/trip_bench.py, H100,
    # 64 trips, num_stages 1): a fixed 0.17 - 0.2 us per trip plus the step's
    # bytes at the CTA's own bandwidth, about 4 / 10 / 15 GB/s for 1 / 4 / 16
    # warps (a single CTA keeps 3 - 12 KB in flight whatever its step; the
    # warp-outstanding rule above reads 2.3 GB/s a warp), the SM's share of
    # the device (15.5 GB/s of the measured 2.05 TB/s) reached with 2 - 4 CTAs
    # per SM. Read by `cost.critical_path_bytes` alone (shadowed)
    trip_fixed_seconds=0.2e-6,
    cta_bandwidth_1warp=4.0e9,
    sm_share_bandwidth=15.5e9,
    # the per-program floor (plan 3as, DESIGN_per_cta.md): an SM retires CTAs at a
    # rate independent of their bytes once the bytes per program are small --
    # cta_bench: 1 KB and 256 B rows at fixed total bytes, 80 ns per CTA per SM at
    # 1-4 warps, 105 at 8, 213 at 16 (the mean_sum body itself 81-83; the
    # production kernel implies 111: the table is a lower bound)
    t_cta_seconds=((4, 80e-9), (8, 105e-9), (16, 213e-9)),
    # today's eager finalize (the wrapper's ws.view(parts, row).sum(dim=0) per
    # output, aten's reduce_kernel, and a cast for a half output), measured in
    # situ: the region less the same region with the finalize lines removed,
    # both in one chained CUDA-graph replay set, every split rung of the dev
    # rows (st-astra/DEVICE_CONSTANTS.md; h100c, 75 points, workspaces 17 KB to
    # 46 MB). Least squares: 10.07 us per output + 1.498 us per MiB of
    # workspace, |residual| 3.5 us at p50 and 10.4 at p90 (alone the same
    # lines take 7.74 us + 1.172 us/MiB). The time is not a line in every
    # shape: aten sums up to 255 values per thread in one block before it
    # splits a column over blocks, and the shapes just under that sit 15 to
    # 26 us above the line; a lane form's 90 to 300 MB workspace reads at 0.6
    # to 1.8 us/MiB. MO2 makes the finalize a kernel of its own and retires
    # both
    finalize_seconds=10.1e-6,
    finalize_bandwidth=0.70e12,
    # an L2-resident re-read costs bytes / l2_reread; a footprint is resident up to
    # l2_fraction of the device's L2 (the window of traffic since the touch for the
    # sides' credit, the capacity for an in-kernel re-read). Measured by
    # agent_space/remote_bundle/l2_rate_bench.py on an H100 (60 MB L2), one
    # streaming Triton kernel per point: a 16-40 MB footprint re-read in-kernel
    # streams at 23.9-25.3 TB/s against the DRAM stream's 2.25 (10.6-11.2x: the
    # plateau), 48 MB at 9.1x, 64 MB at 5.9x, 128 MB at 1.0x; a program's own
    # 16 KB slice re-read back to back at 10.5x, a 64 KB slice (256 MB in all)
    # at 1.2x. (The earlier 1.4 was agent_space/mo/l2_bench.py's torch.sum of
    # 2-32 MB tensors, launch-bound at those sizes.)
    l2_reread=11.0,
    l2_fraction=40 / 60,
    # the sides' credit for a buffer the previous kernel touched is another
    # measurement (l2_rate_bench.py `cross`: 20 producer + consumer pairs back to
    # back, the consumer a one-pass stream of the producer's input, less the
    # producers alone, against the same after a 512 MB flush): the consumer runs
    # 1.10x faster at 8 MB, 1.20x at 16 MB, and no faster from 24 MB on (0.75-0.98:
    # the producer's dirty lines are written back under it). A kernel-to-kernel
    # re-read is not the in-kernel stream: the launch, the ramp and the write-back
    # are in its time.
    l2_credit=1.2,
    l2_credit_fraction=16 / 60,
    # a store's amplified sectors the kernel completes (the store covers its
    # buffer: the sector's other bytes come from other lanes or programs) are
    # merged in L2 at a fraction of the sector price while the buffer is
    # resident: agent_space/microbench/store_amp.py (H100, Dec 3), a byte per
    # lane 128 B apart beside a 34 MB stream, 0.24 of the price into 0.5 MB,
    # 0.26 / 0.35 into 2 / 8 MB with the rows completed; sectors never
    # completed cost 2.8 to 3.3x (a read-modify-write), the model's 1.0 there
    # stands (sum_30fd's x16 store on 38 MB measured as part of its 36x)
    store_sector_completed=0.3,
    store_completed_bytes=8 * 2**20,
)

# the eager finalize is measured on a B200 by H100's method (b200st GPU 4,
# the 1845 MHz clock level; 70 points: 12.51 us per output + 1.538 us/MiB,
# |residual| 5.5 us at p50, 14.2 at p90); every other field is H100's value,
# not measured on a B200 by H100's method yet
B200 = dataclasses.replace(
    H100, name="B200", finalize_seconds=12.5e-6, finalize_bandwidth=0.68e12
)
