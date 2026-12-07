"""The fusion decision's measured constants, one table per device (cost.py
prices with the table of the device it decides for: `cost.Device.k`).

Data only: times in seconds and rates in bytes per second as measured; the
conversion to the decision's bytes currency is `cost.Device.bytes_of`. Policy
(the margin, the guards, the register budgets) is not here.

A device has named sets of the one table (`SETS`), each field with its source
(MICRO, CORPUS, BORROWED, NOMINAL), cited where it is set. `ACTIVE` is the
one switch: the set a build prices each device with. Offline scoring passes
a set instead (`SETS[name].k`), so swapping a field's source is one argument
there and one line here.
"""

from __future__ import annotations

import dataclasses


MICRO = "MICRO"  # a standalone microbenchmark's number
CORPUS = "CORPUS"  # a scalar fitted on corpus kernels
BORROWED = "BORROWED"  # another device's value (st-astra/INHERITED.md)
NOMINAL = "NOMINAL"  # a datasheet number, not measured


@dataclasses.dataclass(frozen=True)
class DeviceConstants:
    name: str  # the set's name: what a score table prints
    device: str  # the device the set prices: "H100" or "B200"
    bandwidth: float  # bytes per second a streaming kernel moves
    datasheet_bandwidth: float  # the datasheet's peak, as retile's roofline reads it
    round_seconds: float  # a dependent round trip under the kernel's own traffic
    stream_round_seconds: float  # one load's round trip in a streaming program
    stream_round_slow_seconds: float  # the slow end of that round trip's spread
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
    issue_lanes_per_sm: int  # fp32 lanes an SM issues a statement on per cycle
    issue_clock_hz: float  # the SM clock a streaming program issues at
    sector_bytes: int  # the unit a strided access pays per element

    @property
    def saturation_inflight_bytes(self) -> float:
        """Bytes in flight over the whole device at which a stream reaches the
        bandwidth (the bandwidth-delay product). Defined once: the price's
        starvation and the late reduction split read this value."""
        return self.bandwidth * self.stream_round_seconds


H100 = DeviceConstants(
    name="H100",
    device="H100",
    # the bytes currency's rate: what a streaming kernel moves per second on an
    # H100 (l2_rate_bench.py: a read stream 2.25 TB/s, torch copy_ 2.18 TB/s
    # moved, torch.sum 2.20; Inductor's T6 row kernel 50 MB in 22.6 us = 2.2;
    # peak is 3.35)
    bandwidth=2.2e12,
    # analysis/device_info.py's dram_bw_gbs (3350 for "NVIDIA H100", 7700 for
    # "NVIDIA B200") times 2**30, the number retile's sector side has always
    # divided by: a second bandwidth beside the measured one, kept so that no
    # retile decision moves; which of the two retile should read is unscored
    datasheet_bandwidth=3350 * 2**30,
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
    # needs saturation_inflight_bytes (0.97 MB) in flight, 7 KB an SM. The
    # in-flight microbenchmark (inflight_bench.py on h100c, 665 synthetic
    # stream cells, fixed and shuffled order) reads 1.05 MB: 2.33 TB/s at 0.43
    # to 0.45 us, whether the warps sit on half the SMs or on all of them.
    stream_round_seconds=0.44e-6,
    # the unsure band moves the round trip to the catalog agent's 0.8-1.0 us
    # per dependent step on the split channel-statistics kernels
    # (BB_SLOW_ROWS.md 2)
    stream_round_slow_seconds=1.0e-6,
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
    # a streaming program's issue rate, in emitted statements per element per
    # second: the SMs times 128 fp32 lanes at about 1.7 GHz. Provisional (the
    # post-pass's cost terms: cost.issue_seconds, retile). As seconds per warp
    # instruction over the device (1 / (SMs x 4 warp lanes x the clock)) that
    # is 1.114 ps here and 0.994 ps on a B200; the standalone microbenchmark
    # reads 1.10 / 1.00 ps (agent_space cfgterm, h100c and b200st, Dec 6: one
    # pointwise text at 9 to 296 M warp instructions), and the corpus's
    # compute-bound kernels with every SM occupied imply 1.11 to 1.30 / 0.87
    # to 1.19 ps: the three agree within x0.9 to x1.2, so there is no fitted
    # value. Below full occupancy a kernel takes x2.7 to x8 longer than this
    # rate says
    issue_lanes_per_sm=128,
    issue_clock_hz=1.7e9,
    # a DRAM sector: an access that is not coalesced pays one per element
    sector_bytes=32,
)

# the eager finalize is measured on a B200 by H100's method (b200st GPU 4,
# the 1845 MHz clock level; 70 points: 12.51 us per output + 1.538 us/MiB,
# |residual| 5.5 us at p50, 14.2 at p90); every other field is H100's value
_B200_FINALIZE = {"finalize_seconds": 12.5e-6, "finalize_bandwidth": 0.68e12}
_B200_DATASHEET = {"datasheet_bandwidth": 7700 * 2**30}
# the capacity of an in-kernel re-read is a share of the device's own L2:
# l2_rate_bench.py on a B200 (126.5 MiB L2) holds its plateau to 48 MiB, where
# H100's 40 / 60 would credit a working set of 84 MiB
_B200_L2 = {"l2_fraction": 0.38}
B200 = dataclasses.replace(
    H100, name="B200", device="B200", **_B200_FINALIZE, **_B200_DATASHEET, **_B200_L2
)

# the fields a B200 was measured for by H100's own scripts
# (st-astra/DEVICE_CONSTANTS.md D, H, "In-flight saturation").
# inflight_bench.py: the best sustained stream cell 7.26 TB/s on a 1845 MHz
# GPU and 7.28 on a 1965 MHz one (a floor: the plateau is not flat at the
# grid's edge; l2_rate_bench.py's read stream was 6.72), which with L0 0.48 us
# puts saturation_inflight_bytes at 3.5 MB where the build's borrowed set has
# 0.97; l2_rate_bench.py: an in-kernel re-read 4.35x the DRAM rate at its peak
# and resident to 0.38 of L2; persm_bench.py + persm_fit.py: 768 B a warp. Not
# the build's set: at 6.72e12, over the B200 takes measured both ways it kept
# -166 us where today's keeps +242 (st-astra/INHERITED.md); at 7.26e12 the
# price level goes from 1.46 over to 0.7 under, and the pair error to 40% from
# 16% unless a warp keeps 2 KB or more (the bytes a warp keeps are a fact of
# the emitted text, not one device number)
_B200_MICRO = {
    "bandwidth": 7.26e12,
    "stream_round_seconds": 0.48e-6,
    "warp_outstanding_bytes": 768,
    "l2_reread": 4.35,
    **_B200_L2,
}
B200_MICRO = dataclasses.replace(B200, name="B200_MICRO", **_B200_MICRO)


# a derived constant's source is its factors' (one label when they agree)
DERIVED = {"saturation_inflight_bytes": ("bandwidth", "stream_round_seconds")}


@dataclasses.dataclass(frozen=True)
class ConstantSet:
    """One device's table with where its numbers came from."""

    k: DeviceConstants
    default_source: str
    sources: dict[str, str] = dataclasses.field(default_factory=dict)

    def source(self, field: str) -> str:
        if field in DERIVED:
            sources = dict.fromkeys(self.source(f) for f in DERIVED[field])
            return "*".join(sorted(sources))
        return self.sources.get(field, self.default_source)


# round_seconds is set by the table's kernels within latency_bench's bounds,
# the slow round by the catalog's kernels, the finalize by the dev rows in situ
_FITTED = dict.fromkeys(
    (
        "round_seconds",
        "stream_round_slow_seconds",
        "finalize_seconds",
        "finalize_bandwidth",
    ),
    CORPUS,
)
_DATASHEET = dict.fromkeys(("datasheet_bandwidth", "sector_bytes"), NOMINAL)
_ISSUE = dict.fromkeys(("issue_lanes_per_sm", "issue_clock_hz"), NOMINAL)
_B200_OWN = {
    **dict.fromkeys(_B200_FINALIZE, CORPUS),
    **dict.fromkeys(_B200_L2, MICRO),
    **_DATASHEET,
}

_SETS = (
    ConstantSet(H100, MICRO, {**_FITTED, **_ISSUE, **_DATASHEET}),
    ConstantSet(B200, BORROWED, _B200_OWN),
    ConstantSet(
        B200_MICRO, BORROWED, {**_B200_OWN, **dict.fromkeys(_B200_MICRO, MICRO)}
    ),
)
SETS: dict[str, ConstantSet] = {s.k.name: s for s in _SETS}

# the one switch: the set a build prices each device with
ACTIVE = {"H100": "H100", "B200": "B200"}

# the sector is one number for every set: the sector counts (cost, configs,
# interpret) are taken before a device is known
SECTOR = H100.sector_bytes

# an H100's geometry, for a device that does not report its own (CPU, an old
# driver); a GPU's own is read from the driver (cost._device)
DEFAULT_SMS = 132
DEFAULT_L2_BYTES = 50 * 2**20
DEFAULT_REGFILE_BYTES = 256 * 2**10  # one SM's register file
DEFAULT_WARP_SLOTS = 64  # resident warps an SM holds
DEFAULT_BLOCKS = 32  # resident programs an SM holds


def device_name(major: int, minor: int, sms: int) -> str:
    """The device whose sets a GPU is priced with: H100's unless it is a B200."""
    return "B200" if (major, minor) == (10, 0) and sms == 148 else "H100"


def constants(device: str) -> DeviceConstants:
    """The table a build prices `device` with."""
    return SETS[ACTIVE[device]].k
