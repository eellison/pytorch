"""The passive dataset: kernel IR x config x device -> time, registers.

Off unless TORCHINDUCTOR_SCHEDULE_TREE_DATASET names a directory. Then every
config the autotuner benchmarks (exhaustive or coordinate descent, a plain
Inductor kernel or a tree kernel) and every arbiter decision appends one JSON
row to a per-process file there:

  prov.<tag>.json      the process: versions, devices, environment, the hash
                       of the sources as imported (written at the first row)
  kernels.<tag>.jsonl  one row per autotuner: kernel key, size hints, meta
  configs.<tag>.jsonl  one "bench" row per benchmarked config, failures
                       included, in search order, with the benchmarker's
                       per-iteration timings; one "selected" row per
                       search (its candidates, its winner); one "tuned" row
                       per kernel a measurement is attributed to
  ir.<tag>.jsonl       one row per defined kernel: the scheduler nodes' IR
  decisions.<tag>.jsonl  the arbiter's records
  src/<hash>.py        content-addressed kernel and sequence sources
  counts.<tag>.json    rows attempted / written per kind (written at exit)

<tag> is host.pid.start. Every row carries `n`, its 1-based number within its
file, so a lost row shows as a gap; a write that fails is counted, warned once
and never raised into the compile. Rows of one kernel join on `kernel_key`
(the function's text with its name removed, the autotune lookup table's
normalization) within one <tag>.

This module imports only the standard library at import time: the autotuner
loads it from its slow path.
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import weakref
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Iterator


SCHEMA = 1
ENV = "TORCHINDUCTOR_SCHEDULE_TREE_DATASET"
# the inductor_meta keys a kernel row keeps (the search's settings as the
# codegen fixed them)
META_KEYS = (
    "kernel_name",
    "autotune_hints",
    "num_load",
    "num_store",
    "num_reduction",
    "reduction_hint",
    "tiling_scores",
    "coordinate_descent_tuning",
    "coordinate_descent_search_radius",
    "coordinate_descent_check_all_directions",
    "max_autotune",
    "max_autotune_pointwise",
    "autotune_pointwise",
    "min_split_scan_rblock",
    "spill_threshold",
    "dynamic_scale_rblock",
    "are_deterministic_algorithms_enabled",
)

_START = time.time()
# rows are numbered and written under one lock (compile threads share a file)
_LOCK = threading.RLock()
# per pid (a forked worker writes its own files)
_state: dict[int, dict[str, Any]] = {}
_warned = False


def sink() -> str | None:
    return os.environ.get(ENV) or None


def _st() -> dict[str, Any]:
    pid = os.getpid()
    st = _state.get(pid)
    if st is None:
        st = _state[pid] = {
            "tag": f"{socket.gethostname()}.{pid}.{int(_START * 1000)}",
            "attempted": {},
            "written": {},
            "failed": {},
            "sources": {},
            "prov": False,
            "tuners": weakref.WeakKeyDictionary(),
            "n_tuners": 0,
        }
        atexit.register(_write_counts)
    return st


def counts() -> dict[str, Any]:
    st = _st()
    regs = sys.modules.get("torch._inductor.schedule_tree.regs")
    return {
        "schema": SCHEMA,
        "tag": st["tag"],
        "attempted": dict(st["attempted"]),
        "written": dict(st["written"]),
        "failed": dict(st["failed"]),
        "register_write_failures": getattr(regs, "WRITE_FAILURES", None),
    }


def _fail(kind: str, e: BaseException) -> None:
    global _warned
    st = _st()
    with _LOCK:
        st["failed"][kind] = st["failed"].get(kind, 0) + 1
    _write_counts()
    if not _warned:
        _warned = True
        print(
            f"schedule_tree dataset: a {kind} row was not written to {sink()}: "
            f"{type(e).__name__}: {e} (counted; later failures are silent)",
            file=sys.stderr,
        )


def _write_counts() -> None:
    d = sink()
    st = _state.get(os.getpid())
    if d is None or st is None or not st["attempted"]:
        return
    # rewritten after every row (a forked worker leaves through os._exit and
    # a killed process leaves no atexit): the counts on disk are never more
    # than one row behind
    path = os.path.join(d, f"counts.{st['tag']}.json")
    try:
        with _LOCK:
            with open(path + ".tmp", "w") as f:
                json.dump(counts(), f)
            os.replace(path + ".tmp", path)
    except OSError as e:
        print(f"schedule_tree dataset: counts not written: {e}", file=sys.stderr)


CONTEXT: dict[str, Any] = {}


def set_context(**kv: Any) -> None:
    """What the caller is compiling (a harness's case and mode), carried by
    every later row as `ctx`."""
    CONTEXT.clear()
    CONTEXT.update(kv)


def append(kind: str, row: dict[str, Any]) -> bool:
    """One row to this process's `kind` file; False when there is no sink or
    the write failed (counted)."""
    d = sink()
    if d is None:
        return False
    st = _st()
    with _LOCK:
        n = st["attempted"][kind] = st["attempted"].get(kind, 0) + 1
        try:
            os.makedirs(d, exist_ok=True)
            if not st["prov"]:
                st["prov"] = True
                with open(os.path.join(d, f"prov.{st['tag']}.json"), "w") as f:
                    json.dump(provenance(), f, default=str)
            line = json.dumps(
                {
                    "schema": SCHEMA,
                    "kind": kind,
                    "n": n,
                    "t": time.time(),
                    "ctx": dict(CONTEXT),
                    **row,
                },
                default=str,
            )
            with open(os.path.join(d, f"{kind}.{st['tag']}.jsonl"), "a") as f:
                f.write(line + "\n")
        except (OSError, TypeError, ValueError) as e:
            _fail(kind, e)
            return False
        st["written"][kind] = st["written"].get(kind, 0) + 1
    _write_counts()
    return True


def put_source(text: str) -> str | None:
    """A source stored once under its content hash; the hash (None, no sink)."""
    d = sink()
    if d is None:
        return None
    key = hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]
    st = _st()
    with _LOCK:
        if key in st["sources"]:
            return key
        st["attempted"]["src"] = st["attempted"].get("src", 0) + 1
        try:
            path = os.path.join(d, "src", f"{key}.py")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if not os.path.exists(path):
                tmp = f"{path}.{st['tag']}.tmp"
                with open(tmp, "w") as f:
                    f.write(text)
                os.replace(tmp, path)
        except OSError as e:
            _fail("src", e)
            return key
        st["sources"][key] = True
        st["written"]["src"] = st["written"].get("src", 0) + 1
    return key


_NAME = re.compile(r"^def\s+[\w.]+\s*\(", re.MULTILINE)


def kernel_text(src: str) -> str:
    """A kernel's function text with its name removed: from `def` to the end
    of the function, whatever module text surrounds it."""
    m = _NAME.search(src)
    if m is None:
        return src.strip()
    lines = src[m.start() :].split("\n")
    end = len(lines)
    for i, line in enumerate(lines[1:], 1):
        if line and not line[0].isspace() and not line.startswith(")"):
            end = i
            break
    return _NAME.sub("def (", "\n".join(lines[:end]).strip(), count=1)


def kernel_key(src: str) -> str:
    return hashlib.sha256(kernel_text(src).encode("utf-8")).hexdigest()[:32]


def _file_hash(paths: list[str]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        try:
            with open(p, "rb") as f:
                h.update(p.rsplit("torch/", 1)[-1].encode())
                h.update(f.read())
        except OSError:
            h.update(b"missing")
    return h.hexdigest()[:16]


def provenance() -> dict[str, Any]:
    """The process as it runs: versions, the hash of the Inductor sources as
    imported (not what a checkout says), devices, the environment."""
    import torch

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tree = os.path.dirname(os.path.abspath(__file__))
    sources = [os.path.join(tree, f) for f in os.listdir(tree) if f.endswith(".py")]
    shared = [
        os.path.join(root, *p.split("/"))
        for p in (
            "runtime/triton_heuristics.py",
            "runtime/coordinate_descent_tuner.py",
            "runtime/benchmarking.py",
            "codegen/triton.py",
            "codegen/simd.py",
            "scheduler.py",
            "config.py",
        )
    ]
    out: dict[str, Any] = {
        "schema": SCHEMA,
        "tag": _st()["tag"],
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "start": _START,
        "argv": sys.argv,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_git": torch.version.git_version,
        "torch_file": torch.__file__,
        "cuda": torch.version.cuda,
        "tree_hash": _file_hash(sources),
        "inductor_hash": _file_hash(shared),
        "env": {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("TORCHINDUCTOR_", "ST_", "TRITON_", "CUDA_", "TORCH_"))
        },
    }
    try:
        import triton

        out["triton"] = triton.__version__
        out["triton_file"] = triton.__file__
    except ImportError:
        out["triton"] = None
    cost = sys.modules.get("torch._inductor.schedule_tree.cost")
    out["model_fingerprint"] = getattr(cost, "MODEL_FINGERPRINT", None)
    try:
        out["devices"] = [
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "uuid": str(torch.cuda.get_device_properties(i).uuid),
                "capability": torch.cuda.get_device_capability(i),
                "memory": torch.cuda.get_device_properties(i).total_memory,
            }
            for i in range(torch.cuda.device_count())
        ]
    except Exception as e:
        out["devices"] = f"{type(e).__name__}: {e}"
    state = device_state(0)
    out["driver"] = state.get("driver")
    out["device_state"] = state
    return out


_SMI = (
    "uuid,clocks.current.graphics,clocks.current.sm,clocks.current.memory,"
    "power.draw,temperature.gpu,utilization.gpu,utilization.memory,memory.used,"
    "pstate,clocks_throttle_reasons.active,driver_version"
)


def device_state(index: int | None = None) -> dict[str, Any]:
    """The GPU's clocks, power, temperature, utilization, throttle reasons and
    the number of compute processes on it (contention), now. NVML when it is
    importable, else one nvidia-smi query; {"error": ...} when neither works."""
    import torch

    out: dict[str, Any] = {"t": time.time()}
    try:
        if index is None:
            index = torch.cuda.current_device()
        uuid = "GPU-" + str(torch.cuda.get_device_properties(index).uuid)
    except Exception as e:
        return {**out, "error": f"{type(e).__name__}: {e}"[:200]}
    out["uuid"] = uuid
    try:
        import pynvml as nv

        nv.nvmlInit()
        h = nv.nvmlDeviceGetHandleByUUID(uuid.encode())

        def get(fn: Any, *a: Any) -> Any:
            try:
                return fn(h, *a)
            except nv.NVMLError:
                return None

        util = get(nv.nvmlDeviceGetUtilizationRates)
        mem = get(nv.nvmlDeviceGetMemoryInfo)
        procs = get(nv.nvmlDeviceGetComputeRunningProcesses)
        driver = nv.nvmlSystemGetDriverVersion()
        out.update(
            source="nvml",
            clock_graphics_mhz=get(nv.nvmlDeviceGetClockInfo, nv.NVML_CLOCK_GRAPHICS),
            clock_sm_mhz=get(nv.nvmlDeviceGetClockInfo, nv.NVML_CLOCK_SM),
            clock_mem_mhz=get(nv.nvmlDeviceGetClockInfo, nv.NVML_CLOCK_MEM),
            power_mw=get(nv.nvmlDeviceGetPowerUsage),
            temperature_c=get(nv.nvmlDeviceGetTemperature, nv.NVML_TEMPERATURE_GPU),
            util_gpu=getattr(util, "gpu", None),
            util_mem=getattr(util, "memory", None),
            memory_used=getattr(mem, "used", None),
            pstate=get(nv.nvmlDeviceGetPerformanceState),
            throttle_reasons=get(nv.nvmlDeviceGetCurrentClocksThrottleReasons),
            compute_procs=len(procs) if procs is not None else None,
            driver=driver.decode() if isinstance(driver, bytes) else driver,
        )
        return out
    except Exception as e:
        out["nvml_error"] = f"{type(e).__name__}: {e}"[:120]
    try:
        cp = subprocess.run(
            ["nvidia-smi", f"--query-gpu={_SMI}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        for line in cp.stdout.splitlines():
            vals = [v.strip() for v in line.split(",")]
            if vals and vals[0] == uuid:
                row = dict(zip(_SMI.split(","), vals))
                out.update(source="nvidia-smi", smi=row, driver=row["driver_version"])
                return out
        out["error"] = f"nvidia-smi: no row for {uuid} (rc {cp.returncode})"
    except (OSError, subprocess.SubprocessError) as e:
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    return out


def record_ir(src_code: str, nodes: list[Any], kernel_name: str) -> None:
    """A defined kernel's scheduler IR (each node's debug_str), keyed like its
    config rows."""
    try:
        text = []
        for n in nodes:
            dbg = getattr(n, "debug_str", None)
            text.append(dbg() if callable(dbg) else str(n))
        append(
            "ir",
            {
                "kernel_key": kernel_key(src_code),
                "kernel_name": kernel_name,
                "src": put_source(src_code),
                "nodes": text,
            },
        )
    except Exception as e:
        _fail("ir", e)


def _config_dict(cfg: Any) -> dict[str, Any] | None:
    if cfg is None or not hasattr(cfg, "kwargs"):
        return None
    return {**cfg.kwargs, "num_warps": cfg.num_warps, "num_stages": cfg.num_stages}


def _jsonable(v: Any) -> Any:
    try:
        json.dumps(v)
        return v
    except (TypeError, ValueError):
        return str(v)


def _tuner(at: Any) -> dict[str, Any]:
    """This autotuner's recording state; its kernel row is written the first
    time it is seen."""
    tuners = _st()["tuners"]
    ts = tuners.get(at)
    if ts is not None:
        return ts
    src = getattr(getattr(at, "fn", None), "src", "") or ""
    props = getattr(at, "device_props", None)
    st = _st()
    st["n_tuners"] += 1
    ts = tuners[at] = {
        "key": kernel_key(src),
        "tuner": st["n_tuners"],
        "order": 0,
        "phase": "other",
        "search": 0,
    }
    meta = getattr(at, "inductor_meta", None) or {}
    append(
        "kernels",
        {
            "kernel_key": ts["key"],
            "tuner": ts["tuner"],
            "kernel_name": getattr(getattr(at, "fn", None), "__name__", None),
            "src": put_source(src),
            "size_hints": _jsonable(getattr(at, "size_hints", None)),
            "heuristic": str(getattr(at, "heuristic_type", None)),
            "meta": {k: _jsonable(meta[k]) for k in META_KEYS if k in meta},
            "device": {
                "type": getattr(props, "type", None),
                "index": getattr(props, "index", None),
                "name": getattr(props, "name", None),
            },
        },
    )
    return ts


@contextlib.contextmanager
def _raw_samples() -> Iterator[list[list[float]]]:
    """The per-iteration timings of one bench(). Inductor's benchmarker times
    every iteration with its own event pair (the estimation iterations, then
    the benchmark iterations) and returns only the minimum; while this is
    active the vectors are kept too. The value the autotuner gets is still the
    benchmarker's own."""
    got: list[list[float]] = []
    mod = sys.modules.get("torch._inductor.runtime.benchmarking")
    b = getattr(mod, "benchmarker", None)
    orig = getattr(b, "get_event_pairs_min_timing", None)
    if orig is None or "get_event_pairs_min_timing" in vars(b):
        yield got
        return

    def keep(event_pairs: Any) -> float:
        try:
            got.append([s.elapsed_time(e) for s, e in event_pairs])
        except Exception as e:
            _fail("samples", e)
        return orig(event_pairs)

    b.get_event_pairs_min_timing = keep
    try:
        yield got
    finally:
        vars(b).pop("get_event_pairs_min_timing", None)


def _bench_row(
    at: Any,
    launcher: Any,
    ms: float | None,
    error: str | None,
    t0: float,
    samples: list[list[float]] | None = None,
) -> None:
    ts = _tuner(at)
    ts["order"] += 1
    if error is not None:
        outcome = "error"
    elif ms is not None and ms != float("inf"):
        outcome = "timed"
    else:
        why = getattr(at, "benchmark_failure_reasons", {}).get(launcher)
        outcome = str(getattr(why, "name", why) or "inf").lower()
    append(
        "configs",
        {
            "event": "bench",
            "kernel_key": ts["key"],
            "tuner": ts["tuner"],
            "search": ts["search"],
            "phase": ts["phase"],
            "order": ts["order"],
            "config": _config_dict(getattr(launcher, "config", None)),
            "time_ms": ms if outcome == "timed" else None,
            "outcome": outcome,
            "error": error,
            "n_regs": getattr(launcher, "n_regs", None),
            "n_spills": getattr(launcher, "n_spills", None),
            "shared": getattr(launcher, "shared", None),
            "cache_hash": getattr(launcher, "cache_hash", None),
            "bench_s": round(time.time() - t0, 4),
            # time_ms is the minimum over both vectors
            "est_ms": samples[0] if samples and len(samples) == 2 else None,
            "samples_ms": samples[1] if samples and len(samples) == 2 else None,
        },
    )


def _compile_error_row(at: Any, cfg: Any, error: str) -> None:
    ts = _tuner(at)
    ts["order"] += 1
    append(
        "configs",
        {
            "event": "bench",
            "kernel_key": ts["key"],
            "tuner": ts["tuner"],
            "search": ts["search"],
            "phase": ts["phase"],
            "order": ts["order"],
            "config": _config_dict(cfg),
            "time_ms": None,
            "outcome": "compile_error",
            "error": error,
            "n_regs": None,
            "n_spills": None,
            "shared": None,
            "cache_hash": None,
            "bench_s": None,
        },
    )


def record_tuned(at: Any) -> int | None:
    """A "tuned" row for an autotuner a measurement is about to be attributed
    to: the launcher it runs now, how many it still holds (1 once tuned) and
    how many searches and benches led there. Returns the autotuner's id in
    this process's rows (None when the row cannot be written)."""
    try:
        ts = _tuner(at)
        launchers = getattr(at, "launchers", None) or []
        l = launchers[0] if launchers else None
        append(
            "configs",
            {
                "event": "tuned",
                "kernel_key": ts["key"],
                "tuner": ts["tuner"],
                "searches": ts["search"],
                "benched": ts["order"],
                "n_launchers": len(launchers),
                "config": _config_dict(getattr(l, "config", None)),
                "n_regs": getattr(l, "n_regs", None),
                "n_spills": getattr(l, "n_spills", None),
                "cache_hash": getattr(l, "cache_hash", None),
            },
        )
        return ts["tuner"]
    except Exception as e:
        _fail("configs", e)
        return None


def _search(phase: str, fn: Any) -> Any:
    """`fn` (a search over configs) run with its bench rows tagged `phase`,
    the device's state sampled before and after, and a "selected" row for
    the launcher the search leaves (its result, else the autotuner's one)."""

    @functools.wraps(fn)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        if sink() is None:
            return fn(self, *args, **kwargs)
        try:
            ts = _tuner(self)
            before, ts["phase"] = ts["phase"], phase
            ts["search"] += 1
            search = ts["search"]
            index = getattr(getattr(self, "device_props", None), "index", None)
            state = device_state(index)
            candidates = [
                _config_dict(getattr(l, "config", None))
                for l in getattr(self, "launchers", None) or []
            ]
        except Exception as e:
            _fail("configs", e)
            return fn(self, *args, **kwargs)
        result, error = None, None
        try:
            result = fn(self, *args, **kwargs)
        except BaseException as e:
            error = f"{type(e).__name__}: {e}"[:300]
            raise
        finally:
            ts["phase"] = before
            _selected(self, ts, search, phase, candidates, result, error, state, index)
        return result

    return wrapped


def _selected(
    at: Any,
    ts: dict[str, Any],
    search: int,
    phase: str,
    candidates: list[Any],
    result: Any,
    error: str | None,
    state: dict[str, Any],
    index: int | None,
) -> None:
    """The search's terminal row: the launcher it leaves, or its error."""
    try:
        launchers = getattr(at, "launchers", None) or []
        winner = result if hasattr(result, "config") else None
        if winner is None and len(launchers) == 1 and error is None:
            winner = launchers[0]
        append(
            "configs",
            {
                "event": "selected",
                "kernel_key": ts["key"],
                "tuner": ts["tuner"],
                "search": search,
                "phase": phase,
                "error": error,
                "benched": ts["order"],
                "candidates": candidates,
                "config": _config_dict(getattr(winner, "config", None)),
                "n_regs": getattr(winner, "n_regs", None),
                "n_spills": getattr(winner, "n_spills", None),
                "cache_hash": getattr(winner, "cache_hash", None),
                "device_before": state,
                "device_after": device_state(index),
            },
        )
    except Exception as e:
        _fail("configs", e)


def install(cls: Any) -> None:
    """Wrap the autotuner class's bench and its searches so each benchmarked
    config writes a row; idempotent. Not called unless the sink is set, so
    the class is untouched by default."""
    if getattr(cls.bench, "_schedule_tree_dataset", False):
        return
    bench = cls.bench

    @functools.wraps(bench)
    def recorded(self: Any, launcher: Any, *args: Any, **kwargs: Any) -> Any:
        if sink() is None:
            return bench(self, launcher, *args, **kwargs)
        t0 = time.time()
        with _raw_samples() as samples:
            try:
                ms = bench(self, launcher, *args, **kwargs)
            except Exception as e:
                error = f"{type(e).__name__}: {e}"[:300]
                try:
                    _bench_row(self, launcher, None, error, t0, samples)
                except Exception as e2:
                    _fail("configs", e2)
                raise
        try:
            _bench_row(self, launcher, ms, None, t0, samples)
        except Exception as e:
            _fail("configs", e)
        return ms

    precompile_config = cls._precompile_config

    @functools.wraps(precompile_config)
    def compiled(self: Any, cfg: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return precompile_config(self, cfg, *args, **kwargs)
        except Exception as e:
            # a config whose compile raises never reaches bench(): its row
            if sink() is not None:
                try:
                    _compile_error_row(self, cfg, f"{type(e).__name__}: {e}"[:300])
                except Exception as e2:
                    _fail("configs", e2)
            raise

    recorded._schedule_tree_dataset = True  # type: ignore[attr-defined]
    recorded._schedule_tree_original = {  # type: ignore[attr-defined]
        "bench": bench,
        "_precompile_config": precompile_config,
        "autotune_to_one_config": cls.autotune_to_one_config,
        "_coordinate_descent_tuning": cls._coordinate_descent_tuning,
        "_combo_sequential_autotune": cls._combo_sequential_autotune,
    }
    cls.bench = recorded
    cls._precompile_config = compiled
    cls.autotune_to_one_config = _search("exhaustive", cls.autotune_to_one_config)
    cls._coordinate_descent_tuning = _search("coordesc", cls._coordinate_descent_tuning)
    cls._combo_sequential_autotune = _search("combo", cls._combo_sequential_autotune)


def uninstall(cls: Any) -> None:
    original = getattr(cls.bench, "_schedule_tree_original", None)
    if original is not None:
        for name, fn in original.items():
            setattr(cls, name, fn)
