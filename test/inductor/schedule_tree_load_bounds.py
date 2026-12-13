"""A launched text's loads against the buffers its call passes: a test-harness
check that a load reads no element its tensor does not hold. The text is run
on the host in numpy before the kernel is launched, over every lane of every
program and every loop trip of one launch config, index values at the text's
own widths (int32 program ids and lane offsets, scalar arguments at their
signature types, `//` and `%` truncating as the text's do). A tl.load whose
index and mask come from indices alone is compared, on the lanes its mask
turns on, with the element count its tensor's storage holds from the data
pointer (a view's storage tail, not the view's own extent). Loaded data is
Unknown and absorbs every operation: a load with an Unknown index or mask is
reported unchecked, never passed, and data in a Python condition raises.
Nothing of the lowering, of its range proof or of TritonKernel.indexing is
read here: the text, the call's arguments and the config are all. A loop body
is run once per run of trips, so an index carried from one trip to the next in
a Python variable is not followed.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import math
import sys
import textwrap
from typing import Any, TYPE_CHECKING
from unittest import mock

import numpy as np

import torch
from torch._inductor.runtime import triton_heuristics as th
from torch.utils._ordered_set import OrderedSet


if TYPE_CHECKING:
    from collections.abc import Iterator


# a value's block dims come first, then LEAD axes of size 1 or more: one per
# grid dim, then one per loop statement of the text. numpy's broadcast and
# indexing then act on the block dims as the text's do
LEAD = 16
LANES = 1 << 22  # lanes run at once: programs and trips are taken in runs
WIDTHS = (8, 16, 32, 64)
INTS = {f"{u}int{b}": np.dtype(f"{u}int{b}").type for u in ("", "u") for b in WIDTHS}
SCALARS = {"i1": np.bool_, **{f"i{b}": INTS[f"int{b}"] for b in WIDTHS}}


class Unknown:
    """Data: every operation on it is data."""

    __array_ufunc__ = None

    def _data(self, *args: Any, **kwargs: Any) -> Unknown:
        return self

    __call__ = __getitem__ = _data

    def __getattr__(self, name: str) -> Unknown:
        if name.startswith("__"):
            raise AttributeError(name)
        return self

    def __bool__(self) -> bool:
        raise TypeError("data in a Python condition of the text")


_OPS = "add sub mul truediv floordiv mod pow and or xor lshift rshift"
for _op in _OPS.split():
    setattr(Unknown, f"__{_op}__", Unknown._data)
    setattr(Unknown, f"__r{_op}__", Unknown._data)
for _op in ["lt", "le", "gt", "ge", "eq", "ne", "neg", "pos", "invert", "abs"]:
    setattr(Unknown, f"__{_op}__", Unknown._data)
DATA = Unknown()


def _trunc(a: Any, b: Any) -> np.ndarray:
    return np.floor_divide(a - np.fmod(a, b), b)


class Lanes(np.ndarray):
    """An index or mask value of the text."""

    def to(self, dtype: Any, *args: Any, **kwargs: Any) -> Any:
        return self.astype(dtype).view(Lanes) if isinstance(dtype, type) else DATA

    def broadcast_to(self, *shape: Any) -> Lanes:
        return _spread(self, shape[0] if isinstance(shape[0], (list, tuple)) else shape)

    def __floordiv__(self, other: Any) -> Any:
        return _trunc(self, other).view(Lanes) if _known(other) else NotImplemented

    def __rfloordiv__(self, other: Any) -> Any:
        return _trunc(other, self).view(Lanes)

    def __mod__(self, other: Any) -> Any:
        return np.fmod(self, other).view(Lanes) if _known(other) else NotImplemented

    def __rmod__(self, other: Any) -> Any:
        return np.fmod(other, self).view(Lanes)


def _int(v: Any) -> int:
    return int(np.asarray(v).reshape(-1)[0]) if np.size(v) == 1 else int(v)


def _known(*values: Any) -> bool:
    return not any(isinstance(v, (Unknown, Pointer, Access)) for v in values)


def _lead(values: np.ndarray, axis: int) -> Lanes:
    shape = [1] * LEAD
    shape[axis] = -1
    return values.reshape(shape).view(Lanes)


def _spread(value: Any, shape: Any, dtype: Any = None) -> Lanes:
    value = np.asarray(value, dtype)
    tail = value.shape[-LEAD:] if value.ndim else (1,) * LEAD
    return np.broadcast_to(value, tuple(_int(n) for n in shape) + tail).view(Lanes)


@dataclasses.dataclass
class Pointer:
    name: str
    held: int  # elements from the data pointer to the end of the storage

    def __add__(self, index: Any) -> Access:
        return Access(self, index)


@dataclasses.dataclass
class Access:
    ptr: Pointer
    index: Any


@dataclasses.dataclass
class Read:
    kernel: str
    line: str
    ptr: str
    held: int
    config: dict[str, int]
    ints: tuple[int, ...]  # the call's integer arguments
    checked: bool = True
    lanes: int = 0
    low: int = 0
    high: int = -1

    @property
    def outside(self) -> bool:
        inside = 0 <= self.low <= self.high < self.held
        return self.checked and self.lanes > 0 and not inside

    def __str__(self) -> str:
        return (
            f"BOUNDS: {self.kernel}: `{self.line}` reads elements {self.low} to "
            f"{self.high} of {self.ptr}, which holds {self.held} (config "
            f"{self.config}, integer arguments {self.ints})"
        )


class _Helpers:
    def __getattr__(self, name: str) -> Any:
        if name in ("maximum", "minimum"):
            fn = getattr(np, name)
            return lambda a, b: fn(a, b).view(Lanes) if _known(a, b) else DATA
        return DATA


class _Text:
    """The `tl` of the runs of a text under one config."""

    constexpr = None

    def __init__(self, kernel: str, lines: list[str], grid: tuple[int, ...], cfg: Any):
        self.kernel, self.lines, self.cfg, self.grid = kernel, lines, cfg, grid
        self.ints: tuple[int, ...] = ()
        self.block = math.prod(v for k, v in cfg.items() if k.endswith("BLOCK"))
        self.pids = [_lead(np.arange(n, dtype=np.int32), i) for i, n in enumerate(grid)]
        self.span = 0  # programs times loop trips of the run in progress
        self.loops: dict[int, int] = {}  # a loop statement's line: its axis
        self.reads: dict[tuple[int, str], Read] = {}

    def __getattr__(self, name: str) -> Any:
        if name == "int1":
            return np.bool_
        return INTS.get(name, DATA)

    def programs(self, lo: int, hi: int) -> None:
        self.pids[0] = _lead(np.arange(lo, hi, dtype=np.int32), 0)
        self.span = (hi - lo) * math.prod(self.grid[1:])

    def range(self, *args: Any) -> Iterator[Lanes]:
        """A loop's trips in runs, on the axis of its statement."""
        lo, hi, step = (0, args[0], 1) if len(args) == 1 else (*args, 1)[:3]
        widths = [a.dtype for a in args if isinstance(a, np.ndarray)]
        dtype = np.result_type(*widths, np.int32)
        trips = np.arange(_int(lo), _int(hi), _int(step), dtype=dtype)
        line = sys._getframe(1).f_lineno
        axis = self.loops.setdefault(line, len(self.grid) + len(self.loops))
        return self._runs(trips, axis)

    def _runs(self, trips: np.ndarray, axis: int) -> Iterator[Lanes]:
        n = max(1, LANES // (self.span * self.block))
        for i in range(0, trips.size, n):
            run = trips[i : i + n]
            self.span *= run.size
            yield _lead(run, axis)
            self.span //= run.size

    def program_id(self, axis: int) -> Lanes:
        return self.pids[axis]

    def num_programs(self, axis: int) -> int:
        return self.grid[axis]

    def arange(self, start: Any, end: Any) -> Lanes:
        lanes = np.arange(_int(start), _int(end), dtype=np.int32)
        return lanes.reshape((-1,) + (1,) * LEAD).view(Lanes)

    def full(self, shape: Any, value: Any, dtype: Any) -> Any:
        if not isinstance(dtype, type) or not _known(value):
            return DATA
        return _spread(value, shape, dtype)

    def zeros(self, shape: Any, dtype: Any) -> Any:
        return self.full(shape, 0, dtype)

    def where(self, cond: Any, a: Any, b: Any) -> Any:
        if not _known(cond, a, b):
            return DATA
        out = np.where(cond, a, b)
        # two literals are an int32 in the text
        both = all(type(v) is int and abs(v) < 2**31 for v in (a, b))
        return (out.astype(np.int32) if both else out).view(Lanes)

    def broadcast_to(self, value: Any, *shape: Any) -> Any:
        if not _known(value):
            return DATA
        return _spread(
            value, shape[0] if isinstance(shape[0], (list, tuple)) else shape
        )

    def store(self, *args: Any, **kwargs: Any) -> None:
        return None

    def load(self, at: Any, mask: Any = None, other: Any = None, **kwargs: Any) -> Any:
        if isinstance(at, Pointer):
            at = Access(at, 0)
        if not isinstance(at, Access):
            return DATA
        ptr, n = at.ptr, sys._getframe(1).f_lineno
        line = self.lines[n - 1].strip()
        new = Read(self.kernel, line, ptr.name, ptr.held, self.cfg, self.ints)
        read = self.reads.setdefault((n, ptr.name), new)
        if not _known(at.index, mask):
            read.checked = False
            return DATA
        index = np.asarray(at.index)
        if mask is not None:
            index, mask = np.broadcast_arrays(index, np.asarray(mask, dtype=bool))
            index = index[mask]
        if index.size:
            low, high = int(index.min()), int(index.max())
            if read.lanes:
                low, high = min(low, read.low), max(high, read.high)
            read.low, read.high, read.lanes = low, high, read.lanes + index.size
        return DATA


def _argument(name: str, value: Any, kind: str | None) -> Any:
    if isinstance(value, torch.Tensor):
        nbytes = value.untyped_storage().nbytes()
        return Pointer(name, nbytes // value.element_size() - value.storage_offset())
    if value is None:
        return Pointer(name, 0)
    if isinstance(value, bool) or not isinstance(value, int):
        return DATA
    return _spread(value, [], SCALARS.get(kind or "", np.int64))


def check_text(
    src: str,
    args: tuple[Any, ...],
    signature: dict[str, str],
    inductor_meta: dict[str, Any],
    cfg: dict[str, int],
) -> list[Read]:
    """The loads of one launch of the text `src` with `args` under `cfg`."""
    tree = ast.parse(textwrap.dedent(src))
    fdef = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    fdef.decorator_list = []
    for a in fdef.args.args:
        a.annotation = None
    names = [a.arg for a in fdef.args.args]
    scalars = {n: v for n, v in zip(names, args) if isinstance(v, int)}
    grid = th.GridExpr.from_meta(inductor_meta, cfg).eval_slow({**scalars, **cfg})
    text = _Text(fdef.name, src.splitlines(), tuple(map(int, grid)), cfg)
    text.ints = tuple(scalars.values())
    scope: dict[str, Any] = {
        "tl": text,
        "range": text.range,
        "triton_helpers": _Helpers(),
        "libdevice": DATA,
        "tl_math": DATA,
        "triton": DATA,
        "math": math,
    }
    exec(compile(ast.Module([fdef], type_ignores=[]), f"<{fdef.name}>", "exec"), scope)
    bound = [_argument(n, v, signature.get(n)) for n, v in zip(names, args)]
    blocks = {n: cfg[n] for n in names[len(args) :]}
    step = max(1, LANES // (text.block * math.prod(text.grid[1:]) or 1))
    for lo in range(0, text.grid[0] if all(text.grid) else 0, step):
        text.programs(lo, min(lo + step, text.grid[0]))
        scope[fdef.name](*bound, **blocks)
    return list(text.reads.values())


def check_launch(
    tuner: Any,
    args: tuple[Any, ...],
    launcher: Any = None,
    seen: OrderedSet[Any] | None = None,
) -> list[Read]:
    """The loads of a launch of `tuner` with `args`: under `launcher`'s
    config, else under every config the tuner holds. A (text, signature,
    grid, config, sizes) in `seen` is not run again."""
    held = [la.config for la in tuner.launchers]
    held = held or [r.config for r in tuner.compile_results] or tuner.configs or []
    cfgs = [launcher.config] if launcher is not None else held
    signature = tuner.triton_meta.get("signature", {})
    meta = tuner.inductor_meta
    bound = [_argument("", a, None) for a in args]
    sizes = tuple(b.held if isinstance(b, Pointer) else str(b) for b in bound)
    text = (tuner.fn.src, str(signature), str(meta.get("grid_type")), sizes)
    reads: list[Read] = []
    for cfg in cfgs:
        cfg = th.config_to_dict(cfg)
        key = (*text, tuple(sorted(cfg.items())))
        if seen is None or key not in seen:
            reads += check_text(tuner.fn.src, args, signature, meta, cfg)
        if seen is not None:
            seen.add(key)
    return reads


@contextlib.contextmanager
def checked_launches() -> Iterator[list[Read]]:
    """Every launch and every benchmark of a config inside the block has its
    text checked first; a read outside its buffer raises before the kernel
    runs. Yields the reads made so far."""
    reads: list[Read] = []
    seen: OrderedSet[Any] = OrderedSet()
    run, bench = th.CachingAutotuner.run, th.CachingAutotuner.bench
    live = [True]

    def check(tuner: Any, args: tuple[Any, ...], launcher: Any = None) -> None:
        if not live[0]:
            return
        new = check_launch(tuner, args, launcher, seen)
        reads.extend(new)
        outside = [str(r) for r in new if r.outside]
        if outside:
            raise AssertionError("\n".join(outside))

    def checked_run(tuner: Any, *args: Any, **kwargs: Any) -> Any:
        check(tuner, args)
        return run(tuner, *args, **kwargs)

    def checked_bench(tuner: Any, launcher: Any, *args: Any, **kwargs: Any) -> Any:
        check(tuner, args, launcher)
        return bench(tuner, launcher, *args, **kwargs)

    with (
        mock.patch.object(th.CachingAutotuner, "run", checked_run),
        mock.patch.object(th.CachingAutotuner, "bench", checked_bench),
    ):
        try:
            yield reads
        finally:
            live[0] = False
