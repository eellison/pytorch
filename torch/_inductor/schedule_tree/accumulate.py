"""Accumulate forwarding: a scatter-add's one consumer absorbs the init.

    buf = init; scatter_add(buf, v); out = buf + h

writes buf's storage twice and reads it once more than the result needs. When
buf has no other observer the region is

    out = init + h; scatter_add(out, v)

The consumer keeps its place in the operation list and computes init + h (the
load of buf answered with the init's value, operands in the order it had, so
an element no update touches is the bits stock computes); the scatters are
retargeted to out and moved just after it, so every reader of out, a graph
output included, depends on the last scatter through the scheduler's ordinary
mutation versions. The init is left without a reader and dead node elimination
drops it. Each launch is one stock already knows how to emit.

The rewrite reassociates: (init + sum(v)) + h becomes (init + h) + sum(v), and
the updates are added into h one by one. With duplicate indices, updates small
against h can be lost entirely (100 updates of 1.0 onto 2**25 in float32 leave
2**25); it is exact only for integer dtypes, or one scatter of unique indices
into zeros. Special values (an intermediate overflow, an infinite init) differ
too wherever an update lands. Hence its own switch,
config.triton.schedule_tree_accumulate_forwarding, default off. Every
scatter-accumulate region's disposition is recorded either way."""

from __future__ import annotations

import copy
import dataclasses
import logging
import weakref
from typing import Any, TYPE_CHECKING
from unittest.mock import patch

import sympy

import torch
from torch.utils._ordered_set import OrderedSet

from .. import config, ir
from ..ops_handler import DefaultHandler, WrapperHandler
from ..utils import is_gpu, sympy_index_symbol, sympy_product
from ..virtualized import OpsValue, V


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class AccumulateRecord:
    """One scatter-accumulate region's disposition: the buffer the scatters
    accumulate into, the scatters in order, the one consumer ("" when the
    reason names none), why it is not forwardable ("" when it is), whether
    the rewrite was made (the switch), and config.deterministic at the time
    (not a decline: the rewrite is a fixed compile-time choice)."""

    buffer: str
    scatters: tuple[str, ...]
    consumer: str
    decline: str
    forwarded: bool
    nbytes: int  # the buffer's size at hint sizes
    deterministic: bool = False


# filled under config.triton.schedule_tree_shadow_log, as fusion.shadow_log is
accumulate_log: list[AccumulateRecord] = []

# the scatters an earlier scheduler build of the graph already recorded
_seen: weakref.WeakKeyDictionary[Any, OrderedSet[str]] = weakref.WeakKeyDictionary()


@dataclasses.dataclass(frozen=True, eq=False)
class _Value:
    # not a tuple: virtualized.OpsWrapper takes a tuple for several values
    op: str
    args: tuple[Any, ...]


def _mentions(x: object, name: str) -> bool:
    if isinstance(x, (list, tuple)):
        return any(_mentions(v, name) for v in x)
    return x == name if isinstance(x, str) else False


class _Probe(DefaultHandler):
    """Evaluates a consumer's body to a tree of op names, noting every read of
    `buf`: the index of each load, and whether any other op names it."""

    def __init__(self, buf: str) -> None:
        self.buf = buf
        self.loads: list[sympy.Expr] = []
        self.opaque = False
        self.indirect = 0

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if _mentions(args, self.buf) or _mentions(tuple(kwargs.values()), self.buf):
            self.opaque = True
        return _Value(name, args)

    def load(self, name: str, index: sympy.Expr) -> Any:
        if name == self.buf:
            self.loads.append(index)
        return _Value("load", (name, index))

    def masked(self, mask: Any, body: Callable[[], Any], other: Any) -> Any:
        return _Value("masked", (mask, body(), other))

    def indirect_indexing(self, *args: Any, **kwargs: Any) -> sympy.Symbol:
        self.indirect += 1
        return sympy_index_symbol(f"indirect{self.indirect}")


class _InitForward(WrapperHandler):
    """Answers the load of `buf` with the init's value at the same element."""

    def __init__(self, inner: Any, buf: str, init: Callable[[], Any]) -> None:
        super().__init__(inner)
        self._buf = buf
        self._init = init

    def load(self, name: str, index: sympy.Expr) -> Any:
        if name != self._buf:
            return self._inner.load(name, index)
        value = self._init()
        return value.value if isinstance(value, OpsValue) else value


def _forwarded(
    consumer: Callable[..., Any], init: Callable[..., Any], buf: str
) -> Callable[..., Any]:
    def inner_fn(index: Sequence[sympy.Expr]) -> Any:
        handler = _InitForward(V.get_ops_handler(), buf, lambda: init(index))
        with V.set_ops_handler(handler):
            return consumer(index)

    return inner_fn


def storage_of(target: object) -> ir.Buffer | None:
    """The buffer a mutation target names directly; None through any view."""
    while isinstance(target, ir.MutableBox):
        target = target.data
    return target if isinstance(target, ir.Buffer) else None


def full_coverage(layout: ir.OutputSpec) -> bool:
    """A pointwise write through `layout` stores every element of storage the
    buffer owns exactly once: no view, no offset, no gap, no broadcast."""
    if type(layout) is not ir.FixedLayout or layout.offset != 0:
        return False
    if any(s == 0 for s in layout.stride):
        return False
    return sympy.expand(layout.storage_size() - sympy_product(layout.size)) == 0


def _same_layout(a: ir.Layout, b: ir.Layout) -> bool:
    return (
        a.device == b.device
        and a.dtype == b.dtype
        and list(a.size) == list(b.size)
        and list(a.stride) == list(b.stride)
    )


def _structure(consumer: ir.ComputedBuffer, init: ir.ComputedBuffer) -> str:
    """ "" when the consumer's body is buf[i] + h[i] with h not reading buf."""
    buf = init.get_name()
    data = consumer.data
    index = [sympy_index_symbol(f"i{n}") for n in range(len(data.ranges))]
    probe = _Probe(buf)
    with (
        V.set_ops_handler(probe),
        patch.object(ir.FlexibleLayout, "allow_indexing", True),
    ):
        root = data.inner_fn(index)
        if isinstance(root, OpsValue):
            root = root.value

    def is_load(v: object) -> bool:
        return isinstance(v, _Value) and v.op == "load" and v.args[0] == buf

    def is_sum(v: object) -> bool:
        if not (isinstance(v, _Value) and v.op == "add" and len(v.args) == 2):
            return False
        return is_load(v.args[0]) != is_load(v.args[1])

    if probe.opaque:
        return f"{consumer.get_name()} reads {buf} through an op other than a load"
    if isinstance(root, _Value) and root.op.startswith("to_dtype"):
        if is_sum(root.args[0]):
            return "the sum is converted after the add (post-add narrowing)"
    if not is_sum(root):
        return f"{consumer.get_name()} is not {buf} + h"
    if len(probe.loads) != 1:
        return f"h reads {buf}"
    if probe.loads[0] != init.get_layout().make_indexer()(index):
        return f"{consumer.get_name()} reads {buf} at another element"
    return ""


def _name(op: ir.Operation) -> str:
    return op.get_outputs()[0].get_name()


def _mode(scatter: ir.ComputedBuffer) -> str | None:
    data = scatter.data
    return data.scatter_mode if isinstance(data, ir.Scatter) else None


class _Graph:
    """What the whole operation list says about each buffer name."""

    def __init__(self, operations: list[ir.Operation]) -> None:
        self.pos = {_name(op): n for n, op in enumerate(operations)}
        self.readers: dict[str, list[ir.Operation]] = {}
        self.mutators: dict[str, list[ir.Operation]] = {}
        self.aliased: OrderedSet[str] = OrderedSet()
        self.outputs = OrderedSet(V.graph.get_output_names())
        for op in operations:
            if isinstance(op, ir.ComputedBuffer) and type(op.data) is not ir.Scatter:
                names = list(op.get_read_names())
            else:
                # a scatter's index is read by its store, not by its body; an
                # extern kernel's get_read_names is its own name
                names = [dep.name for dep in op.get_read_writes().reads]
            for name in names:
                self.readers.setdefault(name, []).append(op)
            for out in op.get_outputs():
                for name in out.get_mutation_names():
                    self.mutators.setdefault(name, []).append(op)
                self.aliased.update(out.get_inputs_that_alias_output())


def _decline(
    init: ir.Buffer,
    scatters: list[ir.ComputedBuffer],
    operations: list[ir.Operation],
    graph: _Graph,
) -> tuple[str, ir.ComputedBuffer | None]:
    """(why the region is not forwardable or "", its one consumer if any)"""
    buf = init.get_name()
    for s in scatters:
        if _mode(s) != "atomic_add":
            return f"{s.get_name()} has mode {_mode(s)}, not atomic_add", None
        if storage_of(getattr(s.layout, "target", None)) is not init:
            return f"the destination of {s.get_name()} is a view of {buf}", None
    if torch.are_deterministic_algorithms_enabled():
        return "deterministic algorithms mode", None
    if config.batch_invariant:
        return "batch-invariant mode", None
    if config.numerics != "default":
        return f"numerics mode {config.numerics}", None
    if not (isinstance(init, ir.ComputedBuffer) and type(init.data) is ir.Pointwise):
        return f"{buf} is not written by a pointwise init", None
    if not full_coverage(init.layout) or init.data.dtype != init.get_dtype():
        return f"the init of {buf} is partial, gapped, broadcast or a view", None
    ours = OrderedSet([id(s) for s in scatters])
    if OrderedSet([id(m) for m in graph.mutators.get(buf, [])]) != ours:
        return f"{buf} has another mutation", None
    names = [buf, *(s.get_name() for s in scatters)]
    if any(n in graph.outputs for n in names):
        return f"{buf} is a graph output", None
    if any(n in graph.aliased for n in names):
        return f"{buf} is aliased by a view", None
    readers = [r for n in names for r in graph.readers.get(n, [])]
    if any(id(r) in ours for r in readers):
        return f"a scatter reads its destination {buf}", None
    if len(readers) != 1:
        who = ", ".join(sorted(_name(r) for r in readers)) or "nothing"
        return f"{buf} is read by {who}", None
    consumer = readers[0]
    name = _name(consumer)
    if not (
        isinstance(consumer, ir.ComputedBuffer) and type(consumer.data) is ir.Pointwise
    ):
        return f"the reader {name} is not pointwise", None
    first, last = graph.pos[buf], graph.pos[name]
    if last < graph.pos[scatters[-1].get_name()]:
        return f"{name} reads {buf} before the last scatter", consumer
    if name in graph.aliased or name in graph.mutators:
        return f"the consumer {name} is aliased or mutated", consumer
    if not full_coverage(consumer.layout):
        return f"the consumer {name} does not own full storage", consumer
    if not _same_layout(consumer.get_layout(), init.get_layout()):
        if consumer.get_dtype() != init.get_dtype():
            return f"{name} has another dtype than {buf} (post-add narrowing)", consumer
        return f"{name} has another layout than {buf}", consumer
    for op in operations[first + 1 : last]:
        if id(op) not in ours and any(o.get_mutation_names() for o in op.get_outputs()):
            return f"{_name(op)} mutates between the init and {name}", consumer
    return _structure(consumer, init) or _off_gpu([init, *scatters, consumer]), consumer


def _off_gpu(ops: list[ir.ComputedBuffer]) -> str:
    """The first buffer of the pattern that is not on a GPU ("" when all
    are). The region is recorded on every device and rewritten on GPUs only:
    nothing measured runs CPU codegen with the switch on."""
    names: OrderedSet[str] = OrderedSet()
    for op in ops:
        names.add(op.get_name())
        names.update(dep.name for dep in op.get_read_writes().reads)
    for name in names:
        buf = V.graph.try_get_buffer(name)
        device = (
            buf.get_device() if isinstance(buf, (ir.Buffer, ir.TensorBox)) else None
        )
        if device is None or not is_gpu(device.type):
            return f"{name} is on {device}, not on a GPU"
    return ""


def _forward(
    init: ir.ComputedBuffer,
    scatters: list[ir.ComputedBuffer],
    consumer: ir.ComputedBuffer,
    operations: list[ir.Operation],
) -> None:
    data = consumer.data
    consumer.data = ir.Pointwise(
        device=data.device,
        dtype=data.dtype,
        inner_fn=_forwarded(data.inner_fn, init.data.inner_fn, init.get_name()),
        ranges=list(data.ranges),
    )
    V.graph.mutated_buffers.add(consumer.get_name())
    for s in scatters:
        # a copy, not MutationLayoutSHOULDREMOVE(...): the constructor
        # realizes the target's lowering-time users
        layout = copy.copy(s.layout)
        if not isinstance(layout, ir.MutationLayoutSHOULDREMOVE):
            raise AssertionError(f"expected a mutation layout, got {type(layout)}")
        layout.target = ir.TensorBox(ir.StorageBox(consumer))
        s.layout = layout
    for buffer in (consumer, *scatters):
        # pyrefly: ignore [missing-attribute]
        buffer.get_default_sizes_body.clear_cache(buffer)
        # pyrefly: ignore [missing-attribute]
        buffer.get_free_symbol_uses.clear_cache(buffer)
    rest = [op for op in operations if not any(op is s for s in scatters)]
    at = next(n for n, op in enumerate(rest) if op is consumer) + 1
    operations[:] = rest[:at] + scatters + rest[at:]


def forward_accumulates(operations: list[ir.Operation]) -> None:
    seen = _seen.setdefault(V.graph, OrderedSet())
    groups: dict[str, list[ir.ComputedBuffer]] = {}
    inits: dict[str, ir.Buffer] = {}
    for op in operations:
        if not (
            isinstance(op, ir.ComputedBuffer)
            and isinstance(op.data, ir.Scatter)
            and isinstance(op.layout, ir.MutationLayoutSHOULDREMOVE)
            and op.get_name() not in seen
        ):
            continue
        init = op.layout.get_buffer()
        groups.setdefault(init.get_name(), []).append(op)
        inits[init.get_name()] = init
    # the last region first: once it forwards, its consumer reads what its
    # init read, which may be an earlier region's buffer
    for buf in reversed(list(groups)):
        scatters = groups[buf]
        if all(_mode(s) is None for s in scatters):
            continue
        seen.update(s.get_name() for s in scatters)
        init = inits[buf]
        why, consumer = _decline(init, scatters, operations, _Graph(operations))
        forwarded = False
        if not why and config.triton.schedule_tree_accumulate_forwarding:
            if not (isinstance(init, ir.ComputedBuffer) and consumer is not None):
                raise AssertionError(f"forwardable region without parts: {buf}")
            _forward(init, scatters, consumer, operations)
            forwarded = True
        names = tuple(s.get_name() for s in scatters)
        log.debug(
            "schedule_tree: accumulate into %s (scatters %s, consumer %s): %s",
            buf,
            ", ".join(names),
            consumer.get_name() if consumer else "none",
            why or ("forwarded" if forwarded else "forwardable, switch off"),
        )
        if config.triton.schedule_tree_shadow_log:
            numel = sympy_product(init.get_size())
            nbytes = V.graph.sizevars.optimization_hint(numel, fallback=0)
            nbytes *= init.get_dtype().itemsize
            accumulate_log.append(
                AccumulateRecord(
                    buf,
                    names,
                    consumer.get_name() if consumer else "",
                    why,
                    forwarded,
                    int(nbytes),
                    bool(config.deterministic),
                )
            )
