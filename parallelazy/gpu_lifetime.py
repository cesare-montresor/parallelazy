"""Lifetime helpers for GPU tensors shared across processes.

- :class:`GpuLease` extends the validity of a ``sync_gpu`` topic message beyond its
  callback (see :meth:`parallelazy.Plugin.topic_retain`), so deferred handlers such as
  :class:`~parallelazy.KeyedCoalescingExecutor` need not copy tensors.
- :class:`LifetimeProbe` is the debug check (``debug_gpu_lifetime=True`` or
  ``PARALLELAZY_DEBUG_GPU_LIFETIME=1``) that warns when a received tensor outlives a
  callback that did not retain its message.
- :func:`is_graph_pool_tensor` detects tensors allocated from a CUDA-graph private
  memory pool, so they are cloned before crossing a process boundary even when the
  user did not call :func:`~parallelazy.mark_graph_output`.
"""

from __future__ import annotations

import bisect
import logging
import os
import threading
import weakref
from typing import Any

import torch

logger = logging.getLogger(__name__)

_TRUTHY = {"1", "true", "yes", "on"}


def env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY


# =====================================================================
# Leases: keep a sync_gpu message valid after its callback returns.
# =====================================================================


class GpuLease:
    """Ownership token for one received ``sync_gpu`` message.

    While a lease is held, the producer will not reuse the message's event slot, so
    its tensors stay valid. Call :meth:`release` (or use the lease as a context
    manager) once the last GPU work that reads them has been enqueued; the release is
    recorded on ``stream`` (default: the current stream), so it orders after that
    work without blocking the host. Releasing twice is a no-op.

    A held lease occupies one of the producer's event slots for this subscriber
    (8 by default). With all of them held, the producer waits once for up to
    ``max_wait_s`` and then drops this subscriber's messages (never reusing a held
    slot) until a lease is released.
    """

    __slots__ = ("_event", "_lock", "_released", "topic", "__weakref__")

    def __init__(self, event: Any, topic: str = "") -> None:
        self._event = event
        self._lock = threading.Lock()
        self._released = event is None
        self.topic = topic

    @property
    def released(self) -> bool:
        return self._released

    def release(self, stream: Any = None) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
            event, self._event = self._event, None
        try:
            event.clear(stream)
        except Exception:
            logger.exception("Failed to release GPU lease for topic '%s'", self.topic)

    def __enter__(self) -> GpuLease:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.release()

    def __del__(self) -> None:
        # A lease that is garbage collected unreleased would pin the slot until the
        # producer reclaims it as stale; release it (late, but safe).
        if not getattr(self, "_released", True):
            logger.warning("GpuLease for topic '%s' was never released; releasing on GC", self.topic)
            self.release()


class _Delivery:
    __slots__ = ("event", "topic", "lease")

    def __init__(self, event: Any, topic: str) -> None:
        self.event = event
        self.topic = topic
        self.lease: GpuLease | None = None


_current = threading.local()


def begin_delivery(event: Any, topic: str) -> _Delivery:
    delivery = _Delivery(event, topic)
    _current.delivery = delivery
    return delivery


def end_delivery() -> None:
    _current.delivery = None


def retain_current_delivery() -> GpuLease:
    """Lease the ``sync_gpu`` message whose callback is running on this thread.

    Returns an already released (no-op) lease when the message carries no GPU
    synchronization, so callers need not distinguish the two cases.
    """
    delivery: _Delivery | None = getattr(_current, "delivery", None)
    if delivery is None:
        return GpuLease(None)
    if delivery.lease is None:
        delivery.lease = GpuLease(delivery.event, delivery.topic)
    return delivery.lease


# =====================================================================
# Debug check: received tensors that outlive their callback.
# =====================================================================


class LifetimeProbe:
    """Weak references to the GPU tensors of one received payload."""

    __slots__ = ("_refs",)

    def __init__(self, tensors: list[torch.Tensor]) -> None:
        self._refs = [weakref.ref(t) for t in tensors]

    def leaked(self) -> int:
        """Number of tensors still referenced (call after dropping your own references)."""
        return sum(1 for r in self._refs if r() is not None)


# =====================================================================
# Automatic detection of CUDA-graph private-pool tensors.
# =====================================================================


class _GraphPoolIndex:
    """Address ranges of CUDA caching-allocator segments owned by private pools.

    Private-pool segments are created while a CUDA graph is captured, so the index is
    rebuilt (from ``torch.cuda.memory_snapshot()``, ~ms) only after a capture ends or
    a graph is reset, and lookups are a binary search. Until a graph is captured in
    this process, :meth:`contains` costs a flag check. Stale ranges (a freed pool
    whose addresses are reused) can only cause an unnecessary clone, never a missed
    one for memory allocated by a capture this index has seen.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.enabled = not env_flag("PARALLELAZY_NO_GRAPH_DETECTION")
        self._dirty = False
        self._active = False
        self._starts: list[int] = []
        self._ends: list[int] = []

    def mark_dirty(self) -> None:
        self._dirty = True
        self._active = True

    def _refresh(self) -> None:
        starts: list[int] = []
        ends: list[int] = []
        try:
            snapshot = torch.cuda.memory_snapshot()
        except Exception:
            logger.debug("CUDA memory snapshot unavailable; graph-pool detection off", exc_info=True)
            snapshot = []
        for seg in sorted(snapshot, key=lambda s: s["address"]):
            pool_id = seg.get("segment_pool_id")
            if pool_id and tuple(pool_id) != (0, 0):
                starts.append(int(seg["address"]))
                ends.append(int(seg["address"]) + int(seg["total_size"]))
        self._starts, self._ends = starts, ends
        self._dirty = False

    def contains(self, t: torch.Tensor) -> bool:
        if not (self._active and self.enabled) or not getattr(t, "is_cuda", False):
            return False
        data_ptr = getattr(t, "data_ptr", None)
        if not callable(data_ptr):
            return False
        if self._dirty:
            with self._lock:
                if self._dirty:
                    self._refresh()
        ptr = data_ptr()
        i = bisect.bisect_right(self._starts, ptr) - 1
        return i >= 0 and ptr < self._ends[i]


_GRAPH_POOLS = _GraphPoolIndex()
_graph_hooks_installed = False


def install_graph_hooks() -> None:
    """Mark the graph-pool index dirty whenever a CUDA graph capture ends or a graph resets."""
    global _graph_hooks_installed
    if _graph_hooks_installed:
        return
    graph_cls = getattr(torch.cuda, "CUDAGraph", None)
    if graph_cls is None:
        return
    for name in ("capture_end", "reset"):
        original = graph_cls.__dict__.get(name)
        if original is None or getattr(original, "_parallelazy_hook", False):
            continue

        def hooked(self: Any, *args: Any, _original: Any = original, **kwargs: Any) -> Any:
            try:
                return _original(self, *args, **kwargs)
            finally:
                _GRAPH_POOLS.mark_dirty()

        hooked._parallelazy_hook = True  # type: ignore[attr-defined]
        hooked.__doc__ = original.__doc__
        setattr(graph_cls, name, hooked)
    _graph_hooks_installed = True
    # Graphs captured before this point are invisible to the hooks; if CUDA is
    # already initialized, take one snapshot at the first lookup to cover them.
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        _GRAPH_POOLS.mark_dirty()


def set_graph_pool_detection(enabled: bool) -> bool:
    """Enable or disable automatic CUDA-graph pool detection in this process.

    Returns the previous setting. ``mark_graph_output()`` tags are honored either
    way. Also controlled by ``PARALLELAZY_NO_GRAPH_DETECTION=1`` at import time.
    """
    previous = _GRAPH_POOLS.enabled
    _GRAPH_POOLS.enabled = bool(enabled)
    return previous


def is_graph_pool_tensor(t: torch.Tensor) -> bool:
    """True if ``t`` was tagged with ``mark_graph_output()`` or lives in a CUDA-graph pool."""
    return bool(getattr(t, "_from_graph_pool", False)) or _GRAPH_POOLS.contains(t)
