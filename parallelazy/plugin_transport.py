from __future__ import annotations

import atexit
import copy
import dataclasses
import gc
import importlib
import itertools
import logging
import mmap
import os
import threading
import time
import weakref
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from multiprocessing.reduction import ForkingPickler
from multiprocessing.shared_memory import SharedMemory
from typing import Any, Protocol, cast, runtime_checkable

import torch
import torch.nn as nn
from torch import cuda
from torch.multiprocessing.reductions import reduce_tensor

from .gpu_lifetime import install_graph_hooks, is_graph_pool_tensor

logger = logging.getLogger(__name__)

install_graph_hooks()

_MISSING: Any = object()


# =====================================================================
# Backend-agnostic GPU / accelerator IPC registry.
# =====================================================================


@runtime_checkable
class IpcEvent(Protocol):
    """Protocol for cross-process device synchronization events."""

    def record(self, stream: Any = None) -> None: ...

    def wait(self, stream: Any = None) -> None: ...

    def wait_stream(self, stream: Any = None) -> None: ...

    def clear(self, stream: Any = None) -> None: ...

    def is_cleared(self) -> bool: ...


@runtime_checkable
class DeviceIpcBackend(Protocol):
    """Protocol separating device-specific IPC mechanics from generic GPU orchestration."""

    device_type: str

    def is_initialized(self) -> bool: ...

    def release_ipc(self) -> None: ...

    def synchronize(self, stream: Any = None, *, device: Any = None) -> None: ...

    def supports_ipc_events(self) -> bool: ...

    def create_event_pool(
        self, size: int = 8, stale_after_s: float = 30.0, *, device: Any = None
    ) -> Any: ...


class CudaIpcBackend:
    """CUDA / ROCm-HIP backend backed by ``torch.cuda`` interprocess IPC."""

    device_type = "cuda"

    def is_initialized(self) -> bool:
        return cuda.is_initialized()

    def release_ipc(self) -> None:
        if cuda.is_initialized():
            gc.collect()
            cuda.ipc_collect()

    def synchronize(self, stream: Any = None, *, device: Any = None) -> None:
        if not cuda.is_initialized():
            return
        if stream is not None:
            stream.synchronize()
        elif device is not None:
            cuda.synchronize(device)
        else:
            cuda.synchronize()

    def supports_ipc_events(self) -> bool:
        return True

    def create_event_pool(
        self, size: int = 8, stale_after_s: float = 30.0, *, device: Any = None
    ) -> IpcEventPoolManaged:
        return IpcEventPoolManaged(size=size, stale_after_s=stale_after_s, device=device)


class _GenericAcceleratorBackend:
    """Fallback backend for non-CUDA PyTorch accelerators (e.g. XPU, MPS, NPU).

    Performs producer-side stream/device synchronization before IPC transfer
    when interprocess device events are not supported.
    """

    def __init__(self, device_type: str) -> None:
        self.device_type = device_type

    def _mod(self) -> Any:
        return getattr(torch, self.device_type, None)

    def is_initialized(self) -> bool:
        mod = self._mod()
        is_init = getattr(mod, "is_initialized", None)
        if callable(is_init):
            return bool(is_init())
        return False

    def release_ipc(self) -> None:
        mod = self._mod()
        ipc_collect = getattr(mod, "ipc_collect", None)
        if callable(ipc_collect) and self.is_initialized():
            gc.collect()
            ipc_collect()

    def synchronize(self, stream: Any = None, *, device: Any = None) -> None:
        if stream is not None and hasattr(stream, "synchronize"):
            stream.synchronize()
            return
        mod = self._mod()
        sync = getattr(mod, "synchronize", None)
        if callable(sync):
            if device is not None:
                try:
                    sync(device)
                    return
                except TypeError:
                    pass
            sync()
            return
        accel = getattr(torch, "accelerator", None)
        accel_sync = getattr(accel, "synchronize", None)
        if callable(accel_sync):
            accel_sync()

    def supports_ipc_events(self) -> bool:
        return False

    def create_event_pool(
        self, size: int = 8, stale_after_s: float = 30.0, *, device: Any = None
    ) -> Any:
        raise NotImplementedError(
            f"Device backend {self.device_type!r} does not support interprocess GPU event pools"
        )


_DEVICE_IPC_BACKENDS: dict[str, DeviceIpcBackend] = {
    "cuda": CudaIpcBackend(),
}


def register_device_ipc_backend(backend: DeviceIpcBackend) -> None:
    """Register a custom :class:`DeviceIpcBackend` for ``backend.device_type``."""
    _DEVICE_IPC_BACKENDS[backend.device_type] = backend


def get_device_ipc_backend(device_type: str) -> DeviceIpcBackend:
    """Return the registered :class:`DeviceIpcBackend` for ``device_type``, or a generic fallback."""
    backend = _DEVICE_IPC_BACKENDS.get(device_type)
    if backend is None:
        backend = _GenericAcceleratorBackend(device_type)
        _DEVICE_IPC_BACKENDS[device_type] = backend
    return backend


def release_device_ipc() -> None:
    """Release cached device IPC handles across all initialized accelerator backends."""
    for backend in list(_DEVICE_IPC_BACKENDS.values()):
        backend.release_ipc()


def release_cuda_ipc() -> None:
    """Release cached CUDA IPC handles if CUDA has been initialized in this process."""
    _DEVICE_IPC_BACKENDS["cuda"].release_ipc()


def mark_graph_output(t: torch.Tensor) -> torch.Tensor:
    """Tag ``t`` as a CUDA-graph output so it is cloned before crossing a process boundary.

    Tensors allocated from a CUDA-graph private pool in this process are detected
    automatically (see ``gpu_lifetime.is_graph_pool_tensor``); the tag remains for
    memory the detector cannot see, e.g. graphs captured by native extensions, or when
    detection is disabled with ``PARALLELAZY_NO_GRAPH_DETECTION=1``."""
    if isinstance(t, torch.Tensor):
        t._from_graph_pool = True  # type: ignore[attr-defined]
    return t


def _is_ipc_received(t: torch.Tensor) -> bool:
    """True if `t` sits on a CUDA storage that was itself received via IPC
    from another process (and therefore can't be re-shared as-is), OR if
    it was pooled by a compiled graph.

    Note: PyTorch does not expose a dedicated Python flag for CUDA storages
    opened via IPC handles, so for CUDA tensors we probe via `reduce_tensor(t)`
    (CPU and graph-pooled tensors take the fast path above).
    """
    if is_graph_pool_tensor(t):
        return True

    if not t.is_cuda:
        return False

    try:
        reduce_tensor(t)
        return False
    except RuntimeError as e:
        # A CUDA tensor that PyTorch refuses to share as-is is cloned into locally
        # owned memory, whatever the wording of the error: the known re-export
        # message is only logged when it changes, so a PyTorch release that rewords
        # it cannot silently disable clone-on-failure. A clone that still cannot be
        # shared (e.g. a non-leaf tensor requiring grad) fails later with its own error.
        if not _matches_republish_message(e):
            logger.debug("reduce_tensor refused a CUDA tensor (%s); cloning it", e)
        return True


def _module_needs_clone(module: nn.Module, *, probe_cuda_ipc: bool = True) -> bool:
    if probe_cuda_ipc:
        return any(
            _is_ipc_received(t)
            for t in (*module.parameters(recurse=True), *module.buffers(recurse=True))
        )
    return any(
        is_graph_pool_tensor(t)
        for t in (*module.parameters(recurse=True), *module.buffers(recurse=True))
    )


def _deepcopy_without_hooks(module: nn.Module) -> nn.Module:
    """deepcopy(module) will choke if any hook closure holds state that
    isn't deepcopy-able (a Queue, a Channel, a CUDA event, a lock...).
    Hooks are meaningless once the module crosses a process boundary
    anyway, so strip *all* hook registries for the duration of the copy
    and restore them on the original afterward. We iterate by attribute
    name rather than hardcoding _forward_hooks/_forward_pre_hooks/
    _backward_hooks, since torch has added more hook dicts over time
    (_forward_hooks_with_kwargs, _backward_pre_hooks, etc.) and any of
    them can hold non-copyable closures."""
    saved = []
    for m in module.modules():
        hook_attrs = {
            name: val for name, val in vars(m).items()
            if "hook" in name and isinstance(val, OrderedDict)
        }
        saved.append((m, hook_attrs))
        for name in hook_attrs:
            setattr(m, name, OrderedDict())

    try:
        return copy.deepcopy(module)
    except Exception:
        logger.error(
            "deepcopy failed while sanitizing module %r for IPC even after "
            "stripping hooks -- likely a non-hook attribute holding a "
            "non-copyable object (lock, open handle, CUDA event, etc.)",
            type(module).__name__,
            exc_info=True,
        )
        raise
    finally:
        for m, hook_attrs in saved:
            for name, val in hook_attrs.items():
                setattr(m, name, val)


def _sanitize_recursive(
    obj: Any,
    memo: dict[int, Any],
    has_tensor: list[bool],
    probe_cuda_ipc: bool = True,
) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str, bytes, bytearray, IpcEventCuda)):
        return obj

    if isinstance(obj, torch.Tensor):
        has_tensor[0] = True
        needs_clone = (
            _is_ipc_received(obj)
            if probe_cuda_ipc
            else is_graph_pool_tensor(obj)
        )
        return obj.clone() if needs_clone else obj

    if isinstance(obj, nn.Module):
        has_tensor[0] = True
        return (
            _deepcopy_without_hooks(obj)
            if _module_needs_clone(obj, probe_cuda_ipc=probe_cuda_ipc)
            else obj
        )

    obj_id = id(obj)
    if obj_id in memo:
        return memo[obj_id]

    if isinstance(obj, dict):
        memo[obj_id] = obj
        changed = False
        items = []
        for k, v in obj.items():
            new_v = _sanitize_recursive(v, memo, has_tensor, probe_cuda_ipc)
            if new_v is not v:
                changed = True
            items.append((k, new_v))
        if not changed:
            return obj
        rebuilt_dict: dict[Any, Any]
        if isinstance(obj, OrderedDict):
            rebuilt_dict = OrderedDict()
        elif isinstance(obj, defaultdict):
            rebuilt_dict = defaultdict(obj.default_factory)
        else:
            rebuilt_dict = {}
        memo[obj_id] = rebuilt_dict
        for k, new_v in items:
            rebuilt_dict[k] = rebuilt_dict if new_v is obj else new_v
        return rebuilt_dict

    if isinstance(obj, list):
        memo[obj_id] = obj
        changed = False
        items = []
        for item in obj:
            new_item = _sanitize_recursive(item, memo, has_tensor, probe_cuda_ipc)
            if new_item is not item:
                changed = True
            items.append(new_item)
        if not changed:
            return obj
        rebuilt_list: list[Any] = [None] * len(items)
        memo[obj_id] = rebuilt_list
        for idx, new_item in enumerate(items):
            rebuilt_list[idx] = rebuilt_list if new_item is obj else new_item
        return rebuilt_list

    if isinstance(obj, tuple):
        memo[obj_id] = obj
        changed = False
        items = []
        for v in obj:
            new_v = _sanitize_recursive(v, memo, has_tensor, probe_cuda_ipc)
            if new_v is not v:
                changed = True
            items.append(new_v)
        if not changed:
            return obj
        rebuilt_tuple = type(obj)(*items) if hasattr(obj, "_fields") else type(obj)(items)
        memo[obj_id] = rebuilt_tuple
        return rebuilt_tuple

    if isinstance(obj, (set, frozenset)):
        changed = False
        items = []
        for v in obj:
            new_v = _sanitize_recursive(v, memo, has_tensor, probe_cuda_ipc)
            if new_v is not v:
                changed = True
            items.append(new_v)
        if not changed:
            return obj
        return type(obj)(items)

    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        memo[obj_id] = obj
        changed_fields: dict[str, Any] = {}
        for f in dataclasses.fields(obj):
            old_val = getattr(obj, f.name)
            new_val = _sanitize_recursive(old_val, memo, has_tensor, probe_cuda_ipc)
            if new_val is not old_val:
                changed_fields[f.name] = new_val
        if not changed_fields:
            return obj
        rebuilt_dc: Any
        try:
            init_changes = {
                f.name: changed_fields[f.name]
                for f in dataclasses.fields(obj)
                if f.name in changed_fields and f.init
            }
            rebuilt_dc = dataclasses.replace(obj, **init_changes)
            for f in dataclasses.fields(obj):
                if f.name in changed_fields and not f.init:
                    object.__setattr__(rebuilt_dc, f.name, changed_fields[f.name])
        except Exception:
            rebuilt_dc = copy.copy(obj)
            for name, val in changed_fields.items():
                object.__setattr__(rebuilt_dc, name, val)
        memo[obj_id] = rebuilt_dc
        return rebuilt_dc

    return obj


_IPC_REPUBLISH_MARKERS: tuple[str, ...] = ("received from another process",)


def _matches_republish_message(exc: BaseException) -> bool:
    text = str(exc)
    return any(marker in text for marker in _IPC_REPUBLISH_MARKERS)


def _is_ipc_republish_error(exc: BaseException, payload: Any = _MISSING) -> bool:
    """True if a failed send of ``payload`` should be retried once after sanitizing.

    PyTorch raises a plain ``RuntimeError`` when a CUDA tensor that was itself
    received over IPC is pickled again, so there is no exception type to test.
    The known message is matched first; otherwise any ``RuntimeError`` raised while
    sending a payload that holds non-CPU tensors is treated as a re-export failure.
    The retry sends a sanitized (cloned) copy, and a genuinely different error
    simply recurs on the retry and propagates.
    """
    if not isinstance(exc, RuntimeError):
        return False
    if _matches_republish_message(exc):
        return True
    if payload is _MISSING:
        return False
    _device_types, gpu_tensors, _has_event = _inspect_gpu_payload(payload)
    if gpu_tensors:
        logger.debug("Retrying send after sanitizing GPU payload: %s", exc)
        return True
    return False


def sanitize_for_ipc_with_info(
    obj: Any, *, probe_cuda_ipc: bool = True
) -> tuple[Any, bool]:
    """
    Like `sanitize_for_ipc(obj)`, but returns `(sanitized_obj, has_tensor)` in a
    single traversal so callers can avoid a second walk to detect tensors.

    When `probe_cuda_ipc=False`, CUDA-graph outputs (tagged or detected) are
    still cloned eagerly, while IPC-received CUDA tensors are left to be caught
    lazily on pickling to avoid a redundant `reduce_tensor()` call on locally
    owned CUDA tensors.
    """
    if obj is None or isinstance(obj, (bool, int, float, str, bytes, bytearray, IpcEventCuda)):
        return obj, False
    if isinstance(obj, torch.Tensor):
        needs_clone = (
            _is_ipc_received(obj)
            if probe_cuda_ipc
            else is_graph_pool_tensor(obj)
        )
        return (obj.clone() if needs_clone else obj), True
    has_tensor = [False]
    return _sanitize_recursive(obj, {}, has_tensor, probe_cuda_ipc), has_tensor[0]


def sanitize_for_ipc(obj: Any) -> Any:
    """
    Recursively return a version of `obj` safe to put on a
    torch.multiprocessing Pipe/Queue, cloning only when necessary.

      - torch.Tensor -> obj.clone() if IPC-received OR compiled-graph output
      - nn.Module    -> deepcopy(obj) (with hooks stripped) if any param/buffer needs cloning
      - dict / OrderedDict / defaultdict / list / tuple / namedtuple / set / frozenset / dataclass
        -> traversed recursively with cycle detection, copy-on-write, preserving container types
      - anything else -> returned unchanged
    """
    if obj is None or isinstance(obj, (bool, int, float, str, bytes, bytearray, IpcEventCuda)):
        return obj
    if isinstance(obj, torch.Tensor):
        return obj.clone() if _is_ipc_received(obj) else obj
    return _sanitize_recursive(obj, {}, [False], True)


class SubscriberStalled(Exception):
    """A ``sync_gpu`` subscriber still holds all its event slots after the bounded wait.

    The message is not delivered to that subscriber (it is not reused unsafely and the
    publisher is not blocked again); delivery resumes once the subscriber frees a slot.
    """

    def __init__(self, sub_id: str, key: str, first: bool) -> None:
        super().__init__(f"subscriber {sub_id!r} stalled on {key!r}")
        self.sub_id = sub_id
        self.key = key
        self.first = first  # first message dropped in this stall episode


def _deliver_to_subscribers(
    topic: str,
    data: Any,
    subscribers: Any,
    log: logging.Logger,
    has_tensor: bool = False,
    wrap_for_subscriber: Any = None,
) -> tuple[int, list[str]]:
    """Fan out a payload to subscribers, isolating failures and reporting dead IDs."""
    payload_bytes = None
    if len(subscribers) > 1 and not has_tensor and wrap_for_subscriber is None:
        try:
            payload_bytes = bytes(ForkingPickler.dumps(data))
        except Exception:
            payload_bytes = None

    delivered = 0
    dead_ids: list[str] = []
    sanitized_fallback = False
    for sub_id, subscriber in subscribers:
        try:
            if payload_bytes is not None:
                subscriber.queue.send_bytes(payload_bytes)
            else:
                item = wrap_for_subscriber(sub_id, data) if wrap_for_subscriber is not None else data
                try:
                    subscriber.queue.put(item)
                except RuntimeError as e:
                    if not sanitized_fallback and _is_ipc_republish_error(e, data):
                        data = sanitize_for_ipc(data)
                        sanitized_fallback = True
                        if wrap_for_subscriber is not None and hasattr(
                            wrap_for_subscriber, "rebind_after_sanitize"
                        ):
                            item = wrap_for_subscriber.rebind_after_sanitize(sub_id, item, data)
                        elif wrap_for_subscriber is not None:
                            item = wrap_for_subscriber(sub_id, data)
                        else:
                            item = data
                        subscriber.queue.put(item)
                    else:
                        raise
            delivered += 1
        except (BrokenPipeError, EOFError, OSError, ValueError) as e:
            log.warning(
                "Subscriber '%s' on topic '%s' is unavailable (%s); evicting",
                sub_id,
                topic,
                e,
            )
            dead_ids.append(sub_id)
            if wrap_for_subscriber is not None and hasattr(
                wrap_for_subscriber, "drop_subscriber"
            ):
                wrap_for_subscriber.drop_subscriber(sub_id, all_keys=True)
            subscriber.close()
        except SubscriberStalled as e:
            (log.warning if e.first else log.debug)(
                "Subscriber '%s' on topic '%s' still holds all its GPU event slots after the "
                "bounded wait; dropping messages for it until it frees a slot",
                sub_id,
                topic,
            )
        except Exception as e:
            if wrap_for_subscriber is not None and hasattr(
                wrap_for_subscriber, "drop_subscriber"
            ):
                wrap_for_subscriber.drop_subscriber(sub_id, all_keys=False)
            log.error(
                "Failed to publish to subscriber '%s' on topic '%s': %s",
                sub_id,
                topic,
                e,
                exc_info=True,
            )
    return delivered, dead_ids


@dataclass(slots=True)
class _GpuSyncEnvelope:
    """Internal wire wrapper carrying a transparent GPU synchronization event."""

    payload: Any
    event: Any


def _inspect_gpu_payload(obj: Any) -> tuple[set[str], list[torch.Tensor], bool]:
    """Return ``(device_types, gpu_tensors, has_explicit_event)`` for a payload."""
    if isinstance(obj, torch.Tensor):
        if obj.device.type != "cpu":
            return {obj.device.type}, [obj], False
        return set(), [], False

    # Iterative walk on purpose: a recursive nested closure references itself through
    # its own cell, forming a reference cycle that keeps ``gpu_tensors`` (and so the
    # published GPU tensors) alive until the cyclic garbage collector happens to run.
    device_types: set[str] = set()
    gpu_tensors: list[torch.Tensor] = []
    has_event = False
    seen: set[int] = set()
    stack: list[Any] = [obj]
    while stack:
        item = stack.pop()
        if item is None or isinstance(item, (bool, int, float, str, bytes, bytearray)):
            continue
        if isinstance(item, IpcEventCuda):
            has_event = True
            continue
        if isinstance(item, torch.Tensor):
            if item.device.type != "cpu":
                device_types.add(item.device.type)
                gpu_tensors.append(item)
            continue
        if isinstance(item, nn.Module):
            for t in (*item.parameters(recurse=True), *item.buffers(recurse=True)):
                if t.device.type != "cpu":
                    device_types.add(t.device.type)
                    gpu_tensors.append(t)
            continue
        obj_id = id(item)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        if isinstance(item, dict):
            stack.extend(reversed(list(item.values())))
        elif isinstance(item, (list, tuple)):
            stack.extend(reversed(item))
        elif isinstance(item, (set, frozenset)):
            stack.extend(item)
        elif isinstance(item, IpcEvent):
            has_event = True
        elif dataclasses.is_dataclass(item) and not isinstance(item, type):
            stack.extend(reversed([getattr(item, f.name) for f in dataclasses.fields(item)]))
    return device_types, gpu_tensors, has_event


class _GpuSyncWrapper:
    """Per-subscriber GPU sync envelope builder that safely rebinds slots on IPC-republish retry."""

    __slots__ = ("_pool", "_base_key", "_retained", "_stream", "_pool_lock")

    def __init__(
        self,
        pool: KeyedIpcEventPool,
        base_key: str,
        retained: tuple[torch.Tensor, ...],
        stream: Any,
        pool_lock: threading.Lock | None,
    ) -> None:
        self._pool = pool
        self._base_key = base_key
        self._retained = retained
        self._stream = stream
        self._pool_lock = pool_lock

    def __call__(self, sub_id: str, payload: Any) -> _GpuSyncEnvelope:
        key = f"{self._base_key}\0{sub_id}"
        # Apply backpressure before taking the lock shared by every topic of this
        # process, so a slow subscriber stalls only the publishes that target it.
        # The wait is not repeated under the lock (max_wait_s=0.0).
        wait_for_slot = getattr(self._pool, "wait_for_slot", None)
        record_kwargs: dict[str, Any] = {}
        if callable(wait_for_slot):
            is_stalled = getattr(self._pool, "is_stalled", None)
            was_stalled = bool(is_stalled(key)) if callable(is_stalled) else False
            if not wait_for_slot(key):
                # Never reuse a slot the subscriber may still be reading: drop instead.
                raise SubscriberStalled(sub_id, key, first=not was_stalled)
            record_kwargs["max_wait_s"] = 0.0
        with self._pool_lock or nullcontext():
            ev = self._pool.record(key, *self._retained, stream=self._stream, **record_kwargs)
        return _GpuSyncEnvelope(payload=payload, event=ev)

    def pin_current_stream(self) -> None:
        """Record future events on the caller's current stream (for deferred delivery)."""
        if self._stream is None and self._retained:
            device = self._retained[0].device
            if device.type == "cuda":
                self._stream = cuda.current_stream(device)

    def rebind_after_sanitize(
        self, sub_id: str, prev_item: Any, new_payload: Any
    ) -> _GpuSyncEnvelope:
        """Reuse the already-acquired event slot after cloning IPC-received tensors.

        When ``self._stream`` is set, enqueues a non-blocking GPU-side
        ``self._stream.wait_stream(current_stream)`` before ``ev.record(self._stream)``
        so both locally produced tensors on ``self._stream`` and cloned tensors on
        ``current_stream`` are ordered for this subscriber and any subsequent
        1-to-N fan-out subscribers without host stalls.
        """
        _, new_gpu_tensors, _ = _inspect_gpu_payload(new_payload)
        self._retained = tuple(new_gpu_tensors)
        if isinstance(prev_item, _GpuSyncEnvelope):
            ev = prev_item.event
            key = f"{self._base_key}\0{sub_id}"
            with self._pool_lock or nullcontext():
                if self._stream is not None:
                    if hasattr(self._stream, "wait_stream") and cuda.is_initialized():
                        stream_dev = getattr(self._stream, "device", None)
                        self._stream.wait_stream(cuda.current_stream(stream_dev))
                    ev.record(self._stream)
                else:
                    ev.record()
                slot_key = (key, id(getattr(ev, "ready", ev)))
                if self._retained:
                    self._pool._inflight[slot_key] = (self._retained, ev)
                else:
                    self._pool._inflight.pop(slot_key, None)
            return _GpuSyncEnvelope(payload=new_payload, event=ev)
        return self(sub_id, new_payload)

    def drop_subscriber(self, sub_id: str, *, all_keys: bool = True) -> None:
        """Drop pool entries and retained tensors for a failed/evicted subscriber."""
        with self._pool_lock or nullcontext():
            if all_keys:
                self._pool.drop_keys_with_suffix(f"\0{sub_id}")
            else:
                self._pool.drop_key(f"{self._base_key}\0{sub_id}")


def _prepare_gpu_sync_wrapper(
    topic: str,
    data: Any,
    *,
    has_tensor: bool,
    stream: Any,
    sync_key: str | None,
    get_event_pool: Callable[[str, Any], KeyedIpcEventPool],
    pool_lock: threading.Lock | None = None,
) -> _GpuSyncWrapper | None:
    """Prepare a per-subscriber GPU sync envelope wrapper when ``data`` has GPU tensors."""
    if not has_tensor:
        return None
    device_types, gpu_tensors, has_explicit_event = _inspect_gpu_payload(data)
    if not gpu_tensors or has_explicit_event:
        return None

    event_backends: list[DeviceIpcBackend] = []
    for dev_type in device_types:
        backend = get_device_ipc_backend(dev_type)
        if backend.supports_ipc_events():
            event_backends.append(backend)
        else:
            backend.synchronize(stream)

    if len(event_backends) != 1:
        for backend in event_backends:
            dev_set = {t.device for t in gpu_tensors if t.device.type == backend.device_type}
            if len(dev_set) > 1:
                for dev in dev_set:
                    backend.synchronize(device=dev)
            else:
                backend.synchronize(stream)
        return None

    backend = event_backends[0]
    unique_devices = {t.device for t in gpu_tensors}
    if len(unique_devices) > 1:
        # Payload spans multiple devices of the same backend (e.g. cuda:0 + cuda:1):
        # a single device event cannot synchronize all devices, so sync each eagerly.
        for dev in unique_devices:
            backend.synchronize(device=dev)
        return None

    target_device = getattr(stream, "device", None) or gpu_tensors[0].device
    pool = get_event_pool(backend.device_type, target_device)
    base_key = sync_key if sync_key is not None else topic
    return _GpuSyncWrapper(pool, base_key, tuple(gpu_tensors), stream, pool_lock)


class _AutoGpuSyncManager:
    """Shared per-device GPU topic-sync pool manager used by PluginManager and PluginWorker."""

    def __init__(self, *, size: int = 8, stale_after_s: float = 30.0) -> None:
        self._size = size
        self._stale_after_s = stale_after_s
        self._pools: dict[tuple[str, Any], KeyedIpcEventPool] = {}
        self._lock = threading.Lock()

    def get_pool(self, device_type: str, device: Any = None) -> KeyedIpcEventPool:
        pool_key = (device_type, getattr(device, "index", device))
        with self._lock:
            pool = self._pools.get(pool_key)
            if pool is None:
                backend = get_device_ipc_backend(device_type)

                def _make_pool() -> Any:
                    return backend.create_event_pool(
                        size=self._size,
                        stale_after_s=self._stale_after_s,
                        device=device,
                    )

                pool = KeyedIpcEventPool(
                    size=self._size,
                    stale_after_s=self._stale_after_s,
                    pool_factory=_make_pool,
                )
                self._pools[pool_key] = pool
            return pool

    def prepare_wrapper(
        self,
        topic: str,
        data: Any,
        *,
        has_tensor: bool,
        stream: Any = None,
        sync_key: str | None = None,
    ) -> _GpuSyncWrapper | None:
        return _prepare_gpu_sync_wrapper(
            topic,
            data,
            has_tensor=has_tensor,
            stream=stream,
            sync_key=sync_key,
            get_event_pool=self.get_pool,
            pool_lock=self._lock,
        )

    def drain(self, timeout: float = 30.0, *, synchronize: bool = False) -> bool:
        with self._lock:
            if not self._pools:
                return True
            pool_items = list(self._pools.items())
        deadline = time.monotonic() + max(0.0, timeout)
        all_drained = True
        synced_types: set[str] = set()
        for (dev_type, _dev_idx), pool in pool_items:
            remaining = max(0.0, deadline - time.monotonic())
            if not pool.drain(timeout=remaining, synchronize=False):
                all_drained = False
            if synchronize and dev_type not in synced_types:
                synced_types.add(dev_type)
                get_device_ipc_backend(dev_type).synchronize()
        return all_drained

    def drop_subscriber(self, plugin_id: str, *, topic: str | None = None) -> None:
        with self._lock:
            if not self._pools:
                return
            for pool in self._pools.values():
                if topic is not None:
                    pool.drop_key(f"{topic}\0{plugin_id}")
                else:
                    pool.drop_keys_with_suffix(f"\0{plugin_id}")

    def drain_and_clear(self, timeout: float = 5.0, log: logging.Logger | None = None) -> None:
        with self._lock:
            if not self._pools:
                return
        try:
            self.drain(timeout=timeout, synchronize=False)
        except Exception as e:
            (log or logger).debug("Error draining auto GPU event pool: %s", e)
        with self._lock:
            self._pools.clear()


# =====================================================================
# IPC event pool for cross-process CUDA synchronization.
# =====================================================================

_SLOT_ID_COUNTER = itertools.count(1)
_CONSUMER_CACHE_LOCK = threading.Lock()
_CONSUMER_EVENT_CACHE: OrderedDict[tuple[int, int], tuple[cuda.Event, cuda.Event]] = OrderedDict()
_CONSUMER_SHM_CACHE: OrderedDict[str, tuple[SharedMemory | _UntrackedPosixSharedMemory, memoryview]] = OrderedDict()
_MAX_CONSUMER_EVENT_CACHE = 4096
_MAX_CONSUMER_SHM_CACHE = 512


class _UntrackedPosixSharedMemory:
    """Read-write view of an existing POSIX shared memory block without resource_tracker registration.

    Used on Python < 3.13 (where ``SharedMemory(..., track=False)`` does not exist)
    so consumer workers never register or unregister the producer's shared memory
    name in the shared parent ``resource_tracker``.
    """

    __slots__ = ("_mmap", "buf")

    def __init__(self, shm_name: str) -> None:
        posixshmem = importlib.import_module("_posixshmem")
        name = shm_name if shm_name.startswith("/") else f"/{shm_name}"
        fd = posixshmem.shm_open(name, os.O_RDWR, mode=0o600)
        try:
            size = os.fstat(fd).st_size
            mm = mmap.mmap(fd, size)
        finally:
            os.close(fd)
        self._mmap: mmap.mmap | None = mm
        self.buf: memoryview | None = memoryview(mm)

    def close(self) -> None:
        if self.buf is not None:
            try:
                self.buf.release()
            finally:
                self.buf = None
        if self._mmap is not None:
            try:
                self._mmap.close()
            finally:
                self._mmap = None


def _close_consumer_shm_entry(
    shm: SharedMemory | _UntrackedPosixSharedMemory, view: memoryview
) -> None:
    with suppress(Exception):
        view.release()
    with suppress(Exception):
        shm.close()


def _cleanup_producer_shm(shm: SharedMemory, view: memoryview) -> None:
    _close_consumer_shm_entry(shm, view)
    with suppress(Exception):
        shm.unlink()


def _ack_reached(
    ack_view: memoryview | None,
    slot_idx: int,
    ack_seq: torch.Tensor | None,
    expected_seq: int,
) -> bool:
    if ack_view is not None:
        return int(ack_view[slot_idx]) >= expected_seq
    if ack_seq is not None:
        return int(ack_seq[0].item()) >= expected_seq
    return True


def _cleanup_consumer_shm_cache() -> None:
    with _CONSUMER_CACHE_LOCK:
        entries = list(_CONSUMER_SHM_CACHE.values())
        _CONSUMER_SHM_CACHE.clear()
        _CONSUMER_EVENT_CACHE.clear()
    for shm, view in entries:
        _close_consumer_shm_entry(shm, view)


atexit.register(_cleanup_consumer_shm_cache)


def _open_consumer_shm_untracked(shm_name: str) -> SharedMemory | _UntrackedPosixSharedMemory:
    try:
        return SharedMemory(name=shm_name, create=False, track=False)  # type: ignore[call-arg]
    except TypeError:
        if os.name == "posix":
            return _UntrackedPosixSharedMemory(shm_name)
        return SharedMemory(name=shm_name, create=False)


def _reconstruct_cached_ipc_event(
    slot_uid: tuple[int, int],
    device_idx: int,
    ready_handle: bytes,
    release_handle: bytes,
    shm_name: str,
    slot_idx: int,
    seq: int,
) -> IpcEventCuda:
    with _CONSUMER_CACHE_LOCK:
        events = _CONSUMER_EVENT_CACHE.get(slot_uid)
        if events is None:
            ready_ev = cast(cuda.Event, cuda.Event.from_ipc_handle(device_idx, ready_handle))
            release_ev = cast(cuda.Event, cuda.Event.from_ipc_handle(device_idx, release_handle))
            events = (ready_ev, release_ev)
            _CONSUMER_EVENT_CACHE[slot_uid] = events
            if len(_CONSUMER_EVENT_CACHE) > _MAX_CONSUMER_EVENT_CACHE:
                _CONSUMER_EVENT_CACHE.popitem(last=False)
        else:
            _CONSUMER_EVENT_CACHE.move_to_end(slot_uid)

        shm_entry = _CONSUMER_SHM_CACHE.get(shm_name)
        if shm_entry is None:
            shm = _open_consumer_shm_untracked(shm_name)
            assert shm.buf is not None
            view = memoryview(shm.buf).cast("q")
            shm_entry = (shm, view)
            _CONSUMER_SHM_CACHE[shm_name] = shm_entry
            if len(_CONSUMER_SHM_CACHE) > _MAX_CONSUMER_SHM_CACHE:
                _, (old_shm, old_view) = _CONSUMER_SHM_CACHE.popitem(last=False)
                _close_consumer_shm_entry(old_shm, old_view)
        else:
            _CONSUMER_SHM_CACHE.move_to_end(shm_name)

    return IpcEventCuda(
        ready=events[0],
        release=events[1],
        _seq=seq,
        _ack_view=shm_entry[1],
        _slot_idx=slot_idx,
        _slot_uid=slot_uid,
        _device_idx=device_idx,
        _ready_handle=ready_handle,
        _release_handle=release_handle,
        _shm_name=shm_name,
    )


@dataclass
class IpcEventCuda:
    ready: cuda.Event
    release: cuda.Event
    _ack_seq: torch.Tensor | None = None
    _seq: int = 0
    _ack_view: memoryview | None = None
    _slot_idx: int = 0
    _slot_uid: tuple[int, int] | None = None
    _device_idx: int = 0
    _ready_handle: bytes | None = None
    _release_handle: bytes | None = None
    _shm_name: str | None = None
    _cleared: bool = False

    def __reduce__(self) -> tuple[Any, ...]:
        if (
            self._slot_uid is not None
            and self._shm_name is not None
            and self._ready_handle is not None
            and self._release_handle is not None
        ):
            return (
                _reconstruct_cached_ipc_event,
                (
                    self._slot_uid,
                    self._device_idx,
                    self._ready_handle,
                    self._release_handle,
                    self._shm_name,
                    self._slot_idx,
                    self._seq,
                ),
            )
        return (
            IpcEventCuda,
            (self.ready, self.release, self._ack_seq, self._seq, None, 0, None, self._device_idx),
        )

    def _own_stream(self) -> cuda.Stream:
        """Current stream of the event's device (the tensor's device), whatever the thread's device."""
        return cuda.current_stream(self._device_idx)

    def record(self, stream: cuda.Stream | None = None) -> None:
        """Record the ready event on ``stream`` (or the current stream of the event's device).

        The event lives on the tensor's device, which need not be the thread's current
        device (e.g. publishing a ``cuda:1`` tensor from a thread on ``cuda:0``).
        """
        self.ready.record(stream if stream is not None else self._own_stream())

    def wait(self, stream: cuda.Stream | None = None) -> None:
        """Wait for the producer's ready event.

        If ``stream`` is ``None`` (default), blocks the host thread until GPU work
        completes (``ready.synchronize()``). If ``stream`` is provided, enqueues a
        non-blocking GPU-side wait on ``stream`` (``stream.wait_event(ready)``).
        """
        if stream is not None:
            stream.wait_event(self.ready)
        else:
            self.ready.synchronize()

    def wait_stream(self, stream: cuda.Stream | None = None) -> None:
        """Enqueue a non-blocking GPU-side wait on ``stream``.

        Without ``stream``, waits on the current stream of the event's device (the tensor's
        device). Work on another device is ordered by PyTorch itself: a cross-device copy
        runs after the source device's current stream. The shared event is never waited on
        from another device's stream, which can hang without peer access.
        """
        (stream if stream is not None else self._own_stream()).wait_event(self.ready)

    def clear(self, stream: cuda.Stream | None = None) -> None:
        """Signal that the consumer has finished reading the data on ``stream``.

        Without ``stream``, records on the current stream of the event's device, after the
        thread's current stream when that is on another device.
        """
        if stream is None:
            stream = self._own_stream()
            current = cuda.current_stream()
            if current.device_index != stream.device_index:
                stream.wait_stream(current)
        self.release.record(stream)
        if self._ack_view is not None:
            self._ack_view[self._slot_idx] = self._seq
        elif self._ack_seq is not None:
            self._ack_seq[0] = self._seq

    def __enter__(self) -> IpcEventCuda:
        self.wait()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.clear()

    @contextmanager
    def consume(self, stream: cuda.Stream | None = None) -> Iterator[IpcEventCuda]:
        """Context manager for non-blocking GPU stream consumption.

        Enqueues ``wait_stream(stream)`` on entry and ``clear(stream)`` on exit,
        allowing full CPU/GPU pipelining without host stalls.
        """
        self.wait_stream(stream)
        try:
            yield self
        finally:
            self.clear(stream)

    def is_cleared(self) -> bool:
        """Return True once the consumer has called clear() for this generation and GPU work completed."""
        if self._cleared:
            return True
        if not _ack_reached(self._ack_view, self._slot_idx, self._ack_seq, self._seq):
            return False
        if self.release.query():
            self._cleared = True
            return True
        return False


class _IpcEventSlot:
    """
    One reusable slot: a paired (producer, consumer) interprocess CUDA event
    backed by a shared monotonic sequence counter.

    CUDA events are level-triggered (`event.query()` is True before any
    `record()` and stays True after completion). Pairing `consumed_event`
    with a shared CPU sequence counter ensures the producer only considers a
    slot acknowledged once the consumer has called `clear()` for the current
    generation AND the consumer's GPU stream has completed `consumed_event`.
    """
    __slots__ = (
        "produced_event",
        "consumed_event",
        "ack_seq",
        "ack_view",
        "slot_idx",
        "shm_name",
        "slot_uid",
        "device_idx",
        "produced_handle",
        "consumed_handle",
        "expected_seq",
        "produced_at",
    )

    def __init__(
        self,
        *,
        ack_view: memoryview | None = None,
        shm_name: str | None = None,
        slot_idx: int = 0,
        device: Any = None,
    ) -> None:
        with cuda.device(device) if device is not None else nullcontext():
            self.produced_event = cuda.Event(interprocess=True)
            self.consumed_event = cuda.Event(interprocess=True)
            self.device_idx: int = cuda.current_device()
            self.produced_handle: bytes = self.produced_event.ipc_handle()
            self.consumed_handle: bytes = self.consumed_event.ipc_handle()
        self.ack_view = ack_view
        self.shm_name = shm_name
        self.slot_idx = slot_idx
        self.ack_seq: torch.Tensor | None = (
            None if ack_view is not None else torch.zeros(1, dtype=torch.int64).share_memory_()
        )
        self.slot_uid: tuple[int, int] = (os.getpid(), next(_SLOT_ID_COUNTER))
        self.expected_seq: int = 0
        self.produced_at: float | None = None  # time.monotonic() of last use; None = never used

    def is_free(self) -> bool:
        if self.produced_at is None:
            return True
        if not _ack_reached(self.ack_view, self.slot_idx, self.ack_seq, self.expected_seq):
            return False
        return self.consumed_event.query()

    def acquire(self, now: float) -> IpcEventCuda:
        self.expected_seq += 1
        self.produced_at = now
        return IpcEventCuda(
            ready=self.produced_event,
            release=self.consumed_event,
            _ack_seq=self.ack_seq,
            _seq=self.expected_seq,
            _ack_view=self.ack_view,
            _slot_idx=self.slot_idx,
            _slot_uid=self.slot_uid,
            _device_idx=self.device_idx,
            _ready_handle=self.produced_handle,
            _release_handle=self.consumed_handle,
            _shm_name=self.shm_name,
        )


class IpcEventPoolManaged:
    """
    Fixed-size, preallocated pool of paired producer/consumer event slots for
    a single IPC-published CUDA stream.

    A slot is safe to reuse once the consumer has acknowledged the current
    generation via `event.clear()` AND `consumed_event.query()` is True.

    BACKPRESSURE: when every slot is unacknowledged, ``acquire()`` blocks the
    producer for up to ``max_wait_s`` seconds until the consumer acknowledges a
    slot, so a consumer that falls behind slows the producer down instead of
    having its slots reused under it.

    FAILSAFE: if a consumer crashes, hangs, or skips calling `clear()`, each
    slot tracks `produced_at`. If a slot remains unacknowledged past
    `stale_after_s`, the pool reclaims it and logs a warning so a dead
    consumer cannot permanently wedge the pool. If no slot frees up within
    ``max_wait_s`` (for example, two plugins whose callbacks publish to each
    other), the pool reuses a slot round-robin and logs a warning rather than
    blocking indefinitely.
    """
    def __init__(
        self,
        size: int = 4,
        stale_after_s: float = 30.0,
        *,
        device: Any = None,
        max_wait_s: float = 1.0,
    ):
        if max_wait_s < 0.0:
            raise ValueError(f"max_wait_s must be >= 0, got {max_wait_s}")
        self.size = size
        self.stale_after_s = stale_after_s
        self.max_wait_s = max_wait_s
        self.device = device
        self._shm: SharedMemory | None = None
        self._ack_view: memoryview | None = None
        self._shm_finalizer: weakref.finalize | None = None
        shm_name: str | None = None
        try:
            shm = SharedMemory(create=True, size=size * 8)
            assert shm.buf is not None
            view = memoryview(shm.buf).cast("q")
            for i in range(size):
                view[i] = 0
            self._shm = shm
            self._ack_view = view
            shm_name = shm.name
            self._shm_finalizer = weakref.finalize(self, _cleanup_producer_shm, shm, view)
        except Exception:
            self._shm = None
            self._ack_view = None
            shm_name = None

        self._slots: list[_IpcEventSlot] = [
            _IpcEventSlot(ack_view=self._ack_view, shm_name=shm_name, slot_idx=i, device=device)
            for i in range(size)
        ]
        self._rr_idx = 0

    def _slot_available(self, now: float) -> bool:
        if any(slot.is_free() for slot in self._slots):
            return True
        oldest = min(self._slots, key=lambda s: s.produced_at or 0.0)
        return now - (oldest.produced_at or 0.0) >= self.stale_after_s

    def wait_for_free_slot(self, timeout: float | None = None) -> bool:
        """Block until a slot is acknowledged (or stale) or ``timeout`` expires.

        ``timeout`` defaults to ``max_wait_s``. Returns ``True`` if a slot can be
        acquired without reusing an unacknowledged one.
        """
        budget = self.max_wait_s if timeout is None else max(0.0, timeout)
        deadline = time.monotonic() + budget
        delay = 5e-5
        while True:
            now = time.monotonic()
            if self._slot_available(now):
                return True
            if now >= deadline:
                return False
            time.sleep(min(delay, deadline - now))
            delay = min(delay * 2.0, 2e-3)

    def acquire(self, stream_id: str = "", *, max_wait_s: float | None = None) -> IpcEventCuda:
        self.wait_for_free_slot(max_wait_s)
        now = time.monotonic()

        # 1. Prefer a slot that has never been used or whose consumer has acked
        # the current generation and finished GPU work on consumed_event.
        for slot in self._slots:
            if slot.is_free():
                return slot.acquire(now)

        # 2. Nothing acked yet: reclaim the oldest slot if it is past the
        # staleness timeout.
        oldest = min(self._slots, key=lambda s: s.produced_at or 0.0)
        age = now - (oldest.produced_at or 0.0)
        if age >= self.stale_after_s:
            logger.warning(
                f"IPC event slot for {stream_id!r} reclaimed after "
                f"{age:.1f}s without a consumer ack (stale_after_s="
                f"{self.stale_after_s}). Consumer may be stuck, crashed, or "
                f"not calling event.clear() -- check the subscriber."
            )
            return oldest.acquire(now)

        # 3. Still busy after waiting up to max_wait_s: fall back to round-robin
        # reuse so the producer never blocks indefinitely or grows past `size`.
        logger.warning(
            f"IPC event pool for {stream_id!r} exhausted (size={self.size}) for "
            f"{self.max_wait_s}s; reusing slot {self._rr_idx} without an ack. "
            f"Consumer is falling behind."
        )
        slot = self._slots[self._rr_idx]
        self._rr_idx = (self._rr_idx + 1) % self.size
        return slot.acquire(now)

    def has_busy(self) -> bool:
        return any(not s.is_free() for s in self._slots)

    def wait_all_free(self, timeout: float = 30.0, poll_s: float = 0.005) -> bool:
        """Wait for consumer acknowledgement on all slots. Does not reclaim stale slots."""
        deadline = time.monotonic() + timeout
        while self.has_busy():
            if time.monotonic() > deadline:
                busy = sum(1 for s in self._slots if not s.is_free())
                logger.warning(
                    "IPC event pool drain timed out: %d/%d slots still unacknowledged",
                    busy,
                    self.size,
                )
                return False
            time.sleep(poll_s)
        return True


class KeyedIpcEventPool:
    """Per-key manager of :class:`IpcEventPoolManaged` instances with in-flight
    tensor retention and unified draining.

    Typical usage in a GPU producer plugin publishing tensors across multiple
    logical streams/keys (e.g., layer IDs)::

        pools = KeyedIpcEventPool(size=8, stale_after_s=30.0)
        with torch.cuda.stream(forward_stream):
            out = compute(...)
            ready = pools.record(layer_id, out)
        self.topic_publish("scores", {"layer_id": layer_id, "scores": out, "ready": ready})
        ...
        pools.drain(timeout=30.0, synchronize=True)

    Retaining references to published tensors until ``event.is_cleared()`` ensures
    the producer does not free CUDA storage before the consumer finishes reading it.
    """

    def __init__(
        self,
        size: int = 8,
        stale_after_s: float = 30.0,
        *,
        pool_factory: Callable[[], Any] | None = None,
    ) -> None:
        if size < 1:
            raise ValueError(f"size must be >= 1, got {size}")
        self.size = size
        self.stale_after_s = stale_after_s
        self._pool_factory: Callable[[], Any] = pool_factory or (
            lambda: IpcEventPoolManaged(size=self.size, stale_after_s=self.stale_after_s)
        )
        self._pools: dict[str, Any] = {}
        # Keys whose last wait timed out: later waits only check once (timeout 0), so
        # a stalled consumer costs one bounded wait per stall, not one per message.
        self._stalled: set[str] = set()
        # Keyed by (pool_key, id(slot_ready_event)) so reclaiming/reusing a slot
        # automatically drops superseded tensor references instead of leaking VRAM.
        self._inflight: dict[tuple[str, int], tuple[tuple[Any, ...], Any]] = {}

    def acquire(self, key: str, *, max_wait_s: float | None = None) -> IpcEventCuda:
        """Return an available :class:`IpcEventCuda` for ``key``, creating its pool lazily.

        Blocks for up to ``max_wait_s`` (default: the pool's own setting) while
        every slot of ``key`` is unacknowledged.
        """
        pool = self._pools.get(key)
        if pool is None:
            pool = self._pool_factory()
            self._pools[key] = pool
        if max_wait_s is not None and hasattr(pool, "wait_for_free_slot"):
            return pool.acquire(key, max_wait_s=max_wait_s)
        return pool.acquire(key)

    def wait_for_slot(self, key: str, timeout: float | None = None) -> bool:
        """Block until ``key`` has a slot that can be acquired without reuse.

        Returns ``True`` immediately for a key without a pool yet or for pools
        that do not support waiting.
        """
        pool = self._pools.get(key)
        wait = getattr(pool, "wait_for_free_slot", None)
        if pool is None or not callable(wait):
            return True
        if key in self._stalled:
            timeout = 0.0
        free = bool(wait(timeout))
        if free:
            if key in self._stalled:
                self._stalled.discard(key)
                logger.info("IPC event pool for %r has a free slot again", key)
        else:
            self._stalled.add(key)
        return free

    def is_stalled(self, key: str) -> bool:
        """True if the last wait for ``key`` timed out and no slot has been freed since."""
        return key in self._stalled

    def record(
        self,
        key: str,
        *tensors: Any,
        stream: cuda.Stream | None = None,
        max_wait_s: float | None = None,
    ) -> IpcEventCuda:
        """Acquire a slot for ``key``, record its ready event, and retain ``tensors``
        until the consumer clears the event (or the slot is reclaimed)."""
        event = self.acquire(key, max_wait_s=max_wait_s)
        if stream is not None:
            event.record(stream)
        else:
            event.record()
        slot_key = (key, id(getattr(event, "ready", event)))
        self._inflight.pop(slot_key, None)
        self.collect_cleared()
        if tensors:
            self._inflight[slot_key] = (tensors, event)
        return event

    def drop_key(self, key: str) -> None:
        self._stalled.discard(key)
        self._drop_key(key)

    def _drop_key(self, key: str) -> None:
        """Remove the pool and any retained in-flight references for ``key``."""
        self._pools.pop(key, None)
        stale_slots = [slot_key for slot_key in self._inflight if slot_key[0] == key]
        for slot_key in stale_slots:
            del self._inflight[slot_key]

    def drop_keys_with_suffix(self, suffix: str) -> None:
        """Remove all pools and retained in-flight references whose key ends with ``suffix``."""
        for key in [k for k in self._pools if k.endswith(suffix)]:
            self._pools.pop(key, None)
        self._stalled = {k for k in self._stalled if not k.endswith(suffix)}
        for slot_key in [sk for sk in self._inflight if sk[0].endswith(suffix)]:
            del self._inflight[slot_key]

    def collect_cleared(self) -> int:
        """Release retained references whose events have been cleared.

        Returns the number of still-inflight entries.
        """
        if self._inflight:
            cleared_keys = [
                slot_key
                for slot_key, (_objs, ev) in self._inflight.items()
                if ev.is_cleared()
            ]
            for slot_key in cleared_keys:
                del self._inflight[slot_key]
        return len(self._inflight)

    def has_busy(self) -> bool:
        """Return ``True`` if any managed key pool currently has unacknowledged slots."""
        return any(pool.has_busy() for pool in self._pools.values())

    def drain(
        self,
        timeout: float = 30.0,
        poll_s: float = 0.005,
        *,
        synchronize: bool = False,
    ) -> bool:
        """Wait for all key pools to become free within a shared ``timeout``.

        Args:
            timeout: Total time budget across all keys in seconds.
            poll_s: Polling interval passed to each pool's ``wait_all_free()``.
            synchronize: If ``True`` and CUDA is initialized, call
                ``torch.cuda.synchronize()`` after draining.

        Returns:
            ``True`` if every pool drained before ``timeout``, ``False`` otherwise.
        """
        deadline = time.monotonic() + timeout
        all_drained = True
        for key, pool in list(self._pools.items()):
            remaining = max(0.0, deadline - time.monotonic())
            if not pool.wait_all_free(timeout=remaining, poll_s=poll_s):
                logger.warning("KeyedIpcEventPool drain timed out on key %r", key)
                all_drained = False

        if all_drained:
            self._inflight.clear()
        else:
            self.collect_cleared()

        if synchronize and cuda.is_initialized():
            cuda.synchronize()
        return all_drained

    @property
    def inflight_count(self) -> int:
        """Number of currently retained tensor bundles awaiting consumer clear."""
        return len(self._inflight)

    @property
    def keys(self) -> tuple[str, ...]:
        """Keys for which an event pool has been created."""
        return tuple(self._pools.keys())
