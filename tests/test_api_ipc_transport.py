import os
import tempfile
import threading
import time
import unittest
from collections import OrderedDict, defaultdict, namedtuple
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from parallelazy import IpcEventPoolManaged, Plugin, mark_graph_output, sanitize_for_ipc
from parallelazy.plugin_transport import sanitize_for_ipc_with_info
from tests.helpers import make_manager, wait_until

_Point = namedtuple("_Point", ["x", "y"])


@dataclass
class _TensorBox:
    label: str
    tensor: torch.Tensor


class CpuTensorRelayPlugin(Plugin):
    def on_start(self) -> None:
        self._lock = threading.Lock()
        self.received: list[Any] = []
        if self.options.get("subscribe_topic"):
            assert self.topic_subscribe(self.options["subscribe_topic"], self._on_msg)

    def _on_msg(self, data: Any) -> None:
        with self._lock:
            self.received.append(data)

    def echo_tensor(self, t: torch.Tensor, arr: np.ndarray) -> dict:
        return {"t": t * 2, "arr": arr + 1}

    def get_received(self) -> list[Any]:
        with self._lock:
            return list(self.received)

    def main(self) -> None:
        self.wait_for_stop()


class CudaRelayPlugin(Plugin):
    """Receives a CUDA tensor on topic_in and re-publishes it on topic_out."""

    def on_start(self) -> None:
        self._lock = threading.Lock()
        self.received_sums: list[float] = []
        topic_in = self.options.get("topic_in")
        if topic_in:
            assert self.topic_subscribe(topic_in, self._on_msg)

    def _on_msg(self, payload: Any) -> None:
        if isinstance(payload, tuple) and len(payload) == 2:
            tensor, event = payload
            try:
                event.wait()
                delay = float(self.options.get("slow_delay", 0.0))
                if delay > 0:
                    time.sleep(delay)
                val = float(tensor.sum().item())
                with self._lock:
                    self.received_sums.append(val)
            finally:
                event.clear()
        else:
            val = float(payload.sum().item())
            with self._lock:
                self.received_sums.append(val)
            topic_out = self.options.get("topic_out")
            if topic_out:
                self.topic_publish(topic_out, payload)

    def publish_cuda(self, topic: str, value: float, graph_marked: bool = False) -> int:
        t = torch.full((4,), value, device="cuda")
        if graph_marked:
            t = mark_graph_output(t)
        return self.topic_publish(topic, t)

    def set_cuda_env(self, key: str, value: float) -> bool:
        t = torch.full((4,), value, device="cuda")
        return self.env_set(key, t)

    def get_cuda_env_sum(self, key: str) -> float:
        t = self.env_get(key)
        return float(t.sum().item())

    def stress_event_pool(self, topic: str, pool_size: int = 2, steps: int = 6) -> dict:
        pool = IpcEventPoolManaged(size=pool_size, stale_after_s=10.0)
        busy_seen = False
        not_cleared_before_ack = False
        for i in range(1, steps + 1):
            ev = pool.acquire(topic)
            t = torch.full((4,), float(i), device="cuda")
            ev.record()
            if pool.has_busy():
                busy_seen = True
            if not ev.is_cleared():
                not_cleared_before_ack = True
            self.topic_publish(topic, (t, ev))
            if not pool.wait_all_free(timeout=5.0):
                return {"ok": False, "step": i}
            if not ev.is_cleared():
                return {"ok": False, "step": i, "reason": "is_cleared False after wait_all_free"}
        return {
            "ok": True,
            "busy_seen": busy_seen,
            "not_cleared_before_ack": not_cleared_before_ack,
        }

    def get_received_sums(self) -> list[float]:
        with self._lock:
            return list(self.received_sums)

    def main(self) -> None:
        self.wait_for_stop()


class ApiIpcTransportTests(unittest.TestCase):
    def test_sanitize_preserves_containers_cycles_hooks_and_tensor_info(self):
        marked = mark_graph_output(torch.tensor([1.0, 2.0]))
        plain = torch.tensor([3.0, 4.0])

        # Unmarked CPU tensor passes through without cloning
        out_plain, has_t = sanitize_for_ipc_with_info(plain)
        self.assertIs(out_plain, plain)
        self.assertTrue(has_t)

        # Pure Python container reports has_tensor == False and returns same object (copy-on-write)
        plain_payload = {"a": [1, 2, (3, "x")], "s": {4, 5}, "fs": frozenset({6})}
        out_plain_payload, has_t_none = sanitize_for_ipc_with_info(plain_payload)
        self.assertFalse(has_t_none)
        self.assertIs(out_plain_payload, plain_payload)

        # Container preservation
        pt = sanitize_for_ipc(_Point(marked, "y"))
        self.assertIsInstance(pt, _Point)
        self.assertIsNot(pt.x, marked)
        self.assertTrue(torch.equal(pt.x, marked))

        od = sanitize_for_ipc(OrderedDict([("k1", marked), ("k2", 2)]))
        self.assertIsInstance(od, OrderedDict)
        self.assertIsNot(od["k1"], marked)

        dd = sanitize_for_ipc(defaultdict(list, {"a": [marked]}))
        self.assertIsInstance(dd, defaultdict)
        self.assertIs(dd.default_factory, list)
        self.assertIsNot(dd["a"][0], marked)

        self.assertIsInstance(sanitize_for_ipc({1, 2}), set)
        self.assertIsInstance(sanitize_for_ipc(frozenset({3, 4})), frozenset)

        box = _TensorBox(label="m", tensor=marked)
        s_box = sanitize_for_ipc(box)
        self.assertIsInstance(s_box, _TensorBox)
        self.assertIsNot(s_box, box)
        self.assertIsNot(s_box.tensor, marked)

        plain_box = _TensorBox(label="p", tensor=plain)
        self.assertIs(sanitize_for_ipc(plain_box), plain_box)

        # Cycles
        cyc_list = []
        cyc_list.append(cyc_list)
        out_list = sanitize_for_ipc(cyc_list)
        self.assertIs(out_list[0], out_list)

        cyc_dict = {}
        cyc_dict["self"] = cyc_dict
        out_dict = sanitize_for_ipc(cyc_dict)
        self.assertIs(out_dict["self"], out_dict)

        # nn.Module with unpicklable hook
        mod = nn.Linear(2, 2)
        mark_graph_output(mod.weight)
        lock = threading.Lock()
        mod.register_forward_hook(lambda m, i, o: lock)
        cloned_mod, has_mod = sanitize_for_ipc_with_info(mod)
        self.assertTrue(has_mod)
        self.assertIsNot(cloned_mod, mod)
        self.assertEqual(len(cloned_mod._forward_hooks), 0)
        self.assertEqual(len(mod._forward_hooks), 1)

    def test_cpu_tensor_and_numpy_cross_process_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with make_manager(tmpdir) as manager:
                d = CpuTensorRelayPlugin.Descriptor(
                    "1.0.0", "tests", name="cpu-relay", options={"subscribe_topic": "tensors"}
                )
                self.assertTrue(manager.load_plugin(d))
                self.assertTrue(manager.start_plugin("cpu-relay"))

                t = torch.tensor([1.0, 2.0, 3.0])
                arr = np.array([10, 20], dtype=np.int32)

                # RPC round-trip
                rpc_res = manager.plugin_call("cpu-relay", "echo_tensor", t, arr)
                self.assertTrue(torch.equal(rpc_res["t"], t * 2))
                self.assertTrue(np.array_equal(rpc_res["arr"], arr + 1))

                # Env round-trip
                manager.env_set("cpu.tensor", t)
                self.assertTrue(torch.equal(manager.env_get("cpu.tensor"), t))

                # Topic round-trip
                self.assertEqual(manager.topic_publish("tensors", {"t": t, "arr": arr}), 1)
                wait_until(lambda: len(manager.plugin_call("cpu-relay", "get_received")) == 1)
                got = manager.plugin_call("cpu-relay", "get_received")[0]
                self.assertTrue(torch.equal(got["t"], t))
                self.assertTrue(np.array_equal(got["arr"], arr))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_tensor_env_topic_republish_and_event_pool_stress(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with make_manager(tmpdir, timeout_start=15.0) as manager:
                d_prod = CudaRelayPlugin.Descriptor("1.0.0", "tests", name="cuda-prod")
                d_mid = CudaRelayPlugin.Descriptor(
                    "1.0.0",
                    "tests",
                    name="cuda-mid",
                    options={"topic_in": "hop1", "topic_out": "hop2"},
                )
                d_sink = CudaRelayPlugin.Descriptor(
                    "1.0.0",
                    "tests",
                    name="cuda-sink",
                    options={"topic_in": "hop2"},
                )
                d_ev_sub = CudaRelayPlugin.Descriptor(
                    "1.0.0",
                    "tests",
                    name="cuda-ev-sub",
                    options={"topic_in": "ev-stream", "slow_delay": 0.03},
                )
                self.assertEqual(
                    manager.load_plugins([d_prod, d_mid, d_sink, d_ev_sub]),
                    {"cuda-prod": True, "cuda-mid": True, "cuda-sink": True, "cuda-ev-sub": True},
                )
                self.assertTrue(manager.start_plugin("cuda-sink"))
                self.assertTrue(manager.start_plugin("cuda-mid"))
                self.assertTrue(manager.start_plugin("cuda-ev-sub"))
                self.assertTrue(manager.start_plugin("cuda-prod"))

                # 1. CUDA env round-trip
                self.assertTrue(manager.plugin_call("cuda-prod", "set_cuda_env", "cuda.val", 3.0))
                self.assertEqual(manager.plugin_call("cuda-sink", "get_cuda_env_sum", "cuda.val"), 12.0)

                # 2. Multi-hop CUDA topic re-publish (validates _is_ipc_received cloning) + mark_graph_output
                self.assertEqual(manager.plugin_call("cuda-prod", "publish_cuda", "hop1", 5.0, False), 1)
                self.assertEqual(manager.plugin_call("cuda-prod", "publish_cuda", "hop1", 7.0, True), 1)
                wait_until(
                    lambda: manager.plugin_call("cuda-sink", "get_received_sums") == [20.0, 28.0],
                    timeout=5.0,
                )

                # 3. IpcEventPoolManaged stress test (> 2 * pool_size with slow consumer)
                stress = manager.plugin_call(
                    "cuda-prod", "stress_event_pool", "ev-stream", 2, 6, timeout=15.0
                )
                self.assertTrue(stress["ok"], f"Event pool stress failed: {stress}")
                self.assertTrue(stress["busy_seen"])
                self.assertTrue(stress["not_cleared_before_ack"])
                self.assertEqual(
                    manager.plugin_call("cuda-ev-sub", "get_received_sums"),
                    [4.0, 8.0, 12.0, 16.0, 20.0, 24.0],
                )

                manager.env_set("cuda.val", None)


class UntrackedShmFallbackTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "POSIX shared memory fallback test")
    def test_open_consumer_shm_untracked_pre313_posix_avoids_resource_tracker(self):
        from multiprocessing import resource_tracker
        from multiprocessing.shared_memory import SharedMemory
        from unittest.mock import patch

        from parallelazy import plugin_transport

        producer = SharedMemory(create=True, size=64)
        producer_view = memoryview(producer.buf).cast("q")
        try:
            producer_view[0] = 42
            producer_view[1] = 99

            def _pre313_shm(*args, **kwargs):
                if "track" in kwargs:
                    raise TypeError("SharedMemory.__init__() got an unexpected keyword argument 'track'")
                return SharedMemory(*args, **kwargs)

            with (
                patch.object(plugin_transport, "SharedMemory", side_effect=_pre313_shm),
                patch.object(resource_tracker, "register") as mock_register,
                patch.object(resource_tracker, "unregister") as mock_unregister,
            ):
                consumer = plugin_transport._open_consumer_shm_untracked(producer.name)
                try:
                    self.assertIsInstance(consumer, plugin_transport._UntrackedPosixSharedMemory)
                    self.assertIsNotNone(consumer.buf)
                    consumer_view = memoryview(consumer.buf).cast("q")
                    try:
                        self.assertEqual(consumer_view[0], 42)
                        self.assertEqual(consumer_view[1], 99)
                        consumer_view[2] = 12345
                        self.assertEqual(producer_view[2], 12345)
                    finally:
                        plugin_transport._close_consumer_shm_entry(consumer, consumer_view)
                finally:
                    consumer.close()

                mock_register.assert_not_called()
                mock_unregister.assert_not_called()
        finally:
            producer_view.release()
            producer.close()
            producer.unlink()


class CudaAutoSyncPlugin(Plugin):
    """Tests transparent GPU topic sync, parallel stream hooks, and explicit consume()."""

    def on_start(self) -> None:
        self._lock = threading.Lock()
        self.received: list[Any] = []
        topic_in = self.options.get("topic_in")
        if topic_in:
            assert self.topic_subscribe(topic_in, self._on_msg)

    def _on_msg(self, payload: Any) -> None:
        if isinstance(payload, dict) and "event" in payload:
            # Explicit IpcEventCuda using non-blocking consume() context manager
            consumer_stream = torch.cuda.Stream()
            with torch.cuda.stream(consumer_stream):
                with payload["event"].consume(stream=consumer_stream):
                    val = float(payload["tensor"].sum().item())
            with self._lock:
                self.received.append(("explicit", val))
            return
        if isinstance(payload, dict) and "scores" in payload:
            # Plain dict unwrapped transparently from _GpuSyncEnvelope
            val = float(payload["scores"].sum().item())
            with self._lock:
                self.received.append((payload["layer_id"], val))
            return
        if isinstance(payload, torch.Tensor):
            val = float(payload.sum().item())
            with self._lock:
                self.received.append(val)

    def publish_hook_stream(self, topic: str, layer_id: str, value: float, sync_gpu: bool | None = True) -> int:
        hook_stream = torch.cuda.Stream()
        with torch.cuda.stream(hook_stream):
            scores = torch.full((4,), value, device="cuda")
        delivered = self.topic_publish(
            topic,
            {"layer_id": layer_id, "scores": scores},
            sync_gpu=sync_gpu,
            stream=hook_stream,
            sync_key=layer_id,
        )
        return delivered

    def drain_sync(self) -> bool:
        return self.drain_gpu_sync(timeout=10.0, synchronize=True)

    def publish_explicit_event(self, topic: str, value: float) -> int:
        from parallelazy import KeyedIpcEventPool

        pool = KeyedIpcEventPool(size=2)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            t = torch.full((4,), value, device="cuda")
            ev = pool.record("manual", t, stream=stream)
        delivered = self.topic_publish(topic, {"tensor": t, "event": ev})
        pool.drain(timeout=5.0, synchronize=True)
        return delivered

    def get_received(self) -> list[Any]:
        with self._lock:
            return list(self.received)

    def main(self) -> None:
        self.wait_for_stop()


class DeviceBackendAndAutoSyncTests(unittest.TestCase):
    def test_device_ipc_backend_registry_and_non_cuda_fallback(self):
        from parallelazy import (
            CudaIpcBackend,
            get_device_ipc_backend,
            register_device_ipc_backend,
            release_device_ipc,
        )
        from parallelazy.plugin_transport import (
            _DEVICE_IPC_BACKENDS,
            _prepare_gpu_sync_wrapper,
        )

        cuda_backend = get_device_ipc_backend("cuda")
        self.assertIsInstance(cuda_backend, CudaIpcBackend)
        self.assertTrue(cuda_backend.supports_ipc_events())

        # Custom non-CUDA backend without interprocess GPU events falls back to synchronize()
        sync_calls: list[Any] = []
        release_calls: list[str] = []

        class _FakeXpuBackend:
            device_type = "fake_xpu"

            def is_initialized(self) -> bool:
                return True

            def release_ipc(self) -> None:
                release_calls.append("released")

            def synchronize(self, stream: Any = None, *, device: Any = None) -> None:
                sync_calls.append((stream, device))

            def supports_ipc_events(self) -> bool:
                return False

            def create_event_pool(self, size: int = 8, stale_after_s: float = 30.0, *, device: Any = None) -> Any:
                raise NotImplementedError

        register_device_ipc_backend(_FakeXpuBackend())
        try:
            self.assertIs(get_device_ipc_backend("fake_xpu").device_type, "fake_xpu")
            release_device_ipc()
            self.assertEqual(release_calls, ["released"])

            # Verify fallback backend synchronizes eagerly when _prepare_gpu_sync_wrapper runs
            from unittest.mock import patch

            fake_tensor = torch.ones(2)
            with patch(
                "parallelazy.plugin_transport._inspect_gpu_payload",
                return_value=({"fake_xpu"}, [fake_tensor], False),
            ):
                wrapper = _prepare_gpu_sync_wrapper(
                    "t",
                    fake_tensor,
                    has_tensor=True,
                    stream="mock-stream",
                    sync_key=None,
                    get_event_pool=lambda _dt, _dev: None,  # type: ignore[return-value]
                )
            self.assertIsNone(wrapper)
            self.assertEqual(sync_calls, [("mock-stream", None)])
        finally:
            _DEVICE_IPC_BACKENDS.pop("fake_xpu", None)

    def test_gpu_sync_republish_retry_reuses_slot_and_multi_device_fallback_and_manager_options(self):
        import logging
        from types import SimpleNamespace
        from unittest.mock import patch

        from parallelazy import KeyedIpcEventPool, ManagerOptions
        from parallelazy.plugin_transport import (
            _DEVICE_IPC_BACKENDS,
            _deliver_to_subscribers,
            _GpuSyncEnvelope,
            _GpuSyncWrapper,
            _prepare_gpu_sync_wrapper,
        )

        # 1. ManagerOptions includes auto_sync_gpu
        opts = ManagerOptions(auto_sync_gpu=True)
        self.assertTrue(opts.to_manager_kwargs()["auto_sync_gpu"])

        # 2. IPC-republish retry reuses the same slot and updates _inflight retention to cloned tensor
        acquired_count = 0

        class _FakeEvent:
            def __init__(self, idx: int) -> None:
                self.ready = object()
                self.idx = idx
                self.record_streams: list[Any] = []

            def record(self, stream: Any = None) -> None:
                self.record_streams.append(stream)

            def is_cleared(self) -> bool:
                return False

        class _FakePool:
            def acquire(self, _key: str) -> _FakeEvent:
                nonlocal acquired_count
                acquired_count += 1
                return _FakeEvent(acquired_count)

            def wait_all_free(self, timeout: float = 30.0, poll_s: float = 0.005) -> bool:
                return False

        pool = KeyedIpcEventPool(size=4, pool_factory=_FakePool)
        orig = torch.tensor([1.0, 2.0])
        cloned = torch.tensor([1.0, 2.0])
        waited_streams: list[Any] = []
        fake_current_stream = object()

        class _FakeStream:
            device = torch.device("cuda", 0)

            def wait_stream(self, other: Any) -> None:
                waited_streams.append(other)

        custom_stream = _FakeStream()
        wrapper = _GpuSyncWrapper(pool, "scores", (orig,), custom_stream, None)

        sent_sub1: list[Any] = []
        sent_sub2: list[Any] = []
        attempts = 0

        class _FakeQueue1:
            def put(self, item: Any) -> None:
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    raise RuntimeError("CUDA tensor was received from another process")
                sent_sub1.append(item)

        class _FakeQueue2:
            def put(self, item: Any) -> None:
                sent_sub2.append(item)

        sub1 = SimpleNamespace(queue=_FakeQueue1(), close=lambda: None)
        sub2 = SimpleNamespace(queue=_FakeQueue2(), close=lambda: None)
        with (
            patch("parallelazy.plugin_transport.sanitize_for_ipc", return_value=cloned),
            patch(
                "parallelazy.plugin_transport._inspect_gpu_payload",
                return_value=({"cuda"}, [cloned], False),
            ),
            patch("parallelazy.plugin_transport.cuda.is_initialized", return_value=True),
            patch("parallelazy.plugin_transport.cuda.current_stream", return_value=fake_current_stream),
        ):
            delivered, dead = _deliver_to_subscribers(
                "scores",
                orig,
                [("sub-1", sub1), ("sub-2", sub2)],
                logging.getLogger(__name__),
                has_tensor=True,
                wrap_for_subscriber=wrapper,
            )

        self.assertEqual(delivered, 2)
        self.assertEqual(dead, [])
        self.assertEqual(acquired_count, 2, "Retry must reuse sub-1's slot; sub-2 gets 1 slot")
        self.assertEqual(waited_streams, [fake_current_stream])
        self.assertIsInstance(sent_sub1[0], _GpuSyncEnvelope)
        self.assertIs(sent_sub1[0].payload, cloned)
        self.assertEqual(sent_sub1[0].event.record_streams, [custom_stream, custom_stream])
        self.assertIsInstance(sent_sub2[0], _GpuSyncEnvelope)
        self.assertIs(sent_sub2[0].payload, cloned)
        self.assertEqual(sent_sub2[0].event.record_streams, [custom_stream])
        for retained_tensors, _ in pool._inflight.values():
            self.assertIs(retained_tensors[0], cloned)

        # 2b. Dead subscriber eviction drops ALL sync_keys for that subscriber;
        #     generic put() error drops only the failed key so drain() never wedges
        dead_pool = KeyedIpcEventPool(size=4, pool_factory=_FakePool)
        dead_pool.record("layer0\0dead-sub", orig)
        dead_wrapper = _GpuSyncWrapper(dead_pool, "layer1", (orig,), None, None)

        class _BrokenQueue:
            def put(self, _item: Any) -> None:
                raise BrokenPipeError("dead subscriber")

        class _PickleFailQueue:
            def put(self, _item: Any) -> None:
                raise TypeError("cannot pickle")

        dead_sub = SimpleNamespace(queue=_BrokenQueue(), close=lambda: None)
        bad_sub = SimpleNamespace(queue=_PickleFailQueue(), close=lambda: None)
        delivered, dead = _deliver_to_subscribers(
            "layer1",
            orig,
            [("dead-sub", dead_sub), ("bad-sub", bad_sub)],
            logging.getLogger(__name__),
            has_tensor=True,
            wrap_for_subscriber=dead_wrapper,
        )
        self.assertEqual(delivered, 0)
        self.assertEqual(dead, ["dead-sub"])
        self.assertEqual(dead_pool.keys, ())
        self.assertEqual(dead_pool.inflight_count, 0)
        self.assertTrue(dead_pool.drain(timeout=0.05))

        # 3. Multi-device payload on same event-capable backend syncs each device and returns None
        synced_devices: list[Any] = []

        class _MultiDevBackend:
            device_type = "fake_gpu"

            def is_initialized(self) -> bool:
                return True

            def release_ipc(self) -> None:
                pass

            def synchronize(self, stream: Any = None, *, device: Any = None) -> None:
                synced_devices.append(device)

            def supports_ipc_events(self) -> bool:
                return True

            def create_event_pool(self, size: int = 8, stale_after_s: float = 30.0, *, device: Any = None) -> Any:
                raise AssertionError("Should not create event pool for multi-device payload")

        _DEVICE_IPC_BACKENDS["fake_gpu"] = _MultiDevBackend()
        try:
            t0 = SimpleNamespace(device=torch.device("cuda", 0))
            t1 = SimpleNamespace(device=torch.device("cuda", 1))
            with patch(
                "parallelazy.plugin_transport._inspect_gpu_payload",
                return_value=({"fake_gpu"}, [t0, t1], False),
            ):
                res = _prepare_gpu_sync_wrapper(
                    "multi",
                    (t0, t1),
                    has_tensor=True,
                    stream=None,
                    sync_key=None,
                    get_event_pool=lambda _dt, _dev: pool,
                )
            self.assertIsNone(res)
            self.assertEqual(set(synced_devices), {torch.device("cuda", 0), torch.device("cuda", 1)})
        finally:
            _DEVICE_IPC_BACKENDS.pop("fake_gpu", None)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_transparent_auto_sync_gpu_fanout_parallel_stream_and_explicit_consume(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with make_manager(tmpdir, timeout_start=15.0, auto_sync_gpu=True) as manager:
                prod = CudaAutoSyncPlugin.Descriptor("1.0.0", "tests", name="gpu-prod")
                sub1 = CudaAutoSyncPlugin.Descriptor(
                    "1.0.0", "tests", name="gpu-sub-1", options={"topic_in": "scores"}
                )
                sub2 = CudaAutoSyncPlugin.Descriptor(
                    "1.0.0", "tests", name="gpu-sub-2", options={"topic_in": "scores"}
                )
                self.assertEqual(
                    manager.load_plugins([prod, sub1, sub2]),
                    {"gpu-prod": True, "gpu-sub-1": True, "gpu-sub-2": True},
                )
                self.assertEqual(
                    manager.start_all_plugins(),
                    {"gpu-prod": True, "gpu-sub-1": True, "gpu-sub-2": True},
                )

                # 1. Transparent auto_sync_gpu=True across 1-to-2 fan-out with parallel stream + sync_key
                self.assertEqual(
                    manager.plugin_call("gpu-prod", "publish_hook_stream", "scores", "layer0", 3.0, None),
                    2,
                )
                self.assertEqual(
                    manager.plugin_call("gpu-prod", "publish_hook_stream", "scores", "layer1", 5.0, True),
                    2,
                )
                # 1b. Explicit mid-lifecycle drain before signaling completion
                self.assertTrue(manager.plugin_call("gpu-prod", "drain_sync"))

                # 2. Explicit IpcEventCuda inside payload is NOT double-wrapped when auto_sync_gpu=True
                self.assertEqual(
                    manager.plugin_call("gpu-prod", "publish_explicit_event", "scores", 7.0),
                    2,
                )

                expected = [("layer0", 12.0), ("layer1", 20.0), ("explicit", 28.0)]
                wait_until(
                    lambda: manager.plugin_call("gpu-sub-1", "get_received") == expected,
                    timeout=10.0,
                )
                wait_until(
                    lambda: manager.plugin_call("gpu-sub-2", "get_received") == expected,
                    timeout=10.0,
                )


if __name__ == "__main__":
    unittest.main()
