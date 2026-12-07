"""Regression tests for CUDA IPC transport fixes (reference cycles, error-text
independence of clone-on-failure, and event-pool backpressure)."""

import gc
import logging
import threading
import time
import unittest
import weakref
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch

from parallelazy import IpcEventPoolManaged
from parallelazy.plugin_transport import (
    KeyedIpcEventPool,
    _deliver_to_subscribers,
    _inspect_gpu_payload,
    _is_ipc_received,
    _is_ipc_republish_error,
)


class _GcDisabled:
    def __enter__(self) -> None:
        self._was_enabled = gc.isenabled()
        gc.collect()
        gc.disable()

    def __exit__(self, *_args: Any) -> None:
        if self._was_enabled:
            gc.enable()


class InspectPayloadCycleTests(unittest.TestCase):
    def test_inspect_gpu_payload_creates_no_reference_cycles(self):
        # A recursive nested closure used to form a cycle that kept every published
        # GPU tensor alive until the cyclic collector ran (B6: ~60 activations).
        payload = {"a": [1, {"b": (2, 3)}], "c": {4, 5}, "warmup": False}
        with _GcDisabled():
            for _ in range(10):
                _inspect_gpu_payload(payload)
            self.assertEqual(gc.collect(), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_inspected_cuda_tensor_is_freed_without_gc(self):
        with _GcDisabled():
            t = torch.ones(16, device="cuda")
            ref = weakref.ref(t)
            device_types, gpu_tensors, _ = _inspect_gpu_payload({"tensor": t, "meta": [1, 2]})
            self.assertEqual(device_types, {"cuda"})
            self.assertEqual(len(gpu_tensors), 1)
            del t, gpu_tensors
            self.assertIsNone(ref())

    def test_inspect_gpu_payload_ignores_cpu_tensors_in_nested_containers(self):
        device_types, gpu_tensors, has_event = _inspect_gpu_payload(
            [torch.zeros(1), {"x": (torch.zeros(1),)}]
        )
        self.assertEqual((device_types, gpu_tensors, has_event), (set(), [], False))


class CloneOnFailureWordingTests(unittest.TestCase):
    def test_known_message_is_republish_error_without_payload(self):
        self.assertTrue(
            _is_ipc_republish_error(RuntimeError("CUDA tensor was received from another process"))
        )
        self.assertFalse(_is_ipc_republish_error(RuntimeError("some other failure")))
        self.assertFalse(_is_ipc_republish_error(ValueError("received from another process")))

    def test_reworded_error_is_retried_when_payload_holds_gpu_tensors(self):
        exc = RuntimeError("a future PyTorch wording")
        with patch(
            "parallelazy.plugin_transport._inspect_gpu_payload",
            return_value=({"cuda"}, [object()], False),
        ):
            self.assertTrue(_is_ipc_republish_error(exc, {"t": object()}))
        self.assertFalse(_is_ipc_republish_error(exc, {"t": torch.zeros(1)}))

    def test_probe_clones_on_any_reduce_error(self):
        fake_cuda_tensor = SimpleNamespace(is_cuda=True)
        with patch(
            "parallelazy.plugin_transport.reduce_tensor",
            side_effect=RuntimeError("a future PyTorch wording"),
        ):
            self.assertTrue(_is_ipc_received(fake_cuda_tensor))  # type: ignore[arg-type]

    def test_delivery_retries_reworded_error_once_with_sanitized_payload(self):
        cloned = {"t": "cloned"}
        sent: list[Any] = []
        attempts = 0

        class _Queue:
            def put(self, item: Any) -> None:
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    raise RuntimeError("a future PyTorch wording")
                sent.append(item)

        sub = SimpleNamespace(queue=_Queue(), close=lambda: None)
        with (
            patch(
                "parallelazy.plugin_transport._inspect_gpu_payload",
                return_value=({"cuda"}, [object()], False),
            ),
            patch("parallelazy.plugin_transport.sanitize_for_ipc", return_value=cloned),
        ):
            delivered, dead = _deliver_to_subscribers(
                "t", {"t": "orig"}, [("sub", sub)], logging.getLogger(__name__), has_tensor=True
            )
        self.assertEqual((delivered, dead), (1, []))
        self.assertEqual(sent, [cloned])

    def test_delivery_does_not_retry_unrelated_error_on_cpu_payload(self):
        class _Queue:
            def put(self, item: Any) -> None:
                raise RuntimeError("unrelated")

        sub = SimpleNamespace(queue=_Queue(), close=lambda: None)
        with self.assertLogs("test.delivery", level="ERROR"):
            delivered, dead = _deliver_to_subscribers(
                "t", {"x": 1}, [("sub", sub)], logging.getLogger("test.delivery"), has_tensor=True
            )
        self.assertEqual((delivered, dead), (0, []))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
class EventPoolBackpressureTests(unittest.TestCase):
    def test_exhausted_pool_waits_for_ack_instead_of_reusing(self):
        pool = IpcEventPoolManaged(size=1, stale_after_s=30.0, max_wait_s=2.0)
        first = pool.acquire("k")
        first.record()

        def _ack_later() -> None:
            time.sleep(0.1)
            first.clear()

        threading.Thread(target=_ack_later, daemon=True).start()
        t0 = time.monotonic()
        with self.assertNoLogs("parallelazy.plugin_transport", level="WARNING"):
            second = pool.acquire("k")
        waited = time.monotonic() - t0
        self.assertGreaterEqual(waited, 0.05)
        self.assertLess(waited, 1.5)
        self.assertEqual(second._seq, first._seq + 1)

    def test_exhausted_pool_reuses_with_warning_after_max_wait(self):
        pool = IpcEventPoolManaged(size=1, stale_after_s=30.0, max_wait_s=0.1)
        pool.acquire("k").record()
        t0 = time.monotonic()
        with self.assertLogs("parallelazy.plugin_transport", level="WARNING") as logs:
            pool.acquire("k")
        self.assertGreaterEqual(time.monotonic() - t0, 0.1)
        self.assertTrue(any("exhausted" in line for line in logs.output))

    def test_keyed_pool_wait_for_slot_and_zero_wait_record(self):
        keyed = KeyedIpcEventPool(
            size=1,
            pool_factory=lambda: IpcEventPoolManaged(size=1, stale_after_s=30.0, max_wait_s=0.05),
        )
        self.assertTrue(keyed.wait_for_slot("k"))  # no pool yet
        t = torch.ones(4, device="cuda")
        ev = keyed.record("k", t)
        self.assertFalse(keyed.wait_for_slot("k", timeout=0.05))
        ev.clear()
        torch.cuda.synchronize()
        self.assertTrue(keyed.wait_for_slot("k", timeout=1.0))

    def test_keyed_pool_marks_stalled_key_and_checks_once_until_freed(self):
        keyed = KeyedIpcEventPool(
            size=1,
            pool_factory=lambda: IpcEventPoolManaged(size=1, stale_after_s=30.0, max_wait_s=0.2),
        )
        ev = keyed.record("k", torch.ones(4, device="cuda"))
        t0 = time.monotonic()
        self.assertFalse(keyed.wait_for_slot("k"))  # waits max_wait_s once
        self.assertGreaterEqual(time.monotonic() - t0, 0.2)
        self.assertTrue(keyed.is_stalled("k"))
        t1 = time.monotonic()
        self.assertFalse(keyed.wait_for_slot("k", timeout=5.0))  # stalled: checks once
        self.assertLess(time.monotonic() - t1, 0.1)
        ev.clear()
        torch.cuda.synchronize()
        self.assertTrue(keyed.wait_for_slot("k"))
        self.assertFalse(keyed.is_stalled("k"))

    def test_invalid_max_wait(self):
        with self.assertRaises(ValueError):
            IpcEventPoolManaged(size=1, max_wait_s=-1.0)


if __name__ == "__main__":
    unittest.main()
