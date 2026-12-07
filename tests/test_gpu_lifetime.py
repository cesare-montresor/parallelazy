"""Tests for GPU message leases, sync_gpu-aware coalescing, the lifetime debug check,
automatic CUDA-graph pool detection, and non-blocking publish."""

import tempfile
import threading
import time
import unittest
from typing import Any

import torch
from helpers import make_manager

from parallelazy import KeyedCoalescingExecutor, Plugin
from parallelazy.gpu_lifetime import (
    GpuLease,
    LifetimeProbe,
    begin_delivery,
    end_delivery,
    is_graph_pool_tensor,
    retain_current_delivery,
)
from parallelazy.plugin_transport import sanitize_for_ipc_with_info

N_ELEMS = 1024


class FrameProducer(Plugin):
    def publish_frames(self, n: int, block: bool = True, sync_gpu: bool = True) -> int:
        stream = torch.cuda.Stream()
        for i in range(n):
            with torch.cuda.stream(stream):
                t = torch.full((N_ELEMS,), float(i), device="cuda")
            self.topic_publish(
                "frames",
                {"key": i % 2, "i": i, "t": t},
                sync_gpu=sync_gpu,
                stream=stream,
                block=block,
            )
        return n

    def drain(self) -> bool:
        return self.drain_gpu_sync(timeout=15.0, synchronize=True)


class FrameConsumer(Plugin):
    """Modes: lease_coalesce, stash (bug: keeps tensors without a lease), clone, order, stuck."""

    def on_start(self) -> None:
        self.mode = self.options.get("mode", "order")
        self._unstick = threading.Event()
        self._lock = threading.Lock()
        self.seen: list[int] = []
        self.bad = 0
        self.stash: list[Any] = []
        self.executor = KeyedCoalescingExecutor(self._handle, max_workers=2)
        assert self.topic_subscribe("frames", self._on_frame)

    def on_stop(self) -> None:
        self.executor.shutdown(wait=True, cancel_pending=True)

    def _check(self, payload: dict[str, Any]) -> None:
        ok = float(payload["t"].sum().item()) == float(payload["i"]) * N_ELEMS
        with self._lock:
            self.seen.append(payload["i"])
            if not ok:
                self.bad += 1

    def _handle(self, _key: int, payload: dict[str, Any]) -> None:
        time.sleep(0.01)  # slower than the producer: forces coalescing
        self._check(payload)

    def _on_frame(self, payload: dict[str, Any]) -> None:
        if self.mode == "lease_coalesce":
            self.executor.submit(payload["key"], payload, release=self.topic_retain().release)
        elif self.mode == "stash":
            self.stash.append(payload["t"])
        elif self.mode == "clone":
            self.stash.append(payload["t"].clone())
        elif self.mode == "stuck":
            self._unstick.wait(30.0)  # holds its slot and stops reading the pipe
            self._check(payload)
        else:
            self._check(payload)

    def unstick(self) -> bool:
        self._unstick.set()
        return True

    def wait_drained(self) -> bool:
        return self.executor.drain(timeout=15.0)

    def report(self) -> dict[str, Any]:
        with self._lock:
            return {
                "seen": list(self.seen),
                "bad": self.bad,
                "violations": getattr(self._worker, "lifetime_violations", 0),
                "dropped": self.executor.dropped_count,
            }


class LeaseUnitTests(unittest.TestCase):
    def test_lease_release_is_idempotent_and_records_once(self):
        calls: list[Any] = []

        class _Event:
            def clear(self, stream: Any = None) -> None:
                calls.append(stream)

        lease = GpuLease(_Event(), "t")
        self.assertFalse(lease.released)
        lease.release("s1")
        lease.release("s2")
        self.assertTrue(lease.released)
        self.assertEqual(calls, ["s1"])

    def test_retain_outside_a_delivery_is_a_noop_lease(self):
        lease = retain_current_delivery()
        self.assertTrue(lease.released)
        lease.release()  # no error

    def test_retain_inside_a_delivery_returns_one_lease(self):
        delivery = begin_delivery(object(), "t")
        try:
            a = retain_current_delivery()
            b = retain_current_delivery()
        finally:
            end_delivery()
        self.assertIs(a, b)
        self.assertIs(delivery.lease, a)
        a._released = True  # avoid the GC warning for this fake event

    def test_lifetime_probe_counts_live_tensors(self):
        a, b = torch.zeros(1), torch.zeros(1)
        probe = LifetimeProbe([a, b])
        del a
        self.assertEqual(probe.leaked(), 1)


class CoalescingReleaseTests(unittest.TestCase):
    def test_every_payload_is_released_exactly_once(self):
        released: list[int] = []
        gate = threading.Event()
        lock = threading.Lock()

        def handler(_key: str, payload: int) -> None:
            gate.wait(5.0)

        def rel(i: int):
            def _r() -> None:
                with lock:
                    released.append(i)

            return _r

        ex: KeyedCoalescingExecutor[str, int] = KeyedCoalescingExecutor(handler, max_workers=1)
        ex.submit("k", 0, release=rel(0))  # starts running, blocks on gate
        time.sleep(0.05)
        ex.submit("k", 1, release=rel(1))  # pending
        ex.submit("k", 2, release=rel(2))  # supersedes 1 -> 1 released now
        with lock:
            self.assertEqual(released, [1])
        gate.set()
        self.assertTrue(ex.drain(timeout=5.0))
        ex.shutdown()
        self.assertEqual(sorted(released), [0, 1, 2])
        self.assertEqual(ex.dropped_count, 1)

    def test_cancelled_and_rejected_payloads_are_released(self):
        released: list[str] = []
        gate = threading.Event()
        ex: KeyedCoalescingExecutor[str, int] = KeyedCoalescingExecutor(
            lambda _k, _p: gate.wait(5.0), max_workers=1
        )
        ex.submit("a", 0, release=lambda: released.append("running"))
        time.sleep(0.05)
        ex.submit("a", 1, release=lambda: released.append("cancelled"))
        threading.Timer(0.1, gate.set).start()
        ex.shutdown(wait=True, cancel_pending=True)
        with self.assertRaises(RuntimeError):
            ex.submit("b", 2, release=lambda: released.append("rejected"))
        self.assertEqual(sorted(released), ["cancelled", "rejected", "running"])

    def test_handler_error_still_releases(self):
        released: list[int] = []

        def boom(_k: str, _p: int) -> None:
            raise ValueError("x")

        with KeyedCoalescingExecutor(boom, max_workers=1, on_error=lambda *_: None) as ex:
            ex.submit("k", 0, release=lambda: released.append(0))
            self.assertTrue(ex.drain(timeout=5.0))
        self.assertEqual(released, [0])


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
class GraphPoolDetectionTests(unittest.TestCase):
    def test_graph_output_is_detected_and_cloned_without_tag(self):
        x = torch.ones(1 << 16, device="cuda")
        side = torch.cuda.Stream()
        with torch.cuda.stream(side):
            x * 2  # warm up outside capture
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y = x * 2
        graph.replay()
        self.assertTrue(is_graph_pool_tensor(y))
        self.assertFalse(is_graph_pool_tensor(x))
        self.assertFalse(is_graph_pool_tensor(torch.zeros(4, device="cuda")))
        out, has_tensor = sanitize_for_ipc_with_info({"y": y, "x": x}, probe_cuda_ipc=False)
        self.assertTrue(has_tensor)
        self.assertIsNot(out["y"], y)
        self.assertIs(out["x"], x)
        self.assertTrue(torch.equal(out["y"], y))

        from parallelazy import set_graph_pool_detection

        previous = set_graph_pool_detection(False)
        try:
            self.assertFalse(is_graph_pool_tensor(y))
            out, _ = sanitize_for_ipc_with_info({"y": y}, probe_cuda_ipc=False)
            self.assertIs(out["y"], y)
        finally:
            set_graph_pool_detection(previous)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
class GpuLifetimeEndToEndTests(unittest.TestCase):
    def _run(self, mode: str, *, n: int = 40, block: bool = True, debug: bool = False) -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as tmpdir:
            with make_manager(tmpdir, timeout_start=20.0, debug_gpu_lifetime=debug) as manager:
                prod = FrameProducer.Descriptor("1.0.0", "tests", name="frame-prod")
                cons = FrameConsumer.Descriptor(
                    "1.0.0", "tests", name="frame-cons", options={"mode": mode}
                )
                self.assertTrue(all(manager.load_plugins([cons, prod]).values()))
                self.assertTrue(all(manager.start_all_plugins().values()))
                manager.plugin_call("frame-prod", "publish_frames", n, block, timeout=60.0)
                self.assertTrue(manager.plugin_call("frame-prod", "drain", timeout=30.0))
                manager.plugin_call("frame-cons", "wait_drained", timeout=30.0)
                return manager.plugin_call("frame-cons", "report", timeout=10.0)

    def test_leased_messages_coalesce_without_copies_and_stay_correct(self):
        report = self._run("lease_coalesce", n=60)
        self.assertEqual(report["bad"], 0)
        self.assertGreater(report["dropped"], 0)  # coalescing happened
        self.assertIn(59, report["seen"])  # the latest value of key 1 was processed
        self.assertIn(58, report["seen"])  # ... and of key 0

    def test_debug_mode_reports_stashed_tensors_but_not_clones(self):
        self.assertGreater(self._run("stash", n=10, debug=True)["violations"], 0)
        self.assertEqual(self._run("clone", n=10, debug=True)["violations"], 0)

    def test_debug_mode_is_silent_for_leased_messages(self):
        report = self._run("lease_coalesce", n=20, debug=True)
        self.assertEqual(report["violations"], 0)
        self.assertEqual(report["bad"], 0)

    def test_stalled_subscriber_costs_one_bounded_wait_and_does_not_slow_others(self):
        n = 30
        with tempfile.TemporaryDirectory() as tmpdir:
            with make_manager(tmpdir, timeout_start=20.0) as manager:
                prod = FrameProducer.Descriptor("1.0.0", "tests", name="frame-prod")
                stuck = FrameConsumer.Descriptor("1.0.0", "tests", name="stuck", options={"mode": "stuck"})
                ok = FrameConsumer.Descriptor("1.0.0", "tests", name="healthy", options={"mode": "order"})
                self.assertTrue(all(manager.load_plugins([stuck, ok, prod]).values()))
                self.assertTrue(all(manager.start_all_plugins().values()))
                t0 = time.monotonic()
                manager.plugin_call("frame-prod", "publish_frames", n, True, timeout=60.0)
                elapsed = time.monotonic() - t0
                # 8 slots fill, the next publish waits max_wait_s (1 s) once, then drops
                self.assertLess(elapsed, 3.0)
                time.sleep(0.5)
                healthy = manager.plugin_call("healthy", "report")
                self.assertEqual(healthy["seen"], list(range(n)))
                self.assertEqual(healthy["bad"], 0)
                manager.plugin_call("stuck", "unstick")
                time.sleep(0.5)
                stuck_report = manager.plugin_call("stuck", "report")
                # it got the messages queued before the stall, all intact, and fewer than n
                self.assertGreater(len(stuck_report["seen"]), 0)
                self.assertLess(len(stuck_report["seen"]), n)
                self.assertEqual(stuck_report["bad"], 0)

    def test_non_blocking_publish_preserves_order_and_data(self):
        report = self._run("order", n=50, block=False)
        self.assertEqual(report["seen"], list(range(50)))
        self.assertEqual(report["bad"], 0)


if __name__ == "__main__":
    unittest.main()
