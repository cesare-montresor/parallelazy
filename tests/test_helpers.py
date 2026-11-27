"""Tests for KeyedCoalescingExecutor, KeyedIpcEventPool, and Plugin.wait_for_env*."""

from __future__ import annotations

import threading
import time
import unittest
from typing import Any

import torch

from parallelazy import (
    KeyedCoalescingExecutor,
    KeyedIpcEventPool,
    Plugin,
    PluginManager,
)

# ---------------------------------------------------------------------------
# End-to-end spawned test plugins (module top-level for spawn pickling)
# ---------------------------------------------------------------------------


class _EnvBarrierWaiterPlugin(Plugin):
    """Waits for a single key and a multi-key barrier, while holding an env_subscribe."""

    def __init__(self, worker: Any, plugin_id: str, options: dict[str, Any] | None = None):
        super().__init__(worker, plugin_id, options)
        self._sub_values: list[Any] = []

    def on_start(self) -> None:
        self.env_subscribe("stage_a", lambda v: self._sub_values.append(v))

    def main(self) -> None:
        val_a = self.wait_for_env("stage_a", timeout=5.0, poll_interval=0.02)
        if not val_a:
            self.env_set("waiter_result", "timeout_a")
            return

        both = self.wait_for_env_all(
            ["stage_a", "stage_b"],
            timeout=5.0,
            poll_interval=0.02,
        )
        if both is None:
            self.env_set("waiter_result", "timeout_all")
            return

        self.env_set(
            "waiter_result",
            {
                "stage_a": val_a,
                "both": both,
                "sub_saw_value": any(v == "ready_a" for v in self._sub_values),
            },
        )


# ---------------------------------------------------------------------------
# Fake helpers for fast deterministic unit tests
# ---------------------------------------------------------------------------


class _FakeWorker:
    def __init__(self) -> None:
        self.work_dir = "."
        self._env: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.env_get_all_calls = 0

    def set_env(self, name: str, value: Any) -> None:
        with self._lock:
            self._env[name] = value

    def env_get(self, name: str, default: Any = None) -> Any:
        with self._lock:
            return self._env.get(name, default)

    def env_get_all(self) -> dict[str, Any]:
        with self._lock:
            self.env_get_all_calls += 1
            return dict(self._env)

    def wait_for_stop(self, timeout: float | None = None) -> bool:
        return self._stop.wait(timeout)

    def stop(self) -> None:
        self._stop.set()


class _FakeIpcEvent:
    def __init__(self, ready: object | None = None) -> None:
        self.ready = ready if ready is not None else object()
        self.recorded_streams: list[Any] = []
        self._cleared = False

    def record(self, stream: Any = None) -> None:
        self.recorded_streams.append(stream)

    def clear(self) -> None:
        self._cleared = True

    def is_cleared(self) -> bool:
        return self._cleared


class _FakeEventPool:
    def __init__(self, max_slots: int | None = None) -> None:
        self.events: list[_FakeIpcEvent] = []
        self._slot_tokens = (
            [object() for _ in range(max_slots)] if max_slots is not None else None
        )
        self._rr_idx = 0

    def acquire(self, _key: str = "") -> _FakeIpcEvent:
        if self._slot_tokens is not None:
            token = self._slot_tokens[self._rr_idx]
            self._rr_idx = (self._rr_idx + 1) % len(self._slot_tokens)
            ev = _FakeIpcEvent(ready=token)
        else:
            ev = _FakeIpcEvent()
        self.events.append(ev)
        return ev

    def has_busy(self) -> bool:
        return any(not ev.is_cleared() for ev in self.events)

    def wait_all_free(self, timeout: float = 30.0, poll_s: float = 0.005) -> bool:
        deadline = time.monotonic() + timeout
        while self.has_busy():
            if time.monotonic() >= deadline:
                return False
            time.sleep(poll_s)
        return True


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


class TestKeyedCoalescingExecutor(unittest.TestCase):
    def test_coalesces_intermediate_payloads_per_key(self) -> None:
        started_first = threading.Event()
        release_first = threading.Event()
        seen: list[tuple[str, int]] = []
        seen_lock = threading.Lock()

        def handler(key: str, val: int) -> None:
            if val == 1:
                started_first.set()
                release_first.wait(timeout=5.0)
            with seen_lock:
                seen.append((key, val))

        with KeyedCoalescingExecutor(handler, max_workers=2) as ex:
            self.assertTrue(ex.submit("layer0", 1))
            self.assertTrue(started_first.wait(timeout=2.0))

            # Submit 2, 3, 4 while 1 is running -> 2 and 3 must be coalesced away.
            self.assertFalse(ex.submit("layer0", 2))
            self.assertFalse(ex.submit("layer0", 3))
            self.assertFalse(ex.submit("layer0", 4))
            self.assertEqual(ex.dropped_count, 2)

            release_first.set()
            self.assertTrue(ex.drain(timeout=5.0))

        self.assertEqual(seen, [("layer0", 1), ("layer0", 4)])

    def test_independent_keys_run_in_parallel(self) -> None:
        barrier = threading.Barrier(2, timeout=3.0)
        completed: list[str] = []
        lock = threading.Lock()

        def handler(key: str, _val: int) -> None:
            barrier.wait()
            with lock:
                completed.append(key)

        with KeyedCoalescingExecutor(handler, max_workers=2) as ex:
            ex.submit("a", 1)
            ex.submit("b", 1)
            self.assertTrue(ex.drain(timeout=5.0))

        self.assertEqual(sorted(completed), ["a", "b"])

    def test_error_callback_isolates_failures(self) -> None:
        errors: list[tuple[str, str]] = []
        results: list[tuple[str, int]] = []

        def handler(key: str, val: int) -> None:
            if val < 0:
                raise ValueError(f"bad:{val}")
            results.append((key, val))

        with KeyedCoalescingExecutor(
            handler,
            max_workers=1,
            on_error=lambda k, e: errors.append((k, str(e))),
        ) as ex:
            ex.submit("k", -1)
            self.assertTrue(ex.drain(timeout=5.0))
            ex.submit("k", 42)
            self.assertTrue(ex.drain(timeout=5.0))

        self.assertEqual(errors, [("k", "bad:-1")])
        self.assertEqual(results, [("k", 42)])

    def test_drain_timeout_and_shutdown_rejects_submit(self) -> None:
        gate = threading.Event()
        started = threading.Event()
        seen: list[tuple[str, int]] = []

        def handler(k: str, v: int) -> None:
            started.set()
            gate.wait(timeout=5.0)
            seen.append((k, v))

        ex = KeyedCoalescingExecutor(handler, max_workers=1)
        ex.submit("k", 1)
        self.assertTrue(started.wait(timeout=2.0))
        ex.submit("k", 2)
        self.assertEqual(ex.active_count, 1)
        self.assertEqual(ex.pending_count, 1)
        self.assertFalse(ex.drain(timeout=0.05))
        gate.set()
        ex.shutdown(wait=True, cancel_pending=True)
        self.assertEqual(seen, [("k", 1)])
        self.assertEqual(ex.dropped_count, 1)
        self.assertEqual(ex.active_count, 0)
        self.assertEqual(ex.pending_count, 0)
        with self.assertRaises(RuntimeError):
            ex.submit("k", 3)

    def test_shutdown_without_cancel_pending_runs_pending_payload(self) -> None:
        gate = threading.Event()
        started = threading.Event()
        seen: list[tuple[str, int]] = []

        def handler(k: str, v: int) -> None:
            if v == 1:
                started.set()
                gate.wait(timeout=5.0)
            seen.append((k, v))

        ex = KeyedCoalescingExecutor(handler, max_workers=1)
        ex.submit("k", 1)
        self.assertTrue(started.wait(timeout=2.0))
        ex.submit("k", 2)
        gate.set()
        ex.shutdown(wait=True, cancel_pending=False)
        self.assertEqual(seen, [("k", 1), ("k", 2)])

    def test_fairness_hot_key_does_not_starve_other_keys(self) -> None:
        order: list[tuple[str, int]] = []
        started_a = threading.Event()
        release_a = threading.Event()

        def handler(k: str, v: int) -> None:
            order.append((k, v))
            if k == "a" and v == 1:
                started_a.set()
                release_a.wait(timeout=5.0)

        with KeyedCoalescingExecutor(handler, max_workers=1) as ex:
            ex.submit("a", 1)
            self.assertTrue(started_a.wait(timeout=2.0))
            # Queue another update for "a" AND a task for "b" while "a" holds the single worker.
            ex.submit("a", 2)
            ex.submit("b", 1)
            release_a.set()
            self.assertTrue(ex.drain(timeout=5.0))

        # "b" was already queued in the pool before "a" re-queued itself, so "b" runs before ("a", 2).
        self.assertEqual(order, [("a", 1), ("b", 1), ("a", 2)])

    def test_invalid_max_workers_raises(self) -> None:
        with self.assertRaises(ValueError):
            KeyedCoalescingExecutor(lambda _k, _v: None, max_workers=0)


class TestKeyedIpcEventPool(unittest.TestCase):
    def test_lazy_pools_retention_and_drain(self) -> None:
        created: list[_FakeEventPool] = []

        def factory() -> _FakeEventPool:
            pool = _FakeEventPool()
            created.append(pool)
            return pool

        pools = KeyedIpcEventPool(size=4, stale_after_s=10.0, pool_factory=factory)
        t1 = torch.zeros(2)
        t2 = torch.ones(2)

        ev1 = pools.record("layer0", t1)
        ev2 = pools.record("layer1", t2)
        self.assertEqual(pools.keys, ("layer0", "layer1"))
        self.assertEqual(len(created), 2)
        self.assertEqual(pools.inflight_count, 2)
        self.assertTrue(pools.has_busy())

        # Still busy -> drain times out
        self.assertFalse(pools.drain(timeout=0.03, poll_s=0.005))
        self.assertEqual(pools.inflight_count, 2)

        # Clear first event -> collect_cleared drops only first
        ev1.clear()
        self.assertEqual(pools.collect_cleared(), 1)

        # Clear second -> drain succeeds and empties inflight list
        ev2.clear()
        self.assertTrue(pools.drain(timeout=1.0, poll_s=0.005))
        self.assertEqual(pools.inflight_count, 0)
        self.assertFalse(pools.has_busy())

    def test_reused_slots_bound_inflight_retention(self) -> None:
        pools = KeyedIpcEventPool(
            size=2,
            stale_after_s=10.0,
            pool_factory=lambda: _FakeEventPool(max_slots=2),
        )
        # Consumer never clears any event; round-robin reuse must cap inflight_count at pool size.
        for i in range(6):
            pools.record("layer0", torch.full((2,), float(i)))
        self.assertEqual(pools.inflight_count, 2)

    def test_invalid_size_raises(self) -> None:
        with self.assertRaises(ValueError):
            KeyedIpcEventPool(size=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_record_and_drain(self) -> None:
        stream = torch.cuda.Stream()
        pools = KeyedIpcEventPool(size=2, stale_after_s=10.0)
        with torch.cuda.stream(stream):
            t = torch.ones(4, device="cuda")
            ev = pools.record("layer0", t, stream=stream)
        ev.wait()
        ev.clear()
        self.assertTrue(pools.drain(timeout=5.0, synchronize=True))
        self.assertEqual(pools.inflight_count, 0)


class TestPluginWaitForEnv(unittest.TestCase):
    def test_wait_for_env_matches_delayed_value(self) -> None:
        worker = _FakeWorker()
        plugin = Plugin(worker, "p1")  # type: ignore[arg-type]

        def setter() -> None:
            time.sleep(0.05)
            worker.set_env("ready", "ok")

        t = threading.Thread(target=setter)
        t.start()
        val = plugin.wait_for_env("ready", timeout=2.0, poll_interval=0.01)
        t.join()
        self.assertEqual(val, "ok")

    def test_wait_for_env_custom_predicate_allows_falsy_value(self) -> None:
        worker = _FakeWorker()
        plugin = Plugin(worker, "p1")  # type: ignore[arg-type]
        worker.set_env("count", 0)
        val = plugin.wait_for_env(
            "count",
            predicate=lambda v: v is not None,
            timeout=0.5,
            poll_interval=0.01,
        )
        self.assertEqual(val, 0)

    def test_wait_for_env_wakes_immediately_on_stop(self) -> None:
        worker = _FakeWorker()
        plugin = Plugin(worker, "p1")  # type: ignore[arg-type]

        def stopper() -> None:
            time.sleep(0.05)
            worker.stop()

        t = threading.Thread(target=stopper)
        t.start()
        t0 = time.monotonic()
        val = plugin.wait_for_env("never_set", timeout=10.0, poll_interval=5.0, default="stopped")
        elapsed = time.monotonic() - t0
        t.join()
        self.assertEqual(val, "stopped")
        self.assertLess(elapsed, 1.0)

    def test_wait_for_env_all_barrier(self) -> None:
        worker = _FakeWorker()
        plugin = Plugin(worker, "p1")  # type: ignore[arg-type]

        def setter() -> None:
            time.sleep(0.03)
            worker.set_env("a", 1)
            time.sleep(0.03)
            worker.set_env("b", 2)

        t = threading.Thread(target=setter)
        t.start()
        res = plugin.wait_for_env_all(["a", "b"], timeout=2.0, poll_interval=0.01)
        t.join()
        self.assertEqual(res, {"a": 1, "b": 2})
        self.assertGreater(worker.env_get_all_calls, 0)

    def test_wait_for_env_validation_and_empty_all(self) -> None:
        worker = _FakeWorker()
        plugin = Plugin(worker, "p1")  # type: ignore[arg-type]
        self.assertEqual(plugin.wait_for_env_all([]), {})
        with self.assertRaises(ValueError):
            plugin.wait_for_env("k", poll_interval=0)
        with self.assertRaises(ValueError):
            plugin.wait_for_env_all(["k"], poll_interval=-0.1)

    def test_wait_for_env_end_to_end_preserves_env_subscribe(self) -> None:
        with PluginManager(write_logs=False, display_logs=False) as manager:
            desc = _EnvBarrierWaiterPlugin.Descriptor(
                version="1.0.0",
                author="test",
            )
            self.assertTrue(manager.load_plugin(desc))
            self.assertTrue(manager.start_plugin(desc.name))

            time.sleep(0.05)
            manager.env_set("stage_a", "ready_a")
            time.sleep(0.05)
            manager.env_set("stage_b", True)

            deadline = time.monotonic() + 5.0
            result = None
            while time.monotonic() < deadline:
                result = manager.env_get("waiter_result")
                if result is not None:
                    break
                time.sleep(0.05)

            self.assertIsInstance(result, dict)
            assert isinstance(result, dict)
            self.assertEqual(result["stage_a"], "ready_a")
            self.assertEqual(result["both"], {"stage_a": "ready_a", "stage_b": True})
            self.assertTrue(result["sub_saw_value"])


if __name__ == "__main__":
    unittest.main()
