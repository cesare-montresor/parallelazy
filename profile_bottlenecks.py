"""Micro-profiler to isolate IPC, pub/sub, env, and CUDA bottlenecks in parallelazy.

Measures exact per-stage latencies (in microseconds) without modifying parallelazy:
1. B1a CPU: raw Pipe vs torch.mp.Queue vs parallelazy topic-to-topic vs topic+env_set ack
2. B1b CUDA: sanitize_for_ipc (double reduce_tensor) overhead, topic-to-topic vs torch.mp.Queue,
   IpcEventCuda pickle/sync overhead, and pipelined vs ping-pong KeyedIpcEventPool
3. B2 CUDA Fan-Out: isolates why 20x 1MB CUDA fan-out took 279-499ms (14-25ms/msg)
4. RPC control-plane: env_set -> env_subscribe round-trip & wait() selector cost
"""

from __future__ import annotations

import json
import statistics
import threading
import time
from typing import Any

import torch
import torch.multiprocessing as tmp
from parallelazy import KeyedIpcEventPool, Plugin, PluginManager
from parallelazy.plugin_transport import (
    _is_ipc_received,
    sanitize_for_ipc_with_info,
)


def _us(samples_s: list[float]) -> dict[str, float]:
    s_us = sorted(x * 1e6 for x in samples_s)
    n = len(s_us)
    return {
        "n": n,
        "median_us": round(statistics.median(s_us), 1),
        "mean_us": round(statistics.mean(s_us), 1),
        "p95_us": round(s_us[min(n - 1, int(0.95 * (n - 1)))], 1),
        "min_us": round(s_us[0], 1),
        "max_us": round(s_us[-1], 1),
    }


# ---------------------------------------------------------------------------
# 1. Raw Pipe vs torch.mp.Queue (CPU & CUDA)
# ---------------------------------------------------------------------------


def _pipe_echo_worker(rx: Any, tx: Any, is_cuda: bool) -> None:
    while True:
        item = rx.recv()
        if item is None:
            break
        if is_cuda and isinstance(item, torch.Tensor):
            _ = float(item[0].item())
            torch.cuda.synchronize()
        del item
        tx.send(1)
    if is_cuda and torch.cuda.is_available():
        torch.cuda.ipc_collect()


def profile_raw_pipe(nbytes: int, is_cuda: bool, warmup: int = 5, iters: int = 30) -> dict[str, float]:
    ctx = tmp.get_context("spawn")
    r_in, w_in = ctx.Pipe(duplex=False)
    r_out, w_out = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_pipe_echo_worker, args=(r_in, w_out, is_cuda))
    p.start()
    device = "cuda" if is_cuda else "cpu"
    t = torch.ones(nbytes // 4, dtype=torch.float32, device=device)
    if is_cuda:
        torch.cuda.synchronize()
    lats: list[float] = []
    for i in range(warmup + iters):
        t0 = time.perf_counter()
        w_in.send(t)
        _ = r_out.recv()
        dt = time.perf_counter() - t0
        if i >= warmup:
            lats.append(dt)
    w_in.send(None)
    p.join(timeout=10)
    return _us(lats)


# ---------------------------------------------------------------------------
# 2. Parallelazy Topic-to-Topic Ping-Pong vs Topic + Env Ack
# ---------------------------------------------------------------------------


class _ProfTopicEcho(Plugin):
    def on_start(self) -> None:
        self.topic_subscribe("prof.req", self.on_req)
        self.env_set("prof.echo.ready", True)

    def on_req(self, payload: Any) -> None:
        if isinstance(payload, dict) and "event" in payload:
            tensor = payload["tensor"]
            ev = payload["event"]
            try:
                ev.wait()
                _ = float(tensor[0].item())
                torch.cuda.synchronize()
            finally:
                ev.clear()
            self.topic_publish("prof.rep", 1)
            return
        if isinstance(payload, torch.Tensor) and payload.is_cuda:
            _ = float(payload[0].item())
            torch.cuda.synchronize()
        self.topic_publish("prof.rep", 1)

    def main(self) -> None:
        pass


class _ProfEnvAckEcho(Plugin):
    def on_start(self) -> None:
        self._cnt = 0
        self.topic_subscribe("prof.envreq", self.on_req)
        self.env_set("prof.envack.ready", True)

    def on_req(self, payload: Any) -> None:
        if isinstance(payload, torch.Tensor) and payload.is_cuda:
            _ = float(payload[0].item())
            torch.cuda.synchronize()
        self._cnt += 1
        self.env_set("prof.ack", self._cnt, wait=bool(self.options.get("wait_ack", True)))

    def main(self) -> None:
        pass


class _ProfDriver(Plugin):
    def on_start(self) -> None:
        self._rep_ev = threading.Event()
        self._ack_ev = threading.Event()
        self._target = 0
        self.topic_subscribe("prof.rep", self._on_rep)
        self.env_subscribe("prof.ack", self._on_ack)

    def _on_rep(self, _val: Any) -> None:
        self._rep_ev.set()

    def _on_ack(self, val: Any) -> None:
        if isinstance(val, int) and val >= self._target:
            self._ack_ev.set()

    def bench_topic_pingpong(
        self, nbytes: int, is_cuda: bool, warmup: int, iters: int, use_event_pool: bool = False
    ) -> dict[str, Any]:
        device = "cuda" if is_cuda else "cpu"
        t = torch.ones(nbytes // 4, dtype=torch.float32, device=device)
        if is_cuda:
            torch.cuda.synchronize()
        pool = KeyedIpcEventPool(size=8) if (use_event_pool and is_cuda) else None
        stream = torch.cuda.Stream() if pool is not None else None
        pub_times: list[float] = []
        rtt_times: list[float] = []
        try:
            for i in range(warmup + iters):
                self._rep_ev.clear()
                t0 = time.perf_counter()
                if pool is not None and stream is not None:
                    with torch.cuda.stream(stream):
                        ev = pool.record("k", t, stream=stream)
                    self.topic_publish("prof.req", {"tensor": t, "event": ev})
                else:
                    self.topic_publish("prof.req", t)
                t_pub = time.perf_counter() - t0
                assert self._rep_ev.wait(timeout=15.0)
                dt = time.perf_counter() - t0
                if i >= warmup:
                    pub_times.append(t_pub)
                    rtt_times.append(dt)
        finally:
            if pool is not None:
                pool.drain(timeout=10.0, synchronize=True)
        return {"rtt": _us(rtt_times), "publish_call": _us(pub_times)}

    def bench_env_ack_pingpong(self, nbytes: int, is_cuda: bool, warmup: int, iters: int) -> dict[str, Any]:
        device = "cuda" if is_cuda else "cpu"
        t = torch.ones(nbytes // 4, dtype=torch.float32, device=device)
        if is_cuda:
            torch.cuda.synchronize()
        rtt_times: list[float] = []
        for i in range(warmup + iters):
            self._target += 1
            self._ack_ev.clear()
            t0 = time.perf_counter()
            self.topic_publish("prof.envreq", t)
            assert self._ack_ev.wait(timeout=15.0)
            dt = time.perf_counter() - t0
            if i >= warmup:
                rtt_times.append(dt)
        return {"rtt": _us(rtt_times)}

    def bench_sanitize_micro(self, nbytes: int, is_cuda: bool, iters: int = 30) -> dict[str, Any]:
        device = "cuda" if is_cuda else "cpu"
        t = torch.ones(nbytes // 4, dtype=torch.float32, device=device)
        if is_cuda:
            torch.cuda.synchronize()
        # Warmup
        for _ in range(5):
            sanitize_for_ipc_with_info(t)
        san_times: list[float] = []
        probe_times: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            sanitize_for_ipc_with_info(t)
            san_times.append(time.perf_counter() - t0)
            t1 = time.perf_counter()
            _is_ipc_received(t)
            probe_times.append(time.perf_counter() - t1)
        return {"sanitize_for_ipc_with_info": _us(san_times), "_is_ipc_received": _us(probe_times)}

    def main(self) -> None:
        pass


# ---------------------------------------------------------------------------
# 3. B2 CUDA Fan-Out Detailed Breakdown
# ---------------------------------------------------------------------------


class _ProfB2Sub(Plugin):
    def on_start(self) -> None:
        self._recv_timestamps: list[float] = []
        self._item_sync_times: list[float] = []
        self._env_set_times: list[float] = []
        self._count = 0
        self.topic_subscribe("prof.b2", self.on_msg)
        self.env_set(f"prof.b2.ready.{self.plugin_id}", True)

    def on_msg(self, payload: Any) -> None:
        t_enter = time.perf_counter()
        self._recv_timestamps.append(t_enter)
        if isinstance(payload, torch.Tensor) and payload.is_cuda:
            _ = float(payload[0].item())
            torch.cuda.synchronize()
        t_after_sync = time.perf_counter()
        self._item_sync_times.append(t_after_sync - t_enter)
        self._count += 1
        if self.options.get("use_env_set", True):
            self.env_set(f"prof.b2.cnt.{self.plugin_id}", self._count, wait=False)
        t_after_env = time.perf_counter()
        self._env_set_times.append(t_after_env - t_after_sync)
        if self._count == int(self.options.get("n_msgs", 20)):
            self.topic_publish(f"prof.b2.done.{self.plugin_id}", self.plugin_id)

    def get_timings(self) -> dict[str, Any]:
        span_ms = (
            (self._recv_timestamps[-1] - self._recv_timestamps[0]) * 1000.0
            if len(self._recv_timestamps) >= 2
            else 0.0
        )
        inter_arrival = [
            self._recv_timestamps[i] - self._recv_timestamps[i - 1]
            for i in range(1, len(self._recv_timestamps))
        ]
        return {
            "count": self._count,
            "first_to_last_recv_ms": round(span_ms, 2),
            "inter_arrival": _us(inter_arrival) if inter_arrival else {},
            "item_sync": _us(self._item_sync_times),
            "env_set_call": _us(self._env_set_times),
        }

    def main(self) -> None:
        pass


class _ProfB2Pub(Plugin):
    def on_start(self) -> None:
        self._done_subs: set[str] = set()
        self._all_done = threading.Event()
        self._expected_subs = int(self.options.get("n_subs", 1))
        for i in range(self._expected_subs):
            self.topic_subscribe(f"prof.b2.done.pb2-sub-{i}", self._on_done)

    def _on_done(self, sub_id: str) -> None:
        self._done_subs.add(sub_id)
        if len(self._done_subs) >= self._expected_subs:
            self._all_done.set()

    def run_burst(self, nbytes: int, is_cuda: bool, n_msgs: int, fresh_tensor: bool = False) -> dict[str, Any]:
        device = "cuda" if is_cuda else "cpu"
        base = torch.ones(nbytes // 4, dtype=torch.float32, device=device)
        if is_cuda:
            torch.cuda.synchronize()
        pub_per_msg: list[float] = []
        t0 = time.perf_counter()
        for _ in range(n_msgs):
            t = torch.ones(nbytes // 4, dtype=torch.float32, device=device) if fresh_tensor else base
            ts = time.perf_counter()
            self.topic_publish("prof.b2", t)
            pub_per_msg.append(time.perf_counter() - ts)
        t_pub_done = time.perf_counter() - t0
        assert self._all_done.wait(timeout=30.0)
        t_all_done = time.perf_counter() - t0
        return {
            "publish_total_ms": round(t_pub_done * 1000.0, 2),
            "end_to_end_ms": round(t_all_done * 1000.0, 2),
            "per_msg_publish": _us(pub_per_msg),
        }

    def main(self) -> None:
        pass


def profile_b2_cuda(n_subs: int, n_msgs: int = 20, use_env_set: bool = True, fresh_tensor: bool = False) -> dict[str, Any]:
    with PluginManager(write_logs=False, display_logs=False) as mgr:
        subs = [
            _ProfB2Sub.Descriptor(
                version="1.0.0",
                author="prof",
                name=f"pb2-sub-{i}",
                options={"n_msgs": n_msgs, "use_env_set": use_env_set},
            )
            for i in range(n_subs)
        ]
        pub = _ProfB2Pub.Descriptor(
            version="1.0.0", author="prof", name="pb2-pub", options={"n_subs": n_subs}
        )
        mgr.load_plugins(subs + [pub])
        mgr.start_plugins([d.name for d in subs] + [pub.name])
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if all(mgr.env_get(f"prof.b2.ready.{d.name}", False) for d in subs):
                break
            time.sleep(0.01)
        pub_stats = mgr.plugin_call(pub.name, "run_burst", 1024 * 1024, True, n_msgs, fresh_tensor, timeout=60.0)
        sub_stats = [mgr.plugin_call(d.name, "get_timings", timeout=15.0) for d in subs]
        return {"publisher": pub_stats, "sub_0": sub_stats[0]}


def main() -> None:
    tmp.set_start_method("spawn", force=True)
    results: dict[str, Any] = {}
    size = 1024 * 1024  # 1 MB

    print("[1/4] Profiling raw mp.Pipe (CPU & CUDA, 1 MB)...")
    results["raw_pipe_cpu_1mb"] = profile_raw_pipe(size, is_cuda=False)
    if torch.cuda.is_available():
        results["raw_pipe_cuda_1mb"] = profile_raw_pipe(size, is_cuda=True)

    print("[2/4] Profiling parallelazy topic-to-topic vs topic+env_set ack (1 MB)...")
    with PluginManager(write_logs=False, display_logs=False) as mgr:
        echo = _ProfTopicEcho.Descriptor(version="1.0.0", author="prof", name="prof-echo")
        env_ack_sync = _ProfEnvAckEcho.Descriptor(
            version="1.0.0", author="prof", name="prof-env-sync", options={"wait_ack": True}
        )
        drv = _ProfDriver.Descriptor(version="1.0.0", author="prof", name="prof-drv")
        mgr.load_plugins([echo, env_ack_sync, drv])
        mgr.start_plugins([echo.name, env_ack_sync.name, drv.name])
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if mgr.env_get("prof.echo.ready", False) and mgr.env_get("prof.envack.ready", False):
                break
            time.sleep(0.01)

        results["pz_topic_to_topic_cpu_1mb"] = mgr.plugin_call(drv.name, "bench_topic_pingpong", size, False, 5, 30, False)
        results["pz_topic_env_ack_cpu_1mb"] = mgr.plugin_call(drv.name, "bench_env_ack_pingpong", size, False, 5, 30)
        results["sanitize_cpu_1mb"] = mgr.plugin_call(drv.name, "bench_sanitize_micro", size, False, 30)

        if torch.cuda.is_available():
            results["pz_topic_to_topic_cuda_1mb"] = mgr.plugin_call(drv.name, "bench_topic_pingpong", size, True, 5, 30, False)
            results["pz_topic_env_ack_cuda_1mb"] = mgr.plugin_call(drv.name, "bench_env_ack_pingpong", size, True, 5, 30)
            results["pz_ipc_event_pool_topic_cuda_1mb"] = mgr.plugin_call(drv.name, "bench_topic_pingpong", size, True, 5, 30, True)
            results["sanitize_cuda_1mb"] = mgr.plugin_call(drv.name, "bench_sanitize_micro", size, True, 30)

    if torch.cuda.is_available():
        print("[3/4] Profiling B2 CUDA fan-out (1 sub vs 4 subs, with & without env_set)...")
        results["b2_cuda_1sub_with_env"] = profile_b2_cuda(1, n_msgs=20, use_env_set=True, fresh_tensor=False)
        results["b2_cuda_1sub_no_env"] = profile_b2_cuda(1, n_msgs=20, use_env_set=False, fresh_tensor=False)
        results["b2_cuda_4sub_no_env"] = profile_b2_cuda(4, n_msgs=20, use_env_set=False, fresh_tensor=False)

    print("[4/4] Done.\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
