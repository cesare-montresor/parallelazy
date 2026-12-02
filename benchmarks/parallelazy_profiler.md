# `parallelazy` Performance & Bottleneck Analysis Report

**Date:** 2026-12-01  
**Target Library:** `parallelazy 0.2.8` (`/home/cesare/Projects/parallelazy/parallelazy/`)  
**Testbed:** AMD Ryzen 9 7945HX (32 threads), NVIDIA RTX 4070 Laptop GPU (8 GB, CUDA 13.2), Python 3.12.12, PyTorch 2.15.0+cu132  
**Profiler:** `parallelazy-paper/benchmarks/profile_bottlenecks.py` (30 measured iterations after 5 warmup iterations at 1 MB payloads)

> **Scope:** Read-only root-cause analysis of `parallelazy` hot paths and benchmark findings. No edits were made to the `parallelazy` repository; all actionable recommendations below reference exact files and line numbers in `parallelazy` for future implementation.

---

## 1. Executive Summary

Initial `--quick` benchmark runs raised three major red flags:
1. **B1a (CPU transfer):** `parallelazy_topic` took `0.70–0.81 ms` vs. `0.40–0.46 ms` for `torch.mp.Queue` (~1.8× slower), despite `parallelazy` using simpler `mp.Pipe(duplex=False)` connections.
2. **B1b (`KeyedIpcEventPool`):** Took `~1.00 ms` vs. `0.48 ms` for plain `parallelazy_topic` (~2× slower).
3. **B2 (CUDA fan-out):** Averaged `14.0–25.0 ms/msg` (`279–499 ms` for 20 × 1 MB messages), ~20× slower than CPU fan-out.

Micro-profiling isolated **both** benchmark-harness artifacts **and** genuine `parallelazy` library bottlenecks:

| Path (1 MB Tensor Round-Trip) | Median Latency | vs. Raw `mp.Pipe` | Primary Cause |
| :--- | ---: | ---: | :--- |
| Raw `mp.Pipe` (CPU) | **335.4 µs** | baseline | Direct `Connection.send` / `recv` (2 hops) |
| `torch.mp.Queue` (CPU, from B1) | **463.6 µs** | +128 µs | Feeder thread + `SimpleQueue` locks |
| `parallelazy` **topic ↔ topic** (CPU) | **453.0 µs** | +118 µs | **Faster than `torch.mp.Queue`**, ~59 µs/hop wrapper overhead |
| `parallelazy` topic + `env_set` ack (CPU) | **703.5 µs** | +368 µs | **+250 µs** from Manager-routed `env_set` control plane |
| Raw `mp.Pipe` (CUDA) | **407.8 µs** | baseline | Direct `Connection.send` / `recv` + `torch.cuda.synchronize()` |
| `torch.mp.Queue` (CUDA, from B1) | **488.0 µs** | +80 µs | Feeder thread + CUDA IPC handle passing |
| `parallelazy` **topic ↔ topic** (CUDA) | **296.8 µs** | **-111 µs** | **Faster than both `raw_pipe` and `torch.mp.Queue`** |
| `parallelazy` topic + `env_set` ack (CUDA) | **558.6 µs** | +151 µs | **+262 µs** from Manager-routed `env_set` control plane |
| `parallelazy` `KeyedIpcEventPool` (topic ↔ topic, CUDA) | **841.2 µs** | +433 µs | **+544 µs** over plain topic (pickling 2 CUDA IPC events + shm tensor per msg) |

**Key takeaway:** `parallelazy`'s direct pipe-backed topic data plane is **already competitive with or faster than `torch.mp.Queue`** (`453 µs` CPU, `297 µs` CUDA). Most of the apparent slowdown in B1 and B2 came from:
1. Using `env_set()` (which routes through the Manager RPC control plane) as the return ACK in B1 (+250–262 µs).
2. Measuring **cold CUDA context creation** (~135 ms per subscriber on message #1) inside the B2 fan-out timer (steady-state 20-msg CUDA fan-out across 4 subscribers actually takes **5.72 ms total = 0.286 ms/msg**, not 25 ms/msg).

However, profiling also exposed **six real library-level inefficiencies** in `parallelazy` that are straightforward to optimize.

---

## 2. Detailed Root-Cause Findings

### Finding 1: Per-Message Overhead in Direct Topic Data Plane (~59 µs/hop on CPU)

Even on pure `topic ↔ topic` CPU transfers (`453.0 µs` vs. `335.4 µs` for raw `mp.Pipe`), `parallelazy` adds **~118 µs per round-trip (~59 µs per hop)**.

**Code-level causes:**
- **Publisher (`plugin_worker.py:1188-1201`):** Every `topic_publish()` acquires `_topic_subscribers_lock` twice (once inside `topic_announce()` at line 1150, once at line 1194 to copy `list(subscribers.items())`), plus `QueueSend._lock` (`plugin_data.py:198`).
- **Subscriber (`plugin_worker.py:1344-1383`):** Every iteration of `_topic_listener()` executes:
  1. `with self._topic_subscribers_lock:` dict lookup to check if subscription is still registered (line 1344).
  2. `recv_conn.poll(0)` syscall (line 1352) followed by `selector.select()` syscall (line 1353) followed by `registered.queue.get()` (`_conn.recv()`, line 1357).
  3. `_invoke_callback()` (lines 1299-1309) acquires `self._lifecycle` (`threading.Condition`) **twice** per message and calls `self._lifecycle.notify_all()` on **every single message**, even when no shutdown is in progress.

**Recommendation:**
- Replace the per-message `self._lifecycle.notify_all()` in `_invoke_callback()` with a fast-path check: only call `notify_all()` when `self._stop_requested.is_set()` and `self._active_callbacks == 0`.
- Cache `topic_published` membership with a lock-free set check (or snapshot tuple of subscribers updated only on subscribe/unsubscribe) so `topic_publish()` avoids two RLock acquisitions + `list()` allocation per message.
- Avoid the redundant `self._topic_subscribers_lock` lookup on every loop iteration in `_topic_listener()`; `registered._stopped` (boolean flag) is already set on unsubscribe/shutdown and wakes the selector via `_wakeup_w`.

---

### Finding 2: RPC Control-Plane & `env_set` Latency (+250–262 µs)

A single `env_set()` → `env_subscribe` notification round-trip adds **250.5 µs (CPU)** to **261.8 µs (CUDA)** over direct topic delivery.

**Code-level causes:**
1. **Fresh `DefaultSelector` allocated per RPC message (`plugin_rpc.py:316`):**
   ```python
   ready = wait([self.channel._receive._conn, shutdown_recv._conn])
   ```
   Unlike `_topic_listener()` (which already uses a persistent `selectors.DefaultSelector` and a `poll(0)` fast path), `PluginCoreRPC._channel_listener()` calls `multiprocessing.connection.wait()` on **every message**, executing `epoll_create1` + 2× `epoll_ctl` + `epoll_wait` + `close` on both Manager and Worker for every RPC frame.
2. **Four thread handoffs per `env_set()`:**
   Worker A → Manager `_channel_listener` → Manager `_executor` (`ThreadPoolExecutor`) → Manager `_env_update_queue` (`queue.Queue`) → Manager `_dispatch_environment_updates` thread → Worker B `_channel_listener` → Worker B `_env_executor` (`ThreadPoolExecutor`) → `_invoke_callback` (2 Condition lock acquires).

**Recommendation:**
- Replace `multiprocessing.connection.wait(...)` in `PluginCoreRPC._channel_listener()` (`plugin_rpc.py:316`) with a persistent `selectors.DefaultSelector` + `recv_conn.poll(0)` fast path (matching `_topic_listener()`).
- In `PluginManager.env_set()` / `_respond_env_set()`, consider dispatching `ENV_UPDATE` notifications directly when no ordering conflict exists, or at minimum eliminating the extra `ThreadPoolExecutor` hop for trivial `ENV_SET`/`ENV_GET` handlers.

---

### Finding 3: Double `reduce_tensor()` Call on Every CUDA Tensor Publish (+10.7 µs per tensor)

**Measured cost (`profile_bottlenecks.py`):**
- `sanitize_for_ipc_with_info(cpu_tensor)`: **2.4 µs**
- `sanitize_for_ipc_with_info(cuda_tensor)`: **10.7 µs** (entirely inside `_is_ipc_received`: **10.7 µs**)

**Code-level cause (`plugin_transport.py:50-52`):**
```python
def _is_ipc_received(t: torch.Tensor) -> bool:
    ...
    try:
        reduce_tensor(t)
        return False
    except RuntimeError as e:
        ...
```
On **every** CUDA tensor published via `topic_publish()`, `env_set()`, or RPC `respond()`, `_is_ipc_received()` calls PyTorch's `reduce_tensor(t)` **solely to see if it raises `RuntimeError`**, discards the resulting IPC handle tuple, and then `subscriber.queue.put(data)` calls `ForkingPickler` which invokes `reduce_tensor(t)` a **second time** (and $N$ more times in 1-to-$N$ fan-out!). For a dict or `nn.Module` with $K$ CUDA tensors, this wastes $K \times 10.7\text{ µs}$ (e.g., >1 ms for a 100-parameter module).

**Recommendation:**
- Mark tensors received on the subscriber side (or wrap a custom `ForkingPickler` subclass that catches `"received from another process"` *during* actual pickling and clones lazily on the exception path) so locally owned CUDA tensors pay **zero** probe overhead and call `reduce_tensor(t)` only once.
- For `nn.Module`, note that checking a single parameter or caching `_ipc_received` on receipt avoids probing all parameters on every forward.

---

### Finding 4: `IpcEventCuda` / `KeyedIpcEventPool` Per-Message Pickle Overhead (+544 µs RTT)

**Measured cost (`profile_bottlenecks.py`, 1 MB CUDA topic ↔ topic):**
- Plain CUDA tensor: `publish_call = 68.9 µs`, `RTT = 296.8 µs`
- `KeyedIpcEventPool` (`{"tensor": t, "event": ev}`): `publish_call = 231.5 µs` (+162.6 µs), `RTT = 841.2 µs` (+544.4 µs)

**Code-level causes (`plugin_transport.py:288-352`):**
1. Every message pickles a fresh `IpcEventCuda` dataclass containing **two** `cuda.Event(interprocess=True)` objects (`ready`, `release`) **and** a shared-memory CPU tensor (`_ack_seq`). Pickling and unpickling two CUDA IPC events triggers `cudaIpcGetEventHandle` / `cudaIpcOpenEventHandle` twice per message on every hop, plus `ForkingPickler` shm FD-passing for `_ack_seq`.
2. `KeyedIpcEventPool.record()` calls `self.collect_cleared()` on every publish (`plugin_transport.py:484`), iterating over `_inflight` and calling `ev.is_cleared()` (`ack_seq[0].item()` + `release.query()`).
3. In synchronous ping-pong (B1b), the consumer also calls `event.wait()` (`ready.synchronize()`) and `event.clear()` (`release.record()`), paying full synchronization latency without any pipelined overlap.

**Recommendation:**
- **Slot-handle registration / caching:** Because `IpcEventPoolManaged` uses a fixed pool of `size` preallocated slots (default 4–8), the consumer opens the exact same `(produced_event, consumed_event, ack_seq)` handles repeatedly. Exchanging the pool's event handles **once** per `(producer, consumer, key)` and sending only an integer `(slot_idx, seq)` per message would eliminate ~150–400 µs of CUDA IPC event handle serialization/deserialization per frame.
- **Benchmarking note:** Even with the current design, `KeyedIpcEventPool` should be evaluated in an **asynchronous pipelined producer-consumer** loop (overlapping GPU compute with IPC transfer) rather than synchronous ping-pong.

---

### Finding 5: B2 CUDA Fan-Out "Slowness" Was Cold CUDA Init, Plus Minor Fan-Out Details

**Measured cost (`profile_bottlenecks.py`, 20 × 1 MB CUDA messages):**
- `publish_total_ms` (all 20 publishes): **4.09 ms** (median **37.4 µs/msg**; message #1 was **3.26 ms** due to lazy `topic_announce` RPC).
- `sub_0.first_to_last_recv_ms` (1 subscriber, no `env_set`): **4.21 ms** (median inter-arrival **117.5 µs/msg**, `item_sync` **33.8 µs/msg**).
- `sub_0.first_to_last_recv_ms` (4 subscribers, no `env_set`): **5.72 ms** (median inter-arrival **150.8 µs/msg** → **~3,500 msgs/s/sub** or **~14,000 aggregate deliveries/s**).
- Total `end_to_end_ms` (1 subscriber): **139.38 ms** → **~135 ms** was spent initializing the subscriber's cold CUDA context when unpickling message #1!

**Two real `parallelazy` notes from B2 profiling:**
1. **Single-publisher topic ownership (`plugin_manager.py:1451`):** When 4 subscribers tried to publish completion signals to a shared `"prof.b2.done"` topic, `parallelazy` raised `ValueError: Topic 'prof.b2.done' is already owned by publisher 'pb2-sub-1'`. This is a deliberate 1-to-$N$ (single-publisher) design invariant, worth stating clearly in the paper.
2. **Fan-out tensor serialization (`plugin_transport.py:249`):** `_deliver_to_subscribers()` pre-serializes `payload_bytes = bytes(ForkingPickler.dumps(data))` only when `not has_tensor`. When `has_tensor` is `True`, each subscriber calls `subscriber.queue.put(data)`, which is actually required for CUDA/shm FD-passing (because FDs/IPC handles cannot be blindly duplicated as raw bytes), so this behavior is correct—just note that `N` subscribers pay `N × reduce_tensor()` calls.

---

### Finding 6: Teardown Latency & CUDA IPC Exit-Order Warning

From B3 (`SUMMARY.md`): `parallelazy` teardown takes **429–564 ms** vs. **300–423 ms** for raw `torch.mp` (+130–140 ms).

**Code-level causes:**
1. `PluginManager.unload_all_plugins()` (`plugin_manager.py:786, 805`) calls `release_cuda_ipc()` (which runs full `gc.collect()` + `cuda.ipc_collect()`) **twice** in the Manager, and each worker also runs `release_cuda_ipc()` in `_finish_stop()` (`plugin_worker.py:358`).
2. `PluginManager.unload_all_plugins()` stops and unloads all plugins in parallel (`stop_all_plugins(parallel=True)` then `unload_plugin` in parallel). When a CUDA producer exits before a consumer finishes `release_cuda_ipc()`, PyTorch emits:
   ```
   [W CudaIPCTypes.cpp:16] Producer process has been terminated before all shared CUDA tensors released.
   ```
   (Observed repeatedly during `profile_bottlenecks.py`.)

**Recommendation:**
- Skip `gc.collect()` inside `release_cuda_ipc()` when `not cuda.is_initialized()` (already gated) and avoid calling it twice in `unload_all_plugins()` when the manager itself never received CUDA tensors.
- In `unload_all_plugins()`, consider waiting for all workers to finish `_finish_stop()` (which runs `release_cuda_ipc()`) **before** any worker process exits (two-phase stop barrier: all workers run `on_stop()` + `release_cuda_ipc()`, then all workers exit), eliminating the `CudaIPCTypes.cpp` producer-terminated-early warning cleanly.

---

## 3. Prioritized Action Plan for `parallelazy`

| Priority | Target File & Location | Change | Expected Impact |
| :---: | :--- | :--- | :--- |
| **P0** | `plugin_rpc.py:316` | Replace `mp.connection.wait()` in `_channel_listener()` with persistent `DefaultSelector` + `poll(0)` fast path | Cuts ~100–150 µs from `env_set` and all RPC round-trips |
| **P0** | `plugin_transport.py:35-56` | Eliminate speculative `reduce_tensor(t)` probe in `_is_ipc_received()` (catch lazily on pickle or mark received tensors) | Saves 10.7 µs per CUDA tensor (scales linearly with tensor count / `nn.Module` size) |
| **P1** | `plugin_worker.py:1299-1309` | Only call `self._lifecycle.notify_all()` in `_invoke_callback()` when `_stop_requested` is set and `_active_callbacks == 0` | Reduces per-message lock/condvar overhead on every topic & env callback |
| **P1** | `plugin_worker.py:1188-1201, 1344` | Snapshot subscriber list on topology change; remove per-message RLock lookups in `topic_publish()` and `_topic_listener()` | Trims remaining ~59 µs/hop topic wrapper overhead toward raw `mp.Pipe` |
| **P2** | `plugin_transport.py:288-423` | Cache `IpcEventPoolManaged` CUDA IPC event handles per consumer and send `(slot_idx, seq)` instead of re-pickling 2 CUDA events + shm tensor every frame | Cuts ~150–400 µs from `KeyedIpcEventPool` per-frame latency |
| **P2** | `plugin_manager.py:783-808` | Two-phase shutdown barrier (all workers `release_cuda_ipc()` before any exits) & deduplicate manager `gc.collect()` | Eliminates `CudaIPCTypes.cpp` warning and trims teardown latency |
