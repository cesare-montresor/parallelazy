# Design Proposal: Always-On Shared-Memory Topic Counters for Cross-Platform Monitoring & Flow Control

**Target Version:** `parallelazy 0.4.0+` (future)  
**Status:** Deferred design proposal *(not scheduled for `0.3.x` — current gain does not justify protocol/lifecycle complexity yet)*  
**Related Modules:** `plugin_transport.py`, `plugin_data.py`, `plugin_worker.py`, `plugin_manager.py`, `plugin_monitor.py`

---

## 1. Motivation & Problem Statement

`PipelineMonitor` currently measures topic queue backlogs on Linux via `ioctl(fd, FIONREAD)` on the pipe write-end (`plugin_monitor.py`). This has three structural limitations:

1. **No message count:** Even though `multiprocessing.connection.Connection` frames each message with a 4-byte length prefix, the OS pipe buffer is a raw byte stream. Neither `FIONREAD` nor any POSIX pipe/socket `ioctl` exposes the number of queued messages.
2. **Misleading for CUDA/PyTorch tensors:** A 64 MB CUDA tensor (or CPU shared-memory tensor) puts only ~200–400 bytes of IPC handle metadata onto the pipe. `FIONREAD` reports a tiny byte backlog even when dozens of large GPU tensors are queued and holding VRAM.
3. **Linux-only:** `FIONREAD` is unavailable on Windows and behaves inconsistently across non-Linux platforms.

### Why Always-On Counters?
A single `int64` increment in a mapped `memoryview` costs **~50 ns** (~0.02–0.05% of a 100–250 µs IPC hop—below benchmark noise). Keeping counters always-on eliminates mid-run attach calibration bugs (pre-existing queued messages causing negative `sent - recv` drift) and turns the counter slab into a first-class primitive for future features:
- **Zero-lag mid-run `enable_monitoring()`** (instant, exact `pending_msgs`, `publish_hz`, `consume_hz`).
- **True cross-platform monitoring** (Linux, macOS, Windows), allowing `FIONREAD` to be dropped or demoted to an optional Linux-only detail.
- **Future flow control:** Publisher-side `max_inflight` backpressure, drop-oldest/drop-newest QoS, publisher Hz rate-limiting, and slow-consumer stall detection—all in ~20 ns without RPC round-trips.

---

## 2. Memory Layout & False-Sharing Prevention

Each `(topic, subscriber)` edge has **strictly one publisher** (enforced by `parallelazy`'s single-publisher topic invariant) and **strictly one subscriber listener thread** (`_topic_listener`). That makes each counter **single-writer, lock-free**:

- `sent_count` — written *only* by the publisher after `subscriber.queue.put(...)` succeeds.
- `recv_count` — written *only* by the subscriber's `_topic_listener` after `registered.queue.get()` returns.
- `last_recv_ns` *(optional)* — monotonic nanosecond timestamp written *only* by the subscriber for stall/age detection.

### Cache-Line Separation (Critical)
Do **not** place `sent_count` and `recv_count` adjacent in memory (e.g., `[sent_0, recv_0]`), because the publisher and subscriber run on different CPU cores and adjacent 8-byte words share a 64-byte CPU cache line (causing MESI cache-line bouncing under high-rate fan-out).

Likewise, packing `sent_counts[0..255]` contiguously puts different publishers' slots on the same 64-byte cache line (inter-worker false sharing), and the same applies to `recv_counts[0..255]` across different subscribers. To eliminate **both** publisher↔subscriber and inter-worker false sharing, pad each slot to a full 64-byte cache line (`stride = 8` `int64`s):

```
32 KB SharedMemory slab (N = 256 slots, 64 B per sent slot + 64 B per recv slot):
  Offset 0     .. 16383 : sent_region[0..255]  (each slot at byte offset i * 64)
  Offset 16384 .. 32767 : recv_region[0..255]  (each slot at byte offset 16384 + i * 64;
                                                leaves room for last_recv_ns in the same cache line)
```

- Every writer (publisher or subscriber, on any slot) owns an exclusive 64-byte cache line.
- If `N > 256` concurrent subscriptions are needed, a small `TopicCounterPool` allocates additional slabs on demand (each slot identified by `(shm_name, slot_idx)`).

---

## 3. Ownership & Lifecycle Across `spawn`

Reuse the exact untracked shared-memory pattern already implemented in `plugin_transport.py` (`_open_consumer_shm_untracked` / `_UntrackedPosixSharedMemory` + `_CONSUMER_SHM_CACHE`):

1. **Owner (`PluginManager`):**
   - Creates the `TopicCounterSlab` lazily on first `topic_subscribe` (or at `PluginManager.__init__`).
   - Owns `shm.close()` + `shm.unlink()` in `PluginManager.close()` (and `weakref.finalize` / `atexit` backup).
   - Allocates a free `slot_idx` when handling `_respond_topic_subscribe()`, zeros `sent_counts[slot_idx] = 0` and `recv_counts[slot_idx] = 0`, attaches `counter_ref = (shm_name, slot_idx)` to `Subscriber` **before** `forward_rpc.forward(req)` (so the publisher receives it in the same RPC), and returns `counter_ref` to the subscribing worker (while `PluginWorker.topic_subscribe()` continues returning a plain `bool` to callers).
   - Reclaims `slot_idx` into a **FIFO `deque` free-list** on `_respond_topic_unsubscribe()` (**only after** `forward_rpc.forward(req)` completes, so no stale publisher snapshot can increment a recycled slot) and on `_cleanup_plugin_registrations()`.
   - When `PluginManager.topic_publish()` publishes directly from the host process, bind `subscriber._counter` directly to the manager's own slab view rather than opening via `_CONSUMER_SHM_CACHE` (avoids holding an extra mapping in the process-global cache across sequential `PluginManager` instances in tests).
2. **Workers (Publisher & Subscriber):**
   - Open `shm_name` via `_open_consumer_shm_untracked(shm_name)` and cache `(shm, int64_view)` in the existing `_CONSUMER_SHM_CACHE` (never registering with `resource_tracker`, so worker exit never unlinks the manager's slab).
   - Hold a lightweight `TopicCounterHandle(view, slot_idx, n_slots)`:
     - Publisher calls `counter.inc_sent()` → `view[slot_idx] += 1`.
     - Subscriber calls `counter.inc_recv()` → `view[n_slots + slot_idx] += 1`.
3. **Windows note:**
   - On Windows, `SharedMemory` lives as long as at least one process holds an open handle. Since `PluginManager` holds the slab open for the entire manager lifetime, both spawned workers can open `SharedMemory(name=shm_name, create=False)` cleanly.

---

## 4. Module-by-Module Touchpoints

### A. `parallelazy/plugin_transport.py`
Add two small primitives next to `_UntrackedPosixSharedMemory`:
- `TopicCounterSlab(capacity: int = 256)`:
  - Allocates `SharedMemory(create=True, size=capacity * 16)` (two `int64` arrays of length `capacity`).
  - `allocate() -> tuple[str, int]` (returns `(shm_name, slot_idx)` and resets both counters to `0`).
  - `release(slot_idx: int) -> None` (returns slot to free-list).
  - `read(slot_idx: int) -> tuple[int, int]` (returns `(sent, recv)`).
  - `close() -> None` (releases view, closes, and unlinks).
- `TopicCounterRef(shm_name: str, slot_idx: int, capacity: int)` (picklable dataclass/namedtuple) with a cached `.open()` returning a lightweight `TopicCounterView` with `inc_sent()`, `inc_recv()`, `pending()` (`max(0, sent - recv)`).

In `_deliver_to_subscribers()`:
- Right after `subscriber.queue.put(item)` / `send_bytes(payload_bytes)` succeeds, if `subscriber._counter is not None`: `subscriber._counter.inc_sent()`.

### B. `parallelazy/plugin_data.py`
- Add `counter_ref: TopicCounterRef | None = None` to `Subscriber` (and `Subscription`).
- Lazily resolve `Subscriber._counter` when `Subscriber.queue` is initialized in the publisher worker.

### C. `parallelazy/plugin_manager.py`
- Own `self._topic_counters = TopicCounterSlab(capacity=256)`.
- In `_respond_topic_subscribe()`: allocate `(shm_name, slot_idx)`, attach `counter_ref` to the `Subscriber` stored in `_topic_subscribers[topic][plugin_id]`, and return `counter_ref` in the subscribe response so the subscribing worker attaches it to its local `Subscription`.
- In `_respond_topic_unsubscribe()` & `_cleanup_plugin_registrations()`: release `slot_idx`.
- In `unload_all_plugins()` / `close()`: call `self._topic_counters.close()`.

### D. `parallelazy/plugin_worker.py`
- In `topic_subscribe()`: receive `counter_ref` from the subscribe response and bind `subscription._counter = counter_ref.open()`.
- In `_topic_listener()`: immediately after `data = registered.queue.get()` (and before invoking callback, skipping `_TopicShutdownSentinel`), call `registered._counter.inc_recv()`.

### E. `parallelazy/plugin_monitor.py`
Extend `TopicMetric` (backwards-compatible with defaults):
```python
@dataclass(frozen=True)
class TopicMetric:
    topic: str
    publisher: str | None
    subscriber: str
    pending_bytes: int | None
    trend: str | None
    probe_available: bool
    probe_reason: str | None = None
    # New cross-platform fields:
    pending_messages: int | None = None
    sent_total: int | None = None
    recv_total: int | None = None
    publish_hz: float | None = None
    consume_hz: float | None = None
```
- In `PipelineMonitor._sample_topics()`:
  - Read `(sent, recv)` from `manager._topic_counters.read(slot_idx)` (zero syscalls, works on all OSes).
  - Compute `pending_messages = max(0, sent - recv)`.
  - Compute `publish_hz = (sent - prev_sent) / dt` and `consume_hz = (recv - prev_recv) / dt`.
  - Trend (`"growing"`, `"shrinking"`, `"steady"`) can be derived directly from `pending_messages` (cross-platform!) rather than only `pending_bytes`, matching the existing `plugin_monitor.py` vocabulary.
  - **Decision on `FIONREAD`:** Retain `FIONREAD` (`pending_bytes`) as an optional Linux bonus alongside cross-platform `pending_messages` / `publish_hz` / `consume_hz` for `0.3.x` compatibility, or remove in a future major bump.

---

## 5. Concurrency & Edge Cases

1. **Read tearing / memory ordering:**
   - Aligned 64-bit integer reads/writes on 64-bit x86-64 and ARM64 are atomic. Because `sent` and `recv` are read sequentially by the monitor (non-atomic snapshot across two variables), `recv` can momentarily appear 1 greater than `sent` if a message is sent and received between the two loads. Clamping `pending = max(0, sent - recv)` handles this cleanly.
   - Reading `recv` *before* `sent` (`r = recv[i]; s = sent[i]`) avoids undercounting (worst case overcounts by 1 during an in-flight transition rather than clamping to 0).
2. **Dead / evicted subscribers:**
   - When `_deliver_to_subscribers()` evicts a dead subscriber, it stops incrementing `sent_count`; manager cleanup releases the slot.
3. **Multi-thread publishers & manager publishing directly (`PluginManager.topic_publish()`):**
   - Single-publisher ownership is per-*plugin*, not per-*thread*. Updating `sent_count` under `QueueSend._lock` (which `put()` / `send_bytes()` already acquires) keeps increments thread-safe even on free-threaded Python builds.
   - Manager publishing directly uses the manager's own slab view (never `_CONSUMER_SHM_CACHE`) so `PluginManager.close()` releases all host handles immediately.
4. **Resubscribing to the same topic:**
   - Old `Subscription` is closed and its slot released after publisher confirmation; new `Subscription` receives a fresh zeroed slot from the FIFO `deque` free-list.

---

## 6. Future Capabilities Unlocked

Once `TopicCounterView` is on every `(topic, subscriber)` edge, these features require no protocol changes:
- **Publisher-side backpressure / bounded queues:** `topic_publish(topic, data, max_pending=8, on_full="drop" | "block")` checks `subscriber._counter.pending()` locally in ~20 ns before pickling/sending.
- **Publisher Hz throttling / pacing:** Compare `publish_hz` vs. `consume_hz` (or `pending_messages`) to dynamically pace producers to match slow GPU consumers.
- **Active health / watchdog supervision:** Trigger alerts or automatic plugin restart when `pending_messages > threshold` and `consume_hz == 0` for $T$ seconds.

---

## 7. Verification Plan

1. **Unit tests (`tests/test_plugin_monitoring.py`):**
   - Verify exact `pending_messages`, `sent_total`, `recv_total`, `publish_hz`, `consume_hz` with blocked vs. active subscribers.
   - Verify mid-run `enable_monitoring()` immediately reports accurate backlog without warmup or negative drift.
   - Verify slot reuse on `topic_unsubscribe()` / `topic_subscribe()` and clean `shm.unlink()` on `PluginManager.close()` (no `resource_tracker` leaked-shm warnings).
2. **Performance regression check (`benchmarks/profile_bottlenecks.py`):**
   - Confirm CPU & CUDA `topic ↔ topic` RTT delta is within noise (< 1–2 µs).
