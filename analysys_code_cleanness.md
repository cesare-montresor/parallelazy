# Parallelazy Code Cleanliness & Simplification Analysis

> **Methodology**: Senior-engineer audit inspired by the **Ponytail** philosophy (*"the best code is the code you never wrote"* — eliminate over-engineering, dead flexibility, duplicated boilerplate, and reinvented stdlib patterns, while strictly protecting concurrency, lifecycle, and IPC guardrails).
>
> **Scope**: All 13 Python modules in `parallelazy/` (8,338 LOC total, updated through commit `bb5f8ac`). Baseline health: `ruff check parallelazy tests` and `pyright parallelazy` both pass with **0 issues**.

---

## Executive Summary

`parallelazy` is already well-typed, lint-clean, and carefully engineered in its hard parts (`KeyedCoalescingExecutor`, CUDA IPC event pooling, two-phase exit barrier, FIFO env delivery, startup/shutdown ordering). However, organic growth has left **~550–700 lines of removable boilerplate, dead code, duplicated helpers, and over-abstracted plumbing** concentrated in `plugin_rpc.py`, `plugin_worker.py`, `plugin_manager.py`, `plugin_transport.py`, `plugin_data.py`, and `plugin_monitor.py`.

| Module | LOC | Cleanliness | Top Opportunity |
|---|---:|---|---|
| `concurrency.py` | 177 | Excellent | Reference quality — leave as-is |
| `__main__.py` | 78 | Excellent | Clean, minimal CLI |
| `environment_manager.py` | 94 | Good | 2 unused (but documented) methods (`set_all`, `__contains__`) |
| `utils.py` | 109 | Good | Unused `camel_to_snake`, uncompiled regexes (`is_debugpy_attached` now lazy!) |
| `plugin.py` | 467 | Good | Deduplicate `wait_for_env*`, unused `_registry` / `dependencies` |
| `plugin_logging.py` | 484 | Good | Delete 8 redundant forwarding properties on `_TeeTextStream` |
| `plugin_transport.py` | 1,154 | Fair | Extract `_AutoGpuSyncManager`, fix 3 `sync_gpu` edge cases, `nullcontext()` |
| `plugin_data.py` | 657 | Fair | `StrEnum`, `dataclasses.replace`, `asdict`, add `auto_sync_gpu` to `ManagerOptions` |
| `plugin_rpc.py` | 820 | Needs cleanup | Collapse 4-class diamond hierarchy + 18 redundant `try/except` wrappers + 4th retry copy in `notify()` |
| `plugin_monitor.py` | 924 | Needs cleanup | Delete dead `_sample_gpu`, unused `worker_state`/`gpu_utilization_percent` |
| `plugin_manager.py` | 1,577 | Needs cleanup | Unify 4 batch loops, deduplicate auto-GPU pool manager, subscriber cleanup, transitive imports |
| `plugin_worker.py` | 1,621 | Needs cleanup | Unify 5 RPC waits, deduplicate auto-GPU pool manager, remove 18+ test-only `getattr` guards |
| `__init__.py` | 176 | Needs cleanup | 71 exports (mostly internal wire/backend types), stale docstring |

---

## 1. High-Impact Simplifications (Boilerplate & Duplication)

### 1.1 Collapse the 4-Class Diamond Hierarchy & 18 Redundant Wrappers in `plugin_rpc.py`
**Where**: `parallelazy/plugin_rpc.py:522-783` (~260 lines)

- `PluginRPC` inherits from `PluginLifeCycleRPC`, `PluginEnvRPC`, and `PluginTopicRPC`, all of which inherit from `PluginCoreRPC`. **None of the 4 intermediate classes is ever instantiated or subclassed anywhere in the repository** (verified across `parallelazy/`, `tests/`, and `examples/`).
- All 18 convenience methods (`plugin_load` through `topic_list`) repeat the exact same 6-line boilerplate:
  ```python
  try:
      return self.request(RequestPluginStart(plugin_id=plugin_id))
  except Exception as e:
      logger.error(f"Failed to start plugin: {e}")
      return self._failed_request(e)
  ```
- Worse, `self.request()` (lines 253–301) **already** catches all exceptions and returns a failed `PendingRequest`, making 17 of the 18 `try/except` blocks redundant (only `env_set` runs `sanitize_for_ipc_with_info` beforehand; `plugin_status` even has a stray inline `import traceback` on line 608).

**Simplification**:
- Fold the 18 methods directly into `PluginRPC` (if backwards compatibility for the 4 base names is needed, alias them to `PluginRPC` with a deprecation note).
- Replace the repeated `try/except` blocks with direct `return self.request(...)` (or a single `_safe_request(req, action)` helper if pre-send errors are expected).
- **Est. savings**: ~130–160 lines.

---

### 1.2 Unify 5 Hand-Rolled RPC Wait Blocks in `plugin_worker.py`
**Where**: `parallelazy/plugin_worker.py:908-937, 991-1000, 1032-1043, 1079-1088, 1170-1179`

`_await_rpc()` (lines 577–595) already centralizes waiting on a `PendingRequest`, logging timeouts/errors, and appending to `self.error_log`. Yet five methods (`env_subscribe` twice, `env_unsubscribe`, `topic_subscribe`, `topic_unsubscribe`, `topic_announce`) manually repeat the same 12-line `pending.wait()` + `if response is None:` + `if response.error:` block because they need to inspect `response` or run cleanup on failure.

**Simplification**:
Extract a lower-level `_wait_response(pending, action, timeout=None) -> Response | None` that logs and records timeouts/errors and returns `None` on failure, and have `_await_rpc()` delegate to it:
```python
def _wait_response(
    self, pending: PendingRequest, action: str, timeout: float | None = None
) -> Response | None:
    effective_timeout = self._resolve_timeout(timeout)
    response = pending.wait(timeout=effective_timeout)
    if response is None:
        msg = f"Timed out {action} after {effective_timeout}s"
        logger.error(msg)
        self.error_log.append(msg)
        return None
    if response.error:
        logger.error("Error %s: %s", action, response.error)
        self.error_log.append(str(response.error))
        return None
    return response
```
- **Est. savings**: ~65–75 lines and guaranteed consistent error logging.

---

### 1.3 Unify the 4 Parallel Batch-Execution Loops in `plugin_manager.py`
**Where**: `parallelazy/plugin_manager.py:322-338` (`load_plugins`), `605-621` (`start_plugins`), `768-781` (`stop_all_plugins`), `790-803` (`unload_all_plugins`)

The same `if parallel: with ThreadPoolExecutor(...)` fan-out is written four times, with minor behavioral drift (`load_plugins` and `start_plugins` spin up a thread pool even for 1 item; `stop_all_plugins` and `unload_all_plugins` guard with `len(plugin_ids) > 1`).

**Simplification**:
```python
def _run_batch(
    self,
    items: Sequence[T],
    key_fn: Callable[[T], str],
    action: Callable[[T], R],
    *,
    parallel: bool,
    thread_name_prefix: str,
) -> dict[str, R]:
    if parallel and len(items) > 1:
        with ThreadPoolExecutor(
            max_workers=len(items),
            thread_name_prefix=thread_name_prefix,
        ) as executor:
            futures = [(key_fn(item), executor.submit(action, item)) for item in items]
            return {key: fut.result() for key, fut in futures}
    return {key_fn(item): action(item) for item in items}
```
- **Est. savings**: ~40 lines and consistent single-item fast path.

---

### 1.4 Deduplicate `wait_for_env` and `wait_for_env_all` in `plugin.py`
**Where**: `parallelazy/plugin.py:289-393`

Both methods duplicate the exact same `poll_interval <= 0` validation, `deadline` calculation, `remaining` clamping, and `wait_for_stop(wait_s)` loop (~25 lines repeated verbatim).

**Simplification**:
Extract a single `_poll_until(self, probe: Callable[[], tuple[bool, T]], *, timeout, poll_interval, default) -> T` helper. Both `wait_for_env` and `wait_for_env_all` shrink to ~10 lines each.
- **Est. savings**: ~30 lines.

---

### 1.5 Deduplicate Subscriber Eviction & Quiet Resource Closing
**Where**:
- Subscriber removal + close + empty-dict/snapshot cleanup appears **6 times**:
  - `plugin_manager.py`: `_cleanup_plugin_registrations` (L747–752), `topic_publish` (L1155–1163), `_respond_topic_subscribe` (L1385–1392), `_respond_topic_unsubscribe` (L1413–1419).
  - `plugin_worker.py`: `topic_publish` (L1222–1230), `_respond_topic_unsubscribe` (L1449–1463).
- `try: x.close() except Exception: pass` appears **15+ times** across `plugin_data.py`, `plugin_manager.py`, `plugin_worker.py`, and `plugin_transport.py`.

**Simplification**:
- Add a tiny `_remove_topic_subscriber(topic, sub_id)` helper on `PluginManager` and `PluginWorker`.
- Use `contextlib.suppress(Exception)` (stdlib) or a 3-line `_close_quietly(*handles)` utility.
- **Est. savings**: ~50 lines.

---

### 1.6 Remove 15+ Defensive `getattr`/`hasattr` Guards in `plugin_worker.py`
**Where**: `plugin_worker.py:371, 379-391, 454-461, 488, 575, 901, 1004, 1146, 1194, 1205, 1304, 1340, 1431, 1455`

`PluginWorker` initializes `_topic_subscribers_lock`, `_env_subscriptions_lock`, `_topic_subscriber_snapshots`, `_env_initializing`, `_topic_announce_locks`, `_stopped`, `_owns_logging`, and `timeout_request` unconditionally in `__init__`, yet repeatedly accesses them through `_get_topic_lock()`, `_get_env_lock()`, `getattr(self, ...)`, and `hasattr(self, ...)`.

- **Root cause**: Unit tests that bypass `__init__` via `PluginWorker.__new__(PluginWorker)`.
- **Simplification**: Move that scaffolding into a small test helper factory in `tests/` so production code (especially the hot `topic_publish` path) accesses attributes directly.
- **Est. savings**: ~35–45 lines and cleaner hot-path readability.

---

### 1.7 Deduplicate IPC-Republish Retry & Container Recursion in `plugin_transport.py` / `plugin_rpc.py`
**Where**:
- IPC-republish retry (`except RuntimeError as e: if _is_ipc_republish_error(e): sanitize_for_ipc(...)`) is repeated in 3 places: `plugin_rpc.py:280-294`, `plugin_rpc.py:321-329`, and `plugin_transport.py:314-320`.
- `_sanitize_recursive` (`plugin_transport.py:144-209`) repeats the same copy-on-write element loop for `list`, `tuple`, and `(set, frozenset)`.
- `_cleanup_producer_shm` (L354–368) duplicates `_close_consumer_shm_entry` (L371–379) verbatim before calling `shm.unlink()`.
- `IpcEventCuda.is_cleared` (L515–520) and `_IpcEventSlot.is_free` (L577–582) duplicate the `ack_view` / `ack_seq` comparison logic.

**Simplification**:
- Make `_cleanup_producer_shm` call `_close_consumer_shm_entry(shm, view)` then `with suppress(Exception): shm.unlink()`.
- Extract a tiny `_ack_reached(ack_view, slot_idx, ack_seq, expected_seq) -> bool` helper.
- Unify the sequence/set branches in `_sanitize_recursive` while keeping the `dict` and `dataclass` branches clear.
- **Est. savings**: ~45–55 lines.

---

## 2. Ponytail "Delete List" (Dead Code, Unused Dependencies & Over-Abstractions)

Every item below was verified via full-repository symbol search across `parallelazy/`, `tests/`, and `examples/`.

| # | Item | Location | Evidence | Action |
|---|---|---|---|---|
| 1 | **`numpy` in runtime dependencies** | `pyproject.toml:30` | **0 imports** in `parallelazy/`; only used in 2 test files (`test_api_rpc_and_errors.py`, `test_api_ipc_transport.py`) | Move to dev/test optional deps |
| 2 | **`PipelineMonitor._sample_gpu()`** | `plugin_monitor.py:508-525` | **0 callers** anywhere (superseded by `_snapshot_gpu_memory_by_pid`) | Delete (18 lines) |
| 3 | **`camel_to_snake()`** | `utils.py:107-110` | **0 callers** anywhere; duplicates `camel_to_kebab` regexes | Delete (or share compiled regex) |
| 4 | **`Queue.put_nowait()` & `get_nowait()`** | `plugin_data.py:145-146, 158-159` | **0 callers** anywhere, and **actively misleading** (they call blocking pipe `send`/`recv`) | Delete |
| 5 | **8 redundant forwarding properties on `_TeeTextStream`** | `plugin_logging.py:91-119` | `__getattr__` on L170 already delegates every attribute to `self._stream` | Delete (28 lines) |
| 6 | **Unused params `elapsed` / `wall_now`** | `plugin_monitor.py:281, 560` | Immediately discarded via `del elapsed` / `del wall_now` | Remove parameters |
| 7 | **Always-`None` fields `worker_state` & `gpu_utilization_percent`** | `plugin_monitor.py:51, 56, 412, 427` | Hardcoded `None`; `format_report` renders an always-empty `"GPU util"` column | Either populate or remove |
| 8 | **`Plugin._registry` & `__init_subclass__`** | `plugin.py:114-127` | Written on subclass import, **never read** in `parallelazy/` (1 test only) | Remove unless dynamic lookup by name is planned |
| 9 | **`PluginDescriptor.dependencies`** | `plugin.py:59` | Never read, enforced, or accepted by `Plugin.Descriptor()`, **but documented in `docs/api.md:135`** | Keep (or deprecate in `0.3.0`) — see §7 |
| 10 | **`EnvironmentManager.set_all()` & `__contains__()`** | `environment_manager.py:74-77, 91-94` | **0 callers** in `parallelazy/` or `tests/`, **but documented in `docs/api.md:245-247`** | **Keep** (documented public API) — see §7 |
| 11 | **`ManagerOptions.with_updates()`** | `plugin_data.py:86-89` | **0 callers** in `parallelazy/` or `tests/` | Keep only if intended as public API |
| 12 | **Legacy typo aliases `QueueRecive` & `recieve=`** | `plugin_data.py:99, 221`; `__init__.py:45, 113` | Backwards-compat shims for old typo | Emit `DeprecationWarning`, schedule removal |
| 13 | **Stale docstrings & commented command tables** | `__init__.py:12-14`, `plugin_data.py:226, 346, 527-550`, `plugin_manager.py:1193-1213`, `plugin_worker.py:7-10, 513-537, 562-571, 804-810, 1009-1015` | Reference deleted classes (`PluginMessages`, `DataExchange`, `ManagerProxy`, `channel.reverse()`, `@command_handler`, `TOPIC_PUBLISH`) | Delete / update (~95 lines of noise) |

---

## 3. Standard Library & Python 3.11+ Modernization (Ponytail Rung 3)

`pyproject.toml` already requires **Python 3.11+**, so stdlib features can replace several hand-rolled patterns cleanly:

1. **`CommandType` → `enum.StrEnum`** (`plugin_data.py:283-329`)
   - Currently 18 string constants + a manually synchronized `_ALL_COMMANDS = frozenset({...})`.
   - With `class CommandType(StrEnum):`, membership checks (`cmd in CommandType`), string formatting, and iteration are automatic — eliminating the 20-line duplicate frozenset and the risk of forgetting to add a new command to `_ALL_COMMANDS`.

2. **`Message.copy()` & `Request.copy()` → `dataclasses.replace`** (`plugin_data.py:338-355`)
   - Currently two different implementations. `Message.copy()` iterates `fields(self)` and passes them to `type(self)(**kwargs)`, which **crashes** on any dataclass with `init=False` fields (like every `Request*` subclass). `Request.copy()` overrides it with `type(self)(**self.__dict__)`, which only works by accident because `command` stays a class attribute until mutated.
   - Replace both with one line on `Message` using `dataclasses.replace` (already imported on line 23!):
     ```python
     def copy(self) -> Self:
         return replace(self, message_id=None)
     ```

3. **`PluginStatus.to_dict()` → `asdict(self)`** (`plugin_data.py:504-513`)
   - `asdict` is already imported on line 23 and used by `ManagerOptions` and `PluginDescriptor`.

4. **Centralize numeric/bool config validation** (`plugin_manager.py:125-148, 260-268, 943-948`, `plugin_monitor.py:134-137`)
   - Extract `_validate_positive_number(name, value, *, allow_none=False)`.
   - Bonus bug fix: `enable_monitoring()` and `PipelineMonitor.__init__()` currently check `sample_interval <= 0` without `math.isfinite(sample_interval)`, so `float("nan")` or `float("inf")` slips past validation.

---

## 4. Architecture, Imports & Subtle Consistency Issues

### 4.1 Untangle Transitive Imports
`plugin_manager.py:49-67` and `plugin_worker.py:53-59` import `Request*` dataclasses from `plugin_rpc` and `plugin_worker` instead of their canonical home `plugin_data.py`:
- `plugin_manager.py` imports `RequestEnvGetAll`, `RequestEnvUnsubscribe`, `RequestTopicAnnounce` from `plugin_rpc`, and `RequestPluginCall`, `RequestTopicList`, `RequestTopicSubscribe`, `RequestTopicUnsubscribe` from `plugin_worker`.
- `plugin_worker.py` imports `RequestEnvUpdate`, `RequestPluginCall`, `RequestTopicSubscribe`, `RequestTopicUnsubscribe` from `plugin_rpc`.

**Fix**: Import all `Request*` types directly from `parallelazy.plugin_data`. Zero runtime risk, cleaner dependency graph.

### 4.2 Trim the Top-Level `__init__.py` Public API Surface
`__init__.py` currently exports **63 symbols** in `__all__`, mixing high-level user APIs (`Plugin`, `PluginManager`, `KeyedCoalescingExecutor`, `KeyedIpcEventPool`) with internal wire-protocol plumbing (`Channel`, `Queue`, `QueueDescriptor`, `QueueSend`, `QueueReceive`, `QueueRecive`, `PendingRequest`, `MessageUID`, `PluginCoreRPC`, and 16 of 18 `Request*` classes — inconsistently omitting `RequestPluginLoad` and `RequestPluginUnload`).

**Recommendation**: Keep `parallelazy` top-level exports focused on the ~18–20 symbols documented in `docs/api.md` and `SKILL.md` (with a deprecation period if external callers import internal symbols from top-level, or keep internal types importable from `parallelazy.plugin_data` / `parallelazy.plugin_rpc`).

### 4.3 Minor Bugs & Sharp Edges Spotted During Audit
1. **Return-type mismatches on timeout in `plugin_worker.py`**:
   - `plugin_status_all()` is typed `-> dict[str, ProcessStatus]`, but calls `_await_rpc(..., default=None)` (L782).
   - `topic_list()` is typed `-> list[str]`, but calls `_await_rpc(..., default=None)` (L1139).
   - `env_get_all()` is typed `-> dict`, but calls `_await_rpc(..., default=None)` (L889).
   - Change `default={}` / `default=[]` (or update return annotations to `| None`).
2. **Inconsistent `plugin_call()` error semantics**:
   - `PluginManager.plugin_call()` raises `TimeoutError` / `RuntimeError`.
   - `PluginWorker.plugin_call()` logs the error, appends to `error_log`, and returns `None`.
   - Document this difference explicitly (or align on a major version) so callers aren't surprised.
3. **Inconsistent `sanitize_for_ipc` mode in `PluginManager.env_set()`**:
   - `PluginManager.env_set()` (`plugin_manager.py:1061`) calls `sanitize_for_ipc(value)` (which eagerly probes CUDA tensors via `reduce_tensor`), whereas `PluginEnvRPC.env_set()` (`plugin_rpc.py:672`) and `topic_publish()` use `sanitize_for_ipc_with_info(value, probe_cuda_ipc=False)` with lazy fallback on send.
4. **Inconsistent sender lookup in `_respond_topic_unsubscribe`**:
   - `PluginManager._respond_topic_unsubscribe` (L1406) uses `sub.plugin_id`, whereas `PluginWorker._respond_topic_unsubscribe` (L1443) and `_respond_topic_subscribe` use `req.sender`.
5. **God-class size (`plugin_manager.py` 1,461L, `plugin_worker.py` 1,470L)**:
   - Resist the temptation to shatter these into 15 tiny files (anti-Ponytail). First apply Sections 1–3 above, which naturally trims ~200+ lines of noise from these two files alone. If further decomposition is desired later, the cleanest seam in `PluginManager` is its 115-line monitoring facade (L934–1050) and 150-line startup-phase launcher (`_wait_for_worker_ready` + `load_plugin`).

---

## 5. Guardrails — Complex Code That Earns Its Keep (Do NOT Over-Simplify)

Per Ponytail's core guardrail (*"lazy about the solution, never about correctness or invariants"*), the following subsystems are intentionally intricate and should be preserved as-is:

- **Worker startup state machine** (`PluginStartupPhase` + `init_error_conn` + `timeout_debugger_attach` in `plugin_manager.py` / `plugin_worker.py`): prevents hanging forever on broken imports while still allowing infinite debugger attach wait.
- **Shutdown & RPC drain sequence** (`_request_stop` → wait `_start_in_progress` → `wait_for_commands(exclude=(PLUGIN_STOP,))` → wake topic listeners → wait `_active_callbacks == 0` → `on_stop()` → `release_cuda_ipc()` → `drain_commands()`): load-bearing ordering that prevents lost stop replies and races.
- **FIFO environment delivery & subscription barrier** (`_env_update_queue` + single-worker `_env_executor` + `_env_initializing` buffer during `env_subscribe`): guarantees initial value arrives before subsequent updates in strict FIFO order.
- **Strict pipe-end ownership** (`close_remote()` / `close_sender()` immediately after process handoff): required for reliable `EOFError` detection and `FIONREAD` monitoring.
- **CUDA IPC event pool & consumer LRU cache** (`plugin_transport.py:346-823`): sequence-gated ack + `weakref.finalize` SHM cleanup + untracked consumer SHM open prevents VRAM leaks and `resource_tracker` warnings.
- **`_RecoveringFileHandler`** (`plugin_logging.py:238-349`): inode-based file recreation keeps logging alive if log directories are rotated or removed.
- **`KeyedCoalescingExecutor`** (`concurrency.py`): already minimal, fair, and cleanly structured.

---

## 6. Suggested Refactoring Roadmap

### Phase 1 — Zero-Risk Quick Wins (~180 lines removed, no API changes)
1. Fix transitive `Request*` imports in `plugin_manager.py` and `plugin_worker.py` to import from `plugin_data.py`.
2. Delete dead code: `PipelineMonitor._sample_gpu()`, `_TeeTextStream`'s 8 redundant forwarding properties, unused `del elapsed` / `del wall_now` params, stale docstrings/commented command tables.
3. Convert `CommandType` to `StrEnum`, simplify `Message.copy()` to `replace(self, message_id=None)`, and `PluginStatus.to_dict()` to `asdict(self)`.
4. Deduplicate `_cleanup_producer_shm` / `_ack_reached` in `plugin_transport.py`.

### Phase 2 — Internal Boilerplate Consolidation (~250 lines removed, no public API changes)
1. Extract `_run_batch()` in `plugin_manager.py` for the 4 parallel executor loops.
2. Extract `_wait_response()` in `plugin_worker.py` and replace the 5 hand-rolled RPC wait blocks; fix the `default=None` return-type mismatches on `plugin_status_all`, `topic_list`, `env_get_all`.
3. Extract `_poll_until()` in `plugin.py` to unify `wait_for_env` and `wait_for_env_all`.
4. Extract `_remove_topic_subscriber()` and `_validate_positive_number()` (adding `math.isfinite` to `sample_interval`).
5. Move `PluginWorker.__new__` test initialization into a `tests/` fixture helper and remove the 15+ defensive `getattr`/`hasattr` guards in `plugin_worker.py`.

### Phase 3 — Structural & Public API Polish (Minor/Major Release)
1. Collapse `PluginCoreRPC` / `PluginLifeCycleRPC` / `PluginEnvRPC` / `PluginTopicRPC` into `PluginRPC` and eliminate the 18 redundant `try/except` wrappers (keep deprecated class aliases if needed for SemVer).
2. Remove `numpy` from `pyproject.toml` runtime `dependencies` (keep in test/dev deps).
3. Deprecate/remove `QueueRecive`, `recieve=`, `Queue.put_nowait`/`get_nowait`, `camel_to_snake`, and decide fate of `Plugin._registry`, `PluginDescriptor.dependencies`, and `ProcessMetric.worker_state` / `gpu_utilization_percent`.
4. Curate `__init__.py`'s `__all__` to expose only the supported consumer API.

---

## 7. Backward Compatibility & Regression-Prevention Analysis

### 7.1 Actual Consumer Footprint (`/home/cesare/Projects/AtlasCompose`)

Since `AtlasCompose` is currently the **only** consumer of `parallelazy`, we scanned every Python file in `/home/cesare/Projects/AtlasCompose` via AST. Its actual surface area is remarkably small:

- **Imported symbols (6 total, all from top-level `parallelazy`)**:
  - `Plugin`, `PluginDescriptor`, `PluginWorker` (all 8 plugin modules)
  - `KeyedCoalescingExecutor` (`plugin_cluster.py`)
  - `KeyedIpcEventPool` (`plugin_eval_cached.py`)
  - `IpcEventCuda` (`plugin_layerspace.py`)
  - Plus package metadata lookup `_package_version("parallelazy")` in `atlascompose/__init__.py`.
- **`Plugin` methods/attributes called in `AtlasCompose`**:
  - `self.env_get`, `self.env_set`, `self.wait_for_env`, `self.wait_for_env_all`
  - `self.topic_publish`, `self.topic_subscribe`
  - `self.wait_for_stop`, `self.stop`, `self.work_dir`, `self.logger`

**What this means for cleanup**:
- We do **not** need multi-release deprecation dances for internal/legacy symbols (`QueueRecive`, `recieve=`, `Queue.*_nowait`, `PluginCoreRPC`/`PluginLifeCycleRPC`/`PluginEnvRPC`/`PluginTopicRPC`, `camel_to_snake`, `Plugin._registry`, unused top-level `Request*` exports, etc.) — as long as `tests/`, `docs/api.md`, and `SKILL.md` are updated in the same session.
- **Keep `numpy` check**: `AtlasCompose` already declares its own scientific stack, so moving `numpy` out of `parallelazy`'s core `dependencies` (into dev/test extras) will not break it.
- **Keep `Plugin`, `PluginDescriptor`, `PluginWorker`, `PluginManager`, `ManagerOptions`, `IpcEventCuda`, `KeyedIpcEventPool`, `KeyedCoalescingExecutor`, and all `Plugin` lifecycle/topic/env/wait APIs rock-solid.**

---

### 7.2 Bug-Prevention Checklist (How Each Refactor Could Introduce a Subtle Bug)

To make sure cleanup **never (re)introduces bugs**, every refactor below is paired with its exact failure mode and guard:

| Refactor | Subtle Bug Risk If Done Carelessly | Guard / Required Invariant |
|---|---|---|
| **1.1 Collapse `Plugin*RPC` & remove 18 `try/except` wrappers** | `env_set()` calls `sanitize_for_ipc_with_info()` *before* `self.request()`. Removing `try/except` blindly would raise synchronously on un-serializable payloads instead of returning a failed `PendingRequest`. | Keep `try/except` around pre-send sanitization in `env_set()` (or sanitize inside a shared `_send_request` helper). |
| **1.2 Unify 5 RPC waits via `_wait_response()`** | `env_subscribe()` pops `_env_initializing[var_name]` and calls `env_unsubscribe()` on failure; `topic_subscribe()` calls `subscription.close()` on failure. Dropping those cleanup paths leaks pipes or wedges env updates. | `_wait_response()` only handles wait + logging + `error_log`; callers explicitly run their cleanup when it returns `None`. |
| **1.3 Unify 4 batch loops via `_run_batch()`** | `load_plugins`/`start_plugins` return `dict[str, bool]`, while `stop_all_plugins`/`unload_all_plugins` return `None`. Also `unload_all_plugins()` has strict teardown ordering (`disable_monitoring` → `release_cuda_ipc` → `stop_all_plugins` → unload → `shutdown_env_dispatcher` → `_logging.close`). | Keep teardown ordering untouched; only replace the `ThreadPoolExecutor` fan-out loop itself. |
| **1.4 Deduplicate `wait_for_env` & `wait_for_env_all`** | `wait_for_env` must distinguish stored `None` from unset keys (`_ENV_UNSET` sentinel); `wait_for_env_all([])` must return `{}` immediately without an RPC; `poll_interval <= 0` must still raise `ValueError`. | Keep `_ENV_UNSET` check in `wait_for_env`'s probe closure and the empty-sequence fast path in `wait_for_env_all`. |
| **1.5 Extract `_remove_topic_subscriber()`** | In `PluginWorker`, forgetting to refresh `_topic_subscriber_snapshots[topic]` **inside `_topic_subscribers_lock`** causes `topic_publish()` to keep sending to a closed pipe. | Always update `_topic_subscriber_snapshots[topic]` inside the lock in the helper, and close the removed `Subscriber` outside or safely after pop. |
| **1.6 Remove `getattr`/`hasattr` guards in `plugin_worker.py`** | Unit tests that construct `PluginWorker.__new__(PluginWorker)` without `__init__` will raise `AttributeError` if guards are removed first. | Migrate those tests to a shared test-helper constructor *before* removing the production guards. |
| **1.7 Unify `_sanitize_recursive` container branches** | `list` requires self-reference cycle patching (`rebuilt_list[idx] = rebuilt_list if new_item is obj else new_item`); `tuple` must preserve `namedtuple` (`type(obj)(*items)`); `set`/`frozenset` cannot be cyclic. | Keep `namedtuple` reconstruction and list cycle-patching intact; verify with cycle + namedtuple unit tests. |
| **3.1 `CommandType` → `enum.StrEnum`** | `Enum` (non-`StrEnum`) would break `str(cmd)` (`"CommandType.PLUGIN_START"`), breaking dispatch. Also cross-process pickling of `Request*` must remain compatible. | Use `enum.StrEnum` (Python 3.11+): `isinstance(x, str)` is `True`, `str(x) == x.value`, and keep `CommandType.commands()` returning `frozenset(cls)`. |
| **3.2 `Message.copy()` → `dataclasses.replace(self, message_id=None)`** | `replace()` re-initializes `init=False` fields to their defaults. Safe for all current `Request*` classes (where `command` is a constant `init=False` default), but would drop any mutable `init=False` state added later. | Verify no `Message` subclass has mutable `init=False` fields (currently none do). |
| **4.3 `default=None` in `PluginWorker.plugin_status_all` / `topic_list` / `env_get_all`** | Existing tests or callers may check `if result is None:` on timeout. | Check tests first; prefer updating the return type annotation to `| None` unless tests expect `{}` / `[]`. |
| **4.3 `PluginManager.env_set()` lazy CUDA probe** | If the manager process mutates an IPC-received CUDA tensor *in place* after `env_set()`, skipping eager clone could alias storage. | Leave `PluginManager.env_set()` using eager `sanitize_for_ipc()` unless profiling shows it is a real bottleneck (low-frequency path). |

---

### 7.3 Mandatory Verification Gate (Per Refactoring Step)

Execute refactors in **small, atomic commits** (one theme per commit) and run the full verification gate after **every** step:

1. **Full test suite** (including CUDA IPC tests on GPU):
   ```bash
   .venv/bin/python -m unittest discover -s tests
   ```
2. **Static analysis & type checking** (both checkers):
   ```bash
   ruff check parallelazy tests
   .venv/bin/pyright parallelazy
   ```
3. **Consumer smoke check**: Run `AtlasCompose`'s test suite / import check against the updated `parallelazy` checkout before tagging a release.
4. **Docs & skill sync**: Update `docs/api.md`, `parallelazy/SKILL.md`, and `AGENTS.md` (in its own commit) whenever any public API or invariant changes.

---

## 8. Review of Recent Commits (`abd9ef0` & `bb5f8ac`)

### 8.1 What Looks Great (Keep & Protect as Guardrails)
- **Two-phase exit barrier (`exit_event` + `_wait_for_exit`)** (`abd9ef0`): Clean solution to CUDA IPC handle teardown ordering, and the `os.getppid() != parent_pid` watchdog prevents orphaned workers if the manager crashes.
- **`_UntrackedPosixSharedMemory`** (`abd9ef0`): Cleanly eliminates `resource_tracker` corruption on Python 3.11/3.12 without ugly `resource_tracker.unregister` hacks.
- **One-way `env_notify` / `Request.one_way`** (`abd9ef0`): Eliminates unnecessary response round-trips and `PendingRequest` allocations on env fan-out while preserving FIFO delivery.
- **Lazy `is_debugpy_attached()`** (`abd9ef0`): Checking `sys.modules.get("debugpy")` avoids importing `debugpy` when no debugger is attached.
- **Stream-aware `IpcEventCuda.wait(stream)` / `wait_stream()` / `consume(stream)`** (`bb5f8ac`): Ergonomic, non-blocking GPU pipelining API.

---

### 8.2 Subtle Bugs & Edge Cases Found in `bb5f8ac` (All Fixed in Working Tree)

1. ~~**IPC-republish retry leaks a pool slot & drops retention when `sync_gpu=True`**~~ — **Fixed**: `_GpuSyncWrapper.rebind_after_sanitize()` reuses the acquired slot, records on the current stream (where `sanitize_for_ipc()` ran `.clone()`), and updates `_inflight` retention.
2. ~~**Multi-GPU payload on the same backend (`cuda:0` + `cuda:1`) only syncs one device**~~ — **Fixed**: `_prepare_gpu_sync_wrapper()` syncs each unique device eagerly (including in the multi-backend fallback).
3. ~~**`CudaIpcBackend.synchronize(stream=None)` only syncs `current_stream()`**~~ — **Fixed**: now calls `cuda.synchronize(device)` or `cuda.synchronize()`.
4. ~~**`ManagerOptions` missing `auto_sync_gpu: bool = False`**~~ — **Fixed** in `plugin_data.py`.
5. ~~**Async / coalesced subscriber caveat undocumented**~~ — **Fixed** in `docs/api.md` and `SKILL.md`.
6. ~~**Evicted/dead subscriber hanging `drain_gpu_sync()`**~~ — **Fixed**: `KeyedIpcEventPool.drop_key()` + `_GpuSyncWrapper.drop_subscriber()` clear dead subscriber pools/inflight entries immediately on eviction.

---

### 8.3 New Ponytail Simplification Opportunities from `abd9ef0` & `bb5f8ac`

1. **Eliminate ~70 lines of copy-pasted auto-GPU pool management between `PluginManager` and `PluginWorker`**:
   - `_get_auto_gpu_event_pool`, `drain_gpu_sync`, and `_drain_auto_gpu_event_pools` are duplicated almost verbatim in `plugin_manager.py:1160-1215` and `plugin_worker.py:1240-1315`.
   - Extract a single ~55-line `_AutoGpuSyncManager` helper in `plugin_transport.py` owned by both `PluginManager` and `PluginWorker` (also eliminates 6 new `getattr(self, "_auto_gpu_event_...", None)` guards in `plugin_worker.py`).
2. **4th copy of IPC-republish retry in `PluginCoreRPC.notify()`** (`plugin_rpc.py:303-327`):
   - Now `request()`, `notify()`, `respond()`, and `_deliver_to_subscribers()` all repeat the same `_is_ipc_republish_error` retry block. Extract one shared `_send_with_ipc_retry()` helper.
3. **Use `contextlib.nullcontext()` in `_IpcEventSlot.__init__`** (`plugin_transport.py:881-893`):
   - Replaces the duplicated 5-line `if device is not None: with cuda.device(device): ... else: ...` branch.
4. **Avoid `@runtime_checkable Protocol` `isinstance` on hot containers in `_inspect_gpu_payload()`** (`plugin_transport.py:256`):
   - `isinstance(item, IpcEvent)` runs on *every* `torch.Tensor`, `dict`, `list`, `tuple`, and `nn.Module` in the payload because it comes *before* those type checks. Reorder so `torch.Tensor`, `nn.Module`, `dict`, `list`, `tuple`, `set`, `frozenset` are checked first, and only test `isinstance(item, IpcEvent)` as a fallback for custom objects (or fold GPU tensor collection into `sanitize_for_ipc_with_info` for a single pass).
5. **Housekeeping**:
   - Move `profile_suite.py`, `profile_bottlenecks.py`, `parallelazy_profiler.md`, and `PROFILING_PLAYBOOK.md` from repo root into a `benchmarks/` (or `profiling/`) directory.
   - Sync `AGENTS.md` after these commits to document `auto_sync_gpu`, `DeviceIpcBackend`, the two-phase exit barrier, and one-way `env_notify`.
