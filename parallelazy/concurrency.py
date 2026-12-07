"""Concurrency helpers for parallelazy plugins."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Generic, TypeVar

logger = logging.getLogger(__name__)

K = TypeVar("K")
V = TypeVar("V")


class KeyedCoalescingExecutor(Generic[K, V]):
    """Thread-pool executor with latest-value-wins coalescing per key.

    Guarantees at most one in-flight execution of ``handler(key, payload)`` per
    key at any time. If new payloads arrive for a key while it is already
    executing, only the most recent payload is retained and processed next;
    intermediate superseded payloads are dropped.

    This provides bounded-memory backpressure for slow topic consumers (such as
    clustering, visualization, or periodic inference) receiving high-frequency
    per-key updates.

    Each payload may carry a ``release`` callback, called exactly once when the
    payload is superseded, cancelled, or after its handler returns. Pass the lease
    of a ``sync_gpu`` message (``release=self.topic_retain().release``) so that
    superseded messages free their event slot at once and the processed one holds
    it only while its handler runs, without copying tensors.
    """

    def __init__(
        self,
        handler: Callable[[K, V], Any],
        *,
        max_workers: int = 4,
        thread_name_prefix: str = "parallelazy-coalesce",
        on_error: Callable[[K, Exception], None] | None = None,
    ) -> None:
        if max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers}")
        self._handler = handler
        self._on_error = on_error
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix=thread_name_prefix,
        )
        self._cond = threading.Condition()
        self._pending: dict[K, tuple[V, Callable[[], Any] | None]] = {}
        self._scheduled: set[K] = set()
        self._dropped_count = 0
        self._closed = False

    def submit(
        self, key: K, payload: V, *, release: Callable[[], Any] | None = None
    ) -> bool:
        """Enqueue ``payload`` for ``key``, overwriting any unstarted pending payload.

        Returns ``True`` if a new worker task was scheduled for ``key``, or
        ``False`` if ``key`` already had an active worker that will pick up the
        updated payload. ``release`` (optional) is called exactly once, when the
        payload is superseded or cancelled, or after its handler returns.
        """
        superseded: Callable[[], Any] | None = None
        try:
            with self._cond:
                if self._closed:
                    raise RuntimeError("Cannot submit to a shut down KeyedCoalescingExecutor")
                previous = self._pending.get(key)
                if previous is not None:
                    self._dropped_count += 1
                    superseded = previous[1]
                self._pending[key] = (payload, release)
                if key in self._scheduled:
                    return False
                self._scheduled.add(key)
                try:
                    self._executor.submit(self._run_key, key)
                except Exception:
                    self._scheduled.discard(key)
                    self._pending.pop(key, None)
                    self._cond.notify_all()
                    raise
                return True
        except Exception:
            # The new payload was never queued (closed executor or pool failure). A
            # superseded payload exists only when the key was already scheduled, which
            # returns before this point, so nothing is released twice.
            _call_release(release, key)
            raise
        finally:
            _call_release(superseded, key)

    def _run_key(self, key: K) -> None:
        while True:
            with self._cond:
                if key not in self._pending:
                    self._scheduled.discard(key)
                    self._cond.notify_all()
                    return
                payload, release = self._pending.pop(key)

            try:
                self._handler(key, payload)
            except Exception as exc:
                if self._on_error is not None:
                    try:
                        self._on_error(key, exc)
                    except Exception:
                        logger.exception(
                            "Error in KeyedCoalescingExecutor on_error callback for key %r",
                            key,
                        )
                else:
                    logger.exception(
                        "Error processing key %r in KeyedCoalescingExecutor",
                        key,
                    )
            finally:
                payload = None
                _call_release(release, key)

            with self._cond:
                if key not in self._pending:
                    self._scheduled.discard(key)
                    self._cond.notify_all()
                    return
                if self._closed:
                    # Executor is shutting down with cancel_pending=False; finish
                    # remaining pending work inline since submit() is closed.
                    continue
                try:
                    # Re-queue at the back of the pool so other keys get fair turns.
                    self._executor.submit(self._run_key, key)
                    return
                except RuntimeError:
                    # Pool shut down concurrently; finish inline.
                    continue

    def drain(self, timeout: float | None = None) -> bool:
        """Block until all in-flight and coalesced pending tasks complete.

        Returns ``True`` if drained before ``timeout``, or ``False`` if the
        timeout expired while work was still running or pending.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while self._scheduled or self._pending:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        return False
                    self._cond.wait(timeout=remaining)
                else:
                    self._cond.wait()
            return True

    def shutdown(self, wait: bool = True, cancel_pending: bool = False) -> None:
        """Shut down the executor.

        Args:
            wait: Wait for currently executing tasks to complete.
            cancel_pending: Drop any unstarted coalesced payloads before
                shutting down so only already-running invocations finish.
        """
        cancelled: list[tuple[K, Callable[[], Any] | None]] = []
        with self._cond:
            self._closed = True
            if cancel_pending:
                self._dropped_count += len(self._pending)
                cancelled = [(k, rel) for k, (_payload, rel) in self._pending.items()]
                self._pending.clear()
            self._cond.notify_all()
        for key, release in cancelled:
            _call_release(release, key)
        self._executor.shutdown(wait=wait)

    @property
    def pending_count(self) -> int:
        """Number of keys with an unstarted payload waiting to run."""
        with self._cond:
            return len(self._pending)

    @property
    def active_count(self) -> int:
        """Number of keys currently scheduled/executing."""
        with self._cond:
            return len(self._scheduled)

    @property
    def dropped_count(self) -> int:
        """Total number of payloads superseded or cancelled before execution."""
        with self._cond:
            return self._dropped_count

    def __enter__(self) -> KeyedCoalescingExecutor[K, V]:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.shutdown(wait=True)


def _call_release(release: Callable[[], Any] | None, key: Any) -> None:
    if release is None:
        return
    try:
        release()
    except Exception:
        logger.exception("Error in release callback for key %r in KeyedCoalescingExecutor", key)
