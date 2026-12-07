"""
Base Plugin Interface: Abstract base class for all plugins.

Defines the lifecycle, subscription, and service interfaces that all
plugins must implement or can override.
"""

import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, overload

from parallelazy.utils import camel_to_kebab

if TYPE_CHECKING:
    from parallelazy.gpu_lifetime import GpuLease
    from parallelazy.plugin_data import PendingRequest
    from parallelazy.plugin_worker import PluginWorker

_ENV_UNSET = object()


class PluginState(Enum):
    """Plugin lifecycle states."""
    INITIALIZED = "initialized"
    LOADED = "loaded"
    RUNNING = "running"
    STOPPED = "stopped"
    ERROR = "error"

    def __str__(self):
        return str(self.value)


@dataclass
class PluginDescriptor:
    """
    Serializable descriptor for plugin metadata and instantiation.
    
    Attributes:
        name: Unique plugin identifier
        version: Semantic version (e.g., "1.0.0")
        package: Full package path (e.g., "parallelazy.plugins.my_plugin")
        class_name: Plugin class name in the package
        description: Human-readable description
        author: Plugin author
        options: Default configuration options for the plugin
        dependencies: List of required plugin names
    """
    name: str
    version: str
    package: str
    class_name: str
    description: str = ""
    author: str = ""
    options: dict[str, Any] = field(default_factory=dict)
    dependencies: list = field(default_factory=list)
    work_dir: str | None = None
    log_dir: str | None = None
    log_level: int | None = None
    display_logs: bool | None = None
    write_logs: bool | None = None
    
    def to_dict(self) -> dict[str, Any]:
        """Convert descriptor to dictionary (JSON-serializable)."""
        return asdict(self)
    
    def to_json(self) -> str:
        """Serialize descriptor to JSON."""
        return json.dumps(self.to_dict(), indent=2)
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PluginDescriptor":
        """Create descriptor from dictionary."""
        return cls(**data)
    
    @classmethod
    def from_json(cls, json_str: str) -> "PluginDescriptor":
        """Create descriptor from JSON string."""
        return cls.from_dict(json.loads(json_str))
    
    def __str__(self) -> str:
        return f"{self.name}@{self.version} ({self.package}.{self.class_name})"
    
    def __repr__(self) -> str:
        return f"PluginDescriptor({self})"


class Plugin:
    """
    Base class for all parallelazy plugins.
    
    Plugins run in isolated processes and communicate via:
    1. Control channel: Load/unload/configure/service commands
    2. Data plane: Pub/sub topics for high-bandwidth data exchange
    3. Env plane: Shared environment variables with change notifications
    4. Manager proxy: Direct access to manager services (get/set env, publish, invoke)
    
    Subclasses must implement:
    - on_start: Initialize plugin resources (optional)
    - on_stop: Clean up resources (optional)
    - main: Main-thread work hook, called once after on_start (optional)
    - on_error: Handle errors (optional)


    Direct manager access via self.manager:
        model = self.env_get("model")
        self.env_set("status", "ready")
        self.topic_publish("topic", data)
    """

    @classmethod
    def default_options(cls) -> dict[str, Any]:
        return {}

    @classmethod
    def Descriptor(
        cls,
        version: str,
        author: str,
        description: str | None = None,
        name: str | None = None,
        options: dict[str, Any] | None = None,
        work_dir: str | None = None,
        log_dir: str | None = None,
        log_level: int | None = None,
        display_logs: bool | None = None,
        write_logs: bool | None = None,
    ) -> PluginDescriptor:
        all_options = cls.default_options().copy()
        all_options.update(options or {})

        resolved_description = (
            description
            if description is not None
            else (cls.__doc__.strip() if cls.__doc__ else "")
        )

        return PluginDescriptor(
            version=version,
            author=author,
            options=all_options,
            name= camel_to_kebab(name or cls.__name__),
            package=f"{cls.__module__}",
            class_name=cls.__name__,
            description=resolved_description,
            work_dir=work_dir,
            log_dir=log_dir,
            log_level=log_level,
            display_logs=display_logs,
            write_logs=write_logs,
            
        )

    def __init__(self, worker: "PluginWorker", plugin_id: str, options: dict[str, Any] | None = None):
        """
        Initialize plugin.
        
        Args:
            plugin_id: Unique identifier for this plugin instance
            config: Configuration options dictionary
            worker: PluginWorker instance for managing the plugin
        """
        all_options = self.default_options().copy()
        all_options.update(options or {})

        self._worker = worker
        self.plugin_id = plugin_id
        self.state = PluginState.INITIALIZED
        self.options = all_options
        self._is_running = False
        self._work_dir = worker.work_dir
        self.logger = logging.getLogger(self.__class__.__module__)

    @property
    def work_dir(self) -> str:
        """Absolute working directory resolved for this plugin instance."""
        return self._work_dir

    def set_log_formats(
        self,
        file_format: str | None = None,
        console_format: str | None = None,
    ) -> None:
        """Change this worker's file and/or console log format."""
        self._worker.set_log_formats(file_format, console_format)
    
    
    def main(self) -> None:
        """Run once on the worker's main thread after startup."""
        pass

    def wait_for_stop(self, timeout: float | None = None) -> bool:
        """Wait for a stop request, typically from a blocking main() method."""
        return self._worker.wait_for_stop(timeout)
    
    def on_start(self) -> None:
        """
        Called when plugin is started.
        
        Initialize resources, open connections, start background tasks, etc.
        Raise exception on failure.
        """
        pass
    
    def on_stop(self) -> None:
        """
        Called when plugin is stopped.
        
        Clean up resources, close connections, stop background tasks, etc.
        """
        pass
    
    def on_error(self, error: Exception, source: str | None = None) -> None:
        """ Called when an error occurs in the plugin."""
        pass
    
    @property
    def is_running(self) -> bool:
        """Whether plugin is currently running."""
        return self._is_running
    
    def stop(self) -> None:
        """Request plugin shutdown; use wait_for_stop() in blocking main() work."""
        self._worker.stop()

    def topic_subscribe(self, topic: str, callback: Callable) -> bool:
        """Subscribe to a data topic."""
        return self._worker.topic_subscribe(topic, callback)

    def topic_unsubscribe(self, topic: str) -> bool:
        """Unsubscribe from a data topic."""
        return self._worker.topic_unsubscribe(topic)

    def topic_publish(
        self,
        topic: str,
        data: Any,
        *,
        sync_gpu: bool | None = None,
        stream: Any = None,
        sync_key: str | None = None,
        block: bool = True,
    ) -> int:
        """Publish data to a topic. Returns the number of subscribers that received the message.

        Args:
            topic: Topic name.
            data: Payload to deliver to subscribers.
            sync_gpu: If ``True``, transparently attach cross-process GPU synchronization
                for non-CPU tensors (non-blocking stream wait on subscribers, automatic
                producer retention until consumed). Defaults to the manager's
                ``auto_sync_gpu`` setting when ``None``.
            stream: Optional device stream (e.g. a parallel ``torch.cuda.Stream`` in a
                forward hook) on which to record readiness when ``sync_gpu`` is active.
            sync_key: Optional logical pool key (e.g. a layer ID) for per-key event pool
                isolation when ``sync_gpu`` is active. Defaults to ``topic``.
            block: If ``False``, hand the message to a per-topic sender thread and return
                at once (with the number of subscribers it was queued for), instead of
                writing to every subscriber's pipe before returning. Messages of one topic
                keep their order; the queue is bounded, so a publisher that outruns its
                subscribers still blocks eventually. Do not modify ``data`` after a
                non-blocking publish.
        """
        return self._worker.topic_publish(
            topic,
            data,
            sync_gpu=sync_gpu,
            stream=stream,
            sync_key=sync_key,
            block=block,
        )

    def topic_retain(self) -> "GpuLease":
        """Keep the ``sync_gpu`` message being handled valid after this callback returns.

        Call it inside a topic callback before handing the payload to another thread
        (e.g. ``executor.submit(key, payload, release=self.topic_retain().release)``),
        and release the lease once the last GPU work that reads the tensors has been
        enqueued. Without a lease, a ``sync_gpu`` payload is valid only until the
        callback returns. For messages without GPU synchronization the returned lease
        is a no-op.
        """
        from parallelazy.gpu_lifetime import retain_current_delivery

        return retain_current_delivery()

    def drain_gpu_sync(
        self,
        timeout: float = 30.0,
        *,
        synchronize: bool = False,
    ) -> bool:
        """Wait for all in-flight transparent GPU topic-sync events to be cleared by subscribers.

        Useful at the end of a training/inference loop before saving checkpoints or
        signaling completion (e.g. ``env_set("training_completed", True)``).
        """
        return self._worker.drain_gpu_sync(timeout=timeout, synchronize=synchronize)

    def topic_list(self, plugin_id: str | None = None) -> list[str]:
        """List available topics, or topics published by a specific plugin."""
        return self._worker.topic_list(plugin_id=plugin_id)

    @overload
    def env_set(self, name: str, value: Any, wait: Literal[True] = True) -> bool: ...

    @overload
    def env_set(self, name: str, value: Any, wait: Literal[False]) -> "PendingRequest": ...

    @overload
    def env_set(self, name: str, value: Any, wait: bool = True) -> "PendingRequest | bool": ...

    def env_set(self, name: str, value: Any, wait: bool = True) -> "PendingRequest | bool":
        """Set an environment variable."""
        return self._worker.env_set(name, value, wait=wait)

    def env_get(self, name: str | None = None, default: Any = None) -> dict[str, Any] | Any:
        """Get an environment variable."""
        if name is None:
            return self._worker.env_get_all()

        return self._worker.env_get(name, default=default)
    
    def env_subscribe(self, name: str, callback: Callable) -> bool:
        """Subscribe to changes in an environment variable."""
        return self._worker.env_subscribe(name, callback)

    def env_unsubscribe(self, name: str) -> bool:
        """Unsubscribe from changes in an environment variable."""
        return self._worker.env_unsubscribe(name)

    def _poll_until(
        self,
        probe: Callable[[], tuple[bool, Any]],
        *,
        timeout: float | None,
        poll_interval: float,
        default: Any,
    ) -> Any:
        if poll_interval <= 0:
            raise ValueError(f"poll_interval must be > 0, got {poll_interval}")
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            matched, value = probe()
            if matched:
                return value
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return default
                wait_s = min(poll_interval, remaining)
            else:
                wait_s = poll_interval
            if self.wait_for_stop(wait_s):
                return default

    def wait_for_env(
        self,
        name: str,
        predicate: Callable[[Any], bool] | None = None,
        *,
        timeout: float | None = None,
        poll_interval: float = 0.05,
        default: Any = None,
    ) -> Any:
        """Block cooperatively until env key ``name`` satisfies ``predicate``.

        Checks the current value via ``env_get()`` and sleeps with
        ``wait_for_stop(poll_interval)`` so shutdown requests wake the caller
        immediately without interfering with any ``env_subscribe()`` callback
        registered on the same key.

        Args:
            name: Environment variable key to watch.
            predicate: Optional callable ``(value) -> bool``. Defaults to truthiness
                (``bool(value)``) once the key is present.
            timeout: Optional maximum seconds to wait. ``None`` waits until matched
                or stop is requested.
            poll_interval: Seconds between checks while waiting.
            default: Value returned if stop is requested or ``timeout`` expires.

        Returns:
            The matching environment value, or ``default`` on stop/timeout.
        """
        check = bool if predicate is None else predicate

        def _probe() -> tuple[bool, Any]:
            value = self.env_get(name, default=_ENV_UNSET)
            if value is not _ENV_UNSET and check(value):
                return True, value
            return False, None

        return self._poll_until(
            _probe,
            timeout=timeout,
            poll_interval=poll_interval,
            default=default,
        )

    def wait_for_env_all(
        self,
        names: Sequence[str],
        predicate: Callable[[Any], bool] | None = None,
        *,
        timeout: float | None = None,
        poll_interval: float = 0.05,
    ) -> dict[str, Any] | None:
        """Block cooperatively until every env key in ``names`` satisfies ``predicate``.

        Useful as a multi-stage readiness or shutdown barrier (for example,
        waiting for multiple producer plugins to set their completion flags).

        Args:
            names: Environment variable keys that must all match.
            predicate: Optional callable ``(value) -> bool`` applied to each key.
                Defaults to truthiness (``bool(value)``).
            timeout: Optional maximum seconds to wait.
            poll_interval: Seconds between checks while waiting.

        Returns:
            A ``dict`` mapping each key in ``names`` to its matched value, or
            ``None`` if stop is requested or ``timeout`` expires.
        """
        key_list = list(names)
        if not key_list:
            if poll_interval <= 0:
                raise ValueError(f"poll_interval must be > 0, got {poll_interval}")
            return {}
        check = bool if predicate is None else predicate

        def _probe() -> tuple[bool, Any]:
            env = self.env_get()
            if not isinstance(env, dict):
                return False, None
            matched: dict[str, Any] = {}
            for key in key_list:
                if key not in env or not check(env[key]):
                    return False, None
                matched[key] = env[key]
            return True, matched

        return self._poll_until(
            _probe,
            timeout=timeout,
            poll_interval=poll_interval,
            default=None,
        )
    
    def plugin_call(self, plugin_id: str, method_name: str, *args, **kwargs) -> Any:
        """Call a method provided by the manager or another plugin."""
        return self._worker.plugin_call(plugin_id, method_name, *args, **kwargs)

    def plugin_errors(self, plugin_id: str | None = None) -> list[str]:
        """Get recorded error messages for this plugin or another plugin."""
        return self._worker.plugin_errors(plugin_id)

    def plugin_load(
        self,
        descriptor: PluginDescriptor,
        options: dict[str, Any] | None = None
    ) -> bool:
        """Load a plugin instance from its descriptor."""
        return self._worker.plugin_load(descriptor, options)

    def plugin_start(self, plugin_id: str) -> bool:
        """Start another loaded plugin."""
        return self._worker.plugin_start(plugin_id)

    def plugin_stop(self, plugin_id: str) -> bool:
        """Stop another loaded plugin."""
        return self._worker.plugin_stop(plugin_id)

    def plugin_unload(self, plugin_id: str) -> bool:
        """Unload another plugin."""
        return self._worker.plugin_unload(plugin_id)

    def plugin_status(self, plugin_id: str | None = None) -> Any:
        """Get the status of this plugin or another loaded plugin."""
        return self._worker.plugin_status(plugin_id)

    def plugin_status_all(self) -> dict[str, Any] | None:
        """Get the status of all loaded plugins."""
        return self._worker.plugin_status_all()