"""
Plugin Worker: Subprocess handler for plugin execution.

PluginWorker.run() is the entry point for each plugin subprocess.
It instantiates the plugin, runs lifecycle hooks, and dispatches incoming RPC
and topic/environment callbacks.
"""


import gc
import importlib
import logging
import os
import queue as _queue_mod
import selectors
import sys
import threading
import time
import traceback
from collections.abc import Callable
from multiprocessing.sharedctypes import Synchronized
from multiprocessing.synchronize import Event
from typing import Any, Literal, overload

from parallelazy.gpu_lifetime import (
    LifetimeProbe,
    begin_delivery,
    end_delivery,
    env_flag,
)
from parallelazy.plugin import Plugin, PluginDescriptor, PluginState
from parallelazy.plugin_data import (
    _TOPIC_SHUTDOWN_SENTINEL,
    ENV_MISSING,
    Channel,
    CommandType,
    PendingRequest,
    PluginStartupPhase,
    PluginStatus,
    ProcessStatus,
    Queue,
    QueueDescriptor,
    RequestEnvUpdate,
    RequestPluginCall,
    RequestPluginErrors,
    RequestPluginStart,
    RequestPluginStatus,
    RequestPluginStop,
    RequestTopicList,
    RequestTopicSubscribe,
    RequestTopicUnsubscribe,
    Response,
    Subscriber,
    Subscription,
    _EnvMissing,
    _TopicShutdownSentinel,
)
from parallelazy.plugin_logging import (
    LoggingSession,
    PluginRuntimeSettings,
    configure_worker_logging,
    configure_worker_output,
    default_runtime_settings,
)
from parallelazy.plugin_rpc import PluginRPC
from parallelazy.plugin_transport import (
    _AutoGpuSyncManager,
    _deliver_to_subscribers,
    _GpuSyncEnvelope,
    _inspect_gpu_payload,
    release_device_ipc,
    sanitize_for_ipc_with_info,
)
from parallelazy.utils import init_debugger, is_debugging_enabled

logger = logging.getLogger(__name__)

_SENDER_QUEUE_SIZE = 64


class _TopicSender:
    """Background sender for non-blocking publishes: one thread and one bounded queue per topic.

    Ordering per topic is preserved. When the queue is full, ``put`` blocks, so a
    publisher that outruns its subscribers is still back-pressured.
    """

    _STOP = object()

    def __init__(self, topic: str, deliver: Callable[..., Any]) -> None:
        self.topic = topic
        self._deliver = deliver
        self._queue: _queue_mod.Queue = _queue_mod.Queue(maxsize=_SENDER_QUEUE_SIZE)
        self._thread = threading.Thread(
            target=self._run, name=f"parallelazy-send:{topic}", daemon=True
        )
        self._thread.start()

    def put(self, item: tuple[Any, ...]) -> None:
        self._queue.put(item)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is self._STOP:
                return
            try:
                self._deliver(*item)
            except Exception:
                logger.exception("Non-blocking publish on topic '%s' failed", self.topic)
            finally:
                item = None

    def close(self, timeout: float) -> bool:
        """Deliver everything queued, then stop; True if the thread finished in time."""
        self._queue.put(self._STOP)
        self._thread.join(timeout=timeout)
        return not self._thread.is_alive()


def _set_startup_phase(
    startup_phase: Synchronized | None,
    phase: PluginStartupPhase,
) -> None:
    if startup_phase is not None:
        startup_phase.value = int(phase)


# ============================================================================
# PLUGIN WORKER
# ============================================================================

class PluginWorker:
    """
    Subprocess worker for running a plugin.
    
    PluginWorker.run() is called in a new subprocess and:
    1. Instantiates the plugin
    2. Runs an event loop waiting for requests
    3. Routes requests to command handlers
    4. Sends responses back
    """
    
    @staticmethod
    def run(
        plugin_id: str,
        descriptor_dict: dict[str, Any],
        options: dict[str, Any],
        queue_descriptor: QueueDescriptor,
        initialized: Event,
        runtime_settings: PluginRuntimeSettings | None = None,
        startup_phase: Synchronized | None = None,
        init_error_conn: Any = None,
        stopped: Event | None = None,
        exit_event: Event | None = None,
        exit_timeout: float = 10.0,
    ) -> None:
        """
        Entry point for plugin subprocess.
        
        Args:
            plugin_id: Plugin instance identifier
            descriptor_dict: Serialized plugin descriptor
            options: Plugin options
            queue_descriptor: Queue descriptor for communication
            initialized: Event to signal initialization completion
            runtime_settings: Resolved paths and logging settings for this worker
            startup_phase: Shared startup phase state for manager visibility
            init_error_conn: Optional pipe write-end to report initialization errors
        """
        _set_startup_phase(startup_phase, PluginStartupPhase.PROCESS_STARTED)
        logging_session = None
        output_capture = None
        try:
            runtime_settings = runtime_settings or default_runtime_settings()
            logging_session = configure_worker_logging(runtime_settings, plugin_id)
            if is_debugging_enabled():
                _set_startup_phase(startup_phase, PluginStartupPhase.WAITING_FOR_DEBUGGER)
                init_debugger(plugin_id)
            _set_startup_phase(startup_phase, PluginStartupPhase.INITIALIZING)
            output_capture = configure_worker_output(
                logging.getLogger(),
                display_logs=runtime_settings.display_logs,
            )

            worker = PluginWorker(
                plugin_id,
                descriptor_dict,
                options,
                queue_descriptor,
                initialized,
                runtime_settings=runtime_settings,
                logging_session=logging_session,
                startup_phase=startup_phase,
                stopped=stopped,
                exit_event=exit_event,
                exit_timeout=exit_timeout,
            )
            if init_error_conn is not None:
                try:
                    init_error_conn.close()
                except Exception:
                    pass
                init_error_conn = None
            worker.main()
        except Exception:
            if (
                startup_phase is not None
                and startup_phase.value < PluginStartupPhase.READY
            ):
                _set_startup_phase(startup_phase, PluginStartupPhase.FAILED)
                if init_error_conn is not None:
                    try:
                        init_error_conn.send(traceback.format_exc())
                    except Exception:
                        pass
            raise
        finally:
            if init_error_conn is not None:
                try:
                    init_error_conn.close()
                except Exception:
                    pass
            if output_capture is not None:
                output_capture.close()
            if logging_session is not None:
                logging_session.close()
    
    def __init__(
        self,
        plugin_id: str,
        descriptor_dict: dict[str, Any],
        options: dict[str, Any],
        queue_descriptor: QueueDescriptor,
        initialized: Event,
        runtime_settings: PluginRuntimeSettings | None = None,
        logging_session: LoggingSession | None = None,
        startup_phase: Synchronized | None = None,
        stopped: Event | None = None,
        exit_event: Event | None = None,
        exit_timeout: float = 10.0,
    ):
        """Initialize worker."""

        runtime_settings = runtime_settings or default_runtime_settings()
        owns_logging = logging_session is None
        if logging_session is None:
            logging_session = configure_worker_logging(runtime_settings, plugin_id)

        self.plugin_id = plugin_id
        self.descriptor = PluginDescriptor.from_dict(descriptor_dict)
        self.options = options
        self.work_dir = runtime_settings.work_dir
        self.log_dir = runtime_settings.log_dir
        self.timeout_request = getattr(runtime_settings, "timeout_request", 5.0)
        self._auto_sync_gpu = bool(getattr(runtime_settings, "auto_sync_gpu", False))
        self._debug_gpu_lifetime = bool(
            getattr(runtime_settings, "debug_gpu_lifetime", False)
        ) or env_flag("PARALLELAZY_DEBUG_GPU_LIFETIME")
        self._lifetime_warned: set[str] = set()
        self.lifetime_violations = 0
        self._gpu_sync = _AutoGpuSyncManager()
        self._topic_senders: dict[str, _TopicSender] = {}
        self._topic_senders_lock = threading.Lock()
        self._is_running = False
        self._initialized: Event = initialized
        self._stopped: Event | None = stopped
        self._exit_event: Event | None = exit_event
        self._exit_timeout: float = exit_timeout
        self._parent_pid: int = os.getppid()
        self._startup_phase = startup_phase
        self._logging = logging_session
        self._owns_logging = owns_logging
        
        self.did_start = threading.Event()
        self.did_stop = threading.Event()
        self._stop_requested = threading.Event()
        self._lifecycle = threading.Condition()
        self._start_in_progress = False
        self._start_complete = False
        self._active_callbacks = 0
        
        # Topic subscriptions: topic_name -> Subscription
        self.topic_published: set[str] = set()
        self.topic_subscriptions: dict[str, Subscription] = {}
        self.topic_subscribers: dict[str, dict[str, Subscriber]] = {}
        self._topic_subscriber_snapshots: dict[str, tuple[tuple[str, Subscriber], ...]] = {}
        self._topic_subscribers_lock = threading.RLock()
        self._topic_announce_locks: dict[str, threading.Lock] = {}
        # Env subscriptions: var_name -> callback
        self.env_subscriptions: dict[str, Callable] = {}
        self._env_subscriptions_lock = threading.RLock()
        self._env_initializing: dict[str, list] = {}
        
        # Error log
        self.error_log: list = []
        # Instantiate the plugin
        self.plugin: Plugin | None = None
        # Set once the stopped plugin is dropped (``_release_plugin``); status then reads STOPPED.
        self._plugin_released = False
        
        
        self.main_thread: threading.Thread | None = None

        # Create manager proxy for direct manager access
        channel = Channel(queue_descriptor)
        self.rpc = PluginRPC(
            self.plugin_id,
            channel,
            timeout=self.timeout_request,
            start_listener=False,
            on_disconnect=self._request_stop,
        )

        try:
            self._init_rpc()
            self._init_plugin()
        except Exception:
            if self._owns_logging:
                self._logging.close()
            raise
        
        
        self.rpc.start_listener()  # Start the RPC listener after initialization

    def set_log_formats(
        self,
        file_format: str | None = None,
        console_format: str | None = None,
    ) -> None:
        """Change this worker's file and/or console log format."""
        self._logging.set_formats(file_format, console_format)


    ## ========================================================================
    # Worker Main Loop
    # ========================================================================

    def _record_error(
        self,
        error: Exception,
        source: str,
        set_error_state: bool = False,
    ) -> None:
        """Record an error in error_log, optionally mark ERROR state, and invoke plugin.on_error."""
        self.error_log.append(str(error))
        plugin = self.plugin
        if plugin is None:
            return
        if set_error_state:
            plugin.state = PluginState.ERROR
        on_error = getattr(plugin, "on_error", None)
        if callable(on_error):
            try:
                on_error(error, source=source)
            except Exception:
                logger.error(
                    "Error inside plugin.on_error (source=%s)",
                    source,
                    exc_info=True,
                )

    def main(self) -> None:
        """Run plugin work on the process main thread, then await shutdown."""
        logger.info("Worker started")
        cmds = list(self.rpc.command_handlers.keys())
        logger.debug("Registered commands: %s", cmds)

        self.main_thread = threading.current_thread()
        self._is_running = True
        _set_startup_phase(self._startup_phase, PluginStartupPhase.READY)
        self._initialized.set()  # Signal to manager that initialization is complete
        try:
            with self._lifecycle:
                self._lifecycle.wait_for(
                    lambda: self._start_complete or self._stop_requested.is_set()
                )
                run_main = self._start_complete and not self._stop_requested.is_set()

            if run_main and self.plugin is not None:
                logger.debug("Plugin main started")
                try:
                    self.plugin.main()
                except KeyboardInterrupt:
                    logger.info("Plugin interrupted")
                    self._request_stop()
                except Exception as e:
                    logger.error("Plugin error in main: %s", e, exc_info=True)
                    self._record_error(e, source="main", set_error_state=True)

            self._stop_requested.wait()
            self._finish_stop()
            self._wait_for_exit()
        finally:
            logger.info("Worker stopped")
            self.shutdown()

    def _wait_for_exit(self) -> None:
        """Wait for the manager's unload barrier (with timeout) so sibling workers can release IPC handles."""
        if self._exit_event is None:
            return
        deadline = time.monotonic() + max(0.0, self._exit_timeout)
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                if self._exit_event.wait(timeout=min(0.1, remaining)):
                    break
                if self._parent_pid is not None and os.getppid() != self._parent_pid:
                    break
        except KeyboardInterrupt:
            pass

    def wait_for_stop(self, timeout: float | None = None) -> bool:
        """Wait until a stop has been requested; useful inside a blocking main()."""
        return self._stop_requested.wait(timeout)

    def _request_stop(self) -> None:
        with self._lifecycle:
            first_request = not self._stop_requested.is_set()
            self._stop_requested.set()
            self._is_running = False
            if self.plugin is not None:
                self.plugin._is_running = False
            self._lifecycle.notify_all()

        if first_request:
            self.rpc.stop_accepting_commands()
            self.did_start.set()

    def _finish_stop(self) -> None:
        with self._lifecycle:
            self._lifecycle.wait_for(lambda: not self._start_in_progress)

        self.rpc.wait_for_commands(exclude=(CommandType.PLUGIN_STOP,))
        self._quiesce_topic_listeners()

        try:
            if self.plugin is not None:
                self.plugin.on_stop()
        except Exception as e:
            logger.error(f"Failed to stop plugin: {e}", exc_info=True)
            self._record_error(e, source="on_stop")

        self._close_topic_senders(timeout=min(self.timeout_request, 5.0))
        self._gpu_sync.drain_and_clear(
            timeout=min(self.timeout_request, 5.0),
            log=logger,
        )
        release_device_ipc()
        self._release_plugin()

        with self._lifecycle:
            self.did_stop.set()
            if self._stopped is not None:
                self._stopped.set()
            self._lifecycle.notify_all()

        # Let stop handlers send their responses before closing the channel.
        self.rpc.drain_commands()

    def _quiesce_topic_listeners(self) -> None:
        """Wake topic listener threads, wait for active callbacks, then join the threads.

        A method of its own so no local reference to the subscriptions (whose callbacks are
        bound to the plugin) outlives it and keeps the plugin alive past ``_release_plugin``.
        """
        woken_subscriptions = self._wake_topic_listeners()
        with self._lifecycle:
            self._lifecycle.wait_for(lambda: self._active_callbacks == 0)
        current_thread = threading.current_thread()
        for subscription in woken_subscriptions:
            thread = getattr(subscription, "thread", None)
            if thread is not None and thread.is_alive() and thread is not current_thread:
                thread.join(timeout=0.5)

    def _release_plugin(self) -> None:
        """Drop every reference this worker holds to the stopped plugin, then collect.

        Tensors the plugin received over IPC (e.g. CUDA tensors kept in its state) are freed
        here, before the stop is confirmed. The manager opens the exit barrier only once every
        worker has confirmed, so producers are still alive when consumers release, and PyTorch
        no longer warns that a producer exited before all shared CUDA tensors were released.
        Topic subscriptions and env callbacks are bound to the plugin, so they go too.
        """
        with self._lifecycle:
            plugin, self.plugin = self.plugin, None
            self._plugin_released = True
        if plugin is not None:
            plugin._is_running = False
            plugin.state = PluginState.STOPPED
        self._close_topic_subscriptions()
        with self._env_subscriptions_lock:
            self.env_subscriptions.clear()
        del plugin
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            try:
                torch.cuda.ipc_collect()
            except Exception:
                logger.debug("torch.cuda.ipc_collect failed during plugin release", exc_info=True)

    def _wake_topic_listeners(self) -> list[Subscription]:
        with self._topic_subscribers_lock:
            items = list(self.topic_subscriptions.items())
        for topic, subscription in items:
            try:
                if hasattr(subscription, "signal_stop"):
                    subscription.signal_stop()
                else:
                    subscription.queue.put(_TOPIC_SHUTDOWN_SENTINEL)
            except Exception as e:
                logger.error(f"Error waking topic listener for '{topic}': {e}")
        return [subscription for _topic, subscription in items]

    def start(self) -> bool:
        """Start the plugin once; the worker's main thread invokes plugin.main()."""
        with self._lifecycle:
            if self._stop_requested.is_set():
                return False
            if self._start_complete:
                return True
            if self._start_in_progress:
                raise RuntimeError(f"Plugin {self.plugin_id} is already starting")
            self._start_in_progress = True

        assert self.plugin is not None
        try:
            self.plugin.on_start()
        except Exception as e:
            logger.error(f"Failed to start plugin: {e}", exc_info=True)
            self._record_error(e, source="on_start", set_error_state=True)
            with self._lifecycle:
                self._start_in_progress = False
                self._lifecycle.notify_all()
            raise

        with self._lifecycle:
            self._start_in_progress = False
            if not self._stop_requested.is_set():
                self._start_complete = True
                self.plugin._is_running = True
                self.plugin.state = PluginState.RUNNING
            self.did_start.set()
            self._lifecycle.notify_all()
            return self._start_complete

    def stop(self, wait: bool = False) -> bool:
        """Request plugin shutdown, optionally waiting for on_stop() to finish."""
        self._request_stop()
        if wait and threading.current_thread() is not self.main_thread:
            self.did_stop.wait()
        return True

    def _close_topic_subscriptions(self) -> None:
        """Close and forget every topic subscription and subscriber (idempotent)."""
        with self._topic_subscribers_lock:
            subscriptions = list(self.topic_subscriptions.values())
            self.topic_subscriptions.clear()
            subscriber_groups = list(self.topic_subscribers.values())
            self.topic_subscribers.clear()
            self._topic_subscriber_snapshots.clear()

        current_thread = threading.current_thread()
        for subscription in subscriptions:
            try:
                if hasattr(subscription, "signal_stop"):
                    subscription.signal_stop()
                thread = getattr(subscription, "thread", None)
                if thread is not None and thread.is_alive() and thread is not current_thread:
                    thread.join(timeout=0.5)
                if hasattr(subscription, "close"):
                    subscription.close()
            except Exception as e:
                logger.debug("Error closing topic subscription during shutdown: %s", e)

        for subs in subscriber_groups:
            for sub in subs.values():
                try:
                    sub.close()
                except Exception as e:
                    logger.debug("Error closing topic subscriber during shutdown: %s", e)

    def shutdown(self) -> None:
        """Clean up resources after lifecycle hooks and accepted RPCs complete."""
        logger.info("Worker shutting down")
        self._close_topic_senders(timeout=min(self.timeout_request, 5.0))
        self._is_running = False
        if self.plugin is not None:
            self.plugin._is_running = False
            self.plugin.state = PluginState.STOPPED

        self._close_topic_subscriptions()

        try:
            self.rpc.shutdown()
        except Exception as e:
            logger.error(f"Error closing RPC: {e}", exc_info=True)
        finally:
            if self._owns_logging:
                self._logging.close()
    ## ========================================================================
    # Initialization
    # ========================================================================

    def _init_plugin(self) -> None:
        """Instantiate plugin from descriptor."""
        try:
            # Import plugin class
            
            module = importlib.import_module(self.descriptor.package)
            plugin_class: type[Plugin] = getattr(module, self.descriptor.class_name)
            

            # Instantiate plugin with proxy
            self.plugin = plugin_class(self, self.plugin_id, self.options )
            logger.info("Plugin instantiated")
        except Exception as e:
            logger.error("Failed to initialize plugin: %s", e)
            raise

    def _init_rpc(self) -> None:
        """Register worker-side RPC command handlers."""
        try:
            self.rpc.on_request(CommandType.PLUGIN_START, self._respond_start)
            self.rpc.on_request(CommandType.PLUGIN_STOP, self._respond_stop)
            self.rpc.on_request(CommandType.PLUGIN_CALL, self._respond_call)
            self.rpc.on_request(CommandType.PLUGIN_STATUS, self._respond_status)
            self.rpc.on_request(CommandType.PLUGIN_ERRORS, self._respond_errors)
            
            self.rpc.on_request(CommandType.ENV_UPDATE, self._respond_env_update)
            
            self.rpc.on_request(CommandType.TOPIC_SUBSCRIBE, self._respond_topic_subscribe)
            self.rpc.on_request(CommandType.TOPIC_UNSUBSCRIBE, self._respond_topic_unsubscribe)
            self.rpc.on_request(CommandType.TOPIC_LIST, self._request_topic_list)

        except Exception as e:
            logger.error(f"Failed to init RPC: {e}")
            raise
    
    
    

    # ========================================================================
    # Commands to send
    # ========================================================================

    def _resolve_timeout(self, timeout: float | None) -> float | None:
        return self.timeout_request if timeout is None else timeout

    def _wait_response(
        self,
        pending: PendingRequest,
        action: str,
        timeout: float | None = None,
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

    def _await_rpc(
        self,
        pending: PendingRequest,
        action: str,
        default: Any = None,
        timeout: float | None = None,
    ) -> Any:
        response = self._wait_response(pending, action, timeout=timeout)
        return default if response is None else response.result

    def plugin_call(
        self,
        plugin_id: str,
        method_name: str,
        *args,
        wait: bool = True,
        timeout: float | None = None,
        **kwargs,
    ) -> PendingRequest | Any:
        """Invoke a method on the plugin via RPC."""
        pending: PendingRequest = self.rpc.plugin_call(plugin_id, method_name, *args, **kwargs)
        if not wait:
            return pending
        return self._await_rpc(
            pending,
            f"calling plugin method '{method_name}' on '{plugin_id}'",
            default=None,
            timeout=timeout,
        )

    @overload
    def plugin_load(
        self,
        descriptor: PluginDescriptor,
        options: dict[str, Any] | None = None,
        wait: Literal[True] = True,
        timeout: float | None = None,
    ) -> bool: ...

    @overload
    def plugin_load(
        self,
        descriptor: PluginDescriptor,
        options: dict[str, Any] | None = None,
        *,
        wait: Literal[False],
        timeout: float | None = None,
    ) -> PendingRequest: ...

    @overload
    def plugin_load(
        self,
        descriptor: PluginDescriptor,
        options: dict[str, Any] | None,
        wait: Literal[False],
        timeout: float | None = None,
    ) -> PendingRequest: ...

    def plugin_load(
        self,
        descriptor: PluginDescriptor,
        options: dict[str, Any] | None = None,
        wait: bool = True,
        timeout: float | None = None,
    ) -> PendingRequest | bool:
        """Ask the manager to load a plugin instance described by descriptor."""
        pending = self.rpc.plugin_load(descriptor, options)
        if not wait:
            return pending
        return self._await_rpc(
            pending,
            f"loading plugin '{descriptor.name}'",
            default=False,
            timeout=timeout,
        )

    @overload
    def plugin_start(
        self,
        plugin_id: str,
        wait: Literal[True] = True,
        timeout: float | None = None,
    ) -> bool: ...

    @overload
    def plugin_start(
        self,
        plugin_id: str,
        wait: Literal[False],
        timeout: float | None = None,
    ) -> PendingRequest: ...

    def plugin_start(
        self,
        plugin_id: str,
        wait: bool = True,
        timeout: float | None = None,
    ) -> PendingRequest | bool:
        """Ask the manager to start another plugin."""
        pending = self.rpc.plugin_start(plugin_id)
        if not wait:
            return pending
        return self._await_rpc(
            pending,
            f"starting plugin '{plugin_id}'",
            default=False,
            timeout=timeout,
        )

    @overload
    def plugin_stop(
        self,
        plugin_id: str,
        wait: Literal[True] = True,
        timeout: float | None = None,
    ) -> bool: ...

    @overload
    def plugin_stop(
        self,
        plugin_id: str,
        wait: Literal[False],
        timeout: float | None = None,
    ) -> PendingRequest: ...

    def plugin_stop(
        self,
        plugin_id: str,
        wait: bool = True,
        timeout: float | None = None,
    ) -> PendingRequest | bool:
        """Ask the manager to stop another plugin."""
        pending = self.rpc.plugin_stop(plugin_id)
        if not wait:
            return pending
        return self._await_rpc(
            pending,
            f"stopping plugin '{plugin_id}'",
            default=False,
            timeout=timeout,
        )

    @overload
    def plugin_unload(
        self,
        plugin_id: str,
        wait: Literal[True] = True,
        timeout: float | None = None,
    ) -> bool: ...

    @overload
    def plugin_unload(
        self,
        plugin_id: str,
        wait: Literal[False],
        timeout: float | None = None,
    ) -> PendingRequest: ...

    def plugin_unload(
        self,
        plugin_id: str,
        wait: bool = True,
        timeout: float | None = None,
    ) -> PendingRequest | bool:
        """Ask the manager to unload another plugin."""
        pending = self.rpc.plugin_unload(plugin_id)
        if not wait:
            return pending
        return self._await_rpc(
            pending,
            f"unloading plugin '{plugin_id}'",
            default=False,
            timeout=timeout,
        )

    def plugin_status(
        self,
        plugin_id: str | None = None,
        timeout: float | None = None,
    ) -> ProcessStatus | None:
        """Get the status of this plugin or another loaded plugin."""
        pending: PendingRequest = self.rpc.plugin_status(plugin_id)
        return self._await_rpc(
            pending,
            f"getting status for plugin '{plugin_id}'",
            default=None,
            timeout=timeout,
        )

    def plugin_status_all(self, timeout: float | None = None) -> dict[str, ProcessStatus] | None:
        """Get the status of all loaded plugins."""
        pending: PendingRequest = self.rpc.plugin_status_all()
        return self._await_rpc(
            pending,
            "getting all plugin statuses",
            default=None,
            timeout=timeout,
        )

    def plugin_errors(
        self,
        plugin_id: str | None = None,
        timeout: float | None = None,
    ) -> list:
        """Get recorded error messages for this plugin or another plugin."""
        if plugin_id is None or plugin_id == self.plugin_id:
            return list(self.error_log)
        pending: PendingRequest = self.rpc.plugin_errors(plugin_id)
        result = self._await_rpc(
            pending,
            f"getting errors for plugin '{plugin_id}'",
            default=None,
            timeout=timeout,
        )
        return list(result or [])


    """Commands that plugin can send to manager or other plugins.
        > ENV_SET = "env_set"
        > ENV_GET = "env_get"
        > ENV_GET_ALL = "env_get_all"
        > ENV_SUBSCRIBE = "env_subscribe"
        > ENV_UNSUBSCRIBE = "env_unsubscribe"
    """
    @overload
    def env_set(
        self,
        var_name: str,
        value: Any,
        wait: Literal[True] = True,
        timeout: float | None = None,
    ) -> bool: ...

    @overload
    def env_set(
        self,
        var_name: str,
        value: Any,
        wait: Literal[False],
        timeout: float | None = None,
    ) -> PendingRequest: ...

    @overload
    def env_set(
        self,
        var_name: str,
        value: Any,
        wait: bool = True,
        timeout: float | None = None,
    ) -> PendingRequest | bool: ...

    def env_set(
        self,
        var_name: str,
        value: Any,
        wait: bool = True,
        timeout: float | None = None,
    ) -> PendingRequest | bool:
        """Set an environment variable."""
        pending: PendingRequest = self.rpc.env_set(var_name, value)
        if not wait:
            return pending
        return self._await_rpc(
            pending,
            f"setting env variable '{var_name}'",
            default=False,
            timeout=timeout,
        )
    
    def env_get(
        self,
        var_name: str,
        default: Any = None,
        wait: bool = True,
        timeout: float | None = None,
    ) -> PendingRequest | Any:
        """Get an environment variable."""
        pending: PendingRequest = self.rpc.env_get(var_name)
        if not wait:
            return pending
        result = self._await_rpc(
            pending,
            f"getting env variable '{var_name}'",
            default=ENV_MISSING,
            timeout=timeout,
        )
        if isinstance(result, _EnvMissing):
            return default
        return result
    
    def env_get_all(
        self,
        wait: bool = True,
        timeout: float | None = None,
    ) -> PendingRequest | dict[str, Any] | None:
        """Get all environment variables."""
        pending: PendingRequest = self.rpc.env_get_all()
        if not wait:
            return pending
        return self._await_rpc(
            pending,
            "getting all env variables",
            default=None,
            timeout=timeout,
        )
    
    def env_subscribe(
        self,
        var_name: str,
        callback: Callable,
        timeout: float | None = None,
    ) -> bool:
        """Subscribe to environment updates and invoke callback with the value."""
        env_lock = self._env_subscriptions_lock
        with env_lock:
            self._env_initializing[var_name] = []

        response = self._wait_response(
            self.rpc.env_subscribe(var_name),
            f"subscribing to env variable '{var_name}'",
            timeout=timeout,
        )
        if response is None:
            with env_lock:
                self._env_initializing.pop(var_name, None)
            return False

        initial = self._wait_response(
            self.rpc.env_get(var_name),
            f"fetching initial value for env variable '{var_name}'",
            timeout=timeout,
        )
        if initial is None:
            with env_lock:
                self._env_initializing.pop(var_name, None)
            try:
                self.rpc.env_unsubscribe(var_name)
            except Exception:
                pass
            return False

        initial_value = None if isinstance(initial.result, _EnvMissing) else initial.result
        try:
            callback(initial_value)
        except Exception as e:
            logger.error("Error in env '%s' callback: %s", var_name, e, exc_info=True)
            self._record_error(e, source=f"env:{var_name}")

        while True:
            with env_lock:
                queued = self._env_initializing.get(var_name)
                if not queued:
                    self._env_initializing.pop(var_name, None)
                    self.env_subscriptions[var_name] = callback
                    break
                batch = list(queued)
                queued.clear()
            for val in batch:
                try:
                    callback(val)
                except Exception as e:
                    logger.error("Error in env '%s' callback: %s", var_name, e, exc_info=True)
                    self._record_error(e, source=f"env:{var_name}")

        return True
    
    @overload
    def env_unsubscribe(
        self,
        var_name: str,
        wait: Literal[True] = True,
        timeout: float | None = None,
    ) -> bool: ...

    @overload
    def env_unsubscribe(
        self,
        var_name: str,
        wait: Literal[False],
        timeout: float | None = None,
    ) -> PendingRequest: ...

    def env_unsubscribe(
        self,
        var_name: str,
        wait: bool = True,
        timeout: float | None = None,
    ) -> PendingRequest | bool:
        """Unsubscribe from an environment variable."""
        pending: PendingRequest = self.rpc.env_unsubscribe(var_name)
        if not wait:
            return pending
        if (
            self._wait_response(
                pending,
                f"unsubscribing from env variable '{var_name}'",
                timeout=timeout,
            )
            is None
        ):
            return False

        with self._env_subscriptions_lock:
            self.env_subscriptions.pop(var_name, None)
            self._env_initializing.pop(var_name, None)
        return True

    def topic_subscribe(
        self,
        topic: str,
        callback: Callable,
        timeout: float | None = None,
    ) -> bool:
        """Subscribe to a topic."""
        subscription = Subscription(topic, callback)

        desc = subscription.queue.send_descriptor()
        subscriber = Subscriber(self.plugin_id, topic, desc)

        pending: PendingRequest = self.rpc.topic_subscribe(subscriber)
        subscription.queue.close_sender()
        response = self._wait_response(
            pending,
            f"subscribing to topic '{topic}'",
            timeout=timeout,
        )
        if response is None:
            subscription.close()
            return False
        if response.result:
            subscription.thread = threading.Thread(target=self._topic_listener, args=(topic,), daemon=True)
            with self._topic_subscribers_lock:
                previous = self.topic_subscriptions.get(topic)
                self.topic_subscriptions[topic] = subscription
            if previous is not None and previous is not subscription:
                previous.signal_stop()
                if (
                    previous.thread is not None
                    and previous.thread.is_alive()
                    and threading.current_thread() is not previous.thread
                ):
                    previous.thread.join(timeout=1.0)
                previous.close()
            subscription.thread.start()
        else:
            subscription.close()
        return response.result
    
    def topic_unsubscribe(
        self,
        topic: str,
        timeout: float | None = None,
    ) -> bool:
        """Unsubscribe from a topic."""
        with self._topic_subscribers_lock:
            subscription = self.topic_subscriptions.get(topic)
        if subscription is None:
            logger.warning("Not subscribed to topic '%s'", topic)
            return True
        
        subscriber = Subscriber(self.plugin_id, topic, QueueDescriptor())

        response = self._wait_response(
            self.rpc.topic_unsubscribe(subscriber),
            f"unsubscribing from topic '{topic}'",
            timeout=timeout,
        )
        if response is None:
            return False
        
        if response.result:
            with self._topic_subscribers_lock:
                self.topic_subscriptions.pop(topic, None)
            subscription.signal_stop()
            if subscription.thread is not None and subscription.thread.is_alive():
                subscription.thread.join(timeout=1.0)
            subscription.close()

        return response.result


    @overload
    def topic_list(
        self,
        plugin_id: str | None = None,
        wait: Literal[True] = True,
        timeout: float | None = None,
    ) -> list[str]: ...

    @overload
    def topic_list(
        self,
        plugin_id: str | None = None,
        *,
        wait: Literal[False],
        timeout: float | None = None,
    ) -> PendingRequest: ...

    @overload
    def topic_list(
        self,
        plugin_id: str | None,
        wait: Literal[False],
        timeout: float | None = None,
    ) -> PendingRequest: ...

    def topic_list(
        self,
        plugin_id: str | None = None,
        wait: bool = True,
        timeout: float | None = None,
    ) -> PendingRequest | list[str]:
        """List available topics."""
        pending: PendingRequest = self.rpc.topic_list(plugin_id=plugin_id)
        if not wait:
            return pending
        return self._await_rpc(
            pending,
            "listing topics",
            default=None,
            timeout=timeout,
        )
    

    def _get_topic_announce_lock(self, topic: str) -> threading.Lock:
        with self._topic_subscribers_lock:
            lock = self._topic_announce_locks.get(topic)
            if lock is None:
                lock = threading.Lock()
                self._topic_announce_locks[topic] = lock
            return lock

    def topic_announce(self, topic: str, timeout: float | None = None) -> bool:
        """Announce a topic to manager and sync subscribers."""
        # Fast path: already announced
        with self._topic_subscribers_lock:
            if topic in self.topic_published:
                return True

        # Serialize concurrent first-time announcements for the same topic
        with self._get_topic_announce_lock(topic):
            with self._topic_subscribers_lock:
                if topic in self.topic_published:
                    return True

            response = self._wait_response(
                self.rpc.topic_announce(topic),
                f"announcing topic '{topic}'",
                timeout=timeout,
            )
            if response is None:
                return False

            manager_subscribers: dict[str, Subscriber] = response.result or {}

            with self._topic_subscribers_lock:
                if topic not in self.topic_subscribers:
                    self.topic_subscribers[topic] = {}
                topic_subscribers = self.topic_subscribers[topic]
                self.topic_published.add(topic)
                for sub in manager_subscribers.values():
                    if sub.plugin_id not in topic_subscribers:
                        sub.queue = Queue(sub.queue_descriptor)
                        topic_subscribers[sub.plugin_id] = sub
                    else:
                        sub.close()
                self._topic_subscriber_snapshots[topic] = tuple(topic_subscribers.items())

            return True

    def drain_gpu_sync(
        self,
        timeout: float = 30.0,
        *,
        synchronize: bool = False,
    ) -> bool:
        """Wait for all transparent GPU topic-sync pools to drain within ``timeout``."""
        return self._gpu_sync.drain(timeout=timeout, synchronize=synchronize)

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
        if topic not in self.topic_published:
            if not self.topic_announce(topic):
                return 0

        subscribers = self._topic_subscriber_snapshots.get(topic)
        if subscribers is None:
            with self._topic_subscribers_lock:
                subscribers = tuple(self.topic_subscribers.get(topic, {}).items())
                self._topic_subscriber_snapshots[topic] = subscribers
        if not subscribers:
            return 0

        data, has_tensor = sanitize_for_ipc_with_info(data, probe_cuda_ipc=False)

        effective_sync = self._auto_sync_gpu if sync_gpu is None else sync_gpu
        wrap_for_subscriber = (
            self._gpu_sync.prepare_wrapper(
                topic,
                data,
                has_tensor=has_tensor,
                stream=stream,
                sync_key=sync_key,
            )
            if effective_sync and has_tensor
            else None
        )

        if not block:
            # Events are recorded later, on the sender thread: pin them to the stream
            # that is current here, so they order after the work that produced data.
            if wrap_for_subscriber is not None:
                wrap_for_subscriber.pin_current_stream()
            self._topic_sender(topic).put((topic, data, subscribers, has_tensor, wrap_for_subscriber))
            return len(subscribers)

        return self._deliver_and_evict(topic, data, subscribers, has_tensor, wrap_for_subscriber)

    def _topic_sender(self, topic: str) -> _TopicSender:
        if not hasattr(self, "_topic_senders_lock"):
            self._topic_senders_lock = threading.Lock()
            self._topic_senders = {}
        with self._topic_senders_lock:
            sender = self._topic_senders.get(topic)
            if sender is None:
                sender = _TopicSender(topic, self._deliver_and_evict)
                self._topic_senders[topic] = sender
            return sender

    def _close_topic_senders(self, timeout: float) -> None:
        if not hasattr(self, "_topic_senders_lock"):
            return
        with self._topic_senders_lock:
            senders = list(self._topic_senders.values())
            self._topic_senders.clear()
        deadline = time.monotonic() + max(0.0, timeout)
        for sender in senders:
            if not sender.close(timeout=max(0.0, deadline - time.monotonic())):
                logger.warning("Sender thread for topic '%s' did not finish in time", sender.topic)

    def _deliver_and_evict(
        self,
        topic: str,
        data: Any,
        subscribers: Any,
        has_tensor: bool,
        wrap_for_subscriber: Any,
    ) -> int:
        delivered, dead_ids = _deliver_to_subscribers(
            topic,
            data,
            subscribers,
            logger,
            has_tensor=has_tensor,
            wrap_for_subscriber=wrap_for_subscriber,
        )

        if dead_ids:
            with self._topic_subscribers_lock:
                topic_subs = self.topic_subscribers.get(topic)
                if topic_subs is not None:
                    for sub_id in dead_ids:
                        removed = topic_subs.pop(sub_id, None)
                        if removed is not None:
                            removed.close()
                    self._topic_subscriber_snapshots[topic] = tuple(topic_subs.items())
            for sub_id in dead_ids:
                self._gpu_sync.drop_subscriber(sub_id)

        return delivered
    
    

    # ========================================================================
    # On Command Recievd
    # ========================================================================
    
    def _respond_start(self, rpc: PluginRPC, req: RequestPluginStart) -> bool:
        """Start plugin."""
        return self.start()
    
    def _respond_stop(self, rpc: PluginRPC, req: RequestPluginStop) -> bool:
        """Stop plugin."""
        return self.stop(wait=True)
    
    
    def _respond_status(self, rpc: PluginRPC, req: RequestPluginStatus) -> PluginStatus:
        """Get plugin status."""
        with self._topic_subscribers_lock:
            num_subscription = len(self.topic_subscriptions)
            num_subscribers = sum(len(subs) for subs in self.topic_subscribers.values())
            num_published = len(self.topic_published)
        num_errors = len(self.error_log)

        if self.plugin is not None:
            state = str(self.plugin.state)
        else:
            state = str(PluginState.STOPPED if self._plugin_released else PluginState.ERROR)
        is_running = self.plugin.is_running if self.plugin is not None else False
        status = PluginStatus(
            plugin_id=self.plugin_id,
            state=state,
            is_running=is_running,
            subscriptions=num_subscription,
            subscribers=num_subscribers,
            published=num_published,
            errors=num_errors
        )
        return status
    
    def _respond_errors(self, rpc: PluginRPC, req: RequestPluginErrors) -> list:
        """Get error log."""
        return self.error_log.copy()
    

    def _respond_call(self, rpc: PluginRPC, req: RequestPluginCall) -> Any:
        """Invoke service method on plugin via reflection."""
        if self._stop_requested.is_set():
            raise RuntimeError(f"Plugin {self.plugin_id} is stopping")
        method_name = req.method_name
        if method_name is None:
            raise ValueError("Missing method_name in plugin_call request")
        args = req.args or ()
        kwargs = req.kwargs or {}
        
        method = getattr(self.plugin, method_name)
        
        try:
            result = method(*args, **kwargs)
        except Exception as e:
            self._record_error(e, source=f"rpc:{method_name}")
            raise

        return result
            


    
    def _respond_env_update(self, rpc: PluginRPC, req: RequestEnvUpdate) -> bool:
        """Receive environment variable change notification."""
        var_name = req.name
        if var_name is None:
            return False
        with self._env_subscriptions_lock:
            if var_name in self._env_initializing:
                self._env_initializing[var_name].append(req.value)
                return True
            callback = self.env_subscriptions.get(var_name)
        if callback is None:
            return True
        try:
            self._invoke_callback(callback, req.value)
        except Exception as e:
            logger.error("Error in env '%s' callback: %s", var_name, e, exc_info=True)
            self._record_error(e, source=f"env:{var_name}")
            return False
        return True

    def _invoke_callback(self, callback: Callable, *args) -> None:
        with self._lifecycle:
            if self._stop_requested.is_set():
                return
            self._active_callbacks += 1
        try:
            callback(*args)
        finally:
            with self._lifecycle:
                self._active_callbacks -= 1
                if self._active_callbacks == 0 and self._stop_requested.is_set():
                    self._lifecycle.notify_all()


    # ========================================================================
    # Topic Subscription Handling
    # ========================================================================
    
    def _topic_listener(self, topic: str) -> None:
        """Background thread: listen for messages from topic subscriptions. one thread each"""
        self.did_start.wait()  # Ensure plugin has started before processing messages
        with self._topic_subscribers_lock:
            registered = self.topic_subscriptions.get(topic)
        if registered is None:
            return

        wakeup_r = getattr(registered, "_wakeup_r", None)
        receiver = getattr(registered.queue, "receiver", None)
        recv_conn = receiver._conn if receiver is not None else None
        selector = None
        if wakeup_r is not None and recv_conn is not None:
            selector = selectors.DefaultSelector()
            try:
                selector.register(recv_conn, selectors.EVENT_READ, data="data")
                selector.register(wakeup_r, selectors.EVENT_READ, data="stop")
            except Exception:
                selector.close()
                selector = None

        try:
            while True:
                if self._is_running is False or getattr(registered, "_stopped", False):
                    logger.info("Worker stopping, exiting topic listener for '%s'", topic)
                    break

                # Lock-free check: subscription still registered
                if self.topic_subscriptions.get(topic) is not registered:
                    logger.info(f"Subscription for topic '{topic}' no longer registered, stopping listener thread")
                    break

                # pull data from subscription queue using reusable selector
                try:
                    if selector is not None:
                        events = selector.select()
                        if any(key.data == "stop" for key, _ in events):
                            logger.info("Received shutdown signal for topic '%s'", topic)
                            break
                    data = registered.queue.get()  # Blocking wait for new data
                    if isinstance(data, _TopicShutdownSentinel):
                        logger.info("Received shutdown sentinel for topic '%s'", topic)
                        break
                except ValueError as e:
                    if registered.queue.closed():
                        logger.info(f"Subscription for topic '{topic}' queue closed, stopping listener thread")
                        break
                    else:
                        logger.error(f"Error getting data from topic '{topic}' queue: {e}")
                        self.error_log.append(str(e))
                        continue
                except (EOFError, OSError) as e:
                    logger.info(
                        "Subscription for topic '%s' closed, stopping listener thread: %s",
                        topic,
                        e,
                    )
                    break
                except Exception as e:
                    logger.error(f"Error in topic '{topic}' listener: {e}", exc_info=True)
                    self.error_log.append(str(e))
                    continue

                # Call the plugin's callback with the new data
                try:
                    if isinstance(data, _GpuSyncEnvelope):
                        sync_event = data.event
                        payload = data.payload
                        data = None
                        sync_event.wait_stream()
                        probe = (
                            LifetimeProbe(_inspect_gpu_payload(payload)[1])
                            if getattr(self, "_debug_gpu_lifetime", False)
                            else None
                        )
                        delivery = begin_delivery(sync_event, topic)
                        completed = False
                        try:
                            self._invoke_callback(registered.callback, payload)
                            completed = True
                        finally:
                            end_delivery()
                            payload = None
                            if delivery.lease is None:
                                sync_event.clear()
                                if probe is not None and completed:
                                    self._check_lifetime(probe, topic)
                            sync_event = delivery = probe = None
                    else:
                        self._invoke_callback(registered.callback, data)
                except Exception as e:
                    logger.error(
                        "Error in topic '%s' callback: %s",
                        topic,
                        e,
                        exc_info=True,
                    )
                    self._record_error(e, source=f"topic:{topic}")
                    continue
        finally:
            data = None
            if selector is not None:
                selector.close()
    
    def _check_lifetime(self, probe: LifetimeProbe, topic: str) -> None:
        """Debug mode: warn when received tensors outlive a callback that released them."""
        leaked = probe.leaked()
        if not leaked:
            return
        self.lifetime_violations = getattr(self, "lifetime_violations", 0) + 1
        warned = self.__dict__.setdefault("_lifetime_warned", set())
        if topic in warned:
            return
        warned.add(topic)
        logger.warning(
            "Topic '%s': %d received GPU tensor(s) are still referenced after the callback "
            "returned, but the sync_gpu message was released, so the producer may overwrite "
            "them. Clone them inside the callback, or hold the message with "
            "self.topic_retain() and release the lease when done. (Reported once per topic.)",
            topic,
            leaked,
        )

    def _respond_topic_subscribe(self, rpc: PluginRPC, req: RequestTopicSubscribe) -> bool:
        """Handle topic subscribe request."""
        plugin_id = req.sender
        sub = req.subscriber
        if plugin_id is None or sub is None:
            return False
        topic = sub.topic
        sub.queue = Queue(sub.queue_descriptor)
        
        with self._topic_subscribers_lock:
            if topic not in self.topic_subscribers:
                self.topic_subscribers[topic] = {}
            previous = self.topic_subscribers[topic].get(plugin_id)
            self.topic_subscribers[topic][plugin_id] = sub
            self._topic_subscriber_snapshots[topic] = tuple(self.topic_subscribers[topic].items())
        if previous is not None and previous is not sub:
            previous.close()

        # logger.info('_respond: topic_subscribers: %s', self.topic_subscribers)

        return True
    
    def _respond_topic_unsubscribe(self, rpc: PluginRPC, req: RequestTopicUnsubscribe) -> bool:
        """Handle topic unsubscribe request."""
        plugin_id = req.sender
        sub_req = req.subscriber
        if plugin_id is None or sub_req is None:
            return False
        topic = sub_req.topic

        with self._topic_subscribers_lock:
            if topic not in self.topic_subscribers:
                return True
            if plugin_id not in self.topic_subscribers[topic]:
                return True
            sub = self.topic_subscribers[topic].pop(plugin_id)
            self._topic_subscriber_snapshots[topic] = tuple(self.topic_subscribers[topic].items())
            still_subscribed = any(
                plugin_id in subs for subs in self.topic_subscribers.values()
            )
        
        try:
            sub.close()
        except Exception as e:
            logger.info(f"Error closing queue for topic '{topic}': {e}", exc_info=True)

        self._gpu_sync.drop_subscriber(
            plugin_id, topic=topic if still_subscribed else None
        )

        return True
    
    def _request_topic_list(self, rpc: PluginRPC, req: RequestTopicList) -> list:
        """Handle topic list request."""
        with self._topic_subscribers_lock:
            return sorted(self.topic_published)
    
