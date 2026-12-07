"""Workers release plugin-held IPC tensors before the exit barrier opens.

A consumer that keeps a received CUDA tensor in plugin state used to free it only at process
teardown. The manager releases every worker's exit barrier at once, so the producer could exit
first and PyTorch warned "Producer process has been terminated before all shared CUDA tensors
released" (stderr of the producer process).
"""

from __future__ import annotations

import atexit
import tempfile
import threading
import time
from typing import Any

import pytest
import torch

from parallelazy import Plugin
from tests.helpers import make_manager, wait_until

PRODUCER_WARNING = "Producer process has been terminated before all shared CUDA tensors released"


class _CudaProducerPlugin(Plugin):
    def publish(self, topic: str) -> int:
        return self.topic_publish(topic, torch.ones(1024, device="cuda"))

    def main(self) -> None:
        self.wait_for_stop()


class _CudaKeeperPlugin(Plugin):
    """Keeps the last received tensor in its state, and exits late."""

    def on_start(self) -> None:
        self._lock = threading.Lock()
        self.kept: Any = None
        # Delay this process's teardown so the producer reliably exits first.
        atexit.register(time.sleep, 1.0)
        assert self.topic_subscribe(self.options["topic"], self._on_msg)

    def _on_msg(self, tensor: Any) -> None:
        with self._lock:
            self.kept = tensor

    def received(self) -> bool:
        with self._lock:
            return self.kept is not None

    def main(self) -> None:
        self.wait_for_stop()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_consumer_releases_shared_cuda_tensor_before_producer_exits(capfd: pytest.CaptureFixture[str]) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        with make_manager(tmpdir, timeout_start=15.0) as manager:
            keeper = _CudaKeeperPlugin.Descriptor("1.0.0", "tests", name="keeper", options={"topic": "t"})
            producer = _CudaProducerPlugin.Descriptor("1.0.0", "tests", name="producer")
            assert manager.load_plugins([keeper, producer]) == {"keeper": True, "producer": True}
            assert manager.start_plugin("keeper")
            assert manager.start_plugin("producer")
            assert manager.plugin_call("producer", "publish", "t") == 1
            wait_until(lambda: manager.plugin_call("keeper", "received"), timeout=10.0)
        time.sleep(1.5)  # let the late consumer finish exiting
    err = capfd.readouterr().err
    assert PRODUCER_WARNING not in err, err
