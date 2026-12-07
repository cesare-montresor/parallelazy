"""Workers release plugin-held IPC tensors before the exit barrier opens.

A consumer that keeps a received CUDA tensor in plugin state used to free it only at process
teardown. The manager releases every worker's exit barrier at once, so the producer could exit
first and PyTorch warned "Producer process has been terminated before all shared CUDA tensors
released" (stderr of the producer process).
"""

from __future__ import annotations

import atexit
import os
import sys
import tempfile
import threading
import time
import unittest
from typing import Any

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


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
class TestConsumerReleasesBeforeProducerExits(unittest.TestCase):
    def test_consumer_releases_shared_cuda_tensor_before_producer_exits(self) -> None:
        # Capture stderr at the file-descriptor level: the spawned plugin processes inherit fd 2.
        with tempfile.TemporaryFile() as captured:
            sys.stderr.flush()
            saved = os.dup(2)
            os.dup2(captured.fileno(), 2)
            try:
                with tempfile.TemporaryDirectory() as tmpdir:
                    with make_manager(tmpdir, timeout_start=15.0) as manager:
                        keeper = _CudaKeeperPlugin.Descriptor("1.0.0", "tests", name="keeper", options={"topic": "t"})
                        producer = _CudaProducerPlugin.Descriptor("1.0.0", "tests", name="producer")
                        self.assertEqual(manager.load_plugins([keeper, producer]), {"keeper": True, "producer": True})
                        self.assertTrue(manager.start_plugin("keeper"))
                        self.assertTrue(manager.start_plugin("producer"))
                        self.assertEqual(manager.plugin_call("producer", "publish", "t"), 1)
                        wait_until(lambda: manager.plugin_call("keeper", "received"), timeout=10.0)
                    time.sleep(1.5)  # let the late consumer finish exiting
            finally:
                sys.stderr.flush()
                os.dup2(saved, 2)
                os.close(saved)
            captured.seek(0)
            err = captured.read().decode(errors="replace")
        self.assertNotIn(PRODUCER_WARNING, err, err)


if __name__ == "__main__":
    unittest.main()
