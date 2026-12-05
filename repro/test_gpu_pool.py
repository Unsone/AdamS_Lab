from pathlib import Path
import json
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

from repro.gpu_pool import GpuPool, query_gpus


class GpuPoolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.now = 0
        self.devices = [dict(index="0", free_mib=60000, utilization=0)]
        self.pool = GpuPool(Path(self.temp.name) / "status.json", query=lambda: self.devices,
                            clock=lambda: self.now)

    def tick(self, seconds, utilization=0, free_mib=60000):
        self.now = seconds
        self.devices = [dict(index="0", free_mib=free_mib, utilization=utilization)]
        return self.pool.try_acquire()

    def test_requires_sustained_low_load_and_resets_on_busy(self):
        for t in range(0, 60, 10):
            self.assertIsNone(self.tick(t))
        self.assertIsNone(self.tick(60, utilization=100))
        for t in range(70, 130, 10):
            self.assertIsNone(self.tick(t))
        self.assertEqual(self.tick(130), "0")
        self.assertIsNone(self.tick(140))  # Own reservation cannot be assigned twice.

    def test_memory_threshold_and_fresh_history_after_release(self):
        for t in range(0, 80, 10):
            self.assertIsNone(self.tick(t, free_mib=30000))
        for t in range(80, 140, 10):
            self.assertIsNone(self.tick(t))
        self.assertEqual(self.tick(140), "0")
        self.pool.release("0")
        self.assertIsNone(self.tick(141))
        for t in range(151, 201, 10):
            self.assertIsNone(self.tick(t))
        self.assertEqual(self.tick(201), "0")

    def test_two_threads_cannot_reserve_same_gpu(self):
        self.assertIsNone(self.tick(0))
        self.now = 60
        results = []
        threads = [threading.Thread(target=lambda: results.append(self.pool.try_acquire())) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertCountEqual(results, ["0", None])
        state = json.loads(self.pool.status_path.read_text())
        self.assertEqual(state["reserved_gpus"], ["0"])

    def test_monitor_failure_does_not_reuse_old_reading(self):
        self.assertIsNone(self.tick(0))
        self.now = 60
        with patch.object(self.pool, "query", side_effect=subprocess.TimeoutExpired("nvidia-smi", 15)):
            self.assertIsNone(self.pool.try_acquire())
        self.assertEqual(self.pool.idle_since, {})
        self.assertIsNone(self.tick(70))
        self.assertEqual(self.tick(130), "0")

    def test_query_ignores_unavailable_readings(self):
        reply = subprocess.CompletedProcess([], 0, stdout="0, 60000, 0\n1, N/A, N/A\n2, 50000, 50\n")
        with patch("repro.gpu_pool.subprocess.run", return_value=reply):
            self.assertEqual([d["index"] for d in query_gpus()], ["0", "2"])


if __name__ == "__main__":
    unittest.main()
