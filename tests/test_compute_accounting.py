import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class ComputeAccountingTests(unittest.TestCase):
    def test_resumed_segments_sum_work_and_duration_before_calculating_rate(self):
        from physics_jepa.compute_accounting import ComputeAccounting

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            with patch("physics_jepa.compute_accounting.time.monotonic", side_effect=[0, 0, 4, 10]):
                first = ComputeAccounting("cpu", directory)
                first.sample(0, 0)
                window = first.sample(2, 32)
                first.finish()
            with patch("physics_jepa.compute_accounting.time.monotonic", side_effect=[100, 100, 108, 130]):
                second = ComputeAccounting("cpu", directory)
                second.sample(0, 0)
                second.sample(2, 64)
                total = second.finish()

            self.assertEqual(window["compute/samples_per_second"], 8)
            self.assertEqual(window["compute/step_seconds"], 2)
            self.assertEqual(total["compute/optimizer_steps"], 4)
            self.assertEqual(total["compute/samples_processed"], 96)
            self.assertEqual(total["compute/training_seconds"], 12)
            self.assertEqual(total["compute/active_seconds"], 40)
            self.assertEqual(total["compute/samples_per_second"], 8)
            self.assertGreater(total["compute/peak_cpu_rss_bytes"], 0)
            data = json.loads((Path(directory) / "compute_accounting.json").read_text())
            self.assertEqual(len(data["segments"]), 2)
            self.assertEqual(data["segments"][1]["precision"], "float32")
            self.assertEqual(data["slurm_accounting"]["status"], "not_applicable")

    def test_gpu_memory_and_utilization_telemetry_refresh_at_bounded_intervals(self):
        from physics_jepa.compute_accounting import ComputeAccounting

        process = SimpleNamespace(
            poll=lambda: 0, communicate=lambda timeout=None: ("75, 768, 1024\n", ""), returncode=0,
        )
        cuda = SimpleNamespace(
            get_device_properties=lambda device: SimpleNamespace(name="A100", uuid="GPU-fixture", total_memory=1000),
            device_count=lambda: 1,
            max_memory_allocated=lambda device: 600,
            max_memory_reserved=lambda device: 800,
            memory_stats=lambda device: {"num_alloc_retries": 2, "num_ooms": 1},
        )
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            with (
                patch.dict("sys.modules", torch=SimpleNamespace(cuda=cuda)),
                patch("physics_jepa.compute_accounting.time.monotonic", side_effect=[0, 1, 2, 3]),
                patch("physics_jepa.compute_accounting.subprocess.Popen", return_value=process) as popen,
            ):
                accounting = ComputeAccounting("cuda", directory)
                accounting.sample(1, 32)
                sample = accounting.sample(2, 64)
                finished = accounting.finish()
            self.assertEqual(popen.call_count, 1)
            self.assertEqual(sample["compute/gpu_utilization_pct"], 75)
            self.assertEqual(finished["compute/mean_gpu_utilization_pct"], 75)
            self.assertEqual(finished["compute/peak_gpu_allocated_bytes"], 600)
            self.assertEqual(finished["compute/peak_gpu_reserved_fraction"], 0.8)
            self.assertEqual(finished["compute/peak_gpu_device_memory_fraction"], 0.75)
            self.assertEqual(finished["compute/gpu_allocator_retries"], 2)
            self.assertEqual(finished["compute/gpu_ooms"], 1)

    def test_sacct_counts_each_requeue_allocation_once_and_ignores_recycled_ids(self):
        from physics_jepa.compute_accounting import ComputeAccounting, refresh_accounting

        original = "cluster|42_0|85|101|0|2026-11-20T11:59:00|2026-11-20T12:00:00|2026-11-20T13:00:00|PREEMPTED|3600|cpu=16,gres/gpu=2,gres/gpu:a100=2"
        restarted = "cluster|42_0|85|102|1|2026-11-20T13:00:00|2026-11-20T14:00:00|2026-11-20T16:00:00|COMPLETED|7200|cpu=16,gres/gpu:a100=1"
        unrelated = "cluster|42_0|85|100|0|2025-11-20T09:00:00|2025-11-20T10:00:00|2025-11-20T11:00:00|COMPLETED|3600|gres/gpu=8"
        step = "cluster|42_0.batch|85.batch|102|1|2026-11-20T13:00:00|2026-11-20T14:00:01|2026-11-20T16:00:00|COMPLETED|7199|gres/gpu=1"
        running = restarted.replace("2026-11-20T16:00:00|COMPLETED|7200", "Unknown|RUNNING|1800")
        env = {
            "SLURM_CLUSTER_NAME": "cluster", "SLURM_JOB_ID": "85", "SLURM_ARRAY_JOB_ID": "42",
            "SLURM_ARRAY_TASK_ID": "0", "SLURM_JOB_START_TIME": "1795183200", "SLURM_RESTART_COUNT": "1",
        }
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, env, clear=True):
            running_rows = "\n".join((unrelated, original, running, step, original))
            with patch("physics_jepa.compute_accounting.subprocess.run", return_value=subprocess.CompletedProcess([], 0, running_rows, "")):
                ComputeAccounting("cpu", directory).finish()
            path = Path(directory) / "compute_accounting.json"
            data = json.loads(path.read_text())
            self.assertEqual(data["slurm_accounting"]["status"], "pending")
            self.assertIsNone(data["slurm_accounting"]["allocated_gpu_hours"])
            self.assertEqual(data["slurm_accounting"]["observed_allocated_gpu_hours"], 2.5)

            settled_rows = "\n".join((unrelated, original, restarted, step, original))
            with patch("physics_jepa.compute_accounting.subprocess.run", return_value=subprocess.CompletedProcess([], 0, settled_rows, "")):
                refreshed = refresh_accounting(directory)
            self.assertEqual(refreshed["slurm_accounting"]["status"], "complete")
            self.assertEqual(refreshed["slurm_accounting"]["allocated_gpu_hours"], 4)
            self.assertEqual(len(refreshed["slurm_accounting"]["allocations"]), 2)
            self.assertEqual(refreshed["metrics"]["compute/allocated_gpu_hours"], 4)
            self.assertEqual(json.loads(path.read_text()), refreshed)

    def test_sacct_never_uses_old_allocations_when_the_current_restart_is_missing(self):
        from physics_jepa.compute_accounting import ComputeAccounting

        unrelated = "cluster|85|85|100|0|2025-11-20T09:00:00|2025-11-20T10:00:00|2025-11-20T11:00:00|COMPLETED|3600|gres/gpu=8"
        env = {"SLURM_JOB_ID": "85", "SLURM_JOB_START_TIME": "1795183200", "SLURM_RESTART_COUNT": "1"}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, env, clear=True):
            result = subprocess.CompletedProcess([], 0, unrelated, "")
            with patch("physics_jepa.compute_accounting.subprocess.run", return_value=result):
                ComputeAccounting("cpu", directory).finish()
            data = json.loads((Path(directory) / "compute_accounting.json").read_text())
            self.assertEqual(data["slurm_accounting"]["status"], "unavailable")
            self.assertEqual(data["slurm_accounting"]["allocations"], [])

    def test_missing_sacct_retains_slurm_identity_and_leaves_gpu_hours_unknown(self):
        from physics_jepa.compute_accounting import ComputeAccounting

        env = {"SLURM_JOB_ID": "123", "SLURM_RESTART_COUNT": "2"}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, env, clear=True):
            with patch("physics_jepa.compute_accounting.subprocess.run", side_effect=FileNotFoundError):
                metrics = ComputeAccounting("cpu", directory).finish()
            data = json.loads((Path(directory) / "compute_accounting.json").read_text())
            self.assertNotIn("compute/allocated_gpu_hours", metrics)
            self.assertEqual(data["slurm_accounting"]["status"], "unavailable")
            self.assertIsNone(data["slurm_accounting"]["allocated_gpu_hours"])
            self.assertEqual(data["segments"][0]["slurm"]["SLURM_JOB_ID"], "123")
            self.assertEqual(data["segments"][0]["slurm"]["SLURM_RESTART_COUNT"], "2")
