import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch
import wandb

from physics_jepa import smoke


class TrainingChecksTest(unittest.TestCase):
    def test_partial_dataset_cannot_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "data" / "train"
            train.mkdir(parents=True)
            (train / "one.hdf5").touch()
            with self.assertRaisesRegex(RuntimeError, "45 train shards.*found 1"):
                smoke.check_dataset_shards(root)

    def test_loss_rejects_broadcastable_embeddings(self):
        with self.assertRaisesRegex(RuntimeError, "shape"):
            smoke.checked_loss(lambda *_: {}, torch.ones(1, 2), torch.ones(2, 2))

    def test_loss_rejects_nonfinite_auxiliary_metric(self):
        embeddings = torch.ones(1, 2)
        with self.assertRaisesRegex(RuntimeError, "auxiliary"):
            smoke.checked_loss(
                lambda *_: {"loss": torch.tensor(1.0), "auxiliary": torch.tensor(float("nan"))},
                embeddings, embeddings,
            )

    def test_missing_and_zero_gradients_fail(self):
        module = torch.nn.Linear(2, 1)
        with self.assertRaisesRegex(RuntimeError, "predictor"):
            smoke.verify_gradients(module, "predictor")
        for param in module.parameters():
            param.grad = torch.zeros_like(param)
        with self.assertRaisesRegex(RuntimeError, "predictor"):
            smoke.verify_gradients(module, "predictor")

    def test_nonfinite_gradient_fails_even_with_other_valid_gradients(self):
        module = torch.nn.Linear(2, 1)
        module.weight.grad = torch.ones_like(module.weight)
        module.bias.grad = torch.full_like(module.bias, float("inf"))
        with self.assertRaisesRegex(RuntimeError, "encoder"):
            smoke.verify_gradients(module, "encoder")

    def test_valid_gradient_is_returned_for_parameter_update_check(self):
        module = torch.nn.Linear(2, 1)
        module(torch.ones(1, 2)).sum().backward()
        self.assertIs(smoke.verify_gradients(module, "encoder"), module.weight)


class WandbChecksTest(unittest.TestCase):
    @patch.dict(os.environ, {"WANDB_MODE": "disabled"})
    def test_disabled_mode_cannot_report_success(self):
        with self.assertRaisesRegex(RuntimeError, "online or offline"):
            smoke.run_wandb_smoke()

    @patch.dict(os.environ, {"WANDB_MODE": ""})
    @patch("physics_jepa.smoke.wandb.Api")
    def test_missing_credentials_fail(self, api):
        api.side_effect = wandb.errors.UsageError("No API key configured")
        with self.assertRaisesRegex(RuntimeError, "wandb login"):
            smoke.run_wandb_smoke()

    @patch.dict(os.environ, {"WANDB_MODE": "offline"})
    @patch("physics_jepa.smoke.wandb.init")
    def test_missing_artifact_cannot_report_offline_success(self, init):
        with tempfile.TemporaryDirectory() as directory:
            run = init.return_value.__enter__.return_value
            run.dir = str(Path(directory) / "files")
            run.id = "missing"
            run.summary = {}
            run.log.side_effect = run.summary.update
            with self.assertRaisesRegex(RuntimeError, "run file"):
                smoke.run_wandb_smoke()

    @patch.dict(os.environ, {"WANDB_MODE": "online"})
    @patch("physics_jepa.smoke.time.monotonic", side_effect=[0, 60, 60])
    @patch("physics_jepa.smoke.time.sleep")
    @patch("physics_jepa.smoke.wandb.Api")
    @patch("physics_jepa.smoke.wandb.init")
    def test_online_requires_metric_written_by_this_run(self, init, api, _sleep, _clock):
        run = init.return_value.__enter__.return_value
        run.entity = "example"
        run.project = "project"
        run.id = "run"
        run.dir = "/tmp"
        run.url = "https://example.invalid/smoke"
        api.return_value.run.return_value.summary = {"smoke_ok": 1, "smoke_id": "stale"}
        with self.assertRaisesRegex(RuntimeError, "did not report"):
            smoke.run_wandb_smoke()

        api.return_value.run.side_effect = lambda _path: SimpleNamespace(
            summary=run.log.call_args.args[0]
        )
        with patch("builtins.print"):
            self.assertEqual(smoke.run_wandb_smoke(), "online")
        api.return_value.run.assert_called_with("example/project/run")

    @patch.dict(os.environ, {"WANDB_MODE": "online"})
    @patch("physics_jepa.smoke.time.sleep")
    @patch("physics_jepa.smoke.wandb.Api")
    @patch("physics_jepa.smoke.wandb.init")
    def test_online_waits_for_delayed_metric(self, init, api, sleep):
        run = init.return_value.__enter__.return_value
        run.entity, run.project, run.id = "example", "project", "run"
        run.url = "https://example.invalid/smoke"
        client = api.return_value
        stale = SimpleNamespace(summary={}, scan_history=MagicMock(return_value=[]))
        client.run.side_effect = [
            stale, stale, stale, stale,
            SimpleNamespace(summary={"smoke_ok": 1, "smoke_id": "unique"}),
        ]
        with patch("physics_jepa.smoke.uuid4", return_value=SimpleNamespace(hex="unique")):
            with patch("builtins.print"):
                self.assertEqual(smoke.run_wandb_smoke(), "online")
        self.assertEqual(client.run.call_count, 5)
        self.assertEqual(sleep.call_count, 4)

    @patch.dict(os.environ, {"WANDB_MODE": "online"})
    @patch("physics_jepa.smoke.time.monotonic", side_effect=[0, 60, 60])
    @patch("physics_jepa.smoke.time.sleep")
    @patch("physics_jepa.smoke.wandb.Api")
    @patch("physics_jepa.smoke.wandb.init")
    def test_online_can_read_exact_metric_from_history(self, init, api, _sleep, _clock):
        run = init.return_value.__enter__.return_value
        run.entity, run.project, run.id = "example", "project", "run"
        run.url = "https://example.invalid/smoke"
        history = MagicMock(return_value=[{"smoke_ok": 1, "smoke_id": "unique"}])
        api.return_value.run.return_value = SimpleNamespace(summary={}, scan_history=history)
        with patch("physics_jepa.smoke.uuid4", return_value=SimpleNamespace(hex="unique")):
            with patch("builtins.print"):
                self.assertEqual(smoke.run_wandb_smoke(), "online")
        history.assert_called_once()

    @patch("physics_jepa.smoke.run_wandb_smoke")
    @patch("physics_jepa.smoke.run_jepa_smoke")
    def test_default_pipeline_requires_both_stages(self, jepa, tracking):
        calls = MagicMock()
        calls.attach_mock(jepa, "jepa")
        calls.attach_mock(tracking, "tracking")
        tracking.side_effect = RuntimeError("tracking failed")
        with self.assertRaisesRegex(RuntimeError, "tracking failed"):
            smoke.main([])
        self.assertEqual([entry[0] for entry in calls.mock_calls], ["jepa", "tracking"])
        jepa.assert_called_once_with("cuda")

    @patch("physics_jepa.smoke.run_wandb_smoke")
    @patch("physics_jepa.smoke.run_jepa_smoke", side_effect=RuntimeError("CUDA failed"))
    def test_gpu_failure_stops_before_creating_wandb_run(self, _jepa, tracking):
        with self.assertRaisesRegex(RuntimeError, "CUDA failed"):
            smoke.main([])
        tracking.assert_not_called()

    @patch("physics_jepa.smoke.run_wandb_smoke")
    @patch("physics_jepa.smoke.run_jepa_smoke")
    def test_wandb_only_does_not_run_jepa(self, jepa, tracking):
        smoke.main(["--wandb-only"])
        jepa.assert_not_called()
        tracking.assert_called_once_with()
