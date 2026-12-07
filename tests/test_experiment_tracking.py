import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader

from physics_jepa.experiment_tracking import ExperimentTracker, check_run_config, gradient_metrics, loss_metrics
from physics_jepa.train import Trainer


class ExperimentTrackingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.cfg = OmegaConf.create({
            "variant": "no-reg", "seed": 42,
            "train": {"sim_coeff": 2, "std_coeff": 40, "cov_coeff": 2, "bcs_coeff": 0.2},
        })

    @patch.dict(os.environ, {"WANDB_MODE": ""})
    def test_logging_defaults_to_online_and_honors_offline_overrides(self):
        self.assertEqual(ExperimentTracker(self.cfg, self.root).mode, "online")
        with patch.dict(os.environ, {"WANDB_MODE": "offline"}):
            self.assertEqual(ExperimentTracker(self.cfg, self.root).mode, "offline")
        self.assertEqual(ExperimentTracker(self.cfg, self.root, mode="offline").mode, "offline")

    def test_loss_schema_reports_weighted_regularizers_and_branch_components(self):
        cfg = self.cfg.train
        vicreg = loss_metrics({
            "repr_loss": 0.5, "loss": 6.0,
            "std_loss": 0.1, "std_loss_x": 0.04, "std_loss_y": 0.06,
            "cov_loss": 0.5, "cov_loss_x": 0.2, "cov_loss_y": 0.3,
        }, cfg)
        self.assertEqual(vicreg["train/prediction_mse"], 0.5)
        self.assertEqual(vicreg["train/total_loss"], 6.0)
        self.assertEqual(vicreg["train/weighted_prediction"], 1.0)
        self.assertEqual(vicreg["train/variance_weighted"], 4.0)
        self.assertEqual(vicreg["train/variance_prediction_raw"], 0.04)
        self.assertEqual(vicreg["train/covariance_target_weighted"], 0.6)
        sigreg = loss_metrics({"sim_loss": 0.5, "loss": 1.1, "bcs_loss": 0.5}, cfg)
        self.assertEqual(sigreg["train/gaussian_matching_raw"], 0.5)
        self.assertEqual(sigreg["train/gaussian_matching_weighted"], 0.1)
        self.assertNotIn("train/variance_raw", sigreg)
        prediction_only = loss_metrics({"repr_loss": 0.4, "loss": 0.8}, cfg)
        self.assertEqual(set(prediction_only), {"train/prediction_mse", "train/weighted_prediction", "train/total_loss"})

    def test_gradient_norms_and_nonfinite_detection(self):
        encoder, predictor = (torch.nn.Linear(2, 1, bias=False) for _ in range(2))
        encoder.weight.grad = torch.tensor([[3.0, 4.0]])
        predictor.weight.grad = torch.tensor([[float("inf"), 0.0]])
        metrics = gradient_metrics(encoder, predictor)
        self.assertEqual(metrics["train/encoder_grad_l2"], 5.0)
        self.assertTrue(metrics["anomaly/predictor_grad_nonfinite"])
        self.assertFalse(metrics["anomaly/encoder_grad_nonfinite"])

    def test_restart_deduplicates_training_checkpoint_and_validation_events(self):
        checkpoint = self.root / "pretrain" / "latest.pth"
        checkpoint.parent.mkdir()
        checkpoint.touch()
        with ExperimentTracker(self.cfg, self.root, mode="disabled") as tracker:
            ident = tracker.identity
            tracker.log("train/update/1", 1, {"train/total_loss": 0.5})
            tracker.checkpoint(1, 1, [checkpoint])
        with ExperimentTracker(self.cfg, self.root, mode="disabled") as restarted:
            self.assertEqual(restarted.identity, ident)
            self.assertEqual(ident["method"], "prediction_only")
            self.assertFalse(restarted.log("train/update/1", 1, {"train/total_loss": 0.7}))
            restarted.checkpoint(1, 1, [checkpoint])
            restarted.log("stage2/validation", 1, {"stage2/diagnostic/val/linear/alpha": 0.1})
        directory = self.root / "tracking"
        events = [json.loads(row) for row in (directory / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual([e["step"] for e in events], [0, 1, 2])
        self.assertEqual([e["optimizer_step"] for e in events], [1, 1, 1])
        self.assertEqual(events[0]["metrics"]["train/total_loss"], 0.5)
        record = json.loads((directory / "checkpoints.json").read_text())
        self.assertEqual(record[0]["paths"], [str(checkpoint)])
        self.assertEqual(record[0]["run_id"], ident["id"])
        self.assertTrue((directory / "metrics.csv").is_file())

    def test_rejects_configuration_drift_before_starting_tracking(self):
        pretrain = self.root / "pretrain"
        pretrain.mkdir()
        self.cfg.train.run_dir = str(pretrain)
        OmegaConf.save(self.cfg, pretrain / "config.yaml")
        check_run_config(self.cfg, self.root)
        self.cfg.train.sim_coeff = 3
        with self.assertRaisesRegex(ValueError, "Run configuration changed"):
            check_run_config(self.cfg, self.root)
        self.assertFalse((self.root / "tracking").exists())

    def test_online_replay_skips_steps_the_remote_run_already_has(self):
        with ExperimentTracker(self.cfg, self.root, mode="disabled") as tracker:
            tracker.log("train/update/1", 1, {"train/total_loss": 1.0})
            tracker.log("train/update/2", 2, {"train/total_loss": 0.5})

        class OnlineRun:
            step = 1
            entity = "example-team"

            def __init__(self):
                self.rows = []
                self.summary = {}

            def define_metric(self, *_args, **_kwargs):
                pass

            def log(self, metrics, *, step, commit):
                if not commit:
                    raise AssertionError("The history row must be committed")
                self.rows.append((step, metrics))

            def finish(self, **_kwargs):
                pass

        run = OnlineRun()
        with patch("physics_jepa.experiment_tracking.wandb.init", return_value=run) as init:
            with ExperimentTracker(self.cfg, self.root, mode="online") as tracker:
                tracker.log("train/update/2", 2, {"train/total_loss": 0.8})
                tracker.log("stage2/validation", 2, {"stage2/diagnostic/mse": 0.1})
        self.assertEqual(init.call_count, 1)
        self.assertEqual(init.call_args.kwargs["id"], tracker.identity["id"])
        self.assertEqual(init.call_args.kwargs["resume"], "allow")
        self.assertEqual([step for step, _ in run.rows], [1, 2])
        self.assertEqual(run.rows[0][1]["train/total_loss"], 0.5)

    def test_tracking_preserves_updates_and_recovers_counter_from_checkpoint(self):
        class TinyTrainer(Trainer):
            def step(self, batch, components, _loss_fn, _device, log=False):
                encoder, predictor = components
                prediction = predictor(encoder(batch["context"]))
                mse = prediction.square().mean()
                return prediction, {"loss": 2 * mse, "repr_loss": mse}

        def run_baseline(directory, tracker=None):
            cfg = OmegaConf.create({
                **OmegaConf.to_container(self.cfg),
                "dry_run": True, "out_path": str(directory),
            })
            cfg.train.update({
                "num_epochs": 1, "batch_size": 1, "target_global_batch_size": 2,
                "lr": 0.01, "save_every": 1, "report_every": 1,
                "run_dir": str(directory / "pretrain"),
            })
            trainer = TinyTrainer.__new__(TinyTrainer)
            trainer.cfg, trainer.train_cfg = cfg, cfg.train
            trainer.tracker = tracker
            trainer.rank, trainer.world_size, trainer.device = 0, 1, torch.device("cpu")
            trainer.is_iterable_dataset = False
            loader = DataLoader([{"context": torch.tensor([x])} for x in (1.0, 2.0, 3.0)], batch_size=1)
            trainer.train_loader = trainer.val_loader = loader
            model = [torch.nn.Linear(1, 1, bias=False) for _ in range(2)]
            with torch.no_grad():
                for layer in model:
                    layer.weight.fill_(1)
            optimizer = torch.optim.AdamW([p for layer in model for p in layer.parameters()], lr=0.01)
            trainer.training_loop(model, None, optimizer, "toy")
            return [layer.weight.detach().clone() for layer in model]

        expected = run_baseline(self.root / "untracked")
        directory = self.root / "tracked"
        with ExperimentTracker(self.cfg, directory, mode="disabled", collapse_every=0, log_every=99) as tracker:
            weights = run_baseline(directory, tracker)
            for want, got in zip(expected, weights, strict=True):
                torch.testing.assert_close(want, got, rtol=0, atol=0)
            saved = torch.load(directory / "pretrain" / "latest.pth", weights_only=True)
            self.assertEqual(saved["tracking_run_id"], tracker.identity["id"])
            self.assertEqual(saved["tracking_progress"], {"optimizer_step": 2, "microbatches": 3, "samples_processed": 3})
        with ExperimentTracker(self.cfg, directory, mode="disabled", collapse_every=0) as resumed:
            weights = run_baseline(directory, resumed)
            for want, got in zip(expected, weights, strict=True):
                torch.testing.assert_close(want, got, rtol=0, atol=0)
            updates = [row for row in resumed.rows if row["event"].startswith("train/update/")]
            self.assertEqual([row["optimizer_step"] for row in updates], [2])
            self.assertEqual(updates[0]["metrics"]["train/microbatches_this_update"], 1)
            self.assertFalse(updates[0]["metrics"]["anomaly/optimizer_counter_mismatch"])


if __name__ == "__main__":
    unittest.main()
