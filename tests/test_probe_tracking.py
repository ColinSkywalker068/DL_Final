import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from omegaconf import OmegaConf
from PIL import Image


class ProbeTrackingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.probes = self.root / "probes"
        self.probes.mkdir()
        self.plots = self.root / "tracking"
        self.cfg = OmegaConf.create({
            "ft": {
                "knn_k": 3, "num_epochs": 7, "batch_size": 8, "lr": 0.01,
                "weight_decay": 0.02, "lr_scheduler": "cosine",
                "lr_scheduler_warmup_epochs": 1, "min_lr": 0.0001, "max_windows": 15,
            },
        })
        self.metadata = {
            "variant": "vicreg", "seed": 42, "pooling": "spatial_mean",
            "encoder_checkpoint": "/pretrain/ConvEncoder_29.pth", "encoder_sha256": "a" * 64,
        }

    def write_official(self):
        (self.probes / "validation_mse.json").write_text(json.dumps({
            **self.metadata, "scorer": "instructions/score.py", "scorer_sha256": "b" * 64,
            "archive": "frozen_embeddings.npz", "archive_sha256": "c" * 64,
            "num_frames": 4, "feature_dim": 128, "train_windows": 55, "validation_windows": 25,
            "test_windows": 20,
            "linear": {"alpha": 1.0, "zeta": 2.0, "aggregate": 1.5, "ridge_alpha": 0.01},
            "knn": {"alpha": 2.0, "zeta": 3.0, "aggregate": 2.5, "k": 10},
        }))

    def write_diagnostics(self, probe_dir, *, rows=2):
        (probe_dir / "diagnostic_mse.json").write_text(json.dumps({
            **self.metadata, "train_windows": 15, "validation_windows": 2,
            "knn_distance": "euclidean", "knn_weights": "uniform", "knn_k": 5,
            "label_mean": {"alpha": -2.0, "zeta": 2.0},
            "label_std": {"alpha": 1.5, "zeta": 3.0},
            "linear": {"alpha": 0.5, "zeta": 0.0, "aggregate": 0.25},
            "knn": {"alpha": 0.0, "zeta": 2.0, "aggregate": 1.0},
        }))
        np.savez(
            probe_dir / "validation_predictions.npz",
            indices=np.array([0, 2])[:rows], parameters=np.array(["alpha", "zeta"]),
            target=np.array([[-1., 0.], [1., 2.]])[:rows],
            linear=np.array([[0., 0.], [1., 2.]])[:rows],
            knn=np.array([[-1., 2.], [1., 2.]])[:rows],
        )

    def collect(self, probe_dir):
        from physics_jepa.probe_tracking import collect_probe_tracking

        return collect_probe_tracking(self.cfg, probe_dir, self.plots)

    def test_publishes_distinct_validation_metrics_and_saved_prediction_plots(self):
        self.write_official()
        self.write_diagnostics(self.probes)

        metrics, images = self.collect(self.probes)

        self.assertEqual(metrics["stage2/official/val/ridge/mse_aggregate"], 1.5)
        self.assertEqual(metrics["stage2/official/val/ridge/alpha"], 0.01)
        self.assertEqual(metrics["stage2/official/val/knn/k"], 10)
        self.assertEqual(metrics["stage2/official/val/windows"], 25)
        self.assertEqual(metrics["stage2/official/feature_dim"], 128)
        self.assertEqual(metrics["stage2/diagnostic/val/windows"], 2)
        for model, expected in (("linear", (0.5, 0.0, 0.25)), ("knn", (0.0, 2.0, 1.0))):
            for label, value in zip(("alpha", "zeta", "aggregate"), expected, strict=True):
                self.assertEqual(metrics[f"stage2/diagnostic/val/{model}/mse_{label}"], value)
        self.assertEqual(metrics["stage2/diagnostic/train_label_mean/alpha"], -2.0)
        self.assertEqual(metrics["stage2/diagnostic/train_label_std/zeta"], 3.0)
        self.assertEqual(metrics["stage2/diagnostic/knn/k"], 5)
        self.assertEqual(metrics["stage2/diagnostic/knn/distance"], "euclidean")
        self.assertEqual(metrics["stage2/diagnostic/knn/weights"], "uniform")
        self.assertEqual(metrics["stage2/diagnostic/linear/model"], "torch.nn.Linear")
        self.assertEqual(metrics["stage2/diagnostic/linear/optimizer"], "AdamW")
        self.assertEqual(metrics["stage2/diagnostic/linear/num_epochs"], 7)
        self.assertEqual(metrics["stage2/diagnostic/linear/lr"], 0.01)
        self.assertEqual(metrics["stage2/diagnostic/linear/lr_scheduler"], "cosine")
        self.assertEqual(metrics["stage2/diagnostic/linear/lr_scheduler_warmup_epochs"], 1)
        self.assertEqual(metrics["stage2/diagnostic/linear/min_lr"], 0.0001)
        self.assertEqual(metrics["stage2/encoder_checkpoint"], "/pretrain/ConvEncoder_29.pth")
        self.assertEqual(metrics["stage2/encoder_sha256"], "a" * 64)
        self.assertEqual(metrics["stage2/feature_readout"], "spatial_mean")
        self.assertTrue(all(isinstance(value, (int, float, str)) for value in metrics.values()))
        self.assertFalse(any("/test" in key for key in metrics))

        self.assertEqual(set(images), {
            "stage2/diagnostic/val/alpha_prediction_vs_truth",
            "stage2/diagnostic/val/zeta_prediction_vs_truth",
        })
        for path in images.values():
            self.assertEqual(path.parent, self.plots)
            with Image.open(path) as image:
                self.assertEqual(image.format, "PNG")
                image.verify()
        self.assertNotEqual(*(path.read_bytes() for path in images.values()))

    def test_official_summary_is_available_without_diagnostics(self):
        self.write_official()

        metrics, images = self.collect(self.probes)

        self.assertEqual(metrics["stage2/official/val/knn/mse_aggregate"], 2.5)
        self.assertFalse(any("/diagnostic/" in key for key in metrics))
        self.assertFalse(images)

    def test_diagnostic_only_directory_needs_no_official_archive(self):
        diagnostic_dir = self.probes / "diagnostics_only"
        diagnostic_dir.mkdir()
        self.write_diagnostics(diagnostic_dir)

        metrics, images = self.collect(diagnostic_dir)

        self.assertEqual(metrics["stage2/diagnostic/val/linear/mse_aggregate"], 0.25)
        self.assertFalse(any("/official/" in key for key in metrics))
        self.assertEqual(len(images), 2)

    def test_prediction_rows_must_match_the_validation_window_count(self):
        self.write_diagnostics(self.probes, rows=1)

        with self.assertRaisesRegex(ValueError, "validation predictions"):
            self.collect(self.probes)
        self.assertFalse(self.plots.exists())
