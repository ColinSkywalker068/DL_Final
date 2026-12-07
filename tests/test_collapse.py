import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch

from physics_jepa import collapse


class CollapseStatisticsTests(unittest.TestCase):
    def test_constant_features_have_zero_rank_even_with_large_norms(self):
        features = torch.tensor([[3.0, 4.0]]).expand(6, -1)
        metrics, arrays = collapse._statistics(features, torch.arange(6), threshold=1e-3)

        self.assertEqual(metrics["effective_rank"], 0)
        self.assertEqual(metrics["low_std_fraction"], 1)
        self.assertEqual(metrics["norm_mean"], 5)
        self.assertEqual(metrics["pairwise_distance_mean"], 0)
        for name in ("std", "covariance", "correlation", "singular_values"):
            np.testing.assert_array_equal(arrays[name], 0)

    def test_correlated_live_features_do_not_hide_behind_constant_dimensions(self):
        features = torch.tensor([[-1.0, 2.0, 10.0], [0.0, 0.0, 10.0], [1.0, -2.0, 10.0]])
        metrics, arrays = collapse._statistics(features, torch.arange(3), threshold=1e-3)

        self.assertAlmostEqual(metrics["effective_rank"], 1)
        self.assertAlmostEqual(metrics["low_std_fraction"], 1 / 3)
        self.assertEqual(metrics["correlation_offdiag_mean"], -1)
        self.assertEqual(metrics["correlation_offdiag_abs_mean"], 1)
        self.assertEqual(metrics["correlation_valid_offdiag_count"], 1)
        np.testing.assert_allclose(arrays["std"], [1, 2, 0])
        np.testing.assert_allclose(arrays["covariance"], [[1, -2, 0], [-2, 4, 0], [0, 0, 0]])
        np.testing.assert_allclose(arrays["correlation"], [[1, -1, 0], [-1, 1, 0], [0, 0, 0]])

    def test_effective_rank_uses_normalized_singular_values(self):
        features = torch.tensor([[2.0, 0.0], [-2.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        metrics, arrays = collapse._statistics(features, torch.tensor([0, 1]), threshold=1e-3)

        self.assertAlmostEqual(metrics["effective_rank"], 1.8898815748423097)
        self.assertEqual(metrics["low_std_fraction"], 0)
        self.assertEqual(metrics["covariance_offdiag_abs_mean"], 0)
        self.assertEqual(metrics["pairwise_distance_mean"], 4)
        np.testing.assert_allclose(arrays["singular_values"], [2 * math.sqrt(2), math.sqrt(2)])

    def test_single_observation_yields_finite_statistics_and_no_distances(self):
        metrics, arrays = collapse._statistics(torch.tensor([[1.0]]), torch.tensor([0]), threshold=1e-3)

        self.assertTrue(all(math.isfinite(value) for value in metrics.values()))
        self.assertEqual(metrics["effective_rank"], 0)
        self.assertEqual(arrays["pairwise_distances"].size, 0)


class CollapseCollectionTests(unittest.TestCase):
    def test_reads_clean_validation_contexts_and_writes_reproducible_artifacts(self):
        class Encoder(torch.nn.Sequential):
            def forward(self, inputs):
                assert not self.training and not torch.is_grad_enabled()
                return super().forward(inputs).mean(dim=2)

        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, THE_WELL_DATA_DIR=temporary):
            root = Path(temporary)
            validation = root / "active_matter" / "data" / "valid"
            validation.mkdir(parents=True)
            # Every context has mean zero while its spatial tokens vary.
            values = np.broadcast_to(np.array([[-1.0, 1.0], [-1.0, 1.0]], dtype=np.float32), (1, 9, 2, 2))
            with h5py.File(validation / "part.hdf5", "w") as handle:
                handle["t0_fields/concentration"] = values
            cfg = OmegaConf.create({
                "seed": 42,
                "dataset": {"name": "active_matter", "num_frames": 2, "resolution": 2, "offset": 1},
                "train": {"noise_std": 99},
            })
            encoder = Encoder(torch.nn.Dropout(), torch.nn.Identity())
            encoder[1].eval()
            rng = torch.random.get_rng_state()
            first, second = (root / "first", root / "second")
            metrics, images = collapse.collect_collapse(cfg, encoder, "cpu", first, sample_count=4, token_limit=10)
            again, _ = collapse.collect_collapse(cfg, encoder, "cpu", second, sample_count=4, token_limit=10)

            self.assertTrue(encoder.training and encoder[0].training)
            self.assertFalse(encoder[1].training)
            self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
            self.assertEqual(metrics, again)
            self.assertEqual(metrics["collapse/token/observation_count"], 10)
            self.assertEqual(metrics["collapse/example/observation_count"], 4)
            self.assertAlmostEqual(metrics["collapse/token/effective_rank"], 1)
            self.assertEqual(metrics["collapse/token/norm_mean"], 1)
            self.assertEqual(metrics["collapse/example/effective_rank"], 0)
            self.assertEqual(metrics["collapse/example/norm_mean"], 0)

            manifest = json.loads((first / "sample_manifest.json").read_text())
            self.assertEqual(manifest, json.loads((second / "sample_manifest.json").read_text()))
            self.assertEqual(manifest["split"], "valid")
            self.assertEqual(manifest["seed"], 42)
            self.assertEqual(len(set(manifest["window_ids"])), 4)
            self.assertEqual(len(set(manifest["token_flat_indices"])), 10)
            self.assertTrue(all(0 <= i < 16 for i in manifest["token_flat_indices"]))
            self.assertEqual(json.loads((first / "summary.json").read_text())["metrics"], metrics)
            with np.load(first / "statistics.npz") as saved:
                self.assertEqual(saved["token_singular_values"].shape, (1,))
                np.testing.assert_array_equal(saved["example_covariance"], [[0]])

            self.assertEqual(len(images), 8)
            for level in ("token", "example"):
                for name in ("covariance_heatmap", "correlation_heatmap", "singular_values_plot", "std_distribution"):
                    path = images[f"collapse/{level}/{name}"]
                    with Image.open(path) as image:
                        self.assertEqual(image.format, "PNG")
                        image.verify()


if __name__ == "__main__":
    unittest.main()
