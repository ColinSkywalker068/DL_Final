"""CPU tests for the train-only hierarchical panel and its covariance estimators."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from physics_jepa.v2_1 import hierarchy


def nested_gaussian(rng, counts, starts, covariances):
    groups = np.repeat(np.arange(len(counts)), counts)
    d = covariances[0].shape[0]
    group, fingerprint, dynamics, augmentation = [
        rng.multivariate_normal(np.zeros(d), cov, size=shape)
        for cov, shape in zip(covariances, (len(counts), len(groups), (len(groups), starts),
                                           (len(groups), starts, 4)))
    ]
    return (group[groups, None, None, :] + fingerprint[:, None, None, :]
            + dynamics[:, :, None, :] + augmentation), groups


class TinyEncoder(torch.nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.linear = torch.nn.Linear(11, latent_dim)

    def forward(self, clips):
        return self.linear(clips[:, :, 0, 0, 0])


class HierarchyTests(unittest.TestCase):
    def test_identity_with_unequal_group_sizes_and_singleton(self):
        rng = np.random.default_rng(12)
        z, groups = nested_gaussian(rng, [1, 2, 5], 19, [np.eye(3)] * 4)
        estimates = hierarchy.decompose(z + 1e6, groups)
        group_sizes = np.bincount(groups)
        for weighting, result in estimates.items():
            weights = np.ones(len(groups)) if weighting == "trajectory" else 1 / group_sizes[groups]
            weights /= weights.sum()
            flat_weights = np.repeat(weights / (19 * 4), 19 * 4)
            expected = np.cov(z.reshape(-1, 3), rowvar=False, aweights=flat_weights, ddof=0)
            np.testing.assert_allclose(result["C_total"], expected, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(sum(result["plug_in"].values()), expected, rtol=1e-10, atol=1e-10)
            self.assertLess(result["identity"]["relative_frobenius"], 1e-10)
            self.assertLess(result["identity"]["relative_trace"], 1e-10)

    def test_cross_view_noise_and_random_effects_monte_carlo(self):
        rng = np.random.default_rng(2026)
        counts = np.tile([1, 2, 5], 15)
        starts = 40
        group = np.array([[1.2, .25], [.25, .8]])
        fingerprint = np.array([[.5, -.15], [-.15, .8]])
        dynamics = np.array([[.8, .1], [.1, .5]])
        augmentation = np.array([[2., .4], [.4, 1.5]])
        names = ("plug_D", "cross_D", "unbiased_A", "random_fp", "random_grp")
        draws = {weighting: {name: [] for name in names} for weighting in ("balanced", "trajectory")}
        for _ in range(300):
            z, groups = nested_gaussian(rng, counts, starts, (group, fingerprint, dynamics, augmentation))
            for weighting, estimate in hierarchy.decompose(z, groups).items():
                matrices = (estimate["plug_in"]["D"], estimate["cross_view"]["D"],
                            estimate["cross_view"]["A"], estimate["random_effects"]["fp"],
                            estimate["random_effects"]["grp"])
                for name, matrix in zip(names, matrices):
                    draws[weighting][name].append(matrix)

        # An iid start effect leaves Sigma_D / S in the trajectory means.
        population_fp = fingerprint + dynamics / starts
        for weighting, matrices in draws.items():
            means = {name: np.mean(values, axis=0) for name, values in matrices.items()}
            np.testing.assert_allclose(means["plug_D"] - means["cross_D"],
                                       (1 - 1 / starts) * augmentation / 4, atol=.01)
            np.testing.assert_allclose(means["cross_D"], (1 - 1 / starts) * dynamics, atol=.012)
            np.testing.assert_allclose(means["unbiased_A"], augmentation, atol=.012)
            np.testing.assert_allclose(means["random_fp"], population_fp, atol=.025)
            weights = np.ones(len(counts)) if weighting == "balanced" else counts.astype(float)
            weights /= weights.sum()
            expected_grp = (1 - weights @ weights) * group - (weights**2 / counts).sum() * population_fp
            np.testing.assert_allclose(means["random_grp"], expected_grp, atol=.045)
            np.testing.assert_allclose(means["random_grp"], group, atol=.065)

    def test_common_plan_is_trajectory_seeded_and_has_valid_distinct_pairs(self):
        indices = np.array([0, 3, 12, 100])
        rows, pairs = hierarchy.sample_plan(indices)
        again, again_pairs = hierarchy.sample_plan(indices)
        np.testing.assert_array_equal(rows, again)
        np.testing.assert_array_equal(pairs, again_pairs)
        subset, subset_pairs = hierarchy.sample_plan(indices[[1, 3]])
        np.testing.assert_array_equal(subset, rows[[1, 3]])
        np.testing.assert_array_equal(subset_pairs, pairs[[1, 3]])
        self.assertEqual(rows.shape, (4, 74, 4, 5))
        np.testing.assert_array_equal(rows[..., 1], np.broadcast_to(np.arange(74)[None, :, None], (4, 74, 4)))
        self.assertEqual(set(rows[..., 4].ravel()), set(range(8)))
        self.assertTrue(((0 <= rows[..., 2:4]) & (rows[..., 2:4] < 224)).all())
        self.assertFalse((rows[:, :, :2, None, 2:] == rows[:, :, None, 2:, 2:]).all(-1).any())
        self.assertEqual(pairs.shape, (4, 16, 2))
        self.assertTrue(((0 <= pairs) & (pairs + 16 <= 73)).all())
        self.assertTrue((pairs[..., 0] != pairs[..., 1]).all())

    def test_lag_distinguishes_white_noise_from_linear_dynamics(self):
        rng = np.random.default_rng(17)
        _, pairs = hierarchy.sample_plan(np.arange(96))
        context = rng.standard_normal((96, 74, 4))
        white = hierarchy.lag_statistics(context, pairs)
        self.assertTrue(all(abs(row["excess"]) < .013 for row in white))

        rotation = np.array([[0., -1.], [1., 0.]])
        context = np.empty((96, 74, 2))
        context[:, 0] = rng.standard_normal((96, 2))
        for step in range(1, 74):
            context[:, step] = .98 * context[:, step - 1] @ rotation
        linear = hierarchy.lag_statistics(context, pairs)
        self.assertEqual([row["horizon"] for row in linear], [4, 8, 16])
        self.assertTrue(all(row["excess"] > .8 and row["z"] > 10 for row in linear))

    def test_constant_panel_reports_unreliable_fractions_and_undefined_fi(self):
        report = hierarchy.analyze(np.ones((3, 74, 4, 2)), np.array([0, 1, 1]))
        self.assertTrue(report["raw"]["balanced"]["collapsed"])
        self.assertTrue(report["standardized"]["trajectory"]["partial_collapse"])
        estimate = report["raw"]["balanced"]["plug_in"]
        self.assertTrue(estimate["fractions_unreliable"])
        self.assertIsNone(estimate["fractions"]["D"])
        self.assertIsNone(estimate["FI"])
        self.assertIsNone(estimate["bootstrap"]["FI_ci95"])
        json.dumps(report, allow_nan=False)

    def test_cli_with_train_only_pack_and_frozen_checkpoint(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            files = [f"active_matter_L_10.0_zeta_{zeta}_alpha_-1.0.hdf5" for zeta in (1, 2)]
            trajectories = [[files[0], 0], [files[0], 1], [files[1], 0]]
            ids = [f"{f}:{obj}:{s}" for f, obj in trajectories for s in range(50)]
            frames = np.random.default_rng(66).standard_normal((3, 81, 11, 4, 4)).astype("float16")
            np.save(root / "train.npy", frames)
            stats = {"channel_mean": [0.] * 11, "channel_scale": [1.] * 11}
            meta = {**stats, "version": 1, "dtype": "float16", "splits": {"train": {
                "shape": list(frames.shape), "trajectories": trajectories, "ids": ids}}}
            (root / "meta.json").write_text(json.dumps(meta))
            config = {"model": {"latent_dim": 3}, "train": {"bf16": False, "eval_batch": 17}}
            encoder = TinyEncoder(3)
            checkpoint = {"config": config, "encoder": encoder.state_dict(),
                          "stats": {key: torch.tensor(value) for key, value in stats.items()}}
            torch.save(checkpoint, root / "tiny.pth")
            torch.save({**checkpoint, "stats": {**checkpoint["stats"], "channel_scale": torch.full((11,), 2.)}},
                       root / "mismatch.pth")
            manifest = root / "runs.json"
            run = {"label": "tiny", "family": "synthetic", "seed": 0, "checkpoint": "tiny.pth"}
            manifest.write_text(json.dumps([run]))
            argv = ["--manifest", str(manifest), "--pack", str(root), "--output-dir", str(root / "results"),
                    "--device", "cpu", "--batch-size", "17"]
            with patch("physics_jepa.v1.model.Encoder", TinyEncoder):
                hierarchy.main(argv)
                report_path = root / "results/tiny/hierarchy.json"
                report = json.loads(report_path.read_text())
                self.assertEqual(report["sampling"]["split"], "train")
                self.assertEqual(report["sampling"]["groups"], 2)
                self.assertLess(report["raw"]["balanced"]["identity"]["relative_frobenius"], 1e-10)
                self.assertEqual(len(report["checkpoint_sha256"]), 64)
                self.assertEqual(len(report["lag"]), 3)
                with np.load(report_path.with_name("panel.npz"), allow_pickle=False) as panel:
                    self.assertEqual(panel["Z"].shape, (3, 74, 4, 3))
                    self.assertEqual(panel["Z"].dtype, np.float32)
                    np.testing.assert_array_equal(panel["groups"], [[-1, 1], [-1, 1], [-1, 2]])
                    np.testing.assert_array_equal(panel["starts"], np.arange(74))
                    t, start, dx, dy, d4 = panel["view_plan"][0, 0, 0]
                    self.assertEqual((t, start), (0, 0))
                    self.assertEqual(panel["trajectory_ids"][0], f"{files[0]}:0")
                    self.assertTrue(np.isfinite(panel["Z"]).all())
                with self.assertRaises(FileExistsError):
                    hierarchy.main(argv)
                hierarchy.main(argv + ["--skip-existing"])
                self.assertEqual(json.loads(report_path.read_text()), report)
                manifest.write_text(json.dumps([{**run, "checkpoint": "mismatch.pth"}]))
                with self.assertRaisesRegex(ValueError, "normalization must match"):
                    hierarchy.main(argv + ["--force"])
                self.assertEqual(json.loads(report_path.read_text()), report)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
