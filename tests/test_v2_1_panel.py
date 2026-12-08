"""CPU checks for the V2.1 held-out panel."""
import contextlib
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from physics_jepa.v2_1 import panel


class PanelTests(unittest.TestCase):
    def test_sample_panel_is_seeded_and_in_bounds(self):
        first = panel.sample_panel(24, 42)
        again = panel.sample_panel(24, 42)
        other = panel.sample_panel(24, 43)
        self.assertEqual(first["horizons"], (4, 8, 16))
        self.assertEqual(first["starts"].shape, (24, 4, 2))
        self.assertEqual(first["context_shifts"].shape, (24, 4, 2, 2, 2))
        self.assertEqual(first["future_shifts"].shape, (24, 4, 2, 3, 2, 2))
        for name, limit in (("starts", 62), ("context_shifts", 224), ("future_shifts", 224)):
            self.assertTrue(torch.equal(first[name], again[name]))
            self.assertFalse(torch.equal(first[name], other[name]))
            self.assertTrue(((first[name] >= 0) & (first[name] < limit)).all())
        self.assertTrue((first["starts"][..., 0] != first["starts"][..., 1]).any())
        self.assertTrue((first["context_shifts"][..., 0, :] != first["context_shifts"][..., 1, :]).any())

    def test_encode_preserves_time_role_view_order_and_applies_cyclic_shifts(self):
        plan = {
            "horizons": (4, 8),
            "starts": torch.tensor([[[1, 3]]]),
            "context_shifts": torch.tensor([[[[[0, 0], [1, 0]], [[0, 1], [1, 1]]]]]),
            "future_shifts": torch.tensor([[[[
                [[0, 0], [0, 1]], [[1, 0], [1, 1]],
            ], [
                [[1, 0], [0, 0]], [[0, 1], [1, 1]],
            ]]]]),
        }
        axis = torch.arange(224, dtype=torch.float32)
        field = 2 * axis[:, None] + axis
        reads, batches = [], []

        def frames(traj, start):
            reads.append((traj, start))
            return (field + 1000 * start).expand(11, 4, -1, -1)

        def encode(batch):
            self.assertEqual(batch.shape[1:], (11, 4, 224, 224))
            batches.append(len(batch))
            return batch[:, 0, 0, :1, :2].squeeze(1)

        E, F = panel.encode_panel(encode, frames, plan, batch_size=5)
        self.assertEqual(E.shape, (1, 1, 2, 2, 2))
        self.assertEqual(F.shape, (1, 1, 2, 2, 2, 2))
        torch.testing.assert_close(E[0, 0], E.new_tensor([
            [[1000, 1001], [1446, 1447]],
            [[3223, 3000], [3669, 3446]],
        ]))
        torch.testing.assert_close(F[0, 0], F.new_tensor([
            [[[5000, 5001], [5223, 5000]], [[9446, 9447], [9669, 9446]]],
            [[[7446, 7447], [7000, 7001]], [[11223, 11000], [11669, 11446]]],
        ]))
        self.assertCountEqual(reads, [(0, t) for t in (1, 3, 5, 7, 9, 11)])
        self.assertEqual(batches, [5, 5, 2])

    def test_geometry_uses_centered_singular_value_spectrum(self):
        Z = torch.tensor([[3., 0., 0.], [-3., 0., 0.], [0., 1., 0.], [0., -1., 0.]])
        result = panel.geometry(Z + torch.tensor([1., 2., 55.]))
        self.assertAlmostEqual(result["total_variance"], 20 / 3)
        self.assertAlmostEqual(result["effective_rank"], math.exp(-.75 * math.log(.75) - .25 * math.log(.25)))

    def test_composition_recovers_known_traces(self):
        rng = torch.Generator().manual_seed(11)
        R, J, steps, d = 4096, 4, 40, 8
        p = 1.5 * torch.randn(R, 2, generator=rng)
        phases = 2 * math.pi * torch.rand(R, 1, 1, generator=rng)
        eps = .6 * torch.randn(R, steps, 2, generator=rng)
        starts = torch.randint(steps, (R, J, 2), generator=rng)
        angles = (2 * math.pi * 3 / steps) * starts + phases
        q = torch.stack((angles.cos(), angles.sin()), dim=-1)
        dynamic_noise = eps[torch.arange(R)[:, None, None], starts]
        means = torch.cat((p[:, None, None, :].expand(-1, J, 2, -1), q, dynamic_noise, torch.zeros_like(q)), dim=-1)
        E = means.unsqueeze(-2) + .3 * torch.randn(R, J, 2, 2, d, generator=rng)
        result = panel.composition(E, bootstrap_reps=64)
        for key, expected, tolerance in (("P", 4.518, .15), ("D", 1.702, .06), ("A", .72, .02)):
            self.assertAlmostEqual(result["traces"][key], expected, delta=tolerance)
            lo, hi = result["trace_ci95"][key]
            self.assertLess(lo, hi)
        self.assertAlmostEqual(sum(result["fractions"].values()), 1.)
        self.assertEqual(result, panel.composition(E, bootstrap_reps=64))

    def test_composition_keeps_a_negative_cross_view_estimate(self):
        E = torch.tensor([1., -1., -1., 1.]).reshape(1, 1, 2, 2, 1).expand(2, -1, -1, -1, -1)
        result = panel.composition(E, bootstrap_reps=8)
        self.assertEqual(result["traces"], {"A": 2., "D": -2., "P": 0.})
        self.assertEqual(result["trace_ci95"]["D"], [-2., -2.])
        self.assertIsNone(result["fractions"]["D"])

    def test_lag_rotated_and_noisy_copies(self):
        rng = torch.Generator().manual_seed(19)
        du = torch.randn(1536, 16, generator=rng)
        rotation = torch.linalg.qr(torch.randn(16, 16, generator=rng))[0]
        rotated = du @ rotation.T
        clean = panel.lag_curve(du, rotated)
        noisy = panel.lag_curve(du, rotated + torch.randn(1536, 16, generator=rng))
        self.assertAlmostEqual(clean["tau"], 1., places=10)
        self.assertAlmostEqual(noisy["tau"], .5, delta=.03)
        self.assertEqual(clean["support_ranks"], {"context": 16, "future": 16})
        self.assertFalse(clean["unreliable"])

    def test_lag_independent_data_matches_within_trajectory_null(self):
        rng = torch.Generator().manual_seed(21)
        du = torch.randn(384, 4, 16, generator=rng)
        targets = torch.randn(384, 4, 2, 16, generator=rng)
        dy = targets[:, :, 0] - targets[:, :, 1]
        result = panel.lag_curve(du, dy, target_starts=targets, n_permutations=30)
        self.assertAlmostEqual(result["tau"], result["null_mean"], delta=.004)
        self.assertAlmostEqual(result["null_mean"], 16 / 1536, delta=.002)
        self.assertGreater(result["null_std"], 0)
        self.assertEqual(result, panel.lag_curve(du, dy, target_starts=targets, n_permutations=30))

    def test_null_can_swap_the_two_target_starts_of_a_single_pair(self):
        du = torch.ones(64, 1, 1)
        targets = torch.stack((du, torch.zeros_like(du)), dim=2)
        result = panel.lag_curve(du, du, target_starts=targets, n_permutations=30)
        self.assertAlmostEqual(result["tau"], 1.)
        self.assertLess(result["null_mean"], .05)

    def test_lag_flags_tiny_variance_and_small_support(self):
        x = torch.eye(16)
        tiny = panel.lag_curve(x * 1e-8, x)
        self.assertTrue(tiny["unreliable"])
        self.assertEqual(tiny["support_ranks"]["context"], 16)
        low_rank = panel.lag_curve(x[:, :1].expand_as(x), x)
        self.assertTrue(low_rank["unreliable"])
        self.assertEqual(low_rank["support_ranks"]["context"], 1)
        collapsed = panel.lag_curve(torch.zeros_like(x), x)
        self.assertTrue(collapsed["unreliable"])
        self.assertEqual(collapsed["tau"], 0.)

    def test_run_panel_reports_collapsed_encoder_as_strict_json(self):
        frame = torch.zeros(()).expand(11, 4, 224, 224)
        report = panel.run_panel(
            lambda batch: batch.new_zeros((len(batch), 2)),
            lambda traj, start: frame,
            n_traj=2, J=1, horizons=(4,), batch_size=4, bootstrap_reps=8, n_permutations=8,
        )
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["geometry"], {"total_variance": 0., "effective_rank": 0.})
        self.assertEqual(report["composition"]["traces"], {"A": 0., "D": 0., "P": 0.})
        self.assertIsNone(report["composition"]["fractions"]["P"])
        self.assertEqual(report["lag_curve"][0]["horizon"], 4)
        self.assertTrue(report["lag_curve"][0]["unreliable"])

    def test_cli_rejects_test_before_opening_checkpoint_without_final(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as exc:
            panel.main(["--checkpoint", "missing.pth", "--split", "test", "--output", "unused.json"])
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("--final", stderr.getvalue())

    def test_cli_records_requested_pairs_and_seed(self):
        frame = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)

        def encode(batch):
            return batch[:, 0, 0, 0, :2]

        inputs = encode, lambda traj, start: frame + traj + start, [("tiny", 0), ("tiny", 1)], 8, 12
        with TemporaryDirectory() as temp, patch.object(panel, "_checkpoint_adapter", return_value=inputs):
            output = Path(temp) / "panel.json"
            panel.main(["--checkpoint", "tiny.pth", "--output", str(output), "--device", "cpu",
                        "--pairs", "3", "--seed", "17", "--threads", "1"])
            report = json.loads(output.read_text())
        self.assertEqual(report["sampling"]["pairs_per_trajectory"], 3)
        self.assertEqual(report["sampling"]["seed"], 17)
        self.assertEqual(report["update"], 12)


if __name__ == "__main__":
    unittest.main()
