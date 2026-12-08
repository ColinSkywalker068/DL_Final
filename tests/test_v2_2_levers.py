from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from physics_jepa.v2_1.config import CONFIG_DIR, read_config
from physics_jepa.v2_1.d4 import D4Sampler
from physics_jepa.v2_1.data import FRAMES, HORIZONS, MAX_START, TRAJECTORY_FRAMES, TrajectorySampler
from physics_jepa.v2_1.objective import Model, Objective


class LeverConfigTests(unittest.TestCase):
    def test_legacy_configs_omit_both_keys(self):
        for variant in CONFIG_DIR.glob("*.yaml"):
            if variant.stem == "full-d4-replica":
                continue
            with self.subTest(variant=variant.stem):
                cfg = read_config(variant.stem)
                if "replica_mining" in cfg.get("sampling", {}):
                    continue
                self.assertNotIn("weights", cfg["criterion"])
                self.assertNotIn("min_start", cfg.get("sampling", {}))

    def test_keys_are_opt_in_from_overlay_or_cli(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "default.yaml").write_bytes((CONFIG_DIR / "default.yaml").read_bytes())
            (root / "levers.yaml").write_text(
                "criterion:\n  weights: [0, 0.5, 0.5]\nsampling:\n  min_start: 16\n"
            )
            with patch("physics_jepa.v2_1.config.CONFIG_DIR", root):
                cfg = read_config("levers", ["sampling.min_traj_gap=24"])
        self.assertEqual(cfg["criterion"]["weights"], [0, 0.5, 0.5])
        self.assertEqual(cfg["sampling"], {"min_start": 16, "min_traj_gap": 24})
        cfg = read_config("full-d4-gap40", ["sampling.min_start=21", "criterion.weights=[0, 1, 2]"])
        self.assertEqual(cfg["criterion"]["weights"], [0, 1, 2])
        self.assertEqual(cfg["sampling"], {"min_start": 21, "min_traj_gap": 40})
        self.assertEqual(read_config("default", ["sampling.min_start=0"])["sampling"], {"min_start": 0})

    def test_weights_require_three_nonnegative_finite_numbers_with_positive_sum(self):
        for value in ("null", "1", "{}", "[1, 0]", "[1, 0, 0, 0]", "[0, 0, 0]", "[1, -1, 0]",
                      "[1, .nan, 0]", "[1, .inf, 0]", "[1, true, 0]", "[1, '1', 0]"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, r"criterion\.weights"):
                read_config("default", [f"criterion.weights={value}"])
        for variant in ("jepa-only", "vicreg", "sigreg"):
            with self.subTest(variant=variant), self.assertRaisesRegex(ValueError, "relational criteria"):
                read_config(variant, ["criterion.weights=[1, 0, 0]"])

    def test_min_start_validates_integer_bounds_and_gap_feasibility(self):
        for value in (-1, MAX_START + 1, 16.0, "true", "null", "'16'"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, r"sampling\.min_start"):
                read_config("default", [f"sampling.min_start={value}"])
        with self.assertRaisesRegex(ValueError, r"min_start.*min_traj_gap"):
            read_config("full-d4-gap40", ["sampling.min_start=22"])


class LeverObjectiveTests(unittest.TestCase):
    def test_override_changes_only_the_relation_reward(self):
        d, batch = 4, 12
        torch.manual_seed(3)
        z = torch.randn(5 * batch, d)
        horizons = torch.arange(batch) % len(HORIZONS)
        cfg = read_config("view-only", ["criterion.weights=[0, 1, 2]"])["criterion"]
        model = Model(torch.nn.Identity(), d, cfg["kind"])
        plain = Objective(read_config("view-only")["criterion"])(model, z, horizons, update=7)
        weighted = Objective(cfg)(model, z, horizons, update=7)
        for key in ("jepa", "cost", "view", "traj", "fut"):
            torch.testing.assert_close(weighted[key], plain[key], rtol=0, atol=0)
        expected = plain["cost"] - 2 * (plain["traj"] + 2 * plain["fut"]) / d
        torch.testing.assert_close(weighted["geometry"], expected, rtol=0, atol=0)
        torch.testing.assert_close(weighted["total"], plain["jepa"] + cfg["lam"] * expected, rtol=0, atol=0)
        self.assertNotEqual(weighted["geometry"].item(), plain["geometry"].item())

    def test_implicit_weights_match_explicit_legacy_weights_bit_for_bit(self):
        d, batch = 4, 12
        torch.manual_seed(3)
        z = torch.randn(5 * batch, d)
        horizons = torch.arange(batch) % len(HORIZONS)
        for variant, weights in (("default", [1 / 3] * 3), ("view-only", [1, 0, 0]),
                                 ("view-traj", [0.5, 0.5, 0]), ("full-sigreg", [1 / 3] * 3),
                                 ("identity-readers", [1 / 3] * 3), ("no-control", [1 / 3] * 3)):
            with self.subTest(variant=variant):
                cfg = read_config(variant)["criterion"]
                model = Model(torch.nn.Identity(), d, cfg["kind"])
                legacy = Objective(cfg)(model, z, horizons, update=7)
                explicit = read_config(variant, [f"criterion.weights={weights}"])["criterion"]
                actual = Objective(explicit)(model, z, horizons, update=7)
                torch.testing.assert_close(actual, legacy, rtol=0, atol=0)


class LeverSamplingTests(unittest.TestCase):
    def test_zero_floor_preserves_plan_bytes_with_and_without_gap_and_d4(self):
        for sampler_type in (TrajectorySampler, D4Sampler):
            for gap in (0, 24):
                legacy = sampler_type(175, 128, 42, min_traj_gap=gap)
                zero = sampler_type(175, 128, 42, min_traj_gap=gap, min_start=0)
                for update in (0, 1, 12):
                    with self.subTest(sampler=sampler_type, gap=gap, update=update):
                        base, plan = legacy.plan(update), zero.plan(update)
                        self.assertEqual(plan.clips.tobytes(), base.clips.tobytes())
                        self.assertEqual(plan.h_idx.tobytes(), base.h_idx.tobytes())

    def test_floor_and_gap_preserve_other_draws_and_compose_with_d4(self):
        for minimum, gap in ((16, 0), (16, 24), (16, 45), (MAX_START, 0)):
            plain = TrajectorySampler(175, 128, 42, min_start=minimum, min_traj_gap=gap)
            d4 = D4Sampler(175, 128, 42, min_start=minimum, min_traj_gap=gap)
            legacy = D4Sampler(175, 128, 42)
            for update in (0, 4, 1, 4):
                with self.subTest(minimum=minimum, gap=gap, update=update):
                    plan, base = d4.plan(update), legacy.plan(update)
                    t, view_t, s, future_t, future_s = plan.clips[:, 1].reshape(5, -1)
                    starts = np.stack((t, s))
                    self.assertTrue(np.all((minimum <= starts) & (starts <= MAX_START)))
                    self.assertTrue(np.all(np.abs(t - s) >= gap))
                    np.testing.assert_array_equal(t, view_t)
                    h = np.asarray(HORIZONS)[plan.h_idx]
                    np.testing.assert_array_equal(future_t, t + h)
                    np.testing.assert_array_equal(future_s, s + h)
                    self.assertLessEqual(max(future_t.max(), future_s.max()) + FRAMES, TRAJECTORY_FRAMES)
                    np.testing.assert_array_equal(plan.clips[:, :4], plain.plan(update).clips)
                    np.testing.assert_array_equal(plan.clips[:, 0], base.clips[:, 0])
                    np.testing.assert_array_equal(plan.clips[:, 2:], base.clips[:, 2:])
                    np.testing.assert_array_equal(plan.h_idx, base.h_idx)
                    np.testing.assert_array_equal(plan.clips, d4.plan(update).clips)
