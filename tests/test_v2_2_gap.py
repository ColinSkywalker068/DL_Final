import unittest

import numpy as np
from omegaconf import OmegaConf
from omegaconf.errors import ConfigKeyError

from physics_jepa.v2_1.config import CONFIG_DIR, read_config
from physics_jepa.v2_1.d4 import D4Sampler
from physics_jepa.v2_1.data import FRAMES, HORIZONS, TRAJECTORY_FRAMES, TrajectorySampler


MAX_START = TRAJECTORY_FRAMES - max(HORIZONS) - FRAMES


class GapConfigTests(unittest.TestCase):
    def test_legacy_variants_keep_their_resolved_config(self):
        for path in CONFIG_DIR.glob("*.yaml"):
            if path.stem in ("full-gap40", "full-d4-gap40", "full-d4-replica"):
                continue
            with self.subTest(variant=path.stem):
                expected = OmegaConf.to_container(OmegaConf.merge(
                    OmegaConf.load(CONFIG_DIR / "default.yaml"), OmegaConf.load(path),
                ), resolve=True)
                expected["train"]["warmup"] = 0 if path.stem == "smoke" else round(500 * expected["train"]["updates"] / 3036)
                sampling = expected.get("sampling", {})
                if sampling.get("copies") == 1:
                    del sampling["copies"]
                    if not sampling:
                        del expected["sampling"]
                mining = sampling.get("replica_mining")
                if mining is not None:
                    mining.setdefault("fallback", "top1")
                self.assertEqual(read_config(path.stem), expected)

    def test_gap_overlays_and_cli_override(self):
        for variant, legacy in (("full-gap40", "default"), ("full-d4-gap40", "full-d4")):
            with self.subTest(variant=variant):
                cfg = read_config(variant)
                self.assertEqual(cfg, {**read_config(legacy), "name": f"active-matter-v2.2-{variant}",
                                       "sampling": {"min_traj_gap": 40}})
                self.assertEqual(read_config(variant, ["sampling.min_traj_gap=0"])["sampling"],
                                 {"min_traj_gap": 0})
        cfg = read_config("default", [f"sampling.min_traj_gap={MAX_START}"])
        self.assertEqual(cfg, {**read_config("default"), "sampling": {"min_traj_gap": MAX_START}})

    def test_config_rejects_invalid_gaps_and_unknown_sampling_keys(self):
        for value in (-1, MAX_START + 1, 4.0, 4.5, "true", "null", "'40'"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, r"sampling\.min_traj_gap"):
                read_config("default", [f"sampling.min_traj_gap={value}"])
        with self.assertRaises(ConfigKeyError):
            read_config("default", ["sampling.min_traj_gap=40", "sampling.extra=true"])


class GapSamplingTests(unittest.TestCase):
    def test_omitted_and_zero_gap_match_legacy_rng_draws(self):
        trajectories, batch, seed, resolution = 175, 128, 42, 224
        omitted = TrajectorySampler(trajectories, batch, seed, resolution)
        zero = TrajectorySampler(trajectories, batch, seed, resolution, min_traj_gap=0)
        for update in (0, 1, 2, 100):
            rng = np.random.default_rng(np.random.SeedSequence([seed, update]))
            ids = rng.choice(trajectories, batch, replace=False)
            counts = [batch // len(HORIZONS) + ((index - update) % len(HORIZONS) < batch % len(HORIZONS))
                      for index in range(len(HORIZONS))]
            h_idx = rng.permutation(np.repeat(range(len(HORIZONS)), counts))
            t, s = rng.integers(0, MAX_START + 1, size=(2, batch))
            h = np.asarray(HORIZONS)[h_idx]
            shifts = rng.integers(0, resolution, size=(5 * batch, 2))
            starts = np.concatenate([t, t, s, t + h, s + h])
            expected = np.column_stack((np.tile(ids, 5), starts, shifts))
            for sampler in (omitted, zero):
                plan = sampler.plan(update)
                self.assertEqual(plan.clips.tobytes(), expected.tobytes())
                self.assertEqual(plan.h_idx.tobytes(), h_idx.tobytes())

    def test_plans_respect_gap_and_preserve_trajectory_horizon_and_shift_draws(self):
        legacy = TrajectorySampler(175, 128, 42)
        for gap in (1, 40, MAX_START):
            sampler = TrajectorySampler(175, 128, 42, min_traj_gap=gap)
            for update in (12, 0, 1, 12):
                with self.subTest(gap=gap, update=update):
                    plan, base = sampler.plan(update), legacy.plan(update)
                    a, b, c, y, yp = plan.clips[:, 1].reshape(5, -1)
                    self.assertTrue(np.all(np.abs(a - c) >= gap))
                    self.assertTrue(np.all((0 <= a) & (a <= MAX_START)))
                    self.assertTrue(np.all((0 <= c) & (c <= MAX_START)))
                    np.testing.assert_array_equal(plan.clips[:, 0], base.clips[:, 0])
                    np.testing.assert_array_equal(plan.clips[:, 2:], base.clips[:, 2:])
                    np.testing.assert_array_equal(plan.h_idx, base.h_idx)
                    np.testing.assert_array_equal(a, b)
                    h = np.asarray(HORIZONS)[plan.h_idx]
                    np.testing.assert_array_equal(y - a, h)
                    np.testing.assert_array_equal(yp - c, h)
                    np.testing.assert_array_equal(plan.clips, sampler.plan(update).clips)

    def test_gap40_covers_ordered_pairs_with_expected_start_marginals(self):
        gap, batch = 40, 128
        sampler = TrajectorySampler(175, batch, 42, min_traj_gap=gap)
        pairs = np.concatenate([sampler.plan(update).clips[:, 1].reshape(5, batch)[[0, 2]].T
                                for update in range(256)])
        starts = np.arange(MAX_START + 1)
        partners = np.maximum(starts - gap + 1, 0) + np.maximum(MAX_START - starts - gap + 1, 0)
        expected = partners / partners.sum()
        for column in pairs.T:
            counts = np.bincount(column, minlength=len(starts))
            np.testing.assert_array_equal(counts > 0, partners > 0)
            np.testing.assert_allclose(counts / len(pairs), expected, atol=0.004, rtol=0)
        self.assertEqual(len(np.unique(pairs, axis=0)), partners.sum())
        self.assertAlmostEqual((pairs[:, 0] < pairs[:, 1]).mean(), 0.5, delta=0.02)

    def test_d4_composes_with_gap_without_changing_its_group_draws(self):
        plain = TrajectorySampler(175, 128, 42, min_traj_gap=40)
        d4 = D4Sampler(175, 128, 42, min_traj_gap=40)
        d4_legacy = D4Sampler(175, 128, 42)
        for update in (0, 3, 0):
            plan = d4.plan(update)
            np.testing.assert_array_equal(plan.clips[:, :4], plain.plan(update).clips)
            np.testing.assert_array_equal(plan.h_idx, plain.plan(update).h_idx)
            np.testing.assert_array_equal(plan.clips[:, 4], d4_legacy.plan(update).clips[:, 4])
