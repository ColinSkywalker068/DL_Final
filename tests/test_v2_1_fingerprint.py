import unittest

import numpy as np


class FingerprintTests(unittest.TestCase):
    def test_planted_variance_components(self):
        from physics_jepa.v2_1.fingerprint import analyze

        ids = [f"shard{group}.h5:{traj}:{start}"
               for group in range(2) for traj in range(2) for start in range(2)]
        labels = [(group, 1) for group in range(2) for _ in range(4)]
        planted = {
            "between_parameter_group": ([0, 0, 0, 0, 1, 1, 1, 1], 0.0),
            "within_group_between_trajectory": ([-1, -1, 1, 1, -1, -1, 1, 1], 1.0),
            "within_trajectory": ([-1, 1, -1, 1, -1, 1, -1, 1], None),
        }
        for component, (values, expected_index) in planted.items():
            with self.subTest(component=component):
                z = np.column_stack((values, np.full(len(ids), 7)))
                report = analyze({s: z for s in ("train", "val")},
                                 {s: labels for s in ("train", "val")},
                                 {s: ids for s in ("train", "val")})
                for split in ("train", "val"):
                    for space in ("raw", "z_scored"):
                        result = report[split][space]
                        for name, fraction in result["fractions"].items():
                            self.assertAlmostEqual(fraction, float(name == component))
                        self.assertAlmostEqual(result["fractions"][component], 1.0)
                        self.assertEqual(result["fingerprint_index"], expected_index)
                    self.assertAlmostEqual(report[split]["z_scored"]["total_trace"], 1.0)
                    self.assertEqual(report[split]["counts"]["trajectories"], 4)

    def test_window_weighting_and_training_scaler(self):
        from physics_jepa.v2_1.fingerprint import analyze

        ids = ["one.h5:0:0", "one.h5:0:1", "one.h5:1:0", "two.h5:0:0"]
        labels = [(0, 1), (0.00000001, 1), (0, 1), (1, 1)]
        train = np.array([[0.], [2.], [4.], [9.]])
        report = analyze({"train": train, "val": 2 * train},
                         {s: labels for s in ("train", "val")},
                         {s: ids for s in ("train", "val")})
        raw = report["train"]["raw"]
        self.assertAlmostEqual(raw["traces"]["between_parameter_group"], 147 / 16)
        self.assertAlmostEqual(raw["traces"]["within_group_between_trajectory"], 1.5)
        self.assertAlmostEqual(raw["traces"]["within_trajectory"], 0.5)
        self.assertAlmostEqual(raw["total_trace"], 179 / 16)
        self.assertEqual(report["train"]["counts"]["groups"], 2)
        self.assertAlmostEqual(report["val"]["z_scored"]["total_trace"], 4.0)

    def test_neighborhoods_exclude_own_trajectory_and_report_unseen_groups(self):
        from physics_jepa.v2_1.fingerprint import analyze

        ids = {
            "train": [f"f.h5:{traj}:{i}" for traj in range(3) for i in range(20)],
            "val": ["v.h5:0:0"],
        }
        labels = {"train": [(0, 1)] * 40 + [(1, 1)] * 20, "val": [(2, 1)]}
        report = analyze({"train": np.repeat([0., 1., 10.], 20)[:, None], "val": [[0.]]},
                         labels, ids)
        self.assertEqual(report["val"]["parameter_groups_shared_with_train"], 0)
        for k in ("5", "20"):
            val = report["val"]["neighbors"][k]
            self.assertEqual(val["group_purity"], 0.0)
            self.assertEqual(val["mean_distinct_trajectories"], 1.0)
            self.assertEqual(val["mean_modal_trajectory_fraction"], 1.0)
            train = report["train"]["neighbors"][k]
            self.assertAlmostEqual(train["group_purity"], 2 / 3)
            self.assertEqual(train["mean_distinct_trajectories"], 1.0)
            self.assertEqual(train["mean_modal_trajectory_fraction"], 1.0)
