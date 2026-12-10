import unittest

from physics_jepa.v2_1.config import read_config


class V63PresetTests(unittest.TestCase):
    def test_preset_scales_v6_2_copies_and_training_budget(self):
        base = read_config("v6_2")
        config = read_config("v6_3")

        self.assertEqual(config, {
            **base,
            "name": "active-matter-v6-3",
            "seed": 42,
            "train": {
                **base["train"],
                "updates": 3150,
                "warmup": round(500 * 3150 / 3036),
                "max_train_gpu_hours": 15,
                "validation_every": 250,
            },
            "sampling": {**base["sampling"], "copies": 2},
        })

    def test_anchor_and_mining_schedules_keep_absolute_timing(self):
        base = read_config("v6_2")
        config = read_config("v6_3")

        schedule = config["observation"]["schedule"]
        self.assertEqual(schedule, base["observation"]["schedule"])
        self.assertEqual((schedule["hold"], schedule["ramp"]), (250, 750))

        mining = config["sampling"]["replica_mining"]
        self.assertEqual(mining, base["sampling"]["replica_mining"])
        self.assertEqual((mining["start"], mining["ramp"], mining["every"]), (500, 500, 250))
