import unittest

from physics_jepa.v2_1.config import read_config


class V6PresetTests(unittest.TestCase):
    def test_preset_resolves_with_alignment_fade_and_lda_mining(self):
        config = read_config("v6")
        self.assertEqual(config["name"], "active-matter-v6")
        self.assertEqual(config["augmentation"]["group"], "d4")

        criterion = config["criterion"]
        add_criterion = read_config("full-d4-v3add")["criterion"]
        self.assertEqual(criterion["kind"], "full")
        self.assertEqual(criterion["lam"], 0.3)
        self.assertEqual(criterion["weights"], add_criterion["weights"])
        self.assertEqual(criterion["weights_end"], add_criterion["weights_end"])

        mining = config["sampling"]["replica_mining"]
        self.assertEqual(mining["descriptor"], "lda")
        self.assertEqual(mining["lda_dims"], 8)
        self.assertEqual(mining["k"], 1)
        self.assertEqual(mining["start"], 500)
        self.assertEqual(mining["ramp"], 500)

        self.assertEqual(config["observation"], {
            "path": "/scratch/yz11445/fall26/data/v2_4_obs/train-observations.npz",
            "weight": 0.25,
            "future": 0.5,
            "select": ["alignment"],
            "schedule": {"start": 0.25, "end": 0.0, "hold": 250, "ramp": 750, "shape": "cosine"},
        })
