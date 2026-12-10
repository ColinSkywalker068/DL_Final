import unittest

from physics_jepa.v2_1.config import read_config


class V62PresetTests(unittest.TestCase):
    def test_preset_resolves_with_half_d4_and_soft_lda_mining(self):
        config = read_config("v6_2")
        base = read_config("v6")
        self.assertEqual(config["name"], "active-matter-v6-2")
        self.assertEqual(config["seed"], 42)
        self.assertEqual(config["augmentation"], {"group": "d4", "d4_prob": 0.5})

        self.assertEqual(config["criterion"], base["criterion"])
        self.assertEqual(config["observation"], base["observation"])
        self.assertEqual(config["model"], base["model"])
        self.assertEqual(config["train"], base["train"])
        self.assertEqual(config["train"]["updates"], 2100)
        self.assertEqual(config["train"]["warmup"], 346)

        mining = base["sampling"]["replica_mining"]
        self.assertEqual(config["sampling"], {
            "replica_mining": {**mining, "k": 3, "soft": {"temperature": 0.05}},
        })
