import unittest

from omegaconf import OmegaConf

from physics_jepa.v1.anchors import NAMES
from physics_jepa.v1.model import HORIZONS, Encoder
from physics_jepa.v2_1.config import CONFIG_DIR, read_config
from physics_jepa.v2_1.objective import Model


ABSENT = "<absent>"
EXPECTED_CHANGES = {
    "v6_5_a1_nocopies": {"sampling.copies": ABSENT},
    "v6_5_a2_short": {"train.updates": 2100, "train.warmup": 346},
    "v6_5_a3_hard": {"sampling.replica_mining.k": 1, "sampling.replica_mining.soft": ABSENT},
    "v6_5_a4_fulld4": {"augmentation.d4_prob": ABSENT},
    "v6_5_a5_nod4": {"augmentation.group": "shift", "augmentation.d4_prob": ABSENT},
    "v6_5_a6_noanchor": {"observation": ABSENT},
    "v6_5_a7_nominer": {
        "criterion.weights": ABSENT,
        "criterion.weights_end": ABSENT,
        "sampling.replica_mining": ABSENT,
    },
    "v6_5_a8_nohorizon": {"model.horizon_embedding": False},
    "v6_5_a9_meanminer": {
        "sampling.replica_mining.descriptor": ABSENT,
        "sampling.replica_mining.lda_dims": ABSENT,
    },
    "v6_5_b1_copies3": {"sampling.copies": 3},
    "v6_5_b2_lam02": {"criterion.lam": 0.2},
    "v6_5_b3_lam05": {"criterion.lam": 0.5},
    "v6_5_b4_obs015": {"observation.weight": 0.15, "observation.schedule.start": 0.15},
    "v6_5_b5_obs040": {"observation.weight": 0.40, "observation.schedule.start": 0.40},
    "v6_5_b6_floor05": {"observation.schedule.end": 0.05},
    "v6_5_b7_lda16": {"sampling.replica_mining.lda_dims": 16},
    "v6_5_b8_dim128": {"model.latent_dim": 128},
}


def deep_diff(base, config, prefix=""):
    changes = {}
    for key in sorted(base.keys() | config.keys()):
        before, after = base.get(key, ABSENT), config.get(key, ABSENT)
        path = f"{prefix}{key}"
        if isinstance(before, dict) and isinstance(after, dict):
            changes.update(deep_diff(before, after, f"{path}."))
        elif before != after:
            changes[path] = (before, after)
    return changes


class V65PresetTests(unittest.TestCase):
    def test_presets_change_only_their_intended_factor(self):
        base = read_config("v6_3")
        source = OmegaConf.to_container(OmegaConf.load(CONFIG_DIR / "v6_3.yaml"))
        for variant, expected in EXPECTED_CHANGES.items():
            with self.subTest(variant=variant):
                self.assertIn(variant, {path.stem for path in CONFIG_DIR.glob("*.yaml")})
                resolved = read_config(variant)
                self.assertEqual({path: after for path, (_, after) in deep_diff(base, resolved).items()},
                                 expected)

                preset = OmegaConf.to_container(OmegaConf.load(CONFIG_DIR / f"{variant}.yaml"))
                expected_source = {key: value for key, value in expected.items() if key != "train.warmup"}
                if variant == "v6_5_a1_nocopies":
                    expected_source["sampling.copies"] = 1
                self.assertEqual({path: after for path, (_, after) in deep_diff(source, preset).items()},
                                 expected_source)

    def test_wider_latents_size_encoder_predictor_readers_and_observation_heads(self):
        config = read_config("v6_5_b8_dim128")
        dim = config["model"]["latent_dim"]
        model = Model(Encoder(**config["model"]), dim, config["criterion"]["kind"],
                      observation="observation" in config)

        self.assertEqual(model.encoder.pool.fusion[-1].out_features, 128)
        self.assertEqual(model.predictor.mlp[0].in_features, 128 + model.predictor.horizons.embedding_dim)
        self.assertEqual(model.predictor.mlp[-1].out_features, 128)
        self.assertEqual([tuple(reader.weight.shape) for reader in model.readers],
                         [(128, 128)] * len(HORIZONS))
        self.assertEqual({h: tuple(head.weight.shape) for h, head in model.heads.items()},
                         {str(h): (len(NAMES), 128) for h in (0, *HORIZONS)})
