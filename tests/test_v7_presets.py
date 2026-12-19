import unittest

from omegaconf import OmegaConf

from physics_jepa.v2_1.config import CONFIG_DIR, read_config


ABSENT = "<absent>"
THIRD = 1 / 3
NO_MINING = {
    "criterion.weights": ABSENT,
    "criterion.weights_end": ABSENT,
    "sampling.replica_mining": ABSENT,
}
EXPECTED_CHANGES = {
    # Relations.
    "v7_r1_noview": {"criterion.weights": [0, 0.5, 0.5, 0], "criterion.weights_end": [0, THIRD, THIRD, THIRD]},
    "v7_r2_notraj": {"criterion.weights": [0.5, 0, 0.5, 0], "criterion.weights_end": [THIRD, 0, THIRD, THIRD]},
    "v7_r3_nofuture": {"criterion.weights": [0.5, 0.5, 0, 0], "criterion.weights_end": [THIRD, THIRD, 0, THIRD]},
    "v7_r4_noreplica": dict(NO_MINING),
    "v7_r5_nocontrol": {"criterion.kind": "no-control"},
    "v7_r6_identityreaders": {"criterion.kind": "identity-readers"},
    "v7_r7_viewonly": {"criterion.kind": "view-only", **NO_MINING},
    # Scaffold (the V6.5 ablations, rebased onto V7).
    "v7_s1_onecopy": {"sampling.copies": ABSENT},
    "v7_s2_short": {"train.updates": 2100, "train.warmup": 346},
    "v7_s3_hard": {"sampling.replica_mining.k": 1, "sampling.replica_mining.soft": ABSENT},
    "v7_s4_fulld4": {"augmentation.d4_prob": ABSENT},
    "v7_s5_nod4": {"augmentation.group": "shift", "augmentation.d4_prob": ABSENT},
    "v7_s6_noanchor": {"observation": ABSENT},
    "v7_s7_nohorizon": {"model.horizon_embedding": False},
    "v7_s8_meanminer": {"sampling.replica_mining.descriptor": ABSENT, "sampling.replica_mining.lda_dims": ABSENT},
    # Criterion scale and matched VICReg.
    "v7_l1_lam02": {"criterion.lam": 0.2},
    "v7_l2_lam01": {"criterion.lam": 0.1},
    "v7_m2_vicreg": {"criterion.kind": "vicreg", "criterion.lam": 1.0, **NO_MINING},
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


class V7PresetTests(unittest.TestCase):
    def test_presets_change_only_their_intended_factor(self):
        base = read_config("v7")
        source = OmegaConf.to_container(OmegaConf.load(CONFIG_DIR / "v7.yaml"))
        for variant, expected in EXPECTED_CHANGES.items():
            with self.subTest(variant=variant):
                resolved = read_config(variant)
                self.assertEqual({path: after for path, (_, after) in deep_diff(base, resolved).items()}, expected)
                preset = OmegaConf.to_container(OmegaConf.load(CONFIG_DIR / f"{variant}.yaml"))
                # The source YAML omits the derived warm-up and states the single copy explicitly.
                expected_source = {key: value for key, value in expected.items() if key != "train.warmup"}
                if variant == "v7_s1_onecopy":
                    expected_source["sampling.copies"] = 1
                self.assertEqual({path: after for path, (_, after) in deep_diff(source, preset).items()},
                                 expected_source)

    def test_presets_resolve_for_every_planned_seed(self):
        for variant in EXPECTED_CHANGES:
            for seed in (137, 42, 1):
                with self.subTest(variant=variant, seed=seed):
                    self.assertEqual(read_config(variant, [f"seed={seed}"])["seed"], seed)

    def test_every_v7_preset_is_listed(self):
        on_disk = {path.stem for path in CONFIG_DIR.glob("v7_*.yaml")}
        self.assertEqual(on_disk, set(EXPECTED_CHANGES))


if __name__ == "__main__":
    unittest.main()
