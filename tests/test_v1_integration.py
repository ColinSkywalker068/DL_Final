import random
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np
import torch
from torch import nn

from instructions import score
from physics_jepa.v1.config import CONFIG_DIR, optimizer_updates, read_config
from physics_jepa.v1.data import Observations
from physics_jepa.v1.evaluation import extract, probe_validation, write_embedding_archive
from physics_jepa.v1.frame_cache import build_frame_cache
from physics_jepa.v1.run import FRAME_CACHE_PREDECESSOR, compatible_input_manifest
from physics_jepa.v1.training import load_checkpoint, make_optimizer, save_checkpoint, seed_everything


class IntegrationTests(unittest.TestCase):
    def test_cache_resume_preserves_other_provenance_checks(self):
        shared_source = "physics_jepa/v1/model.py"
        cache_source = "physics_jepa/v1/frame_cache.py"
        old = {"official_contexts": 100, "code_sha256": {**FRAME_CACHE_PREDECESSOR, shared_source: "unchanged"}}
        new = {
            "official_contexts": 100,
            "code_sha256": {**dict.fromkeys(FRAME_CACHE_PREDECESSOR, "new"),
                            shared_source: "unchanged", cache_source: "new"},
        }
        self.assertTrue(compatible_input_manifest(old, new, cache_enabled=True))
        self.assertFalse(compatible_input_manifest(old, new, cache_enabled=False))
        self.assertFalse(compatible_input_manifest(old, {**new, "official_contexts": 101}, cache_enabled=True))
        new["code_sha256"][shared_source] = "model-changed"
        self.assertFalse(compatible_input_manifest(old, new, cache_enabled=True))

    def test_checkpoint_roundtrip_and_exact_next_update(self):
        config = {**read_config("smoke")["train"], "updates": 3}
        seed_everything(75)
        model = nn.Linear(3, 2)
        optimizer, scheduler = make_optimizer(model, config)

        def update():
            optimizer.zero_grad(set_to_none=True)
            inputs = torch.rand(4, 3) * (random.random() + np.random.random())
            model(inputs).square().mean().backward()
            optimizer.step()
            scheduler.step()

        update()
        manifest = {"id": "fixture"}
        with TemporaryDirectory() as temp:
            path = Path(temp) / "latest.pth"
            save_checkpoint(path, model, optimizer, scheduler, update=1, best={}, seed=75, config=config,
                            stats={}, manifest=manifest, wandb_id=None)
            update()
            restored = nn.Linear(3, 2)
            opt2, lr2 = make_optimizer(restored, config)
            state = load_checkpoint(path, restored, opt2, lr2, seed=75, config=config, manifest=manifest)
            self.assertEqual(state["sampler"], {"seed": 75, "next_update": 1})
            expected = [p.detach().clone() for p in model.parameters()]
            expected_lr = scheduler.get_last_lr()
            model, optimizer, scheduler = restored, opt2, lr2
            update()
            self.assertEqual(expected_lr, scheduler.get_last_lr())
            for actual, target in zip(restored.parameters(), expected, strict=True):
                torch.testing.assert_close(actual, target, rtol=0, atol=0)

    def test_all_configuration_overlays(self):
        for path in CONFIG_DIR.glob("*.yaml"):
            with self.subTest(variant=path.stem):
                config = read_config(path.stem)
                self.assertIn(config["model"]["pooling"], ("hybrid", "statistical", "attentive"))
                if path.stem != "smoke":
                    self.assertEqual(config["train"]["batch_size"], 128)
                    if config["train"]["epochs"] is None:
                        self.assertEqual(config["train"]["updates"], 10_000)
        for dim in (32, 64, 128, 256):
            self.assertEqual(read_config("default", [f"model.latent_dim={dim}"])["model"]["latent_dim"], dim)

    def test_one_shift_epoch_budget_uses_official_window_count(self):
        cfg = read_config("one-shift-30epochs")
        self.assertTrue(cfg["augmentation"])
        self.assertEqual(cfg["shifted_views"], 1)
        self.assertEqual(cfg["loss"]["shift"], 0)
        self.assertEqual(cfg["train"]["epochs"], 30)
        self.assertEqual(optimizer_updates(cfg["train"], 12_950), 3036)
        self.assertEqual(optimizer_updates(cfg["train"], 128), 30)
        self.assertEqual(optimizer_updates(read_config("default")["train"], 12_950), 10_000)

    def test_matched_baselines_change_only_objective(self):
        v1 = read_config("one-shift-30epochs")
        for kind in ("none", "vicreg", "sigreg"):
            with self.subTest(kind=kind):
                baseline = read_config("matched-baseline-30epochs", [f"regularizer.kind={kind}"])
                for key in ("model", "train", "augmentation", "shifted_views", "longer_horizons", "seeds"):
                    self.assertEqual(baseline[key], v1[key])
                self.assertEqual(baseline["anchors"]["bank"], "none")
                for key in ("observation", "shift", "scale", "diversity"):
                    self.assertEqual(baseline["loss"][key], 0.0)
                for key in ("jepa", "immediate", "longer"):
                    self.assertEqual(baseline["loss"][key], v1["loss"][key])
                self.assertEqual(baseline["regularizer"]["kind"], kind)
                self.assertEqual(baseline["regularizer"]["vic_std"], 20.0)
                self.assertEqual(baseline["regularizer"]["vic_cov"], 1.0)
                self.assertEqual(baseline["regularizer"]["sig_weight"], 0.5)
                self.assertEqual(baseline["regularizer"]["sig_slices"], 1024)

    def test_frozen_export_ids_labels_and_official_probe_parity(self):
        with TemporaryDirectory() as raw:
            root = Path(raw) / "active_matter"
            rng = np.random.default_rng(3)
            for split in ("train", "valid", "test"):
                folder = root / "data" / split
                folder.mkdir(parents=True)
                for i in range(3):
                    with h5py.File(folder / f"fixture_{i}.h5", "w") as f:
                        shape = (2, 17, 4, 4)
                        for key, suffix in (("t0_fields/concentration", ()), ("t1_fields/velocity", (2,)),
                                            ("t2_fields/D", (2, 2)), ("t2_fields/E", (2, 2))):
                            f[key] = rng.normal(size=shape + suffix).astype(np.float32)
                        f["scalars/alpha"], f["scalars/zeta"], f["scalars/L"] = i + 1, i**2 + 1, 10.
                        d = f.create_group("dimensions")
                        d.attrs["spatial_dims"] = ["x", "y"]
                        d["x"] = d["y"] = np.linspace(0, 10, 4)
                        d["time"] = np.arange(17) * .25
                        for axis in ("x", "y"):
                            f.create_group(f"boundary_conditions/{axis}").attrs["bc_type"] = "PERIODIC"

            class Readout(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.head = nn.Linear(11, 4)

                def forward(self, x):
                    self_test.assertFalse(torch.is_grad_enabled())
                    self_test.assertFalse(self.training)
                    return self.head(x.mean((2, 3, 4)))

            self_test = self
            encoder = Readout()
            originals = [p.detach().clone() for p in encoder.parameters()]
            splits = {s: extract(encoder, Observations(root, s, labels=True), lambda x: x,
                                 torch.device("cpu"), 4, 0, False)[0] for s in score.SPLITS}
            for p, old in zip(encoder.parameters(), originals, strict=True):
                torch.testing.assert_close(p, old)
                self.assertIsNone(p.grad)
            ds = Observations(root, "train")
            self.assertFalse(ds.physical_params_idx)
            self.assertNotIn("physical_params", ds[0])
            request = (0, 8, ((0, 0),))
            clips, q, _ = ds[request]
            cache_root = Path(raw) / "frames"
            build_frame_cache(ds, cache_root, workers=1)
            cached = Observations(root, "train", labels=True, frame_cache=cache_root)
            for actual, expected in zip(cached[request][0].values(), clips.values(), strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(cached[4]["context"], ds[4]["context"], rtol=0, atol=0)
            torch.testing.assert_close(cached[4]["physical_params"], splits["train"]["labels"][4].float())
            self.assertEqual(set(clips), {0, 4, 8})
            self.assertFalse(q)
            final = Path(raw) / "submission.npz"
            write_embedding_archive(final, 4, splits)
            score.reference.__defaults__[0].clear()
            _, (ridge, linear), (neighbors, knn) = score.score(final, root)
            score.reference.__defaults__[0].clear()
            dev = probe_validation({s: data["embeddings"] for s, data in splits.items() if s != "test"},
                                   {s: data["labels"] for s, data in splits.items() if s != "test"})
            self.assertEqual(ridge, dev["linear"]["penalty"])
            self.assertEqual(neighbors, dev["knn"]["k"])
            np.testing.assert_array_equal(linear, [dev["linear"]["alpha"], dev["linear"]["zeta"]])
            np.testing.assert_array_equal(knn, [dev["knn"]["alpha"], dev["knn"]["zeta"]])
