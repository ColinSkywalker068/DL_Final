import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from omegaconf import OmegaConf
import torch

from instructions import score
from physics_jepa import probe
from physics_jepa.utils.model_utils import ConvEncoder


class OfficialStageTwoTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.root = self.folder / "active_matter"
        dataset_path = patch.dict(os.environ, THE_WELL_DATA_DIR=folder.name)
        dataset_path.start()
        self.addCleanup(dataset_path.stop)
        self.cfg = OmegaConf.create({
            "seed": 42,
            "variant": "vicreg",
            "dataset": {"name": "active_matter", "num_frames": 4, "num_chans": 1, "resolution": 8, "offset": 1},
            "model": {"dims": [2, 2, 2, 2], "num_res_blocks": [0, 0, 0, 0]},
            "train": {"prefetch_factor": 2},
            "ft": {
                "embedding_batch_size": 7, "embedding_workers": 0, "max_windows": 16,
                "batch_size": 8, "lr": 0.01, "num_epochs": 2, "knn_k": 5,
            },
        })
        for split_number, split in enumerate(("train", "valid", "test")):
            directory = self.root / "data" / split
            directory.mkdir(parents=True)
            for filename, offset, labels in (("z.hdf5", 100, (-1, 7)), ("a.hdf5", 0, (-3, 2))):
                n_objects = 2 if split == "train" else 1
                signal = 200 * split_number + offset + 30 * np.arange(n_objects)[:, None] + np.arange(24)
                concentration = np.broadcast_to(signal[:, :, None, None], (n_objects, 24, 8, 8))
                with h5py.File(directory / filename, "w") as handle:
                    handle["t0_fields/concentration"] = concentration.astype(np.float32)
                    handle["scalars/zeta"] = labels[1]
                    handle["scalars/alpha"] = labels[0]

    def export_with_identity_encoder(self):
        splits = {
            split: probe.extract_embeddings(self.cfg, split, torch.nn.Identity(), torch.device("cpu"))
            for split in ("train", "val", "test")
        }
        path = self.folder / "embeddings.npz"
        probe.write_embedding_archive(path, self.cfg.dataset.num_frames, splits)
        return path

    def test_complete_archive_preserves_loader_order_features_labels_and_string_ids(self):
        self.cfg.ft.embedding_workers = 2
        path = self.export_with_identity_encoder()
        with np.load(path, allow_pickle=False) as archive:
            self.assertEqual(archive["num_frames"].shape, ())
            self.assertEqual(archive["num_frames"].dtype.kind, "i")
            self.assertEqual(int(archive["num_frames"]), 4)
            for split_number, split in enumerate(("train", "val", "test")):
                n_objects = 2 if split == "train" else 1
                want_ids, want_labels, want_features = [], [], []
                for file, offset, labels in (("a.hdf5", 0, [-3, 2]), ("z.hdf5", 100, [-1, 7])):
                    for row in range(n_objects):
                        for t0 in range(17):
                            want_ids.append(f"{file}:{row}:{t0}")
                            want_labels.append(labels)
                            want_features.append([200 * split_number + offset + 30 * row + t0 + 1.5])
                self.assertEqual(archive[f"ids_{split}"].dtype.kind, "U")
                np.testing.assert_array_equal(archive[f"ids_{split}"], want_ids)
                np.testing.assert_array_equal(archive[f"y_{split}"], want_labels)
                np.testing.assert_array_equal(archive[f"X_{split}"], want_features)
        x, y, frames = score.load(path, self.root)
        self.assertEqual(frames, 4)
        self.assertEqual(x["test"].shape, (34, 1))
        self.assertEqual(y["test"].shape, (34, 2))

    def test_official_scorer_rejects_a_label_that_does_not_match_its_id(self):
        path = self.export_with_identity_encoder()
        with np.load(path) as archive:
            bad = dict(archive)
        bad["y_test"][0] = [-1, 7]
        np.savez(path, **bad)
        with self.assertRaisesRegex(ValueError, "y_test differs"):
            probe.score_validation(path, self.root)

    def test_archive_rejects_feature_width_above_official_limit(self):
        split = {
            "embeddings": torch.zeros(1, 1025), "labels": torch.zeros(1, 2), "ids": ["a.hdf5:0:0"],
        }
        path = self.folder / "too-wide.npz"
        with self.assertRaisesRegex(ValueError, "1024"):
            probe.write_embedding_archive(path, 4, dict.fromkeys(score.SPLITS, split))
        self.assertFalse(path.exists())

    def save_checkpoint(self):
        encoder = ConvEncoder(in_chans=1, dims=[2, 2, 2, 2], num_res_blocks=[0, 0, 0, 0], num_frames=4)
        checkpoint = self.folder / "encoder.pth"
        torch.save(encoder.state_dict(), checkpoint)
        return checkpoint

    def test_checkpoint_writes_official_validation_and_preserves_diagnostics(self):
        checkpoint = self.save_checkpoint()
        output = self.folder / "probes"
        output.mkdir()
        (output / "validation_mse.json").write_text(json.dumps({
            "encoder_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "linear": {"aggregate": 99},
        }))
        results = probe.evaluate_checkpoint(self.cfg, checkpoint, output, torch.device("cpu"))
        archive = output / "frozen_embeddings.npz"
        (_, dimension), (alpha, linear), (k, knn) = score.score(archive, self.root, split="val")

        self.assertEqual(results["feature_dim"], dimension)
        self.assertEqual(results["feature_dim"], 2)
        self.assertEqual(results["validation_windows"], 34)
        self.assertNotIn("test", results)
        self.assertEqual(results["linear"]["ridge_alpha"], alpha)
        self.assertEqual(results["knn"]["k"], k)
        for name, want in (("linear", linear), ("knn", knn)):
            self.assertEqual(results[name]["alpha"], want[0])
            self.assertEqual(results[name]["zeta"], want[1])
            self.assertEqual(results[name]["aggregate"], want.mean())
        self.assertEqual(json.loads((output / "validation_mse.json").read_text()), results)
        diagnostics = json.loads((output / "diagnostic_mse.json").read_text())
        self.assertEqual(diagnostics["validation_windows"], 16)
        self.assertTrue((output / "linear_head.pth").is_file())
        self.assertTrue((output / "validation_predictions.npz").is_file())

        old_times = [path.stat().st_mtime_ns for path in (archive, output / "validation_mse.json")]
        self.assertEqual(probe.evaluate_checkpoint(self.cfg, checkpoint, output, torch.device("cpu")), results)
        self.assertEqual([path.stat().st_mtime_ns for path in (archive, output / "validation_mse.json")], old_times)

    def test_diagnostic_smoke_does_not_encode_the_test_split(self):
        (self.root / "data" / "test").rename(self.folder / "held_out")
        output = self.folder / "probes"
        result = probe.evaluate_checkpoint(
            self.cfg, self.save_checkpoint(), output, torch.device("cpu"), diagnostic_only=True,
        )
        self.assertEqual(result["validation_windows"], 16)
        self.assertTrue((output / "diagnostics_only" / "diagnostic_mse.json").is_file())
        self.assertFalse(list(output.rglob("frozen_embeddings.npz")))

    def test_undefined_diagnostics_do_not_block_authoritative_validation(self):
        self.cfg.ft.knn_k = 1
        self.cfg.ft.max_windows = 1
        output = self.folder / "probes"
        result = probe.evaluate_checkpoint(self.cfg, self.save_checkpoint(), output, torch.device("cpu"))
        self.assertEqual(result["validation_windows"], 34)
        self.assertTrue((output / "frozen_embeddings.npz").is_file())
        self.assertTrue((output / "validation_mse.json").is_file())

    def test_explicit_final_command_emits_receipt(self):
        path = self.export_with_identity_encoder()
        process = subprocess.run(
            ["bash", "scripts/active_matter/score_final.sh", str(path)],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("MSE on test", process.stdout)
        self.assertIn(f"receipt {path.name}", process.stdout)

    def test_final_command_fails_when_the_scorer_emits_no_receipt(self):
        path = self.folder / "missing.npz"
        process = subprocess.run(
            ["bash", "scripts/active_matter/score_final.sh", str(path)],
            capture_output=True, text=True,
        )
        self.assertIn("invalid: file not found", process.stdout)
        self.assertNotEqual(process.returncode, 0)


if __name__ == "__main__":
    unittest.main()
