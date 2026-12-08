from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch
from torch import nn

from instructions import score
from physics_jepa.v1.anchors import COMPONENTS, FIELD_PATHS
from physics_jepa.v1.data import Observations, raw_frames, resize_frames
from physics_jepa.v1.preprocess import fit_normalization, prepare
from physics_jepa.v2_1.config import read_config
from physics_jepa.v2_1.data import HORIZONS, Pack, PackedSplit, TrajectorySampler, rank_slice
from physics_jepa.v2_1.evaluation import evaluate_saved
from physics_jepa.v2_1.pack import build_pack


class SamplingTests(unittest.TestCase):
    def test_plan_is_stateless_and_shards_preserve_encoding_order(self):
        sampler = TrajectorySampler(175, 128, 42)
        differences = set()
        for update in range(6):
            plan = sampler.plan(update)
            np.testing.assert_array_equal(plan.clips, sampler.plan(update).clips)
            np.testing.assert_array_equal(plan.h_idx, sampler.plan(update).h_idx)
            a, b, c, y, yp = plan.clips.reshape(5, 128, 4)
            self.assertEqual(len(set(a[:, 0])), 128)
            self.assertTrue(np.all(a[:, 1] <= 61) and np.all(c[:, 1] <= 61))
            self.assertTrue(np.all(plan.clips[:, 1:] >= 0))
            self.assertTrue(np.all(plan.clips[:, 2:] < 224))
            self.assertGreater(len(np.unique(plan.clips[:, 2:], axis=0)), 600)
            np.testing.assert_array_equal(a[:, :2], b[:, :2])
            for rows in (b, c, y, yp):
                np.testing.assert_array_equal(a[:, 0], rows[:, 0])
            np.testing.assert_array_equal(y[:, 1] - a[:, 1], np.asarray(HORIZONS)[plan.h_idx])
            np.testing.assert_array_equal(yp[:, 1] - c[:, 1], np.asarray(HORIZONS)[plan.h_idx])
            self.assertTrue(np.all(y[:, 1] + 3 <= 80) and np.all(yp[:, 1] + 3 <= 80))
            counts = np.bincount(plan.h_idx, minlength=3)
            self.assertLessEqual(np.ptp(counts), 1)
            differences.add(tuple(counts))
            for world in (1, 2, 7):
                merged = np.concatenate([plan.clips[rank_slice(len(plan.clips), r, world)]
                                         for r in range(world)])
                np.testing.assert_array_equal(merged, plan.clips)
        self.assertEqual(len(differences), 3)
        self.assertFalse(np.array_equal(sampler.plan(0).clips, sampler.plan(1).clips))
        self.assertFalse(np.array_equal(sampler.plan(0).clips, TrajectorySampler(175, 128, 43).plan(0).clips))


class PackTests(unittest.TestCase):
    @staticmethod
    def shard(root, split, rng, shift=0):
        path = root / "data" / split / "fixture.h5"
        path.parent.mkdir(parents=True)
        with h5py.File(path, "w") as f:
            for key, shape in zip(FIELD_PATHS, COMPONENTS, strict=True):
                f[key] = rng.standard_normal((2, 81, 5, 5, *shape), dtype=np.float32) + shift
            f["scalars/L"], f["scalars/alpha"], f["scalars/zeta"] = 10., 1., 2.
            dims = f.create_group("dimensions")
            dims.attrs["spatial_dims"] = ["x", "y"]
            dims["x"] = dims["y"] = np.linspace(0, 10, 5)
            dims["time"] = np.arange(81) * .25
            for axis in ("x", "y"):
                f.create_group(f"boundary_conditions/{axis}").attrs["bc_type"] = "PERIODIC"

    def test_roundtrip_matches_v1_stats_and_clip_layout(self):
        with TemporaryDirectory() as directory, patch("physics_jepa.v1.data.RESOLUTION", 6), \
                patch("physics_jepa.v1.preprocess.RESOLUTION", 6), patch("physics_jepa.v2_1.pack.RESOLUTION", 6):
            root = Path(directory) / "active_matter"
            output = Path(directory) / "pack"
            rng = np.random.default_rng(24)
            for split, shift in (("train", 0), ("valid", 20)):
                self.shard(root, split, rng, shift)

            build_pack(root, output, ("train",), workers=2)
            build_pack(root, output, ("valid",), workers=2)
            pack = Pack(output)
            self.assertEqual(pack.meta["splits"]["train"]["shape"], [2, 81, 11, 6, 6])
            ds = Observations(root, "train")
            cfg = {"bank": "none", "std_floor": 1e-7, "cutoff": 4, "trace_floor": 1e-7}
            channels = prepare(ds, Path(directory) / "v1", cfg, workers=1, with_channels=True)[1]
            expected = fit_normalization(ds, {}, channels, cfg)
            for key in ("channel_mean", "channel_scale"):
                torch.testing.assert_close(pack.stats[key], expected[key], rtol=0, atol=0)
            indices = np.array([[1, 69, 2, 4], [0, 77, 0, 0]])
            for split in ("train", "valid"):
                packed = PackedSplit(pack, split, torch.device("cpu"), chunk_frames=15)
                labels = pack.labels(split)
                np.testing.assert_array_equal(labels, np.tile([1., 2.], (148, 1)))
                self.assertEqual(packed.ids, [f"{f}:{o}:{t}" for f, o, t in ds.index])
                with h5py.File(root / "data" / split / "fixture.h5") as f:
                    for actual, (obj, start, dx, dy) in zip(packed.clips(indices), indices, strict=True):
                        raw = resize_frames(raw_frames(f, obj, start, start + 4))
                        mean, scale = (expected[k][None, :, None, None] for k in ("channel_mean", "channel_scale"))
                        target = ((raw - mean) / scale).half().float().transpose(0, 1).roll((int(dx), int(dy)), (-2, -1))
                        torch.testing.assert_close(actual, target, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                build_pack(root, output, ("test",), workers=1)

    def test_raw_development_and_official_final_export(self):
        class Readout(nn.Module):
            def __init__(self, **_):
                super().__init__()

            def forward(self, clips):
                return clips[:, :4].mean((2, 3, 4))

        with TemporaryDirectory() as directory, patch("physics_jepa.v1.data.RESOLUTION", 6), \
                patch("physics_jepa.v2_1.evaluation.Encoder", Readout):
            root = Path(directory) / "active_matter"
            checkpoint = Path(directory) / "frozen.pth"
            config = read_config("smoke", ["model.latent_dim=4", "train.workers=0"])
            torch.save({"encoder": {}, "config": config,
                        "stats": {"channel_mean": torch.zeros(11), "channel_scale": torch.ones(11)}}, checkpoint)
            evaluate = dict(data=root, checkpoint=checkpoint, device=torch.device("cpu"), rank=0, world_size=1)
            rng = np.random.default_rng(3)
            for split in ("train", "valid"):
                self.shard(root, split, rng)
            development = Path(directory) / "development.npz"
            evaluate_saved(**evaluate, output=development, final=False)
            with np.load(development) as archive:
                self.assertEqual(set(archive.files), {"num_frames", "X_train", "X_val", "ids_train", "ids_val",
                                                    "y_train", "y_val"})
            self.shard(root, "test", rng)
            final = Path(directory) / "final.npz"
            evaluate_saved(**evaluate, output=final, final=True)
            score.reference.__defaults__[0].clear()
            try:
                features, _, frames = score.load(final, root)
                self.assertEqual(frames, 4)
                for key in score.SPLITS:
                    self.assertEqual(features[key].shape, (148, 4))
            finally:
                score.reference.__defaults__[0].clear()
