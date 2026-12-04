import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np
import torch

from physics_jepa.v1.anchors import COMPONENTS, FIELD_PATHS
from physics_jepa.v1.data import Observations, raw_frames, resize_frames
from physics_jepa.v1.frame_cache import FrameCache, build_frame_cache


class FrameCacheTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "active_matter"
        self.cache = Path(directory.name) / "cache"

    def shard(self, split, side):
        path = self.root / "data" / split / "fixture.h5"
        path.parent.mkdir(parents=True)
        rng = np.random.default_rng(side)
        with h5py.File(path, "w") as handle:
            for field, components in zip(FIELD_PATHS, COMPONENTS, strict=True):
                handle[field] = rng.standard_normal((2, 11, side, side, *components), dtype=np.float32)
            handle["scalars/L"] = 10.
            dimensions = handle.create_group("dimensions")
            dimensions.attrs["spatial_dims"] = ["x", "y"]
            dimensions["x"] = dimensions["y"] = np.linspace(0, 10, side)
            dimensions["time"] = np.arange(11) * .25
            for axis in ("x", "y"):
                handle.create_group(f"boundary_conditions/{axis}").attrs["bc_type"] = "PERIODIC"
        return path

    def test_slices_match_raw_or_resized_frames_and_own_their_storage(self):
        for split, side in (("train", 13), ("valid", 224)):
            with self.subTest(split=split):
                shard = self.shard(split, side)
                before = shard.stat()
                dataset = Observations(self.root, split)
                build_frame_cache(dataset, self.cache, workers=1)
                cache = FrameCache(dataset, self.cache)
                with h5py.File(shard, "r") as handle:
                    native = raw_frames(handle, 1, 6, 11)
                    expected = native if side == 224 else resize_frames(native)
                actual = cache.frames(shard.name, 1, 6, 11)
                self.assertEqual(actual.shape, (5, 11, 224, 224))
                self.assertEqual(actual.dtype, torch.float32)
                self.assertTrue(actual.is_contiguous())
                self.assertTrue(torch.equal(expected.view(torch.int32), actual.view(torch.int32)))
                actual.fill_(0)
                self.assertTrue(torch.equal(expected, cache.frames(shard.name, 1, 6, 11)))
                self.assertEqual(shard.stat().st_mtime_ns, before.st_mtime_ns)

    def test_complete_cache_is_reused_and_rejects_changed_source_metadata(self):
        shard = self.shard("train", 5)
        dataset = Observations(self.root, "train")
        build_frame_cache(dataset, self.cache, workers=1)
        published = {path: path.stat().st_mtime_ns for path in self.cache.rglob("*.npy")}
        self.assertEqual(len(published), 2)
        build_frame_cache(dataset, self.cache, workers=1)
        self.assertEqual(published, {path: path.stat().st_mtime_ns for path in self.cache.rglob("*.npy")})
        stat = shard.stat()
        os.utime(shard, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        changed = Observations(self.root, "train")
        with self.assertRaisesRegex(ValueError, "identity"):
            FrameCache(changed, self.cache)
        with self.assertRaisesRegex(ValueError, "identity"):
            build_frame_cache(changed, self.cache, workers=1)

    def test_reader_rejects_an_incomplete_cache(self):
        self.shard("train", 5)
        dataset = Observations(self.root, "train")
        with self.assertRaisesRegex(ValueError, "manifest"):
            FrameCache(dataset, self.cache)
        build_frame_cache(dataset, self.cache, workers=1)
        trajectory = next(self.cache.rglob("*.npy"))
        trajectory.unlink()
        with self.assertRaisesRegex(ValueError, "trajectory"):
            FrameCache(dataset, self.cache)
        trajectory.touch()
        with self.assertRaisesRegex(ValueError, "trajectory"):
            FrameCache(dataset, self.cache)

    def test_interrupted_build_reuses_completed_trajectories(self):
        self.shard("train", 5)
        dataset = Observations(self.root, "train")
        build_frame_cache(dataset, self.cache, workers=1)
        first, second = sorted(self.cache.rglob("*.npy"))
        original_timestamp = first.stat().st_mtime_ns
        (self.cache / "train" / "manifest.json").unlink()
        second.write_bytes(b"")
        build_frame_cache(dataset, self.cache, workers=1)
        self.assertEqual(first.stat().st_mtime_ns, original_timestamp)
        self.assertEqual(first.stat().st_size, second.stat().st_size)
