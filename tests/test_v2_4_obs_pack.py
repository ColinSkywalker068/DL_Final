import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from physics_jepa.v1.anchors import ANCHOR_VERSION, COMPONENTS, FIELD_PATHS, NAMES, PhysicsAnchors
from physics_jepa.v1.data import FRAMES, Grid
from physics_jepa.v2_1.d4 import D4Transform
from physics_jepa.v2_1.data import PACK_VERSION, TRAJECTORY_FRAMES, Pack
from scripts.active_matter.pack_observations import build_observation_pack, trajectory_observations


SIZE = 8
GRID = Grid(dx=1.25, dy=1.25, dt=0.2, shape=(SIZE, SIZE))
D4_ELEMENTS = [(k, reflected) for reflected in (0, 1) for k in range(4)]


def fields(seed, count=TRAJECTORY_FRAMES):
    generator = torch.Generator().manual_seed(seed)
    frames = 0.2 * torch.randn(count, 11, SIZE, SIZE, generator=generator)
    frames[:, 0] += 1
    frames[:, [3, 6]] += 0.5
    return frames


def observations(frames, physical):
    return trajectory_observations(lambda start, end: frames[start:end], len(frames), physical)


def write_shard(path, trajectories):
    length = GRID.dx * SIZE
    with h5py.File(path, "w") as handle:
        dimensions = handle.create_group("dimensions")
        dimensions.attrs["spatial_dims"] = ["x", "y"]
        for axis in ("x", "y"):
            dimensions[axis] = np.linspace(0, length, SIZE)
        dimensions["time"] = GRID.dt * np.arange(TRAJECTORY_FRAMES)
        handle["scalars/L"] = length
        handle.create_group("boundary_conditions/periodic").attrs["bc_type"] = "PERIODIC"
        frames = torch.stack(trajectories).permute(0, 1, 3, 4, 2)
        for path, components, values in zip(FIELD_PATHS, COMPONENTS, frames.split((1, 2, 4, 4), dim=-1), strict=True):
            handle[path] = values.reshape(len(frames), TRAJECTORY_FRAMES, SIZE, SIZE, *components).numpy()


class ObservationPackTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        self.physical = PhysicsAnchors(GRID.dx, GRID.dy, GRID.dt)

    def test_identity_matches_v1_clip_by_clip(self):
        frames = fields(31, count=14)
        actual = observations(frames, self.physical)[:, 0]
        expected = torch.stack([self.physical(frames[s:s + FRAMES].transpose(0, 1)) for s in range(11)])
        torch.testing.assert_close(actual, expected)

    def test_all_elements_match_v2_physical_fields_then_v1_anchors(self):
        frames = fields(7, count=6)
        unit_stats = {"channel_mean": torch.zeros(11), "channel_scale": torch.ones(11)}
        transform = D4Transform(SIZE, unit_stats, frames.device)
        expected_fields = transform(frames.transpose(0, 1).expand(8, -1, -1, -1, -1), np.arange(8))
        with patch.object(self.physical, "frame_statistics", wraps=self.physical.frame_statistics) as compute:
            actual = observations(frames, self.physical)
        measured_fields = torch.stack([call.args[0].transpose(0, 1) for call in compute.call_args_list])
        torch.testing.assert_close(measured_fields, expected_fields, rtol=0, atol=0)
        for start in range(len(actual)):
            expected = torch.stack([self.physical(item[:, start:start + FRAMES]) for item in expected_fields])
            torch.testing.assert_close(actual[start], expected)

    def test_periodic_shift_leaves_all_elements_unchanged(self):
        frames = fields(9, count=14)
        torch.testing.assert_close(observations(frames, self.physical),
                                   observations(frames.roll((3, -2), (-2, -1)), self.physical),
                                   rtol=2e-5, atol=5e-7)

    def test_train_pack_order_metadata_and_standardization(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / "the_well/active_matter/data/train"
            train.mkdir(parents=True)
            # Use a constant-zero strain field to exercise V1's std floor while retaining all 12 columns.
            frames = [fields(seed) for seed in (10, 20, 30)]
            for item in frames:
                item[:, 7:] = 0
            write_shard(train / "a.h5", frames[:2])
            write_shard(train / "z.h5", frames[2:])
            # The pack deliberately reverses shard and object order and has no frame or label files.
            trajectories = [["z.h5", 0], ["a.h5", 1], ["a.h5", 0]]
            packed = root / "pack"
            packed.mkdir()
            (packed / "meta.json").write_text(json.dumps({
                "version": PACK_VERSION, "channel_mean": [0] * 11, "channel_scale": [1] * 11,
                "splits": {"train": {"trajectories": trajectories, "shape": [3, 81, 11, 224, 224]},
                           "valid": {"trajectories": [["missing.h5", 0]]}},
            }))
            output = root / "output/train-observations.npz"
            build_observation_pack(root / "the_well", packed, output, workers=2)

            with np.load(output, allow_pickle=False) as result:
                values = result["observations"]
                self.assertEqual(values.shape, (3, 78, 8, 12))
                self.assertEqual(values.dtype, np.float32)
                self.assertTrue(np.isfinite(values).all())
                self.assertEqual(set(result.files), {"observations", "raw_mean", "raw_std", "names", "starts",
                                                     "d4_elements", "anchor_version", "pack_identity", "trajectories"})
                self.assertEqual(result["names"].tolist(), list(NAMES))
                self.assertEqual(result["trajectories"].tolist(), ["z.h5:0", "a.h5:1", "a.h5:0"])
                self.assertEqual(result["anchor_version"].item(), ANCHOR_VERSION)
                self.assertEqual(result["pack_identity"].item(), Pack(packed).identity)
                np.testing.assert_array_equal(result["starts"], np.arange(78))
                np.testing.assert_array_equal(result["d4_elements"], D4_ELEMENTS)
                raw = torch.stack([observations(item, self.physical) for item in reversed(frames)]).numpy()
                identity = raw[:, :, 0]
                mean = identity.mean((0, 1), dtype=np.float64)
                std = identity.std((0, 1), dtype=np.float64)
                np.testing.assert_allclose(result["raw_mean"], mean)
                np.testing.assert_allclose(result["raw_std"], std)
                scale = np.where(std > 1e-7, std, 1)
                np.testing.assert_allclose(values, (raw - mean) / scale, atol=2e-5)
                np.testing.assert_allclose(values[:, :, 0].mean((0, 1)), 0, atol=1e-7)
                np.testing.assert_allclose(values[:, :, 0].std((0, 1)), std > 1e-7, atol=2e-7)
            self.assertEqual(list(output.parent.iterdir()), [output])


if __name__ == "__main__":
    unittest.main()
