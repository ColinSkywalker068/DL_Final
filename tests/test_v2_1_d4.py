from getpass import getuser
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from physics_jepa.v2_1.d4 import D4Clips, D4Sampler, D4Transform
from physics_jepa.v2_1.data import Pack, PackedSplit, TrajectorySampler, rank_slice


UNIT_STATS = {"channel_mean": torch.zeros(11), "channel_scale": torch.ones(11)}
STATS = {"channel_mean": torch.linspace(-0.5, 0.5, 11), "channel_scale": torch.linspace(0.2, 2.2, 11)}
PACK_ROOT = Path("/scratch") / getuser() / "fall26/data/v2_1_pack"


def broadcast_stats(stats):
    return tuple(stats[key][None, :, None, None, None] for key in ("channel_mean", "channel_scale"))


def physical_residuals(values):
    return torch.stack(((values[:, 3] + values[:, 6] - values[:, 0]).abs().max(),
                        (values[:, 8] - values[:, 9]).abs().max(),
                        (values[:, 7] + values[:, 10]).abs().max()))


class D4Tests(unittest.TestCase):
    def test_analytic_field_on_centered_periodic_grid(self):
        size = 12
        coordinates = (torch.arange(size) - (size - 1) / 2) * (2 * torch.pi / size)
        x, y = torch.meshgrid(coordinates, coordinates, indexing="ij")

        def field(x, y):
            c = 1 + 0.1 * (x + 2 * y).sin()
            q, r = 0.2 * x.cos(), 0.3 * (x - y).sin()
            return torch.stack((c, x.sin(), (2 * y).cos(), c / 2 + q, r, r, c / 2 - q, q, r, r, -q))

        mean, scale = broadcast_stats(STATS)
        clip = field(x, y)[None, :, None] * torch.arange(1, 5)[None, None, :, None, None]
        mapped = D4Transform(size, STATS, clip.device)(((clip - mean) / scale).expand(8, -1, -1, -1, -1),
                                                       np.arange(8))
        actual = mapped * scale + mean
        expected = []
        quarter = torch.tensor([[0., -1.], [1., 0.]])
        reflection = torch.diag(torch.tensor([-1., 1.]))
        for g in range(8):
            matrix = torch.linalg.matrix_power(quarter, g % 4)
            if g >= 4:
                matrix = reflection @ matrix
            u, v = torch.einsum("ij,jxy->ixy", matrix.T, torch.stack((x, y)))
            c, *components = field(u, v)
            velocity = torch.einsum("ij,jxy->ixy", matrix, torch.stack(components[:2]))
            tensors = torch.stack(components[2:]).reshape(2, 2, 2, size, size)
            tensors = torch.einsum("ij,njkxy,lk->nilxy", matrix, tensors, matrix)
            expected.append(torch.cat((c[None], velocity, tensors.flatten(0, 2))))
        expected = torch.stack(expected)[:, :, None] * torch.arange(1, 5)[None, None, :, None, None]
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
        torch.testing.assert_close(physical_residuals(actual), torch.zeros(3), rtol=0, atol=1e-6)

    def test_d4_composition_and_exact_generator_orders(self):
        clip = torch.arange(1., 1 + 11 * 4 * 5 * 5).reshape(1, 11, 4, 5, 5)
        transform = D4Transform(5, UNIT_STATS, clip.device)
        elements = transform(clip.expand(8, -1, -1, -1, -1), np.arange(8))
        for generator, order in ((1, 4), (4, 2)):
            actual = clip
            for _ in range(order):
                actual = transform(actual, [generator])
            self.assertTrue(torch.equal(actual, clip))
        self.assertEqual(len(elements.flatten(1).unique(dim=0)), 8)
        # IDs 4*f + k represent S^f R^k. R^k S = S R^(-k).
        for left in range(8):
            f, k = divmod(left, 4)
            actual = transform(elements, [left] * 8)
            products = []
            for right in range(8):
                h, l = divmod(right, 4)
                products.append(4 * (f ^ h) + (l + (-1)**h * k) % 4)
            self.assertTrue(torch.equal(actual, elements[products]), msg=f"left element {left}")

    def test_batched_reader_composes_existing_shifts_with_d4_in_fp32(self):
        frames = torch.arange(1., 1 + 6 * 11 * 5 * 5).reshape(1, 6, 11, 5, 5).half()
        packed = PackedSplit.from_tensor(frames)
        rows = np.array([[0, 0, 1, 2, 1], [0, 2, 3, 4, 4]])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = D4Clips(packed, UNIT_STATS).clips(rows)
        shifted = packed.clips(rows[:, :4])
        first = torch.rot90(shifted[0], 1, (-2, -1))
        first = first[[0, 2, 1, 6, 5, 4, 3, 10, 9, 8, 7]]
        first[[1, 4, 5, 8, 9]] *= -1
        second = torch.flip(shifted[1], (-2,))
        second[[1, 4, 5, 8, 9]] *= -1
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(torch.equal(actual, torch.stack((first, second))))

    def test_plan_draws_are_stateless_uniform_and_preserve_shift_plan(self):
        sampler = D4Sampler(175, 128, 42)
        shift_only = TrajectorySampler(175, 128, 42)
        draws = []
        for update in (17, 3, 0, 1, 2, 17):
            plan = sampler.plan(update)
            base = shift_only.plan(update)
            np.testing.assert_array_equal(plan.clips[:, :4], base.clips)
            np.testing.assert_array_equal(plan.h_idx, base.h_idx)
            np.testing.assert_array_equal(plan.clips, sampler.plan(update).clips)
            np.testing.assert_array_equal(plan.clips, np.concatenate([
                plan.clips[rank_slice(len(plan.clips), rank, 7)] for rank in range(7)
            ]))
            draws.append(plan.clips[:, 4].reshape(5, 128))
        self.assertFalse(np.array_equal(draws[0], draws[1]))
        self.assertFalse(np.array_equal(draws[0], D4Sampler(175, 128, 43).plan(17).clips[:, 4].reshape(5, 128)))
        fractions = np.stack([np.bincount(block.ravel(), minlength=8) / (5 * 128) for block in draws])
        np.testing.assert_allclose(fractions.mean(0), np.full(8, 1/8), atol=0.025)
        self.assertGreater((draws[0][0] != draws[0][1]).mean(), 0.75)


@unittest.skipUnless((PACK_ROOT / "meta.json").is_file(), "Torch V2.1 pack is unavailable")
class D4PackTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        self.pack = Pack(PACK_ROOT)

    @staticmethod
    def read_clip(mapped, trajectory, start):
        return torch.from_numpy(mapped[trajectory, start:start + 4].copy()).float().transpose(0, 1)[None]

    def test_real_validation_frames_preserve_physical_identities(self):
        if not (self.pack.root / "valid.npy").is_file():
            self.skipTest("Packed validation frames are unavailable")
        mapped = self.pack.memmap("valid")
        mean, scale = broadcast_stats(self.pack.stats)
        transform = D4Transform(mapped.shape[-1], self.pack.stats, mean.device)
        before, after = torch.zeros(3), torch.zeros(3)
        for trajectory, start in ((0, 13), (len(mapped) - 1, 50)):
            clip = self.read_clip(mapped, trajectory, start)
            before = torch.maximum(before, physical_residuals(clip * scale + mean))
            for g in range(8):
                values = transform(clip, [g]) * scale + mean
                after = torch.maximum(after, physical_residuals(values))
        # The FP16 pack already contains a trace residual from channelwise quantization.
        self.assertTrue(after.le(before + 5e-7).all())
        print("D4 real validation max residuals (trace D - c, E_xy - E_yx, trace E):",
              json.dumps({"before": before.tolist(), "after": after.tolist()}), flush=True)

    def test_report_sampled_training_moment_deviation(self):
        if not (self.pack.root / "train.npy").is_file():
            self.skipTest("Packed train frames are unavailable")
        mapped = self.pack.memmap("train")
        rng = np.random.default_rng(2026)
        trajectories = rng.choice(len(mapped), size=8, replace=False)
        starts = rng.integers(mapped.shape[1] - 3, size=len(trajectories))
        transform = D4Transform(mapped.shape[-1], self.pack.stats, torch.device("cpu"))
        sums = torch.zeros(8, 11, dtype=torch.float64)
        squares = torch.zeros_like(sums)
        for trajectory, start in zip(trajectories, starts, strict=True):
            clip = self.read_clip(mapped, trajectory, start)
            for g in range(8):
                values = (clip if g == 0 else transform(clip, [g])).double()
                sums[g] += values.sum((0, 2, 3, 4))
                squares[g] += values.square().sum((0, 2, 3, 4))
        count = len(trajectories) * 4 * mapped.shape[-2] * mapped.shape[-1]
        original_mean, group_mean = sums[0] / count, sums.mean(0) / count
        original_std = (squares[0] / count - original_mean.square()).sqrt()
        group_std = (squares.mean(0) / count - group_mean.square()).sqrt()
        mean_delta, std_delta = group_mean - original_mean, group_std - original_std
        print("D4 train moments (32 frames, uniform D4 average, deviations in pack-scale units):",
              json.dumps({"mean_delta": mean_delta.tolist(), "std_delta": std_delta.tolist()}), flush=True)
        torch.testing.assert_close(mean_delta, torch.zeros_like(mean_delta), rtol=0, atol=0.5)
        torch.testing.assert_close(std_delta, torch.zeros_like(std_delta), rtol=0, atol=0.5)


if __name__ == "__main__":
    unittest.main()
