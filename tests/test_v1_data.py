import unittest

import torch

from physics_jepa.v1.data import TrajectorySampler, shifted


class SamplingTests(unittest.TestCase):
    def test_distinct_trajectories_horizon_limits_and_resume(self):
        index = [(file, 0, t) for file, n in (("a", 8), ("b", 12), ("c", 20)) for t in range(n - 7)]
        sampler = TrajectorySampler(index, 3, 17, True, True, 224, 2)
        for update in range(10):
            batch = sampler.plan(update)
            self.assertEqual(len({index[i][0] for i, _, _ in batch}), 3)
            for i, horizon, shifts in batch:
                file, obj, t = index[i]
                valid = [h for h in (8, 16) if (file, obj, t + h - 4) in index]
                self.assertIn(horizon, valid or [0])
                self.assertEqual(len(shifts), 2)
            self.assertEqual(batch, sampler.plan(update))
        replay = list(sampler.batches(3, 4))
        self.assertEqual([item for group in replay for item in group], sampler.plan(3))

    def test_one_shift_keeps_context_horizon_and_first_view(self):
        index = [(f"file{i}", 0, start) for i in range(5) for start in range(28)]
        args = (index, 4, 42, True, True, 224, 2)
        two_views = TrajectorySampler(*args)
        one_view = TrajectorySampler(*args, shifted_views=1)
        for update in range(5):
            expected = [(index, horizon, shifts[:1]) for index, horizon, shifts in two_views.plan(update)]
            self.assertEqual(one_view.plan(update), expected)
            self.assertTrue(any(shifts[0] != (0, 0) for _, _, shifts in expected))

    def test_periodic_shifts_synchronize_all_planes(self):
        image = torch.arange(12).reshape(3, 4)
        clip = image.expand(11, 4, -1, -1)
        shift = (1, -2)
        context = shifted(clip, shift)
        future = shifted(clip + 100, shift)
        torch.testing.assert_close(future - 100, context)
        self.assertEqual(context[10, 3, 0, 0].item(), image[-1, 2].item())
        torch.testing.assert_close(context, context[0, 0].expand_as(context))
