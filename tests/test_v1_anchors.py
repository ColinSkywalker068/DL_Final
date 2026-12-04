import math
import unittest

import torch

from physics_jepa.v1.anchors import PhysicsAnchors


class PhysicsAnchorTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.zeros(11, 4, 16, 16)
        self.x[0] = 1
        self.x[3] = self.x[6] = 0.5
        self.extract = PhysicsAnchors(0.25, 0.25, 0.5)

    def test_uniform_isotropic_and_constant_velocity(self):
        self.x[1] = 3
        self.x[2] = 4
        expected = torch.zeros(12)
        expected[0] = 25
        torch.testing.assert_close(self.extract(self.x), expected)

    def test_periodic_vortex_and_spectral_band(self):
        x = torch.arange(16) * (2 * math.pi / 16)
        self.x[2] = x.sin()[None, :, None]
        q = self.extract(self.x)
        self.assertAlmostEqual(q[0].item(), 0.5, places=6)
        self.assertAlmostEqual(q[1].item(), 0.5 * (math.sin(math.pi / 8) / 0.25)**2, places=5)
        self.assertAlmostEqual(q[2].item(), 1.0, places=6)
        self.x[2] = (4 * x).sin()[None, :, None]
        self.assertAlmostEqual(self.extract(self.x)[2].item(), 0.0, places=6)

    def test_perfect_alignment_and_known_contraction(self):
        self.x[3] = 1
        self.x[6] = 0
        self.x[7] = -2
        q = self.extract(self.x)
        torch.testing.assert_close(q[3:8], torch.tensor([1., 1., 0., -2., 2.]))

    def test_spatial_variation_and_temporal_increments(self):
        self.x[1] = torch.arange(4)[:, None, None] * 2
        self.x[3, :, ::2] += 0.25
        self.x[6, :, ::2] -= 0.25
        self.x[3, :, 1::2] -= 0.25
        self.x[6, :, 1::2] += 0.25
        self.assertAlmostEqual(self.extract(self.x)[4].item(), 0.0)
        self.x[3, :, :8] += 0.05
        self.x[6, :, :8] -= 0.05
        self.assertGreater(self.extract(self.x)[5].item(), 0)
        self.x[3] = 0.5 + torch.arange(4)[:, None, None] * 0.1
        self.x[6] = 1 - self.x[3]
        q = self.extract(self.x)
        torch.testing.assert_close(q[9:], torch.tensor([4., math.sqrt(2) * 0.2, 0.4]))

    def test_near_zero_trace_and_shift(self):
        self.x[:, :, :4] = 1e-20
        self.x[1, :, 4:] = torch.rand(4, 12, 16)
        q = self.extract(self.x)
        self.assertTrue(q.isfinite().all())
        torch.testing.assert_close(self.extract(self.x.roll((7, -3), (-2, -1))), q, atol=2e-6, rtol=2e-5)
        self.assertFalse(self.extract(self.x.requires_grad_()).requires_grad)

    def test_window_reduction_matches_single_clips(self):
        x = torch.cat([self.x, self.x[:, :2]], dim=1)
        x[2] = torch.randn_like(x[2])
        all_q = self.extract.windows(*self.extract.frame_statistics(x.transpose(0, 1)))
        for i, q in enumerate(all_q):
            torch.testing.assert_close(q, self.extract(x[:, i:i + 4]))
