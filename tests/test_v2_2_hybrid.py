import unittest

import torch

from physics_jepa.v2_1.config import read_config
from physics_jepa.v2_1.objective import Model, Objective


class HybridSigregTests(unittest.TestCase):
    def test_config_is_opt_in(self):
        self.assertNotIn("hybrid_sigreg", read_config("default")["criterion"])
        self.assertNotIn("hybrid_sigreg", read_config("sigreg")["criterion"])
        self.assertEqual(read_config("full-sigreg")["criterion"]["hybrid_sigreg"], 0.5)
        self.assertEqual(read_config("view-traj-sigreg")["criterion"]["kind"], "view-traj")
        cfg = read_config("default", ["criterion.hybrid_sigreg=0.25"])
        self.assertEqual(cfg["criterion"]["hybrid_sigreg"], 0.25)
        with self.assertRaises(ValueError):
            read_config("sigreg", ["criterion.hybrid_sigreg=0.5"])
        with self.assertRaises(ValueError):
            read_config("default", ["criterion.hybrid_sigreg=-1"])

    def test_total_adds_weighted_sigreg_to_relational_loss(self):
        d, G = 64, 12
        torch.manual_seed(3)
        z = torch.randn(5 * G, d, requires_grad=True)
        h_idx = torch.arange(G) % 3
        base = read_config("default")["criterion"]
        hybrid = read_config("full-sigreg")["criterion"]
        model = Model(torch.nn.Identity(), d, "full")
        plain = Objective(base)(model, z, h_idx, update=7)
        mixed = Objective(hybrid)(model, z, h_idx, update=7)
        reference = Objective({**base, "kind": "sigreg", "lam": 1.0, "sig_weight": 1.0})(model, z, h_idx, update=7)
        torch.testing.assert_close(mixed["jepa"], plain["jepa"])
        torch.testing.assert_close(mixed["geometry"], plain["geometry"])
        torch.testing.assert_close(mixed["hybrid_sigreg"], reference["geometry"])
        torch.testing.assert_close(mixed["total"], plain["total"] + 0.5 * reference["geometry"])
        mixed["total"].backward()
        self.assertTrue(torch.isfinite(z.grad).all())


if __name__ == "__main__":
    unittest.main()
