import unittest

import torch
from torch.nn.utils import parametrizations

from physics_jepa.v2_1.config import read_config
from physics_jepa.v2_1.objective import (
    Model, Objective, centered, make_readers, paired_trace, relational_geometry,
)


def reference_readers(d):
    readers = torch.nn.ModuleList(torch.nn.Linear(d, d, bias=False) for _ in (4, 8, 16))
    for r in readers:
        with torch.no_grad():
            r.weight.copy_(torch.eye(d))
        parametrizations.orthogonal(r)
    return readers


def reference_geometry(a, b, c, y, yp, h_idx, readers, w=(1/3, 1/3, 1/3)):
    # Proposal §6.4.
    a, b, c, y, yp = (z.float() for z in (a, b, c, y, yp))
    G, d = a.shape
    Z = torch.cat([a, b, c, y, yp])
    Zc = Z - Z.mean(0)
    C = Zc.T @ Zc / (len(Z) - 1)
    ac, bc, cc = a - a.mean(0), b - b.mean(0), c - c.mean(0)
    s_view = (ac * bc).sum() / (G - 1)
    s_traj = (ac * cc).sum() / (G - 1)
    W = torch.stack([r.weight for r in readers])[h_idx]
    aligned = (W @ (y - yp).unsqueeze(-1)).squeeze(-1)
    s_fut = 0.5 * ((a - c) * aligned).sum(1).mean()
    reward = w[0] * s_view + w[1] * s_traj + w[2] * s_fut
    loss = (C.square().sum() - 2 * reward) / d
    return loss, {"cost": C.square().sum() / d, "view": s_view, "traj": s_traj, "fut": s_fut}


class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.h = torch.arange(11) % 3
        self.inputs = [torch.randn(11, 4, dtype=torch.float64, requires_grad=True) for _ in range(5)]

    def test_lambda_schedule_boundaries_and_relational_weight(self):
        z = torch.cat(self.inputs)
        model = Model(torch.nn.Identity(), 4, "full")
        for shape, expected in (
            ("linear", [1., 1., 0.875, 0.75, 0.625, 0.5, 0.5]),
            ("cosine", [1., 1., 0.9267766953, 0.75, 0.5732233047, 0.5, 0.5]),
        ):
            config = read_config("full-sigreg", [
                f"criterion.lam_schedule={{start: 1.0, end: 0.5, hold: 2, ramp: 4, shape: {shape}}}",
            ])["criterion"]
            objective = Objective(config)
            constant = Objective({key: value for key, value in config.items() if key != "lam_schedule"})
            for update, lam in zip(range(1, 8), expected, strict=True):
                with self.subTest(shape=shape, update=update):
                    self.assertAlmostEqual(objective.lambda_at(update), lam)
                    actual = objective(model, z, self.h, update)
                    plain = constant(model, z, self.h, update)
                    for key in ("geometry", "jepa", "hybrid_sigreg"):
                        torch.testing.assert_close(actual[key], plain[key], rtol=0, atol=0)
                    weighted = lam * plain["geometry"] + config["hybrid_sigreg"] * plain["hybrid_sigreg"]
                    torch.testing.assert_close(actual["weighted_geometry"], weighted, rtol=0, atol=0)
                    torch.testing.assert_close(actual["total"], plain["jepa"] + weighted, rtol=0, atol=0)

    def test_zero_duration_schedule_phases(self):
        for hold, ramp, expected in ((2, 0, [0.5, 0.5, 1.]), (0, 2, [0.5, 0.75, 1.]), (0, 0, [1.] * 3)):
            with self.subTest(hold=hold, ramp=ramp):
                config = read_config("default", [
                    f"criterion.lam_schedule={{start: 0.5, end: 1.0, hold: {hold}, ramp: {ramp}, shape: linear}}",
                ])["criterion"]
                objective = Objective(config)
                self.assertEqual([objective.lambda_at(update) for update in range(3)], expected)

    def test_reference_values_and_gradients(self):
        readers, reference = make_readers(4), reference_readers(4)
        with torch.no_grad():
            for parameter in readers.parameters():
                parameter.add_(0.2 * torch.randn_like(parameter))
        reference.load_state_dict(readers.state_dict())
        actual, terms = relational_geometry(*self.inputs, self.h, readers)
        expected, expected_terms = reference_geometry(*self.inputs, self.h, reference)
        torch.testing.assert_close((actual, terms), (expected, expected_terms), rtol=0, atol=0)
        torch.testing.assert_close(
            torch.autograd.grad(actual, (*self.inputs, *readers.parameters())),
            torch.autograd.grad(expected, (*self.inputs, *reference.parameters())),
            rtol=0, atol=0,
        )

    def test_view_identity_with_pair_centering_in_float64(self):
        a, b, *_ = self.inputs
        a, b = centered(a), centered(b + 4)
        G, d = a.shape
        C = (a.T @ a + b.T @ b) / (2 * (G - 1))
        lhs = C.square().sum() - 2 * paired_trace(a, b)
        rhs = (C - torch.eye(d, dtype=C.dtype)).square().sum() - d + (a - b).square().sum() / (G - 1)
        torch.testing.assert_close(lhs, rhs, rtol=0, atol=1e-10)

    def test_readers_stay_orthogonal_and_identity_mode_has_no_parameters(self):
        readers = make_readers()
        identity = torch.eye(64)
        for r in readers:
            torch.testing.assert_close(r.weight, identity, rtol=0, atol=0)
        opt = torch.optim.AdamW(readers.parameters(), lr=0.01, weight_decay=0)
        targets = torch.randn(3, 64, 64)
        for _ in range(4):
            opt.zero_grad()
            (torch.stack([r.weight for r in readers]) * targets).sum().backward()
            opt.step()
        for r in readers:
            self.assertLess(torch.linalg.matrix_norm(r.weight.T @ r.weight - identity).item(), 1e-5)
            self.assertFalse(torch.equal(r.weight, identity))

        model = Model(torch.nn.Identity(), 4, "identity-readers")
        self.assertEqual(list(model.readers.parameters()), [])
        actual, _ = relational_geometry(*self.inputs, self.h, model.readers)
        expected, _ = reference_geometry(*self.inputs, self.h, reference_readers(4))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_no_control_centers_true_pairs_across_horizons(self):
        a, b, c, y, yp = (x.float() for x in self.inputs)
        a, c, y, yp = a + 3, c - 2, y - 1, yp + 4
        readers = make_readers(4)
        with torch.no_grad():
            for parameter in readers.parameters():
                parameter.add_(0.3 * torch.randn_like(parameter))
        _, terms = relational_geometry(a, b, c, y, yp, self.h, readers, no_control=True)
        ac, cc, yc, ypc = (z - z.mean(0) for z in (a, c, y, yp))
        expected = sum(ac[i] @ readers[h].weight @ yc[i] + cc[i] @ readers[h].weight @ ypc[i]
                       for i, h in enumerate(self.h)) / (2 * (len(a) - 1))
        torch.testing.assert_close(terms["fut"], expected)
