import unittest

import torch
from torch import nn

from physics_jepa.v1.model import Encoder, JEPA
from physics_jepa.v1.objective import JointObjective, geometry
from physics_jepa.v1.training import backward_batch


class ModelTests(unittest.TestCase):
    def test_shapes_and_attentive_gradient(self):
        enc = Encoder()
        seen = []
        hooks = [stage.register_forward_hook(lambda _, args, out: seen.append(tuple(out.shape)))
                 for stage in enc.stages]
        tokens = enc.forward_features(torch.randn(1, 11, 4, 224, 224))
        self.assertEqual(seen, [(4, 64, 112, 112), (4, 64, 56, 56), (4, 64, 56, 56),
                                (4, 128, 28, 28), (4, 128, 28, 28), (4, 256, 14, 14)])
        self.assertEqual(tokens.shape, (1, 4, 14, 14, 256))
        z = enc.pool(tokens)
        self.assertEqual(z.shape, (1, 64))
        z.square().mean().backward()
        self.assertGreater(enc.pool.queries.grad.norm().item(), 0)
        for hook in hooks:
            hook.remove()
        self.assertLess(sum(p.numel() for p in JEPA(enc, 64, 12).parameters()), 100_000_000)

    def test_real_encoder_replays_identically_across_grad_modes(self):
        encoder = Encoder().train()
        x = torch.randn(1, 11, 4, 224, 224)
        with torch.no_grad():
            cached = encoder(x)
        replayed = encoder(x)
        torch.testing.assert_close(cached, replayed, atol=0, rtol=0)

    def test_geometry_cases_and_gradients(self):
        generator = torch.Generator().manual_seed(5)
        for x, penalized in ((torch.ones(128, 16), True),
                             (torch.randn(128, 1, generator=generator).expand(-1, 16), True),
                             (torch.randn(128, 16, generator=generator) * 1e-8, True),
                             (torch.randn(128, 16, generator=generator), False)):
            z = x.clone().requires_grad_()
            scale, diversity = geometry(z, 8)
            self.assertEqual(diversity.item() > 0, penalized)
            (scale + diversity).backward()
            self.assertTrue(z.grad.isfinite().all())

    def test_loss_normalizes_each_examples_available_horizons(self):
        model = JEPA(nn.Identity(), 1, 1)
        for parameter in model.parameters():
            nn.init.zeros_(parameter)
        clips = ({0: None, 4: None, 8: None}, {0: None, 4: None})
        q = ([0., 2., 6.], [0., 4.])
        weights = {"jepa": 1, "observation": .25, "future": .5, "shift": .1,
                   "scale": 1, "diversity": .1, "immediate": 1, "longer": .5}
        expected = ((4 + 0.5 * 36) / 1.5 + 16) / 2
        for views in (1, 2):
            rows = [(x, dict(zip(x, [torch.tensor([v]) for v in values], strict=True)),
                     ((0, 0),) * views) for x, values in zip(clips, q, strict=True)]
            z = torch.tensor([v for values in q for v in values for _ in range(views)])[:, None]
            for kind in ("none", "v1", "vicreg", "sigreg"):
                with self.subTest(kind=kind, views=views):
                    loss = JointObjective(weights, kind, 1, ["velocity_energy"], sig_slices=16)
                    metrics, branches = loss(model, z, rows, 0)
                    self.assertEqual(len(branches), 2 * views)
                    self.assertEqual(metrics["shift"].item(), 0)
                    self.assertAlmostEqual(metrics["jepa"].item(), expected, places=5)
                    self.assertAlmostEqual(metrics["future"].item(), expected, places=5)
                    self.assertAlmostEqual(metrics["present"].item(), ((4 + 36) / 3 + 16 / 2) / 2, places=5)
                    metrics["total"].backward()
                    self.assertTrue(torch.isfinite(metrics["total"]))

    def test_exact_caching_and_bottleneck_gradient(self):
        torch.manual_seed(4)
        model = JEPA(nn.Sequential(nn.Flatten(), nn.Linear(16, 8), nn.GELU(), nn.Linear(8, 4)), 4, 2)
        loss = JointObjective({"jepa": 1, "observation": .25, "future": .5, "shift": .1,
                               "scale": 1, "diversity": .1, "immediate": 1, "longer": .5},
                              "v1", 3, ["velocity_energy", "local_order"])
        rows = []
        for i in range(5):
            clips = {h: torch.randn(1, 4, 2, 2) for h in ([0, 4, 16] if i % 2 else [0, 4])}
            q = {h: torch.randn(2, requires_grad=True) for h in clips}
            rows.append((clips, q, ((1, 1), (0, 1))))
        seen = []
        hook = model.predictor.register_forward_pre_hook(lambda _, args: seen.append(args[0].shape))
        device = torch.device("cpu")
        params = list(model.parameters())
        normalizer = lambda x: x
        full, _ = backward_batch(model, loss, rows, normalizer, device, 3, False, cache=False)
        full_grads = [p.grad.clone() if p.grad is not None else None for p in params]
        model.zero_grad()
        cached, _ = backward_batch(model, loss, rows, normalizer, device, 3, False, verify_replay=True)
        hook.remove()
        self.assertTrue(all(shape[-1] == 4 for shape in seen))
        self.assertEqual(full, cached)
        for expected, parameter in zip(full_grads, params, strict=True):
            if expected is None:
                self.assertIsNone(parameter.grad)
            else:
                torch.testing.assert_close(expected, parameter.grad, atol=2e-7, rtol=2e-5)
        self.assertTrue(all(target.grad is None for _, targets, _ in rows for target in targets.values()))
        # Probe semantic losses independently to verify both JEPA branches and the affine path.
        z = torch.randn(24, 4, requires_grad=True)
        metrics, _ = loss(model, z, rows, 0)
        jepa = torch.autograd.grad(metrics["jepa"], z, retain_graph=True)[0]
        present = torch.autograd.grad(metrics["present"], z)[0]
        self.assertTrue((jepa.norm(dim=1) > 0).all())
        self.assertTrue((present.norm(dim=1) > 0).all())
