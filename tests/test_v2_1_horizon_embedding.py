from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch import nn

from physics_jepa.v1.model import HORIZONS, Encoder, Predictor
from physics_jepa.v2_1.config import read_config
from physics_jepa.v2_1.objective import Model, Objective
from physics_jepa.v2_1.training import Trainer


class HorizonEmbeddingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(137)
        self.context = torch.randn(1, 4)

    def test_default_matches_explicit_true_and_original_prediction(self):
        default = Predictor(4)
        explicit = Predictor(4, horizon_embedding=True)
        explicit.load_state_dict(default.state_dict(), strict=True)
        self.assertEqual(set(default.state_dict()), {
            "horizons.weight", "mlp.0.weight", "mlp.0.bias", "mlp.2.weight",
            "mlp.2.bias", "mlp.4.weight", "mlp.4.bias",
        })
        self.assertTrue(explicit.horizons.weight.requires_grad)
        for idx, horizon in enumerate(HORIZONS):
            inputs = torch.cat((self.context, default.horizons.weight[idx:idx + 1]), dim=-1)
            expected = self.context + default.mlp(inputs)
            torch.testing.assert_close(default(self.context, horizon), expected, rtol=0, atol=0)
            torch.testing.assert_close(explicit(self.context, horizon), expected, rtol=0, atol=0)

    def test_disabled_predictions_use_zero_horizon_vectors(self):
        model = Model(nn.Identity(), 4, "none", horizon_embedding=False)
        predictor = model.predictor
        inputs = torch.cat((self.context, torch.zeros(1, 16)), dim=-1)
        expected = self.context + predictor.mlp(inputs)
        for horizon in HORIZONS:
            torch.testing.assert_close(predictor(self.context, horizon), expected, rtol=0, atol=0)

        h_idx = torch.arange(len(HORIZONS))
        contexts = self.context.expand(len(HORIZONS), -1)
        targets = torch.zeros_like(contexts)
        for copies in (1, 2):
            latents = torch.cat((contexts, contexts, contexts, targets, targets)).repeat(copies, 1)
            metrics = Objective({"kind": "none", "lam": 0.}, copies=copies)(model, latents, h_idx, 0)
            for horizon in HORIZONS:
                torch.testing.assert_close(metrics[f"jepa/h{horizon}"], expected.square().mean())

    def test_optimizer_and_resume_keep_embedding_frozen(self):
        config = read_config("jepa-only", ["model.latent_dim=4", "model.horizon_embedding=false"])
        device = torch.device("cpu")
        trainer = Trainer(config, nn.Identity(), device)
        predictor = trainer.model.predictor
        embedding = predictor.horizons.weight.detach().clone()
        mlp_weight = predictor.mlp[0].weight.detach().clone()

        def step(current):
            current.optimizer.zero_grad(set_to_none=True)
            current.model.predictor(self.context, HORIZONS[0]).square().mean().backward()
            current.optimizer.step()
            current.scheduler.step()
            table = current.model.predictor.horizons.weight
            self.assertFalse(table.requires_grad)
            self.assertIsNone(table.grad)
            self.assertTrue(torch.equal(table, embedding))
            self.assertFalse(torch.equal(current.model.predictor.mlp[0].weight, mlp_weight))

        step(trainer)
        with TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "latest.pth"
            trainer.save(checkpoint, update=1, run_state={}, stats={}, manifest="fixture")
            restored = Trainer(config, nn.Identity(), device)
            restored.load(checkpoint, manifest="fixture")
            step(trainer)
            step(restored)
            torch.testing.assert_close(restored.model.state_dict(), trainer.model.state_dict(), rtol=0, atol=0)
            torch.testing.assert_close(restored.optimizer.state_dict(), trainer.optimizer.state_dict(),
                                       rtol=0, atol=0)

    def test_disabling_embedding_preserves_seeded_weights(self):
        torch.manual_seed(137)
        enabled = Model(Encoder(latent_dim=4), 4, "full", observation=True, horizon_embedding=True)
        torch.manual_seed(137)
        disabled = Model(Encoder(latent_dim=4), 4, "full", observation=True, horizon_embedding=False)
        torch.testing.assert_close(disabled.state_dict(), enabled.state_dict(), rtol=0, atol=0)

    def test_config_requires_bool_and_omits_unspecified_key(self):
        default = read_config("default")
        self.assertNotIn("horizon_embedding", default["model"])
        self.assertIs(read_config("default", ["model.horizon_embedding=true"])["model"]["horizon_embedding"], True)
        self.assertIs(read_config("default", ["model.horizon_embedding=false"])["model"]["horizon_embedding"], False)
        for value in ("0", "1", "'false'", "null", "[]", "{}"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, r"model\.horizon_embedding"):
                read_config("default", [f"model.horizon_embedding={value}"])
