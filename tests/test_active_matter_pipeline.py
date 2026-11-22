import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from physics_jepa.data import WellDatasetForJEPA
from physics_jepa.model import vicreg_loss_3d
from physics_jepa.train import Trainer


class PipelineTests(unittest.TestCase):
    def test_pretraining_windows_omit_parameters(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "active_matter"
            shard = root / "data" / "train" / "part.hdf5"
            shard.parent.mkdir(parents=True)
            with h5py.File(shard, "w") as handle:
                handle["t0_fields/concentration"] = np.arange(32, dtype=np.float32).reshape(1, 8, 2, 2)
                handle["scalars/L"] = 10.0
                handle["scalars/zeta"] = 6.0
                handle["scalars/alpha"] = -3.0

            pretrain = WellDatasetForJEPA(root, 4, "train", include_labels=False)
            self.assertEqual(set(pretrain[0]), {"context", "target"})
            probe = WellDatasetForJEPA(root, 4, "train", include_labels=True, context_only=True)
            self.assertEqual(set(probe[0]), {"context", "physical_params"})
            torch.testing.assert_close(probe[0]["context"], pretrain[0]["context"])
            torch.testing.assert_close(probe[0]["physical_params"], torch.tensor([-3.0, 6.0]))

    def test_prediction_only_skips_regularizer_and_uses_weighted_mse(self):
        x = torch.zeros(1, 3, 1, 2, 2, requires_grad=True)
        y = torch.ones_like(x)
        rng = torch.random.get_rng_state()
        losses = vicreg_loss_3d(x, y, sim_coeff=2, std_coeff=0, cov_coeff=0)
        self.assertEqual(losses["loss"].item(), 2)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        losses["loss"].backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_probes_use_train_statistics_and_score_each_parameter(self):
        from physics_jepa.probe import fit_probes

        train_x = torch.tensor([[-1.0], [1.0], [3.0], [5.0]])
        train_y = torch.cat((train_x, torch.tensor([[5.0], [7.0], [5.0], [7.0]])), dim=1)
        val_x = torch.tensor([[-1.0], [3.0]])
        val_y = torch.tensor([[-1.0, 6.0], [3.0, 6.0]])
        protocol = OmegaConf.create({
            "batch_size": 4, "num_epochs": 300, "lr": 0.05, "knn_k": 1,
        })
        head, results, predictions = fit_probes(train_x, train_y, val_x, val_y, protocol, seed=42)
        self.assertIsInstance(head, torch.nn.Linear)
        self.assertEqual(results["label_mean"], {"alpha": 2.0, "zeta": 6.0})
        self.assertEqual(results["knn"]["aggregate"], 0.5)
        self.assertEqual(results["knn"]["alpha"], 0.0)
        self.assertEqual(results["knn"]["zeta"], 1.0)
        torch.testing.assert_close(predictions["linear"][:, 0], predictions["target"][:, 0], atol=1e-4, rtol=1e-4)

    def test_vicreg_uses_the_same_prediction_mse_as_the_other_variants(self):
        from physics_jepa.model import vicreg_loss_bcs

        target = torch.zeros(1, 1, 1, 1, 7)
        prediction = torch.arange(7, dtype=torch.float32).view_as(target)
        vicreg = vicreg_loss_3d(prediction, target, 2, 40, 2, n_chunks=3)
        sigreg = vicreg_loss_bcs(prediction, target, 2, 1, num_slices=8)
        pred_only = vicreg_loss_3d(prediction, target, 2, 0, 0)
        expected = torch.nn.functional.mse_loss(prediction, target)
        torch.testing.assert_close(vicreg["repr_loss"], expected)
        torch.testing.assert_close(sigreg["sim_loss"], expected)
        torch.testing.assert_close(pred_only["repr_loss"], expected)

    def test_accumulation_flushes_partial_update_and_checkpoints_final_epoch(self):
        class ToyTrainer(Trainer):
            def step(self, batch, components, loss_fn, device, log=False):
                prediction = components[0](batch[0])
                return prediction, {"loss": loss_fn(prediction, torch.zeros_like(prediction))}

        with tempfile.TemporaryDirectory() as folder:
            trainer = ToyTrainer.__new__(ToyTrainer)
            trainer.cfg = OmegaConf.create({"out_path": folder, "dry_run": True})
            trainer.train_cfg = OmegaConf.create({
                "num_epochs": 1, "lr": 0.1, "batch_size": 1, "target_global_batch_size": 2,
                "save_every": 2, "report_every": 10, "lr_scheduler": "cosine",
                "lr_scheduler_warmup_epochs": 1, "min_lr": 0.05,
                "run_dir": str(Path(folder) / "run"),
            })
            batches = [(torch.tensor([float(i)]),) for i in (1, 2, 3)]
            trainer.train_loader = trainer.val_loader = DataLoader(batches, batch_size=1)
            trainer.rank, trainer.world_size, trainer.device = 0, 1, torch.device("cpu")
            trainer.is_iterable_dataset = False
            model = torch.nn.Linear(1, 1, bias=False)
            model.weight.data.fill_(1)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            trainer.training_loop([model], torch.nn.MSELoss(), optimizer, "toy")
            # Update with mean gradient from samples 1 and 2 at 0.05, then sample 3 at 0.1.
            torch.testing.assert_close(model.weight, torch.tensor([[-0.6]]))
            last = Path(folder) / "run" / "latest.pth"
            self.assertTrue(last.is_file())
            saved = torch.load(last, weights_only=True)
            self.assertEqual(saved["next_epoch"], 1)
            self.assertEqual(saved["scheduler"]["idx"], 2)
            trainer.training_loop([model], torch.nn.MSELoss(), optimizer, "toy")
            torch.testing.assert_close(model.weight, torch.tensor([[-0.6]]))


if __name__ == "__main__":
    unittest.main()
