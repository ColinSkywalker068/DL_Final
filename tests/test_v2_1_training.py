from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import distributed as dist, multiprocessing as mp, nn

from physics_jepa.v1.training import seed_everything
from physics_jepa.v2_1.config import CONFIG_DIR, read_config
from physics_jepa.v2_1.data import PACK_VERSION, PackedSplit, TrajectorySampler
from physics_jepa.v2_1.run import train
from physics_jepa.v2_1.training import Trainer, backward_batch


DEVICE = torch.device("cpu")


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Flatten(), nn.Linear(11 * 4 * 3 * 3, 12), nn.GELU(), nn.Linear(12, 4))

    def forward(self, x):
        return self.body(x)


def fixture(kind):
    torch.set_num_threads(1)
    seed_everything(4)
    frames = torch.randn(8, 81, 11, 3, 3) * 0.3
    pack = PackedSplit.from_tensor(frames)
    sampler = TrajectorySampler(8, 5, 4, resolution=3)
    cfg = read_config("smoke", ["model.latent_dim=4", "train.batch_size=5", "train.updates=2",
                                "train.microbatch=3", f"criterion.kind={kind}"])
    trainer = Trainer(cfg, TinyEncoder(), DEVICE, verify_replay=True)
    return pack, sampler, trainer


def run_updates(kind, rank=0, world=1):
    pack, sampler, trainer = fixture(kind)
    for update in range(2):
        trainer.step(pack, sampler.plan(update), update, 3, rank=rank, world_size=world)
    return trainer.model.state_dict()


def worker(rank, address, output):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=address)
    try:
        for kind in ("full", "sigreg"):
            state = run_updates(kind, rank, 2)
            torch.save(state, Path(output) / f"{kind}-{rank}.pth")
    finally:
        dist.destroy_process_group()


class ReplayTests(unittest.TestCase):
    def test_matches_direct_end_to_end_gradients(self):
        pack, sampler, trainer = fixture("full")
        replayed = trainer.model
        direct = deepcopy(replayed)
        plan = sampler.plan(0)
        z = torch.cat([direct.encoder(pack.clips(rows)) for rows in np.array_split(plan.clips, range(3, 25, 3))])
        trainer.objective(direct, z, torch.from_numpy(plan.h_idx), 0)["total"].backward()
        backward_batch(replayed, trainer.objective, pack, plan, 3, verify_replay=True)
        for (name, target), actual in zip(direct.named_parameters(), replayed.parameters(), strict=True):
            torch.testing.assert_close(actual.grad, target.grad, atol=2e-7, rtol=2e-5, msg=name)

    def test_two_processes_match_single_process_after_two_updates(self):
        with TemporaryDirectory() as temp:
            mp.spawn(worker, (Path(temp, "gloo").as_uri(), temp), nprocs=2)
            for kind in ("full", "sigreg"):
                expected = run_updates(kind)
                ranks = [torch.load(Path(temp) / f"{kind}-{r}.pth", weights_only=True) for r in range(2)]
                torch.testing.assert_close(*ranks, atol=0, rtol=0)
                torch.testing.assert_close(ranks[0], expected, atol=8e-7, rtol=2e-5)

    def test_resume_after_one_update_is_exact(self):
        pack, sampler, trainer = fixture("full")
        trainer.step(pack, sampler.plan(0), 0, 3)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "latest.pth"
            trainer.save(path, update=1, run_state={"train_gpu_hours": 0.01}, stats={}, manifest="fixture")
            trainer.step(pack, sampler.plan(1), 1, 3)
            _, _, restored = fixture("full")
            state = restored.load(path, manifest="fixture")
            self.assertEqual(state["run_state"], {"train_gpu_hours": 0.01})
            self.assertEqual(state["update"], 1)
            restored.step(pack, sampler.plan(1), 1, 3)
            for a, b in ((trainer.model, restored.model), (trainer.optimizer, restored.optimizer),
                         (trainer.scheduler, restored.scheduler)):
                torch.testing.assert_close(a.state_dict(), b.state_dict(), atol=0, rtol=0)
            with self.assertRaises(ValueError):
                restored.load(path, manifest="other")

    def test_reader_parameters_are_exempt_from_weight_decay(self):
        _, _, trainer = fixture("full")
        readers = {id(p) for p in trainer.model.readers.parameters()}
        for group in trainer.optimizer.param_groups:
            if group["weight_decay"]:
                self.assertTrue(readers.isdisjoint(id(p) for p in group["params"]))


class TrainingLoopTests(unittest.TestCase):
    def test_variants_and_default_schedule(self):
        for path in CONFIG_DIR.glob("*.yaml"):
            with self.subTest(variant=path.stem):
                config = read_config(path.stem)
                self.assertEqual(config["criterion"]["kind"], "full" if path.stem in ("default", "smoke")
                                 else "none" if path.stem == "jepa-only" else path.stem)
                if path.stem != "smoke":
                    self.assertEqual(config["train"]["warmup"], 346)
                    self.assertEqual(config["train"]["updates"], 2100)
        config = read_config("default", ["criterion.lam=0.3", "seed=137", "name=pilot"])
        self.assertEqual((config["criterion"]["lam"], config["seed"], config["name"]), (0.3, 137, "pilot"))

    def test_stop_resume_and_best_selection_with_packed_validation(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as temp, patch.dict("os.environ", {"WANDB_MODE": "disabled"}), \
                patch("physics_jepa.v2_1.run.signal.signal"):
            pack, output = Path(temp) / "pack", Path(temp) / "run"
            pack.mkdir()
            output.mkdir()
            rng = np.random.default_rng(8)
            meta = {"version": PACK_VERSION, "channel_mean": [0.] * 11, "channel_scale": [1.] * 11,
                    "dtype": "float32", "splits": {}}
            for split in ("train", "valid"):
                frames = rng.standard_normal((2, 81, 11, 3, 3), dtype=np.float32)
                ids = [f"fixture:{obj}:{t}" for obj in range(2) for t in range(74)]
                labels = np.repeat([[1., 2.], [3., 4.]], 74, axis=0)
                meta["splits"][split] = {"ids": ids, "shape": list(frames.shape),
                                         "trajectories": [["fixture", 0], ["fixture", 1]]}
                np.save(pack / f"{split}.npy", frames)
                np.savez(pack / f"{split}-labels.npz", labels=labels, ids=ids)
            (pack / "meta.json").write_text(json.dumps(meta))

            args = SimpleNamespace(pack=pack, output=output, stop_after=1, verify_replay=True,
                                   profile_attention=False)
            cfg = read_config("smoke", ["model.latent_dim=4", "train.batch_size=2", "train.updates=2",
                                        "train.validation_every=2", "train.microbatch=auto"])
            self.assertEqual(train(args, cfg, DEVICE, 0, 1, encoder=TinyEncoder()), 0)
            first = torch.load(output / "latest.pth", weights_only=False)
            self.assertEqual(first["run_state"]["stop_reason"], "stop_after")
            self.assertFalse((output / "best-encoder.pth").exists())
            args.stop_after = None
            self.assertEqual(train(args, cfg, DEVICE, 0, 1, encoder=TinyEncoder()), 0)
            final = torch.load(output / "latest.pth", weights_only=False)
            self.assertEqual(final["update"], 2)
            self.assertEqual(final["run_state"]["stop_reason"], "completed")
            self.assertEqual(first["run_state"]["wandb_id"], final["run_state"]["wandb_id"])
            best = torch.load(output / "best-encoder.pth", weights_only=False)
            self.assertEqual(best["update"], 2)
            self.assertEqual(best["validation"]["windows"], {"train": 148, "val": 148})
            self.assertGreater(best["validation"]["geometry"]["total_variance"], 0)
