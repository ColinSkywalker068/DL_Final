from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

import numpy as np
from omegaconf.errors import ConfigKeyError
import torch
from torch import distributed as dist, multiprocessing as mp

from physics_jepa.v1.anchors import ANCHOR_VERSION, CATEGORIES, NAMES
from physics_jepa.v1.model import Encoder, HORIZONS
from physics_jepa.v2_1.config import read_config
from physics_jepa.v2_1.d4 import D4Sampler
from physics_jepa.v2_1.data import Pack
from physics_jepa.v2_1.run import train
from physics_jepa.v2_1.training import Trainer
from test_v2_1_training import DEVICE, TinyEncoder, fixture, write_pack


DEFAULT_PATH = "/scratch/yz11445/fall26/data/v2_4_obs/train-observations.npz"


def write_observations(path, pack, **changes):
    n_traj = pack.meta["splits"]["train"]["shape"][0]
    traj, start, group, anchor = np.ogrid[:n_traj, :78, :8, :12]
    values = (0.2 * traj + 0.03 * start + 0.1 * group + 0.04 * anchor).astype(np.float32)
    np.savez(path, **{
        "observations": values, "names": NAMES, "starts": np.arange(78),
        "pack_identity": pack.identity, "anchor_version": ANCHOR_VERSION, **changes,
    })
    return values


def make_trainer(path, pack, *, d4=True):
    frames, _, legacy = fixture("full")
    cfg = read_config("smoke", [f"observation.path={path}", "model.latent_dim=4", "train.batch_size=5",
                                "train.microbatch=3", "train.updates=2",
                                f"augmentation.group={'d4' if d4 else 'shift'}"])
    trainer = Trainer(cfg, TinyEncoder(), DEVICE, pack=pack, verify_replay=True)
    trainer.model.encoder.load_state_dict(legacy.model.encoder.state_dict())
    return frames, D4Sampler(8, 5, cfg["seed"], resolution=3), trainer


def observation_updates(root, rank=0, world=1):
    from physics_jepa.v2_1.d4 import D4Clips

    pack = Pack(root / "replay-pack")
    frames, sampler, trainer = make_trainer(root / "targets.npz", pack)
    # The frame tensor and target table use the same eight synthetic trajectory indices.
    frames = D4Clips(frames, pack.stats)
    metrics = []
    for update in range(2):
        row = trainer.step(frames, sampler.plan(update), update, 3, rank=rank, world_size=world)
        metrics.append({key: row[key] for key in ("total", "observation", "present", "future")})
    return trainer.model.state_dict(), metrics


def observation_worker(rank, address, root):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=address)
    try:
        torch.save(observation_updates(root, rank, 2), root / f"observation-{rank}.pth")
    finally:
        dist.destroy_process_group()


class ObservationTrainingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        write_pack(self.root / "pack")
        self.pack = Pack(self.root / "pack")
        self.path = self.root / "targets.npz"

    def test_variants_opt_in_and_default_has_no_observation_keys(self):
        self.assertNotIn("observation", read_config("default"))
        for variant, base in (("full-obs", "default"), ("full-d4-obs", "full-d4")):
            with self.subTest(variant=variant):
                cfg = read_config(variant)
                self.assertEqual(cfg, {**read_config(base), "name": cfg["name"], "observation": {
                    "path": DEFAULT_PATH, "weight": 0.25, "future": 0.5,
                }})
        for field in ("path=null", "weight=-0.25", "future=.inf", "future=true"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, r"observation\."):
                read_config("full-obs", [f"observation.{field}"])
        with self.assertRaises(ConfigKeyError):
            read_config("full-obs", ["observation.extra=true"])

    def test_trainer_rejects_missing_incompatible_or_nonfinite_targets(self):
        cases = (
            ({}, "observation.path"),
            ({"pack_identity": "different-pack"}, "pack_identity"),
            ({"observations": np.zeros((2, 77, 8, 12), dtype=np.float32)}, "shape"),
            ({"observations": np.zeros((2, 78, 8, 12), dtype=np.float64)}, "float32"),
            ({"observations": np.full((2, 78, 8, 12), np.nan, dtype=np.float32)}, "finite"),
            ({"names": NAMES[::-1]}, "names"),
            ({"starts": np.arange(1, 79)}, "starts"),
            ({"anchor_version": "different-version"}, "anchor_version"),
        )
        for fields, error in cases:
            with self.subTest(error=error):
                if fields:
                    write_observations(self.path, self.pack, **fields)
                with self.assertRaisesRegex(ValueError, error):
                    make_trainer(self.path, self.pack)

    def test_observation_terms_use_every_clip_and_each_future_pairs_target_view(self):
        table = write_observations(self.path, self.pack)
        rows = np.array([
            [1, 2, 0, 1, 1], [0, 3, 1, 0, 2], [1, 5, 2, 0, 3],  # a
            [1, 2, 1, 2, 6], [0, 3, 0, 1, 0], [1, 5, 2, 2, 4],  # b
            [1, 6, 2, 1, 2], [0, 9, 1, 0, 3], [1, 7, 0, 2, 5],  # c
            [1, 18, 0, 1, 4], [0, 7, 1, 0, 6], [1, 13, 2, 2, 1],  # y
            [1, 22, 2, 1, 7], [0, 13, 1, 0, 1], [1, 15, 2, 2, 0],  # yp
        ]).reshape(5, 3, 5)[:, [0, 1, 2, 1]].reshape(-1, 5)
        h_idx = torch.tensor([2, 0, 1, 0])
        batch = len(h_idx)
        z = torch.arange(80, dtype=torch.float32).reshape(-1, 4) / 80
        for d4 in (False, True):
            with self.subTest(d4=d4):
                _, _, trainer = make_trainer(self.path, self.pack, d4=d4)
                model = trainer.model
                with torch.no_grad():
                    for horizon in (0, *HORIZONS):
                        head = model.heads[str(horizon)]
                        head.weight.fill_(0.25)
                        head.bias.fill_(horizon / 16)
                for layout in (rows, np.concatenate((rows, rows[batch:2 * batch]))):
                    latents = z if len(layout) == len(z) else torch.cat((z, z[:batch] + 1))
                    clips = layout if d4 else layout[:, :4]
                    targets = torch.from_numpy(table[layout[:, 0], layout[:, 1], layout[:, 4] if d4 else 0])
                    present = (latents.mean(1, keepdim=True) - targets).square().mean(0)
                    future = torch.stack([
                        (latents[src].mean() + HORIZONS[h_idx[i]] / 16 - targets[dst]).square()
                        for i in range(batch)
                        for src, dst in ((i, 3 * batch + i), (2 * batch + i, 4 * batch + i))
                    ]).reshape(batch, 2, -1)
                    metrics = trainer.objective(model, latents, h_idx, 0, clips=clips)
                    torch.testing.assert_close(metrics["present"], present.mean())
                    torch.testing.assert_close(metrics["future"], future.mean())
                    torch.testing.assert_close(metrics["total"], metrics["jepa"] + metrics["weighted_geometry"]
                                               + 0.25 * (present.mean() + 0.5 * future.mean()))
                    for index, name in enumerate(NAMES):
                        torch.testing.assert_close(metrics[f"present/anchors/{name}"], present[index])
                        torch.testing.assert_close(metrics[f"future/anchors/{name}"], future[..., index].mean())
                        for i, h in enumerate(HORIZONS):
                            torch.testing.assert_close(metrics[f"future/h{h}/anchors/{name}"],
                                                       future[h_idx == i, :, index].mean())
                    for name, span in CATEGORIES.items():
                        torch.testing.assert_close(metrics[f"present/categories/{name}"], present[span].mean())

    def test_two_rank_replay_averages_head_gradients_and_matches_one_rank(self):
        write_pack(self.root / "replay-pack", n_traj=8)
        write_observations(self.path, Pack(self.root / "replay-pack"))
        mp.spawn(observation_worker, ((self.root / "gloo").as_uri(), self.root), nprocs=2)
        ranks = [torch.load(self.root / f"observation-{r}.pth", weights_only=True) for r in range(2)]
        torch.testing.assert_close(*ranks, atol=0, rtol=0)
        torch.testing.assert_close(ranks[0], observation_updates(self.root), atol=8e-7, rtol=2e-5)

    def test_training_resume_restores_heads_and_optimizer_without_label_io(self):
        torch.set_num_threads(1)
        write_observations(self.path, self.pack)
        cfg = read_config("full-d4-obs", [f"observation.path={self.path}", "model.latent_dim=4",
                                          "train.batch_size=2", "train.updates=3", "train.microbatch=3"])
        continuous, resumed = self.root / "continuous", self.root / "resumed"
        continuous.mkdir()
        resumed.mkdir()
        args = SimpleNamespace(pack=self.pack.root, output=continuous, stop_after=2,
                               verify_replay=True, profile_attention=False)
        with patch.dict("os.environ", {"WANDB_MODE": "disabled"}), patch("physics_jepa.v2_1.run.signal.signal"), \
                patch.object(Pack, "labels", side_effect=AssertionError("Training opened the probe labels")):
            torch.manual_seed(123)
            self.assertEqual(train(args, cfg, DEVICE, 0, 1, encoder=TinyEncoder()), 0)
            args.output, args.stop_after = resumed, 1
            torch.manual_seed(123)
            self.assertEqual(train(args, cfg, DEVICE, 0, 1, encoder=TinyEncoder()), 0)
            args.stop_after = 2
            self.assertEqual(train(args, cfg, DEVICE, 0, 1, encoder=TinyEncoder()), 0)
        prior, actual = (torch.load(root / "latest.pth", weights_only=False) for root in (continuous, resumed))
        self.assertEqual(actual["update"], 2)
        for key in ("model", "optimizer", "scheduler"):
            torch.testing.assert_close(prior[key], actual[key], atol=0, rtol=0)
        head_names = {key for key in actual["model"] if key.startswith("heads.")}
        self.assertEqual(head_names, {f"heads.{h}.{name}" for h in (0, *HORIZONS) for name in ("weight", "bias")})
        rows = [json.loads(line) for line in (resumed / "training.jsonl").read_text().splitlines()]
        for row in (row for row in rows if row["event"] == "train"):
            self.assertTrue({"present", "future", "observation", "present/anchors/velocity_energy"} <= row.keys())

    def test_default_has_legacy_loss_and_checkpoint_keys(self):
        frames, sampler, trainer = fixture("full")
        self.assertNotIn("observation", trainer.config)
        plan = sampler.plan(0)
        z = trainer.model.encoder(frames.clips(plan.clips))
        h_idx = torch.from_numpy(plan.h_idx)
        loss = trainer.objective(trainer.model, z, h_idx, 0)
        torch.testing.assert_close(loss["total"], loss["jepa"] + loss["weighted_geometry"], atol=0, rtol=0)
        self.assertTrue({"observation", "present", "future"}.isdisjoint(loss))
        path = self.root / "checkpoint.pth"
        trainer.save(path, update=0, run_state={}, stats={}, manifest=self.pack.identity)
        saved = torch.load(path, weights_only=False)
        self.assertEqual({key.split(".", 1)[0] for key in saved["model"]}, {"encoder", "predictor", "readers"})
        self.assertNotIn("heads", saved["model"]._metadata)
        self.assertNotIn("observation", saved["config"])

    def test_full_observation_model_stays_below_course_parameter_limit(self):
        torch.set_num_threads(1)
        write_observations(self.path, self.pack)
        cfg = read_config("full-obs", [f"observation.path={self.path}"])
        trainer = Trainer(cfg, Encoder(**cfg["model"]), DEVICE, pack=self.pack)
        count = sum(p.numel() for p in trainer.model.parameters())
        print(f"full-obs parameters={count:,}")
        self.assertLess(count, 100_000_000)
        self.assertEqual(sum(p.numel() for p in trainer.model.heads.parameters()), 4 * 12 * (64 + 1))
        decay, exempt = (set(group["params"]) for group in trainer.optimizer.param_groups)
        for head in trainer.model.heads.values():
            self.assertIn(head.weight, decay)
            self.assertIn(head.bias, exempt)
