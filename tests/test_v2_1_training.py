from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from omegaconf.errors import ConfigKeyError
import torch
from torch import distributed as dist, multiprocessing as mp, nn

from physics_jepa.v1.training import seed_everything
from physics_jepa.v2_1 import panel
from physics_jepa.v2_1.config import CONFIG_DIR, read_config
from physics_jepa.v2_1.data import PACK_VERSION, Pack, PackedSplit, TrajectorySampler
from physics_jepa.v2_1.run import default_run_state, train
from physics_jepa.v2_1.training import Trainer, backward_batch


DEVICE = torch.device("cpu")


class TinyEncoder(nn.Module):
    def __init__(self, **_):
        super().__init__()
        self.body = nn.Sequential(nn.Flatten(), nn.Linear(11 * 4 * 3 * 3, 12), nn.GELU(), nn.Linear(12, 4))

    def forward(self, x):
        if not self.training and torch.is_grad_enabled():
            raise AssertionError("Frozen evaluation must disable gradients")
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


def write_pack(root, trajectories=2):
    root.mkdir()
    rng = np.random.default_rng(8)
    meta = {"version": PACK_VERSION, "channel_mean": [0.] * 11, "channel_scale": [1.] * 11,
            "dtype": "float32", "splits": {}}
    for split in ("train", "valid"):
        frames = rng.standard_normal((trajectories, 81, 11, 3, 3), dtype=np.float32)
        ids = [f"fixture:{obj}:{t}" for obj in range(trajectories) for t in range(74)]
        labels = np.repeat(np.arange(1., 2 * trajectories + 1).reshape(-1, 2), 74, axis=0)
        meta["splits"][split] = {"ids": ids, "shape": list(frames.shape),
                                 "trajectories": [["fixture", obj] for obj in range(trajectories)]}
        np.save(root / f"{split}.npy", frames)
        np.savez(root / f"{split}-labels.npz", labels=labels, ids=ids)
    (root / "meta.json").write_text(json.dumps(meta))


def validate_checkpoint(rank, world, pack, output, config):
    torch.set_num_threads(1)
    args = SimpleNamespace(pack=pack, output=output, stop_after=None, verify_replay=False,
                           profile_attention=False)
    with patch.dict("os.environ", {"WANDB_MODE": "disabled"}), patch("physics_jepa.v2_1.run.signal.signal"):
        if train(args, config, DEVICE, rank, world, encoder=TinyEncoder()) != 0:
            raise AssertionError("Training entry point failed to validate the checkpoint")


def panel_worker(rank, address, pack, output, config):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=address)
    try:
        validate_checkpoint(rank, 2, pack, output, config)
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


class LambdaScheduleConfigTests(unittest.TestCase):
    def test_schedule_is_opt_in_with_implicit_or_matching_explicit_lambda(self):
        mapping = "{start: 1.0, end: 0.3, hold: 2, ramp: 4, shape: cosine}"
        for variant in ("default", "full-d4"):
            with self.subTest(variant=variant):
                self.assertNotIn("lam_schedule", read_config(variant)["criterion"])
                override = f"criterion.lam_schedule={mapping}"
                cfg = read_config(variant, [override])
                self.assertEqual(cfg["criterion"]["lam"], 0.3)
                self.assertEqual(cfg, read_config(variant, [override, "criterion.lam=0.3"]))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "default.yaml").write_bytes((CONFIG_DIR / "default.yaml").read_bytes())
            (root / "scheduled.yaml").write_text(f"criterion:\n  lam: 0.3\n  lam_schedule: {mapping}\n")
            with patch("physics_jepa.v2_1.config.CONFIG_DIR", root):
                self.assertEqual(read_config("scheduled")["criterion"]["lam_schedule"]["ramp"], 4)
                self.assertEqual(read_config("scheduled", ["criterion.lam_schedule.ramp=0"])
                                 ["criterion"]["lam_schedule"]["ramp"], 0)
                with self.assertRaisesRegex(ValueError, r"criterion\.lam must equal"):
                    read_config("scheduled", ["criterion.lam_schedule.end=0.5"])

    def test_schedule_requires_valid_fields_and_relational_criterion(self):
        mapping = "{start: 1.0, end: 0.3, hold: 0, ramp: 4, shape: cosine}"
        for invalid in ("null", "[]", "{}", "{start: 1.0}", mapping[:-1] + ", extra: true}",
                        mapping.replace("1.0", "0"), mapping.replace("0.3", "-1"),
                        mapping.replace("1.0", ".inf"), mapping.replace("0.3", ".nan"),
                        mapping.replace("1.0", "true"), mapping.replace("0.3", "'0.3'"),
                        mapping.replace("hold: 0", "hold: -1"), mapping.replace("ramp: 4", "ramp: -1"),
                        mapping.replace("hold: 0", "hold: 0.0"), mapping.replace("ramp: 4", "ramp: false"),
                        mapping.replace("cosine", "quadratic")):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, r"criterion\.lam_schedule"):
                read_config("default", [f"criterion.lam_schedule={invalid}"])
        with self.assertRaisesRegex(ValueError, r"criterion\.lam must equal"):
            read_config("default", [f"criterion.lam_schedule={mapping}", "criterion.lam=1.0"])
        for variant in ("jepa-only", "vicreg", "sigreg"):
            with self.subTest(variant=variant), self.assertRaisesRegex(ValueError, "relational criteria"):
                read_config(variant, [f"criterion.lam_schedule={mapping}"])


class TrainingLoopTests(unittest.TestCase):
    def test_variants_and_default_schedule(self):
        for path in CONFIG_DIR.glob("*.yaml"):
            with self.subTest(variant=path.stem):
                overrides = ["sampling.replica_partners=/test/partners.json"] if path.stem.endswith("-replica") else []
                config = read_config(path.stem, overrides)
                stem = path.stem.removesuffix("-obs").split("-v3", 1)[0].removesuffix("-replica").removesuffix("-gap40")
                kind = stem.removesuffix("-d4").removesuffix("-sigreg")
                presets = ("default", "smoke", "v6", "v6_2", "v6_3", "v7")
                criterion_presets = {
                    "jepa-only": "none",
                    "v7-sigreg-matched": "sigreg",
                    "v7_r5_nocontrol": "no-control",
                    "v7_r6_identityreaders": "identity-readers",
                    "v7_r7_viewonly": "view-only",
                    "v7_m2_vicreg": "vicreg",
                }
                if path.stem in presets or path.stem.startswith(("v6_5_", "v7_")):
                    kind = "full"
                self.assertEqual(config["criterion"]["kind"], criterion_presets.get(path.stem, kind))
                if path.stem == "smoke":
                    updates, warmup = 3, 0
                elif path.stem in ("v6_3", "v7", "v7-sigreg-matched") or (
                    path.stem.startswith(("v6_5_", "v7_"))
                    and path.stem not in ("v6_5_a2_short", "v7_s2_short")
                ):
                    updates, warmup = 3150, 519
                else:
                    updates, warmup = 2100, 346
                self.assertEqual((config["train"]["updates"], config["train"]["warmup"]),
                                 (updates, warmup))
        config = read_config("default", ["criterion.lam=0.3", "seed=137", "name=pilot"])
        self.assertEqual((config["criterion"]["lam"], config["seed"], config["name"]), (0.3, 137, "pilot"))

    def test_d4_variants_and_override_preserve_strict_config(self):
        for variant, base in (("full-d4", "default"), ("view-traj-d4", "view-traj"), ("view-only-d4", "view-only")):
            with self.subTest(variant=variant):
                normal = read_config(base)
                augmented = read_config(variant)
                self.assertEqual(augmented, {**normal, "name": f"{normal['name']}-d4",
                                             "augmentation": {"group": "d4"}})
                self.assertNotIn("augmentation", normal)
        config = read_config("sigreg", ["augmentation.group=d4"])
        self.assertEqual(config, {**read_config("sigreg"), "augmentation": {"group": "d4"}})
        self.assertEqual(read_config("full-d4", ["augmentation.group=shift"])["augmentation"], {"group": "shift"})
        with self.assertRaisesRegex(ValueError, r"augmentation\.group"):
            read_config("default", ["augmentation.group=rotations"])
        for override in ("augmentation.extra=true", "train.extra=true"):
            with self.subTest(override=override), self.assertRaises(ConfigKeyError):
                read_config("default", [override])

    def test_d4_training_logs_transform_counts_gap_and_start_and_replays(self):
        from physics_jepa.v2_1.d4 import D4Sampler

        torch.set_num_threads(1)
        wandb_run = Mock()
        with TemporaryDirectory() as temp, patch("physics_jepa.v2_1.run.initialize_wandb", return_value=wandb_run), \
                patch("physics_jepa.v2_1.run.signal.signal"):
            pack, output = Path(temp) / "pack", Path(temp) / "run"
            write_pack(pack)
            output.mkdir()
            args = SimpleNamespace(pack=pack, output=output, stop_after=None, verify_replay=True,
                                   profile_attention=False)
            cfg = read_config("smoke", ["model.latent_dim=4", "train.batch_size=2", "train.updates=1",
                                        "train.microbatch=3", "train.panel=false", "augmentation.group=d4",
                                        "sampling.min_traj_gap=24", "sampling.min_start=16"])
            self.assertEqual(train(args, cfg, DEVICE, 0, 1, encoder=TinyEncoder()), 0)
            rows = [json.loads(line) for line in (output / "training.jsonl").read_text().splitlines()]
            plan = D4Sampler(2, 2, cfg["seed"], resolution=3, min_traj_gap=24, min_start=16).plan(0)
            expected = np.bincount(plan.clips[:, 4], minlength=8)
            t, _, s, _, _ = plan.clips[:, 1].reshape(5, -1)
            mean_gap = np.abs(t - s).mean()
            mean_start = np.stack((t, s)).mean()
            row, = [row for row in rows if row["event"] == "train"]
            self.assertEqual(row["d4_counts"], {str(g): n for g, n in enumerate(expected.tolist())})
            self.assertEqual(sum(row["d4_counts"].values()), 10)
            self.assertEqual(row["mean_traj_gap"], mean_gap)
            self.assertEqual(row["mean_start"], mean_start)
            self.assertEqual(row["lam"], cfg["criterion"]["lam"])
            self.assertTrue(all("mean_traj_gap" not in other for other in rows if other["event"] != "train"))
            self.assertTrue(all("mean_start" not in other for other in rows if other["event"] != "train"))
            logged, = [call.args[0] for call in wandb_run.log.call_args_list if "train/d4_counts/0" in call.args[0]]
            self.assertEqual([logged[f"train/d4_counts/{g}"] for g in range(8)], expected.tolist())
            self.assertEqual(logged["train/mean_traj_gap"], mean_gap)
            self.assertEqual(logged["train/mean_start"], mean_start)
            self.assertEqual(logged["train/lam"], row["lam"])
            validation, = [row for row in rows if row["event"] == "validation"]
            self.assertEqual(validation["windows"], {"train": 148, "val": 148})

    def test_lambda_schedule_logs_and_resumes_mid_ramp(self):
        torch.set_num_threads(1)
        wandb_run = Mock()
        with TemporaryDirectory() as temp, patch("physics_jepa.v2_1.run.initialize_wandb", return_value=wandb_run), \
                patch("physics_jepa.v2_1.run.signal.signal"):
            root = Path(temp)
            pack = root / "pack"
            write_pack(pack)
            cfg = read_config("full-d4", [
                "model.latent_dim=4", "train.batch_size=2", "train.updates=6", "train.microbatch=3",
                "train.panel=false", "criterion.lam_schedule={start: 1.0, end: 0.5, hold: 1, ramp: 4, shape: linear}",
            ])
            runs = []
            for name, stop_after in (("uninterrupted", None), ("resumed", 3)):
                output = root / name
                output.mkdir()
                wandb_run.reset_mock()
                args = SimpleNamespace(pack=pack, output=output, stop_after=stop_after, verify_replay=True,
                                       profile_attention=False)
                self.assertEqual(train(args, cfg, DEVICE, 0, 1, encoder=TinyEncoder()), 0)
                if stop_after is not None:
                    checkpoint = torch.load(output / "latest.pth", weights_only=False)
                    self.assertEqual(checkpoint["update"], stop_after)
                    args.stop_after = None
                    self.assertEqual(train(args, cfg, DEVICE, 0, 1, encoder=TinyEncoder()), 0)
                rows = [json.loads(line) for line in (output / "training.jsonl").read_text().splitlines()]
                trained = [row for row in rows if row["event"] == "train"]
                expected = list(enumerate([1., 1., 0.875, 0.75, 0.625, 0.5], start=1))
                self.assertEqual([(row["update"], row["lam"]) for row in trained], expected)
                wandb_rows = [call.args[0] for call in wandb_run.log.call_args_list]
                self.assertEqual([(row["update"], row["train/lam"]) for row in wandb_rows if "train/lam" in row],
                                 expected)
                runs.append([{key: row[key] for key in ("jepa", "geometry", "weighted_geometry", "total")}
                             for row in trained])
            self.assertEqual(*runs)

    def test_stop_resume_and_best_selection_with_packed_validation(self):
        torch.set_num_threads(1)
        wandb_run = Mock()
        with TemporaryDirectory() as temp, patch("physics_jepa.v2_1.run.initialize_wandb", return_value=wandb_run), \
                patch("physics_jepa.v2_1.run.signal.signal"):
            pack, output = Path(temp) / "pack", Path(temp) / "run"
            write_pack(pack)
            output.mkdir()
            args = SimpleNamespace(pack=pack, output=output, stop_after=1, verify_replay=True,
                                   profile_attention=False)
            cfg = read_config("smoke", ["model.latent_dim=4", "train.batch_size=2", "train.updates=3",
                                        "train.validation_every=2", "train.microbatch=auto"])
            self.assertEqual(train(args, cfg, DEVICE, 0, 1, encoder=TinyEncoder()), 0)
            first = torch.load(output / "latest.pth", weights_only=False)
            self.assertEqual(first["run_state"]["stop_reason"], "stop_after")
            self.assertFalse((output / "best-encoder.pth").exists())
            args.stop_after = None
            self.assertEqual(train(args, cfg, DEVICE, 0, 1, encoder=TinyEncoder()), 0)
            final = torch.load(output / "latest.pth", weights_only=False)
            self.assertEqual(final["update"], 3)
            self.assertEqual(final["run_state"]["stop_reason"], "completed")
            self.assertEqual(first["run_state"]["wandb_id"], final["run_state"]["wandb_id"])
            best = torch.load(output / "best-encoder.pth", weights_only=False)
            self.assertIn(best["update"], (2, 3))
            self.assertEqual(best["validation"]["windows"], {"train": 148, "val": 148})
            self.assertGreater(best["validation"]["geometry"]["total_variance"], 0)
            rows = [json.loads(line) for line in (output / "training.jsonl").read_text().splitlines()]
            self.assertTrue(all("mean_traj_gap" not in row for row in rows))
            self.assertTrue(all("mean_start" not in row for row in rows))
            validation = [row for row in rows if row["event"] == "validation"]
            self.assertEqual([row["update"] for row in validation], [2, 3])
            self.assertTrue((output / "panel" / "update_2.json").is_file())
            keys = {"panel/total_variance", "panel/centered_effective_rank"}
            keys.update(f"panel/{source}/{metric}" for source in "PDA" for metric in (
                "trace", "fraction", "trace_ci95_low", "trace_ci95_high", "fraction_ci95_low", "fraction_ci95_high",
            ))
            keys.update(f"panel/tau{h}{suffix}" for h in (4, 8, 16) for suffix in ("", "_null_mean"))
            for row in validation:
                report = json.loads((output / "panel" / f"update_{row['update']}.json").read_text())
                self.assertEqual(report["split"], "valid")
                self.assertEqual(report["sampling"]["seed"], 42)
                self.assertEqual(report["sampling"]["n_traj"], 2)
                self.assertGreater(report["geometry"]["total_variance"], 0.)
                self.assertEqual(row["panel/total_variance"], report["geometry"]["total_variance"])
                self.assertTrue(keys <= row.keys())
                wandb_rows = [call.args[0] for call in wandb_run.log.call_args_list]
                self.assertTrue(any(all(log.get(key) == row[key] for key in keys) for log in wandb_rows))

            for name, update in (("best-encoder.pth", best["update"]), ("latest.pth", 3)):
                destination = output / f"{name}.json"
                with patch("physics_jepa.v1.model.Encoder", TinyEncoder):
                    panel.main(["--checkpoint", str(output / name), "--pack", str(pack), "--device", "cpu",
                                "--threads", "1", "--output", str(destination)])
                report = json.loads(destination.read_text())
                training_report = json.loads((output / "panel" / f"update_{update}.json").read_text())
                for key in ("sampling", "geometry", "composition", "lag_curve", "trajectories"):
                    self.assertEqual(report[key], training_report[key])

    def test_panel_is_identical_for_one_and_two_gloo_ranks(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            write_pack(root / "pack")
            pack = Pack(root / "pack")
            config = read_config("smoke", ["model.latent_dim=4", "train.batch_size=2", "train.updates=1"])
            trainer = Trainer(config, TinyEncoder(), DEVICE)
            for world in (1, 2):
                output = root / f"ranks-{world}"
                output.mkdir()
                trainer.save(output / "latest.pth", update=1, run_state=default_run_state(),
                             stats=pack.stats, manifest=pack.identity)
                if world == 1:
                    validate_checkpoint(0, world, pack.root, output, config)
                else:
                    mp.spawn(panel_worker, ((root / "gloo").as_uri(), pack.root, output, config), nprocs=2)
            self.assertEqual(*[(root / f"ranks-{world}" / "panel" / "update_1.json").read_text()
                               for world in (1, 2)])

    def test_panel_can_be_disabled_when_resuming_legacy_checkpoint(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            write_pack(root / "pack")
            pack = Pack(root / "pack")
            config = read_config("smoke", ["model.latent_dim=4", "train.batch_size=2", "train.updates=1",
                                           "train.panel=false"])
            legacy = deepcopy(config)
            del legacy["train"]["panel"]
            trainer = Trainer(legacy, TinyEncoder(), DEVICE)
            trainer.save(root / "latest.pth", update=1, run_state=default_run_state(),
                         stats=pack.stats, manifest=pack.identity)
            validate_checkpoint(0, 1, pack.root, root, config)
            self.assertTrue((root / "validation-000001.json").is_file())
            self.assertFalse((root / "panel").exists())
            self.assertNotIn("panel/", (root / "training.jsonl").read_text())
