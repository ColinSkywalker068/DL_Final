from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
from omegaconf.errors import ConfigKeyError
import torch
from torch import distributed as dist, multiprocessing as mp

from physics_jepa.v1.anchors import ANCHOR_VERSION, CATEGORIES, NAMES
from physics_jepa.v1.model import Encoder, HORIZONS
from physics_jepa.v1.training import seed_everything
from physics_jepa.v2_1.config import read_config
from physics_jepa.v2_1.d4 import D4Clips, D4Sampler
from physics_jepa.v2_1.data import Pack, PackedSplit, TrajectorySampler
from physics_jepa.v2_1.replicas import mine_partners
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


def capture_default_artifacts(root, output):
    """Run the same synthetic steps with the code from either source tree."""
    torch.set_num_threads(1)
    pack = Pack(root / "pack")
    for variant in ("full-obs", "full-d4-v3add-obs", "full-d4-v3add"):
        overrides = ["model.latent_dim=4", "train.batch_size=2", "train.microbatch=3", "train.updates=504"]
        if variant.endswith("-obs"):
            overrides.append(f"observation.path={root / 'targets.npz'}")
        else:
            overrides.extend(("sampling.replica_mining.descriptor=lda", "sampling.replica_mining.lda_dims=3"))
        cfg = read_config(variant, overrides)
        seed_everything(cfg["seed"])
        trainer = Trainer(cfg, TinyEncoder(), DEVICE, pack=pack, verify_replay=True)
        packed = PackedSplit(pack, "train", DEVICE)
        sampler = TrajectorySampler(len(packed.frames), 2, cfg["seed"], resolution=3)
        if cfg.get("augmentation", {}).get("group") == "d4":
            packed = D4Clips(packed, pack.stats)
            sampler = D4Sampler(len(packed.frames), 2, cfg["seed"], resolution=3)
        folder = output / variant
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps(cfg))
        mining = cfg.get("sampling", {}).get("replica_mining")
        state = {}
        for update in (0, 1, 500, 501, 502):
            if mining is not None and update == mining["start"]:
                rows = np.column_stack((np.repeat(np.arange(len(packed.frames)), 6),
                                        np.tile(np.arange(20, 26), len(packed.frames)),
                                        np.zeros((len(packed.frames) * 6, 3), dtype=int)))
                with torch.no_grad():
                    embeddings = trainer.model.encoder(packed.clips(rows)).numpy()
                settings = {key: value for key, value in mining.items() if key not in ("every", "start", "ramp")}
                sampler.replica_partners = mine_partners(rows[:, 0], rows[:, 1], embeddings,
                                                         seed=cfg["seed"], **settings)
                state["replica_table"] = sampler.replica_partners
            plan = sampler.plan(update)
            np.save(folder / f"clips-{update}.npy", plan.clips)
            np.save(folder / f"horizons-{update}.npy", plan.h_idx)
            with torch.no_grad():
                z = trainer.model.encoder(packed.clips(plan.clips))
                losses = trainer.objective(trainer.model, z, torch.from_numpy(plan.h_idx), update, clips=plan.clips)
            torch.save(losses, folder / f"losses-{update}.pth")
            metrics = trainer.step(packed, plan, update, 3)
            if "observation" not in cfg and "observation_weight" in metrics:
                raise AssertionError("V4 without observations logged an observation weight")
            trainer.save(folder / f"checkpoint-{update + 1}.pth", update=update + 1, run_state=state,
                         stats=pack.stats, manifest=pack.identity)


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
        variants = [("full-obs", "default"), ("full-d4-obs", "full-d4")]
        variants.extend((f"full-d4-v3{name}-obs", f"full-d4-v3{name}") for name in ("add", "strict", "half"))
        for variant, base in variants:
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

    def test_schedule_config_requires_valid_fields_and_matching_explicit_weight(self):
        mapping = "{start: 0.25, end: 0, hold: 2, ramp: 4, shape: cosine}"
        schedule = f"observation.schedule={mapping}"
        self.assertEqual(read_config("full-obs", [schedule])["observation"]["weight"], 0.25)
        cfg = read_config("smoke", [f"observation.path={self.path}",
                                    schedule.replace("start: 0.25, end: 0", "start: 0, end: 0.5")])
        self.assertEqual(cfg["observation"]["weight"], 0)
        with self.assertRaisesRegex(ValueError, r"observation\.weight must equal"):
            read_config("full-obs", [schedule, "observation.weight=0.5"])
        for invalid in ("null", "[]", "{}", "{start: 0.25}", mapping[:-1] + ", extra: true}",
                        mapping.replace("0.25", "0"), mapping.replace("0.25", "-1"),
                        mapping.replace("0.25", ".inf"), mapping.replace("end: 0", "end: .nan"),
                        mapping.replace("end: 0", "end: -1"), mapping.replace("end: 0", "end: false"),
                        mapping.replace("0.25", "'0.25'"), mapping.replace("hold: 2", "hold: 2.0"),
                        mapping.replace("hold: 2", "hold: -1"), mapping.replace("ramp: 4", "ramp: -1"),
                        mapping.replace("ramp: 4", "ramp: true"), mapping.replace("cosine", "quadratic")):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, r"observation\.schedule"):
                read_config("full-obs", [f"observation.schedule={invalid}"])

    def test_selection_config_requires_a_nonempty_list_of_unique_known_entries(self):
        selection = "[dynamics, global_order, alignment]"
        cfg = read_config("full-obs", [f"observation.select={selection}"])
        self.assertEqual(cfg["observation"]["select"], ["dynamics", "global_order", "alignment"])
        for invalid in ("null", "alignment", "{}", "[]", "[1]", "[true]", "[unknown]",
                        "[alignment, alignment]", "[global_order, global_order]"):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, r"observation\.select"):
                read_config("full-obs", [f"observation.select={invalid}"])

    def test_weight_schedule_boundaries(self):
        write_observations(self.path, self.pack)
        for shape in ("linear", "cosine"):
            for hold, ramp in ((2, 4), (2, 0), (0, 0)):
                with self.subTest(shape=shape, hold=hold, ramp=ramp):
                    cfg = read_config("full-obs", [
                        f"observation.path={self.path}", "model.latent_dim=4",
                        f"observation.schedule={{start: 0.25, end: 0, hold: {hold}, ramp: {ramp}, shape: {shape}}}",
                    ])
                    weight_at = Trainer(cfg, TinyEncoder(), DEVICE, pack=self.pack).objective.observation.weight_at
                    self.assertEqual(weight_at(hold + ramp), 0)
                    self.assertEqual(weight_at(hold + ramp + 1), 0)
                    if hold:
                        self.assertEqual(weight_at(hold - 1), 0.25)
                    if ramp:
                        self.assertEqual(weight_at(hold), 0.25)
                        self.assertAlmostEqual(weight_at(hold + 2), 0.125)
                        self.assertAlmostEqual(weight_at(hold + 1), 0.1875 if shape == "linear" else 0.2133883476)
                        self.assertAlmostEqual(weight_at(hold + 3), 0.0625 if shape == "linear" else 0.0366116524)

    def test_selected_anchor_means_weight_the_whole_observation_loss(self):
        table = write_observations(self.path, self.pack)
        plan = D4Sampler(2, 2, 4, resolution=3).plan(3)
        rows, h_idx = plan.clips, torch.from_numpy(plan.h_idx)
        z = torch.arange(len(rows) * 4, dtype=torch.float32).reshape(-1, 4) / 40
        targets = torch.from_numpy(table[rows[:, 0], rows[:, 1], rows[:, 4]])
        present_errors = targets.square().mean(0)
        future_errors = targets[3 * len(h_idx):].square().mean(0)
        overrides = [f"observation.path={self.path}", "model.latent_dim=4",
                     "observation.schedule={start: 0.25, end: 0, hold: 1, ramp: 4, shape: linear}"]
        cfg = read_config("full-obs", overrides)
        trainer = Trainer(cfg, TinyEncoder(), DEVICE, pack=self.pack)
        model = trainer.model
        with torch.no_grad():
            for head in model.heads.values():
                head.weight.zero_()
                head.bias.zero_()
        full = trainer.objective(model, z, h_idx, 3, clips=rows)
        detail_keys = {key for key in full if "/anchors/" in key or "/categories/" in key}
        selected = [0, 3, 4, 5]
        results = []
        for selection in ("alignment, velocity_energy, global_order",
                          "orientation_gradient_energy, global_order, local_order, velocity_energy"):
            cfg = read_config("full-obs", [*overrides, f"observation.select=[{selection}]"])
            objective = Trainer(cfg, TinyEncoder(), DEVICE, pack=self.pack).objective
            metrics = objective(model, z, h_idx, 3, clips=rows)
            present, future = present_errors[selected].mean(), future_errors[selected].mean()
            torch.testing.assert_close(metrics["present"], present)
            torch.testing.assert_close(metrics["future"], future)
            base = metrics["jepa"] + metrics["weighted_geometry"]
            torch.testing.assert_close(metrics["total"], base + 0.125 * (present + 0.5 * future))
            torch.testing.assert_close({key: metrics[key] for key in detail_keys},
                                       {key: full[key] for key in detail_keys}, atol=0, rtol=0)
            bias_grad, = torch.autograd.grad(metrics["total"], model.heads["0"].bias)
            self.assertEqual(bias_grad.nonzero().flatten().tolist(), selected)
            end = objective(model, z, h_idx, 5, clips=rows)
            torch.testing.assert_close(end["total"], base, atol=0, rtol=0)
            results.append(metrics)
        torch.testing.assert_close(*results, atol=0, rtol=0)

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
                clips = rows if d4 else rows[:, :4]
                targets = torch.from_numpy(table[rows[:, 0], rows[:, 1], rows[:, 4] if d4 else 0])
                present = (z.mean(1, keepdim=True) - targets).square().mean(0)
                future = torch.stack([
                    (z[src].mean() + HORIZONS[h_idx[i]] / 16 - targets[dst]).square()
                    for i in range(batch)
                    for src, dst in ((i, 3 * batch + i), (2 * batch + i, 4 * batch + i))
                ]).reshape(batch, 2, -1)
                metrics = trainer.objective(model, z, h_idx, 0, clips=clips)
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

    def test_v31_present_uses_replica_trajectory_start_and_d4(self):
        write_pack(self.root / "replica-pack", trajectories=3)
        pack = Pack(self.root / "replica-pack")
        table = write_observations(self.path, pack)
        cfg = read_config("full-d4-v3strict-obs", [f"observation.path={self.path}", "model.latent_dim=4"])
        trainer = Trainer(cfg, TinyEncoder(), DEVICE, pack=pack)
        sampler = D4Sampler(3, 3, cfg["seed"], resolution=3, replica_partners=((1,), (0,), ()))
        update = 750
        plan = sampler.plan(update)
        rows = plan.clips
        self.assertEqual(rows.shape, (18, 5))
        anchor, _, context, _, _, replica = rows.reshape(6, 3, 5)[:, np.argsort(rows[:3, 0])]
        np.testing.assert_array_equal(replica[:, :2], [[1, anchor[0, 1]], [0, anchor[1, 1]], [2, context[2, 1]]])

        z = torch.linspace(0, 1, 72).reshape(18, 4)
        with torch.no_grad():
            for head in trainer.model.heads.values():
                head.weight.fill_(0.25)
                head.bias.zero_()
        targets = torch.from_numpy(table[rows[:, 0], rows[:, 1], rows[:, 4]])
        present = (z.mean(1, keepdim=True) - targets).square()
        future = (z[[0, 1, 2, 6, 7, 8]].mean(1, keepdim=True) - targets[9:15]).square().mean()
        h_idx = torch.from_numpy(plan.h_idx)
        metrics = trainer.objective(trainer.model, z, h_idx, update, clips=rows)
        base = trainer.objective(trainer.model, z[:15], h_idx, update, clips=rows[:15])
        self.assertIn("replica", metrics)
        self.assertNotIn("replica", base)
        for index, name in enumerate(NAMES):
            torch.testing.assert_close(metrics[f"present/anchors/{name}"], present[:, index].mean())
        torch.testing.assert_close(metrics["present"], present.mean())
        torch.testing.assert_close(base["present"], present[:15].mean())
        self.assertFalse(torch.isclose(metrics["present"], base["present"]))
        torch.testing.assert_close(metrics["future"], future)
        torch.testing.assert_close(metrics["future"], base["future"], atol=0, rtol=0)

    def test_two_rank_replay_averages_head_gradients_and_matches_one_rank(self):
        write_pack(self.root / "replay-pack", trajectories=8)
        write_observations(self.path, Pack(self.root / "replay-pack"))
        mp.spawn(observation_worker, ((self.root / "gloo").as_uri(), self.root), nprocs=2)
        ranks = [torch.load(self.root / f"observation-{r}.pth", weights_only=True) for r in range(2)]
        torch.testing.assert_close(*ranks, atol=0, rtol=0)
        torch.testing.assert_close(ranks[0], observation_updates(self.root), atol=8e-7, rtol=2e-5)

    def test_training_resume_restores_heads_and_optimizer_without_label_io(self):
        self.check_resume("full-d4-obs", 1, 2, [])

    def test_scheduled_subset_resume_mid_ramp_is_exact_and_logs_weight(self):
        stdout = StringIO()
        with redirect_stdout(stdout), patch("physics_jepa.v2_1.run.initialize_wandb") as initialize_wandb:
            _, rows = self.check_resume("full-d4-v3add-obs", 3, 6, [
                "observation.select=[alignment]",
                "observation.schedule={start: 0.25, end: 0, hold: 1, ramp: 4, shape: linear}",
            ])
        weights = [0.25, 0.25, 0.1875, 0.125, 0.0625, 0.0]
        self.assertEqual([row["observation_weight"] for row in rows if row["event"] == "train"], weights)
        self.assertEqual([json.loads(line)["observation_weight"] for line in stdout.getvalue().splitlines()
                          if '"observation_weight"' in line], weights * 2)
        log_rows = (call.args[0] for call in initialize_wandb.return_value.log.call_args_list)
        key = "train/observation_weight"
        self.assertEqual([row[key] for row in log_rows if key in row], weights * 2)

    def test_v31_resume_restores_observation_heads_and_mined_table(self):
        saved, rows = self.check_resume("full-d4-v3strict-obs", 3, 5, [
            "sampling.replica_mining.every=2", "sampling.replica_mining.start=2", "sampling.replica_mining.ramp=2",
        ])
        self.assertEqual(saved["replica_table"], ((1,), (0,)))
        self.assertEqual(saved["replica_table_update"], 4)
        self.assertEqual([row["clip_blocks"] for row in rows if row["event"] == "train"], [5, 5, 6, 6, 6])

    def check_resume(self, variant, split_at, stop_at, overrides):
        torch.set_num_threads(1)
        write_observations(self.path, self.pack)
        cfg = read_config(variant, [f"observation.path={self.path}", "model.latent_dim=4", "train.batch_size=2",
                                    f"train.updates={stop_at + 1}", "train.microbatch=3", *overrides])
        continuous, resumed = self.root / "continuous", self.root / "resumed"
        continuous.mkdir()
        resumed.mkdir()
        args = SimpleNamespace(pack=self.pack.root, output=continuous, stop_after=stop_at,
                               verify_replay=True, profile_attention=False)
        with patch.dict("os.environ", {"WANDB_MODE": "disabled"}), patch("physics_jepa.v2_1.run.signal.signal"), \
                patch.object(Pack, "labels", side_effect=AssertionError("Training opened the probe labels")):
            torch.manual_seed(123)
            self.assertEqual(train(args, cfg, DEVICE, 0, 1, encoder=TinyEncoder()), 0)
            args.output, args.stop_after = resumed, split_at
            torch.manual_seed(123)
            self.assertEqual(train(args, cfg, DEVICE, 0, 1, encoder=TinyEncoder()), 0)
            args.stop_after = stop_at
            self.assertEqual(train(args, cfg, DEVICE, 0, 1, encoder=TinyEncoder()), 0)
        prior, actual = (torch.load(root / "latest.pth", weights_only=False) for root in (continuous, resumed))
        self.assertEqual(actual["update"], stop_at)
        for key in ("model", "optimizer", "scheduler"):
            torch.testing.assert_close(prior[key], actual[key], atol=0, rtol=0)
        head_names = {key for key in actual["model"] if key.startswith("heads.")}
        self.assertEqual(head_names, {f"heads.{h}.{name}" for h in (0, *HORIZONS) for name in ("weight", "bias")})
        rows = [json.loads(line) for line in (resumed / "training.jsonl").read_text().splitlines()]
        for row in (row for row in rows if row["event"] == "train"):
            self.assertTrue({"present", "future", "observation", "present/anchors/velocity_energy"} <= row.keys())
        for key in ("replica_table", "replica_table_update", "encoded_clips_total"):
            self.assertEqual(prior["run_state"].get(key), actual["run_state"].get(key))
        return actual["run_state"], rows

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

    @unittest.skipUnless(os.environ.get("V41_BASELINE_ROOT"), "requires a babe2cc source tree")
    def test_default_artifacts_are_byte_identical_to_babe2cc(self):
        write_observations(self.path, self.pack)
        tests = Path(__file__).resolve().parent
        base = Path(os.environ["V41_BASELINE_ROOT"]).resolve()
        reference, actual = self.root / "reference", self.root / "actual"
        command = (
            "from pathlib import Path; import sys; "
            "from test_v2_4_obs_train import capture_default_artifacts; "
            "capture_default_artifacts(*map(Path, sys.argv[1:]))"
        )
        for source, output in ((base, reference), (tests.parent, actual)):
            paths = [str(source), str(tests)]
            if os.environ.get("PYTHONPATH"):
                paths.append(os.environ["PYTHONPATH"])
            subprocess.run([sys.executable, "-c", command, str(self.root), str(output)], cwd=source, check=True,
                           env={**os.environ, "PYTHONPATH": os.pathsep.join(paths)})
        files = sorted(path.relative_to(reference) for path in reference.rglob("*") if path.is_file())
        self.assertEqual(files, sorted(path.relative_to(actual) for path in actual.rglob("*") if path.is_file()))
        for path in files:
            self.assertTrue((reference / path).read_bytes() == (actual / path).read_bytes(), str(path))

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
