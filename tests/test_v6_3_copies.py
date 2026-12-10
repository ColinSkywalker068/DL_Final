from copy import deepcopy
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from physics_jepa.v1 import model as encoder_module
from physics_jepa.v1.model import Encoder
from physics_jepa.v1.training import seed_everything
from physics_jepa.v2_1.config import read_config
from physics_jepa.v2_1.d4 import D4Clips, D4Sampler
from physics_jepa.v2_1.data import Pack, PackedSplit, TrajectorySampler
from physics_jepa.v2_1.replicas import SoftPartnerTable
from physics_jepa.v2_1.run import train
from physics_jepa.v2_1.training import Trainer, backward_batch
from test_v2_1_training import DEVICE, TinyEncoder, write_pack
from test_v2_4_obs_train import write_observations
from test_v6_1_features import TEST_GRID, TEST_RESOLUTION, torch_digest


COMBO = ("augmentation.d4_prob=0.5", "sampling.replica_mining.k=3",
         "sampling.replica_mining.soft={temperature: 0.05}")
NEIGHBORS = tuple(tuple(j for j in range(4) if j != i) for i in range(4))
SOFT = SoftPartnerTable(NEIGHBORS, ((0.8, 0.75, 0.7),) * 4, 0.05)


def make_pack(root):
    write_pack(root / "pack", trajectories=4)
    pack = Pack(root / "pack")
    write_observations(root / "targets.npz", pack)
    return pack


def capture_artifacts(root, copies_override):
    """Use the same real encoder, plan and checkpoint writer in both source trees."""
    torch.set_num_threads(1)
    pack = Pack(root / "pack")
    artifacts = {}
    for name, overrides, table in (("v6", (), tuple(row[:1] for row in NEIGHBORS)), ("combo", COMBO, SOFT)):
        config = read_config("v6", [
            f"observation.path={root / 'targets.npz'}", "train.batch_size=3", "train.microbatch=3",
            *overrides, *([copies_override] if copies_override else []),
        ])
        seed_everything(config["seed"])
        data = D4Clips(PackedSplit.from_tensor(torch.randn(4, 81, 11, TEST_RESOLUTION, TEST_RESOLUTION)), pack.stats)
        sampler = D4Sampler(4, 3, config["seed"], resolution=TEST_RESOLUTION,
                            d4_prob=config["augmentation"].get("d4_prob", 1))
        rows = {"config": json.dumps(config)}
        with patch.multiple(encoder_module, RESOLUTION=TEST_RESOLUTION, GRID=TEST_GRID):
            trainer = Trainer(config, Encoder(**config["model"]), DEVICE, pack=pack, verify_replay=True)
            for update in (0, 501):
                if update:
                    sampler.replica_partners = table
                plan = sampler.plan(update)
                with torch.no_grad():
                    z = trainer.model.encoder(data.clips(plan.clips))
                    losses = trainer.objective(trainer.model, z, torch.from_numpy(plan.h_idx), update, clips=plan.clips)
                rows[f"plan_{update}"] = sha256(plan.clips.tobytes() + plan.h_idx.tobytes()).hexdigest()
                rows[f"d4_{update}"] = plan.group_counts()
                rows[f"losses_{update}"] = torch_digest(losses)
                trainer.step(data, plan, update, 3)
                checkpoint = root / "latest.pth"
                trainer.save(checkpoint, update=update + 1, run_state={"replica_table": sampler.replica_partners},
                             stats=pack.stats, manifest=pack.identity)
                rows[f"checkpoint_{update}"] = sha256(checkpoint.read_bytes()).hexdigest()
        artifacts[name] = rows
    return artifacts


class CopiesTests(unittest.TestCase):
    def test_config_positive_integer_and_legacy_default(self):
        for variant in ("default", "v6"):
            self.assertEqual(read_config(variant), read_config(variant, ["sampling.copies=1"]))
            self.assertEqual(read_config(variant, ["sampling.copies=3"])["sampling"]["copies"], 3)
        for value in ("0", "-1", "3.0", "true", "'3'", "null", "[]", "{}"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, r"sampling\.copies"):
                read_config("v6", [f"sampling.copies={value}"])

    @unittest.skipUnless(os.environ.get("V63_BASELINE_ROOT"), "requires the 3148926 source tree")
    def test_v6_and_combo_single_copy_match_base_bytes(self):
        tests = Path(__file__).resolve().parent
        base = Path(os.environ["V63_BASELINE_ROOT"]).resolve()
        command = (
            "from pathlib import Path; import json, sys; "
            "from test_v6_3_copies import capture_artifacts; "
            "print(json.dumps(capture_artifacts(Path(sys.argv[1]), sys.argv[2])))"
        )
        with TemporaryDirectory() as temp:
            root = Path(temp)
            make_pack(root)
            artifacts = []
            for source, override in ((base, ""), (tests.parent, ""), (tests.parent, "sampling.copies=1")):
                paths = [str(source), str(tests), *filter(None, [os.environ.get("PYTHONPATH")])]
                output = subprocess.check_output([sys.executable, "-c", command, str(root), override], cwd=source,
                                                 env={**os.environ, "PYTHONPATH": os.pathsep.join(paths)})
                artifacts.append(json.loads(output))
        self.assertEqual(artifacts[0], artifacts[1])
        self.assertEqual(artifacts[0], artifacts[2])

    def test_copy_zero_and_shared_plan_with_soft_replicas(self):
        settings = {"replica_partners": SOFT, "replica_jitter": 3, "min_traj_gap": 7}
        for sampler, options in ((TrajectorySampler, {}), (D4Sampler, {"d4_start": 18, "d4_prob": 0.5})):
            one = sampler(4, 4, 42, **settings, **options)
            three = sampler(4, 4, 42, copies=3, **settings, **options)
            for update in (19, 17, 19):
                single, multi = one.plan(update), three.plan(update)
                blocks = np.split(multi.clips, 3)
                self.assertEqual(blocks[0].tobytes(), single.clips.tobytes())
                np.testing.assert_array_equal(multi.h_idx, single.h_idx)
                for block in blocks:
                    np.testing.assert_array_equal(block[:, :2], single.clips[:, :2])
                for left, right in combinations(blocks, 2):
                    self.assertFalse(np.array_equal(left[:, 2:4], right[:, 2:4]))
                if sampler is D4Sampler:
                    if update < 18:
                        self.assertFalse(multi.clips[:, 4].any())
                    else:
                        for left, right in combinations(blocks, 2):
                            self.assertFalse(np.array_equal(left[:, 4], right[:, 4]))
                np.testing.assert_array_equal(multi.clips, three.plan(update).clips)

    def test_each_copy_gets_its_own_d4_coins(self):
        args = (2048, 2048, 42)
        always = D4Sampler(*args, copies=3).plan(9)
        partial = D4Sampler(*args, copies=3, d4_prob=0.5).plan(9)
        np.testing.assert_array_equal(always.clips[:, :4], partial.clips[:, :4])
        kept_masks = []
        for full, sampled in zip(np.split(always.clips[:, 4], 3), np.split(partial.clips[:, 4], 3), strict=True):
            kept = sampled != 0
            np.testing.assert_array_equal(sampled[kept], full[kept])
            self.assertAlmostEqual(kept.sum() / (full != 0).sum(), 0.5, delta=0.02)
            kept_masks.append(kept)
        for left, right in combinations(kept_masks, 2):
            self.assertAlmostEqual(np.mean(left & right), (0.5 * 7 / 8) ** 2, delta=0.02)

    def test_copy_losses_use_all_pairs_pooled_covariance_and_matching_observations(self):
        with TemporaryDirectory() as temp:
            pack, config, _, sampler, trainer = self.fixture(Path(temp))
            objective = trainer.objective
            one = Trainer(read_config("v6", [item for item in config if item != "sampling.copies=3"]),
                          TinyEncoder(), DEVICE, pack=pack).objective
            for update, table in ((0, None), (501, SOFT)):
                sampler.replica_partners = table
                plan = sampler.plan(update)
                z = torch.randn(len(plan.clips), 4)
                h_idx = torch.from_numpy(plan.h_idx)
                with torch.no_grad():
                    actual = objective(trainer.model, z, h_idx, update, clips=plan.clips)
                    by_copy = [
                        one(trainer.model, copy, h_idx, update, clips=clips)
                        for copy, clips in zip(z.chunk(3), np.split(plan.clips, 3), strict=True)
                    ]
                pooled = z - z.mean(0)
                cost = (pooled.T @ pooled / (len(z) - 1)).square().sum() / z.shape[-1]
                blocks = z.view(3, -1, len(h_idx), z.shape[-1])
                views = [view - view.mean(0) for view in blocks[:, :2].flatten(0, 1)]
                view = torch.stack([(left * right).sum() / (len(h_idx) - 1)
                                    for left, right in combinations(views, 2)]).mean()
                reward = objective.weights_at(update)[0] * view
                torch.testing.assert_close(actual["cost"], cost)
                torch.testing.assert_close(actual["view"], view)
                for key, weight in zip(("traj", "fut", "replica"), objective.weights_at(update)[1:]):
                    if key in actual:
                        expected = torch.stack([copy[key] for copy in by_copy]).mean()
                        torch.testing.assert_close(actual[key], expected)
                        reward = reward + weight * expected
                for key in ("jepa", *objective.observation(trainer.model.heads, z.chunk(3)[0],
                                                          np.split(plan.clips, 3)[0], h_idx)):
                    torch.testing.assert_close(actual[key], torch.stack([copy[key] for copy in by_copy]).mean())
                geometry = cost - 2 * reward / z.shape[-1]
                torch.testing.assert_close(actual["geometry"], geometry)
                torch.testing.assert_close(actual["total"], actual["jepa"] + objective.lambda_at(update) * geometry
                                           + objective.observation.weight_at(update) * actual["observation"])

    def test_microbatch_replay_matches_unbatched_loss_and_gradients(self):
        with TemporaryDirectory() as temp:
            _, _, packed, sampler, trainer = self.fixture(Path(temp))
            plan = sampler.plan(501)
            model = trainer.model
            direct = deepcopy(model)
            z = direct.encoder(packed.clips(plan.clips))
            expected = trainer.objective(direct, z, torch.from_numpy(plan.h_idx), 501, clips=plan.clips)
            expected["total"].backward()
            actual = backward_batch(model, trainer.objective, packed, plan, 7, update=501, verify_replay=True)
            for key in expected:
                torch.testing.assert_close(actual[key], expected[key].item(), rtol=2e-5, atol=2e-7, msg=key)
            for (name, target), param in zip(direct.named_parameters(), model.parameters(), strict=True):
                torch.testing.assert_close(param.grad, target.grad, rtol=2e-5, atol=2e-7, msg=name)

    def test_resume_with_mined_replicas_and_copy_replay_is_exact(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            pack, overrides, _, _, _ = self.fixture(root)
            config = read_config("v6", [
                *overrides, "train.updates=7", "sampling.replica_mining.every=2", "sampling.replica_mining.start=2",
            ])
            checkpoints, logs = [], []
            with (
                patch("physics_jepa.v2_1.run.initialize_wandb", return_value=Mock()),
                patch("physics_jepa.v2_1.run.signal.signal"),
            ):
                for boundaries in ((5,), (3, 5)):
                    out = root / f"output-{len(boundaries)}"
                    out.mkdir()
                    for boundary in boundaries:
                        seed_everything(99)
                        args = SimpleNamespace(pack=pack.root, output=out, stop_after=boundary,
                                               verify_replay=True, profile_attention=False)
                        self.assertEqual(train(args, config, DEVICE, 0, 1, encoder=TinyEncoder()), 0)
                    checkpoints.append(torch.load(out / "latest.pth", weights_only=False))
                    rows = [json.loads(line) for line in (out / "training.jsonl").read_text().splitlines()]
                    logs.append([
                        {key: row[key] for key in ("update", "d4_counts", "clip_blocks", "encoded_clips_total", "total")}
                        for row in rows if row["event"] == "train"
                    ])
            self.assertEqual(logs[0], logs[1])
            self.assertEqual([row["clip_blocks"] for row in logs[0]], [15, 15, 18, 18, 18])
            for key in ("model", "optimizer", "scheduler"):
                torch.testing.assert_close(checkpoints[0][key], checkpoints[1][key], rtol=0, atol=0)
            self.assertEqual(checkpoints[0]["run_state"]["replica_table"], checkpoints[1]["run_state"]["replica_table"])

    @staticmethod
    def fixture(root):
        torch.set_num_threads(1)
        seed_everything(42)
        pack = make_pack(root)
        overrides = [
            *COMBO, f"observation.path={root / 'targets.npz'}", "sampling.copies=3", "model.latent_dim=4",
            "sampling.replica_mining.lda_dims=2", "train.batch_size=3", "train.microbatch=7",
        ]
        config = read_config("v6", overrides)
        packed = D4Clips(PackedSplit(pack, "train", DEVICE), pack.stats)
        sampler = D4Sampler(4, 3, config["seed"], resolution=3, copies=3, d4_prob=0.5, replica_partners=SOFT)
        return pack, overrides, packed, sampler, Trainer(config, TinyEncoder(), DEVICE, pack=pack)
