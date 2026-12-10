from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import distributed as dist, multiprocessing as mp

from physics_jepa.v1.training import seed_everything
from physics_jepa.v2_1.config import read_config
from physics_jepa.v2_1.d4 import D4Clips, D4Sampler
from physics_jepa.v2_1.data import Pack, PackedSplit
from physics_jepa.v2_1.objective import Model, Objective
from physics_jepa.v2_1.replicas import SoftPartnerTable
from physics_jepa.v2_1.run import train
from physics_jepa.v2_1.training import Trainer
from test_v2_1_training import DEVICE, TinyEncoder
from test_v6_1_features import torch_digest
from test_v6_3_copies import SOFT, make_pack


FACTOR = "criterion.factor_orth={weight: 0.5}"
ADAPTIVE = "observation.adaptive={overlap: 0.75, ramp: 4}"
START = 0.25


class ConfigTests(unittest.TestCase):
    def test_factor_config(self):
        self.assertEqual(read_config("default", [FACTOR])["criterion"]["factor_orth"], {"weight": 0.5})
        self.assertEqual(read_config("default", ["criterion.factor_orth.weight=0"])["criterion"]["factor_orth"],
                         {"weight": 0})
        for value in ("null", "0.5", "[]", "{}", "{weight: -1}", "{weight: true}",
                      "{weight: .inf}", "{weight: .nan}", "{weight: '0.5'}", "{weight: 1, extra: 2}"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, r"criterion\.factor_orth"):
                read_config("default", [f"criterion.factor_orth={value}"])
        for kind in ("none", "vicreg", "sigreg"):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, r"criterion\.factor_orth"):
                read_config("default", [f"criterion.kind={kind}", FACTOR])

    def test_adaptive_config(self):
        expected = {"overlap": 0.75, "ramp": 4}
        self.assertEqual(read_config("v6_2", [ADAPTIVE])["observation"]["adaptive"], expected)
        self.assertEqual(read_config("v6_3", ["observation.adaptive.overlap=0.75",
                                             "observation.adaptive.ramp=4"])["observation"]["adaptive"], expected)
        for value in ("null", "[]", "{}", "{overlap: 0.75}", "{overlap: -0.1, ramp: 4}",
                      "{overlap: 1.1, ramp: 4}", "{overlap: .nan, ramp: 4}", "{overlap: true, ramp: 4}",
                      "{overlap: 0.75, ramp: 0}", "{overlap: 0.75, ramp: 1.5}", "{overlap: 0.75, ramp: true}"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, r"observation\.adaptive"):
                read_config("v6_2", [f"observation.adaptive={value}"])
        with self.assertRaisesRegex(ValueError, r"observation\.adaptive.*observation\.schedule"):
            read_config("full-obs", [ADAPTIVE])
        schedule = "observation.schedule={start: 0.25, end: 0, hold: 0, ramp: 4, shape: cosine}"
        with self.assertRaisesRegex(ValueError, r"observation\.adaptive.*sampling\.replica_mining"):
            read_config("full-obs", [ADAPTIVE, schedule, "sampling.replica_partners=static.json"])


class FactorOrthTests(unittest.TestCase):
    def setUp(self):
        self.config = {"kind": "identity-readers", "lam": 0.3, "factor_orth": {"weight": 0.5}}
        self.model = Model(TinyEncoder(), 4, self.config["kind"])
        self.midpoint = torch.tensor([[-2., 0., 0., 0.], [0., 0., 0., 0.], [2., 0., 0., 0.]])
        self.same = torch.tensor([[2., 0., 0., 0.]] * 3)
        self.orthogonal = self.same.roll(1, dims=-1)
        self.h_idx = torch.arange(3)

    def blocks(self, within, midpoint=None):
        midpoint = self.midpoint if midpoint is None else midpoint
        a, c = midpoint + within / 2, midpoint - within / 2
        return torch.cat((a, a, c, a, c))

    def loss(self, z, copies=1):
        return Objective(self.config, copies=copies)(self.model, z, self.h_idx, 0)

    def test_subspaces_and_scale(self):
        orthogonal = self.blocks(self.orthogonal, self.midpoint + 11)
        identical = self.blocks(self.same)
        mixed = self.blocks(self.same + self.orthogonal)
        self.assertEqual(self.loss(orthogonal)["factor_overlap"].item(), 0)
        torch.testing.assert_close(self.loss(identical)["factor_overlap"], torch.tensor(1.))
        torch.testing.assert_close(self.loss(mixed)["factor_overlap"], torch.tensor(0.5))
        torch.testing.assert_close(self.loss(mixed * 8)["factor_overlap"], self.loss(mixed)["factor_overlap"])

    def test_fp32_gradient_outside_lambda(self):
        z = self.blocks(self.same + self.orthogonal).bfloat16().requires_grad_()
        losses = self.loss(z)
        self.assertEqual(losses["factor_overlap"].dtype, torch.float32)
        legacy_config = {key: value for key, value in self.config.items() if key != "factor_orth"}
        legacy = Objective(legacy_config)(self.model, z, self.h_idx, 0)
        self.assertNotIn("factor_overlap", legacy)
        torch.testing.assert_close(losses["geometry"], legacy["geometry"], rtol=0, atol=0)
        torch.testing.assert_close(losses["total"], legacy["total"] + 0.5 * losses["factor_overlap"])
        gradient = torch.autograd.grad(losses["total"] - legacy["total"], z)[0]
        self.assertTrue(gradient.isfinite().all())
        self.assertTrue(gradient[:3].abs().sum() > 0)
        self.assertTrue(gradient[6:9].abs().sum() > 0)

    def test_copies_average_separate_covariances(self):
        first = self.blocks(self.orthogonal, self.midpoint + 11)
        second = self.blocks(self.same, self.midpoint - 17) * 8
        combined = self.loss(torch.cat((first, second)), copies=2)
        torch.testing.assert_close(combined["factor_overlap"], torch.tensor(0.5))


def adaptive_worker(rank, address, root, cfg):
    torch.set_num_threads(1)
    stable = SoftPartnerTable(SOFT.neighbors, ((0.2, 0.8, 0.1),) * 4, 0.05)
    changed = SoftPartnerTable(SOFT.neighbors, ((0.8, 0.2, 0.1),) * 4, 0.05)
    threshold = SoftPartnerTable(SOFT.neighbors, changed.similarities[:3] + stable.similarities[3:], 0.05)
    tables = dict(enumerate((stable, stable, changed, threshold, stable, stable), start=1))
    step = Trainer.step

    def mine(*args, seed, **kwargs):
        if rank:
            raise AssertionError("Only rank 0 may mine partners")
        return tables[(seed - cfg["seed"]) // 2]

    def capture(trainer, packed, plan, update, microbatch, **kwargs):
        metrics = step(trainer, packed, plan, update, microbatch, **kwargs)
        history.append(metrics["observation_weight"])
        return metrics

    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=address)
    try:
        with (patch("physics_jepa.v2_1.run.initialize_wandb", return_value=Mock()),
              patch("physics_jepa.v2_1.run.Encoder", TinyEncoder),
              patch("physics_jepa.v2_1.run.mine_partners", side_effect=mine),
              patch.object(Trainer, "step", capture)):
            for name, stops in (("continuous", (13,)), ("resumed", (7, 9, 13))):
                history = []
                for stop in stops:
                    args = SimpleNamespace(pack=root / "pack", output=root / name, stop_after=stop,
                                           verify_replay=True, profile_attention=False)
                    if train(args, cfg, DEVICE, rank, 2) != 0:
                        raise AssertionError("Adaptive observation fixture stopped early")
                    dist.barrier()
                (root / f"{name}-{rank}.json").write_text(json.dumps(history))
    finally:
        dist.destroy_process_group()


class AdaptiveTests(unittest.TestCase):
    def test_top1_overlap_counts_only_matching_partner_ids(self):
        from physics_jepa.v2_1.replicas import top1_partner_overlap

        self.assertIsNone(top1_partner_overlap(None, ((1,), (0,))))
        self.assertEqual(top1_partner_overlap(((1, 2), (), (0, 1)), ((1, 2), (), (1, 0))), 1 / 3)

    def test_first_qualifying_refresh_and_exact_distributed_resume(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            make_pack(root)
            config = read_config("v6_3", [
                ADAPTIVE, FACTOR, f"observation.path={root / 'targets.npz'}",
                "observation.schedule.shape=linear", "model.latent_dim=4", "sampling.replica_mining.lda_dims=2",
                "train.batch_size=3", "train.microbatch=7", "train.updates=15", "train.validation_every=15",
                "sampling.replica_mining.every=2", "sampling.replica_mining.start=5",
            ])
            for name in ("continuous", "resumed"):
                (root / name).mkdir()
            mp.spawn(adaptive_worker, ((root / "gloo").as_uri(), root, config), nprocs=2)
            weights = [START] * 9 + [START * (1 + math.cos(math.pi * step / 4)) / 2 for step in (1, 2, 3, 4)]
            checkpoints = []
            for name in ("continuous", "resumed"):
                for rank in range(2):
                    actual = json.loads((root / f"{name}-{rank}.json").read_text())
                    torch.testing.assert_close(actual, weights, rtol=0, atol=1e-15)
                rows = [json.loads(line) for line in (root / name / "training.jsonl").read_text().splitlines()]
                refreshes = [(row["update"], row["partner_overlap"]) for row in rows if row["event"] == "replica_refresh"]
                self.assertEqual(refreshes, [(2, None), (4, 1.), (6, 0.), (8, 0.75), (10, 0.25), (12, 1.)])
                train_rows = [row for row in rows if row["event"] == "train"]
                self.assertTrue(all(math.isfinite(row["factor_overlap"]) for row in train_rows))
                torch.testing.assert_close([row["observation_weight"] for row in train_rows], weights, rtol=0, atol=1e-15)
                saved = torch.load(root / name / "latest.pth", weights_only=False)
                self.assertEqual(saved["run_state"]["observation_trigger_update"], 8)
                checkpoints.append(saved)
            for key in ("model", "optimizer", "scheduler"):
                torch.testing.assert_close(checkpoints[0][key], checkpoints[1][key], rtol=0, atol=0)
            self.assertEqual(checkpoints[0]["run_state"]["replica_table"], checkpoints[1]["run_state"]["replica_table"])


def capture_v64_defaults(root):
    torch.set_num_threads(1)
    pack = Pack(root / "pack")
    data = D4Clips(PackedSplit(pack, "train", DEVICE), pack.stats)
    result = {}
    for variant in ("v6_2", "v6_3"):
        config = read_config(variant, [f"observation.path={root / 'targets.npz'}", "model.latent_dim=4",
                                      "sampling.replica_mining.lda_dims=2", "train.batch_size=3",
                                      "train.microbatch=7"])
        seed_everything(config["seed"])
        trainer = Trainer(config, TinyEncoder(), DEVICE, pack=pack, verify_replay=True)
        sampler = D4Sampler(4, 3, config["seed"], resolution=3, d4_prob=config["augmentation"]["d4_prob"],
                            copies=config["sampling"].get("copies", 1))
        artifacts = {"config": json.dumps(read_config(variant)), "test_config": json.dumps(config)}
        for update in (0, 501, 1001):
            if update:
                sampler.replica_partners = SOFT
            plan = sampler.plan(update)
            with torch.no_grad():
                z = trainer.model.encoder(data.clips(plan.clips))
                losses = trainer.objective(trainer.model, z, torch.from_numpy(plan.h_idx), update, clips=plan.clips)
            artifacts[f"plan_{update}"] = (plan.clips.tobytes().hex(), plan.h_idx.tobytes().hex())
            artifacts[f"loss_{update}"] = torch_digest(losses)
            metrics = trainer.step(data, plan, update, 7)
            artifacts[f"observation_weight_{update}"] = metrics["observation_weight"]
            path = root / "latest.pth"
            trainer.save(path, update=update + 1, run_state={"replica_table": sampler.replica_partners},
                         stats=pack.stats, manifest=pack.identity)
            artifacts[f"checkpoint_{update}"] = sha256(path.read_bytes()).hexdigest()
        result[variant] = artifacts
    return result


class UnchangedDefaultsTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("V64_BASELINE_ROOT"), "requires the f520ca1 source tree")
    def test_v6_2_and_v6_3_artifacts_match_base_bytes(self):
        tests = Path(__file__).resolve().parent
        baseline = Path(os.environ["V64_BASELINE_ROOT"]).resolve()
        command = (
            "from pathlib import Path; import json, sys; "
            "from test_v6_4_knobs import capture_v64_defaults; "
            "print(json.dumps(capture_v64_defaults(Path(sys.argv[1]))))"
        )
        with TemporaryDirectory() as temp:
            root = Path(temp)
            make_pack(root)
            results = []
            for source in (baseline, tests.parent):
                paths = [str(source), str(tests), *filter(None, [os.environ.get("PYTHONPATH")])]
                output = subprocess.check_output([sys.executable, "-c", command, str(root)], cwd=source,
                                                 env={**os.environ, "PYTHONPATH": os.pathsep.join(paths)})
                results.append(json.loads(output))
        for variant in ("v6_2", "v6_3"):
            with self.subTest(variant=variant):
                self.assertEqual(results[0][variant], results[1][variant])
