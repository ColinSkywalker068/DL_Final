from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from physics_jepa.v1 import model as encoder_module
from physics_jepa.v1.model import Encoder, HORIZONS
from physics_jepa.v1.training import seed_everything
from physics_jepa.v2_1.config import read_config
from physics_jepa.v2_1.d4 import D4Clips, D4Sampler
from physics_jepa.v2_1.data import MAX_START, Pack, PackedSplit, TrajectorySampler
from physics_jepa.v2_1.evaluation import evaluate_saved
from physics_jepa.v2_1.run import train
from physics_jepa.v2_1.training import Trainer
from test_v2_1_training import DEVICE, TinyEncoder, write_pack
from test_v2_4_obs_train import write_observations


# The last ConvNeXt stage needs a spatial map wide enough for circular padding of three.
TEST_RESOLUTION = 32
TEST_GRID = TEST_RESOLUTION // 16


def torch_digest(value):
    buffer = BytesIO()
    torch.save(value, buffer)
    return sha256(buffer.getbuffer()).hexdigest()


def capture_baseline_artifacts(root):
    """Exercise the same real encoder and trainer on small synthetic clips in each source tree."""
    torch.set_num_threads(1)
    pack = Pack(root / "pack")
    artifacts = {}
    for variant in ("default", "v6"):
        seed_everything(42)
        frames = PackedSplit.from_tensor(torch.randn(3, 81, 11, TEST_RESOLUTION, TEST_RESOLUTION))
        overrides = ["train.batch_size=3", "train.microbatch=3"]
        if variant == "v6":
            overrides.append(f"observation.path={root / 'targets.npz'}")
            frames = D4Clips(frames, pack.stats)
        config = read_config(variant, overrides)
        sampler_type = D4Sampler if variant == "v6" else TrajectorySampler
        sampler = sampler_type(3, 3, config["seed"], resolution=TEST_RESOLUTION)
        entries = {"config": json.dumps(read_config(variant)), "step_config": json.dumps(config)}
        with patch.multiple(encoder_module, RESOLUTION=TEST_RESOLUTION, GRID=TEST_GRID):
            trainer = Trainer(config, Encoder(**config["model"]), DEVICE, pack=pack, verify_replay=True)
            updates = (0, 500, 750, 1000) if variant == "v6" else (0, 1)
            for update in updates:
                if update == 500:
                    sampler.replica_partners = ((1,), (0,), ())
                plan = sampler.plan(update)
                entries[f"clips_{update}"] = sha256(plan.clips.tobytes()).hexdigest()
                entries[f"horizons_{update}"] = sha256(plan.h_idx.tobytes()).hexdigest()
                with torch.no_grad():
                    z = trainer.model.encoder(frames.clips(plan.clips))
                    loss = trainer.objective(trainer.model, z, torch.from_numpy(plan.h_idx), update, clips=plan.clips)
                entries[f"loss_{update}"] = torch_digest(loss)
                trainer.step(frames, plan, update, 3)
            checkpoint = root / "baseline-check.pth"
            trainer.save(checkpoint, update=updates[-1] + 1, run_state={"replica_table": sampler.replica_partners},
                         stats=pack.stats, manifest=pack.identity)
            with checkpoint.open("rb") as handle:
                entries["checkpoint"] = sha256(handle.read()).hexdigest()
        artifacts[variant] = entries
    return artifacts


class SyntheticObservations:
    def __init__(self, clips):
        self.clips = clips
        self.index = [(f"fixture{i}.h5", 0, 0) for i in range(len(clips))]
        self.physical_params_idx = {name: (i, i + 1) for i, (name, _, _) in enumerate(self.index)}

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        labels = self.physical_params_idx[self.index[index][0]]
        return {"context": self.clips[index], "physical_params": torch.tensor(labels, dtype=torch.float32)}


class V61FeaturesTests(unittest.TestCase):
    def test_opt_in_config(self):
        for variant in ("default", "v6"):
            config = read_config(variant)
            self.assertNotIn("amplitude_view", config["model"])
            self.assertNotIn("early", config.get("sampling", {}))
            self.assertTrue({"d4_start", "d4_prob"}.isdisjoint(config.get("augmentation", {})))
        for overrides, message in (
            (["augmentation.d4_start=0"], "augmentation.group"),
            (["augmentation.d4_prob=0.5"], "augmentation.group"),
            (["augmentation.group=shift", "augmentation.d4_start=1"], "augmentation.group"),
        ):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, message):
                read_config("default", overrides)
        invalid = {
            "augmentation.d4_start": ("-1", "1.0", "true", "null"),
            "augmentation.d4_prob": ("-0.1", "1.1", "true", "'.5'", ".inf", ".nan", "null"),
            "model.amplitude_view": ("null", "[]", "{}", "{eps: 0}", "{eps: -1}", "{eps: true}",
                                     "{eps: .inf}", "{eps: .nan}", "{eps: 1, unknown: true}"),
            "sampling.early": ("null", "[]", "{}", "{prob: 0.5}", "{prob: -0.1, max_start: 4}",
                               "{prob: 1.1, max_start: 4}", "{prob: true, max_start: 4}",
                               "{prob: .nan, max_start: 4}", "{prob: 1, max_start: 0}",
                               "{prob: 1, max_start: 62.0}", "{prob: 1, max_start: 63}",
                               "{prob: 1, max_start: 4, unknown: true}"),
        }
        for key, values in invalid.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    read_config("v6", [f"{key}={value}"])
        for option in ("sampling.min_start=1", f"sampling.min_traj_gap={MAX_START}"):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, r"sampling\.early"):
                read_config("v6", ["sampling.early={prob: 1, max_start: 4}", option])
        config = read_config("v6", ["augmentation.d4_start=0", "augmentation.d4_prob=1",
                                    "model.amplitude_view.eps=0.001", "sampling.early.prob=0",
                                    f"sampling.early.max_start={MAX_START + 1}"])
        self.assertEqual(config["augmentation"], {"group": "d4", "d4_start": 0, "d4_prob": 1})
        self.assertEqual(config["model"]["amplitude_view"], {"eps": 0.001})
        self.assertEqual(config["sampling"]["early"], {"prob": 0, "max_start": MAX_START + 1})

    def test_d4_schedule_probability_and_replica_draws(self):
        size, start, probability = 2048, 17, 0.4
        options = {"replica_partners": tuple(((i + 1) % size,) for i in range(size))}
        legacy = D4Sampler(size, size, 42, **options)
        delayed = D4Sampler(size, size, 42, d4_start=start, **options)
        partial = D4Sampler(size, size, 42, d4_start=start, d4_prob=probability, **options)
        never = D4Sampler(size, size, 42, d4_prob=0, **options)
        self.assertEqual(partial.plan(start - 1).group_counts()["0"], 6 * size)
        self.assertEqual(never.plan(start).group_counts()["0"], 6 * size)
        np.testing.assert_array_equal(delayed.plan(start).clips, legacy.plan(start).clips)
        reference = legacy.plan(start)
        actual = partial.plan(start)
        np.testing.assert_array_equal(actual.h_idx, reference.h_idx)
        np.testing.assert_array_equal(actual.clips[:, :4], reference.clips[:, :4])
        for block, original in zip(actual.clips[:, 4].reshape(6, size), reference.clips[:, 4].reshape(6, size)):
            retained = block != 0
            np.testing.assert_array_equal(block[retained], original[retained])
            self.assertAlmostEqual(retained.sum() / (original != 0).sum(), probability, delta=0.05)
        self.assertAlmostEqual(1 - actual.group_counts()["0"] / len(actual.clips), probability * 7 / 8, delta=0.02)
        np.testing.assert_array_equal(partial.plan(start).clips, actual.clips)
        self.assertFalse(np.array_equal(partial.plan(start + 1).clips[:, 4], actual.clips[:, 4]))

    def test_d4_training_resume_logs_effective_ids(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            write_pack(root / "pack", trajectories=3)
            pack = Pack(root / "pack")
            write_observations(root / "target.npz", pack)
            config = read_config("full-d4-obs", [f"observation.path={root / 'target.npz'}",
                                                 "augmentation.d4_start=2", "augmentation.d4_prob=0.4",
                                                 "model.latent_dim=4", "train.batch_size=3", "train.updates=5",
                                                 "train.microbatch=3"])
            outputs = (root / "continuous", root / "resumed")
            with patch.dict(os.environ, {"WANDB_MODE": "disabled"}), patch("physics_jepa.v2_1.run.signal.signal"):
                for output, boundaries in zip(outputs, ((4,), (2, 4)), strict=True):
                    output.mkdir()
                    for boundary in boundaries:
                        seed_everything(99)
                        args = SimpleNamespace(pack=pack.root, output=output, stop_after=boundary,
                                               verify_replay=True, profile_attention=False)
                        self.assertEqual(train(args, config, DEVICE, 0, 1, encoder=TinyEncoder()), 0)
            prior, resumed = [torch.load(p / "latest.pth", weights_only=False) for p in outputs]
            self.assertEqual(prior["update"], resumed["update"])
            for key in ("model", "optimizer", "scheduler"):
                torch.testing.assert_close(prior[key], resumed[key], rtol=0, atol=0)
            sampler = D4Sampler(3, 3, config["seed"], resolution=3, d4_start=2, d4_prob=0.4)
            for output in outputs:
                rows = [json.loads(line) for line in (output / "training.jsonl").read_text().splitlines()]
                trained = [row for row in rows if row["event"] == "train"]
                self.assertEqual(len(trained), 4)
                for update, row in enumerate(trained):
                    counts = sampler.plan(update).group_counts()
                    self.assertEqual(row["d4_counts"], counts)
                    self.assertAlmostEqual(row["d4_share"], (15 - counts["0"]) / 15)

    def test_early_sampling_mixture_and_relative_offsets(self):
        size, max_start, probability = 12000, 8, 0.6
        early = {"prob": probability, "max_start": max_start}
        legacy = TrajectorySampler(size, size, 42)
        plan = TrajectorySampler(size, size, 42, early=early).plan(5)
        base = legacy.plan(5)
        np.testing.assert_array_equal(plan.h_idx, base.h_idx)
        np.testing.assert_array_equal(plan.clips[:, [0, 2, 3]], base.clips[:, [0, 2, 3]])
        sampled = plan.clips[:size, 1]
        expected_share = probability + (1 - probability) * max_start / (MAX_START + 1)
        self.assertAlmostEqual((sampled < max_start).mean(), expected_share, delta=0.02)
        np.testing.assert_allclose(np.bincount(sampled)[:max_start] / size, expected_share / max_start, atol=0.01)
        zm = TrajectorySampler(size, size, 42, early={**early, "prob": 0}).plan(5)
        np.testing.assert_array_equal(zm.clips, base.clips)
        gapped = D4Sampler(size, size, 42, early={**early, "prob": 1}, min_traj_gap=40).plan(5)
        t, view, s, future, control = gapped.clips[:, 1].reshape(5, size)
        horizons = np.asarray(HORIZONS)[gapped.h_idx]
        self.assertTrue(np.all((0 <= t) & (t < max_start)))
        self.assertTrue(np.all((0 <= s) & (s <= MAX_START)))
        self.assertTrue(np.all(abs(t - s) >= 40))
        np.testing.assert_array_equal(view, t)
        np.testing.assert_array_equal(future, t + horizons)
        np.testing.assert_array_equal(control, s + horizons)

    def test_amplitude_view_patch_input_scale_and_shape(self):
        torch.set_num_threads(1)
        clips = torch.randn(2, 11, 4, TEST_RESOLUTION, TEST_RESOLUTION,
                            generator=torch.Generator().manual_seed(7)) + 0.5
        clips[:, 0] = 3
        eps = 0.001
        captured = []
        with patch.multiple(encoder_module, RESOLUTION=TEST_RESOLUTION, GRID=TEST_GRID), torch.inference_mode():
            encoder = Encoder(amplitude_view={"eps": eps}).eval()
            with encoder.stages[0].register_forward_pre_hook(lambda _, args: captured.append(args[0])):
                self.assertEqual(encoder(clips).shape, (2, 64))
                encoder(3 * clips)
        raw, amp = [value.reshape(2, 4, 22, TEST_RESOLUTION, TEST_RESOLUTION).transpose(1, 2) for value in captured]
        self.assertEqual(raw.shape, (2, 22, 4, TEST_RESOLUTION, TEST_RESOLUTION))
        torch.testing.assert_close(raw[:, :11], clips, rtol=0, atol=0)
        std, mean = torch.std_mean(clips, dim=(2, 3, 4), correction=0, keepdim=True)
        torch.testing.assert_close(raw[:, 11:], (clips - mean) / (std + eps))
        torch.testing.assert_close(amp[:, 11:], (clips - mean) / (std + eps / 3))
        torch.testing.assert_close(raw[:, 11:], amp[:, 11:], rtol=0.001, atol=1e-6)
        self.assertTrue(torch.isfinite(raw).all())

    def test_amplitude_view_checkpoint_replay_and_exports(self):
        torch.set_num_threads(1)
        seed_everything(42)
        config = read_config("smoke", ["model.amplitude_view={eps: 0.001}", "train.workers=0", "train.eval_batch=2"])
        frames = PackedSplit.from_tensor(torch.randn(2, 81, 11, TEST_RESOLUTION, TEST_RESOLUTION))
        rows = TrajectorySampler(2, 2, 42, resolution=TEST_RESOLUTION).plan(0)
        stats = {"channel_mean": torch.zeros(11), "channel_scale": torch.ones(11)}
        with TemporaryDirectory() as temp, patch.multiple(encoder_module, RESOLUTION=TEST_RESOLUTION, GRID=TEST_GRID):
            root = Path(temp)
            trainer = Trainer(config, Encoder(**config["model"]), DEVICE, verify_replay=True)
            trainer.step(frames, rows, 0, 2)
            trainer.save(root / "latest.pth", update=1, run_state={}, stats=stats, manifest="amplitude")
            restored = Trainer(config, Encoder(**config["model"]), DEVICE, verify_replay=True)
            self.assertEqual(restored.load(root / "latest.pth", manifest="amplitude")["update"], 1)
            torch.testing.assert_close(restored.model.state_dict(), trainer.model.state_dict(), rtol=0, atol=0)
            torch.testing.assert_close(restored.optimizer.state_dict(), trainer.optimizer.state_dict(), rtol=0, atol=0)
            clips = frames.clips(rows.clips[:2], shifted=False)
            with torch.inference_mode():
                expected = restored.model.encoder.eval()(clips).numpy()
            checkpoint = root / "best-encoder.pth"
            torch.save({"encoder": trainer.model.encoder.state_dict(), "config": config, "stats": stats}, checkpoint)
            with patch("physics_jepa.v2_1.evaluation.Observations", return_value=SyntheticObservations(clips)), \
                    patch("physics_jepa.v2_1.evaluation.validation_report", return_value={}):
                for final, splits in ((False, ("train", "val")), (True, ("train", "val", "test"))):
                    output = root / f"export-{final}.npz"
                    evaluate_saved(root, checkpoint, DEVICE, output, final=final, rank=0, world_size=1)
                    with np.load(output) as exported:
                        for split in splits:
                            np.testing.assert_allclose(exported[f"X_{split}"], expected, rtol=1e-5, atol=1e-6)

    def test_amplitude_view_v6_parameter_count(self):
        torch.set_num_threads(1)
        counts = []
        with TemporaryDirectory() as temp:
            root = Path(temp)
            write_pack(root / "pack")
            pack = Pack(root / "pack")
            targets = root / "targets.npz"
            write_observations(targets, pack)
            for overrides in ([], ["model.amplitude_view={eps: 0.001}"]):
                config = read_config("v6", [f"observation.path={targets}", *overrides])
                trainer = Trainer(config, Encoder(**config["model"]), DEVICE, pack=pack)
                counts.append(sum(parameter.numel() for parameter in trainer.model.parameters()))
        print(f"V6 parameters={counts[0]:,}, V6.1 amplitude view parameters={counts[1]:,}", flush=True)
        self.assertEqual(counts[1] - counts[0], 11 * 64 * 3 * 3)
        self.assertLess(counts[1], 100_000_000)

    @unittest.skipUnless(os.environ.get("V61_BASELINE_ROOT"), "requires the 28a784f source tree")
    def test_v6_and_default_are_byte_identical_to_28a784f(self):
        baseline = Path(os.environ["V61_BASELINE_ROOT"]).resolve()
        tests = Path(__file__).resolve().parent
        command = ("from pathlib import Path; import json, sys; "
                   "from test_v6_1_features import capture_baseline_artifacts; "
                   "print(json.dumps(capture_baseline_artifacts(Path(sys.argv[1]))))")
        with TemporaryDirectory() as temp:
            root = Path(temp)
            write_pack(root / "pack", trajectories=3)
            write_observations(root / "targets.npz", Pack(root / "pack"))
            results = []
            for source in (baseline, tests.parent):
                paths = [str(source), str(tests)]
                if os.environ.get("PYTHONPATH"):
                    paths.append(os.environ["PYTHONPATH"])
                output = subprocess.check_output([sys.executable, "-c", command, str(root)], cwd=source,
                                                 env={**os.environ, "PYTHONPATH": os.pathsep.join(paths)})
                results.append(json.loads(output))
        self.assertEqual(*results)

