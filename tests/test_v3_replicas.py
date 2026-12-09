import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import distributed as dist, multiprocessing as mp

from physics_jepa.v2_1.config import read_config
from physics_jepa.v2_1.d4 import D4Sampler
from physics_jepa.v2_1.data import FRAMES, HORIZONS, MAX_START, TRAJECTORY_FRAMES, Pack, TrajectorySampler
from physics_jepa.v2_1.objective import Model, Objective
from physics_jepa.v2_1.run import train
from test_v2_1_training import DEVICE, TinyEncoder, write_pack


def table_for(pack):
    from physics_jepa.v2_1.replicas import trajectory_id

    ids = [trajectory_id(file, obj) for file, obj in pack.meta["splits"]["train"]["trajectories"]]
    return {"meta": {"pack_identity": pack.identity}, "partners": {ids[0]: [ids[1]], ids[1]: [ids[0]]}}


class ReplicaConfigTests(unittest.TestCase):
    def test_opt_in_resolution(self):
        legacy = read_config("full-d4")
        self.assertNotIn("sampling", legacy)
        self.assertNotIn("weights", legacy["criterion"])
        cfg = read_config("full-d4", ["sampling.replica_partners=/test/partners.json"])
        self.assertEqual(cfg, {**legacy, "sampling": {"replica_partners": "/test/partners.json"}})
        cfg = read_config("full-d4-replica", ["sampling.replica_partners=/test/partners.json",
                                               "sampling.replica_jitter=3"])
        self.assertEqual(cfg["sampling"], {"replica_partners": "/test/partners.json", "replica_jitter": 3})
        self.assertEqual(cfg["criterion"]["weights"], [1 / 3, 0, 1 / 3, 1 / 3])

    def test_config_rejects_invalid_weights_and_sampling(self):
        enabled = ["sampling.replica_partners=/test/partners.json"]
        for overrides in (
            enabled + ["criterion.weights=[1, 1, 1]"],
            enabled + ["criterion.weights=[1, 1, 1, .inf]"],
            ["criterion.weights=[1, 1, 1, 1]"],
        ):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, r"criterion\.weights"):
                read_config("default", overrides)
        for overrides in (
            ["sampling.replica_partners=null"],
            ["sampling.replica_partners=123"],
            ["sampling.replica_jitter=1"],
            enabled + ["sampling.replica_jitter=-1"],
            enabled + ["sampling.replica_jitter=1.5"],
        ):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, r"sampling\.replica"):
                read_config("default", overrides)
        with self.assertRaisesRegex(ValueError, "relational criteria"):
            read_config("sigreg", enabled)
        with self.assertRaisesRegex(ValueError, "sampling.replica_partners"):
            read_config("full-d4-replica")


class ReplicaSamplingTests(unittest.TestCase):
    def test_matched_starts_table_draws_and_legacy_prefix_with_d4(self):
        n, batch, seed = 9, 4, 42
        partners = [((i + 1) % n, (i + 2) % n) for i in range(n)]
        outside_batch, selected = False, set()
        for sampler_type in (TrajectorySampler, D4Sampler):
            settings = {"min_start": 10, "min_traj_gap": 25}
            legacy = sampler_type(n, batch, seed, **settings)
            replicas = sampler_type(n, batch, seed, replica_partners=partners, **settings)
            for update in range(12):
                base, plan = legacy.plan(update), replicas.plan(update)
                self.assertEqual(plan.clips.shape, (6 * batch, base.clips.shape[1]))
                self.assertEqual(plan.clips[:5 * batch].tobytes(), base.clips.tobytes())
                self.assertEqual(plan.h_idx.tobytes(), base.h_idx.tobytes())
                self.assertEqual(plan.clips.tobytes(), replicas.plan(update).clips.tobytes())
                anchor, replica = plan.clips[:batch], plan.clips[-batch:]
                np.testing.assert_array_equal(anchor[:, 1], replica[:, 1])
                for i, j in zip(anchor[:, 0], replica[:, 0], strict=True):
                    self.assertNotEqual(i, j)
                    self.assertIn(j, partners[i])
                    outside_batch |= j not in anchor[:, 0]
                    selected.add(partners[i].index(j))
                if sampler_type is D4Sampler:
                    self.assertEqual(sum(plan.group_counts().values()), 6 * batch)
                    self.assertTrue(np.all((0 <= replica[:, 4]) & (replica[:, 4] < 8)))
        self.assertTrue(outside_batch)
        self.assertEqual(selected, {0, 1})

    def test_empty_partner_uses_other_context_with_fresh_augmentations(self):
        for sampler_type in (TrajectorySampler, D4Sampler):
            settings = dict(min_traj_gap=25)
            legacy = sampler_type(3, 3, 42, **settings)
            strict = sampler_type(3, 3, 42, replica_partners=((1,), (0,), ()), **settings)
            jittered = sampler_type(3, 3, 42, replica_partners=((1,), (0,), ()), replica_jitter=4, **settings)
            aug_matches = []
            for update in range(12):
                plan = strict.plan(update)
                np.testing.assert_array_equal(plan.clips[:15], legacy.plan(update).clips)
                anchors, context, replicas = plan.clips[:3], plan.clips[6:9], plan.clips[-3:]
                own = anchors[:, 0] == 2
                np.testing.assert_array_equal(replicas[own, :2], context[own, :2])
                np.testing.assert_array_equal(jittered.plan(update).clips[-3:][own, :2], context[own, :2])
                np.testing.assert_array_equal(replicas[~own, 0], 1 - anchors[~own, 0])
                np.testing.assert_array_equal(replicas[~own, 1], anchors[~own, 1])
                aug_matches.append(replicas[own, 2:] == context[own, 2:])
            self.assertFalse(np.concatenate(aug_matches).all(axis=0).any())

    def test_jitter_clips_to_valid_clip_bounds(self):
        partners = [(1,), (0,)]
        for jitter in (4, TRAJECTORY_FRAMES):
            sampler = TrajectorySampler(2, 2, 42, replica_partners=partners, replica_jitter=jitter)
            anchors, replicas = zip(*[(plan.clips[:2, 1], plan.clips[-2:, 1])
                                      for plan in (sampler.plan(i) for i in range(64))])
            a, r = np.concatenate(anchors), np.concatenate(replicas)
            self.assertTrue(np.all(np.abs(a - r) <= jitter))
            self.assertTrue(np.any(a != r))
            self.assertGreaterEqual(r.min(), 0)
            self.assertLessEqual(r.max(), TRAJECTORY_FRAMES - FRAMES)
            if jitter == TRAJECTORY_FRAMES:
                self.assertEqual(r.min(), 0)
                self.assertEqual(r.max(), TRAJECTORY_FRAMES - FRAMES)
            self.assertLessEqual(a.max(), MAX_START)

    def test_table_requires_full_train_coverage_and_valid_nonself_edges(self):
        from physics_jepa.v2_1.replicas import load_replica_partners

        with TemporaryDirectory() as temp:
            root = Path(temp)
            write_pack(root / "pack")
            pack = Pack(root / "pack")
            table = table_for(pack)
            a, b = table["partners"]
            path = root / "partners.json"
            for reason, partners in (
                ("missing", {a: [b]}),
                ("unknown", {**table["partners"], "alien": [a]}),
                ("unknown", {a: ["alien"], b: [a]}),
                ("self", {a: [a], b: [a]}),
                ("non-empty", {a: [], b: [a]}),
                ("distinct", {a: [b, b], b: [a]}),
            ):
                with self.subTest(reason=reason, partners=partners):
                    path.write_text(json.dumps({**table, "partners": partners}))
                    with self.assertRaisesRegex(ValueError, reason):
                        load_replica_partners(path, pack)
            path.write_text(json.dumps({**table, "meta": {"pack_identity": "wrong"}}))
            with self.assertRaisesRegex(ValueError, "pack identity"):
                load_replica_partners(path, pack)
            path.write_text(json.dumps(table))
            indices, checksum = load_replica_partners(path, pack)
            self.assertEqual(indices, ((1,), (0,)))
            self.assertEqual(len(checksum), 64)


class ReplicaObjectiveTests(unittest.TestCase):
    def test_geometry_and_default_weights_with_unchanged_jepa(self):
        torch.manual_seed(8)
        batch, d = 6, 4
        z = torch.randn(6 * batch, d, requires_grad=True)
        horizons = torch.arange(batch) % len(HORIZONS)
        cfg = read_config("default")["criterion"]
        model = Model(torch.nn.Identity(), d, "full")
        original = Objective(cfg)(model, z[:5 * batch], horizons, 0)
        default = Objective(cfg, replicas=True)(model, z, horizons, 0)
        actual = Objective({**cfg, "weights": [1 / 3, 0, 1 / 3, 1 / 3]}, replicas=True)(
            model, z, horizons, 0,
        )
        a, _, _, _, _, r = z.split(batch)
        trace = ((a - a.mean(0)) * (r - r.mean(0))).sum() / (batch - 1)
        cost = z.T.cov().square().sum() / d
        torch.testing.assert_close(default["replica"], trace)
        torch.testing.assert_close(default["cost"], cost)
        torch.testing.assert_close(default["geometry"], cost - (original["view"] + original["traj"]
                                    + original["fut"] + trace) / (2 * d))
        torch.testing.assert_close(actual["geometry"], cost - 2 * (original["view"] + original["fut"]
                                    + trace) / (3 * d))
        for key in ("jepa", "view", "traj", "fut"):
            torch.testing.assert_close(actual[key], original[key], atol=0, rtol=0)
        actual["total"].backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(torch.count_nonzero(z.grad[-batch:]).item(), 0)
        self.assertNotIn("replica", original)
        with self.assertRaisesRegex(ValueError, "5 clip blocks"):
            Objective(cfg)(model, z, horizons, 0)
        with self.assertRaisesRegex(ValueError, "6 clip blocks"):
            Objective(cfg, replicas=True)(model, z[:5 * batch], horizons, 0)

    def test_d4_training_microbatches_and_resume_with_table_validation(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as temp, patch.dict("os.environ", {"WANDB_MODE": "disabled"}), \
                patch("physics_jepa.v2_1.run.signal.signal"):
            root = Path(temp)
            write_pack(root / "pack")
            table = table_for(Pack(root / "pack"))
            path, output = root / "partners.json", root / "output"
            path.write_text(json.dumps(table))
            output.mkdir()
            cfg = read_config("smoke", [
                "model.latent_dim=4", "train.batch_size=2", "train.updates=2", "train.panel=false", "train.validation_every=2",
                "train.microbatch=5", "augmentation.group=d4", "sampling.min_start=10",
                "sampling.min_traj_gap=25", f"sampling.replica_partners={path}",
            ])
            args = SimpleNamespace(pack=root / "pack", output=output, stop_after=1, verify_replay=True,
                                   profile_attention=False)
            self.assertEqual(train(args, cfg, DEVICE, 0, 1, encoder=TinyEncoder()), 0)
            args.stop_after = None
            path.write_text(json.dumps(table) + "\n")
            with self.assertRaisesRegex(ValueError, "Replica partner table.*resume"):
                train(args, cfg, DEVICE, 0, 1, encoder=TinyEncoder())
            path.write_text(json.dumps(table))
            self.assertEqual(train(args, cfg, DEVICE, 0, 1, encoder=TinyEncoder()), 0)
            rows = [json.loads(line) for line in (output / "training.jsonl").read_text().splitlines()]
            updates = [row for row in rows if row["event"] == "train"]
            self.assertEqual([row["encoded_clips_total"] for row in updates], [12, 24])
            for row in updates:
                self.assertTrue(np.isfinite(row["replica"]))
                self.assertEqual(sum(row["d4_counts"].values()), 12)
                self.assertGreaterEqual(row["mean_traj_gap"], 25)
            validation, = [row for row in rows if row["event"] == "validation"]
            self.assertEqual(validation["windows"], {"train": 148, "val": 148})


class ReplicaMiningTests(unittest.TestCase):
    def test_cli_writes_train_only_label_independent_tables(self):
        from physics_jepa.v2_1.replicas import trajectory_id

        script = Path(__file__).resolve().parents[1] / "scripts/active_matter/mine_replicas.py"
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "eval").mkdir()
            (root / "run.json").write_text(json.dumps({"pack_identity": "fixture"}))
            files = ["shard:label-parameter-A"] * 2 + ["shard:label-parameter-B"] * 2
            samples = [f"{file}:{i}:{t}" for i, file in enumerate(files) for t in (0, 20, 21)]
            features = np.array([[-10, -9], [1, 2], [1, 2], [-10, -9], [2, 2], [2, 2],
                                 [10, 9], [-1, -2], [-1, -2], [10, 9], [-2, -2], [-2, -2]])
            labels = np.repeat([[1, 4], [1, 4], [2, 6], [2, 6]], 3, axis=0)
            archive = root / "eval/development.npz"
            ids = [trajectory_id(file, i) for i, file in enumerate(files)]
            expected = {ids[i]: [ids[i ^ 1]] for i in range(4)}
            mined, control = root / "mined.json", root / "control.json"

            def run(output, *flags):
                result = subprocess.run([sys.executable, str(script), str(root), "--out", str(output),
                                         "--k", "1", *flags], text=True, capture_output=True, check=True)
                return json.loads(output.read_text()), result.stdout

            np.savez(archive, X_train=features, y_train=labels, ids_train=samples,
                     X_val=np.array([None], dtype=object))
            table, stdout = run(mined)
            self.assertEqual(table["partners"], expected)
            self.assertEqual(table["meta"]["pack_identity"], "fixture")
            self.assertIn("same_group_rate=1.000000", stdout)
            self.assertNotIn("label-parameter", mined.read_text())
            self.assertNotIn("same_group_rate", mined.read_text())
            lda_flags = ("--descriptor", "lda", "--lda-dims", "2")
            lda, lda_stdout = run(mined, *lda_flags)
            self.assertEqual(lda["partners"], expected)
            self.assertEqual(lda["meta"]["descriptor"], "lda")
            self.assertEqual(lda["meta"]["lda_dims"], 2)
            self.assertIn("same_group_rate=1.000000", lda_stdout)
            random, _ = run(control, "--shuffle-control", "--seed", "3")
            self.assertEqual(random["partners"], run(control, "--shuffle-control", "--seed", "3")[0]["partners"])
            self.assertEqual(set(random["partners"]), set(expected))
            for key, (other,) in random["partners"].items():
                self.assertIn(other, expected)
                self.assertNotEqual(key, other)
            np.savez(archive, X_train=features, y_train=labels[::-1], ids_train=samples)
            self.assertEqual(run(mined)[0]["partners"], expected)
            self.assertEqual(run(mined, *lda_flags)[0]["partners"], expected)

    def test_lda_recovers_partners_when_within_trajectory_noise_dominates(self):
        from physics_jepa.v2_1.replicas import mine_partners

        # Motion is shared across the two coordinates. The stable group signal
        # lives in their small difference and is hidden by nuisance offsets.
        ids = np.repeat(np.arange(6), 4)
        offsets = np.repeat([-30, 30, -20, 20, -10, 10], 4)
        groups = np.repeat([-1., 0., 1.], 8)
        common = offsets + np.tile([-100, -100, 100, 100], 6)
        difference = groups + np.tile([-.01, .01, -.01, .01], 6)
        features = np.column_stack((common, common + difference))
        starts = np.tile([20, 21, 22, 23], 6)
        settings = dict(k=1, min_start=20, metric="euclidean", mutual=False, control=False, seed=42)
        expected = tuple((i ^ 1,) for i in range(6))
        mean = mine_partners(ids, starts, features, **settings)
        self.assertTrue(all(actual != target for actual, target in zip(mean, expected, strict=True)))
        self.assertEqual(mine_partners(ids, starts, features, descriptor="lda", lda_dims=1, **settings), expected)

    def test_lda_projection_matches_prototype(self):
        from sklearn.preprocessing import StandardScaler

        from physics_jepa.v2_1.replicas import trajectory_descriptors

        rng = np.random.default_rng(52)
        lengths = np.arange(7, 16)
        ids = np.repeat(np.arange(len(lengths)), lengths)
        starts = np.concatenate([np.arange(length) for length in lengths])
        eligible = starts >= 3
        features = rng.normal(size=(len(ids), 5)) + rng.normal(size=(len(lengths), 5))[ids]
        features[~eligible] *= 3
        z = StandardScaler().fit_transform(features)[eligible]
        codes = ids[eligible]
        counts = np.bincount(codes)
        means = np.stack([z[codes == i].mean(0) for i in range(len(counts))])
        within = sum(np.cov((z[codes == i] - means[i]).T, bias=True) * count
                     for i, count in enumerate(counts)) / len(z)
        between = np.cov(means.T, bias=True)
        actual = trajectory_descriptors(features, ids, eligible, counts, lda_dims=3)
        self.assertEqual(actual.dtype, np.float64)
        self.assertEqual(actual.shape, (len(counts), 3))
        # Compare Gram matrices to account for eigenvector signs. The original
        # prototype adds a ridge even when the eigenvalue floor is inactive.
        actual_gram = actual @ actual.T
        for ridge in (0., 1e-6):
            values, vectors = np.linalg.eigh(within + ridge * np.eye(len(within)))
            self.assertGreater(values[0], values[-1] * 1e-6)
            whiten = vectors @ np.diag(values ** -0.5) @ vectors.T
            _, directions = np.linalg.eigh(whiten @ between @ whiten)
            expected = means @ whiten @ directions[:, ::-1][:, :3]
            expected_gram = expected @ expected.T
            if ridge:
                relative_error = np.linalg.norm(actual_gram - expected_gram) / np.linalg.norm(expected_gram)
                self.assertLess(relative_error, 1e-4)
            else:
                np.testing.assert_allclose(actual_gram, expected_gram, rtol=1e-12, atol=1e-12)


class OnlineReplicaTests(unittest.TestCase):
    def test_config_and_weight_schedule(self):
        defaults = {"every": 250, "k": 3, "min_start": 20, "metric": "cosine",
                    "mutual": False, "fallback": "top1", "start": 500, "ramp": 500, "control": False}
        for variant, end, mining_overrides in (
            ("replace", [1 / 3, 0, 1 / 3, 1 / 3], {}),
            ("add", [1 / 4] * 4, {}),
            ("control", [1 / 3, 0, 1 / 3, 1 / 3], {"control": True}),
            ("half", [2 / 7, 1 / 7, 2 / 7, 2 / 7], {}),
            ("strict", [1 / 3, 0, 1 / 3, 1 / 3], {"k": 1, "mutual": True, "fallback": "own"}),
        ):
            cfg = read_config(f"full-d4-v3{variant}")
            self.assertEqual(cfg["augmentation"]["group"], "d4")
            self.assertEqual(cfg["sampling"]["replica_mining"], {**defaults, **mining_overrides})
            initial = [1 / 3, 1 / 3, 1 / 3, 0]
            self.assertEqual(cfg["criterion"]["weights"], initial)
            self.assertEqual(cfg["criterion"]["weights_end"], end)
            objective = Objective(cfg["criterion"], mining=defaults)
            for update, expected in ((0, initial), (500, initial), (750, np.mean([initial, end], axis=0)),
                                     (1000, end), (2000, end)):
                np.testing.assert_allclose(objective.weights_at(update), expected, rtol=0, atol=1e-15)

        for override in (
            "sampling.replica_mining.every=0", "sampling.replica_mining.k=-1",
            "sampling.replica_mining.start=-1", "sampling.replica_mining.ramp=0",
            "sampling.replica_mining.min_start=100", "sampling.replica_mining.metric=l1",
            "sampling.replica_mining.mutual='yes'", "sampling.replica_mining.control=1",
            "sampling.replica_mining.fallback=nearest",
            "sampling.replica_partners=/test/partners.json", "criterion.weights=[1,1,1]",
            "criterion.weights_end=[0,0,0,0]", "criterion.weights_end=[1,1,1,-1]",
            "criterion.weights_end=[1,1,1]", "criterion.weights_end=[1,1,.inf,0]",
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                read_config("full-d4-v3replace", [override])
        with self.assertRaisesRegex(ValueError, "weights_end"):
            read_config("full-d4", ["criterion.weights_end=[1,1,1,0]"])

    def test_lda_config_defaults_and_validation(self):
        variant = "full-d4-v3replace"
        prefix = "sampling.replica_mining"
        self.assertEqual(read_config(variant, [f"{prefix}.descriptor=mean"]), read_config(variant))
        lda = f"{prefix}.descriptor=lda"
        mining = read_config(variant, [lda])["sampling"]["replica_mining"]
        self.assertEqual((mining["descriptor"], mining["lda_dims"]), ("lda", 8))
        mining = read_config(variant, [lda, f"{prefix}.lda_dims=1", "model.latent_dim=1"])["sampling"]["replica_mining"]
        self.assertEqual(mining["lda_dims"], 1)
        with self.assertRaisesRegex(ValueError, r"replica_mining\.descriptor"):
            read_config(variant, [f"{prefix}.descriptor=pca"])
        for overrides in ([f"{prefix}.lda_dims=8"], [lda, "model.latent_dim=7"],
                          *([lda, f"{prefix}.lda_dims={value}"] for value in (0, -1, 1.5, "true", "null", 65))):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, r"replica_mining\.lda_dims"):
                read_config(variant, overrides)

    def test_lambda_schedule_composes_with_online_replica_weights(self):
        unscheduled = online_smoke_config(variant="strict")
        scheduled = online_smoke_config(
            "criterion.lam_schedule={start: 1.0, end: 0.5, hold: 1, ramp: 4, shape: linear}",
            variant="strict",
        )
        mining = unscheduled["sampling"]["replica_mining"]
        self.assertEqual(scheduled["sampling"]["replica_mining"], mining)
        plain = Objective(unscheduled["criterion"], mining=mining)
        objective = Objective(scheduled["criterion"], mining=mining)
        model = Model(torch.nn.Identity(), 4, "full")
        h_idx = torch.arange(6) % 3
        z = torch.randn(5 * len(h_idx), 4, generator=torch.Generator().manual_seed(42))
        with_replicas = torch.cat((z, z[:len(h_idx)]))
        initial = [1 / 3, 1 / 3, 1 / 3, 0.]
        halfway = [1 / 3, 1 / 6, 1 / 3, 1 / 6]
        final = [1 / 3, 0., 1 / 3, 1 / 3]

        for update, lam, weights in (
            (0, 1., initial), (1, 1., initial), (2, 0.875, initial), (3, 0.75, halfway),
            (4, 0.625, final), (5, 0.5, final), (6, 0.5, final),
        ):
            with self.subTest(update=update):
                self.assertEqual(objective.lambda_at(update), lam)
                self.assertEqual(objective.weights_at(update), weights)
                embeddings = with_replicas if update >= mining["start"] else z
                reference = plain(model, embeddings, h_idx, update)
                actual = objective(model, embeddings, h_idx, update)
                if update >= mining["start"]:
                    self.assertGreater(actual["replica"].item(), 0.)
                torch.testing.assert_close(actual["geometry"], reference["geometry"], rtol=0, atol=0)
                weighted = lam * reference["geometry"]
                torch.testing.assert_close(actual["weighted_geometry"], weighted, rtol=0, atol=0)
                torch.testing.assert_close(actual["total"], reference["jepa"] + weighted, rtol=0, atol=0)

    def test_top_k_mutual_fallback_and_shuffled_degree(self):
        from physics_jepa.v2_1.replicas import mine_partners

        ids = np.repeat(np.arange(5), 2)
        starts = np.tile([0, 20], 5)
        embeddings = np.column_stack((np.ravel([[900, n] for n in (0, 1, 3, 9, 20)]), np.ones(10)))
        settings = dict(k=2, min_start=20, metric="euclidean", mutual=False, control=False, seed=44)
        self.assertEqual(mine_partners(ids, starts, embeddings, **settings),
                         ((1, 2), (0, 2), (1, 0), (2, 1), (3, 2)))
        mutual = {**settings, "mutual": True}
        nearest = ((1, 2), (0, 2), (1, 0), (2,), (3,))
        self.assertEqual(mine_partners(ids, starts, embeddings, **mutual), nearest)
        shuffled = {**mutual, "control": True}
        control = mine_partners(ids, starts, embeddings, **shuffled)
        self.assertEqual(control, mine_partners(ids, starts, embeddings, **shuffled))
        self.assertNotEqual(control, mine_partners(ids, starts, embeddings, **{**shuffled, "seed": 46}))
        for i, neighbors in enumerate(control):
            self.assertEqual(len(set(neighbors)), len(nearest[i]))
            self.assertNotIn(i, neighbors)

        directions = np.array([[-3, 0], [-2, 0], [0, 3], [0, 2], [1, -2], [1, -3]])
        result = mine_partners(np.arange(6), np.full(6, 20), directions,
                               **{**settings, "metric": "cosine", "k": 1})
        self.assertEqual(result, ((1,), (0,), (3,), (2,), (5,), (4,)))

    def test_mutual_one_neighbor_leaves_unmatched_trajectory_empty(self):
        from physics_jepa.v2_1.replicas import mine_partners

        ids, starts = np.arange(3), np.full(3, 20)
        features = np.array([[0, 0], [1, 0], [10, 10]])
        settings = dict(k=1, min_start=20, metric="cosine", mutual=True, control=False, seed=44)
        self.assertEqual(mine_partners(ids, starts, features, fallback="own", **settings), ((1,), (0,), ()))
        self.assertEqual(mine_partners(ids, starts, features, fallback="top1", **settings), ((1,), (0,), (1,)))
        self.assertEqual(mine_partners(ids, starts, features, **settings), ((1,), (0,), (1,)))

    def test_broadcast_and_single_rank_fallback(self):
        from physics_jepa.v2_1.replicas import broadcast_partners

        partners = ((1,), (0,), ())

        def receive(payload, src):
            self.assertEqual(src, 0)
            self.assertEqual(payload, [None])
            payload[0] = partners

        with patch("physics_jepa.v2_1.replicas.dist.broadcast_object_list", side_effect=receive) as broadcast:
            self.assertEqual(broadcast_partners(partners, 1), partners)
            broadcast.assert_not_called()
            self.assertEqual(broadcast_partners(None, 2), partners)
            broadcast.assert_called_once()

    def test_online_smoke_and_exact_resume(self):
        self.check_online_smoke_and_exact_resume("replace", 2)

    def test_strict_smoke_and_exact_resume_with_empty_partners(self):
        self.check_online_smoke_and_exact_resume("strict", 3)

    def check_online_smoke_and_exact_resume(self, variant, trajectories):
        from physics_jepa.v2_1.replicas import mine_partners, train_trajectory_ids

        torch.set_num_threads(1)
        cfg = online_smoke_config(variant=variant)
        with TemporaryDirectory() as temp, patch.dict("os.environ", {"WANDB_MODE": "disabled"}), \
                patch("physics_jepa.v2_1.run.signal.signal"), patch("physics_jepa.v2_1.run.Encoder", TinyEncoder):
            root = Path(temp)
            pack = root / "pack"
            write_pack(pack, trajectories=trajectories)
            train_pack = Pack(pack)
            opaque_ids = train_trajectory_ids(train_pack)
            expected_windows = train_pack.meta["splits"]["train"]["ids"]
            windows = np.array([(int(obj), int(start)) for _, obj, start in
                                (window.rsplit(":", 2) for window in expected_windows)])
            # The dedicated refreshes must work with no access to any probe label file.
            args = SimpleNamespace(pack=pack, output=root / "continuous", stop_after=5,
                                   verify_replay=True, profile_attention=False)
            args.output.mkdir()
            initial_plans = []
            plan = D4Sampler.plan

            def capture(plans):
                def record_plan(sampler, update):
                    result = plan(sampler, update)
                    plans.append((update, result.clips.copy(), result.h_idx.copy()))
                    return result
                return record_plan

            def check_inputs(trajectory_ids, starts, embeddings, **settings):
                np.testing.assert_array_equal(trajectory_ids, windows[:, 0])
                np.testing.assert_array_equal(starts, windows[:, 1])
                self.assertEqual(tuple(embeddings.shape), (len(windows), 4))
                self.assertFalse(embeddings.requires_grad)
                return mine_partners(trajectory_ids, starts, embeddings, **settings)

            with patch.object(Pack, "labels", side_effect=AssertionError("Mining read probe labels")), \
                    patch("physics_jepa.v2_1.run.mine_partners", side_effect=check_inputs) as miner, \
                    patch.object(D4Sampler, "plan", capture(initial_plans)):
                self.assertEqual(train(args, cfg, DEVICE, 0, 1), 0)
                self.assertEqual(miner.call_count, 2)
            continuous = torch.load(args.output / "latest.pth", weights_only=False)
            rows = [json.loads(line) for line in (args.output / "training.jsonl").read_text().splitlines()]
            self.assertEqual([row["clips"] for row in rows if row["event"] == "train"], [10, 10, 12, 12, 12])
            refreshes = [row for row in rows if row["event"] == "replica_refresh"]
            self.assertEqual([row["update"] for row in refreshes], [2, 4])
            self.assertEqual([row["descriptor"] for row in refreshes], ["mean", "mean"])
            self.assertEqual([row["pairs"] for row in refreshes], [2, 2])
            self.assertEqual([row["coverage"] for row in refreshes], [2 / trajectories] * 2)
            self.assertIsNone(refreshes[0]["mean_partner_overlap"])
            self.assertLessEqual(refreshes[1]["mean_partner_overlap"], 2 / trajectories)
            tables = {}
            for update in (2, 4):
                snapshot = json.loads((args.output / "replicas" / f"partners_u{update}.json").read_text())
                self.assertEqual(set(snapshot["partners"]), set(opaque_ids))
                tables[update] = tuple(tuple(opaque_ids.index(other) for other in snapshot["partners"][source])
                                       for source in opaque_ids)
                self.assertEqual(sorted(map(len, tables[update])), [0] * (trajectories - 2) + [1, 1])

            args.output, args.stop_after = root / "resume", 3
            args.output.mkdir()
            self.assertEqual(train(args, cfg, DEVICE, 0, 1), 0)
            latest = args.output / "latest.pth"
            checkpoint = torch.load(latest, weights_only=False)
            saved = checkpoint["run_state"]
            self.assertEqual(saved["replica_table"], tables[2])
            self.assertEqual(saved["replica_table_update"], 2)
            if variant == "replace":
                # Round 1 checkpoints record the settings before fallback was configurable.
                del checkpoint["config"]["sampling"]["replica_mining"]["fallback"]
                torch.save(checkpoint, latest)
            # The resume path must read the checkpoint rather than the JSON artifact.
            (args.output / "replicas" / "partners_u2.json").rename(args.output / "archived-partners.json")
            args.stop_after = 5
            restored_plans = []
            with patch.object(D4Sampler, "plan", capture(restored_plans)):
                self.assertEqual(train(args, cfg, DEVICE, 0, 1), 0)
            self.assertEqual(len(restored_plans), 2)
            for (u, clips, horizons), (expected_u, expected_clips, expected_horizons) in zip(
                    restored_plans, initial_plans[3:], strict=True):
                self.assertEqual(u, expected_u)
                np.testing.assert_array_equal(clips, expected_clips)
                np.testing.assert_array_equal(horizons, expected_horizons)
            resumed = torch.load(args.output / "latest.pth", weights_only=False)
            for key in ("model", "optimizer", "scheduler"):
                torch.testing.assert_close(resumed[key], continuous[key], atol=0, rtol=0)

    def test_lda_broadcast_and_resume_are_exact_on_two_gloo_ranks(self):
        cfg = online_smoke_config("sampling.replica_mining.descriptor=lda", "sampling.replica_mining.lda_dims=2",
                                  variant="strict")
        with TemporaryDirectory() as temp:
            root = Path(temp)
            write_pack(root / "pack", trajectories=4)
            for name in ("continuous", "resumed"):
                (root / name).mkdir()
            mp.spawn(lda_resume_worker, ((root / "gloo").as_uri(), root, cfg), nprocs=2)
            plans = [torch.load(root / f"{name}-{rank}.pth", weights_only=True)
                     for name in ("continuous", "resumed") for rank in range(2)]
            self.assertEqual(len(plans[0]), 5)
            self.assertIsNone(plans[0][1][1])
            self.assertTrue(any(plans[0][2][1]))
            self.assertEqual(plans[1:], [plans[0]] * 3)
            continuous, resumed = (root / name for name in ("continuous", "resumed"))
            for update in (2, 4):
                table = Path("replicas") / f"partners_u{update}.json"
                self.assertEqual((continuous / table).read_bytes(), (resumed / table).read_bytes())
            log = (resumed / "training.jsonl").read_text().splitlines()
            refreshes = [row for row in map(json.loads, log) if row["event"] == "replica_refresh"]
            self.assertEqual([(row["update"], row["descriptor"], row["broadcast"]) for row in refreshes],
                             [(2, "lda", True), (4, "lda", True)])
            checkpoints = [torch.load(path / "latest.pth", weights_only=False) for path in (continuous, resumed)]
            for key in ("model", "optimizer", "scheduler"):
                torch.testing.assert_close(checkpoints[0][key], checkpoints[1][key], atol=0, rtol=0)

    def test_validation_encodings_are_reused(self):
        from physics_jepa.v2_1.evaluation import encode_packed_windows

        torch.set_num_threads(1)
        cfg = online_smoke_config("train.validation_every=2")
        with TemporaryDirectory() as temp, patch.dict("os.environ", {"WANDB_MODE": "disabled"}), \
                patch("physics_jepa.v2_1.run.signal.signal"), \
                patch("physics_jepa.v2_1.evaluation.encode_packed_windows", wraps=encode_packed_windows) as validation, \
                patch("physics_jepa.v2_1.run.encode_packed_windows", side_effect=AssertionError("Duplicate pass")):
            root = Path(temp)
            write_pack(root / "pack")
            output = root / "run"
            output.mkdir()
            args = SimpleNamespace(pack=root / "pack", output=output, stop_after=3,
                                   verify_replay=True, profile_attention=False)
            self.assertEqual(train(args, cfg, DEVICE, 0, 1, encoder=TinyEncoder()), 0)
            self.assertEqual(validation.call_count, 2)  # Train and valid, each encoded once.
            self.assertTrue((output / "replicas" / "partners_u2.json").is_file())


def online_smoke_config(*overrides, variant="replace"):
    return read_config(f"full-d4-v3{variant}", [
        "model.latent_dim=4", "train.batch_size=2", "train.updates=6", "train.microbatch=3",
        "train.panel=false", "train.validation_every=6", "train.eval_batch=16",
        "sampling.replica_mining.every=2", "sampling.replica_mining.start=2", "sampling.replica_mining.ramp=2",
        *overrides,
    ])


def lda_resume_worker(rank, address, root, cfg):
    torch.set_num_threads(1)
    plan = D4Sampler.plan

    def capture(sampler, update):
        result = plan(sampler, update)
        plans.append((update, sampler.replica_partners, result.clips.tobytes(), result.h_idx.tobytes()))
        return result

    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=address)
    try:
        with patch.dict("os.environ", {"WANDB_MODE": "disabled"}), patch.object(D4Sampler, "plan", capture), \
                patch("physics_jepa.v2_1.run.Encoder", TinyEncoder), \
                patch.object(Pack, "labels", side_effect=AssertionError("Mining read probe labels")):
            for name, stops in (("continuous", (5,)), ("resumed", (3, 5))):
                plans = []
                for stop in stops:
                    args = SimpleNamespace(pack=root / "pack", output=root / name, stop_after=stop,
                                           verify_replay=True, profile_attention=False)
                    if train(args, cfg, DEVICE, rank, 2) != 0:
                        raise AssertionError("LDA training did not reach the requested update")
                    dist.barrier()
                torch.save(plans, root / f"{name}-{rank}.pth")
    finally:
        dist.destroy_process_group()
