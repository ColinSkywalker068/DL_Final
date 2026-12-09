import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import distributed as dist, multiprocessing as mp

from physics_jepa.v1.anchors import NAMES
from physics_jepa.v2_1.config import observation_indices, read_config
from physics_jepa.v2_1.data import Pack
from physics_jepa.v2_1.observations import ObservationLoss, auto_anchor_windows, rank_auto_anchors
from physics_jepa.v2_1.run import REQUEUE, record, train
from physics_jepa.v2_1.training import Trainer
from test_v2_1_training import DEVICE, TinyEncoder, write_pack
from test_v2_4_obs_train import write_observations


def anchor_worker(rank, address, root):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=address, rank=rank, world_size=2)
    try:
        cfg = read_config("smoke", [
            f"observation.path={root / 'targets.npz'}", "observation.auto={top: 2, every: 2, until: 5}",
            "augmentation.group=d4", "model.latent_dim=4", "train.batch_size=3", "train.microbatch=3",
            "train.updates=7", "train.validation_every=10",
        ])
        continuous, resumed = root / "continuous", root / "resumed"
        stop = root / "request-stop"
        args = SimpleNamespace(pack=root / "pack", output=continuous, stop_after=6, verify_replay=True,
                               profile_attention=False)
        selections = []
        step = Trainer.step

        def track_step(trainer, packed, plan, update, microbatch, **kwargs):
            selections.append((update, trainer.objective.observation.selected.tolist()))
            return step(trainer, packed, plan, update, microbatch, **kwargs)

        def stop_after_refresh(output, wandb_run, kind, update, metrics, **kwargs):
            record(output, wandb_run, kind, update, metrics, **kwargs)
            if output == resumed and kind == "anchor_refresh" and update == 2:
                stop.touch()

        def fit(observation, embeddings, windows, top):
            if rank != 0:
                raise AssertionError("Only rank 0 should fit the anchors")
            return fit_anchors(observation, embeddings, windows, top)

        fit_anchors = ObservationLoss.rank_anchors
        with patch("physics_jepa.v2_1.run.signal.signal"), \
                patch.object(Pack, "labels", side_effect=AssertionError("Auto anchors opened labels")), \
                patch.dict(os.environ, {"V2_1_STOP_FILE": str(stop)}), \
                patch("physics_jepa.v2_1.run.initialize_wandb") as wandb, \
                patch("physics_jepa.v2_1.run.record", side_effect=stop_after_refresh), \
                patch.object(Trainer, "step", track_step), patch.object(ObservationLoss, "rank_anchors", fit):
            torch.manual_seed(123)
            assert train(args, cfg, DEVICE, rank, 2, encoder=TinyEncoder()) == 0
            args.output = resumed
            torch.manual_seed(123)
            assert train(args, cfg, DEVICE, rank, 2, encoder=TinyEncoder()) == REQUEUE
            dist.barrier()
            if rank == 0:
                stop.unlink()
            dist.barrier()
            assert train(args, cfg, DEVICE, rank, 2, encoder=TinyEncoder()) == 0
            if rank == 0:
                refresh_logs = [call.args[0] for call in wandb.return_value.log.call_args_list
                                if "anchor_refresh/selected" in call.args[0]]
                assert [row["update"] for row in refresh_logs] == [0, 2, 4] * 2
                assert all(all(f"anchor_refresh/ratios/{name}" in row for name in NAMES) for row in refresh_logs)
        torch.save(selections, root / f"selections-{rank}.pth")
    finally:
        dist.destroy_process_group()


class AutoAnchorTests(unittest.TestCase):
    def test_config_is_opt_in_and_requires_explicit_clear_of_v6_selection(self):
        auto = "observation.auto={top: 3, every: 250, until: 1000}"
        self.assertNotIn("auto", read_config("v6")["observation"])
        self.assertEqual(read_config("v6")["observation"]["select"], ["alignment"])
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            read_config("v6", [auto])
        observation = read_config("v6", ["observation.select=null", auto])["observation"]
        self.assertEqual(observation, {key: value for key, value in read_config("v6")["observation"].items()
                                       if key != "select"} | {"auto": {"top": 3, "every": 250, "until": 1000}})
        for invalid in ("null", "[]", "{}", "{top: 3, every: 2}", "{top: 3, every: 2, until: 4, other: 1}",
                        "{top: 0, every: 2, until: 4}", "{top: 13, every: 2, until: 4}",
                        "{top: true, every: 2, until: 4}", "{top: 3, every: 0, until: 4}",
                        "{top: 3, every: 2.0, until: 4}", "{top: 3, every: 2, until: 0}",
                        "{top: 3, every: 2, until: '4'}"):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, r"observation\.auto"):
                read_config("full-obs", [f"observation.auto={invalid}"])

    def test_window_subsample_keeps_a_fixed_seeded_phase_in_pack_order(self):
        windows = np.array([(trajectory, start, 0, 0) for trajectory in (2, 0, 1) for start in range(12)])
        sampled = auto_anchor_windows(windows, 42)
        np.testing.assert_array_equal(sampled, auto_anchor_windows(windows, 42))
        self.assertEqual(len(sampled), 9)
        phase = sampled[0, 1]
        self.assertIn(phase, range(4))
        np.testing.assert_array_equal(sampled, windows[phase::4])

    def test_anchor_selection_changes_when_encoder_explains_trajectory_structure(self):
        ids = np.repeat([7, 3, 11, 2], 4)
        first = np.repeat([-1., -1., 1., 1.], 4)
        second = np.repeat([-1., 1., -1., 1.], 4)
        fluctuation = np.tile([-1., 1., -1., 1.], 4)
        unrelated = np.tile([-1., -1., 1., 1.], 4)
        observations = np.zeros((len(ids), len(NAMES)))
        observations[:, 0] = 4 * first + fluctuation
        observations[:, 1] = second + fluctuation
        selected, ratios = rank_auto_anchors(unrelated[:, None], observations, ids, 1)
        self.assertEqual(selected, [NAMES[0]])
        self.assertEqual(list(ratios), list(NAMES))
        self.assertAlmostEqual(ratios[NAMES[0]], 16)
        selected, ratios = rank_auto_anchors(np.column_stack((unrelated, first)), observations, ids, 1)
        self.assertEqual(selected, [NAMES[1]])
        self.assertLess(ratios[NAMES[0]], 1e-10)
        self.assertAlmostEqual(ratios[NAMES[1]], 1)

    def test_two_rank_broadcast_and_resume_from_refresh_checkpoint(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            write_pack(root / "pack", trajectories=3)
            write_observations(root / "targets.npz", Pack(root / "pack"))
            for folder in ("continuous", "resumed"):
                (root / folder).mkdir()
            mp.spawn(anchor_worker, ((root / "gloo").as_uri(), root), nprocs=2)
            continuous, resumed = (torch.load(root / folder / "latest.pth", weights_only=False)
                                   for folder in ("continuous", "resumed"))
            for key in ("model", "optimizer", "scheduler"):
                torch.testing.assert_close(continuous[key], resumed[key], rtol=0, atol=0)
            history = resumed["run_state"]["anchor_history"]
            self.assertEqual(history, continuous["run_state"]["anchor_history"])
            expected = [(update, observation_indices(history[update // 2 if update < 5 else -1]["selected"]))
                        for update in range(6)]
            for rank in range(2):
                self.assertEqual(torch.load(root / f"selections-{rank}.pth", weights_only=True), expected * 2)
            rows = [json.loads(line) for line in (root / "resumed" / "training.jsonl").read_text().splitlines()]
            refresh = [row for row in rows if row["event"] == "anchor_refresh"]
            self.assertEqual([row["update"] for row in refresh], [0, 2, 4])
            for row, saved in zip(refresh, history, strict=True):
                self.assertEqual(row["selected"], saved["selected"])
                self.assertEqual(row["ratios"], saved["ratios"])
                self.assertEqual(len(row["ratios"]), len(NAMES))
                self.assertGreater(row["seconds"], 0)
            active = None
            for row in rows:
                if row["event"] == "anchor_refresh":
                    active = row["selected"]
                if row["event"] == "train":
                    for term in ("present", "future"):
                        average = sum(row[f"{term}/anchors/{name}"] for name in active) / len(active)
                        self.assertAlmostEqual(row[term], average, places=6)
