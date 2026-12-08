import json
import os
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch
from torch import nn

from physics_jepa.v2_1.config import read_config
from physics_jepa.v2_1.evaluation import evaluate_saved


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts/active_matter"


class EvalTests(unittest.TestCase):
    def test_launcher_dry_run_requests_one_gpu(self):
        for name in ("eval_v2_1.sh", "eval_v2_1.sbatch"):
            subprocess.run(["bash", "-n", str(SCRIPTS / name)], check=True)
        with TemporaryDirectory() as temp:
            workspace = Path(temp)
            targets = workspace / "env/targets"
            targets.mkdir(parents=True)
            (targets.parent / "cluster.env").touch()
            (targets / "a100.env").write_text(
                "SBATCH_ACCOUNT=example\nSBATCH_PARTITION=gpu\n"
                'DL_FINAL_SBATCH_ARGS="--nodes=1 --gres=gpu:a100:$GPUS --mem=128G --time=24:00:00"\n'
            )
            run = workspace / "run with spaces"
            run.mkdir()
            args = [str(SCRIPTS / "eval_v2_1.sh"), str(run), "--target", "a100", "--dry-run"]
            result = subprocess.run(args, check=True, text=True, capture_output=True,
                                    env={**os.environ, "V2_1_EVAL_WORKSPACE": temp, "GPUS": "8"})
            tokens = shlex.split(result.stdout)
            self.assertEqual([arg for arg in tokens if arg.startswith("--gres=")], ["--gres=gpu:a100:1"])
            self.assertIn("--time=01:00:00", tokens)
            self.assertIn(str(run), tokens)
            self.assertIn("32", tokens)
            self.assertFalse((run / "eval").exists())

    def test_batch_skips_missing_raw_and_reuses_completed_stages(self):
        with TemporaryDirectory() as temp:
            workspace = Path(temp)
            run = workspace / "run"
            run.mkdir()
            (run / "best-encoder.pth").write_text("encoder")
            (workspace / "env").mkdir()
            (workspace / "env/cluster.env").touch()
            bin_dir = workspace / "bin"
            bin_dir.mkdir()
            python = bin_dir / "python"
            python.write_text(
                '#!/bin/bash\n'
                'printf "%s\\n" "$*" >> "$EVAL_CALLS"\n'
                'while [[ "$1" != --output ]]; do shift; done\n'
                'printf "{}\\n" > "$2"\n'
                'if [[ "$2" == *.npz ]]; then printf "{}\\n" > "${2%.npz}.json"; fi\n'
            )
            python.chmod(0o755)
            calls = workspace / "calls.txt"
            data = workspace / "data"
            environment = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
                           "EVAL_CALLS": str(calls), "THE_WELL_DATA_DIR": str(data)}
            args = ["bash", str(SCRIPTS / "eval_v2_1.sbatch"), str(ROOT), str(run), "32", str(workspace)]

            def run_batch():
                return subprocess.run(args, check=True, text=True, capture_output=True, env=environment)

            first = run_batch()
            self.assertIn("Skipping raw validation", first.stdout)
            self.assertTrue((run / "eval/panel_J32.json").is_file())
            self.assertIn("raw_validation unavailable", (run / "eval/EVAL_DONE").read_text())
            self.assertEqual(len(calls.read_text().splitlines()), 1)
            for split in ("train", "valid"):
                folder = data / "active_matter/data" / split
                folder.mkdir(parents=True)
                (folder / "fixture.h5").touch()
            self.assertIn("Reusing", run_batch().stdout)
            self.assertTrue((run / "eval/development.npz").is_file())
            self.assertTrue((run / "eval/development.json").is_file())
            self.assertTrue((run / "eval/fingerprint.json").is_file())
            self.assertIn("raw_validation complete", (run / "eval/EVAL_DONE").read_text())
            self.assertIn("Reusing " + str(run / "eval/fingerprint.json"), run_batch().stdout)
            self.assertEqual(len(calls.read_text().splitlines()), 3)
            self.assertIn("run validate", calls.read_text())
            self.assertIn("-m physics_jepa.v2_1.fingerprint", calls.read_text())
            self.assertNotIn("--test", calls.read_text())

            replacement = run / "next-encoder.pth"
            replacement.write_text("new encoder")
            replacement.replace(run / "best-encoder.pth")
            run_batch()
            self.assertEqual(len(calls.read_text().splitlines()), 6)
            self.assertEqual((run / "eval/.fingerprint.encoder").read_text(),
                             (run / "eval/.development.encoder").read_text())

    def test_validate_writes_only_raw_train_and_valid_windows(self):
        class TinyEncoder(nn.Module):
            def __init__(self, **_):
                super().__init__()
                self.head = nn.Linear(11, 4)

            def forward(self, clip):
                return self.head(clip.mean((2, 3, 4)))

        with TemporaryDirectory() as temp:
            root = Path(temp)
            rng = np.random.default_rng(5)
            for split in ("train", "valid"):
                folder = root / "data" / split
                folder.mkdir(parents=True)
                for label in (1, 2):
                    with h5py.File(folder / f"shard{label}.h5", "w") as handle:
                        for field, shape in (("t0_fields/concentration", ()), ("t1_fields/velocity", (2,)),
                                             ("t2_fields/D", (2, 2)), ("t2_fields/E", (2, 2))):
                            handle[field] = rng.standard_normal((2, 20, 4, 4, *shape), dtype=np.float32)
                        handle["scalars/alpha"] = label
                        handle["scalars/zeta"] = label + 1
                        handle["scalars/L"] = 3
                        dims = handle.create_group("dimensions")
                        dims.attrs["spatial_dims"] = ["x", "y"]
                        dims["x"] = dims["y"] = np.arange(4)
                        dims["time"] = np.arange(20)
                        handle.create_group("boundary_conditions/periodic").attrs["bc_type"] = "PERIODIC"

            cfg = read_config("smoke", ["model.latent_dim=4", "train.workers=0"])
            checkpoint = root / "best-encoder.pth"
            torch.save({"config": cfg, "encoder": TinyEncoder().state_dict(),
                        "stats": {"channel_mean": torch.zeros(11), "channel_scale": torch.ones(11)}}, checkpoint)
            output = root / "development.npz"
            with patch("physics_jepa.v2_1.evaluation.Encoder", TinyEncoder), patch("physics_jepa.v1.data.RESOLUTION", 4):
                evaluate_saved(root, checkpoint, torch.device("cpu"), output, final=False, rank=0, world_size=1)

            with np.load(output) as arrays:
                self.assertEqual(set(arrays.files), {"num_frames", "X_train", "y_train", "ids_train",
                                                     "X_val", "y_val", "ids_val"})
                self.assertEqual(arrays["X_train"].shape, (52, 4))
                self.assertEqual(arrays["ids_val"].tolist()[0], "shard1.h5:0:0")
                self.assertEqual(arrays["ids_val"].tolist()[-1], "shard2.h5:1:12")
            report = json.loads(output.with_suffix(".json").read_text())
            self.assertEqual(report["windows"], {"train": 52, "val": 52})
            self.assertIn("selection_mse", report)
