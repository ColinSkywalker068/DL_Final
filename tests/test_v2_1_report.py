import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ReportTests(unittest.TestCase):
    def test_reports_finished_and_partial_runs(self):
        def write(path, value):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value))

        def probe(value):
            return {
                "selection_mse": value,
                "linear": {"alpha": value, "zeta": value, "mse": value},
                "knn": {"alpha": value, "zeta": value, "mse": value},
            }

        def panel(pairs, update):
            return {
                "update": update,
                "sampling": {"pairs_per_trajectory": pairs, "seed": 42},
                "geometry": {"total_variance": 1.2, "effective_rank": 4.5},
                "composition": {
                    "traces": {"P": 0.8, "D": 0.3, "A": 0.1},
                    "fractions": {"P": 0.67, "D": 0.25, "A": 0.08},
                    "trace_ci95": {"P": [0.7, 0.9]},
                    "fraction_ci95": {"P": [0.6, 0.8]},
                },
                "lag_curve": [{"horizon": h, "tau": 0.4, "null_mean": 0.2} for h in (4, 8, 16)],
            }

        with TemporaryDirectory() as temp:
            root = Path(temp)
            first, second = root / "full-s42", root / "full-s137"
            for run, seed, mse in ((first, 42, 0.2), (second, 137, 0.4)):
                write(run / "run.json", {"world_size": 2, "gpu": "A100", "torch_version": "2.7.0",
                                         "config": {"name": run.name, "seed": seed,
                                                    "criterion": {"kind": "full", "lam": 1},
                                                    "train": {"attention": "math"}}})
                rows = [
                    {"event": "train", "update": 2, "seconds": 3, "clips": 60, "microbatch": 4,
                     "peak_gpu_allocated_mib": 256, "train_gpu_hours": 0.2},
                    {"event": "validation", "update": 2, **probe(mse),
                     "train_gpu_hours": 0.2, "validation_gpu_hours": 0.1, "total_gpu_hours": 0.35},
                    {"event": "train", "update": 3, "seconds": 1, "clips": 60, "microbatch": 4,
                     "peak_gpu_allocated_mib": 300, "train_gpu_hours": 0.21,
                     "validation_gpu_hours": 0.1, "total_gpu_hours": 0.36},
                ]
                (run / "training.jsonl").write_text("\n".join(map(json.dumps, rows)) + '\n{"event":')
                write(run / "validation-000002.json", probe(mse))
                write(run / "validation-000003.json", probe(mse + 0.1))
                write(run / "panel" / "update_2.json", panel(4, 2))
            write(first / "DONE", {"update": 3})
            write(first / "eval" / "panel_J32.json", panel(32, 2))
            write(first / "eval" / "fingerprint.json", {
                split: {"z_scored": {"fractions": {"between_parameter_group": 0.2,
                                                  "within_group_between_trajectory": 0.6,
                                                  "within_trajectory": 0.2},
                                     "fingerprint_index": 0.75},
                        "neighbors": {"20": {"group_purity": purity}}}
                for split, purity in (("train", 0.45), ("val", 0.0))
            })
            (first / "eval" / "official_val.txt").write_text(
                "MSE on val\nfile F linear α linear ζ linear λ kNN α kNN ζ kNN k\n"
                "a path/development.npz 4 0.1 0.2 0.15 1 0.3 0.4 0.35 10\n"
            )
            out = root / "report"
            subprocess.run([sys.executable, str(ROOT / "scripts/active_matter/report_v2_1.py"),
                            "--runs", str(first), str(second), "--out", str(out)], check=True)
            with (out / "results.csv").open() as handle:
                finished, live = csv.DictReader(handle)
            self.assertEqual(finished["completed_updates"], "3")
            self.assertEqual(finished["best_update"], "2")
            self.assertEqual(finished["official_ridge_mean"], "0.15")
            self.assertEqual(finished["validation_gpu_hours"], "0.1")
            self.assertEqual(float(finished["mean_seconds_per_update"]), 2.0)
            self.assertEqual(float(finished["clips_per_second"]), 30.0)
            self.assertEqual(finished["torch_version"], "2.7.0")
            self.assertEqual(finished["panel_source"], "eval/panel_J32.json")
            self.assertEqual(finished["P_trace_ci95_low"], "0.7")
            self.assertAlmostEqual(float(finished["tau16_minus_null"]), 0.2)
            self.assertEqual(finished["fingerprint_train_index"], "0.75")
            self.assertEqual(finished["fingerprint_val_within_group_between_trajectory_fraction"], "0.6")
            self.assertEqual(finished["fingerprint_train_group_purity_k20"], "0.45")
            self.assertEqual(finished["fingerprint_val_group_purity_k20"], "0.0")
            self.assertEqual(live["fingerprint_val_group_purity_k20"], "")
            self.assertEqual(live["official_ridge_mean"], "")
            self.assertEqual(live["panel_source"], "panel/update_2.json")
            report = (out / "results.md").read_text()
            self.assertIn("0.3 ± 0.1414", report)
            self.assertIn("## Trajectory fingerprint", report)
            self.assertIn("| full-s42 | val | 0.2 | 0.6 | 0.2 | 0.75 | 0 |", report)
            for name in ("selection_mse.png", "composition_fractions.png", "tau_minus_null.png"):
                self.assertGreater((out / name).stat().st_size, 100)


if __name__ == "__main__":
    unittest.main()
