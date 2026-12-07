"""One durable metric history for the pretraining and probe stages."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time
from uuid import uuid4

from omegaconf import OmegaConf
import torch
import wandb

PROJECT = "physics-jepa"
METHODS = {"vicreg": "vicreg", "sigreg": "sigreg", "no-reg": "prediction_only"}
REPO = Path(__file__).resolve().parents[1]


def atomic_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def loss_metrics(losses, cfg, split="train"):
    """Map the existing objective components to a common reporting schema."""
    metrics = {f"{split}/total_loss": losses["loss"]}
    prediction = losses.get("repr_loss", losses.get("sim_loss"))
    if prediction is not None:
        metrics[f"{split}/prediction_mse"] = prediction
        metrics[f"{split}/weighted_prediction"] = cfg.sim_coeff * prediction
    for source, name, coefficient in (
        ("std_loss", "variance", "std_coeff"),
        ("cov_loss", "covariance", "cov_coeff"),
        ("bcs_loss", "gaussian_matching", "bcs_coeff"),
    ):
        weight = cfg.get(coefficient, 0)
        for suffix, component in (("", ""), ("_x", "_prediction"), ("_y", "_target")):
            key = source + suffix
            if key in losses:
                metrics[f"{split}/{name}{component}_raw"] = losses[key]
                metrics[f"{split}/{name}{component}_weighted"] = weight * losses[key]
    return metrics


@torch.no_grad()
def gradient_metrics(encoder, predictor):
    metrics = {}
    for name, module in (("encoder", encoder), ("predictor", predictor)):
        parameters = [p for p in module.parameters() if p.requires_grad]
        gradients = [p.grad.detach() for p in parameters if p.grad is not None]
        norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients))).item() if gradients else 0.0
        metrics[f"train/{name}_grad_l2"] = norm
        metrics[f"anomaly/{name}_grad_nonfinite"] = not math.isfinite(norm)
        metrics[f"anomaly/{name}_grad_missing"] = len(parameters) - len(gradients)
        metrics[f"anomaly/{name}_grad_zero"] = bool(gradients) and norm == 0
    return metrics


def optimizer_counter(optimizer):
    """Read a representative Adam state counter when a gradient is present."""
    if not isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
        return None
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            if parameter.grad is not None:
                return float(optimizer.state.get(parameter, {}).get("step", 0))
    return None


def git_read(*args):
    try:
        command = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return ""
    return command.stdout


def check_run_config(cfg, run_dir):
    """Reject configuration drift before opening a tracking session."""
    expected = OmegaConf.to_container(cfg, resolve=True)
    for path in (Path(cfg.train.run_dir) / "config.yaml", Path(run_dir) / "tracking" / "resolved.yaml"):
        if path.is_file() and OmegaConf.to_container(OmegaConf.load(path), resolve=True) != expected:
            raise ValueError(f"Run configuration changed in {path}. Use a new output root.")


class ExperimentTracker:
    def __init__(self, cfg, run_dir, *, mode=None, log_every=1, collapse_every=2,
                 collapse_samples=32, collapse_tokens=4096, collapse_threshold=1e-3):
        self.cfg = cfg
        self.directory = Path(run_dir).resolve() / "tracking"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.mode = mode or os.environ.get("WANDB_MODE") or "online"
        self.options = {
            "log_every": log_every, "collapse_every": collapse_every,
            "collapse_samples": collapse_samples, "collapse_tokens": collapse_tokens,
            "collapse_threshold": collapse_threshold,
        }
        method = METHODS[cfg.variant]
        self.identity_path = self.directory / "run.json"
        if self.identity_path.exists():
            self.identity = json.loads(self.identity_path.read_text())
            if (self.identity["method"], self.identity["seed"]) != (method, cfg.seed):
                raise ValueError("Tracking directory belongs to a different method or seed")
        else:
            self.identity = {
                "id": uuid4().hex[:12], "method": method, "seed": cfg.seed,
                "project": PROJECT, "name": f"{method}-seed{cfg.seed}",
            }
            atomic_json(self.identity_path, self.identity)

        self.journal = self.directory / "metrics.jsonl"
        self.rows = self._read_journal()
        self.events = {row["event"] for row in self.rows}
        self.segment = uuid4().hex[:12]
        self.run = None
        self.accounting = None
        self.progress = {"optimizer_step": 0, "microbatches": 0, "samples_processed": 0}
        self.segment_updates = 0
        self.segment_samples = 0
        self.config = OmegaConf.to_container(cfg, resolve=True)
        self.metadata_path = self.directory / "metadata.json"
        self.metadata = json.loads(self.metadata_path.read_text()) if self.metadata_path.exists() else {}
        self._checkpoint_rows()

    def _read_journal(self):
        if not self.journal.is_file():
            return []
        data = self.journal.read_bytes()
        # Reopen after interruption using only complete newline-terminated events.
        complete = data.rfind(b"\n") + 1
        if complete < len(data):
            with self.journal.open("r+b") as handle:
                handle.truncate(complete)
        return [json.loads(line) for line in data[:complete].splitlines()]

    def __enter__(self):
        resolved = self.directory / "resolved.yaml"
        if not resolved.exists():
            temporary = resolved.with_suffix(".yaml.tmp")
            OmegaConf.save(self.cfg, temporary, resolve=True)
            temporary.replace(resolved)
        if self.mode == "disabled":
            return self
        destination = {}
        if self.identity.get("entity"):
            destination["entity"] = self.identity["entity"]
        if self.identity.get("base_url"):
            destination["settings"] = wandb.Settings(
                base_url=self.identity["base_url"], disable_git=True, disable_code=True, x_disable_stats=True,
            )
        else:
            destination["settings"] = wandb.Settings(disable_git=True, disable_code=True, x_disable_stats=True)
        self.run = wandb.init(
            project=PROJECT, id=self.identity["id"], name=self.identity["name"],
            group=self.identity["method"], job_type="baseline", mode=self.mode,
            resume="allow" if self.mode == "online" else None,
            dir=str(self.directory),
            config={**self.identity, "resolved": self.config, "tracking": self.options, **self.metadata},
            **destination,
        )
        if self.mode == "online":
            self.identity["entity"] = self.run.entity
            base_url = getattr(getattr(self.run, "settings", None), "base_url", None)
            if base_url:
                self.identity["base_url"] = base_url
            atomic_json(self.identity_path, self.identity)
        self.run.define_metric("optimizer_step")
        for prefix in ("train", "val", "collapse", "stage2", "compute", "anomaly", "checkpoint"):
            self.run.define_metric(f"{prefix}/*", step_metric="optimizer_step")
        if self.mode == "online":
            first = self.run.step
            for row in self.rows[first:]:
                self._publish(row)
        return self

    def __exit__(self, exc_type, _exc, _traceback):
        try:
            self._write_csv()
        finally:
            if self.run is not None:
                self.run.finish(exit_code=int(exc_type is not None))
        return False

    def log(self, event, optimizer_step, metrics, *, images=None, checkpoint=None):
        if event in self.events:
            return False
        clean_metrics = {
            key: value for key, value in metrics.items()
            if value is not None and (not isinstance(value, float) or math.isfinite(value))
        }
        row = {
            "event": event, "step": len(self.rows), "optimizer_step": optimizer_step,
            "timestamp": time.time(), "segment": self.segment, "metrics": clean_metrics,
            "images": {key: os.path.relpath(path, self.directory) for key, path in (images or {}).items()},
        }
        if checkpoint is not None:
            row["checkpoint"] = checkpoint
        with self.journal.open("a") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self.rows.append(row)
        self.events.add(event)
        if self.run is not None:
            self._publish(row)
        return True

    def _publish(self, row):
        payload = {"optimizer_step": row["optimizer_step"], **row["metrics"]}
        payload.update({key: wandb.Image(str(self.directory / path)) for key, path in row["images"].items()})
        self.run.log(payload, step=row["step"], commit=True)

    def _write_csv(self):
        fields = sorted({key for row in self.rows for key in row["metrics"]})
        temporary = self.directory / "metrics.csv.tmp"
        with temporary.open("w", newline="") as handle:
            columns = ["event", "step", "optimizer_step", "timestamp", "segment"]
            writer = csv.DictWriter(handle, (*columns, *fields))
            writer.writeheader()
            for row in self.rows:
                writer.writerow({**{key: row[key] for key in columns}, **row["metrics"]})
        temporary.replace(self.directory / "metrics.csv")

    def _checkpoint_rows(self):
        checkpoints = [row["checkpoint"] for row in self.rows if "checkpoint" in row]
        if checkpoints:
            atomic_json(self.directory / "checkpoints.json", checkpoints)

    def checkpoint(self, epoch, optimizer_step, paths, *, microbatch=False):
        paths = [str(path) for path in paths]
        entry = {
            "run_id": self.identity["id"], "method": self.identity["method"], "seed": self.identity["seed"],
            "epoch": epoch, "optimizer_step": optimizer_step, "paths": paths,
            "microbatch_checkpoint": microbatch,
        }
        key = f"checkpoint/{paths[0]}" if microbatch else f"checkpoint/epoch/{epoch}"
        if self.log(key, optimizer_step, {"checkpoint/paths": "\n".join(paths)}, checkpoint=entry):
            self._checkpoint_rows()

    def sample_compute(self):
        if self.accounting is None:
            return {}
        return self.accounting.sample(self.segment_updates, self.segment_samples)

    def capture_environment(self, environment, args):
        provenance = self.directory / "segments" / self.segment
        provenance.mkdir(parents=True, exist_ok=True)
        (provenance / "git.diff").write_text(git_read("diff", "--binary", "HEAD"))
        metadata = {
            "git_sha": git_read("rev-parse", "HEAD").strip(),
            "git_dirty": bool(git_read("status", "--porcelain")),
            "untracked_paths": git_read("ls-files", "--others", "--exclude-standard").splitlines(),
            "python": platform.python_version(), "platform": platform.platform(),
            "wandb_version": wandb.__version__, "precision": str(torch.get_default_dtype()),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "visible_gpu_count": torch.cuda.device_count() if args.device == "cuda" else 0,
            "gpu_model": torch.cuda.get_device_name() if args.device == "cuda" else None,
            "environment": environment, "tracking": self.options,
            "git_diff_path": str(provenance / "git.diff"),
            "resolved_yaml_path": str(self.directory / "resolved.yaml"),
            "slurm": {key: os.environ[key] for key in (
                "SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_RESTART_COUNT",
            ) if key in os.environ},
            "diagnostic_only": args.diagnostic_only,
        }
        atomic_json(provenance / "provenance.json", metadata)
        self.update_metadata({"environment": metadata})

    def update_metadata(self, values):
        self.metadata.update(values)
        atomic_json(self.metadata_path, self.metadata)
        if self.run is not None:
            self.run.config.update(values, allow_val_change=True)


def main():
    parser = argparse.ArgumentParser(description="Sync a baseline's local metric journal into its W&B run")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    if not (run_dir / "tracking" / "run.json").is_file():
        parser.error("Expected a baseline run directory with tracking/run.json")
    with (run_dir / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("The baseline is active. Sync when the current job exits.")
        cfg = OmegaConf.load(run_dir / "tracking" / "resolved.yaml")
        accounting = run_dir / "tracking" / "compute_accounting.json"
        with ExperimentTracker(cfg, run_dir, mode="online") as tracker:
            if accounting.is_file():
                data = json.loads(accounting.read_text())
                metrics = data["metrics"]
                if "compute/allocated_gpu_hours" in metrics:
                    fingerprint = hashlib.sha256(
                        json.dumps(data["slurm_accounting"], sort_keys=True).encode()
                    ).hexdigest()[:16]
                    step = max((row["optimizer_step"] for row in tracker.rows), default=0)
                    tracker.log(f"compute/reconciled/{fingerprint}", step, metrics)
            print(f"Synchronized {len(tracker.rows)} local events with W&B run {tracker.identity['id']}")


if __name__ == "__main__":
    main()
