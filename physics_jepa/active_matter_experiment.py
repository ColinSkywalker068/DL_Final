"""Run a reproducible pretraining and frozen-probe experiment from the course YAML."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess

import h5py
import omegaconf
import sklearn
import torch

from .compute_accounting import ComputeAccounting
from .experiment_tracking import ExperimentTracker, check_run_config
from .probe import evaluate_checkpoint
from .probe_tracking import collect_probe_tracking
from .smoke import check_dataset_shards
from .train_jepa import JepaTrainer
from .utils.hydra import compose

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "train_activematter_fall26.yaml"
VARIANTS = {
    "vicreg": (),
    "sigreg": ("+model.loss=gaussian_matching",),
    "no-reg": ("train.std_coeff=0", "train.cov_coeff=0"),
}


def split_metadata(root, cfg, trainer):
    result = {}
    # Test shapes describe the dataset inventory. Test values are not used by training diagnostics.
    for split, loader in (("train", trainer.train_loader), ("valid", trainer.val_loader), ("test", None)):
        folder = root / "data" / split
        paths = sorted([*folder.rglob("*.h5"), *folder.rglob("*.hdf5")])
        if loader is not None:
            rows = loader.dataset.index
            trajectories = len({(file, row) for file, row, _ in rows})
            windows = len(loader.dataset)
        else:
            trajectories = windows = 0
            for path in paths:
                with h5py.File(path, "r") as handle:
                    field = next(iter(handle["t0_fields"].values()))
                    count, frames = field.shape[:2]
                trajectories += count
                stride = cfg.dataset.offset or cfg.dataset.num_frames
                windows += count * max(0, 1 + (frames - 2 * cfg.dataset.num_frames) // stride)
        result[split] = {
            "directory": str(folder), "shards": [str(path.relative_to(folder)) for path in paths],
            "windows": windows, "trajectories": trajectories,
        }
    return {"id": "polymathic-ai/active_matter", "root": str(root), "splits": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=(*VARIANTS, "prediction_only"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--wandb-mode", choices=("online", "offline", "disabled"),
        help="W&B logging mode (defaults to WANDB_MODE or online)",
    )
    parser.add_argument("--log-every", type=int, default=1, help="W&B optimizer updates per logged train row")
    parser.add_argument("--collapse-every", type=int, default=2, help="Validation diagnostic cadence in epochs (0 disables)")
    parser.add_argument("--collapse-samples", type=int, default=32)
    parser.add_argument("--collapse-tokens", type=int, default=4096)
    parser.add_argument("--collapse-threshold", type=float, default=1e-3)
    parser.add_argument(
        "--diagnostic-only", action="store_true",
        help="Run train/validation diagnostics only for a smoke check",
    )
    parser.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    if args.variant == "prediction_only":
        args.variant = "no-reg"
    if min(args.log_every, args.collapse_samples, args.collapse_tokens) < 1:
        parser.error("Logging interval and collapse sample limits must be positive.")
    if args.collapse_every < 0 or not 0 < args.collapse_threshold < float("inf"):
        parser.error("Collapse cadence must be nonnegative and its std threshold must be finite and positive.")

    reserved = {"model.loss", "train.sim_coeff", "train.std_coeff", "train.cov_coeff", "train.bcs_coeff"}
    if any(override.split("=", 1)[0].lstrip("+~") in reserved for override in args.override):
        parser.error("The runner selects the baseline loss. Choose a variant and pass shared settings.")
    cfg = compose(str(CONFIG), [*args.override, *VARIANTS[args.variant]])
    omegaconf.OmegaConf.set_struct(cfg, False)
    if cfg.dataset.name != "active_matter" or cfg.model.objective != "jepa" or cfg.train.include_labels:
        parser.error("The pipeline requires the Active Matter dataset and unlabeled JEPA training.")
    if cfg.train.get("encoder_path") or cfg.train.get("predictor_path"):
        parser.error("The experiment starts from scratch or restarts from its own checkpoint.")
    k = cfg.ft.get("knn_k", 5)
    window_limit = cfg.ft.get("max_windows")
    if cfg.ft.num_epochs < 1 or k < 1:
        parser.error("Probe epochs and neighbor count must be positive.")
    if window_limit is not None and window_limit < k:
        parser.error("The probe window limit must be at least the neighbor count.")
    if cfg.dataset.get("subset_config_path"):
        parser.error("The pipeline uses the official Active Matter splits.")
    if not args.diagnostic_only and cfg.dataset.offset != 1:
        parser.error("Official Stage 2 scoring requires stride 1.")

    data_root = Path(os.environ["THE_WELL_DATA_DIR"]).resolve() / cfg.dataset.name
    check_dataset_shards(data_root)
    output_root = (args.output_root or Path(cfg.out_path) / "active_matter_baselines").resolve()
    run_dir = output_root / f"{args.variant}-seed{args.seed}"
    cfg.seed = args.seed
    cfg.variant = args.variant
    cfg.dataset.root = str(data_root)
    cfg.device = args.device
    cfg.train.run_name = f"{cfg.train.run_name}-{args.variant}-seed{args.seed}"
    cfg.train.run_dir = str(run_dir / "pretrain")
    cfg.train.num_workers = cfg.train.get("num_workers", 4)
    cfg.train.prefetch_factor = cfg.train.get("prefetch_factor", 2)
    cfg.ft.embedding_batch_size = cfg.ft.get("embedding_batch_size", cfg.train.batch_size)
    cfg.ft.embedding_workers = cfg.ft.get("embedding_workers", cfg.train.num_workers)
    cfg.ft.knn_k = k
    cfg.dry_run = False

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Run from a GPU allocation or use --device cpu for a smoke run.")
    if "LOCAL_RANK" in os.environ:
        parser.error("Launch this pipeline with python on a single device.")

    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Experiment already running in {run_dir}")
        try:
            check_run_config(cfg, run_dir)
        except ValueError as error:
            parser.error(str(error))
        environment_path = run_dir / "environment.json"
        if not environment_path.exists():
            revision = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=CONFIG.parents[1],
                capture_output=True, text=True, check=False,
            )
            status = subprocess.run(
                ["git", "status", "--porcelain"], cwd=CONFIG.parents[1],
                capture_output=True, text=True, check=False,
            )
            environment = {
                "git_revision": revision.stdout.strip() or None,
                "git_worktree_dirty": bool(status.stdout) if status.returncode == 0 else None,
                "torch": str(torch.__version__), "cuda_build": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(), "device": args.device,
                "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
                "h5py": h5py.__version__, "scikit_learn": sklearn.__version__,
            }
            environment_path.write_text(json.dumps(environment, indent=2) + "\n")
        with ExperimentTracker(
            cfg, run_dir, mode=args.wandb_mode, log_every=args.log_every,
            collapse_every=args.collapse_every, collapse_samples=args.collapse_samples,
            collapse_tokens=args.collapse_tokens, collapse_threshold=args.collapse_threshold,
        ) as tracker:
            tracker.accounting = ComputeAccounting(device, tracker.directory)
            try:
                tracker.capture_environment(json.loads(environment_path.read_text()), args)
                trainer = JepaTrainer(cfg)
                tracker.update_metadata({
                    "dataset": split_metadata(data_root, cfg, trainer),
                    "pretrain_path": cfg.train.run_dir,
                    "probes_path": str(run_dir / "probes"),
                })
                pretrain_dir = trainer.train(tracker=tracker)
                checkpoint = pretrain_dir / f"ConvEncoder_{cfg.train.num_epochs - 1}.pth"
                probe_dir = run_dir / "probes"
                evaluate_checkpoint(cfg, checkpoint, probe_dir, device, diagnostic_only=args.diagnostic_only)
                if args.diagnostic_only:
                    probe_dir /= "diagnostics_only"
                event = "stage2/diagnostic_only" if args.diagnostic_only else "stage2/validation"
                if event not in tracker.events:
                    metrics, images = collect_probe_tracking(cfg, probe_dir, tracker.directory / event)
                    tracker.log(event, tracker.progress["optimizer_step"], metrics, images=images)
            finally:
                tracker.log(
                    f"compute/segment/{tracker.segment}", tracker.progress["optimizer_step"],
                    {
                        **tracker.accounting.finish(),
                        "compute/segment_id": tracker.segment,
                        "compute/slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                        "compute/slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
                        "compute/slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
                        "compute/slurm_restart_count": os.environ.get("SLURM_RESTART_COUNT"),
                    },
                )


if __name__ == "__main__":
    main()
