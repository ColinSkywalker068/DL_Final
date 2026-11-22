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

from .probe import evaluate_checkpoint
from .smoke import check_dataset_shards
from .train_jepa import JepaTrainer
from .utils.hydra import compose

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "train_activematter_fall26.yaml"
VARIANTS = {
    "vicreg": (),
    "sigreg": ("+model.loss=gaussian_matching",),
    "no-reg": ("train.std_coeff=0", "train.cov_coeff=0"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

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
        parser.error("The pipeline uses the official train and validation shards.")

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

    # Track offline until the experiment's W&B destination is configured.
    os.environ.setdefault("WANDB_MODE", "offline")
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
        pretrain_dir = JepaTrainer(cfg).train()
        checkpoint = pretrain_dir / f"ConvEncoder_{cfg.train.num_epochs - 1}.pth"
        evaluate_checkpoint(cfg, checkpoint, run_dir / "probes", device)


if __name__ == "__main__":
    main()
