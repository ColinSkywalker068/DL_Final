"""Train V1 or run its explicitly selected evaluation stage."""

import argparse
from dataclasses import asdict
import fcntl
from hashlib import sha256
from itertools import islice
import json
import math
import os
from pathlib import Path
import signal
import time
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import DataLoader
import wandb

from physics_jepa.utils.train_utils import atomic_torch_save

from .anchors import ANCHOR_VERSION
from .config import optimizer_updates, read_config
from .data import Observations, RESOLUTION, ReadBatches, TrajectorySampler, keep_examples
from .diagnostics import geometry_report
from .evaluation import DEV_SPLITS, anchor_validation, evaluate_saved, loader_kwargs, save_report, validate_encoder
from .model import Encoder, JEPA
from .objective import JointObjective
from .preprocess import fit_normalization, generic_extractor, prepare, standardize_tables
from .training import (ChannelNormalization, backward_batch, load_checkpoint, make_optimizer,
                       save_checkpoint, seed_everything)

# This input-only migration accepts the frame-cache predecessor at fc1aef8.
FRAME_CACHE_PREDECESSOR = {
    "physics_jepa/v1/data.py": "316b1053691cb6a690a757cc76aab18b86c9cb8a23c4b8cf39b35aec28f358d7",
    "physics_jepa/v1/evaluation.py": "951aa4bab2407b052a2ceddf1a71e8e8e775cea4f5791efcbb5fd321a1ad726b",
    "physics_jepa/v1/run.py": "fc55707c03315b6d1fd2ecdcb62feab7a84c817d46c643d13a56dfeee90e32d2",
}


def compatible_input_manifest(saved, current, *, cache_enabled):
    if saved == current:
        return True
    if not cache_enabled:
        return False
    previous_sources = {**current["code_sha256"], **FRAME_CACHE_PREDECESSOR}
    previous_sources.pop("physics_jepa/v1/frame_cache.py", None)
    return saved == {**current, "code_sha256": previous_sources}


def flatten(mapping, prefix):
    for key, value in mapping.items():
        label = f"{prefix}/{key}"
        if isinstance(value, dict):
            yield from flatten(value, label)
        elif value is not None:
            yield label, value


def manifest_for(dataset, cfg):
    root = Path(__file__).resolve().parents[2]
    sources = list(Path(__file__).resolve().parent.glob("*.py"))
    sources.extend(root / path for path in ("physics_jepa/data.py", "physics_jepa/model.py", "instructions/score.py"))
    code = {str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest() for path in sources}
    anchor_code = generic_extractor(cfg["anchors"])[1] if cfg["anchors"]["bank"] == "generic143" else ANCHOR_VERSION
    return {
        "shards": {k: [path, size, mtime, asdict(grid), shape]
                   for k, (path, size, mtime, grid, shape) in dataset.shards.items()},
        "official_contexts": len(dataset), "anchor_implementation": anchor_code,
        "code_sha256": code, "torch": str(torch.__version__), "numpy": np.__version__,
    }


def train(args, cfg, device):
    stop_requested = False

    def request_stop(*_):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGUSR1, request_stop)
    stop_file = os.getenv("V1_STOP_FILE")

    def stopped():
        return stop_requested or (stop_file is not None and Path(stop_file).exists())

    if int(os.getenv("WORLD_SIZE", "1")) != 1:
        raise ValueError("V1's exact full-batch objective currently supports one GPU")
    seed = args.seed if args.seed is not None else cfg["seeds"][0]
    seed_everything(seed)
    train_cfg = cfg["train"]
    bf16 = train_cfg["bf16"] and device.type == "cuda" and torch.cuda.is_bf16_supported()
    dataset = Observations(args.data, "train", frame_cache=args.frame_cache)
    train_cfg["updates"] = optimizer_updates(train_cfg, len(dataset))
    sampler = TrajectorySampler(dataset.index, train_cfg["batch_size"], seed, cfg["longer_horizons"],
                                cfg["augmentation"], RESOLUTION, train_cfg["read_batch"],
                                shifted_views=cfg["shifted_views"])
    if args.stop_after is not None and not 1 <= args.stop_after <= train_cfg["updates"]:
        raise ValueError("--stop-after must be within the configured update budget")
    manifest = manifest_for(dataset, cfg)
    manifest["compute"] = {"device": str(device), "bf16": bf16, "threads": torch.get_num_threads(),
                           "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}
    latest = args.output / "latest.pth"
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=False)
        if (saved["config"], saved["seed"]) != (cfg, seed) or not compatible_input_manifest(
            saved["manifest"], manifest, cache_enabled=dataset.frame_cache is not None,
        ):
            raise ValueError("Run directory already holds a checkpoint with different provenance")
        stats = saved["stats"]
    else:
        stats = None

    try:
        tables, channel = prepare(dataset, args.cache, cfg["anchors"], train_cfg["preprocess_workers"],
                                  with_channels=True, stopped=stopped)
    except InterruptedError:
        if stopped():
            return 75
        raise
    if stats is None:
        stats = fit_normalization(dataset, tables, channel, cfg["anchors"])
    dataset.anchors = standardize_tables(tables, stats, cfg["anchors"]["transform"])
    del tables
    normalize = ChannelNormalization(stats, device)
    latent_dim = cfg["model"]["latent_dim"]
    model = JEPA(Encoder(**cfg["model"]), latent_dim, len(stats["anchor_names"])).to(device)
    optimizer, scheduler = make_optimizer(model, train_cfg)
    regularizer = dict(cfg["regularizer"])
    objective = JointObjective(cfg["loss"], regularizer.pop("kind"), regularizer.pop("threshold"),
                               stats["anchor_names"], **regularizer)
    selection = {"score": None, "update": None, "last_validation": 0}
    update = 0
    wandb_id = None
    if latest.exists():
        state = load_checkpoint(latest, model, optimizer, scheduler, seed=seed, config=cfg,
                                manifest=saved["manifest"])
        if saved["manifest"] != manifest:
            print("Resuming the existing checkpoint with the equivalent resized-frame input path", flush=True)
        update, selection, wandb_id = state["update"], state["best"], state["wandb_id"]
        del state, saved
    if not wandb_id:
        wandb_id = uuid4().hex[:12]
    if stopped():
        return 75
    run = wandb.init(project=os.getenv("WANDB_PROJECT", "active-matter-v1"),
                     name=f"{cfg['name']}-seed{seed}", config={**cfg, "seed": seed, "bf16_active": bf16},
                     dir=str(args.output), id=wandb_id, resume="allow")
    params = sum(p.numel() for p in model.parameters())
    encoder_params = sum(p.numel() for p in model.encoder.parameters())
    if params >= 100_000_000:
        raise ValueError("V1 exceeds the course parameter limit")
    run.summary.update({"parameters": params, "encoder_parameters": encoder_params})
    save_report(args.output / "run.json", {
        "config": cfg, "seed": seed, "manifest": manifest, "params": params, "encoder_params": encoder_params,
        "frame_cache": str(args.frame_cache) if args.frame_cache else None,
        "stats": {k: v.tolist() if isinstance(v, torch.Tensor) else v for k, v in stats.items()},
    })
    print(f"V1 parameters={params:,} encoder={encoder_params:,} anchors={len(stats['anchor_names'])} "
          f"BF16={bf16} starting_update={update} target_updates={train_cfg['updates']}", flush=True)

    def checkpoint():
        save_checkpoint(latest, model, optimizer, scheduler, update=update, best=selection,
                        seed=seed, config=cfg, stats=stats, manifest=manifest, wandb_id=wandb_id)

    def validation_due():
        interval = train_cfg["validation_every"]
        return interval and update and (not update % interval or update == train_cfg["updates"]) and (
            selection["last_validation"] < update
        )

    def validate():
        datasets = {s: Observations(args.data, s, labels=True, frame_cache=args.frame_cache) for s in DEV_SPLITS}
        result = validate_encoder(model.encoder, datasets, normalize, device, train_cfg, bf16, stopped)
        model.train()
        score = result["selection_mse"]
        if selection["score"] is None or score < selection["score"]:
            selection.update(score=score, update=update)
            atomic_torch_save({"encoder": model.encoder.state_dict(), "stats": stats, "config": cfg,
                               "seed": seed, "update": update, "validation": result}, args.output / "best-encoder.pth")
        selection["last_validation"] = update
        save_report(args.output / f"validation-{update:06d}.json", result)
        run.log({"update": update, **dict(flatten(result, "validation"))})
        checkpoint()
        print(json.dumps({"update": update, "validation": result}), flush=True)

    try:
        if validation_due():
            validate()
        stop_at = args.stop_after or train_cfg["updates"]
        batches = math.ceil(sampler.batch_size / sampler.read_batch)
        loader = DataLoader(dataset, batch_sampler=ReadBatches(sampler, update, stop_at), collate_fn=keep_examples,
                            generator=torch.Generator().manual_seed(seed), **loader_kwargs(train_cfg["workers"]))
        reads = iter(loader)
        while update < stop_at:
            if stopped():
                checkpoint()
                return 75
            start = time.perf_counter()
            rows = [row for batch in islice(reads, batches) for row in batch]
            after_read = time.perf_counter()
            if len(rows) != sampler.batch_size:
                raise RuntimeError("Incomplete statistical batch")
            diagnostic = (update + 1) % train_cfg["diagnostic_every"] == 0 or update == 0
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            metrics, branches = backward_batch(
                model, objective, rows, normalize, device, train_cfg["microbatch"], bf16,
                update=update, diagnose=diagnostic, verify_replay=args.verify_replay,
            )
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["clip"], error_if_nonfinite=True)
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            clips = sum(len(x) * len(shifts) for x, _, shifts in rows)
            del rows
            update += 1
            metrics.update(grad_norm=norm.item(), lr=lr, seconds=elapsed, data_seconds=after_read - start,
                           trajectories_per_second=sampler.batch_size / elapsed, encoded_views_per_second=clips / elapsed)
            if device.type == "cuda":
                metrics["peak_gpu_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
                metrics["peak_gpu_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20
            tracking = {"update": update, **{f"train/{key}": value for key, value in metrics.items()}}
            if diagnostic:
                shape, images = geometry_report(branches, args.output / "geometry" / f"{update:06d}")
                tracking.update({f"latent/{key}": value for key, value in shape.items()})
                if run.settings.mode != "disabled":
                    tracking.update({f"latent/{key}": wandb.Image(str(path)) for key, path in images.items()})
            run.log(tracking)
            with (args.output / "training.jsonl").open("a") as handle:
                print(json.dumps({"update": update, **metrics}, allow_nan=False), file=handle)
            summary = {k: metrics[k] for k in ("total", "jepa", "observation", "shift", "scale", "diversity",
                                               "grad_norm", "seconds", "data_seconds", "encoded_views_per_second")}
            if "peak_gpu_allocated_mib" in metrics:
                summary["peak_gpu_allocated_mib"] = metrics["peak_gpu_allocated_mib"]
            print(json.dumps({"update": update, **summary}), flush=True)
            if validation_due() or update % train_cfg["checkpoint_every"] == 0 or update == stop_at or stopped():
                checkpoint()
            if stopped():
                return 75
            if validation_due():
                validate()
    except InterruptedError:
        if stopped():
            return 75
        raise
    finally:
        run.finish()
    return 0


def main():
    workspace = Path(__file__).resolve().parents[4]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "anchors", "validate", "final"))
    parser.add_argument("--variant", default="default")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--data", type=Path, default=Path(os.getenv("THE_WELL_DATA_DIR", workspace / "data/the_well")) / "active_matter")
    parser.add_argument("--cache", type=Path, default=workspace / "data/v1_cache")
    parser.add_argument("--frame-cache", type=Path, help="Use an existing FP32 resized-frame cache")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--compare-generic", action="store_true")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--verify-replay", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.threads)
    if args.stage == "anchors":
        torch.set_num_threads(1)
        anchor_validation(args.data, args.cache, read_config(args.variant, args.override), args.output,
                          compare_generic=args.compare_generic)
        return 0
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this allocation")
    device = torch.device(args.device)
    if args.stage in ("validate", "final"):
        if not args.checkpoint:
            parser.error("--checkpoint must name the selected encoder artifact")
        evaluate_saved(args.data, args.checkpoint, device, args.output, final=args.stage == "final",
                       frame_cache=args.frame_cache)
        return 0
    cfg = read_config(args.variant, args.override)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "run.lock").open("a") as locked:
        fcntl.flock(locked, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return train(args, cfg, device)


if __name__ == "__main__":
    raise SystemExit(main())
