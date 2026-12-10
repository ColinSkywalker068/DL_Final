"""Build a V2.1 pack, train on it, or export a frozen encoder."""

import argparse
from contextlib import ExitStack
from datetime import timedelta
import fcntl
import json
import os
from pathlib import Path
import signal
from time import perf_counter
from uuid import uuid4

import torch
from torch import distributed as dist
import wandb

from physics_jepa.v1.evaluation import save_report
from physics_jepa.v1.model import Encoder
from physics_jepa.v1.run import flatten
from physics_jepa.v1.training import atomic_torch_save, seed_everything

from . import pack as packing
from .config import read_config
from .d4 import D4Clips, D4Sampler
from .data import Pack, PackedSplit, TrajectorySampler
from .evaluation import encode_packed_windows, evaluate_saved, validate_packed, validate_panel
from .observations import auto_anchor_windows
from .replicas import (
    SoftPartnerTable, broadcast_partners, load_replica_partners, mine_partners, top1_partner_overlap,
    train_trajectory_ids,
)
from .training import Trainer, profile_microbatch


REQUEUE = 75


def initialize_wandb(output, cfg, state, bf16, world_size):
    # Follow V1's run naming, resume ID and environment-driven mode.
    os.environ.setdefault("WANDB_MODE", "offline")
    return wandb.init(project=os.getenv("WANDB_PROJECT", "active-matter-v2.1"),
                      name=f"{cfg['name']}-seed{cfg['seed']}", config={
                          **cfg, "bf16_active": bf16, "world_size": world_size,
                      }, dir=str(output), id=state["wandb_id"], resume="allow")


def any_rank(flag, device, world_size):
    if world_size == 1:
        return flag
    value = torch.tensor(int(flag), device=device)
    dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return bool(value)


def record(output, wandb_run, kind, update, metrics, *, panel_metrics=None):
    panel_metrics = panel_metrics or {}
    row = {"event": kind, "update": update, **metrics, **panel_metrics}
    line = json.dumps(row, allow_nan=False)
    with (output / "training.jsonl").open("a") as handle:
        print(line, file=handle)
    wandb_run.log({"update": update, **dict(flatten(metrics, kind)),
                   **{key: value for key, value in panel_metrics.items() if value is not None}})
    if kind == "train":
        summary = {key: row[key] for key in (
            "update", "total", "jepa", "geometry", "lam", "lr", "seconds", "clips_per_second", "train_gpu_hours",
        )}
        if "clip_blocks" in row:
            summary["clip_blocks"] = row["clip_blocks"]
        if "factor_overlap" in row:
            summary["factor_overlap"] = row["factor_overlap"]
        if "observation" in row:
            summary.update({key: row[key] for key in ("observation", "present", "future", "observation_weight")})
        print(json.dumps(summary), flush=True)
    else:
        print(line, flush=True)


def default_run_state():
    return {
        "wandb_id": uuid4().hex[:12], "best": {"score": None, "update": None, "last_validation": None},
        "train_gpu_hours": 0., "validation_gpu_hours": 0., "profiling_gpu_hours": 0., "startup_gpu_hours": 0.,
        "stop_reason": None, "microbatch": None, "profile_signature": None,
    }


def accounting(state):
    result = {key: value for key, value in state.items() if key.endswith("_gpu_hours")}
    result["total_gpu_hours"] = sum(result.values())
    return result


def train(args, cfg, device, rank, world_size, *, encoder=None):
    setup_started = perf_counter()
    stop_requested = False
    stop_file = os.getenv("V2_1_STOP_FILE")
    gpu_rate = world_size / 3600 if device.type == "cuda" else 0.

    def request_stop(*_):
        nonlocal stop_requested
        stop_requested = True

    def stopped():
        local = stop_requested or (stop_file is not None and Path(stop_file).exists())
        return any_rank(local, device, world_size)

    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    seed_everything(cfg["seed"])
    settings = cfg["train"]
    augmentation = cfg.get("augmentation", {})
    d4_enabled = augmentation.get("group") == "d4"
    d4_schedule = {key: augmentation[key] for key in ("d4_start", "d4_prob") if key in augmentation}
    sampling = cfg.get("sampling", {})
    mining = sampling.get("replica_mining")
    min_traj_gap = sampling.get("min_traj_gap", 0)
    min_start = sampling.get("min_start", 0)
    if args.stop_after is not None and not 1 <= args.stop_after <= settings["updates"]:
        raise ValueError("--stop-after must be within train.updates")
    stop_at = args.stop_after or settings["updates"]

    pack = Pack(args.pack)
    if not {"train", "valid"} <= pack.meta["splits"].keys():
        raise ValueError("Training requires both train and valid in the pack")
    replica_partners, replica_hash = None, None
    if "replica_partners" in sampling:
        replica_partners, replica_hash = load_replica_partners(sampling["replica_partners"], pack)
    trainer = Trainer(cfg, encoder if encoder is not None else Encoder(**cfg["model"]), device,
                      verify_replay=args.verify_replay, pack=pack)
    params = sum(p.numel() for p in trainer.model.parameters())
    if params >= 100_000_000:
        raise ValueError("V2.1 exceeds the course parameter limit")
    latest = args.output / "latest.pth"
    update, state = 0, default_run_state()
    if latest.is_file():
        saved = trainer.load(latest, manifest=pack.identity)
        update, state = saved["update"], saved["run_state"]
        if replica_hash != state.get("replica_partners_sha256"):
            raise ValueError("Replica partner table must match to resume")
        del saved
    if replica_hash is not None:
        state["replica_partners_sha256"] = replica_hash
    if state["stop_reason"] in ("completed", "gpu_hour_budget"):
        return 0
    if mining is not None:
        replica_partners = state.get("replica_table") if update >= mining["start"] else None
    auto = cfg.get("observation", {}).get("auto")
    observation = trainer.objective.observation
    adaptive = cfg.get("observation", {}).get("adaptive")
    if adaptive is not None:
        observation.trigger_update = state.get("observation_trigger_update")
    if auto is not None:
        anchor_history = state.setdefault("anchor_history", [])
        if anchor_history:
            observation.select(anchor_history[-1]["selected"])

    gpu = torch.cuda.get_device_properties(device) if device.type == "cuda" else None
    signature = [world_size, gpu.name if gpu else "cpu", gpu.total_memory if gpu else None,
                 torch.__version__, trainer.bf16]
    state["stop_reason"] = None
    run = None
    last_tick = None

    def checkpoint():
        if rank == 0:
            trainer.save(latest, update=update, run_state=state, stats=pack.stats, manifest=pack.identity)

    def tick():
        nonlocal last_tick
        now = perf_counter()
        if last_tick is not None:
            state["train_gpu_hours"] += (now - last_tick) * gpu_rate
        last_tick = now

    def report(kind, metrics, *, panel_metrics=None):
        if rank == 0:
            record(args.output, run, kind, update, {**metrics, **accounting(state)}, panel_metrics=panel_metrics)

    encoding = dict(latent_dim=cfg["model"]["latent_dim"], batch_size=settings["eval_batch"], bf16=trainer.bf16,
                    rank=rank, world_size=world_size, stopped=stopped)

    def validate(reuse_train_features):
        nonlocal last_tick
        train_features = None

        def keep_train_features(embeddings):
            nonlocal train_features
            train_features = embeddings

        tick()
        checkpoint()
        tick()
        started = perf_counter()
        panel_metrics = None
        try:
            result = validate_packed(
                trainer.model.encoder, pack, datasets, **encoding,
                on_train_features=keep_train_features if reuse_train_features else None,
            )
            if rank == 0:
                if settings.get("panel", True):
                    panel_metrics = validate_panel(
                        trainer.model.encoder, pack, datasets["valid"], batch_size=settings["eval_batch"],
                        bf16=trainer.bf16, output=args.output, update=update,
                    )
                selection = state["best"]
                score = result["selection_mse"]
                if selection["score"] is None or score < selection["score"]:
                    selection.update(score=score, update=update)
                    atomic_torch_save({"encoder": trainer.model.encoder.state_dict(), "stats": pack.stats,
                                       "config": cfg, "seed": cfg["seed"], "update": update, "validation": result,
                                       "manifest": pack.identity}, args.output / "best-encoder.pth")
                selection["last_validation"] = update
                save_report(args.output / f"validation-{update:06d}.json", result)
            # Only rank 0 computes probes and the panel, and writes results.
            if world_size > 1:
                last_validation = torch.tensor([update if rank == 0 else -1], device=device)
                dist.broadcast(last_validation, src=0)
                state["best"]["last_validation"] = last_validation.item()
        finally:
            state["validation_gpu_hours"] += (perf_counter() - started) * gpu_rate
            last_tick = perf_counter()
        report("validation", result, panel_metrics=panel_metrics)
        checkpoint()
        return train_features

    def refresh_replicas(train_features, reused_validation):
        train_data = datasets["train"]
        if not reused_validation:
            train_features = encode_packed_windows(trainer.model.encoder, train_data, **encoding)
        partners = None
        partner_overlap = None
        if rank == 0:
            trajectory_ids, starts = train_data.windows[:, :2].T
            partners = mine_partners(
                trajectory_ids, starts, train_features, seed=cfg["seed"] + update,
                fallback=mining.get("fallback", "top1"),
                descriptor=mining.get("descriptor", "mean"), lda_dims=mining.get("lda_dims"),
                soft=mining.get("soft"),
                **{key: mining[key] for key in ("k", "min_start", "metric", "mutual", "control")},
            )
            if adaptive is not None:
                partner_overlap = top1_partner_overlap(state.get("replica_table"), partners)
                if (observation.trigger_update is None and update >= mining["start"]
                        and partner_overlap is not None and partner_overlap >= adaptive["overlap"]):
                    observation.trigger_update = update
        if adaptive is None:
            partners = broadcast_partners(partners, world_size)
        else:
            partners, trigger_update = broadcast_partners((partners, observation.trigger_update), world_size)
            observation.trigger_update = state["observation_trigger_update"] = trigger_update
        if rank == 0:
            ids = train_trajectory_ids(pack)
            soft = isinstance(partners, SoftPartnerTable)
            rows = partners.neighbors if soft else partners
            table = {source: [ids[j] for j in neighbors] for source, neighbors in zip(ids, rows, strict=True)}
            directory = args.output / "replicas"
            directory.mkdir(exist_ok=True)
            snapshot = {
                "meta": {"pack_identity": pack.identity, "update": update}, "partners": table,
            }
            if soft:
                snapshot["meta"]["soft"] = {"temperature": partners.temperature}
                snapshot["cosine_similarities"] = dict(zip(ids, partners.similarities, strict=True))
            save_report(directory / f"partners_u{update}.json", snapshot)
            old = state.get("replica_table")
            if isinstance(old, SoftPartnerTable):
                old = old.neighbors
            overlap = None if old is None else sum(
                len(set(before).intersection(after)) / len(after) if after else 0.0
                for before, after in zip(old, rows, strict=True)
            ) / len(rows)
            tick()
            report("replica_refresh", {
                "trajectories": len(rows), "pairs": sum(map(len, rows)),
                "coverage": sum(map(bool, rows)) / len(rows), "mean_partner_overlap": overlap,
                "weights": dict(zip(("w_V", "w_P", "w_F", "w_X"), trainer.objective.weights_at(update), strict=True)),
                "source": "validation_train" if reused_validation else "train",
                "descriptor": mining.get("descriptor", "mean"),
                "broadcast": world_size > 1, "world_size": world_size,
                **({"mean_partner_entropy": partners.mean_entropy()} if soft else {}),
                **({"partner_overlap": partner_overlap} if adaptive is not None else {}),
            })
        state.update(replica_table=partners, replica_table_update=update)
        checkpoint()

    def refresh_anchors(windows):
        started = perf_counter()
        features = encode_packed_windows(trainer.model.encoder, datasets["train"], windows=windows, **encoding)
        selection = [None]
        if rank == 0:
            selection[0] = observation.rank_anchors(features, windows, auto["top"])
        if world_size > 1:
            dist.broadcast_object_list(selection, src=0, device=device)
        selected, ratios = selection[0]
        observation.select(selected)
        anchor_history.append({"update": update, "selected": selected, "ratios": ratios})
        checkpoint()
        tick()
        report("anchor_refresh", {
            "selected": selected, "ratios": ratios, "windows": len(windows), "seconds": perf_counter() - started,
        })

    def terminal_reason():
        if update >= settings["updates"]:
            return "completed"
        if any_rank(rank == 0 and state["train_gpu_hours"] >= settings["max_train_gpu_hours"], device, world_size):
            return "gpu_hour_budget"
        return None

    try:
        if stopped():
            raise InterruptedError("Signal before pack loading")
        datasets = {split: PackedSplit(pack, split, device, stopped=stopped) for split in ("train", "valid")}
        packed = datasets["train"]
        if auto is not None:
            anchor_windows = auto_anchor_windows(packed.windows, cfg["seed"])
        sampler_type = D4Sampler if d4_enabled else TrajectorySampler
        if d4_enabled:
            packed = D4Clips(packed, pack.stats)
        sampler = sampler_type(
            len(packed.frames), settings["batch_size"], cfg["seed"], packed.frames.shape[-1],
            min_traj_gap=min_traj_gap, min_start=min_start,
            replica_partners=replica_partners, replica_jitter=sampling.get("replica_jitter", 0),
            early=sampling.get("early"), copies=sampling.get("copies", 1), **d4_schedule,
        )
        if rank == 0:
            run = initialize_wandb(args.output, cfg, state, trainer.bf16, world_size)
            run.summary.update({"parameters": params, "gpu": gpu.name if gpu else None})
            save_report(args.output / "run.json", {
                "config": cfg, "pack": str(args.pack), "pack_identity": pack.identity,
                "parameters": params, "world_size": world_size, "gpu": gpu.name if gpu else None,
                "bf16": trainer.bf16, "verify_replay": trainer.verify_replay or trainer.attention == "efficient",
                **({"replica_partners_sha256": replica_hash} if replica_hash is not None else {}),
            })
        if world_size > 1:
            dist.barrier()
        state["startup_gpu_hours"] += (perf_counter() - setup_started) * gpu_rate
        if stopped():
            raise InterruptedError("Signal during startup")

        microbatch = settings["microbatch"]
        if update < stop_at and (microbatch == "auto" or args.profile_attention):
            if (state["profile_signature"] != signature or not isinstance(state["microbatch"], int)
                    or args.profile_attention and update == 0):
                started = perf_counter()
                microbatch, trials = profile_microbatch(
                    trainer, packed, sampler.plan(update), settings["microbatch"], rank, world_size,
                    compare_attention=args.profile_attention,
                )
                state["profiling_gpu_hours"] += (perf_counter() - started) * gpu_rate
                state.update(microbatch=microbatch, profile_signature=signature)
                report("profile", {"microbatch": microbatch, "trials": trials})
                checkpoint()
            else:
                microbatch = state["microbatch"]
        if isinstance(microbatch, int):
            state["microbatch"] = microbatch

        tick()
        while True:
            if stopped():
                raise InterruptedError("Signal between updates")
            reason = terminal_reason()
            due = (update > 0 and update % settings["validation_every"] == 0) or reason is not None
            refresh = (mining is not None and update > 0 and update % mining["every"] == 0
                       and state.get("replica_table_update") != update)
            ran_validation = due and state["best"]["last_validation"] != update
            train_features = None
            if ran_validation:
                train_features = validate(reuse_train_features=refresh)
                if stopped():
                    raise InterruptedError("Signal after packed validation")
            if refresh:
                refresh_replicas(train_features, reused_validation=ran_validation)
                del train_features
                if stopped():
                    raise InterruptedError("Signal after replica refresh")
            if reason or update >= stop_at:
                state["stop_reason"] = reason or "stop_after"
                tick()
                report("stop", {"reason": state["stop_reason"]})
                checkpoint()
                return 0
            if (auto is not None and update < auto["until"] and update % auto["every"] == 0
                    and (not anchor_history or anchor_history[-1]["update"] != update)):
                refresh_anchors(anchor_windows)
                if stopped():
                    raise InterruptedError("Signal after anchor refresh")
            if mining is not None and update >= mining["start"]:
                sampler.replica_partners = state.get("replica_table")
            plan = sampler.plan(update)
            metrics = trainer.step(packed, plan, update, microbatch, rank=rank, world_size=world_size)
            if rank == 0:
                if d4_enabled:
                    metrics["d4_counts"] = plan.group_counts()
                    if d4_schedule:
                        metrics["d4_share"] = 1 - metrics["d4_counts"]["0"] / len(plan.clips)
                if min_traj_gap or min_start:
                    starts = plan.clips[:, 1].reshape(-1, len(plan.h_idx))
                    t, s = starts[0], starts[2]
                    if min_traj_gap:
                        metrics["mean_traj_gap"] = float(abs(t - s).mean())
                    if min_start:
                        metrics["mean_start"] = float((t + s).mean() / 2)
            update += 1
            tick()
            encoded_clips_total = update * len(plan.clips)
            if mining is not None:
                encoded_clips_total = state.get("encoded_clips_total", 0) + len(plan.clips)
                state["encoded_clips_total"] = encoded_clips_total
                metrics["clip_blocks"] = len(plan.clips) // len(plan.h_idx)
            report("train", {**metrics, "microbatch": microbatch, "world_size": world_size,
                             "encoded_clips_total": encoded_clips_total})
            if update % settings["checkpoint_every"] == 0:
                checkpoint()
            tick()
    except InterruptedError:
        if not stopped():
            raise
        if last_tick is not None:
            tick()
        elif run is None:
            state["startup_gpu_hours"] += (perf_counter() - setup_started) * gpu_rate
        state["stop_reason"] = "slurm_signal"
        checkpoint()
        if run is not None:
            report("stop", {"reason": state["stop_reason"]})
        return REQUEUE
    finally:
        if run is not None:
            run.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    packing.add_arguments(stages.add_parser("pack"))
    workspace = Path("/scratch") / os.environ.get("USER", "") / "fall26"
    data = Path(os.environ.get("THE_WELL_DATA_DIR", workspace / "data" / "the_well")) / "active_matter"
    default_pack = Path(os.environ.get("V2_1_PACK", workspace / "data" / "active_matter_v2_1_pack"))
    for name in ("train", "validate", "final"):
        sub = stages.add_parser(name)
        sub.add_argument("--output", required=True, type=Path)
        sub.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        sub.add_argument("--threads", type=int, default=1)
        if name == "train":
            sub.add_argument("--pack", type=Path, default=default_pack)
            sub.add_argument("--variant", default="default")
            sub.add_argument("--seed", type=int)
            sub.add_argument("--override", action="append", default=[])
            sub.add_argument("--dry-run", action="store_true", help="Print the resolved training configuration")
            sub.add_argument("--verify-replay", action="store_true")
            sub.add_argument("--profile-attention", action="store_true")
            sub.add_argument("--stop-after", type=int)
        else:
            sub.add_argument("--data", type=Path, default=data)
            sub.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    if args.stage == "pack":
        torch.set_num_threads(1)
        packing.build_pack(args.data, args.output, args.splits, workers=args.workers, dtype=args.dtype)
        return 0
    if args.stage == "train":
        if args.seed is not None:
            args.override.append(f"seed={args.seed}")
        cfg = read_config(args.variant, args.override)
        if args.dry_run:
            print(json.dumps(cfg, indent=2))
            return 0
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.threads)
    rank, world = int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    if args.device == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable in this allocation")
        device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    if world > 1:
        # Rank 0 alone fits the probes and the panel at each validation while the others wait.
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=timedelta(minutes=60))
    try:
        if args.stage != "train":
            evaluate_saved(args.data, args.checkpoint, device, args.output,
                           final=args.stage == "final", rank=rank, world_size=world)
            return 0
        with ExitStack() as stack:
            if rank == 0:
                args.output.mkdir(parents=True, exist_ok=True)
                locked = stack.enter_context((args.output / "run.lock").open("a"))
                fcntl.flock(locked, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if world > 1:
                dist.barrier()
            status = train(args, cfg, device, rank, world)
            if status == REQUEUE and (marker := os.getenv("V2_1_REQUEUE_FILE")):
                # torchrun reports nonzero worker exits as a generic failure.
                if rank == 0:
                    Path(marker).touch()
                return 0
            return status
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
