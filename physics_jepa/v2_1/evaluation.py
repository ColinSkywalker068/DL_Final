"""Frozen packed validation and official raw-window export."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from instructions import score
from physics_jepa.v1.data import FRAMES, Observations
from physics_jepa.v1.evaluation import extract, probe_validation, row_labels, save_report, write_embedding_archive
from physics_jepa.v1.model import Encoder
from physics_jepa.v1.preprocess import atomic_npz
from physics_jepa.v1.training import ChannelNormalization, seed_everything

from .config import encoder_options
from .data import rank_slice
from .panel import SOURCES, packed_panel_inputs, run_panel
from .training import encode, gather_rows


def geometry_diagnostics(embeddings):
    values = embeddings.double()
    centered = values - values.mean(0)
    singular = torch.linalg.svdvals(centered)
    positive = singular[singular > 0]
    mass = positive / positive.sum()
    rank = float((-(mass * mass.log()).sum()).exp()) if len(positive) else 0.
    variance = centered.square().sum(0) / max(1, len(centered) - 1)
    return {"total_variance": float(variance.sum()), "centered_effective_rank": rank,
            "per_coordinate_std": variance.sqrt().tolist()}


def validation_report(features, labels):
    for split, values in features.items():
        if not values.isfinite().all():
            raise ValueError(f"Nonfinite frozen embeddings for {split}")
    return {**probe_validation(features, labels), "geometry": geometry_diagnostics(features["val"]),
            "windows": {key: len(value) for key, value in features.items()}}


@torch.no_grad()
def encode_packed_windows(encoder, packed, *, latent_dim, batch_size, bf16, rank, world_size, stopped, windows=None):
    """Return unaugmented embeddings in the supplied window order, or pack order, on rank 0."""
    encoder.eval()
    windows = packed.windows if windows is None else windows
    count = len(windows)
    rows = windows[rank_slice(count, rank, world_size)]
    # All ranks reach the signal checks even when the last shard is shorter.
    rounds = (count + world_size - 1) // world_size
    batches = []
    for start in range(0, rounds, batch_size):
        if start % (batch_size * 16) == 0 and stopped():
            raise InterruptedError("Signal during packed encoding")
        chunk = rows[start:start + batch_size]
        if len(chunk):
            batches.append(encode(encoder, packed.clips(chunk, shifted=False), bf16))
    local = torch.cat(batches) if batches else packed.frames.new_empty((0, latent_dim), dtype=torch.float32)
    gathered = gather_rows(local, count, world_size)
    return gathered.cpu() if rank == 0 else None


@torch.no_grad()
def validate_packed(encoder, pack, datasets, *, latent_dim, batch_size, bf16, rank, world_size, stopped,
                    on_train_features=None):
    encoder.eval()
    features, labels = {}, {}
    for split, packed in datasets.items():
        embeddings = encode_packed_windows(
            encoder, packed, latent_dim=latent_dim, batch_size=batch_size, bf16=bf16,
            rank=rank, world_size=world_size, stopped=stopped,
        )
        if rank == 0:
            key = "val" if split == "valid" else split
            features[key] = embeddings
            if split == "train" and on_train_features is not None:
                on_train_features(embeddings)
            labels[key] = pack.labels(split)
    if rank == 0:
        return validation_report(features, labels)
    return None


def validate_panel(encoder, pack, valid, *, batch_size, bf16, output, update):
    """Run the fixed validation panel on rank 0 and return scalar logging metrics."""
    started = perf_counter()
    encode_batch, frames = packed_panel_inputs(encoder, valid, bf16)
    result = run_panel(encode_batch, frames, len(valid.frames), batch_size=batch_size)
    result.update(split="valid", update=update, trajectories=pack.meta["splits"]["valid"]["trajectories"])
    directory = output / "panel"
    directory.mkdir(exist_ok=True)
    save_report(directory / f"update_{update}.json", result)

    geometry = result["geometry"]
    composition = result["composition"]
    metrics = {"panel/total_variance": geometry["total_variance"],
               "panel/centered_effective_rank": geometry["effective_rank"]}
    for source in SOURCES:
        prefix = f"panel/{source}"
        for metric in ("trace", "fraction"):
            metrics[f"{prefix}/{metric}"] = composition[f"{metric}s"][source]
            bounds = composition[f"{metric}_ci95"][source]
            low, high = bounds if bounds is not None else (None, None)
            metrics[f"{prefix}/{metric}_ci95_low"] = low
            metrics[f"{prefix}/{metric}_ci95_high"] = high
    for point in result["lag_curve"]:
        key = f"panel/tau{point['horizon']}"
        metrics[key] = point["tau"]
        metrics[f"{key}_null_mean"] = point["null_mean"]
    metrics["panel/seconds"] = perf_counter() - started
    return metrics


class ObservationShard:
    """Expose a contiguous range through the V1 evaluation loader interface."""

    def __init__(self, dataset, part):
        self.dataset = dataset
        self.start = part.start
        self.index = dataset.index[part]
        self.physical_params_idx = dataset.physical_params_idx

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        return self.dataset[self.start + index]


def evaluate_saved(data, checkpoint, device, output, *, final, rank, world_size):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = saved["config"]
    seed_everything(cfg["seed"])
    encoder = Encoder(**encoder_options(cfg["model"])).to(device).requires_grad_(False).eval()
    encoder.load_state_dict(saved["encoder"])
    normalize = ChannelNormalization(saved["stats"], device)
    train = cfg["train"]
    bf16 = train["bf16"] and device.type == "cuda" and torch.cuda.is_bf16_supported()
    output = Path(output)
    if (final or output.suffix == ".npz") and output.exists():
        raise FileExistsError(output)
    data_splits = score.SPLITS if final else ("train", "val")
    splits = {}
    for split in data_splits:
        dataset = Observations(data, split, labels=True)
        shard = ObservationShard(dataset, rank_slice(len(dataset), rank, world_size))
        local = torch.empty((0, cfg["model"]["latent_dim"]), dtype=torch.float32, device=device)
        if len(shard):
            features, _ = extract(encoder, shard, normalize, device, train["eval_batch"], train["workers"], bf16)
            local = features["embeddings"].to(device)
        gathered = gather_rows(local, len(dataset), world_size)
        if rank == 0:
            ids, labels = row_labels(dataset)
            splits[split] = {"embeddings": gathered.cpu(), "ids": ids, "labels": torch.from_numpy(labels)}
    if rank != 0:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    if final:
        write_embedding_archive(output, FRAMES, splits)
        print(f"Wrote official embedding archive to {output}", flush=True)
    else:
        result = validation_report({s: d["embeddings"] for s, d in splits.items()},
                                   {s: d["labels"] for s, d in splits.items()})
        if output.suffix == ".npz":
            arrays = {"num_frames": np.asarray(FRAMES, dtype=np.int64)}
            for split, row in splits.items():
                arrays[f"X_{split}"] = row["embeddings"].numpy()
                arrays[f"y_{split}"] = row["labels"].numpy()
                arrays[f"ids_{split}"] = np.asarray(row["ids"])
            atomic_npz(output, **arrays)
            output = output.with_suffix(".json")
        save_report(output, result)
        print(f"Wrote train/validation probe report to {output}", flush=True)
