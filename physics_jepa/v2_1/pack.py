"""Pack normalized, CPU-resized Active Matter frames for V2.1."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch

from physics_jepa.v1.config import read_config as read_v1_config
from physics_jepa.v1.data import FRAMES, RESOLUTION, Observations, raw_frames, resize_frames
from physics_jepa.v1.evaluation import row_labels, save_report
from physics_jepa.v1.frame_cache import CHUNK_FRAMES, _check_source
from physics_jepa.v1.preprocess import atomic_npz, fit_normalization, prepare

from .data import PACK_VERSION, SPLITS, TRAJECTORY_FRAMES, Pack


def source_identity(dataset):
    return {file: {"size": size, "mtime_ns": mtime, "layout": list(layout)}
            for file, (_, size, mtime, _, layout) in dataset.shards.items()}


def code_identity():
    root = Path(__file__).resolve().parents[1]
    paths = ("v2_1/pack.py", "v2_1/data.py", "v1/preprocess.py", "v1/data.py", "v1/anchors.py",
             "v1/frame_cache.py", "data.py", "../configs/v1/default.yaml")
    return {path: sha256((root / path).read_bytes()).hexdigest() for path in paths}


def pack_trajectory(job, *, dataset, frames, mean, scale, weights, verify_sample):
    index, (file, obj) = job
    source = dataset.shards[file]
    sums = np.zeros((2, 11))
    squares = np.zeros_like(sums)
    error = 0.
    with h5py.File(source[0], "r") as handle, torch.inference_mode():
        for start in range(0, TRAJECTORY_FRAMES, CHUNK_FRAMES):
            end = min(start + CHUNK_FRAMES, TRAJECTORY_FRAMES)
            raw = raw_frames(handle, obj, start, end)
            normalized = (resize_frames(raw).float() - mean) / scale
            slice_ = frames[index, start:end]
            slice_[:] = normalized.numpy()
            if not np.isfinite(slice_).all():
                raise ValueError(f"Nonfinite {dataset.split} frames in {file}:{obj}:{start}")
            if weights is not None:
                values = slice_.astype(np.float64)
                frame_sums = values.sum((-2, -1))
                frame_squares = np.square(values).sum((-2, -1))
                sums[0] += frame_sums.sum(0)
                squares[0] += frame_squares.sum(0)
                sums[1] += (frame_sums * weights[start:end, None]).sum(0)
                squares[1] += (frame_squares * weights[start:end, None]).sum(0)
        for start in verify_sample.get(index, ()):
            recompute = (resize_frames(raw_frames(handle, obj, start, start + 1)).float() - mean) / scale
            error = max(error, np.abs(frames[index, start].astype(np.float32) - recompute[0].numpy()).max().item())
    return sums, squares, error


def write_split(dataset, output, stats, dtype, workers):
    trajectories = list(dict.fromkeys((file, obj) for file, obj, _ in dataset.index))
    if any(layout[1] != TRAJECTORY_FRAMES for _, _, _, _, layout in dataset.shards.values()):
        raise ValueError(f"Expected {TRAJECTORY_FRAMES} frames per {dataset.split} trajectory")
    if not trajectories:
        raise ValueError(f"No trajectories in {dataset.split}")
    ids, labels = row_labels(dataset)
    checks = {}
    rng = np.random.default_rng(7)
    for draw in rng.choice(len(trajectories) * TRAJECTORY_FRAMES, size=8, replace=False):
        index, start = divmod(int(draw), TRAJECTORY_FRAMES)
        checks.setdefault(index, []).append(start)

    weights = None
    if dataset.split == "train":
        weights = np.zeros(TRAJECTORY_FRAMES, dtype=np.float64)
        for offset in range(FRAMES):
            weights[offset:offset + TRAJECTORY_FRAMES - 2 * FRAMES + 1] += 1
    shape = (len(trajectories), TRAJECTORY_FRAMES, 11, RESOLUTION, RESOLUTION)
    mean = torch.tensor(stats["channel_mean"])[None, :, None, None]
    scale = torch.tensor(stats["channel_scale"])[None, :, None, None]
    verification = {}
    for shard in dataset.shards.values():
        _check_source(shard)
    with TemporaryDirectory(dir=output, prefix=".packing-") as directory:
        temporary = Path(directory) / "frames.npy"
        frames = np.lib.format.open_memmap(temporary, mode="w+", dtype=dtype, shape=shape)
        pack = partial(pack_trajectory, dataset=dataset, frames=frames, mean=mean, scale=scale,
                       weights=weights, verify_sample=checks)
        sums, squares = np.zeros((2, 11)), np.zeros((2, 11))
        worst = 0.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for index, (total, total_squared, error) in enumerate(pool.map(pack, enumerate(trajectories)), 1):
                sums += total
                squares += total_squared
                worst = max(worst, error)
                if index % 10 == 0 or index == len(trajectories):
                    print(f"{dataset.split}: packed {index}/{len(trajectories)} trajectories", flush=True)
        del pack
        frames.flush()
        del frames
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        verification["max_abs_error_vs_fp32"] = worst
        verification["fp32_recomputed_frames"] = 8
        if weights is not None:
            count = np.array([TRAJECTORY_FRAMES, weights.sum()])[:, None] * len(trajectories) * RESOLUTION**2
            packed_mean = sums / count
            packed_std = np.sqrt(np.maximum(squares / count - packed_mean**2, 0))
            for i, name in enumerate(("all_frames", "official_contexts")):
                verification[name] = {"mean": packed_mean[i].tolist(), "std": packed_std[i].tolist()}
            keep = ~np.isin(np.arange(11), stats["channel_degenerate"])
            if not (np.all(np.abs(packed_mean[1]) < 0.005)
                    and np.all(np.abs(packed_std[1, keep] - 1) < 0.005)):
                raise ValueError(f"Packed official train moments differ from V1 normalization: {verification}")
        for shard in dataset.shards.values():
            _check_source(shard)
        atomic_npz(output / f"{dataset.split}-labels.npz", ids=np.asarray(ids), labels=labels)
        temporary.replace(output / f"{dataset.split}.npy")
    print(json.dumps({"split": dataset.split, "verification": verification}), flush=True)
    return {"shape": list(shape), "trajectories": trajectories, "ids": ids,
            "shards": source_identity(dataset), "verification": verification}


def build_pack(data, output, splits=SPLITS, *, workers=4, dtype="float16"):
    data, output = Path(data).resolve(), Path(output).resolve()
    if not splits or not set(splits) <= set(SPLITS) or len(splits) != len(set(splits)):
        raise ValueError("Pack each of train and valid at most once. Test stays in raw HDF5.")
    if output.is_relative_to(data) or workers < 1 or dtype not in ("float16", "float32"):
        raise ValueError("Invalid pack destination, worker count or dtype")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        train = Observations(data, "train")
        provenance = {"version": PACK_VERSION, "dtype": dtype, "code_version": code_identity(),
                      "torch": str(torch.__version__), "train_shards": source_identity(train)}
        meta_path = output / "meta.json"
        if meta_path.exists():
            previous = Pack(output)
            meta = previous.meta
            if any(meta[key] != value for key, value in provenance.items()):
                raise ValueError("Existing pack has different source, code, dtype or runtime")
        else:
            config = {**read_v1_config("default")["anchors"], "bank": "none"}
            with TemporaryDirectory(dir=output, prefix=".channel-stats-") as cache:
                tables, channels = prepare(train, Path(cache), config, workers, with_channels=True)
            for shard in train.shards.values():
                _check_source(shard)
            stats = fit_normalization(train, tables, channels, config)
            meta = {**provenance, "splits": {}, **{
                key: stats[key].tolist() if isinstance(stats[key], torch.Tensor) else stats[key]
                for key in ("channel_mean", "channel_scale", "channel_degenerate")
            }}

        for split in splits:
            dataset = Observations(data, split, labels=True)
            if split == "train" and source_identity(dataset) != provenance["train_shards"]:
                raise ValueError("Train shards changed after channel fitting")
            if split in meta["splits"]:
                if meta["splits"][split]["shards"] != source_identity(dataset):
                    raise ValueError(f"Existing {split} split has different source shards")
                previous.memmap(split)
                previous.labels(split)
                print(f"{split}: reusing complete pack", flush=True)
                continue
            meta["splits"][split] = write_split(dataset, output, meta, dtype, workers)
            save_report(meta_path, meta)


def add_arguments(parser):
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    torch.set_num_threads(1)
    build_pack(args.data, args.output, args.splits, workers=args.workers, dtype=args.dtype)


if __name__ == "__main__":
    main()
