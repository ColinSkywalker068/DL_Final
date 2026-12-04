"""Fit training-only statistics and cache one anchor row per native clip start."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from importlib import import_module
import inspect
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
import torch

from .anchors import ANCHOR_VERSION, NAMES, PhysicsAnchors
from .data import FRAMES, RESOLUTION, raw_frames, resize_frames


PREPROCESS_VERSION = 1


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.savez(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def generic_extractor(config):
    reference = config.get("generic_extractor")
    if not reference:
        raise ValueError("Set anchors.generic_extractor to module:function for the original 143-dimensional bank")
    module, name = reference.split(":")
    extractor = getattr(import_module(module), name)
    source = Path(inspect.getfile(extractor)).read_bytes()
    return extractor, sha256(source).hexdigest()


def _cache_trajectory(job, cache_dir, config):
    file, obj, shard, split, with_channels = job
    path, size, mtime, grid, layout = shard
    bank = config["bank"]
    extractor, implementation = (None, ANCHOR_VERSION)
    if bank == "generic143":
        extractor, implementation = generic_extractor(config)
    key = (PREPROCESS_VERSION, implementation, path, size, mtime, split, file, obj,
           grid.__dict__, FRAMES, RESOLUTION, config, with_channels)
    digest = sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    destination = cache_dir / split / f"{digest}.npz"
    if destination.is_file():
        return (file, obj), destination

    physical = PhysicsAnchors(grid.dx, grid.dy, grid.dt, config["cutoff"], config["trace_floor"])
    moments, changes, anchors = [], [], []
    sums = torch.zeros(11, dtype=torch.float64)
    squares = torch.zeros_like(sums)
    count = 0
    # Official context starts cover [0, T-8]. Weight each frame by its occurrence count.
    weights = torch.zeros(layout[1], dtype=torch.float64)
    for offset in range(FRAMES):
        weights[offset:offset + layout[1] - 7] += 1

    with h5py.File(path, "r") as handle, torch.no_grad():
        if bank == "generic143":
            raw = raw_frames(handle, obj, 0, layout[1])
            for start in range(layout[1] - FRAMES + 1):
                clip = raw[start:start + FRAMES].transpose(0, 1)
                row = torch.as_tensor(extractor(clip, grid), dtype=torch.float32)
                if row.shape != (143,):
                    raise ValueError("The original anchor extractor must return shape (143,)")
                anchors.append(row)
            del raw
        for start in range(0, layout[1], 8):
            end = min(start + 8, layout[1])
            if bank != "physics" and not with_channels:
                break
            frames = raw_frames(handle, obj, max(0, start - 1), end)
            if bank == "physics":
                frame_rows, pair_rows = physical.frame_statistics(frames)
                moments.append(frame_rows[int(start > 0):])
                changes.append(pair_rows)
            if with_channels:
                resized = resize_frames(frames[int(start > 0):]).double()
                weight = weights[start:end, None]
                sums += (resized.sum((-2, -1)) * weight).sum(0)
                squares += (resized.square().sum((-2, -1)) * weight).sum(0)
                count += int(weight.sum()) * RESOLUTION**2

    table = np.empty((0, 0), dtype=np.float32)
    if bank == "physics":
        table = physical.windows(torch.cat(moments), torch.cat(changes)).numpy()
    elif bank == "generic143":
        table = torch.stack(anchors).numpy()
    if not all(np.isfinite(x).all() for x in (table, sums.numpy(), squares.numpy())):
        raise ValueError(f"Nonfinite physical measurements in {file}:{obj}")
    atomic_npz(destination, anchors=table, sums=sums.numpy(), squares=squares.numpy(), count=count)
    return (file, obj), destination


def prepare(dataset, cache_dir, config, workers=4, *, with_channels=False, stopped=None):
    jobs = [(file, obj, dataset.shards[file], dataset.split, with_channels)
            for file, obj in dict.fromkeys((f, o) for f, o, _ in dataset.index)]
    execute = partial(_cache_trajectory, cache_dir=Path(cache_dir), config=config)
    tables, sums, squares, count = {}, np.zeros(11), np.zeros(11), 0
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        for i, (identity, path) in enumerate(pool.map(execute, jobs), 1):
            if stopped and stopped():
                raise InterruptedError("Stopped during trajectory preprocessing")
            with np.load(path) as cached:
                tables[identity] = cached["anchors"]
                sums += cached["sums"]
                squares += cached["squares"]
                count += int(cached["count"])
            if i % 25 == 0 or i == len(jobs):
                print(f"{dataset.split} preprocessing {i}/{len(jobs)} trajectories", flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if with_channels:
        mean = sums / count
        std = np.sqrt(np.maximum(squares / count - mean**2, 0))
        return tables, (mean, std)
    return tables, None


def transform_anchors(values, kind):
    if kind == "none":
        return values
    if kind == "signed_log1p":
        return np.sign(values) * np.log1p(np.abs(values))
    raise ValueError(f"Unknown anchor transform {kind}")


def official_anchor_rows(dataset, tables):
    return np.stack([tables[(f, o)][t] for f, o, t in dataset.index])


def fit_normalization(dataset, tables, channel_stats, config):
    channel_mean, channel_std = channel_stats
    channel_degenerate = channel_std <= config["std_floor"]
    stats = {
        "channel_mean": torch.tensor(channel_mean, dtype=torch.float32),
        "channel_scale": torch.tensor(np.where(channel_degenerate, 1, channel_std), dtype=torch.float32),
        "channel_degenerate": np.flatnonzero(channel_degenerate).tolist(),
        "anchor_names": [],
    }
    bank = config["bank"]
    if bank != "none":
        values = transform_anchors(official_anchor_rows(dataset, tables), config["transform"])
        mean, std = values.mean(0, dtype=np.float64), values.std(0, dtype=np.float64)
        names = NAMES if bank == "physics" else [f"generic_{i:03d}" for i in range(143)]
        keep = std > config["std_floor"]
        if not keep.any():
            raise ValueError("All training anchor dimensions are degenerate")
        stats.update(
            anchor_keep=keep.tolist(),
            anchor_mean=torch.tensor(mean[keep], dtype=torch.float32),
            anchor_scale=torch.tensor(std[keep], dtype=torch.float32),
            anchor_names=[name for name, selected in zip(names, keep, strict=True) if selected],
            anchor_degenerate=[name for name, selected in zip(names, keep, strict=True) if not selected],
        )
    return stats


def standardize_tables(tables, stats, transform):
    if not stats["anchor_names"]:
        return None
    return {
        key: (torch.from_numpy(transform_anchors(values[:, stats["anchor_keep"]], transform))
              - stats["anchor_mean"]) / stats["anchor_scale"]
        for key, values in tables.items()
    }
