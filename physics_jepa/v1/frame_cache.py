"""Build and read immutable, memory-mapped V1 resized frame caches."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
import torch

from .anchors import COMPONENTS, FIELD_PATHS
from .data import RESOLUTION, Observations, raw_frames, resize_frames


CACHE_VERSION = 1
DTYPE = np.dtype("<f4")
FRAME_SHAPE = (sum(int(np.prod(shape)) for shape in COMPONENTS), RESOLUTION, RESOLUTION)
CHUNK_FRAMES = 8


def _split_dir(dataset, cache_root):
    if dataset.split not in ("train", "valid"):
        raise ValueError(f"Frame caches support train and valid splits, got {dataset.split}")
    return Path(cache_root).resolve() / dataset.split


def _identity(dataset):
    return {
        "version": CACHE_VERSION,
        "split": dataset.split,
        "dtype": DTYPE.str,
        "frame_shape": list(FRAME_SHAPE),
        "field_paths": list(FIELD_PATHS),
        "components": [list(shape) for shape in COMPONENTS],
        "resize": {"device": "cpu", "mode": "bilinear", "align_corners": False},
        "torch": str(torch.__version__),
        "shards": {
            file: {
                "path": path,
                "size": size,
                "mtime_ns": mtime,
                "layout": list(layout),
                "grid": {**asdict(grid), "shape": list(grid.shape)},
            }
            for file, (path, size, mtime, grid, layout) in dataset.shards.items()
        },
    }


def _identity_json(identity):
    return json.dumps(identity, sort_keys=True, indent=2) + "\n"


def _trajectories(dataset, split_dir, identity):
    generation = split_dir / sha256(_identity_json(identity).encode()).hexdigest()
    return {
        (file, obj): (generation / f"{shard_number:04d}-{obj:04d}.npy", (layout[1], *FRAME_SHAPE))
        for shard_number, (file, (_, _, _, _, layout)) in enumerate(sorted(dataset.shards.items()))
        for obj in range(layout[0])
    }


def _open_trajectory(path, shape):
    try:
        frames = np.load(path, mmap_mode="r", allow_pickle=False)
        if (not isinstance(frames, np.memmap) or frames.shape != shape
                or frames.dtype != DTYPE or not frames.flags.c_contiguous):
            raise ValueError("incompatible shape, dtype or order")
    except (OSError, ValueError, EOFError) as error:
        raise ValueError(f"Invalid frame cache trajectory {path}: {error}") from error
    return frames


class FrameCache:
    def __init__(self, dataset, cache_root):
        split_dir = _split_dir(dataset, cache_root)
        manifest_path = split_dir / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, ValueError) as error:
            raise ValueError(f"Missing or invalid frame cache manifest {manifest_path}: {error}") from error
        identity = _identity(dataset)
        if manifest != identity:
            raise ValueError(f"Frame cache identity does not match observations for {manifest_path}")
        self._trajectories = _trajectories(dataset, split_dir, identity)
        for path, shape in self._trajectories.values():
            _open_trajectory(path, shape)

    def frames(self, file, obj, start, end):
        path, shape = self._trajectories[(file, obj)]
        if not 0 <= start <= end <= shape[0]:
            raise IndexError(f"Frame slice [{start}:{end}] exceeds {shape[0]} frames for {file}:{obj}")
        cached = _open_trajectory(path, shape)
        # DataLoader workers must share only this clip, and downstream consumers may mutate it.
        return torch.from_numpy(np.array(cached[start:end], dtype=np.float32, order="C", copy=True))


def _check_source(shard):
    path, size, mtime, _, _ = shard
    stat = Path(path).stat()
    if (stat.st_size, stat.st_mtime_ns) != (size, mtime):
        raise ValueError(f"Source shard changed while preparing the frame cache: {path}")


def _build_trajectory(job):
    source, obj, destination, shape = job
    if destination.is_file():
        try:
            _open_trajectory(destination, shape)
        except ValueError:
            pass
        else:
            return
    _check_source(source)
    with NamedTemporaryFile(dir=destination.parent, prefix=".partial-", delete=False) as output:
        temporary = Path(output.name)
        try:
            np.lib.format.write_array_header_1_0(
                output, {"descr": DTYPE.str, "fortran_order": False, "shape": shape}
            )
            output.flush()
            with h5py.File(source[0], "r") as handle, torch.inference_mode():
                for start in range(0, shape[0], CHUNK_FRAMES):
                    end = min(start + CHUNK_FRAMES, shape[0])
                    resized = resize_frames(raw_frames(handle, obj, start, end))
                    resized.numpy().astype(DTYPE, copy=False).tofile(output)
            output.flush()
            os.fsync(output.fileno())
            _check_source(source)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def build_frame_cache(dataset, cache_root, workers=6):
    """Build a split once, reusing complete trajectories after an interrupted build."""
    if workers < 1:
        raise ValueError("Frame cache workers must be positive")
    split_dir = _split_dir(dataset, cache_root)
    source_root = Path(dataset.data_dir).parent.parent.resolve()
    if split_dir.resolve().is_relative_to(source_root):
        raise ValueError(f"Frame cache output must be outside the source data: {split_dir}")
    split_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = split_dir / "manifest.json"
    with (split_dir / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if manifest_path.exists():
            cache = FrameCache(dataset, cache_root)
            print(f"{dataset.split} frame cache already complete at {split_dir}", flush=True)
            return cache
        identity = _identity(dataset)
        jobs = [(dataset.shards[file], obj, path, shape)
                for (file, obj), (path, shape) in _trajectories(dataset, split_dir, identity).items()]
        generation = jobs[0][2].parent
        generation.mkdir(exist_ok=True)
        for temporary in generation.glob(".partial-*"):
            temporary.unlink()
        print(f"{dataset.split} caching {len(jobs)} trajectories to {split_dir}", flush=True)

        def report(completed):
            for index, _ in enumerate(completed, 1):
                if index % 10 == 0 or index == len(jobs):
                    print(f"{dataset.split} frame cache {index}/{len(jobs)} trajectories", flush=True)

        if workers == 1:
            report(map(_build_trajectory, jobs))
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
                report(pool.map(_build_trajectory, jobs))
        for shard in dataset.shards.values():
            _check_source(shard)

        with NamedTemporaryFile(mode="w", dir=split_dir, delete=False) as output:
            temporary = Path(output.name)
            try:
                output.write(_identity_json(identity))
                output.flush()
                os.fsync(output.fileno())
                temporary.replace(manifest_path)
            finally:
                temporary.unlink(missing_ok=True)
    return FrameCache(dataset, cache_root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Active Matter dataset root")
    parser.add_argument("--output", type=Path, required=True, help="Frame cache root")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    for split in ("train", "valid"):
        build_frame_cache(Observations(args.data, split), args.output, args.workers)


if __name__ == "__main__":
    main()
