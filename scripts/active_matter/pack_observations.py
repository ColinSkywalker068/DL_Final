"""Pack native-grid V1 observations for each V2.1 train trajectory, start, and D4 ID."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from physics_jepa.v1.anchors import ANCHOR_VERSION, COMPONENTS, FIELD_PATHS, NAMES, PhysicsAnchors
from physics_jepa.v1.config import read_config
from physics_jepa.v1.data import FRAMES, raw_frames, read_grid, sample_id
from physics_jepa.v1.preprocess import atomic_npz
from physics_jepa.v2_1.d4 import D4_ORDER, channel_action
from physics_jepa.v2_1.data import TRAJECTORY_FRAMES, Pack


# Each row is (k, reflected), indexed by the sampler's ID 4 * reflected + k.
# Apply k quarter-turns, then flip the first spatial axis when reflected is 1.
D4_ELEMENTS = tuple((group % 4, group // 4) for group in range(D4_ORDER))
STARTS = np.arange(TRAJECTORY_FRAMES - FRAMES + 1)
FRAME_BATCH = 8


@torch.no_grad()
def trajectory_observations(read, frame_count, physical):
    """Return [start, D4 ID, anchor] from a reader of native [time, channel, x, y] blocks."""
    moments = [[] for _ in D4_ELEMENTS]
    changes = [[] for _ in D4_ELEMENTS]
    actions = [channel_action(k, reflected) for k, reflected in D4_ELEMENTS]
    signs = [torch.tensor(sign, dtype=torch.float32)[None, :, None, None] for _, sign in actions]
    for start in range(0, frame_count, FRAME_BATCH):
        # Preserve the consecutive-frame change that crosses a block boundary.
        raw = read(max(0, start - 1), min(start + FRAME_BATCH, frame_count)).float()
        for group, (k, reflected) in enumerate(D4_ELEMENTS):
            frames = raw
            if group != 0:
                frames = raw[:, actions[group][0]].rot90(k, (-2, -1))
                if reflected:
                    frames = frames.flip((-2,))
                frames.mul_(signs[group])
            frame_rows, pair_rows = physical.frame_statistics(frames)
            moments[group].append(frame_rows[int(start > 0):])
            changes[group].append(pair_rows)
    return torch.stack([physical.windows(torch.cat(m), torch.cat(c))
                        for m, c in zip(moments, changes, strict=True)], dim=1)


def read_trajectory(row, *, train, config):
    file, obj = row
    if Path(file).name != file:
        raise ValueError(f"Expected a shard basename, got {file!r}")
    with h5py.File(train / file, "r") as handle:
        grid = read_grid(handle)
        layout = handle[FIELD_PATHS[0]].shape
        if (layout[1:] != (TRAJECTORY_FRAMES, *grid.shape) or grid.shape[0] != grid.shape[1]
                or len(handle["dimensions/time"]) != TRAJECTORY_FRAMES or not 0 <= obj < layout[0]):
            raise ValueError(f"Unexpected native grid or trajectory in {file}:{obj}")
        for field, components in zip(FIELD_PATHS, COMPONENTS, strict=True):
            if handle[field].shape != (*layout, *components):
                raise ValueError(f"Unexpected shape for {field} in {file}")
        physical = PhysicsAnchors(grid.dx, grid.dy, grid.dt, config["cutoff"], config["trace_floor"])
        values = trajectory_observations(partial(raw_frames, handle, obj), TRAJECTORY_FRAMES, physical).numpy()
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite observations in {file}:{obj}")
    return values


def build_observation_pack(data, pack, output, *, workers=4):
    data = Path(data)
    dataset = data / "active_matter" if (data / "active_matter").is_dir() else data
    train = dataset / "data" / "train"
    pack = Pack(pack)
    rows = [tuple(row) for row in pack.meta["splits"]["train"]["trajectories"]]
    if not rows or len(set(rows)) != len(rows):
        raise ValueError("Expected a nonempty train pack with distinct trajectories")
    if workers < 1:
        raise ValueError("Expected at least one worker")

    config = read_config("default")["anchors"]
    read = partial(read_trajectory, train=train, config=config)
    raw = np.empty((len(rows), len(STARTS), D4_ORDER, len(NAMES)), dtype=np.float32)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, values in enumerate(pool.map(read, rows), 1):
            raw[index - 1] = values
            if index % 10 == 0 or index == len(rows):
                print(f"Computed observations for {index}/{len(rows)} train trajectories", flush=True)

    identity = raw[:, :, 0]
    mean = identity.mean((0, 1), dtype=np.float64)
    std = identity.std((0, 1), dtype=np.float64)
    # V1 excludes columns at or below the floor. Preserve all 12 output columns
    # and only center those degenerate columns, with no small-variance amplification.
    scale = np.where(std > config["std_floor"], std, 1)
    observations = ((raw - mean) / scale).astype(np.float32)
    if not np.isfinite(observations).all():
        raise ValueError("Nonfinite standardized observations")
    atomic_npz(output, observations=observations, raw_mean=mean, raw_std=std, names=np.asarray(NAMES),
               starts=STARTS, d4_elements=np.asarray(D4_ELEMENTS), anchor_version=ANCHOR_VERSION,
               pack_identity=pack.identity, trajectories=np.asarray([sample_id(row) for row in rows]))
    print(f"Wrote {output} with shape {observations.shape}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="The Well data root or active_matter directory")
    parser.add_argument("--pack", type=Path, required=True, help="V2.1 frame pack directory")
    parser.add_argument("--output", type=Path, required=True, help="Destination .npz file")
    parser.add_argument("--workers", type=int, default=4, help="CPU trajectory workers")
    args = parser.parse_args()
    torch.set_num_threads(1)
    build_observation_pack(args.data, args.pack, args.output, workers=args.workers)


if __name__ == "__main__":
    main()
