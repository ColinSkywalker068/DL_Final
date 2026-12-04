"""Official observations, label-free trajectory sampling and raw frame I/O."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Sampler

from physics_jepa.data import WellDatasetForJEPA

from .anchors import COMPONENTS, FIELD_PATHS


FRAMES = 4
RESOLUTION = 224


@dataclass(frozen=True)
class Grid:
    dx: float
    dy: float
    dt: float
    shape: tuple


def read_grid(handle):
    dimensions = handle["dimensions"]
    if tuple(dimensions.attrs["spatial_dims"]) != ("x", "y"):
        raise ValueError("Unexpected Active Matter spatial axis order")
    if {bc.attrs["bc_type"] for bc in handle["boundary_conditions"].values()} != {"PERIODIC"}:
        raise ValueError("V1 requires periodic spatial boundaries")

    def spacing(axis):
        coordinates = dimensions[axis][:]
        steps = np.diff(coordinates)
        if not np.allclose(steps, steps.mean(), atol=1e-6) or steps.mean() <= 0:
            raise ValueError(f"Nonuniform coordinates for {axis}")
        return len(coordinates), float(steps.mean())

    nx, _ = spacing("x")
    ny, _ = spacing("y")
    _, dt = spacing("time")
    length = float(handle["scalars/L"][()])
    for axis in ("x", "y"):
        if not np.isclose(dimensions[axis][-1] - dimensions[axis][0], length):
            raise ValueError(f"Unexpected stored spatial extent for {axis}")
    # The simulation's periodic mesh has N distinct sites on [0, L).
    # The HDF5 export labels them with N endpoint-inclusive coordinates.
    return Grid(length / nx, length / ny, dt, (nx, ny))


def raw_frames(handle, obj, start, end):
    """Read consecutive native frames in the official loader's component order."""
    x = np.concatenate([
        handle[path][obj, start:end].reshape(end - start, *handle[path].shape[2:4], -1)
        for path in FIELD_PATHS
    ], axis=-1)
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


def resize_frames(frames):
    if frames.shape[-2:] == (RESOLUTION, RESOLUTION):
        return frames
    return torch.nn.functional.interpolate(
        frames, size=(RESOLUTION, RESOLUTION), mode="bilinear", align_corners=False,
    )


def sample_id(row):
    return ":".join(map(str, row))


class Observations(WellDatasetForJEPA):
    def __init__(self, root, split, *, labels=False, anchors=None, frame_cache=None):
        super().__init__(root, FRAMES, split, stride=1, resolution=(RESOLUTION, RESOLUTION),
                         context_only=True, include_labels=labels, rdcc_nbytes=8 * 1024**2)
        if self._field_paths != FIELD_PATHS or tuple(self._comp_shapes) != COMPONENTS:
            raise ValueError("Unexpected Active Matter field schema")
        self.anchors = anchors
        self.shards = {}
        for path in sorted(Path(self.data_dir).iterdir()):
            if path.suffix not in (".h5", ".hdf5"):
                continue
            with h5py.File(path, "r") as handle:
                grid = read_grid(handle)
                layout = handle[FIELD_PATHS[0]].shape
                if layout[2:] != grid.shape or len(handle["dimensions/time"]) != layout[1]:
                    raise ValueError(f"Inconsistent physical coordinates in {path}")
                for name, components in zip(FIELD_PATHS, COMPONENTS, strict=True):
                    if handle[name].shape != (*layout, *components):
                        raise ValueError(f"Unexpected shape for {name} in {path}")
                stat = path.stat()
                self.shards[path.name] = (str(path.resolve()), stat.st_size, stat.st_mtime_ns, grid, layout)
        if not set(row[0] for row in self.index) <= self.shards.keys():
            raise ValueError("Expected official shards directly in each split directory")
        self.frame_cache = None
        if frame_cache is not None:
            from .frame_cache import FrameCache

            self.frame_cache = FrameCache(self, frame_cache)

    def _resized_frames(self, file, obj, start, end):
        if self.frame_cache is not None:
            return self.frame_cache.frames(file, obj, start, end)
        handle, _ = self._open_file(file)
        return resize_frames(raw_frames(handle, obj, start, end))

    def __getitem__(self, request):
        if isinstance(request, int):
            if self.frame_cache is None:
                return super().__getitem__(request)
            file, obj, start = self.index[request]
            clip = self._resized_frames(file, obj, start, start + FRAMES)
            result = {"context": clip.transpose(0, 1).contiguous()}
            if self.include_labels:
                result["physical_params"] = torch.tensor(self.physical_params_idx[file], dtype=torch.float32)
            return result
        index, longer, shifts = request
        file, obj, start = self.index[index]
        horizons = (0, 4, longer) if longer else (0, 4)
        immediate = self._resized_frames(file, obj, start, start + 8)
        clips = {h: immediate[h:h + FRAMES].transpose(0, 1) for h in (0, 4)}
        if longer:
            clip = self._resized_frames(file, obj, start + longer, start + longer + FRAMES)
            clips[longer] = clip.transpose(0, 1)
        targets = {} if self.anchors is None else {
            h: self.anchors[(file, obj)][start + h] for h in horizons
        }
        return clips, targets, shifts


def shifted(clip, displacement):
    return clip.roll(displacement, dims=(-2, -1)) if displacement != (0, 0) else clip


class TrajectorySampler:
    """Each update is determined by its seed and index, independent of worker prefetch."""

    def __init__(self, index, batch_size, seed, longer, augment, resolution, read_batch, *, shifted_views=2):
        groups = defaultdict(list)
        for index_position, (file, obj, start) in enumerate(index):
            groups[(file, obj)].append((start, index_position))
        self.groups = [sorted(rows) for rows in groups.values()]
        if not 2 <= batch_size <= len(self.groups):
            raise ValueError(f"Need 2–{len(self.groups)} distinct trajectories per update, got {batch_size}")
        self.batch_size, self.seed = batch_size, seed
        self.longer, self.augment, self.shifted_views = longer, augment, shifted_views
        self.resolution, self.read_batch = resolution, read_batch

    def plan(self, update):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, update]))
        plan = []
        for choice in rng.choice(len(self.groups), self.batch_size, replace=False):
            rows = self.groups[choice]
            start, index = rows[rng.integers(len(rows))]
            valid = [h for h in (8, 16) if start + h - 4 <= rows[-1][0]]
            horizon = int(rng.choice(valid)) if self.longer and valid else 0
            shifts = ((0, 0),)
            if self.augment:
                # Keep the same context, horizon and first translation for one- and two-view runs.
                shifts = tuple(map(tuple, rng.integers(0, self.resolution, (2, 2)).tolist()))[:self.shifted_views]
            plan.append((index, horizon, shifts))
        return plan

    def batches(self, start, stop):
        for update in range(start, stop):
            plan = self.plan(update)
            for i in range(0, len(plan), self.read_batch):
                yield plan[i:i + self.read_batch]


class ReadBatches(Sampler):
    def __init__(self, trajectory_sampler, start, stop):
        self.trajectory_sampler, self.start, self.stop = trajectory_sampler, start, stop

    def __iter__(self):
        return self.trajectory_sampler.batches(self.start, self.stop)


def keep_examples(examples):
    return examples
