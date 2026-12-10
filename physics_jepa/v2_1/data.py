"""Stateless clip plans and indexed clips from a resident frame pack."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from physics_jepa.v1.data import FRAMES, RESOLUTION
from physics_jepa.v1.model import HORIZONS

from .replicas import SoftPartnerTable


PACK_VERSION = 1
TRAJECTORY_FRAMES = 81
MAX_CLIP_START = TRAJECTORY_FRAMES - FRAMES
MAX_START = MAX_CLIP_START - max(HORIZONS)
SPLITS = ("train", "valid")


@dataclass(frozen=True)
class Plan:
    clips: np.ndarray  # Copy-major, then 5 or 6 blocks of G rows (trajectory, start, dx, dy).
    h_idx: np.ndarray  # [G], index into HORIZONS shared across copies.


def rank_slice(count, rank, world_size):
    return slice(count * rank // world_size, count * (rank + 1) // world_size)


def validate_min_traj_gap(gap):
    if type(gap) is not int or not 0 <= gap <= MAX_START:
        raise ValueError(f"sampling.min_traj_gap must be an integer between 0 and {MAX_START}")


def validate_start_sampling(min_traj_gap, min_start):
    validate_min_traj_gap(min_traj_gap)
    if type(min_start) is not int or not 0 <= min_start <= MAX_START:
        raise ValueError(f"sampling.min_start must be an integer between 0 and {MAX_START}")
    if min_start + min_traj_gap > MAX_START:
        raise ValueError(f"sampling.min_start + sampling.min_traj_gap must be at most {MAX_START}")


def validate_early_sampling(early, min_traj_gap, min_start):
    if not isinstance(early, dict) or early.keys() != {"prob", "max_start"}:
        raise ValueError("sampling.early must specify prob and max_start")
    prob, max_start = early["prob"], early["max_start"]
    if type(prob) not in (int, float) or not 0 <= prob <= 1:
        raise ValueError("sampling.early.prob must be between 0 and 1")
    if type(max_start) is not int or not 1 <= max_start <= MAX_START + 1:
        raise ValueError(f"sampling.early.max_start must be an integer between 1 and {MAX_START + 1}")
    if prob and min_start:
        raise ValueError("sampling.early requires sampling.min_start=0 when prob is positive")
    if prob and any(max(t, MAX_START - t) < min_traj_gap for t in range(max_start)):
        raise ValueError("sampling.early requires a valid context at sampling.min_traj_gap for every early start")


def validate_replica_jitter(jitter):
    if type(jitter) is not int or not 0 <= jitter <= np.iinfo(np.int64).max:
        raise ValueError("sampling.replica_jitter must be a nonnegative int64 integer")


def validate_copies(copies):
    if type(copies) is not int or copies < 1:
        raise ValueError("sampling.copies must be a positive integer")


class TrajectorySampler:
    def __init__(self, trajectories, batch_size, seed, resolution=RESOLUTION, *, min_traj_gap=0, min_start=0,
                 replica_partners=None, replica_jitter=0, early=None, copies=1):
        if not 2 <= batch_size <= trajectories:
            raise ValueError(f"Need 2–{trajectories} distinct trajectories per update, got {batch_size}")
        validate_start_sampling(min_traj_gap, min_start)
        validate_replica_jitter(replica_jitter)
        validate_copies(copies)
        self.trajectories, self.batch_size, self.seed = trajectories, batch_size, seed
        self.resolution = resolution
        self.copies = copies
        self.replica_partners = replica_partners  # Validated train pack indices, in pack order.
        self.replica_jitter = replica_jitter
        self._start_pairs = None
        self._early_contexts = None
        if early is not None:
            validate_early_sampling(early, min_traj_gap, min_start)
        self._early = early if early is not None and early["prob"] else None
        if min_traj_gap or min_start:
            starts = np.arange(min_start, MAX_START + 1)
            allowed = np.abs(starts[:, None] - starts[None, :]) >= min_traj_gap
            self._start_pairs = min_start + np.argwhere(allowed)
            if self._early is not None:
                self._early_contexts = [starts[row] for row in allowed[:early["max_start"]]]

    def _legacy_plan(self, update):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, update]))
        G = self.batch_size
        trajectory = rng.choice(self.trajectories, G, replace=False)
        base, extra = divmod(G, len(HORIZONS))
        counts = np.full(len(HORIZONS), base)
        counts[(update + np.arange(extra)) % len(HORIZONS)] += 1
        h_idx = rng.permutation(np.repeat(np.arange(len(HORIZONS)), counts))
        h = np.asarray(HORIZONS)[h_idx]
        t, s = rng.integers(0, MAX_START + 1, size=(2, G))
        shifts = rng.integers(0, self.resolution, size=(5 * G, 2))
        if self._start_pairs is not None:
            # Draw after the legacy starts and shifts to preserve all other plan columns.
            t, s = self._start_pairs[rng.choice(len(self._start_pairs), size=G)].T
        if self._early is not None:
            early_rng = np.random.default_rng(np.random.SeedSequence([self.seed, update], spawn_key=(2,)))
            chosen = early_rng.random(G) < self._early["prob"]
            t[chosen] = early_rng.integers(self._early["max_start"], size=chosen.sum())
            if self._early_contexts is not None:
                s[chosen] = [early_rng.choice(self._early_contexts[start]) for start in t[chosen]]
        clips = np.column_stack((np.tile(trajectory, 5), np.concatenate((t, t, s, t + h, s + h)), shifts))
        return Plan(clips, h_idx), rng

    def _replica_rows(self, clips, rng, update):
        G = self.batch_size
        anchors, contexts = clips[:G], clips[2 * G:3 * G]
        table = self.replica_partners
        soft = isinstance(table, SoftPartnerTable)
        rows = table.neighbors if soft else table
        neighbors = [rows[index] for index in anchors[:, 0]]
        # Consume the legacy draws to preserve replica jitter and shifts for the same table.
        partners = [rng.choice(row) if row else index for row, index in zip(neighbors, anchors[:, 0], strict=True)]
        if soft:
            partner_rng = np.random.default_rng(np.random.SeedSequence([self.seed, update], spawn_key=(3,)))
            partners = [partner_rng.choice(row, p=table.probabilities(index)) if row else index
                        for row, index in zip(neighbors, anchors[:, 0], strict=True)]
        starts = anchors[:, 1]
        if self.replica_jitter:
            offsets = rng.integers(-self.replica_jitter, self.replica_jitter, size=len(anchors), endpoint=True)
            starts = starts + np.clip(offsets, -starts, MAX_CLIP_START - starts)
        starts = np.where([bool(row) for row in neighbors], starts, contexts[:, 1])
        shifts = rng.integers(0, self.resolution, size=(len(anchors), 2))
        return np.column_stack((partners, starts, shifts))

    def _augment_copy(self, clips, update, copy):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, update], spawn_key=(4, copy)))
        result = clips.copy()
        result[:, 2:4] = rng.integers(0, self.resolution, size=(len(clips), 2))
        return result

    def _with_copies(self, clips, update):
        if self.copies == 1:
            return clips
        return np.concatenate([clips, *(self._augment_copy(clips, update, copy) for copy in range(1, self.copies))])

    def plan(self, update):
        plan, rng = self._legacy_plan(update)
        clips = plan.clips
        if self.replica_partners is not None:
            clips = np.concatenate((clips, self._replica_rows(clips, rng, update)))
        return Plan(self._with_copies(clips, update), plan.h_idx)


class Pack:
    def __init__(self, root):
        self.root = Path(root)
        raw = (self.root / "meta.json").read_bytes()
        self.meta = json.loads(raw)
        if self.meta["version"] != PACK_VERSION:
            raise ValueError(f"Unsupported V2.1 pack version: {self.meta['version']}")
        self.identity = sha256(raw).hexdigest()
        self.stats = {key: torch.tensor(self.meta[key], dtype=torch.float32)
                      for key in ("channel_mean", "channel_scale")}
        if (any(val.shape != (11,) or not val.isfinite().all() for val in self.stats.values())
                or not self.stats["channel_scale"].gt(0).all()):
            raise ValueError("Invalid pack normalization")

    def memmap(self, split):
        entry = self.meta["splits"][split]
        frames = np.load(self.root / f"{split}.npy", mmap_mode="r", allow_pickle=False)
        if (list(frames.shape) != entry["shape"] or frames.dtype != np.dtype(self.meta["dtype"])
                or not frames.flags.c_contiguous or frames.shape[1:3] != (TRAJECTORY_FRAMES, 11)):
            raise ValueError(f"Incompatible frame array for {split}")
        return frames

    def labels(self, split):
        """Probe-only I/O. PackedSplit and TrajectorySampler do not open this file."""
        with np.load(self.root / f"{split}-labels.npz", allow_pickle=False) as rows:
            labels = rows["labels"]
            ids = self.meta["splits"][split]["ids"]
            if rows["ids"].tolist() != ids or labels.shape != (len(ids), 2) or not np.isfinite(labels).all():
                raise ValueError(f"Invalid probe labels for {split}")
        return labels


class PackedSplit:
    def __init__(self, pack, split, device, *, chunk_frames=64, stopped=None):
        entry = pack.meta["splits"][split]
        mapped = pack.memmap(split)
        shape = mapped.shape
        flat = mapped.reshape(-1, *shape[2:])
        dtype = torch.float16 if mapped.dtype == np.float16 else torch.float32
        frames = torch.empty((len(flat), *shape[2:]), dtype=dtype, device=device)
        for start in range(0, len(flat), chunk_frames):
            if stopped and start % (8 * chunk_frames) == 0 and stopped():
                raise InterruptedError(f"Signal while loading the {split} pack")
            source = torch.from_numpy(np.array(flat[start:start + chunk_frames], copy=True))
            frames[start:start + chunk_frames].copy_(source)
        self._set_frames(frames.view(shape))

        self.ids = entry["ids"]
        trajectories = {tuple(pair): index for index, pair in enumerate(entry["trajectories"])}
        rows = [sample.rsplit(":", 2) for sample in self.ids]
        self.windows = np.array([(trajectories[(f, int(o))], int(t), 0, 0) for f, o, t in rows], dtype=np.int64)
        if len(trajectories) != len(frames) // TRAJECTORY_FRAMES or len(set(self.ids)) != len(self.ids):
            raise ValueError(f"Invalid trajectory or window index for {split}")

    @classmethod
    def from_tensor(cls, frames):
        """Use normalized [trajectory, time, channel, height, width] data already in memory."""
        split = cls.__new__(cls)
        split._set_frames(frames)
        return split

    def _set_frames(self, frames):
        self.frames = frames
        self.offsets = torch.arange(FRAMES, device=frames.device)
        self.x = torch.arange(frames.shape[-2], device=frames.device)
        self.y = torch.arange(frames.shape[-1], device=frames.device)

    def clips(self, rows, *, shifted=True):
        if not len(rows):
            return self.frames.new_empty((0, self.frames.shape[2], FRAMES, *self.frames.shape[-2:]),
                                         dtype=torch.float32)
        indices = torch.as_tensor(rows, dtype=torch.long, device=self.frames.device)
        trajectory, start, dx, dy = indices.unbind(1)
        clip = self.frames[trajectory[:, None], start[:, None] + self.offsets]
        if shifted:
            height, width = clip.shape[-2:]
            x = (self.x - dx[:, None]).remainder(height)
            y = (self.y - dy[:, None]).remainder(width)
            # Each row uses the same roll on every frame and channel of its own clip.
            spatial = (x[:, :, None] * width + y[:, None, :]).flatten(1)
            index = spatial[:, None, None, :].expand(-1, FRAMES, clip.shape[2], -1)
            clip = clip.flatten(-2).gather(-1, index).view_as(clip)
        return clip.transpose(1, 2).float()
