"""D4 sampling and physical field transforms for V2.1 training clips."""

from dataclasses import dataclass

import numpy as np
import torch

from .data import Plan, TrajectorySampler


D4_ORDER = 8


def validate_d4_schedule(start, prob):
    if type(start) is not int or start < 0:
        raise ValueError("augmentation.d4_start must be a nonnegative integer")
    if type(prob) not in (int, float) or not 0 <= prob <= 1:
        raise ValueError("augmentation.d4_prob must be between 0 and 1")


@dataclass(frozen=True)
class D4Plan(Plan):
    clips: np.ndarray  # The same copy and block order as Plan, with a final D4 ID column.

    def group_counts(self):
        counts = np.bincount(self.clips[:, 4], minlength=D4_ORDER)
        return {str(group): count for group, count in enumerate(counts.tolist())}


class D4Sampler(TrajectorySampler):
    def __init__(self, *args, d4_start=0, d4_prob=1, **kwargs):
        super().__init__(*args, **kwargs)
        validate_d4_schedule(d4_start, d4_prob)
        self.d4_start, self.d4_prob = d4_start, d4_prob

    def _apply_schedule(self, clips, update, rng):
        if update < self.d4_start or self.d4_prob == 0:
            clips[:, 4] = 0
        elif self.d4_prob < 1:
            # Draw the coins after all IDs so retained rows keep their original group.
            clips[rng.random(len(clips)) >= self.d4_prob, 4] = 0

    def _augment_copy(self, clips, update, copy):
        result = super()._augment_copy(clips, update, copy)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, update], spawn_key=(5, copy)))
        result[:, 4] = rng.integers(D4_ORDER, size=len(clips))
        self._apply_schedule(result, update, rng)
        return result

    def plan(self, update):
        plan, sampler_rng = self._legacy_plan(update)
        # Reserve a separate stream so enabling D4 preserves the legacy draws.
        d4_rng = np.random.default_rng(np.random.SeedSequence([self.seed, update], spawn_key=(1,)))
        groups = d4_rng.integers(D4_ORDER, size=len(plan.clips))
        clips = np.column_stack((plan.clips, groups))
        if self.replica_partners is not None:
            replicas = self._replica_rows(plan.clips, sampler_rng, update)
            replica_groups = d4_rng.integers(D4_ORDER, size=len(replicas))
            clips = np.concatenate((clips, np.column_stack((replicas, replica_groups))))
        self._apply_schedule(clips, update, d4_rng)
        return D4Plan(self._with_copies(clips, update), plan.h_idx)


def channel_action(k, reflected):
    # rot90 output (i,j) reads (j,N-1-i), so R(x,y)=(-y,x) in centered coordinates.
    axes, signs = (((0, 1), (1, 1)), ((1, 0), (-1, 1)),
                   ((0, 1), (-1, -1)), ((1, 0), (1, -1)))[k]
    if reflected:
        signs = (-signs[0], signs[1])  # Flip the first spatial axis after rotation.

    # R picks a signed source axis per vector component. R T R^T does so on both tensor indices.
    tensor_axes = [2 * a + b for a in axes for b in axes]
    tensor_signs = [a * b for a in signs for b in signs]
    channels = [0, *(1 + a for a in axes), *(3 + a for a in tensor_axes), *(7 + a for a in tensor_axes)]
    return channels, [1, *signs, *tensor_signs, *tensor_signs]


class D4Transform:
    """Apply a separate element to each normalized [11, 4, X, Y] clip in FP32."""

    def __init__(self, size, stats, device):
        grid = torch.arange(size * size, device=device).view(size, size)
        spatial, channels, signs = [], [], []
        for group in range(D4_ORDER):
            reflected, k = divmod(group, 4)
            indices = grid.rot90(k, (-2, -1))
            spatial.append(indices.flip((-2,)) if reflected else indices)
            source_channels, channel_signs = channel_action(k, reflected)
            channels.append(source_channels)
            signs.append(channel_signs)

        channels = torch.tensor(channels, device=device)
        self.spatial = torch.stack(spatial).flatten(1)
        self.channel_offsets = channels * grid.numel()
        self.signs = torch.tensor(signs, dtype=torch.float32, device=device)
        self.mean = stats["channel_mean"].to(device=device, dtype=torch.float32)
        self.scale = stats["channel_scale"].to(device=device, dtype=torch.float32)
        self.source_mean = self.mean[channels]
        self.source_scale = self.scale[channels]

    def __call__(self, clips, groups):
        groups = torch.as_tensor(groups, dtype=torch.long, device=clips.device)
        offsets = self.channel_offsets[groups, :, None] + self.spatial[groups, None, :]
        frames = clips.transpose(1, 2).float()
        indices = offsets.flatten(1)[:, None, :].expand(-1, frames.shape[1], -1)
        values = frames.flatten(2).gather(2, indices).view_as(frames)
        # Reorder normalized source channels, recover physical values, apply signs,
        # then use the destination channels' statistics.
        values.mul_(self.source_scale[groups, None, :, None, None])
        values.add_(self.source_mean[groups, None, :, None, None])
        values.mul_(self.signs[groups, None, :, None, None])
        values.sub_(self.mean[None, None, :, None, None])
        values.div_(self.scale[None, None, :, None, None])
        return values.transpose(1, 2)


class D4Clips:
    """Training clip reader for plan rows (trajectory, start, dx, dy, D4 ID)."""

    def __init__(self, packed, stats):
        self.packed = packed
        self.frames = packed.frames
        x, y = self.frames.shape[-2:]
        if x != y:
            raise ValueError("D4 augmentation requires square clips")
        self.transform = D4Transform(x, stats, self.frames.device)

    def clips(self, rows):
        return self.transform(self.packed.clips(rows[:, :4]), rows[:, 4])
