"""Training-only targets and losses for V1's physical observation anchors."""

from pathlib import Path

import numpy as np
import torch

from physics_jepa.v1.anchors import ANCHOR_VERSION, CATEGORIES, NAMES

from .config import observation_indices, scheduled_value
from .d4 import D4_ORDER
from .data import FRAMES, HORIZONS, TRAJECTORY_FRAMES


AUTO_STRIDE = 4
AUTO_RIDGE = 1e-6


def auto_anchor_windows(windows, seed):
    """Take the same seeded phase of the start stride in each train trajectory."""
    phase = np.random.default_rng(seed).integers(AUTO_STRIDE)
    return windows[windows[:, 1] % AUTO_STRIDE == phase]


def rank_auto_anchors(embeddings, targets, trajectory_ids, top):
    """Rank anchors by residual between/within-trajectory variance after a ridge fit."""
    def standardize(values):
        values = np.asarray(values, dtype=np.float64)
        centered = values - values.mean(axis=0)
        scale = centered.std(axis=0)
        return centered / np.where(scale > 0, scale, 1.0)

    _, codes, counts = np.unique(trajectory_ids, return_inverse=True, return_counts=True)
    if len(counts) < 2 or counts.min() < 2:
        raise ValueError("observation.auto requires at least two windows per trajectory and two trajectories")
    design = standardize(embeddings)
    values = standardize(targets)
    gram = design.T @ design + AUTO_RIDGE * np.eye(design.shape[1])
    residuals = values - design @ np.linalg.solve(gram, design.T @ values)

    means = np.zeros((len(counts), len(NAMES)))
    np.add.at(means, codes, residuals)
    means /= counts[:, None]
    variances = np.zeros_like(means)
    np.add.at(variances, codes, (residuals - means[codes]) ** 2)
    within = (variances / counts[:, None]).mean(axis=0)
    scores = means.var(axis=0) / np.maximum(within, 1e-12)
    if not np.isfinite(scores).all():
        raise ValueError("observation.auto produced nonfinite Fisher ratios")
    ranking = np.argsort(-scores, kind="stable")[:top]
    return [NAMES[index] for index in ranking], dict(zip(NAMES, scores.tolist(), strict=True))


def load_targets(path, pack, device):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"observation.path does not point to a file: {path}")
    n_starts = TRAJECTORY_FRAMES - FRAMES + 1
    n_traj = pack.meta["splits"]["train"]["shape"][0]
    shape = (n_traj, n_starts, D4_ORDER, len(NAMES))
    with np.load(path, allow_pickle=False) as data:
        required = {"observations", "names", "starts", "pack_identity", "anchor_version"}
        if missing := required.difference(data.files):
            raise ValueError(f"Missing observation fields {sorted(missing)}: {path}")
        for key, expected in (("pack_identity", pack.identity), ("anchor_version", ANCHOR_VERSION)):
            value = data[key]
            if value.shape != () or value.item() != expected:
                raise ValueError(f"Observation {key} must match {expected}: {path}")
        if data["names"].tolist() != list(NAMES):
            raise ValueError(f"Invalid observation names: {path}")
        starts = data["starts"]
        if starts.dtype.kind not in "iu" or not np.array_equal(starts, np.arange(n_starts)):
            raise ValueError(f"Invalid observation starts: {path}")
        values = data["observations"]
        if values.shape != shape or values.dtype != np.float32:
            raise ValueError(f"Expected float32 observations with shape {shape}: {path}")
        if not np.isfinite(values).all():
            raise ValueError(f"Observation targets must be finite: {path}")
    return torch.from_numpy(values).to(device)


def record_errors(metrics, label, errors, selected):
    metrics[label] = (errors if selected is None else errors.index_select(0, selected)).mean()
    for name, error in zip(NAMES, errors, strict=True):
        metrics[f"{label}/anchors/{name}"] = error
    for name, span in CATEGORIES.items():
        metrics[f"{label}/categories/{name}"] = errors[span].mean()


class ObservationLoss:
    def __init__(self, config, pack, device):
        self.targets = load_targets(config["path"], pack, device)
        self.weight = config["weight"]
        self.future = config["future"]
        self.schedule = config.get("schedule")
        self.adaptive = config.get("adaptive")
        self.trigger_update = None
        if self.adaptive is not None:
            self.schedule = {**self.schedule, "hold": 0, "ramp": self.adaptive["ramp"], "shape": "cosine"}
        self.selected = None
        if "select" in config:
            self.select(config["select"])

    def select(self, names):
        self.selected = torch.tensor(observation_indices(names), device=self.targets.device)

    def rank_anchors(self, embeddings, windows, top):
        indices = torch.as_tensor(windows[:, :2], device=self.targets.device)
        trajectories, starts = indices.unbind(1)
        targets = self.targets[trajectories, starts, 0].cpu().numpy()
        return rank_auto_anchors(embeddings.numpy(), targets, windows[:, 0], top)

    def weight_at(self, update):
        if self.schedule is None:
            return self.weight
        if self.adaptive is not None:
            if self.trigger_update is None:
                return self.schedule["start"]
            update -= self.trigger_update
        return scheduled_value(self.schedule, update)

    def __call__(self, heads, z, clips, h_idx, *, copies=1):
        if copies == 1:
            return self._copy_loss(heads, z, clips, h_idx)
        rows_per_copy = len(z) // copies
        losses = [
            self._copy_loss(heads, latents, clips[start:start + rows_per_copy], h_idx)
            for start, latents in zip(range(0, len(z), rows_per_copy), z.split(rows_per_copy), strict=True)
        ]
        return {key: torch.stack([loss[key] for loss in losses]).mean() for key in losses[0]}

    def _copy_loss(self, heads, z, clips, h_idx):
        rows = torch.as_tensor(clips, dtype=torch.long, device=z.device)
        group = rows[:, 4] if rows.shape[1] == 5 else 0
        targets = self.targets[rows[:, 0], rows[:, 1], group]
        present_errors = (heads["0"](z) - targets).square().mean(0)

        batch_size = len(h_idx)
        latent_blocks = z.split(batch_size)
        target_blocks = targets.split(batch_size)
        contexts = torch.stack((latent_blocks[0], latent_blocks[2]))
        future_targets = torch.stack(target_blocks[3:5])
        future_errors = targets.new_zeros((batch_size, len(NAMES)))
        metrics = {}
        for index, h in enumerate(HORIZONS):
            mask = h_idx == index
            if mask.any():
                errors = (heads[str(h)](contexts[:, mask]) - future_targets[:, mask]).square().mean(0)
                future_errors[mask] = errors
                record_errors(metrics, f"future/h{h}", errors.mean(0), self.selected)

        # Match JEPA's two-pair average and equal weight for each sampled row.
        record_errors(metrics, "present", present_errors, self.selected)
        record_errors(metrics, "future", future_errors.mean(0), self.selected)
        metrics["observation"] = metrics["present"] + self.future * metrics["future"]
        return metrics
