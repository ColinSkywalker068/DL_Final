"""Training-only targets and losses for V1's physical observation anchors."""

from pathlib import Path

import numpy as np
import torch

from physics_jepa.v1.anchors import ANCHOR_VERSION, CATEGORIES, NAMES

from .config import observation_indices, scheduled_value
from .d4 import D4_ORDER
from .data import FRAMES, HORIZONS, TRAJECTORY_FRAMES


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
        self.selected = None
        if "select" in config:
            self.selected = torch.tensor(observation_indices(config["select"]), device=device)

    def weight_at(self, update):
        if self.schedule is None:
            return self.weight
        return scheduled_value(self.schedule, update)

    def __call__(self, heads, z, clips, h_idx):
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
