"""Full statistical-batch latent objectives and read-only diagnostics."""

import torch
from torch.nn import functional as F

from physics_jepa.model import BCS, vicreg_loss

from .anchors import CATEGORIES, NAMES
from .model import HORIZONS


def covariance(z):
    z = z.float()
    centered = z - z[:1]
    centered = centered - centered.mean(dim=0)
    return centered.T @ centered / (len(z) - 1)


def correlation(cov):
    inverse_std = (cov.diag() + 1e-4).rsqrt()
    return inverse_std[:, None] * cov * inverse_std


def participation_ratio(corr):
    return corr.trace().square() / (corr.square().sum() + 1e-8)


def geometry(z, threshold):
    with torch.autocast(z.device.type, enabled=False):
        cov = covariance(z)
        scale = ((cov.diag() + 1e-4).sqrt() - 1).square().mean()
        effective = participation_ratio(correlation(cov))
        diversity = (1 - effective / threshold).clamp_min(0).square()
    return scale, diversity


def clip_groups(rows, z):
    """Map flat encoder output to horizon groups with [example, view, latent] rows."""
    positions = {h: [] for h in (0, *HORIZONS)}
    examples = {h: [] for h in positions}
    targets = {h: [] for h in positions}
    pos = 0
    views = len(rows[0][2])
    for i, (clips, q, shifts) in enumerate(rows):
        for h in clips:
            positions[h].extend(range(pos, pos + views))
            examples[h].append(i)
            if q:
                targets[h].append(q[h])
            pos += views
    if pos != len(z):
        raise ValueError(f"Expected {pos} embeddings for the observation batch, got {len(z)}")
    return {
        h: (torch.tensor(examples[h], device=z.device), z[positions[h]].reshape(-1, views, z.shape[-1]),
            torch.stack(targets[h]).detach().to(z.device) if targets[h] else None)
        for h in positions if positions[h]
    }


class JointObjective:
    def __init__(self, weights, regularizer, threshold, anchor_names, *, vic_std=40, vic_cov=2,
                 sig_weight=1, sig_slices=1024):
        self.weights = weights
        self.regularizer = regularizer
        self.threshold = threshold
        self.anchor_names = anchor_names
        self.vic_std, self.vic_cov = vic_std, vic_cov
        self.sig_weight = sig_weight
        self.sigreg = BCS(sig_slices) if regularizer == "sigreg" else None

    def _record_anchors(self, metrics, label, errors):
        for name, error in zip(self.anchor_names, errors, strict=True):
            metrics[f"{label}/anchors/{name}"] = error
        lookup = dict(zip(self.anchor_names, errors, strict=True))
        for category, span in CATEGORIES.items():
            values = [lookup[name] for name in NAMES[span] if name in lookup]
            if values:
                metrics[f"{label}/categories/{category}"] = torch.stack(values).mean()

    def __call__(self, model, z, rows, update):
        z = z.float()
        groups = clip_groups(rows, z)
        context, immediate = groups[0][1], groups[4][1]
        weights = self.weights
        zero = z.new_zeros(())
        # Concatenate view branches only for pointwise losses.
        pred = z.new_zeros(len(rows))
        future = torch.zeros_like(pred)
        horizon_weight = torch.zeros_like(pred)
        count = torch.zeros_like(pred)
        present = z.new_zeros((len(rows), len(self.anchor_names)))
        future_anchors = torch.zeros_like(present)
        metrics = {}
        for h, (indices, current, target) in groups.items():
            if model.heads:
                errors = (model.heads["0"](current) - target[:, None]).square().mean(dim=1)
                present = present.index_add(0, indices, errors)
                count[indices] += 1
            if h == 0:
                continue
            weight = weights["immediate" if h == 4 else "longer"]
            source = context[indices]
            errors = (model.predictor(source, h) - current).square().mean((1, 2))
            pred = pred.index_add(0, indices, weight * errors)
            horizon_weight[indices] += weight
            metrics[f"jepa/h{h}"] = errors.mean()
            if model.heads:
                errors = (model.heads[str(h)](source) - target[:, None]).square().mean(dim=1)
                future = future.index_add(0, indices, weight * errors.mean(dim=1))
                future_anchors = future_anchors.index_add(0, indices, weight * errors)
                metrics[f"future/h{h}"] = errors.mean()
                self._record_anchors(metrics, f"future/h{h}", errors.mean(dim=0))
        prediction = (pred / horizon_weight).mean()
        past_loss = future_loss = zero
        if model.heads:
            past = (present / count[:, None]).mean(dim=0)
            past_loss, future_loss = past.mean(), (future / horizon_weight).mean()
            self._record_anchors(metrics, "present", past)
            self._record_anchors(metrics, "future", (future_anchors / horizon_weight[:, None]).mean(0))
        observation = past_loss + weights["future"] * future_loss
        shift = F.mse_loss(context[:, 0], context[:, 1]) if context.shape[1] == 2 else zero
        semantic = weights["jepa"] * prediction + weights["observation"] * observation + weights["shift"] * shift

        branches = [z for group in (context, immediate) for z in group.unbind(1)]
        scale = diversity = zero
        geo = zero
        if self.regularizer == "v1":
            penalties = [torch.stack(geometry(branch, self.threshold)) for branch in branches]
            scale, diversity = torch.stack(penalties).mean(0)
            geo = weights["scale"] * scale + weights["diversity"] * diversity
        elif self.regularizer == "vicreg":
            loss = [vicreg_loss(a, b, 0., self.vic_std, self.vic_cov, num_groups=1)[0]
                    for a, b in zip(context.unbind(1), immediate.unbind(1), strict=True)]
            geo = torch.stack(loss).mean()
        elif self.regularizer == "sigreg":
            self.sigreg.step = 2 * update
            geo = self.sig_weight * torch.stack([
                self.sigreg(a, b) for a, b in zip(context.unbind(1), immediate.unbind(1), strict=True)
            ]).mean()

        metrics.update(jepa=prediction, present=past_loss, future=future_loss, observation=observation,
                       shift=shift, scale=scale, diversity=diversity, semantic=semantic,
                       geometry=geo, total=semantic + geo)
        return metrics, branches
