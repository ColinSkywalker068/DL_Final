"""Full-batch JEPA prediction and the proposal's relational criterion."""

from math import cos, pi

import torch
from torch import nn
from torch.nn.utils import parametrizations

from physics_jepa.model import BCS, vicreg_loss
from physics_jepa.v1.anchors import NAMES
from physics_jepa.v1.model import HORIZONS, Predictor

from .config import validate_relation_weights


FULL_WEIGHTS = (1 / 3, 1 / 3, 1 / 3)
REPLICA_WEIGHTS = (1 / 4, 1 / 4, 1 / 4, 1 / 4)
WEIGHTS = {"view-only": (1., 0., 0.), "view-traj": (0.5, 0.5, 0.)}
BASELINES = ("none", "vicreg", "sigreg")


def make_readers(d=64):
    readers = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in HORIZONS)
    for reader in readers:
        with torch.no_grad():
            reader.weight.copy_(torch.eye(d))
        parametrizations.orthogonal(reader)
    return readers


def centered(z):
    return z - z.mean(0)


def paired_trace(a, b):
    return (a * b).sum() / (len(a) - 1)


def relational_geometry(a, b, c, y, yp, h_idx, readers, w=FULL_WEIGHTS, *, no_control=False, replica=None):
    """Proposal §6.4 with an optional paired replica block. Statistics are FP32."""
    with torch.autocast(a.device.type, enabled=False):
        a, b, c, y, yp = (z.float() for z in (a, b, c, y, yp))
        _, d = a.shape
        blocks = [a, b, c, y, yp]
        if replica is not None:
            replica = replica.float()
            blocks.append(replica)
        Zc = centered(torch.cat(blocks))
        C = Zc.T @ Zc / (len(Zc) - 1)
        ac, bc, cc = map(centered, (a, b, c))
        s_view, s_traj = paired_trace(ac, bc), paired_trace(ac, cc)
        W = torch.stack([r.weight for r in readers])[h_idx] if len(readers) else None

        def align(target):
            return target if W is None else (W @ target.unsqueeze(-1)).squeeze(-1)

        if no_control:
            s_fut = 0.5 * (paired_trace(ac, align(centered(y))) + paired_trace(cc, align(centered(yp))))
        else:
            s_fut = 0.5 * ((a - c) * align(y - yp)).sum(1).mean()
        reward = w[0] * s_view + w[1] * s_traj + w[2] * s_fut
        metrics = {"cost": C.square().sum() / d, "view": s_view, "traj": s_traj, "fut": s_fut}
        if replica is not None:
            metrics["replica"] = paired_trace(ac, centered(replica))
            reward = reward + w[3] * metrics["replica"]
        loss = (C.square().sum() - 2 * reward) / d
        return loss, metrics


class Model(nn.Module):
    def __init__(self, encoder, latent_dim, kind, *, observation=False):
        super().__init__()
        self.encoder = encoder
        self.predictor = Predictor(latent_dim)
        self.readers = nn.ModuleList() if kind in (*BASELINES, "identity-readers") else make_readers(latent_dim)
        self.heads = None
        if observation:
            self.heads = nn.ModuleDict({str(h): nn.Linear(latent_dim, len(NAMES)) for h in (0, *HORIZONS)})


class Objective:
    def __init__(self, config, *, replicas=False, mining=None, observation=None):
        self.config = config
        self.observation = observation
        self.kind = config["kind"]
        self.mining = mining
        if (replicas or mining is not None) and self.kind in BASELINES:
            raise ValueError("Replica pairs apply only to relational criteria")
        self.block_count = 6 if replicas else 5
        if "weights" in config:
            validate_relation_weights(config["weights"], replicas or mining is not None)
        default_weights = WEIGHTS.get(self.kind, FULL_WEIGHTS)
        if replicas or mining is not None:
            default_weights = REPLICA_WEIGHTS
        self.weights = config.get("weights", default_weights)
        self.weights_end = config.get("weights_end")
        if "weights_end" in config:
            if mining is None or "weights" not in config:
                raise ValueError("criterion.weights_end requires replica mining and initial weights")
            validate_relation_weights(self.weights_end, True, key="weights_end")
        self.hybrid = float(config.get("hybrid_sigreg", 0.0))
        self.sigreg = BCS(config["sig_slices"]) if self.kind == "sigreg" or self.hybrid else None

    def lambda_at(self, update):
        schedule = self.config.get("lam_schedule")
        if schedule is None:
            return self.config["lam"]
        start, end = schedule["start"], schedule["end"]
        hold, ramp = schedule["hold"], schedule["ramp"]
        if update >= hold + ramp:
            return end
        if update <= hold:
            return start
        progress = (update - hold) / ramp
        if schedule["shape"] == "cosine":
            progress = (1 - cos(pi * progress)) / 2
        return (1 - progress) * start + progress * end

    def weights_at(self, update):
        if self.weights_end is None or update <= self.mining["start"]:
            return self.weights
        elapsed = update - self.mining["start"]
        if elapsed >= self.mining["ramp"]:
            return self.weights_end
        fraction = elapsed / self.mining["ramp"]
        return [start + fraction * (end - start)
                for start, end in zip(self.weights, self.weights_end, strict=True)]

    def __call__(self, model, z, h_idx, update, *, clips=None):
        block_count, remainder = divmod(len(z), len(h_idx))
        allowed = (5, 6) if self.mining is not None else (self.block_count,)
        if remainder or block_count not in allowed:
            counts = " or ".join(map(str, allowed))
            raise ValueError(f"Expected {counts} clip blocks with {len(h_idx)} rows each")
        if self.observation is not None:
            z = z.float()
        a, b, c, y, yp, *replicas = z.float().chunk(block_count)
        replica = replicas[0] if replicas else None
        # Use V1's horizon embedding and residual MLP with one lookup per example.
        contexts = torch.stack((a, c))
        horizon_vectors = model.predictor.horizons(h_idx).expand(2, -1, -1)
        predictions = contexts + model.predictor.mlp(torch.cat((contexts, horizon_vectors), dim=-1))
        errors = (predictions - torch.stack((y, yp))).square().mean(-1).mean(0)
        prediction = errors.mean()

        regularizer = z.new_zeros(())
        metrics = {}
        if self.kind == "vicreg":
            regularizer, _, std, cov, *_ = vicreg_loss(
                a, y, 0., self.config["vic_std"], self.config["vic_cov"], num_groups=1,
            )
            metrics.update(vicreg_std=std, vicreg_cov=cov)
        elif self.kind == "sigreg":
            self.sigreg.step = 2 * update
            regularizer = self.config["sig_weight"] * self.sigreg(a, y)
        elif self.kind != "none":
            regularizer, metrics = relational_geometry(
                a, b, c, y, yp, h_idx, model.readers, self.weights_at(update),
                no_control=self.kind == "no-control", replica=replica,
            )

        with torch.no_grad():
            for i, horizon in enumerate(HORIZONS):
                mask = h_idx == i
                # Training batches with fewer than three trajectories omit a horizon.
                if mask.any():
                    metrics[f"jepa/h{horizon}"] = (errors * mask).sum() / mask.sum()
            for horizon, reader in zip(HORIZONS, model.readers):
                weight = reader.weight
                identity = torch.eye(weight.shape[0], device=weight.device, dtype=weight.dtype)
                metrics[f"reader_orthogonality/h{horizon}"] = torch.linalg.matrix_norm(weight.T @ weight - identity)
            if self.kind == "identity-readers":
                metrics.update({f"reader_orthogonality/h{h}": z.new_zeros(()) for h in HORIZONS})
            std = z.std(0)
            metrics.update(latent_std_mean=std.mean(), latent_std_min=std.min(), latent_std_max=std.max())
        weighted = self.lambda_at(update) * regularizer
        if self.hybrid:
            self.sigreg.step = 2 * update
            anchor = self.sigreg(a, y)
            metrics["hybrid_sigreg"] = anchor.detach()
            weighted = weighted + self.hybrid * anchor
        total = prediction + weighted
        if self.observation is not None:
            obs = self.observation(model.heads, z, clips, h_idx)
            metrics.update(obs)
            total = total + self.observation.weight * obs["observation"]
        return {**metrics, "jepa": prediction, "geometry": regularizer, "weighted_geometry": weighted,
                "total": total}
