"""Training geometry summaries for the separate context and target branches."""

from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .objective import correlation, covariance, participation_ratio
from .preprocess import atomic_npz


def heatmap(matrix, path, limit):
    levels = np.clip(matrix / max(limit, 1e-12), -1, 1)
    colors = [np.interp(levels, (-1, 0, 1), palette) for palette in
              ((35, 247, 178), (100, 247, 24), (172, 247, 43))]
    Image.fromarray(np.stack(colors, -1).astype(np.uint8)).resize((384, 384), Image.Resampling.NEAREST).save(path)


@torch.no_grad()
def geometry_report(branches, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    report, images = {}, {}
    names = ("context/v1", "context/v2", "h4/v1", "h4/v2") if len(branches) == 4 else ("context/v1", "h4/v1")
    for name, z in zip(names, branches, strict=True):
        z = z.float().cpu()
        cov = covariance(z)
        corr = correlation(cov)
        eigenvalues = torch.linalg.eigvalsh(cov).flip(0).clamp_min(0)
        centered = z - z[:1]
        centered -= centered.mean(dim=0)
        singular = torch.linalg.svdvals(centered)
        p = singular / singular.sum().clamp_min(1e-20)
        rankme = (-torch.xlogy(p, p).sum()).exp().item() if singular.sum() > 0 else 0.
        std = cov.diag().sqrt()
        values = {
            "std_min": std.min().item(), "std_max": std.max().item(), "std_mean": std.mean().item(),
            "rankme": rankme, "participation_ratio": participation_ratio(corr).item(),
            "leading_eigenvalue_fraction": (eigenvalues[0] / eigenvalues.sum().clamp_min(1e-20)).item(),
            "sample_dependent_energy_fraction": (centered.square().sum() / z.square().sum().clamp_min(1e-20)).item(),
        }
        report.update({f"{name}/{key}": value for key, value in values.items()})
        for k, (sigma, eigenvalue) in enumerate(zip(std.tolist(), eigenvalues.tolist(), strict=True)):
            report[f"{name}/std/{k}"] = sigma
            report[f"{name}/eigenvalue/{k}"] = eigenvalue
        prefix = name.replace("/", "-")
        atomic_npz(destination / f"{prefix}.npz", covariance=cov.numpy(), correlation=corr.numpy(),
                   eigenvalues=eigenvalues.numpy(), std=std.numpy())
        for label, matrix, limit in (("covariance", cov, cov.abs().max().item()), ("correlation", corr, 1.)):
            path = destination / f"{prefix}-{label}.png"
            heatmap(matrix.numpy(), path, limit)
            images[f"{name}/{label}"] = path
    return report, images
