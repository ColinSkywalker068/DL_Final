"""Measure encoder collapse on a fixed, clean sample of validation contexts."""

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from .data import get_dataset


PAIRWISE_ROW_LIMIT = 512


def _sample_indices(count, limit, generator):
    if count <= limit:
        return torch.arange(count)
    return torch.randperm(count, generator=generator)[:limit].sort().values


def _distribution(metrics, name, values):
    quantiles = values.new_tensor([0, 0.05, 0.25, 0.5, 0.75, 0.95, 1])
    estimates = torch.quantile(values, quantiles).tolist() if values.numel() else [0.0] * len(quantiles)
    for suffix, estimate in zip(("min", "p05", "p25", "p50", "p75", "p95", "max"), estimates):
        metrics[f"{name}_{suffix}"] = estimate
    metrics[f"{name}_mean"] = values.mean().item() if values.numel() else 0.0


def _statistics(features, distance_indices, threshold):
    features = features.to(dtype=torch.float64, device="cpu")
    if not torch.isfinite(features).all():
        raise FloatingPointError("Collapse diagnostics received non-finite encoder features")
    observation_count, width = features.shape
    # Subtract a common row first so constant features center to exactly zero.
    centered = features - features[:1]
    centered -= centered.mean(dim=0)
    covariance = centered.T @ centered / max(1, observation_count - 1)
    std = covariance.diag().sqrt()
    denominator = std[:, None] * std[None, :]
    valid = denominator > 0
    correlation = torch.zeros_like(covariance)
    correlation[valid] = (covariance[valid] / denominator[valid]).clamp(-1, 1)
    rows, cols = torch.triu_indices(width, width, offset=1)
    offdiag_cov = covariance[rows, cols]
    offdiag_corr = correlation[rows, cols][valid[rows, cols]]
    norms = torch.linalg.vector_norm(features, dim=1)
    distances = torch.pdist(features[distance_indices].contiguous())

    singular_values = torch.linalg.svdvals(centered)
    nonzero = singular_values[singular_values > 0]
    effective_rank = 0.0
    if nonzero.numel():
        probabilities = nonzero / nonzero.sum()
        entropy = -torch.xlogy(probabilities, probabilities).sum().item()
        effective_rank = math.exp(entropy)

    metrics = {
        "observation_count": observation_count,
        "feature_dim": width,
        "low_std_fraction": (std < threshold).sum().item() / width,
        "effective_rank": effective_rank,
        "pairwise_distance_count": distances.numel(),
        "correlation_valid_offdiag_count": offdiag_corr.numel(),
    }
    for name, entries in (("covariance", offdiag_cov), ("correlation", offdiag_corr)):
        metrics[f"{name}_offdiag_mean"] = entries.mean().item() if entries.numel() else 0.0
        metrics[f"{name}_offdiag_abs_mean"] = entries.abs().mean().item() if entries.numel() else 0.0
    for name, values in (("std", std), ("norm", norms), ("pairwise_distance", distances)):
        _distribution(metrics, name, values)

    arrays = {
        "std": std.numpy(),
        "covariance": covariance.numpy(),
        "correlation": correlation.numpy(),
        "norms": norms.numpy(),
        "pairwise_distances": distances.numpy(),
        "singular_values": singular_values.numpy(),
    }
    return metrics, arrays


def _canvas(title):
    image = Image.new("RGB", (600, 460), "white")
    draw = ImageDraw.Draw(image)
    draw.text((28, 20), title, fill="#111827")
    return image, draw


def _heatmap(values, title, path, *, limit):
    image, draw = _canvas(title)
    lower, middle, upper = (33, 102, 172), (247, 247, 247), (178, 24, 43)

    def colorize(data):
        unit = np.clip(data / limit, -1, 1) if limit else np.zeros_like(data)
        rgb = [np.interp(unit, [-1, 0, 1], colors) for colors in zip(lower, middle, upper)]
        return Image.fromarray(np.stack(rgb, axis=-1).astype(np.uint8))

    image.paste(colorize(values).resize((352, 352), Image.NEAREST), (98, 55))
    scale = colorize(np.linspace(limit, -limit, 352)[:, None])
    image.paste(scale.resize((16, 352), Image.NEAREST), (470, 55))
    for y, value in ((55, limit), (231, 0), (400, -limit)):
        draw.text((493, y), f"{value:.3g}", fill="#111827")
    draw.text((230, 422), "Feature dimension", fill="#111827")
    draw.text((20, 52), "Feature", fill="#111827")
    draw.text((20, 67), "dimension", fill="#111827")
    image.save(path)


def _plot(values, title, x_label, y_label, path, *, histogram=False):
    image, draw = _canvas(title)
    left, top, right, bottom = 84, 82, 565, 395
    if histogram:
        points, bins = np.histogram(values, bins=min(24, max(1, math.ceil(math.sqrt(len(values))))))
        x_min, x_max = bins[0], bins[-1]
    else:
        points = values
        x_min, x_max = 1, len(points)
    y_max = float(points.max())
    for fraction in (0, 0.25, 0.5, 0.75, 1):
        y = round(bottom - fraction * (bottom - top))
        draw.line((left, y, right, y), fill="#e5e7eb")
        draw.text((24, y - 5), f"{fraction * y_max:.3g}", fill="#374151")
    height = (bottom - top) / y_max if y_max > 0 else 0
    if histogram:
        width = (right - left) / len(points)
        for i, value in enumerate(points):
            if value:
                draw.rectangle(
                    (left + i * width + 1, bottom - value * height, left + (i + 1) * width - 1, bottom),
                    fill="#2166ac",
                )
    else:
        width = (right - left) / max(1, len(points) - 1)
        positions = [(left + i * width, bottom - value * height) for i, value in enumerate(points)]
        if len(positions) > 1:
            draw.line(positions, fill="#2166ac", width=3)
        else:
            x, y = positions[0]
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#2166ac")
    draw.line((left, top, left, bottom, right, bottom), fill="#6b7280")
    draw.text((left, bottom + 7), f"{x_min:.3g}", fill="#374151")
    if x_max != x_min:
        x_max_label = f"{x_max:.3g}"
        draw.text((right - draw.textlength(x_max_label), bottom + 7), x_max_label, fill="#374151")
    draw.text((left, top - 25), y_label, fill="#111827")
    draw.text((left + 140, bottom + 28), x_label, fill="#111827")
    image.save(path)


def _write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


@torch.no_grad()
def collect_collapse(cfg, encoder, device, output_dir, *, sample_count=32, token_limit=4096, threshold=1e-3):
    """Return flat scalar metrics and PNG paths for a rank-local encoder."""
    if sample_count < 1 or token_limit < 1:
        raise ValueError("Collapse window count and token limit must be positive")
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Collapse standard deviation threshold must be finite and nonnegative")

    seed = cfg.get("seed", 42)
    generator = torch.Generator().manual_seed(seed)
    dataset = get_dataset(
        cfg.dataset.name, cfg.dataset.num_frames, split="val", include_labels=False,
        context_only=True, resolution=cfg.dataset.get("resolution"), offset=cfg.dataset.get("offset"),
        noise_std=0.0,
    )
    rows = _sample_indices(len(dataset), sample_count, generator).tolist()
    window_ids = [f"{file}:{row}:{start}" for file, row, start in (dataset.index[i] for i in rows)]
    module_modes = [(module, module.training) for module in encoder.modules()]
    tokens, examples = [], []
    try:
        encoder.eval()
        for i, row in enumerate(rows):
            context = dataset[row]["context"].unsqueeze(0).to(device)
            latent = encoder(context).float()
            positions = latent[0].reshape(latent.shape[1], -1)
            if i == 0:
                shape = tuple(latent.shape[2:])
                positions_per_window = positions.shape[1]
                token_indices = _sample_indices(len(rows) * positions_per_window, token_limit, generator)
                token_windows = token_indices // positions_per_window
                token_positions = token_indices % positions_per_window
            elif tuple(latent.shape[2:]) != shape:
                raise ValueError("Collapse diagnostics require the same latent map shape for every window")
            selected = token_positions[token_windows == i].to(positions.device)
            tokens.append(positions.index_select(1, selected).T.cpu())
            examples.append(positions.mean(dim=1).cpu())
    finally:
        for module, training in module_modes:
            module.training = training
        dataset._close_all()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": cfg.dataset.name,
        "split": dataset.split,
        "seed": seed,
        "num_frames": cfg.dataset.num_frames,
        "stride": dataset.stride or dataset.num_frames,
        "resolution": list(dataset.resolution) if dataset.resolution is not None else None,
        "window_indices": rows,
        "window_ids": window_ids,
        "latent_grid_shape": list(shape),
        "token_flat_indices": token_indices.tolist(),
        "pairwise_row_indices": {},
    }
    metrics, images, saved = {}, {}, {}
    for level, features in (("token", torch.cat(tokens)), ("example", torch.stack(examples))):
        distance_indices = _sample_indices(len(features), PAIRWISE_ROW_LIMIT, generator)
        manifest["pairwise_row_indices"][level] = distance_indices.tolist()
        measures, arrays = _statistics(features, distance_indices, threshold)
        prefix = f"collapse/{level}"
        for name, value in measures.items():
            metrics[f"{prefix}/{name}"] = value
        for name, values in arrays.items():
            saved[f"{level}_{name}"] = values
        label = "Spatial tokens" if level == "token" else "Spatially averaged examples"
        for name in ("covariance", "correlation"):
            path = output_dir / f"{level}_{name}.png"
            limit = 1.0 if name == "correlation" else float(np.abs(arrays[name]).max())
            _heatmap(arrays[name], f"{label} {name}", path, limit=limit)
            images[f"{prefix}/{name}_heatmap"] = path
        path = output_dir / f"{level}_singular_values.png"
        _plot(arrays["singular_values"], f"{label} centered singular spectrum", "Component", "Singular value", path)
        images[f"{prefix}/singular_values_plot"] = path
        path = output_dir / f"{level}_std.png"
        _plot(arrays["std"], f"{label} standard deviation", "Standard deviation", "Feature count", path, histogram=True)
        images[f"{prefix}/std_distribution"] = path

    np.savez_compressed(output_dir / "statistics.npz", **saved)
    _write_json(output_dir / "sample_manifest.json", manifest)
    _write_json(output_dir / "summary.json", {
        "metrics": metrics,
        "std_threshold": threshold,
        "covariance_ddof": 1,
        "pairwise_row_limit": PAIRWISE_ROW_LIMIT,
        "undefined_correlations": "Stored as zero and excluded from off-diagonal summaries",
        "statistics": "statistics.npz",
        "samples": "sample_manifest.json",
        "images": {name: path.name for name, path in images.items()},
    })
    return metrics, images
