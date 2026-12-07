"""Prepare experiment tracking data from completed frozen-probe artifacts."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PARAMETERS = ("alpha", "zeta")
OFFICIAL = "stage2/official"
DIAGNOSTIC = "stage2/diagnostic"


def _validation_metrics(prefix, method, scores):
    return {
        f"{prefix}/val/{method}/mse_{parameter}": scores[parameter]
        for parameter in (*PARAMETERS, "aggregate")
    }


def _official_metrics(report):
    return {
        f"{OFFICIAL}/num_frames": report["num_frames"],
        f"{OFFICIAL}/feature_dim": report["feature_dim"],
        f"{OFFICIAL}/train/windows": report["train_windows"],
        f"{OFFICIAL}/val/windows": report["validation_windows"],
        f"{OFFICIAL}/scorer": report["scorer"],
        f"{OFFICIAL}/scorer_sha256": report["scorer_sha256"],
        f"{OFFICIAL}/archive": report["archive"],
        f"{OFFICIAL}/archive_sha256": report["archive_sha256"],
        f"{OFFICIAL}/val/ridge/alpha": report["linear"]["ridge_alpha"],
        f"{OFFICIAL}/val/knn/k": report["knn"]["k"],
        **_validation_metrics(OFFICIAL, "ridge", report["linear"]),
        **_validation_metrics(OFFICIAL, "knn", report["knn"]),
    }


def _diagnostic_metrics(protocol, report):
    window_limit = protocol.get("max_windows")
    cosine = protocol.get("lr_scheduler") == "cosine"
    linear = f"{DIAGNOSTIC}/linear"
    metrics = {
        f"{DIAGNOSTIC}/train/windows": report["train_windows"],
        f"{DIAGNOSTIC}/val/windows": report["validation_windows"],
        f"{DIAGNOSTIC}/window_limit": "all" if window_limit is None else window_limit,
        f"{DIAGNOSTIC}/knn/k": report["knn_k"],
        f"{DIAGNOSTIC}/knn/distance": report["knn_distance"],
        f"{DIAGNOSTIC}/knn/weights": report["knn_weights"],
        f"{DIAGNOSTIC}/knn/algorithm": "brute",
        f"{linear}/model": "torch.nn.Linear",
        f"{linear}/loss": "mse",
        f"{linear}/optimizer": "AdamW",
        f"{linear}/num_epochs": protocol["num_epochs"],
        f"{linear}/batch_size": protocol["batch_size"],
        f"{linear}/lr": protocol["lr"],
        f"{linear}/weight_decay": protocol.get("weight_decay", 0.0),
        f"{linear}/lr_scheduler": "cosine" if cosine else "none",
        **_validation_metrics(DIAGNOSTIC, "linear", report["linear"]),
        **_validation_metrics(DIAGNOSTIC, "knn", report["knn"]),
    }
    if cosine:
        metrics[f"{linear}/min_lr"] = protocol.get("min_lr", 0.0)
        metrics[f"{linear}/lr_scheduler_warmup_epochs"] = protocol.get("lr_scheduler_warmup_epochs", 0)
    for parameter in PARAMETERS:
        metrics[f"{DIAGNOSTIC}/train_label_mean/{parameter}"] = report["label_mean"][parameter]
        metrics[f"{DIAGNOSTIC}/train_label_std/{parameter}"] = report["label_std"][parameter]
    return metrics


def _plot_validation_predictions(path, parameter, values, mse, k):
    low, high = float(values.min()), float(values.max())
    padding = 0.06 * (high - low) if low < high else 1.0
    low, high = low - padding, high + padding

    image = Image.new("RGB", (640, 640), "#ffffff")
    draw = ImageDraw.Draw(image, "RGBA")
    try:
        title_font = ImageFont.truetype("DejaVuSans.ttf", 24)
        text_font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        title_font = text_font = ImageFont.load_default()
    text_color = "#192b3c"
    linear_color = (31, 100, 171, 142)
    knn_color = (178, 78, 20, 178)
    grid_color = "#e1e7ed"
    parity_color = "#738496"
    left, top, right, bottom = 94, 132, 552, 590

    draw.text((left, 16), f"{parameter.capitalize()} validation predictions", fill=text_color, font=title_font)
    draw.text((left, 50), f"{len(values):,} windows, scaled using train labels",
              fill=text_color, font=text_font)
    draw.ellipse((left, 82, left + 8, 90), fill=linear_color)
    draw.text((left + 14, 77), f"Linear MSE {mse['linear']:.4g}", fill=text_color, font=text_font)
    draw.rectangle((left + 172, 82, left + 180, 90), outline=knn_color, width=2)
    draw.text((left + 186, 77), f"kNN (k={k}) MSE {mse['knn']:.4g}", fill=text_color, font=text_font)
    draw.line((left + 362, 86, left + 380, 86), fill=parity_color, width=2)
    draw.text((left + 386, 77), "Perfect prediction", fill=text_color, font=text_font)
    draw.text((left, 109), "Prediction (z-score)", fill=text_color, font=text_font)
    draw.text(((left + right) / 2, 626), "Ground truth (z-score)", anchor="mm",
              fill=text_color, font=text_font)

    for fraction in np.linspace(0, 1, 6):
        x = left + fraction * (right - left)
        y = bottom - fraction * (bottom - top)
        label = f"{low + fraction * (high - low):.3g}"
        draw.line((x, top, x, bottom), fill=grid_color)
        draw.line((left, y, right, y), fill=grid_color)
        draw.text((x, bottom + 7), label, anchor="mt", fill=text_color, font=text_font)
        draw.text((left - 8, y), label, anchor="rm", fill=text_color, font=text_font)
    draw.rectangle((left, top, right, bottom), outline=parity_color)
    draw.line((left, bottom, right, top), fill=parity_color, width=2)

    positions = (values - low) / (high - low)
    for target, linear, knn in positions:
        x = left + target * (right - left)
        linear_y = bottom - linear * (bottom - top)
        knn_y = bottom - knn * (bottom - top)
        draw.ellipse((x - 3, linear_y - 3, x + 3, linear_y + 3), fill=linear_color)
        draw.rectangle((x - 4, knn_y - 4, x + 4, knn_y + 4), outline=knn_color, width=2)

    temporary = path.with_suffix(".png.tmp")
    image.save(temporary, format="PNG")
    temporary.replace(path)


def _diagnostic_images(prediction_path, output_dir, report):
    with np.load(prediction_path, allow_pickle=False) as saved:
        parameters = tuple(saved["parameters"].tolist())
        arrays = [saved[name] for name in ("target", "linear", "knn")]
    shape = (report["validation_windows"], len(PARAMETERS))
    if set(parameters) != set(PARAMETERS) or len(parameters) != len(PARAMETERS):
        raise ValueError(f"Unexpected parameters in validation predictions {prediction_path}")
    if not shape[0] or any(values.shape != shape or not np.isfinite(values).all() for values in arrays):
        raise ValueError(f"Expected finite validation predictions with shape {shape} in {prediction_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    images = {}
    for index, parameter in enumerate(parameters):
        path = output_dir / f"validation_{parameter}_prediction_vs_truth.png"
        values = np.column_stack([array[:, index] for array in arrays]).astype(np.float64)
        mse = {method: report[method][parameter] for method in ("linear", "knn")}
        _plot_validation_predictions(path, parameter, values, mse, report["knn_k"])
        images[f"{DIAGNOSTIC}/val/{parameter}_prediction_vs_truth"] = path
    return images


def collect_probe_tracking(cfg, probe_dir, output_dir):
    """Read validation summaries and render diagnostic plots from saved z-scores."""
    probe_dir = Path(probe_dir)
    official_path = probe_dir / "validation_mse.json"
    diagnostic_path = probe_dir / "diagnostic_mse.json"
    official = json.loads(official_path.read_text()) if official_path.is_file() else None
    diagnostic = json.loads(diagnostic_path.read_text()) if diagnostic_path.is_file() else None
    if official and "scorer" not in official:
        official = None
    provenance = official or diagnostic
    if provenance is None:
        raise FileNotFoundError(f"No completed Stage 2 report in {probe_dir}")
    if official and diagnostic and official["encoder_sha256"] != diagnostic["encoder_sha256"]:
        raise ValueError(f"Stage 2 validation reports refer to different encoders in {probe_dir}")

    metrics = {
        "stage2/seed": provenance["seed"],
        "stage2/variant": provenance["variant"],
        "stage2/encoder_checkpoint": provenance["encoder_checkpoint"],
        "stage2/encoder_sha256": provenance["encoder_sha256"],
        "stage2/feature_readout": provenance["pooling"],
    }
    if official:
        metrics.update(_official_metrics(official))
    images = {}
    if diagnostic:
        metrics.update(_diagnostic_metrics(cfg.ft, diagnostic))
        images = _diagnostic_images(probe_dir / "validation_predictions.npz", Path(output_dir), diagnostic)
    return metrics, images
