"""Measure group-mean drift, parameter transfer, and residual lifetime on train."""

import argparse
import json
from pathlib import Path

import numpy as np

from raw_fingerprint import (
    CHANNELS, SIZE, STATISTICS, correlations, frame_statistics, nullable, trajectory_group,
)


LATE = (60, 80)
BINS = tuple((start, start + 9) for start in range(0, 70, 10)) + ((70, 80),)
MATRIX_BINS = BINS[:-1] + ((70, 79), (80, 80))
STARTS = (16, 24, 32)
LAGS = (8, 16, 24, 32)
THRESHOLDS = (0.1, 0.2)


def frame_slice(bounds):
    return slice(bounds[0], bounds[1] + 1)


def load_train(pack):
    # The pack loader in raw_fingerprint.main is inline. Use the same mmap
    # and channel denormalization, then keep only the full-frame statistics.
    meta = json.loads((pack / "meta.json").read_text())
    train = meta["splits"]["train"]
    frames = np.load(pack / "train.npy", mmap_mode="r", allow_pickle=False)
    expected = (175, 81, len(CHANNELS), SIZE, SIZE)
    if (frames.shape != expected or list(frames.shape) != train["shape"]
            or frames.dtype != np.dtype(meta["dtype"]) or len(train["trajectories"]) != len(frames)):
        raise ValueError(f"Unexpected train pack shape, dtype or trajectory count: {frames.shape} {frames.dtype}")
    mean = np.asarray(meta["channel_mean"], dtype=np.float32).reshape(len(CHANNELS), 1, 1)
    scale = np.asarray(meta["channel_scale"], dtype=np.float32).reshape(len(CHANNELS), 1, 1)
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid pack channel normalization")

    labels = [trajectory_group(file) for file, _ in train["trajectories"]]
    groups, group_idx = np.unique(labels, axis=0, return_inverse=True)
    if len(groups) != 45:
        raise ValueError(f"Expected 45 train groups, found {len(groups)}")
    members = [np.flatnonzero(group_idx == i) for i in range(len(groups))]
    stats = np.empty((*frames.shape[:2], len(STATISTICS)), dtype=np.float64)
    print(f"Train pack {frames.shape} {frames.dtype}, {len(groups)} groups", flush=True)
    for run, packed in enumerate(frames):
        fields = packed.astype(np.float32)
        fields *= scale
        fields += mean
        for time, frame in enumerate(fields):
            regions, _ = frame_statistics(frame)
            stats[run, time] = regions[0]
        if (run + 1) % 25 == 0 or run + 1 == len(frames):
            print(f"Processed {run + 1}/{len(frames)} runs", flush=True)
    if not np.isfinite(stats).all():
        raise ValueError("Nonfinite frame statistics")
    return list(frames.shape), groups, members, stats


def first_stable(drift, threshold):
    stays_below = np.logical_and.accumulate((drift < threshold)[::-1], axis=0)[::-1]
    return [int(np.argmax(stable)) if stable.any() else None for stable in stays_below.T]


def transfer_scores(group_stats, labels):
    """Fit OLS on group-frame rows and hold out a complete group across all bins."""
    frames = [group_stats[:, frame_slice(bounds)] for bounds in MATRIX_BINS]
    scores = np.empty((len(frames), len(frames), labels.shape[-1]))
    for source, source_frames in enumerate(frames):
        errors = np.zeros((len(frames), labels.shape[-1]))
        for held_out in range(len(labels)):
            train = np.arange(len(labels)) != held_out
            x = source_frames[train].reshape(-1, len(STATISTICS))
            y = np.repeat(labels[train], source_frames.shape[1], axis=0)
            center = x.mean(axis=0)
            scale = x.std(axis=0)
            scale[scale == 0] = 1
            y_center = y.mean(axis=0)
            coefficients = np.linalg.lstsq((x - center) / scale, y - y_center, rcond=None)[0]
            for target, target_frames in enumerate(frames):
                predicted = ((target_frames[held_out] - center) / scale) @ coefficients + y_center
                errors[target] += np.square(predicted - labels[held_out]).mean(axis=0)
        scores[source] = 1 - errors / np.square(labels - labels.mean(axis=0)).sum(axis=0)
    return scores


def lifetime(residuals, start):
    window = residuals[:, start:]
    early = (start, start + LATE[1] - LATE[0])
    early_energy = np.square(residuals[:, frame_slice(early)]).mean(axis=(0, 1))
    late_energy = np.square(residuals[:, frame_slice(LATE)]).mean(axis=(0, 1))
    median_acf = []
    pooled_acf = []
    for lag in LAGS:
        left, right = window[:, :-lag], window[:, lag:]
        norm = np.sqrt(np.square(left).sum(axis=1) * np.square(right).sum(axis=1))
        # The residual baseline is zero by construction. Centering each run
        # again would remove persistent offsets, which are part of the fingerprint.
        acf = np.divide((left * right).sum(axis=1), norm,
                        out=np.full_like(norm, np.nan), where=norm > 0)
        median_acf.append([
            np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else np.nan
            for col in acf.T
        ])
        pooled_acf.append(correlations(left, right))
    return {
        "early_frames": early,
        "median_acf": nullable(np.asarray(median_acf).T),
        "pooled_pearson_acf": nullable(np.asarray(pooled_acf).T),
        "early_energy": nullable(early_energy),
        "late_energy": nullable(late_energy),
        "late_over_early": nullable(np.divide(late_energy, early_energy,
                                             out=np.full_like(early_energy, np.nan),
                                             where=early_energy > 0)),
    }


def analyze(stats, groups, members):
    group_stats = np.stack([stats[group].mean(axis=0) for group in members])
    late = group_stats[:, frame_slice(LATE)].mean(axis=1)
    late_sd = late.std(axis=0)
    distance = np.abs(group_stats - late[:, None]).mean(axis=0)
    drift = np.divide(distance, late_sd, out=np.full_like(distance, np.nan), where=late_sd > 0)
    r_late = [correlations(group_stats[:, frame_slice(bounds)].mean(axis=1), late) for bounds in BINS]
    binned = [group_stats[:, frame_slice(bounds)].mean(axis=1) for bounds in MATRIX_BINS]
    r_matrix = np.array([[correlations(left, right) for right in binned] for left in binned])
    transfer = transfer_scores(group_stats, groups)

    scale = stats.std(axis=(0, 1))
    standardized = (stats - stats.mean(axis=(0, 1))) / np.where(scale > 0, scale, 1)
    residuals = np.concatenate([
        values - (values.sum(axis=0) - values) / (len(group) - 1)
        for group in members if len(group) > 1
        for values in (standardized[group],)
    ])
    return {
        "statistics": STATISTICS,
        "groups": [{"alpha": a, "zeta": z, "runs": len(group)} for (a, z), group in zip(groups, members)],
        "group_mean_trajectory": group_stats.tolist(),
        "loo_residual_runs": len(residuals),
        "late_frames": LATE,
        "late_group_sd": late_sd.tolist(),
        "bins": BINS,
        "matrix_bins": MATRIX_BINS,
        "D": nullable(drift.T),
        "T_stat": {str(threshold): first_stable(drift, threshold) for threshold in THRESHOLDS},
        "R_vs_late": nullable(np.asarray(r_late).T),
        "R_matrices": {name: nullable(r_matrix[:, :, STATISTICS.index(name)])
                       for name in ("speed_rms", "S_mean")},
        "transfer_R2": {name: nullable(transfer[:, :, i]) for i, name in enumerate(("alpha", "zeta"))},
        "lags": LAGS,
        "lifetime": {str(start): lifetime(residuals, start) for start in STARTS},
        "methods": {
            "drift": "Equal group weights and population SD of group means over frames 60–80.",
            "transfer": "OLS on group-frame rows with source-fold scaling. Hold out the entire group "
                        "and pool squared errors equally across groups and target frames.",
            "residual": "Subtract the other same-group runs at each frame after global standardization. "
                        "Exclude singleton groups. Report per-run zero-baseline cosine ACF medians "
                        "and pooled Pearson ACF. Energies average squared residuals.",
            "bins": "Inclusive frame indices. The nine-bin matrices split 70–80 into 70–79 and frame 80.",
        },
    }


def text_tables(report):
    def cells(values):
        return " ".join(f"{v:>7.3f}" if v is not None else f"{'NA':>7}" for v in values)

    def frame_labels(bins):
        return [str(lo) if lo == hi else f"{lo}-{hi}" for lo, hi in bins]

    lines = [
        f"Train pack {report['shape']} | {len(report['groups'])} groups | "
        f"{report['loo_residual_runs']} residual runs",
        "",
        "Drift and Pearson R vs frames 60–80",
        f"{'statistic':20} T<0.10 T<0.20 " + " ".join(f"{label:>7}" for label in frame_labels(BINS)),
    ]
    for i, name in enumerate(STATISTICS):
        starts = [report["T_stat"][str(threshold)][i] for threshold in THRESHOLDS]
        lines.append(f"{name:20} " + " ".join(f"{str(t) if t is not None else 'NA':>6}" for t in starts)
                     + " " + cells(report["R_vs_late"][i]))
    for kind, matrices in (("Pearson R", report["R_matrices"]), ("LOO transfer R²", report["transfer_R2"])):
        for name, matrix in matrices.items():
            labels = frame_labels(MATRIX_BINS)
            lines += ["", f"{name} {kind} (rows: source, columns: target)",
                      " " * 7 + " ".join(f"{label:>7}" for label in labels)]
            lines.extend(f"{label:>6} {cells(row)}" for label, row in zip(labels, matrix))

    for start, result in report["lifetime"].items():
        lo, hi = result["early_frames"]
        lines += ["", f"T0={start} median zero-baseline residual ACF | energy 60–80 / {lo}–{hi}",
                  f"{'statistic':20} " + " ".join(f"{lag:>7}" for lag in LAGS) + " |   ratio"]
        for name, acf, ratio in zip(STATISTICS, result["median_acf"], result["late_over_early"]):
            lines.append(f"{name:20} {cells(acf)} | {cells([ratio])}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    shape, groups, members, stats = load_train(args.pack)
    report = {"pack": str(args.pack), "split": "train", "shape": shape, **analyze(stats, groups, members)}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "raw_stationarity.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.output / "raw_stationarity.txt").write_text(text_tables(report))
    print(f"Wrote JSON and text tables to {args.output}", flush=True)


if __name__ == "__main__":
    main()
