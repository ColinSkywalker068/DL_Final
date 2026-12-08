"""Measure spatial and temporal fingerprints in the V2.1 Active Matter train pack."""

import argparse
import json
from pathlib import Path
import re

import numpy as np


SIZE = 224
DX = 10 / SIZE
CHANNELS = (
    "concentration", "velocity_x", "velocity_y", "D_xx", "D_xy", "D_yx", "D_yy",
    "E_xx", "E_xy", "E_yx", "E_yy",
)
STATISTICS = (
    "speed_mean", "speed_rms", "vorticity_rms", "S_mean", "S_std", "strain_rms",
    *(f"{channel}_std" for channel in CHANNELS),
)
ALL = slice(None)
A, B = slice(0, 100), slice(112, 212)
REGIONS = {"full": (ALL, ALL), "A": (A, ALL), "B": (B, ALL), "Q1": (A, A), "Q3": (B, B)}
LAGS = (4, 8, 16, 32, 48, 64)
TIMES = (5, 20, 40, 60, 80)
ACF_FIELDS = ("vorticity", "Qxx", "Qxy")
PARAMETER = re.compile(r"(?:^|_)(alpha|zeta)_([+-]?\d+(?:\.\d+)?)(?=_|$)")


def trajectory_group(file):
    values = dict(PARAMETER.findall(Path(file).stem))
    return float(values["alpha"]), float(values["zeta"])


def rms(values):
    return np.sqrt(np.square(values).mean())


def frame_statistics(frame):
    vx, vy = frame[1:3]
    vorticity = (
        np.roll(vy, -1, axis=0) - np.roll(vy, 1, axis=0)
        - np.roll(vx, -1, axis=1) + np.roll(vx, 1, axis=1)
    ) / (2 * DX)
    qxx = (frame[3] - frame[6]) / 2
    qxy = frame[4]
    order = 2 * np.hypot(qxx, qxy)
    speed_squared = vx**2 + vy**2
    speed = np.sqrt(speed_squared)
    strain_squared = np.square(frame[7:11]).sum(axis=0)

    results = []
    for x, y in REGIONS.values():
        channels = frame[:, x, y].std(axis=(-2, -1))
        results.append((
            speed[x, y].mean(), np.sqrt(speed_squared[x, y].mean()), rms(vorticity[x, y]),
            order[x, y].mean(), order[x, y].std(), np.sqrt(strain_squared[x, y].mean()),
            *channels,
        ))
    return results, (vorticity, qxx, qxy)


class RadialACF:
    def __init__(self):
        axis = np.minimum(np.arange(SIZE), SIZE - np.arange(SIZE))
        radius = np.hypot(axis[:, None], axis[None, :])
        self.inscribed = radius <= SIZE / 2
        self.bins = np.rint(radius[self.inscribed]).astype(int)
        self.counts = np.bincount(self.bins)

    def lengths(self, field):
        spectrum = np.fft.rfft2(field - field.mean(dtype=np.float64))
        spectrum[0, 0] = 0
        acf = np.fft.irfft2(np.abs(spectrum)**2, s=field.shape, axes=(-2, -1))
        if acf[0, 0] <= 0:
            return np.nan, np.nan
        radial = np.bincount(self.bins, weights=acf[self.inscribed]) / (self.counts * acf[0, 0])
        lengths = []
        for below in (radial < np.exp(-1), radial <= 0):
            crossing = np.flatnonzero(below)
            lengths.append(float(crossing[0]) if crossing.size else np.nan)
        return lengths


def correlations(left, right):
    left = left.reshape(-1, len(STATISTICS))
    right = right.reshape(-1, len(STATISTICS))
    left = left - left.mean(axis=0)
    right = right - right.mean(axis=0)
    denominator = np.sqrt(np.square(left).sum(axis=0) * np.square(right).sum(axis=0))
    return np.divide((left * right).sum(axis=0), denominator,
                     out=np.full_like(denominator, np.nan), where=denominator > 0)


def fingerprint_statistics(stats, members):
    full = stats[:, :, 0, :]
    mean = full.mean(axis=(0, 1))
    scale = full.std(axis=(0, 1))
    standardized = (stats - mean) / np.where(scale > 0, scale, 1)
    full = standardized[:, :, 0, :]
    run_means = full.mean(axis=1, keepdims=True)
    total = np.square(full - full.mean(axis=(0, 1))).sum(axis=(0, 1))
    temporal = np.square(full - run_means).sum(axis=(0, 1))
    between, fingerprint = np.zeros_like(total), np.zeros_like(total)
    residuals = np.full_like(standardized, np.nan)
    for group in members:
        center = run_means[group].mean(axis=0)
        between += len(group) * stats.shape[1] * np.square(center[0] - full.mean(axis=(0, 1)))
        fingerprint += stats.shape[1] * np.square(run_means[group] - center).sum(axis=(0, 1))
        if len(group) > 1:
            values = standardized[group]
            residuals[group] = values - (values.sum(axis=0) - values) / (len(group) - 1)

    np.testing.assert_allclose(between + fingerprint + temporal, total, rtol=1e-10, atol=1e-10)
    eligible = np.concatenate([group for group in members if len(group) > 1])
    e_full, e_a, e_b, e_q1, e_q3 = residuals[eligible].transpose(2, 0, 1, 3)
    time_bins = np.array_split(np.arange(stats.shape[1]), 5)
    columns = {
        "full_mean": mean,
        "full_std": scale,
        **{name: values / np.where(total > 0, total, np.nan) for name, values in (
            ("between_group", between), ("between_run_within_group", fingerprint), ("within_run", temporal),
        )},
        "halves": correlations(e_a, e_b),
        "quadrants": correlations(e_q1, e_q3),
        "full_A": correlations(e_full, e_a),
        "full_Q1": correlations(e_full, e_q1),
        "time_acf": np.stack([correlations(e_full[:, :-lag], e_full[:, lag:]) for lag in LAGS], axis=1),
        "time_energy": np.stack([np.square(e_full[:, t]).mean(axis=(0, 1)) for t in time_bins], axis=1),
    }
    rows = []
    for index, stat in enumerate(STATISTICS):
        rows.append({"statistic": stat, **{
            key: nullable(values[index]) for key, values in columns.items()
        }})
    return rows, [[int(t[0]), int(t[-1])] for t in time_bins], len(eligible)


def nullable(values):
    return np.where(np.isfinite(values), values, None).tolist()


def quantiles(values):
    if not values.size:
        return [None] * 3
    return np.percentile(values, (10, 50, 90)).tolist()


def spatial_statistics(lengths, alphas):
    rows = []
    for alpha in (None, *np.unique(alphas)):
        subset = lengths if alpha is None else lengths[alphas == alpha]
        for time_index, time in enumerate(TIMES):
            for field_index, field in enumerate(ACF_FIELDS):
                xi, zero = subset[:, time_index, field_index].T
                xi = xi[np.isfinite(xi)]
                zero = zero[np.isfinite(zero)]
                rows.append({
                    "alpha": alpha, "time": time, "field": field, "runs": len(subset),
                    "xi_count": len(xi), "zero_count": len(zero),
                    "xi_px": quantiles(xi), "xi_fraction": quantiles(xi / SIZE),
                    "zero_px": quantiles(zero), "zero_fraction": quantiles(zero / SIZE),
                    "regions": quantiles((SIZE / xi)**2),
                })
    return rows


def text_tables(report):
    def fmt(value, precision):
        return "NA" if value is None else f"{value:.{precision}f}"

    def cells(values, precision=3):
        return " ".join(fmt(value, precision) for value in values)

    rows = report["statistics"]
    lines = [
        f"Train pack {report['shape']} | {len(report['groups'])} groups | {report['loo_runs']} LOO runs",
        "",
        "Variance fractions and spatial LOO correlations",
        f"{'statistic':20} group fingerprint time | A:B Q1:Q3 full:A full:Q1",
    ]
    for row in rows:
        variance = cells([row[k] for k in ("between_group", "between_run_within_group", "within_run")])
        spatial = cells([row[k] for k in ("halves", "quadrants", "full_A", "full_Q1")])
        lines.append(f"{row['statistic']:20} {variance} | {spatial}")

    bins = " ".join(f"{lo}-{hi}" for lo, hi in report["time_bins_inclusive"])
    lines += ["", "Temporal LOO residual Pearson autocorrelation and mean squared energy",
              f"{'statistic':20} lags {' '.join(map(str, LAGS))} | energy bins {bins}"]
    for row in rows:
        lines.append(f"{row['statistic']:20} {cells(row['time_acf'])} | {cells(row['time_energy'])}")

    lines += ["", "Periodic radial ACF, p10/p50/p90 among observed crossings",
              "alpha t field | xi px | xi / 224 | zero px | zero / 224 | (224/xi)^2 | crossings xi zero / runs"]
    for row in report["spatial_acf"]:
        alpha = "all" if row["alpha"] is None else f"{row['alpha']:g}"
        values = " | ".join(cells(row[key], precision) for key, precision in (
            ("xi_px", 1), ("xi_fraction", 3), ("zero_px", 1), ("zero_fraction", 3), ("regions", 1),
        ))
        lines.append(f"{alpha:>4} {row['time']:2} {row['field']:9} | {values} | "
                     f"{row['xi_count']} {row['zero_count']} / {row['runs']}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((args.pack / "meta.json").read_text())
    train = meta["splits"]["train"]
    frames = np.load(args.pack / "train.npy", mmap_mode="r", allow_pickle=False)
    if (list(frames.shape) != train["shape"] or frames.shape[1:] != (81, len(CHANNELS), SIZE, SIZE)
            or frames.dtype != np.dtype(meta["dtype"]) or len(train["trajectories"]) != len(frames)):
        raise ValueError(f"Unexpected train pack shape, dtype or trajectory count: {frames.shape} {frames.dtype}")
    mean = np.asarray(meta["channel_mean"], dtype=np.float32).reshape(len(CHANNELS), 1, 1)
    scale = np.asarray(meta["channel_scale"], dtype=np.float32).reshape(len(CHANNELS), 1, 1)
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid pack channel normalization")

    labels = np.array([trajectory_group(file) for file, _ in train["trajectories"]])
    groups, group_idx = np.unique(labels, axis=0, return_inverse=True)
    members = [np.flatnonzero(group_idx == i) for i in range(len(groups))]
    stats = np.empty((*frames.shape[:2], len(REGIONS), len(STATISTICS)), dtype=np.float64)
    lengths = np.empty((len(frames), len(TIMES), len(ACF_FIELDS), 2), dtype=np.float64)
    radial = RadialACF()
    time_idx = {time: i for i, time in enumerate(TIMES)}
    print(f"Train pack {frames.shape} {frames.dtype}, {len(groups)} groups", flush=True)
    for run, packed in enumerate(frames):
        fields = packed.astype(np.float32)
        fields *= scale
        fields += mean
        for time, frame in enumerate(fields):
            stats[run, time], acf_fields = frame_statistics(frame)
            if time in time_idx:
                lengths[run, time_idx[time]] = [radial.lengths(field) for field in acf_fields]
        if (run + 1) % 25 == 0 or run + 1 == len(frames):
            print(f"Processed {run + 1}/{len(frames)} runs", flush=True)

    if not np.isfinite(stats).all():
        raise ValueError("Nonfinite frame statistics")
    statistics, bins, eligible = fingerprint_statistics(stats, members)
    report = {
        "pack": str(args.pack), "split": "train", "shape": list(frames.shape), "dx": DX,
        "groups": [{"alpha": alpha, "zeta": zeta, "runs": len(group)}
                   for (alpha, zeta), group in zip(groups, members)],
        "loo_runs": eligible, "lags": LAGS, "time_bins_inclusive": bins, "statistics": statistics,
        "spatial_acf_percentiles": [10, 50, 90], "spatial_acf": spatial_statistics(lengths, labels[:, 0]),
        "methods": {
            "variance": "Nested sums of squares. Group and run means average over all saved frames.",
            "temporal": "Pooled Pearson over runs and valid frame pairs. Residual energy is mean square.",
            "spatial_acf": "DC removed, periodic FFT, nearest-pixel annuli on a disk of radius 112. "
                           "First bins below 1/e and at or below zero. Quantiles omit missing crossings.",
            "strain": "Frobenius norm of the stored E tensor.",
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "raw_fingerprint.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.output / "raw_fingerprint.txt").write_text(text_tables(report))
    print(f"Wrote JSON and text tables to {args.output}", flush=True)


if __name__ == "__main__":
    main()
