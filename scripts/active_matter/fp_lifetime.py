#!/usr/bin/env python3
"""Measure how same-parameter trajectory fingerprints evolve in frozen embeddings."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from physics_jepa.v2_1.fingerprint import SPLITS, _row_means, _trajectory_codes


LAGS = (4, 8, 16, 24, 32, 48, 64)
TABLE_LAGS = (4, 16, 32, 48, 64)
LATE_START = 30
BIN_NAMES = ("early", "early_middle", "middle", "late_middle", "late")


def aligned_residuals(z, labels, ids):
    """Return (starts, residuals) blocks of shape (trajectories, starts, features)."""
    first, trajectories = _trajectory_codes(ids)
    _, groups = np.unique(labels[first], axis=0, return_inverse=True)
    groups = groups.ravel()
    if np.any(labels != labels[first][trajectories]):
        raise ValueError("A trajectory has multiple exact parameter pairs")
    starts = np.array([int(window.rsplit(":", 1)[1]) for window in ids.astype(str)])
    order = np.lexsort((starts, trajectories))
    if np.any((trajectories[order][1:] == trajectories[order][:-1]) &
              (starts[order][1:] == starts[order][:-1])):
        raise ValueError("Duplicate start within a trajectory")

    blocks = []
    for group, n in enumerate(np.bincount(groups)):
        if n < 2:
            continue
        rows = order[groups[trajectories[order]] == group]
        times, counts = np.unique(starts[rows], return_counts=True)
        common = times[counts == n]
        if not len(common):
            continue
        rows = rows[np.isin(starts[rows], common)]
        values = z[rows]
        mean = _row_means(values, np.tile(np.arange(len(common)), n))
        residual = (values - mean) * (n / (n - 1))
        blocks.append((common, residual.reshape(n, len(common), z.shape[1])))
    return len(groups), len(np.unique(groups)), blocks


def autocorrelation(blocks, min_start=None):
    result = {}
    for lag in LAGS:
        dot = first_energy = second_energy = 0.0
        pairs = 0
        for starts, residual in blocks:
            left = starts if min_start is None else starts[starts >= min_start]
            left = left[np.isin(left + lag, starts)]
            first = residual[:, np.searchsorted(starts, left)]
            second = residual[:, np.searchsorted(starts, left + lag)]
            dot += float(np.sum(first * second))
            first_energy += float(np.sum(first ** 2))
            second_energy += float(np.sum(second ** 2))
            pairs += len(left) * len(residual)
        denominator = np.sqrt(first_energy) * np.sqrt(second_energy)
        result[str(lag)] = {"value": float(dot / denominator) if denominator else None, "pairs": pairs}
    return result


def summarize(z, labels, ids):
    n_trajectories, n_groups, blocks = aligned_residuals(z, labels, ids)
    starts = np.unique(np.concatenate([times for times, _ in blocks])) if blocks else np.array([], dtype=int)
    energy = np.zeros(len(starts))
    counts = np.zeros(len(starts), dtype=int)
    persistent_energy = 0.0
    for times, residual in blocks:
        positions = np.searchsorted(starts, times)
        energy[positions] += np.sum(residual ** 2, axis=(0, 2))
        counts[positions] += len(residual)
        # Use the same window weights in the numerator and denominator.
        persistent_energy += float(np.sum(residual.mean(axis=1) ** 2)) * len(times)

    profile = energy / counts
    bins = {}
    for name, indices in zip(BIN_NAMES, np.array_split(np.arange(len(starts)), len(BIN_NAMES))):
        bins[name] = {
            "first_start": int(starts[indices[0]]) if len(indices) else None,
            "last_start": int(starts[indices[-1]]) if len(indices) else None,
            "starts": len(indices),
            "mean_energy": float(profile[indices].mean()) if len(indices) else None,
        }
    early, late = bins["early"]["mean_energy"], bins["late"]["mean_energy"]
    total_energy = float(energy.sum())
    return {
        "groups": n_groups,
        "trajectories": n_trajectories,
        "eligible_groups": len(blocks),
        "eligible_trajectories": sum(len(residual) for _, residual in blocks),
        "eligible_windows": int(counts.sum()),
        "F_bins": bins,
        "F_early_late_ratio": early / late if late else None,
        "persistent_fraction": persistent_energy / total_energy if total_energy else None,
        "autocorrelation": autocorrelation(blocks),
        "autocorrelation_late": autocorrelation(blocks, min_start=LATE_START),
    }


def analyze_archive(path):
    with np.load(path, allow_pickle=False) as archive:
        embeddings, labels, ids = (
            {split: archive[f"{key}_{split}"] for split in SPLITS} for key in ("X", "y", "ids")
        )
    for split in SPLITS:
        x = embeddings[split] = np.asarray(embeddings[split], dtype=np.float64)
        y, windows = labels[split], ids[split]
        if x.ndim != 2 or not x.size or y.shape != (len(x), 2) or windows.shape != (len(x),):
            raise ValueError(f"Expected nonempty aligned X_{split}, y_{split} and ids_{split} arrays in {path}")
        if windows.dtype.kind not in "SU" or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"Expected finite embeddings and labels and string IDs for {split} in {path}")

    scaler = StandardScaler().fit(embeddings["train"])
    return {
        "archive": str(path),
        "standardization": "train StandardScaler",
        "grouping": "exact alpha/zeta within each split, at least two trajectories, common starts",
        "residual": "leave-one-out at each start, no group-size rescaling",
        "F_bins": "five consecutive bins of observed starts, equal weight per start within each bin",
        "persistent_fraction": "run-mean residual energy / total residual energy, both window weighted",
        "overlap": "Four-frame embedding windows overlap for lags below 4.",
        "late_min_start": LATE_START,
        **{split: summarize(scaler.transform(embeddings[split]), labels[split], ids[split]) for split in SPLITS},
    }


def format_value(value):
    return "—" if value is None else f"{value:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Run directories containing eval/development.npz")
    parser.add_argument("--out", type=Path, required=True, help="Directory for per-run JSON reports")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print("Train metrics use unrescaled LOO residuals. Four-frame windows overlap for D < 4.")
    print("run | F early/late | persistent fraction | A(4) | A(16) | A(32) | A(48) | A(64) | val F ratio / P / A(64)")
    for run in args.runs:
        archive = run / "eval/development.npz"
        if not archive.is_file():
            print(f"Skipping {run.name} (missing {archive})", file=sys.stderr)
            continue
        report = analyze_archive(archive)
        (args.out / f"{run.name}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        train, val = report["train"], report["val"]
        metrics = [train["F_early_late_ratio"], train["persistent_fraction"]]
        metrics.extend(train["autocorrelation"][str(lag)]["value"] for lag in TABLE_LAGS)
        val_summary = [val["F_early_late_ratio"], val["persistent_fraction"], val["autocorrelation"]["64"]["value"]]
        print(" | ".join([run.name, *map(format_value, metrics), " / ".join(map(format_value, val_summary))]))


if __name__ == "__main__":
    main()
