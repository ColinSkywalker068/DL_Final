#!/usr/bin/env python3
"""Evaluate cross-trajectory nearest neighbors in frozen development embeddings."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics.pairwise import cosine_distances, euclidean_distances
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from physics_jepa.v2_1.fingerprint import SPLITS, _row_means, _trajectory_codes
from scripts.active_matter.fp_lifetime import format_value


KS = (1, 3, 5)
TIME_RADIUS = 2
LATE_START = 20
TIE_SEED = 0
DISTANCES = {"euclidean": euclidean_distances, "cosine": cosine_distances}


def neighbors(features, trajectories, distance, starts=None):
    """Return up to five eligible neighbors per query, padded with -1."""
    result = np.full((len(features), max(KS)), -1, dtype=int)
    # IDs contain parameter values, and archive order can correlate with group.
    candidate_order = np.random.default_rng(TIE_SEED).permutation(len(features))
    times = (None,) if starts is None else np.unique(starts)
    for time in times:
        queries = np.arange(len(features))
        candidates = candidate_order
        if time is not None:
            queries = np.flatnonzero(starts == time)
            candidates = candidates[np.abs(starts[candidates] - time) <= TIME_RADIUS]
        pool = features[candidates]
        for start in range(0, len(queries), 256):
            block = queries[start:start + 256]
            distances = distance(features[block], pool)
            distances[trajectories[block, None] == trajectories[candidates]] = np.inf
            rows = np.arange(len(block))
            for rank in range(max(KS)):
                best = distances.argmin(axis=1)
                valid = np.isfinite(distances[rows, best])
                result[block[valid], rank] = candidates[best[valid]]
                distances[rows, best] = np.inf
    return result


def pair_metrics(labels, label_sd, left, right):
    if not len(left):
        return dict(pairs=0, same_group_rate=None, mean_abs_delta_alpha_sd=None,
                    mean_abs_delta_zeta_sd=None)
    delta = np.abs(labels[left] - labels[right])
    alpha, zeta = (delta / label_sd).mean(axis=0)
    return dict(pairs=len(left), same_group_rate=float(np.all(delta == 0, axis=1).mean()),
                mean_abs_delta_alpha_sd=float(alpha), mean_abs_delta_zeta_sd=float(zeta))


def score_neighbors(indices, labels, label_sd, sibling_counts=None):
    metrics = {}
    for k in KS:
        left, rank = np.nonzero(indices[:, :k] >= 0)
        metrics[str(k)] = {
            **pair_metrics(labels, label_sd, left, indices[left, rank]),
            "queries_with_neighbors": int(len(np.unique(left))),
        }

    nearest = indices[:, 0]
    left = np.flatnonzero(nearest > np.arange(len(nearest)))
    left = left[nearest[nearest[left]] == left]
    metrics["mutual_1nn"] = {
        **pair_metrics(labels, label_sd, left, nearest[left]),
        "covered_queries": 2 * len(left),
        "coverage": 2 * len(left) / len(indices) if len(indices) else None,
    }

    if sibling_counts is not None:
        eligible = sibling_counts > 0
        top3 = indices[:, :3]
        found = (top3 >= 0) & np.all(labels[:, None, :] == labels[top3], axis=2)
        recall = found.sum(axis=1)[eligible] / sibling_counts[eligible]
        metrics["top3_sibling_recall"] = {
            "mean": float(recall.mean()) if len(recall) else None,
            "eligible_queries": len(recall),
        }
    return metrics


def run_means(features, trajectories, rows):
    """Return equal-window means and their trajectory codes for selected rows."""
    if not len(rows):
        return features[:0], trajectories[:0]
    runs, first, codes = np.unique(trajectories[rows], return_index=True, return_inverse=True)
    return _row_means(features[rows], codes.ravel())[first], runs


def group_chance(run_labels):
    """Exact random-other-run probability by group and averaged over query runs."""
    labels, codes, counts = np.unique(run_labels, axis=0, return_inverse=True, return_counts=True)
    n_runs = len(run_labels)
    chance = (counts - 1) / (n_runs - 1) if n_runs > 1 else [None] * len(counts)
    return {
        "trajectories": n_runs,
        "groups": len(labels),
        "mean": float(np.average(chance, weights=counts)) if n_runs > 1 else None,
        "by_group": [
            dict(alpha=float(alpha), zeta=float(zeta), trajectories=int(count), chance=probability)
            for (alpha, zeta), count, probability in zip(labels, counts, chance)
        ],
    }, counts[codes.ravel()] - 1


def analyze_split(features, labels, ids, label_sd):
    first, trajectories = _trajectory_codes(ids)
    trajectories = trajectories.ravel()
    starts = np.array([int(window.rsplit(":", 1)[1]) for window in ids.astype(str)])
    _, time_codes = np.unique(starts, return_inverse=True)
    residuals = features - _row_means(features, time_codes.ravel())
    means, runs = run_means(features, trajectories, np.arange(len(features)))
    late_means, late_runs = run_means(features, trajectories, np.flatnonzero(starts >= LATE_START))

    # Labels enter the scoring path only. Trajectory codes are used for exclusion.
    run_labels = labels[first]
    if np.any(labels != run_labels[trajectories]):
        raise ValueError("A trajectory has multiple alpha/zeta pairs")
    chance, siblings = group_chance(run_labels[runs])
    late_chance, late_siblings = group_chance(run_labels[late_runs])
    report = {
        "windows": len(features),
        "chance": chance,
        "late_chance": late_chance,
        "distances": {},
    }
    for name, distance in DISTANCES.items():
        modes = {
            "M1": (neighbors(features, trajectories, distance), labels, None),
            "M2": (neighbors(features, trajectories, distance, starts), labels, None),
            "M3": (neighbors(means, runs, distance), run_labels[runs], siblings),
            "M3-late": (neighbors(late_means, late_runs, distance), run_labels[late_runs], late_siblings),
            "M4": (neighbors(residuals, trajectories, distance, starts), labels, None),
        }
        report["distances"][name] = {
            mode: score_neighbors(indices, targets, label_sd, counts)
            for mode, (indices, targets, counts) in modes.items()
        }
    return report


def analyze_archive(path):
    with np.load(path, allow_pickle=False) as archive:
        splits = {
            split: (archive[f"X_{split}"].astype(np.float64),
                    archive[f"y_{split}"].astype(np.float64), archive[f"ids_{split}"])
            for split in SPLITS
        }
    for split, (features, labels, ids) in splits.items():
        if (features.ndim != 2 or not features.size or labels.shape != (len(features), 2)
                or ids.shape != (len(features),) or ids.dtype.kind not in "SU"
                or not np.isfinite(features).all() or not np.isfinite(labels).all()):
            raise ValueError(f"Invalid embedding, label or ID arrays in {path} ({split})")
    train_features, train_labels, _ = splits["train"]
    scaler = StandardScaler().fit(train_features)
    label_sd = train_labels.std(axis=0)
    if np.any(label_sd == 0):
        raise ValueError(f"Zero train label SD in {path}")
    return {
        "archive": str(path),
        "train_label_sd": dict(zip(("alpha", "zeta"), label_sd.tolist())),
        **{
            split: analyze_split(scaler.transform(features), labels, ids, label_sd)
            for split, (features, labels, ids) in splits.items()
        },
    }


def table(report):
    lines = [
        "Cells are train / val. Mutual M2 shows purity @ query coverage.",
        "Label errors are in units of the train label SD.",
    ]
    for distance in DISTANCES:
        lines.extend([
            "",
            f"**{distance.capitalize()}**",
            "",
            "| Run | M1@1 | M2@1 | M2@5 | M3@1 | M3-late@1 | M4@1 | Mutual M2 | Δα M2@1 | Δζ M2@1 |",
            "|---|" + "---:|" * 9,
        ])
        for run, result in report["runs"].items():
            train, val = (result[split]["distances"][distance] for split in SPLITS)
            cells = [
                " / ".join(format_value(split[mode][k]["same_group_rate"]) for split in (train, val))
                for mode, k in (("M1", "1"), ("M2", "1"), ("M2", "5"), ("M3", "1"),
                                ("M3-late", "1"), ("M4", "1"))
            ]
            cells.append(" / ".join(
                f"{format_value(metric['same_group_rate'])} @ {format_value(metric['coverage'])}"
                for metric in (train["M2"]["mutual_1nn"], val["M2"]["mutual_1nn"])
            ))
            cells.extend(" / ".join(format_value(split["M2"]["1"][key]) for split in (train, val))
                         for key in ("mean_abs_delta_alpha_sd", "mean_abs_delta_zeta_sd"))
            lines.append("| " + " | ".join([run, *cells]) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Run folders containing eval/development.npz")
    parser.add_argument("--out", type=Path, required=True, help="Directory for JSON and text reports")
    args = parser.parse_args()
    report = {
        "method": {
            "feature_scaling": "Train-window StandardScaler, applied to both splits",
            "label_scaling": "Population SD of train-window labels, used only for scoring",
            "search": "Exact within each split, excluding the query trajectory",
            "clip_top_k": "Window pairs, allowing multiple neighbors from the same other trajectory",
            "time_radius": TIME_RADIUS,
            "late_min_start": LATE_START,
            "m4_centering": "Within-split population mean at each exact start",
            "chance": "Uniform other trajectory, with equal weight per query trajectory",
            "top3_sibling_recall": "Mean fraction found over query trajectories with at least one sibling",
            "mutual_coverage": "Fraction of queries in an undirected reciprocal top-1 pair",
            "tie_seed": TIE_SEED,
        },
        "runs": {},
        "unavailable_archives": [],
    }
    with threadpool_limits(limits=1):
        for run in args.runs:
            path = run / "eval/development.npz"
            try:
                report["runs"][run.name] = analyze_archive(path)
            except (FileNotFoundError, PermissionError):
                report["unavailable_archives"].append(str(path))
                print(f"Skipping unavailable archive {path}", file=sys.stderr)
            else:
                print(f"Analyzed {run.name}", file=sys.stderr)
    if not report["runs"]:
        parser.exit(1, "No readable development archives\n")
    args.out.mkdir(parents=True, exist_ok=True)
    text = table(report)
    (args.out / "replica_mining.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.out / "replica_mining.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
