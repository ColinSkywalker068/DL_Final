"""Measure parameter, trajectory and temporal variance in frozen development embeddings."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


SPLITS = ("train", "val")
COMPONENTS = ("between_parameter_group", "within_group_between_trajectory", "within_trajectory")
NEIGHBOR_COUNTS = (5, 20)
LABEL_DECIMALS = 6


def _trajectory_codes(ids):
    trajectories = []
    for window_id in ids.astype(str):
        parts = window_id.rsplit(":", 2)
        if len(parts) != 3 or not parts[0] or not all(part.isdecimal() for part in parts[1:]):
            raise ValueError(f"Expected a file:trajectory:start ID, got {window_id!r}")
        trajectories.append(":".join(parts[:2]))
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate window IDs within a split")
    return np.unique(trajectories, return_index=True, return_inverse=True)[1:]


def _row_means(z, codes):
    counts = np.bincount(codes)
    sums = np.zeros((len(counts), z.shape[1]), dtype=z.dtype)
    np.add.at(sums, codes, z)
    return (sums / counts[:, None])[codes]


def _decomposition(z, groups, trajectories):
    """Decompose the population covariance trace using one weight per window."""
    z = z - z[:1]
    group_mean = _row_means(z, groups)
    trajectory_mean = _row_means(z, trajectories)
    deviations = (group_mean - z.mean(0), trajectory_mean - group_mean, z - trajectory_mean)
    traces = {name: float(np.square(delta).sum() / len(z)) for name, delta in zip(COMPONENTS, deviations)}
    total = sum(traces.values())
    between, fingerprint, _ = traces.values()
    return {
        "total_trace": total,
        "traces": traces,
        "fractions": {name: value / total if total else None for name, value in traces.items()},
        "fingerprint_index": fingerprint / (between + fingerprint) if between + fingerprint else None,
    }


def _neighbor_stats(index, train_groups, train_trajectories, z, groups, exclude_trajectories=None):
    # Overfetch by the largest trajectory so every query can retain its k nearest eligible windows.
    extra = int(np.bincount(train_trajectories).max()) if exclude_trajectories is not None else 0
    search_k = min(len(train_groups), max(NEIGHBOR_COUNTS) + extra)
    metrics = {k: [] for k in NEIGHBOR_COUNTS}
    for start in range(0, len(z), 256):
        neighbors = index.kneighbors(z[start:start + 256], n_neighbors=search_k, return_distance=False)
        for query, candidates in enumerate(neighbors, start=start):
            if exclude_trajectories is not None:
                candidates = candidates[train_trajectories[candidates] != exclude_trajectories[query]]
            if not len(candidates):
                continue
            for k in NEIGHBOR_COUNTS:
                nearest = candidates[:k]
                _, counts = np.unique(train_trajectories[nearest], return_counts=True)
                metrics[k].append((len(nearest), np.mean(train_groups[nearest] == groups[query]),
                                   len(counts), counts.max() / len(nearest)))

    result = {}
    for k, rows in metrics.items():
        if rows:
            sizes, purity, distinct, modal = np.asarray(rows).T
            result[str(k)] = {
                "queries_with_neighbors": len(rows),
                "min_neighbors": int(sizes.min()),
                "max_neighbors": int(sizes.max()),
                "group_purity": float(purity.mean()),
                "mean_distinct_trajectories": float(distinct.mean()),
                "mean_modal_trajectory_fraction": float(modal.mean()),
            }
        else:
            result[str(k)] = dict(queries_with_neighbors=0, min_neighbors=0, max_neighbors=0,
                                  group_purity=None, mean_distinct_trajectories=None,
                                  mean_modal_trajectory_fraction=None)
    return result


def analyze(embeddings, labels, ids):
    """Return a JSON-ready analysis of aligned train and validation windows."""
    raw, rounded, trajectories, first_window = {}, {}, {}, {}
    for split in SPLITS:
        x = np.asarray(embeddings[split], dtype=np.float64)
        y = np.asarray(labels[split], dtype=np.float64)
        windows = np.asarray(ids[split])
        if x.ndim != 2 or not x.size or y.shape != (len(x), 2) or windows.shape != (len(x),):
            raise ValueError(f"Expected nonempty aligned X_{split}, y_{split} and ids_{split} arrays")
        if windows.dtype.kind not in "SU" or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"Expected finite embeddings and labels and string IDs for {split}")
        raw[split], rounded[split] = x, np.round(y, LABEL_DECIMALS)
        first_window[split], trajectories[split] = _trajectory_codes(windows)
    if raw["train"].shape[1] != raw["val"].shape[1]:
        raise ValueError("Train and validation embeddings must have the same feature dimension")

    scaler = StandardScaler().fit(raw["train"])
    z_scored = {split: scaler.transform(raw[split]) for split in SPLITS}
    pairs, codes = np.unique(np.concatenate([rounded[s] for s in SPLITS]), axis=0, return_inverse=True)
    groups = dict(zip(SPLITS, np.split(codes.ravel(), [len(raw["train"])])))
    report = {"covariance": "population, equal window weights", "label_round_decimals": LABEL_DECIMALS}

    with threadpool_limits(limits=1):
        index = NearestNeighbors(algorithm="brute", metric="euclidean", n_jobs=1).fit(z_scored["train"])
        for split in SPLITS:
            traj = trajectories[split]
            pair_ids, local_groups = np.unique(groups[split], return_inverse=True)
            trajectory_groups = local_groups[first_window[split]]
            if np.any(trajectory_groups[traj] != local_groups):
                raise ValueError(f"A trajectory in {split} has multiple parameter groups")
            trajectories_per_group = [
                {"alpha": float(alpha), "zeta": float(zeta), "trajectories": int(count)}
                for (alpha, zeta), count in zip(pairs[pair_ids], np.bincount(trajectory_groups))
            ]
            report[split] = {
                "counts": {"groups": len(pair_ids), "trajectories": len(trajectory_groups), "windows": len(traj),
                           "trajectories_per_group": trajectories_per_group},
                "raw": _decomposition(raw[split], local_groups, traj),
                "z_scored": _decomposition(z_scored[split], local_groups, traj),
                "neighbor_reference": "train, leave-one-trajectory-out" if split == "train" else "train",
                "neighbors": _neighbor_stats(index, groups["train"], trajectories["train"],
                                             z_scored[split], groups[split], traj if split == "train" else None),
            }
    shared = np.intersect1d(groups["train"], groups["val"])
    report["val"]["parameter_groups_shared_with_train"] = len(shared)
    if not len(shared):
        report["val"]["note"] = "No validation parameter groups occur in train."
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Frozen development.npz export")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    with np.load(args.archive, allow_pickle=False) as archive:
        report = analyze(*({s: archive[f"{key}_{s}"] for s in SPLITS} for key in ("X", "y", "ids")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Wrote trajectory fingerprint diagnostic to {args.output}")


if __name__ == "__main__":
    main()
