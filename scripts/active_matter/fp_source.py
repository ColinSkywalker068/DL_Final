"""Relate frozen V2.1 latent fingerprints to raw Active Matter train statistics."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve, svd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from fp_lifetime import _row_means, _trajectory_codes, aligned_residuals
from raw_fingerprint import CHANNELS, SIZE, STATISTICS, frame_statistics, nullable, trajectory_group


def load_raw(pack):
    meta = json.loads((pack / "meta.json").read_text())
    train = meta["splits"]["train"]
    frames = np.load(pack / "train.npy", mmap_mode="r", allow_pickle=False)
    keys = [(Path(file).name, int(run)) for file, run in train["trajectories"]]
    if (list(frames.shape) != train["shape"] or frames.shape[2:] != (len(CHANNELS), SIZE, SIZE)
            or frames.dtype != np.dtype(meta["dtype"]) or len(set(keys)) != len(frames)
            or len(keys) != len(frames)):
        raise ValueError(f"Unexpected train pack shape, dtype or trajectory IDs: {frames.shape}")
    mean = np.asarray(meta["channel_mean"], dtype=np.float32).reshape(-1, 1, 1)
    scale = np.asarray(meta["channel_scale"], dtype=np.float32).reshape(-1, 1, 1)
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid train pack channel normalization")

    stats = np.empty((*frames.shape[:2], len(STATISTICS)), dtype=np.float64)
    print(f"Reading train pack {frames.shape} {frames.dtype}", flush=True)
    for run, packed in enumerate(frames):
        fields = packed.astype(np.float32)
        fields *= scale
        fields += mean
        for start, frame in enumerate(fields):
            regions, _ = frame_statistics(frame)
            stats[run, start] = regions[0]  # Full frame.
        if (run + 1) % 25 == 0 or run + 1 == len(frames):
            print(f"Computed raw statistics for {run + 1}/{len(frames)} runs", flush=True)
    if not np.isfinite(stats).all():
        raise ValueError("Nonfinite raw statistics")
    return stats, {key: i for i, key in enumerate(keys)}


def fingerprints(archive, stats, pack_rows):
    with np.load(archive, allow_pickle=False) as data:
        z = np.asarray(data["X_train"], dtype=np.float64)
        labels = data["y_train"]
        ids = data["ids_train"]
    if (z.ndim != 2 or not z.size or labels.shape != (len(z), 2) or ids.shape != (len(z),)
            or ids.dtype.kind not in "SU" or not np.isfinite(z).all() or not np.isfinite(labels).all()):
        raise ValueError(f"Invalid train embedding, label or ID arrays in {archive}")

    first, runs = _trajectory_codes(ids)
    runs = runs.ravel()
    parts = [window.rsplit(":", 2) for window in ids.astype(str)]
    keys = [(Path(parts[i][0]).name, int(parts[i][1])) for i in first]
    if len(set(keys)) != len(keys) or set(keys) != set(pack_rows):
        raise ValueError(f"Train trajectories differ between pack and {archive}")
    starts = np.array([int(start) for _, _, start in parts])
    if starts.max() >= stats.shape[1]:
        raise ValueError(f"Window starts exceed the train pack in {archive}")
    if not np.allclose(labels[first], [trajectory_group(file) for file, _ in keys], rtol=0, atol=1e-6):
        raise ValueError(f"Pack filename labels disagree with embedding labels in {archive}")

    z = StandardScaler().fit_transform(z)
    raw = stats[[pack_rows[key] for key in keys]]
    raw_means = raw.mean(axis=1)
    raw_scaler = StandardScaler().fit(raw_means)
    raw_runs = raw_scaler.transform(raw_means)
    raw_starts = (raw[runs, starts] - raw_scaler.mean_) / raw_scaler.scale_

    run_values = np.column_stack((_row_means(z, runs)[first], raw_runs))
    _, groups = np.unique(labels[first], axis=0, return_inverse=True)
    groups = groups.ravel()
    counts = np.bincount(groups)[groups]
    keep = counts >= 2
    run_delta = run_values - _row_means(run_values, groups)
    run_residual = run_delta[keep] * (counts[keep] / (counts[keep] - 1))[:, None]
    _, _, window_blocks = aligned_residuals(np.column_stack((z, raw_starts)), labels, ids)
    return z.shape[1], (run_residual, groups[keep]), window_blocks


def ridge_gram(gram, penalty):
    """Penalize coefficients in units of training-fold predictor RMS."""
    diagonal = np.diag(gram)
    # The machine-scale floor handles predictors constant within the training groups.
    floor = max(diagonal.max(), 1e-20) * np.finfo(float).eps
    return gram + np.diag(penalty * np.maximum(diagonal, floor))


def canonical_weights(raw_gram, latent_gram, cross, penalty):
    def whitener(gram):
        variance, basis = eigh(ridge_gram(gram, penalty))
        return basis / np.sqrt(np.maximum(variance, variance[-1] * np.finfo(float).eps))

    raw_white, latent_white = whitener(raw_gram), whitener(latent_gram)
    left, _, right = svd(raw_white.T @ cross @ latent_white, full_matrices=False)
    raw_weights = raw_white @ left[:, :3]
    latent_weights = latent_white @ right[:3].T
    return raw_weights, latent_weights


def ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan),
                     where=np.asarray(denominator) > 0)


def score(residuals, groups, latent_dim, penalty):
    """Group-held-out, zero-intercept ridge and regularized CCA on LOO residuals."""
    latent, raw = np.split(residuals, [latent_dim], axis=1)
    raw_energy = np.square(raw).sum(axis=0)
    latent_energy = np.square(latent).sum()
    columns = np.arange(raw.shape[1])
    variants = [columns, *[columns[columns != j] for j in columns], *[np.array([j]) for j in columns]]

    fold_rows = [groups == group for group in np.unique(groups)]
    if len(fold_rows) < 2:
        raise ValueError("Need at least two eligible parameter groups for group-held-out analysis")
    moments = []
    for rows in fold_rows:
        x, y = raw[rows], latent[rows]
        moments.append((x.T @ x, y.T @ y, x.T @ y))
    total = tuple(np.sum(parts, axis=0) for parts in zip(*moments))
    errors = np.zeros(len(variants))
    decode_errors = np.zeros(len(columns))
    held_out_canonical = np.zeros((3, min(3, latent_dim)))
    for rows, moments_test in zip(fold_rows, moments):
        x, y = raw[rows], latent[rows]
        raw_gram, latent_gram, cross = (all_rows - test for all_rows, test in zip(total, moments_test))
        raw_ridge = ridge_gram(raw_gram, penalty)
        for i, selected in enumerate(variants):
            weights = solve(raw_ridge[np.ix_(selected, selected)], cross[selected], assume_a="pos")
            errors[i] += np.square(y - x[:, selected] @ weights).sum()
        weights = solve(ridge_gram(latent_gram, penalty), cross.T, assume_a="pos")
        decode_errors += np.square(x - y @ weights).sum(axis=0)
        a, b = canonical_weights(raw_gram, latent_gram, cross, penalty)
        p, q = x @ a, y @ b
        held_out_canonical += ((p * q).sum(axis=0), np.square(p).sum(axis=0), np.square(q).sum(axis=0))

    unexplained = ratio(errors, latent_energy)
    forward = 1 - unexplained
    reverse = 1 - ratio(decode_errors, raw_energy)
    a, b = canonical_weights(*total, penalty)
    p, q = raw @ a, latent @ b
    p_energy, q_energy = np.square(p).sum(axis=0), np.square(q).sum(axis=0)
    loadings = ratio(p.T @ raw, np.sqrt(p_energy[:, None] * raw_energy))
    correlations = ratio((p * q).sum(axis=0), np.sqrt(p_energy * q_energy))
    pq, pp, qq = held_out_canonical
    return {
        "rows": len(raw), "groups": len(fold_rows),
        "raw_to_latent_r2": nullable(forward[0]),
        "latent_energy_unexplained": nullable(unexplained[0]),
        "latent_to_raw_pooled_r2": nullable(1 - ratio(decode_errors.sum(), raw_energy.sum())),
        "statistics": {
            name: {
                "decode_r2": nullable(reverse[j]),
                "single_stat_r2": nullable(forward[1 + len(columns) + j]),
                "drop_one_r2": nullable(forward[1 + j]),
                "drop_one_delta_r2": nullable(forward[0] - forward[1 + j]),
            } for j, name in enumerate(STATISTICS)
        },
        "cca": [
            {"correlation": nullable(correlations[k]),
             "held_out_correlation": nullable(held_out),
             "raw_loadings": dict(zip(STATISTICS, nullable(row)))}
            for k, (held_out, row) in enumerate(zip(ratio(pq, np.sqrt(pp * qq)), loadings))
        ],
    }


def window_scores(blocks, latent_dim, penalty):
    if len(blocks) < 2:
        raise ValueError("Need shared window starts in at least two eligible parameter groups")
    starts = np.unique(np.concatenate([starts for starts, _ in blocks]))

    def evaluate(selections):
        values, groups = zip(*[
            (selected.reshape(-1, selected.shape[-1]), np.full(np.prod(selected.shape[:2]), group))
            for group, selected in selections
        ])
        if len(groups) < 2:
            return {"rows": sum(map(len, values)), "groups": len(groups)}
        return score(np.concatenate(values), np.concatenate(groups), latent_dim, penalty)

    pooled = evaluate([(group, residual) for group, (_, residual) in enumerate(blocks)])
    return pooled, {
        str(start): evaluate([(group, residual[:, times == start])
                              for group, (times, residual) in enumerate(blocks) if start in times])
        for start in starts
    }


def fmt(value):
    return "NA" if value is None else f"{value:.3f}"


def ranked(rows, metric):
    return sorted(rows, key=lambda name: rows[name][metric] if rows[name][metric] is not None else -np.inf,
                  reverse=True)


def text_tables(report):
    lines = [
        "TRAIN fingerprints | all 17 raw statistics | leave-one-parameter-group-out ridge",
        "run | scale | rows / groups | raw→latent R² | unexplained | latent→raw pooled R² | CCA fitted / held out",
    ]
    for run, result in report["runs"].items():
        for scale in ("run_mean", "matched_starts"):
            row = result[scale]
            cca = " ".join(fmt(c["correlation"]) for c in row["cca"])
            held = " ".join(fmt(c["held_out_correlation"]) for c in row["cca"])
            lines.append(
                f"{run} | {scale} | {row['rows']} / {row['groups']} | {fmt(row['raw_to_latent_r2'])} | "
                f"{fmt(row['latent_energy_unexplained'])} | {fmt(row['latent_to_raw_pooled_r2'])} | {cca} / {held}"
            )
    for run, result in report["runs"].items():
        for scale in ("run_mean", "matched_starts"):
            row = result[scale]
            lines.extend(("", f"{run} | {scale}",
                          "statistic              single R²   drop R²   Δ R²     decode R²"))
            for name in ranked(row["statistics"], "single_stat_r2"):
                values = row["statistics"][name]
                cells = " ".join(f"{fmt(values[key]):>9}" for key in (
                    "single_stat_r2", "drop_one_r2", "drop_one_delta_r2", "decode_r2"
                ))
                lines.append(f"{name:22} {cells}")
            for k, cca in enumerate(row["cca"], start=1):
                loads = cca["raw_loadings"]
                top = sorted(loads, key=lambda name: abs(loads[name] or 0), reverse=True)[:4]
                lines.append(f"CCA {k} largest raw loadings | " + ", ".join(f"{name} {fmt(loads[name])}" for name in top))
        start_scores = {t: row.get("raw_to_latent_r2") for t, row in result["per_start"].items()}
        observed = [v for v in start_scores.values() if v is not None]
        if observed:
            lines.append(f"Per-start raw→latent R² min / median / max | "
                         + " / ".join(map(fmt, (min(observed), np.median(observed), max(observed)))))

    lines.extend(("", "Interpretation (run means)", *interpretation(report)))
    return "\n".join(lines) + "\n"


def interpretation(report):
    learned = [entry["run_mean"] for run, entry in report["runs"].items() if not run.startswith("sigreg-")]
    if not learned:
        return ["The supplied runs contain only the SIGReg control.", "See the R² table for its linear scores.",
                "Unexplained energy refers to the 17 measured statistics and the held-out linear predictor."]
    names = [ranked(row["statistics"], "single_stat_r2")[0] for row in learned]
    concentration = [row["statistics"]["concentration_std"]["single_stat_r2"] for row in learned]
    full = [row["raw_to_latent_r2"] for row in learned]
    return [
        f"Best single run-mean statistics in run order: {', '.join(names)}.",
        f"Concentration std alone R²: {' / '.join(map(fmt, concentration))}. "
        f"All 17 statistics R²: {' / '.join(map(fmt, full))}.",
        "The remaining energy is the held-out linear prediction error relative to the zero-residual baseline.",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Run directories with eval/development.npz")
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--penalty", type=float, default=0.01)
    args = parser.parse_args()
    if not np.isfinite(args.penalty) or args.penalty <= 0:
        parser.error("--penalty must be finite and positive")
    if len({run.name for run in args.runs}) != len(args.runs):
        parser.error("Run names must be unique")

    report = {
        "split": "train", "pack": str(args.pack), "raw_statistics": STATISTICS,
        "penalty": args.penalty,
        "methods": {
            "residuals": "Each trajectory minus its other same-label trajectories, with at least two "
                         "trajectories per group. Time-resolved values use starts shared within each group.",
            "standardization": "Latents standardized over train windows, raw statistics over train run means. "
                               "Run means use all embedding windows and all 81 raw frames, respectively. "
                               "At time t the raw measurements use frame t.",
            "ridge": "Zero intercept in group-centered residual coordinates. Penalty times the training-fold "
                     "predictor sum of squares per column. R² is 1 - held-out SSE / residual energy. "
                     "Negative R² and unexplained fractions over 1 are retained.",
            "cca": "Regularized CCA with the same diagonal penalty on each side. Report Pearson correlations "
                   "of the canonical scores, and raw structure loadings (Pearson with each raw residual). "
                   "The held-out correlations pool cross-products and energies of fold-specific canonical "
                   "scores in component order.",
            "time": "Matched-start pooled scores use one model per fold for all starts. Per-start models "
                    "are refit independently and all folds hold out an entire parameter group.",
        },
        "runs": {},
    }

    with threadpool_limits(limits=1):
        stats, pack_rows = load_raw(args.pack)
        for run in args.runs:
            archive = run / "eval/development.npz"
            print(f"Analyzing {run.name}", flush=True)
            latent_dim, (residuals, groups), blocks = fingerprints(archive, stats, pack_rows)
            run_mean = score(residuals, groups, latent_dim, args.penalty)
            matched_starts, per_start = window_scores(blocks, latent_dim, args.penalty)
            report["runs"][run.name] = {
                "archive": str(archive), "run_mean": run_mean,
                "matched_starts": matched_starts, "per_start": per_start,
            }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "fp_source.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.out / "fp_source.txt").write_text(text_tables(report))
    print(f"Wrote fp_source.json and fp_source.txt to {args.out}", flush=True)


if __name__ == "__main__":
    main()
