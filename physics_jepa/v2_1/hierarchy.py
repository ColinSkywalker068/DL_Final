"""Frozen, train-only Hierarchical Source-Aware Covariance Decomposition.

Run with `python -m physics_jepa.v2_1.hierarchy --manifest runs.json --pack PACK
--output-dir RESULTS`. The manifest is a list of label, family, seed and
checkpoint records. Each label gets hierarchy.json and panel.npz. The
archive stores view plan columns (pack trajectory index, start, dx, dy, D4 ID).
Use --trajectories for a prefix of the pack and --skip-existing to resume.

Plug-in covariance describes the finite training set. Cross-view covariance
removes independent view noise from the between-view components. The
random-effects supplement targets population variances, with trajectories
modeled through their mean over the sampled starts. The specified group
correction still has finite-group centering bias: under iid group effects
its expectation is (1 - sum(w_g**2)) Sigma_grp - sum(w_g**2 / T_g) Sigma_fp,
where Sigma_fp is the population covariance of the trajectory-mean effect.
Cross-view and random-effects matrices can be indefinite.

Lag is computed once on raw clip means. CCA is invariant to invertible
linear transformations at fixed support. The reused lag statistic's
numerical rank cutoff and variance floor can depend on scaling.
"""

import argparse
import fcntl
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from physics_jepa.v1.data import FRAMES, RESOLUTION

from .d4 import D4Clips, D4_ORDER
from .data import Pack, PackedSplit, TRAJECTORY_FRAMES
from .panel import (
    HORIZONS,
    PANEL_SEED,
    _check_pack_normalization,
    _load_checkpoint_encoder,
    geometry,
    lag_curve,
)
from .training import encode


N_STARTS = TRAJECTORY_FRAMES - 2 * FRAMES + 1
VIEWS = 4
LAG_PAIRS = 16
LAG_PERMUTATIONS = 200
NULL_SEED = 0
BOOTSTRAP_REPS = 1000
BOOTSTRAP_SEED = 0
COMPONENTS = ("grp", "fp", "D", "A")
WEIGHTINGS = ("balanced", "trajectory")
PARAMETER = re.compile(r"(?:^|_)(alpha|zeta)_([^_]+)")


def sample_plan(trajectory_indices, *, seed=PANEL_SEED, resolution=RESOLUTION):
    """Build [T, S, V, 5] reader rows and [T, J, 2] lag starts."""
    indices = np.asarray(trajectory_indices, dtype=np.int64)
    rows = np.empty((len(indices), N_STARTS, VIEWS, 5), dtype=np.int64)
    rows[..., 0] = indices[:, None, None]
    rows[..., 1] = np.arange(N_STARTS)[None, :, None]
    pairs = np.empty((len(indices), LAG_PAIRS, 2), dtype=np.int64)
    lag_starts = N_STARTS - max(HORIZONS)
    for i, traj in enumerate(indices):
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(traj)]))
        rows[i, ..., 2:4] = rng.integers(resolution, size=(N_STARTS, VIEWS, 2))
        rows[i, ..., 4] = rng.integers(D4_ORDER, size=(N_STARTS, VIEWS))
        rng = np.random.default_rng(np.random.SeedSequence([seed, 1, int(traj)]))
        first = rng.integers(lag_starts, size=LAG_PAIRS)
        second = rng.integers(lag_starts - 1, size=LAG_PAIRS)
        pairs[i] = np.column_stack((first, second + (second >= first)))
    return rows, pairs


def _parameter_group(filename):
    values = {key: float(value) for key, value in PARAMETER.findall(Path(filename).stem)}
    if values.keys() != {"alpha", "zeta"} or not np.isfinite(list(values.values())).all():
        raise ValueError(f"Expected finite alpha and zeta in trajectory filename {filename!r}")
    return values["alpha"], values["zeta"]


def _moment(a, b=None):
    """Population second moment of residual rows, symmetrized for cross-view inputs."""
    a = a.reshape(-1, a.shape[-1])
    if b is None:
        return a.T @ a / len(a)
    cross = a.T @ b.reshape(a.shape) / len(a)
    return (cross + cross.T) / 2


def _group_stats(Z, groups):
    Z = np.asarray(Z, dtype=np.float64)
    groups = np.asarray(groups)
    if (Z.ndim != 4 or Z.shape[2] != VIEWS or min(Z.shape) == 0
            or groups.shape != (len(Z),) or not np.isfinite(Z).all()):
        raise ValueError("Expected finite Z[T,S,4,d] and one group index per trajectory")
    # Shift the origin before averaging so large offsets do not affect the residual check.
    Z = Z - Z[0, 0, 0]
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    means, means_a, means_b = [], [], []
    total, aug, dynamic, fp, cross_dynamic, cross_fp = [], [], [], [], [], []
    for g in range(len(counts)):
        views = Z[inverse == g]
        clips = views.mean(axis=2)
        traj = clips.mean(axis=1)
        mean = traj.mean(axis=0)
        a = views[:, :, :2].mean(axis=2)
        b = views[:, :, 2:].mean(axis=2)
        ta, tb = a.mean(axis=1), b.mean(axis=1)
        ma, mb = ta.mean(axis=0), tb.mean(axis=0)

        means.append(mean)
        means_a.append(ma)
        means_b.append(mb)
        total.append(_moment(views - mean))
        aug.append(_moment(views - clips[:, :, None]))
        dynamic.append(_moment(clips - traj[:, None]))
        fp.append(_moment(traj - mean))
        cross_dynamic.append(_moment(a - ta[:, None], b - tb[:, None]))
        cross_fp.append(_moment(ta - ma, tb - mb))
    return {
        "counts": counts,
        "means": np.stack(means),
        "means_a": np.stack(means_a),
        "means_b": np.stack(means_b),
        "within_total": np.stack(total),
        "plug_in": {"fp": np.stack(fp), "D": np.stack(dynamic), "A": np.stack(aug)},
        "cross_view": {
            "fp": np.stack(cross_fp), "D": np.stack(cross_dynamic),
            "A": np.stack(aug) * (VIEWS / (VIEWS - 1)),
        },
    }


def _group_weights(counts, weighting):
    weights = np.ones(len(counts)) if weighting == "balanced" else counts.astype(np.float64)
    return weights / weights.sum()


def _weighted(weights, matrices):
    return np.einsum("g,gij->ij", weights, matrices)


def _between(weights, a, b):
    a = a - weights @ a
    b = b - weights @ b
    cross = (a * weights[:, None]).T @ b
    return (cross + cross.T) / 2


def _relative(numerator, denominator):
    return numerator / denominator if denominator else (0.0 if numerator == 0 else None)


def _estimate(stats, weights):
    means = stats["means"]
    between = _between(weights, means, means)
    total = _weighted(weights, stats["within_total"]) + between
    plug = {"grp": between, **{name: _weighted(weights, c) for name, c in stats["plug_in"].items()}}
    cross = {
        "grp": _between(weights, stats["means_a"], stats["means_b"]),
        **{name: _weighted(weights, c) for name, c in stats["cross_view"].items()},
    }

    counts = stats["counts"]
    repeated = counts >= 2
    re_fp = re_grp = None
    if repeated.any():
        eligible = weights[repeated]
        correction = counts[repeated] / (counts[repeated] - 1)
        re_fp = _weighted(eligible * correction / eligible.sum(), stats["cross_view"]["fp"][repeated])
        re_grp = cross["grp"] - (weights / counts).sum() * re_fp
    random_effects = {**cross, "grp": re_grp, "fp": re_fp}

    residual = total - sum(plug.values())
    total_trace = float(np.trace(total))
    total_norm = float(np.linalg.norm(total))
    frobenius = float(np.linalg.norm(residual))
    trace = total_trace - sum(float(np.trace(c)) for c in plug.values())
    relative_frobenius = _relative(frobenius, total_norm)
    relative_trace = _relative(abs(trace), abs(total_trace))
    if relative_frobenius is None or relative_trace is None or max(relative_frobenius, relative_trace) >= 1e-10:
        raise ArithmeticError("Weighted plug-in covariance failed the total covariance identity")

    cross_total = sum(cross.values())
    gap = cross_total - total
    gap_norm = float(np.linalg.norm(gap))
    gap_trace = float(np.trace(gap))
    return {
        "C_total": total, "Cx_total": cross_total,
        "plug_in": plug, "cross_view": cross, "random_effects": random_effects,
        "identity": {
            "frobenius": frobenius, "relative_frobenius": relative_frobenius,
            "trace": trace, "relative_trace": relative_trace,
        },
        "cross_view_gap": {
            "frobenius": gap_norm, "relative_frobenius": _relative(gap_norm, total_norm),
            "trace": gap_trace, "relative_trace": _relative(gap_trace, total_trace),
        },
    }


def decompose(Z, groups):
    """Return float64 covariance matrices and identities for both group weightings."""
    stats = _group_stats(Z, groups)
    return {name: _estimate(stats, _group_weights(stats["counts"], name)) for name in WEIGHTINGS}


def _ratio(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator else None


def _summary(matrices, unreliable):
    traces = {name: float(np.trace(c)) if c is not None else None for name, c in matrices.items()}
    total = sum(traces.values()) if all(value is not None for value in traces.values()) else None
    grp, fp = traces["grp"], traces["fp"]
    return {
        "traces": traces,
        "total_trace": total,
        "fractions": {name: _ratio(value, total) for name, value in traces.items()},
        "fractions_unreliable": unreliable or total is None,
        "FI": _ratio(fp, grp + fp) if grp is not None and fp is not None else None,
        "participation_ratio": {
            name: _ratio(traces[name] ** 2, float(np.square(c).sum())) if c is not None else None
            for name, c in matrices.items()
        },
    }


def _ci(draws):
    draws = draws[np.isfinite(draws)]
    return np.percentile(draws, (2.5, 97.5)).tolist() if draws.size else None


def _divide_draws(num, den):
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=den != 0)


def _bootstrap(stats, weights, multiplicities, estimator):
    # An occurrence of a group carries all its trajectories, with the same
    # within-group estimates as the original. Recenter group means in each draw.
    weights = multiplicities * weights
    weights /= weights.sum(axis=1, keepdims=True)
    a, b = ((stats["means"],) * 2 if estimator == "plug_in" else (stats["means_a"], stats["means_b"]))
    a = a[None, :, :] - (weights @ a)[:, None, :]
    b = b[None, :, :] - (weights @ b)[:, None, :]
    group_trace = np.einsum("rg,rgd,rgd->r", weights, a, b)
    group_trace[(multiplicities != 0).sum(axis=1) == 1] = 0
    within = stats[estimator]
    per_group = np.column_stack([np.trace(within[name], axis1=1, axis2=2) for name in COMPONENTS[1:]])
    traces = np.column_stack((group_trace, weights @ per_group))
    fractions = _divide_draws(traces, traces.sum(axis=1, keepdims=True))
    fi = _divide_draws(traces[:, 1], traces[:, :2].sum(axis=1))
    return {
        "trace_ci95": {name: _ci(draws) for name, draws in zip(COMPONENTS, traces.T)},
        "fraction_ci95": {name: _ci(draws) for name, draws in zip(COMPONENTS, fractions.T)},
        "FI_ci95": _ci(fi),
    }


def _scale_report(Z, stats, multiplicities, raw_collapsed=()):
    flat = np.ascontiguousarray(Z.reshape(-1, Z.shape[-1]))
    rank = geometry(torch.from_numpy(flat))["effective_rank"]
    report = {}
    for name in WEIGHTINGS:
        weights = _group_weights(stats["counts"], name)
        estimate = _estimate(stats, weights)
        total = estimate["C_total"]
        trace = float(np.trace(total))
        largest_share = _ratio(float(np.linalg.eigvalsh(total)[-1]), trace)
        collapsed = rank < 2 or trace < 1e-8 or (largest_share is not None and largest_share > .95)
        report[name] = {
            "total_trace": trace,
            "effective_rank": rank,
            "largest_eigenvalue_share": largest_share,
            "collapsed": collapsed,
            "partial_collapse": rank < 5,
            "identity": estimate["identity"],
            "cross_view_gap": estimate["cross_view_gap"],
        }
        for estimator in ("plug_in", "cross_view", "random_effects"):
            summary = _summary(estimate[estimator], collapsed or name in raw_collapsed)
            if estimator != "random_effects":
                summary["bootstrap"] = _bootstrap(stats, weights, multiplicities, estimator)
            report[name][estimator] = summary
    return report


def analyze(Z, groups):
    """Report the two weightings on raw and balanced-dimension-standardized embeddings."""
    Z = np.asarray(Z)
    stats = _group_stats(Z, groups)
    counts = stats["counts"]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(len(counts), size=(BOOTSTRAP_REPS, len(counts)))
    multiplicities = np.stack([np.bincount(row, minlength=len(counts)) for row in draws])
    raw = _scale_report(Z, stats, multiplicities)
    balanced = _group_weights(counts, "balanced")
    mean = Z[0, 0, 0].astype(np.float64) + balanced @ stats["means"]
    total = _weighted(balanced, stats["within_total"]) + _between(balanced, stats["means"], stats["means"])
    sd = np.sqrt(np.diag(total))
    normalized = (Z - mean) / np.where(sd > 0, sd, 1)
    raw_collapsed = {name for name, row in raw.items() if row["collapsed"]}
    standardized = _scale_report(normalized, _group_stats(normalized, groups), multiplicities, raw_collapsed)
    return {
        "raw": raw, "standardized": standardized,
        "standardization": {"balanced_mean": mean.tolist(), "balanced_sd": sd.tolist()},
    }


def lag_statistics(context, pairs):
    """Use the same sampled context pairs at each horizon and the within-trajectory null."""
    context = np.asarray(context, dtype=np.float64)
    trajectories = np.arange(len(context))[:, None, None]
    source = context[trajectories, pairs]
    du = torch.from_numpy(source[:, :, 0] - source[:, :, 1])
    results = []
    for horizon in HORIZONS:
        target = torch.from_numpy(context[trajectories, pairs + horizon])
        dy = target[:, :, 0] - target[:, :, 1]
        row = lag_curve(du, dy, target_starts=target, n_permutations=LAG_PERMUTATIONS, seed=NULL_SEED)
        excess = row["tau"] - row["null_mean"]
        results.append({"horizon": horizon, **row, "excess": excess, "z": _ratio(excess, row["null_std"])})
    return results


@torch.inference_mode()
def _encode_views(encoder, reader, rows, bf16, batch_size):
    flat_rows = rows.reshape(-1, 5)
    z = None
    for start in range(0, len(flat_rows), batch_size):
        clips = reader.clips(flat_rows[start:start + batch_size])
        batch = encode(encoder, clips, bf16).cpu().numpy()
        del clips
        if z is None:
            z = np.empty((len(flat_rows), batch.shape[1]), dtype=np.float32)
        z[start:start + len(batch)] = batch
    return z.reshape(*rows.shape[:-1], z.shape[-1])


def _manifest_runs(manifest):
    runs = json.loads(manifest.read_text())
    if not isinstance(runs, list) or not runs:
        raise ValueError("The manifest must be a nonempty list of runs")
    labels = set()
    for run in runs:
        if not isinstance(run, dict) or not {"label", "family", "seed", "checkpoint"} <= run.keys():
            raise ValueError("Each manifest record needs label, family, seed and checkpoint")
        label = run["label"]
        if not isinstance(label, str) or Path(label).name != label or label in {"", ".", ".."} or label in labels:
            raise ValueError(f"Expected a unique directory name for label, got {label!r}")
        labels.add(label)
    return runs


def _code_commit():
    if commit := os.environ.get("HSCD_CODE_COMMIT"):
        return commit
    try:
        return subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _finished(directory, args):
    if not all((directory / name).is_file() for name in ("hierarchy.json", "panel.npz")):
        return False
    if args.skip_existing:
        return True
    if not args.force:
        raise FileExistsError(f"Finished result in {directory}; use --skip-existing or --force")
    return False


def _run_model(run, checkpoint, device, reader, pack, rows, pairs, groups, sampling, args):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with checkpoint.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
        handle.seek(0)
        encoder, stats, bf16, default_batch, update = _load_checkpoint_encoder(handle, device)
    _check_pack_normalization(pack, stats)
    batch_size = default_batch if args.batch_size is None else args.batch_size
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = perf_counter()
    Z = _encode_views(encoder, reader, rows, bf16, batch_size)
    seconds = perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    reserved = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    clips = int(np.prod(Z.shape[:-1]))
    clips_per_second = clips / seconds
    print(f"{run['label']}: encoded {clips} clips at {clips_per_second:.2f} clips/s; peak allocated bytes={peak}",
          flush=True)

    started = perf_counter()
    _, group_indices = np.unique(groups, axis=0, return_inverse=True)
    report = analyze(Z, group_indices)
    report["lag"] = lag_statistics(Z.mean(axis=2, dtype=np.float64), pairs)
    report.update({
        "label": run["label"], "family": run["family"], "seed": run["seed"],
        "checkpoint": str(checkpoint), "checkpoint_sha256": digest, "checkpoint_update": update,
        "code_commit": _code_commit(),
        "sampling": {**sampling, "latent_dim": Z.shape[-1]},
        "throughput": {
            "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "bf16": bf16, "batch_size": batch_size, "clips": clips, "clips_per_second": clips_per_second,
            "encoding_seconds": seconds, "analysis_seconds": perf_counter() - started,
            "projected_full_panel_encoding_minutes": sampling["full_pack_clips"] / clips_per_second / 60,
            "peak_gpu_allocated_bytes": peak, "peak_gpu_reserved_bytes": reserved,
        },
    })
    return Z, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--trajectories", type=int, help="Use the first K train trajectories in pack order")
    overwrite = parser.add_mutually_exclusive_group()
    overwrite.add_argument("--skip-existing", action="store_true")
    overwrite.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")

    runs = _manifest_runs(args.manifest)
    pending = [run for run in runs if not _finished(args.output_dir / run["label"], args)]
    if not pending:
        print("All manifest results already exist.", flush=True)
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this allocation")
    # Cap CPU analysis threads to the requested Slurm allocation or a small workstation default.
    torch.set_num_threads(min(4, int(os.getenv("SLURM_CPUS_PER_TASK", "4"))))
    pack = Pack(args.pack)
    trajectories = pack.meta["splits"]["train"]["trajectories"]
    count = len(trajectories) if args.trajectories is None else args.trajectories
    if not 1 <= count <= len(trajectories):
        parser.error(f"--trajectories must be between 1 and {len(trajectories)}")
    trajectories = trajectories[:count]
    trajectory_ids = np.array([f"{file}:{obj}" for file, obj in trajectories])
    groups = np.array([_parameter_group(file) for file, _ in trajectories], dtype=np.float64)
    resolution = pack.meta["splits"]["train"]["shape"][-1]
    rows, pairs = sample_plan(np.arange(count), resolution=resolution)
    started = perf_counter()
    reader = D4Clips(PackedSplit(pack, "train", device), pack.stats)
    pack_seconds = perf_counter() - started
    print(f"Loaded train pack with {reader.frames.shape[0]} trajectories in {pack_seconds:.2f} s", flush=True)
    sampling = {
        "split": "train", "pack": str(args.pack.resolve()), "pack_sha256": pack.identity,
        "pack_load_seconds": pack_seconds, "panel_seed": PANEL_SEED, "trajectories": count,
        "full_pack_trajectories": len(reader.frames), "groups": len(np.unique(groups, axis=0)),
        "starts_per_trajectory": N_STARTS, "start_range": [0, N_STARTS - 1],
        "clip_frames": FRAMES, "views_per_clip": VIEWS, "view_halves": [[0, 1], [2, 3]],
        "resolution": resolution, "full_pack_clips": len(reader.frames) * N_STARTS * VIEWS,
        "lag_pairs_per_trajectory": LAG_PAIRS, "lag_max_context_start": N_STARTS - 1 - max(HORIZONS),
        "lag_horizons": HORIZONS, "lag_permutations": LAG_PERMUTATIONS, "lag_null_seed": NULL_SEED,
        "bootstrap_reps": BOOTSTRAP_REPS, "bootstrap_seed": BOOTSTRAP_SEED,
    }
    for run in pending:
        label = run["label"]
        directory = args.output_dir / label
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / ".hierarchy.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if _finished(directory, args):
                continue
            checkpoint = (args.manifest.parent / run["checkpoint"]).resolve()
            Z, report = _run_model(
                run, checkpoint, device, reader, pack, rows, pairs, groups, sampling, args,
            )
            with TemporaryDirectory(dir=directory, prefix=".hierarchy-") as temp:
                stage = Path(temp)
                np.savez(stage / "panel.npz", Z=Z, trajectory_ids=trajectory_ids, groups=groups,
                         starts=np.arange(N_STARTS), view_plan=rows, lag_pairs=pairs)
                (stage / "hierarchy.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                # Publish the report last so an interrupted pair can be retried safely.
                (directory / "hierarchy.json").unlink(missing_ok=True)
                (stage / "panel.npz").replace(directory / "panel.npz")
                (stage / "hierarchy.json").replace(directory / "hierarchy.json")
            print(f"{label}: wrote {directory / 'hierarchy.json'}", flush=True)
            del Z, report


if __name__ == "__main__":
    main()
