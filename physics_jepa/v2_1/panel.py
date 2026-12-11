"""Frozen, label-free evaluation for the V2.1 source-aware geometry proposal."""

import argparse
from itertools import islice
import os
from pathlib import Path

import torch


RESOLUTION = 224
HORIZONS = (4, 8, 16)
PANEL_SEED = 42
VARIANCE_FLOOR = 1e-12
MIN_SUPPORT_FRACTION = 0.1
SOURCES = ("A", "D", "P")


def sample_panel(n_traj, seed, J=4, horizons=HORIZONS, max_start=61):
    """Draw independent starts and two cyclic shifts per context and future clip."""
    horizons = tuple(horizons)
    if n_traj < 1 or J < 1 or max_start < 0 or not horizons or min(horizons) <= 0:
        raise ValueError("Need positive trajectory, pair and horizon counts, and max_start >= 0")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    return {
        "horizons": horizons,
        "starts": torch.randint(max_start + 1, (n_traj, J, 2), generator=rng, device="cpu"),
        "context_shifts": torch.randint(
            RESOLUTION, (n_traj, J, 2, 2, 2), generator=rng, device="cpu",
        ),
        "future_shifts": torch.randint(
            RESOLUTION, (n_traj, J, 2, len(horizons), 2, 2), generator=rng, device="cpu",
        ),
    }


@torch.inference_mode()
def encode_panel(encode_fn, frames_fn, plan, *, batch_size=8):
    """Encode batches of shifted normalized clips and return CPU float64 E and F.

    E is [trajectory, pair, t/s, view, latent]. F inserts horizon before view.
    The callbacks share an input device and the caller sets the encoder to eval mode.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    starts = plan["starts"]
    offsets = (0, *plan["horizons"])
    shifts = torch.cat((plan["context_shifts"].unsqueeze(3), plan["future_shifts"]), dim=3)

    def views():
        for traj, (traj_starts, traj_shifts) in enumerate(zip(starts.tolist(), shifts.tolist())):
            for pair_starts, pair_shifts in zip(traj_starts, traj_shifts):
                for start, start_shifts in zip(pair_starts, pair_shifts):
                    for offset, clip_shifts in zip(offsets, start_shifts):
                        clip = frames_fn(traj, start + offset)
                        for shift in clip_shifts:
                            yield torch.roll(clip, shifts=tuple(shift), dims=(-2, -1))

    embeddings = []
    stream = views()
    while clips := tuple(islice(stream, batch_size)):
        z = encode_fn(torch.stack(clips))
        if z.ndim != 2 or z.shape[0] != len(clips) or z.shape[1] == 0:
            raise ValueError("encode_fn must return one nonempty latent vector per clip")
        embeddings.append(z.to(device="cpu", dtype=torch.float64, copy=True))
    features = torch.cat(embeddings).reshape(*starts.shape, len(offsets), 2, -1)
    if not features.isfinite().all():
        raise ValueError("Panel embeddings contain NaN or infinity")
    return features[:, :, :, 0], features[:, :, :, 1:]


def _stats_tensor(x):
    return x.detach().to(device="cpu", dtype=torch.float64)


def geometry(Z):
    """Report sample covariance trace and effective rank of the centered singular spectrum."""
    if Z.ndim != 2 or Z.shape[0] < 2 or Z.shape[1] == 0:
        raise ValueError("Geometry requires a [sample, latent] matrix with at least two samples")
    Z = _stats_tensor(Z)
    Z = Z - Z[:1]
    centered = Z - Z.mean(0)
    total_variance = centered.square().sum().item() / (len(Z) - 1)
    singular = torch.linalg.svdvals(centered)
    positive = singular[singular > 0]
    p = positive / positive.sum()
    rank = (-(p * p.log()).sum()).exp().item() if p.numel() else 0.0
    return {"total_variance": total_variance, "effective_rank": rank}


def composition(E, *, bootstrap_reps=1000, seed=0):
    """Estimate the three source traces and percentile intervals by resampling trajectories."""
    if E.ndim != 5 or E.shape[2:4] != (2, 2) or E.shape[0] < 2 or min(E.shape) == 0:
        raise ValueError("Composition requires E[trajectory, pair, 2, 2, latent] with at least two trajectories")
    if bootstrap_reps < 1:
        raise ValueError("bootstrap_reps must be positive")
    E = _stats_tensor(E)
    a, b = E[:, :, 0, 0], E[:, :, 0, 1]
    c, e = E[:, :, 1, 0], E[:, :, 1, 1]
    A = 0.25 * ((a - b).square().sum(-1) + (c - e).square().sum(-1)).mean(1)
    D = 0.5 * ((a - c) * (b - e)).sum(-1).mean(1)
    U, V = ((a + b) / 2).mean(1), ((c + e) / 2).mean(1)
    U, V = U - U.mean(0), V - V.mean(0)
    R = len(U)
    dot = (U * V).sum(-1)
    estimates = torch.stack((A.mean(), D.mean(), dot.sum() / (R - 1)))
    total = estimates.sum().item()

    rng = torch.Generator(device="cpu").manual_seed(seed)
    indices = torch.randint(R, (bootstrap_reps, R), generator=rng, device="cpu")
    weights = torch.zeros(indices.shape, dtype=torch.float64, device="cpu")
    weights.scatter_add_(1, indices, torch.ones_like(weights))
    # Recenter the cross-covariance for each resample, including duplicated trajectories.
    sampled_dot = weights @ dot - ((weights @ U) * (weights @ V)).sum(-1) / R
    draws = torch.column_stack((weights @ A / R, weights @ D / R, sampled_dot / (R - 1)))
    quantiles = draws.new_tensor([0.025, 0.975])
    trace_ci = torch.quantile(draws, quantiles, dim=0).T.tolist()
    fractions = (estimates / total).tolist() if total else [None] * len(SOURCES)
    draw_totals = draws.sum(-1, keepdim=True)
    fraction_ci = [None] * len(SOURCES)
    if total and (draw_totals != 0).all():
        fraction_ci = torch.quantile(draws / draw_totals, quantiles, dim=0).T.tolist()
    return {
        "traces": dict(zip(SOURCES, estimates.tolist())),
        "total_trace": total,
        "trace_ci95": dict(zip(SOURCES, trace_ci)),
        "fractions": dict(zip(SOURCES, fractions)),
        "fraction_ci95": dict(zip(SOURCES, fraction_ci)),
    }


def _whiten(X, rtol):
    moment = X.T @ X / len(X)
    eigenvalues, basis = torch.linalg.eigh(moment)
    keep = eigenvalues > rtol * eigenvalues[-1]
    return X @ basis[:, keep] / eigenvalues[keep].sqrt(), moment.trace().item()


def _lag_score(source, target, d):
    cross = source.T @ target / len(source)
    # Squared Frobenius norm equals the sum of squared canonical correlations.
    return cross.square().sum().item() / d


def lag_curve(du, dy, *, target_starts=None, n_permutations=200, seed=0, rtol=1e-6):
    """Compute the reader-free lag statistic for one horizon.

    du and dy are paired differences, [N, d] or [R, J, d]. Supply the original
    two-view target means as [R, J, 2, d] for the within-trajectory shuffled null.
    """
    if du.ndim not in (2, 3) or dy.shape != du.shape or min(du.shape) == 0:
        raise ValueError("du and dy must have matching nonempty [N, d] or [R, J, d] shapes")
    if not 0 <= rtol < 1:
        raise ValueError("rtol must be in [0, 1)")
    d = du.shape[-1]
    source, source_var = _whiten(_stats_tensor(du).reshape(-1, d), rtol)
    target, target_var = _whiten(_stats_tensor(dy).reshape(-1, d), rtol)
    source_rank, target_rank = source.shape[1], target.shape[1]
    unreliable = (
        min(source_var, target_var) <= VARIANCE_FLOOR
        or min(source_rank, target_rank) < MIN_SUPPORT_FRACTION * d
    )
    result = {
        "tau": _lag_score(source, target, d),
        "support_ranks": {"context": source_rank, "future": target_rank},
        "difference_variance": {"context": source_var, "future": target_var},
        "unreliable": unreliable,
        "null_mean": None,
        "null_std": None,
    }
    if target_starts is not None:
        if du.ndim != 3 or target_starts.shape != (*du.shape[:-1], 2, d) or n_permutations < 1:
            raise ValueError("The null requires [R, J, 2, d] target starts and at least one permutation")
        R, J, _ = du.shape
        starts = _stats_tensor(target_starts).reshape(R, 2 * J, d)
        rng = torch.Generator(device="cpu").manual_seed(seed)
        trajectories = torch.arange(R, device="cpu")[:, None]
        null = []
        for _ in range(n_permutations):
            order = torch.stack([torch.randperm(2 * J, generator=rng, device="cpu") for _ in range(R)])
            shuffled = starts[trajectories, order].reshape(R, J, 2, d)
            differences = (shuffled[:, :, 0] - shuffled[:, :, 1]).reshape(-1, d)
            whitened, _ = _whiten(differences, rtol)
            null.append(_lag_score(source, whitened, d))
        scores = starts.new_tensor(null)
        result["null_mean"] = scores.mean().item()
        result["null_std"] = scores.std(correction=0).item()
    return result


def run_panel(
    encode_fn, frames_fn, n_traj, *, seed=PANEL_SEED, J=4, horizons=HORIZONS,
    max_start=61, batch_size=8, bootstrap_reps=1000, n_permutations=200,
    bootstrap_seed=0, null_seed=0,
):
    """Evaluate a frozen encoder and return one JSON-ready report."""
    if n_traj < 2:
        raise ValueError("At least two trajectories are required for composition")
    plan = sample_panel(n_traj, seed, J=J, horizons=horizons, max_start=max_start)
    E, F = encode_panel(encode_fn, frames_fn, plan, batch_size=batch_size)
    d = E.shape[-1]
    contexts = E.mean(dim=-2)
    futures = F.mean(dim=-2)
    du = contexts[:, :, 0] - contexts[:, :, 1]
    lag = []
    for i, h in enumerate(plan["horizons"]):
        starts = futures[:, :, :, i]
        dy = starts[:, :, 0] - starts[:, :, 1]
        lag.append({"horizon": h, **lag_curve(
            du, dy, target_starts=starts, n_permutations=n_permutations, seed=null_seed,
        )})
    return {
        "sampling": {
            "n_traj": n_traj, "pairs_per_trajectory": J, "max_start": max_start, "seed": seed,
            "horizons": list(plan["horizons"]), "latent_dim": d, "bootstrap_reps": bootstrap_reps,
            "bootstrap_seed": bootstrap_seed, "n_permutations": n_permutations, "null_seed": null_seed,
        },
        "geometry": geometry(E.reshape(-1, d)),
        "composition": composition(E, bootstrap_reps=bootstrap_reps, seed=bootstrap_seed),
        "lag_curve": lag,
    }


def packed_panel_inputs(encoder, packed, bf16):
    """Adapt resident normalized frames and a frozen encoder to the panel callbacks."""
    from physics_jepa.v1.data import FRAMES

    from .training import encode

    encoder.eval()

    def frames(traj, start):
        return packed.frames[traj, start:start + FRAMES].transpose(0, 1)

    def encode_batch(batch):
        return encode(encoder, batch.float(), bf16)

    return encode_batch, frames


def _load_checkpoint_encoder(checkpoint, device):
    """Load a frozen V1 encoder and the training settings shared by the panels."""
    from physics_jepa.v1.model import Encoder

    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = saved["config"]
    weights = saved.get("encoder")
    if weights is None:
        weights = {key.removeprefix("encoder."): value for key, value in saved["model"].items()
                   if key.startswith("encoder.")}
    encoder = Encoder(**config["model"]).to(device).requires_grad_(False).eval()
    encoder.load_state_dict(weights)
    del weights
    stats = saved["stats"]
    update = saved.get("update")
    del saved
    bf16 = config["train"]["bf16"] and device.type == "cuda" and torch.cuda.is_bf16_supported()
    default_batch = config["train"]["eval_batch"]
    return encoder, stats, bf16, default_batch, update


def _check_pack_normalization(pack, stats):
    if any(not torch.equal(value, stats[key]) for key, value in pack.stats.items()):
        raise ValueError("Pack normalization must match the checkpoint")


def _checkpoint_adapter(checkpoint, root, split, device, frame_cache, pack_path):
    from physics_jepa.v1.data import FRAMES, Observations
    from physics_jepa.v1.training import ChannelNormalization

    encoder, stats, bf16, default_batch, update = _load_checkpoint_encoder(checkpoint, device)
    if pack_path is not None:
        from .data import Pack, PackedSplit

        pack = Pack(pack_path)
        _check_pack_normalization(pack, stats)
        packed = PackedSplit(pack, split, device)
        encode, frames = packed_panel_inputs(encoder, packed, bf16)
        return encode, frames, pack.meta["splits"][split]["trajectories"], default_batch, update

    normalize = ChannelNormalization(stats, torch.device("cpu"))
    observations = Observations(root, split, labels=False, frame_cache=frame_cache if split == "valid" else None)
    trajectories = sorted({(file, obj) for file, obj, _ in observations.index})

    def frames(traj, start):
        file, obj = trajectories[traj]
        # Late futures are valid clips even beyond the official paired-window index.
        clip = observations._resized_frames(file, obj, start, start + FRAMES).transpose(0, 1)
        return normalize(clip.unsqueeze(0)).squeeze(0)

    def encode(batch):
        with torch.autocast(device.type, enabled=bf16, dtype=torch.bfloat16):
            return encoder(batch.to(device)).float()

    return encode, frames, trajectories, default_batch, update


def main(argv=None):
    workspace = Path(__file__).resolve().parents[4]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--final", action="store_true", help="Allow final evaluation on the test split")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path(os.getenv(
        "THE_WELL_DATA_DIR", workspace / "data/the_well",
    )) / "active_matter")
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--frame-cache", type=Path, help="Existing V1 frame cache for validation")
    cache.add_argument("--pack", type=Path, help="V2.1 pack containing pre-normalized validation frames")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, help="Defaults to the checkpoint's evaluation batch size")
    parser.add_argument("--pairs", type=int, default=4, help="Pairs of starts per trajectory (default: 4)")
    parser.add_argument("--seed", type=int, default=PANEL_SEED)
    args = parser.parse_args(argv)
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    if args.split == "test" and not args.final:
        parser.error("--split test requires --final")
    if args.pack is not None and args.split != "valid":
        parser.error("--pack supplies validation frames; use --data for final test evaluation")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this allocation")
    torch.set_num_threads(args.threads)

    from physics_jepa.v1.evaluation import save_report

    encode, frames, trajectories, default_batch, update = _checkpoint_adapter(
        args.checkpoint, args.data, args.split, torch.device(args.device), args.frame_cache, args.pack,
    )
    batch_size = default_batch if args.batch_size is None else args.batch_size
    report = run_panel(encode, frames, len(trajectories), seed=args.seed, J=args.pairs, batch_size=batch_size)
    report.update(split=args.split, checkpoint=str(args.checkpoint), trajectories=trajectories)
    if update is not None:
        report["update"] = update
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_report(args.output, report)


if __name__ == "__main__":
    main()
