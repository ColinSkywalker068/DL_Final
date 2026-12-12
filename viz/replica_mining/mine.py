"""Reproduce the configured miner and save the geometry of its input."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from physics_jepa.v2_1.data import Pack
from physics_jepa.v2_1.replicas import load_replica_partners, mine_partners, trajectory_descriptors


def projection(z, codes, means, dimensions):
    # Recover the matrix from the two eigendecompositions in trajectory_descriptors.
    residuals = z - means[codes]
    within = residuals.T @ residuals / len(z)
    centered = means - means.mean(axis=0)
    between = centered.T @ centered / len(means)
    values, vectors = np.linalg.eigh(within)
    if values[-1] > 0:
        whiten = (vectors * np.maximum(values, values[-1] * 1e-6) ** -0.5) @ vectors.T
    else:
        whiten = np.eye(z.shape[1])
    _, directions = np.linalg.eigh(whiten @ between @ whiten)
    return whiten @ directions[:, -dimensions:][:, ::-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()
    pack = Pack(args.pack)
    saved_path = args.data / "partners_u3000.json"
    saved, _ = load_replica_partners(saved_path, pack)
    update = json.loads(saved_path.read_text())["meta"]["update"]
    run = json.loads((args.data / "run.json").read_text())
    cfg = run["config"]
    mining = cfg["sampling"]["replica_mining"]
    seed = cfg["seed"] + update
    if mining["metric"] != "cosine" or mining["descriptor"] != "lda":
        raise ValueError("This figure uses Fisher descriptors and cosine mining")
    dimensions = mining["lda_dims"]
    with np.load(args.data / "embeddings.npz", allow_pickle=False) as source:
        if source["pack_identity"].item() != pack.identity:
            raise ValueError("Embeddings came from a different pack order")
        x = source["X_train"].astype(np.float64)
        codes, starts = source["trajectory"], source["start"]
        provenance = {key: source[key].item() for key in (
            "pack_identity", "pack_dtype", "pack_max_abs_frame_error_vs_fp32",
            "development_checkpoint_sha256", "development_checkpoint_update",
        )}

    reproduced = mine_partners(
        codes, starts, x, seed=seed,
        **{key: mining[key] for key in (
            "k", "min_start", "metric", "mutual", "control", "fallback", "descriptor", "lda_dims", "soft",
        )},
    )
    eligible = starts >= mining["min_start"]
    counts = np.bincount(codes[eligible], minlength=len(saved.neighbors))
    means = trajectory_descriptors(x, codes, eligible, counts)
    descriptors = trajectory_descriptors(x, codes, eligible, counts, dimensions)
    z_all = StandardScaler().fit_transform(x)
    z = z_all[eligible]
    matrix = projection(z, codes[eligible], means, dimensions)
    np.testing.assert_allclose(means @ matrix, descriptors, rtol=0, atol=1e-10)
    projection_error = float(np.max(np.abs(means @ matrix - descriptors)))
    unit = descriptors / np.linalg.norm(descriptors, axis=1, keepdims=True)
    cosine = np.clip(unit @ unit.T, -1, 1)
    top3 = np.asarray(reproduced.neighbors)
    similarities = np.asarray(reproduced.similarities)
    np.testing.assert_allclose(cosine[np.arange(len(top3))[:, None], top3], similarities, rtol=0, atol=1e-14)
    probabilities = np.stack([reproduced.probabilities(i) for i in range(len(top3))])
    saved_top3 = np.asarray(saved.neighbors)
    saved_similarities = np.asarray(saved.similarities)
    saved_probabilities = np.stack([saved.probabilities(i) for i in range(len(top3))])
    same_slots = top3 == saved_top3
    saved_pair_cosines = cosine[np.arange(len(top3))[:, None], saved_top3]
    agreement = {
        "seed": seed, "queries": len(top3), "eligible_windows": int(eligible.sum()),
        "identical_ordered_top3_rows": int(same_slots.all(axis=1).sum()),
        "identical_unordered_top3_rows": int((np.sort(top3) == np.sort(saved_top3)).all(axis=1).sum()),
        "max_abs_cosine_diff_same_pair": float(np.abs(saved_pair_cosines - saved_similarities).max()),
        "max_abs_cosine_diff_by_rank": float(np.abs(similarities - saved_similarities).max()),
        "projection_max_abs_error": projection_error,
        "development_input": "On-the-fly raw HDF5 resizing and float32 normalization before bf16 autocast",
        "refresh_input": "Train pack normalized before float16 storage, cast to float32 before bf16 autocast",
        **provenance,
    }

    ranked = cosine.copy()
    np.fill_diagonal(ranked, -np.inf)
    shuffled = np.random.default_rng(seed).permutation(len(ranked))
    top4 = shuffled[np.argsort(-ranked[:, shuffled], axis=1, kind="stable")[:, :4]]
    np.testing.assert_array_equal(top4[:, :3], top3)
    np.savez_compressed(
        args.data / "mined.npz", z_eligible=z, eligible_mask=eligible,
        trajectory=codes, start=starts, trajectory_means=means, projection=matrix,
        projected_windows=z_all @ matrix, descriptors=descriptors, cosine=cosine,
        top3=top3, similarities=similarities, probabilities=probabilities,
        fourth_neighbor=top4[:, 3], fourth_cosine=cosine[np.arange(len(top4)), top4[:, 3]],
        saved_top3=saved_top3, saved_similarities=saved_similarities, saved_probabilities=saved_probabilities,
        agreement_json=json.dumps(agreement, allow_nan=False),
    )
    print(json.dumps(agreement, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
