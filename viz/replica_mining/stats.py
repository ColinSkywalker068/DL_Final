"""Summarize geometry, sampler replay, and post-hoc physical label agreement."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA


def distribution(values):
    quantiles = np.quantile(values, [0, .05, .25, .5, .75, .95, 1])
    return {
        "mean": float(values.mean()), "std": float(values.std()),
        **dict(zip(("min", "p05", "p25", "median", "p75", "p95", "max"), quantiles.tolist(), strict=True)),
    }


def variance_ratios(windows, codes, n):
    centers = np.zeros((n, windows.shape[1]))
    np.add.at(centers, codes, windows)
    centers /= np.bincount(codes, minlength=n)[:, None]
    between = centers.var(axis=0)
    within = ((windows - centers[codes]) ** 2).mean(axis=0)
    return {
        "trace_ratio": float(between.sum() / within.sum()),
        "per_dimension_ratio": (between / within).tolist(),
        "between_trace": float(between.sum()),
        "within_trace": float(within.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draw_verification", type=Path)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()
    draw_verification = json.loads(args.draw_verification.read_text())
    with np.load(args.data / "mined.npz", allow_pickle=False) as mined:
        neighbors = mined["saved_top3"]
        similarities, probabilities = mined["saved_similarities"], mined["saved_probabilities"]
        fourth = mined["fourth_cosine"]
        reproduced_gap = mined["similarities"][:, 2] - fourth
        estimated = mined["cosine"]
        eligible = mined["eligible_mask"]
        codes, z = mined["trajectory"][eligible], mined["z_eligible"]
        projected = mined["projected_windows"][eligible]
        agreement = json.loads(mined["agreement_json"].item())
    n, k = neighbors.shape
    np.fill_diagonal(estimated, -np.inf)
    estimated[np.arange(n)[:, None], neighbors] = -np.inf
    best_excluded = estimated.max(axis=1)
    labels = json.loads((args.data / "labels_posthoc.json").read_text())
    if [row["trajectory"] for row in labels] != list(range(n)):
        raise ValueError("Post-hoc labels differ from pack trajectory order")
    pairs = [(row["alpha"], row["zeta"]) for row in labels]
    array = np.array(pairs)
    match = np.all(array[neighbors] == array[:, None, :], axis=2)

    sampled_ranks = [[] for _ in range(n)]
    first = None
    with (args.data / "draws.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            query = int(row["query_trajectory"])
            rank = int(row["partner_rank"])
            partner = int(row["sampled_partner"])
            if neighbors[query, rank - 1] != partner or probabilities[query, rank - 1] != float(row["partner_probability"]):
                raise ValueError("Draw ranks or probabilities disagree with the saved table")
            sampled_ranks[query].append(rank)
            if first is None:
                first = {key: int(val) if key != "partner_probability" else float(val) for key, val in row.items()}
                first.update(
                    probabilities=probabilities[query].tolist(), query_alpha_zeta=pairs[query],
                    partner_alpha_zeta=pairs[partner], posthoc_match=bool(match[query, rank - 1]),
                )
    if sum(map(len, sampled_ranks)) != draw_verification["draws"]:
        raise ValueError("Draw count disagrees with replay verification")

    pca = PCA(n_components=2, svd_solver="full")
    pca_coordinates = pca.fit_transform(z)
    hist = Counter(pairs)
    stats = {
        "mining_agreement": agreement, "draw_verification": draw_verification, "first_anchor": first,
        "top1_match_count": int(match[:, 0].sum()), "top1_match_fraction": float(match[:, 0].mean()),
        "all_top3_match_count": int(match.all(axis=1).sum()), "all_top3_match_fraction": float(match.all(axis=1).mean()),
        "label_pair_counts": [{"alpha": a, "zeta": b, "trajectories": hist[a, b]} for a, b in sorted(hist)],
        "saved_cosine_by_rank": {str(i + 1): distribution(similarities[:, i]) for i in range(k)},
        "reproduced_fourth_neighbor_cosine": distribution(fourth),
        "estimated_best_cosine_outside_saved_top3": distribution(best_excluded),
        "saved_rank1_probability": distribution(probabilities[:, 0]),
        "between_within_variance": {
            "definition": "Between is population variance over trajectory means. Within is mean squared residual over eligible windows.",
            "z_scored_64d": variance_ratios(z, codes, n),
            "lda_8d": variance_ratios(projected, codes, n),
            "lda_first_two": variance_ratios(projected[:, :2], codes, n),
            "pca_first_two": variance_ratios(pca_coordinates, codes, n),
        },
        "pca_first_two_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "pca_first_two_explained_variance": pca.explained_variance_.tolist(),
    }
    (args.data / "stats.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")

    candidates = []
    for query, ranks in enumerate(sampled_ranks):
        row = {"query_trajectory": query}
        for i, partner in enumerate(neighbors[query], start=1):
            row[f"rank{i}_partner"] = int(partner)
            row[f"rank{i}_cosine"] = similarities[query, i - 1]
            row[f"rank{i}_probability"] = probabilities[query, i - 1]
        row.update(
            reproduced_fourth_cosine=fourth[query], reproduced_gap_3_to_4=reproduced_gap[query],
            estimated_best_cosine_outside_saved_top3=best_excluded[query],
            saved_rank3_gap_to_estimated_best_excluded=similarities[query, -1] - best_excluded[query],
            draw_count=len(ranks), sampled_ranks=json.dumps(ranks, separators=(",", ":")),
        )
        rank_counts = Counter(ranks)
        row.update({f"drawn_rank{i}_count": rank_counts[i] for i in range(1, k + 1)})
        row["posthoc_query_alpha"], row["posthoc_query_zeta"] = pairs[query]
        for i, partner in enumerate(neighbors[query], start=1):
            row[f"posthoc_rank{i}_alpha"], row[f"posthoc_rank{i}_zeta"] = pairs[partner]
            row[f"posthoc_rank{i}_match"] = bool(match[query, i - 1])
        candidates.append(row)
    with (args.data / "candidates.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(candidates[0]))
        writer.writeheader()
        writer.writerows(candidates)
    print(f"Wrote stats and candidates for {n} trajectories")
    print(f"Post-hoc matches: top-1 {stats['top1_match_count']}/{n}, all top-3 {stats['all_top3_match_count']}/{n}")
    print(json.dumps(first, allow_nan=False))


if __name__ == "__main__":
    main()
