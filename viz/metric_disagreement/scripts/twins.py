"""Search the frozen healthy checkpoints for metric twins."""

from itertools import combinations
from statistics import median

from analysis_common import ABS_CORR, LOSS, OUTCOMES, VARIANCE, cohorts, csv_read, csv_write, value
from stage3_common import MSE, NORMALIZED, RANK

BASE = "rank_variance_correlation"
STRICT = "plus_normalized_loss_and_same_seed"
REQUIRED = (RANK, VARIANCE, ABS_CORR)
DETAILS = ("run", "method_family", "config_id", "host", "update", "seed", *REQUIRED, LOSS,
           NORMALIZED, *OUTCOMES, "comparability_notes")
COUNT_FIELDS = ("n_pairs", "n_ge_1_25x", "n_ge_2x", "median_ratio", "max_ratio",
                "n_configurations", "n_configurations_ge_2x")


def ratio(a, b):
    if a == b:
        return 1.0
    return max(a, b) / min(a, b) if min(a, b) > 0 else float("inf")


def close(a, b, field, threshold):
    x, y = value(a, field), value(b, field)
    return x is not None and y is not None and ratio(x, y) <= threshold


def search(rows):
    pairs = []
    for a, b in combinations(rows, 2):
        if not all(close(a, b, field, 1.10) for field in REQUIRED):
            continue
        x, y = sorted((a, b), key=lambda r: (-value(r, MSE), r["run"]))
        strict = x["seed"] == y["seed"] and close(x, y, NORMALIZED, 1.25)
        pairs.append((ratio(value(x, MSE), value(y, MSE)), strict, x, y))
    return sorted(pairs, key=lambda p: (-p[0], p[2]["run"], p[3]["run"]))


def config_count(pairs):
    return len({row["config_id"] for pair in pairs for row in pair[2:]})


def main():
    groups, _ = cohorts(csv_read("all_metrics.csv"))
    pairs = search(groups["frozen_healthy"])
    hits = []
    for mse_ratio, strict, x, y in pairs:
        if mse_ratio < 2:
            continue
        hits.append({"mse_ratio": mse_ratio, "strict": strict,
                     **{f"{side}_{field}": row[field] for side, row in (("x", x), ("y", y)) for field in DETAILS}})
    counts = []
    for name, group in ((BASE, pairs), (STRICT, [p for p in pairs if p[1]])):
        ratios = [p[0] for p in group]
        tail = [p for p in group if p[0] >= 2]
        counts.append(dict(search_set=name, n_pairs=len(group), n_ge_1_25x=sum(r >= 1.25 for r in ratios),
                           n_ge_2x=len(tail), median_ratio=median(ratios) if ratios else None,
                           max_ratio=max(ratios, default=None), n_configurations=config_count(group),
                           n_configurations_ge_2x=config_count(tail),
                           max_x_run=group[0][2]["run"] if group else None,
                           max_y_run=group[0][3]["run"] if group else None))
    csv_write("data/twins.csv", hits)
    csv_write("data/twins_counts.csv", counts)
    for row in counts:
        print("Twins", row["search_set"], *(f"{field}={row[field]}" for field in COUNT_FIELDS))


if __name__ == "__main__":
    main()
