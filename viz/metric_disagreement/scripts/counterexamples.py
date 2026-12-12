"""Enumerate the preregistered margins and the specified similarity searches."""

from collections import defaultdict
from itertools import combinations

from analysis_common import (
    ABS_CORR, LOSS, METRICS, RANKS, VARIANCE, checkpoints, cohorts, csv_read, csv_write, value,
)

COHORTS = ("final_2100", "u3000", "matched_s137", "within_run")
CONVENTIONS = {metric: (direction, margin) for metric, (direction, _, margin) in METRICS.items() if margin}
MSE = "combined_val_mse"
NORMALIZED_LOSS = "jepa_loss_normalized"


def ordered_pairs(cohort, groups, by_run):
    if not cohort.startswith("within_run"):
        yield from combinations(groups[cohort], 2)
        return
    runs = by_run.values() if cohort == "within_run" else [by_run[cohort.split(":", 1)[1]]]
    for group in runs:
        rows = sorted((r for r in group if int(r["update"]) >= 500), key=lambda r: int(r["update"]))
        for earlier, later in combinations(rows, 2):
            if int(later["update"]) - int(earlier["update"]) >= 250:
                yield later, earlier


def larger_ratio(a, b):
    if a == b:
        return 1.0
    if min(a, b) == 0:
        return float("inf")
    return max(a, b) / min(a, b)


def margin_wins(a, b, direction, margin):
    if a is None or b is None or a < 0 or b < 0 or a == b:
        return False
    return a >= margin * b if direction == "higher" else b >= margin * a


def near(a, b):
    return a is not None and b is not None and larger_ratio(a, b) <= 1.10


def hit(cohort, item, metric, x, y, xval, yval, *, direction="higher", extra=None):
    x_mse, y_mse = value(x, MSE), value(y, MSE)
    if xval is None or yval is None:
        ratio = None
    else:
        num, den = (xval, yval) if direction == "higher" else (yval, xval)
        ratio = num / den if den else ("inf" if num > 0 else None)
    row = dict(cohort=cohort, search=item, metric=metric, x_mse=x_mse, y_mse=y_mse,
               metric_ratio=ratio, mse_ratio=x_mse / y_mse, x_metric=xval, y_metric=yval)
    for tag, side in (("x", x), ("y", y)):
        for field in ("run", "update", "method_family", "latent_dim", "comparability_notes", "scale_collapsed"):
            row[f"{tag}_{field}"] = side[field]
    differences = []
    for field in ("augmentation", "d4_prob", "d4_start", "batch_size", "copies"):
        if x[field] != y[field]:
            differences.append(f"{field} {x[field] or 'unset'} vs {y[field] or 'unset'}")
    row["comparability_notes"] = " | ".join(differences)
    shown = extra or ()
    if metric in (LOSS, NORMALIZED_LOSS) or LOSS in shown:
        shown = dict.fromkeys((*shown, LOSS, NORMALIZED_LOSS))
    for variable in shown:
        row[f"x_{variable}"], row[f"y_{variable}"] = value(x, variable), value(y, variable)
    return row


def similarity(cohort, a, b):
    x, y = sorted((a, b), key=lambda r: (-value(r, MSE), r["run"], int(r["update"])))
    a_mse, b_mse = value(x, MSE), value(y, MSE)

    def vals(metric):
        return value(x, metric), value(y, metric)

    compare = larger_ratio(a_mse, b_mse)
    if compare >= 2 and near(*vals(LOSS)):
        yield hit(cohort, "similar_prediction_loss", LOSS, x, y, *vals(LOSS), direction="lower")
    for rank in RANKS:
        if compare >= 2 and all(near(*vals(metric)) for metric in (rank, VARIANCE, ABS_CORR)):
            yield hit(cohort, "similar_rank_variance_correlation", rank, x, y, *vals(rank),
                      extra=(VARIANCE, ABS_CORR))
        if compare <= 1.10 and all(v is not None for v in vals(rank)) and larger_ratio(*vals(rank)) >= 1.75:
            yield hit(cohort, "similar_mse_rank_gap", rank, x, y, *vals(rank), extra=(VARIANCE,))
    if compare <= 1.10 and all(v is not None for v in vals(VARIANCE)) and larger_ratio(*vals(VARIANCE)) >= 1.75:
        yield hit(cohort, "similar_mse_variance_gap", VARIANCE, x, y, *vals(VARIANCE), extra=RANKS)


def all_improve(cohort, later, earlier):
    def improves(metric, multiplier, higher):
        x, y = value(later, metric), value(earlier, metric)
        return x is not None and y is not None and (x >= multiplier * y if higher else x <= multiplier * y)

    if (value(later, MSE) >= 1.25 * value(earlier, MSE)
            and improves(VARIANCE, 1.05, True) and improves(LOSS, 0.95, False)):
        for rank in RANKS:
            if improves(rank, 1.05, True):
                yield hit(cohort, "all_improve_mse_worsens", rank, later, earlier,
                          value(later, rank), value(earlier, rank), extra=(VARIANCE, LOSS))


def collect(groups, by_run, wide_runs):
    hits, counts = [], []
    for cohort in (*COHORTS, *(f"within_run:{run}" for run in wide_runs)):
        within = cohort.startswith("within_run")
        separate_dim = ":" in cohort
        pair_scope = "later_vs_earlier" if within else "all_pairs"
        base = dict(cohort=cohort, latent_dim=128 if separate_dim else 64, pair_scope=pair_scope)
        totals = {m: dict(**base, search="counterexample", metric=m, agreement_direction=d, metric_margin=margin, n_pairs=0,
                          n_with_metric_and_mse=0, n_meeting_margin=0, n_right=0, n_wrong_ge_1_25x=0, n_wrong_ge_2x=0)
                  for m, (d, margin) in CONVENTIONS.items()}
        searches = {
            ("similar_prediction_loss", LOSS): (LOSS,),
            ("similar_mse_variance_gap", VARIANCE): (VARIANCE,),
            **{("similar_mse_rank_gap", rank): (rank,) for rank in RANKS},
            **{("similar_rank_variance_correlation", rank): (rank, VARIANCE, ABS_CORR) for rank in RANKS},
        }
        if within:
            searches.update({("all_improve_mse_worsens", rank): (rank, VARIANCE, LOSS) for rank in RANKS})
        availability = dict.fromkeys(searches, 0)
        found = dict.fromkeys(searches, 0)
        pairs = 0
        for a, b in ordered_pairs(cohort, groups, wide_runs if separate_dim else by_run):
            pairs += 1
            amse, bmse = value(a, MSE), value(b, MSE)
            if not amse or not bmse:
                continue
            for metric, (direction, margin) in CONVENTIONS.items():
                lhs, rhs = value(a, metric), value(b, metric)
                if lhs is None or rhs is None:
                    continue
                count = totals[metric]
                count["n_with_metric_and_mse"] += 1
                if margin_wins(lhs, rhs, direction, margin):
                    x, y, xval, yval, xmse, ymse = a, b, lhs, rhs, amse, bmse
                elif not within and margin_wins(rhs, lhs, direction, margin):
                    x, y, xval, yval, xmse, ymse = b, a, rhs, lhs, bmse, amse
                else:
                    continue
                count["n_meeting_margin"] += 1
                count["n_right"] += xmse <= ymse
                count["n_wrong_ge_1_25x"] += xmse >= 1.25 * ymse
                count["n_wrong_ge_2x"] += xmse >= 2 * ymse
                if xmse >= 2 * ymse:
                    hits.append(hit(cohort, "counterexample", metric, x, y, xval, yval, direction=direction))
            for key, required in searches.items():
                availability[key] += all(value(row, field) is not None for field in required for row in (a, b))
            special_hits = list(similarity(cohort, a, b))
            if within:
                special_hits.extend(all_improve(cohort, a, b))
            for row in special_hits:
                found[row["search"], row["metric"]] += 1
            hits.extend(special_hits)
        for count in totals.values():
            count["n_pairs"] = pairs
            counts.append(count)
        for (search, metric), observed in availability.items():
            counts.append(dict(**base, search=search, metric=metric, n_pairs=pairs,
                               n_with_metric_and_mse=observed, n_hits=found[search, metric]))

    by_metric = defaultdict(list)
    for row in hits:
        if row["search"] == "counterexample":
            by_metric[(row["metric"], row["x_latent_dim"])].append(row)
    for metric_hits in by_metric.values():
        order = sorted(metric_hits, key=lambda r: (-r["mse_ratio"], -float(r["metric_ratio"]), r["cohort"],
                                                   r["x_run"], r["x_update"], r["y_run"], r["y_update"]))
        per_cohort = defaultdict(int)
        for i, row in enumerate(order, 1):
            per_cohort[row["cohort"]] += 1
            row["hit_rank_overall"] = i
            row["hit_rank_in_cohort"] = per_cohort[row["cohort"]]
    return hits, counts


def main():
    rows = csv_read("all_metrics.csv")
    groups, _ = cohorts(rows)
    hits, counts = collect(groups, checkpoints(rows), checkpoints(rows, dimension="128"))
    rank = "effective_rank_centered"
    frozen = {r["run"]: r for r in groups["frozen_healthy"]}
    for twin in csv_read("data/twins.csv"):
        x, y = (frozen[twin[f"{side}_run"]] for side in ("x", "y"))
        row = hit("frozen_healthy", "similar_rank_variance_correlation", rank, x, y,
                  value(x, rank), value(y, rank), extra=(VARIANCE, ABS_CORR, LOSS))
        hits.append({**twin, **row})
    fields = ("cohort", "search", "metric", "x_run", "x_update", "y_run", "y_update", "x_metric", "y_metric",
              "x_mse", "y_mse", "metric_ratio", "mse_ratio")
    csv_write("data/counterexamples_full.csv.gz", hits, fields)
    grouped = defaultdict(list)
    for row in hits:
        grouped[row["cohort"], row["search"], row["metric"]].append(row)
    trimmed = []
    for key, group in sorted(grouped.items()):
        group.sort(key=lambda r: (-r["mse_ratio"], r["x_run"], int(r["x_update"]), r["y_run"], int(r["y_update"])))
        retained = group if key[1] == "all_improve_mse_worsens" else group[:25]
        trimmed.extend(dict(row, n_hits_in_full_table=len(group)) for row in retained)
    csv_write("counterexamples.csv", trimmed, (*fields, "n_hits_in_full_table"))
    csv_write("data/counterexample_counts.csv", counts)
    print(f"Counterexamples: {len(trimmed)} displayed hits, {len(hits)} archived hits, {len(counts)} count rows")


if __name__ == "__main__":
    main()
