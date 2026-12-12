"""Conventional metric correlations, concordance, and checkpoint selection."""

from collections import defaultdict

import numpy as np

from analysis_common import (
    LOSS, METRICS, OUTCOMES, cohorts, checkpoints, csv_read, csv_write, value,
)
from analysis_stats import (
    blank_interval, clustered_weights, complete, concordance, correlation_intervals, simple_spearman,
)
from build_tables import GEOMETRY, NORMALIZED

TRAIN_METRICS = {f"train_{name}": METRICS[name] for name in (*GEOMETRY.values(), *NORMALIZED) if name in METRICS}
TIME_NOTE = "Training time can drive raw within-run correlations; partial Spearman controls ranked log update"


def across_runs(groups):
    correlations, concordances = [], []
    for cohort, group in groups.items():
        metrics = {**METRICS, **TRAIN_METRICS} if cohort.startswith(("frozen_", "within_family:")) else METRICS
        for metric, (direction, transform, _) in metrics.items():
            for outcome in OUTCOMES:
                rows, (x, y) = complete(group, metric, outcome, positive=(0, 1) if transform == "log10" else (1,))
                eligible = len(group) >= 5 or cohort.startswith("matched_s137")
                measurable = eligible and (len(rows) >= 5 or (cohort.startswith("matched_s137") and len(rows) >= 2))
                labels = dict(cohort=cohort, metric=metric, outcome=outcome, n_cohort_runs=len(group), n_runs=len(rows),
                              n_configurations=len({r["config_id"] for r in rows}), agreement_direction=direction,
                              pearson_metric_transform=transform, pearson_outcome_transform="log10")
                result = {**blank_interval("pearson"), **blank_interval("spearman"), **blank_interval("partial_spearman")}
                if measurable:
                    weights = clustered_weights(rows)
                    families = [r["method_family"] for r in rows] if cohort == "frozen_healthy" else None
                    result.update(correlation_intervals(x, y, weights, transform, groups=families))
                correlations.append({**labels, **result,
                                     "partial_control": "method_family" if cohort == "frozen_healthy" else None})
                # The fixed plan defines concordance at the combined-outcome threshold.
                pair_stats = {"n_pairs": None, "n_metric_ties": None, **blank_interval("concordance")}
                if measurable and direction and outcome == "combined_val_mse":
                    pair_stats.update(concordance(x, y, weights, direction))
                concordances.append({**labels, **pair_stats})
    return correlations, concordances


def agreement_matrix(group):
    fields = [*METRICS, *TRAIN_METRICS]
    result = {f: {"metric": f} for f in fields}
    for i, a in enumerate(fields):
        for b in fields[i:]:
            _, (x, y) = complete(group, a, b)
            result[a][b] = result[b][a] = simple_spearman(x, y)
    return list(result.values()), fields


def summarize(values):
    if not values:
        return {}
    low, mid, high = np.percentile(values, [25, 50, 75])
    return {"q25": low, "median": mid, "q75": high}


def within_run(by_run):
    rows = []
    families = defaultdict(list)
    for run, group in sorted(by_run.items()):
        group = [r for r in group if int(r["update"]) >= 250]
        if not group:
            continue
        for metric, (direction, _, _) in METRICS.items():
            selected, (x, y, updates) = complete(group, metric, "combined_val_mse", "update")
            record = dict(scope="run", run=run, method_family=group[0]["method_family"], metric=metric,
                          latent_dim=group[0]["latent_dim"], agreement_direction=direction,
                          n_checkpoints=len(selected), n_runs=1,
                          spearman=simple_spearman(x, y), partial_spearman=simple_spearman(x, y, np.log10(updates)),
                          note=TIME_NOTE)
            rows.append(record)
            families[(record["method_family"], record["latent_dim"], metric)].append(record)
    for (family, dimension, metric), all_runs in sorted(families.items()):
        if dimension != "64":
            continue
        direction = METRICS[metric][0]
        record = dict(scope="family_summary", method_family=family, metric=metric, n_runs=len(all_runs),
                      latent_dim=dimension, agreement_direction=direction, note=TIME_NOTE)
        for field in ("spearman", "partial_spearman"):
            values = [r[field] for r in all_runs if r[field] is not None]
            record[f"{field}_n_runs"] = len(values)
            record.update({f"{field}_{stat}": val for stat, val in summarize(values).items()})
            if values and direction:
                record[f"{field}_right_sign_share"] = np.mean(np.array(values) * (-1 if direction == "higher" else 1) > 0)
        rows.append(record)
    return rows


def regret_values(group, metric, direction):
    observed = [(value(r, metric), r) for r in group if value(r, metric) is not None]
    if not observed:
        return {}
    # Predeclared health ordering, with exact ties broken by earlier update, then run name.
    winner = min(observed, key=lambda pair: ((-1 if direction == "higher" else 1) * pair[0],
                                              int(pair[1]["update"]), pair[1]["run"]))[1]
    best = min(group, key=lambda r: (value(r, "combined_val_mse"), int(r["update"]), r["run"]))
    winner_mse, best_mse = (value(r, "combined_val_mse") for r in (winner, best))
    result = dict(picked_run=winner["run"], picked_update=winner["update"], picked_metric=value(winner, metric),
                  picked_mse=winner_mse, best_run=best["run"], best_update=best["update"], best_mse=best_mse,
                  regret_ratio=winner_mse / best_mse, n_metric_checkpoints=len(observed))
    if metric in (LOSS, "jepa_loss_normalized"):
        result.update(picked_jepa_loss=value(winner, LOSS),
                      picked_jepa_loss_normalized=value(winner, "jepa_loss_normalized"))
    return result


def selection_regret(by_run, groups):
    rows = []
    summaries = defaultdict(list)
    for run, group in sorted(by_run.items()):
        group = [r for r in group if value(r, "combined_val_mse") is not None]
        if not group:
            continue
        family, dimension = group[0]["method_family"], group[0]["latent_dim"]
        for metric, (direction, _, _) in METRICS.items():
            if direction is None:
                continue
            data = regret_values(group, metric, direction)
            rows.append(dict(scope="within_run", run=run, method_family=family, metric=metric,
                             latent_dim=dimension, agreement_direction=direction, n_candidates=len(group), **data))
            if dimension == "64":
                summaries[(family, metric)].append(data.get("regret_ratio"))
    for (family, metric), ratios in sorted(summaries.items()):
        values = [v for v in ratios if v is not None]
        rows.append(dict(scope="family_summary", method_family=family, metric=metric,
                         latent_dim="64", n_candidates=len(ratios), n_runs_with_regret=len(values),
                         agreement_direction=METRICS[metric][0],
                         **{f"regret_ratio_{k}": v for k, v in summarize(values).items()}))
    for cohort in ("matched_s137", "final_2100", "u3000"):
        group = [r for r in groups[cohort] if value(r, "combined_val_mse") is not None]
        for metric, (direction, _, _) in METRICS.items():
            if direction:
                rows.append(dict(scope="across_run", cohort=cohort, metric=metric, agreement_direction=direction,
                                 latent_dim="64", n_candidates=len(group), **regret_values(group, metric, direction)))
    return rows


def main():
    table = csv_read("all_metrics.csv")
    groups, _ = cohorts(table)
    by_run = {**checkpoints(table), **checkpoints(table, dimension="128")}
    correlations, concordances = across_runs(groups)
    csv_write("correlations.csv", correlations)
    csv_write("data/concordance.csv", concordances)
    for cohort in ("frozen_all", "frozen_healthy"):
        matrix, fields = agreement_matrix(groups[cohort])
        csv_write(f"data/metric_agreement_{cohort}.csv", matrix, ("metric", *fields))
    csv_write("data/within_run.csv", within_run(by_run))
    csv_write("data/selection_regret.csv", selection_regret(by_run, groups))
    print("cohort runs:", ", ".join(f"{k}={len(v)}" for k, v in groups.items()))
    print(f"correlations.csv: {len(correlations)} rows; data/concordance.csv: {len(concordances)} rows")


if __name__ == "__main__":
    main()
