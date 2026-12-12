"""Export report numbers with machine-readable selectors into the cited CSVs."""

import json
import re
from functools import lru_cache
from statistics import median

from analysis_common import ABS_CORR, LOSS, VARIANCE, checkpoints, cohorts, csv_read, csv_write, value
from sources import SOURCE_DIRECTIONS
from stage3_common import (
    FAMILIES, FAMILY_METRICS, F_METRICS, F_RUNS, G_RUNS, H_METRICS, H_PAIRS, MINING_OFF, MSE,
    NORMALIZED, RANK, REGRET_COHORTS, REGRET_CSV, RHO, S1_FRACTIONS, S1_RUNS, S1_VALIDATION,
    STATS_METRICS, h_rows, method, ordered, run_row, supplied,
)
from twins import BASE, COUNT_FIELDS, STRICT

METRICS_CSV = "all_metrics.csv"
COUNTS_CSV = "data/counterexample_counts.csv"
SOURCE_CSV = "data/source_decomposition.csv"
WITHIN_CSV = "data/within_run.csv"
KEY_CSV = "data/key_numbers.csv"
COHORTS = ("frozen_healthy", "final_2100", "u3000", "matched_s137")
HIT_SEARCH = "all_improve_mse_worsens"
TRAIN_METRICS = (RANK, VARIANCE, LOSS, NORMALIZED)


def slug(value):
    return re.sub("[^a-z0-9]+", "_", value.lower()).strip("_")


def fits(row, where):
    return all(row.get(key) in expected if isinstance(expected, list) else row.get(key) == str(expected)
               for key, expected in where.items())


def checkpoint_filter(row):
    keys = ["run", "level", "update"]
    if row["level"] == "documented":
        keys.extend(("representation", "n_windows"))
    return {key: row[key] for key in keys}


class Tables:
    @lru_cache(maxsize=None)
    def read(self, path):
        return csv_read(path)

    @lru_cache(maxsize=None)
    def groups(self):
        return cohorts(self.read(METRICS_CSV))[0]

    def select(self, path, query):
        rows = self.groups()[query["cohort"]] if "cohort" in query else self.read(path)
        if "where" in query:
            rows = [r for r in rows if fits(r, query["where"])]
        if "method" in query:
            rows = [r for r in rows if method(r) == query["method"]]
        return rows

    def derive(self, path, query, column):
        """Return the value and the selected records that justify it."""
        op = query.get("op", "cell")
        if op == "ratio":
            (num, den), selected = zip(*(self.derive(path, part, column) for part in query["sides"]))
            return float(num) / float(den) if num and den and float(den) else None, [*selected[0], *selected[1]]
        rows = self.select(path, query)
        if op == "cell":
            row, = rows
            return row[column], rows
        if op == "rank":
            ranking = ordered(rows, column, query["direction"])
            return next(i for i, r in enumerate(ranking, 1) if r["run"] == query["run"]), rows
        if op == "family_rank":
            ranking = ordered(rows, column, query["direction"])
            positions = [i for i, row in enumerate(ranking, 1) if self.selects_method(row, query["family"])]
            return {"min": min, "median": median, "max": max}[query["stat"]](positions), rows
        if op == "checkpoint":
            if query["which"] == "last":
                row = max(rows, key=lambda r: int(r["update"]))
            else:
                field, direction = (MSE, "lower") if query["which"] == "min_mse" else (RANK, "higher")
                row = ordered(rows, field, direction)[0]
            return row[column], rows
        if op == "run_count_searched":
            runs = checkpoints(rows, dimension=query["dimension"])
            searched = []
            for group in runs.values():
                updates = [int(r["update"]) for r in group if int(r["update"]) >= 500
                           and all(value(r, field) is not None for field in (RANK, VARIANCE, LOSS, MSE))
                           and value(r, MSE) > 0]
                if updates and max(updates) - min(updates) >= 250:
                    searched.extend(group)
            return len({r["run"] for r in searched}), searched
        if op == "count_unique":
            return len({r[column] for r in rows}), rows
        if op == "seeds":
            return "|".join(sorted({r[column] for r in rows}, key=int)), rows
        values = [value(r, column) for r in rows if value(r, column) is not None]
        if not values:
            return None, rows
        if op == "sign_share":
            return sum(n * query["sign"] > 0 for n in values) / len(values), rows
        return {"min": min, "median": median, "max": max}[op](values), rows

    @staticmethod
    def selects_method(row, family):
        return fits(row, family["where"]) if "where" in family else method(row) == family["method"]


def specs(tables):
    def item(id_, source, query, column, unit, description=None):
        return dict(id=id_, unit_or_format=unit, description=description or id_.replace("_", " "),
                    source_file=source, row_selector=json.dumps(query, sort_keys=True, separators=(",", ":")),
                    column=column)

    def cell(id_, source, where, column, unit, description=None):
        return item(id_, source, {"where": where}, column, unit, description)

    frozen = tables.groups()["frozen_all"]
    method_queries = {family: {"cohort": "frozen_all", "method": family} for family in FAMILIES}
    method_queries["RhoReg V6.3 two copies"] = {"cohort": "frozen_all", "where": {"method_family": RHO}}
    method_queries["RhoReg V6.3 one copy"] = {
        "cohort": "frozen_all", "where": {"method_family": "RhoReg V6.3, one copy"}}
    yield item("frozen_all_n_runs", METRICS_CSV, dict(cohort="frozen_all", op="count_unique"), "run", "count")
    rank_fields = ((RANK, "higher"), (VARIANCE, "higher"), (LOSS, "lower"), (MSE, "lower"))
    for family, query in method_queries.items():
        prefix = f"family_{slug(family)}"
        yield item(f"{prefix}_n_runs", METRICS_CSV, dict(query, op="count_unique"), "run", "count",
                   f"{family} frozen validation runs, d=64")
        yield item(f"{prefix}_seeds", METRICS_CSV, dict(query, op="seeds"), "seed", "pipe-delimited seeds",
                   f"{family} seeds among these runs")
        for field in FAMILY_METRICS:
            for stat in ("min", "median", "max"):
                yield item(f"{prefix}_{field}_{stat}", METRICS_CSV, dict(query, op=stat), field, "number",
                           f"{family} {stat} {field}, frozen validation")
        members = tables.select(METRICS_CSV, query)
        for field, direction in rank_fields:
            ranking = dict(cohort="frozen_all", direction=direction)
            for stat in ("min", "median", "max"):
                selector = dict(ranking, op="family_rank", family=query, stat=stat)
                yield item(f"{prefix}_{field}_position_{stat}", METRICS_CSV, selector, field, "rank",
                           f"{family} {stat} position in the full frozen cohort, {direction} {field} first")
            for row in members:
                yield item(f"{prefix}_{field}_position_{slug(row['run'])}", METRICS_CSV,
                           dict(ranking, op="rank", run=row["run"]), field, "rank",
                           f"{row['run']} position in the full frozen cohort, {direction} {field} first")

    family_sides = [dict(method_queries[family], op="median") for family in ("VICReg", "SIGReg")]
    for field in FAMILY_METRICS:
        yield item(f"vicreg_over_sigreg_frozen_medians_{field}", METRICS_CSV,
                   dict(op="ratio", sides=family_sides), field, "ratio",
                   f"VICReg ÷ SIGReg frozen validation family medians for {field}, all d=64 family runs")

    matched = (("s42_2100", "vicreg-s42-h20", "sigreg-s42-a800"),
               ("s42_3150", G_RUNS[1][0], G_RUNS[2][0]),
               ("s137_3150_a800", G_RUNS[1][1], F_RUNS[2]), ("s137_3150_ab200", F_RUNS[1], F_RUNS[2]))
    for label, a, b in matched:
        sides = [{"where": checkpoint_filter(run_row(frozen, run))} for run in (a, b)]
        for field in FAMILY_METRICS:
            yield item(f"vicreg_over_sigreg_{label}_{field}", METRICS_CSV, {"op": "ratio", "sides": sides},
                       field, "ratio", f"{a} ÷ {b}, selected frozen checkpoints")

    for run in F_RUNS:
        row = run_row(frozen, run)
        for field, _, direction in F_METRICS:
            prefix = f"f_{slug(run)}_{field}"
            yield cell(f"{prefix}_value", METRICS_CSV, checkpoint_filter(row), field, "number")
            yield item(f"{prefix}_position", METRICS_CSV,
                       {"where": {"level": "frozen_dev", "run": list(F_RUNS)},
                        "op": "rank", "direction": direction, "run": run}, field, "rank")
        for field in ("update", "schedule_updates", "seed"):
            yield cell(f"f_{slug(run)}_{field}", METRICS_CSV, checkpoint_filter(row), field, "integer")
    alt = run_row(frozen, G_RUNS[1][1])
    yield cell("f_vicreg_seed137_replicate_rank", METRICS_CSV, checkpoint_filter(alt), RANK, "number")

    for i, pair in enumerate(H_PAIRS, 1):
        for field, _ in H_METRICS:
            selected = h_rows(tables.read(METRICS_CSV), pair, field)
            sides = [{"where": checkpoint_filter(r)} for r in selected]
            yield item(f"h_pair_{i}_{field}_ratio", METRICS_CSV, {"op": "ratio", "sides": sides}, field, "ratio",
                       f"{pair[0]} ÷ {pair[1]}")
            for side, query in zip(("without_mining", "with_mining"), sides):
                for col in (field, "update"):
                    suffix = "update" if col == "update" else "value"
                    yield item(f"h_pair_{i}_{field}_{side}_{suffix}", METRICS_CSV, query, col, "number")

    sources = tables.read(SOURCE_CSV)
    for run in dict.fromkeys(run for pair in H_PAIRS for run in pair):
        row = run_row(frozen, run)
        common = dict(run=run, update=row["update"], split="train", embedding="raw")
        for kind, fields in (("fingerprint", ("fp_fraction",)), ("hscd", S1_FRACTIONS)):
            where = dict(common, source_kind=kind)
            if kind == "hscd" and not any(fits(r, where) for r in sources):
                continue
            for field in ("update", *fields):
                yield cell(f"h_source_{slug(run)}_{kind}_{field}", SOURCE_CSV, where, field,
                           "updates" if field == "update" else "fraction",
                           f"{run} raw training {kind} {field} at its frozen checkpoint")

    for run in S1_RUNS:
        where = dict(run=run, source_kind="hscd", split="train", embedding="raw")
        for field in (*S1_FRACTIONS, "unreliable", "checkpoint_update"):
            unit = "fraction" if field.endswith("_fraction") else "boolean" if field == "unreliable" else "number"
            yield cell(f"s1_{slug(run)}_{field}", SOURCE_CSV, where, field, unit)
        row = run_row(frozen, run)
        for field in S1_VALIDATION:
            yield cell(f"s1_{slug(run)}_{field}", METRICS_CSV, checkpoint_filter(row), field, "number")
    for row in supplied(tables.read(METRICS_CSV)):
        for field in (RANK, "raw_centered_channel_sd_median", "train_raw_centered_channel_sd_median",
                      "documented_val_prediction_mse", "linear_val_mse", "knn_val_mse", MSE, "scale_collapsed"):
            unit = "boolean" if field == "scale_collapsed" else "number"
            yield cell(f"a2_{slug(row['run'])}_{field}", METRICS_CSV, checkpoint_filter(row), field, unit)

    cohort_names = (*COHORTS, *(c for c in tables.groups() if c.startswith("within_family:")))
    for cohort in cohort_names:
        for metric in STATS_METRICS:
            where = dict(cohort=cohort, metric=metric, outcome=MSE)
            prefix = f"across_{slug(cohort)}_{metric}"
            for statistic in ("n_runs", "n_configurations", "spearman", "pearson", "concordance"):
                path = "data/concordance.csv" if statistic == "concordance" else "correlations.csv"
                cols = (statistic,) if statistic.startswith("n_") else (
                    statistic, f"{statistic}_ci95_low", f"{statistic}_ci95_high")
                for field in cols:
                    yield cell(f"{prefix}_{field}", path, where, field, "count" if field.startswith("n_") else "number")

    path = "data/source_correlations.csv"
    for row in tables.read(path):
        if row["control"] or row["outcome"] != MSE or row["metric"] not in SOURCE_DIRECTIONS:
            continue
        where = {field: row[field] for field in ("cohort", "embedding", "metric", "control", "outcome")}
        prefix = f"source_{row['cohort']}_{row['embedding']}_{row['metric']}"
        cols = ("n_runs", "n_configurations", *(f"{stat}{suffix}" for stat in ("pearson", "spearman", "concordance")
                 for suffix in ("", "_ci95_low", "_ci95_high")))
        for field in cols:
            yield cell(f"{prefix}_{field}", path, where, field, "count" if field.startswith("n_") else "number")

    for row in tables.read(WITHIN_CSV):
        if row["scope"] != "family_summary" or row["metric"] not in TRAIN_METRICS:
            continue
        where = {field: row[field] for field in ("scope", "latent_dim", "method_family", "metric")}
        prefix = f"within_{slug(row['method_family'])}_{row['metric']}"
        for field in ("spearman_median", "spearman_right_sign_share", "spearman_n_runs"):
            yield cell(f"{prefix}_{field}", WITHIN_CSV, where, field, "number")
    all_packed = checkpoints(tables.read(METRICS_CSV))
    for family in (RHO, MINING_OFF):
        runs = [run for run, group in all_packed.items() if method(group[0]) == family]
        for field in TRAIN_METRICS:
            where = dict(scope="run", latent_dim="64", metric=field, run=runs)
            prefix = f"within_display_{slug(family)}_{field}_spearman"
            yield item(prefix + "_median", WITHIN_CSV, dict(where=where, op="median"), "spearman", "number")
            yield item(prefix + "_right_sign_share", WITHIN_CSV,
                       dict(where=where, op="sign_share", sign=-1 if field in (RANK, VARIANCE) else 1),
                       "spearman", "fraction")

    for name in (BASE, STRICT):
        for field in COUNT_FIELDS:
            yield cell(f"twins_{name}_{field}", "data/twins_counts.csv", {"search_set": name}, field,
                       "ratio" if field.endswith("_ratio") else "count")
    for cohort in ("final_2100", "u3000"):
        for metric in (RANK, VARIANCE, LOSS):
            for field in ("n_meeting_margin", "n_right", "n_wrong_ge_1_25x", "n_wrong_ge_2x"):
                yield cell(f"counterexamples_{cohort}_{metric}_{field}", COUNTS_CSV,
                           dict(cohort=cohort, search="counterexample", metric=metric), field, "count")
    yield item("all_improve_mse_worsens_n_runs_with_hit", "counterexamples.csv",
               {"op": "count_unique", "where": {"cohort": "within_run", "search": HIT_SEARCH, "metric": RANK}},
               "x_run", "count", "d=64 runs with centered rank, variance and loss improving while MSE worsens")
    yield item("all_improve_mse_worsens_n_runs_searched", METRICS_CSV,
               {"op": "run_count_searched", "dimension": "64", "where": {"level": "in_run_val"}},
               "run", "count", "d=64 runs with a potentially comparable checkpoint pair")

    runs = (*G_RUNS[2], *G_RUNS[0], "jepaonly-s42-h20", *G_RUNS[1], "vicreg-s42-h20", G_RUNS[3][0])
    for run in runs:
        selections = ("min_mse", "last", "peak_rank") if run in (*G_RUNS[1], "vicreg-s42-h20") else ("min_mse", "last")
        for which in selections:
            query = dict(op="checkpoint", which=which, where=dict(run=run, level="in_run_val"))
            for field in ("update", RANK, VARIANCE, LOSS, MSE):
                yield item(f"trajectory_{slug(run)}_{which}_{field}", METRICS_CSV, query, field,
                           "updates" if field == "update" else "number")
    for cohort in REGRET_COHORTS:
        for metric in TRAIN_METRICS:
            where = dict(scope="across_run", cohort=cohort, metric=metric)
            for col in ("regret_ratio", "picked_run", "picked_update", "picked_metric", "picked_mse",
                        "best_run", "best_update", "best_mse", "n_metric_checkpoints", "n_candidates"):
                unit = "ratio" if col == "regret_ratio" else "run" if col.endswith("_run") else "number"
                yield cell(f"selection_regret_{cohort}_{metric}_{col}", REGRET_CSV, where, col, unit)


def main():
    tables = Tables()
    rows = []
    for entry in specs(tables):
        number, _ = tables.derive(entry["source_file"], json.loads(entry["row_selector"]), entry["column"])
        rows.append(dict(entry, value=number))
    assert len({r["id"] for r in rows}) == len(rows)
    csv_write(KEY_CSV, rows, ("id", "value", "unit_or_format", "description", "source_file", "row_selector", "column"))
    print(f"Key numbers: {len(rows)} entries, {sum(r['value'] in (None, '') for r in rows)} unavailable in cited rows")


if __name__ == "__main__":
    main()
