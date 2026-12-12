"""Verify the tables against stage 1 and assemble the numerical readout."""

from collections import Counter, defaultdict
import hashlib
import json
import math
import sys

from scipy import stats

from analysis_common import (
    ABS_CORR, DATA, INCOMPLETE, LOSS, MANIFEST_FIELDS, METRICS, ONE_COPY, RANKS, ROOT, VARIANCE,
    checkpoints, cohorts, csv_read, json_write, raw_records, value,
)
from build_tables import GEOMETRY, LOSS_FIELDS, NORMALIZED, probes
from key_numbers import KEY_CSV, Tables
from provenance import ARCHIVE_LIMIT, FIGURE_SOURCES, FULL_MANIFEST, KEY_SOURCES_CSV, Lineage
from stage3_common import FIGURE_NAMES, S1_VALIDATION, method, ordered

REPORT_COHORTS = ("frozen_healthy", "final_2100", "u3000", "matched_s137", "matched_s137_method_set")
MSE = "combined_val_mse"
TABLES = ("all_metrics.csv", "source_manifest.csv", "correlations.csv", "counterexamples.csv",
          "data/runs.csv", "data/concordance.csv", "data/selection_regret.csv", "data/within_run.csv",
          "data/metric_agreement_frozen_all.csv", "data/metric_agreement_frozen_healthy.csv",
          "data/counterexample_counts.csv", "data/source_decomposition.csv", "data/source_correlations.csv")
FIGURE_FILES = tuple(path for name in FIGURE_NAMES for path in
                     (f"figures/data/{name}.csv", *(f"figures/{name}.{ext}" for ext in ("svg", "pdf", "png"))))
STAGE3_FILES = (KEY_CSV, KEY_SOURCES_CSV, FIGURE_SOURCES, "data/twins.csv", "data/twins_counts.csv",
                "data/counterexamples_full.csv.gz")


def output_hashes():
    files = (*TABLES, *FIGURE_FILES, *STAGE3_FILES, "data/analysis_report.md", "data/analysis_checks.json")
    if (ROOT / FULL_MANIFEST).is_file():
        files += (FULL_MANIFEST,)
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files}


def verify_stage3(tables):
    lineage = Lineage(Tables())
    figure_links, key_links, key_source_groups = lineage.links()
    assert tuple(tables["source_manifest.csv"][0]) == MANIFEST_FIELDS
    assert (ROOT / "source_manifest.csv").stat().st_size <= 1_500_000
    assert csv_read(KEY_SOURCES_CSV) == [{k: str(v) for k, v in r.items()} for r in key_source_groups]
    key_total = len(csv_read(KEY_CSV))
    assert sum(row["n_key_numbers"] for row in key_source_groups) == key_total
    assert (ROOT / FIGURE_SOURCES).read_text(encoding="utf-8") == lineage.figure_sources()
    archive = ROOT / FULL_MANIFEST
    if archive.is_file():
        assert archive.stat().st_size <= ARCHIVE_LIMIT
        with archive.open("rb") as handle:
            assert handle.read(8)[4:] == bytes(4), "gzip timestamp"
        assert csv_read(archive) == lineage.full_rows(figure_links, key_links)
    for file in FIGURE_FILES:
        assert (ROOT / file).stat().st_size > 0, file
        if file.endswith(".csv"):
            assert csv_read(file), file
    variance_sources = csv_read("figures/data/S1_variance_sources.csv")
    assert variance_sources == ordered(variance_sources, MSE, "higher")
    for row in variance_sources:
        frozen = lineage.frozen[row["run"]]
        assert all(row[field] == frozen[field] for field in ("update", *S1_VALIDATION))
    for row in csv_read("figures/data/I_selection_regret.csv"):
        eligible = lineage.tables.groups()[row["cohort"]]
        ranked = ordered(eligible, row["metric"], row["agreement_direction"])
        picked, best = ranked[0], ordered(eligible, MSE, "lower")[0]
        assert int(row["n_metric_checkpoints"]) == len(ranked)
        assert int(row["n_candidates"]) == len(eligible)
        assert (row["picked_run"], row["picked_update"], row["picked_method"]) == (
            picked["run"], picked["update"], method(picked))
        assert (row["best_run"], row["best_update"]) == (best["run"], best["update"])
        assert value(row, "regret_ratio") == value(picked, MSE) / value(best, MSE)
    archive = ROOT / "data/counterexamples_full.csv.gz"
    with archive.open("rb") as handle:
        assert handle.read(8)[4:] == bytes(4), "gzip timestamp"
    full = csv_read(archive)
    trimmed = tables["counterexamples.csv"]
    def group_key(row):
        return row["cohort"], row["search"], row["metric"]

    def ordering(row):
        return (-float(row["mse_ratio"]), row["x_run"], int(row["x_update"]), row["y_run"], int(row["y_update"]))

    groups = defaultdict(list)
    for row in full:
        groups[group_key(row)].append(row)
    expected = []
    for group, cluster in sorted(groups.items()):
        ordered_hits = sorted(cluster, key=ordering)
        if group[1] != "all_improve_mse_worsens":
            ordered_hits = ordered_hits[:25]
        expected.extend(dict(r, n_hits_in_full_table=str(len(cluster))) for r in ordered_hits)
    assert trimmed == expected, "trimmed counterexamples do not match the full table"
    twins = csv_read("data/twins.csv")
    archived_twins = [r for r in full if group_key(r) == ("frozen_healthy", "similar_rank_variance_correlation", RANKS[1])]
    assert [(r["x_run"], r["y_run"], r["mse_ratio"]) for r in twins] == [
        (r["x_run"], r["y_run"], r["mse_ratio"]) for r in archived_twins]
    return dict(key_numbers_verified=key_total, figure_files_verified=len(FIGURE_FILES),
                key_number_source_groups_verified=len(key_source_groups), raw_files_linked_to_figures=len(figure_links),
                raw_files_linked_to_key_numbers=len(key_links), archived_counterexamples=len(full),
                displayed_counterexamples=len(trimmed))


def count_empties(table):
    return {k: sum(r[k] == "" for r in table) for k in table[0]}


def verify_numbers(rows, records):
    packed = {(r["run"], r["update"]): r for r in records if r["kind"] == "checkpoint"}
    dev = {(r["run"], r["best_update"]): r for r in records if r["kind"] == "frozen"}
    keys = set()
    checked = Counter()
    for row in rows:
        key = (row["run"], int(row["update"]))
        level = row["level"]
        if level == "documented":
            documented_key = (*key, row["representation"], row["n_windows"])
            assert documented_key not in keys
            keys.add(documented_key)
            continue
        assert (level, *key) not in keys, (level, key)
        keys.add((level, *key))
        source = (dev if level == "frozen_dev" else packed)[key]
        assert row["host"] == source["host"], key
        for column, expected in probes(source).items():
            assert value(row, column) == expected, (key, column)
        checked[level] += 1
        if level == "frozen_dev":
            assert row["source"] == source["development_source"]["source"]
            for split, prefix in (("val", ""), ("train", "train_")):
                for raw, field in GEOMETRY.items():
                    assert value(row, prefix + field) == source[f"{split}_{raw}"], (key, split, field)
        else:
            assert row["source"] == source["source"]
            observed = {"effective_rank_centered", "normalized_effective_rank", VARIANCE,
                        *(f"raw_centered_channel_sd_{suffix}" for suffix in ("mean", "median", "min", "max", "cv")),
                        "raw_centered_channels_sd_lt_1e_3"}
            for field in {*GEOMETRY.values(), *NORMALIZED} - observed - {"n_windows"}:
                assert row[field] == "", (key, field)
            assert not any(row[k] for k in row if k.startswith("train_")), key
            for raw, field in (("centered_effective_rank", "effective_rank_centered"), ("total_variance", VARIANCE)):
                assert value(row, field) == source["geometry"][raw], (key, field)
        for raw, column in LOSS_FIELDS.items():
            loss = packed[key]["prediction_loss"][raw] if key in packed else {}
            for suffix, stat in (("", "mean"), ("_at_update", "value"), ("_n_updates", "n")):
                assert value(row, column + suffix) == loss.get(stat), (key, column, suffix)
        sd = value(row, "latent_std_mean")
        prediction = value(row, LOSS)
        expected = prediction / sd ** 2 if sd and prediction is not None else None
        assert value(row, "jepa_loss_normalized") == expected, key
    assert checked["frozen_dev"] == len(dev) and checked["in_run_val"] == len(packed)
    return dict(checked)


def member(row):
    return {k: int(row[k]) if k == "update" else row[k] for k in ("run", "update", "host", "config_id")}


def independent_spearman(groups, correlations):
    cases = (("frozen_healthy", RANKS[0], MSE), ("final_2100", RANKS[1], "linear_val_mse"),
             ("matched_s137", LOSS, "knn_val_mse"))
    calculated = []
    for cohort, metric, outcome in cases:
        row, = [r for r in correlations if (r["cohort"], r["metric"], r["outcome"]) == (cohort, metric, outcome)]
        numbers = [(value(r, metric), value(r, outcome)) for r in groups[cohort]]
        x, y = zip(*(p for p in numbers if None not in p))
        check = float(stats.spearmanr(x, y).statistic)
        actual = float(row["spearman"])
        assert math.isclose(check, actual, abs_tol=1e-13)
        calculated.append(dict(cohort=cohort, metric=metric, outcome=outcome, n_runs=len(x),
                               scipy_spearman=check, csv_spearman=actual, absolute_error=abs(check - actual)))
    return calculated


def distinct_ranks(rows):
    findings = []
    for row in rows:
        if row["level"] != "frozen_dev":
            continue
        for prefix, split in (("", "val"), ("train_", "train")):
            uncentered, centered = (value(row, prefix + field) for field in RANKS)
            ratio = max(uncentered, centered) / min(uncentered, centered)
            if ratio > 1.5:
                findings.append({**member(row), "split": split, "method_family": row["method_family"],
                                 "latent_dim": int(row["latent_dim"]), RANKS[0]: uncentered, RANKS[1]: centered,
                                 "larger_over_smaller": ratio})
    return findings


def md_table(columns, rows, title):
    def fmt(cell):
        if cell is None or cell == "":
            return ""
        try:
            num = float(cell)
        except (TypeError, ValueError):
            return str(cell).replace("|", r"\|")
        return str(int(num)) if math.isfinite(num) and num == int(num) else f"{num:.8g}"

    lines = [f"### {title}", "", "| " + " | ".join(columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    lines.extend("| " + " | ".join(fmt(row.get(k)) for k in columns) + " |" for row in rows)
    return "\n".join(lines) + "\n\n"


def numeric_report(tables, cohorts_by_name, ranks):
    parts = ["# E1 numerical results\n\n"]
    hits = tables["counterexamples.csv"]
    corr = tables["correlations.csv"]
    agree = tables["data/concordance.csv"]
    stat_cols = ("n_runs", "n_configurations")
    estimate_cols = ("pearson", "pearson_ci95_low", "pearson_ci95_high", "pearson_bootstrap_dropped_share",
                     "spearman", "spearman_ci95_low", "spearman_ci95_high", "spearman_bootstrap_dropped_share")
    partial_cols = ("partial_spearman", "partial_spearman_ci95_low", "partial_spearman_ci95_high",
                    "partial_spearman_bootstrap_dropped_share")
    for cohort in REPORT_COHORTS:
        rows = [r for r in corr if r["cohort"] == cohort and (int(r["n_runs"]) or r["metric"] in (*RANKS, ABS_CORR))]
        transform = ("pearson_metric_transform", "pearson_outcome_transform")
        columns = ("metric", "outcome", *stat_cols, *transform, *estimate_cols)
        if cohort == "frozen_healthy":
            columns += partial_cols
        parts.append(md_table(columns, rows, f"{cohort} correlations"))
        columns = ("metric", *stat_cols, "agreement_direction", "n_pairs", "n_metric_ties", "concordance",
                   "concordance_ci95_low", "concordance_ci95_high", "concordance_bootstrap_dropped_share")
        rows = [r for r in agree if r["cohort"] == cohort and r["outcome"] == MSE and r["agreement_direction"]
                and (int(r["n_runs"]) or r["metric"] in (*RANKS, ABS_CORR))]
        parts.append(md_table(columns, rows, f"{cohort} concordance"))
    for cohort in ("matched_s137", "matched_s137_method_set"):
        parts.append(md_table(("run", "method_family", "update", "copies", "batch_size", MSE),
                              cohorts_by_name[cohort], f"{cohort} members"))
    counts = tables["data/counterexample_counts.csv"]
    parts.append(md_table(("cohort", "metric", "latent_dim", "n_pairs", "n_with_metric_and_mse", "n_meeting_margin",
                           "n_right", "n_wrong_ge_1_25x", "n_wrong_ge_2x"),
                          [r for r in counts if r["search"] == "counterexample"], "Counterexample counts"))
    parts.append(md_table(("cohort", "search", "metric", "latent_dim", "n_pairs", "n_with_metric_and_mse", "n_hits"),
                          [r for r in counts if r["search"] != "counterexample"], "Similarity and joint improvement counts"))
    hit_cols = ("cohort", "metric", "x_run", "x_update", "y_run", "y_update",
                "x_metric", "y_metric", "x_mse", "y_mse", "metric_ratio", "mse_ratio")
    top = sorted((r for r in hits if r["hit_rank_overall"] and int(r["hit_rank_overall"]) <= 5),
                 key=lambda r: (r["x_latent_dim"], r["metric"], int(r["hit_rank_overall"])))
    prediction_cols = ("x_jepa_loss", "y_jepa_loss", "x_jepa_loss_normalized", "y_jepa_loss_normalized")
    parts.append(md_table(("hit_rank_overall", "x_latent_dim", *hit_cols, *prediction_cols),
                          top, "Top five counterexamples per metric"))
    for search, name, extra in (
            ("similar_rank_variance_correlation", "Similar rank, variance and mean absolute correlation", (VARIANCE, ABS_CORR)),
            ("similar_mse_rank_gap", "Similar MSE with rank gaps", (VARIANCE,)),
            ("similar_mse_variance_gap", "Similar MSE with variance gaps", RANKS),
            ("similar_prediction_loss", "Similar prediction loss", ("jepa_loss_normalized",)),
            ("all_improve_mse_worsens", "Within-run joint improvement with higher MSE",
             (VARIANCE, LOSS, "jepa_loss_normalized"))):
        extra_cols = tuple(f"{side}_{field}" for field in extra for side in ("x", "y"))
        parts.append(md_table((*hit_cols, *extra_cols), [r for r in hits if r["search"] == search], name))
    parts.append(md_table(("cohort", "embedding", "metric", "control", *stat_cols, "pearson_metric_transform",
                           *estimate_cols, *partial_cols), tables["data/source_correlations.csv"], "Source correlations"))
    parts.append(md_table(("run", "update", "split", "latent_dim", *RANKS, "larger_over_smaller"),
                          ranks, "Rank ratios above 1.5"))
    within = tables["data/within_run.csv"]
    movement = []
    for metric in METRICS:
        rows = [(abs(float(r["spearman"])), abs(float(r["partial_spearman"]))) for r in within
                if r["scope"] == "run" and r["latent_dim"] == "64" and r["metric"] == metric
                and r["spearman"] and r["partial_spearman"]]
        if rows:
            movement.append(dict(metric=metric, n_runs=len(rows),
                                 n_abs_smaller=sum(p < s - 1e-12 for s, p in rows),
                                 n_abs_larger=sum(p > s + 1e-12 for s, p in rows)))
    parts.append(md_table(("metric", "n_runs", "n_abs_smaller", "n_abs_larger"), movement,
                          "Within-run absolute Spearman after controlling update"))
    rho = {"RhoReg V6.3", ONE_COPY, "RhoReg ablations"}
    baselines = {"VICReg", "SIGReg", "SIGReg + D4", "JEPA only"}
    defeats = []
    for cohort in REPORT_COHORTS[:-1]:
        participants = cohorts_by_name[cohort]
        base = [r for r in participants if r["method_family"] in baselines]
        if base:
            best = min(base, key=lambda r: float(r[MSE]))
            defeats.extend({"cohort": cohort, "run": r["run"], "update": r["update"],
                            "method_family": r["method_family"], "mse": r[MSE], "baseline": best["run"],
                            "baseline_mse": best[MSE], "mse_ratio": float(r[MSE]) / float(best[MSE])}
                           for r in participants if r["method_family"] in rho and float(r[MSE]) > float(best[MSE]))
    parts.append(md_table(("cohort", "run", "update", "method_family", "mse", "baseline", "baseline_mse", "mse_ratio"),
                          defeats, "RhoReg runs with higher MSE than the cohort baseline minimum"))
    runs = [dict(cohort=cohort, **r) for cohort in REPORT_COHORTS[:-1] for r in cohorts_by_name[cohort]
            if r["method_family"] in {"RhoReg V6.3", ONE_COPY}]
    parts.append(md_table(("cohort", "method_family", "run", "seed", "update", *RANKS, VARIANCE, MSE), runs,
                          "RhoReg V6.3 and one-copy seed scores"))
    (DATA / "analysis_report.md").write_text("".join(parts), encoding="utf-8")


def main():
    tables = {path: csv_read(path) for path in TABLES}
    rows = tables["all_metrics.csv"]
    runs = tables["data/runs.csv"]
    restricted = {p: [name for name in table[0] if "test" in name.lower()]
                  for p, table in tables.items() if table}
    assert not any(restricted.values())
    records, copies = raw_records()
    reference = verify_numbers(rows, records)
    by_level = {level: [row for row in rows if row["level"] == level] for level in sorted({r["level"] for r in rows})}
    families = {level: dict(sorted(Counter(r["method_family"] for r in rs).items())) for level, rs in by_level.items()}
    groups, replicates = cohorts(rows)
    within = {**checkpoints(rows), **checkpoints(rows, dimension="128")}
    membership = {cohort: [member(r) for r in group] for cohort, group in groups.items()}
    checkpoint_membership = {run: [int(r["update"]) for r in group] for run, group in sorted(within.items())}
    assert all(INCOMPLETE.isdisjoint(m["run"] for m in group) for group in membership.values())
    assert INCOMPLETE.isdisjoint(within)
    assert INCOMPLETE == {r["run"] for r in runs if r["run_complete"] == "False"}
    clusters = defaultdict(set)
    for row in rows:
        clusters[row["config_id"]].add(row["run"])
    for r in replicates:
        assert len(clusters[r["config_id"]]) >= 2
    spearman = independent_spearman(groups, tables["correlations.csv"])
    ranks = distinct_ranks(rows)
    manifest = tables["source_manifest.csv"]
    assert len(manifest) == len({(r["host"], r["path"]) for r in manifest})
    effects = tables["data/within_run.csv"]
    comparable = [r for r in effects if r["scope"] == "run" and r["latent_dim"] == "64"
                  and r["spearman"] and r["partial_spearman"]]
    smaller = sum(abs(float(r["partial_spearman"])) < abs(float(r["spearman"])) - 1e-12 for r in comparable)
    sources = tables["data/source_decomposition.csv"]
    hscd = [r for r in sources if r["source_kind"] == "hscd"]
    hscd_manifest = [r for r in manifest if r["record_kind"] == "hscd_hierarchy"]
    assert len(hscd_manifest) == len(hscd) + sum(len(r["duplicate_sources"].split("|")) for r in hscd
                                              if r["duplicate_sources"])
    known = {r["run"]: r for r in by_level["frozen_dev"]}
    for r in hscd:
        assert r["checkpoint_update"] == known[r["run"]]["update"] and r[MSE] == known[r["run"]][MSE]
    checks = {
        "rows_by_level": {k: len(v) for k, v in by_level.items()}, "rows_by_level_and_family": families,
        "run_count": len(runs), "source_manifest_file_count": len(manifest),
        "restricted_split_columns": [name for names in restricted.values() for name in names],
        "packed_and_frozen_probe_rows_verified": reference,
        "frozen_mse_reference": "Verbatim development.json values collected in the stage 1 stream",
        "cohort_membership": membership, "within_run_checkpoint_updates": checkpoint_membership,
        "cohort_sizes": {k: len(v) for k, v in groups.items()},
        "matched_s137_replicates": [member(r) for r in replicates],
        "excluded_unfinished_runs": sorted(INCOMPLETE),
        "uncentered_rank_unavailable_in_packed_validation": True,
        "mean_abs_offdiag_correlation_unavailable_in_packed_validation": True,
        "name_config_disagreements": {r["run"]: r["name_config_disagreement"] for r in runs if r["name_config_disagreement"]},
        "fixed_replica_table_runs": [r["run"] for r in runs if r["replica_mode"] == "fixed_table"],
        "duplicate_shhpc_exports_dropped": [{"run": r["run"], "update": r["best_update"], "dropped_host": "SHHPC-colin",
                                           "retained_host": r["best_update_evidence"]["host"]} for r in copies],
        "rankme_vs_centered_rank_over_1_5x": ranks,
        "independent_spearman_checks": spearman,
        "configuration_clusters": {k: sorted(v) for k, v in sorted(clusters.items())},
        "empty_columns": count_empties(rows),
        "empty_columns_by_level": {k: count_empties(v) for k, v in by_level.items()},
        "packed_frozen_only_columns_empty": True,
        "interpolations": 0,
        "prediction_loss_window": "Exact update only, u-49 through u (inclusive), per the stage 1 receipts",
        "top_counterexample_order": "Descending combined MSE ratio, then descending metric margin ratio",
        "concordance_outcome": MSE,
        "concordance_tie_credit": 0.5,
        "bootstrap_replicates": 5000,
        "bootstrap_seed": 0,
        "hscd_hierarchy_files": len(hscd_manifest),
        "hscd_unique_checkpoint_joins_verified": len(hscd),
        "within_run_coefficients_with_raw_and_partial": len(comparable),
        "within_run_abs_coefficient_smaller_after_update_control": smaller,
    }
    stage3 = verify_stage3(tables)
    checks.update(stage3)
    json_write("data/analysis_checks.json", checks)
    numeric_report(tables, groups, ranks)
    print("rows by level:", ", ".join(f"{k}={len(v)}" for k, v in by_level.items()))
    print(f"checks: {reference['frozen_dev']} frozen development MSE rows; {len(spearman)} independent Spearman values;"
          f" {len(copies)} copied exports dropped; {len(hscd)} HSCD joins; 0 restricted split columns")
    print(f"within-run: {smaller}/{len(comparable)} absolute coefficients smaller after controlling update;"
          f" {len({r['run'] for r in ranks})} runs with rank ratio > 1.5 on train or validation")
    print("Stage 3 checks:", ", ".join(f"{key}={n}" for key, n in stage3.items()))


if __name__ == "__main__":
    if sys.argv[1:] == ["--hash-outputs"]:
        print(json.dumps(output_hashes(), sort_keys=True))
    elif len(sys.argv) == 3 and sys.argv[1] == "--compare-hashes":
        previous, current = json.loads(sys.argv[2]), output_hashes()
        assert previous.keys() == current.keys()
        assert previous == current, [path for path, digest in current.items() if previous[path] != digest]
        print(f"Reproducibility: identical SHA-256 for {len(current)} files across two consecutive runs")
    else:
        main()
