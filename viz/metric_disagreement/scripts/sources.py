"""Join the train-only fingerprint and HSCD diagnostics to frozen validation scores."""

import json
import math
import sys
from pathlib import Path
from statistics import median

from analysis_common import (
    VARIANCE, WORKSPACE, Manifest, cohorts, csv_read, csv_write, local_source, raw_records, relative,
)
from analysis_stats import (
    blank_interval, clustered_weights, complete, concordance, correlation_intervals,
)

FOLDERS = ("hscd-full/results", "oodref-eval/hscd", "nohorizon-eval/hscd", "meanminer-eval/hscd", "b175-eval/hscd")
TASKS = WORKSPACE / "tasks"
COMPONENTS = {"between_parameter_group": "grp", "within_group_between_trajectory": "fp", "within_trajectory": "within"}
MSE = "combined_val_mse"
GROUP_SHARE = "grp_fraction"
V_RANK = "frozen_val_effective_rank_centered"
V_VARIANCE = "frozen_val_raw_centered_total_variance"
FP_CODE = WORKSPACE / "code/wt-hscd/physics_jepa/v2_1/fingerprint.py"
HSCD_DOC = WORKSPACE / "code/wt-hscd/docs/hscd/README.md"


def metadata(frozen):
    core = {k: frozen[k] for k in ("run", "host", "config_id", "seed", "method_family", "update", "latent_dim",
                                   "run_complete", MSE)}
    return {**core, "frozen_scale_collapsed": frozen["scale_collapsed"] == "True", "split": "train",
            V_RANK: frozen["effective_rank_centered"], V_VARIANCE: frozen[VARIANCE]}


def fingerprints(records, frozen):
    fingerprints = {r["run"]: r for r in records if r["kind"] == "fingerprint"}
    rows = []
    for run, table in frozen.items():
        record = fingerprints.get(run)
        assert record is not None, run
        assert record["host"] == table["host"], run
        for scale in ("raw", "z_scored"):
            train = record["train"]
            stat = train[scale]
            row = {**metadata(table), "source_kind": "fingerprint", "embedding": scale,
                   "weights": "equal windows", "estimator": "population decomposition",
                   "source": record["source"], "total_trace": stat["total_trace"], "fi": stat["fingerprint_index"],
                   "checkpoint_verified_by": "selected development export"}
            for component, field in COMPONENTS.items():
                row[f"{field}_trace"] = stat["traces"][component]
                row[f"{field}_fraction"] = stat["fractions"][component]
            if scale == "z_scored":
                for k in (5, 20):
                    row[f"group_purity_k{k}"] = train["neighbors"][str(k)]["group_purity"]
            rows.append(row)
    return rows


def hscd(frozen, manifest):
    # The analysis copies for two 4090 runs are named with the label alone.
    # Their development inventories give the original name, hash, and selected update.
    aliases = {}
    for task, label in (("meanminer-eval", "meanminer-s1"), ("b175-eval", "b175-s1")):
        data, origin = local_source(TASKS / task / "validation.json")
        row = json.loads(data)["runs"][label]
        aliases[label] = row
        manifest.add(origin, "hscd_label_inventory", level="source_decomposition",
                     run=row["run"], update=row["best_update"])
    unique = {}
    for folder in FOLDERS:
        paths = sorted((TASKS / folder).glob("*/hierarchy.json"))
        assert paths, folder
        for path in paths:
            data, origin = local_source(path)
            doc = json.loads(data)
            label = doc["label"]
            update = doc["checkpoint_update"]
            digest = doc["checkpoint_sha256"]
            checkpoint_name = Path(doc["checkpoint"]).parent.name
            check = "run path and best update"
            if checkpoint_name in aliases:
                alias = aliases[checkpoint_name]
                assert label == checkpoint_name and digest == alias["sha256"] and update == alias["best_update"]
                run = alias["run"]
                assert alias["development"]["selection_mse"] == float(frozen[run][MSE])
                check = "inventory run, checkpoint SHA-256, best update and development MSE"
            else:
                run = checkpoint_name
            table = frozen[run]
            assert update == int(table["update"]) and table["is_selected_checkpoint"] == "True", (run, update)
            assert doc["seed"] == int(table["seed"]) and doc["sampling"]["split"] == "train"
            assert doc["sampling"]["latent_dim"] == int(table["latent_dim"])
            balanced = doc["raw"]["balanced"]
            cross = balanced["cross_view"]
            median_sd = median(doc["standardization"]["balanced_sd"])
            collapsed = median_sd < 0.01 or balanced["total_trace"] < 0.01
            lag = {entry["horizon"]: entry for entry in doc["lag"]}
            for entry in lag.values():
                assert math.isclose(entry["excess"], entry["tau"] - entry["null_mean"], abs_tol=1e-14)
            row = {**metadata(table), "source_kind": "hscd", "embedding": "raw", "weights": "balanced groups",
                   "estimator": "cross-view", "checkpoint_sha256": digest, "checkpoint_update": update,
                   "checkpoint_verified_by": check, "label": label, "source": relative(path),
                   "effective_rank": balanced["effective_rank"], "total_trace": balanced["total_trace"],
                   "cross_view_total_trace": cross["total_trace"], "median_channel_sd": median_sd,
                   "scale_collapsed": collapsed, "unreliable": collapsed or cross["fractions_unreliable"],
                   "fi": cross["FI"], **{f"lag_excess_h{h}": lag[h]["excess"] for h in (4, 8, 16)}}
            for component in ("grp", "fp", "D", "A"):
                row[f"{component.lower()}_trace"] = cross["traces"][component]
                row[f"{component.lower()}_fraction"] = cross["fractions"][component]
            manifest.add(origin, "hscd_hierarchy", level="source_decomposition", run=run, update=update)
            stable_keys = set(row) - {"source", "label", "checkpoint_verified_by"}
            if digest in unique:
                previous = unique[digest]
                assert all(row[key] == previous[key] for key in stable_keys), (path, previous["source"])
                previous["duplicate_sources"].append(row["source"])
            else:
                unique[digest] = {**row, "duplicate_sources": []}
    rows = sorted(unique.values(), key=lambda r: (r["run"], r["checkpoint_sha256"]))
    assert len({r["run"] for r in rows}) == len(rows)
    for row in rows:
        row["duplicate_sources"] = "|".join(row["duplicate_sources"])
    return rows


def correlate(group, name, embedding, metrics, controls=()):
    rows = []
    logged = {V_VARIANCE, "total_trace", "cross_view_total_trace", "median_channel_sd"}
    for metric, control in [*((metric, None) for metric in metrics), *controls]:
        dims = (metric, MSE, control) if control else (metric, MSE)
        transform = "log10" if metric in logged else "linear"
        # HSCD cross-view component traces may be signed.
        r, values = complete(group, *dims, positive=(0, 1) if transform == "log10" else (1,))
        corr = {**blank_interval("pearson"), **blank_interval("spearman"), **blank_interval("partial_spearman")}
        fixed = embedding == "z_scored" and metric == "total_trace"
        if fixed:
            # Standardizing each train coordinate fixes the population covariance trace at d.
            assert all(math.isclose(total, int(row["latent_dim"]), abs_tol=1e-12)
                       for total, row in zip(values[0], r))
        if len(r) >= 5 and not fixed:
            fitted = correlation_intervals(values[0], values[1], clustered_weights(r), transform,
                                           control=values[2] if control else None)
            if control:
                corr.update({k: v for k, v in fitted.items() if k.startswith("partial_spearman")})
            else:
                corr.update(fitted)
        rows.append({"cohort": name, "embedding": embedding, "metric": metric, "control": control,
                     "n_cohort_runs": len(group), "n_runs": len(r), "n_configurations": len({i["config_id"] for i in r}),
                     "pearson_metric_transform": transform, "pearson_outcome_transform": "log10",
                     "outcome": MSE, "metric_constant_by_construction": fixed, **corr})
    return rows


def controls(rank, variance):
    return [(rank, GROUP_SHARE), (variance, GROUP_SHARE), (GROUP_SHARE, rank), (GROUP_SHARE, variance)]


def main():
    table = csv_read("all_metrics.csv")
    groups, _ = cohorts(table)
    frozen = {r["run"]: r for r in table if r["level"] == "frozen_dev"}
    healthy = {r["run"] for r in groups["frozen_healthy"]}
    records, _ = raw_records()
    manifest = Manifest()
    for path, kind in ((FP_CODE, "fingerprint_purity_definition"), (HSCD_DOC, "hscd_collapse_definition")):
        _, origin = local_source(path)
        manifest.add(origin, kind, level="source_decomposition")
    fps, hierarchy = fingerprints(records, frozen), hscd(frozen, manifest)
    csv_write("data/source_decomposition.csv", fps + hierarchy)
    results = []
    for scale in ("raw", "z_scored"):
        group = [r for r in fps if r["embedding"] == scale and r["run"] in healthy]
        metrics = ["grp_trace", "fp_trace", "within_trace", GROUP_SHARE, "fp_fraction", "within_fraction",
                   "fi", "total_trace", V_RANK, V_VARIANCE]
        if scale == "z_scored":
            metrics += ["group_purity_k5", "group_purity_k20"]
        results.extend(correlate(group, "frozen_healthy", scale, metrics, controls(V_RANK, V_VARIANCE)))
    hscd_metrics = ["grp_trace", "fp_trace", "d_trace", "a_trace", GROUP_SHARE, "fp_fraction", "d_fraction",
                    "a_fraction", "fi", "effective_rank", "total_trace", "cross_view_total_trace", "median_channel_sd",
                    "lag_excess_h4", "lag_excess_h8", "lag_excess_h16"]
    hscd_set = [r for r in hierarchy if r["run_complete"] == "True" and r["latent_dim"] == "64"]
    reliable = [r for r in hscd_set if not r["unreliable"]]
    for cohort, group in (("hscd", hscd_set), ("hscd_reliable", reliable)):
        results.extend(correlate(group, cohort, "raw", hscd_metrics, controls("effective_rank", "total_trace")))
    csv_write("data/source_correlations.csv", results)
    manifest.extend("source_manifest.csv", csv_read("source_manifest.csv"))
    print(f"source_decomposition.csv: {len(fps)} fingerprint rows; {len(hierarchy)} unique HSCD checkpoints;"
          f" {len(reliable)} reliable HSCD checkpoints")


SOURCE_DIRECTIONS = {"grp_fraction": "higher", "fp_fraction": "lower", "fi": "lower"}


def source_members(rows, correlation):
    cohort, embedding = correlation["cohort"], correlation["embedding"]
    group = [r for r in rows if r["split"] == "train" and r["embedding"] == embedding
             and r["latent_dim"] == "64" and r["run_complete"] == "True"]
    if cohort == "frozen_healthy":
        return [r for r in group if r["source_kind"] == "fingerprint" and r["frozen_scale_collapsed"] == "False"]
    assert cohort in ("hscd", "hscd_reliable"), cohort
    return [r for r in group if r["source_kind"] == "hscd"
            and (cohort == "hscd" or r["unreliable"] == "False")]


def add_concordance():
    path = "data/source_correlations.csv"
    rows = csv_read(path)
    sources = csv_read("data/source_decomposition.csv")
    for row in rows:
        metric = row["metric"]
        if row["control"] or metric not in SOURCE_DIRECTIONS:
            continue
        relevant, (x, y) = complete(source_members(sources, row), metric, MSE, positive=(1,))
        assert len(relevant) == int(row["n_runs"]), row
        row["agreement_direction"] = SOURCE_DIRECTIONS[metric]
        row.update(concordance(x, y, clustered_weights(relevant), SOURCE_DIRECTIONS[metric]))
    csv_write(path, rows)


if __name__ == "__main__":
    if sys.argv[1:] == ["--add-concordance"]:
        add_concordance()
    else:
        main()
