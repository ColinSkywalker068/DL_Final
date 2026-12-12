"""Build the checkpoint table, run inventory, and file-level provenance."""

from collections import defaultdict
import json
import re
import statistics

from analysis_common import (
    ABLATIONS, BASELINE_DOC, DATA, MANIFEST_FIELDS, METRICS, NAME, ONE_COPY, RELATIONAL, REPLICA,
    INCOMPLETE, ROOT, V1_DOC, VARIANCE, WORKSPACE, Manifest, csv_write, local_source, ood_inventory,
    raw_records, relative, safe_ratio,
)

SDS = ("mean", "median", "min", "max", "cv")
SD = {f"sd_{s}": f"raw_centered_channel_sd_{s}" for s in SDS}
GEOMETRY = {
    "n": "n_windows", "total_variance": VARIANCE, **SD,
    "channels_sd_lt_1e_3": "raw_centered_channels_sd_lt_1e_3",
    "erank_centered": "effective_rank_centered", "erank_uncentered": "rankme_uncentered",
    "erank_covspec": "raw_centered_covariance_effective_rank",
    "participation_ratio": "raw_centered_covariance_participation_ratio",
    "top1_share": "raw_centered_covariance_top1_share",
    "condition_number": "raw_centered_covariance_condition_number",
    "sphericity": "raw_centered_covariance_sphericity",
    "centered_energy_share": "raw_centered_energy_share", "mean_norm": "raw_mean_norm",
    "median_row_norm": "raw_median_row_norm", "mean_abs_offdiag_corr": "raw_centered_mean_abs_offdiag_correlation",
    "rms_offdiag_corr": "raw_centered_rms_offdiag_correlation",
    "offdiag_cov_energy": "raw_centered_offdiag_covariance_energy",
    "offdiag_cov_energy_scale_free": "raw_centered_offdiag_covariance_energy_scale_free",
    "std_erank_centered": "standardized_centered_effective_rank",
    "std_participation_ratio": "standardized_centered_correlation_participation_ratio",
    "median_pair_distance": "raw_median_pair_distance",
}
NORMALIZED = {
    "normalized_effective_rank": "effective_rank_centered", "normalized_rankme_uncentered": "rankme_uncentered",
    "normalized_covariance_effective_rank": "raw_centered_covariance_effective_rank",
    "normalized_standardized_effective_rank": "standardized_centered_effective_rank",
    "isotropy": "raw_centered_covariance_participation_ratio",
    "standardized_isotropy": "standardized_centered_correlation_participation_ratio",
}
LOSS_FIELDS = {
    "jepa": "jepa_loss", "jepa/h4": "jepa_loss_h4", "jepa/h8": "jepa_loss_h8", "jepa/h16": "jepa_loss_h16",
    "latent_std_mean": "latent_std_mean", "latent_std_min": "latent_std_min", "latent_std_max": "latent_std_max",
    "geometry": "training_geometry_loss", "total": "training_total_loss",
}
TABLE_FIELDS = (
    "method_family", "run", "config_id", "seed", "host", "gpu", "level", "update", "schedule_updates",
    "is_selected_checkpoint", "run_complete", "architecture", "representation", "embedding", "split",
    "n_windows", "latent_dim", "copies", "batch_size", "augmentation", "d4_prob", "d4_start", "sigreg_hybrid",
    "scale_collapsed", "source", "comparability_notes",
)
PACK_REPORT = WORKSPACE / "tasks/pack-smoke-torch/report.md"
DEFAULT_AUG_CONFIG = WORKSPACE / "code/wt-hscd/configs/v2_1/default.yaml"
DEFAULT_AUG_CODE = WORKSPACE / "code/wt-hscd/physics_jepa/v2_1/d4.py"
REPLICA_CONFIG_CODE = WORKSPACE / "code/wt-hscd/physics_jepa/v2_1/config.py"


def method(meta, replica_mode):
    name = meta["run"]
    kind = meta["criterion"]["kind"]
    aug = meta["augmentation"]["group"]
    expected = None
    for token, family in (("jepaonly", "JEPA only"), ("vicreg", "VICReg"),
                          ("sigreg", "SIGReg + D4" if "sigreg-d4" in name else "SIGReg")):
        if token in name.split("-"):
            expected = family
    if kind == "none":
        family = "JEPA only"
    elif kind == "vicreg":
        family = "VICReg"
    elif kind == "sigreg":
        family = "SIGReg + D4" if aug == "d4" else "SIGReg"
    else:
        assert kind in {"full", "identity-readers", "view-traj", "view-only", "no-control"}, name
        mined = replica_mode is not None
        if name.startswith(("v64-", "v65-", "oodref-")) and not name.startswith("v65-a1-"):
            family = ABLATIONS
        elif name.startswith("v63-s") and mined:
            family = "RhoReg V6.3"
        elif name.startswith("v65-a1-") and mined and meta["copies"] == 1:
            family = ONE_COPY
        else:
            family = REPLICA if mined else RELATIONAL
        if name.startswith("v63-s"):
            expected = "RhoReg V6.3"
        elif name.startswith("v65-a1-"):
            expected = ONE_COPY
        elif name.startswith(("v64-", "v65-", "oodref-")):
            expected = ABLATIONS
        elif name.startswith(("v3", "v4", "v5", "v6")) and "-norep-" not in name:
            expected = REPLICA
    hybrid = bool(meta["criterion"].get("hybrid_sigreg"))
    name_hybrid = name.startswith(("fullsig-", "viewtrajsig-"))
    notes = []
    if expected and expected != family:
        notes.append(f"Name suggests {expected}, config gives {family}")
    if hybrid != name_hybrid:
        notes.append(f"Name suggests sigreg_hybrid={name_hybrid}, config gives {hybrid}")
    return family, hybrid, notes


def run_metadata(meta, inventory):
    name = meta["run"]
    match = NAME.fullmatch(name)
    assert match and int(match["seed"]) == meta["seed"], name
    weights = meta["criterion"].get("weights") or ()
    # Config validation permits four relation weights only with online mining or a fixed replica table.
    replica_mode = "online" if meta["replica_mining"] else "fixed_table" if len(weights) == 4 else None
    family, hybrid, disagreements = method(meta, replica_mode)
    aug = meta["augmentation"]
    group = aug["group"] or "shift"
    probability = aug["d4_prob"] if group == "d4" else None
    if group == "d4" and probability is None:
        probability = 1
    notes = []
    dim = meta["model"]["latent_dim"]
    if name.startswith("v65-b8-"):
        assert dim == 128
        notes.append("d=128, reported separately from d=64 cohorts")
    if name.startswith("oodref-b175-"):
        assert meta["train"]["batch_size"] == 175
        notes.append("Batch 175, prediction-loss reference batch 128")
    if group == "d4":
        notes.append(f"Training prediction views use D4 (p={probability}, start={aug.get('d4_start', 0)})")
    else:
        notes.append("Training prediction views use shift")
    if name in INCOMPLETE:
        assert not meta["done"]
        notes.append("Unfinished, excluded from analysis cohorts")
    role = inventory.get(name, {}).get("role")
    if role == "replicate":
        notes.append("matched_s137_replicates")
    common = {
        "method_family": family, "run": name, "config_id": match["config"], "seed": meta["seed"], "host": meta["host"],
        "gpu": meta["gpu"], "schedule_updates": meta["train"]["updates"], "run_complete": bool(meta["done"]),
        "architecture": "v2.1+", "latent_dim": dim, "copies": meta["copies"], "batch_size": meta["train"]["batch_size"],
        "augmentation": group, "d4_prob": probability, "d4_start": aug.get("d4_start", 0) if group == "d4" else None,
        "sigreg_hybrid": hybrid, "comparability_notes": " | ".join(notes),
    }
    return common, disagreements, replica_mode


def scale_collapse(row):
    known = [row.get(metric) for metric in (VARIANCE, SD["sd_median"]) if row.get(metric) is not None]
    return any(x < 0.01 for x in known) if known else None


def probes(record):
    result = {"combined_val_mse": record["selection_mse"],
              "linear_ridge_penalty": record["linear"]["penalty"], "knn_k": record["knn"]["k"]}
    for part in ("mse", "alpha", "zeta"):
        suffix = "mse" if part == "mse" else f"mse_{part}"
        linear, knn = (record[model][part] for model in ("linear", "knn"))
        result.update({f"linear_val_{suffix}": linear, f"knn_val_{suffix}": knn})
        if linear is not None and knn is not None:
            combined = (linear + knn) / 2
            if part == "mse":
                assert combined == result["combined_val_mse"], record["run"]
            else:
                result[f"combined_val_{suffix}"] = combined
    return result


def losses(record):
    fields = {}
    for raw, metric in LOSS_FIELDS.items():
        observed = record["prediction_loss"][raw]
        fields[metric] = observed["mean"]
        fields[f"{metric}_at_update"] = observed["value"]
        fields[f"{metric}_n_updates"] = observed["n"]
    sd = fields["latent_std_mean"]
    fields["jepa_loss_normalized"] = safe_ratio(fields["jepa_loss"], sd ** 2 if sd is not None else None)
    return fields


def panel_values(panel):
    if not panel:
        return {}
    geometry = panel["geometry"]
    composition = panel["composition"]
    row = {
        "panel_raw_total_variance": geometry["total_variance"],
        "panel_raw_centered_effective_rank": (geometry["centered_effective_rank"]
                                             if geometry["centered_effective_rank"] is not None
                                             else geometry["effective_rank"]),
        "panel_total_trace": composition["total_trace"],
    }
    for kind, suffix in (("fractions", "fraction"), ("traces", "trace")):
        for component in ("A", "D", "P"):
            metric = f"panel_{component.lower()}_{suffix}"
            row[metric] = composition[kind][component]
            ci = composition[f"{suffix}_ci95"][component]
            if ci is not None:
                row[f"{metric}_ci95_low"], row[f"{metric}_ci95_high"] = ci
    for point in panel["lag_curve"] or ():
        h = point["horizon"]
        row[f"panel_tau_h{h}"] = point["tau"]
        row[f"panel_tau_null_mean_h{h}"] = point["null_mean"]
    return row


def normalize(row, prefix=""):
    for name, base in NORMALIZED.items():
        if (observed := row.get(prefix + base)) is not None:
            row[prefix + name] = safe_ratio(observed, row["latent_dim"])


def geometry_packed(record):
    geometry = record["geometry"]
    sd = geometry["per_coordinate_std"]
    row = {VARIANCE: geometry["total_variance"], "effective_rank_centered": geometry["centered_effective_rank"]}
    if sd:
        mean = statistics.mean(sd)
        row.update({SD["sd_mean"]: mean, SD["sd_median"]: statistics.median(sd), SD["sd_min"]: min(sd),
                    SD["sd_max"]: max(sd), SD["sd_cv"]: safe_ratio(statistics.stdev(sd), mean),
                    "raw_centered_channels_sd_lt_1e_3": sum(x < 1e-3 for x in sd),
                    "raw_centered_per_channel_sd": json.dumps(sd, separators=(",", ":"))})
    return row


def geometry_frozen(record):
    row = {}
    for split, prefix in (("val", ""), ("train", "train_")):
        for raw, name in GEOMETRY.items():
            row[prefix + name] = record[f"{split}_{raw}"]
    row["raw_centered_per_channel_sd"] = json.dumps(record["geometry"]["per_coordinate_std"], separators=(",", ":"))
    return row


def doc_reference(path, *lines):
    return relative(path) + ":" + ",".join(map(str, lines))


def documented(manifest):
    data, source = local_source(BASELINE_DOC)
    lines = data.decode().splitlines()
    rows = []

    def cells(lines, number):
        return [s.strip().replace("**", "").replace("−", "-") for s in lines[number - 1].strip("|").split("|")]

    baseline_data = {n: cells(lines, n) for n in (9, 13, 14, 15, *range(21, 30), 31, 43, 44, 45)}
    for i, (name, family) in enumerate((("vicreg", "VICReg"), ("sigreg", "SIGReg"), ("no-reg", "JEPA only"))):
        run = f"supplied-{name}-seed42"
        main = {**dict(run=run, method_family=family, config_id=f"supplied-{name}", seed=42, host="documented",
                       architecture="supplied", representation="pooled", embedding="raw", split="val",
                       latent_dim=128, schedule_updates=1530, run_complete=True, sigreg_hybrid=False,
                       level="documented", comparability_notes="Supplied architecture, 128 dimensions")}
        probe_line = baseline_data[43 + i]
        assert probe_line[0] == ("VICReg", "SIGReg", "Prediction only")[i]
        main_row = {**main, "update": 1530, "epoch": 30, "is_selected_checkpoint": True, "n_windows": 1776,
                    "train_n_windows": 12950, SD["sd_median"]: float(baseline_data[27][i + 1]),
                    "train_" + SD["sd_median"]: float(re.findall(r"\d+\.\d+(?:e-\d+)?",
                        baseline_data[31][0].split("were ")[1].split(" respectively")[0])[i]),
                    "effective_rank_centered": float(baseline_data[29][i + 1]),
                    "raw_centered_channels_sd_lt_1e_3": int(baseline_data[28][i + 1]),
                    "documented_val_prediction_mse": float(baseline_data[21][i + 1]),
                    "linear_ridge_penalty": float(probe_line[2]), "knn_k": int(probe_line[4]),
                    "source": doc_reference(BASELINE_DOC, 21, 27, 28, 29, 31, 43 + i, 64, 78)}
        for part, (lin, knn) in zip(("alpha", "zeta", "mean"),
                                    zip(probe_line[1].split(" / "), probe_line[3].split(" / "))):
            suffix = "mse" if part == "mean" else f"mse_{part}"
            main_row[f"linear_val_{suffix}"] = float(lin)
            main_row[f"knn_val_{suffix}"] = float(knn)
            main_row[f"combined_val_{suffix}"] = round((float(lin) + float(knn)) / 2, 4)
        rows.append(main_row)
        rows.append({**main, "representation": "token", "update": 1530, "epoch": 30,
                     "n_windows": 32, "n_tokens": 4096, "is_selected_checkpoint": True,
                     "effective_rank_centered": float(baseline_data[22][i + 1]),
                     "raw_centered_mean_abs_offdiag_correlation": float(baseline_data[23][i + 1]),
                     "source": doc_reference(BASELINE_DOC, 9, 22, 23, 64)})
        for epoch, std in zip((2, 10, 20, 30), baseline_data[13 + i][3].split(" / ")):
            row = {**main, "update": epoch * 51, "epoch": epoch, "n_windows": 32,
                   "is_selected_checkpoint": epoch == 30, SD["sd_median"]: float(std),
                   "source": doc_reference(BASELINE_DOC, 9, 13 + i, 64)}
            if epoch == 30:
                row.update({"effective_rank_centered": float(baseline_data[24][i + 1]),
                            "raw_median_row_norm": float(baseline_data[25][i + 1]),
                            "raw_median_pair_distance": float(baseline_data[26][i + 1]),
                            "source": doc_reference(BASELINE_DOC, 9, 13 + i, 24, 25, 26, 64)})
            rows.append(row)
        for row in (r for r in rows if r["run"] == run):
            manifest.add(source, "audited_baseline_report", level="documented", run=run, update=row["update"])

    data, source = local_source(V1_DOC)
    lines = data.decode().splitlines()
    validation = {int(c[0]): (n, c[1:]) for n in range(274, 281) if (c := cells(lines, n))}
    for i, (name, family) in enumerate((("sigreg", "SIGReg"), ("vicreg", "VICReg"), ("prediction-only", "JEPA only")), 1):
        geom_line = 311 + i
        geom = cells(lines, geom_line)
        update = min(validation, key=lambda u: (float(validation[u][1][i]), u))
        score_line, scores = validation[update]
        run = f"v1-matched-{name}-seed42"
        row = dict(method_family=family, run=run, config_id=f"v1-matched-{name}", seed=42, host="documented",
                   level="documented", architecture="v1 matched", representation="pooled", embedding="raw",
                   split="val", n_windows=1776, latent_dim=64, copies=1, augmentation="shift", batch_size=128,
                   sigreg_hybrid=False, run_complete=True, update=update, schedule_updates=3036,
                   is_selected_checkpoint=True, combined_val_mse=float(scores[i]),
                   effective_rank_centered=float(geom[3]), raw_centered_channels_sd_lt_1e_3=int(geom[2].split()[0]),
                   standardized_centered_correlation_participation_ratio=float(geom[4]),
                   raw_centered_covariance_top1_share=float(geom[5].strip("%")) / 100,
                   raw_centered_energy_share=float(geom[6].strip("%")) / 100,
                   source=doc_reference(V1_DOC, 264, score_line, 307, geom_line),
                   comparability_notes="V1 matched objective ablation, validation values from audited report")
        for stat, value in zip(("min", "median", "max"), geom[1].split(" / ")):
            row[SD[f"sd_{stat}"]] = float(value)
        rows.append(row)
        manifest.add(source, "audited_v1_report", level="documented", run=run, update=update)
    return rows


def main():
    records, _ = raw_records()
    inventory, inventory_source = ood_inventory()
    manifest = Manifest()
    manifest.add(inventory_source, "matched_s137_inventory", level="run")
    for path, kind in ((ROOT / "ANALYSIS_PLAN.md", "analysis_plan"), (DATA / "collect_summary.json", "collection_summary"),
                       (PACK_REPORT, "packed_window_inventory"), (DEFAULT_AUG_CODE, "d4_probability_default"),
                       (DEFAULT_AUG_CONFIG, "augmentation_default"), (REPLICA_CONFIG_CODE, "replica_config_schema")):
        data, source = local_source(path)
        if path == PACK_REPORT:
            assert b"1,776 validation windows" in data
        manifest.add(source, kind, level="metadata")
    for path in sorted(DATA.glob("raw_*.jsonl.gz")):
        _, source = local_source(path)
        manifest.add(source, "stage_1_stream")
    by_run = defaultdict(list)
    for record in records:
        by_run[record["run"]].append(record)
    rows, runs = [], []
    for name, group in sorted(by_run.items()):
        meta, = [r for r in group if r["kind"] == "run"]
        common, disagreements, replica_mode = run_metadata(meta, inventory)
        packed = {r["update"]: r for r in group if r["kind"] == "checkpoint"}
        assert len(packed) == sum(r["kind"] == "checkpoint" for r in group), name
        indexed = {r["kind"]: r for r in group if r["kind"] != "checkpoint"}
        assert len(group) == len(packed) + len(indexed)
        best = meta["best_update"]
        runs.append({**common, **{k: meta[k] for k in ("user", "git_commit", "final_update", "stop_reason",
                     "best_update", "best_update_source", "argmin_selection_update", "argmin_selection_mse",
                     "duplicate_training_updates", "world_size", "parameters", "number_of_validations")},
                     "pooling": meta["model"]["pooling"], "criterion_kind": meta["criterion"]["kind"],
                     "warmup_updates": meta["train"]["warmup"], "replica_mode": replica_mode,
                     "replica_mining_configured": bool(meta["replica_mining"]),
                     "criterion_config": json.dumps(meta["criterion"], sort_keys=True, separators=(",", ":")),
                     "replica_mining_config": json.dumps(meta["replica_mining"], sort_keys=True, separators=(",", ":")),
                     "observation_config": json.dumps(meta["observation"], sort_keys=True, separators=(",", ":")),
                     "development_files": json.dumps(meta["eval_files"], sort_keys=True, separators=(",", ":")),
                     "has_frozen": "frozen" in indexed, "name_config_disagreement": " | ".join(disagreements),
                     "matched_s137_inventory_role": inventory.get(name, {}).get("role"), "source": meta["source"]})
        host = common["host"]
        for source in meta["sources"]:
            manifest.add(source, "run_metadata", level="run", run=name, host=host)
        if indexed["curve"]["bins"]:
            manifest.add(indexed["curve"], "training_curve")
        if "fingerprint" in indexed:
            manifest.add(indexed["fingerprint"], "fingerprint", level="source_decomposition", update=best)
        for record in [*packed.values(), *([indexed["frozen"]] if "frozen" in indexed else [])]:
            frozen = record["kind"] == "frozen"
            level = "frozen_dev" if frozen else "in_run_val"
            update = record["best_update"] if frozen else record["update"]
            dim = common["latent_dim"]
            row = {**common, "level": level, "update": update, "is_selected_checkpoint": update == best,
                   "representation": "pooled", "embedding": "raw", "split": "val",
                   "source": record["source"]}
            if frozen:
                assert update == best and dim == record["latent_dim"], name
                row.update(geometry_frozen(record))
                panel = indexed.get("panel32")
                if panel:
                    assert panel["update"] in (None, best), name
                row["source"] = record["development_source"]["source"]
                manifest.add(record["development_source"], "development_json", level=level, run=name,
                             update=update, host=host)
                normalize(row, "train_")
            else:
                row.update(geometry_packed(record), n_windows=1776)
                assert len(record["geometry"]["per_coordinate_std"]) == dim, name
                panel = record["panel"]
            loss_record = packed.get(update)
            if loss_record:
                row.update(losses(loss_record))
                manifest.add(loss_record["training_source"], "training_loss_window", level=level,
                             update=update, run=name, host=host)
            row.update(probes(record))
            row.update(panel_values(panel))
            row["scale_collapsed"] = scale_collapse(row)
            normalize(row)
            rows.append(row)
            manifest.add(record, "frozen_archive" if frozen else "packed_validation", level=level, update=update)
            manifest.add(panel, "frozen_panel" if frozen else "packed_panel",
                         level=level, update=update, run=name, host=host)
    for row in documented(manifest):
        normalize(row)
        row["scale_collapsed"] = scale_collapse(row)
        rows.append(row)
    csv_write("all_metrics.csv", rows, (*TABLE_FIELDS, *METRICS))
    csv_write("source_manifest.csv", manifest.rows(), MANIFEST_FIELDS)
    csv_write("data/runs.csv", runs)
    print(f"all_metrics.csv: {len(rows)} rows; data/runs.csv: {len(runs)} runs")


if __name__ == "__main__":
    main()
