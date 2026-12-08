#!/usr/bin/env python3
"""Summarize completed and live V2.1 runs from their recorded artifacts."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import pickle
import re
from statistics import mean, stdev
import sys

SOURCES = ("P", "D", "A")
HORIZONS = (4, 8, 16)
PROBE_FIELDS = tuple(f"{model}_{metric}" for model in ("ridge", "knn")
                     for metric in ("alpha", "zeta", "mean"))
PANEL_FIELDS = tuple(f"{source}_{metric}{bounds}" for source in SOURCES
                     for metric in ("trace", "fraction") for bounds in ("", "_ci95_low", "_ci95_high"))
LAG_FIELDS = tuple(f"tau{h}{suffix}" for h in HORIZONS
                   for suffix in ("", "_null", "_null_std", "_minus_null", "_unreliable"))
FINGERPRINT_SPLITS = ("train", "val")
FINGERPRINT_FRACTIONS = ("between_parameter_group", "within_group_between_trajectory", "within_trajectory")
FINGERPRINT_METRICS = (*(f"{component}_fraction" for component in FINGERPRINT_FRACTIONS),
                       "index", "group_purity_k20")
FINGERPRINT_FIELDS = tuple(f"fingerprint_{split}_{metric}" for split in FINGERPRINT_SPLITS
                           for metric in FINGERPRINT_METRICS)
GPU_HOUR_FIELDS = ("train_gpu_hours", "validation_gpu_hours", "startup_gpu_hours",
                   "profiling_gpu_hours", "total_gpu_hours")
MEMORY_FIELDS = ("peak_gpu_allocated_mib", "peak_gpu_reserved_mib")
FIELDS = (
    "exp", "variant", "method", "lambda", "seed", "status", "gpu_type", "gpu_count",
    "completed_updates", "best_update", "selection_mse", *PROBE_FIELDS,
    *(f"official_{key}" for key in PROBE_FIELDS), *(f"raw_{key}" for key in PROBE_FIELDS),
    "panel_source", "panel_pairs", "panel_seed", "geometry_source", "total_variance",
    "centered_effective_rank", *PANEL_FIELDS, *LAG_FIELDS, *FINGERPRINT_FIELDS, *GPU_HOUR_FIELDS,
    "mean_seconds_per_update", "clips_per_second", *MEMORY_FIELDS, "microbatch", "attention", "torch_version",
)
BASELINES = ("jepa-only", "vicreg", "sigreg")
ABLATIONS = ("view-only", "view-traj", "full", "no-control", "identity-readers")
CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "v2_1"


def read_json(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError as error:
        print(f"Skipping unreadable JSON in {path} ({error.msg})", file=sys.stderr)
        return {}


def log_rows(path):
    try:
        with path.open() as handle:
            rows = []
            for number, line in enumerate(handle, 1):
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    if line.endswith("\n"):
                        print(f"Skipping invalid JSON in {path} at line {number}", file=sys.stderr)
            return rows
    except FileNotFoundError:
        return []


def checkpoint_metadata(path):
    if not path.is_file():
        return {}
    import torch

    # These are the project's own trusted checkpoints. Map metadata without loading tensor storage.
    try:
        return torch.load(path, map_location="meta", mmap=True, weights_only=False)
    except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as error:
        print(f"Skipping checkpoint metadata from {path} ({error})", file=sys.stderr)
        return {}


def option(arguments, name):
    values = [value for flag, value in zip(arguments, arguments[1:]) if flag == name]
    return values[-1] if values else None


def submitted_config(variant, overrides):
    from omegaconf import OmegaConf

    overlay = CONFIG_DIR / f"{variant}.yaml"
    if not re.fullmatch(r"[a-z0-9-]+", variant) or not overlay.is_file():
        return {}
    cfg = OmegaConf.merge(OmegaConf.load(CONFIG_DIR / "default.yaml"), OmegaConf.load(overlay),
                          OmegaConf.from_dotlist([f"{key}={value}" for key, value in overrides.items()]))
    return OmegaConf.to_container(cfg, resolve=True)


def numeric(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def probe_fields(document, prefix=""):
    return {
        f"{prefix}{name}_{field}": document.get(key, {}).get(metric)
        for name, key in (("ridge", "linear"), ("knn", "knn"))
        for field, metric in (("alpha", "alpha"), ("zeta", "zeta"), ("mean", "mse"))
    }


def read_official(path):
    try:
        lines = path.read_text().splitlines()
    except FileNotFoundError:
        return {}
    if not lines or lines[0].strip() != "MSE on val":
        return {}
    for line in lines[2:]:
        words = line.rsplit(maxsplit=9)
        if len(words) != 10 or "invalid:" in line:
            continue
        _, _, ra, rz, rm, _, ka, kz, km, _ = words
        try:
            return dict(zip((f"official_{key}" for key in PROBE_FIELDS), map(float, (ra, rz, rm, ka, kz, km))))
        except ValueError:
            continue
    return {}


def panel_fields(document):
    composition = document.get("composition", {})
    sampling = document.get("sampling", {})
    fields = {"panel_pairs": sampling.get("pairs_per_trajectory"), "panel_seed": sampling.get("seed")}
    for source in SOURCES:
        for metric in ("trace", "fraction"):
            fields[f"{source}_{metric}"] = composition.get(f"{metric}s", {}).get(source)
            low, high = composition.get(f"{metric}_ci95", {}).get(source) or (None, None)
            fields[f"{source}_{metric}_ci95_low"] = low
            fields[f"{source}_{metric}_ci95_high"] = high
    for point in document.get("lag_curve", []):
        tau, null = point.get("tau"), point.get("null_mean")
        prefix = f"tau{point['horizon']}"
        fields.update({
            prefix: tau, f"{prefix}_null": null, f"{prefix}_null_std": point.get("null_std"),
            f"{prefix}_minus_null": tau - null if tau is not None and null is not None else None,
            f"{prefix}_unreliable": point.get("unreliable"),
        })
    return fields


def fingerprint_fields(document):
    fields = {}
    for split in FINGERPRINT_SPLITS:
        row = document.get(split, {})
        standardized = row.get("z_scored", {})
        values = [standardized.get("fractions", {}).get(component) for component in FINGERPRINT_FRACTIONS]
        values.extend((standardized.get("fingerprint_index"),
                       row.get("neighbors", {}).get("20", {}).get("group_purity")))
        fields.update((f"fingerprint_{split}_{metric}", value) for metric, value in zip(FINGERPRINT_METRICS, values))
    return fields


def compute_fields(records, state, train):
    updates = {row["update"]: row for row in records if row.get("event") == "train"}
    train_rows = list(updates.values())
    timed = [row for row in train_rows if (row.get("seconds") or 0) > 0]
    clips = []
    for row in timed:
        seconds, count = row["seconds"], row.get("clips")
        if count is None and row.get("clips_per_second") is not None:
            count = row["clips_per_second"] * seconds
        if count is not None:
            clips.append((count, seconds))
    accounting = next((row for row in reversed(records) if "total_gpu_hours" in row), state)
    result = {key: accounting.get(key) for key in GPU_HOUR_FIELDS}
    if result["total_gpu_hours"] is None:
        known = [value for value in result.values() if value is not None]
        if known:
            result["total_gpu_hours"] = sum(known)
    result.update({
        "mean_seconds_per_update": mean(row["seconds"] for row in timed) if timed else None,
        "clips_per_second": sum(count for count, _ in clips) / sum(seconds for _, seconds in clips) if clips else None,
        "microbatch": next((row["microbatch"] for row in reversed(records) if "microbatch" in row),
                           state.get("microbatch") or train.get("microbatch")),
        "attention": train.get("attention"),
        **{key: max((row[key] for row in train_rows if row.get(key) is not None), default=None)
           for key in MEMORY_FIELDS},
    })
    return result


def read_run(run):
    metadata = read_json(run / "run.json")
    done = read_json(run / "DONE")
    submission = read_json(run / "submission.json")
    entries = submission.get("history", [])
    submitted = entries[-1] if entries else submission.get("pending") or {}
    args = submitted.get("run_args") or submitted.get("args") or []
    overrides = dict(value.split("=", 1) for flag, value in zip(args, args[1:])
                     if flag == "--override" and "=" in value)
    recorded_torch = metadata.get("torch_version") or metadata.get("torch")
    checkpoint = checkpoint_metadata(run / "latest.pth") if not recorded_torch or not metadata else {}
    state = checkpoint.get("run_state", {})
    signature = state.get("profile_signature") or []
    submitted_variant = option(args, "--variant")
    cfg = metadata.get("config") or checkpoint.get("config") or {}
    if not cfg and submitted:
        cfg = submitted_config(submitted_variant or "default", overrides)
    criterion = cfg.get("criterion", {})
    train = cfg.get("train", {})
    variant = submitted_variant or cfg.get("variant") or criterion.get("kind") or "default"
    method = criterion.get("kind", overrides.get("criterion.kind", variant))
    method = {"default": "full", "smoke": "full", "none": "jepa-only"}.get(method, method)
    seed = (option(args, "--seed") or overrides.get("seed")) if not metadata and not checkpoint else None
    if seed is None:
        seed = cfg.get("seed")
    lam = criterion.get("lam", overrides.get("criterion.lam"))

    records = log_rows(run / "training.jsonl")
    if not records:
        records = list(done.get("metrics", {}).values())
    validations = {row["update"]: row for row in records if row.get("event") == "validation"}
    for path in sorted(run.glob("validation-*.json")):
        match = re.fullmatch(r"validation-(\d+)\.json", path.name)
        if match and (document := read_json(path)):
            validations[int(match[1])] = document
    best = min((update for update, doc in validations.items() if doc.get("selection_mse") is not None),
               key=lambda update: (validations[update]["selection_mse"], update), default=None)
    selected = validations.get(best, {})

    training_panels = {}
    for path in sorted((run / "panel").glob("update_*.json")):
        match = re.fullmatch(r"update_(\d+)\.json", path.name)
        if match and (document := read_json(path)):
            training_panels[int(match[1])] = document
    panel = {}
    panel_source = None
    preferred = run / "eval/panel_J32.json"
    # Use J=32 when available, and support other post-hoc pair counts.
    candidates = [preferred, *(path for path in sorted((run / "eval").glob("panel_J*.json"))
                                if path != preferred)]
    for path in candidates:
        candidate = read_json(path)
        if candidate and (best is None or candidate.get("update", best) == best):
            panel = candidate
            panel_source = str(path.relative_to(run))
            break
    if not panel and best in training_panels:
        panel = training_panels[best]
        panel_source = f"panel/update_{best}.json"
    geometry = panel.get("geometry") or selected.get("geometry", {})
    last_update = max((row.get("update", 0) for row in records), default=0)
    completed = max(last_update, done.get("update", 0), checkpoint.get("update", 0),
                    max(validations, default=0))
    status = "done" if (run / "DONE").exists() else "failed" if (run / "FAILED").exists() else "in progress"
    raw = read_json(run / "eval/development.json")
    fingerprint = read_json(run / "eval/fingerprint.json")
    row = {
        "exp": submitted.get("experiment") or cfg.get("name") or run.name,
        "variant": variant, "method": method, "lambda": numeric(lam), "seed": int(seed) if seed is not None else None,
        "status": status,
        "gpu_type": metadata.get("gpu") or (signature[1] if len(signature) > 1 else None) or submitted.get("target"),
        "gpu_count": metadata.get("world_size", submitted.get("gpus")),
        "completed_updates": completed, "best_update": best,
        "selection_mse": selected.get("selection_mse"),
        "panel_source": panel_source,
        "geometry_source": (panel_source if panel.get("geometry") else f"validation-{best:06}.json") if geometry else None,
        "total_variance": geometry.get("total_variance"),
        "centered_effective_rank": geometry.get("effective_rank", geometry.get("centered_effective_rank")),
        "torch_version": recorded_torch or (signature[3] if len(signature) > 3 else None),
        **probe_fields(selected), **probe_fields(raw, "raw_"),
        **fingerprint_fields(fingerprint),
        **read_official(run / "eval/official_val.txt"), **panel_fields(panel), **compute_fields(records, state, train),
    }
    return row, validations, training_panels


def display(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def metric_triplet(row, names, separator=" / "):
    return separator.join(display(row.get(name)) for name in names)


def table(columns, values):
    yield "| " + " | ".join(columns) + " |"
    yield "| " + " | ".join("---" for _ in columns) + " |"
    for cells in values:
        yield "| " + " | ".join(map(display, cells)) + " |"


def run_table(rows):
    return table(
        ("Experiment", "Variant", "λ", "Seed", "Status", "Best / completed", "Selection MSE", "Ridge / kNN",
         "Official Ridge / kNN", "Raw Ridge / kNN", "Variance / rank", "P / D / A fractions",
         "τ − null (4 / 8 / 16)", "Panel", "GPU-hours (train / val / total)"),
        ((row["exp"], row["variant"], row["lambda"], row["seed"], row["status"],
          metric_triplet(row, ("best_update", "completed_updates")), row["selection_mse"],
          metric_triplet(row, ("ridge_mean", "knn_mean")),
          metric_triplet(row, ("official_ridge_mean", "official_knn_mean")),
          metric_triplet(row, ("raw_ridge_mean", "raw_knn_mean")),
          metric_triplet(row, ("total_variance", "centered_effective_rank")),
          metric_triplet(row, (f"{source}_fraction" for source in SOURCES)),
          metric_triplet(row, (f"tau{h}_minus_null" for h in HORIZONS)),
          row["panel_source"], metric_triplet(row, ("train_gpu_hours", "validation_gpu_hours", "total_gpu_hours")))
         for row in rows),
    )


def fingerprint_table(rows):
    measurements = []
    for row in rows:
        for split in FINGERPRINT_SPLITS:
            values = [row[f"fingerprint_{split}_{metric}"] for metric in FINGERPRINT_METRICS]
            if any(value is not None for value in values):
                measurements.append((row["exp"], split, *values))
    if not measurements:
        return ["No fingerprint measurements available."]
    return table(
        ("Experiment", "Split", "Parameter fraction", "Fingerprint fraction", "Temporal fraction",
         "Fingerprint index", "Group purity (k=20)"),
        measurements,
    )


def seed_summary(rows, metric):
    values = defaultdict(list)
    for row in rows:
        value = row.get(metric)
        if value is not None:
            values[row["seed"]].append(value)
    by_seed = [mean(replicates) for replicates in values.values()]
    if len(by_seed) < 2:
        return display(by_seed[0]) + " (n=1)" if by_seed else "—"
    return f"{mean(by_seed):.4g} ± {stdev(by_seed):.4g} (n={len(by_seed)})"


def write_markdown(path, rows):
    full = [row for row in rows if row["method"] == "full" and row["variant"] != "smoke"]
    seed_groups = defaultdict(list)
    for row in rows:
        if row["seed"] is not None and row["variant"] != "smoke":
            seed_groups[row["method"], row["lambda"]].append(row)
    multi = [group for group in seed_groups.values() if len({row["seed"] for row in group}) > 1]
    reference_seed = 42 if any(row["seed"] == 42 for row in full) else min(
        (row["seed"] for row in full if row["seed"] is not None), default=None)
    sweep = sorted((row for row in full if row["seed"] == reference_seed),
                   key=lambda row: row["lambda"] if row["lambda"] is not None else float("inf"))
    ladder = [row for method in ABLATIONS for row in rows
              if row["method"] == method and row["variant"] != "smoke"
              and (method != "full" or row["lambda"] == 1 and row["seed"] == reference_seed)]
    baselines = [row for method in BASELINES for row in rows if row["method"] == method]
    seeds = [row for group in multi for row in group]
    groups = {"Main λ sweep": sweep, "Ablation ladder": ladder, "Baselines": baselines, "Seeds": seeds}
    other = [row for row in rows if all(row not in group for group in groups.values())]
    if other:
        groups["Other runs"] = other

    lines = ["# V2.1 evaluation", "",
             "Selection MSE is the mean of the in-training Ridge and kNN validation MSEs. "
             "Raw columns use the development export's train/validation probe report. "
             "Official columns use the course scorer's validation text when available.",
             "",
             "The selected checkpoint's panel supplies geometry when available. "
             "Panel paths show the sampling source. CSV contains probe components, signed traces and confidence "
             "intervals, lag nulls, and compute details.", "",
             "[Selection MSE](selection_mse.png) · [Composition fractions](composition_fractions.png) · "
             "[Lag above null](tau_minus_null.png) · [Complete CSV](results.csv)", ""]
    for title, group in groups.items():
        lines.extend((f"## {title}", ""))
        lines.extend(run_table(group) if group else ["No matching runs."])
        lines.append("")
        if title == "Seeds" and multi:
            lines.extend(("Mean ± sample standard deviation over seeds. Hardware replicates of the same seed "
                          "are averaged first. Each metric shows its available seed count.", ""))
            metrics = ("selection_mse", "ridge_mean", "knn_mean", "official_ridge_mean", "official_knn_mean",
                       "raw_ridge_mean", "raw_knn_mean")
            lines.extend(table(
                ("Method", "λ", "Selection MSE", "Ridge", "kNN", "Official Ridge", "Official kNN", "Raw Ridge", "Raw kNN"),
                ((group[0]["method"], group[0]["lambda"], *(seed_summary(group, metric) for metric in metrics))
                 for group in multi),
            ))
            lines.append("")
    lines.extend(("## Trajectory fingerprint", "",
                  "Fractions and neighborhoods use features standardized with training statistics. "
                  "Train neighborhoods exclude the query's trajectory. Validation neighbors come from train.", ""))
    lines.extend(fingerprint_table(rows))
    lines.append("")
    path.write_text("\n".join(lines))


def finish_series_axis(ax, ylabel):
    ax.set(xlabel="Update", ylabel=ylabel)
    ax.grid(alpha=0.25)
    if ax.lines:
        ax.legend(fontsize=7, ncol=2)
    else:
        ax.text(0.5, 0.5, "No measurements available", ha="center", transform=ax.transAxes)


def make_figures(out, runs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save_figure(fig, path):
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for row, validations, _ in runs:
        points = [(update, doc["selection_mse"]) for update, doc in sorted(validations.items())
                  if doc.get("selection_mse") is not None]
        if points:
            ax.plot(*zip(*points), marker="o", markersize=3, label=row["exp"])
    finish_series_axis(ax, "Selection MSE")
    save_figure(fig, out / "selection_mse.png")

    fig, axes = plt.subplots(len(SOURCES), 1, figsize=(8, 8), sharex=True, layout="constrained")
    for source, ax in zip(SOURCES, axes):
        for row, _, panels in runs:
            points = [(update, doc.get("composition", {}).get("fractions", {}).get(source))
                      for update, doc in sorted(panels.items())]
            if any(value is not None for _, value in points):
                x, y = zip(*points)
                ax.plot(x, [float("nan") if value is None else value for value in y],
                        marker="o", markersize=3, label=row["exp"])
        finish_series_axis(ax, f"{source} fraction")
    save_figure(fig, out / "composition_fractions.png")

    rows = sorted((row for row, _, _ in runs if any(row.get(f"tau{h}_minus_null") is not None for h in HORIZONS)),
                  key=lambda row: (row["method"], row["exp"]))
    fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(rows) + 1.4)), layout="constrained")
    for offset, horizon in zip((-0.2, 0, 0.2), HORIZONS):
        points = [(index + offset, row[f"tau{horizon}_minus_null"])
                  for index, row in enumerate(rows) if row.get(f"tau{horizon}_minus_null") is not None]
        if points:
            y, x = zip(*points)
            ax.scatter(x, y, label=f"h = {horizon}")
    ax.axvline(0, color="0.55", linewidth=1)
    ax.set(xlabel="τ − shuffled null", yticks=range(len(rows)),
           yticklabels=[f"{row['method']} · {row['exp']} (J={display(row['panel_pairs'])})" for row in rows])
    ax.invert_yaxis()
    if rows:
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No lag measurements available", ha="center", transform=ax.transAxes)
    save_figure(fig, out / "tau_minus_null.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="Trusted V2.1 run directories")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for path in args.runs:
        if not path.is_dir():
            parser.error(f"Run directory does not exist: {path}")
    runs = [read_run(path) for path in dict.fromkeys(path.resolve() for path in args.runs)]
    rows = [row for row, _, _ in runs]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    write_markdown(args.out / "results.md", rows)
    try:
        make_figures(args.out, runs)
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        parser.exit(1, f"Tables written to {args.out}. Matplotlib 3.6 or newer is required for the PNG figures.\n")
    print(f"Reported {len(rows)} runs in {args.out}")


if __name__ == "__main__":
    main()
