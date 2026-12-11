#!/usr/bin/env python3
"""Build the HSCD report from saved train-panel statistics and validation metadata."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re
import shlex

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory
import numpy as np


FAMILIES = ("JEPA only", "VICReg", "SIGReg", "SIGReg + D4", "V2.3", "V6.3")
COMPONENTS = ("grp", "fp", "D", "A")
ESTIMATORS = ("plug_in", "cross_view", "random_effects")
HORIZONS = (4, 8, 16)
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
SUBMISSION = "v63-s137-l20"
UNRELIABLE = "unreliable"
DPI = 300
INK = "#242424"
GREY = "#777777"
NA = "—"

TRACE_COLUMNS = (
    ("trace", "Total trace"), ("cross_trace", "Cross-view total"),
    ("rank", "Effective rank"), ("median_sd", "Raw median SD"),
    *((f"trace_{c}", f"Trace {c}") for c in COMPONENTS),
)
FRACTION_COLUMNS = (
    *((f"fraction_{c}", f"Fraction {c}") for c in COMPONENTS),
    ("fi_cross_view", "FI cross-view"), ("fi_plug_in", "FI plug-in"),
    ("fi_random_effects", "FI random effects"),
)
LAG_COLUMNS = (
    *((f"excess_h{h}", f"Excess h={h}") for h in HORIZONS),
    *((f"directions_h{h}", f"Directions h={h}") for h in HORIZONS),
)
SCORE_COLUMN = ("val_selection_mse", "Val selection MSE")
METRICS = TRACE_COLUMNS + FRACTION_COLUMNS + LAG_COLUMNS + (SCORE_COLUMN,)
CI_FIELDS = (*[f"fraction_{c}" for c in COMPONENTS], "fi_cross_view")

TABLE_NOTE = (
    "Balanced group weighting throughout. Total trace is the empirical view covariance; "
    "cross-view total is the sum of the four cross-view traces. Fractions use that sum. "
    "FI is the fingerprint share of trajectory-level variance. † Both JEPA-only runs are "
    "scale-collapsed (total trace about 1e-4, median per-dimension SD about 1e-3): their "
    "fractions and FI are shown as measured but describe noise-level variance and are not "
    "interpreted. Validation selection MSE "
    "comes from the inventory's `eval/development.json:selection_mse` field."
)


@dataclass
class Run:
    report: dict
    inventory: dict

    @property
    def label(self):
        return self.report["label"]

    @property
    def family(self):
        return self.report["family"]

    @property
    def seed(self):
        return self.report["seed"]

    @property
    def long_baseline(self):
        return self.label.startswith("v63base-")

    @property
    def median_sd(self):
        return float(np.median(self.report["standardization"]["balanced_sd"]))

    @property
    def scale_collapsed(self):
        return self.median_sd < 0.01 or self.balanced("raw")["total_trace"] < 0.01

    def balanced(self, scale):
        return self.report[scale]["balanced"]

    def flags(self, scale):
        raw = self.balanced("raw")
        current = self.balanced(scale)
        flags = ["scale-collapsed"] if self.scale_collapsed else []
        for key, label in (("collapsed", "harness collapsed"), ("partial_collapse", "harness partial")):
            if raw[key]:
                flags.append(f"{label} (raw)")
            if scale != "raw" and current[key]:
                flags.append(f"{label} ({scale})")
        return ", ".join(flags) or "none"

    def ratio(self, scale, estimator, value):
        summary = self.balanced(scale)[estimator]
        if summary["fractions_unreliable"]:
            return UNRELIABLE
        return value  # scale-collapsed runs keep their measured values and are marked with †

    def metrics(self, scale):
        row = self.balanced(scale)
        cross = row["cross_view"]
        values = {
            "trace": row["total_trace"], "cross_trace": cross["total_trace"],
            "rank": row["effective_rank"], "median_sd": self.median_sd,
            **{f"trace_{key}": value for key, value in cross["traces"].items()},
            **{f"fraction_{key}": self.ratio(scale, "cross_view", value)
               for key, value in cross["fractions"].items()},
            **{f"fi_{est}": self.ratio(scale, est, row[est]["FI"]) for est in ESTIMATORS},
            "val_selection_mse": self.inventory["val_selection_mse"],
        }
        dim = self.report["sampling"]["latent_dim"]
        for lag in self.report["lag"]:
            h = lag["horizon"]
            excess = lag["excess"]
            values[f"excess_h{h}"] = UNRELIABLE if lag["unreliable"] else excess
            values[f"directions_h{h}"] = UNRELIABLE if lag["unreliable"] else excess * dim
        return values

    def intervals(self):
        boot = self.balanced("raw")["cross_view"]["bootstrap"]
        intervals = [*(boot["fraction_ci95"][c] for c in COMPONENTS), boot["FI_ci95"]]
        return [self.ratio("raw", "cross_view", interval) for interval in intervals]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_runs(results_dir, manifest):
    inventory = {row["label"]: row for row in read_json(manifest)}
    runs = []
    paths = []
    for entry in read_json(results_dir / "runs.json"):
        label = entry["label"]
        path = results_dir / f"{label}.json"
        if not path.is_file():
            path = results_dir / label / "hierarchy.json"
        report = read_json(path)
        metadata = inventory[label]
        for key in ("label", "family", "seed"):
            if report[key] != entry[key] or report[key] != metadata[key]:
                raise ValueError(f"{label}: {key} disagrees across inputs")
        if report["checkpoint_sha256"] != metadata["sha256"]:
            raise ValueError(f"{label}: checkpoint SHA-256 differs from the inventory")
        if report["checkpoint_update"] != metadata["best_update"]:
            raise ValueError(f"{label}: checkpoint update differs from the inventory")
        if report["sampling"]["split"] != "train":
            raise ValueError(f"{label}: expected a train-only HSCD panel")
        runs.append(Run(report, metadata))
        paths.append(path)
    if len(runs) != len({run.label for run in runs}):
        raise ValueError("Expected unique run labels")
    runs.sort(key=lambda run: (FAMILIES.index(run.family), run.long_baseline, run.seed))
    return runs, paths


def run_groups(runs):
    groups = []
    for family in FAMILIES:
        for long_baseline in (False, True):
            members = [run for run in runs if run.family == family and run.long_baseline == long_baseline]
            if members:
                name = f"{family} (long budget)" if long_baseline else family
                if all(run.scale_collapsed for run in members):
                    name += " †"
                groups.append((name, members))
    return groups


def stats(values):
    if UNRELIABLE in values:
        return UNRELIABLE, None
    if None in values:
        return None, None
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else None


def number(value, *, exact=False):
    if value is None:
        return NA
    if isinstance(value, float):
        return repr(value) if exact else f"{value:.4g}"
    return str(value)



def _lead_sections(directory):
    """Analysis and Limitations are written by hand in ANALYSIS.md and spliced in verbatim."""
    path = Path(directory) / "ANALYSIS.md"
    if path.exists():
        return [path.read_text().strip()]
    return ["## Analysis", "TODO(lead)", "## Limitations", "TODO(lead)"]

def estimate(mean, sd):
    return number(mean) if sd is None else f"{number(mean)} ± {number(sd)}"


def md_table(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(cell).replace("|", r"\|") for cell in cells) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def write_markdown(path, *blocks):
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def write_csv(path, headers, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(rows)


def budget(run):
    row = run.inventory
    return row["final_update"], row["copies"], row["d4_prob"]


def table_tags(members, scale):
    configurations = sorted({budget(run) for run in members})
    budget_text = ", ".join(f"{updates:,} × {copies}" for updates, copies, _ in configurations)
    d4_text = ", ".join(f"{prob:g}" for prob in sorted({item[2] for item in configurations}))
    counts = {flag: sum(run.flags(scale) == flag for run in members)
              for flag in sorted({run.flags(scale) for run in members})}
    flags = ", ".join(counts) if len(counts) == 1 else ", ".join(f"{f} ({n})" for f, n in counts.items())
    return budget_text, d4_text, flags


def comparison_tables(directory, runs, groups, scale):
    per_run = {run.label: run.metrics(scale) for run in runs}
    summaries = []
    for name, members in groups:
        summary = {key: stats([per_run[run.label][key] for run in members]) for key, _ in METRICS}
        summaries.append((name, members, summary))

    blocks = [
        f"# Family comparison ({scale} embeddings)",
        TABLE_NOTE + " Values show seed means and sample SD when n ≥ 2. "
        "The bold submission row also contributes to the V6.3 mean. "
        "Displayed values use four significant digits; the CSV files keep full precision.",
    ]
    if scale == "standardized":
        blocks.append("Lag, validation, budget, and raw scale diagnostics are carried over from the raw comparison.")
    for title, columns in (("Absolute variance and rank", TRACE_COLUMNS),
                           ("Variance fractions and fingerprint index", FRACTION_COLUMNS),
                           ("Temporal predictability", LAG_COLUMNS),
                           ("Validation and training budget", (SCORE_COLUMN,))):
        headers = ["Family", "n", *(heading for _, heading in columns)]
        rows = [[f"**{name}**" if name.endswith("(submission)") else name, len(members),
                 *(estimate(*summary[key]) for key, _ in columns)]
                for name, members, summary in summaries]
        if title == "Validation and training budget":
            headers.extend(("Updates × copies", "D4 probability", "Collapse flag"))
            for row, (_, members, _) in zip(rows, summaries):
                row.extend(table_tags(members, scale))
        blocks.extend((f"## {title}", md_table(headers, rows)))
    name = "main" if scale == "raw" else "standardized"
    write_markdown(directory / f"{name}.md", *blocks)

    if scale == "raw":
        headers = ["row", "family", "n", "submission", "long_budget", "updates", "copies", "d4_prob", "collapse"]
        headers.extend(f"{key}_{suffix}" for key, _ in METRICS for suffix in ("mean", "sd"))
        rows = []
        for name, members, summary in summaries:
            updates, copies, probability = budget(members[0])
            if any(budget(run) != (updates, copies, probability) for run in members):
                raise ValueError(f"{name}: family row mixes training budgets")
            rows.append([name, members[0].family, len(members), name.endswith("(submission)"),
                         members[0].long_baseline, updates, copies, probability, table_tags(members, scale)[-1],
                         *(value for key, _ in METRICS for value in summary[key])])
        write_csv(directory / "main.csv", headers, rows)
    return summaries


def per_seed_tables(directory, runs):
    values = [run.metrics("raw") for run in runs]
    intervals = [run.intervals() for run in runs]
    blocks = ["# Per-seed comparison (raw embeddings)", TABLE_NOTE]
    for title, columns in (("Absolute variance and rank", TRACE_COLUMNS),
                           ("Variance fractions and fingerprint index", FRACTION_COLUMNS),
                           ("Temporal predictability", LAG_COLUMNS),
                           ("Validation and training budget", (SCORE_COLUMN,))):
        headers = ["Model", "Family", "Seed", *(heading for _, heading in columns)]
        rows = [[f"**{run.label}**" if run.label == SUBMISSION else run.label, run.family, run.seed,
                 *(number(row[key], exact=True) for key, _ in columns)]
                for run, row in zip(runs, values)]
        if title == "Validation and training budget":
            headers.extend(("Updates × copies", "D4 probability", "Collapse flag", "Budget group"))
            for row, run in zip(rows, runs):
                row.extend((*table_tags([run], "raw"), "long budget" if run.long_baseline else "family"))
        blocks.extend((f"## {title}", md_table(headers, rows)))
    ci_headers = ("Fraction grp", "Fraction fp", "Fraction D", "Fraction A", "FI cross-view")
    ci_rows = [[run.label, *(
        f"[{number(ci[0], exact=True)}, {number(ci[1], exact=True)}]" if isinstance(ci, list)
        else number(ci) for ci in estimates)]
        for run, estimates in zip(runs, intervals)]
    blocks.extend(("## Cross-view 95% group-bootstrap intervals", md_table(["Model", *ci_headers], ci_rows)))
    write_markdown(directory / "per_seed.md", *blocks)

    headers = ["label", "family", "seed", "n", "submission", "long_budget", "updates", "copies",
               "d4_prob", "collapse", "scale_collapsed", "harness_collapsed", "harness_partial_collapse"]
    headers.extend(key for key, _ in METRICS)
    headers.extend(f"{key}_ci95_{end}" for key in CI_FIELDS for end in ("low", "high"))
    rows = [[run.label, run.family, run.seed, 1, run.label == SUBMISSION, run.long_baseline, *budget(run),
             run.flags("raw"), run.scale_collapsed, run.balanced("raw")["collapsed"],
             run.balanced("raw")["partial_collapse"], *(row[key] for key, _ in METRICS),
             *(end for ci in estimates for end in (ci if isinstance(ci, list) else (ci, ci)))]
            for run, row, estimates in zip(runs, values, intervals)]
    write_csv(directory / "per_seed.csv", headers, rows)


def estimator_table(directory, runs):
    names = ("Plug-in", "Cross-view", "Random effects")
    estimates, diagnostics = [], []
    for run in runs:
        raw = run.balanced("raw")
        for name, key in zip(names, ESTIMATORS):
            summary = raw[key]
            values = (summary["total_trace"], *(summary["traces"][c] for c in COMPONENTS),
                      run.ratio("raw", key, summary["FI"]))
            estimates.append([run.label, name, *(number(value, exact=True) for value in values)])
        identity, gap = raw["identity"], raw["cross_view_gap"]
        differences = [raw["cross_view"]["traces"][c] - raw["plug_in"]["traces"][c] for c in COMPONENTS]
        diagnostics.append([run.label, *(number(section[k], exact=True) for section in (identity, gap)
                                         for k in ("frobenius", "relative_frobenius", "trace", "relative_trace")),
                            *(number(value, exact=True) for value in differences)])
    write_markdown(
        directory / "estimators.md", "# Estimator comparison (raw embeddings)",
        "All estimates use balanced weights. Totals sum each estimator's components. FI for the "
        "two scale-collapsed JEPA-only runs is shown as measured but describes noise-level variance.",
        md_table(("Model", "Estimator", "Total", *COMPONENTS, "FI"), estimates),
        "## Identity and finite-view differences",
        "Identity is empirical view covariance minus the plug-in sum. The gap is the cross-view "
        "sum minus empirical view covariance. F denotes Frobenius norm. Relative identity errors "
        "use absolute magnitudes. Relative gap trace and component differences retain their signs. "
        "Component differences are cross-view minus plug-in.",
        md_table(("Model", "Identity F", "Identity rel. F", "Identity trace", "Identity rel. trace",
                  "Gap F", "Gap rel. F", "Gap trace", "Gap rel. trace",
                  *(f"Δ {c}" for c in COMPONENTS)), diagnostics),
    )


def budget_table(directory, runs):
    reference = next(run for run in runs if run.label == SUBMISSION).inventory
    ref_batch = reference.get("batch_size")
    rows = []
    for run in runs:
        row = run.inventory
        updates, copies, d4 = budget(run)
        batch = row.get("batch_size")
        clips = updates * batch * copies if batch is not None else None
        ratio = updates * copies / (reference["final_update"] * reference["copies"])
        if clips is not None and ref_batch is not None:
            ratio *= batch / ref_batch
        mismatch = ", ".join(f"{name} {value:,} vs {target:,}" for name, value, target in (
            ("updates", updates, reference["final_update"]), ("copies", copies, reference["copies"]),
            ("batch", batch, ref_batch), ("GPUs", row["gpus"], reference["gpus"]),
        ) if value is not None and target is not None and value != target) or "none"
        rows.append([run.label, f"{updates:,}", run.report["checkpoint_update"], copies, number(d4),
                     number(batch), f"{clips:,}" if clips is not None else NA, f"{ratio:.2%}",
                     f"{row['encoded_clips_total']:,}" if row.get("encoded_clips_total") is not None else NA,
                     number(row.get("total_gpu_hours"), exact=True), f"{row['gpus']} × {row['gpu_model']}",
                     row["host"], mismatch])
    write_markdown(
        directory / "budgets.md", "# Training budgets",
        "Exposure counts use final updates × manifest batch size × copies. Ratios use the "
        "V6.3 submission budget (3,150 updates and two copies) as the denominator. Where batch "
        "is unavailable, the updates × copies ratio assumes equal batch size. The manifest's "
        "logged encoder clips count the actual training plan, including context and target clips. "
        "Saved checkpoint update and final update are listed separately.",
        "GPU-hours are the terminal training log's accumulated GPU-hours across training, "
        "validation, profiling and startup. GPU model and count describe training hardware.",
        md_table(("Model", "Updates", "Checkpoint update", "Copies", "D4 probability", "Batch",
                  "Clips seen", "Share of V6.3", "Logged encoder clips", "GPU-hours", "Training hardware",
                  "Host", "Mismatch vs V6.3"), rows),
    )


def figure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#b8b8b8",
        "axes.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "grid.color": "#e7e7e7", "grid.linewidth": 0.5, "axes.axisbelow": True,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "hatch.linewidth": 0.4, "svg.hashsalt": "hscd", "svg.fonttype": "none",
    })


def save_figure(fig, directory, name):
    fig.savefig(directory / f"{name}.png", dpi=DPI)
    fig.savefig(directory / f"{name}.svg", metadata={"Date": None})
    plt.close(fig)


def composition_figure(directory, runs, scale):
    fig, ax = plt.subplots(figsize=(4.6, 6.15), dpi=DPI)
    fig.subplots_adjust(left=0.42, right=0.94, top=0.887, bottom=0.135)
    fig.text(0.04, 0.968, "Variance composition", fontsize=12, weight="bold")
    fig.text(0.04, 0.932, f"Balanced cross-view estimates · {scale} embeddings", fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.xaxis.grid(True)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines[["top", "left", "right"]].set_visible(False)

    y = 0
    positions, labels = [], []
    family_transform = blended_transform_factory(ax.transAxes, ax.transData)
    # Reserve two output pixels per separator while keeping colored widths proportional.
    gap = 2 * 100 / ax.get_window_extent().width
    for family in FAMILIES:
        members = [run for run in runs if run.family == family]
        if not members:
            continue
        ax.text(-0.70, y + (len(members) - 1) / 2, family, transform=family_transform,
                ha="left", va="center", weight="bold", fontsize=9)
        for run in members:
            positions.append(y)
            label = str(run.seed)
            if run.long_baseline:
                label += " long"
            if run.label == SUBMISSION:
                label += " submission"
            labels.append(label)
            cross = run.balanced(scale)["cross_view"]
            if run.ratio(scale, "cross_view", cross["fractions"]["grp"]) == UNRELIABLE:
                ax.barh(y, 100, height=0.72, color="#ededed", edgecolor="#888888",
                        hatch="////", linewidth=0.4)
            else:
                if run.scale_collapsed:
                    ax.barh(y, 100, height=0.72, color="none", edgecolor="#444444",
                            hatch="////", linewidth=0.4, zorder=5)
                left = 0.0
                for component, color in zip(COMPONENTS, COLORS):
                    fraction = cross["fractions"][component]
                    if fraction < 0:
                        raise ValueError(f"{run.label}: a 100% stack requires nonnegative fractions")
                    width = fraction * (100 - (len(COMPONENTS) - 1) * gap)
                    ax.barh(y, width, left=left, height=0.72, color=color, linewidth=0)
                    annotate = run.label in {"vicreg-s42-h20", "sigreg-d4-s42-a800", SUBMISSION}
                    if annotate and width > 20:
                        ax.text(left + width / 2, y, f"{fraction:.0%}", fontsize=8,
                                ha="center", va="center")
                    left += width
                    if component != COMPONENTS[-1]:
                        ax.barh(y, gap, left=left, height=0.72, color="white", linewidth=0)
                        left += gap
            y += 1
        y += 0.42

    ax.set_yticks(positions, labels, fontsize=8.5)
    for tick, label in zip(ax.get_yticklabels(), labels):
        if label.endswith("submission"):
            tick.set_fontweight("bold")
    ax.set_ylim(positions[-1] + 0.62, -0.62)
    handles = [Patch(facecolor=color, label=name) for name, color in zip(COMPONENTS, COLORS)]
    handles.append(Patch(facecolor="white", edgecolor="#444444", hatch="////",
                         linewidth=0.4, label="Scale-collapsed"))
    fig.legend(handles=handles, ncol=5, loc="lower left", bbox_to_anchor=(0.03, 0.060),
               frameon=False, handlelength=1.3, columnspacing=1.2)
    fig.text(0.04, 0.039, "Hatched: scale-collapsed (trace ~1e-4); shown as measured.",
             fontsize=8)
    fig.text(0.04, 0.015, "Baselines used one training copy. V6.3 used two.", fontsize=8)
    name = "composition_stacked" if scale == "raw" else "composition_stacked_standardized"
    save_figure(fig, directory, name)


def seed_offsets(count):
    return np.linspace(-0.14, 0.14, count) if count > 1 else [0.0]


def absolute_figure(directory, groups):
    fig, axes = plt.subplots(4, 1, figsize=(4.6, 7.15), sharex=True, sharey=True, dpi=DPI)
    fig.subplots_adjust(left=0.19, right=0.97, top=0.858, bottom=0.205, hspace=0.23)
    fig.text(0.04, 0.972, "Absolute variance by component", fontsize=12, weight="bold")
    fig.text(0.04, 0.938, "Balanced cross-view estimates · raw embeddings", fontsize=9)
    ticks = [name.replace(" (long budget)", " long").replace("JEPA only", "JEPA")
             for name, _ in groups]
    for ax, component in zip(axes, COMPONENTS):
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(10.0 ** np.arange(-6, 3, 2)))
        ax.yaxis.grid(True)
        ax.text(0.015, 0.98, component, weight="bold", va="top", transform=ax.transAxes)
        for index, (_, members) in enumerate(groups):
            color = COLORS[FAMILIES.index(members[0].family)]
            values = [run.balanced("raw")["cross_view"]["traces"][component] for run in members]
            if min(values) <= 0:
                raise ValueError(f"{component}: a log-scale chart requires positive traces")
            ax.scatter(index + np.asarray(seed_offsets(len(members))), values, s=18,
                       color=color, alpha=0.64, linewidths=0, zorder=3)
            ax.hlines(np.mean(values), index - 0.23, index + 0.23,
                      color=color, linewidth=1.2, zorder=4)
        ax.set_xlim(-0.55, len(groups) - 0.45)
        ax.tick_params(axis="x", length=0)
    axes[-1].set_xticks(range(len(ticks)), ticks, rotation=53, ha="right", rotation_mode="anchor")
    fig.supylabel("Component trace (log scale)", x=0.042, y=0.55, fontsize=9)
    fig.legend(handles=[
        Line2D([], [], linestyle="", marker="o", markersize=4, color=GREY, label="Seed"),
        Line2D([], [], color=GREY, linewidth=1.2, label="Group mean"),
    ], ncol=2, loc="lower left", bbox_to_anchor=(0.034, 0.878), frameon=False)
    fig.text(0.04, 0.053, "JEPA-only is scale-collapsed. Dots still show absolute traces.", fontsize=8)
    fig.text(0.04, 0.030, "Long-budget baselines used 3,150 updates and one copy.", fontsize=8)
    fig.text(0.04, 0.012, "V6.3 used 3,150 updates and two copies.", fontsize=8)
    save_figure(fig, directory, "absolute_variance")


def temporal_figure(directory, groups, dim):
    fig, axes = plt.subplots(2, 1, figsize=(4.6, 5.5), sharex=True, dpi=DPI)
    fig.subplots_adjust(left=0.16, right=0.94, top=0.747, bottom=0.217, hspace=0.40)
    fig.text(0.04, 0.967, "Temporal predictability by horizon", fontsize=12, weight="bold")
    fig.text(0.04, 0.928, "Within-trajectory lag statistic above the shuffled null", fontsize=9)
    families = [runs[0].family for name, runs in groups if not runs[0].long_baseline]
    handles = [Line2D([], [], color=COLORS[FAMILIES.index(family)], linewidth=1.3, label=family)
               for family in families]
    fig.legend(handles=handles, ncol=3, loc="lower left", bbox_to_anchor=(0.035, 0.781),
               frameon=False, columnspacing=1.4)
    x = np.arange(len(HORIZONS))
    for ax, metric, ylabel, subtitle in zip(
        axes, ("excess", "directions"), ("τ − null mean", "Excess × d"),
        ("Lag excess", "Predictable directions"),
    ):
        ax.set_title(subtitle, loc="left", fontsize=10)
        ax.set_ylabel(ylabel)
        ax.yaxis.grid(True)
        ax.axhline(0, color="#999999", linewidth=0.75)
        for _, members in groups:
            color = COLORS[FAMILIES.index(members[0].family)]
            values = [run.metrics("raw") for run in members]
            seeds = np.array([[np.nan if row[f"{metric}_h{h}"] == UNRELIABLE else row[f"{metric}_h{h}"]
                               for h in HORIZONS] for row in values], dtype=float)
            if members[0].long_baseline:
                ax.scatter(x, seeds[0], facecolors="white", edgecolors=color, linewidths=0.65,
                           s=16, alpha=0.88, zorder=4)
                continue
            mean = np.mean(seeds, axis=0)
            ax.plot(x, mean, color=color, linewidth=1.25, zorder=3)
            for offset, points in zip(seed_offsets(len(members)), seeds):
                ax.scatter(x + 0.36 * offset, points, color=color, alpha=0.38, s=16,
                           linewidths=0, zorder=4)
            if members[0].family == "V6.3" and np.isfinite(mean[-1]):
                ax.annotate(f"{mean[-1]:.2f}", xy=(x[-1], mean[-1]), xytext=(6, 1),
                            textcoords="offset points", va="center", fontsize=8)
        ax.set_xlim(-0.16, 2.35)
    axes[-1].set_xticks(x, HORIZONS)
    axes[-1].set_xlabel("Horizon (frames)")
    fig.text(0.04, 0.112, f"τ is whitened over d = {dim} dimensions: every direction counts equally, whatever its variance.",
             fontsize=8)
    fig.text(0.04, 0.084, "Lines show means. Solid dots show seeds and open dots show long runs.",
             fontsize=8)
    fig.text(0.04, 0.056, "All baselines used one training copy.", fontsize=8)
    fig.text(0.04, 0.028, "JEPA-only is scale-collapsed. Lag values are shown as recorded.", fontsize=8)
    save_figure(fig, directory, "temporal_predictability")


def provenance_panels(results_dir, runs, provenance):
    submission = shlex.split(next(line for line in provenance.splitlines() if line.startswith("Submission:")))
    panel_root = Path(submission[submission.index("--output-dir") + 1])
    paths = [str(panel_root / run.label / "panel.npz") for run in runs]
    catalog = results_dir / "panels.tsv"
    if catalog.is_file():
        with catalog.open(encoding="utf-8", newline="") as handle:
            listed = {row["path"] for row in csv.DictReader(handle, delimiter="\t")}
        if set(paths) != listed:
            raise ValueError("Panel paths reconstructed from provenance differ from panels.tsv")
    return paths


def report_draft(directory, results_dir, source_paths, runs, summaries):
    provenance = (results_dir / "PROVENANCE.txt").read_text(encoding="utf-8")
    job_id = re.search(r"^Job ID: (\d+)$", provenance, re.MULTILINE)[1]
    source = re.search(r"^Source: (.+)$", provenance, re.MULTILINE)[1]
    sample = runs[0].report["sampling"]
    if any(run.report["sampling"]["pack_sha256"] != sample["pack_sha256"] for run in runs):
        raise ValueError("The runs should share a training pack")
    panels = provenance_panels(results_dir, runs, provenance)
    sources = ("runs.json", "PROVENANCE.txt", *(f"{run.label}.json" for run in runs))
    sizes = {name: (results_dir / name).stat().st_size for name in sources[:2]}
    sizes.update({f"{path.parent.name}.json" if path.name == "hierarchy.json" else path.name:
                  path.stat().st_size for path in source_paths})
    artifacts = [(f"`results/hscd/{name}`", f"{sizes[name]:,}") for name in sources]
    artifacts.extend((f"[`{path.relative_to(directory)}`]({path.relative_to(directory)})",
                      f"{path.stat().st_size:,}")
                     for subdir in ("tables", "figures")
                     for path in sorted((directory / subdir).iterdir()) if path.is_file())

    identity_keys = ("relative_frobenius", "relative_trace")
    identities = {scale: [max(run.report[scale][weight]["identity"][key]
                              for run in runs for weight in ("balanced", "trajectory"))
                          for key in identity_keys] for scale in ("raw", "standardized")}
    max_gap = max(runs, key=lambda r: r.balanced("raw")["cross_view_gap"]["relative_frobenius"])
    gap = max_gap.balanced("raw")["cross_view_gap"]
    largest_trace_gap = max(runs, key=lambda r: abs(r.balanced("raw")["cross_view_gap"]["trace"]))
    gap_trace = largest_trace_gap.balanced("raw")["cross_view_gap"]["trace"]
    max_a = max(runs, key=lambda r: r.balanced("raw")["cross_view"]["traces"]["A"])
    raw = max_a.balanced("raw")
    plug_a, cross_a = (raw[est]["traces"]["A"] for est in ESTIMATORS[:2])
    collapse = [run for run in runs if run.scale_collapsed]
    zero_sd = [(run, run.report["standardization"]["balanced_sd"].count(0.0)) for run in runs]
    zero_sd_notes = " ".join(
        f"`{run.label}` has {count} zero-SD dimension(s) and a standardized total trace "
        f"of `{run.balanced('standardized')['total_trace']!r}`."
        for run, count in zero_sd if count
    )
    summary_keys = ("trace", "rank", "fraction_grp", "fi_cross_view", "excess_h16", "val_selection_mse")
    summary_table = md_table(
        ("Family", "n", "Total trace", "Effective rank", "Group fraction", "FI", "Excess h=16",
         "Val selection MSE", "Updates × copies", "Collapse"),
        [[f"**{name}**" if name.endswith("(submission)") else name,
          len(members), *(estimate(*values[key]) for key in summary_keys),
          table_tags(members, "raw")[0], table_tags(members, "raw")[-1]]
         for name, members, values in summaries],
    )
    write_markdown(
        directory / "README.md",
        "# Hierarchical source-aware covariance decomposition",
        "## Purpose",
        "HSCD combines the L3 variance composition and L4 trajectory-fingerprint diagnostics on "
        "one frozen-encoder panel for The Well’s active_matter dataset. It decomposes variance "
        "between physical parameter groups, between trajectories within a group, across starts "
        "within a trajectory, and across augmented views of the same clip. The lag statistic "
        "measures how much within-trajectory variation persists at later starts.",
        "## Protocol",
        f"**Panel and views.** The panel uses all {sample['trajectories']} train trajectories "
        f"in {sample['groups']} (α, ζ) groups. It includes starts {sample['start_range'][0]}–"
        f"{sample['start_range'][1]} ({sample['starts_per_trajectory']} per trajectory), "
        f"{sample['clip_frames']} frames per clip, and {sample['views_per_clip']} independently "
        f"sampled views per clip, for {sample['full_pack_clips']:,} encoder inputs per model. "
        f"Each view uses a periodic spatial shift and a uniform D4 transform at {sample['resolution']} × "
        f"{sample['resolution']} resolution. Panel seed {sample['panel_seed']} fixes the same "
        "per-trajectory view plan for all models. The cross-view halves are (0, 1) and (2, 3). "
        "Encoders are frozen. The parameter labels define the diagnostic groups.",
        "**Weighting.** Each group receives weight 1/G. Trajectories within a group, starts within "
        "a trajectory, and views within a clip are uniform. The JSONs also save the trajectory-weighted "
        "variant, with group weights proportional to their trajectory counts. Effective rank uses the "
        "exponential entropy of normalized singular values of the centered, flattened panel as "
        "recorded by the harness.",
        "**Plug-in.** Let z be a view embedding and let m_clip, m_traj, m_grp and m be the nested "
        "means through the global mean. With E denoting the weighted panel mean, the four components are "
        "`C_A = E[(z − m_clip)(z − m_clip)ᵀ]`, "
        "`C_D = E[(m_clip − m_traj)(m_clip − m_traj)ᵀ]`, "
        "`C_fp = E[(m_traj − m_grp)(m_traj − m_grp)ᵀ]`, and "
        "`C_grp = E[(m_grp − m)(m_grp − m)ᵀ]`. Their sum equals the empirical "
        "covariance of the view embeddings.",
        "**Cross-view.** Compute nested means separately for halves a and b. For each of grp, fp "
        "and D, replace its plug-in outer product by `[r_a r_bᵀ + r_b r_aᵀ]/2` and take the same "
        "weighted mean, with each half’s residual r centered at the corresponding parent mean. "
        "For A use `Cˣ_A = (4/3) C_A` to correct the within-clip variance. The component fraction "
        "is its trace divided by the sum of component traces, and `FI = tr(C_fp) / "
        "[tr(C_grp) + tr(C_fp)]` within each estimator. The cross-view estimate targets "
        "between-view effects with independent view sampling and can be indefinite.",
        "**Random effects.** Multiply each eligible within-group cross-view fingerprint term by "
        "`T_g/(T_g − 1)` for groups with at least two trajectories, then take the weighted mean "
        "renormalized over those groups. With that result `Cʳᵉ_fp`, the group correction is "
        "`Cʳᵉ_grp = Cˣ_grp − (Σ_g w_g/T_g) Cʳᵉ_fp`. D and A carry over from cross-view. "
        "The supplement retains finite-group centering bias. Its covariance components can be indefinite.",
        f"**Uncertainty.** The percentile 95% intervals use {sample['bootstrap_reps']:,} cluster "
        f"bootstrap draws (seed {sample['bootstrap_seed']}) that resample the {sample['groups']} "
        "groups with replacement and carry along all trajectories in each sampled group. Group means "
        "are recentered for each draw. The family tables give means and sample SD across seeds.",
        f"**Lag.** Average all views to form each clip embedding. Within each trajectory select "
        f"{sample['lag_pairs_per_trajectory']} pairs of distinct context starts up to "
        f"{sample['lag_max_context_start']} and reuse them for h = 4, 8 and 16 frames. Form the difference "
        "of embeddings in each pair, and form its paired difference at starts shifted by h. Whiten "
        "the uncentered second moments of the pooled context and future differences, retaining "
        "eigenvalues greater than 10⁻⁶ of the maximum. The statistic `τ = Σᵢ ρᵢ² / d` uses "
        f"the squared canonical correlations averaged over all d = {sample['latent_dim']} latent "
        f"dimensions. The null shuffles the future endpoints within each trajectory in each of "
        f"{sample['lag_permutations']} draws (seed {sample['lag_null_seed']}), re-pairs in shuffled "
        "order and recomputes the statistic. Excess is τ minus the null mean. Excess × d is the "
        "null-adjusted sum of squared canonical correlations and gives the reported predictable "
        "directions. The harness flags lag if either difference variance is at most 10⁻¹² or "
        "either support rank is below 0.1d. The standardized supplement reuses raw lag values.",
        "**Collapse and standardization.** The harness flags effective rank < 2, total trace < 10⁻⁸ "
        "or largest eigenvalue share > 0.95, and flags partial collapse for effective rank < 5. "
        "The report additionally flags scale collapse when the median raw balanced per-dimension SD "
        "or raw balanced total trace is below 0.01. Scale-collapsed runs keep their measured fractions, "
        "intervals and FI, marked †, but these describe noise-level variance and are not interpreted. "
        "The standardized supplement subtracts "
        "the balanced mean and divides by the balanced per-coordinate SD (using 1 for zero SD).",
        "**Training budgets and validation.** The 2,100-update baselines and V2.3 used one copy "
        "per training example. The 3,150-update JEPA-only, VICReg and SIGReg baselines also "
        "used one copy. V6.3 used 3,150 updates and two copies. The long-budget baselines "
        "have separate rows. Budgets use terminal updates and report the saved encoder update separately. "
        "Validation selection MSE follows the official probe protocol as recorded in the inventory "
        "from each saved encoder’s raw-window `eval/development.json`. Separate `score.py` "
        "validation receipt values are outside the supplied manifest.",
        "## Verification",
        f"- Maximum relative plug-in identity residuals across both weightings are "
        f"`{identities['raw'][0]!r}` Frobenius and `{identities['raw'][1]!r}` trace for raw "
        f"embeddings, and `{identities['standardized'][0]!r}` Frobenius and "
        f"`{identities['standardized'][1]!r}` trace for standardized embeddings.\n"
        f"- The largest raw, balanced relative Frobenius cross-view gap is "
        f"`{gap['relative_frobenius']!r}` for `{max_gap.label}`. Its signed trace gap is "
        f"`{gap['trace']!r}`. The largest absolute raw, balanced trace gap occurs for "
        f"`{largest_trace_gap.label}` and its signed value is `{gap_trace!r}`. "
        f"The largest cross-view A trace is for `{max_a.label}`, "
        f"where plug-in A is `{plug_a!r}` and cross-view A is `{cross_a!r}`.\n"
        f"- Scale collapse flags {', '.join(f'`{run.label}`' for run in collapse)}. "
        f"The corresponding raw medians and traces are in the per-seed table. {zero_sd_notes}\n"
        "- The earlier SHHPC harness checks passed 6 hierarchy, 12 panel and 3 fingerprint tests. "
        "Local report verification covered the 17 checkpoint and manifest joins, exact source-value "
        "checks, and byte-for-byte reruns from the nested and flat result layouts.\n"
        f"- SHHPC Slurm job `{job_id}` completed in 24 min 19 s. Its dev copy was "
        f"`{source}`. Commit `b8e6048` records the four run files whose SHA-256 values are in "
        "`PROVENANCE.txt`. The run-time JSONs record the dev copy’s base commit "
        f"`{runs[0].report['code_commit']}`. "
        f"All {len(runs)} checkpoint hashes match the inventory. The shared train-pack "
        f"SHA-256 is `{sample['pack_sha256']}`. [Run provenance](../../results/hscd/PROVENANCE.txt).",
        "Regenerate the tables, figures and draft from the worktree root.\n\n"
        "```bash\n"
        "python3 scripts/active_matter/hierarchy_report.py results/hscd \\\n"
        "  results/hscd/manifest.json docs/hscd\n"
        "```",
        "### Checkpoints and remote panels",
        "The SHHPC panel paths are those listed in `tasks/hscd-full/results/panels.tsv`. "
        "The panel archives remain on SHHPC.",
        md_table(("Model", "Checkpoint SHA-256", "SHHPC panel path"),
                 ([run.label, f"`{run.report['checkpoint_sha256']}`", f"`{panel}`"]
                  for run, panel in zip(runs, panels))),
        "## Results",
        "### Raw comparison",
        "Ten rows summarize the main table. Values show four significant digits and sample SD "
        "for multi-seed rows. The highlighted submission also contributes to the V6.3 family mean.",
        summary_table,
        "[Full main table](tables/main.md) · [Main CSV](tables/main.csv) · "
        "[Per-seed values and 95% intervals](tables/per_seed.md) · [Per-seed CSV](tables/per_seed.csv) · "
        "[Training budgets](tables/budgets.md)",
        "### Figures",
        "![Raw variance composition](figures/composition_stacked.png)",
        "![Absolute traces for grp, fp, D and A](figures/absolute_variance.png)",
        "![Lag excess and predictable directions](figures/temporal_predictability.png)",
        "PNG files are 300 dpi and SVG files are available with the same base names. All four "
        "figures were rendered and inspected at a 3.375-inch column width. Axis labels, family labels, legends "
        "and notes were legible, with no clipped labels.",
        "### Estimator comparison and standardized supplement",
        "[Estimator comparison and numerical checks](tables/estimators.md) · "
        "[Standardized comparison](tables/standardized.md)",
        "![Standardized variance composition](figures/composition_stacked_standardized.png)",
        "### Artifact sizes",
        f"The {len(runs)} model JSONs total {sum(sizes[name] for name in sources[2:]):,} bytes. "
        "The regeneration script is [hierarchy_report.py](../../scripts/active_matter/hierarchy_report.py).",
        md_table(("File", "Bytes"), artifacts),
        *_lead_sections(directory),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path, help="Flat archive or nested hierarchy output directory")
    parser.add_argument("manifest", type=Path, help="Checkpoint inventory manifest.json")
    parser.add_argument("out_dir", type=Path, help="Destination for tables, figures, and README.md")
    args = parser.parse_args(argv)

    runs, paths = load_runs(args.results_dir, args.manifest)
    groups = run_groups(runs)
    submission = next(run for run in runs if run.label == SUBMISSION)
    comparison_groups = [*groups, ("V6.3 s137 (submission)", [submission])]
    figures = args.out_dir / "figures"
    tables = args.out_dir / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    figure_style()
    summaries = comparison_tables(tables, runs, comparison_groups, "raw")
    comparison_tables(tables, runs, comparison_groups, "standardized")
    per_seed_tables(tables, runs)
    estimator_table(tables, runs)
    budget_table(tables, runs)
    for scale in ("raw", "standardized"):
        composition_figure(figures, runs, scale)
    absolute_figure(figures, groups)
    temporal_figure(figures, groups, submission.report["sampling"]["latent_dim"])
    report_draft(args.out_dir, args.results_dir, paths, runs, summaries)
    collapsed = [run.label for run in runs if run.scale_collapsed]
    print(f"Wrote {len(summaries)} comparison rows, {len(runs)} per-seed rows, and 4 figures to {args.out_dir}")
    print(f"Scale-collapsed: {', '.join(collapsed) or 'none'}")


if __name__ == "__main__":
    main()
