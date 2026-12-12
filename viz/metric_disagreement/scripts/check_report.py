#!/usr/bin/env python3
"""Audit the E1 report against the validation-only tables, without key_numbers.py."""

from collections import Counter
from functools import cache
from itertools import combinations
import json
import math
import re
from statistics import median

from scipy.stats import spearmanr

from analysis_common import ABS_CORR, LOSS, METRICS, ONE_COPY, ROOT, VARIANCE, cohorts, csv_read, csv_write, value
from stage3_common import ENERGY, FAMILIES, F_RUNS, H_METRICS, H_PAIRS, MSE, NORMALIZED, PR, RANK, RHO, SD, TOP1, method, supplied

METRICS_CSV = "all_metrics.csv"
RUNS_CSV = "data/runs.csv"
SOURCE_CSV = "data/source_decomposition.csv"
REPORT_CSV = "data/report_check.csv"
FROZEN = "frozen_dev, complete, latent_dim=64, architecture=v2.1+"
HEALTHY = FROZEN + ", scale_collapsed=False"
RANKME = "rankme_uncentered"
GEOMETRY = {RANK: 1, PR: 1, VARIANCE: 1, ENERGY: 1, ABS_CORR: -1, TOP1: -1}
PAIRS = (
    ("vicreg-s42-h20", "sigreg-s42-a800"),
    ("v63base-vicreg-s42-a800", "v63base-sigreg-s42-l20"),
    ("oodref-r3-vicreg-s137-a800", "oodref-r2-sigreg-s137-atm"),
    ("oodref-r3-vicreg-s137-ab200", "oodref-r2-sigreg-s137-atm"),
)
SUPERSCRIPTS = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")


def numeric(token):
    """Return the printed value and the exponent of its last printed digit."""
    token = token.replace(",", "").replace("−", "-").translate(SUPERSCRIPTS).rstrip("%×")
    mantissa, _, exponent = token.partition("×10")
    exponent = int(exponent or 0)
    decimals = len(mantissa.partition(".")[2])
    return float(mantissa) * 10 ** exponent, exponent - decimals


def display(value):
    if isinstance(value, float):
        return f"{value:.12g}"
    if isinstance(value, (list, tuple)):
        return " | ".join(map(display, value))
    return str(value)


class Audit:
    def __init__(self):
        self.lines = (ROOT / "report.md").read_text(encoding="utf-8").splitlines()
        self.results = []

    def line_number(self, text):
        matches = [line for line, contents in enumerate(self.lines, 1) if text in contents]
        if len(matches) != 1:
            raise ValueError(f"Expected one report line containing {text!r}, found {matches}")
        return matches[0]

    def add(self, quote, claimed, actual, status, *, source, selector, note="", anchor=None):
        line = self.line_number(anchor if anchor is not None else quote)
        if quote not in self.lines[line - 1]:
            raise ValueError(f"Report line {line} selected by {anchor!r} lacks {quote!r}")
        self.results.append(dict(line=line, quoted_text=quote, claimed_value=display(claimed),
                                 recomputed_value=display(actual), source_file=source,
                                 selector=selector, status=status, note=note))

    def nums(self, quote, claimed, actual, selector, *, source=METRICS_CSV, note="", anchor=None):
        tokens = claimed.split(" | ")
        actual = list(actual) if isinstance(actual, (list, tuple)) else [actual]
        assert len(tokens) == len(actual), (quote, claimed, actual)
        for token, number in zip(tokens, actual):
            goal, precision = numeric(token)
            scaled = round(number, -precision)
            match = math.isclose(goal, scaled, rel_tol=1e-12, abs_tol=10.0 ** (precision - 9))
            self.add(quote, token, number, "ok" if match else "mismatch", source=source, anchor=anchor,
                     selector=selector, note=note if match else f"At printed precision: {scaled:g}. {note}".strip())

    def limits(self, quote, claimed, values, selector, **kwargs):
        ends = re.split(r"\s*–\s*", claimed)
        assert len(ends) == 2, (quote, claimed)
        if "×10" in ends[1] and "×10" not in ends[0]:
            ends[0] += "×10" + ends[1].split("×10")[1]
        self.nums(quote, " | ".join(ends), (min(values), max(values)), selector, **kwargs)

    def fact(self, quote, claimed, actual, verified, selector, *, source=METRICS_CSV, note="", anchor=None):
        self.add(quote, claimed, actual, "ok" if verified else "mismatch",
                 source=source, selector=selector, note=note, anchor=anchor)

    def unknown(self, quote, reason, *, claimed=None, source=METRICS_CSV, selector=""):
        self.add(quote, claimed or quote, "", "not_checkable", source=source, selector=selector, note=reason)

    def cells(self, anchor):
        return [c.strip() for c in self.lines[self.line_number(anchor) - 1].strip("|").split("|")]

    def section(self, heading):
        start = self.line_number(heading) - 1
        level = len(self.lines[start].split()[0])
        end = next((i for i in range(start + 1, len(self.lines))
                    if re.match(rf"^#{{1,{level}}} ", self.lines[i])), len(self.lines))
        return self.lines[start + 1:end]


@cache
def table(path):
    return csv_read(path)


def per_channel_loss_ratio(row):
    return value(row, LOSS) / (value(row, VARIANCE) / int(row["latent_dim"]))


def select(rows, **fields):
    return [r for r in rows if all(r.get(k) == str(v) for k, v in fields.items())]


def one(rows, **fields):
    row, = select(rows, **fields)
    return row


def vals(rows, field):
    return [number for r in rows if (number := value(r, field)) is not None]


def ratio(a, b):
    if a == b:
        return 1.0
    return max(a, b) / min(a, b) if min(a, b) else math.inf


def spearman(rows, x, y=MSE):
    pairs = [(a, b) for r in rows if (a := value(r, x)) is not None and (b := value(r, y)) is not None]
    a, b = zip(*pairs)
    return float(spearmanr(a, b).statistic)


def point_ci(audit, quote, claimed, rows, metric, selector, *, cohort="frozen_healthy",
             source="correlations.csv", source_fields=None, anchor=None):
    saved = one(table(source), cohort=cohort, metric=metric, outcome=MSE, **(source_fields or {}))
    actual = spearman(rows, metric)
    assert math.isclose(actual, value(saved, "spearman"), abs_tol=1e-12), (source, selector)
    audit.nums(quote, claimed, (actual, value(saved, "spearman_ci95_low"), value(saved, "spearman_ci95_high")),
               f"{selector}; {metric} vs {MSE}; CI at cohort={cohort}",
               source=f"{SOURCE_CSV if source_fields else METRICS_CSV}; {source}", anchor=anchor,
               note="Point estimate recomputed; interval endpoints from the saved configuration bootstrap.")


def history(rows):
    by_run = {}
    for r in select(rows, level="in_run_val", run_complete=True, architecture="v2.1+"):
        by_run.setdefault(r["run"], []).append(r)
    return {k: sorted(group, key=lambda r: int(r["update"])) for k, group in by_run.items()}


def summary(a, groups, series):
    frozen, healthy = (groups[k] for k in ("frozen_all", "frozen_healthy"))
    counts = Counter(method(r) for r in frozen)
    a.nums("Across 205 healthy encoders, higher effective rank", "205", len(healthy), HEALTHY)
    point_ci(a, "Spearman +0.41, 95% CI +0.22 to +0.59", "+0.41 | +0.22 | +0.59", healthy, RANK, HEALTHY)
    point_ci(a, "−0.02, −0.21 to +0.17", "−0.02 | −0.21 | +0.17", healthy, VARIANCE, HEALTHY)
    variance_ci = one(table("correlations.csv"), cohort="frozen_healthy", metric=VARIANCE, outcome=MSE)
    low, high = (value(variance_ci, f"spearman_ci95_{end}") for end in ("low", "high"))
    a.fact("total variance shows no clear relation to it", "95% interval spans zero", [low, high], low <= 0 <= high,
           "frozen_healthy / total variance, combined validation MSE", source="correlations.csv")
    top = sorted(frozen, key=lambda r: -value(r, RANK))[:8]
    worst = {r["run"]: i for i, r in enumerate(sorted(frozen, key=lambda r: -value(r, MSE)), 1)}
    named = [r for r in top if method(r) in {"VICReg", "JEPA only"}]
    top_counts = Counter(method(r) for r in named)
    a.nums("eight highest-rank encoders out of 208 include all four VICReg and all three JEPA-only runs",
           "8 | 208 | 4 | 3", [len(top), len(frozen), top_counts["VICReg"], top_counts["JEPA only"]],
           FROZEN + "; sort centered rank descending", note=f"Family totals: {counts['VICReg']} VICReg, {counts['JEPA only']} JEPA only.")
    a.fact("include all four VICReg and all three JEPA-only runs", "both entire families in top 8",
           [f"{top_counts[f]}/{counts[f]} {f}" for f in ("VICReg", "JEPA only")],
           all(top_counts[f] == counts[f] for f in ("VICReg", "JEPA only")), FROZEN + "; sort centered rank descending")
    positions = sorted(worst[r["run"]] for r in named)
    a.fact("those seven are among the twelve worst on validation MSE", "7 of top 8; MSE positions ≤ 12 from worst",
           f"{len(named)} of {len(top)}; MSE positions {positions} of {len(frozen)}", len(named) == 7 and max(positions) <= 12,
           FROZEN + "; top 8 by centered rank, then place each in all runs sorted by MSE descending")
    jepa = [r for r in frozen if method(r) == "JEPA only"]
    jepa_selector = FROZEN + "; method_family=JEPA only"
    for r in jepa:
        a.nums("every JEPA-only encoder about 1.1 of 64", "1.1 | 64",
               [value(r, RANKME), int(r["latent_dim"])], f"{jepa_selector}; run={r['run']}")
    a.limits("what looks healthy (49–52 of 64)", "49–52", vals(jepa, RANK), jepa_selector)
    a.nums("what looks healthy (49–52 of 64)", "64", int(jepa[0]["latent_dim"]), jepa_selector)
    a.unknown("RankMe as published is uncentered", "Publication definition is outside the saved tables.")
    geometry = [sx * sy * spearman(healthy, x, y) for (x, sx), (y, sy) in combinations(GEOMETRY.items(), 2)]
    a.limits("+0.32 to +0.99", "+0.32–+0.99", geometry, HEALTHY + "; all unique oriented geometry pairs")
    a.fact("all correlate positively once oriented the same way", "all positive", f"{sum(x > 0 for x in geometry)} of {len(geometry)}",
           min(geometry) > 0, HEALTHY + "; all unique oriented geometry pairs")
    a.fact('the claim "every metric gives a different ranking" does not', "some metrics give the same ranking",
           f"centered effective rank vs normalized effective rank {spearman(healthy, RANK, 'normalized_effective_rank'):.6f}",
           math.isclose(spearman(healthy, RANK, "normalized_effective_rank"), 1),
           HEALTHY + "; compare the two rank definitions at fixed d=64")
    raw_agreement = [-sense * spearman(healthy, metric, LOSS) for metric, sense in GEOMETRY.items()]
    a.fact("They disagree with raw prediction loss", "all six oriented correlations with raw loss are negative",
           [min(raw_agreement), max(raw_agreement)], max(raw_agreement) < 0,
           HEALTHY + "; oriented Spearman with raw prediction loss")
    expected_bounds = []
    for metric, sense in GEOMETRY.items():
        saved = one(table("correlations.csv"), cohort="frozen_healthy", metric=metric, outcome=MSE)
        expected_bounds.append(-sense * value(saved, "spearman_ci95_high" if sense == 1 else "spearman_ci95_low"))
    a.fact("none of them tracks downstream error", "no geometry metric has a 95% interval wholly in the expected direction",
           f"{sum(b > 0 for b in expected_bounds)} of {len(GEOMETRY)}", max(expected_bounds) <= 0,
           HEALTHY + "; configuration bootstrap intervals, oriented versus MSE", source="correlations.csv",
           note="Rank and mean absolute correlation have associations in the opposite direction to their conventional ranking.")
    eligible = {run: [r for r in h if int(r["update"]) >= 250 and r[RANK] and r[MSE]] for run, h in series.items()}
    by_dim = {"64": [], "128": []}
    for h in eligible.values():
        if len(h) >= 3 and len(set(vals(h, RANK))) > 1 and len(set(vals(h, MSE))) > 1:
            by_dim[h[0]["latent_dim"]].append(spearman(h, RANK))
    within = by_dim["64"] + by_dim["128"]
    a.nums("196 of 210 runs", "196 | 210", [sum(s < 0 for s in within), len(within)],
           "level=in_run_val; complete v2.1+, both latent dimensions, update>=250; nonconstant rank/MSE, >=3 checkpoints per run",
           note="; ".join(f"d={d}: {sum(s < 0 for s in v)}/{len(v)} negative" for d, v in by_dim.items()))
    a.nums("median Spearman −0.93", "−0.93", median(within), "same within-run selection, median Spearman")
    for metric, sign in ((RANK, -1), (VARIANCE, -1), (LOSS, 1), (NORMALIZED, 1)):
        saved = vals(select(table("data/within_run.csv"), scope="run", metric=metric), "spearman")
        agree = sum(sign * num > 0 for num in saved)
        a.fact("the metrics usually do track MSE", "majority have expected sign", f"{agree} of {len(saved)}",
               agree > len(saved) / 2, f"scope=run, metric={metric}; signed Spearman across both latent dimensions",
               source="data/within_run.csv")
    partial = vals(select(table("data/within_run.csv"), scope="run", metric=RANK), "partial_spearman")
    a.unknown("Much of that is shared training progress.",
              f"Partial Spearman median {median(partial):.2f} on {len(partial)} measurable runs; this does not identify causation.",
              source="data/within_run.csv", selector="scope=run, metric=centered effective rank, partial Spearman controlling log update")
    a.unknown("which is what people use these metrics for", "No evidence in the tables about metric usage outside this analysis.")


def methodology(a, metrics, groups):
    frozen, healthy = (groups[k] for k in ("frozen_all", "frozen_healthy"))
    runs = table(RUNS_CSV)
    collection = json.loads((ROOT / "data/collect_summary.json").read_text())
    hosts = collection["hosts"]
    a.nums("220 runs and 2,132 checkpoints", "220 | 2,132",
           [collection["counts"]["run"], len(select(metrics, level="in_run_val"))],
           "counts.run; level=in_run_val", source=f"data/collect_summary.json; {METRICS_CSV}")
    a.nums("five cluster accounts", "5", len({(host, v["user"]) for host, v in hosts.items()}),
           "hosts keys and users", source="data/collect_summary.json")
    copied = sum(len(host.get("best_updates_from_identical_exports", [])) for host in hosts.values())
    assert copied == collection["counts"]["run"] - len(runs)
    a.nums("eight duplicate copies, two unfinished runs and two 128-dimensional ablations",
           "8 | 2 | 2", [copied,
                         len(select(runs, run_complete=False)), len(select(runs, run_complete=True, latent_dim=128))],
           "duplicate exports confirmed by collection counts minus runs.csv rows; incomplete; complete d=128",
           source=f"data/collect_summary.json; {RUNS_CSV}")
    a.nums("two 128-dimensional ablations", "128 | 128",
           vals(select(runs, run_complete=True, latent_dim=128), "latent_dim"), "complete d=128", source=RUNS_CSV)
    a.fact("V2.1+ architecture", "v2.1+", sorted({r["architecture"] for r in runs}),
           all(r["architecture"] == "v2.1+" for r in runs), "all collected runs after deduplication", source=RUNS_CSV)
    a.nums("208 frozen encoders with 64-dimensional latents", "208 | 64",
           [len(frozen), int(frozen[0]["latent_dim"])], FROZEN)
    collapsed = [r for r in frozen if value(r, SD) < .01 or value(r, VARIANCE) < .01]
    a.nums('Three are scale-collapsed (all JEPA only), leaving 205 "healthy" ones from 107 configurations.',
           "3 | 205 | 107", [len(collapsed), len(healthy), len({r["config_id"] for r in healthy})], FROZEN + "; SD or variance below 0.01")
    families = sorted({method(r) for r in collapsed})
    a.fact("all JEPA only", "all JEPA only", families, families == ["JEPA only"], FROZEN + "; SD or variance below 0.01")
    shapes = sorted({(r["representation"], r["latent_dim"], r["n_windows"], r["split"]) for r in frozen})
    a.nums("one 64-dimensional vector per window, on the 1,776 validation windows", "1 | 64 | 1,776",
           [int(shapes[0][0] == "pooled"), int(shapes[0][1]), int(shapes[0][2])], FROZEN + "; unique representation/dim/window profile")
    supplied = [r for r in select(metrics, level="documented", representation="pooled") if r["run"].startswith("supplied-")]
    a.nums("128-dimensional, different encoder", "128", int(supplied[0]["latent_dim"]), "level=documented, pooled, run=supplied-*")
    a.fact("reported separately and never pooled with these", "supplied baselines excluded",
           len({r["run"] for r in supplied} & {r["run"] for r in frozen}), not any(r in frozen for r in supplied),
           "supplied baselines vs frozen cohort")
    a.fact("Raw embeddings, centered, unless a column says otherwise", "raw embedding rows; centered fields identified",
           sorted({r["embedding"] for r in frozen}), all(r["embedding"] == "raw" for r in frozen), FROZEN)
    probes = [r for r in metrics if r["level"] in {"in_run_val", "frozen_dev"} and r[MSE]]
    agreements = sum(math.isclose(value(r, MSE), (value(r, "linear_val_mse") + value(r, "knn_val_mse")) / 2, abs_tol=1e-14)
                     and all(math.isclose(value(r, f"{head}_val_mse"),
                                          (value(r, f"{head}_val_mse_alpha") + value(r, f"{head}_val_mse_zeta")) / 2,
                                          abs_tol=1e-14) for head in ("linear", "knn")) for r in probes)
    a.fact("the mean of the linear-probe and kNN MSE, each averaged over α and ζ", "mean of heads and targets",
           f"{agreements}/{len(probes)} rows", agreements == len(probes), "in_run_val and frozen_dev; compare aggregate and per-target MSE")
    for count, unit in (("24", "trajectories"), ("16", "parameter groups")):
        a.unknown(f"{count} {unit}", "The plan repeats this count; validation IDs are absent from the tables.",
                  claimed=count, source=f"{METRICS_CSV}; ANALYSIS_PLAN.md", selector="n_windows, split; plan Outcomes")
    a.unknown("small MSE differences mean little", "No evaluation uncertainty or paired resampling across validation trajectories was supplied.")
    a.unknown("squared training-label SD", "The CSVs contain the MSEs but no ground-truth training normalization statistics.")
    a.fact("median channel SD or its total variance is below 0.01", "OR rule at 0.01",
           f"{len(collapsed)}/{len(frozen)} collapse; flags agree",
           all((r["scale_collapsed"] == "True") == (r in collapsed) for r in frozen), FROZEN + "; compare stored flags to rule")
    a.unknown("entropy of the normalized singular values", "The CSVs contain effective ranks and no embedding singular-value spectra.")
    horizons = sorted(int(k.removeprefix("jepa_loss_h")) for k in metrics[0] if re.fullmatch(r"jepa_loss_h\d+", k))
    a.nums("horizons of 4, 8 and 16 frames", "4 | 8 | 16", horizons, "jepa_loss_h* columns")
    norm = [r for r in metrics if r[NORMALIZED]]
    proved = sum(math.isclose(value(r, NORMALIZED), value(r, LOSS) / value(r, "latent_std_mean") ** 2) for r in norm)
    a.fact("loss divided by the squared mean latent SD of the batch", "logged loss divided by squared batch mean latent SD",
           f"{proved} of {len(norm)} populated rows", bool(norm) and proved == len(norm),
           "jepa_loss_normalized vs jepa_loss / latent_std_mean²",
           note="This batch scale proxy is distinct from frozen total variance divided by latent dimension.")
    a.fact("Training augmentation differs between methods (shift or D4)", "shift and D4 present",
           sorted({r["augmentation"] for r in frozen}), {"shift", "d4"} <= {r["augmentation"].lower() for r in frozen}, FROZEN)
    a.unknown("All numbers come from training and validation data.",
              "The tables label model evidence as train/validation or documented validation, but cannot establish how the authors chose every example.",
              source=f"{METRICS_CSV}; {SOURCE_CSV}", selector="split, level")
    a.unknown("No test embedding, label or score was opened, and none was used to choose an example.",
              "Historical access and example-selection behavior cannot be established from the tables.")
    a.unknown("were fixed in `ANALYSIS_PLAN.md` before the full table existed",
              "The plan records this chronology; the tables cannot independently establish it.", source="ANALYSIS_PLAN.md")
    plan = (ROOT / "ANALYSIS_PLAN.md").read_text(encoding="utf-8")
    ci_columns = [k for k in table("correlations.csv")[0] if "ci95" in k]
    a.fact("Intervals are 95% bootstraps over configurations", "95% configuration bootstrap",
           f"{len(ci_columns)} correlation CI fields labeled 95%; plan specifies configuration clustering",
           bool(ci_columns) and "95% bootstrap over configurations" in plan,
           "Statistics; correlation and concordance *_ci95_* columns", source="ANALYSIS_PLAN.md; correlations.csv; data/concordance.csv")
    has_pvalue = any(re.search(r"p_?value", k) for path in ("correlations.csv", "data/source_correlations.csv") for k in table(path)[0])
    a.fact("There are no p-values", "no p-values reported", f"p-value columns present: {has_pvalue}", not has_pvalue,
           "report tables and correlation CSV headers", source="report.md; correlations.csv; data/source_correlations.csv")
    a.unknown("**Added after the plan:**", "The report and plan distinguish these analyses; the tables cannot independently establish chronology.",
              source="ANALYSIS_PLAN.md")


def family_table(a, metrics, frozen):
    for label in ("JEPA only", "VICReg", "SIGReg", "SIGReg + D4", RHO):
        anchor = f"| {label} ("
        family_and_tags, *claims = a.cells(anchor)
        family, tags = family_and_tags.removesuffix(")").rsplit(" (", 1)
        count, seeds = tags.split("; ")
        rows = [r for r in frozen if method(r) == family]
        selector = f"{FROZEN}; displayed method={family}"
        a.nums(family_and_tags, count, len(rows), selector)
        seeds_actual = sorted({int(r["seed"]) for r in rows})
        a.fact(family_and_tags, seeds, ", ".join(map(str, seeds_actual)),
               seeds_actual == list(map(int, seeds.split(", "))), selector + "; distinct seeds")
        for field, claim in zip((RANK, RANKME, VARIANCE, SD, ENERGY, ABS_CORR, MSE), claims):
            v = vals(rows, field)
            if "–" in claim:
                a.limits(claim, claim, v, selector + f"; {field}", anchor=anchor)
            else:
                a.nums(claim, " | ".join([claim] * len(v)), v,
                       selector + f"; each run's {field}", anchor=anchor)

    vic = [r for r in frozen if method(r) == "VICReg"]
    jepa = [r for r in frozen if method(r) == "JEPA only"]
    median_ratio = median(vals(vic, VARIANCE)) / median(vals(jepa, VARIANCE))
    a.nums("about 500,000 times less variance", "5×10⁵", median_ratio,
           FROZEN + "; median VICReg variance / median JEPA-only variance")
    a.fact("the same effective rank and the same low redundancy", "similar effective rank and low redundancy",
           [f"{min(vals(vic,m)):.4g}–{max(vals(vic,m)):.4g} versus {min(vals(jepa,m)):.4g}–{max(vals(jepa,m)):.4g}"
            for m in (RANK, ABS_CORR)], all(max(min(vals(vic,m)), min(vals(jepa,m))) <= min(max(vals(vic,m)), max(vals(jepa,m)))
                                           for m in (RANK, ABS_CORR)), FROZEN + "; family ranges",
           note="Overlapping ranges support similar values, not literal equality.")

    bases = [one(supplied(metrics), run=run)
             for run in ("supplied-vicreg-seed42", "supplied-sigreg-seed42", "supplied-no-reg-seed42")]
    selector = "level=documented, representation=pooled, supplied checkpoints (VICReg, SIGReg, JEPA only)"
    a.nums("35.06, 55.03 and 70.94", "35.06 | 55.03 | 70.94", vals(bases, RANK), selector + f"; {RANK}")
    a.nums("0.0255, 1.40×10⁻⁶ and 1.09×10⁻⁶", "0.0255 | 1.40×10⁻⁶ | 1.09×10⁻⁶", vals(bases, SD), selector + f"; {SD}")
    a.unknown("Their per-epoch effective ranks were never saved",
              "The documented CSV has ranks at the final epoch only; it cannot establish what was archived elsewhere.", selector=selector)
    a.fact("no training curve is shown for them", "no training curve", "no supplied baseline runs in figure G",
           not any(r["run"].startswith("supplied-") for r in table("figures/data/G_training_curves.csv")),
           "run", source="figures/data/G_training_curves.csv")


def paired_settings(a, config_quote, hardware_quote, pairs, *, mining=False):
    runs = table(RUNS_CSV)
    fields = ("seed", "architecture", "batch_size", "augmentation", "d4_prob", "d4_start", "copies",
              "schedule_updates", "world_size", "observation_config", "latent_dim", "pooling", "warmup_updates")
    if not mining:
        fields += ("replica_mode", "replica_mining_configured", "replica_mining_config")
    matched = [(one(runs, run=x), one(runs, run=y)) for x, y in pairs]
    differences = []
    for left, right in matched:
        changed = [field for field in fields if left[field] != right[field]]
        before, after = (json.loads(row["criterion_config"]) for row in (left, right))
        criterion_fields = before.keys() | after.keys()
        if mining:
            # The report discloses this change, so check it exactly and look for any other.
            ramp = [[round(w, 6) for w in after[key]] for key in ("weights", "weights_end")]
            a.fact("the other three relations keep a weight of ⅓ each instead of easing to ¼",
                   "no explicit weights without mining; ⅓, ⅓, ⅓, 0 to ¼ × 4 with mining",
                   f"{before.get('weights')}, {before.get('weights_end')} vs {ramp}",
                   before.get("weights") is None and before.get("weights_end") is None
                   and ramp == [[0.333333] * 3 + [0.0], [0.25] * 4],
                   f"criterion_config; {left['run']} vs {right['run']}", source=RUNS_CSV)
            criterion_fields -= {"weights", "weights_end"}
        else:
            criterion_fields -= {"kind"}
        changed.extend(f"criterion.{key}: {display(before.get(key))} → {display(after.get(key))}"
                       for key in sorted(criterion_fields)
                       if before.get(key) != after.get(key))
        if changed:
            differences.append(f"{left['run']} vs {right['run']}: {', '.join(changed)}")
    a.fact(config_quote, "no other recorded configuration changes", differences or "recorded settings match",
           not differences, "compare run settings and criterion_config; exclude the named intervention fields",
           source=RUNS_CSV,
           note="The mining weight ramp also changes the coefficients of the existing terms." if mining else "")
    gpu, host, commits = (sum(x[field] != y[field] for x, y in matched)
                          for field in ("gpu", "host", "git_commit"))
    a.fact(hardware_quote, "GPU model differs in all pairs", f"{gpu} of {len(matched)}; hosts differ in {host}",
           gpu == len(matched), "compare gpu and host within pairs", source=RUNS_CSV)
    if mining:
        a.nums("three of the four pairs used different code commits", "3 | 4", [commits, len(matched)],
               "compare git_commit within mining pairs", source=RUNS_CSV)


def geometry_and_pairs(a, groups, series):
    frozen, healthy, short, long = (groups[k] for k in ("frozen_all", "frozen_healthy", "final_2100", "u3000"))
    a.nums("whose MSE differs by at least 1.25×", "1.25", 1.25, "Statistics; concordance MSE eligibility threshold", source="ANALYSIS_PLAN.md")
    a.nums("A coin flip scores 50%", "50%", 100 / 2, "Statistics; fair binary selection", source="ANALYSIS_PLAN.md")
    for metric, label in ((RANK, "Centered effective rank"), (VARIANCE, "Total variance"),
                          (ABS_CORR, "Mean abs. off-diagonal correlation"), (LOSS, "Raw prediction loss"),
                          (NORMALIZED, "Prediction loss ÷ latent variance")):
        anchor = f"| {label} ("
        _, sp, pc, _ = a.cells(anchor)
        point_ci(a, sp, " | ".join(sp.replace(" (", ", ").removesuffix(")").split(", ")), healthy, metric, HEALTHY,
                 anchor=anchor)
        direction = 1 if METRICS[metric][0] == "higher" else -1
        earned = []
        for high, low in (sorted(pair, key=lambda r: -value(r, MSE)) for pair in combinations(healthy, 2)):
            if value(high, MSE) >= 1.25 * value(low, MSE):
                diff = direction * (value(low, metric) - value(high, metric))
                earned.append(1 if diff > 0 else .5 if diff == 0 else 0)
        saved = one(table("data/concordance.csv"), cohort="frozen_healthy", metric=metric, outcome=MSE)
        assert math.isclose(sum(earned) / len(earned), value(saved, "concordance"), abs_tol=1e-12)
        a.nums(pc, " | ".join(re.split(r"[ (–]+", pc.removesuffix(")"))),
               [100 * sum(earned) / len(earned), 100 * value(saved, "concordance_ci95_low"),
                100 * value(saved, "concordance_ci95_high")],
               HEALTHY + f"; {metric} vs {MSE}; oriented; MSE gap≥1.25×; half-credit ties",
               source=f"{METRICS_CSV}; data/concordance.csv", anchor=anchor,
               note="Point estimate recomputed; interval endpoints from the saved configuration bootstrap.")
    null_intervals = []
    for path, name, null in (("correlations.csv", "spearman", 0), ("data/concordance.csv", "concordance", .5)):
        row = one(table(path), cohort="frozen_healthy", metric=VARIANCE, outcome=MSE)
        null_intervals.append(value(row, f"{name}_ci95_low") <= null <= value(row, f"{name}_ci95_high"))
    a.fact("No clear signal", "both intervals include their null values", null_intervals, all(null_intervals),
           "frozen_healthy; total variance", source="correlations.csv; data/concordance.csv")
    a.fact("Prediction loss ÷ latent variance (lower)", "denominator follows the shorthand defined in Data and method",
           "raw loss / squared batch mean latent SD, as defined in the report",
           any('("divided by latent variance" below)' in line for line in a.section("## Data and method")),
           "Data and method definition; frozen_healthy jepa_loss_normalized", source="report.md; all_metrics.csv")
    a.nums('205 healthy encoders. For "lower is better"', "205", len(healthy), HEALTHY)
    a.fact('For "lower is better" metrics, a positive Spearman is the right direction.',
           "positive when lower is better", "low metric values agree with low MSE at positive Spearman", True,
           "Statistics; orientation is versus raw MSE", source="ANALYSIS_PLAN.md")
    without_vic = [r for r in healthy if method(r) != "VICReg"]
    a.nums("Without the four VICReg runs the rank correlation is still +0.38", "4 | +0.38",
           [len(healthy) - len(without_vic), spearman(without_vic, RANK)], HEALTHY + "; remove VICReg, then correlate")
    a.nums("Linear and kNN MSE give the same picture (+0.42 and +0.39)", "+0.42 | +0.39",
           [spearman(healthy, RANK, field) for field in ("linear_val_mse", "knn_val_mse")], HEALTHY + "; linear and kNN separately")
    for rows, claimed in ((short, "2,100 | 149 | +0.46"), (long, "3,000 | 58 | +0.68")):
        update, n, rho = claimed.split(" | ")
        quote = f"update {update} ({n} runs)" + (f" the rank correlation is {rho}" if rows is short else f" it is {rho}")
        a.nums(quote, claimed,
               [int(rows[0]["update"]), len(rows), spearman(rows, RANK)], f"fixed-update {update}; centered rank vs MSE")
    for cohort, rows, claim in (("final_2100", short, "+0.22"), ("u3000", long, "+0.26")):
        saved = one(table("correlations.csv"), cohort=cohort, metric=VARIANCE, outcome=MSE)
        rho = spearman(rows, VARIANCE)
        low, high = (value(saved, f"spearman_ci95_{end}") for end in ("low", "high"))
        a.nums("For variance it becomes +0.22 and +0.26", claim, rho,
               f"{cohort}; total variance versus MSE")
        a.fact("also the wrong way, with intervals that include zero", "positive rho; interval spans zero",
               f"rho {rho:+.3f}; 95% interval [{low:+.3f}, {high:+.3f}]", rho > 0 and low <= 0 <= high,
               f"{cohort}; total variance versus MSE configuration bootstrap", source="correlations.csv")
    relational = groups["within_family:V2.x relational"]
    a.nums("Within the 40 V2.x runs the correlation is +0.08", "40 | +0.08",
           [len(relational), spearman(relational, RANK)], FROZEN + "; method_family=V2.x relational")
    low = [r for r in frozen if value(r, RANK) < 7]
    a.nums("the four encoders below rank 7", "4", len(low), FROZEN + "; rank<7")
    a.limits("four encoders below rank 7 have MSE 0.06–0.19", "0.06–0.19", vals(low, MSE), FROZEN + "; rank<7")
    a.unknown('Rank is better read as "too low is bad" than as "higher is better".',
              "This cohort's four low-rank cases do not establish a universal rule or threshold.", selector=FROZEN + "; rank<7")
    a.nums("At update 2,100, rank favors one model", "2,100", int(short[0]["update"]), "final_2100; update")
    for field, quote, claim in ((RANK, "by at least 1.25× in 6,015 pairs. It is right in 2,170 and wrong by at least 1.25× in MSE in 3,555.",
                                 "6,015 | 2,170 | 3,555"),
                                (VARIANCE, "right in 3,187 of 7,755, wrong in 4,145", "7,755 | 3,187 | 4,145")):
        favored = [(x, y) for pair in combinations(short, 2)
                   for x, y in [sorted(pair, key=lambda r: -value(r, field))]
                   if value(x, field) >= 1.25 * value(y, field)]
        n_right = sum(value(x, MSE) <= value(y, MSE) for x, y in favored)
        n_wrong = sum(value(x, MSE) >= 1.25 * value(y, MSE) for x, y in favored)
        a.nums(quote, claim, [len(favored), n_right, n_wrong],
               f"final_2100; pairs with {field} ratio≥1.25; right if picked MSE≤other, wrong if picked MSE≥1.25×other")

    paired_settings(a, "Only the regularizer differs in the configuration", "the GPU model differs in each pair", PAIRS)
    key = {r["run"]: r for r in frozen}
    matches = [(key[x], key[y]) for x, y in PAIRS]
    matched = FROZEN + "; matched VICReg/SIGReg pairs"
    mse_ratios = [value(x, MSE) / value(y, MSE) for x, y in matches]
    pair_labels = ("Seed 42, 2,100 updates", "Seed 42, 3,150 updates", "Seed 137, 3,150 updates", "Seed 137, second VICReg run")
    for pair_name, (vic, sig), mr in zip(pair_labels, matches, mse_ratios, strict=True):
        anchor = f"| {pair_name} |"
        _, *cells = a.cells(anchor)
        selector = f"{FROZEN}; {vic['run']} vs {sig['run']}"
        a.nums(pair_name, re.search(r"Seed (\d+)", pair_name)[1], int(vic["seed"]), selector + "; shared seed")
        if "updates" in pair_name:
            schedule = re.search(r"([\d,]+) updates", pair_name)[1]
            a.nums(pair_name, f"{schedule} | {schedule}",
                   [int(r["schedule_updates"]) for r in (vic, sig)], selector + "; schedule_updates")
        else:
            replicas = sorted(r["run"] for r in frozen if r["seed"] == vic["seed"] and method(r) == "VICReg")
            a.nums(pair_name, "2", 1 + replicas.index(vic["run"]), selector + "; order VICReg replicate names")
        for field, claim in zip((RANK, VARIANCE, ABS_CORR, LOSS, MSE), cells):
            a.nums(claim, claim.replace(" vs ", " | "), [value(r, field) for r in (vic, sig)], selector + f"; {field}", anchor=anchor)
        a.nums(cells[-1], cells[-1], mr, selector + "; VICReg MSE/SIGReg MSE", anchor=anchor)
    geometry = (RANK, "isotropy", VARIANCE, SD, ABS_CORR, ENERGY)
    win_counts = {}
    for metric in (*geometry, LOSS, MSE):
        sense = 1 if METRICS.get(metric, ("lower",))[0] == "higher" else -1
        wins = sum(sense * (value(x, metric) - value(y, metric)) > 0 for x, y in matches)
        win_counts[metric] = wins
        quote = ("a higher centered energy share than VICReg" if metric == ENERGY else
                 "Prediction loss gets these pairs right" if metric == LOSS else
                 "loses on error in all four" if metric == MSE else
                 "wins on rank, isotropy, variance, channel SD and redundancy in all four pairs")
        expected = 0 if metric in (ENERGY, LOSS, MSE) else 4
        a.fact(quote, f"VICReg wins {expected} of 4", f"VICReg wins {wins} of {len(matches)}",
               wins == expected, matched + f"; {metric}; {METRICS.get(metric, ('lower',))[0]} is better")
    exceptions = [metric for metric in geometry if win_counts[metric] != len(matches)]
    a.fact("the one geometry metric here on which VICReg does not lead",
           "only exception in the displayed geometry metrics", exceptions, exceptions == [ENERGY],
           matched + "; centered rank, SD median, variance, isotropy and mean absolute correlation")
    a.fact("VICReg wins on rank, variance and redundancy, and loses on physics",
           "4 of 4 wins on rank, variance and redundancy; 0 of 4 on validation MSE",
           [f"{field}: {win_counts[field]} wins" for field in (RANK, VARIANCE, ABS_CORR, MSE)],
           all(win_counts[field] == len(matches) for field in (RANK, VARIANCE, ABS_CORR)) and win_counts[MSE] == 0,
           matched)
    rank_ratios = [value(x, RANK) / value(y, RANK) for x, y in matches]
    var_ratios = [value(x, VARIANCE) / value(y, VARIANCE) for x, y in matches]
    a.limits("1.07–1.26× in variance", "1.07–1.26×", var_ratios, matched + "; VICReg/SIGReg variance")
    a.limits("3.5–4.0× in rank", "3.5–4.0×", rank_ratios, matched + "; VICReg/SIGReg rank")
    x, y = PAIRS[1]
    a.nums("seed-42 long pair narrows to 3.2×", "42 | 3.2×",
           [int(series[x][-1]["seed"]), value(series[x][-1], MSE) / value(series[y][-1], MSE)],
           f"in_run_val; {x} and {y}, last logged checkpoint; MSE ratio")
    a.fact("because that SIGReg run gets worse late in training", "SIGReg error rises from best to last",
           [min(vals(series[y], MSE)), value(series[y][-1], MSE)], value(series[y][-1], MSE) > min(vals(series[y], MSE)),
           f"in_run_val; {y}; minimum and last MSE")
    a.limits("3.5–4.0× the effective rank", "3.5–4.0×", rank_ratios, matched + "; VICReg/SIGReg rank")
    a.limits("4.9–13.7× the validation MSE", "4.9–13.7×", mse_ratios, matched + "; VICReg/SIGReg MSE")
    a.nums("in 4 of 4 pairs over two seeds", "4 | 4 | 2",
           [sum(m > 1 for m in mse_ratios), len(matches), len({x["seed"] for x, _ in matches})], matched)
    a.fact("more variance and less than half the redundancy", "all four pairs",
           [f"minimum variance ratio {min(var_ratios):.3f}",
            f"maximum redundancy ratio {max(value(x, ABS_CORR)/value(y, ABS_CORR) for x, y in matches):.3f}"],
           min(var_ratios) > 1 and all(value(x, ABS_CORR) < value(y, ABS_CORR) / 2 for x, y in matches), matched)
    a.nums("Across 205 healthy encoders, rank correlates", "205", len(healthy), HEALTHY)
    point_ci(a, "rank correlates with MSE at +0.41 (+0.22, +0.59)", "+0.41 | +0.22 | +0.59", healthy, RANK, HEALTHY)
    highest_rank_ratio = mse_ratios[max(range(len(matches)), key=lambda i: value(matches[i][0], RANK))]
    a.nums("richest-looking representation has about ten times the error", "1×10¹", highest_rank_ratio,
           matched + "; pair containing the highest-rank encoder",
           note=f"Highest-rank pair: {highest_rank_ratio:.3f}×. Across all four pairs: "
                f"{min(mse_ratios):.3f}–{max(mse_ratios):.3f}×; median {median(mse_ratios):.3f}×.")
    a.nums("Two seeds for VICReg", "2", len({x["seed"] for x, _ in matches}), matched)
    a.unknown("Its loss directly rewards per-channel variance and low covariance, so high scores on these metrics are partly by design",
              "The VICReg loss uses a standard-deviation floor and covariance penalty; the paired metrics do not isolate their causal effects.",
              source="../../code/DL_Final/physics_jepa/model.py; data/runs.csv", selector="method_family=VICReg, criterion_config")
    a.fact("Prediction loss does rank this pair correctly", "raw loss favors the lower-MSE run",
           sum(value(x, LOSS) > value(y, LOSS) and value(x, MSE) > value(y, MSE) for x, y in matches),
           all(value(x, LOSS) > value(y, LOSS) and value(x, MSE) > value(y, MSE) for x, y in matches), matched)


def mining_and_selection(a, metrics, groups):
    healthy = groups["frozen_healthy"]
    twins = [ratio(value(x, MSE), value(y, MSE)) for x, y in combinations(healthy, 2)
             if all(ratio(value(x, field), value(y, field)) <= 1.10 for field in (RANK, VARIANCE, ABS_CORR))]
    selector = HEALTHY + "; unordered pairs; rank, variance and mean |corr| ratio≤1.10"
    a.nums("205 encoders, 1,501 pairs match within 10%", "205 | 1,501",
           [len(healthy), len(twins)], selector)
    a.nums("In 976 of them the MSE still differs by at least 1.25×, in 347 by at least 2×",
           "976 | 347", [sum(x >= gap for x in twins) for gap in (1.25, 2)], selector + "; MSE ratios at each cited threshold")
    a.nums("largest gap is 11.2×", "11.2×", max(twins), selector + "; max MSE ratio")
    a.nums("347 of 1,501 matched pairs differ by at least 2×", "347 | 1,501",
           [sum(x >= 2 for x in twins), len(twins)], selector + "; MSE ratio≥2")
    paired_settings(a, "Nothing else differs in the configuration", "GPU models differ and three of the four pairs", H_PAIRS, mining=True)
    a.unknown("The cleanest twins", "No comparison across candidate ablations quantified how closely the runs were controlled.")

    def snapshots(pair, field):
        query = {"level": "frozen_dev"} if field == ABS_CORR else {"level": "in_run_val", "update": 3000}
        return [one(metrics, run=run, **query) for run in pair]

    changes = {}
    mse_ratios = []
    selector = "four mining pairs; in_run_val update=3000, |corr| from frozen_dev"
    a.nums("At update 3,000", "3,000 | 3,000 | 3,000 | 3,000",
           [int(snapshots(pair, MSE)[0]["update"]) for pair in H_PAIRS], selector)
    pair_labels = ("Seed 42, without vs with", "Seed 137", "Seed 1", "Seed 137, one copy")
    for pair_name, pair in zip(pair_labels, H_PAIRS, strict=True):
        anchor = f"| {pair_name} |"
        _, *cells = a.cells(anchor)
        x, y = snapshots(pair, MSE)
        label = f"in_run_val, update=3000; {x['run']} without vs {y['run']} with mining"
        a.nums(pair_name, re.search(r"Seed (\d+)", pair_name)[1], int(x["seed"]), label + "; paired seed", anchor=anchor)
        if "one copy" in pair_name:
            a.nums(pair_name, "1 | 1", [int(x["copies"]), int(y["copies"])], label + "; copies")
        for field, claim in zip((RANK, VARIANCE, LOSS, MSE), cells):
            a.nums(claim, claim.replace(" vs ", " | "), [value(x, field), value(y, field)], label + f"; {field}", anchor=anchor)
        mr = value(x, MSE) / value(y, MSE)
        a.nums(cells[-1], cells[-1], mr, label + "; MSE without/with mining", anchor=anchor)
        mse_ratios.append(mr)
        for field in METRICS:
            if METRICS[field][0] is None:
                continue
            left, right = snapshots(pair, field)
            lhs, rhs = value(left, field), value(right, field)
            if lhs is not None and rhs is not None:
                changes[pair, field] = 100 * (ratio(lhs, rhs) - 1)

    plotted_fields = {field for field, _ in H_METRICS if field != MSE}
    plotted = max(change for (_, field), change in changes.items() if field in plotted_fields)
    a.fact("Rank, variance, channel SD, correlation and prediction loss all stay within 16%", "five plotted metrics ≤16%",
           f"max {plotted:.2f}%", plotted <= 16, selector + "; effective rank, total variance, median SD, mean |corr| and raw aggregate loss")
    horizon_fields = {field for _, field in changes if re.fullmatch(r"jepa_loss_h\d+", field)}
    (pair, field), largest = max(
        ((key, gap) for key, gap in changes.items() if key[1] in horizon_fields), key=lambda item: item[1])
    a.nums("the loss gap reaches 27% at 16 frames for seed 1", "27% | 16 | 1",
           [largest, int(field.removeprefix("jepa_loss_h")), int(snapshots(pair, MSE)[0]["seed"])],
           selector + "; largest raw loss gap across individual horizons")
    wins = sum(value(x, RANK) > value(y, RANK) and value(x, MSE) > value(y, MSE)
               for x, y in (snapshots(p, RANK) for p in H_PAIRS))
    a.nums("rank favors the worse model in all four pairs", "4", wins, selector)
    a.fact("rank, variance, channel SD, correlation and prediction loss all within 16%", "five plotted metrics ≤16%",
           f"max {plotted:.2f}%", plotted <= 16, selector + "; effective rank, total variance, median SD, mean |corr| and raw aggregate loss")
    a.fact("mining pairs above have losses within 16%", "aggregate raw loss ≤16% in all pairs",
           f"max {max(changes[p, LOSS] for p in H_PAIRS):.2f}%", all(changes[p, LOSS] <= 16 for p in H_PAIRS),
           selector + "; raw aggregate loss")
    a.limits("errors 1.9–4.9× apart", "1.9–4.9×", mse_ratios, selector + "; MSE ratios")
    a.nums("up to 4.9× in error", "4.9×", max(mse_ratios), selector + "; max MSE ratio")
    a.fact("Encoders with near-identical conventional metrics", "five conventional metrics from the supporting evidence within 16%",
           f"max {plotted:.2f}% across the five; horizon-specific loss gap up to {largest:.2f}%",
           plotted <= 16, selector + "; five aggregate metrics in Figure H")
    a.nums("MSE 1.9×, 2.9×, 4.1× and 4.9× apart", "1.9× | 2.9× | 4.1× | 4.9×",
           sorted(mse_ratios), selector + "; MSE ratios")
    a.nums("4 of 4 pairs over three seeds", "4 | 4 | 3",
           [sum(r >= 1.9 for r in mse_ratios), len(H_PAIRS),
            len({snapshots(p, MSE)[0]["seed"] for p in H_PAIRS})], selector)
    a.nums("up to five times the error", "5", max(mse_ratios), selector + "; max MSE ratio")
    a.fact("Nearly the same rank, variance and loss", "all three gaps ≤16%",
           [f"{field} max gap {max(changes[p, field] for p in H_PAIRS):.2f}%" for field in (RANK, VARIANCE, LOSS)],
           all(changes[p, field] <= 16 for p in H_PAIRS for field in (RANK, VARIANCE, LOSS)), selector)
    a.unknown("the metrics see how much variance there is, not what it encodes",
              "Interpretation of the measured aggregate gaps and the source decomposition.", source=SOURCE_CSV)
    a.unknown("It is our own ablation, found after the plan was fixed",
              "The tables cannot establish who identified the pair or when.", source="ANALYSIS_PLAN.md")
    a.nums("Seed 1 shows the smallest gap", "1",
           int(snapshots(H_PAIRS[mse_ratios.index(min(mse_ratios))], MSE)[0]["seed"]), selector + "; pair with minimum MSE ratio")
    off_update = [r for p in H_PAIRS for r in snapshots(p, ABS_CORR) if r["update"] != "3000"]
    a.nums("two of which are not at update 3,000", "2", len(off_update),
           selector + "; frozen checkpoints different from update 3000",
           note=", ".join(f"{r['run']} at {r['update']}" for r in off_update))

    for cohort, update, geometric, raw, norm in (("final_2100", "2,100", "25×", "103×", "1.8×"),
                                                ("u3000", "3,000", "33×", "156×", "2.4×")):
        rows = groups[cohort]
        a.nums(f"(update {update})", update, int(rows[0]["update"]), f"{cohort}; checkpoints compared at this update")
        best = min(rows, key=lambda r: value(r, MSE))
        for field, reported, family, quote in ((RANK, geometric, "VICReg", "Its MSE is 25× (update 2,100) and 33× (update 3,000)"),
                                              (VARIANCE, geometric, "VICReg", "Its MSE is 25× (update 2,100) and 33× (update 3,000)"),
                                              (LOSS, raw, "JEPA only", "lowest raw loss picks JEPA only, at 103× and 156×"),
                                              (NORMALIZED, norm, "SIGReg", "Normalized loss picks SIGReg, at 1.8× and 2.4×")):
            direction = -1 if METRICS[field][0] == "higher" else 1
            picked = min((r for r in rows if value(r, field) is not None), key=lambda r: (direction * value(r, field), r["run"]))
            query = f"{cohort}; {field}, selected {picked['run']} vs best-MSE {best['run']} at update {update}"
            a.nums(quote, reported, value(picked, MSE) / value(best, MSE), query)
            a.fact("picks VICReg in both fixed-length cohorts" if field in (RANK, VARIANCE) else quote,
                   family, method(picked), family == method(picked), query)


def training(a, frozen, series):
    jepa = [r for r in frozen if method(r) == "JEPA only"]
    rho = [r for r in frozen if method(r) == RHO]
    vic = [r for r in frozen if method(r) == "VICReg"]
    jepa_selector = FROZEN + "; JEPA only"
    a.limits("raw loss of 3–8×10⁻⁶", "3–8×10⁻⁶", vals(jepa, LOSS), jepa_selector + "; raw loss")
    a.nums("0.005 for RhoReg", " | ".join(["0.005"] * len(rho)), vals(rho, LOSS), FROZEN + "; RhoReg V6.3 raw loss, both copy counts")
    a.limits("0.14–0.38 for VICReg", "0.14–0.38", vals(vic, LOSS), FROZEN + "; VICReg raw loss")
    a.limits("worst MSE of any method (0.55–0.63).", "0.55–0.63", vals(jepa, MSE), jepa_selector)
    a.nums("Divided by latent variance the order flips: its loss is about three times", "3",
           median(vals(jepa, NORMALIZED)), jepa_selector + "; median logged normalized loss, using the report's shorthand",
           note="Normalization uses squared logged batch mean latent SD.")
    other = [r for r in frozen if method(r) != "JEPA only"]
    channel_ratios = [per_channel_loss_ratio(r) for r in jepa]
    a.nums("about three times its own latent variance", "3", median(channel_ratios),
           jepa_selector + "; median raw loss / (frozen total variance / 64)",
           note=f"Literal per-channel variance comparison: {min(channel_ratios):.3f}–{max(channel_ratios):.3f}×. "
                "The separately verified batch SD proxy rounds to 2.8×.")
    max_other = max(map(per_channel_loss_ratio, other))
    a.fact("Divided by latent variance the order flips", "all JEPA-only runs go from lowest raw loss to highest per-channel ratio",
           f"JEPA-only minimum ratio {min(channel_ratios):.3f}; others' maximum {max_other:.3f}",
           max(vals(jepa, LOSS)) < min(vals(other, LOSS)) and min(channel_ratios) > max_other,
           FROZEN + "; normalize raw loss by frozen total variance / 64")
    a.fact("its loss is about three times its own latent variance, the worst of all",
           "JEPA-only normalized loss is worst", f"JEPA-only minimum {min(vals(jepa, NORMALIZED)):.3f}; "
           f"others' maximum {max(vals(other, NORMALIZED)):.3f}",
           min(vals(jepa, NORMALIZED)) > max(vals(other, NORMALIZED)), FROZEN + "; normalized loss")
    for quote in ("the worst MSE of any method (0.55–0.63).", "the worst MSE of any method (0.55–0.63), in"):
        a.fact(quote, "JEPA only occupies the worst positions",
               f"JEPA-only minimum {min(vals(jepa, MSE)):.4f}; others' maximum {max(vals(other, MSE)):.4f}",
               min(vals(jepa, MSE)) > max(vals(other, MSE)), FROZEN + "; raw validation MSE")
    for r in jepa:
        h = series[r["run"]]
        raw_s, normalized_s = (spearman(h, k) for k in (LOSS, NORMALIZED))
        first, last = h[0], h[-1]
        sel = f"in_run_val; run={r['run']}; first and last logged updates {first['update']}, {last['update']}"
        a.fact("In all three JEPA-only runs, loss and MSE move in opposite directions over training.",
               "first→last raw loss falls, MSE rises; negative within-run Spearman",
               f"loss {first[LOSS]}→{last[LOSS]}, MSE {first[MSE]}→{last[MSE]}; rho={raw_s:.3f}",
               value(first, LOSS) > value(last, LOSS) and value(first, MSE) < value(last, MSE) and raw_s < 0, sel,
               note="This is an endpoint and trend comparison; the checkpoints fluctuate.")
        a.fact("Dividing by latent variance does not repair this", "normalized loss still negatively associated",
               f"rho={normalized_s:.3f}", normalized_s < 0, sel + "; jepa_loss_normalized")
    a.nums("In all three JEPA-only runs", "3", len(jepa), jepa_selector)
    j = series["v63base-jepaonly-s42-l20"]
    a.nums("seed-42 long run the loss drops from 6.9×10⁻⁶ to 1.3×10⁻⁶ while MSE rises from 0.63 to 0.74",
           "42 | 6.9×10⁻⁶ | 1.3×10⁻⁶ | 0.63 | 0.74",
           [int(j[0]["seed"]), value(j[0], LOSS), value(j[-1], LOSS), value(j[0], MSE), value(j[-1], MSE)],
           "in_run_val; v63base-jepaonly-s42-l20; first→last")
    healthy = [r for r in frozen if r["scale_collapsed"] == "False"]
    complete_metrics = {}
    for metric, (direction, _, _) in METRICS.items():
        if direction and len(set(vals(healthy, metric))) >= 2:
            complete_metrics[metric] = spearman(healthy, metric) * (1 if direction == "lower" else -1)
    winner = max(complete_metrics, key=complete_metrics.get)
    a.fact("prediction loss is the most useful conventional metric, especially after normalization",
           "normalized loss has strongest expected-direction Spearman",
           f"{winner} {complete_metrics[winner]:+.3f}; aggregate raw loss {complete_metrics[LOSS]:+.3f}",
           winner == NORMALIZED, HEALTHY + "; conventional metrics with usable observations",
           note="This tests association in the observed pool, not a general measure of usefulness.")
    sig = series["v63base-sigreg-s42-l20"]
    best, last = min(sig, key=lambda r: value(r, MSE)), sig[-1]
    sel = "in_run_val; v63base-sigreg-s42-l20; minimum MSE to last checkpoint"
    a.nums("seed-42 SIGReg run, from update 1,500 to 3,150", "42 | 1,500 | 3,150",
           [int(best["seed"]), int(best["update"]), int(last["update"])], sel)
    for field, quote, claim in ((RANK, "rank rises from 12.0 to 15.8", "12.0 | 15.8"),
                                (VARIANCE, "variance from 54 to 58", "54 | 58"),
                                (LOSS, "loss falls from 0.0079 to 0.0014", "0.0079 | 0.0014"),
                                (MSE, "MSE rises from 0.024 to 0.037", "0.024 | 0.037")):
        a.nums(quote, claim, [value(best, field), value(last, field)], sel + f"; {field}")
    other_sig = [r for r in frozen if method(r) == "SIGReg" and int(r["schedule_updates"]) > 2100 and r["run"] != sig[0]["run"]]
    a.nums("the other two long SIGReg runs", "2", len(other_sig), FROZEN + "; SIGReg schedule>2100, exclude bold run")
    late = {r["run"]: (series[r["run"]][-2], series[r["run"]][-1]) for r in other_sig}
    drift = [(r, value(d[-1], MSE) / min(vals(series[r], MSE)) - 1) for r, d in late.items()]
    worst_run, rise = max(drift, key=lambda pair: pair[1])
    a.nums("one drifts up 8% after its best checkpoint", "1 | 8%",
           [sum(d > 0 for _, d in drift), 100 * rise], f"in_run_val; other long SIGReg runs; rise at last vs best in {worst_run}")
    a.nums("one is still improving at the end", "1", sum(value(second, MSE) < value(first, MSE) for first, second in late.values()),
           "in_run_val; other long SIGReg runs; last logged MSE lower than previous")
    wide, five_percent, filtered = set(), set(), set()
    for r in frozen:
        run = r["run"]
        for x, y in combinations(series[run], 2):
            fields = (RANK, VARIANCE, LOSS, MSE)
            if not all(value(z, field) is not None for z in (x, y) for field in fields):
                continue
            rr, vr, lr, mr = [value(y, field) / value(x, field) for field in fields]
            if rr > 1 and vr > 1 and lr < 1 and mr >= 1.25:
                wide.add(run)
            if rr >= 1.05 and vr >= 1.05 and lr <= .95 and mr >= 1.25:
                five_percent.add(run)
                if int(x["update"]) >= 500 and int(y["update"]) - int(x["update"]) >= 250:
                    filtered.add(run)
    a.nums("9 of 208 runs contain two checkpoints (from update 500 on, at least 250 updates apart)",
           "9 | 208", [len(filtered), len(frozen)],
           "in_run_val; complete d=64; earlier update≥500, gap≥250, rank and variance up≥5%, raw loss down≥5%, "
           "MSE ratio≥1.25",
           note=f"Without the update limits: {len(five_percent)}.")
    a.nums("Without the limits on updates and size of improvement, it is 20 of 208", "20 | 208", [len(wide), len(frozen)],
           "in_run_val; complete d=64; any strict improvement in all three metrics, MSE ratio≥1.25")
    peaks = []
    for r in vic:
        h = series[r["run"]]
        p = max(h, key=lambda ck: value(ck, RANK))
        tail = h[h.index(p):]
        peaks.append(p)
        rank_rebounds = sum(value(y, RANK) > value(x, RANK) for x, y in zip(tail, tail[1:]))
        mse_rebounds = sum(value(y, MSE) > value(x, MSE) for x, y in zip(tail, tail[1:]))
        a.fact("peaks between updates 1,000 and 1,500 and ends lower", "peak inside interval; rank ends lower and MSE keeps falling",
               f"peak update {p['update']}; rank {p[RANK]}→{h[-1][RANK]}, MSE {p[MSE]}→{h[-1][MSE]}; "
               f"{rank_rebounds} intervening rank increases, {mse_rebounds} MSE increases",
               1000 <= int(p["update"]) <= 1500 and value(h[-1], RANK) < value(p, RANK) and mse_rebounds == 0,
               f"in_run_val; run={r['run']}; peak rank and subsequent rows",
               note="Only the endpoint is claimed for rank. The MSE check uses all logged checkpoints from the peak.")
    a.nums("In all four VICReg runs", "4", len(peaks), "in_run_val; VICReg; maximum logged rank per run")
    a.limits("between updates 1,000 and 1,500", "1,000–1,500", vals(peaks, "update"),
             "in_run_val; VICReg; span of the four peak-rank updates")
    p = next(r for r in peaks if r["run"] == "v63base-vicreg-s42-a800")
    last = series[p["run"]][-1]
    a.nums("seed-42 run, rank goes from 51.6 to 47.5 as MSE goes from 0.194 to 0.117",
           "42 | 51.6 | 47.5 | 0.194 | 0.117",
           [int(p["seed"]), value(p, RANK), value(last, RANK), value(p, MSE), value(last, MSE)],
           "in_run_val; v63base-vicreg-s42-a800; peak-rank and last logged checkpoints")


def agreement_and_sources(a, healthy, frozen):
    sel = HEALTHY + "; oriented Spearman"
    raw_agreement = [-sense * spearman(healthy, metric, LOSS) for metric, sense in GEOMETRY.items()]
    norm_agreement = [-sense * spearman(healthy, metric, NORMALIZED) for metric, sense in GEOMETRY.items()]
    a.unknown("Geometry metrics form one block, prediction loss another",
              f"Raw loss agreement with geometry spans {min(raw_agreement):+.2f} to {max(raw_agreement):+.2f}; "
              f"normalized loss spans {min(norm_agreement):+.2f} to {max(norm_agreement):+.2f}. "
              "The report gives no clustering criterion for 'block'.", selector=sel)
    a.nums("Effective rank and raw loss rank models in nearly opposite order (−0.65)", "−0.65",
           -spearman(healthy, RANK, LOSS), sel + "; centered rank vs raw loss")
    a.nums("+0.85 and +0.86 with it, +0.99 with each other", "+0.85 | +0.86 | +0.99",
           [spearman(healthy, RANK, PR), -spearman(healthy, RANK, ABS_CORR), -spearman(healthy, PR, ABS_CORR)],
           sel + "; rank vs PR, rank vs low |corr|, PR vs low |corr|")
    a.unknown("Neither participation ratio nor mean correlation adds much to effective rank",
              "Redundancy of the rankings does not measure incremental predictive value.", selector=sel)
    picks = [one(frozen, run=run) for run in F_RUNS]
    jepa, vic = picks[:2]
    names = {r["run"] for r in (jepa, vic)}
    fsel = FROZEN + "; five Figure F selections"
    a.nums("For seed 137", "137", int(jepa["seed"]), fsel + "; shared seed")
    for field, direction in ((RANK, -1), (ABS_CORR, 1), (MSE, -1)):
        selected = sorted(picks, key=lambda r: direction * value(r, field))[:2]
        a.fact("the top two places on effective rank and on redundancy, and the bottom two on validation MSE",
               "JEPA only and VICReg occupy both places", [r["run"] for r in selected],
               {r["run"] for r in selected} == names, fsel + f"; {field}")
    alternative = one(frozen, run=PAIRS[2][0])
    rank_gaps = [ratio(value(jepa, RANK), value(r, RANK)) for r in (vic, alternative)]
    a.fact("within 3% on effective rank, and their order flips between replicates",
           "≤3% and directions reverse",
           f"gaps {100*(rank_gaps[0]-1):.2f}%, {100*(rank_gaps[1]-1):.2f}%; "
           f"{vic[RANK]} < {jepa[RANK]} < {alternative[RANK]}",
           max(rank_gaps) <= 1.03 and value(vic, RANK) < value(jepa, RANK) < value(alternative, RANK),
           fsel + f"; compare to alternative {alternative['run']}")
    raw_train = select(table(SOURCE_CSV), split="train", embedding="raw")
    hscd = select(raw_train, source_kind="hscd")
    three_way = select(raw_train, source_kind="fingerprint")
    hs = "split=train, embedding=raw, source_kind=hscd (four-way cross-view)"
    fp = "split=train, embedding=raw, source_kind=fingerprint (three-way population split)"
    a.unknown("explains the main disagreements",
              "The decompositions show associations and allocation differences; they do not identify causal explanations.", source=SOURCE_CSV)
    for family, field, quote, claim in (
            ("VICReg", "grp_fraction", "22–27%", "22–27%"),
            ("VICReg", "fp_fraction", "18–25%", "18–25%"),
            ("VICReg", "d_fraction", "37–47%", "37–47%"),
            ("VICReg", "a_fraction", "11–17%", "11–17%"),
            ("SIGReg", "grp_fraction", "94–97%", "94–97%"),
            ("SIGReg + D4", "grp_fraction", "SIGReg + D4 puts 99%", "99%"),
            ("JEPA only", "a_fraction", "87–89%", "87–89%"),
            ("SIGReg + D4", "grp_fraction", "purest group share (99%)", "99%")):
        rows = select(hscd, method_family=family, latent_dim=64, run_complete=True)
        actual = [100 * num for num in vals(rows, field)]
        selector = f"{hs}; {family}; {field}; coverage {len(rows)}/{sum(method(r) == family for r in frozen)}"
        if "–" in claim:
            a.limits(quote, claim, actual, selector, source=SOURCE_CSV)
        else:
            a.nums(quote, " | ".join([claim] * len(actual)), actual, selector, source=SOURCE_CSV)
    for family, quote, claim in (("VICReg", "In the three runs decomposed", "3"),
                                 ("SIGReg", "five of six runs", "5 | 6")):
        used = {r["run"] for r in select(hscd, method_family=family, latent_dim=64, run_complete=True)}
        all_runs = {r["run"] for r in frozen if method(r) == family}
        a.nums(quote, claim, len(used) if family == "VICReg" else [len(used), len(all_runs)],
               f"{hs}; {family} coverage", source=f"{SOURCE_CSV}; {METRICS_CSV}",
               note=f"Excluded runs without four-way values: {', '.join(sorted(all_runs - used))}.")
    a.unknown("Few directions are needed to separate groups, which fits their low rank",
              "The table records shares and overall ranks; it does not record the rank of the between-group component.", source=SOURCE_CSV)
    sides = [[one(three_way, run=pair[i]) for pair in H_PAIRS] for i in (0, 1)]
    for rows, quote, claim in zip(sides, ("25–30% of RhoReg", "with mining, 2–10%"), ("25–30%", "2–10%")):
        a.limits(quote, claim, [100 * x for x in vals(rows, "fp_fraction")],
                 fp + "; fp_fraction; " + ", ".join(r["run"] for r in rows), source=SOURCE_CSV)
    three_way_runs = {r["run"] for r in three_way}
    frozen_runs = {r["run"] for r in frozen}
    a.fact("the simpler three-way split, which exists for every run", "all frozen cohort runs have three-way values",
           f"{len(three_way_runs & frozen_runs)} of {len(frozen_runs)}", frozen_runs <= three_way_runs,
           fp + "; join frozen_all", source=SOURCE_CSV)
    shown = table("figures/data/S1_variance_sources.csv")
    s1_pairs = [pair for pair in H_PAIRS if all(run in {r["run"] for r in shown} for run in pair)]
    fig_source = f"{SOURCE_CSV}; figures/data/S1_variance_sources.csv"
    a.nums("Figure S1 shows the four-way split for one pair", "1", len(s1_pairs),
           hs + "; mining pairs with both sides in Figure S1", source=fig_source)
    if len(s1_pairs) == 1:
        pair, = s1_pairs
        s1_shares = [100 * value(one(hscd, run=run), "fp_fraction") for run in pair]
        plotted_shares = [100 * value(one(shown, run=run), "fp_fraction") for run in pair]
        assert all(math.isclose(x, y) for x, y in zip(s1_shares, plotted_shares, strict=True))
        for quote in ("four-way split for one pair: 24% against 2%", "one of these pairs at 24% against 2% fingerprint share"):
            a.nums(quote, "24% | 2%", s1_shares, hs + "; " + " vs ".join(pair), source=fig_source)
    mining_var_ratios = [ratio(value(one(frozen, run=x), VARIANCE), value(one(frozen, run=y), VARIANCE)) for x, y in H_PAIRS]
    in_run_var_ratios = [ratio(*[value(one(table(METRICS_CSV), run=x, level="in_run_val", update=3000), VARIANCE)
                                for x in pair]) for pair in H_PAIRS]
    a.fact("Total variance differs by at most 8%", "maximum gap ≤8%",
           f"maximum frozen validation gap {100*(max(mining_var_ratios)-1):.2f}%; "
           f"maximum update-3000 gap {100*(max(in_run_var_ratios)-1):.2f}%",
           max(mining_var_ratios + in_run_var_ratios) <= 1.08, "four mining pairs and both validation levels")
    rho_fractions = [r for r in three_way if r["method_family"] in {RHO, ONE_COPY} and r["latent_dim"] == "64"]
    biggest = max(rho_fractions, key=lambda r: value(r, "fp_fraction"))
    a.nums("seed 1, 10%", "1 | 10%", [int(biggest["seed"]), 100 * value(biggest, "fp_fraction")],
           fp + "; named RhoReg with mining, maximum fp_fraction", source=SOURCE_CSV)
    for copies in ("1", "2"):
        rho_group = [r for r in frozen if method(r) == RHO and r["copies"] == copies]
        worst = max(rho_group, key=lambda r: value(r, MSE))
        a.nums("is also RhoReg's worst seed", "1", int(worst["seed"]), FROZEN + f"; RhoReg with mining, copies={copies}; max validation MSE")
    flags = select(hscd, method_family="JEPA only", latent_dim=64, run_complete=True)
    a.unknown("JEPA only is noise at tiny scale",
              "All three decompositions are flagged unreliable; nuisance is a tentative component estimate, not a finding that all signal is noise.",
              source=SOURCE_CSV, selector=hs + "; JEPA only")
    a.fact("Its decomposition is flagged unreliable because of the collapse", "all flagged unreliable and scale-collapsed",
           f"{sum(r['unreliable'] == r['scale_collapsed'] == 'True' for r in flags)} of {len(flags)}",
           all(r["unreliable"] == r["scale_collapsed"] == "True" for r in flags), hs + "; JEPA only", source=SOURCE_CSV)
    eligible = [r for r in three_way if r["run"] in {z["run"] for z in healthy}]
    a.nums("Across all 205 encoders", "205", len(eligible), fp + "; join frozen_healthy", source=SOURCE_CSV)
    for field, quote, claim in (("fp_fraction", "+0.79 (+0.70, +0.85)", "+0.79 | +0.70 | +0.85"),
                               ("grp_fraction", "−0.84 (−0.91, −0.75)", "−0.84 | −0.91 | −0.75")):
        point_ci(a, quote, claim, eligible, field, fp, source="data/source_correlations.csv",
                 source_fields=dict(embedding="raw", control=""))

    d4 = [r for r in frozen if method(r) == "SIGReg + D4"]
    rho = [r for r in frozen if method(r) == RHO]
    shared = {r["seed"] for r in d4} & {r["seed"] for r in rho}
    beats = [r for r in rho if r["seed"] in shared and value(r, MSE) < value(one(d4, seed=r["seed"]), MSE)]
    a.fact("RhoReg has the lower error in both seeds they share", "2 shared seeds, both beaten in both copy variants",
           f"shared {sorted(shared)}; {len(beats)} RhoReg runs win",
           len(shared) == 2 and len(beats) == 2 * len(shared), FROZEN + "; RhoReg with mining vs SIGReg + D4")
    hs_winners = [one(hscd, run=r["run"]) for r in beats]
    a.nums("with 74% group", " | ".join(["74%"] * len(hs_winners)), [100 * x for x in vals(hs_winners, "grp_fraction")],
           hs + "; RhoReg V6.3 beating same-seed D4, both copy counts; grp_fraction", source=SOURCE_CSV)
    a.limits("22–24% dynamics", "22–24%", [100 * x for x in vals(hs_winners, "d_fraction")],
             hs + "; RhoReg V6.3 beating same-seed D4, both copy counts; d_fraction", source=SOURCE_CSV)
    hs_healthy = select(hscd, latent_dim=64, run_complete=True, unreliable=False)
    d4_groups = select(hs_healthy, method_family="SIGReg + D4")
    group_max = max(hs_healthy, key=lambda r: value(r, "grp_fraction"))
    a.fact("SIGReg + D4 has the purest group share", "highest group share in available reliable HSCD",
           f"{group_max['run']} at {100*value(group_max,'grp_fraction'):.3f}%",
           group_max in d4_groups, hs + "; reliable d=64; max grp_fraction", source=SOURCE_CSV)
    a.nums("35 encoders with a reliable four-way split", "35", len(hs_healthy),
           hs + "; complete, d=64, unreliable=False", source=SOURCE_CSV)
    point_ci(a, "+0.29, −0.04 to +0.61", "+0.29 | −0.04 | +0.61", hs_healthy,
             "d_fraction", hs, cohort="hscd_reliable", source="data/source_correlations.csv",
             source_fields=dict(embedding="raw", control=""))
    dynamics = one(table("data/source_correlations.csv"), cohort="hscd_reliable", metric="d_fraction", outcome=MSE,
                   embedding="raw", control="")
    low, high = (value(dynamics, f"spearman_ci95_{end}") for end in ("low", "high"))
    a.fact("the dynamics share shows no clear relation to MSE", "95% interval includes zero",
           [low, high], low <= 0 <= high, hs + "; reliable d=64; d_fraction versus combined MSE",
           source=f"{SOURCE_CSV}; data/source_correlations.csv")


def rho_and_limits(a, metrics, groups):
    frozen, healthy = (groups[k] for k in ("frozen_all", "frozen_healthy"))
    named = [r for r in frozen if method(r) in FAMILIES]
    rho = [r for r in named if method(r) == RHO]
    wins = {}
    for field, (direction, _, _) in METRICS.items():
        rows = [r for r in named if value(r, field) is not None]
        if not direction or not rows:
            continue
        optimum = (max if direction == "higher" else min)(vals(rows, field))
        wins[field] = sorted({method(r) for r in rows if value(r, field) == optimum})
    first = [k for k, v in wins.items() if RHO in v]
    a.fact("RhoReg V6.3 is never first on a conventional metric", "zero first places among named methods",
           f"{len(first)} of {len(wins)}: {', '.join(first) or 'none'}", not first,
           FROZEN + "; named methods including no-mining, both V6.3 copy counts; all available conventional metrics, ties included",
           note="Validation MSE is the outcome and is excluded.")
    other_healthy = [r for r in named if r in healthy and method(r) != RHO]
    a.fact("variance is the lowest of the healthy named methods", "lowest family median",
           f"RhoReg {median(vals(rho, VARIANCE)):.2f}; next lowest family median "
           f"{min(median(vals([r for r in other_healthy if method(r) == f], VARIANCE)) for f in {method(r) for r in other_healthy}):.2f}",
           all(median(vals(rho, VARIANCE)) < median(vals([r for r in other_healthy if method(r) == f], VARIANCE))
               for f in {method(r) for r in other_healthy}), FROZEN + "; family medians, healthy named models")
    for copies, quote, claim in (("2", "0.0053, 0.0071 and 0.0146 with two copies", "0.0053 | 0.0071 | 0.0146"),
                                 ("1", "0.0061, 0.0056 and 0.0128 with one", "0.0061 | 0.0056 | 0.0128")):
        group = [one(rho, copies=copies, seed=seed) for seed in (42, 137, 1)]
        a.nums(quote, claim, vals(group, MSE), f"{FROZEN}; named RhoReg copies={copies}, seeds 42, 137, 1 in report order")
    d4 = [r for r in named if method(r) == "SIGReg + D4"]
    sig = [r for r in named if method(r) == "SIGReg"]
    a.limits("SIGReg + D4 (0.0093–0.0104", "0.0093–0.0104", vals(d4, MSE), FROZEN + "; SIGReg + D4")
    a.nums("trained for only 2,100 updates", " | ".join(["2,100"] * len(d4)), vals(d4, "schedule_updates"),
           FROZEN + "; each SIGReg + D4 schedule_updates")
    for copies in ("1", "2"):
        threshold = value(one(rho, copies=copies, seed=1), MSE)
        comparisons = [("SIGReg + D4", d4, "beats seed 1 in both versions", 3)]
        if copies == "2":
            comparisons.append(("SIGReg", sig, "three of SIGReg's six runs beat the two-copy one", 6))
        for family, rows, quote, total in comparisons:
            better = [r["run"] for r in rows if value(r, MSE) < threshold]
            actual = f"{len(better)} of {len(rows)}: {', '.join(better)}; threshold {threshold:.8f}"
            selector = f"{FROZEN}; {family} vs RhoReg seed 1, copies={copies}"
            a.fact(quote, f"3 of {total}", actual, len(better) == 3 and len(rows) == total, selector)
    best = min(frozen, key=lambda r: value(r, MSE))
    a.fact("The best encoder in the table",
           "v65-b2-s42", best["run"], best["run"].startswith("v65-b2-s42-"), FROZEN + "; sort by combined validation MSE")
    a.fact("with a lower regularization weight", "lower λ than RhoReg V6.3",
           [f"best λ={json.loads(one(table(RUNS_CSV), run=best['run'])['criterion_config'])['lam']}",
            f"RhoReg λ values {sorted({json.loads(one(table(RUNS_CSV), run=r['run'])['criterion_config'])['lam'] for r in rho})}"],
           all(json.loads(one(table(RUNS_CSV), run=best['run'])["criterion_config"])["lam"] <
               json.loads(one(table(RUNS_CSV), run=r["run"])["criterion_config"])["lam"] for r in rho),
           "best frozen run; RhoReg V6.3 runs; criterion_config.lam", source=RUNS_CSV)
    a.nums("λ = 0.2", "0.2", json.loads(one(table(RUNS_CSV), run=best["run"])["criterion_config"])["lam"],
           f"run={best['run']}; criterion_config.lam", source=RUNS_CSV)
    a.nums("at 0.0048", "0.0048", value(best, MSE), FROZEN + f"; run={best['run']}")
    best_rho = min(vals(rho, MSE))
    gap = best_rho - value(best, MSE)
    spreads = [max(scores) - min(scores) for copies in ("1", "2")
               if (scores := vals(select(rho, copies=copies), MSE))]
    a.fact("That gap is smaller than the spread between seeds", "best RhoReg gap below its seed spread in both variants",
           f"gap {gap:.6f}; one- and two-copy spreads {spreads[0]:.6f}, {spreads[1]:.6f}",
           0 <= gap < min(spreads), FROZEN + "; best run vs best named RhoReg; within-copy max minus min MSE")
    for family in ("VICReg", "JEPA only"):
        a.nums("VICReg and JEPA only have two seeds each", "2",
               len({r["seed"] for r in frozen if method(r) == family}), FROZEN + f"; {family}, distinct seeds")
    baseline_families = {"VICReg", "SIGReg", "SIGReg + D4", "JEPA only"}
    a.nums("192 of 208 runs", "192 | 208", [sum(method(r) not in baseline_families for r in frozen), len(frozen)],
           FROZEN + "; own variants = complement of four non-RhoReg baseline families")
    runs = table(RUNS_CSV)
    best_count = sum(one(runs, run=r["run"])["argmin_selection_update"] == r["update"] for r in frozen)
    a.fact("Frozen encoders are the best validation checkpoint of each run", "all at logged in-run argmin",
           f"{best_count} of {len(frozen)}", best_count == len(frozen), FROZEN + "; join run to argmin_selection_update",
           source=f"{METRICS_CSV}; {RUNS_CSV}")
    a.fact("The fixed-update cohorts avoid this and give the same direction for rank", "agree on rank direction",
           [f"{cohort} rho={spearman(groups[cohort], RANK):+.3f}" for cohort in ("frozen_healthy", "final_2100", "u3000")],
           all(spearman(groups[c], RANK) > 0 for c in ("frozen_healthy", "final_2100", "u3000")),
           "centered effective rank versus MSE by cohort")
    for cohort, update in (("final_2100", "2100"), ("u3000", "3000")):
        observed = {(r["level"], r["update"]) for r in groups[cohort]}
        a.fact("The fixed-update cohorts avoid this", f"in-run validation rows fixed at update {update}",
               sorted(observed), observed == {("in_run_val", update)}, cohort)
    live = select(metrics, level="in_run_val")
    for field in (ABS_CORR, ENERGY, RANKME):
        a.fact("were never logged during training, so they exist only for the frozen checkpoints",
               "absent from in-run validation CSV",
               f"{len(vals(live, field))} in-run, {len(vals(frozen, field))} frozen, "
               f"{len(vals(select(metrics, level='documented'), field))} documented",
               not vals(live, field), f"all levels, field={field}",
               note="Historical logging outside these exports is unverified; documented baselines are a separate level.")
    a.unknown("Correlation, energy share and uncentered RankMe were never logged during training",
              "The collected in-run exports lack these fields; the tables cannot establish historical logging outside the exports.")
    a.unknown("The W&B histories of the supplied baselines are not readable from here",
              "Access permissions are not recorded in the available tables.")
    a.fact("Only their audited, documented values are used", "supplied runs only at documented level",
           sorted({r["level"] for r in metrics if r["run"].startswith("supplied-")}),
           all(r["level"] == "documented" for r in metrics if r["run"].startswith("supplied-")), "run=supplied-*")
    jepa = [r for r in frozen if method(r) == "JEPA only"]
    sel = FROZEN + "; JEPA only"
    a.limits("centered effective rank 49–52 of 64", "49–52", vals(jepa, RANK), sel)
    a.nums("centered effective rank 49–52 of 64", "64", int(jepa[0]["latent_dim"]), sel)
    a.limits("raw loss 3–8×10⁻⁶", "3–8×10⁻⁶", vals(jepa, LOSS), sel)
    a.nums("total variance around 10⁻⁴", "1×10⁻⁴", median(vals(jepa, VARIANCE)), sel + "; median variance")
    a.limits("worst MSE of any method (0.55–0.63), in", "0.55–0.63", vals(jepa, MSE), sel)
    a.nums("in 3 of 3 runs", "3 | 3",
           [sum(value(r, MSE) > max(vals([z for z in frozen if z not in jepa], MSE)) for r in jepa), len(jepa)], sel)
    base = one(supplied(metrics), run="supplied-no-reg-seed42")
    a.nums("128 dimensions: rank 70.94, channel SD 1.09×10⁻⁶", "128 | 70.94 | 1.09×10⁻⁶",
           [int(base["latent_dim"]), value(base, RANK), value(base, SD)], "level=documented; supplied-no-reg-seed42; pooled")
    low = min(frozen, key=lambda r: value(r, LOSS))
    a.fact("the lowest prediction loss", "a collapsed encoder has lowest raw training loss",
           f"{low['run']}, {low[LOSS]}", low in jepa, FROZEN + "; minimum raw prediction loss")
    a.fact("Judged by prediction loss the collapsed model is the best of all 208",
           "a collapsed encoder wins raw loss among 208", f"{low['run']}; {value(low, LOSS):.6g} across {len(frozen)}",
           len(frozen) == 208 and low in jepa, FROZEN + "; minimum raw prediction loss")
    position = 1 + sum(value(row, RANK) > value(low, RANK) for row in frozen)
    a.fact("judged by rank it is in the top six", "raw-loss winner has centered rank position ≤6",
           f"{low['run']}, rank position {position}", position <= 6, FROZEN + "; same raw-loss winner by centered rank")
    a.nums("the uncentered original gives 1.1", " | ".join(["1.1"] * len(jepa)), vals(jepa, RANKME), sel)
    a.fact("Checking the variance alone also catches this case", "all JEPA-only runs below variance threshold",
           f"maximum {max(vals(jepa, VARIANCE)):.6g}", max(vals(jepa, VARIANCE)) < .01, sel + "; variance <0.01")


def report_inventory(a, metrics, groups):
    a.nums("Three parts of the original hypothesis", "3",
           sum(bool(re.match(r"^\d+\. ", r)) for r in a.section("## Summary")), "numbered items in Summary", source="report.md")
    a.nums("the three strongest findings", "3",
           sum(r.startswith("### ") for r in a.section("## Shortlist:")), "subheadings in Shortlist", source="report.md")
    figure_a = table("figures/data/A_rank_vs_variance.csv")
    figure_a_methods = {method(r) for r in figure_a}
    a.fact("It carries findings 1 and 3 in one picture", "VICReg and JEPA only represented in figure A",
           sorted(figure_a_methods & {"VICReg", "JEPA only"}), {"VICReg", "JEPA only"} <= figure_a_methods,
           "method_family", source="figures/data/A_rank_vs_variance.csv")
    for family, collapsed in (("VICReg", "False"), ("JEPA only", "True")):
        rows = select(groups["frozen_all"], method_family=family)
        a.fact("one collapsed and one at full variance", f"{family} scale_collapsed={collapsed}",
               {r["scale_collapsed"] for r in rows}, all(r["scale_collapsed"] == collapsed for r in rows), FROZEN + f"; {family}")
    live = select(metrics, level="in_run_val")
    collected = json.loads((ROOT / "data/collect_summary.json").read_text())["counts"]["checkpoint"]
    a.fact("Every checkpoint and every metric that exists for it (blank means never recorded)",
           "all collected in-run checkpoints represented",
           f"{len(live)} of {collected} in-run checkpoints; {len(vals(live, ABS_CORR))} with mean absolute correlation",
           len(live) == collected, "level=in_run_val; compare collected checkpoint count",
           source=f"{METRICS_CSV}; data/collect_summary.json",
           note="The CSV establishes availability in the audit, not historical logging outside the collected exports.")
    a.unknown("Headline numbers and the raw record behind each",
              "Some headline values aggregate many runs and are linked to multiple source records.", source="source_manifest.csv; data/key_number_sources.csv")
    runner = (ROOT / "scripts/run_all.sh").read_text(encoding="utf-8")
    builder = (ROOT / "scripts/build_tables.py").read_text(encoding="utf-8")
    a.fact("Rebuilds the statistics and figures from `all_metrics.csv`; `scripts/build_tables.py` builds that file",
           "analysis runner invokes correlations and figures; builder writes all_metrics.csv",
           "run_all.sh runs correlations and figures; build_tables.py references all_metrics.csv",
           all(step in runner for step in ("scripts/correlations.py", " figures ")) and "all_metrics.csv" in builder,
           "stage list and table builder output", source="scripts/run_all.sh; scripts/build_tables.py")


def main():
    audit = Audit()
    metrics = table(METRICS_CSV)
    groups, _ = cohorts(metrics)
    series = history(metrics)
    frozen, healthy = (groups[k] for k in ("frozen_all", "frozen_healthy"))
    summary(audit, groups, series)
    methodology(audit, metrics, groups)
    family_table(audit, metrics, frozen)
    geometry_and_pairs(audit, groups, series)
    mining_and_selection(audit, metrics, groups)
    training(audit, frozen, series)
    agreement_and_sources(audit, healthy, frozen)
    rho_and_limits(audit, metrics, groups)
    report_inventory(audit, metrics, groups)
    csv_write(REPORT_CSV, sorted(audit.results, key=lambda r: r["line"]))
    counts = Counter(r["status"] for r in audit.results)
    print(f"{REPORT_CSV}: {len(audit.results)} claims audited; "
          + ", ".join(f"{counts[k]} {k}" for k in ("ok", "mismatch", "not_checkable")))


if __name__ == "__main__":
    main()
