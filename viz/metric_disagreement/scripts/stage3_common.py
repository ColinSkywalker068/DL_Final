"""Shared plot selections and tabular identities."""

from analysis_common import ABS_CORR, LOSS, ONE_COPY, OUTCOMES, VARIANCE, csv_read, value

RANK = "effective_rank_centered"
PR = "raw_centered_covariance_participation_ratio"
SD = "raw_centered_channel_sd_median"
ENERGY = "raw_centered_energy_share"
TOP1 = "raw_centered_covariance_top1_share"
NORMALIZED = "jepa_loss_normalized"
MSE = OUTCOMES[-1]
MINING_OFF = "RhoReg without mining"
RHO = "RhoReg V6.3"
FAMILIES = ("VICReg", "SIGReg", "SIGReg + D4", RHO, MINING_OFF, "JEPA only")
FAMILY_METRICS = (RANK, "rankme_uncentered", VARIANCE, SD, ABS_CORR, "isotropy", ENERGY,
                  LOSS, NORMALIZED, *OUTCOMES)
STATS_METRICS = (RANK, "rankme_uncentered", PR, VARIANCE, ABS_CORR, LOSS, NORMALIZED)
F_METRICS = ((RANK, "Effective rank", "higher"), (VARIANCE, "Total variance", "higher"),
             (ABS_CORR, "Redundancy", "lower"), (LOSS, "Prediction loss", "lower"),
             (MSE, "Validation MSE", "lower"))
F_RUNS = ("oodref-r4-jepaonly-s137-l20", "oodref-r3-vicreg-s137-ab200",
          "oodref-r2-sigreg-s137-atm", "sigreg-d4-s137-a800", "v65-a1-s137-a800")
S1_RUNS = (*F_RUNS, "oodref-r5-nominer-s137-l20")
S1_FRACTIONS = ("grp_fraction", "fp_fraction", "d_fraction", "a_fraction")
S1_VALIDATION = (VARIANCE, RANK, MSE)
H_PAIRS = (("v65-a7-s42-l20", "v63-s42-a800"), ("v65-a7-s137-tmulti", "v63-s137-l20"),
           ("v65-a7-s1-tmulti", "v63-s1-a800"), ("oodref-r5-nominer-s137-l20", "v65-a1-s137-a800"))
H_METRICS = ((RANK, "Effective rank"), (VARIANCE, "Total variance"), (SD, "Median channel SD"),
             (ABS_CORR, "Mean |off-diagonal correlation|"), (LOSS, "Prediction loss"),
             (MSE, "Validation MSE"))
G_RUNS = (("v63base-jepaonly-s42-l20", "oodref-r4-jepaonly-s137-l20"),
          ("v63base-vicreg-s42-a800", "oodref-r3-vicreg-s137-a800", "oodref-r3-vicreg-s137-ab200"),
          ("v63base-sigreg-s42-l20", "oodref-r2-sigreg-s137-atm", "sigreg-u3036-s42-h20"),
          ("v63-s42-a800", "v63-s137-l20", "v63-s1-a800"))
FIGURE_NAMES = ("A_rank_vs_variance", "A2_supplied_baselines", "B_rank_vs_mse", "C_variance_vs_mse",
                "D_loss_vs_mse", "E_metric_agreement", "F_ranking_reversal", "G_training_curves",
                "H_metric_twins", "S1_variance_sources", "S2_fingerprint_vs_mse", "I_selection_regret")
REGRET_CSV = "data/selection_regret.csv"
REGRET_COHORTS = ("final_2100", "u3000")
REGRET_METRICS = ((RANK, "Effective rank"), (VARIANCE, "Total variance"),
                  (LOSS, "Raw prediction loss"), (NORMALIZED, "Normalized prediction loss"))
IDENTITY = ("run", "level", "update", "host", "seed", "method_family", "config_id", "copies")


def method(row):
    if row["run"].startswith(("v65-a7-", "oodref-r5-nominer-")):
        return MINING_OFF
    family = row["method_family"]
    return RHO if family == ONE_COPY else family


def one(rows, **filters):
    row, = [r for r in rows if all(r.get(key) == str(val) for key, val in filters.items())]
    return row


def run_row(rows, run, level="frozen_dev", **filters):
    return one(rows, run=run, level=level, **filters)


def supplied(rows):
    return [r for r in rows if r["level"] == "documented" and r["run"].startswith("supplied-")
            and r["representation"] == "pooled" and r[MSE]]


def point(row, *fields):
    return {**{key: row[key] for key in IDENTITY}, "method": method(row),
            **{field: row[field] for field in fields}}


def ordered(rows, field, direction):
    sign = -1 if direction == "higher" else 1
    return sorted((r for r in rows if value(r, field) is not None),
                  key=lambda r: (sign * value(r, field), int(r["update"]), r["run"]))


def h_rows(rows, pair, field):
    if field == ABS_CORR:
        return [run_row(rows, run) for run in pair]
    return [run_row(rows, run, level="in_run_val", update=3000) for run in pair]


def healthy_correlation(field, source="correlations.csv"):
    fields = {"embedding": "raw", "control": ""} if source.startswith("data/") else {}
    return one(csv_read(source), cohort="frozen_healthy", metric=field, outcome=MSE, **fields)
