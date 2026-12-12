"""I/O, predeclared metric directions, and cohort membership for the E1 analysis."""

import csv
import gzip
import hashlib
import io
import json
import math
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent.parent
DATA = ROOT / "data"
BASELINE_DOC = WORKSPACE / "code/wt-hscd/docs/baseline_collapse_report_seed42.md"
V1_DOC = WORKSPACE / "code/wt-hscd/docs/v1_experiment_report.md"
OOD_DOC = WORKSPACE / "code/wt-ood/docs/ood_reference_results.md"
OUTCOMES = ("linear_val_mse", "knn_val_mse", "combined_val_mse")
RANKS = ("rankme_uncentered", "effective_rank_centered")
VARIANCE = "raw_centered_total_variance"
ABS_CORR = "raw_centered_mean_abs_offdiag_correlation"
LOSS = "jepa_loss"
INCOMPLETE = {"v65-b2-s1-l20", "v65-b8-s1-l20"}
ABLATIONS = "RhoReg ablations"
ONE_COPY = "RhoReg V6.3, one copy"
RELATIONAL = "V2.x relational"
REPLICA = "V3–V6.2 replica"
NAME = re.compile(r"(?P<config>.+)-s(?P<seed>\d+)-(?P<hardware>3090|4090|a800|ab200|atm|h20|h200|l20|tmulti)")

# name -> (conventional direction, Pearson transform, counterexample margin)
METRICS = {}


def metrics(names, direction=None, transform="linear", margin=None):
    for name in names.split():
        METRICS[name] = direction, transform, margin


metrics("rankme_uncentered effective_rank_centered normalized_rankme_uncentered normalized_effective_rank "
        "raw_centered_covariance_effective_rank standardized_centered_effective_rank "
        "normalized_covariance_effective_rank normalized_standardized_effective_rank "
        "raw_centered_covariance_participation_ratio standardized_centered_correlation_participation_ratio "
        "isotropy standardized_isotropy panel_raw_centered_effective_rank", "higher", margin=1.25)
metrics("raw_centered_total_variance raw_centered_channel_sd_mean raw_centered_channel_sd_median "
        "raw_centered_channel_sd_min raw_centered_channel_sd_max panel_raw_total_variance", "higher", "log10", 1.25)
metrics("raw_centered_energy_share", "higher")
metrics("raw_centered_mean_abs_offdiag_correlation raw_centered_rms_offdiag_correlation "
        "raw_centered_offdiag_covariance_energy raw_centered_offdiag_covariance_energy_scale_free "
        "raw_centered_covariance_top1_share", "lower", margin=1.25)
metrics("jepa_loss jepa_loss_normalized jepa_loss_h4 jepa_loss_h8 jepa_loss_h16", "lower", "log10", 1.5)
metrics("raw_centered_covariance_condition_number", transform="log10")
metrics("latent_std_mean latent_std_min latent_std_max", "higher", "log10", 1.25)
metrics("training_geometry_loss training_total_loss", transform="log10")
metrics("raw_centered_channel_sd_cv raw_centered_channels_sd_lt_1e_3 "
        "raw_centered_covariance_sphericity raw_mean_norm raw_median_row_norm raw_median_pair_distance "
        "panel_a_fraction panel_d_fraction panel_p_fraction")
metrics("panel_total_trace panel_a_trace panel_d_trace panel_p_trace")
for h in (4, 8, 16):
    metrics(f"panel_tau_h{h} panel_tau_null_mean_h{h}")


def csv_write(path, rows, fields=()):
    ordered = dict.fromkeys(fields)
    for row in rows:
        ordered.update(dict.fromkeys(row))
    def write(handle):
        writer = csv.DictWriter(handle, fieldnames=list(ordered), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    if str(path).endswith(".gz"):
        with (ROOT / path).open("wb") as raw:
            with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
                with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as handle:
                    write(handle)
    else:
        with (ROOT / path).open("w", newline="", encoding="utf-8") as handle:
            write(handle)


def csv_read(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(ROOT / path, "rt", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def json_write(path, data):
    (ROOT / path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def relative(path):
    return str(path.relative_to(WORKSPACE))


def local_source(path):
    assert path.resolve().is_relative_to(WORKSPACE)
    for part in path.resolve().relative_to(WORKSPACE).parts:
        assert not (part.startswith(("team-", "official_test", "diag-test-", "diag-val-test-gap"))
                    or part in {"score_inputs", "sealed", "test-readout"})
    data = path.read_bytes()
    return data, {"source": relative(path), "source_sha256": hashlib.sha256(data).hexdigest(),
                  "source_bytes": len(data)}


def raw_records():
    """Verify both development file hashes before dropping a copied export."""
    bundles = defaultdict(list)
    for path in sorted(DATA.glob("raw_*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                assert "test" not in line.lower(), path
                row = json.loads(line)
                bundles[row["run"], row["host"]].append(row)
    summary = json.loads((DATA / "collect_summary.json").read_text())
    copies = summary["hosts"]["SHHPC-colin"]["best_updates_from_identical_exports"]
    for copy in copies:
        run = copy["run"]
        original = copy["best_update_evidence"]["host"]
        old = {r["kind"]: r for r in bundles.pop((run, "SHHPC-colin"))}
        new = {r["kind"]: r for r in bundles[run, original]}
        assert "checkpoint" not in old
        for kind in ("source_sha256", "source_bytes"):
            assert old["frozen"][kind] == new["frozen"][kind], run
            assert old["frozen"]["development_source"][kind] == new["frozen"]["development_source"][kind], run
        assert old["frozen"]["best_update"] == new["frozen"]["best_update"] == copy["best_update"]
    assert len({run for run, _ in bundles}) == len(bundles)
    return [r for key in sorted(bundles) for r in bundles[key]], copies


class Manifest:
    """Aggregate roles and updates without repeating the same file."""

    def __init__(self):
        self.files = {}

    def add(self, source, kind, *, level=None, update=None, run=None, host=None):
        if not source:
            return
        host = host or source.get("host", "local")
        path = source["source"]
        file = self.files.setdefault((host, path), {
            "host": host, "path": path, "sha256": source["source_sha256"], "bytes": source["source_bytes"],
            "run": set(), "level": set(), "update": set(), "record_kind": set(),
        })
        assert (file["sha256"], file["bytes"]) == (source["source_sha256"], source["source_bytes"])
        for key, value in (("run", run or source.get("run")), ("level", level), ("update", update),
                           ("record_kind", kind)):
            if value is not None:
                file[key].add(value)

    def rows(self):
        return [{k: "|".join(map(str, sorted(v))) if isinstance(v, set) else v for k, v in row.items()}
                for _, row in sorted(self.files.items())]

    def extend(self, path, rows):
        combined = {(r["host"], r["path"]): r for r in rows + self.rows()}
        csv_write(path, [r for _, r in sorted(combined.items())], MANIFEST_FIELDS)


MANIFEST_FIELDS = ("run", "level", "update", "host", "path", "sha256", "bytes", "record_kind")


def ood_inventory():
    data, source = local_source(OOD_DOC)
    inventory = {}
    for line_no, line in enumerate(data.decode().splitlines(), 1):
        if not line.startswith("|") or "/checkpoints/active_matter_v2_1/" not in line:
            continue
        cells = [x.strip() for x in line.strip("|").split("|")]
        if cells[1] not in {"primary", "replicate", "original V6.3"}:
            continue
        name = cells[-1].strip("`").rsplit("/", 1)[-1]
        inventory[name] = {"role": cells[1], "host": cells[2], "line": line_no}
    assert len(inventory) == 13 and sum(r["role"] == "replicate" for r in inventory.values()) == 2
    return inventory, source


def eligible(row):
    return row["run_complete"] == "True" and row["architecture"] == "v2.1+" and row["latent_dim"] == "64"


def checkpoints(rows, dimension="64"):
    by_run = defaultdict(list)
    for row in rows:
        if (row["run_complete"] == "True" and row["architecture"] == "v2.1+"
                and row["latent_dim"] == dimension and row["level"] == "in_run_val"):
            by_run[row["run"]].append(row)
    return by_run


def cohorts(rows):
    # Stage 2 persisted the audited role and host, so table-only analysis does
    # not need to reopen the original OOD experiment report.
    inventory = {r["run"]: {"role": r["matched_s137_inventory_role"], "host": r["host"]}
                 for r in csv_read("data/runs.csv") if r["matched_s137_inventory_role"]}
    frozen = [r for r in rows if eligible(r) and r["level"] == "frozen_dev"]
    checkpoints = [r for r in rows if eligible(r) and r["level"] == "in_run_val"]
    final = [r for r in checkpoints if r["schedule_updates"] == r["update"] == "2100"]
    u3000 = [r for r in checkpoints if r["schedule_updates"] == "3150" and r["update"] == "3000"]
    candidates = [r for r in u3000 if r["copies"] == "1" and r["seed"] == "137"]
    replicates = [r for r in candidates if inventory.get(r["run"], {}).get("role") == "replicate"]
    matched = [r for r in candidates if r not in replicates]
    for r in candidates:
        if r["run"] in inventory:
            assert inventory[r["run"]]["host"] == r["host"]
    assert len(replicates) == sum(r["role"] == "replicate" for r in inventory.values())
    assert len({r["config_id"] for r in matched}) == len(matched)
    allowed = {"JEPA only", "VICReg", "SIGReg", ONE_COPY, ABLATIONS}
    result = {"frozen_all": frozen, "frozen_healthy": [r for r in frozen if r["scale_collapsed"] == "False"],
              "final_2100": final, "u3000": u3000, "matched_s137": matched,
              "matched_s137_method_set": [r for r in matched if r["method_family"] in allowed]}
    for family in sorted({r["method_family"] for r in frozen}):
        result[f"within_family:{family}"] = [r for r in frozen if r["method_family"] == family]
    return result, replicates


def value(row, field):
    entry = row.get(field)
    if entry is None or entry == "":
        return None
    numeric = float(entry)
    return numeric if math.isfinite(numeric) else None


def safe_ratio(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator else None
