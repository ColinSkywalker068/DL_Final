"""Publish completed V7 OOD run artifacts and their current evaluation status."""

import argparse
import csv
import gzip
import hashlib
import json
import shutil
import subprocess
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def copy_available(source, destination, names):
    for name in names:
        if (source / name).is_file():
            copy(source / name, destination / name)


def read_tsv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_manifest(directory):
    files = sorted(path for path in directory.rglob("*") if path.is_file() and path.name != "MANIFEST.sha256")
    (directory / "MANIFEST.sha256").write_text("".join(
        f"{sha256(path)}  {path.relative_to(directory)}\n" for path in files
    ))


def archive_reference_hscd(workspace, destination):
    source = workspace / "logs/hscd-v7-2026-12-12"
    reference = workspace / "logs/hscd-comparison-2026-12-12/raw/ood/ood-v63-full-s137"
    for label in ("v7-s137", "v7-s42", "v7-s1"):
        copy_available(source / "raw" / label, destination / "raw" / label, ("hierarchy.json", "panel.npz"))
    copy_available(reference, destination / "raw/ood-v63-full-s137", ("hierarchy.json", "panel.npz"))
    for path in (source / "report").iterdir():
        if path.is_file():
            copy(path, destination / "report" / path.name)
    copy_available(source, destination, ("runs.json", "report.py", "run.sbatch", "build.sbatch",
                                            "cpu_subset.json", "cpu_other_seeds.json", "cpu_subset.py", "report_cpu.py"))
    for path in (source / "cpu_report").iterdir():
        if path.is_file():
            copy(path, destination / "cpu_report" / path.name)
    copy(source / "verification.log", destination / "verification.txt")
    write_manifest(destination)


def archive_run(run, destination):
    copy(run / "submission.json", destination / "submission.json")
    if not (run / "DONE").is_file():
        return {}
    done = read_json(run / "DONE")
    if done["update"] != 3000:
        raise ValueError(f"Unexpected training endpoint for {run.name}: {done['update']}")
    checkpoint = run / "best-encoder.pth"
    digest = sha256(checkpoint)
    copy_available(run, destination, ("best-encoder.pth", "run.json", "DONE", "resubmits.json"))
    for pattern in ("validation-*.json", "panel/*.json", "replicas/*.json"):
        for path in run.glob(pattern):
            copy(path, destination / path.relative_to(run))

    training = destination / "training.jsonl.gz"
    if not training.is_file():
        with (run / "training.jsonl").open("rb") as source, training.open("wb") as output:
            with gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as compressed:
                shutil.copyfileobj(source, compressed)
    with (run / "training.jsonl").open() as source:
        validation = [line for line in source if json.loads(line).get("event") == "validation"]
    (destination / "packed_validation.jsonl").write_text("".join(validation))
    best = min(map(json.loads, validation), key=lambda row: row["selection_mse"])
    record = {
        "selected_update": best["update"], "best_packed_mse": best["selection_mse"],
        "endpoint_packed_mse": done["metrics"]["validation"]["selection_mse"],
        "gpu_hours": done["metrics"]["stop"]["total_gpu_hours"], "encoder_sha256": digest,
        "pack_sha256": read_json(run / "run.json")["pack_identity"],
    }

    evaluation = run / "eval"
    target = destination / "eval"
    if (evaluation / "EVAL_DONE").is_file():
        if (evaluation / ".development.encoder").read_text().strip() != digest:
            raise ValueError(f"Development evaluation checkpoint mismatch: {run.name}")
        copy_available(evaluation, target, ("development.json", "development.npz", "fingerprint.json",
                                             "panel_J32.json", "EVAL_DONE", ".development.encoder",
                                             ".fingerprint.encoder", ".panel_J32.encoder"))
        report = read_json(evaluation / "development.json")
        panel = read_json(evaluation / "panel_J32.json")
        if panel["update"] != best["update"]:
            raise ValueError(f"Validation panel checkpoint mismatch: {run.name}")
        record.update(val_linear=report["linear"]["mse"], val_knn=report["knn"]["mse"],
                      val_mean=report["selection_mse"], panel_rank=panel["geometry"]["effective_rank"],
                      panel_variance=panel["geometry"]["total_variance"])
        record.update({f"panel_{key}_fraction": value for key, value in panel["composition"]["fractions"].items()})
        lag16 = next(point for point in panel["lag_curve"] if point["horizon"] == 16)
        record["panel_lag16_excess"] = lag16["tau"] - lag16["null_mean"]

    if (evaluation / "official_test.txt").is_file():
        archive_hash = sha256(run / "team.npz")
        receipt = (evaluation / "official_test.txt").read_text()
        if (evaluation / ".official.encoder").read_text().strip() != digest or f"file {archive_hash[:12]}" not in receipt:
            raise ValueError(f"Official test receipt mismatch: {run.name}")
        copy(run / "team.npz", destination / "team.npz")
        copy_available(evaluation, target, ("official_val.txt", "official_test.txt", ".official.encoder"))
        val_row = (evaluation / "official_val.txt").read_text().splitlines()[2].split()
        test_row = receipt.splitlines()[2].split()
        record.update(official_val=(float(val_row[4]) + float(val_row[8])) / 2,
                      test_linear=float(test_row[4]), test_knn=float(test_row[8]),
                      test_mean=(float(test_row[4]) + float(test_row[8])) / 2, archive_sha256=archive_hash)

    hscd = evaluation / "hscd" / run.name
    if (hscd / "hierarchy.json").is_file():
        report = read_json(hscd / "hierarchy.json")
        if report["checkpoint_sha256"] != digest or report["checkpoint_update"] != best["update"]:
            raise ValueError(f"HSCD checkpoint mismatch: {run.name}")
        copy_available(hscd, target / "hscd", ("hierarchy.json", "panel.npz"))
        cross = report["raw"]["balanced"]["cross_view"]
        record.update({f"hscd_{key}_fraction": value for key, value in cross["fractions"].items()})
        record.update({f"hscd_{key}_trace": value for key, value in cross["traces"].items()})
        record["hscd_rank"] = report["raw"]["balanced"]["effective_rank"]
        record["hscd_lag16_excess"] = next(point["excess"] for point in report["lag"] if point["horizon"] == 16)
    return record


def write_scores(output, rows):
    names = ("No future relation", "No replica relation", "No trajectory relation", "No view relation")
    lines = ["# V7 OOD ablation scores", "", "Lower MSE is better. Test means average the two printed official scores.", "",
             "| Ablation | Selected update | Val linear | Val kNN | Val mean | Test linear | Test kNN | Test mean | HSCD |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for name, row in zip(names, rows):
        metrics = [f"{row[key]:.5f}" if key in row else "—" for key in
                   ("val_linear", "val_knn", "val_mean", "test_linear", "test_knn", "test_mean")]
        lines.append("| " + " | ".join([name, str(row.get("selected_update", "—")), *metrics, row["hscd_state"]]) + " |")
    lines.extend(["", "The original V7 seed-137 official test mean was 0.00910. The ablation scores are single-seed comparisons.",
                  "", "## Validation panel collapse diagnostics", "",
                  "The 32-pair validation panel measures augmentation (A), dynamics (D), and between-trajectory (P) variance.", "",
                  "| Ablation | Total variance | Effective rank | A share | D share | P share | Lag-16 excess |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for name, row in zip(names, rows):
        metrics = [f"{row[key]:.4f}" if key in row else "—" for key in ("panel_variance", "panel_rank")]
        metrics += [f"{row[key]:.2%}" if key in row else "—" for key in ("panel_A_fraction", "panel_D_fraction", "panel_P_fraction")]
        metrics.append(f"{row['panel_lag16_excess']:.4f}" if "panel_lag16_excess" in row else "—")
        lines.append("| " + " | ".join([name, *metrics]) + " |")
    lines.extend(["", "## Train-only HSCD", "",
                  "Shares use the group-balanced cross-view covariance estimator on the full four-view panel.", "",
                  "| Ablation | Group physics | Fingerprint | Dynamics | Augmentation | Effective rank | Lag-16 excess |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    reference = read_json(output.parent / "hscd/raw/v7-s137/hierarchy.json")
    balanced = reference["raw"]["balanced"]
    fractions = balanced["cross_view"]["fractions"]
    reference_lag = next(point["excess"] for point in reference["lag"] if point["horizon"] == 16)
    reference_metrics = [f"{fractions[key]:.2%}" for key in ("grp", "fp", "D", "A")]
    reference_metrics.extend([f"{balanced['effective_rank']:.2f}", f"{reference_lag:.4f}"])
    lines.append("| V7 reference | " + " | ".join(reference_metrics) + " |")
    for name, row in zip(names, rows):
        metrics = [f"{row[key]:.2%}" if key in row else "—" for key in
                   ("hscd_grp_fraction", "hscd_fp_fraction", "hscd_D_fraction", "hscd_A_fraction")]
        metrics.append(f"{row['hscd_rank']:.2f}" if "hscd_rank" in row else "—")
        metrics.append(f"{row['hscd_lag16_excess']:.4f}" if "hscd_lag16_excess" in row else "—")
        lines.append("| " + " | ".join([name, *metrics]) + " |")
    lines.extend(["", "[Run table and job IDs](runs.csv) · [Original V7 score](../../official-test.txt) · [Reference HSCD report](../hscd/report/README.md)"])
    (output / "scores.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/v7/analysis"))
    args = parser.parse_args()
    workspace, destination = args.workspace, args.output
    archive_reference_hscd(workspace, destination / "hscd")
    output = destination / "ablations"
    output.mkdir(parents=True, exist_ok=True)
    logs = workspace / "logs"
    job_files = ("ood7-experiment-jobs.tsv", "ood7-evaluation-jobs.tsv", "ood7-test-jobs.tsv")
    copy_available(logs, output, job_files)
    training, evaluations, tests = (read_tsv(logs / name) for name in job_files)
    job_ids = [row["job_id"] for row in training] + [row["evaluation_job"] for row in evaluations] + [row["test_job"] for row in tests]
    accounting = subprocess.check_output(["sacct", "-X", "-j", ",".join(job_ids), "-nP", "-o", "JobID,State,Elapsed,ExitCode,AllocTRES"], text=True)
    (output / "sacct.tsv").write_text("JobID\tState\tElapsed\tExitCode\tAllocTRES\n" + accounting.replace("|", "\t"))
    states = {line.split("|")[0]: line.split("|")[1] for line in accounting.splitlines() if line}
    rows = []
    for experiment in training:
        name = experiment["name"]
        run = workspace / "checkpoints/active_matter_v2_1" / name
        probe = next(row["evaluation_job"] for row in evaluations if row["experiment"] == name and row["evaluation"] == "linear-knn-panel-fingerprint")
        hscd = [row["evaluation_job"] for row in evaluations if row["experiment"] == name and row["evaluation"].startswith("full-HSCD")][-1]
        test = next(row["test_job"] for row in tests if row["experiment"] == name)
        row = {"rank": experiment["rank"], "run": name, "variant": experiment["variant"], "seed": experiment["seed"]}
        for stage, job in (("train", experiment["job_id"]), ("probe", probe), ("hscd", hscd), ("test", test)):
            row.update({f"{stage}_job": job, f"{stage}_state": states.get(job, "UNKNOWN")})
        row.update(archive_run(run, output / name))
        rows.append(row)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_scores(output, rows)
    data = workspace / "data"
    files = (data / "active_matter_v2_1_pack/meta.json", data / "v2_4_obs/train-observations.npz", Path("instructions/score.py"))
    (output / "data-sha256.txt").write_text("".join(f"{sha256(path)}  {path}\n" for path in files))
    write_manifest(output)


if __name__ == "__main__":
    main()
