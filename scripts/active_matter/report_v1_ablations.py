"""Audit the seed-42 ablations and report their saved frozen-encoder results."""

import argparse
from copy import deepcopy
from hashlib import file_digest
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from instructions import score


plt.switch_backend("Agg")
ABLATIONS = {"V1.0": None, "A1": "observation", "A2": "diversity", "A3": "scale"}
COLORS = {"V1.0": "#263650", "A1": "#087e77", "A2": "#914ea2", "A3": "#b74e15"}
LOW_STD = 0.001


def read_json(path):
    return json.loads(path.read_text())


def audit_run(label, run, reference):
    import torch

    metadata = read_json(run / "run.json")
    expected = deepcopy(reference["config"])
    removed = ABLATIONS[label]
    if removed:
        expected["loss"][removed] = 0.0
        expected["name"] = f"revised-v1-{label.lower()}"
    if metadata["config"] != expected or metadata["seed"] != 42:
        raise ValueError(f"{label} differs from the completed V1.0 configuration beyond its assigned change")
    for key in ("stats", "manifest", "params", "encoder_params"):
        if metadata[key] != reference[key]:
            raise ValueError(f"{label} differs from V1.0 in {key}")

    budget = expected["train"]["updates"]
    interval = expected["train"]["validation_every"]
    validation = {
        update: read_json(run / f"validation-{update:06d}.json")
        for update in sorted({*range(interval, budget, interval), budget})
    }
    selected = min(validation, key=lambda update: (validation[update]["selection_mse"], update))
    latest = torch.load(run / "latest.pth", map_location="cpu", weights_only=False)
    best = torch.load(run / "best-encoder.pth", map_location="cpu", weights_only=False)
    if (latest["update"], latest["best"]["last_validation"], latest["best"]["update"]) != (
        budget, budget, selected,
    ):
        raise ValueError(f"{label} has an incomplete training budget or inconsistent checkpoint selection")
    if (best["update"], best["validation"], latest["best"]["score"]) != (
        selected, validation[selected], validation[selected]["selection_mse"],
    ):
        raise ValueError(f"{label} encoder does not match its best validation result")
    for checkpoint in (latest, best):
        if checkpoint["seed"] != 42 or checkpoint["config"] != expected:
            raise ValueError(f"{label} checkpoint configuration differs from run metadata")
    with (run / "training.jsonl").open() as handle:
        rows = [json.loads(line) for line in handle]
    training = {row["update"]: row for row in rows}
    if set(training) != set(range(1, budget + 1)):
        raise ValueError(f"{label} training log does not cover all {budget:,} updates")
    return {
        "config": expected, "selected_update": selected, "validation": validation,
        "training": dict(sorted(training.items())), "wandb_id": latest["wandb_id"],
    }


def test_result(run):
    lines = (run / "stage2-test.txt").read_text().splitlines()
    receipt = next(line.split() for line in lines if line.startswith("receipt team.npz "))
    if (receipt[3], receipt[5], receipt[7], receipt[9]) != (
        score.fingerprint(run / "team.npz"), score.fingerprint(score.__file__), "4", "64",
    ):
        raise ValueError(f"Scorer receipt disagrees with archive or scorer for {run}")
    row = next(fields for fields in map(str.split, lines) if fields and Path(fields[0]).name == "team.npz")
    return {"linear": list(map(float, row[2:5])), "knn": list(map(float, row[6:9]))}


def rankme(singular):
    positive = singular[singular > 0]
    if not len(positive):
        return 0.0
    probability = positive / positive.sum()
    return float(np.exp(-np.dot(probability, np.log(probability))))


def pr(correlation):
    square_sum = np.square(correlation).sum()
    return float(np.trace(correlation) ** 2 / square_sum) if square_sum else 0.0


def raw_geometry(features):
    """Population of validation windows, using sample covariance and raw encoder latents."""
    z = features.astype(np.float64)
    if z.shape != (1776, 64) or not np.isfinite(z).all():
        raise ValueError("Expected 1,776 finite raw validation embeddings of width 64")
    centered = z - z[:1]
    centered -= centered.mean(axis=0)
    covariance = centered.T @ centered / (len(z) - 1)
    std = np.sqrt(covariance.diagonal())
    denominator = np.outer(std, std)
    correlation = np.divide(covariance, denominator, out=np.zeros_like(covariance), where=denominator > 0)
    singular = np.linalg.svd(centered, compute_uv=False)
    eigenvalues = np.square(singular) / (len(z) - 1)
    total_variance = eigenvalues.sum()
    total_energy = np.square(z).sum()
    summary = {
        "rankme": rankme(singular), "correlation_pr": pr(correlation),
        "std_min": float(std.min()), "std_median": float(np.median(std)), "std_max": float(std.max()),
        "low_std_count": int((std < LOW_STD).sum()),
        "energy_fraction": float(np.square(centered).sum() / total_energy) if total_energy else 0.0,
        "top_eigenvalue_share": float(eigenvalues[0] / total_variance) if total_variance else 0.0,
        "mean_abs_offdiag_correlation": float(np.abs(correlation[np.triu_indices(len(std), 1)]).mean()),
    }
    return summary, {"covariance": covariance, "correlation": correlation, "eigenvalues": eigenvalues, "std": std}


def geometry_history(run, config):
    train = config["train"]
    updates = [1, *range(train["diagnostic_every"], train["updates"] + 1, train["diagnostic_every"])]
    history = {}
    for branch in ("context", "h4"):
        snapshots = []
        for update in updates:
            with np.load(run / "geometry" / f"{update:06d}" / f"{branch}-v1.npz") as data:
                std = data["std"]
                snapshots.append({
                    "update": update, "rankme": rankme(np.sqrt(data["eigenvalues"])),
                    "pr": pr(data["correlation"]), "median_variance": float(np.median(std ** 2)),
                    "std_median": float(np.median(std)), "low_std_count": int((std < LOW_STD).sum()),
                })
        history[branch] = snapshots
    return history


def finish_plot(fig, out, labels):
    handles = [Line2D([], [], color=COLORS[label], label=label) for label in labels]
    fig.legend(handles=handles, loc="upper center", ncols=len(handles), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def training_plots(results, out):
    losses = (
        ("jepa", "JEPA prediction", "jepa"),
        ("present", "Present observation", "observation"),
        ("future", "Future observation", "observation"),
        ("scale", "Scale penalty", "scale"),
        ("diversity", "Diversity penalty", "diversity"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for ax, (loss, title, weight) in zip(axes.flat, losses):
        for label, result in results.items():
            if not result["config"]["loss"][weight]:
                continue
            updates = list(result["training"])
            values = [row[loss] for row in result["training"].values()]
            ax.plot([updates[min(k + 25, len(values)) - 1] for k in range(0, len(values), 25)],
                    [np.median(values[k:k + 25]) for k in range(0, len(values), 25)],
                    color=COLORS[label])
        ax.set(title=title, xlabel="Optimizer update", ylabel="Loss, 25-update median")
        ax.set_yscale("symlog", linthresh=1e-5)
    axes.flat[-1].axis("off")
    finish_plot(fig, out / "training-losses.png", results)

    fig, axes = plt.subplots(4, 3, figsize=(12, 10))
    for label, result in results.items():
        color = COLORS[label]
        val = result["validation"]
        for ax, title, values in (
            (axes[0, 0], "Ridge validation MSE", [r["linear"]["mse"] for r in val.values()]),
            (axes[0, 1], "kNN validation MSE", [r["knn"]["mse"] for r in val.values()]),
            (axes[0, 2], "Checkpoint selection MSE", [r["selection_mse"] for r in val.values()]),
        ):
            ax.plot(list(val), values, ".-", color=color)
            ax.set_title(title)
        for branch, snapshots in result["geometry_history"].items():
            for ax, title, key in (
                (axes[1, 0], "Centered RankMe", "rankme"),
                (axes[1, 1], "Correlation PR (stabilized)", "pr"),
                (axes[1, 2], "Median coordinate variance", "median_variance"),
                (axes[3, 1], "Coordinates with std < 0.001", "low_std_count"),
            ):
                ax.plot([r["update"] for r in snapshots], [r[key] for r in snapshots],
                        "-" if branch == "context" else "--", color=color)
                ax.set_title(title)
        for ax, title, key in (
            (axes[2, 0], "Semantic latent grad norm", "grad/semantic"),
            (axes[2, 1], "Geometry latent grad norm", "grad/geometry"),
            (axes[2, 2], "Geometry / semantic norm", "grad/geometry_to_semantic"),
            (axes[3, 0], "Semantic–geometry grad cosine", "grad/cosine"),
            (axes[3, 2], "Global grad norm before clipping", "grad_norm"),
        ):
            points = [(update, row[key]) for update, row in result["training"].items()
                      if "grad/semantic" in row]
            ax.plot(*zip(*points), color=color)
            ax.set_title(title)
    axes[1, 2].set_yscale("symlog", linthresh=1e-8)
    for ax in axes[2]:
        ax.set_yscale("symlog", linthresh=1e-6)
    for ax in axes.flat:
        ax.set_xlabel("Optimizer update")
    finish_plot(fig, out / "training-dynamics.png", results)


def geometry_plots(arrays, out):
    fig, axes = plt.subplots(2, len(arrays), squeeze=False, figsize=(3 * len(arrays) + 1, 6),
                             layout="constrained")
    for row, (key, limit) in enumerate((
        ("covariance", max(np.abs(a["covariance"]).max() for a in arrays.values()) or 1.0),
        ("correlation", 1.0),
    )):
        for col, (label, data) in enumerate(arrays.items()):
            ax = axes[row, col]
            image = ax.imshow(data[key], cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest")
            ax.set(title=f"{label} {key}", xlabel="Latent coordinate", ylabel="Latent coordinate")
        fig.colorbar(image, ax=axes[row], shrink=.8)
    fig.savefig(out / "covariance.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for label, data in arrays.items():
        values = data["eigenvalues"]
        fraction = values / values.sum() if values.sum() else values
        for ax, spectrum, ylabel in zip(axes, (values, fraction), ("Covariance eigenvalue", "Fraction of total variance")):
            ax.plot(np.arange(1, len(values) + 1), spectrum, color=COLORS[label])
            ax.set(xlabel="Eigenvalue index", ylabel=ylabel)
            ax.set_yscale("symlog", linthresh=1e-12)
    finish_plot(fig, out / "eigenspectra.png", arrays)


def scientific_interpretation(results):
    full = results["V1.0"]
    lines = []
    for label, removed in list(ABLATIONS.items())[1:]:
        ablation = results[label]
        geometry, base = ablation["geometry"], full["geometry"]
        val = ablation["validation"][ablation["selected_update"]]
        base_val = full["validation"][full["selected_update"]]
        ridge, knn = (val[k]["mse"] - base_val[k]["mse"] for k in ("linear", "knn"))
        recovery = (f"Validation Ridge and kNN mean MSE changed by {ridge:+.5f} and {knn:+.5f}, respectively.")
        if ridge > 0 and knn > 0:
            recovery += " Both probes recovered the parameters less accurately."
        elif ridge < 0 and knn < 0:
            recovery += " Both probes recovered the parameters more accurately."
        spread = (f"RankMe changed from {base['rankme']:.2f} to {geometry['rankme']:.2f} and "
                  f"correlation PR from {base['correlation_pr']:.2f} to {geometry['correlation_pr']:.2f}.")
        if removed == "observation":
            text = f"{recovery} {spread}"
            if ridge > 0 and knn > 0 and geometry["correlation_pr"] > base["correlation_pr"]:
                text += " The observation paths improved parameter recovery in V1.0 while increasing redundancy by PR."
        elif removed == "diversity":
            text = (f"{spread} The leading covariance direction carried {geometry['top_eigenvalue_share']:.2%} "
                    f"of variance, compared with {base['top_eigenvalue_share']:.2%} in V1.0. {recovery}")
            if geometry["correlation_pr"] < base["correlation_pr"] and geometry["rankme"] < base["rankme"]:
                text += " The PR penalty preserved a broader distribution of latent directions in V1.0."
        else:
            relative_std = geometry["std_median"] / base["std_median"]
            text = (f"Removing explicit scale control changed median std from {base['std_median']:.5g} "
                    f"to {geometry['std_median']:.5g} ({relative_std:.2%} of V1.0 with the other losses active). "
                    f"The ablation had {geometry['low_std_count']} low-variance "
                    f"coordinates and {geometry['energy_fraction']:.3%} sample-dependent energy. {spread} {recovery}")
        lines.append(f"- **{label}.** {text}")
    return lines


def write_report(suite, runs, results, out):
    def triple(values):
        return " / ".join(f"{x:.5f}" for x in values)

    def val_triple(report, method):
        return triple(report[method][key] for key in ("alpha", "zeta", "mse"))

    complete = len(results) == len(ABLATIONS)
    lines = [
        "# V1.0 loss ablations on Active Matter", "",
        "Seed 42 · 64-dimensional hybrid readout · 3,036 updates · 128 trajectories per update", "",
        "The completed one-shift V1.0 run is the control. Every ablation starts from scratch and zeros one "
        "coefficient. A1 zeros the outer observation coefficient, which suppresses gradients from the present "
        "and future anchor losses while retaining the heads and anchor pipeline.", "",
        "The frozen probes fit on the training split and select their settings on validation. The selected encoder "
        "minimizes the average validation Ridge and kNN MSE, with the earliest checkpoint winning ties. "
        "Test scoring follows selection.", "",
    ]
    if not complete:
        lines += ["Ablation results are pending. The tables and figures show the archived V1.0 control.", ""]
    lines += [
        "## Frozen-encoder regression", "",
        "Each probe cell gives α / ζ / mean normalized-label MSE. Test scores use the official scorer's precision.", "",
        "| Run | Removed | Selected update | Validation Ridge | Validation kNN | Test Ridge | Test kNN |",
        "| --- | --- | ---: | --- | --- | --- | --- |",
    ]
    for label, removed in ABLATIONS.items():
        if label not in results:
            lines.append(f"| {label} | {removed} | Pending | — | — | — | — |")
            continue
        result = results[label]
        selected = result["selected_update"]
        validation = result["validation"][selected]
        final = result["test"]
        lines.append(f"| {label} | {removed or '—'} | {selected:,} | {val_triple(validation, 'linear')} | "
                     f"{val_triple(validation, 'knn')} | {triple(final['linear'])} | {triple(final['knn'])} |")
    lines += [
        "", "## Geometry of selected encoders", "",
        "Geometry uses the same 1,776 unshifted validation windows for all variants and the raw features before "
        "probe standardization. Covariance uses the sample denominator. Correlation sets constant-coordinate rows "
        "and columns to zero. The low-variance count uses coordinate std < 0.001. Sample-dependent energy is centered "
        "squared energy divided by total squared energy.", "",
        "| Run | Centered RankMe | Correlation PR | Std min / median / max | Low-variance count | "
        "Sample-dependent energy | Leading covariance eigenvalue share | Mean absolute off-diagonal correlation |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for label, result in results.items():
        g = result["geometry"]
        std = " / ".join(f"{g[key]:.5g}" for key in ("std_min", "std_median", "std_max"))
        lines.append(f"| {label} | {g['rankme']:.2f} | {g['correlation_pr']:.2f} | {std} | {g['low_std_count']} | "
                     f"{g['energy_fraction']:.3%} | {g['top_eigenvalue_share']:.3%} | "
                     f"{g['mean_abs_offdiag_correlation']:.4f} |")
    lines += [
        "", "![Covariance and correlation maps on common color scales](covariance.png)", "",
        "![Absolute and normalized covariance eigenspectra](eigenspectra.png)", "",
        "## Training dynamics", "",
        "Loss curves show active unweighted terms. Geometry curves use the sampled training latents, with solid "
        "lines for context and dashed lines for the immediate target. Training PR uses V1.0's stabilized correlation. "
        "Training RankMe is recovered from the saved batch covariance eigenspectrum. Gradient group statistics use "
        "derivatives of the weighted semantic and geometry terms with respect to the joint latent batch.", "",
        "![Individual training loss curves](training-losses.png)", "",
        "![Validation, latent geometry, and gradient statistics over optimizer updates](training-dynamics.png)", "",
        "At the final common geometry snapshot, update 3,025, the paired values show context / immediate target.", "",
        "| Run | Median coordinate std | Low-variance count | Correlation PR |",
        "| --- | --- | --- | --- |",
    ]
    for label, result in results.items():
        context, h4 = (result["geometry_history"][branch][-1] for branch in ("context", "h4"))
        lines.append(f"| {label} | {context['std_median']:.5g} / {h4['std_median']:.5g} | "
                     f"{context['low_std_count']} / {h4['low_std_count']} | {context['pr']:.2f} / {h4['pr']:.2f} |")
    if complete:
        lines += ["", "## Interpretation", "", *scientific_interpretation(results), "",
                  "These are matched contrasts from one training seed. The selected checkpoints can occur at "
                  "different updates. The common-update training diagnostics show how geometry compares at equal "
                  "training time. Validation windows overlap within trajectories."]
    lines += ["", "## Reproduction and artifacts", ""]
    launch = suite / "launch.tsv"
    if launch.is_file():
        lines += [f"The [Slurm launch manifest]({launch}) records each override, job and output directory.", ""]
    evaluations = suite / "eval-launch.tsv"
    if evaluations.is_file():
        lines += [f"Each [held-out evaluation job]({evaluations}) depends on its own training job.", ""]
    jobs = suite / "jobs.tsv"
    if jobs.is_file():
        lines += [f"The [Slurm accounting]({jobs}) records elapsed allocation time and allocated resources.", ""]
    for label, result in results.items():
        run = runs[label]
        peak_alloc_mib = max(row["peak_gpu_allocated_mib"] for row in result["training"].values())
        peak_reserved_mib = max(row["peak_gpu_reserved_mib"] for row in result["training"].values())
        lines.append(
            f"- **{label}** · Peak CUDA allocated / reserved {peak_alloc_mib:.0f} / {peak_reserved_mib:.0f} MiB "
            f"· W&B run `{result['wandb_id']}` · [resolved configuration]({run / 'run.json'}) · "
            f"[selected encoder]({run / 'best-encoder.pth'}) · [restart checkpoint]({run / 'latest.pth'}) · "
            f"[training log]({run / 'training.jsonl'}) · [embedding archive]({run / 'team.npz'}) · "
            f"[test receipt]({run / 'stage2-test.txt'})"
        )
    lines += ["", "The [machine-readable results](metrics.json) include per-update validation and geometry history. "
              "Validation covariance, correlation, eigenvalues and coordinate std are saved in `*-geometry.npz`.", ""]
    temporary = out / "report.md.tmp"
    temporary.write_text("\n".join(lines))
    temporary.replace(out / "report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("reference", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true", help="Check train/validation completion before final export.")
    mode.add_argument("--reference-only", action="store_true", help="Write a progress report with the archived control.")
    parser.add_argument("--ablation", choices=("a1", "a2", "a3"), help="Audit just this ablation.")
    args = parser.parse_args()
    if args.ablation and not args.audit:
        parser.error("--ablation requires --audit")
    reference = read_json(args.reference / "run.json")
    runs = {"V1.0": args.reference}
    if args.ablation:
        runs = {args.ablation.upper(): args.suite / args.ablation}
    elif not args.reference_only:
        runs.update({k: args.suite / k.lower() for k in ABLATIONS if ABLATIONS[k]})
    results = {label: audit_run(label, run, reference) for label, run in runs.items()}
    if args.audit:
        for label, result in results.items():
            print(f"{label} completed 3,036 updates, selected encoder at {result['selected_update']:,}")
        return

    out = args.suite / "report"
    out.mkdir(parents=True, exist_ok=True)
    arrays = {}
    expected_ids = None
    for label, run in runs.items():
        result = results[label]
        result["test"] = test_result(run)
        with np.load(run / "team.npz") as archive:
            ids = archive["ids_val"]
            if expected_ids is None:
                expected_ids = ids
            if not np.array_equal(ids, expected_ids):
                raise ValueError(f"{label} validation sample IDs differ from V1.0")
            result["geometry"], arrays[label] = raw_geometry(archive["X_val"])
        result["geometry_history"] = geometry_history(run, result["config"])
        np.savez_compressed(out / f"{label.lower()}-geometry.npz", **arrays[label])
        with (run / "best-encoder.pth").open("rb") as handle:
            result["encoder_sha256"] = file_digest(handle, "sha256").hexdigest()
    training_plots(results, out)
    geometry_plots(arrays, out)
    with (out / "metrics.json").open("w") as handle:
        json.dump({label: {k: v for k, v in result.items() if k != "training"}
                   for label, result in results.items()}, handle, indent=2, allow_nan=False)
        handle.write("\n")
    write_report(args.suite, runs, results, out)
    print(out / "report.md")


if __name__ == "__main__":
    main()
