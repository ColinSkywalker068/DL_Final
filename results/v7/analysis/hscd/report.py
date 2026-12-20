"""Assemble verified HSCD statistics for V7 and the matched OOD V6.3 run."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import torch
from physics_jepa.v2_1.hierarchy import (
    BOOTSTRAP_REPS, BOOTSTRAP_SEED, COMPONENTS, _between, _group_stats, decompose, lag_statistics,
)

root, previous, workspace = map(Path, sys.argv[1:4])
common = runpy.run_path(str(previous/"build_comparison.py"))
colors = common["COLORS"]
labels = common["LABELS"]
read = common["read"]
one_row = common["one_row"]
write_csv = common["csv_file"]


def load_record(panel, run, label, family, seed, checkpoint, digest=None):
    data = read(panel/"hierarchy.json")
    manifest = read(run/"run.json")
    assert data["label"] == label and data["family"] == family and data["seed"] == seed
    assert manifest["config"]["seed"] == seed and manifest["config"]["sampling"]["copies"] == 2
    assert read(run/"DONE")["update"] == data["checkpoint_update"] == 3000
    assert data["sampling"]["pack_sha256"] == manifest["pack_identity"]
    expected = sha256(checkpoint.read_bytes()).hexdigest()
    assert data["checkpoint_sha256"] == expected and (digest is None or digest == expected)
    validation = read(run/"validation-003000.json")["selection_mse"]
    row = one_row(data, method=family, cohort="OOD matched", budget=3000, copies=2, checkpoint="u3000",
                  val_mse=validation, selection="best packed validation checkpoint")
    row["largest_eigenvalue_share"] = data["raw"]["balanced"]["largest_eigenvalue_share"]
    for c in COMPONENTS:
        row[f"standardized_fraction_{c}"] = data["standardized"]["balanced"]["cross_view"]["fractions"][c]
        row[f"participation_ratio_{c}"] = data["raw"]["balanced"]["cross_view"]["participation_ratio"][c]
    with np.load(panel/"panel.npz", allow_pickle=False) as archive:
        plan = {key: archive[key] for key in ("trajectory_ids","groups","starts","view_plan","lag_pairs")}
        Z = archive["Z"]
    assert Z.shape == (175, 74, 4, 64) and np.isfinite(Z).all()
    group_indices = np.unique(plan["groups"], axis=0, return_inverse=True)[1]
    covariance = decompose(Z, group_indices)["balanced"]
    raw = covariance["cross_view"]
    np.testing.assert_allclose([np.trace(raw[c]) for c in COMPONENTS], [row[f"trace_{c}"] for c in COMPONENTS],
                               atol=1e-12, rtol=1e-10)
    empirical = covariance["C_total"]
    np.testing.assert_allclose(np.trace(empirical), row["empirical_trace"], rtol=1e-10)
    np.testing.assert_allclose(sum(covariance["plug_in"].values()), empirical, rtol=1e-10, atol=1e-12)
    lag = lag_statistics(Z.mean(axis=2, dtype=np.float64), plan["lag_pairs"])
    np.testing.assert_allclose([x["excess"] for x in lag], [x["excess"] for x in data["lag"]], rtol=1e-6, atol=1e-9)
    eigenvalues = np.linalg.eigvalsh(empirical)[::-1]
    np.testing.assert_allclose(eigenvalues[0] / eigenvalues.sum(), row["largest_eigenvalue_share"], rtol=1e-10)
    return row, plan, _group_stats(Z, group_indices), eigenvalues


def resampled(stats, weights):
    a, b = stats["means_a"], stats["means_b"]
    group = [np.trace(_between(w, a, b)) for w in weights]
    components = np.column_stack([np.trace(stats["cross_view"][c], axis1=1, axis2=2) for c in COMPONENTS[1:]])
    traces = np.column_stack((group, weights @ components))
    return traces, traces / traces.sum(axis=1, keepdims=True)


def paired_delta(reference, current, baseline_stats, v7_stats):
    assert np.array_equal(baseline_stats["counts"], v7_stats["counts"])
    count = len(v7_stats["counts"])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(count, size=(BOOTSTRAP_REPS,count))
    weights = np.stack([np.bincount(draw, minlength=count) for draw in draws]) / count
    base, base_shares = resampled(baseline_stats, weights)
    new, new_shares = resampled(v7_stats, weights)
    deltas = []
    for i,c in enumerate(COMPONENTS):
        for row, raw, shares in ((reference,base,base_shares),(current,new,new_shares)):
            for measure, values in (("trace",raw),("fraction",shares)):
                lo, hi = np.percentile(values[:,i], (2.5,97.5))
                np.testing.assert_allclose([lo,hi], [row[f"{measure}_{c}_ci025"],row[f"{measure}_{c}_ci975"]], rtol=1e-9)
        trace_lo, trace_hi = np.percentile(new[:,i]-base[:,i], (2.5,97.5))
        share_lo, share_hi = np.percentile(100*(new_shares[:,i]-base_shares[:,i]), (2.5,97.5))
        deltas.append({
            "component":c, "source":labels[c],
            "v63_trace":reference[f"trace_{c}"], "v7_trace":current[f"trace_{c}"],
            "delta_trace":current[f"trace_{c}"]-reference[f"trace_{c}"],
            "delta_trace_ci025":trace_lo, "delta_trace_ci975":trace_hi,
            "v63_share_percent":100*reference[f"fraction_{c}"], "v7_share_percent":100*current[f"fraction_{c}"],
            "delta_percentage_points":100*(current[f"fraction_{c}"]-reference[f"fraction_{c}"]),
            "delta_pp_ci025":share_lo, "delta_pp_ci975":share_hi,
        })
    return deltas


def figures(rows, report, *, caption="Group-balanced train panel. The V6.3 and V7 seed-137 runs match in training budget and evaluation views."):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11, "pdf.fonttype":42, "svg.fonttype":"none"})
    for metric, filename, title in (
        ("fraction","relative_variance","Relative covariance by source"),
        ("trace","absolute_variance","Absolute covariance by source"),
    ):
        fig, ax = plt.subplots(figsize=(8.2,3.45))
        fig.subplots_adjust(left=.29,right=.96,bottom=.22,top=.71)
        fig.text(.05,.92,title,size=18,weight="bold",color="#172B39")
        fig.legend([Patch(color=colors[c]) for c in COMPONENTS], [labels[c] for c in COMPONENTS],
                   loc="upper left",bbox_to_anchor=(.045,.88),ncol=4,frameon=False,handlelength=1,fontsize=10)
        total = np.zeros(len(rows))
        for c in COMPONENTS:
            values = np.array([row[f"{metric}_{c}"] for row in rows])
            assert (values >= 0).all()
            ax.barh(range(len(rows)),values,left=total,height=.61,color=colors[c])
            total += values
        ax.set_yticks(range(len(rows)),[f"{row['method']} · seed {row['seed']}" for row in rows])
        ax.invert_yaxis()
        ax.set_xlim(0,1 if metric=="fraction" else 1.04*max(total))
        if metric=="fraction":
            ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.set_xticks([0,.25,.5,.75,1])
        else:
            ax.set_xlabel("Covariance trace")
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#DFE6E9")
        ax.tick_params(axis="y",length=0)
        ax.spines[["top","left","right"]].set_visible(False)
        ax.spines["bottom"].set_color("#B6C3C9")
        fig.text(.05,.035,caption,size=9,color="#465A67")
        for suffix in ("png","svg","pdf"):
            fig.savefig(report/f"{filename}.{suffix}",dpi=300,facecolor="white")
        plt.close(fig)


def main():
    torch.set_num_threads(1)
    reference_name = "ood-v63-full-s137"
    run_base = workspace/"checkpoints/active_matter_v2_1"
    baseline = load_record(previous/"raw/ood"/reference_name, run_base/reference_name,
                           reference_name, "RhoReg V6.3", 137, run_base/reference_name/"best-encoder.pth")
    if "--reference-check" in sys.argv:
        print("Verified matched V6.3 checkpoint, covariance, lag statistics and spectrum.")
        return
    v7 = [load_record(root/"raw"/item["label"], Path(item["run_dir"]), item["label"],
                      item["family"], item["seed"], Path(item["checkpoint"]), item["sha256"])
          for item in read(root/"runs.json")]
    assert [item[0]["seed"] for item in v7] == [137,42,1]
    for row, view, _, _ in v7:
        assert row["panel_pack_sha256"] == baseline[0]["panel_pack_sha256"]
        for key in baseline[1]:
            np.testing.assert_array_equal(view[key], baseline[1][key])
    panels = [baseline,*v7]
    rows = [item[0] for item in panels]
    report = root/"report"
    report.mkdir(exist_ok=True)
    assert all(not row["fractions_unreliable"] for row in rows)
    write_csv(report/"per_seed.csv",rows)
    write_csv(report/"method_summary.csv",common["summarize"](rows))
    delta = paired_delta(baseline[0],v7[0][0],baseline[2],v7[0][2])
    write_csv(report/"matched_seed137_deltas.csv",delta)
    spectrum = []
    for row, _, _, eigenvalues in panels:
        for rank,eig in enumerate(eigenvalues,1):
            spectrum.append(dict(method=row["method"],seed=row["seed"],rank=rank,eigenvalue=eig,
                                 trace_fraction=eig/eigenvalues.sum()))
    write_csv(report/"eigenvalue_spectrum.csv",spectrum)
    figures(rows,report)
    common["markdown_tables"](report,rows,common["summarize"](rows))
    maximum_gap = max(abs(row["relative_trace_gap"]) for row in rows)
    notes = [
        "# RhoReg V7 source-aware covariance",
        "The frozen seed-137 submission and V7 seeds 42 and 1 use the existing HSCD estimator. "
        "The same-seed full OOD V6.3 run is the comparison. Both seed-137 runs have two copies "
        "and 3,000 training updates.",
        "The panels use all 175 training trajectories, 45 physical groups, 74 starts and four "
        "independent D4 and periodic-shift views per clip. All four runs share the exact view "
        "and lag plans. Physical group labels enter after encoding. The validation column in "
        "the tables is the packed validation selection MSE for the checkpoint.",
        "Shares divide each group-balanced cross-view covariance trace by the sum of the four "
        "traces. The corresponding empirical trace and the plug-in identity appear in the CSV. "
        f"The largest absolute relative cross-view trace gap is {100*maximum_gap:.5f}%.",
        "The paired differences resample the same 45 physical groups in both seed-137 panels "
        "with 1,000 bootstrap draws. These intervals describe variation across groups for this "
        "seed. The sample SD in the V7 row describes variation across its three training seeds.",
        "- [Per-seed and summary tables](numerical_tables.md)\n"
        "- [Per-seed CSV](per_seed.csv), [method summary CSV](method_summary.csv), "
        "[paired differences](matched_seed137_deltas.csv), and [covariance spectrum](eigenvalue_spectrum.csv)\n"
        "- Relative chart [PDF](relative_variance.pdf), [SVG](relative_variance.svg), [PNG](relative_variance.png)\n"
        "- Absolute chart [PDF](absolute_variance.pdf), [SVG](absolute_variance.svg), [PNG](absolute_variance.png)",
    ]
    (report/"README.md").write_text("\n\n".join(notes)+"\n")
    print(f"Verified four 51,800-view panels with identical evaluation views and lag pairs. Max trace gap {100*maximum_gap:.5f}%.")
    for row in rows:
        print(row["label"], *[f"{row[f'trace_{c}']:.6f} ({100*row[f'fraction_{c}']:.3f}%)" for c in COMPONENTS],
              f"total {row['empirical_trace']:.6f}, rank {row['effective_rank']:.3f}, "
              f"lag16 {row['lag_excess_h16']:.5f}, packed val {row['val_mse']:.8f}")
    for d in delta:
        print(d["source"], f"{d['delta_trace']:+.6f} variance units, {d['delta_percentage_points']:+.3f} pp "
              f"[{d['delta_pp_ci025']:+.3f}, {d['delta_pp_ci975']:+.3f}]")
    (report/"VERIFIED").write_text(f"4 panels with identical view plans. Max absolute relative trace gap {maximum_gap:.8g}.\n")


if __name__ == "__main__":
    main()

