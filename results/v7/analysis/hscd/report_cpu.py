"""Verify and export the four-start train-only CPU panel."""
import json
from pathlib import Path
import runpy
from statistics import mean, stdev
import sys

import numpy as np
import torch
from physics_jepa.v2_1.hierarchy import COMPONENTS, _group_stats, _parameter_group, decompose

root, previous, workspace = map(Path,sys.argv[1:4])
mod = runpy.run_path(str(root/"report.py"))
read, write_csv = mod["read"], mod["write_csv"]
baseline = read(root/"cpu_subset.json")
active = ["ood-v63-full-s137", "ood-v63-full-anchor040-s137"]
methods = ["V6.3", "V7"]
seeds = [137,137]
raw = list(baseline["runs"].values())
if (root/"cpu_other_seeds.json").exists():
    extra = read(root/"cpu_other_seeds.json")
    for key in ("starts","trajectories","views","device","split"):
        assert extra[key] == baseline[key]
    active += ["ood-v63-full-anchor040-s42", "ood-v63-full-anchor040-s1"]
    methods += ["V7", "V7"]
    seeds += [42,1]
    raw += list(extra["runs"].values())

torch.set_num_threads(1)
pack = read(workspace/"data/active_matter_v2_1_pack/meta.json")
groups = np.unique([_parameter_group(shard) for shard,_ in pack["splits"]["train"]["trajectories"]],
                   axis=0, return_inverse=True)[1]
assert len(groups) == 175 and len(np.unique(groups)) == 45
latents = []
for directory in (["cpu_subset_blocks","cpu_other_seeds_blocks"] if len(raw)==4 else ["cpu_subset_blocks"]):
    array = np.concatenate([np.load(path,allow_pickle=False) for path in sorted((root/directory).glob("paired-*.npy"))])
    assert array.shape == (175,4,4,128) and np.isfinite(array).all()
    latents.extend(np.split(array,2,axis=-1))

rows = []
gaps = []
spectrum = []
for label,method,seed,data,z in zip(active,methods,seeds,raw,latents,strict=True):
    covariance = decompose(z,groups)["balanced"]
    np.testing.assert_allclose(sum(covariance["plug_in"].values()), covariance["C_total"], rtol=1e-10, atol=1e-12)
    summary = data["cross_view"]
    assert not summary["fractions_unreliable"]
    assert abs(sum(summary["fractions"].values())-1) < 1e-12
    run = workspace/"checkpoints/active_matter_v2_1"/label
    row = {"method":method,"seed":seed,"trace_total":summary["total_trace"],"trace_empirical":data["total_trace"],
           "effective_rank":data["effective_rank"],"packed_val_mse":read(run/"validation-003000.json")["selection_mse"]}
    eigenvalues = np.linalg.eigvalsh(covariance["C_total"])[::-1]
    shares = eigenvalues / eigenvalues.sum()
    np.testing.assert_allclose(shares[0], data["largest_eigenvalue_share"], rtol=1e-10)
    row["largest_eigenvalue_share"] = shares[0]
    row["spectral_participation_ratio"] = 1 / np.square(shares).sum()
    row["eigenvalues_for_90pct_trace"] = int(np.searchsorted(shares.cumsum(), .9) + 1)
    for rank, (eigenvalue, share) in enumerate(zip(eigenvalues,shares,strict=True),1):
        spectrum.append(dict(method=method,seed=seed,rank=rank,eigenvalue=eigenvalue,trace_fraction=share))
    for c in COMPONENTS:
        row[f"trace_{c}"] = summary["traces"][c]
        row[f"fraction_{c}"] = summary["fractions"][c]
        np.testing.assert_allclose(row[f"trace_{c}"], np.trace(covariance["cross_view"][c]), rtol=1e-10)
        for measure in ("trace","fraction"):
            row[f"{measure}_{c}_ci025"],row[f"{measure}_{c}_ci975"] = summary["bootstrap"][f"{measure}_ci95"][c]
    rows.append(row)
    gaps.append(abs(data["cross_view_gap"]["relative_trace"]))

delta = mod["paired_delta"](rows[0],rows[1],_group_stats(latents[0],groups),_group_stats(latents[1],groups))
out = root/"cpu_report"
out.mkdir(exist_ok=True)
write_csv(out/"per_seed.csv",rows)
write_csv(out/"matched_seed137_deltas.csv",delta)
write_csv(out/"eigenvalue_spectrum.csv",spectrum)
if len(rows)==4:
    keys = ["trace_total","trace_empirical","effective_rank","packed_val_mse","largest_eigenvalue_share",
            "spectral_participation_ratio","eigenvalues_for_90pct_trace",
            *[f"{metric}_{c}" for metric in ("trace","fraction") for c in COMPONENTS]]
    write_csv(out/"v7_summary.csv", [
        {"metric":key,"n":3,"mean":mean(row[key] for row in rows[1:]),"sample_sd":stdev(row[key] for row in rows[1:])}
        for key in keys
    ])
mod["figures"](rows,out,caption="Reduced CPU panel with 175 training trajectories, four starts and four D4/shift views per start.")
lines = [
    "# RhoReg V7 covariance decomposition on a reduced train panel",
    "This CPU FP32 analysis uses the existing group-balanced cross-view HSCD estimator and the "
    "same 175 trajectories, 45 groups and four D4 and periodic-shift views across methods. "
    "It uses the four starts 9, 27, 46 and 64, sampled from the full 74-start plan. The paired V6.3 "
    "and V7 seed-137 runs match in training budget and evaluation views.",
    "[Per-seed values with bootstrap intervals](per_seed.csv) · "
    "[Paired seed-137 differences](matched_seed137_deltas.csv) · [Covariance spectrum](eigenvalue_spectrum.csv) · "
    "[Relative figure](relative_variance.pdf) · [Absolute figure](absolute_variance.pdf)",
    "Shares are fractions of the sum of the four cross-view traces. The maximum relative gap "
    f"between that sum and the empirical total was {100*max(gaps):.4f}%. Shuffled-null lag statistics "
    "on all 74 unaugmented starts are in the separate [train-embedding analysis](../unaugmented_train_only.csv).",
]
if len(rows)==4:
    lines.append("[V7 mean and sample SD across three seeds](v7_summary.csv)")
(out/"README.md").write_text("\n\n".join(lines)+"\n")
for row in rows:
    print(row["method"],row["seed"],*[f"{row[f'trace_{c}']:.5f} ({100*row[f'fraction_{c}']:.3f}%)" for c in COMPONENTS],
          f"total {row['trace_total']:.5f}")
for d in delta:
    print(d["source"],f"{d['delta_trace']:+.6f} [{d['delta_trace_ci025']:+.6f}, {d['delta_trace_ci975']:+.6f}]",
          f"{d['delta_percentage_points']:+.4f} pp [{d['delta_pp_ci025']:+.4f}, {d['delta_pp_ci975']:+.4f}]")
print(f"Maximum cross-view closure gap {100*max(gaps):.5f}%.")

