# OOD Active Matter results

All 13 runs use seed 137. The trainer selected each encoder by packed validation MSE. The unmodified course scorer then scored its frozen embeddings from all three splits. The official means below average the printed linear and kNN scores. The post-hoc validation column retains the mean from the full-precision validation report. Lower MSE is better.

| Test rank | Run | Post-hoc val | Official val | Test linear | Test kNN | Official test |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Hard top-1 partners | 0.00775 | 0.00775 | 0.0162 | 0.0105 | 0.01335 |
| 2 | V6.3, two copies, horizon disabled | 0.00570 | 0.00570 | 0.0155 | 0.0118 | 0.01365 |
| 3 | V6.3, one copy | 0.00906 | 0.00910 | 0.0198 | 0.0119 | 0.01585 |
| 4 | V6.3, one copy, horizon disabled | 0.00699 | 0.00700 | 0.0186 | 0.0150 | 0.01680 |
| 5 | Full V6.3, two copies | 0.00958 | 0.00960 | 0.0183 | 0.0158 | 0.01705 |
| 6 | D4 on every clip | 0.00838 | 0.00840 | 0.0205 | 0.0149 | 0.01770 |
| 7 | Short schedule | 0.00924 | 0.00925 | 0.0201 | 0.0174 | 0.01875 |
| 8 | SIGReg | 0.01145 | 0.01145 | 0.0325 | 0.0135 | 0.02300 |
| 9 | No D4 | 0.03865 | 0.03865 | 0.0304 | 0.0286 | 0.02950 |
| 10 | No replica miner | 0.02112 | 0.02110 | 0.0357 | 0.0323 | 0.03400 |
| 11 | No anchors | 0.03952 | 0.03950 | 0.0432 | 0.0343 | 0.03875 |
| 12 | VICReg | 0.17089 | 0.17090 | 0.2252 | 0.1833 | 0.20425 |
| 13 | JEPA-only | 0.66338 | 0.66340 | 0.7173 | 0.7399 | 0.72860 |

The matched horizon ablation lowered test MSE by 19.9% with two copies and raised it by 6.0% with one copy. These are single-seed comparisons. JEPA-only stopped at update 1,000 under the GPU-scarcity option. The short schedule reached update 2,100. The other runs stopped at update 3,000 on a 3,150-update schedule.

[Per-run CSV](runs.csv) records selected checkpoints, packed endpoints, GPU-hours, job IDs, commits, and hashes. [Run reports](../raw/ood/) contain the packed validation history, frozen validation metrics, fingerprint and panel diagnostics, resolved configuration, and original official scorer output. [Embedding archives](../npz/ood/) preserve the exact bytes scored. The original receipt uses the basename `team.npz` and identifies the published archive by its SHA-256 prefix.
