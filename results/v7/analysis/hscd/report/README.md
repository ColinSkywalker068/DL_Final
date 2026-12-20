# RhoReg V7 source-aware covariance

The frozen seed-137 submission and V7 seeds 42 and 1 use the existing HSCD estimator. The same-seed full OOD V6.3 run is the comparison. Both seed-137 runs have two copies and 3,000 training updates.

The panels use all 175 training trajectories, 45 physical groups, 74 starts and four independent D4 and periodic-shift views per clip. All four runs share the exact view and lag plans. Physical group labels enter after encoding. The validation column in the tables is the packed validation selection MSE for the checkpoint.

Shares divide each group-balanced cross-view covariance trace by the sum of the four traces. The corresponding empirical trace and the plug-in identity appear in the CSV. The largest absolute relative cross-view trace gap is 0.00233%.

The paired differences resample the same 45 physical groups in both seed-137 panels with 1,000 bootstrap draws. These intervals describe variation across groups for this seed. The sample SD in the V7 row describes variation across its three training seeds.

- [Per-seed and summary tables](numerical_tables.md)
- [Per-seed CSV](per_seed.csv), [method summary CSV](method_summary.csv), [paired differences](matched_seed137_deltas.csv), and [covariance spectrum](eigenvalue_spectrum.csv)
- Relative chart [PDF](relative_variance.pdf), [SVG](relative_variance.svg), [PNG](relative_variance.png)
- Absolute chart [PDF](absolute_variance.pdf), [SVG](absolute_variance.svg), [PNG](absolute_variance.png)
