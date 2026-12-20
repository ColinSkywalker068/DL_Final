# RhoReg V7 covariance decomposition on a reduced train panel

This CPU FP32 analysis uses the existing group-balanced cross-view HSCD estimator and the same 175 trajectories, 45 groups and four D4 and periodic-shift views across methods. It uses the four starts 9, 27, 46 and 64, sampled from the full 74-start plan. The paired V6.3 and V7 seed-137 runs match in training budget and evaluation views.

[Per-seed values with bootstrap intervals](per_seed.csv) · [Paired seed-137 differences](matched_seed137_deltas.csv) · [Covariance spectrum](eigenvalue_spectrum.csv) · [Relative figure](relative_variance.pdf) · [Absolute figure](absolute_variance.pdf)

Shares are fractions of the sum of the four cross-view traces. The maximum relative gap between that sum and the empirical total was 0.0042%. Shuffled-null lag statistics on all 74 unaugmented starts are in the separate [train-embedding analysis](../unaugmented_train_only.csv).

[V7 mean and sample SD across three seeds](v7_summary.csv)
