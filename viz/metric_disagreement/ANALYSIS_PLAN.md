# E1 analysis plan (fixed 2026-12-12, before the full metric table was assembled)

Seen before writing: the per-run preview (variance, rank, prediction loss, MSE at a few updates) and the audited
supplied-baseline report. Not seen: the recomputed embedding metrics, any correlation, any pairwise statistic.

**Outcomes.** Validation MSE in squared training-label SD: linear (ridge), kNN, combined (their mean). Lower is better.
Log10 for Pearson. Validation has 24 trajectories in 16 parameter groups, so small MSE gaps are not meaningful.

**Ranking conventions** (conventional "healthy" direction, not a claim that it is right): effective rank, normalized
rank, participation ratio, total variance, channel SD, centered energy share: higher. Mean absolute off-diagonal
correlation, off-diagonal covariance energy, top-1 share, prediction loss: lower.

**Cohorts.** All V2.1+ architecture. d = 64 unless stated; d = 128 runs are listed but never pooled.
- `frozen_all`: every selected frozen encoder. `frozen_healthy`: the same without scale-collapsed encoders.
- `final_2100`: runs whose schedule ends at 2,100 updates, at update 2,100.
- `u3000`: runs on the 3,150-update schedule, at update 3,000.
- `matched_s137`: seed 137, one copy, 3,150-update schedule, update 3,000. The cleanest cross-method comparison.
- `within_family`: frozen encoders of one method family. `within_run`: checkpoints of one run.
- The supplied-architecture baselines (d = 128) stand alone and only from audited documented numbers.

**Scale collapse** (same rule as the HSCD report): median channel SD < 0.01 or total variance < 0.01.

**Statistics.** Pearson, Spearman, and pairwise concordance: among pairs of models whose combined MSE differs by at
least 1.25x, how often the metric's conventional direction picks the model with lower MSE (0.5 = coin flip).
Intervals: 95% bootstrap over configurations (seeds and hardware replicates of one configuration move together).
No p-values: runs share data, code and design history, so they are not independent samples.

**Selection regret.** Within each run, take the checkpoint a metric would choose and report its MSE over the run's best.

**Counterexamples** come from a rule, applied to all pairs inside a matched cohort: the metric favors X by a stated
margin (rank 1.25x, variance 1.25x, redundancy 1.25x, prediction loss 1.5x) while Y's combined MSE is at least 2x lower.
All hits are kept in the CSV. The number of hits AND the number of pairs where the metric is right are both reported.

**Prediction loss.** Per-coordinate MSE in raw latent space, horizons 4, 8, 16 in equal shares, batch 128, mean of the
50 updates before the checkpoint. Comparable only at equal d. It scales with latent variance, so a scale-normalized
version (loss / batch latent SD^2) is always shown beside it. Training augmentation differs between methods (shift vs
D4, d4_prob), which changes the difficulty of the prediction task; this is flagged, not corrected.

**Against RhoReg.** Report where conventional metrics do track MSE, where RhoReg loses, and where its seeds disagree.
Source decomposition (Section 6) is label-informed (groups are defined by alpha, zeta), so part of its association with
MSE is by construction. It is reported separately and never mixed into the conventional-metric tables.
