# E1: When representation metrics disagree

Evidence for the opening slide of the Evaluation Framework section. All numbers come from training and validation data. No test embedding, label or score was opened, and none was used to choose an example.

## Summary

Conventional geometry metrics do not tell you which encoder predicts the physics best. Across 205 healthy encoders, higher effective rank goes with *worse* validation MSE (Spearman +0.41, 95% CI +0.22 to +0.59), and total variance shows no clear relation to it (−0.02, −0.21 to +0.17). The eight highest-rank encoders out of 208 include all four VICReg and all three JEPA-only runs, and those seven are among the twelve worst on validation MSE.

Three parts of the original hypothesis need correcting before they go on a slide:

1. **"Healthy according to RankMe" is wrong as worded.** RankMe as published is uncentered, and it scores every JEPA-only encoder about 1.1 of 64, so it does catch that collapse. The *centered* effective rank is what looks healthy (49–52 of 64). Say "centered effective rank".
2. **The geometry metrics mostly agree with each other.** Rank, participation ratio, variance, energy share, correlation and top-1 share all correlate positively once oriented the same way (+0.32 to +0.99). They disagree with raw prediction loss, and none of them tracks downstream error. The slide title still works; the claim "every metric gives a different ranking" does not.
3. **Within a single training run, the metrics usually do track MSE.** In 196 of 210 runs, rank and MSE move in the right direction together over training (median Spearman −0.93). Much of that is shared training progress. The failure is in comparing methods, which is what people use these metrics for.

## Data and method

- **Models.** 220 runs and 2,132 checkpoints of the V2.1+ architecture were collected from five cluster accounts. Dropping eight duplicate copies, two unfinished runs and two 128-dimensional ablations leaves 208 frozen encoders with 64-dimensional latents. Three are scale-collapsed (all JEPA only), leaving 205 "healthy" ones from 107 configurations.
- **Representation.** Frozen metrics use the final encoder output, pooled to one 64-dimensional vector per window, on the 1,776 validation windows. Raw embeddings, centered, unless a column says otherwise. The supplied baselines (128-dimensional, different encoder) are reported separately and never pooled with these.
- **Outcome.** Validation MSE in squared training-label SD: the mean of the linear-probe and kNN MSE, each averaged over α and ζ. Validation has 24 trajectories in 16 parameter groups, so small MSE differences mean little.
- **Metrics.** Effective rank is the exponential of the entropy of the normalized singular values of the centered embedding. An encoder counts as scale-collapsed if its median channel SD or its total variance is below 0.01.
- **Prediction loss** is per-coordinate MSE in raw latent space, averaged over horizons of 4, 8 and 16 frames on training batches. It shrinks when the latent shrinks, so the figures also show a normalized version: loss divided by the squared mean latent SD of the batch ("divided by latent variance" below). Training augmentation differs between methods (shift or D4), which changes the task; this is flagged, not corrected.
- **Statistics.** Ranking conventions, cohorts, margins and the collapse rule were fixed in `ANALYSIS_PLAN.md` before the full table existed. Intervals are 95% bootstraps over configurations. There are no p-values, because these runs share data, code and design history.
- **Added after the plan:** the metric-twin search on frozen encoders, the mining-ablation comparison (figure H), and picking one model from a whole cohort (figure I). Treat them as exploratory.

## 1. Effective rank against variance scale

![](figures/A_rank_vs_variance.png)

| Method (runs; seeds) | Centered effective rank | Uncentered RankMe | Total variance | Median channel SD | Centered energy share | Mean abs. off-diag. correlation | Val MSE |
|---|---|---|---|---|---|---|---|
| JEPA only (3; 42, 137) | 48.8–52.4 | 1.1 | 6.5×10⁻⁵ – 1.5×10⁻⁴ | 0.0008–0.0013 | 4×10⁻⁶ | 0.095–0.131 | 0.547–0.630 |
| VICReg (4; 42, 137) | 47.5–53.4 | 47.1–52.0 | 64.6–68.9 | 1.00–1.04 | 0.81–0.90 | 0.101–0.132 | 0.117–0.183 |
| SIGReg (6; 42, 137, 2026) | 12.0–15.1 | 12.3–15.7 | 53.9–60.5 | 0.90–0.97 | 0.96–0.97 | 0.243–0.288 | 0.0116–0.0239 |
| SIGReg + D4 (3; 42, 137, 2026) | 11.7–12.1 | 12.2–12.6 | 52.3–53.6 | 0.87–0.89 | 0.96 | 0.276–0.280 | 0.0093–0.0104 |
| RhoReg V6.3 (6; 1, 42, 137) | 29.9–32.4 | 29.7–32.2 | 19.9–23.5 | 0.55–0.61 | 0.82–0.90 | 0.164–0.172 | 0.0053–0.0146 |

- **High rank, no scale.** JEPA only has the same effective rank and the same low redundancy as VICReg, with about 500,000 times less variance. Rank and correlation ignore scale by construction, so neither can see this.
- **Similar variance, different rank.** VICReg and SIGReg differ by 1.07–1.26× in variance and by 3.5–4.0× in rank.
- **Energy share disagrees too.** SIGReg has a higher centered energy share than VICReg, the one geometry metric here on which VICReg does not lead.

The supplied baselines show the same thing in a different architecture: effective rank 35.06, 55.03 and 70.94 for VICReg, SIGReg and JEPA only, against median channel SDs of 0.0255, 1.40×10⁻⁶ and 1.09×10⁻⁶ (figure A2). Their per-epoch effective ranks were never saved, so no training curve is shown for them.

## 2. Rank and variance against downstream error

![](figures/B_rank_vs_mse.png)

Pairwise accuracy asks: for two encoders whose MSE differs by at least 1.25×, how often does the metric pick the better one? A coin flip scores 50%.

| Metric (conventional direction) | Spearman with MSE | Pairwise accuracy | Verdict |
|---|---|---|---|
| Centered effective rank (higher) | +0.41 (+0.22, +0.59) | 32% (24–40) | Points the wrong way |
| Total variance (higher) | −0.02 (−0.21, +0.17) | 52% (44–59) | No clear signal |
| Mean abs. off-diagonal correlation (lower) | −0.19 (−0.37, 0.00) | 42% (35–50) | Weakly the wrong way |
| Raw prediction loss (lower) | +0.42 (+0.24, +0.59) | 68% (61–76) | Right way |
| Prediction loss ÷ latent variance (lower) | +0.61 (+0.48, +0.72) | 76% (70–81) | The best conventional metric here |

205 healthy encoders. For "lower is better" metrics, a positive Spearman is the right direction.

- **The result is not only VICReg.** Without the four VICReg runs the rank correlation is still +0.38. Linear and kNN MSE give the same picture (+0.42 and +0.39).
- **It holds at fixed training length.** At update 2,100 (149 runs) the rank correlation is +0.46; at update 3,000 (58 runs) it is +0.68. For variance it becomes +0.22 and +0.26, also the wrong way, with intervals that include zero.
- **It is not universal.** Within the 40 V2.x runs the correlation is +0.08, and very low rank is bad as well: the four encoders below rank 7 have MSE 0.06–0.19. Rank is better read as "too low is bad" than as "higher is better".
- **Right and wrong pairs.** At update 2,100, rank favors one model by at least 1.25× in 6,015 pairs. It is right in 2,170 and wrong by at least 1.25× in MSE in 3,555. For variance: right in 3,187 of 7,755, wrong in 4,145.

**Matched seeds.** VICReg and SIGReg share the architecture, data, batch size, augmentation and seed. Only the regularizer differs in the configuration; the GPU model differs in each pair.

| Pair (best validation checkpoints) | Effective rank | Total variance | Abs. correlation | Prediction loss | Val MSE | MSE ratio |
|---|---|---|---|---|---|---|
| Seed 42, 2,100 updates | 53.4 vs 13.5 | 68.7 vs 56.6 | 0.105 vs 0.266 | 0.384 vs 0.0025 | 0.183 vs 0.0159 | 11.5× |
| Seed 42, 3,150 updates | 47.5 vs 12.0 | 68.2 vs 54.2 | 0.132 vs 0.288 | 0.144 vs 0.0079 | 0.117 vs 0.0239 | 4.9× |
| Seed 137, 3,150 updates | 53.3 vs 15.0 | 68.9 vs 60.5 | 0.101 vs 0.243 | 0.273 vs 0.0014 | 0.159 vs 0.0116 | 13.7× |
| Seed 137, second VICReg run | 51.8 vs 15.0 | 64.6 vs 60.5 | 0.111 vs 0.243 | 0.213 vs 0.0014 | 0.140 vs 0.0116 | 12.1× |

VICReg wins on rank, isotropy, variance, channel SD and redundancy in all four pairs and loses on error in all four. Prediction loss gets these pairs right. At the last update instead of the best checkpoint, the seed-42 long pair narrows to 3.2×, because that SIGReg run gets worse late in training.

**Metric twins.** Among the 205 encoders, 1,501 pairs match within 10% on rank, variance *and* mean correlation. In 976 of them the MSE still differs by at least 1.25×, in 347 by at least 2×, and the largest gap is 11.2×.

![](figures/H_metric_twins.png)

The cleanest twins are RhoReg with and without its mining step. Removing mining also removes the mined relation from the loss, so the other three relations keep a weight of ⅓ each instead of easing to ¼. Nothing else differs in the configuration, though GPU models differ and three of the four pairs used different code commits:

| At update 3,000 | Effective rank | Total variance | Prediction loss | Val MSE | MSE ratio |
|---|---|---|---|---|---|
| Seed 42, without vs with | 35.4 vs 31.0 | 24.2 vs 23.5 | 0.0059 vs 0.0053 | 0.0256 vs 0.0053 | 4.9× |
| Seed 137 | 32.7 vs 30.3 | 23.5 vs 23.3 | 0.0054 vs 0.0052 | 0.0205 vs 0.0071 | 2.9× |
| Seed 1 | 36.2 vs 32.3 | 23.2 vs 21.6 | 0.0057 vs 0.0050 | 0.0279 vs 0.0146 | 1.9× |
| Seed 137, one copy | 33.4 vs 29.8 | 21.8 vs 21.0 | 0.0053 vs 0.0047 | 0.0230 vs 0.0056 | 4.1× |

Rank, variance, channel SD, correlation and prediction loss all stay within 16%. (Split by horizon, the loss gap reaches 27% at 16 frames for seed 1.) The small difference in rank favors the worse model in all four pairs.

**What each metric would pick.**

![](figures/I_selection_regret.png)

Choosing the model with the highest rank, or the highest variance, picks VICReg in both fixed-length cohorts. Its MSE is 25× (update 2,100) and 33× (update 3,000) that of the best model. Choosing the lowest raw loss picks JEPA only, at 103× and 156×. Normalized loss picks SIGReg, at 1.8× and 2.4×.

## 3. Prediction loss against representation quality

![](figures/D_loss_vs_mse.png)

- **Lowest loss, worst encoder.** JEPA only has a raw loss of 3–8×10⁻⁶ against 0.005 for RhoReg and 0.14–0.38 for VICReg, and the worst MSE of any method (0.55–0.63). Divided by latent variance the order flips: its loss is about three times its own latent variance, the worst of all.
- **Loss falls while quality falls.** In all three JEPA-only runs, loss and MSE move in opposite directions over training. In the seed-42 long run the loss drops from 6.9×10⁻⁶ to 1.3×10⁻⁶ while MSE rises from 0.63 to 0.74. Dividing by latent variance does not repair this.
- **Same loss, different information.** The mining pairs above have losses within 16% and errors 1.9–4.9× apart.
- **Counterpoint.** Outside collapse, prediction loss is the most useful conventional metric, especially after normalization.

## 4. Training curves

![](figures/G_training_curves.png)

- **Everything improves except the error.** In the long seed-42 SIGReg run, from update 1,500 to 3,150, rank rises from 12.0 to 15.8, variance from 54 to 58, and loss falls from 0.0079 to 0.0014, while MSE rises from 0.024 to 0.037. Of the other two long SIGReg runs, one drifts up 8% after its best checkpoint and one is still improving at the end. So this shows that it can happen, not that SIGReg usually does it.
- **How often.** 9 of 208 runs contain two checkpoints (from update 500 on, at least 250 updates apart) where rank, variance and loss all improve by at least 5% while MSE gets at least 1.25× worse. Without the limits on updates and size of improvement, it is 20 of 208.
- **Rank falls while error improves.** In all four VICReg runs effective rank peaks between updates 1,000 and 1,500 and ends lower, if only slightly in the short run, while MSE keeps falling. In the long seed-42 run, rank goes from 51.6 to 47.5 as MSE goes from 0.194 to 0.117.

## 5. How the metrics relate to each other

![](figures/E_metric_agreement.png)

Geometry metrics form one block, prediction loss another. Effective rank and raw loss rank models in nearly opposite order (−0.65). Neither participation ratio nor mean correlation adds much to effective rank (+0.85 and +0.86 with it, +0.99 with each other).

![](figures/F_ranking_reversal.png)

For seed 137, VICReg and JEPA only hold the top two places on effective rank and on redundancy, and the bottom two on validation MSE. The two are within 3% on effective rank, and their order flips between replicates.

## 6. What source-aware diagnostics add

This section is separate because it is not a fair contest. The decomposition uses trajectory and parameter-group identities, and groups are defined by α and ζ, the quantities being predicted. Some association with MSE is built in.

![](figures/S1_variance_sources.png)

Splitting the raw cross-view covariance into group, fingerprint, dynamics and nuisance parts explains the main disagreements:

- **VICReg's extra rank is mostly not about the parameters.** In the three runs decomposed, only 22–27% of its variance separates parameter groups. Another 18–25% identifies individual trajectories, 37–47% is dynamics and 11–17% is augmentation nuisance. SIGReg puts 94–97% into groups (five of six runs) and SIGReg + D4 puts 99%. Few directions are needed to separate groups, which fits their low rank.
- **The twins differ in fingerprints.** Without mining, 25–30% of RhoReg's variance is fingerprint; with mining, 2–10%. Total variance differs by at most 8%. (These shares use the simpler three-way split, which exists for every run. Figure S1 shows the four-way split for one pair: 24% against 2%.) The seed with the largest remaining fingerprint share (seed 1, 10%) is also RhoReg's worst seed.
- **JEPA only is noise at tiny scale.** 87–89% of what little variance it has is nuisance. Its decomposition is flagged unreliable because of the collapse.
- **Across all 205 encoders**, fingerprint share correlates with MSE at +0.79 (+0.70, +0.85) and group share at −0.84 (−0.91, −0.75).

**Source shares are not a complete score either.** SIGReg + D4 has the purest group share (99%) but RhoReg has the lower error in both seeds they share, with 74% group and 22–24% dynamics. On the 35 encoders with a reliable four-way split, the dynamics share shows no clear relation to MSE (+0.29, −0.04 to +0.61).

## Where RhoReg does not win

- RhoReg V6.3 is never first on a conventional metric. Its variance is the lowest of the healthy named methods.
- Its seeds vary: 0.0053, 0.0071 and 0.0146 with two copies; 0.0061, 0.0056 and 0.0128 with one. SIGReg + D4 (0.0093–0.0104, trained for only 2,100 updates) beats seed 1 in both versions, and three of SIGReg's six runs beat the two-copy one.
- The best encoder in the table is not V6.3 but an ablation with a lower regularization weight (`v65-b2-s42`, λ = 0.2) at 0.0048. That gap is smaller than the spread between seeds.

## Limitations

- VICReg and JEPA only have two seeds each, and the pool is dominated by our own variants (192 of 208 runs). Correlations describe this pool, not SSL in general.
- Frozen encoders are the best validation checkpoint of each run, so selection used the same validation set. The fixed-update cohorts avoid this and give the same direction for rank.
- Correlation, energy share and uncentered RankMe were never logged during training, so they exist only for the frozen checkpoints.
- The W&B histories of the supplied baselines are not readable from here. Only their audited, documented values are used.

## Shortlist: the three strongest findings

### 1. VICReg wins on rank, variance and redundancy, and loses on physics

- **Evidence.** Against SIGReg with the same seed, architecture and augmentation, VICReg has 3.5–4.0× the effective rank, more variance and less than half the redundancy, and 4.9–13.7× the validation MSE, in 4 of 4 pairs over two seeds. Across 205 healthy encoders, rank correlates with MSE at +0.41 (+0.22, +0.59).
- **Takeaway.** "The encoder with the richest-looking representation has about ten times the error on the physics."
- **Figure.** B. Use F if the slide needs to show several metrics at once.
- **Qualifications.** Two seeds for VICReg. Its loss directly rewards per-channel variance and low covariance, so high scores on these metrics are partly by design. Prediction loss does rank this pair correctly.

### 2. Encoders with near-identical conventional metrics can differ up to 4.9× in error

- **Evidence.** RhoReg with and without mining: rank, variance, channel SD, correlation and prediction loss all within 16%, MSE 1.9×, 2.9×, 4.1× and 4.9× apart, in 4 of 4 pairs over three seeds. In the wider pool, 347 of 1,501 matched pairs differ by at least 2×.
- **Takeaway.** "Nearly the same rank, variance and loss, up to five times the error: the metrics see how much variance there is, not what it encodes."
- **Figure.** H, leading directly into S1, which shows one of these pairs at 24% against 2% fingerprint share. This is the best bridge to the covariance decomposition.
- **Qualifications.** It is our own ablation, found after the plan was fixed. Seed 1 shows the smallest gap. The correlation values come from the frozen checkpoints, two of which are not at update 3,000.

### 3. A collapsed encoder has top-tier rank and the lowest prediction loss

- **Evidence.** JEPA only: centered effective rank 49–52 of 64 and raw loss 3–8×10⁻⁶, with total variance around 10⁻⁴ and the worst MSE of any method (0.55–0.63), in 3 of 3 runs. The supplied baselines repeat it at 128 dimensions: rank 70.94, channel SD 1.09×10⁻⁶.
- **Takeaway.** "Judged by prediction loss the collapsed model is the best of all 208; judged by rank it is in the top six."
- **Figure.** A, or D for the loss half.
- **Qualifications.** Say "centered effective rank", not "RankMe": the uncentered original gives 1.1 and does flag it. Checking the variance alone also catches this case, so it argues for using metrics together rather than for a new one.

**Recommendation for the slide:** show figure A. It carries findings 1 and 3 in one picture: JEPA only and VICReg share the right-hand side, one collapsed and one at full variance, and both have poor MSE printed beside them. Then use H to hand over to the decomposition.

## Files

| File | Contents |
|---|---|
| `ANALYSIS_PLAN.md` | Conventions and rules fixed in advance |
| `correlations.csv`, `data/concordance.csv` | Correlations and pairwise accuracy by cohort |
| `counterexamples.csv`, `data/twins.csv` | Largest counterexamples per search; metric twins |
| `data/source_correlations.csv` | Source-aware shares against MSE (section 6) |
| `data/key_numbers.csv` | Headline numbers and the table row behind each |
| `data/report_check.csv` | Each claim in this report, recomputed independently |
| `figures/` | Figures as SVG, PDF and PNG; plotted points in `figures/data/` |
| `scripts/` | The analysis and figure code |

Not in this repository: the per-checkpoint table (`all_metrics.csv`), the raw records, the source manifest and the collection scripts, which hold cluster account names and paths. `scripts/run_all.sh` needs them to run. Cluster columns were also dropped from the CSVs here.
