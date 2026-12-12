# Source-aware covariance of architecture-matched encoders

This report covers 18 frozen RhoReg V6.3, JEPA-only, VICReg, SIGReg, and
SIGReg + D4 checkpoints. It includes 14 archived SHHPC checkpoints and
four OOD checkpoints. The supplied ConvEncoder evaluation is a separate
cohort in progress as of this snapshot.

## Evaluation protocol

The group-balanced hierarchical source-aware covariance decomposition
(HSCD) uses all 175 training trajectories in 45 joint (α, ζ) groups,
74 starts per trajectory, and four independently augmented views per
four-frame clip at 224 × 224. Panel seed 42 sets the periodic shifts and
uniform D4 draws. Physical parameters define groups after frozen
encoding. Validation MSE comes from the train/validation probe reports
for the best packed-validation checkpoints. Training budgets and seed
sets appear in the tables.

The four raw cross-view component traces sum to the reported total.
Shares divide by that total. The per-seed CSV includes the empirical
trace, plug-in closure residual, and 95% group-cluster bootstrap
intervals. Method standard deviations use the sample standard deviation
across seeds. A dagger flags unreliable shares, including encoders with
a raw total trace or median latent standard deviation below 0.01.

The SHHPC and OOD panels use the same sampling protocol and separately
built training frame packs. The four OOD panels share the exact same
view plan. The lag excess at 16 frames compares squared canonical
correlations of within-trajectory differences against a shuffled
within-trajectory null. [Published SHHPC results and estimator](https://github.com/ColinSkywalker068/DL_Final/tree/778ab98d426562bacf1cfb3ddc26548691b7c102/results/hscd)

## Tables and figures

- [Numerical tables](numerical_tables.md) with per-seed results and mean ± sample SD.
- [Per-seed CSV](per_seed.csv), [method summary CSV](method_summary.csv), and [chart data CSV](chart_data.csv).
- Relative variance in [PDF](relative_variance.pdf), [SVG](relative_variance.svg), and [PNG](relative_variance.png).
- Absolute variance in [PDF](absolute_variance.pdf), [SVG](absolute_variance.svg), and [PNG](absolute_variance.png).

## Why collapse metrics and validation error disagree

- **VICReg spreads variance across many directions.** In the SHHPC
  3,150-update comparison, VICReg has total trace 66.77 and effective
  rank 63.46, with validation MSE 0.11682. RhoReg V6.3 averages total trace
  25.96, rank 46.56 and validation MSE 0.00900. V6.3 puts 1.34 units of
  variance in fingerprints and 0.066 in augmentation, compared with
  16.91 and 7.64 for long-budget VICReg. V6.3 also places a higher share
  of variance in group physics (71.5% vs 26.7%). The direction count and
  total scale therefore miss where the variation sits. At the shared
  3,150-update budget and seed 42, V6.3 has fingerprint and augmentation
  traces of 0.889 and 0.065, with validation MSE 0.00527.
- **SIGReg + D4 concentrates its code in group means.** It puts 99.2%
  of variance between groups and attains validation MSE 0.00992 with
  effective rank 15.07. The probes can decode the physical parameters
  from a compact group-level code. V6.3 gives 23.1% of its variance to
  dynamics, compared with 1.82% for SIGReg and 0.60% for SIGReg + D4.
  Its absolute dynamic trace is 5.99, compared with 1.10 and 0.341.
- **V6.3's retained dynamics are temporally predictable.** Mean
  16-frame lag excess is 0.303 for V6.3, 0.264 for long-budget VICReg,
  0.046 for short-budget SIGReg and 0.083 for SIGReg + D4. The lag
  diagnostic separates sustained temporal structure from a large
  dynamic trace alone. V6.3 suppresses fingerprints and augmentation
  strongly relative to VICReg. SIGReg + D4 has still smaller
  fingerprint and augmentation traces (0.086 and 0.030), alongside
  its much smaller dynamic trace.
- **High rank can coexist with scale collapse.** The two historical
  JEPA-only encoders have effective ranks of 43.3 and 53.0, with
  raw total traces of only 4.88×10⁻⁵ and 1.48×10⁻⁴ and validation
  MSEs of 0.625 and 0.630. Their relative bars are flagged.


## Matched OOD comparison at seed 137

The validation probe pipeline’s conventional geometry shows the same
disagreement. VICReg has trace 64.22 and rank 51.84, with validation
MSE 0.17089. V6.3 has trace 21.66 and rank 32.33, with validation MSE
0.00958. HSCD measures geometry on the shared augmented panel.

Full V6.3 puts 6.39% in fingerprints and 0.24% in augmentation. VICReg
puts 19.92% and 16.53% in those sources. V6.3's absolute group trace is
17.74 against VICReg's 13.43, even though V6.3 has less than half the
total variance. Its validation MSE is 0.00958 against 0.17089.

V6.3 assigns 25.27% to temporal dynamics versus 2.78% for SIGReg.
Its 16-frame lag excess is 0.337, compared with 0.045 for SIGReg and
0.237 for VICReg. VICReg has a larger dynamics trace (27.78 versus
6.58), and the lag statistic shows stronger persistence of V6.3's
dynamic signal at this horizon. SIGReg's fingerprint share is lower
than V6.3's (0.65% versus 6.39%). V6.3 has less augmentation nuisance
(0.24% versus 1.99%) and a smaller validation MSE (0.00958 versus
0.01145). These comparisons use a single OOD seed.

The OOD JEPA-only encoder also shows scale collapse. Its empirical
trace is 3.71×10⁻⁴ and its effective rank is 55.80, with validation MSE
0.66338.
