# Source-aware covariance of frozen Active Matter encoders

## Evaluation protocol

The existing hierarchical source-aware covariance decomposition (HSCD) uses
all 175 training trajectories in 45 joint (α, ζ) groups, 74 official starts
per trajectory and four independently augmented views per four-frame clip.
This gives 51,800 inputs per encoder at 224 × 224 resolution. Panel seed 42
sets common periodic shifts and uniform D4 transforms. Groups receive equal
weight, and trajectories, starts and views are uniform within each level.
Physical parameters define the groups after frozen encoding. Validation MSE
is the mean of the linear and k-NN validation probe MSEs in the
archived train/validation reports.

- **Group physics (C_grp)** measures differences between physical group means.
- **Fingerprint (C_fp)** measures differences between trajectory means within a group.
- **Dynamics (C_D)** measures changes in clip means along a trajectory.
- **Augmentation (C_A)** measures changes across views of the same clip.

The main results use the group-balanced cross-view estimator in raw latent
units. It estimates group, fingerprint and temporal components from
independent pairs of views and corrects augmentation variance for four
views. Percentages divide by the sum of those four traces. The per-seed CSV
also reports the empirical total, the plug-in decomposition and its
closure residual, cross-view gaps, and 95% group-cluster bootstrap
intervals. Method SDs are sample SDs across seeds. Single-seed rows keep SD
blank. Absolute traces retain each objective’s native latent scale.
The shares describe variance allocation independently of that scale.

The SHHPC results come from the published HSCD panels at commit
`778ab98`. The OOD results use the completed full two-copy V6.3 and the
three available OOD baselines on the local train frame pack. The two
architecture-matched cohorts use the same HSCD protocol with separately
built packs. Their training budgets and seed sets appear in the tables.
SIGReg + D4 is available in the SHHPC cohort. Both matched cohorts use
their best packed-validation checkpoints.

The supplied ConvEncoder references use the same train views and
spatial-mean pooling on raw resized FP32 clips. The 128-dimensional
representations and their archived epoch-29 validation-scored
checkpoints are reported in their own panel. The matched encoders
have 64 dimensions. The new OOD and supplied panels record the exact
shared trajectory order and augmentation plan.

A dagger marks a raw total trace or median per-dimension SD below 0.01,
or an HSCD reliability flag. These rows retain their measured traces
and shares. The small scale limits interpretation of the shares and
the lag statistic. Negative cross-view estimates are shown to the
left of zero. The lag excess at 16 frames compares the squared
canonical correlations of within-trajectory differences with a
within-trajectory shuffled null.

## Deliverables

- [Numerical tables](numerical_tables.md) with all per-seed estimates and method means ± sample SD.
- [Per-seed CSV](per_seed.csv), [method summary CSV](method_summary.csv) and [chart data CSV](chart_data.csv).
- Relative variance figure in [PNG](relative_variance.png), [SVG](relative_variance.svg) and [PDF](relative_variance.pdf).
- Absolute variance figure in [PNG](absolute_variance.png), [SVG](absolute_variance.svg) and [PDF](absolute_variance.pdf).
- Raw summaries for the [OOD matched](raw/ood/) and [supplied ConvEncoder](raw/supplied/) checkpoints. [Verification output](verification.txt)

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

## Supplied ConvEncoder references

- **JEPA-only**, seed 42, has total trace 3.896e-11, effective rank 43.99 and validation MSE 0.40463. The shares are flagged for scale collapse.

- **VICReg**, seed 42, has total trace 0.1263, effective rank 36.01 and validation MSE 0.34493.

- **SIGReg**, seed 42, has total trace 4.792e-11, effective rank 47.38 and validation MSE 0.40291. The shares are flagged for scale collapse.

The separate supplied cohort uses 128-dimensional codes and the fixed archived checkpoints. The architecture-matched comparisons above support the conclusions about RhoReg.

The supplied JEPA-only and SIGReg traces are on the order of 10⁻¹¹. Their small negative cross-view dynamics estimates reflect estimation error at this scale. The supplied VICReg reference has measurable variance, with 37.5% in group physics, 24.0% in dynamics, 1.5% in fingerprints and 37.0% in augmentation.

## Numerical checks

Across the 21 encoders, the maximum relative plug-in trace closure error is 4.39e-16. The largest absolute cross-view trace gap is 0.8568% of empirical total variance (0.1512% among reliable rows). The largest relative Frobenius gap is 1.074%. The cross-view component traces sum to the total reported in the table. The seven new decompositions and lag statistics were reproduced from their frozen embeddings on the CPU node. The new OOD and supplied panels have identical trajectory IDs, starts, view plans and lag pairs.
