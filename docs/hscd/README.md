# Hierarchical source-aware covariance decomposition

## Purpose

HSCD combines the L3 variance composition and L4 trajectory-fingerprint diagnostics on one frozen-encoder panel for The Well’s active_matter dataset. It decomposes variance between physical parameter groups, between trajectories within a group, across starts within a trajectory, and across augmented views of the same clip. The lag statistic measures how much within-trajectory variation persists at later starts.

## Protocol

**Panel and views.** The panel uses all 175 train trajectories in 45 (α, ζ) groups. It includes starts 0–73 (74 per trajectory), 4 frames per clip, and 4 independently sampled views per clip, for 51,800 encoder inputs per model. Each view uses a periodic spatial shift and a uniform D4 transform at 224 × 224 resolution. Panel seed 42 fixes the same per-trajectory view plan for all models. The cross-view halves are (0, 1) and (2, 3). Encoders are frozen. The parameter labels define the diagnostic groups.

**Weighting.** Each group receives weight 1/G. Trajectories within a group, starts within a trajectory, and views within a clip are uniform. The JSONs also save the trajectory-weighted variant, with group weights proportional to their trajectory counts. Effective rank uses the exponential entropy of normalized singular values of the centered, flattened panel as recorded by the harness.

**Plug-in.** Let z be a view embedding and let m_clip, m_traj, m_grp and m be the nested means through the global mean. With E denoting the weighted panel mean, the four components are `C_A = E[(z − m_clip)(z − m_clip)ᵀ]`, `C_D = E[(m_clip − m_traj)(m_clip − m_traj)ᵀ]`, `C_fp = E[(m_traj − m_grp)(m_traj − m_grp)ᵀ]`, and `C_grp = E[(m_grp − m)(m_grp − m)ᵀ]`. Their sum equals the empirical covariance of the view embeddings.

**Cross-view.** Compute nested means separately for halves a and b. For each of grp, fp and D, replace its plug-in outer product by `[r_a r_bᵀ + r_b r_aᵀ]/2` and take the same weighted mean, with each half’s residual r centered at the corresponding parent mean. For A use `Cˣ_A = (4/3) C_A` to correct the within-clip variance. The component fraction is its trace divided by the sum of component traces, and `FI = tr(C_fp) / [tr(C_grp) + tr(C_fp)]` within each estimator. The cross-view estimate targets between-view effects with independent view sampling and can be indefinite.

**Random effects.** Multiply each eligible within-group cross-view fingerprint term by `T_g/(T_g − 1)` for groups with at least two trajectories, then take the weighted mean renormalized over those groups. With that result `Cʳᵉ_fp`, the group correction is `Cʳᵉ_grp = Cˣ_grp − (Σ_g w_g/T_g) Cʳᵉ_fp`. D and A carry over from cross-view. The supplement retains finite-group centering bias. Its covariance components can be indefinite.

**Uncertainty.** The percentile 95% intervals use 1,000 cluster bootstrap draws (seed 0) that resample the 45 groups with replacement and carry along all trajectories in each sampled group. Group means are recentered for each draw. The family tables give means and sample SD across seeds.

**Lag.** Average all views to form each clip embedding. Within each trajectory select 16 pairs of distinct context starts up to 57 and reuse them for h = 4, 8 and 16 frames. Form the difference of embeddings in each pair, and form its paired difference at starts shifted by h. Whiten the uncentered second moments of the pooled context and future differences, retaining eigenvalues greater than 10⁻⁶ of the maximum. The statistic `τ = Σᵢ ρᵢ² / d` uses the squared canonical correlations averaged over all d = 64 latent dimensions. The null shuffles the future endpoints within each trajectory in each of 200 draws (seed 0), re-pairs in shuffled order and recomputes the statistic. Excess is τ minus the null mean. Excess × d is the null-adjusted sum of squared canonical correlations and gives the reported predictable directions. The harness flags lag if either difference variance is at most 10⁻¹² or either support rank is below 0.1d. The standardized supplement reuses raw lag values.

**Collapse and standardization.** The harness flags effective rank < 2, total trace < 10⁻⁸ or largest eigenvalue share > 0.95, and flags partial collapse for effective rank < 5. The report additionally flags scale collapse when the median raw balanced per-dimension SD or raw balanced total trace is below 0.01. Scale-collapsed runs keep their measured fractions, intervals and FI, marked †, but these describe noise-level variance and are not interpreted. The standardized supplement subtracts the balanced mean and divides by the balanced per-coordinate SD (using 1 for zero SD).

**Training budgets and validation.** The 2,100-update baselines and V2.3 used one copy per training example. The 3,150-update JEPA-only, VICReg and SIGReg baselines also used one copy. V6.3 used 3,150 updates and two copies. The long-budget baselines have separate rows. Budgets use terminal updates and report the saved encoder update separately. Validation selection MSE follows the official probe protocol as recorded in the inventory from each saved encoder’s raw-window `eval/development.json`. Separate `score.py` validation receipt values are outside the supplied manifest.

## Verification

- Maximum relative plug-in identity residuals across both weightings are `4.94890855859187e-16` Frobenius and `4.256316088317795e-16` trace for raw embeddings, and `7.263376827504174e-16` Frobenius and `1.1204802187569704e-16` trace for standardized embeddings.
- The largest raw, balanced relative Frobenius cross-view gap is `0.006853379921581169` for `v63base-jepaonly-s42-l20`. Its signed trace gap is `-6.971688743856605e-08`. The largest absolute raw, balanced trace gap occurs for `vicreg-s42-h20` and its signed value is `-0.011112058372362843`. The largest cross-view A trace is for `vicreg-s42-h20`, where plug-in A is `6.164227099658655` and cross-view A is `8.21896946621154`.
- Scale collapse flags `jepaonly-s42-h20`, `v63base-jepaonly-s42-l20`. The corresponding raw medians and traces are in the per-seed table. `jepaonly-s42-h20` has 1 zero-SD dimension(s) and a standardized total trace of `62.999999999999986`.
- The earlier SHHPC harness checks passed 6 hierarchy, 12 panel and 3 fingerprint tests. Local report verification covered the 17 checkpoint and manifest joins, exact source-value checks, and byte-for-byte reruns from the nested and flat result layouts.
- SHHPC Slurm job `5711818` completed in 24 min 19 s. Its dev copy was `/scratch/yz11445/fall26/dev/hscd-src`. Commit `b8e6048` records the four run files whose SHA-256 values are in `PROVENANCE.txt`. The run-time JSONs record the dev copy’s base commit `6749b3707bfebac2d169a45fed44063b4957b2c9`. All 17 checkpoint hashes match the inventory. The shared train-pack SHA-256 is `f8c4dc18e9d6a5bf0d5ae84ce8da2f097e23e0753b865ffdb7a6c21489e06599`. [Run provenance](../../results/hscd/PROVENANCE.txt).

Regenerate the tables, figures and draft from the worktree root.

```bash
python3 scripts/active_matter/hierarchy_report.py results/hscd \
  results/hscd/manifest.json docs/hscd
```

### Checkpoints and remote panels

The SHHPC panel paths are those listed in `tasks/hscd-full/results/panels.tsv`. The panel archives remain on SHHPC.

| Model | Checkpoint SHA-256 | SHHPC panel path |
| --- | --- | --- |
| jepaonly-s42-h20 | `a1e8a3b9153fad5e6f7bee6e32d191c16b326d1f94154c17f92412109908e385` | `/scratch/yz11445/fall26/dev/hscd-full/jepaonly-s42-h20/panel.npz` |
| v63base-jepaonly-s42-l20 | `387593fa867cc25c95d3b062e37ccfd4963c801389b666371eac6f35e74ce4d8` | `/scratch/yz11445/fall26/dev/hscd-full/v63base-jepaonly-s42-l20/panel.npz` |
| vicreg-s42-h20 | `5ebeac4d7f0614c9b9df84643d342770a2a7688b3a36e646a2937ce5f5371496` | `/scratch/yz11445/fall26/dev/hscd-full/vicreg-s42-h20/panel.npz` |
| v63base-vicreg-s42-a800 | `30e569c749f8988bb06329dc7bd0dc77b153fd33e4a34fba29d0b589a4a55319` | `/scratch/yz11445/fall26/dev/hscd-full/v63base-vicreg-s42-a800/panel.npz` |
| sigreg-s42-a800 | `6a604ad78bb108e74df679fde7208435b2d69a4939622de2de5e6c0b438bcb4a` | `/scratch/yz11445/fall26/dev/hscd-full/sigreg-s42-a800/panel.npz` |
| sigreg-s137-a800 | `2b6480a9c0b669b5208eb91ae1efb79b509b9b6672dd5222e6c9c99f06f033d4` | `/scratch/yz11445/fall26/dev/hscd-full/sigreg-s137-a800/panel.npz` |
| sigreg-s2026-h20 | `824518fcac59e10f0ab038bd3cbd8a8746516207caf008318f35bd79956ac00a` | `/scratch/yz11445/fall26/dev/hscd-full/sigreg-s2026-h20/panel.npz` |
| v63base-sigreg-s42-l20 | `7f62e78884fa7bdcdffbbf8eba924cad1f326307ed887d98a357f8189d121791` | `/scratch/yz11445/fall26/dev/hscd-full/v63base-sigreg-s42-l20/panel.npz` |
| sigreg-d4-s42-a800 | `2704e2a423881a5d311bf4a94db2ab764faab641746718dbec44ce06e4115372` | `/scratch/yz11445/fall26/dev/hscd-full/sigreg-d4-s42-a800/panel.npz` |
| sigreg-d4-s137-a800 | `12c5d31d6047a81e7323aac227d3f55c9229bfd4c74996de44b3ca5fe00b195c` | `/scratch/yz11445/fall26/dev/hscd-full/sigreg-d4-s137-a800/panel.npz` |
| sigreg-d4-s2026-h20 | `edbb13f75e91d030f5d6d25385569749dd507d4a6bb7aa1ee6412fbaa247913e` | `/scratch/yz11445/fall26/dev/hscd-full/sigreg-d4-s2026-h20/panel.npz` |
| full-l0.3-s42-a800 | `7b92ff8a644698adcaf3c454a608063c90d86300012333eded8fc9bd9103bf90` | `/scratch/yz11445/fall26/dev/hscd-full/full-l0.3-s42-a800/panel.npz` |
| full-l0.3-s137-a800 | `36278c9570164492b3224746fc00a0bb3626252a936e6748f690fdc1fee7c623` | `/scratch/yz11445/fall26/dev/hscd-full/full-l0.3-s137-a800/panel.npz` |
| full-l0.3-s2026-a800 | `29403d89d64ed065e3efc7326fe372f825c0a22b9c03050775e11f566a9a835e` | `/scratch/yz11445/fall26/dev/hscd-full/full-l0.3-s2026-a800/panel.npz` |
| v63-s1-a800 | `ac1cb440a81a0cae12d8cf977ec3d8db947a54145ce1fdd490815940620a82a2` | `/scratch/yz11445/fall26/dev/hscd-full/v63-s1-a800/panel.npz` |
| v63-s42-a800 | `24923cbef03c8c08ee50facb42e61093218491cb5313d81d9a14b7ab0f26e47b` | `/scratch/yz11445/fall26/dev/hscd-full/v63-s42-a800/panel.npz` |
| v63-s137-l20 | `ca518293e3cad3c71449d8adbf0939673ab40f8f52b9dbab217b76aa7fdbe656` | `/scratch/yz11445/fall26/dev/hscd-full/v63-s137-l20/panel.npz` |

## Results

### Raw comparison

Ten rows summarize the main table. Values show four significant digits and sample SD for multi-seed rows. The highlighted submission also contributes to the V6.3 family mean.

| Family | n | Total trace | Effective rank | Group fraction | FI | Excess h=16 | Val selection MSE | Updates × copies | Collapse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JEPA only † | 1 | 4.879e-05 | 43.29 | 0.104 | 0.02482 | 0.007291 | 0.6253 | 2,100 × 1 | scale-collapsed |
| JEPA only (long budget) † | 1 | 0.0001475 | 53.01 | 0.04961 | 0.163 | 0.01154 | 0.6302 | 3,150 × 1 | scale-collapsed |
| VICReg | 1 | 66.85 | 62.4 | 0.2262 | 0.4474 | 0.194 | 0.1834 | 2,100 × 1 | none |
| VICReg (long budget) | 1 | 66.77 | 63.46 | 0.2669 | 0.4869 | 0.2644 | 0.1168 | 3,150 × 1 | none |
| SIGReg | 3 | 60.21 ± 0.8126 | 17.27 ± 0.6999 | 0.9668 ± 0.007137 | 0.003294 ± 0.002011 | 0.04632 ± 0.005923 | 0.01358 ± 0.002159 | 2,100 × 1 | none |
| SIGReg (long budget) | 1 | 56.16 | 14.66 | 0.9608 | 0.00782 | 0.04186 | 0.02387 | 3,150 × 1 | none |
| SIGReg + D4 | 3 | 56.54 ± 0.2786 | 15.07 ± 0.3694 | 0.9919 ± 0.0002431 | 0.001535 ± 0.0002864 | 0.08297 ± 0.01413 | 0.009917 ± 0.0005209 | 2,100 × 1 | none |
| V2.3 | 3 | 6.084 ± 3.83 | 14.71 ± 7.964 | 0.4756 ± 0.121 | 0.3407 ± 0.1231 | 0.1615 ± 0.0665 | 0.1265 ± 0.0806 | 2,100 × 1 | none |
| V6.3 | 3 | 25.96 ± 0.5007 | 46.56 ± 0.8115 | 0.7154 ± 0.04565 | 0.06717 ± 0.04743 | 0.3029 ± 0.0372 | 0.008997 ± 0.004945 | 3,150 × 2 | none |
| **V6.3 s137 (submission)** | 1 | 25.38 | 45.9 | 0.7392 | 0.03611 | 0.2899 | 0.007119 | 3,150 × 2 | none |

[Full main table](tables/main.md) · [Main CSV](tables/main.csv) · [Per-seed values and 95% intervals](tables/per_seed.md) · [Per-seed CSV](tables/per_seed.csv) · [Training budgets](tables/budgets.md)

### Figures

![Raw variance composition](figures/composition_stacked.png)

![Absolute traces for grp, fp, D and A](figures/absolute_variance.png)

![Lag excess and predictable directions](figures/temporal_predictability.png)

PNG files are 300 dpi and SVG files are available with the same base names. All four figures were rendered and inspected at a 3.375-inch column width. Axis labels, family labels, legends and notes were legible, with no clipped labels.

### Estimator comparison and standardized supplement

[Estimator comparison and numerical checks](tables/estimators.md) · [Standardized comparison](tables/standardized.md)

![Standardized variance composition](figures/composition_stacked_standardized.png)

### Artifact sizes

The 17 model JSONs total 434,954 bytes. The regeneration script is [hierarchy_report.py](../../scripts/active_matter/hierarchy_report.py).

| File | Bytes |
| --- | --- |
| `results/hscd/runs.json` | 3,308 |
| `results/hscd/PROVENANCE.txt` | 1,366 |
| `results/hscd/jepaonly-s42-h20.json` | 25,895 |
| `results/hscd/v63base-jepaonly-s42-l20.json` | 25,891 |
| `results/hscd/vicreg-s42-h20.json` | 25,329 |
| `results/hscd/v63base-vicreg-s42-a800.json` | 25,365 |
| `results/hscd/sigreg-s42-a800.json` | 25,583 |
| `results/hscd/sigreg-s137-a800.json` | 25,567 |
| `results/hscd/sigreg-s2026-h20.json` | 25,675 |
| `results/hscd/v63base-sigreg-s42-l20.json` | 25,572 |
| `results/hscd/sigreg-d4-s42-a800.json` | 25,798 |
| `results/hscd/sigreg-d4-s137-a800.json` | 25,726 |
| `results/hscd/sigreg-d4-s2026-h20.json` | 25,681 |
| `results/hscd/full-l0.3-s42-a800.json` | 25,357 |
| `results/hscd/full-l0.3-s137-a800.json` | 25,529 |
| `results/hscd/full-l0.3-s2026-a800.json` | 25,351 |
| `results/hscd/v63-s1-a800.json` | 25,539 |
| `results/hscd/v63-s42-a800.json` | 25,561 |
| `results/hscd/v63-s137-l20.json` | 25,535 |
| [`tables/budgets.md`](tables/budgets.md) | 3,774 |
| [`tables/estimators.md`](tables/estimators.md) | 14,325 |
| [`tables/main.csv`](tables/main.csv) | 7,456 |
| [`tables/main.md`](tables/main.md) | 5,655 |
| [`tables/per_seed.csv`](tables/per_seed.csv) | 12,639 |
| [`tables/per_seed.md`](tables/per_seed.md) | 17,059 |
| [`tables/standardized.md`](tables/standardized.md) | 5,658 |
| [`figures/absolute_variance.png`](figures/absolute_variance.png) | 249,685 |
| [`figures/absolute_variance.svg`](figures/absolute_variance.svg) | 52,124 |
| [`figures/composition_stacked.png`](figures/composition_stacked.png) | 168,619 |
| [`figures/composition_stacked.svg`](figures/composition_stacked.svg) | 40,149 |
| [`figures/composition_stacked_standardized.png`](figures/composition_stacked_standardized.png) | 169,790 |
| [`figures/composition_stacked_standardized.svg`](figures/composition_stacked_standardized.svg) | 40,152 |
| [`figures/temporal_predictability.png`](figures/temporal_predictability.png) | 265,439 |
| [`figures/temporal_predictability.svg`](figures/temporal_predictability.svg) | 36,639 |

## Analysis

The question is whether V6.3 keeps group physics and predictable dynamics while suppressing fingerprints and nuisance. All numbers below are cross-view estimates on raw embeddings with balanced weights, reported as family means (± SD over seeds) unless a seed is named. The standardized supplement gives the same fractions to within 0.014 for every non-collapsed model. So no conclusion below depends on a few high-variance coordinates.

**V6.3 against VICReg and V2.3: it improves on all four components.**

| | Group fraction | Fingerprint index | Nuisance fraction (A) | Lag excess, h = 16 |
| --- | --- | --- | --- | --- |
| V6.3 | 0.715 ± 0.046 | 0.067 ± 0.047 | 0.0025 | 0.303 ± 0.037 |
| V6.3 s137 (submission) | 0.739 | 0.036 | 0.0027 | 0.290 |
| V2.3 | 0.476 ± 0.121 | 0.341 ± 0.123 | 0.025 | 0.161 ± 0.067 |
| VICReg (2,100 / 3,150 updates) | 0.226 / 0.267 | 0.447 / 0.487 | 0.123 / 0.114 | 0.194 / 0.264 |

- **Fingerprint index.** V6.3's mean is 5× below V2.3's, and the submission seed's is 9× below.
- **Nuisance.** V6.3's augmentation fraction is 10× below V2.3's and 45× below VICReg's.
- **Dynamics.** V6.3 keeps about the same dynamic share as V2.3 (0.23 vs 0.26), and that share is more predictable. Its h = 16 excess is 1.9× V2.3's and 1.1–1.6× VICReg's.
- **Short-horizon tie.** At h = 4, V6.3 and long-budget VICReg are level (0.534 vs 0.509). Most of VICReg's large dynamic share (0.37–0.47) decays faster with horizon.

**V6.3 against SIGReg: a trade-off, not a win.** The SIGReg family suppresses fingerprints and nuisance more strongly than V6.3.

| | Fingerprint index | Nuisance fraction (A) | Dynamic fraction (D) | Lag excess, h = 16 |
| --- | --- | --- | --- | --- |
| SIGReg | 0.0033 ± 0.0020 | 0.0118 | 0.018 | 0.046 |
| SIGReg + D4 | 0.0015 ± 0.0003 | 0.00053 | 0.006 | 0.083 |
| V6.3 s137 | 0.036 | 0.0027 | 0.230 | 0.290 |

- **Fingerprints.** The submission seed's index is 11× SIGReg's and 23× SIGReg + D4's.
- **Nuisance.** V6.3's augmentation fraction is 5× SIGReg + D4's, though still below plain SIGReg's.
- **How SIGReg gets there.** It places 97–99% of its variance in group means and flattens almost all within-group variation, dynamics included.
- **What V6.3 keeps instead.** Its dynamic fraction is 13–38× SIGReg's (0.23 vs 0.006–0.018), and its h = 16 lag excess (family mean) is 3.6× SIGReg + D4's and 6.5× SIGReg's.

So V6.3 keeps predictable within-trajectory dynamics that SIGReg discards. It pays for that with more fingerprint and nuisance variance than SIGReg, though far less than VICReg or V2.3.

**On validation, the near-categorical SIGReg + D4 code is a strong baseline.**
- SIGReg + D4 scores 0.0099 ± 0.0005. V6.3 seeds 42 and 137 beat it (0.0053 and 0.0071); seed 1 does not (0.0146).
- A high group fraction is therefore not sufficient. HSCD measures how much variance sits between group means, not how those means are arranged. The arrangement is what the probes, group checks and anchor chart (technical report §8–9) measure.

**The fingerprint index tracks seed quality within V6.3.**
- Index by seed: s137 0.036 < s42 0.044 < s1 0.122.
- Trajectory CV by seed: 0.0089 < 0.0093 < 0.0284, the same order.
- The index is computed on the training panel. Parameter labels are used only to define diagnostic groups, never by the encoder. With three seeds this is an observation, not a validated selector.

**V6.3's absolute fingerprint variance did not fall.**
- V6.3's fingerprint trace is about the same as V2.3's (1.34 ± 0.94 vs 1.42 ± 0.80). The submission seed's 0.70 is 2× lower than V2.3's.
- The index falls mainly because group-level variance grew 6× (18.6 vs 2.9).
- So V6.3 suppresses fingerprints relative to group physics, not in absolute variance.

**JEPA-only is scale-collapsed.**
- Total trace is 4.9 × 10⁻⁵ (2,100 updates) and 1.5 × 10⁻⁴ (3,150 updates). Median per-dimension SD is 6 × 10⁻⁴ and 1.2 × 10⁻³.
- Validation is 0.625 and 0.630.
- Of that residual variance, 87–88% is augmentation nuisance (A): the near-constant output varies mostly with the view, not with the physics.
- Its lag excess is significant (z = 14–41) but tiny (0.007–0.023).
- Its fractions and index are reported as measured, marked †, and not interpreted.

**Budgets.**
- Every baseline used one sampling copy. V6.3 used 3,150 updates × 2 copies: twice the clips of the 3,150-update baselines and three times those of the 2,100-update ones.
- Extra budget does not move the baselines toward V6.3's profile:
  - SIGReg, seed 42: validation 0.0159 → 0.0239, index 0.0029 → 0.0078.
  - VICReg, seed 42: validation 0.183 → 0.117, but index 0.447 → 0.487 and group fraction still 0.27.
- This is not a matched comparison. The matched one-copy V6.3 (V6.5 ablation A1, seed 137: 3,150 updates × 1 copy, validation 0.0056) has not been decomposed yet.

## Limitations

- **Shared augmentation distribution.** The panel applies uniform shifts and all eight D4 elements to every model. Models trained without D4 (SIGReg, VICReg, JEPA-only, V2.3) are measured on an invariance they were never asked for, which inflates their A component. This is by design (one common distribution), but it favours D4-trained models in the nuisance comparison.
- **Variance, not decodability.** "Group physics" is the variance between (α, ζ) group means. It counts any group-constant feature and says nothing about whether the means are ordered or linearly decodable.
- **Absolute traces are not comparable across objectives.** SIGReg and VICReg target unit per-dimension variance; the relational criteria do not. Fractions and the fingerprint index are the cross-model quantities; absolute traces are best compared within a family.
- **The lag statistic counts directions, not variance.** τ whitens both sides, so a low-variance direction counts as much as a high-variance one. Support ranks are 57–64 for every model, so no model is capped by rank. The shuffled null controls for chance alignment. Read the lag statistic together with the D fraction.
- **Uncertainty.** Bootstrap intervals resample the 45 groups for a fixed encoder; they do not cover training randomness. JEPA-only, VICReg and every long-budget baseline have one seed, and V2.3 is unstable across seeds (validation 0.035–0.186; seed 137's effective rank is 6.3 against 15.7 and 22.1).
- **Estimator effects are small.** Cross-view and plug-in fractions differ by at most 0.031 for every non-collapsed model. The largest finite-view correction is VICReg's A trace (6.16 plug-in vs 8.22 cross-view). The random-effects index keeps a (1 − 1/G) centering bias with G = 45 and is a supplement only.
- **Scope.** The panel uses training trajectories only; no validation or test data and no retraining. The V6.5 ablations and the matched one-copy V6.3 (A1) are not yet in the panel. Each costs about 1.5 GPU-minutes to add.
