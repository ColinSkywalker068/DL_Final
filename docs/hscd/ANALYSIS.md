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
