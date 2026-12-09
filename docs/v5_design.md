# V5 — Why ζ lags, and a physics-code design

**Status.** Design notes, 2026-12-09. Nothing on this branch is implemented or trained yet. Branch `v5` starts from `v4` (`c335fdb`) and adds only this document and a versions-table row. **The physics code (§4A) is deferred** (Colin, 2026-12-09). The near-term V4 runs in §4B and an early-start fix for V4 are queued on branch `v4`, and observation anchors for V4 are explored on branch `v4.1`.

**In one paragraph.** ζ is not missing from our embeddings, it is under-resolved. The embeddings order ζ correctly, and almost every ζ error is a confusion with the adjacent level. ζ is harder than α for every method, including SIGReg, for three reasons. Its label steps are about half as large. Its visible effect saturates at high ζ. And it acts indirectly and slowly through the orientation field. Our criterion makes this worse: about 40% of our embedding variance is time-within-trajectory and per-simulation content, against about 1% for SIGReg-D4. That spread is small next to an α step but as large as a ζ step. The V4 seed check adds a second failure mode: seeds that escape collapse late end up with clean but low-rank embeddings, in which the ζ directions never develop (§1b). V5 proposes to make the representation stationary along a trajectory with a label-free **physics code**: a part of the embedding that must stay constant along a trajectory and must help the predictor forecast distant windows of the same trajectory.

## 1. Measurements

Frozen seed-42 embeddings, train → validation, z-scored features and labels, kNN with k = 10 and Ridge with penalty 1. These are fixed settings, not `score.py`'s validation-selected ones, so the absolute values differ slightly from official scores. Script and raw output: `tasks/diag-zeta-resolution/` in the control-plane workspace.

| | V2.3-best | V4 | SIGReg-D4 |
|---|---|---|---|
| kNN MSE α / ζ | 0.0115 / 0.0566 | 0.0088 / 0.0469 | 0.0047 / 0.0106 |
| Ridge MSE α / ζ | 0.0252 / 0.0486 | 0.0245 / 0.0396 | 0.0083 / 0.0141 |
| Neighbours with the same α | 97% | 98% | 99% |
| Neighbours with the same ζ / one level off / further | 57 / 39 / 4% | 66 / 33 / 2% | 88 / 12 / 0% |
| Embedding variance explained by the (α, ζ) group | 54% | 59% | **99%** |
| … by α alone / ζ alone | 19% / 13% | 17% / 13% | 34% / 17% |
| kNN ζ MSE at ζ = 1, 3 | 0.001, 0.002 | 0.001, 0.002 | 0.000, 0.000 |
| kNN ζ MSE at ζ = 9, 11, 13 | 0.077, 0.089, 0.094 | 0.064, 0.081, 0.067 | 0.036, 0.006, 0.016 |
| kNN ζ MSE, window starts 0–9 / 50+ | 0.084 / 0.041 | 0.069 / 0.039 | 0.019 / 0.012 |
| kNN α MSE, window starts 0–9 / 10+ | 0.080 / ≤ 0.004 | 0.062 / ≤ 0.002 | 0.035 / 0.000 |
| kNN ζ MSE by α = −5 … −1 | .066 .041 .021 .136 .054 | .060 .020 .012 .130 .056 | .015 .005 .005 .008 .026 |

The validation split shares 16 of the 45 parameter groups with train, so the per-level rows rest on a few simulations each. Treat the per-α row as suggestive.

## 1b. Two failure modes (V4 seed check)

V4 seeds 137 and 2026 escaped the early stall about 500 updates late. Their evaluations (best checkpoint, raw validation) show that they do not fail like seed 42:

| V4 run | Selection MSE | ζ ridge / kNN | Effective rank | Validation variance: parameter groups / sibling simulations / within-simulation time |
|---|---|---|---|---|
| Seed 42 | 0.0300 | 0.040 / 0.047 | 19.8 | 74% / 4% / 22% |
| Seed 137 | 0.0593 | 0.122 / 0.088 | 10.8 | 92% / 0.4% / 7% |
| Seed 2026 | 0.0440 | 0.070 / 0.073 | 10.6 | 93% / 0.3% / 7% |

1. **Blurred ζ (seed 42).** High rank, with ζ present but overlapped by about 22% within-simulation time variance. Sections 2 and 3 describe this mode.
2. **Undeveloped ζ (seeds 137 and 2026).** The embedding is almost purely parameter-group variance, with little time or fingerprint content, but it has only about 11 effective dimensions. The directions that separate adjacent ζ levels have not grown yet. This mode is about training dynamics, not nuisance. ζ arrives last in stepwise learning, so a late escape leaves too few updates for it. Seed 2026 was still improving at update 2100.

The two modes call for different fixes. Mode 2 needs a faster or earlier escape (λ warm-up, earlier replica partners, or an early scaffold such as observation anchors), or more updates. Mode 1 needs less non-parameter variance (better partners, D4, or the physics code). Any V5 design should be checked against both: the physics code's prediction pressure could help mode 2 as well, but only if the code is learned early.

## 2. Why ζ is harder for every method

1. **Finer label steps.** α has 5 levels (train SD 1.45), so one step is 0.69 SD of the z-scored label. ζ has 9 levels (train SD 5.21), so one step is 0.38 SD. A probe needs about twice the resolution on ζ. One adjacent-level confusion costs 0.15 in squared error for ζ, against 0.48 for α. Our embeddings separate every α level, so the remaining errors are almost all adjacent-ζ confusions.
2. **Saturation.** ζ = 1 and 3 are identified almost perfectly by every model. Errors concentrate at ζ ≥ 7. The brief describes the data as spanning "the transition from an isotropic to a nematic state". Our reading, not yet tested: weak alignment is qualitatively different, while extra alignment strength changes little once the rods are strongly aligned.
3. **Indirect and slow.** In the brief, α is the active dipole strength and ζ the steric alignment strength. The active stress sets how hard the fluid is driven, so α shows in the velocity and strain-rate magnitudes immediately: α error is near zero from window 10 on. Alignment acts on the orientation tensor and reaches the flow only through the active stress. Its signature is order and texture that develop over the trajectory, so ζ error is highest in early windows. Its visibility also depends on α, since ζ error varies about tenfold across α levels.
4. **Learned late.** In the input, ζ is a weaker direction than α. Self-supervised training picks up directions roughly in order of strength. In V3.2 we saw α learned by update 250–750, with ζ arriving only as the effective rank grew from about 5 to 19. Seeds that stall at low rank never learn ζ ([V3.2 trials](v3.2_trials.md) §2).

## 3. Why it is worse for our criterion

The relational criterion ([objective](../physics_jepa/v2_1/objective.py)) penalizes the squared covariance of the batch. It rewards the cross-covariance between related pairs:

| Relation | Rewards variance shared by | What that keeps besides α and ζ |
|---|---|---|
| view | two augmentations of one clip | everything specific to the clip: its time and its simulation |
| trajectory | two windows of one simulation | the simulation's fingerprint |
| future | within-simulation differences aligned with their futures' differences | within-simulation change over time |
| replica (V3/V4) | windows of two look-alike simulations | only what the pair shares, so parameters when the pair is pure |

Only the replica relation tells the model that two different simulations share physics. That is why partner purity governs ζ. With the 92%-pure diagnostic table, fingerprint share fell to 0.004 and both seeds reached 0.023–0.025 ([V4](v4_lda.md), fixed-table diagnostics). The remaining roughly 40% of non-parameter variance is harmless for α's large steps but overlaps ζ's small ones. It also organizes kNN neighbourhoods by time, not by physics.

## 4. Directions

### A. Physics code (V5 proper)

**Idea.** Split the encoder output $z=[s,h]$ into a physics code $s$ and a state $h$. Two pressures act on $s$:
- **Constant along a trajectory.** A trajectory relation on $s$ alone, with pairs drawn far apart in time.
- **Useful for dynamics.** The predictor receives the context embedding plus $s$ from a different window of the same trajectory, far away in time, and must predict the target embedding.

**Why this isolates the parameters.** The flows are chaotic, so details of the initial condition decorrelate over long gaps. The only information that is constant along a trajectory and helps prediction at all times is the physics, α and ζ. This gives a label-free definition of the parameters. Because ζ shapes how the order evolves, prediction pushes $s$ to resolve ζ directly, instead of waiting for it to emerge late in training.

**Related work.** Context-informed dynamics models learn a per-environment code that conditions a shared dynamics model (CoDA, Kirchmeyer et al., ICML 2022). Sequential models split static and dynamic factors (Li & Mandt, ICML 2018).

**Open design questions.**
- **Size of $s$.** How large $s$ should be, and whether the split is hard (fixed coordinates) or soft (a learned projection).
- **Gap distribution.** Choose the minimum gap from the measured decorrelation time, for example the lag curve in `eval/panel_J32.json`, so that $s$ cannot carry the fingerprint.
- **Cross-simulation pressure.** Whether $s$ also gets the V4 replica relation, to suppress fingerprints that survive long gaps.
- **Embedding layout.** Whether the probes see all of $z$ or the encoder is designed so that $s$ dominates $z$. The scored embedding must remain the encoder's output.
- **Anti-collapse on $s$.** How the relational criterion applies to $s$, so that $s$ cannot collapse to a constant that the predictor ignores.

**Rules check.**
- The brief allows changing the encoder and the predictor "as long as the model remains a JEPA". A predictor that also sees a code from another window of the same trajectory still predicts target embeddings from context embeddings. We should confirm this reading before building.
- Trajectory IDs and window starts are already used by the trajectory relation. No α or ζ labels are used.
- If the predictor changes, the brief requires retraining the baselines with the same predictor.

**Falsification test.** If $s$ is working, the share of its variance explained by the (α, ζ) group should approach SIGReg-D4's 99%. Adjacent-ζ confusion should fall well below V4's 33%. If $s$ instead tracks the fingerprint (high group-within variance), the gap is too short or the replica pressure is needed.

### B. V4 + D4 (near term, branch `v4`)

ζ mostly lives in the orientation tensor. Its raw components are dominated by the local orientation angle, a nuisance that D4 rotations and reflections remove. This is a ζ-specific reason why SIGReg-D4 (0.0094) beats SIGReg (0.0159). D4 slowed V2.3's escape from collapse at λ = 0.3, so run it with the [V3.2](v3.2_trials.md) λ warm-up.

### C. Time-matched mining (near term, branch `v4`)

V4 averages each trajectory over time before mining, so the build-up over time can masquerade as a ζ difference. A time-matched descriptor would compare trajectories window by window at equal starts, for example by concatenating time-binned means. Test it offline first: partner purity on existing `development.npz` files, with no training.

## 5. Next steps (V5 itself not started)

1. Agree on the design questions in §4A, then write the implementation spec.
2. V4 seeds 137 and 2026 reported best 0.0590 and 0.0446, so V4 fails the ≤ 0.040 robustness rule ([V4](v4_lda.md)). Queued on `v4`: λ warm-up and earlier partners (mode 2), and D4 with the warm-up (§4B). On `v4.1`: observation anchors as an early scaffold. C (time-matched mining) is not scheduled.
3. Extra diagnostics worth running before V5:
   - ζ signal by channel group (orientation tensor vs flow) in raw-field statistics;
   - the α × ζ interaction;
   - whether ζ confusions follow the isotropic–nematic regime.
