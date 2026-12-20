# V7 ablation sheet

V7 is the submitted RhoReg model: V6.3 with the alignment-anchor weight raised from 0.25 to 0.40 ([preset](configs/v2_1/v7.yaml),
[release](results/v7/README.md)). This sheet lists the **clean** V7 ablations: runs that differ from `v7.yaml` in exactly one factor.
It records the ones already run, on the course platform or on our clusters, and ranks the ones still to run.

The V6.3 ablations on `ood-exps` and in the V6.5 round changed one factor of V6.3, so against V7 they differ in two (that factor and
the anchor weight). They are listed at the end as related evidence, not as V7 ablations.

## Protocol

- **Base:** `v7.yaml`, seed 137, two sampling copies, the 3,150-update schedule stopped at u3000 (`--stop-after 3000`), checkpoint
  selected by packed validation. This matches the V7 release run and the matched SIGReg control.
- **Hardware:** two A100-SXM4-40GB on the course platform (`c24m170-a100-2`), like V7 seed 137 and the SIGReg control. Identical
  configurations differ by 1.0–2.5× across GPU types and counts, so every run here uses two A100s. Runs on our clusters are compared
  only with a V7 reference on the same GPU type.
- **Decisions use validation only.** Following `OOD_EXPERIMENTS.md`, the official test score is computed at most once per reported
  run, for the final table, and plays no role in selection.
- **Reading a single seed:** treat a difference of about 2× or more as clear. Ranks 1–4 can be repeated at seeds 42 and 1 against the
  other two V7 release seeds when cards allow.

## Already run (clean)

| Factor changed | Run | Where | Validation | V7 reference (same hardware) |
| --- | --- | --- | --- | --- |
| None (V7 itself) | V7 seeds 137 / 42 / 1 | platform, 2× A100 | packed 0.006352 / 0.006079 / 0.006878; official 0.00630 (s137) | — |
| None (V7 itself) | `v65-b5-s42-l20`, `v65-b5-s137-a800`, `v65-b5-s137-tmulti` | our clusters | official 0.005848 / 0.005932 / 0.005827 | — |
| **Criterion → SIGReg** (matched control) | `sigreg-matched-s137` ([report](results/v7/analysis/followup/sigreg-matched-s137/README.md)) | platform, 2× A100 (teammate's account) | packed 0.003051 | V7 s137: 0.006352 |
| **Anchor weight 0.40 → 0.25** (= V6.3) | `ood-v63-full-s137` | platform, 2× A100 | official 0.00960 | V7 s137: 0.00630 |
| Anchor weight 0.40 → 0.25 | `v63-s42-a800`, `v63-s137-l20`, `v63-s1-a800` | our clusters | official 0.005266 / 0.007119 / 0.01461 | no V7 run on these GPU types |
| Anchor weight 0.40 → 0.15 | `v65-b4-s42-l20`, `v65-b4-s137-l20` | our clusters | official 0.02016 / 0.01753 | s42: `v65-b5-s42-l20` 0.005848 |
| **No anchors** | `v65-a6-s42-l20`, `v65-a6-s137-tmulti`, `v65-a6-s1-l20` | our clusters | official 0.02463 / 0.02502 / 0.01103 | s42: `v65-b5-s42-l20`; s137: `v65-b5-s137-tmulti` |

## To run (clean), in rank order

Seed 137, two A100s, one factor changed. Each preset is a full copy of `v7.yaml`; `tests/test_v7_presets.py` checks the change.
Removing a relation renormalizes the remaining relation weights to sum to 1 at both ends of the replica ramp
(`[view, trajectory, future, replica]` goes from `[⅓, ⅓, ⅓, 0]` to `[¼, ¼, ¼, ¼]` between u500 and u1000).

| Rank | Ablation | Preset | Change vs V7 | Question |
| ---: | --- | --- | --- | --- |
| 1 | No future relation | `v7_r3_nofuture` | weights `[½, ½, 0, 0]` → `[⅓, ⅓, 0, ⅓]` | Does predicting the change between starts matter? |
| 2 | No replica relation | `v7_r4_noreplica` | remove the miner and both weight lists (⅓ each on view, trajectory, future) | Does pairing across simulations matter? |
| 3 | No trajectory relation | `v7_r2_notraj` | weights `[½, 0, ½, 0]` → `[⅓, 0, ⅓, ⅓]` | Does agreement across one simulation's start times matter? |
| 4 | No view relation | `v7_r1_noview` | weights `[0, ½, ½, 0]` → `[0, ⅓, ⅓, ⅓]` | Does agreement across augmented views matter? |
| 5 | No anchors | `v7_s6_noanchor` | remove `observation` | Platform-matched version of the cluster runs above; tells how much of V7 (and of the SIGReg control) rests on the anchors |
| 6 | Future relation without its matched control | `v7_r5_nocontrol` | `criterion.kind: no-control` | Does subtracting the second start's prediction matter? |
| 7 | No per-horizon readers | `v7_r6_identityreaders` | `criterion.kind: identity-readers` | Do the learned orthogonal readers matter? |
| 8 | View relation only | `v7_r7_viewonly` | `criterion.kind: view-only`; no miner | The minimal relational criterion: covariance cost plus one relation |
| 9 | No D4 | `v7_s5_nod4` | `augmentation.group: shift` | |
| 10 | One copy | `v7_s1_onecopy` | `sampling.copies: 1` | |
| 11 | No predictor horizon embedding | `v7_s7_nohorizon` | `model.horizon_embedding: false` | |
| 12 | Hard top-1 partners | `v7_s3_hard` | `replica_mining.k: 1`, no soft sampling | |
| 13 | Plain-mean miner (no LDA) | `v7_s8_meanminer` | remove `descriptor: lda`, `lda_dims` | |
| 14 | D4 on every clip | `v7_s4_fulld4` | remove `d4_prob` | |
| 15 | Short schedule | `v7_s2_short` | `train.updates: 2100` (warm-up 346) | |
| 16 | λ 0.2 | `v7_l1_lam02` | `criterion.lam: 0.2` | λ 0.2 beat λ 0.3 on all three V6.3 seeds |
| 17 | λ 0.1 | `v7_l2_lam01` | `criterion.lam: 0.1` | Does a weaker criterion keep improving? |
| 18 | Matched VICReg (optional) | `v7_m2_vicreg` | `kind: vicreg`, λ 1.0; no miner | Same question as the SIGReg control, for VICReg |

Not run, by decision: further SIGReg variants (the matched control above answers that question) and JEPA without an anti-collapse
term (covered by the V6.3-round baselines).

## Launch

Set up the workspace, data pack and observation archive as in [OOD_EXPERIMENTS.md](OOD_EXPERIMENTS.md#before-rank-1), and use its
`a100-2` target file. Run one command at a time in rank order:

```bash
target=a100-2
gpus=2
anchor=(--override "observation.path=$obs")
sub() { scripts/active_matter/submit_v2_1.sh "$1" --target "$target" --gpus "$gpus" --variant "$2" --seed 137 \
          --stop-after "${3:-3000}" "${anchor[@]}" --pack "$pack"; }
# No-anchor preset: never pass the observation path (see below).
sub_noanchor() { scripts/active_matter/submit_v2_1.sh "$1" --target "$target" --gpus "$gpus" --variant "$2" --seed 137 \
          --stop-after 3000 --pack "$pack"; }

sub ood7-r3-nofuture-s137        v7_r3_nofuture
sub ood7-r4-noreplica-s137       v7_r4_noreplica
sub ood7-r2-notraj-s137          v7_r2_notraj
sub ood7-r1-noview-s137          v7_r1_noview
sub_noanchor ood7-s6-noanchor-s137 v7_s6_noanchor
sub ood7-r5-nocontrol-s137       v7_r5_nocontrol
sub ood7-r6-identityreaders-s137 v7_r6_identityreaders
sub ood7-r7-viewonly-s137        v7_r7_viewonly
sub ood7-s5-nod4-s137            v7_s5_nod4
sub ood7-s1-onecopy-s137         v7_s1_onecopy
sub ood7-s7-nohorizon-s137       v7_s7_nohorizon
sub ood7-s3-hard-s137            v7_s3_hard
sub ood7-s8-meanminer-s137       v7_s8_meanminer
sub ood7-s4-fulld4-s137          v7_s4_fulld4
sub ood7-s2-short-s137           v7_s2_short 2100
sub ood7-l1-lam02-s137           v7_l1_lam02
sub ood7-l2-lam01-s137           v7_l2_lam01
sub ood7-m2-vicreg-s137          v7_m2_vicreg
```

Never pass `--override observation.path=...` to `v7_s6_noanchor`: the loader treats any observation key as enabling the anchors, so
the run would train with anchors at a constant weight of 0.25 instead of none. The original no-anchor run (`ood-6-noanchor-s137`)
also omitted it. Append `--dry-run` to any line to print the resolved configuration first. Evaluate and record each run as in
[OOD_EXPERIMENTS.md](OOD_EXPERIMENTS.md#evaluate-and-record).

## Cost

V7 seed 137 used 9.20 allocated GPU-hours on two A100s. One copy roughly halves that; the short schedule takes about two thirds.

| Ranks | Runs | GPU-hours |
| --- | ---: | ---: |
| 1–4 (relations) | 4 | about 37 |
| 5–8 | 4 | about 37 |
| 9–15 (scaffold) | 7 | about 56 |
| 16–18 | 3 | about 28 |
| All | 18 | about 158 |
| Ranks 1–4 at seeds 42 and 1 | 8 | about 74 |

## Results

The completed runs and their frozen encoder artifacts are published in the [V7 OOD ablation archive](results/v7/analysis/ablations/README.md). The [score summary](results/v7/analysis/ablations/scores.md) and [run table](results/v7/analysis/ablations/runs.csv) include the separate linear and kNN scores, official test results when available, and collapse evaluation status.

| Rank | Ablation | Run | Selected update | Post-hoc val | Ratio to V7 s137 (0.006335) | GPU-h |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | No future relation | `ood7-r3-nofuture-s137` | 3000 | 0.004405 | 0.70 | 9.186 |
| 2 | No replica relation | `ood7-r4-noreplica-s137` | 2000 | 0.016308 | 2.57 | 7.979 |
| 3 | No trajectory relation | `ood7-r2-notraj-s137` | 3000 | 0.009710 | 1.53 | 9.194 |
| 4 | No view relation | `ood7-r1-noview-s137` (pending) | | | | |
| 5 | No anchors | | | | | |
| 6 | No matched control | | | | | |
| 7 | No per-horizon readers | | | | | |
| 8 | View relation only | | | | | |
| 9 | No D4 | | | | | |
| 10 | One copy | | | | | |
| 11 | No horizon embedding | | | | | |
| 12 | Hard top-1 partners | | | | | |
| 13 | Plain-mean miner | | | | | |
| 14 | D4 on every clip | | | | | |
| 15 | Short schedule | | | | | |
| 16 | λ 0.2 | | | | | |
| 17 | λ 0.1 | | | | | |
| 18 | Matched VICReg | | | | | |

## Related evidence (V6.3 base, not clean for V7)

These change one factor of V6.3 (anchor weight 0.25), so they differ from V7 in two:

- **Platform, seed 137** ([results/ood/README.md](results/ood/README.md)): one-copy V6.3 and its ablations (hard top-1, no horizon
  embedding, D4 on every clip, short schedule, no D4, no miner, no anchors), two-copy V6.3 without the horizon embedding, and the plain
  SIGReg, VICReg and JEPA-only baselines.
- **Our clusters, three seeds** ([docs/v6.5_ablation.md](docs/v6.5_ablation.md)): one copy, short schedule, hard top-1, D4 on every
  clip, no D4, no miner, plus the tuning round (three copies, λ 0.2 and 0.5, anchor floor, 16 LDA dimensions, 128-dimensional latent).
- **Our clusters, OOD protocol, three seeds** (`origin/ood-exps`, `docs/ood_reference_results.md`, uncommitted copy in
  `wt-ood`): no horizon embedding, plain-mean miner, all 175 trajectories per update.
