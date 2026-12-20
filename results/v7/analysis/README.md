# V7 analysis results

This snapshot covers the three completed V7 seeds and the matched OOD V6.3 seed-137 reference.

## Unaugmented covariance

The analysis uses the frozen training embeddings for all 175 trajectories, 45 physical groups, and 74 clip starts per trajectory. It reports group-balanced covariance traces and shares for group physics, trajectory fingerprints, and temporal dynamics. The unaugmented export has a single view per clip. [Full numerical results](unaugmented_train_only.csv)

| Encoder | Group physics | Fingerprint | Dynamics |
| --- | ---: | ---: | ---: |
| V6.3 seed 137 | 68.40% | 6.41% | 25.20% |
| V7 seed 137 | 75.63% | 1.14% | 23.23% |
| V7 seed 42 | 75.71% | 0.71% | 23.58% |
| V7 seed 1 | 71.30% | 5.39% | 23.31% |

The completed four-way baseline analysis covers 21 encoders. Its report separates the supplied ConvEncoder cohort from the architecture-matched comparisons. [Tables, figures, and raw summaries](../../hscd/comparison/README.md)

## Four-view HSCD

The completed V7 HSCD analysis includes all three V7 seeds and the matched V6.3 seed-137 reference. All four use the same 51,800-input training panel, with identical view and lag plans. The seed-137 comparison estimates a 5.26 percentage-point reduction in the fingerprint share and a 7.12 percentage-point increase in group physics. [Report, tables and figures](hscd/report/README.md) · [Raw panels](hscd/raw/) · [Verification](hscd/verification.txt)

## OOD V7 ablations

The new relation ablation results include the validation-selected checkpoints, training histories, raw validation probes, fingerprint analysis, and validation collapse panels. The [ablation archive](ablations/README.md) records the available official test and full HSCD outputs as they complete.

## Scoring and technical checks

The official test score table records linear and kNN MSE for all three V7 seeds, the mean of the printed scores, the packed validation MSE, and the checkpoint and receipt hashes. The release directory contains the seed-137 submission receipt. [Official scores](official_scores.csv) · [Submission receipt](../score-receipt.txt)

The technical audit checked the supplied split identities, the training-only replica tables, the observation anchors, sampled frozen embeddings, and the logged checkpoint-selection history. [Audit output](audit_checks.txt)
