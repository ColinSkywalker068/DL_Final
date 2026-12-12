# Official active_matter scores

These are the official validation and test scores for our methods (V6.3, V6.2, V6), the course baselines (SIGReg, VICReg, and JEPA without anti-collapse, all on the same encoder, predictor and pipeline), and the strongest known reference, SIGReg + D4 (SIGReg with our D4 augmentation). Per-run results are in [official_scores.csv](official_scores.csv), with original scorer output in [raw/](raw/). The unmodified course scorer `instructions/score.py` (SHA-256 prefix `da90da7af110`) scored each run’s best checkpoint using its official three-split embedding archive `team-best.npz`, once in validation mode and once with `--test`. V6.3 uses `configs/v2_1/v6_3.yaml` and 3,150 updates. V6.2 reproduces the five V6.1 `combo` runs through the `configs/v2_1/v6_2.yaml` preset. V6 uses the `configs/v2_1/v6.yaml` preset on branch `v6`. The plain baselines ran at both 2,100 and 3,150 updates. The test split was used only for final reporting. Selection excluded test scores, as required by course rule 5. [V6.3 method](../docs/v6.3_long_run.md) · [V6.2 method](../docs/v6.2.md) · [V6 method](../docs/v6.md) · [Course rules](../instructions/project.pdf)

## Table 1. Official MSE on seeds 42, 137, and 2026

This table covers the 2,100-update runs. VICReg and JEPA without anti-collapse have results for seed 42 only. Means use the available seeds in this table. Official MSE is the average of the printed linear and kNN columns. The CSV and tables display MSE to four decimal places, rounding exact ties up, except where Table 4 shows five decimals. Summary statistics use the official MSE before this final rounding.

| Method | Val 42 / 137 / 2026 | Val mean | Test 42 / 137 / 2026 | Test mean | Test mean linear α | Test mean linear ζ | Test mean linear | Test mean kNN α | Test mean kNN ζ | Test mean kNN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V6.2 | 0.0105 / 0.0073 / 0.0118 | 0.0099 | 0.0167 / 0.0168 / 0.0212 | 0.0182 | 0.0226 | 0.0197 | 0.0211 | 0.0129 | 0.0176 | 0.0153 |
| V6 | 0.0105 / 0.0109 / 0.0136 | 0.0117 | 0.0216 / 0.0218 / 0.0234 | 0.0223 | 0.0304 | 0.0186 | 0.0245 | 0.0247 | 0.0155 | 0.0200 |
| SIGReg (baseline) | 0.0159 / 0.0132 / 0.0119 | 0.0137 | 0.0307 / 0.0326 / 0.0304 | 0.0312 | 0.0555 | 0.0193 | 0.0374 | 0.0355 | 0.0145 | 0.0250 |
| SIGReg + D4 (strongest known reference) | 0.0094 / 0.0101 / 0.0105 | 0.0100 | 0.0221 / 0.0211 / 0.0278 | 0.0236 | 0.0393 | 0.0175 | 0.0284 | 0.0250 | 0.0126 | 0.0188 |
| VICReg (baseline) | 0.1834 / — / — | 0.1834 | 0.2292 / — / — | 0.2292 | 0.1725 | 0.3441 | 0.2583 | 0.1115 | 0.2885 | 0.2000 |
| JEPA, no anti-collapse (baseline) | 0.6207 / — / — | 0.6207 | 0.7038 / — / — | 0.7038 | 0.4746 | 0.9280 | 0.7013 | 0.4613 | 0.9513 | 0.7063 |

Every method has higher mean official MSE on test than on validation.

## Table 2. Official MSE across all six V6 seeds

| Seed | Validation | Test |
| --- | ---: | ---: |
| 42 | 0.0105 | 0.0216 |
| 137 | 0.0109 | 0.0218 |
| 2026 | 0.0136 | 0.0234 |
| 1 | 0.0144 | 0.0216 |
| 2 | 0.0124 | 0.0213 |
| 3 | 0.0105 | 0.0217 |
| Mean ± population SD | 0.0120 ± 0.0015 | 0.0219 ± 0.0007 |

## Table 3. Official MSE across all five V6.2 seeds

| Seed | Validation | Test |
| --- | ---: | ---: |
| 42 | 0.0105 | 0.0167 |
| 137 | 0.0073 | 0.0168 |
| 2026 | 0.0118 | 0.0212 |
| 1 | 0.0104 | 0.0132 |
| 2 | 0.0110 | 0.0211 |
| Mean ± population SD | 0.0102 ± 0.0015 | 0.0178 ± 0.0030 |

On these same five seeds, V6 averages 0.0123 on validation and 0.0219 on test.

## Table 4. Official MSE at 3,150 updates

The V6.3 mean weights each seed equally. Each long plain baseline ran at seed
42. Aggregates retain five decimal places from the printed scorer values.
[Matched V6.2 comparison](../docs/v6.3_long_run.md#official-scores)

| Method | Updates | Seed(s) | Val MSE | Test MSE |
| --- | ---: | --- | ---: | ---: |
| V6.3 | 3,150 | 42 | 0.00525 | 0.01300 |
| V6.3 | 3,150 | 137 | 0.00710 | 0.01195 |
| V6.3 | 3,150 | 1 | 0.01465 | 0.01720 |
| **V6.3 mean** | **3,150** | **42, 137, 1** | **0.00900** | **0.01405** |
| SIGReg (baseline) | 3,150 | 42 | 0.02390 | 0.04040 |
| VICReg (baseline) | 3,150 | 42 | 0.11675 | 0.10875 |
| JEPA without anti-collapse (baseline) | 3,150 | 42 | 0.63020 | 0.68545 |

## Table 5. Per-run test scores

Per-run validation scores are in the [CSV](official_scores.csv). Complete scorer outputs and test receipts are in [raw/](raw/).

| File | Method | Seed | F | Linear α | Linear ζ | Linear | λ | kNN α | kNN ζ | kNN | k | Official |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v63-s42-a800.npz` | V6.3 | 42 | 4 | 0.0187 | 0.0131 | 0.0159 | 1 | 0.0107 | 0.0095 | 0.0101 | 50 | 0.0130 |
| `v63-s137-l20.npz` | V6.3 | 137 | 4 | 0.0153 | 0.0122 | 0.0138 | 10 | 0.0088 | 0.0114 | 0.0101 | 20 | 0.0120 |
| `v63-s1-a800.npz` | V6.3 | 1 | 4 | 0.0154 | 0.0232 | 0.0193 | 10 | 0.0096 | 0.0206 | 0.0151 | 5 | 0.0172 |
| `v61-combo-s42-a800.npz` | V6.2 | 42 | 4 | 0.0220 | 0.0188 | 0.0204 | 10 | 0.0151 | 0.0108 | 0.0129 | 10 | 0.0167 |
| `v61-combo-s137-a800.npz` | V6.2 | 137 | 4 | 0.0165 | 0.0182 | 0.0173 | 0.1 | 0.0105 | 0.0219 | 0.0162 | 20 | 0.0168 |
| `v61-combo-s2026-a800.npz` | V6.2 | 2026 | 4 | 0.0294 | 0.0220 | 0.0257 | 0.001 | 0.0131 | 0.0202 | 0.0167 | 50 | 0.0212 |
| `v61-combo-s1-a800.npz` | V6.2 | 1 | 4 | 0.0153 | 0.0182 | 0.0167 | 1 | 0.0084 | 0.0108 | 0.0096 | 10 | 0.0132 |
| `v61-combo-s2-a800.npz` | V6.2 | 2 | 4 | 0.0236 | 0.0229 | 0.0233 | 1 | 0.0182 | 0.0196 | 0.0189 | 20 | 0.0211 |
| `v41-alignfaded4-s42-a800.npz` | V6 | 42 | 4 | 0.0300 | 0.0207 | 0.0253 | 1 | 0.0193 | 0.0163 | 0.0178 | 20 | 0.0216 |
| `v41-alignfaded4-s137-a800.npz` | V6 | 137 | 4 | 0.0258 | 0.0209 | 0.0234 | 0.001 | 0.0238 | 0.0167 | 0.0202 | 20 | 0.0218 |
| `v41-alignfaded4-s2026-a800.npz` | V6 | 2026 | 4 | 0.0353 | 0.0142 | 0.0247 | 10 | 0.0309 | 0.0134 | 0.0221 | 20 | 0.0234 |
| `v41-alignfaded4-s1-a800.npz` | V6 | 1 | 4 | 0.0285 | 0.0188 | 0.0237 | 1 | 0.0209 | 0.0182 | 0.0195 | 10 | 0.0216 |
| `v41-alignfaded4-s2-a800.npz` | V6 | 2 | 4 | 0.0291 | 0.0155 | 0.0223 | 100 | 0.0228 | 0.0176 | 0.0202 | 10 | 0.0213 |
| `v41-alignfaded4-s3-a800.npz` | V6 | 3 | 4 | 0.0288 | 0.0171 | 0.0229 | 1 | 0.0270 | 0.0138 | 0.0204 | 20 | 0.0217 |
| `sigreg-s42-a800.npz` | SIGReg | 42 | 4 | 0.0519 | 0.0184 | 0.0352 | 0.1 | 0.0376 | 0.0149 | 0.0262 | 10 | 0.0307 |
| `sigreg-s137-a800.npz` | SIGReg | 137 | 4 | 0.0562 | 0.0209 | 0.0386 | 1 | 0.0374 | 0.0155 | 0.0265 | 50 | 0.0326 |
| `sigreg-s2026-h20.npz` | SIGReg | 2026 | 4 | 0.0583 | 0.0187 | 0.0385 | 0.01 | 0.0315 | 0.0130 | 0.0223 | 20 | 0.0304 |
| `sigreg-d4-s42-a800.npz` | SIGReg + D4 (reference) | 42 | 4 | 0.0283 | 0.0165 | 0.0224 | 0.1 | 0.0277 | 0.0158 | 0.0217 | 20 | 0.0221 |
| `sigreg-d4-s137-a800.npz` | SIGReg + D4 (reference) | 137 | 4 | 0.0389 | 0.0155 | 0.0272 | 0.1 | 0.0213 | 0.0085 | 0.0149 | 20 | 0.0211 |
| `sigreg-d4-s2026-h20.npz` | SIGReg + D4 (reference) | 2026 | 4 | 0.0507 | 0.0206 | 0.0357 | 1 | 0.0260 | 0.0136 | 0.0198 | 10 | 0.0278 |
| `vicreg-s42-h20.npz` | VICReg | 42 | 4 | 0.1725 | 0.3441 | 0.2583 | 100 | 0.1115 | 0.2885 | 0.2000 | 20 | 0.2292 |
| `jepaonly-s42-h20.npz` | JEPA, no anti-collapse | 42 | 4 | 0.4746 | 0.9280 | 0.7013 | 100 | 0.4613 | 0.9513 | 0.7063 | 50 | 0.7038 |
| `v63base-sigreg-s42-l20.npz` | SIGReg (3,150-update baseline) | 42 | 4 | 0.0613 | 0.0359 | 0.0486 | 0.1 | 0.0343 | 0.0301 | 0.0322 | 50 | 0.0404 |
| `v63base-vicreg-s42-a800.npz` | VICReg (3,150-update baseline) | 42 | 4 | 0.1157 | 0.1435 | 0.1296 | 100 | 0.0619 | 0.1138 | 0.0879 | 50 | 0.1088 |
| `v63base-jepaonly-s42-l20.npz` | JEPA without anti-collapse (3,150-update baseline) | 42 | 4 | 0.4049 | 0.9298 | 0.6674 | 100 | 0.4028 | 1.0042 | 0.7035 | 50 | 0.6855 |

## Provenance

The SHHPC source archives are under `/scratch/yz11445/fall26/archive/` in `v63-2026-12-10/` (V6.3 and the 3,150-update baselines), `v61-2026-12-10/` (V6.2), `v6-2026-12-10/` (V6), and `baselines-2026-12-10/` (2,100-update baselines and SIGReg + D4). Each contains a `README.md` and `MANIFEST.sha256`. The run directories and checkpoints are stored in those archives outside the repository.

The V6.3 raw files reproduce the archive outputs verbatim for the three V6.3 runs and the three 3,150-update baselines. The V6.2 raw files contain the five `combo` rows from the V6.1 archive. The test output includes the scorer's receipt for each run. Each copied embedding matches the archive's full SHA-256 and the prefix in its test receipt.

## Embedding archives (`npz/`)

`npz/v6_3/`, `npz/v6_2/`, `npz/v6/`, and `npz/baselines/` hold the exact `team-best.npz` file that `score.py` scored for each run (official
three-split format: `X_train/X_val/X_test`, `y_*`, `ids_*`, `num_frames`; d = 64). Each file is named `<run>.npz`, so
re-scoring reproduces the receipts in `raw/` byte for byte (the receipt `file` hash is in the CSV column `npz_sha12`).
To re-score, from the repository root with the dataset available:

```bash
python instructions/score.py --data /path/to/active_matter results/npz/{v6_3,v6_2,v6,baselines}/*.npz          # validation
python instructions/score.py --test --data /path/to/active_matter results/npz/{v6_3,v6_2,v6,baselines}/*.npz   # test
```

These files contain embeddings only (no model weights). The checkpoints stay in the archives listed above.

## OOD reruns

See the [13 seed-137 OOD results](ood/README.md) for the official validation and test scores, including both sampling-copy settings and their matched horizon ablations. Their rows in the official CSV use the archive label `ood-2026-12-12`.
