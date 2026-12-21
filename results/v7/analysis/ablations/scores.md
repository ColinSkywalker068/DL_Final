# V7 OOD ablation scores

Lower MSE is better. Test means average the two printed official scores.

| Ablation | Selected update | Val linear | Val kNN | Val mean | Test linear | Test kNN | Test mean | HSCD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| No future relation | 3000 | 0.00727 | 0.00154 | 0.00441 | 0.01630 | 0.00870 | 0.01250 | COMPLETED |
| No replica relation | 2000 | 0.01474 | 0.01787 | 0.01631 | 0.02900 | 0.02480 | 0.02690 | COMPLETED |
| No trajectory relation | 3000 | 0.01552 | 0.00389 | 0.00971 | 0.02230 | 0.01120 | 0.01675 | COMPLETED |
| No view relation | — | — | — | — | — | — | — | PENDING |

The original V7 seed-137 official test mean was 0.00910. The ablation scores are single-seed comparisons.

## Validation panel collapse diagnostics

The 32-pair validation panel measures augmentation (A), dynamics (D), and between-trajectory (P) variance.

| Ablation | Total variance | Effective rank | A share | D share | P share | Lag-16 excess |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No future relation | 33.7565 | 28.0757 | 0.03% | 17.33% | 82.64% | 0.2271 |
| No replica relation | 19.7959 | 30.4981 | 0.02% | 23.06% | 76.92% | 0.3775 |
| No trajectory relation | 23.1998 | 33.7098 | 0.02% | 59.26% | 40.72% | 0.3168 |
| No view relation | — | — | — | — | — | — |

## Train-only HSCD

Shares use the group-balanced cross-view covariance estimator on the full four-view panel.

| Ablation | Group physics | Fingerprint | Dynamics | Augmentation | Effective rank | Lag-16 excess |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V7 reference | 75.22% | 1.13% | 23.40% | 0.24% | 44.20 | 0.2705 |
| No future relation | 84.74% | 0.21% | 14.77% | 0.28% | 44.04 | 0.1735 |
| No replica relation | 56.62% | 18.40% | 24.59% | 0.39% | 44.55 | 0.3660 |
| No trajectory relation | 48.16% | 0.26% | 51.32% | 0.26% | 42.66 | 0.3041 |
| No view relation | — | — | — | — | — | — |

[Run table and job IDs](runs.csv) · [Original V7 score](../../official-test.txt) · [Reference HSCD report](../hscd/report/README.md)
