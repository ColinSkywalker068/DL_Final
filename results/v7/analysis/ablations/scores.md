# V7 OOD ablation scores

Lower MSE is better. Test means average the two printed official scores.

| Ablation | Selected update | Val linear | Val kNN | Val mean | Test linear | Test kNN | Test mean | HSCD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| No future relation | 3000 | 0.00727 | 0.00154 | 0.00441 | 0.01630 | 0.00870 | 0.01250 | RUNNING |
| No replica relation | 2000 | 0.01474 | 0.01787 | 0.01631 | 0.02900 | 0.02480 | 0.02690 | RUNNING |
| No trajectory relation | 3000 | 0.01552 | 0.00389 | 0.00971 | — | — | — | RUNNING |
| No view relation | — | — | — | — | — | — | — | PENDING |

The original V7 seed-137 official test mean was 0.00910. The ablation scores are single-seed comparisons.

[Run table and job IDs](runs.csv) · [Original V7 score](../../official-test.txt)
