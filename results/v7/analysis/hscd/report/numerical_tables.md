# HSCD numerical tables

Traces and percentages use the raw, group-balanced cross-view estimator. Totals show both the cross-view sum and the empirical covariance trace. The CSV files include full precision, uncertainty intervals and both estimators. † marks unreliable shares. Across-seed SD uses the sample standard deviation and is available for rows with two or more seeds.

## OOD matched

### Mean ± SD

| Method | Training stop | n | Group trace / % | Fingerprint trace / % | Dynamics trace / % | Augmentation trace / % | Total trace | Empirical trace | Effective rank | Validation MSE | Flag |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RhoReg V6.3 | 3000 | 1 | 17.74 / 68.1% | 1.665 / 6.392% | 6.58 / 25.27% | 0.06294 / 0.2417% | 26.04 | 26.05 | 47.11 | 0.009551 |  |
| RhoReg V7 | 3000 | 3 | 18.39 ± 0.8247 / 73.84 ± 2.498% | 0.5945 ± 0.6222 / 2.405 ± 2.535% | 5.85 ± 0.1173 / 23.49 ± 0.1314% | 0.06365 ± 0.004931 / 0.2557 ± 0.02123% | 24.9 ± 0.3637 | 24.9 ± 0.3639 | 44.66 ± 0.4789 | 0.006436 ± 0.0004059 |  |

### Per seed

| Method | Seed | Training stop | Checkpoint | Group trace / % | Fingerprint trace / % | Dynamics trace / % | Augmentation trace / % | Total trace | Empirical trace | Effective rank | Validation MSE | Flag |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RhoReg V6.3 | 137 | 3000 | u3000 | 17.74 / 68.10% | 1.665 / 6.39% | 6.58 / 25.27% | 0.06294 / 0.24% | 26.04 | 26.05 | 47.11 | 0.009551 |  |
| RhoReg V7 | 137 | 3000 | u3000 | 18.63 / 75.22% | 0.2808 / 1.13% | 5.795 / 23.40% | 0.05892 / 0.24% | 24.76 | 24.76 | 44.2 | 0.006352 |  |
| RhoReg V7 | 42 | 3000 | u3000 | 19.07 / 75.35% | 0.1915 / 0.76% | 5.985 / 23.65% | 0.06328 / 0.25% | 25.31 | 25.31 | 45.16 | 0.006079 |  |
| RhoReg V7 | 1 | 3000 | u3000 | 17.47 / 70.96% | 1.311 / 5.32% | 5.771 / 23.44% | 0.06876 / 0.28% | 24.62 | 24.62 | 44.61 | 0.006878 |  |
