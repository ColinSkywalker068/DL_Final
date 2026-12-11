# Family comparison (raw embeddings)

Balanced group weighting throughout. Total trace is the empirical view covariance; cross-view total is the sum of the four cross-view traces. Fractions use that sum. FI is the fingerprint share of trajectory-level variance. † Both JEPA-only runs are scale-collapsed (total trace about 1e-4, median per-dimension SD about 1e-3): their fractions and FI are shown as measured but describe noise-level variance and are not interpreted. Validation selection MSE comes from the inventory's `eval/development.json:selection_mse` field. Values show seed means and sample SD when n ≥ 2. The bold submission row also contributes to the V6.3 mean. Displayed values use four significant digits; the CSV files keep full precision.

## Absolute variance and rank

| Family | n | Total trace | Cross-view total | Effective rank | Raw median SD | Trace grp | Trace fp | Trace D | Trace A |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JEPA only † | 1 | 4.879e-05 | 4.875e-05 | 43.29 | 0.0006379 | 5.07e-06 | 1.29e-07 | 9.4e-07 | 4.261e-05 |
| JEPA only (long budget) † | 1 | 0.0001475 | 0.0001475 | 53.01 | 0.001226 | 7.316e-06 | 1.425e-06 | 8.73e-06 | 0.00013 |
| VICReg | 1 | 66.85 | 66.84 | 62.4 | 1.022 | 15.12 | 12.24 | 31.26 | 8.219 |
| VICReg (long budget) | 1 | 66.77 | 66.77 | 63.46 | 1.02 | 17.82 | 16.91 | 24.4 | 7.636 |
| SIGReg | 3 | 60.21 ± 0.8126 | 60.2 ± 0.8114 | 17.27 ± 0.6999 | 0.9689 ± 0.006766 | 58.2 ± 0.7946 | 0.1921 ± 0.1161 | 1.096 ± 0.1508 | 0.7091 ± 0.1721 |
| SIGReg (long budget) | 1 | 56.16 | 56.15 | 14.66 | 0.9627 | 53.95 | 0.4252 | 1.134 | 0.6445 |
| SIGReg + D4 | 3 | 56.54 ± 0.2786 | 56.54 ± 0.2782 | 15.07 ± 0.3694 | 0.9181 ± 0.009598 | 56.09 ± 0.282 | 0.0862 ± 0.01584 | 0.3409 ± 0.007908 | 0.03021 ± 0.001676 |
| V2.3 | 3 | 6.084 ± 3.83 | 6.083 ± 3.829 | 14.71 ± 7.964 | 0.2871 ± 0.1036 | 2.933 ± 2.291 | 1.423 ± 0.7973 | 1.569 ± 0.8956 | 0.158 ± 0.1147 |
| V6.3 | 3 | 25.96 ± 0.5007 | 25.96 ± 0.5008 | 46.56 ± 0.8115 | 0.64 ± 0.004347 | 18.56 ± 1.039 | 1.336 ± 0.9406 | 5.995 ± 0.3482 | 0.066 ± 0.002754 |
| **V6.3 s137 (submission)** | 1 | 25.38 | 25.38 | 45.9 | 0.6352 | 18.76 | 0.7029 | 5.849 | 0.06913 |

## Variance fractions and fingerprint index

| Family | n | Fraction grp | Fraction fp | Fraction D | Fraction A | FI cross-view | FI plug-in | FI random effects |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JEPA only † | 1 | 0.104 | 0.002647 | 0.01928 | 0.8741 | 0.02482 | 0.04285 | 0.03484 |
| JEPA only (long budget) † | 1 | 0.04961 | 0.009663 | 0.0592 | 0.8815 | 0.163 | 0.1912 | 0.2307 |
| VICReg | 1 | 0.2262 | 0.1832 | 0.4677 | 0.123 | 0.4474 | 0.4477 | 0.6242 |
| VICReg (long budget) | 1 | 0.2669 | 0.2533 | 0.3655 | 0.1144 | 0.4869 | 0.487 | 0.6807 |
| SIGReg | 3 | 0.9668 ± 0.007137 | 0.003188 ± 0.00193 | 0.0182 ± 0.002413 | 0.01177 ± 0.002845 | 0.003294 ± 0.002011 | 0.003324 ± 0.002014 | 0.004601 ± 0.002838 |
| SIGReg (long budget) | 1 | 0.9608 | 0.007572 | 0.02019 | 0.01148 | 0.00782 | 0.007853 | 0.01093 |
| SIGReg + D4 | 3 | 0.9919 ± 0.0002431 | 0.001525 ± 0.0002846 | 0.006028 ± 0.0001127 | 0.0005343 ± 2.98e-05 | 0.001535 ± 0.0002864 | 0.001537 ± 0.0002864 | 0.002177 ± 0.0004121 |
| V2.3 | 3 | 0.4756 ± 0.121 | 0.2388 ± 0.06486 | 0.2607 ± 0.05758 | 0.02494 ± 0.002696 | 0.3407 ± 0.1231 | 0.3407 ± 0.1231 | 0.4745 ± 0.1714 |
| V6.3 | 3 | 0.7154 ± 0.04565 | 0.05118 ± 0.03539 | 0.2309 ± 0.01181 | 0.002545 ± 0.0001567 | 0.06717 ± 0.04743 | 0.06718 ± 0.04742 | 0.09263 ± 0.06616 |
| **V6.3 s137 (submission)** | 1 | 0.7392 | 0.02769 | 0.2304 | 0.002723 | 0.03611 | 0.03612 | 0.04923 |

## Temporal predictability

| Family | n | Excess h=4 | Excess h=8 | Excess h=16 | Directions h=4 | Directions h=8 | Directions h=16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| JEPA only † | 1 | 0.008778 | 0.008239 | 0.007291 | 0.5618 | 0.5273 | 0.4666 |
| JEPA only (long budget) † | 1 | 0.023 | 0.01728 | 0.01154 | 1.472 | 1.106 | 0.7386 |
| VICReg | 1 | 0.4278 | 0.2774 | 0.194 | 27.38 | 17.75 | 12.42 |
| VICReg (long budget) | 1 | 0.5086 | 0.3673 | 0.2644 | 32.55 | 23.51 | 16.92 |
| SIGReg | 3 | 0.1358 ± 0.01063 | 0.07851 ± 0.009577 | 0.04632 ± 0.005923 | 8.688 ± 0.6805 | 5.025 ± 0.613 | 2.965 ± 0.3791 |
| SIGReg (long budget) | 1 | 0.15 | 0.07806 | 0.04186 | 9.601 | 4.996 | 2.679 |
| SIGReg + D4 | 3 | 0.1806 ± 0.01659 | 0.1264 ± 0.01577 | 0.08297 ± 0.01413 | 11.56 ± 1.062 | 8.091 ± 1.009 | 5.31 ± 0.9042 |
| V2.3 | 3 | 0.2798 ± 0.0974 | 0.2138 ± 0.07989 | 0.1615 ± 0.0665 | 17.91 ± 6.233 | 13.68 ± 5.113 | 10.33 ± 4.256 |
| V6.3 | 3 | 0.5341 ± 0.0321 | 0.4162 ± 0.03222 | 0.3029 ± 0.0372 | 34.18 ± 2.055 | 26.64 ± 2.062 | 19.39 ± 2.381 |
| **V6.3 s137 (submission)** | 1 | 0.5311 | 0.4116 | 0.2899 | 33.99 | 26.34 | 18.55 |

## Validation and training budget

| Family | n | Val selection MSE | Updates × copies | D4 probability | Collapse flag |
| --- | --- | --- | --- | --- | --- |
| JEPA only † | 1 | 0.6253 | 2,100 × 1 | 0 | scale-collapsed |
| JEPA only (long budget) † | 1 | 0.6302 | 3,150 × 1 | 0 | scale-collapsed |
| VICReg | 1 | 0.1834 | 2,100 × 1 | 0 | none |
| VICReg (long budget) | 1 | 0.1168 | 3,150 × 1 | 0 | none |
| SIGReg | 3 | 0.01358 ± 0.002159 | 2,100 × 1 | 0 | none |
| SIGReg (long budget) | 1 | 0.02387 | 3,150 × 1 | 0 | none |
| SIGReg + D4 | 3 | 0.009917 ± 0.0005209 | 2,100 × 1 | 1 | none |
| V2.3 | 3 | 0.1265 ± 0.0806 | 2,100 × 1 | 0 | none |
| V6.3 | 3 | 0.008997 ± 0.004945 | 3,150 × 2 | 0.5 | none |
| **V6.3 s137 (submission)** | 1 | 0.007119 | 3,150 × 2 | 0.5 | none |
