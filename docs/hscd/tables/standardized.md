# Family comparison (standardized embeddings)

Balanced group weighting throughout. Total trace is the empirical view covariance; cross-view total is the sum of the four cross-view traces. Fractions use that sum. FI is the fingerprint share of trajectory-level variance. † Both JEPA-only runs are scale-collapsed (total trace about 1e-4, median per-dimension SD about 1e-3): their fractions and FI are shown as measured but describe noise-level variance and are not interpreted. Validation selection MSE comes from the inventory's `eval/development.json:selection_mse` field. Values show seed means and sample SD when n ≥ 2. The bold submission row also contributes to the V6.3 mean. Displayed values use four significant digits; the CSV files keep full precision.

Lag, validation, budget, and raw scale diagnostics are carried over from the raw comparison.

## Absolute variance and rank

| Family | n | Total trace | Cross-view total | Effective rank | Raw median SD | Trace grp | Trace fp | Trace D | Trace A |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JEPA only † | 1 | 63 | 62.91 | 50.14 | 0.0006379 | 4.65 | 0.1483 | 1.045 | 57.07 |
| JEPA only (long budget) † | 1 | 64 | 63.99 | 57.68 | 0.001226 | 3.29 | 0.6037 | 3.961 | 56.14 |
| VICReg | 1 | 64 | 63.99 | 62.4 | 1.022 | 14.48 | 11.7 | 29.93 | 7.883 |
| VICReg (long budget) | 1 | 64 | 64 | 63.47 | 1.02 | 17.06 | 16.21 | 23.39 | 7.335 |
| SIGReg | 3 | 64 ± 0 | 63.99 ± 0.004741 | 17.46 ± 0.7542 | 0.9689 ± 0.006766 | 61.8 ± 0.4819 | 0.2102 ± 0.1301 | 1.204 ± 0.1635 | 0.7755 ± 0.195 |
| SIGReg (long budget) | 1 | 64 | 64 | 14.9 | 0.9627 | 61.34 | 0.5412 | 1.329 | 0.7846 |
| SIGReg + D4 | 3 | 64 ± 0 | 64 ± 0.0004117 | 15.33 ± 0.4112 | 0.9181 ± 0.009598 | 63.44 ± 0.005146 | 0.105 ± 0.01486 | 0.4142 ± 0.01448 | 0.03622 ± 0.002925 |
| V2.3 | 3 | 64 ± 0 | 63.99 ± 0.01136 | 14.96 ± 7.797 | 0.2871 ± 0.1036 | 29.86 ± 8.009 | 15.44 ± 4.139 | 17.07 ± 3.99 | 1.629 ± 0.1727 |
| V6.3 | 3 | 64 ± 0 | 64 ± 0.0003953 | 46.59 ± 0.8068 | 0.64 ± 0.004347 | 45.63 ± 2.882 | 3.314 ± 2.272 | 14.89 ± 0.6764 | 0.1632 ± 0.01021 |
| **V6.3 s137 (submission)** | 1 | 64 | 64 | 45.92 | 0.6352 | 47.26 | 1.785 | 14.78 | 0.1748 |

## Variance fractions and fingerprint index

| Family | n | Fraction grp | Fraction fp | Fraction D | Fraction A | FI cross-view | FI plug-in | FI random effects |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JEPA only † | 1 | 0.07392 | 0.002357 | 0.01661 | 0.9071 | 0.0309 | 0.05728 | 0.04316 |
| JEPA only (long budget) † | 1 | 0.05142 | 0.009433 | 0.0619 | 0.8773 | 0.155 | 0.1813 | 0.2195 |
| VICReg | 1 | 0.2263 | 0.1828 | 0.4678 | 0.1232 | 0.4469 | 0.4472 | 0.6233 |
| VICReg (long budget) | 1 | 0.2666 | 0.2533 | 0.3655 | 0.1146 | 0.4872 | 0.4874 | 0.6812 |
| SIGReg | 3 | 0.9658 ± 0.007595 | 0.003284 ± 0.002032 | 0.01882 ± 0.002554 | 0.01212 ± 0.003047 | 0.003397 ± 0.00212 | 0.003429 ± 0.002124 | 0.004746 ± 0.002992 |
| SIGReg (long budget) | 1 | 0.9585 | 0.008457 | 0.02076 | 0.01226 | 0.008746 | 0.008782 | 0.01224 |
| SIGReg + D4 | 3 | 0.9913 ± 8.418e-05 | 0.00164 ± 0.0002323 | 0.006472 ± 0.0002262 | 0.000566 ± 4.571e-05 | 0.001651 ± 0.0002335 | 0.001653 ± 0.0002335 | 0.002343 ± 0.0003378 |
| V2.3 | 3 | 0.4666 ± 0.1251 | 0.2412 ± 0.06473 | 0.2667 ± 0.06241 | 0.02546 ± 0.002696 | 0.348 ± 0.1272 | 0.3481 ± 0.1272 | 0.4846 ± 0.1771 |
| V6.3 | 3 | 0.713 ± 0.04503 | 0.05179 ± 0.0355 | 0.2327 ± 0.01057 | 0.00255 ± 0.0001595 | 0.06811 ± 0.04761 | 0.06811 ± 0.04761 | 0.09393 ± 0.06643 |
| **V6.3 s137 (submission)** | 1 | 0.7384 | 0.0279 | 0.231 | 0.002731 | 0.03641 | 0.03642 | 0.04961 |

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
