# Training budgets

Exposure counts use final updates × manifest batch size × copies. Ratios use the V6.3 submission budget (3,150 updates and two copies) as the denominator. Where batch is unavailable, the updates × copies ratio assumes equal batch size. The manifest's logged encoder clips count the actual training plan, including context and target clips. Saved checkpoint update and final update are listed separately.

GPU-hours are the terminal training log's accumulated GPU-hours across training, validation, profiling and startup. GPU model and count describe training hardware.

| Model | Updates | Checkpoint update | Copies | D4 probability | Batch | Clips seen | Share of V6.3 | Logged encoder clips | GPU-hours | Training hardware | Host | Mismatch vs V6.3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| jepaonly-s42-h20 | 2,100 | 1750 | 1 | 0 | 128 | 268,800 | 33.33% | 1,344,000 | 2.090068948725596 | 2 × NVIDIA H20 | SHHPC-colin | updates 2,100 vs 3,150, copies 1 vs 2 |
| v63base-jepaonly-s42-l20 | 3,150 | 250 | 1 | 0 | 128 | 403,200 | 50.00% | 2,016,000 | 4.167613840627408 | 2 × NVIDIA L20 | SHHPC-colin | copies 1 vs 2 |
| vicreg-s42-h20 | 2,100 | 2100 | 1 | 0 | 128 | 268,800 | 33.33% | 1,344,000 | 2.088690980197214 | 2 × NVIDIA H20 | SHHPC-colin | updates 2,100 vs 3,150, copies 1 vs 2 |
| v63base-vicreg-s42-a800 | 3,150 | 3150 | 1 | 0 | 128 | 403,200 | 50.00% | 2,016,000 | 4.077308979777417 | 2 × NVIDIA A800 80GB PCIe | SHHPC-colin | copies 1 vs 2 |
| sigreg-s42-a800 | 2,100 | 2000 | 1 | 0 | 128 | 268,800 | 33.33% | 1,344,000 | 2.7377185655778407 | 2 × NVIDIA A800 80GB PCIe | SHHPC-colin | updates 2,100 vs 3,150, copies 1 vs 2 |
| sigreg-s137-a800 | 2,100 | 2000 | 1 | 0 | 128 | 268,800 | 33.33% | 1,344,000 | 2.729010114678081 | 2 × NVIDIA A800 80GB PCIe | SHHPC-colin | updates 2,100 vs 3,150, copies 1 vs 2 |
| sigreg-s2026-h20 | 2,100 | 2000 | 1 | 0 | 128 | 268,800 | 33.33% | 1,344,000 | 2.089273194357163 | 2 × NVIDIA H20 | SHHPC-colin | updates 2,100 vs 3,150, copies 1 vs 2 |
| v63base-sigreg-s42-l20 | 3,150 | 1500 | 1 | 0 | 128 | 403,200 | 50.00% | 2,016,000 | 4.163695300417928 | 2 × NVIDIA L20 | SHHPC-colin | copies 1 vs 2 |
| sigreg-d4-s42-a800 | 2,100 | 2100 | 1 | 1 | 128 | 268,800 | 33.33% | 1,344,000 | 2.8022320926810367 | 2 × NVIDIA A800 80GB PCIe | SHHPC-colin | updates 2,100 vs 3,150, copies 1 vs 2 |
| sigreg-d4-s137-a800 | 2,100 | 2100 | 1 | 1 | 128 | 268,800 | 33.33% | 1,344,000 | 2.8002900293552226 | 2 × NVIDIA A800 80GB PCIe | SHHPC-colin | updates 2,100 vs 3,150, copies 1 vs 2 |
| sigreg-d4-s2026-h20 | 2,100 | 2100 | 1 | 1 | 128 | 268,800 | 33.33% | 1,344,000 | 2.1488628308427784 | 2 × NVIDIA H20 | SHHPC-colin | updates 2,100 vs 3,150, copies 1 vs 2 |
| full-l0.3-s42-a800 | 2,100 | 2100 | 1 | 0 | 128 | 268,800 | 33.33% | 1,344,000 | 2.7509688513312014 | 2 × NVIDIA A800 80GB PCIe | SHHPC-colin | updates 2,100 vs 3,150, copies 1 vs 2 |
| full-l0.3-s137-a800 | 2,100 | 2100 | 1 | 0 | 128 | 268,800 | 33.33% | 1,344,000 | 2.7488893478963905 | 2 × NVIDIA A800 80GB PCIe | SHHPC-colin | updates 2,100 vs 3,150, copies 1 vs 2 |
| full-l0.3-s2026-a800 | 2,100 | 2100 | 1 | 0 | 128 | 268,800 | 33.33% | 1,344,000 | 2.7551899497769723 | 2 × NVIDIA A800 80GB PCIe | SHHPC-colin | updates 2,100 vs 3,150, copies 1 vs 2 |
| v63-s1-a800 | 3,150 | 3000 | 2 | 0.5 | 128 | 806,400 | 100.00% | 4,710,400 | 9.256602898020699 | 2 × NVIDIA A800 80GB PCIe | SHHPC-colin | none |
| v63-s42-a800 | 3,150 | 3000 | 2 | 0.5 | 128 | 806,400 | 100.00% | 4,710,400 | 9.285355988531874 | 2 × NVIDIA A800 80GB PCIe | SHHPC-colin | none |
| v63-s137-l20 | 3,150 | 3000 | 2 | 0.5 | 128 | 806,400 | 100.00% | 4,710,400 | 9.878746816503751 | 2 × NVIDIA L20 | SHHPC-colin | none |
