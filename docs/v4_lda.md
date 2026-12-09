# V4 label-free LDA replica mining

**In one paragraph.** V3 pairs look-alike simulations. The fixed-table replacement diagnostics suggest that partners need to be about 90% same-(α, ζ) to help. The 92% table reached validation MSEs of 0.0230 and 0.0250 across two seeds, while the 79% and 64% tables failed to improve on the full reference. About half of the embedding variance in our diagnostics comes from changes over time within simulations. That variation obscures the differences the old miner tries to capture with trajectory means, which gave 64% purity on the full reference. V4 treats simulations as classes and mines along Fisher directions that distinguish them while downweighting within-simulation variation. This raises offline purity to about 80% using only embeddings and trajectory IDs.

## Method

Branch `v4` (`7315031`) adds the LDA descriptor to V3.2, which adds a λ schedule to [V3](v3_replicas.md). The runs below use constant λ = 0.3. At each online refresh, the current encoder embeds the training windows. Fit a coordinate-wise standardizer on all those embeddings and apply it to eligible windows (start ≥ 20 in these runs).

Let $z_{it}$ be a standardized eligible window for trajectory $i$, $\mu_i$ its trajectory mean, $\bar\mu$ the mean of the trajectory means, $N$ the number of eligible windows, and $T$ the number of trajectories. Compute pooled within-trajectory covariance $W$ and between-trajectory covariance $B$ as

$$
W = \frac{1}{N}\sum_{i,t}(z_{it}-\mu_i)(z_{it}-\mu_i)^\top,
\qquad
B = \frac{1}{T}\sum_i(\mu_i-\bar\mu)(\mu_i-\bar\mu)^\top.
$$

Form $A=W^{-1/2}$ by flooring the eigenvalues of $W$ at $10^{-6}$ times its largest eigenvalue before taking inverse square roots. If $W$ is zero, use $A=I$. Take the top `lda_dims` eigenvectors of $ABA$ as columns of $U$. With row-vector means the descriptor is $\mu_i A U$. Keep the top `k` other trajectories by cosine similarity, as in V3.

V4 uses `add`. After the ramp, the view, trajectory, future, and replica relations each have weight $1/4$. Keeping the within-trajectory relation preserves the signal that drives ζ's stepwise emergence. Giving replicas one quarter of the reward limits the influence of the roughly 20% of partners that differ in (α, ζ).

## Course rules

Train one JEPA once from scratch on the fixed training split. Online mining uses trajectory IDs, the same information already used by the trajectory relation, and embeddings from that same JEPA. It uses no α or ζ labels, other model, or pretrained weights. The relational criterion still supplies anti-collapse. Validation is used only for selection, and the test split remains untouched. [Course project brief](../instructions/project.pdf)

## Component map

| File | Responsible for | Setting |
| --- | --- | --- |
| `physics_jepa/v2_1/replicas.py` | `resolve_lda_dims` checks descriptor settings, `trajectory_descriptors` computes means and the Fisher projection, and `mine_partners` selects neighbors. | `sampling.replica_mining.descriptor`, `sampling.replica_mining.lda_dims` |
| `physics_jepa/v2_1/config.py` | Validates descriptor and dimensions. Defaults to `mean`, with `lda_dims` defaulting to 8 when `lda` is selected. | Same mining keys |
| `physics_jepa/v2_1/run.py` | Passes the settings to the miner and logs `descriptor` on refresh. | — |
| `scripts/active_matter/mine_replicas.py` | Mines a diagnostic table from frozen train embeddings and reports purity after writing the table when labels are available. | `--descriptor`, `--lda-dims` |
| `tests/test_v3_replicas.py` | Covers descriptor math, partner recovery, config and CLI validation, and online refresh and resume. | — |

## Evidence

### Offline purity

Same-(α, ζ) purity for cosine top-1 mining on frozen train embeddings at start ≥ 20. The original values come from `tasks/diag-mining-zeta/mining_zeta.txt` where available. The rounded LDA prototype values come from `PLAN.md` (`LDA MINER`) and use the eight-direction setting from `tasks/specs/lda_mine_prototype.py`.

| Frozen encoder | V3 mean | LDA |
| --- | --- | --- |
| `full-l0.3` | 64.0% | ~79% |
| `full-d4-l1` | 47.4% | ~71% |
| `v3-add-nod4-l0.3` | 66.3% | ~76% |
| Fixed SIGReg-table diagnostic JEPA | ~82% | ~85% |
| SIGReg + D4 | 92.6% | ~91% |

### Fixed-table diagnostics

Round 4 validation selection MSE from `tasks/v3-report/latest.md`. The seed-137 run with the 92% table reached 0.0250 at update 2000 and 0.0248 at update 2100. Fixed tables are used only in the diagnostic runs.

| Partner table | Seed | Purity | Best val @ update | Last val @ update |
| --- | --- | --- | --- | --- |
| `v3diag-sigtable` | 42 | 92% | 0.0230 @ 2100 | 0.0230 @ 2100 |
| `v3diag-sigtable` | 137 | 92% | 0.0248 @ 2100 | 0.0248 @ 2100 |
| `v3diag-trajtable` | 42 | 79% | 0.0620 @ 1000 | 0.0633 @ 2100 |
| `v3diag-owntable` | 42 | 64% | 0.0580 @ 2100 | 0.0580 @ 2100 |

### Online seed 42

Round 4 validation selection MSE from `tasks/v3-report/latest.md`. V4 add improves on both relational references. Both replacement arms finish above the full reference, and SIGReg has the lowest MSE in this comparison.

| Run | Best val @ update | Last val @ update |
| --- | --- | --- |
| `v3lda-add` | 0.0296 @ 2000 | 0.0299 @ 2100 |
| `v3lda-replace` | 0.0520 @ 1750 | 0.0541 @ 2100 |
| `v3lda-replace-late` | 0.0405 @ 1750 | 0.0418 @ 2100 |
| `full-l0.3` | 0.0352 @ 2100 | 0.0352 @ 2100 |
| `v3-add-nod4-l0.3` | 0.0376 @ 1500 | 0.0378 @ 2100 |
| `sigreg` (shift) | 0.0159 @ 2000 | 0.0161 @ 2100 |
| `sigreg-d4` | 0.0094 @ 2100 | 0.0094 @ 2100 |

### Add seed check

| Seed | Round 4 status | Evaluated best val | Evaluated last val |
| --- | --- | --- | --- |
| 137 | running | — | — |
| 2026 | running | — | — |

Adopt V4 as the main method if both seeds reach best validation selection MSE ≤ 0.040 (no stall). Otherwise pair V4 with the λ warm-up from V3.2.

## Reproduce

From the root of a checkout of branch `v4`, submit on the A800 cluster. Set `PACK` to the existing packed `active_matter` dataset directory (the logged runs used `/scratch/$USER/fall26/data/v2_1_pack`). The logged runs also passed `--gpus 2 --time 04:00:00`.

```bash
scripts/active_matter/submit_v2_1.sh v3lda-add-nod4-l0.3-s42-a800 \
  --target a800 --seed 42 --pack "$PACK" --variant full-d4-v3add \
  --override augmentation.group=shift --override criterion.lam=0.3 \
  --override sampling.replica_mining.descriptor=lda \
  --override sampling.replica_mining.lda_dims=8 --override sampling.replica_mining.k=1

scripts/active_matter/submit_v2_1.sh v3lda-replace-nod4-l0.3-s42-a800 \
  --target a800 --seed 42 --pack "$PACK" --variant full-d4-v3replace \
  --override augmentation.group=shift --override criterion.lam=0.3 \
  --override sampling.replica_mining.descriptor=lda \
  --override sampling.replica_mining.lda_dims=8 --override sampling.replica_mining.k=1

scripts/active_matter/submit_v2_1.sh v3lda-replace-late-nod4-l0.3-s42-a800 \
  --target a800 --seed 42 --pack "$PACK" --variant full-d4-v3replace \
  --override augmentation.group=shift --override criterion.lam=0.3 \
  --override sampling.replica_mining.descriptor=lda \
  --override sampling.replica_mining.lda_dims=8 --override sampling.replica_mining.k=1 \
  --override sampling.replica_mining.start=1000 --override sampling.replica_mining.ramp=250
```

For an offline diagnostic, set `RUN_DIR` to an evaluated run directory containing `eval/development.npz` and `PARTNERS_JSON` to the output path. Run in the project's cluster Python environment.

```bash
python scripts/active_matter/mine_replicas.py "$RUN_DIR" --out "$PARTNERS_JSON" \
  --descriptor lda --lda-dims 8 --min-start 20 --k 1
```

## Open issues

- With λ = 0.3, some seeds stall before replicas start contributing. Whether online LDA add can rescue them is still open.
- Offline LDA purity is about 80% on our encoders, below the roughly 90% suggested by the fixed-table replacement diagnostics.
- The evaluated online improvement comes from seed 42. Seeds 137 and 2026 were still running in the Round 4 report.
