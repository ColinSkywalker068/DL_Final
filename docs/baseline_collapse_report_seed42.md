# Active Matter baseline audit and collapse diagnosis

**Seed 42 · Slurm array 39510 · runs completed November 22, 2026 · audit November 30, 2026**

VICReg preserved variation across both spatial locations and examples and gave the lowest mean validation error with both official probes. SIGReg and prediction-only produced nearly constant spatially averaged embeddings by the first measurement at epoch 2. At epoch 30, this finding held across the complete training and validation archives. Both encoders still carried recoverable information about the physical parameters. The observed failure is a severe reduction in the **amplitude** of differences between examples. [Comparison figure](baseline_results_seed42.pdf) · [Validation chart](baseline_validation_seed42.png)

## When and where collapse appeared

Every two epochs the runner encoded the same 32 clean validation contexts with frozen evaluation behavior and gradients disabled. Each observation was either a 128-channel spatial token (4,096 sampled locations across contexts) or the 128-channel spatial mean of one context. Below, a low-variance channel has sample standard deviation below 0.001 across the relevant observations. Counts are out of 128. All 45 saved manifests agreed on windows and sample locations. [Diagnostic implementation](../physics_jepa/collapse.py)

| Baseline | Low-variance pooled channels at every measured epoch, 2–30 | Low-variance token channels at epochs 2 / 10 / 20 / 30 | Median pooled channel std at epochs 2 / 10 / 20 / 30 |
|---|---:|---:|---:|
| VICReg | 0 | 0 / 0 / 0 / 0 | 0.104 / 0.0664 / 0.0362 / 0.0184 |
| SIGReg | 128 | 0 / 35 / 125 / 127 | 1.40e−4 / 5.38e−6 / 1.44e−6 / 1.29e−6 |
| Prediction only | 128 | 0 / 46 / 83 / 118 | 1.13e−4 / 6.34e−6 / 1.09e−6 / 9.50e−7 |

Pooling exposed the problem early. At epoch 2 every method still had measurable variation across spatial tokens, yet for two methods every pooled channel already fell below the threshold. Token variation can come from spatial structure shared by many examples. It does not establish that an encoder distinguishes trajectories. The first measurement bounds the onset to **by epoch 2**. VICReg also lost some pooled variation over training, even as its median token std rose from 0.88 to 1.04.

| Final validation measurement | VICReg | SIGReg | Prediction only |
|---|---:|---:|---:|
| Stage 1 latent prediction MSE | 0.0544 | 2.55e−8 | 2.91e−8 |
| Token effective rank, out of 128 | 127.58 | 56.38 | 30.25 |
| Mean absolute off-diagonal token correlation | 0.011 | 0.204 | 0.357 |
| Pooled effective rank on 32 windows, maximum 31 | 15.26 | 20.82 | 25.38 |
| Median pooled vector norm on 32 windows | 3.79 | 8.96e−4 | 0.0629 |
| Median Euclidean distance between pooled windows | 0.258 | 3.75e−5 | 2.72e−5 |
| Median pooled channel std on **all 1,776 windows** | 0.0255 | 1.40e−6 | 1.09e−6 |
| Channels below threshold on all validation windows | 0 | 128 | 128 |
| Pooled effective rank on all validation windows | 35.06 | 55.03 | 70.94 |

**Why the rank and scale results coexist.** Effective rank is the exponential entropy of the centered singular values divided by their sum. Uniformly shrinking every centered feature leaves these proportions unchanged. Prediction-only has the highest pooled effective rank here, yet its median distance between examples is about 9,500 times smaller than VICReg’s. Its typical vector norm is also much larger than the distance between examples, consistent with a shared offset. Across all 12,950 training windows the median channel standard deviations were 0.0269, 1.51e−6, and 1.17e−6 respectively. The training archive independently reproduces the same 0 / 128 / 128 low-variance counts.

**What the objectives explain.** Prediction-only rewards agreement between two learned quantities. An encoder and predictor that produce almost the same output for every input can achieve tiny prediction MSE. VICReg explicitly penalizes low channel variance and off-diagonal covariance on shuffled spatial tokens from the predicted and target branches. Its final token spectrum is close to uniform, while spatial averaging leaves appreciable correlations between channels (mean absolute pooled correlation 0.511). The encoder’s ability to distinguish examples therefore needs its own measurement.

**SIGReg implementation finding.** This repository flattens each example’s entire spatial feature map, projects onto 1,024 directions, and compares the projected batch to a standard Gaussian. Each loss call creates a new matcher whose projection generator starts at step zero, so successive calls reuse the same directions. Each estimate uses eight examples per branch. Gradient accumulation combines gradients from those estimates. It does not create a single 256-example distribution estimate. The final validation Gaussian loss was **0.40871143**. Evaluating the implementation’s 17-point quadrature for all-zero projected inputs gives **0.40871139** because the empirical characteristic function is then one at every frequency. The measured penalty and tiny example distances are consistent with near-collapse under this configuration. A causal attribution to projection reuse, batch size, or regularizer weight would require a controlled ablation. [Gaussian matching and VICReg loss code](../physics_jepa/model.py)

## How much physics survived?

The unchanged course scorer fits feature and label standardizers on training data, then selects Ridge and uniform Euclidean kNN settings by mean validation MSE. Values are in squared training-label standard deviations. Predicting the two training means for every validation window gives **0.772 for α, 0.859 for ζ, and 0.815 mean**. This measured reference accounts for the validation label distribution. [Official scorer](../instructions/score.py)

| Baseline | Ridge α / ζ / mean | Ridge penalty | kNN α / ζ / mean | Selected k |
|---|---|---:|---|---:|
| VICReg | 0.158 / 0.506 / **0.332** | 1 | 0.171 / 0.545 / **0.358** | 10 |
| SIGReg | 0.180 / 0.622 / 0.401 | 10 | 0.221 / 0.588 / 0.404 | 10 |
| Prediction only | **0.155** / 0.709 / 0.432 | 100 | **0.146** / 0.609 / 0.377 | 10 |

| Fixed diagnostic on raw pooled features | Single affine layer α / ζ / mean | Uniform 5-NN α / ζ / mean |
|---|---|---|
| VICReg | 0.253 / 0.589 / 0.421 | 0.173 / 0.565 / 0.369 |
| SIGReg | 0.771 / 0.859 / 0.815 | 0.264 / 0.671 / 0.468 |
| Prediction only | 0.772 / 0.859 / 0.815 | 0.168 / 0.658 / 0.413 |

The fixed affine probe finished near the training-mean reference for both low-amplitude encoders. Their official Ridge scores and fixed kNN scores show that the residual variation still tracks physical parameters. Feature standardization makes small, reproducible differences accessible to Ridge. The two linear protocols also differ in optimizer and regularization, so their gap does not isolate feature scaling alone. Prediction-only gave the lowest α errors. VICReg’s advantage on ζ drove its lead in mean MSE.

These are validation comparisons from one seed. The 1,776 windows overlap within 24 trajectories. They do not provide 1,776 independent replications. The archive includes test embeddings for format verification. Test scoring and a submission receipt remain reserved for final evaluation. The baseline paper’s 0.079 mean MSE used 16 context frames, six pretraining epochs and a 100-epoch attentive probe. That result provides context for a different protocol. [Course brief](../instructions/project.pdf) · [Baseline paper, Table 1 and Appendix B](../instructions/RepL4STPhySys_baseline_paper.pdf)

## How the runs were reproduced

| Component | Configuration shared across methods |
|---|---|
| Data | Released Active Matter splits with 175 / 24 / 26 trajectories. Each has 81 frames. Four context frames immediately precede four target frames at stride one, yielding 12,950 / 1,776 / 1,924 train / validation / test windows. Eleven channels resized to 224 × 224. |
| Encoder and predictor | Convolutional JEPA trained from scratch. Encoder widths 16, 32, 64, 128, 128 with 3, 3, 3, 9, 3 residual blocks. Encoder 2,056,304 parameters, predictor 801,664. Shared seed 42 and deterministic cuDNN configuration. |
| Stage 1 | Unlabeled JEPA for 30 epochs. Gaussian input noise std 1.0 for training and Stage 1 loss validation. Clean contexts for collapse diagnostics and probes. Prediction MSE weight 2 throughout. VICReg weights 40 for variance and 2 for covariance. SIGReg Gaussian matching weight 1. Prediction-only sets variance and covariance weights to zero. |
| Optimizer | AdamW with betas (0.9, 0.95), weight decay 0.05, cosine LR from a two-epoch warmup to 0.001 and back to 0.000001. Microbatch 8, accumulate up to 32 microbatches. Each epoch uses 1,618 full microbatches and 51 updates, including the final partial accumulation group. |
| Stage 2 | Load the epoch-30 encoder, freeze weights, use evaluation mode, spatially average to 128 float32 features. Official Ridge penalties 0.001, 0.01, 0.1, 1, 10, 100 and k values 5, 10, 20, 50. Fixed affine probe uses MSE, 100 epochs, batch 32, AdamW, LR 0.001, weight decay 0.01, two-epoch warmup and cosine decay to zero. Fixed kNN uses five neighbors. Both protocols z-score labels using training statistics. |
| Runtime | One NVIDIA A100-SXM4-40GB per run, float32, cuDNN TF32 allowed. PyTorch 2.9.1+cu130, scikit-learn 1.8.0. Both stages share one W&B run per method and seed. |

The launch command was `scripts/active_matter/submit_baselines.sh all`. The existing output root resumes completed runs. To reproduce from scratch, pass `--output-root` pointing to a fresh directory. The course YAML, runner and runtime guide give the shared configuration and method overrides. [Course YAML](../instructions/train_activematter_fall26.yaml) · [Experiment runner](../physics_jepa/active_matter_experiment.py) · [Runtime settings](init_baseline_runtime_settings.md)

## Audit and provenance

| Method | Slurm task | Both-stage GPU-hours | Peak allocated / reserved GiB | Mean sampled GPU utilization | W&B history |
|---|---|---:|---:|---:|---|
| VICReg | 39510_0 | 9.58 | 13.53 / 15.16 | 97.0% | [Run](https://forge.coreweave.com/wandb/colinzhao-new-york-university/physics-jepa/runs/2afda8944641) |
| SIGReg | 39510_1 | 9.31 | 13.71 / 15.15 | 98.3% | [Run](https://forge.coreweave.com/wandb/colinzhao-new-york-university/physics-jepa/runs/ba1bfea018ce) |
| Prediction only | 39510_2 | 9.28 | 13.52 / 15.16 | 98.4% | [Run](https://forge.coreweave.com/wandb/colinzhao-new-york-university/physics-jepa/runs/fd0783a99349) |

- **Training.** Slurm recorded three successful exits (0:0), totaling 28.17 allocated GPU-hours from final allocation seconds. Each run logged 48,540 microbatches, 388,320 sample presentations, 1,530 updates, 30 validation epochs and one Stage 2 validation event. CSV and JSONL event order agreed. Update metrics were finite, with zero recorded anomaly flags, allocator retries or GPU OOMs.
- **Weights and identity.** Each final encoder and predictor state dict matched the corresponding weights inside its restart checkpoint tensor for tensor. The checkpoint run ID matched the tracking identity. All 30 history entries agreed with the restart state, and their validation totals agreed with the journal.
- **Embeddings and probes.** The scorer, final encoder and archive SHA-256 digests matched their saved reports. The cached feature, raw label and ID arrays matched each archive on all splits. Replaying the official scorer in validation mode checked IDs and raw labels against HDF5 and reproduced the selected hyperparameters and per-parameter scores for all three runs. Independently recomputing fixed-probe errors from saved validation predictions and raw labels reproduced the diagnostic reports.
- **Collapse.** For all 45 snapshots, recomputing effective rank from saved singular values, the median std and the below-threshold fraction from channel std arrays reproduced the summaries and journal values at both readouts. The full-split pooled checks above use float64 calculations on the final archived clean embeddings. This audit verified saved artifacts and rescored them. It did not regenerate every embedding from raw frames or retrain the models.
- **Hosted W&B history.** All three runs show `finished`. The W&B API returned 1,607 history rows per run, matching the local journal by step. Every logged metric value agreed, including Stage 1 losses and anomaly flags, the 15 collapse snapshots per run, both Stage 2 probe protocols, and the final compute event. Full-split feature statistics were computed from the saved embedding archives. GPU-hours came from Slurm allocation records.
- **Source provenance.** The runs recorded Git revision `afab9b6d56d3b06de70b9d468988a0aa821042af` with a dirty working tree. Each segment saved its tracked diff and a list of untracked paths. The SHA and diff alone cannot reconstruct the contents of those untracked modules. The recorded configs and weights identify the actual runs.

On Cloud Bursting, the evidence lives under `/scratch/yz11445/fall26/checkpoints/active_matter_baselines/{vicreg,sigreg,no-reg}-seed42/`. See `pretrain/history.json` for objective trajectories, `tracking/collapse/epoch-*/` for manifests, spectra and covariance maps, `tracking/segments/` for source provenance and `probes/` for the archived embeddings, predictions and scores. To repeat the official validation replay from the repository root:

```bash
source scripts/env_setup.sh
python instructions/score.py /scratch/yz11445/fall26/checkpoints/active_matter_baselines/*-seed42/probes/frozen_embeddings.npz
```
