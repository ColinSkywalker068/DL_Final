# Initial baseline runtime settings

From the repository root on NYU Cloud Bursting, submit all three seed-42 pipelines:

```bash
scripts/active_matter/submit_baselines.sh all
```

Use `vicreg`, `sigreg`, or `prediction_only` in place of `all` to submit one variant. `no-reg` remains an alias and is the directory name for prediction-only results. Inside an existing GPU allocation, run `scripts/active_matter/run_baseline.sh vicreg` directly. Both runners accept `--seed`, `--output-root`, and repeated `--override KEY=VALUE` options. The Slurm runner sources the Apptainer environment and uses one A100 per variant. Set `DL_FINAL_SLURM_TIME` before submission to change the 24-hour time limit.

## Baseline Setting

The [seed-42 audit and collapse report](baseline_collapse_report_seed42.md) compares the completed runs and documents their validation replay.

All variants train from scratch on the official training shards and use the same official Stage 2 evaluation. The config uses four context frames, four future frames, temporal stride 1, and 224 × 224 inputs. The training loader drops the final incomplete pretraining batch. Stage 2 exports every window. The loss is the only training-method difference. [Fall 2026 training config](../configs/train_activematter_fall26.yaml) · [Active Matter dataset config](../configs/dataset/active_matter.yaml)

| Variant | Loss configuration |
| --- | --- |
| `vicreg` | Prediction MSE plus the default variance and covariance terms |
| `sigreg` | Prediction MSE plus baseline Gaussian matching via `+model.loss=gaussian_matching`, with the same seeded projection directions at each step |
| `no-reg` | Prediction MSE via `train.std_coeff=0 train.cov_coeff=0` |

### Dataset window counts and official scoring

All 225 released HDF5 trajectories have 81 frames. At stride 1, the loader pairs context `[t0, t0 + F)` with the immediately following target `[t0 + F, t0 + 2F)`, where `F = num_frames` is the length of each clip. It enumerates starts from 0 through `81 - 2F` inclusive. Four-frame clips yield 74 starts per trajectory. Using 16-frame clips in the same indexer yields 50 starts per trajectory and reproduces all three counts in the brief exactly. [Loader indexing](../physics_jepa/data.py#L94) · [Course brief, p. 1](../instructions/project.pdf#page=1)

| Split | HDF5 shards | Trajectories | 4-frame clips (baseline) | 16-frame clips (matches brief) |
| --- | ---: | ---: | ---: | ---: |
| Train | 45 | 175 | 12,950 | 8,750 |
| Validation (`valid`) | 16 | 24 | 1,776 | 1,200 |
| Test | 21 | 26 | 1,924 | 1,300 |

All 82 local shards match the published split paths and SHA-256 checksums. The four-frame index matches the original loader's index on each split. Every index was unique within its split and within temporal bounds. Orientation-field fingerprints sampled at every frame distinguished all 225 trajectories and found zero cross-split matches for contexts or context–target pairs at either clip length. Shard basenames recur across splits because they encode physical parameters. A local window is identified by its split, shard basename, in-shard trajectory row, and start frame. [Published shards](https://huggingface.co/datasets/polymathic-ai/active_matter/tree/dc3e9135a75b4e5a0d979086219fc97fe668f7a3/data)

The official scorer uses the submitted `num_frames` to enumerate every valid stride-1 window and requires all three splits. With four-frame clips it expects 12,950 train, 1,776 validation, and 1,924 test rows. [Official scorer](../instructions/score.py)

| Archive key | Required contents |
| --- | --- |
| `num_frames` | One positive integer scalar, set to 4 for the baseline |
| `X_train`, `X_val`, `X_test` | Finite embeddings with shape `(N, d)` and a shared width of at most 1,024 |
| `y_train`, `y_val`, `y_test` | Raw `(alpha, zeta)` labels with shape `(N, 2)` |
| `ids_train`, `ids_val`, `ids_test` | String arrays with shape `(N,)` and one `basename:trajectory_row:t0` ID per window |

The exporter keeps features, raw labels, and string IDs aligned in the loader's index order. The scorer matches IDs within each split and checks the labels in the given row order.

## Frozen probes and artifacts

After pretraining, each runner freezes the final encoder and applies it to clean context windows in all three splits. It averages the encoder's last feature map over spatial locations, producing one 128-dimensional float32 vector per window with the baseline architecture.

For the official validation report, `score.py` standardizes both embeddings and labels using training statistics. It fits Ridge with penalties `[0.001, 0.01, 0.1, 1, 10, 100]` and kNN with neighbor counts `[5, 10, 20, 50]`, selecting each setting by aggregate validation MSE. The runner logs the selected settings and MSE for `alpha`, `zeta`, and their arithmetic mean. During automatic Stage 2, test embeddings and raw labels are exported and checked for archive compatibility. Final test scoring runs only through the explicit command below. [Official scorer](../instructions/score.py)

The original diagnostic probes use a single affine layer trained with MSE and the course `ft` optimizer settings, plus uniform Euclidean kNN with five neighbors by default. They z-score labels using training statistics and save their own scores and predictions. The optional `ft.max_windows` setting limits diagnostics only.

The default output directory is `/scratch/$USER/fall26/checkpoints/active_matter_baselines/<variant>-seed42/`.

| Artifact | Contents |
| --- | --- |
| `environment.json` | Git revision, library versions, and device |
| `pretrain/config.yaml` | Resolved training and probe configuration |
| `pretrain/latest.pth` | Epoch-boundary restart state with both models, optimizer, and scheduler |
| `pretrain/ConvEncoder_*.pth`, `pretrain/ConvPredictor_*.pth` | Periodic and final weights |
| `pretrain/history.json` | Per-epoch training and validation losses |
| `probes/{train,val,test}_embeddings.pth` | Pooled features, raw labels, window indices, and string IDs |
| `probes/frozen_embeddings.npz` | Complete archive for the official scorer |
| `probes/validation_mse.json` | Official validation MSE, selected Ridge penalty and kNN neighbor count, and archive and scorer hashes |
| `probes/diagnostic_mse.json`, `probes/validation_predictions.npz` | Original probe metrics and per-window diagnostic predictions in z-score units |
| `probes/linear_head.pth` | Diagnostic affine layer weights |

Re-submit the same command to resume from the last completed pretraining epoch. Completed pretraining and compatible Stage 2 caches are reused for the same installed dataset. Use a new output root for a different configuration at the same seed.

## Weights & Biases tracking

The Active Matter runners default to online logging in W&B project `physics-jepa`, with one run per method and seed in an experiment output root. Both stages share the persistent run ID in `tracking/run.json` and use `optimizer_step` as the metric axis. The run directory retains its ID across resumed Slurm processes. [W&B custom axes](https://docs.wandb.ai/models/track/log/customize-logging-axes)

| Metric group | Definition and cadence |
| --- | --- |
| `train/*` | Raw prediction MSE, weighted prediction term, actual total objective, and the raw and weighted terms that apply to the method. VICReg records variance and covariance for both the prediction and target branches. Gradient L2 norms are measured across each model's accumulated gradients immediately before AdamW updates it. Losses are means of the microbatches contributing to that update. |
| Training progress | `optimizer_step` counts completed optimizer calls. `train/microbatches` and `train/samples_processed` are cumulative. `train/microbatches_this_update` includes partial final accumulation groups. LR is the value used for the update. By default every update is logged. `--log-every N` samples every N updates and retains the last update of each epoch. |
| `anomaly/*` | NaN and Inf counts in update loss components, nonfinite validation or training reports, invalid or unexpected scheduler LR, missing gradients, and a representative Adam state-counter mismatch. Gradient norms and missing or zero gradient flags are recorded at sampled updates. These observations run alongside the existing optimizer behavior. |
| `val/*` | Stage 1 validation objective and its raw and weighted components, once per epoch. |
| `collapse/{token,example}/*` | Every two epochs, run the encoder in evaluation mode with gradients disabled on the same seeded sample of up to 32 clean validation contexts. Token metrics pool up to 4,096 spatial positions across contexts. Example metrics use one spatial mean per context. |
| `stage2/diagnostic/*` | Validation MSE for `alpha`, `zeta`, and their arithmetic mean for the existing single linear layer and uniform Euclidean kNN with default `k=5`. Includes fitted probe settings, raw training label means and population standard deviations, and two validation prediction-versus-truth plots in z-score units. |
| `stage2/official/*` | Official validation MSE and the selected Ridge penalty and neighbor count, plus archive and encoder provenance. Test scores are produced by the separate final-only command. |
| `compute/*` | Active process wall time, sampled training samples/sec and optimizer updates/sec, peak process CPU RSS, peak CUDA memory allocated and reserved, allocator retries/OOMs, and CUDA device utilization sampled via NVML (`nvidia-smi`) when available. The process samples GPU telemetry at most once every 15 seconds during training. |

Collapse diagnostics save sample standard deviations, covariance and correlation matrices, L2 norms, Euclidean pairwise distances for up to 512 sampled observations, and singular values of the centered feature matrix. Histograms and quantiles summarize the distributions. The low-variance fraction uses `std < 0.001` by default. Centered effective rank uses `exp(-sum(p * log(p)))`, with `p` calculated from positive singular values and rank defined as zero for a zero spectrum. Correlation entries involving a zero-variance dimension are stored as zero and excluded from the off-diagonal average.

Training loss checks run once per optimizer update. Gradient norms require reductions and host readback at logging cadence. Collapse measurements add validation-only forward passes, a bounded CPU SVD at each readout level, and PNG rendering. Adjust the cost with `--log-every`, `--collapse-every` (0 disables collection), `--collapse-samples`, `--collapse-tokens`, and `--collapse-threshold`. Each diagnostic collection logs its elapsed time under `collapse/seconds`. The reduced smoke recipe below uses the same tracking path.

| Tracking artifact | Contents |
| --- | --- |
| `tracking/run.json`, `tracking/resolved.yaml`, `tracking/metadata.json` | Run identity, resolved original config, split inventory, parameter counts, optimizer, and environment |
| `tracking/segments/*/` | Per-process Git SHA and tracked-file diff, untracked filenames, precision, device, and Slurm identity |
| `tracking/metrics.jsonl`, `tracking/metrics.csv` | Durable metric events and their CSV export. The event ID deduplicates replayed steps after restart. The CSV is regenerated when a process exits. |
| `tracking/checkpoints.json` | Saved checkpoint paths, W&B run ID, epoch, and optimizer step. `latest.pth` includes the run ID and counters in its restart state. |
| `tracking/collapse/epoch-*/`, `tracking/stage2/` | Validation sample IDs, statistic arrays, heatmaps, spectra, and prediction plots |
| `tracking/compute_accounting.json` | Segment-level resource measurements and Slurm reconciliation |

The local journal is written before W&B publication. A resumed process retains the first logged record for a replayed event. Online resume and offline sync replay pending records into the same run using the W&B history cursor.

### Choose a logging mode or sync a completed run

Configure your W&B login, `WANDB_ENTITY`, and `WANDB_BASE_URL` for the intended account or hosted instance. Pass `--wandb-mode offline` or set `WANDB_MODE=offline` to keep W&B logs local until you sync. `--wandb-mode disabled` retains the local metrics without starting W&B. An explicit flag takes precedence over `WANDB_MODE`.

To reconcile billed GPU-hours after a Slurm job exits, run on the host with `sacct`. The reconciler sums `ElapsedRaw × allocated GPU count / 3600` once per allocation segment and excludes job-step rows. Pending or unavailable accounting stays marked in the JSON. GPU count for billing comes from Slurm rather than PyTorch's visible-device count.

```bash
run_dir="/scratch/$USER/fall26/checkpoints/active_matter_baselines/vicreg-seed42"
/usr/bin/python3 -m physics_jepa.compute_accounting "$run_dir/tracking"
source scripts/env_setup.sh
python -m physics_jepa.experiment_tracking "$run_dir"
```

The second command after environment setup uploads the local history, plot images, and any reconciled aggregate billing metrics. Run it once the experiment is idle. The local journal covers every process segment for that method and seed.

To smoke-test pretraining and the diagnostic probes on a small number of windows, use a separate output root and `--diagnostic-only`. The diagnostics are written under `probes/diagnostics_only/`.

```bash
DL_FINAL_SLURM_TIME=00:25:00 scripts/active_matter/submit_baselines.sh all \
  --diagnostic-only --collapse-every 1 --collapse-samples 8 --collapse-tokens 128 \
  --output-root "/scratch/$USER/fall26/checkpoints/active_matter_smoke" \
  --override train.num_epochs=1 --override +train.steps=4 --override +train.val_steps=2 \
  --override ft.num_epochs=3 --override +ft.max_windows=64
```

## Final test scoring and receipt

After selecting the submission checkpoint using validation, pass its archive to the final-only command. The scorer prints per-parameter and aggregate test MSE plus the submission receipt. [Official scorer](../instructions/score.py) · [Course announcement](<../instructions/New York University Mail - Deep Learning – FL26 - Announcements_ More details_ final project and presentation dates.pdf>)

```bash
set -o pipefail
archive="/scratch/$USER/fall26/checkpoints/active_matter_baselines/vicreg-seed42/probes/frozen_embeddings.npz"
scripts/active_matter/score_final.sh "$archive" | tee "$(dirname "$archive")/test_receipt.txt"
```
