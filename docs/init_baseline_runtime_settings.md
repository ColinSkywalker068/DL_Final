# Initial baseline runtime settings

From the repository root on NYU Cloud Bursting, submit all three seed-42 pipelines:

```bash
scripts/active_matter/submit_baselines.sh all
```

Use `vicreg`, `sigreg`, or `no-reg` in place of `all` to submit one variant. Inside an existing GPU allocation, run `scripts/active_matter/run_baseline.sh vicreg` directly. Both runners accept `--seed`, `--output-root`, and repeated `--override KEY=VALUE` options. The Slurm runner sources the Apptainer environment and uses one A100 per variant. Set `DL_FINAL_SLURM_TIME` before submission to change the 24-hour time limit. W&B pretraining logs are recorded offline by default, and the runners honor an explicit `WANDB_MODE`.

## Baseline Setting

The [seed-42 audit and collapse report](baseline_collapse_report_seed42.md) compares the completed runs and documents their validation replay.

All variants train from scratch on the official training shards and run the local probes on the official validation shards. The config uses four context frames, four future frames, temporal stride 1, and 224 × 224 inputs. The training loader drops the final incomplete pretraining batch. The loss is the only training-method difference. [Fall 2026 training config](../configs/train_activematter_fall26.yaml) · [Active Matter dataset config](../configs/dataset/active_matter.yaml)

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

The official scorer uses the submitted `num_frames` to enumerate every valid stride-1 window and requires all three splits. With four-frame clips it expects 12,950 train, 1,776 validation, and 1,924 test rows. Run `python instructions/score.py --test team_name.npz` from the repository root for the final test scores and receipt. [Official scorer](../instructions/score.py) · [Course announcement](<../instructions/New York University Mail - Deep Learning – FL26 - Announcements_ More details_ final project and presentation dates.pdf>)

| Archive key | Required contents |
| --- | --- |
| `num_frames` | One positive integer scalar, set to 4 for the baseline |
| `X_train`, `X_val`, `X_test` | Finite embeddings with shape `(N, d)` and a shared width of at most 1,024 |
| `y_train`, `y_val`, `y_test` | Raw `(alpha, zeta)` labels with shape `(N, 2)` |
| `ids_train`, `ids_val`, `ids_test` | String arrays with shape `(N,)` and one `basename:trajectory_row:t0` ID per window |

The scorer matches IDs within each split and checks the labels in the given row order. Keep features, labels, and IDs aligned. The loader's index order gives a common ordering. The scorer standardizes embeddings and labels using training statistics, then fits Ridge and kNN on train and selects their settings on validation. The local `validation_predictions.npz` contains probe outputs, and the local embedding caches cover train and validation. The official archive also needs test embeddings and the string window IDs for all splits.

## Frozen probes and artifacts

After pretraining, the runner automatically evaluates the final encoder checkpoint. Both probes use the same spatially averaged, frozen features from clean context windows. Both use the mean and population standard deviation of each parameter over the training windows to z-score their targets. The linear probe uses a single affine layer trained with MSE and the course `ft` optimizer settings. The kNN probe averages the targets of the five nearest training features by Euclidean distance. Each probe reports validation MSE for `alpha`, `zeta`, and their arithmetic mean.

The default output directory is `/scratch/$USER/fall26/checkpoints/active_matter_baselines/<variant>-seed42/`.

| Artifact | Contents |
| --- | --- |
| `environment.json` | Git revision, library versions, and device |
| `pretrain/config.yaml` | Resolved training and probe configuration |
| `pretrain/latest.pth` | Epoch-boundary restart state with both models, optimizer, and scheduler |
| `pretrain/ConvEncoder_*.pth`, `pretrain/ConvPredictor_*.pth` | Periodic and final weights |
| `pretrain/history.json` | Per-epoch training and validation losses |
| `probes/{train,val}_embeddings.pth` | Pooled features, raw labels, and window indices |
| `probes/linear_head.pth` | Fitted linear layer weights |
| `probes/validation_mse.json`, `probes/validation_predictions.npz` | Validation scores and per-window predictions in z-score units |

Re-submit the same command to resume from the last completed pretraining epoch. Completed pretraining and saved probe embeddings are reused. Use a new output root for a different configuration at the same seed.

To check both stages with the normal model and GPU batch shape on a small number of windows, use a separate output root:

```bash
DL_FINAL_SLURM_TIME=00:25:00 scripts/active_matter/submit_baselines.sh all \
  --output-root "/scratch/$USER/fall26/checkpoints/active_matter_smoke" \
  --override train.num_epochs=1 --override +train.steps=4 --override +train.val_steps=2 \
  --override ft.num_epochs=3 --override +ft.max_windows=64
```
