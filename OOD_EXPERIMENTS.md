# Ranked OOD reruns

Use one sampling copy and seed 137 in every run. Keep `train.updates=3150` and pass `--stop-after 3000` so the warmup and cosine decay follow the original V6.3 schedule through u3000, the best packed-validation checkpoint for all three original V6.3 seeds. Setting `train.updates=3000` would change both warmup and decay. Rank 9 intentionally changes the schedule, and rank 4 has a GPU-scarcity option. [Technical report §11.2](docs/v6.3_technical_report.md#112-long-run-curves-is-v63-overfitting), [LR scheduler](physics_jepa/v1/training.py#L72)

| Rank | Run | Rationale |
| ---: | --- | --- |
| 1 | **V6.3, one copy** | The method itself, exactly A1 at one copy. |
| 2 | **SIGReg** | Strongest course baseline. The submission's main head-to-head comparison. |
| 3 | **VICReg** | Classic covariance baseline. The HSCD analysis shows its fingerprint/nuisance failure. |
| 4 | **JEPA-only / prediction-only** | Collapse demonstration. If cards are scarce, use `--stop-after 1000` and label it **not budget-matched**. Collapse is complete early. The archived best-encoder raw validation MSEs are 0.625 for the 2,100-update run and 0.630 for the 3,150-update run. |
| 5 | **No replica miner** | Tests whether label-free cross-simulation partners steer variance from fingerprints to group physics. Seed 137 reference MSE 0.0205 vs 0.0071. |
| 6 | **No anchors** | Tests how much of the gain comes from the physical-observable scaffold. Seed 137 reference MSE 0.0250 vs 0.0071. |
| 7 | **No D4** | Largest and most robust effect (3.7× over three seeds). Tests the physically correct symmetry. Seed 137 reference MSE 0.0255 vs 0.0071. |
| 8 | **No predictor horizon embedding** | Architecture ablation: the predictor gets no horizon code (4/8/16) and must predict one future for every horizon; the criterion's per-horizon readers are unchanged. Tests whether predictable dynamics need horizon-conditioned prediction. |
| 9 | Hard top-1 partners | +25% MSE on the three-seed mean, near seed noise for this rerun. Report only if cards are free. |
| 10 | Short schedule | +6% MSE, below single-seed resolution. Ends at u2100. |
| 11 | D4 on every clip | +5% MSE, effectively neutral and lowest priority. |

Use roughly 2× as the minimum effect size interpretable from one seed. Treat ranks 9–11 as descriptive. The copies question was measured on SHHPC (seed 137 A1 vs two-copy V6.3, 0.0056 vs 0.0071 val, with worse corner and early-α diagnostics for A1). Leave the copies comparison, Tier B tuning (none beat V6.3), and long continuation (V6.3 best at u3000) off OOD.

## Before rank 1

Run from the repo root under `/scratch/$USER/fall26/code/`. Use CUDA-enabled Python 3.10+ with matching PyTorch/torchvision and the dependencies in [requirements.txt](requirements.txt). For a fresh venv on OOD, run `uv venv --python 3.11 "/scratch/$USER/fall26/env/DL_Final"`, activate it, install the OOD-compatible CUDA wheels, and run `uv pip install -r requirements.txt`. The README uses `python -m pip install -r requirements.txt`. Install the Hugging Face CLI if downloading. For Apptainer, follow the course overlay setup and activate the container environment in the batch job. [README](README.md#installation), [Course brief §5](instructions/project.pdf)

```bash
ws="/scratch/$USER/fall26"
export THE_WELL_DATA_DIR="$ws/data/the_well"
data="$THE_WELL_DATA_DIR/active_matter"
pack="$ws/data/active_matter_v2_1_pack"
obs="$ws/data/v2_4_obs/train-observations.npz"
runs="$ws/checkpoints/active_matter_v2_1"
source scripts/env_setup.sh
source "$ws/env/cluster.env"
export WANDB_MODE="${WANDB_MODE:-offline}"
```

| Artifact | Size and preparation | Evidence |
| --- | --- | --- |
| The Well `active_matter` | Budget ~56 GB for the full raw snapshot (~52 GiB). Rank 1 and validation need the original train/valid shards. | Course brief §1 gives ~52 GB. The previous Torch download measured 55,817,644,544 bytes on disk (`tasks/data-torch/report.md`). |
| V2.1 FP16 frame pack | 17.79 GB for train + valid. One prior CPU build took 3m21s with 16 workers on Torch. | SHHPC `stat` returned 15,647,385,728 and 2,145,927,296 bytes for the two arrays. Build timing from `tasks/pack-smoke-torch/report.md`. |
| Train observation archive | 5.28 MB. Published SHA-256 starts `16ffe92e`. The prior SHHPC build took 222.6 s. | SHHPC `sha256sum` matched. Timing from `tasks/obs-pack/report.md`. |

Reuse the published pack and observation archive as a pair, or build both in this order. The observation archive embeds the hash of the pack's `meta.json`, which includes source shard metadata and the PyTorch version. For a rebuilt pair, record the new hashes and keep the matching files together. The pack builder and anchor builder run on a CPU allocation.

```bash
hf download polymathic-ai/active_matter --repo-type dataset --local-dir "$data"
python -m physics_jepa.v2_1.pack --data "$data" --output "$pack" --splits train valid --workers 4
python -m scripts.active_matter.pack_observations --data "$data" --pack "$pack" --output "$obs" --workers 4
sha256sum "$pack/meta.json" "$obs"
```

Builder flags come from [pack.py](physics_jepa/v2_1/pack.py#L176) and [pack_observations.py](scripts/active_matter/pack_observations.py#L111). The [archive loader](physics_jepa/v2_1/observations.py#L54) enforces the pack identity. The anchors use train fields only, without α/ζ labels. Train the encoder from scratch on train only and retain the fixed splits and scoring protocol.

## Launch

The launcher can target OOD through the same `env/cluster.env` and `env/targets/<target>.env` interface. Ensure `cluster.env` puts `python`, `torchrun`, and `jq` on PATH in both login and batch shells. For the venv above, include `source "/scratch/$USER/fall26/env/DL_Final/bin/activate"` in `cluster.env`. The course compute announcement lists account `ds_ga_1008_002-2026fa` and A100 40 GB partitions `c24m170-a100-2` and `c12m85-a100-1`. For example, define `a100-2.env` with these settings and use `a100-1.env` with `SBATCH_PARTITION=c12m85-a100-1` for one-card training and eval.

```bash
# In "$ws/env/targets/a100-2.env" (same shape as the SHHPC/Torch target files)
GPUS=${GPUS:-2}
export SBATCH_ACCOUNT=ds_ga_1008_002-2026fa
export SBATCH_PARTITION=c24m170-a100-2
export DL_FINAL_SBATCH_ARGS="--nodes=1 --ntasks=1 --gres=gpu:$GPUS --cpus-per-task=$((GPUS * 8)) --mem=$((GPUS * 64))G --time=06:00:00 --requeue --export=ALL"
```

Set `--time` explicitly: a rank-1 run needs about 2.3 h on two cards plus validation, and a partition default may be shorter. Lower it if OOD caps job length; `--requeue` plus the resume path below continues from the last checkpoint.

Append `--dry-run` to see a submission or `--test-only` to check it with OOD Slurm before using a GPU. All ten launcher commands expanded successfully in SHHPC dry-runs using its A800 target. OOD's live target admission is unverified. The Slurm wrapper sources `scripts/env_setup.sh` through the trainer runner. The launcher strips inherited `SLURM_GET_USER_ENV`, `SBATCH_GET_USER_ENV` and `SLURM_EXPORT_ENV` and sets `--export=ALL` to avoid OOD's “user env retrieval failed requeued held” failure. W&B logging defaults to offline and honors `WANDB_MODE`. [Launcher](scripts/active_matter/submit_v2_1.sh#L93), [Runner](scripts/active_matter/run_v2_1.sh#L1), [AGENTS.md](AGENTS.md)

Run one command at a time in rank order. The examples request two cards. When only one is available, set `target=a100-1` and `gpus=1` together. For 24 GB cards, use `micro=(--override train.microbatch=16)` for every run. The observation override supplies the portable path on anchor-enabled presets.

```bash
target=a100-2
gpus=2
anchor=(--override "observation.path=$obs")
micro=()
scripts/active_matter/submit_v2_1.sh ood-1-v63-s137      --target "$target" --gpus "$gpus" --variant v6_5_a1_nocopies --seed 137 --stop-after 3000 "${anchor[@]}" "${micro[@]}" --pack "$pack"
scripts/active_matter/submit_v2_1.sh ood-2-sigreg-s137   --target "$target" --gpus "$gpus" --variant sigreg           --seed 137 --stop-after 3000 --override train.updates=3150 "${micro[@]}" --pack "$pack"
scripts/active_matter/submit_v2_1.sh ood-3-vicreg-s137   --target "$target" --gpus "$gpus" --variant vicreg           --seed 137 --stop-after 3000 --override train.updates=3150 "${micro[@]}" --pack "$pack"
scripts/active_matter/submit_v2_1.sh ood-4-jepaonly-s137 --target "$target" --gpus "$gpus" --variant jepa-only        --seed 137 --stop-after 3000 --override train.updates=3150 "${micro[@]}" --pack "$pack"
scripts/active_matter/submit_v2_1.sh ood-5-nominer-s137  --target "$target" --gpus "$gpus" --variant v6_5_a7_nominer  --seed 137 --stop-after 3000 --override sampling.copies=1 "${anchor[@]}" "${micro[@]}" --pack "$pack"
scripts/active_matter/submit_v2_1.sh ood-6-noanchor-s137 --target "$target" --gpus "$gpus" --variant v6_5_a6_noanchor --seed 137 --stop-after 3000 --override sampling.copies=1 "${micro[@]}" --pack "$pack"
scripts/active_matter/submit_v2_1.sh ood-7-nod4-s137     --target "$target" --gpus "$gpus" --variant v6_5_a5_nod4     --seed 137 --stop-after 3000 --override sampling.copies=1 "${anchor[@]}" "${micro[@]}" --pack "$pack"
scripts/active_matter/submit_v2_1.sh ood-8-nohorizon-s137 --target "$target" --gpus "$gpus" --variant v6_5_a8_nohorizon --seed 137 --stop-after 3000 --override sampling.copies=1 "${anchor[@]}" "${micro[@]}" --pack "$pack"
scripts/active_matter/submit_v2_1.sh ood-9-hard-s137     --target "$target" --gpus "$gpus" --variant v6_5_a3_hard     --seed 137 --stop-after 3000 --override sampling.copies=1 "${anchor[@]}" "${micro[@]}" --pack "$pack"
scripts/active_matter/submit_v2_1.sh ood-10-short-s137   --target "$target" --gpus "$gpus" --variant v6_5_a2_short    --seed 137 --stop-after 2100 --override sampling.copies=1 "${anchor[@]}" "${micro[@]}" --pack "$pack"
scripts/active_matter/submit_v2_1.sh ood-11-fulld4-s137  --target "$target" --gpus "$gpus" --variant v6_5_a4_fulld4   --seed 137 --stop-after 3000 --override sampling.copies=1 "${anchor[@]}" "${micro[@]}" --pack "$pack"
```

Bare one-GPU form, from inside a GPU allocation after sourcing the setup above. For manual Slurm submission use `#SBATCH --requeue` and clear the inherited login-environment flags at submission as above. For multiple GPUs use the launcher, which starts one rank per GPU with `torchrun`.

```bash
python -m physics_jepa.v2_1.run train --output "$runs/ood-1-v63-s137"      --variant v6_5_a1_nocopies --seed 137 --stop-after 3000 --override name=ood-1-v63-s137      "${anchor[@]}" "${micro[@]}" --pack "$pack"
python -m physics_jepa.v2_1.run train --output "$runs/ood-2-sigreg-s137"   --variant sigreg           --seed 137 --stop-after 3000 --override name=ood-2-sigreg-s137   --override train.updates=3150 "${micro[@]}" --pack "$pack"
python -m physics_jepa.v2_1.run train --output "$runs/ood-3-vicreg-s137"   --variant vicreg           --seed 137 --stop-after 3000 --override name=ood-3-vicreg-s137   --override train.updates=3150 "${micro[@]}" --pack "$pack"
python -m physics_jepa.v2_1.run train --output "$runs/ood-4-jepaonly-s137" --variant jepa-only        --seed 137 --stop-after 3000 --override name=ood-4-jepaonly-s137 --override train.updates=3150 "${micro[@]}" --pack "$pack"
python -m physics_jepa.v2_1.run train --output "$runs/ood-5-nominer-s137"  --variant v6_5_a7_nominer  --seed 137 --stop-after 3000 --override name=ood-5-nominer-s137  --override sampling.copies=1 "${anchor[@]}" "${micro[@]}" --pack "$pack"
python -m physics_jepa.v2_1.run train --output "$runs/ood-6-noanchor-s137" --variant v6_5_a6_noanchor --seed 137 --stop-after 3000 --override name=ood-6-noanchor-s137 --override sampling.copies=1 "${micro[@]}" --pack "$pack"
python -m physics_jepa.v2_1.run train --output "$runs/ood-7-nod4-s137"     --variant v6_5_a5_nod4     --seed 137 --stop-after 3000 --override name=ood-7-nod4-s137     --override sampling.copies=1 "${anchor[@]}" "${micro[@]}" --pack "$pack"
python -m physics_jepa.v2_1.run train --output "$runs/ood-8-nohorizon-s137" --variant v6_5_a8_nohorizon --seed 137 --stop-after 3000 --override name=ood-8-nohorizon-s137 --override sampling.copies=1 "${anchor[@]}" "${micro[@]}" --pack "$pack"
python -m physics_jepa.v2_1.run train --output "$runs/ood-9-hard-s137"     --variant v6_5_a3_hard     --seed 137 --stop-after 3000 --override name=ood-9-hard-s137     --override sampling.copies=1 "${anchor[@]}" "${micro[@]}" --pack "$pack"
python -m physics_jepa.v2_1.run train --output "$runs/ood-10-short-s137"   --variant v6_5_a2_short    --seed 137 --stop-after 2100 --override name=ood-10-short-s137    --override sampling.copies=1 "${anchor[@]}" "${micro[@]}" --pack "$pack"
python -m physics_jepa.v2_1.run train --output "$runs/ood-11-fulld4-s137"  --variant v6_5_a4_fulld4   --seed 137 --stop-after 3000 --override name=ood-11-fulld4-s137  --override sampling.copies=1 "${anchor[@]}" "${micro[@]}" --pack "$pack"
```

### Resolved configuration checks

Used `/scratch/$USER/fall26/env/DL_Final/bin/python` on the SHHPC login node in `/scratch/$USER/fall26/code/DL_Final-v6.5` at `ccff5f2`. Called `physics_jepa.v2_1.config.read_config` with each variant, seed and name, and the listed schedule/copy overrides, then recursively diffed against rank 1. Git showed identical V1/V2.1 training code and V2.1 configs between that commit and worktree HEAD `d35317e`. Rank 1 equaled `v6_3` with `sampling.copies=1`. All ten resolved to effective copies 1 and seed 137. The reader removes explicit `copies=1` because the sampler defaults to one copy. Each baseline resolved to D4 off (shift), 3,150 updates and 519 warmup updates. Append `--dry-run` to a bare trainer line to print its resolved config without CUDA.

| Rank | Config diff from rank 1, excluding per-run name and portable path |
| ---: | --- |
| 1 | Reference. |
| 2–4 | `criterion.kind=full → sigreg / vicreg / none`, `criterion.lam=0.3 → 1.0` (unused for prediction-only), `train.max_train_gpu_hours=15 → 13.5`. Remove `criterion.weights`, `criterion.weights_end`, `augmentation`, `observation` and `sampling`. |
| 5 | Remove `sampling.replica_mining` and its two four-relation weight lists (`criterion.weights`, `criterion.weights_end`). The objective uses the three-relation defaults. |
| 6 | Remove `observation` (archive, alignment selection, weight and fade). |
| 7 | `augmentation.group=d4 → shift`, remove `augmentation.d4_prob`. |
| 8 | `model.horizon_embedding=true → false` (predictor horizon code replaced by zeros; the 48-parameter table is frozen). |
| 9 | `sampling.replica_mining.k=3 → 1`, remove `sampling.replica_mining.soft`. |
| 10 | `train.updates=3150 → 2100`, derived `train.warmup=519 → 346`. |
| 11 | Remove `augmentation.d4_prob=0.5`. D4 defaults to probability 1. |

### Stop and restart

- The cap leaves the schedule intact. [`run.py:113–115`](physics_jepa/v2_1/run.py#L113) sets `stop_at = args.stop_after or settings["updates"]`. At u3000 the 250-update validation cadence makes `due` true. The loop calls `train_features = validate(reuse_train_features=refresh)` before `if reason or update >= stop_at:`, then logs `state["stop_reason"] = reason or "stop_after"`, checkpoints and returns. Check the actual stop update and reason because the GPU-hour cap can end a run early. Rank 9 finishes with `completed`. [`run.py:285–290, 342–365`](physics_jepa/v2_1/run.py#L342)
- The u3000 validation is logged even if an earlier checkpoint wins. The encoder is saved under `if selection["score"] is None or score < selection["score"]:` to `args.output / "best-encoder.pth"`. The bare trainer writes `latest.pth` and the stop event. The Slurm wrapper accepts `"stop_after"` and calls `write_json DONE "$summary"` on successful terminal exit. [`run.py:198–216`](physics_jepa/v2_1/run.py#L198), [`v2_1.sbatch:75–87`](scripts/active_matter/v2_1.sbatch#L75)
- After preemption, `if latest.is_file():` leads to `saved = trainer.load(latest, manifest=pack.identity)`. It restores update, optimizer, scheduler, RNG and run state and requires the same config and pack. Checkpoints are spaced 25 updates apart. A handled signal sets `state["stop_reason"] = "slurm_signal"`, calls `checkpoint()` and returns `REQUEUE`. The batch wrapper requeues or replays the same arguments. A hard eviction resumes from the last saved state. If needed after preemption, use `scripts/active_matter/submit_v2_1.sh --resume "$run"` with the original run directory and no active job. [`run.py:128–139, 396–410`](physics_jepa/v2_1/run.py#L128), [Checkpoint load](physics_jepa/v2_1/training.py#L249), [Requeue handling](scripts/active_matter/v2_1.sbatch#L93)

## Cost estimates

Read `world_size` and GPU from SHHPC `run.json`, the terminal `total_gpu_hours` and peak train `peak_gpu_allocated_mib` from `training.jsonl`. Two-GPU training wall hours are GPU-hours ÷ 2, excluding queue time, setup of data and post-hoc evaluation. Estimates are from existing hardware, so measure actual OOD time and memory. Source names match the reference table unless specified.

| Rank | Source and scaling | GPU-h | Wall h (2 GPUs) | Peak allocated GiB/GPU on source |
| ---: | --- | ---: | ---: | --- |
| 1 | A1 s137, 4.88250 GPU-h × 3000/3150. Actual u3000 was 4.63496. | 4.65 | 2.33 | 40.29 (A800) |
| 2 | Long SIGReg s42, 4.16370 × 3000/3150. | 3.97 | 1.98 | 19.72 (L20) |
| 3 | Long VICReg s42, 4.07731 × 3000/3150. | 3.88 | 1.94 | 40.28 (A800) |
| 4 | Long JEPA-only s42, 4.16761 × 3000/3150. About 1.32 GPU-h / 0.66 h at u1000. | 3.97 | 1.98 | 19.72 (L20) |
| 5 | A1 × (8.50823 / 9.87875), A7 s42 L20 / V6.3 L20. | 4.00 | 2.00 | 19.73 (L20) |
| 6 | A1 × (9.87453 / 9.87875), A6 s42 L20 / V6.3 L20. | 4.65 | 2.32 | 19.73 (L20) |
| 7 | A1 × (9.41037 / 9.87875), A5 s42 L20 / V6.3 L20. | 4.43 | 2.22 | 19.73 (L20) |
| 8 | Same compute as rank 1 (only 48 predictor parameters are frozen). | 4.65 | 2.33 | 40.29 (A800) |
| 9 | A1 × (9.90472 / 9.87875), A3 s42 L20 / V6.3 L20. | 4.66 | 2.33 | 19.73 (L20) |
| 10 | A1 × (6.53889 / 9.87875), A2 s42 L20 through u2100 / V6.3 L20 through u3150. | 3.08 | 1.54 | 19.73 (L20) |
| 11 | A1 × (9.28584 / 9.28536), A4 s137 A800 / V6.3 s42 A800. | 4.65 | 2.33 | 40.29 (A800) |
| **1–4** | **Sequential total** | **16.47** | **8.23** | |
| **1–8** | **Sequential total** | **34.20** | **17.11** | |
| **1–11** | **Sequential total** | **46.59** | **23.30** | |

Ablation estimates apply the measured two-copy ablation/V6.3 cost ratio to rank 1's one-copy cost. Ratios use the same GPU type within each pair. L20's two-copy V6.3 reference is s137, so the L20 ratios also include seed variation. Rank 9's ratio already accounts for the shorter run. Peaks above are from the measured source, including two-copy sources. On 24 GB cards, `train.microbatch=16` preserves the full-batch objective. The RTX 4090 probe measured 3.686 s/update and 21,330 MiB used per card via `nvidia-smi`. RTX 3090 measured 6.725 s/update and 21,144 MiB. The 40 GB OOD cards should use auto sizing unless a fixed microbatch is needed. [Technical report §11.3](docs/v6.3_technical_report.md#113-engineering-parity-checks), `tasks/v65-launch/extra-gpus.md`

## Validation references

Packed rows come from the `event=validation` record and its `selection_mse` in `training.jsonl` at the listed update. For imports with only `eval/`, the fallback is the best encoder's raw-split `eval/development.json` MSE, with endpoint unavailable. The V6.5 Tier A historical runs use **two copies except A1**. Baseline long runs use one copy and are seed 42 only.

| Run | Seed / copies | u3000 packed val | Other validation evidence |
| --- | --- | ---: | --- |
| `v63-s137-l20` | 137 / 2 | 0.007141 | u3000 is best packed. |
| `v65-a1-s137-a800` | 137 / 1 | 0.005638 | u3150 best packed 0.005572. |
| `sigreg-s137-a800` | 137 / 1 | — | u2100 packed 0.013117 (best at u2000). |
| `v63base-sigreg-s42-l20` | 42 / 1 | 0.035704 | u3150 packed 0.037037. |
| `v63base-vicreg-s42-a800` | 42 / 1 | 0.118441 | u3150 packed 0.116747. |
| `v63base-jepaonly-s42-l20` | 42 / 1 | 0.691594 | u1000 packed 0.718410, u3150 packed 0.743676. The 0.630 above is raw best-encoder val. |
| `v65-a7-s137-tmulti` | 137 / 2 | — | Torch run, SHHPC eval-only import. Raw best 0.020519. |
| `v65-a6-s137-tmulti` | 137 / 2 | — | SHHPC eval-only import. Raw best 0.025018. |
| `v65-a5-s137-tmulti` | 137 / 2 | — | SHHPC eval-only import. Raw best 0.025542. |
| `v65-a3-s137-atm` | 137 / 2 | — | SHHPC eval-only import. Raw best 0.008949. |
| `v65-a2-s137-atm` | 137 / 2 | — | 2,100-update schedule. SHHPC eval-only import, raw best 0.008570. |
| `v65-a4-s137-a800` | 137 / 2 | 0.006564 | Best packed checkpoint at u2750. |

## Evaluate and record

After each completed run use `best-encoder.pth` for post-hoc validation. The wrapper evaluates raw train/valid windows, plus fingerprint and validation-panel diagnostics. The official validation metric is the mean of the linear and kNN z-scored MSEs. Use `eval/development.json` for decisions during the reruns. The validation path calls the unmodified `instructions.score.probe` with official ridge penalties, kNN settings and train-only standardization. Copy the packed endpoint separately from `training.jsonl`.

```bash
run="$runs/ood-1-v63-s137"  # Set this to the completed run.
scripts/active_matter/eval_v2_1.sh "$run" --target a100-1
jq '{official_val: .selection_mse, linear: .linear.mse, knn: .knn.mse}' "$run/eval/development.json"
jq -c 'select(.event == "validation" and .update == 3000) | {update, selection_mse, total_gpu_hours}' "$run/training.jsonl"
jq -c 'select(.event == "stop") | {update, reason, total_gpu_hours}' "$run/training.jsonl" | tail -n 1
```

The unmodified `score.py` CLI requires all three splits even in validation mode. Keep that CLI step until the ranking, checkpoints and reporting decisions are frozen. Export the official archive once per reported run on a GPU allocation, then run the official CLI in validation mode and run test scoring at most once for the final table. Test scores play no role in selection. [Post-hoc batch](scripts/active_matter/eval_v2_1.sbatch), [Validation probe](physics_jepa/v1/evaluation.py#L41), [Official scorer](instructions/score.py#L74)

```bash
python -m physics_jepa.v2_1.run final --data "$data" --checkpoint "$run/best-encoder.pth" --output "$run/team.npz"
python instructions/score.py --data "$data" "$run/team.npz" | tee "$run/eval/official_val.txt"
python instructions/score.py --test --data "$data" "$run/team.npz" | tee "$run/eval/official_test.txt"
```

| Rank | Run | Val official | Linear | kNN | u3000 packed val | GPU-h | Notes |
| ---: | --- | --- | --- | --- | --- | --- | --- |
| 1 | V6.3 / A1 | | | | | | |
| 2 | SIGReg | | | | | | |
| 3 | VICReg | | | | | | |
| 4 | JEPA-only | | | | | | If stopped at u1000, not budget-matched. |
| 5 | No replica miner | | | | | | |
| 6 | No anchors | | | | | | |
| 7 | No D4 | | | | | | |
| 8 | No predictor horizon embedding | | | | | | |
| 9 | Hard top-1 partners | | | | | | |
| 10 | Short schedule | | | | — | | Record u2100 packed val here in notes. |
| 11 | D4 on every clip | | | | | | |

### What consistency means

On official val MSE, expect **V6.3 < SIGReg < VICReg < JEPA-only**, and each of ranks **5–7** to score clearly worse than rank 1 (approximately ≥2× MSE). If rank 4 uses the short option, interpret it as the collapse demonstration. Rank 8 is the architecture ablation: report its ratio to rank 1 and read it as a clear effect only at about 2× or more; our clusters also run it at seeds 42 and 1 against one-copy V6.3's three seeds to resolve smaller effects. Report ranks 9–11 as descriptive single-seed scores.
