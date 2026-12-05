# Revised V1 Active Matter JEPA

V1 trains from scratch on the official Active Matter training split. The shared encoder exports one 64-dimensional vector. Every JEPA prediction, observation reconstruction, shift penalty, and geometry penalty uses that vector.

## Data and physical conventions

| Split | Shards | File/object trajectories | Official four-frame contexts |
| --- | ---: | ---: | ---: |
| Train | 45 | 175 | 12,950 |
| Validation | 16 | 24 | 1,776 |
| Test | 21 | 26 | 1,924 |

Counts come from the official loader's stride-one index with room for four context and four immediate future frames. The window count in the course PDF refers to a different windowing protocol. V1 uses the scorer's index and preserves its `file:object:t0` IDs. Only split metadata was used to inventory test data. [Official scorer](../instructions/score.py)

The raw HDF5 order is `concentration, velocity_x, velocity_y, D_xx, D_xy, D_yx, D_yy, E_xx, E_xy, E_yx, E_yy`. The first and second spatial axes are x and y. A check against the stored strain tensor confirmed this order. In two sampled training shards, D and E were symmetric, `tr(D)` matched concentration to about `1.2e-7`, and E was traceless. The dataset stores a concentration-weighted second moment D. V1 uses `A = D / tr(D) - I/2`. Cells with concentration or trace at most `1e-7` use `A = 0`. The signed and RMS contractions use the raw D and E.

The 256×256 native mesh is periodic with domain length 10 and saved-frame spacing 0.25. HDF5 stores endpoint-inclusive coordinate labels. The simulation uses `dx = dy = L/256` and distinct sites on `[0,L)`, which agrees with the observed wraparound velocity increments. The anchors use periodic centered differences on that mesh. The power ratio uses an orthonormal real FFT with Hermitian multiplicities, excludes DC, and aggregates power across the clip before dividing. [Dataset card](https://polymathic-ai.org/the_well/datasets/active_matter/) · [Simulator source](https://github.com/SuryanarayanaMK/Learning_closures/blob/master/Kinetic_simulations.py) · [Physical definitions](https://arxiv.org/html/2308.06675)

The encoder uses the course loader's bilinear 224×224 resize. Its per-channel training statistics count each frame once per official context occurrence, so they match fitting on the complete set of overlapping 224×224 training contexts. The fit uses FP64 reductions. Channels with standard deviation at most the configured floor use scale one. Anchor moments are evaluated in FP32 on raw native fields. Cache entries identify the split, file, object, and clip start and include the shard metadata, grid, preprocessing settings, and anchor implementation version. Preprocessing reuses the per-frame reductions across overlapping clips, including target clips that start beyond the official context index. Anchor standardization uses the official training contexts and records all dimensions excluded by the standard-deviation floor. The default uses all nondegenerate dimensions and the identity transform.

## Encoder and training

- Each frame passes through the same spatial backbone. Every downsampling stage applies the circular depthwise binomial filter `[1, 2, 1]ᵀ[1, 2, 1] / 16`, a circular 3×3 stride-two projection, and GELU. The two residual stages each contain two blocks with circular depthwise 7×7 convolution, channel LayerNorm, and a GELU MLP.
- The resulting `[B, 4, 14, 14, 256]` features pass through six pre-LayerNorm factorized blocks. Attention uses four heads and learned query-minus-key spatial displacements modulo 14 and signed temporal displacements. The statistical branch concatenates chronological spatial means and FP32 RMS values. The attentive branch applies cross-attention and a residual FFN to four learned queries over 784 tokens. Fusion maps `3072 → 256 → 64` with GELU and an unconstrained output.
- Each optimizer update selects 128 distinct file/object trajectories and one context start per trajectory. Each example uses a pair of independent cyclic displacements on the resized grid. Each displacement applies to the context plus every target in its view. The shared predictor uses a 16-dimensional horizon embedding and residual MLP. It predicts h=4 and a uniformly sampled valid h=8 or h=16 when available. Each example contributes a weighted mean over its available horizons.
- The present head averages squared standardized anchor errors equally across an example's encoded clips and views. The future heads use the JEPA horizon weights. The default loss weights are JEPA 1, observation 0.25, shift 0.10, scale 1, and diversity 0.10. Future reconstruction has weight 0.5 inside the observation term.
- Each of the context and immediate-target views has its own centered sample covariance. The batch loss computes FP32 scale and participation ratio over all trajectories in that branch. The diversity penalty is zero at or above 8. VICReg and SIGReg variants reuse the repository's regularizers on these branches with the same V1 semantic terms. VICReg operates on all latent coordinates as a single group. SIGReg samples a deterministic projection set for each update and view.
- The single-device trainer stores the unshifted clips on the host and caches the latent vectors in encoder microbatches. Differentiating the complete objective gives gradients for the predictor, heads, and every latent. The encoder then replays the same inputs, shifts and autocast to apply those gradients before one AdamW update. BF16 is enabled on supported GPUs. Latent losses, anchor normalization, RMS and covariance use FP32. Checkpoints store optimizer, scheduler, sampler cursor, RNGs, statistics, input manifest and model-selection state. The same command resumes from `latest.pth`; Slurm can resume after preemption.
- Scalar losses, horizon errors, per-anchor and category MSE, and performance are written to JSONL and W&B. The periodic diagnostic uses gradients with respect to the concatenated final latents for the semantic and geometry norm ratio and cosine. For each branch, covariance and correlation maps accompany per-coordinate standard deviations and an eigenvalue spectrum. Centered RankMe uses singular values of the centered sample matrix. Sample-dependent energy is centered energy divided by total uncentered energy.

## Commands

Run from the repository root on Cloud Bursting. The launcher sources the project environment and enables W&B by default. Run anchor validation on a CPU allocation before starting a GPU experiment.

```bash
workspace="/scratch/$USER/fall26"
bash scripts/active_matter/run_v1.sh anchors \
  --output "$workspace/logs/v1-anchor-validation.json"

WANDB_MODE=offline DL_FINAL_SLURM_TIME=00:12:00 \
  bash scripts/active_matter/submit_v1.sh train --variant smoke --verify-replay \
  --output "$workspace/checkpoints/active_matter_v1/smoke"

bash scripts/active_matter/submit_v1.sh train --variant default --seed 42 \
  --output "$workspace/checkpoints/active_matter_v1/revised-v1-seed42"
```

Use separate output directories for the default seeds `42`, `137`, and `2026` and for each ablation. Repeating the training command with the same output directory and resolved configuration resumes that run. The default cadence is 500 optimizer updates for frozen train/validation evaluation. Checkpoint selection minimizes the mean of Ridge and kNN validation MSE, using the earliest checkpoint for ties. The validation diagnostic uses a fixed sample of translated validation contexts to measure shift sensitivity. Only clean, unshifted contexts enter the probes.

| Variant | Change from `default` |
| --- | --- |
| `no-anchors` | No observation targets or heads |
| `no-geometry` | No geometry losses |
| `no-shifts` | No shifts or shift loss. The two identical views reduce to one. |
| `statistical` / `attentive` | One pooling branch |
| `h4` | Immediate horizon only |
| `generic143` | Original generic bank provided by the configured callable |
| `sigreg` / `vicreg` | Replacement geometry regularizer |
| `no-scale` / `no-diversity` | Set the corresponding loss weight to zero |

Use `--override model.latent_dim=128 --override regularizer.threshold=8` to vary latent size and threshold. Supported latent sizes are 32, 64, 128, and 256. The course baseline launcher remains `scripts/active_matter/submit_baselines.sh` with `no-reg`, `vicreg`, and `sigreg` variants.

The original 143-dimensional definition was absent from the repository. Its adapter expects `--override anchors.generic_extractor=module:function`, a callable receiving a raw `[11,4,X,Y]` tensor and a `Grid` with `dx`, `dy`, `dt` and native shape. The callable returns 143 fixed, label-free features. Use the same override with `anchors --compare-generic` to include the original bank in the train/validation-only comparison.

After selecting and freezing the final checkpoint, run the explicit final export and unchanged official scorer. The export loads only the frozen encoder and training normalization. It writes features, raw labels, official IDs and scalar `num_frames=4`.

```bash
run="$workspace/checkpoints/active_matter_v1/revised-v1-seed42"
bash scripts/active_matter/run_v1.sh validate \
  --checkpoint "$run/best-encoder.pth" --output "$run/development.json"

bash scripts/active_matter/run_v1.sh final \
  --checkpoint "$run/best-encoder.pth" --output "$run/team.npz"
python instructions/score.py --test --data "$workspace/data/the_well/active_matter" "$run/team.npz"
```

Run the tests with `python -m unittest discover -s tests`.

## Preliminary anchor validation

These are normalized validation MSE values from the official probes on raw physical measurements. The training and validation sets contain all 12,950 and 1,776 official contexts.

| Bank | Ridge α | Ridge ζ | kNN α | kNN ζ |
| --- | ---: | ---: | ---: | ---: |
| Physics anchors, 12 features | 0.01945 | 0.20255 | 0.01440 | 0.13275 |
| Activity | 0.09028 | 0.47847 | 0.03158 | 0.29439 |
| Alignment | 0.54271 | 0.28352 | 0.34306 | 0.09154 |
| Cross-field coupling | 0.13820 | 0.69187 | 0.05060 | 0.34561 |
| Temporal dynamics | 0.16244 | 0.44668 | 0.08529 | 0.36481 |
| Original generic bank, 143 features | pending source | pending source | pending source | pending source |

The complete bank gave the lowest α error with both probes and the lowest ζ Ridge error. Alignment alone gave the lowest ζ kNN error. All 12 dimensions had nondegenerate training variation. Alignment–vorticity covariance had the largest observed tail. Its training median was −0.0156, its 99th percentile was 0.1593, and its maximum was 0.7346, about 16.1 training standard deviations above its median. The default keeps the identity transform. The report records the empirical quantiles and supports an explicit `anchors.transform=signed_log1p` comparison.

## Engineering checks

The default model has **8,525,352 trainable parameters**, of which **8,419,208** are in the encoder. The encoder pins the math attention kernel for the cache and replay passes. On CPU, automatic attention dispatch with a trainable relative bias produced a floating-point difference between gradient modes. Using the same kernel made replay bitwise identical in the test.

All 65 repository tests passed. The real-data CPU smoke ran two optimizer updates with exact encoder replay. Stopping after the first update and resuming produced identical model, optimizer, scheduler, and sampler states at update two compared with the uninterrupted run.

A100 smoke job `56377` completed one BF16 update over 128 distinct trajectories and 748 shifted clip views with a microbatch of four. Every cached embedding replayed bitwise identically, and logged losses, gradient norm, and checkpointed parameters were finite.

| First-update measurement on one A100-SXM4-40GB | Value |
| --- | ---: |
| Timed batch load and training update | 45.59 s |
| Time waiting for data | 12.73 s |
| Distinct trajectories per second | 2.81 |
| Clip views per second, including replay cost | 16.41 |
| Peak CUDA allocation | 939.6 MiB |
| Peak CUDA reservation | 1,176 MiB |

The timed update includes data loader startup and the explicit replay-equality checks. About 28% of the interval was spent waiting for data. Encoder forwards and replay dominate the rest of the update at the current microbatch size. This is a first-update profile. It gives no convergence or steady-state estimate. An abrupt restart can repeat telemetry for updates logged after the most recent checkpoint.

## One shifted view for 30 epoch equivalents

The `one-shift-30epochs` variant uses one synchronized periodic translation per context and its targets, and sets the shift-consistency weight to zero. The geometry objective sees one context branch and one immediate-target branch. The sampler preserves the original context, horizon and first-view draws at a given seed and update.

An epoch equivalent budgets one context draw per official training window. It uses the trajectory sampler's existing random draws. With 12,950 official training windows and 128 distinct trajectories per update, 30 epoch equivalents use `ceil(30 × 12,950 / 128) = 3,036` updates. The configured warmup and validation intervals remain measured in optimizer updates.

```bash
workspace="/scratch/$USER/fall26"
bash scripts/active_matter/submit_v1.sh train --variant one-shift-30epochs --seed 42 \
  --output "$workspace/checkpoints/active_matter_v1/revised-v1-one-shift-30epochs-seed42"
```

## Resized-frame cache

The optional input cache stores each unshifted 224×224 frame once in FP32, using the same CPU bilinear resize as the HDF5 loader. It records the source shard identities, grid, resize settings, and version. Training reads the same context and target slices by file, object, and start. Labels come from the official loader during evaluation, and native-resolution physical anchors still come from their separate cache. The cache covers train and validation only. It uses about 33.1 GiB on the official dataset.

Build the cache once on a CPU allocation. Pass `V1_FRAME_CACHE` to the Slurm launcher to stage the cached training frames in node-local RAM when space is available. Validation frames are staged if the remaining space allows. The launcher otherwise reads the completed cache from shared storage. Periodic shifts and channel normalization run as before.

```bash
workspace="/scratch/$USER/fall26"
source scripts/env_setup.sh
OMP_NUM_THREADS=1 python -u -m physics_jepa.v1.frame_cache \
  --data "$THE_WELL_DATA_DIR/active_matter" \
  --output "$workspace/data/v1_resized_frames" --workers 6

V1_FRAME_CACHE="$workspace/data/v1_resized_frames" \
  bash scripts/active_matter/submit_v1.sh train --variant one-shift-30epochs --seed 42 \
  --output "$workspace/checkpoints/active_matter_v1/revised-v1-one-shift-30epochs-seed42"
```

The first frame-cache revision can resume the matching uncached checkpoint from `fc1aef8`. The migration checks the exact predecessor input code, the unchanged training sources, and the existing configuration, data, and device. Normal checkpoint provenance checks apply to subsequent resumes.

## Course baselines on the V1 architecture

The matched baselines use the same encoder, pooling, predictor, one-view periodic augmentation, multi-horizon sampler, normalization, and 3,036-update budget as the reported seed-42 V1 run. They train from scratch without observation heads and use the same validation cadence and checkpoint selection rule. Prediction-only uses the JEPA loss. VICReg and SIGReg add their corresponding regularizer on the same context and immediate-target latent batches.

The provided course recipe weights JEPA by 2, VICReg variance and covariance by 40 and 2, and SIGReg by 1 with 1,024 slices. To keep the prediction term at V1's weight of 1, the matched runs use the course-relative weights 20 and 1 for VICReg and 0.5 for SIGReg. These single presets are fixed before training. The official probes select their own settings on validation.

```bash
workspace="/scratch/$USER/fall26"
for kind in vicreg sigreg none; do
  name="revised-v1-matched-$kind"
  V1_FRAME_CACHE="$workspace/data/v1_resized_frames" \
    bash scripts/active_matter/submit_v1.sh train --variant matched-baseline-30epochs --seed 42 \
    --override "name=$name" --override "regularizer.kind=$kind" \
    --output "$workspace/checkpoints/active_matter_v1/$name-seed42"
done
```
