# Learning Physics Without Collapse V1.0 Experiment Report

**Active Matter · Seed 42 · V1 held-out test completed December 5, 2026 · Matched evaluation completed December 6, 2026**

V1.0 trained a 64-dimensional JEPA representation of four-frame observations from The Well's Active Matter simulations. The reported run used one synchronized periodic shift, multiple prediction horizons, 12 physical observation anchors, and scale and diversity regularization. The validation-selected checkpoint was the final one at **3,036 optimizer updates**. Its official held-out mean MSE was **0.0254 with Ridge** and **0.0204 with kNN**.

The final latent had a median coordinate standard deviation of **1.012** across all 1,776 validation windows. Its correlation participation ratio was **6.99**. All coordinates varied, with substantial redundancy among them. V1 had the lowest held-out error with both probes on the matched architecture, while VICReg and SIGReg spread variance across more latent directions. Both V1 probes made more α errors on the earliest clips. The results characterize one seed. [Completion audit](../../../checkpoints/active_matter_v1/revised-v1-one-shift-30epochs-seed42/completion.json) · [Official matched test output](../../../logs/v1-matched-baselines-official-test-seed42.txt)

## Research objective and experiment scope

Geometric collapse reduces variation across observations or concentrates it into too few independent directions. Semantic collapse discards physical information an embedding should preserve. V1.0 addresses scale and redundancy directly on the exported latent and asks the same latent to predict future observations and reconstruct physical summaries. The downstream probes measure how much information remains about the dipole strength α and alignment parameter ζ. The geometry diagnostics measure the variation of the exported representation before probe standardization.

The experiment used the `one-shift-30epochs` preset. The initial two-view preset used two synchronized shifts and a shift-consistency loss. The reported run used one shift and set shift consistency to zero to reduce encoder work. The shortened configuration was selected before any V1 validation probe had run. The reported geometry loss therefore uses one context branch and one immediate-future branch. [Run configuration](../configs/v1/one-shift-30epochs.yaml) · [Implementation guide](revised_v1.md)

## Data and preprocessing

| Official split | HDF5 shards | File/object trajectories | Four-frame contexts |
| --- | ---: | ---: | ---: |
| Train | 45 | 175 | 12,950 |
| Validation | 16 | 24 | 1,776 |
| Test | 21 | 26 | 1,924 |

Each trajectory has 81 saved frames. The context index uses stride one and requires space for both the four context frames and the four immediate target frames. This gives starts 0–73 and preserves the course's `file:object:t0` sample IDs. The encoder reads four chronological frames into a tensor of shape `[B, 11, 4, 224, 224]`. The HDF5 order is concentration, velocity `(x,y)`, orientation `(xx,xy,yx,yy)`, and strain rate `(xx,xy,yx,yy)`. The first spatial array axis is x. Comparing velocity derivatives to the stored strain verified the spatial order. [Loader](../physics_jepa/v1/data.py) · [Official scorer](../instructions/score.py)

The simulation uses a periodic 256×256 mesh with domain length 10 and saved-frame interval `dt = 0.25`. The simulator uses 256 distinct sites on the half-open domain and `dx = dy = 10/256`. The HDF5 spatial coordinate arrays label both endpoints. Diagnostic reads found symmetric orientation and strain tensors, traceless strain, and agreement between orientation trace and concentration to about `1.2 × 10⁻⁷` in the sampled shards. [Data and simulator references](revised_v1.md#data-and-physical-conventions)

The encoder uses the course loader's bilinear resize. Each channel has one fixed mean and scale fitted over the resized official training contexts, with repeated occurrences of overlapping frames receiving the same weight as in the loader. A scale floor of `1e-7` protects nearly constant channels. All eleven retained their fitted scale. The fixed normalization preserves differences in physical amplitude between clips. Physical targets are calculated from the raw native-resolution fields and standardized with their own training-only statistics. Training uses neither α nor ζ labels, and the encoder starts from random weights. [Normalization and caching](../physics_jepa/v1/preprocess.py)

## Encoder and predictor

The same spatial CNN processes each frame. Every downsampling stage applies a fixed circular depthwise binomial blur `[1, 2, 1]ᵀ[1, 2, 1]/16`, then a circular 3×3 stride-two projection and GELU. Each ConvNeXt-style residual block uses a circular 7×7 depthwise convolution, channel LayerNorm, and a GELU MLP with a fourfold expansion. The encoder contains LayerNorm inside the blocks and produces an unconstrained output.

| Stage | Output per example in time × x × y × channels |
| --- | --- |
| Input | `4 × 224 × 224 × 11` |
| First stem projection | `4 × 112 × 112 × 64` |
| Second stem projection | `4 × 56 × 56 × 64` |
| Two ConvNeXt-style blocks | `4 × 56 × 56 × 64` |
| Downsampling projection | `4 × 28 × 28 × 128` |
| Two ConvNeXt-style blocks | `4 × 28 × 28 × 128` |
| Final downsampling and six attention blocks | `4 × 14 × 14 × 256` |

The six Transformer blocks use pre-LayerNorm, four attention heads, separate residual spatial and temporal attention, and a fourfold GELU feed-forward layer. Spatial attention operates within one time position and uses learned relative displacements modulo 14 on both axes. Temporal attention operates at one spatial position across all four frames and uses signed relative time displacements. Spatial attention uses the same math kernel for the cache and replay passes.

Statistical pooling concatenates spatial means and FP32 RMS values in frame order for **2,048** features. The RMS adds `1e-6` inside the square root. Attentive pooling uses four learned 256-dimensional queries, each attending over the 784 space-time tokens through a four-head cross-attention block and a residual feed-forward layer with a twofold expansion. Flattening yields **1,024** features. A GELU MLP fuses the two branches through `3072 → 256 → 64`. The 64 coordinates carry all information used by the predictor, observation heads, regularizer, and probes. The model uses zero dropout and zero stochastic depth throughout.

The predictor concatenates the context latent and a 16-dimensional learned horizon embedding, then predicts a residual through `80 → 256 → 256 → 64`. Both JEPA branches share one encoder and receive gradients. Separate affine `64 → 12` heads reconstruct the present and the three horizon-specific future anchor vectors. [Model source](../physics_jepa/v1/model.py)

| Component | Trainable parameters |
| --- | ---: |
| Encoder and readout | 8,419,208 |
| Predictor and horizon embeddings | 103,024 |
| Four observation heads | 3,120 |
| **Total** | **8,525,352** |

## Physical observation anchors

Let `u` denote velocity, `D` the stored concentration-weighted orientation second moment, and `E` the strain rate. Define `A = D/tr(D) − I/2`, local nematic order `s = √2 ‖A‖F`, and vorticity `ω = ∂u_y/∂x − ∂u_x/∂y`. Set `A = 0` where concentration or trace is at most `1e-7`. Derivatives use periodic centered differences. Time differences divide by the saved-frame interval. Unless specified below, means include all spatial positions and four frames. [Anchor extractor](../physics_jepa/v1/anchors.py)

| Group | Anchor | Definition |
| --- | --- | --- |
| Activity | q1 Velocity energy | Mean of squared velocity norm |
| Activity | q2 Vorticity energy | Mean of `ω²` |
| Activity | q3 Low-frequency velocity power | Fraction of nonzero spatial FFT power in `1 ≤ ‖k‖ < 4`, summed over components and frames before division |
| Alignment | q4 Local order | Mean of `s` |
| Alignment | q5 Global order | Time mean of `√2 ‖spatial_mean(A)‖F` |
| Alignment | q6 Orientation gradient energy | Mean of `‖∂A/∂x‖F² + ‖∂A/∂y‖F²` |
| Coupling | q7 Mean orientation–strain contraction | Mean of `D:E` |
| Coupling | q8 RMS orientation–strain contraction | Square root of mean `(D:E)²` |
| Coupling | q9 Alignment–vorticity covariance | `mean(s² ω²) − mean(s²) mean(ω²)` over the clip |
| Dynamics | q10 Velocity change magnitude | RMS of the velocity differences divided by `dt` |
| Dynamics | q11 Orientation change magnitude | RMS of the orientation differences divided by `dt` |
| Dynamics | q12 Alignment growth rate | `[spatial_mean(s_last) − spatial_mean(s_first)] / (3 dt)` |

Power at DC is excluded from both sides of the spectral ratio, with denominator floor `1e-20`. The implementation uses a real FFT with Hermitian multiplicities. `D:E` uses raw D and E. A cyclic shift preserves every anchor, so fixed targets are cached by clip identity and preprocessing version. The course labels never enter anchor extraction or standardization.

## Training design and reproducibility

Each update draws **128 distinct file/object trajectories** and one context start per trajectory. The immediate future starts four frames after the context. For each example the sampler also draws one valid start offset from 8 or 16 whenever available. These offsets correspond to 1, 2, and 4 simulation time units. A single random integer cyclic displacement applies to every channel and frame of the context and both targets. The sampling is deterministic given seed and optimizer update.

The JEPA loss compares the predicted and encoded future vectors with MSE. The immediate loss receives weight 1 and the sampled longer loss weight 0.5, divided by each example's available weight sum. The present observation head scores each encoded clip and averages within the example. The future heads map the context latent directly to standardized future measurements, with the same available-horizon weights as JEPA. `L_obs = L_present + 0.5 L_future`.

For each of the context and immediate-target batches, let `C` denote centered sample covariance with denominator `N−1`. The scale penalty is the mean of `(sqrt(C_jj + 1e-4) − 1)²`. The stabilized correlation is `R_ij = C_ij / sqrt((C_ii + 1e-4)(C_jj + 1e-4))`, with participation ratio `tr(R)² / (‖R‖F² + 1e-8)`. The diversity penalty is `max(0, 1 − PR/8)²`. The two branches' penalties are averaged. The reported run minimizes `L_JEPA + 0.25 L_obs + 1.00 R_scale + 0.10 R_div`. [Objective source](../physics_jepa/v1/objective.py)

| Setting | Value |
| --- | --- |
| Optimizer | AdamW, β₁ = 0.9, β₂ = 0.95 |
| Learning rate | 500-update linear warmup to `3e-4`, cosine decay to `3e-6` |
| Weight decay and clipping | 0.05, biases and normalization parameters exempt, global gradient norm clipped at 1.0 |
| Training budget | 3,036 updates and 388,608 sampled contexts |
| Epoch convention | `ceil(30 × 12,950 / 128)` updates, using draws across trajectories |
| Batch and precision | 128 trajectories, encoder microbatch 4, BF16 encoder autocast, FP32 losses and geometric statistics |
| Logging and selection | Geometry every 25 updates plus update 1, validation every 500 updates plus the final update |
| Hardware and seed | One NVIDIA A100-SXM4-40GB, PyTorch 2.9.1+cu130, seed 42 |

Encoder microbatches first produce latents without activation graphs. The full statistical batch differentiates both JEPA branches, the heads, and the geometry losses once. The encoder replays the same inputs and applies the cached latent gradients before one optimizer update. The full 128-trajectory A100 smoke verified bitwise replay. CPU checkpoint and replay tests reproduced both encoder gradients and the resumed optimizer state. The model retains full-batch covariance with a microbatch of four. [Gradient caching and checkpointing](../physics_jepa/v1/training.py)

## Preliminary anchor validation

The anchor-only experiment probes fixed physical measurements directly, using all 12,950 train and 1,776 validation contexts. Both probes standardize features and labels using the training split. Model settings are selected by mean validation MSE. This experiment measures which observable groups carry information about the parameters before fitting a JEPA. [Anchor validation log](../../../logs/v1-anchor-validation.json)

| Anchor features | Ridge α | Ridge ζ | Ridge mean | kNN α | kNN ζ | kNN mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All 12 physics anchors | 0.01945 | 0.20255 | 0.11100 | 0.01440 | 0.13275 | 0.07357 |
| Activity | 0.09028 | 0.47847 | 0.28438 | 0.03158 | 0.29439 | 0.16299 |
| Alignment | 0.54271 | 0.28352 | 0.41311 | 0.34306 | 0.09154 | 0.21730 |
| Cross-field coupling | 0.13820 | 0.69187 | 0.41504 | 0.05060 | 0.34561 | 0.19810 |
| Temporal dynamics | 0.16244 | 0.44668 | 0.30456 | 0.08529 | 0.36481 | 0.22505 |
| Original 143-feature bank | Pending source | | | | | |

The complete bank gave the lowest α MSE with both probes. Alignment alone gave the lowest ζ kNN MSE at 0.09154, compared with 0.13275 for the full bank. The combined selection score was 0.09229 for the 12 physical features and 0.02885 for the learned latent. This compares the information accessible to the probes from two feature sets on validation.

The training standard deviations supported all 12 targets. Alignment–vorticity covariance had the largest observed tail. Its median was −0.0156, its 99th percentile was 0.1593, and its maximum was 0.7346, about 16.1 training standard deviations above its median. Median local order was 0.9560 and the 99th percentile was 0.9901. Training used the original measurements and an identity transform before standardization.

## Frozen representation results

Stage 2 uses unshifted context clips and the frozen encoder, including both pooling branches and the fusion MLP. Ridge and uniform Euclidean kNN standardize both features and labels using the train split. The course scorer searches Ridge penalties `{0.001, 0.01, 0.1, 1, 10, 100}` and neighbor counts `{5, 10, 20, 50}`, selecting each by mean validation MSE. The checkpoint-selection criterion averages the two probe means and takes the earliest checkpoint if scores tie. Development accesses train and validation. Final export adds the 1,924 held-out contexts after checkpoint selection. [Evaluation code](../physics_jepa/v1/evaluation.py) · [Course scorer](../instructions/score.py)

### Validation over training

Each triple below gives α MSE, ζ MSE, and their mean. The shift column gives squared latent difference per coordinate between clean and cyclically shifted versions of the same 32 validation clips. [Run artifacts](../../../checkpoints/active_matter_v1/revised-v1-one-shift-30epochs-seed42)

| Update | Ridge α / ζ / mean | λ | kNN α / ζ / mean | k | Selection MSE | Shift MSE |
| ---: | --- | ---: | --- | ---: | ---: | ---: |
| 500 | 0.01513 / 0.19696 / 0.10605 | 10 | 0.01227 / 0.17727 / 0.09477 | 10 | 0.10041 | 1.76e-05 |
| 1000 | 0.00911 / 0.13821 / 0.07366 | 1 | 0.00470 / 0.08861 / 0.04666 | 10 | 0.06016 | 5.55e-05 |
| 1500 | 0.00953 / 0.08157 / 0.04555 | 0.1 | 0.00674 / 0.06547 / 0.03610 | 20 | 0.04083 | 4.85e-05 |
| 2000 | 0.00828 / 0.06273 / 0.03550 | 1 | 0.00697 / 0.06181 / 0.03439 | 20 | 0.03495 | 7.52e-05 |
| 2500 | 0.00544 / 0.05894 / 0.03219 | 1 | 0.00501 / 0.05500 / 0.03001 | 20 | 0.03110 | 7.77e-05 |
| 3000 | 0.00449 / 0.05511 / 0.02980 | 1 | 0.00438 / 0.05152 / 0.02795 | 20 | 0.02887 | 7.16e-05 |
| 3036 | 0.00439 / 0.05533 / 0.02986 | 1 | 0.00437 / 0.05130 / 0.02783 | 20 | 0.02885 | 7.14e-05 |

The selection MSE fell **71.3%** from update 500 to the selected update 3,036. The last two checkpoints scored 0.028873 and 0.028848. That gap of roughly `2.50e-5` was small relative to variation across validation trajectories. The final improvement came from kNN while Ridge's mean rose slightly. The final shift sensitivity of `7.14e-5` corresponds to an RMS change of about 0.00845 per latent coordinate on the 32 sampled clips.

### Official held-out test

The unchanged scorer selected Ridge `λ = 1` and kNN `k = 20` on validation before scoring test. MSE is in squared training-label standard deviations and rounded as printed by the course scorer. [Official scorer output](../../../checkpoints/active_matter_v1/revised-v1-one-shift-30epochs-seed42/stage2-test.txt)

| Probe | α MSE | ζ MSE | Mean MSE |
| --- | ---: | ---: | ---: |
| Ridge | 0.0101 | 0.0406 | **0.0254** |
| kNN | 0.0116 | 0.0291 | **0.0204** |

```text
receipt team.npz  file fa84ffe808ef  score.py da90da7af110  F 4  d 64  linear 0.0254  kNN 0.0204
```

## Representation geometry and training behavior

![Four panels showing validation probe error, training participation ratio, training coordinate standard deviation, and validation MSE for early and later clip starts.](v1_experiment_diagnostics.png)

The training curves summarize the distinct 128-trajectory context and h=4 batches. Shading gives the minimum and maximum coordinate standard deviation within each branch. The final embedding diagnostics below use every archived context from each split, with unshifted inputs and sample covariance computed in float64. Centered RankMe exponentiates the entropy of normalized singular values. The correlation participation ratio emphasizes dominant correlated directions. The sample-dependent energy fraction divides centered squared energy by total uncentered squared energy. [Computed diagnostics](../../../logs/v1-report-seed42-metrics.json)

| Frozen latent diagnostic | Train | Validation |
| --- | ---: | ---: |
| Windows | 12,950 | 1,776 |
| Coordinate std, min / median / max | 0.994 / 1.004 / 1.020 | 0.847 / 1.012 / 1.165 |
| Coordinates with std below 0.001 | 0 / 64 | 0 / 64 |
| Centered RankMe | 19.83 | 17.27 |
| Correlation participation ratio | 8.48 | 6.99 |
| Largest covariance eigenvalue share | 14.8% | 24.7% |
| Mean absolute off-diagonal correlation | 0.262 | 0.297 |
| Sample-dependent energy fraction | 93.6% | 91.9% |

| Training update | Median std, context / h4 | Participation ratio, context / h4 | Centered RankMe, context / h4 |
| ---: | --- | --- | --- |
| 1 | 0.019 / 0.018 | 2.64 / 2.57 | 16.92 / 17.20 |
| 25 | 0.183 / 0.164 | 3.75 / 3.54 | 14.05 / 13.15 |
| 500 | 1.022 / 1.008 | 6.21 / 5.81 | 14.87 / 13.81 |
| 1000 | 1.001 / 0.977 | 7.41 / 6.98 | 16.28 / 15.45 |
| 1500 | 0.988 / 0.963 | 7.77 / 7.09 | 17.66 / 16.17 |
| 2000 | 1.007 / 0.984 | 8.51 / 7.79 | 18.53 / 16.81 |
| 2500 | 1.003 / 0.990 | 8.36 / 7.76 | 18.36 / 16.87 |
| 3000 | 1.009 / 0.994 | 8.33 / 7.70 | 18.20 / 16.57 |
| 3025 | 1.012 / 0.994 | 8.71 / 7.87 | 18.93 / 17.03 |

Coordinate scale was close to its target by update 500. The leading covariance eigenvalue accounted for about 67–69% of early training variance and about 15–16% at the last geometry snapshot, update 3,025. The context and immediate-target sample-dependent energy fractions at that snapshot were 93.8% and 93.3%. Geometry logs retain per-coordinate values, spectra, and covariance and correlation heatmaps. On full validation, the leading direction carried a larger share than on train, and participation was about seven effective directions. The diversity term sets a soft target of eight on training batches, so its threshold and the full-split validation measurement describe different samples.

### Prediction and reconstruction

The table gives medians across the first and last 100 optimizer updates. Observation errors use standardized anchors. Per-horizon entries are calculated over the examples that had that horizon. Each median is computed separately.

| Training metric | First 100 updates | Last 100 updates |
| --- | ---: | ---: |
| Total loss | 0.40997 | 0.01438 |
| JEPA loss | 0.04716 | 0.00400 |
| JEPA h=4 | 0.03012 | 0.00271 |
| JEPA h=8 | 0.05076 | 0.00473 |
| JEPA h=16 | 0.09913 | 0.00934 |
| Combined observation loss | 0.90114 | 0.03806 |
| Present anchor MSE | 0.49523 | 0.01516 |
| Future anchor MSE | 0.74647 | 0.04579 |
| Future anchor h=4 | 0.68442 | 0.03759 |
| Future anchor h=8 | 0.83149 | 0.05453 |
| Future anchor h=16 | 0.88342 | 0.06644 |
| Scale penalty | 0.05320 | 0.00076 |
| Diversity penalty | 0.65550 | 0.00089 |
| Gradient norm before clipping | 3.68841 | 0.15486 |

At the end, h=16 had **3.45×** the immediate JEPA error and **1.77×** the immediate anchor error. The late future anchor MSE was highest for global nematic order (**0.17748**), velocity energy (**0.08949**), and alignment–vorticity covariance (**0.07647**). The trained latent predicts short-horizon observables more accurately than the sampled longer-horizon observables in this run.

### Semantic and geometry gradients

The diagnostic differentiates the weighted semantic and geometry terms with respect to the batch of final latents. The cosine measures their directional agreement. Gradient clipping uses the global parameter norm. The training loop applies no gradient surgery. [Training source](../physics_jepa/v1/training.py)

| Diagnostic window | Recorded steps | Median semantic norm | Median geometry norm | Median geometry / semantic norm | Median cosine | Negative cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First 500 updates | 21 | 0.00506 | 0.00163 | 0.313 | −0.0213 | 61.9% |
| Last 500 updates | 20 | 0.00182 | 0.00049 | 0.265 | −0.0116 | 90.0% |

Semantic gradients had a larger typical norm. Late cosines were usually negative and close to zero, consistent with weak directional opposition. The global parameter gradient exceeded the clipping threshold on **33.1%** of updates, including all of the first 100 and zero of the last 100. All 3,036 logged update records were present and finite. [Training metrics](../../../checkpoints/active_matter_v1/revised-v1-one-shift-30epochs-seed42/training.jsonl)

## Validation error by clip start

Refitting the selected probes on the archived training features reproduces the validation MSEs. For starts 0–4, there are 120 windows, or **6.76%** of validation. Those windows account for **46.1%** of Ridge α squared error and **54.3%** of kNN α squared error.

| Context start | Windows | Ridge α MSE | Ridge ζ MSE | kNN α MSE | kNN ζ MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–4 | 120 | 0.02996 | 0.10379 | 0.03508 | 0.08907 |
| 5–73 | 1,656 | 0.00254 | 0.05182 | 0.00214 | 0.04856 |

The first five starts were the hardest α cases in aggregate. ζ remained the larger error component across both start groups. In the 19–37 start range, kNN ζ MSE was 0.02381. It rose to 0.07821 at starts 56–73, suggesting persistent ambiguity among some alignment regimes. The high median local order motivates saturation as a hypothesis for some of the late ζ error.

The validation windows overlap. A percentile bootstrap with **10,000 draws of 24 whole trajectories**, with seed 42, gave conditional 95% intervals of **[0.02114, 0.03957]** for Ridge mean MSE, **[0.01540, 0.04586]** for kNN mean MSE, and **[0.01912, 0.04152]** for their average. The bootstrap holds the selected checkpoint and fitted probes fixed while resampling validation trajectories. [Per-trajectory analysis](../../../logs/v1-report-seed42-metrics.json)

## Runtime and engineering checks

A resized-frame cache stores each train and validation frame once in FP32. It occupies **33.14 GiB** and was staged into node-local RAM. The verification replay found bitwise parity with the HDF5 path on 60 official evaluation rows and 372 training clips, spanning context, h=4, h=8, and h=16. The change preserves the sample IDs, labels, and pixel tensors. [Cache validation](../../../logs/v1-frame-cache-parity.log) · [Cache builder](../physics_jepa/v1/frame_cache.py)

| Phase | Slurm job | Allocated time | Evidence |
| --- | ---: | ---: | --- |
| Full-batch BF16 replay smoke with two views | 56377 | 00:01:51 | One 128-trajectory optimizer update with 748 encoded views and bitwise replay |
| Initial two-view training | 56385 | 00:06:47 | Stopped after update 9 before the first validation |
| One-view training before RAM staging | 56390 | 00:17:01 | Checkpoint saved at update 36 |
| One-view continuation with RAM cache | 56406 | 13:06:54 | Resumed update 36 and completed update 3,036 |
| Completion audit | 56411 | 00:00:18 on CPU | Verified the checkpoint, all seven validation reports, and selection |
| Frozen Stage 2 export | 58662 | 00:06:54 | Wrote all 16,650 64-dimensional embeddings |

The measured one-view run used **13:23:55 of A100 allocation** across its two training jobs, including validation and staging. The logged update timers total 12.66 hours. The loader produced **1,144,904 clips before encoder replay**, including **367,688 longer-horizon clips**. A longer target was present for **94.6%** of sampled contexts.

| Median update timing | HDF5, updates 2–36 | RAM cache, updates 38–3,036 |
| --- | ---: | ---: |
| Update time | 26.08 s | 14.90 s |
| Time waiting for data | 11.59 s | 0.87 s |
| Encoded clips per second, including replay time | 14.46 | 25.31 |
| Distinct trajectories per second | 4.91 | 8.59 |

The RAM cache reduced median update time by **42.9%**. Staging took 184 seconds for the continuation. Peak PyTorch CUDA allocation across measured training updates was **1,007.2 MiB**, with **1,624 MiB** reserved. The two-view smoke update with replay verification took 45.59 seconds, including 12.73 seconds of data wait, and reached 939.6 MiB allocated. A CPU replay test exposed a small floating-point difference when attention chose kernels automatically. Pinning the math kernel made replay bitwise identical. The cache integration suite finished with 72 passing tests. [A100 smoke log](../../../logs/DL_Final-v1-56377.log) · [Continuation log](../../../logs/DL_Final-v1-56406.log) · [Cache integration tests](../../../logs/v1-frame-cache-tests.log)

## Interpretation and limitations

**Scale recovered quickly.** Every exported coordinate varied on validation, and most uncentered energy came from differences between samples. The representation still had correlated directions. The correlation participation ratio and eigenvalue spectrum show retained redundancy separately from scale.

**Early parameter recovery was weaker.** The first few saved starts contributed disproportionately to α error. This is consistent with information becoming easier to extract as the flow develops. The two probes still report larger errors for ζ across the start groups, and the h=16 forecast errors remain higher than the immediate-horizon errors.

**Probe success is specific to the evaluated task.** The anchors and probes measure compact observables and parameter recovery. The results speak directly to those quantities and aggregate latent geometry. Full-field forecast quality and transfer to other simulation regimes require separate evidence. Each split contains overlapping windows, and the experiment reports one training seed.

The matched experiments compare objectives on the same encoder, predictor, and training budget. V1's observation and geometry terms vary together across this comparison. Estimating their individual contributions and across-seed variation requires additional controlled runs.

## Baseline comparison

### Matched training protocol

The matched V1-architecture comparison holds the CNN–Transformer, hybrid pooling, predictor, data, normalization, one shifted view, horizons, 128-trajectory statistical batch, optimizer, schedule, and 3,036 updates fixed at seed 42. The baselines train from scratch with the observation heads and V1 geometry terms disabled. Prediction-only uses the same weighted JEPA loss. VICReg and SIGReg add their respective regularizers on the context and immediate-target latent batches. The course-relative VICReg weights are 20 for variance and 1 for covariance at a JEPA coefficient of 1. SIGReg uses weight 0.5 and 1,024 slices. Each method uses a single preset and the same validation-based checkpoint selection rule. [Matched training preset](../configs/v1/matched-baseline-30epochs.yaml) · [Implementation guide](revised_v1.md#course-baselines-on-the-v1-architecture)

All four runs completed the same budget and seven validation checkpoints. The matched VICReg, SIGReg, and prediction-only jobs used 13:03:29, 12:22:41, and 13:12:48 of A100 allocation, respectively. Slurm job 58697 exported the baselines' frozen embeddings and scored all four methods after the training jobs finished. [VICReg log](../../../logs/DL_Final-v1-58695.log) · [SIGReg log](../../../logs/DL_Final-v1-58696.log) · [Prediction-only log](../../../logs/DL_Final-v1-58694.log) · [Scoring job](../../../logs/DL_Final-v1-matched-test-58697.log)

### Checkpoint selection and held-out test

Each validation score averages Ridge and kNN MSE. SIGReg had the lowest score at update 500. V1 led from update 1,000 onward. The best prediction-only checkpoint was already at update 500, and its score worsened from 0.70608 there to 0.77152 at the final update.

| Update | V1 | SIGReg | VICReg | Prediction only |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 0.10041 | 0.09459 | 0.29604 | 0.70608 |
| 1000 | 0.06016 | 0.07035 | 0.22828 | 0.75305 |
| 1500 | 0.04083 | 0.06588 | 0.19839 | 0.72959 |
| 2000 | 0.03495 | 0.05273 | 0.17728 | 0.75867 |
| 2500 | 0.03110 | 0.04584 | 0.15860 | 0.76343 |
| 3000 | 0.02887 | 0.04859 | 0.15170 | 0.75406 |
| 3036 | 0.02885 | 0.04743 | 0.15081 | 0.77152 |

The official held-out results below use the checkpoint selected separately for each method on validation. All rows use the same 1,924 test windows and unmodified course scorer. [Official matched test output and receipts](../../../logs/v1-matched-baselines-official-test-seed42.txt)

| Method | Selected update | Ridge α / ζ / mean | λ | kNN α / ζ / mean | k |
| --- | ---: | --- | ---: | --- | ---: |
| V1 | 3,036 | 0.0101 / 0.0406 / 0.0254 | 1 | 0.0116 / 0.0291 / 0.0204 | 20 |
| SIGReg | 2,500 | 0.0732 / 0.0425 / 0.0578 | 0.001 | 0.0602 / 0.0595 / 0.0599 | 20 |
| VICReg | 3,036 | 0.1158 / 0.2696 / 0.1927 | 100 | 0.0841 / 0.1801 / 0.1321 | 20 |
| Prediction only | 500 | 0.5243 / 0.9409 / 0.7326 | 100 | 0.5479 / 0.9767 / 0.7623 | 50 |

V1 lowered mean test MSE relative to the strongest matched baseline, SIGReg, by **56.1% for Ridge** and **65.9% for kNN**. The Ridge gain came predominantly from α. Its MSE fell from **0.0732 to 0.0101**, accounting for about **97%** of the summed α and ζ Ridge error reduction. Ridge ζ differed by **0.0019**. kNN error fell for both parameters, from 0.0602 to 0.0116 for α and from 0.0595 to 0.0291 for ζ.

The paired validation bootstrap used 10,000 resamples of the same 24 whole validation trajectories with seed 42. Each difference is baseline minus V1, so a positive value favors V1. The intervals condition on the selected encoders and fitted probes.

| Baseline | Difference in validation selection MSE | 95% paired interval |
| --- | ---: | --- |
| SIGReg | 0.01699 | [-0.00044, 0.03497] |
| VICReg | 0.12197 | [0.08474, 0.16383] |
| Prediction only | 0.67723 | [0.51085, 0.85233] |

The combined validation interval for SIGReg includes zero. The Ridge-only interval was [0.00332, 0.03658] and the kNN-only interval was [−0.00703, 0.03532]. The held-out scores give the observed ranking on the official test split. The intervals characterize variation across validation trajectories within this seed. [Matched analysis data](../../../logs/v1-matched-baseline-analysis-seed42.json)

### Collapse and redundancy on the matched architecture

![Matched comparison of validation selection MSE, the context and immediate-target latent scale trajectories, and the correlation participation ratios of the selected validation latents.](v1_matched_baseline_diagnostics.png)

The geometry table uses each selected encoder's raw, unshifted embeddings on the same 1,776 validation contexts. Sample standard deviation measures coordinate scale. Centered RankMe uses the entropy of normalized singular values. Correlation participation ratio uses the sample covariance divided by the product of coordinate standard deviations, with zero-variance rows and columns set to zero. Centered energy share measures the fraction of total embedding energy that varies across samples. [Matched geometry data](../../../logs/v1-matched-baseline-analysis-seed42.json)

| Method | Coordinate std, min / median / max | Coords below 0.001 | Centered RankMe | Correlation PR | Top eigenvalue share | Centered energy share |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| V1 | 0.8473 / 1.012 / 1.165 | 0 / 64 | 17.27 | 6.99 | 24.7% | 91.9% |
| SIGReg | 0.6702 / 1.048 / 1.532 | 0 / 64 | 19.29 | 10.05 | 19.9% | 97.8% |
| VICReg | 0.8883 / 1.014 / 1.245 | 0 / 64 | 52.64 | 30.68 | 6.7% | 90.0% |
| Prediction only | 0.0001854 / 0.001451 / 0.004074 | 5 / 64 | 52.69 | 33.36 | 10.6% | 0.000802% |

**V1, SIGReg, and VICReg maintained similar median coordinate scale.** Their median standard deviations were between 1.012 and 1.048, and every coordinate cleared the low-variance threshold. VICReg distributed variation across the most effective directions among the three regularized models. Its correlation participation ratio was **30.68**, with **6.7%** of variance in its largest covariance direction. V1 had participation ratio **6.99**, with **24.7%** in its largest direction, and achieved the lowest parameter-recovery errors. Latent diversity and parameter recovery ranked the objectives differently.

**Prediction-only lost scale despite a high normalized rank.** Its selected checkpoint had a median coordinate standard deviation of **0.00145** and centered energy share of only **0.000802%**. Its correlation participation ratio of 33.36 describes the relative spread of the small residual variations after normalizing coordinates. The low standard deviation and centered energy show how little variation remained at the exported scale.

The last training snapshot at update **3,025** gives a common-time comparison of the context and h=4 branches across 128 trajectories. Each paired entry shows context / h4. The encoder checkpoints in the validation table were chosen at different updates.

| Method | Median coordinate std | Coords below 0.001 | Correlation PR |
| --- | --- | --- | --- |
| V1 | 1.0121 / 0.99351 | 0 / 0 | 8.71 / 7.87 |
| SIGReg | 1.0066 / 1.0086 | 0 / 0 | 15.35 / 15.52 |
| VICReg | 1.0314 / 1.0394 | 0 / 0 | 48.54 / 47.62 |
| Prediction only | 0.00084552 / 0.0008319 | 40 / 38 | 19.12 / 18.90 |

Prediction-only first showed at least half of the coordinates below 0.001 in both branches at the **1,825** snapshot. At update 3,025 it had **40 low-variance context coordinates** and **38 immediate-target coordinates**. Its last-100-update median JEPA MSE was **2.54e-6**, compared with **0.00400** for V1. The low prediction-only loss therefore coexisted with severe shrinkage of its prediction targets.

### Original course architecture

The original course runs use a convolutional encoder, Gaussian input noise, and 1,530 updates across 30 epochs. VICReg and SIGReg regularize dense features during training. The downstream representation is a 128-dimensional spatial average. Their test scores below come from the same official scorer. Geometry uses the same validation sample IDs and raw exported embeddings. [Original course run audit](baseline_collapse_report_seed42.md) · [Original test results and receipts](../../../logs/v1-baseline-official-test-seed42.txt)

| Original course method | Ridge test α / ζ / mean | kNN test α / ζ / mean | Median validation std | Coords below 0.001 | Centered RankMe | Correlation PR |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| VICReg | 0.1405 / 0.4403 / 0.2904 | 0.1856 / 0.6049 / 0.3952 | 0.0255 | 0 / 128 | 35.06 | 2.94 |
| SIGReg | 0.2076 / 0.5598 / 0.3837 | 0.2893 / 0.6849 / 0.4871 | 1.403e-06 | 128 / 128 | 55.03 | 6.56 |
| Prediction only | 0.2056 / 0.6966 / 0.4511 | 0.2150 / 0.6686 / 0.4418 | 1.093e-06 | 128 / 128 | 70.94 | 13.88 |

The original SIGReg and prediction-only runs had all 128 pooled coordinates below the low-variance threshold. On the matched V1 architecture, SIGReg maintained near-unit scale and became the strongest course-regularizer baseline by both test probe means. Architecture, regularization placement, augmentation, and update budget all differ between the two SIGReg runs.

## Reproduction and artifacts

Run the following from the repository root on Cloud Bursting. The implementation guide also gives the one-time frame-cache preparation and the preliminary anchor-validation command. Use a fresh output directory to reproduce training from scratch. An existing run directory resumes from its latest checkpoint. [Implementation guide](revised_v1.md#resized-frame-cache)

```bash
workspace="/scratch/$USER/fall26"
run="$workspace/checkpoints/active_matter_v1/reproduce-v1-one-shift-30epochs-seed42"

V1_FRAME_CACHE="$workspace/data/v1_resized_frames" \
  bash scripts/active_matter/submit_v1.sh train --variant one-shift-30epochs --seed 42 \
  --output "$run"

# After training and final validation finish
V1_FRAME_CACHE="$workspace/data/v1_resized_frames" DL_FINAL_SLURM_TIME=00:20:00 \
  bash scripts/active_matter/submit_v1.sh final --checkpoint "$run/best-encoder.pth" \
  --output "$run/team.npz"

# After the embedding export finishes
source scripts/env_setup.sh
python instructions/score.py --test --data "$workspace/data/the_well/active_matter" "$run/team.npz"
```

The export job writes a new archive once.

| Artifact | Purpose |
| --- | --- |
| [Resolved run metadata](../../../checkpoints/active_matter_v1/revised-v1-one-shift-30epochs-seed42/run.json) | Configuration, normalization, parameter count, dataset manifest, and source hashes |
| [Selected encoder](../../../checkpoints/active_matter_v1/revised-v1-one-shift-30epochs-seed42/best-encoder.pth) | Frozen encoder at update 3,036 |
| [Latest training checkpoint](../../../checkpoints/active_matter_v1/revised-v1-one-shift-30epochs-seed42/latest.pth) | Model, optimizer, scheduler, RNGs, sampler cursor, and checkpoint-selection state |
| [Training geometry arrays and maps](../../../checkpoints/active_matter_v1/revised-v1-one-shift-30epochs-seed42/geometry) | Coordinate standard deviations, complete covariance eigenspectra, and heatmaps |
| [Official submission archive](../../../checkpoints/active_matter_v1/revised-v1-one-shift-30epochs-seed42/team.npz) | `X`, `y`, and IDs for every split, plus scalar `num_frames=4` |
| [Official test receipt](../../../checkpoints/active_matter_v1/revised-v1-one-shift-30epochs-seed42/stage2-test.txt) | Held-out scores and scorer fingerprint |
| [W&B run](https://forge.coreweave.com/wandb/colinzhao-new-york-university/active-matter-v1/runs/525a2e3b2590) | Metrics and covariance and correlation heatmaps |
| [Anchor validation distributions](../../../logs/v1-anchor-validation.json) | Training and validation quantiles and fixed-statistic probe scores |
| [Report analysis metrics](../../../logs/v1-report-seed42-metrics.json) | Full-precision tables, artifact hashes, geometry, and per-trajectory statistics |
| [Matched test output](../../../logs/v1-matched-baselines-official-test-seed42.txt) | Official scores and four receipts for the matched comparison |
| [Baseline analysis metrics](../../../logs/v1-matched-baseline-analysis-seed42.json) | Matched checkpoint scores, matched and original collapse diagnostics, and paired validation bootstrap |

## Appendix A Channel normalization

The values are fitted means and scales in stored channel order before applying the encoder's affine standardization.

| Channel | Mean | Scale |
| --- | ---: | ---: |
| Concentration | 1 | 0.00264808 |
| Velocity x | -1.69588e-08 | 0.582455 |
| Velocity y | -7.23867e-08 | 0.570818 |
| D xx | 0.502096 | 0.321422 |
| D xy | -0.00645011 | 0.332904 |
| D yx | -0.00645011 | 0.332904 |
| D yy | 0.497904 | 0.321469 |
| E xx | 1.01342e-09 | 0.407904 |
| E xy | -3.76783e-07 | 0.434045 |
| E yx | -3.76783e-07 | 0.434045 |
| E yy | -1.01342e-09 | 0.407904 |

## Appendix B Anchor distributions and errors

Raw anchor values are in their physical or derived units. Each distribution triple gives the 1st, 50th, and 99th percentiles. The temporal differences use saved simulation time units.

| Anchor | Train p1 / p50 / p99 | Train std | Validation p1 / p50 / p99 |
| --- | --- | ---: | --- |
| q1 Velocity energy | 0.0001076 / 0.4223 / 3.333 | 0.7097 | 0.001485 / 0.4134 / 2.244 |
| q2 Vorticity energy | 0.001018 / 1.232 / 3.471 | 1.128 | 0.007459 / 1.204 / 3.46 |
| q3 Low-frequency power fraction | 0.01044 / 0.917 / 0.9962 | 0.1699 | 0.1231 / 0.916 / 0.9967 |
| q4 Local order | 0.02048 / 0.956 / 0.9901 | 0.1791 | 0.04621 / 0.9587 / 0.9893 |
| q5 Global order | 0.0004944 / 0.0831 / 0.488 | 0.09931 | 0.001247 / 0.08421 / 0.4894 |
| q6 Orientation gradient energy | 0.003418 / 5.104 / 14.64 | 3.623 | 0.008555 / 5.406 / 14.15 |
| q7 Mean orientation–strain contraction | 0.0003634 / 0.4268 / 0.7447 | 0.2095 | 0.002447 / 0.421 / 0.7417 |
| q8 RMS orientation–strain contraction | 0.0005709 / 0.4783 / 0.8191 | 0.2303 | 0.003753 / 0.4718 / 0.8173 |
| q9 Alignment–vorticity covariance | -0.08481 / -0.01563 / 0.1592 | 0.04648 | -0.07975 / -0.01381 / 0.1463 |
| q10 Velocity change magnitude | 0.009963 / 0.6234 / 2.669 | 0.7061 | 0.05106 / 0.6437 / 1.873 |
| q11 Orientation change magnitude | 0.01386 / 1.072 / 2.086 | 0.5552 | 0.0516 / 1.014 / 2.127 |
| q12 Alignment growth rate | -0.02513 / 0.0001226 / 1.102 | 0.1734 | -0.02171 / 1.331e-05 / 1.122 |

Reconstruction values are median standardized MSEs across the last 100 training updates. Future MSE weights each example by its available horizons. The h=4, 8, and 16 columns summarize their corresponding examples separately.

| Anchor | Present | Future | h=4 | h=8 | h=16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| q1 Velocity energy | 0.02198 | 0.08949 | 0.06506 | 0.09574 | 0.11729 |
| q2 Vorticity energy | 0.00201 | 0.00462 | 0.00361 | 0.00500 | 0.00852 |
| q3 Low-frequency power fraction | 0.01172 | 0.04274 | 0.03148 | 0.05246 | 0.06119 |
| q4 Local order | 0.00362 | 0.01171 | 0.00704 | 0.01628 | 0.01954 |
| q5 Global order | 0.03936 | 0.17748 | 0.13983 | 0.22850 | 0.28844 |
| q6 Orientation gradient energy | 0.00903 | 0.01929 | 0.01258 | 0.02572 | 0.04023 |
| q7 Mean orientation–strain contraction | 0.00394 | 0.00868 | 0.00727 | 0.00936 | 0.01250 |
| q8 RMS orientation–strain contraction | 0.00275 | 0.00670 | 0.00540 | 0.00658 | 0.01079 |
| q9 Alignment–vorticity covariance | 0.03987 | 0.07647 | 0.07367 | 0.07906 | 0.06815 |
| q10 Velocity change magnitude | 0.01775 | 0.03835 | 0.03222 | 0.04593 | 0.05345 |
| q11 Orientation change magnitude | 0.01910 | 0.03888 | 0.03361 | 0.04640 | 0.05545 |
| q12 Alignment growth rate | 0.00691 | 0.01455 | 0.01425 | 0.01362 | 0.00626 |

| Category | Present | Future | h=4 | h=8 | h=16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Activity | 0.01198 | 0.04536 | 0.03373 | 0.05496 | 0.06947 |
| Alignment | 0.01748 | 0.06954 | 0.05252 | 0.09109 | 0.12014 |
| Cross-field coupling | 0.01575 | 0.03105 | 0.02888 | 0.03285 | 0.03188 |
| Temporal dynamics | 0.01457 | 0.03087 | 0.02711 | 0.03605 | 0.04070 |
