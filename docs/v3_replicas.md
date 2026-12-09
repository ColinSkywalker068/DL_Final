# V3 replica relation

**In one paragraph.** V2.1 learns what stays constant within one simulation, and that includes each simulation's initial-condition fingerprint (`docs/v2.2_diagnosis.md`). V3 keeps the V2.1 criterion but teaches the model to compare *different* simulations that look alike. Every 250 updates, the model embeds all 175 train simulations with its current weights. For each simulation it picks the 3 other simulations whose late-window embeddings are closest: its guesses for siblings with the same (α, ζ), made without labels. A clip of simulation i at frame t is then paired with a clip of one of those look-alikes at the same frame t, and the relational reward credits what the two share. Physics shared by true siblings is rewarded; a fingerprint belongs to one simulation, earns nothing across the edge, and is shrunk by the variance cost. In the `replace` variant the same-simulation trajectory reward is ramped out. As fingerprints shrink, the look-alikes become purer. It is one model, trained once from scratch, and anti-collapse still comes from our relational criterion.

V2.1's positive-pair graph has a separate component for each trajectory. Run-constant directions can earn high reward even when they encode initial conditions. V3 adds edges between trajectories. A direction that stays consistent across mined neighbors earns replica reward, while a run-specific fingerprint loses that reward when it differs across an edge. [V2.1 proposal](v2.1_proposal.md#5-what-the-criterion-converges-to)

## Online mining

V3 trains a single JEPA from scratch in one run. After every 250 completed updates, the current encoder produces unaugmented embeddings of the packed train windows in evaluation mode with gradients disabled. When the packed validation pass runs at the same update, V3 reuses its train encodings. At other refreshes the encoder reads the train windows in a dedicated pass. The mining function receives only train trajectory indices, window starts, and embeddings.

Rank 0 standardizes the coordinates using all train embeddings from that refresh, then averages the standardized embeddings with start ≥ 20 for each trajectory. It keeps the three closest other runs by cosine similarity, or all available other runs for a smaller pack. Set `sampling.replica_mining.mutual=true` to retain reciprocal neighbors. For any trajectory without a reciprocal neighbor, `sampling.replica_mining.fallback=top1` (the default) keeps the original top neighbor and `fallback=own` leaves the partner list empty. The control uses the same number of partners per run and draws distinct other runs uniformly using the run seed plus the refresh update.

About half of the embedding variation in our diagnostics occurs over time within trajectories. That variation can obscure between-trajectory differences when comparing trajectory means. The optional `sampling.replica_mining.descriptor=lda` fits a Fisher projection on the same standardized late windows by whitening pooled within-trajectory covariance and keeping the directions with the most between-trajectory variation. The fit uses trajectory IDs and embeddings, with no α or ζ labels. The default descriptor is `mean`. The LDA projection defaults to eight directions and `sampling.replica_mining.lda_dims` can set a positive dimension up to the encoder latent size.

Rank 0 broadcasts the table to the other ranks, records the table and update in the checkpoint, and exports `replicas/partners_u{update}.json` with opaque train trajectory IDs. Every refresh logs the descriptor, current weights, trajectory and directed pair counts, and coverage (the fraction of trajectories with at least one partner). It also logs the mean fraction of partners retained from the previous table, averaged over trajectories with empty current lists contributing zero. Resuming restores the table from the checkpoint.

## Sampling and weights

V3 uses five clip blocks until a table exists and the run reaches `sampling.replica_mining.start`. It then appends a sixth block `r` in anchor order. Each anchor draws one listed partner uniformly and uses the anchor start `t`. Optional `sampling.replica_jitter=J` adds an integer offset from `[-J, J]` to that start and clips it to the valid four-frame range. With an empty list, `r` uses the anchor trajectory at the other context start `s` (block `c`). Every replica has its own shift and optional D4 element. The replica draws follow all five-block draws.

The objective pools covariance over the active clip blocks. The replica relation adds $w_X S_X$ to the reward, where $S_X=\operatorname{tr}\widehat{\operatorname{Cov}}(a,r)$ uses separate batch means. The JEPA prediction pairs are `(a, y)` and `(c, yp)`. The training log includes the trace as `replica` and the number of active blocks as `clip_blocks`.

Weights follow `[w_V, w_P, w_F, w_X]`. With the supplied D4 overlays, they start at `[1/3, 1/3, 1/3, 0]` and interpolate linearly from update 500 to update 1000. Update numbers for the schedule count optimizer steps already completed.

| Variant | Final weights | Partners |
|---|---|---|
| `full-d4-v3replace` | `[1/3, 0, 1/3, 1/3]` | Nearest runs |
| `full-d4-v3add` | `[1/4, 1/4, 1/4, 1/4]` | Nearest runs |
| `full-d4-v3control` | `[1/3, 0, 1/3, 1/3]` | Uniform random other runs |
| `full-d4-v3strict` | `[1/3, 0, 1/3, 1/3]` | Mutual 1-NN, with own-trajectory fallback |
| `full-d4-v3half` | `[2/7, 1/7, 2/7, 2/7]` | Nearest runs |

## Round 2

Round 1's mined neighbors matched α more closely than ζ, and the replace run's ζ ridge error increased. Strict requires mutual 1-NN agreement for a cross-simulation pair and uses a V2.1 within-simulation pair for unmatched trajectories. Half uses partial replacement and keeps the trajectory relation at half the weight of each of the other three relations.

## V3.1 = V3 + observation anchors

Use `--variant full-d4-v3add-obs`, `full-d4-v3strict-obs`, or `full-d4-v3half-obs` to enable the [companion observation loss](v2.4_observations.md). Each preset uses its V3 mining and weight schedule and adds `0.25 × (present + 0.5 × future)` to the JEPA and relational objective. Present supervision covers every encoded block, including `r` at its own trajectory, start, and D4 element. Future supervision uses `a → y` and `c → yp`. Resume restores the observation heads and optimizer state together with the mined partner table.

## Course rules

The submitted method initializes one JEPA from scratch and mines partners from that same model during training. It uses no pretrained weights, teacher, or precomputed partner file. The mining and optimizer paths use the fixed train split and have no access to α or ζ labels. Validation and test windows are reserved for evaluation on the prescribed splits.

## Internal file diagnostic

`sampling.replica_partners` and `scripts/active_matter/mine_replicas.py` support an internal fixed-table diagnostic. File mode is mutually exclusive with online mining. It requires a valid non-self partner list for every train trajectory and checks the file checksum on resume. The diagnostic CLI can report label-based edge purity after it writes the table.

## Component map

What V3 adds on top of V2.3. The V2.1 map is in `docs/v2.1_implementation.md` and the V2.2 additions in `docs/v2.2_diagnosis.md` §0. With neither `sampling.replica_mining` nor `sampling.replica_partners` set, behaviour is bit-identical to V2.3.

| Component | File(s) | Responsible for | Opt-in key / CLI |
| --- | --- | --- | --- |
| Replica partner utilities | `physics_jepa/v2_1/replicas.py` | Hash trajectory IDs, validate fixed tables against the train pack, mine top-k partners from train embeddings, and broadcast online tables. Supports cosine and Euclidean search, reciprocal filtering with `top1` or `own` fallback, and a random control with matched partner counts. | `sampling.replica_partners` or `sampling.replica_mining` |
| Fisher projection for mining | `physics_jepa/v2_1/replicas.py`, `physics_jepa/v2_1/config.py`, `scripts/active_matter/mine_replicas.py` | Project train trajectory means onto directions with high between-trajectory variation relative to within-trajectory variation. | `sampling.replica_mining.descriptor=lda` and optional `lda_dims`; offline `--descriptor lda` and optional `--lda-dims` |
| Offline partner-table diagnostic | `scripts/active_matter/mine_replicas.py` | Read frozen train-window embeddings and IDs from a prior run's `eval/development.npz`. Write a JSON partner table from late-run means by cosine similarity or random control. If labels are available, print purity after writing the table. | `<run-dir> --out <partners.json> --k 3 --min-start 20 --seed 0`; `--shuffle-control` |
| Frozen neighbor diagnostic | `scripts/active_matter/replica_mining.py` | Score (from V2.2) cross-trajectory neighbor purity on frozen train/validation embeddings. Writes JSON and text reports. | `<run-dir> ... --out <dir>` |
| Sixth sampler block | `physics_jepa/v2_1/data.py`, `physics_jepa/v2_1/d4.py` | Append one uniformly drawn listed partner at the anchor start (optionally jittered), or use the anchor trajectory at start `s` when the list is empty. Sample an independent shift and, when enabled, D4 element. | `sampling.replica_partners` or `sampling.replica_mining`, `sampling.replica_jitter` (default 0), `augmentation.group=d4` |
| Replica relation and weights | `physics_jepa/v2_1/objective.py`, `physics_jepa/v2_1/config.py`, `physics_jepa/v2_1/training.py` | Include `r` in the pooled covariance and add the centered anchor–replica cross-covariance trace to the relational reward. JEPA still predicts `(a,y)` and `(c,yp)`. In online mode, weights interpolate linearly from `start` over `ramp` completed updates. | `criterion.weights=[w_V,w_P,w_F,w_X]` with replicas, three weights otherwise; optional online `criterion.weights_end` requires initial weights |
| Online refresh and restart | `physics_jepa/v2_1/run.py`, `physics_jepa/v2_1/evaluation.py`, `physics_jepa/v2_1/config.py`, `physics_jepa/v2_1/training.py` | Encode unaugmented train windows with the current encoder and reuse train embeddings from a coincident validation pass. Mine on rank 0 from standardized late-window trajectory means, broadcast and checkpoint the table, and export it with coverage and pair counts in the refresh log. Activate the sixth block once the table exists and `start` is reached. Fixed-table runs verify the table hash on resume. | `sampling.replica_mining` fields `every`, `k`, `min_start`, `metric`, `mutual`, `fallback`, `start`, `ramp`, `control`. Mutually exclusive with `sampling.replica_partners`. |
| Fixed-table D4 overlay | `configs/v2_1/full-d4-replica.yaml` | Run a fixed-table D4 diagnostic with weights `[⅓, 0, ⅓, ⅓]`. | `--variant full-d4-replica --override sampling.replica_partners=<partners.json>` |
| Online D4 overlays | `configs/v2_1/full-d4-v3add.yaml`, `configs/v2_1/full-d4-v3replace.yaml`, `configs/v2_1/full-d4-v3control.yaml` | Refresh every 250 updates with three cosine neighbors from starts ≥ 20, or random partners for the control. Ramp from `[⅓, ⅓, ⅓, 0]` at update 500 to quarters (add) or `[⅓, 0, ⅓, ⅓]` (replace and control) at update 1000. | `--variant full-d4-v3add`, `full-d4-v3replace`, or `full-d4-v3control` |
| Round 2 D4 overlays | `configs/v2_1/full-d4-v3strict.yaml`, `configs/v2_1/full-d4-v3half.yaml` | Strict uses the replace schedule with mutual cosine 1-NN and own-trajectory fallback. Half uses the replace mining settings and ramps to `[2/7, 1/7, 2/7, 2/7]`. | `--variant full-d4-v3strict` or `full-d4-v3half` |
| Tests | `tests/test_v3_replicas.py`, `tests/test_v2_1_training.py`, `tests/test_v2_2_gap.py`, `tests/test_v2_2_levers.py` | Cover configuration, fixed table validation and label independence, sampling/jitter/D4 prefix, replica loss and ramp, mining and broadcast, exact resume, and reuse of train embeddings. Update legacy variant checks for the new overlays. | — |
| Method notes | `docs/v3_replicas.md` | Document the replica objective, train-only online refresh, schedules, and fixed-table diagnostic. | — |

## First experiments and pre-registered predictions

All runs use D4, seed 42, 2 GPUs and 2100 updates, and are compared against V2.3's full + D4, λ = 1 (0.0453; fingerprint 0.32, purity 0.49, τ₄ 0.63) and SIGReg + D4 (0.0099).

| Run | Variant | λ | Prediction |
|---|---|---|---|
| `v3-replace-l1` | `full-d4-v3replace` | 1 | Fingerprint share 0.32 → ≤ 0.15, purity ≥ 0.6, score < 0.045 (aim ≤ 0.025), τ₄ ≥ 0.5 |
| `v3-replace-l0.3` | `full-d4-v3replace` | 0.3 | Same direction; lower score than λ = 1 if the V2.1 λ trend holds |
| `v3-add-l1` | `full-d4-v3add` | 1 | Smaller fingerprint reduction than replace, because the same-simulation reward stays |
| `v3-control-l1` | `full-d4-v3control` | 1 | No gain over full + D4: random partners share no physics, so the reward should mostly collapse to view + future |

Label-based purity of the mined tables (`replicas/partners_u*.json`) is computed offline for analysis.
