# Replica mining in one training draw

Update 3001 of V6.3 seed 137 is the first training batch using the update-3000 partner table. The query (trajectory 81) was chosen by hand among that batch’s anchors because its embeddings move visibly over time. The figure uses its first draw after the refresh with a start inside the miner’s window range (start ≥ 20). The replay in `data/draws.csv` gives update 3003, start 32, and replica 80 at rank 3.

1. **Encode.** Eligible 64-D windows and trajectory means for the query, replica, and contrasts 55 (orange) and 0 (blue), shown in 2-D PCA for display only. To select the contrasts, sort update 3001’s anchors by temporal variance across eligible z-scored windows and greedily take the first two with descriptor cosines below 0.9 to the query and each other. The ring marks the query’s sampled window.
2. **Fisher projection.** The same windows after 8-D LDA, shown in 2-D PCA for display only. The two views are aligned and the four displayed means have equal RMS radii across views. The two contrast trajectories are among the most time-varying ones, so the visible shrinkage is larger than typical. The between-to-within variance ratios of 25× and 1,858× cover all 175 trajectories.
3. **Find neighbours.** Green points use exact cosines from the saved training table. Grey and contrast dots use re-mined embeddings, which reproduce 174 of 175 saved partner sets. Each radius is exact under the plotted log transform of cosine similarity. Angles are adjusted for display only.
4. **Sample replica.** Native concentration fields at the shared start, before training’s random shifts and D4 transforms. The two 99th percentiles of |c − 1| are within a factor of 1.6, so the figure uses concentration with a shared colour scale. The fallback is the orientation component Dₓₓ on a shared 0–1 scale. The build also writes a contact sheet, `scratch/fields.png`, showing c, vₓ, Dₓₓ, and Dₓᵧ. Near-uniform sampling probabilities are normal at this checkpoint because the saved top-3 cosines are nearly tied.

Physical parameter labels are used only for the post-hoc check. The query and all three saved partners share α = −2 and ζ = 17. The same all-partner agreement holds for 110 of 175 queries, and 165 of 175 match their top-ranked partner. `check.py` recomputes these matches from the saved partner table and labels.

## Rebuild

`data/snapshots.npz` (11 MB, the raw simulation fields) is not in the repository. Recreate it on a cluster with the frame pack and the training split, using a checkout of the `v6.3` branch:

```bash
PYTHONPATH="/scratch/$USER/fall26/code/DL_Final-v6.3" \
  "/scratch/$USER/fall26/env/DL_Final/bin/python" -B snapshots.py \
  "/scratch/$USER/fall26/data/v2_1_pack" "/scratch/$USER/fall26/data/the_well/active_matter/data/train"
```

Then, from this directory, with NumPy, SciPy ≥ 1.12, Matplotlib and the Lato fonts:

```bash
python3 -B figure.py
python3 -B check.py
```

The archive includes all 11 native channels, source IDs, corresponding pack frames, and extraction errors. The pack check allows the recorded float16 roundoff, and `data/figure_values.json` records the exact display values and their inputs.

`extract.py`, `mine.py`, `draws.py` and `stats.py` built the other files in `data/` from the run's saved training embeddings and partner table.
