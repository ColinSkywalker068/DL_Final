# V6.2 replica mining with later windows
Molata Fu

I tested whether later windows give better matches between training trajectories. I changed the minimum window start used to build replica descriptors from 20 to 32. The training sampler still sees early windows. Both configurations use soft top-three mining and D4 augmentation with probability 0.5.

| Seed | V6.2 validation | Start32 validation | V6.2 test | Start32 test |
|---|---:|---:|---:|---:|
|42|0.01050|0.01120|0.01665|0.01860|
|137|0.00730|0.00980|0.01675|0.01515|
|2026|0.01180|0.00760|0.02120|0.01590|
|Mean|0.00987|0.00953|0.01820|0.01655|

Each score averages the two printed probe MSEs. Start32 improved validation on one seed and test on two. The lower mean test error came mainly from kNN, especially for zeta. Mean centered RankMe on the exported validation embeddings decreased from 29.30 to 28.92. These runs support a modest prediction gain on average, with no observed gain in effective rank. The comparison uses three matched seeds across different GPU platforms.

[Detailed official scores](scores.csv) include both physical parameters for each probe. Each seed directory contains the resolved config, training log, nine validation snapshots, scorer output and frozen embeddings. Checkpoints were selected by validation at update 2100 in all three runs. The three training jobs used 10.35 logged GPU-hours including validation and startup. Backbone weights are stored on Burst outside this archive. Mutual mining is a separate proposed experiment.

## Reproduce

From the repository root in the project environment, set PACK, OBS, DATA and RUN to the frame pack, training observation archive, Active Matter data directory and a new run directory. Repeat with SEED set to 42, 137 and 2026.

```bash
python -m physics_jepa.v2_1.run train --variant v6_2 --device cuda --seed "$SEED" --pack "$PACK" --output "$RUN" --override sampling.replica_mining.min_start=32 --override observation.path="$OBS"
python -m physics_jepa.v2_1.run final --device cuda --data "$DATA" --checkpoint "$RUN/best-encoder.pth" --output "$RUN/team-best.npz"
```

To score the published embeddings directly:

```bash
python instructions/score.py --data "$DATA" results/molata-start32/*/eval/team-best.npz
python instructions/score.py --test --data "$DATA" results/molata-start32/*/eval/team-best.npz
```
