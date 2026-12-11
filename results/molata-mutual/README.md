# Reciprocal replica mining on V6.2

Molata Fu

I kept the V6.2 mining window at start 20 and enabled `sampling.replica_mining.mutual=true`. A trajectory keeps candidates that also include it among their top three. If none qualify, the miner falls back to its closest candidate.

| Official validation MSE | 2026 | 42 | 137 | Mean |
|---|---:|---:|---:|---:|
| V6.2 | 0.01180 | 0.01050 | 0.00730 | 0.00987 |
| Start32 | 0.00760 | 0.01120 | 0.00980 | 0.00953 |
| Mutual | 0.01145 | 0.01055 | 0.01000 | 0.01067 |

Each score averages the displayed Ridge and kNN MSEs. Mutual slightly improved seed 2026, nearly tied on 42 and increased error on 137. The mean validation error rose about 8% compared with V6.2. Mean logged validation effective rank was 29.84 for Mutual, compared with 29.30 on the exported V6.2 validation embeddings.

[Per-seed results](scores.csv) transcribe the official validation output from Burst job 73750, with the selected update and rank from the training logs. [Start32 results and reproduction instructions](../molata-start32/README.md). To reproduce Mutual, use the same training command with the mutual override above in place of the Start32 override, and a fresh output directory for each seed.
