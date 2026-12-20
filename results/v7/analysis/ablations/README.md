# OOD V7 relation ablation results

The runs follow the [V7 ablation sheet](../../../../OOD_EXPERIMENTS_V7.md): seed 137, two A100 GPUs, a 3,150-update learning-rate schedule stopped at update 3,000, and checkpoint selection by packed validation MSE. They use the same local frame pack and observation archive as the V7 reference.

The [score summary](scores.md) shows the separate linear and kNN validation and test metrics. The [run table](runs.csv) contains the training, validation, HSCD and test job IDs, their recorded states, selected updates, validation and available official test scores, allocated training time, and artifact hashes. Individual run directories preserve the best encoder, resolved configuration, checkpoint selection history, training logs, replica tables where applicable, linear and kNN validation results, fingerprint analysis, and validation-panel collapse metrics. Full HSCD results and official receipts are included when available.

Raw train/validation embeddings were encoded in CPU FP32. Official test jobs reuse those same frozen train/validation embeddings and encode the test windows in CPU FP32. The unmodified course scorer chooses the ridge penalty and number of nearest neighbors using validation only. Full HSCD evaluates 175 training trajectories, 74 starts and four common augmented views per clip, following the [reference HSCD report](../hscd/report/README.md). It uses CPU FP32 for the ablations; the original reference panels were encoded on A100s with BF16.

The no-view run is pending because of the course account's GPU-minute limit. Queued jobs and unavailable scores are recorded in the run table. The completed ablation runs are single-seed comparisons.

- [Training submissions](ood7-experiment-jobs.tsv)
- [Evaluation submissions and retries](ood7-evaluation-jobs.tsv)
- [Official test submissions](ood7-test-jobs.tsv)
- [Slurm accounting snapshot](sacct.tsv)
- [Artifact hashes](MANIFEST.sha256)
