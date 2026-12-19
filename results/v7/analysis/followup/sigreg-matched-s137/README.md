# V7 matched SIGReg control — FSZ — seed 137

Follow-up job 84365 completed 3,000 updates (exit 0:0). This is a
validation-only comparison, not an official competition score.

## Purpose and setup

Replace the V7 relational criterion and its replica-mining mechanism with
the original SIGReg baseline criterion (lambda 1.0; SIGReg weight 0.5;
1,024 slices). Keep the model configuration, optimizer, 3,150-update
schedule and 519-step warmup, stop at 3,000 updates, D4 probability 0.5,
two sampling copies, and alignment observation scaffold (0.40 held for
250 updates then cosine ramp to zero over 750 updates). Both use seed 137,
BF16, two A100 GPUs, global batch 128, and replay microbatch 64. The
regularizer-specific heads and replica encodings differ; this is a comparison
of the two regularization systems, not an isolated single-term ablation.
The actual cache hashes and software environments differ; see [ENV](ENV.md).

## Packed validation (lower MSE is better)

| Metric | RhoReg V7 | Matched SIGReg |
| --- | ---: | ---: |
| Linear MSE | 0.00884926 | 0.00444111 |
| kNN MSE | 0.00385412 | 0.00166151 |
| Mean (selection MSE) | 0.00635169 | 0.00305131 |
| Centered effective rank | 29.7684 | 16.3043 |
| Total variance | 22.6444 | 59.1418 |

The matched control has 51.96% lower packed validation mean MSE
in this one-seed comparison, while V7 has higher centered effective rank.
The selected checkpoint is update 3,000 in each run. Both packed validation
records use 12,950 training windows and 1,776 validation windows.
These results do not demonstrate that RhoReg improves decoding relative to
this stronger control, or that rank alone determines downstream performance.
No new test export or official score was produced.

## Existing validation-panel diagnostics (not four-view HSCD)

The panel is a separate sampled validation diagnostic (24 trajectories,
four pairs per trajectory, seed 42). A denotes augmentation, D dynamics,
and P persistent variation. The exact full control panel, confidence
intervals and lag statistics are in [panel/update_3000.json](panel/update_3000.json).
V7 values are read from its original training log.

| Metric | RhoReg V7 | Matched SIGReg |
| --- | ---: | ---: |
| A share | 0.0161% | 0.0075% |
| D share | 25.2076% | 14.3429% |
| P share | 74.7763% | 85.6496% |
| D trace | 6.168038 | 9.085608 |
| P trace | 18.296951 | 54.255448 |
| Lag 4 tau | 0.773177 | 0.566055 |
| Lag 4 shuffled null mean | 0.678136 | 0.493086 |

V7 assigns a larger relative share to dynamics in this diagnostic, but its
absolute dynamics trace is smaller. Persistent variation combines group
physics and trajectory fingerprints; the panel cannot separate them. The
observation is descriptive (one seed, overlapping dynamics-share confidence
intervals); do not interpret it as proof of predictive-dynamics preservation
or statistical significance. A separate training-only, four-view four-source
HSCD comparison would be needed to substantiate group-versus-fingerprint claims.

## Compute

| Metric | RhoReg V7 | Matched SIGReg |
| --- | ---: | ---: |
| Allocated GPU-hours | 9.20 | 8.376111 |
| Logged total GPU-hours | 9.178191 | 8.356908 |
| Logged train GPU-hours | 8.595483 | 7.599381 |
| Peak allocated MiB (rank-0 log) | 29279.609 | 29277.699 |
| Peak reserved MiB (rank-0 log) | 30290 | 30288 |
| Model parameters | 8,537,640 | 8,525,352 |

Control allocation: two A100s for 04:11:17 (Slurm job-level elapsed;
do not double-count batch/extern rows). Memory peaks are maxima over the
3,000 logged rank-0 training updates, not a measurement of all GPU ranks.
The original V7 allocated hours come from its release README.

## Reproduction and evidence

Use the [actual preset](config.yaml) (also installed as
`configs/v2_1/v7-sigreg-matched.yaml`), override the observation path and
frame pack for the current account, and launch from the repository root:

```bash
torchrun --standalone --nproc-per-node=2 -m physics_jepa.v2_1.run train   --variant v7-sigreg-matched --seed 137 --stop-after 3000   --pack "$pack" --override "observation.path=$obs" --output "$out"
```

- [Frozen checkpoint](best-encoder.pth), [resolved config](run.json), [packed validation](packed-validation-003000.json)
- [Compressed raw training log](training.jsonl.gz), [Slurm log](slurm-84365.log), [Slurm accounting](sacct.txt)
- [Comparison CSV](comparison.csv), [validation history](validation-history.csv)
- [Provenance](provenance.json), [audit checks](audit_checks.txt), [hash manifest](MANIFEST.sha256)

The original run archive did not include the resume/optimizer checkpoint or
a complete environment freeze. No metrics are reconstructed from guesses.
