# V2.1 production jobs

Run the launcher from the V2.1 checkout on the cluster with your chosen target.
Each example uses two GPUs, eight CPUs, 80 GiB of RAM, and an eight-hour allocation.

```bash
# Torch
scripts/active_matter/submit_v2_1.sh full-b200-s42 --target b200 --gpus 2 --seed 42
scripts/active_matter/submit_v2_1.sh full-h200-s42 --target h200 --gpus 2 --seed 42
scripts/active_matter/submit_v2_1.sh full-h100-s42 --target h100 --gpus 2 --seed 42
scripts/active_matter/submit_v2_1.sh full-a100-s42 --target a100 --gpus 2 --seed 42

# Shanghai
scripts/active_matter/submit_v2_1.sh full-a800-s42 --target a800 --gpus 2 --seed 42
scripts/active_matter/submit_v2_1.sh full-h20-s42  --target h20  --gpus 2 --seed 42
```

The launcher reads `/scratch/$USER/fall26/env/cluster.env` and
`/scratch/$USER/fall26/env/targets/<gpu>.env`. The B200 target carries Torch's
preemption comment. Jobs request one node and use Torch's
`torch_pr_69_tandon_advanced` project or Shanghai's `sfscai` account.

Use `--time`, `--cpus-per-task`, and `--mem` to override the resource defaults.
To set V2.1-specific resource defaults for a target, set `V2_1_TIME`,
`V2_1_CPUS_PER_TASK`, and `V2_1_MEM` in its environment file. Use
`--variant V`, `--seed S`, `--pack DIR`, and `--override k=v ...` to configure
the trainer. See [the implementation guide](../../docs/v2.1_implementation.md)
for direct training and evaluation commands.

`--dry-run` prints the command. `--test-only` sends it to Slurm for validation.
Both leave the experiment state untouched. A new production submission records
the checkout's HEAD. Set `V2_1_GIT_COMMIT` for a deployment made without
`.git`. Keep the deployed source and runtime environment stable during training
and retries.

## Recovery

Checkpoints live under
`/scratch/$USER/fall26/checkpoints/active_matter_v2_1/<exp-name>`. The launcher
adds each accepted job to `submission.json` with its submission arguments,
resolved Slurm flags, training arguments, source directory, and Git commit.
The job uses those same arguments when it needs to submit a successor.
Each job ID has its own log under `/scratch/$USER/fall26/logs`.

Slurm sends the batch shell USR1 three minutes before the wall-time limit. The
shell asks the trainer to checkpoint and tries to requeue the allocation. If a
requeue is unavailable, it submits a successor with the same singleton job name.
A fourth consecutive trainer crash writes `FAILED` and stops automatic retries.
A successful run writes `DONE` with its terminal reason and latest training and
validation metrics. The cumulative training GPU-hour cap and a deliberate
`--stop-after` are terminal endpoints. `--force` removes terminal markers and
resets the crash count after Slurm accepts the new job. Existing checkpoints are
still available to the trainer.

Run the watchdog from the login node. On Torch, add the following line to your
user crontab if you want it to check every 15 minutes.

```cron
*/15 * * * * PATH=/opt/slurm/bin:/usr/local/bin:/usr/bin:/bin /scratch/yz11445/fall26/code/DL_Final/scripts/active_matter/v2_1_watchdog.sh
```

Slurm cron is disabled on both clusters. Shanghai's login-node PAM policy also
denies access to user crontab. Run the same watchdog manually on Shanghai.
Use `v2_1_watchdog.sh --dry-run` for a preview, or add `--output-root DIR` to
preview a separate set of experiment directories. Actual recovery actions and
errors go to `/scratch/$USER/fall26/logs/v2_1_watchdog.log`.
