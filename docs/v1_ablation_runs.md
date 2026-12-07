# V1.0 loss ablations

The seed-42 ablations compare against the completed `one-shift-30epochs` V1.0 run. Each starts from scratch and uses the same 64-dimensional hybrid readout, 128 distinct trajectories per statistical batch, and 3,036 AdamW updates. The completed run metadata is the reference for the configuration, training dataset manifest, normalization statistics, and source hashes. [V1.0 experiment report](v1_experiment_report.md) · [Course brief](../instructions/project.pdf)

## Submitted runs

| Run | JEPA | Observation | Scale | Diversity | Training job | Held-out evaluation job |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full V1.0, archived | 1.0 | 0.25 | 1.0 | 0.10 | 56406 | Completed |
| A1 without observation | 1.0 | 0 | 1.0 | 0.10 | 62255 | 62278 |
| A2 without diversity | 1.0 | 0.25 | 1.0 | 0 | 62256 | 62279 |
| A3 without scale | 1.0 | 0.25 | 0 | 0.10 | 62257 | 62280 |

A1 zeros the outer coefficient on `present + 0.5 * future`. Both observation paths therefore contribute zero gradient. It retains the 12-anchor definitions, cache, and heads so the architecture and parameter initialization match V1.0. Training logs still include the unweighted diagnostic values of disabled terms. The loss figure shows only terms active in each run.

Each evaluation becomes eligible as soon as its own training job exits successfully. It checks all 3,036 updates and every scheduled validation, verifies the selection of the frozen encoder, exports its embeddings, and runs the course scorer with `--test`. CPU job **62281** combines the results and reuses the archived V1.0 test receipt and raw embeddings. [Evaluation batch script](../scripts/active_matter/final_v1_ablations.sbatch) · [Report generator](../scripts/active_matter/report_v1_ablations.py)

- The [consolidated ablation report](/scratch/yz11445/fall26/checkpoints/active_matter_v1_ablations/seed42-20261207T071911Z-ID0yMO/report/report.md) initially shows the archived V1.0 control. The final job adds A1–A3 scores, geometry, plots, and interpretation at the same path.
- The manifests record each override, output directory, and training-to-evaluation dependency. [Training jobs](/scratch/yz11445/fall26/checkpoints/active_matter_v1_ablations/seed42-20261207T071911Z-ID0yMO/launch.tsv) · [Evaluation jobs](/scratch/yz11445/fall26/checkpoints/active_matter_v1_ablations/seed42-20261207T071911Z-ID0yMO/eval-launch.tsv)
- [A1 config](/scratch/yz11445/fall26/checkpoints/active_matter_v1_ablations/seed42-20261207T071911Z-ID0yMO/resolved-configs/a1.json) · [A2 config](/scratch/yz11445/fall26/checkpoints/active_matter_v1_ablations/seed42-20261207T071911Z-ID0yMO/resolved-configs/a2.json) · [A3 config](/scratch/yz11445/fall26/checkpoints/active_matter_v1_ablations/seed42-20261207T071911Z-ID0yMO/resolved-configs/a3.json)
- Each training directory receives `run.json`, `training.jsonl`, validation JSON files, `geometry/`, `latest.pth`, and `best-encoder.pth`. W&B uses the existing V1 project. Slurm writes training logs as `DL_Final-v1-<job>.log`, evaluation logs as `DL_Final-v1-ablation-eval-<job>.log`, and the report log as `DL_Final-v1-ablation-report-62281.log` under `/scratch/$USER/fall26/logs/`.

## Reproduce on Cloud Bursting

Run from the repository root. The archive pins the source revision under `code/` so it resolves the same environment and data. The launcher stages the existing FP32 resized-frame cache in node-local RAM when space permits, and enables W&B online by default. A new suite path gives every ablation a fresh checkpoint directory. [Cache preparation](revised_v1.md#resized-frame-cache)

```bash
set -euo pipefail
workspace="/scratch/$USER/fall26"
reference="$workspace/checkpoints/active_matter_v1/revised-v1-one-shift-30epochs-seed42"
suite_parent="$workspace/checkpoints/active_matter_v1_ablations"
mkdir -p "$suite_parent"
suite=$(mktemp -d "$suite_parent/seed42-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
snapshot="$workspace/code/DL_Final-ablation-${suite##*/}"
revision=aa47bddf294b9d90c06ba3b7066be45e99350706
mkdir "$snapshot"
git archive "$revision" | tar -x -C "$snapshot"
cp scripts/active_matter/{final_v1_ablations.sbatch,v1_ablation_report.sbatch,report_v1_ablations.py} \
    "$snapshot/scripts/active_matter/"
printf '%s\n' "$revision" > "$suite/source-revision.txt"
printf '%s\n' "$snapshot" > "$suite/source-path.txt"

export THE_WELL_DATA_DIR="$workspace/data/the_well"
export V1_FRAME_CACHE="$workspace/data/v1_resized_frames"
export WANDB_MODE=online
export DL_FINAL_SLURM_TIME=24:00:00
printf 'experiment\tjob_id\toverride\toutput\n' > "$suite/launch.tsv"
for setting in a1:observation a2:diversity a3:scale; do
    ablation=${setting%%:*}
    component=${setting#*:}
    override="loss.$component=0.0"
    output="$suite/$ablation"
    result=$(bash "$snapshot/scripts/active_matter/submit_v1.sh" train \
        --variant one-shift-30epochs --seed 42 --override "$override" \
        --override "name=revised-v1-$ablation" --output "$output")
    job=${result##* }
    [[ "$job" =~ ^[0-9]+$ ]]
    printf '%s\t%s\t%s\t%s\n' "$ablation" "$job" "$override" "$output" >> "$suite/launch.tsv"
done

printf 'experiment\ttrain_job\teval_job\n' > "$suite/eval-launch.tsv"
while IFS=$'\t' read -r ablation train_job override output; do
    eval_job=$(env -u SLURM_GET_USER_ENV -u SBATCH_GET_USER_ENV -u SLURM_EXPORT_ENV \
        sbatch --parsable --export=ALL --dependency="afterok:$train_job" \
        --job-name="dl-final-v1-$ablation-eval" "$snapshot/scripts/active_matter/final_v1_ablations.sbatch" \
        "$snapshot" "$suite" "$reference" "$ablation")
    [[ "$eval_job" =~ ^[0-9]+$ ]]
    printf '%s\t%s\t%s\n' "$ablation" "$train_job" "$eval_job" >> "$suite/eval-launch.tsv"
done < <(tail -n +2 "$suite/launch.tsv")

dependencies=$(awk 'NR > 1 {print $3}' "$suite/eval-launch.tsv" | paste -sd :)
env -u SLURM_GET_USER_ENV -u SBATCH_GET_USER_ENV -u SLURM_EXPORT_ENV \
    sbatch --parsable --export=ALL --dependency="afterok:$dependencies" \
    "$snapshot/scripts/active_matter/v1_ablation_report.sbatch" "$snapshot" "$suite" "$reference" \
    | tee "$suite/report-job.txt"
```
