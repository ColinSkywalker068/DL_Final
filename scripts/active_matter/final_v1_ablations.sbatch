#!/bin/bash
#SBATCH --job-name=dl-final-v1-ablation-eval
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=72G
#SBATCH --time=00:20:00
#SBATCH --requeue
#SBATCH --output=/scratch/%u/fall26/logs/DL_Final-v1-ablation-eval-%j.log

set -euo pipefail
cd -- "$1"
source scripts/env_setup.sh
suite=$2
reference=$3
ablation=$4
case "$ablation" in
    a1|a2|a3) ;;
    *) printf 'Unknown ablation %s\n' "$ablation" >&2; exit 2 ;;
esac
run="$suite/$ablation"
data="$THE_WELL_DATA_DIR/active_matter"
frame_cache="/scratch/$USER/fall26/data/v1_resized_frames"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

exec 9>"$run/final.lock"
flock -n 9
python -m scripts.active_matter.report_v1_ablations "$suite" "$reference" --audit --ablation "$ablation"
if [[ ! -f "$run/team.npz" ]]; then
    bash scripts/active_matter/run_v1.sh final --data "$data" --frame-cache "$frame_cache" \
        --checkpoint "$run/best-encoder.pth" --output "$run/team.npz"
fi
if [[ ! -f "$run/stage2-test.txt" ]]; then
    temporary="$run/stage2-test.tmp"
    python instructions/score.py --test --data "$data" "$run/team.npz" | tee "$temporary"
    grep -q '^receipt team\.npz ' "$temporary"
    mv -- "$temporary" "$run/stage2-test.txt"
fi
