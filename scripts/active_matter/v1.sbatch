#!/bin/bash
#SBATCH --job-name=dl-final-v1
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=72G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH --output=/scratch/%u/fall26/logs/DL_Final-v1-%j.log

set -eo pipefail
cd -- "$1"
source scripts/env_setup.sh
shift

export V1_STOP_FILE="/scratch/$USER/fall26/logs/.v1-stop-${SLURM_JOB_ID}-${SLURM_RESTART_COUNT:-0}"
caught=0
trap 'caught=$((caught + 1)); touch "$V1_STOP_FILE"' USR1 TERM
trap 'rm -f -- "$V1_STOP_FILE"' EXIT
bash scripts/active_matter/run_v1.sh "$@" &
worker=$!
while true; do
    status=0
    before_wait=$caught
    wait "$worker" || status=$?
    if (( status <= 128 || caught == before_wait )); then
        break
    fi
done
if [[ "$status" == 75 ]]; then
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
fi
exit "$status"
