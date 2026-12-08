#!/bin/bash
#SBATCH --job-name=dl-final-v2_1
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=72G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH --output=/scratch/%u/fall26/logs/DL_Final-v2_1-%j.log

set -eo pipefail
cd -- "$1"
shift

signals=$(mktemp -d "/scratch/$USER/fall26/logs/.v2_1-${SLURM_JOB_ID}-${SLURM_RESTART_COUNT:-0}.XXXXXX")
export V2_1_STOP_FILE="$signals/stop"
export V2_1_REQUEUE_FILE="$signals/requeue"
caught=0
request_stop() {
    caught=$((caught + 1))
    touch -- "$V2_1_STOP_FILE"
}
cleanup() {
    rm -f -- "$V2_1_STOP_FILE" "$V2_1_REQUEUE_FILE"
    rmdir -- "$signals"
}
trap request_stop USR1 TERM
trap cleanup EXIT
source scripts/env_setup.sh

bash scripts/active_matter/run_v2_1.sh "$@" &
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
