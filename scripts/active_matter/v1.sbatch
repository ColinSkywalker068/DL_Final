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
staged_cache=
transfer=
request_stop() {
    caught=$((caught + 1))
    touch "$V1_STOP_FILE"
    if [[ -n "$transfer" ]]; then
        kill "$transfer" 2>/dev/null || true
    fi
}
cleanup() {
    rm -f -- "$V1_STOP_FILE"
    if [[ -n "$staged_cache" ]]; then
        rm -rf -- "$staged_cache"
    fi
}
trap request_stop USR1 TERM
trap cleanup EXIT

copy_cache_split() {
    [[ ! -e "$V1_STOP_FILE" ]] || return 1
    cp -r -- "$1" "$2" &
    transfer=$!
    local result=0
    if [[ -e "$V1_STOP_FILE" ]]; then
        kill "$transfer" 2>/dev/null || true
    fi
    wait "$transfer" || result=$?
    if [[ -e "$V1_STOP_FILE" ]]; then
        wait "$transfer" || true
        result=1
    fi
    transfer=
    return "$result"
}

if [[ -n "${V1_FRAME_CACHE:-}" ]]; then
    cache_start=$SECONDS
    shared_cache=$(realpath -- "$V1_FRAME_CACHE")
    cache_root=$shared_cache
    # Leave room for the loader's interprocess tensor buffers.
    reserve_bytes=$((8 * 1024 * 1024 * 1024))
    train_bytes=$(du -sb -- "$shared_cache/train" | cut -f1)
    valid_bytes=$(du -sb -- "$shared_cache/valid" | cut -f1)
    available_bytes=$(df -B1 --output=avail /dev/shm | tail -1)
    if (( available_bytes >= train_bytes + reserve_bytes )); then
        staged_cache=$(mktemp -d "/dev/shm/dl-final-v1-${SLURM_JOB_ID}.XXXXXX")
        printf '%s\n' 'Staging resized training frames into node-local RAM'
        if copy_cache_split "$shared_cache/train" "$staged_cache/train"; then
            if (( available_bytes < train_bytes + valid_bytes + reserve_bytes )) ||
                    ! copy_cache_split "$shared_cache/valid" "$staged_cache/valid"; then
                rm -rf -- "$staged_cache/valid"
                ln -s -- "$shared_cache/valid" "$staged_cache/valid"
            fi
            cache_root=$staged_cache
        else
            rm -rf -- "$staged_cache"
            staged_cache=
        fi
    fi
    printf 'Resized frame cache: %s (setup %s s)\n' "$cache_root" "$((SECONDS - cache_start))"
    set -- "$@" --frame-cache "$cache_root"
fi
if [[ -e "$V1_STOP_FILE" ]]; then
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
fi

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
