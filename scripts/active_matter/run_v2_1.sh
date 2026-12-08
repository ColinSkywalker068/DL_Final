#!/bin/bash
set -eo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../env_setup.sh"
cluster_env="${DL_FINAL_CLUSTER_ENV:-/scratch/$USER/fall26/env/cluster.env}"
if [[ -f "$cluster_env" ]]; then
    source "$cluster_env"
fi

export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="${WANDB_DIR:-/scratch/$USER/fall26/logs}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
mkdir -p -- "$WANDB_DIR"

if [[ "${1:-}" == pack || "${1:-}" == --help || "$#" == 0 ]]; then
    exec python -u -m physics_jepa.v2_1.run "$@"
fi

processes="${V2_1_NPROC_PER_NODE:-${SLURM_GPUS_ON_NODE:-}}"
for ((i = 1; i <= $#; i++)); do
    if [[ "${!i}" == --device=cpu ]]; then
        processes="${V2_1_NPROC_PER_NODE:-1}"
    elif [[ "${!i}" == --device && "$i" -lt "$#" ]]; then
        next=$((i + 1))
        if [[ "${!next}" == cpu ]]; then
            processes="${V2_1_NPROC_PER_NODE:-1}"
        fi
    fi
done
if [[ ! "$processes" =~ ^[1-9][0-9]*$ ]]; then
    processes=$(python -c 'import torch; print(torch.cuda.device_count())')
fi
if [[ "$processes" == 0 ]]; then
    printf '%s\n' 'No visible CUDA GPUs. Pass --device cpu for a CPU run.' >&2
    exit 2
fi

status=0
torchrun --standalone --nnodes=1 --nproc_per_node="$processes" -m physics_jepa.v2_1.run "$@" || status=$?
if [[ "$status" == 0 && -n "${V2_1_REQUEUE_FILE:-}" && -e "$V2_1_REQUEUE_FILE" ]]; then
    exit 75
fi
exit "$status"
