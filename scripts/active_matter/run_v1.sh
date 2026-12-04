#!/bin/bash
set -eo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../env_setup.sh"

export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_DIR="${WANDB_DIR:-/scratch/$USER/fall26/logs}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
mkdir -p "$WANDB_DIR"
exec python -u -m physics_jepa.v1.run "$@"
