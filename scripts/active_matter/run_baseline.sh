#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/../env_setup.sh"

export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="${WANDB_DIR:-/scratch/$USER/fall26/logs}"
mkdir -p "$WANDB_DIR"
exec python -u -m physics_jepa.active_matter_experiment "$@"
