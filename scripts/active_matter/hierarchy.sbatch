#!/bin/bash
#SBATCH --job-name=hscd
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -eo pipefail
# Usage: sbatch hierarchy.sbatch REPO_ROOT WORKSPACE --manifest ... --pack ... --output-dir ...
repo_root=$1
workspace=$2
shift 2

source "$repo_root/scripts/env_setup.sh"
if [[ -r "$workspace/env/cluster.env" ]]; then
    source "$workspace/env/cluster.env"
fi
export WANDB_MODE="${WANDB_MODE:-online}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OPENBLAS_NUM_THREADS" OMP_NUM_THREADS="$OPENBLAS_NUM_THREADS"

python -u -m physics_jepa.v2_1.hierarchy "$@"
