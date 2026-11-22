#!/bin/bash
#SBATCH --job-name=dl-final-gpu-smoke
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --requeue
#SBATCH --output=/scratch/%u/fall26/logs/DL_Final-gpu-smoke-%j.log

# Submit with submit_gpu_smoke.sh to clear inherited Slurm login-env flags.
set -eo pipefail
cd "/scratch/$USER/fall26/code/DL_Final"
source scripts/env_setup.sh

export WANDB_DIR="${WANDB_DIR:-/scratch/$USER/fall26/logs}"
exec python -m physics_jepa.smoke
