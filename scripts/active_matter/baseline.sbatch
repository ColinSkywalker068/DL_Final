#!/bin/bash
#SBATCH --job-name=dl-final-baseline
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=72G
#SBATCH --requeue
#SBATCH --output=/scratch/%u/fall26/logs/DL_Final-baseline-%j.log

set -eo pipefail
cd -- "$1"
source scripts/env_setup.sh
shift
variant=$1
shift
if [[ "$variant" == all ]]; then
    variants=(vicreg sigreg no-reg)
    variant=${variants[SLURM_ARRAY_TASK_ID]}
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
exec bash scripts/active_matter/run_baseline.sh "$variant" "$@"
