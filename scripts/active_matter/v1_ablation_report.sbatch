#!/bin/bash
#SBATCH --job-name=dl-final-v1-ablation-report
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --requeue
#SBATCH --output=/scratch/%u/fall26/logs/DL_Final-v1-ablation-report-%j.log

set -euo pipefail
cd -- "$1"
source scripts/env_setup.sh
suite=$2
reference=$3
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

if [[ -f "$suite/launch.tsv" ]]; then
    jobs=$(awk 'NR > 1 {print $2}' "$suite/launch.tsv" | paste -sd ,)
    if sacct -X -P -j "$jobs" --format=JobIDRaw,State,ElapsedRaw,AllocTRES > "$suite/jobs.tsv.tmp"; then
        mv -- "$suite/jobs.tsv.tmp" "$suite/jobs.tsv"
    fi
fi
python -m scripts.active_matter.report_v1_ablations "$suite" "$reference"
