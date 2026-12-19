#!/bin/bash
#SBATCH --job-name=v7-sigreg
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --signal=B:USR1@180

set -euo pipefail

ws="/scratch/$USER/fall26"
work="$ws/v7-followup"
out="$work/sigreg-matched-s137"

cd "$work/DL_Final-7"
nvidia-smi

stopfile="$out/stop-$SLURM_JOB_ID"
requeuefile="$out/requeue-$SLURM_JOB_ID"

trap 'touch "$stopfile"' USR1

singularity exec --nv --cleanenv \
  --bind "/scratch/$USER" \
  --overlay "/scratch/$USER/dl_jepa/dl_jepa.ext3:ro" \
  /share/apps/images/ubuntu-20.04.1.sif \
  env WANDB_MODE=offline \
  WANDB_DIR="$out" \
  OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 \
  V2_1_STOP_FILE="$stopfile" \
  V2_1_REQUEUE_FILE="$requeuefile" \
  /ext3/envs/dl_jepa/bin/python -u \
  -m torch.distributed.run \
  --standalone \
  --nproc_per_node=2 \
  -m physics_jepa.v2_1.run train \
  --variant v7-sigreg-matched \
  --seed 137 \
  --stop-after 3000 \
  --pack "$ws/data/v6-frame-pack" \
  --output "$out" &

worker=$!
while true; do
  status=0
  wait "$worker" || status=$?
  if kill -0 "$worker" 2>/dev/null; then
    continue
  fi
  exit "$status"
done
