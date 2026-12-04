#!/bin/bash
set -eo pipefail
script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo_root=$(CDPATH= cd -- "$script_dir/../.." && pwd -P)
mkdir -p "/scratch/$USER/fall26/logs"
exec env -u SLURM_GET_USER_ENV -u SBATCH_GET_USER_ENV -u SLURM_EXPORT_ENV \
    sbatch --export=ALL --time="${DL_FINAL_SLURM_TIME:-24:00:00}" \
    "$script_dir/v1.sbatch" "$repo_root" "$@"
