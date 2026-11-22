#!/bin/bash
set -e

script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
if ! command -v sbatch >/dev/null; then
    printf '%s\n' 'Open a Cloud Bursting host terminal with sbatch to submit this job.' >&2
    exit 1
fi

# Cloud Bursting interactive jobs can inherit a request to load a login shell.
exec env -u SLURM_GET_USER_ENV -u SBATCH_GET_USER_ENV -u SLURM_EXPORT_ENV \
    sbatch "$@" --export=ALL "$script_dir/gpu_smoke.sbatch"
