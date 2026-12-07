#!/bin/bash
set -e
script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo_root=$(CDPATH= cd -- "$script_dir/../.." && pwd -P)
variant=${1:-all}
if (( $# > 0 )); then
    shift
fi

case "$variant" in
    all) array_options=(--array=0-2) ;;
    vicreg|sigreg|no-reg|prediction_only) array_options=() ;;
    *) printf 'Usage: %s [all|vicreg|sigreg|prediction_only] [runner options]\n' "$0" >&2; exit 2 ;;
esac

mkdir -p "/scratch/$USER/fall26/logs"
exec env -u SLURM_GET_USER_ENV -u SBATCH_GET_USER_ENV -u SLURM_EXPORT_ENV \
    sbatch --export=ALL --time="${DL_FINAL_SLURM_TIME:-24:00:00}" "${array_options[@]}" \
    "$script_dir/baseline.sbatch" "$repo_root" "$variant" "$@"
