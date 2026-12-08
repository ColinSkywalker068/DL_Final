#!/bin/bash
set -eo pipefail
script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo_root=$(CDPATH= cd -- "$script_dir/../.." && pwd -P)

usage() {
    printf 'Usage: %s <exp-name> [--gpus N] [--variant V] [--seed S] [--override k=v ...]\n' "$0"
    printf '%s\n' 'Other options: --partition P --account A --pack DIR --verify-replay --profile-attention --stop-after N'
}
if [[ "${1:-}" == --help ]]; then
    usage
    exit 0
fi
exp_name="${1:-}"
if [[ ! "$exp_name" =~ ^[A-Za-z0-9._-]+$ || "$exp_name" == . || "$exp_name" == .. ]]; then
    usage >&2
    exit 2
fi
shift
workspace="/scratch/$USER/fall26"
run_args=(train --output "$workspace/checkpoints/active_matter_v2_1/$exp_name" --override "name=$exp_name")
slurm_args=(--export=ALL --time="${DL_FINAL_SLURM_TIME:-24:00:00}")
[[ -z "${DL_FINAL_GPUS:-}" ]] || slurm_args+=(--gres="gpu:$DL_FINAL_GPUS")
[[ -z "${DL_FINAL_SLURM_PARTITION:-}" ]] || slurm_args+=(--partition="$DL_FINAL_SLURM_PARTITION")
[[ -z "${DL_FINAL_SLURM_ACCOUNT:-}" ]] || slurm_args+=(--account="$DL_FINAL_SLURM_ACCOUNT")
if [[ -n "${DL_FINAL_SBATCH_ARGS:-}" ]]; then
    read -r -a extra <<< "$DL_FINAL_SBATCH_ARGS"
    slurm_args+=("${extra[@]}")
fi
while (( $# )); do
    case "$1" in
        --gpus|--partition|--account|--variant|--seed|--pack|--stop-after|--override)
            if [[ "$#" -lt 2 || "$2" == --* ]]; then
                printf 'Missing value for %s\n' "$1" >&2
                exit 2
            fi
            ;;
    esac
    case "$1" in
        --gpus)
            if [[ ! "$2" =~ ^[1-9][0-9]*$ ]]; then
                printf '%s\n' 'GPU count must be a positive integer' >&2
                exit 2
            fi
            slurm_args+=(--gres="gpu:$2")
            shift 2
            ;;
        --partition|--account)
            slurm_args+=("$1=$2")
            shift 2
            ;;
        --variant|--seed|--pack|--stop-after)
            run_args+=("$1" "$2")
            shift 2
            ;;
        --override)
            shift
            while (( $# )) && [[ "$1" != --* ]]; do
                if [[ "$1" != *=* ]]; then
                    printf 'Expected a k=v override, got %s\n' "$1" >&2
                    exit 2
                fi
                run_args+=(--override "$1")
                shift
            done
            ;;
        --verify-replay|--profile-attention)
            run_args+=("$1")
            shift
            ;;
        *)
            printf 'Unknown option: %s\n' "$1" >&2
            exit 2
            ;;
    esac
done

mkdir -p -- "$workspace/logs"
exec env -u SLURM_GET_USER_ENV -u SBATCH_GET_USER_ENV -u SLURM_EXPORT_ENV \
    sbatch "${slurm_args[@]}" --job-name="dl-final-v2_1-$exp_name" \
    --output="$workspace/logs/DL_Final-v2_1-$exp_name-%j.log" \
    "$script_dir/v2_1.sbatch" "$repo_root" "${run_args[@]}"
