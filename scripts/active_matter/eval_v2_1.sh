#!/bin/bash
set -eo pipefail

usage() {
    printf '%s\n' "Usage: $0 <run-dir> [--target <gpu>] [--pairs 32] [--test-only | --dry-run]"
}

die() {
    printf '%s\n' "$*" >&2
    exit 2
}

if [[ "${1:-}" == --help ]]; then
    usage
    exit 0
fi
(( $# )) || { usage >&2; exit 2; }
run=$(cd -- "$1" && pwd -P)
shift
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
workspace="${V2_1_EVAL_WORKSPACE:-/scratch/$USER/fall26}"
target= mode= pairs=32
while (( $# )); do
    case "$1" in
        --target|--pairs)
            [[ -n "${2:-}" && "$2" != --* ]] || die "Missing value for $1"
            if [[ "$1" == --target ]]; then target=$2; else pairs=$2; fi
            shift 2 ;;
        --test-only|--dry-run)
            [[ -z "$mode" ]] || die 'Choose --test-only or --dry-run'
            mode=$1
            shift ;;
        *) die "Unknown option: $1" ;;
    esac
done
[[ "$pairs" =~ ^[1-9][0-9]*$ ]] || die '--pairs must be a positive integer'
if [[ -z "$target" && -r "$run/submission.json" ]]; then
    target=$(jq -r '.history[-1].target // .pending.target // empty' "$run/submission.json")
fi
[[ "$target" =~ ^[A-Za-z0-9_-]+$ ]] || die 'Pass --target <gpu> when submission.json has no target'
cluster_env="$workspace/env/cluster.env"
target_env="$workspace/env/targets/$target.env"
[[ -r "$cluster_env" && -r "$target_env" ]] || die "Missing $cluster_env or $target_env"
source "$cluster_env"
GPUS=1
source "$target_env"

read -r -a target_flags <<< "${DL_FINAL_SBATCH_ARGS:-}"
slurm_flags=()
single_gpu=
while (( ${#target_flags[@]} )); do
    flag=${target_flags[0]}
    target_flags=("${target_flags[@]:1}")
    case "$flag" in
        --cpus-per-task|--mem|--time|--export|-c|-t)
            target_flags=("${target_flags[@]:1}") ;;
        --cpus-per-task=*|--mem=*|--time=*|--export=*|--requeue|-c*|-t*) ;;
        --gres=gpu:1|--gres=gpu:*:1)
            [[ -z "$single_gpu" ]] || die 'Multiple target GPU requests'
            single_gpu=$flag ;;
        --gres*|--gpus*|-G*) die "Expected one GPU from target file, got $flag" ;;
        *) slurm_flags+=("$flag") ;;
    esac
done
[[ -n "$single_gpu" ]] || die "Missing one-GPU --gres in $target_env"

command=(env -u SLURM_GET_USER_ENV -u SBATCH_GET_USER_ENV -u SLURM_EXPORT_ENV sbatch --parsable)
[[ "$mode" != --test-only ]] || command+=(--test-only)
command+=(--account="${SBATCH_ACCOUNT:?missing target account}"
    --partition="${SBATCH_PARTITION:?missing target partition}" "${slurm_flags[@]}" "$single_gpu"
    --cpus-per-task=6 --mem=12G --time=01:00:00 --export=ALL --requeue
    --job-name="v21-eval-${run##*/}" --dependency=singleton
    --output="$workspace/logs/v21-eval-%j.log"
    "$repo_root/scripts/active_matter/eval_v2_1.sbatch" "$repo_root" "$run" "$pairs" "$workspace")

if [[ -n "$mode" ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
    if [[ "$mode" == --dry-run ]]; then
        exit 0
    fi
else
    [[ -r "$run/best-encoder.pth" ]] || die "Missing $run/best-encoder.pth"
    mkdir -p -- "$workspace/logs"
fi
exec "${command[@]}"
