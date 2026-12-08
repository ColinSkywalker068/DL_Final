#!/bin/bash
set -eo pipefail

script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo_root=$(CDPATH= cd -- "$script_dir/../.." && pwd -P)
workspace="/scratch/$USER/fall26"

usage() {
    printf '%s\n'         "Usage: $0 <exp-name> --target <gpu> [--gpus N] [--variant V] [--seed S]"         '       [--time HH:MM:SS] [--cpus-per-task N] [--mem SIZE] [--override k=v ...]'         '       [--pack DIR] [--verify-replay] [--profile-attention] [--stop-after N]'         '       [--force] [--test-only | --dry-run]'         "       $0 --resume <output-dir> [--test-only | --dry-run]"
}

die() {
    printf '%s\n' "$*" >&2
    exit 2
}

git_commit() {
    if [[ -e "$1/.git" ]]; then
        git -C "$1" rev-parse --verify HEAD
    else
        printf '%s\n' "${V2_1_GIT_COMMIT:-}"
    fi
}

[[ "$#" -gt 0 ]] || { usage >&2; exit 2; }
if [[ "$1" == --help ]]; then
    usage
    exit 0
fi

target= gpus= time_limit= cpus= mem= force= mode= from_job= resume=
run_options=()
submission_args=("$@")
if [[ "$1" == --resume ]]; then
    [[ "$#" -ge 2 && "$2" == /* ]] || die '--resume requires an absolute output directory'
    resume="${2%/}"
    exp_name=${resume##*/}
    shift 2
else
    exp_name=$1
    shift
fi
[[ "$exp_name" =~ ^[A-Za-z0-9._-]{1,123}$ && "$exp_name" != . && "$exp_name" != .. ]] ||
    die "Invalid experiment name: $exp_name"
job_name="v21-$exp_name"
output="${resume:-$workspace/checkpoints/active_matter_v2_1/$exp_name}"
record="$output/submission.json"

while (( $# )); do
    case "$1" in
        --target|--gpus|--time|--cpus-per-task|--mem|--variant|--seed|--pack|--stop-after|--from-job)
            [[ "$#" -ge 2 && -n "$2" && "$2" != --* ]] || die "Missing value for $1"
            ;;
    esac
    case "$1" in
        --test-only|--dry-run)
            [[ -z "$mode" || "$mode" == "$1" ]] || die 'Choose --test-only or --dry-run'
            mode=$1
            shift
            continue
            ;;
        --from-job)
            [[ -n "$resume" && "$2" =~ ^[0-9]+$ ]] || die 'Invalid --from-job retry'
            from_job=$2
            shift 2
            continue
            ;;
    esac
    [[ -z "$resume" ]] || die "Unexpected replay option: $1"
    case "$1" in
        --target) target=$2; shift 2 ;;
        --gpus) gpus=$2; shift 2 ;;
        --time) time_limit=$2; shift 2 ;;
        --cpus-per-task) cpus=$2; shift 2 ;;
        --mem) mem=$2; shift 2 ;;
        --force) force=1; shift ;;
        --variant|--seed|--pack|--stop-after) run_options+=("$1" "$2"); shift 2 ;;
        --verify-replay|--profile-attention) run_options+=("$1"); shift ;;
        --override)
            shift
            [[ "${1:-}" == ?*=* ]] || die '--override requires one or more k=v values'
            while (( $# )) && [[ "$1" != --* ]]; do
                [[ "$1" == ?*=* ]] || die "Expected a k=v override, got $1"
                run_options+=(--override "$1")
                shift
            done
            ;;
        *) die "Unknown option: $1" ;;
    esac
done

if [[ -z "$resume" ]]; then
    [[ "$target" =~ ^[A-Za-z0-9_-]+$ ]] || die 'Pass --target <gpu>'
    cluster_env="$workspace/env/cluster.env"
    target_env="$workspace/env/targets/$target.env"
    [[ -r "$cluster_env" && -r "$target_env" ]] || die "Missing $cluster_env or $target_env"
    source "$cluster_env"
    if [[ -n "$gpus" ]]; then
        GPUS=$gpus
    fi
    [[ -z "${GPUS:-}" || "$GPUS" =~ ^[1-9][0-9]{0,3}$ ]] || die 'Invalid GPU count'
    source "$target_env"
    gpus=${GPUS:-2}
    [[ "$gpus" =~ ^[1-9][0-9]{0,3}$ ]] || die 'Invalid GPU count'
    cpus=${cpus:-${V2_1_CPUS_PER_TASK:-$((4 + 2 * gpus))}}
    mem=${mem:-${V2_1_MEM:-$((32 + 24 * gpus))G}}
    time_limit=${time_limit:-${V2_1_TIME:-08:00:00}}
    [[ "$cpus" =~ ^[1-9][0-9]*$ ]] || die 'Invalid CPU count'
    [[ "$mem" =~ ^[1-9][0-9]*[KMGTkmgt]?$ ]] || die 'Invalid memory request'
    [[ "$time_limit" =~ ^[0-9]{2,}:[0-5][0-9]:[0-5][0-9]$ ]] || die 'Time must be HH:MM:SS'

    read -r -a target_flags <<< "${DL_FINAL_SBATCH_ARGS:-}"
    slurm_args=(--account="${SBATCH_ACCOUNT:?missing target account}"
        --partition="${SBATCH_PARTITION:?missing target partition}")
    # The shared target files still carry their general-purpose CPU, memory, and time requests.
    # V2.1 uses its own defaults and the optional V2_1_* overrides.
    while (( ${#target_flags[@]} )); do
        case "${target_flags[0]}" in
            --cpus-per-task|--mem|--time|--export|-c|-t)
                target_flags=("${target_flags[@]:2}")
                continue
                ;;
            --cpus-per-task=*|--mem=*|--time=*|--export=*|--requeue|-c*|-t*) ;;
            *) slurm_args+=("${target_flags[0]}") ;;
        esac
        target_flags=("${target_flags[@]:1}")
    done
    slurm_args+=(--cpus-per-task="$cpus" --mem="$mem" --time="$time_limit"
        --export=ALL --requeue --signal=B:USR1@180 --job-name="$job_name"
        --dependency=singleton --open-mode=append
        --output="$workspace/logs/DL_Final-v2_1-$exp_name-%j.log")
    run_args=(train --output "$output" --override "name=$exp_name"
        --pack "${V2_1_PACK:-$workspace/data/active_matter_v2_1_pack}" "${run_options[@]}")
    commit=$(git_commit "$repo_root")
    [[ -n "$mode" || "$commit" =~ ^[0-9a-f]{40}$ ]] ||
        die 'Use a Git checkout or set V2_1_GIT_COMMIT to the deployed commit'
fi

# Serialize normal submission and recovery for this experiment. Test modes never write state.
if [[ -z "$mode" ]]; then
    mkdir -p -- "$output" "$workspace/logs"
    exec {submission_lock}<>"$output/.submission.lock"
    flock -x "$submission_lock"
fi
if [[ -z "$force" && ( -e "$output/DONE" || -e "$output/FAILED" ) ]]; then
    [[ -z "$resume" ]] || exit 0
    die "Experiment $exp_name has a DONE or FAILED marker. Use --force to retry."
fi

previous='{"history":[]}'
if [[ -e "$record" ]]; then
    previous=$(jq -ce 'select((.history | type) == "array")' "$record")
fi
if [[ -n "$resume" ]]; then
    entry=$(jq -ce '
        (.pending // .history[-1])
        | select((.repo_root | type) == "string"
            and (.git_commit | type) == "string"
            and (.slurm_args | type) == "array" and (.run_args | type) == "array")
    ' <<< "$previous") || die "Invalid replay record: $record"
    [[ "$(jq -r '.experiment' <<< "$entry")" == "$exp_name" ]] ||
        die "Experiment name does not match $record"
    last_job=$(jq -r '.job_id // empty' <<< "$entry")
    if [[ -n "$from_job" && -n "$last_job" && "$last_job" != "$from_job" ]]; then
        exit 0
    fi
    repo_root=$(jq -r '.repo_root' <<< "$entry")
    gpus=$(jq -r '.gpus' <<< "$entry")
    commit=$(jq -r '.git_commit' <<< "$entry")
    deployed_commit=$(git_commit "$repo_root")
    commit_problem=
    if [[ -n "$deployed_commit" && "$commit" != "$deployed_commit" ]]; then
        # Resume across commits only if the checkout descends from the recorded commit and
        # nothing that shapes training or checkpoint selection changed (panel/report/eval
        # tooling may differ). The new history entry records both commits.
        training_paths=(physics_jepa/v1 physics_jepa/v2_1/training.py physics_jepa/v2_1/run.py
            physics_jepa/v2_1/objective.py physics_jepa/v2_1/data.py physics_jepa/v2_1/pack.py
            physics_jepa/v2_1/config.py physics_jepa/v2_1/evaluation.py physics_jepa/v2_1/d4.py
            configs/v2_1 scripts/active_matter/v2_1.sbatch scripts/env_setup.sh)
        if git -C "$repo_root" merge-base --is-ancestor "$commit" "$deployed_commit" 2>/dev/null &&
                git -C "$repo_root" diff --quiet "$commit" "$deployed_commit" -- "${training_paths[@]}"; then
            entry=$(jq -c --arg deployed "$deployed_commit" \
                '.resumed_from_commit = (.resumed_from_commit // .git_commit) | .git_commit = $deployed' <<< "$entry")
        else
            commit_problem="Recorded commit $commit differs from checkout $deployed_commit in $repo_root (training code changed)"
        fi
    fi
    mapfile -d '' -t slurm_args < <(jq -j '.slurm_args[] | . + "\u0000"' <<< "$entry")
    mapfile -d '' -t run_args < <(jq -j '.run_args[] | . + "\u0000"' <<< "$entry")
fi

# A finishing batch job can enqueue its successor while it still holds the allocation.
# Singleton orders them, and this check avoids leaving another copy in the queue.
if [[ -z "$mode" || ( -n "$resume" && "$mode" == --dry-run ) ]]; then
    queued=$(squeue --noheader --user="$USER" --name="$job_name" --format='%i')
    while read -r job_id; do
        if [[ -n "$job_id" && "$job_id" != "$from_job" ]]; then
            [[ -z "$resume" ]] || exit 0
            die "Experiment $exp_name already has Slurm job $job_id"
        fi
    done <<< "$queued"
fi
[[ -z "${commit_problem:-}" ]] || die "$commit_problem"

batch_script="$repo_root/scripts/active_matter/v2_1.sbatch"
[[ -r "$batch_script" ]] || die "Missing batch script: $batch_script"
command=(env -u SLURM_GET_USER_ENV -u SBATCH_GET_USER_ENV -u SLURM_EXPORT_ENV sbatch --parsable)
[[ "$mode" != --test-only ]] || command+=(--test-only)
command+=("${slurm_args[@]}" "$batch_script" "$repo_root" "$output" "$gpus" "${run_args[@]}")
if [[ -n "$mode" ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
    [[ "$mode" == --test-only ]] || exit 0
    exec "${command[@]}"
fi

save_submission() {
    local temporary
    temporary=$(mktemp "$output/.submission.XXXXXX")
    if ! printf '%s\n' "$1" >"$temporary" || ! mv -fT -- "$temporary" "$record"; then
        rm -f -- "$temporary"
        return 1
    fi
}

if [[ -z "$resume" ]]; then
    entry=$(jq -cn --arg experiment "$exp_name" --arg target "$target" --arg gpus "$gpus"         --arg repo "$repo_root" --arg commit "$commit"         --argjson args "$(jq -cn --args '$ARGS.positional' -- "${submission_args[@]}")"         --argjson slurm "$(jq -cn --args '$ARGS.positional' -- "${slurm_args[@]}")"         --argjson run "$(jq -cn --args '$ARGS.positional' -- "${run_args[@]}")"         '{experiment:$experiment, target:$target, gpus:($gpus|tonumber), repo_root:$repo,
          git_commit:$commit, args:$args, slurm_args:$slurm, run_args:$run}')
fi
source_kind=manual
if [[ -n "$resume" ]]; then
    source_kind=watchdog
    [[ -z "$from_job" ]] || source_kind=batch
fi
entry=$(jq -c --arg source "$source_kind" '. + {source:$source, submitted_at:(now|todate), job_id:null}' <<< "$entry")
pending=$(jq -c --argjson entry "$entry" '.pending = $entry' <<< "$previous")
save_submission "$pending"
if ! receipt=$("${command[@]}"); then
    save_submission "$previous"
    exit 1
fi
job_id=${receipt%%;*}
[[ "$job_id" =~ ^[0-9]+$ ]] || die "Unexpected sbatch receipt: $receipt"
accepted=$(jq -c --arg id "$job_id" '.history += [.pending | .job_id = $id] | del(.pending)' <<< "$pending")
save_submission "$accepted"
if [[ -n "$force" ]]; then
    rm -f -- "$output/DONE" "$output/FAILED" "$output/resubmits.json"
fi
printf 'Submitted %s as job %s\n' "$job_name" "$job_id"
