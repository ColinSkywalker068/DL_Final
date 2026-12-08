#!/bin/bash
#SBATCH --requeue
#SBATCH --signal=B:USR1@180

set -eo pipefail
repo_root=$1
output=$2
export V2_1_NPROC_PER_NODE=$3
shift 3
cd -- "$repo_root"

# A submitter may still be recording the job ID or clearing markers after --force.
# Open for reading and writing so shared and exclusive locks work on NFS.
exec {submission_lock}<>"$output/.submission.lock"
flock -s "$submission_lock"
if [[ -e "$output/DONE" || -e "$output/FAILED" ]]; then
    exit 0
fi
exec {submission_lock}>&-

signals=$(mktemp -d "/scratch/$USER/fall26/logs/.v2_1-${SLURM_JOB_ID}-${SLURM_RESTART_COUNT:-0}.XXXXXX")
export V2_1_STOP_FILE="$signals/stop"
export V2_1_REQUEUE_FILE="$signals/requeue"
caught=0
term_received=0
request_stop() {
    caught=$((caught + 1))
    [[ "$1" != TERM ]] || term_received=1
    touch -- "$V2_1_STOP_FILE"
}
cleanup() {
    rm -f -- "$V2_1_STOP_FILE" "$V2_1_REQUEUE_FILE"
    rmdir -- "$signals"
}
trap 'request_stop USR1' USR1
trap 'request_stop TERM' TERM
trap cleanup EXIT

write_json() {
    local filename=$1 json=$2 temporary
    temporary=$(mktemp "$output/.$filename.XXXXXX")
    if ! printf '%s\n' "$json" >"$temporary" || ! mv -fT -- "$temporary" "$output/$filename"; then
        rm -f -- "$temporary"
        return 1
    fi
}

record_retry_state() {
    local summary
    summary=$(jq -cn --arg job "$SLURM_JOB_ID" --argjson status "$status" --argjson crashes "$1" \
        '{consecutive_crashes:$crashes, last_job_id:$job, last_exit_code:$status, updated_at:(now|todate)}')
    if (( $1 > 3 )); then
        write_json FAILED "$summary"
    fi
    write_json resubmits.json "$summary"
}

replay() {
    scripts/active_matter/submit_v2_1.sh --resume "$output" --from-job "$SLURM_JOB_ID"
}

# The runner sources env_setup.sh and translates the trainer's requeue marker
# into exit 75 after torchrun and all ranks have exited.
bash scripts/active_matter/run_v2_1.sh "$@" &
worker=$!
while true; do
    status=0
    before_wait=$caught
    wait "$worker" || status=$?
    if (( status <= 128 || caught == before_wait )); then
        break
    fi
done

if (( status == 0 )); then
    # The trainer has persisted its terminal checkpoint before torchrun exits.
    # Keep the final train/validation measurements and the runner's stop reason.
    if summary=$(jq -Rnec '
        reduce (inputs | fromjson?) as $row ({};
            if ($row.event == "train" or $row.event == "validation" or $row.event == "stop")
            then .[$row.event] = $row else . end)
        | select(.stop.reason == "completed" or .stop.reason == "gpu_hour_budget" or .stop.reason == "stop_after")
        | {reason:.stop.reason, update:.stop.update, metrics:., completed_at:(now|todate)}
    ' "$output/training.jsonl"); then
        write_json DONE "$summary"
        record_retry_state 0
        exit 0
    fi
    printf '%s\n' 'Trainer exited without a terminal metrics record.' >&2
    status=1
fi

if (( status == 75 || caught > 0 )); then
    record_retry_state 0
    state=RUNNING
    if (( term_received )); then
        state=$(squeue --noheader --jobs="$SLURM_JOB_ID" --format='%T') || state=
    fi
    if [[ "$state" == RUNNING ]] && scontrol requeue "$SLURM_JOB_ID"; then
        exit 0
    fi
    replay
    exit 0
fi

crashes=0
if [[ -e "$output/resubmits.json" ]]; then
    crashes=$(jq -er '.consecutive_crashes' "$output/resubmits.json")
fi
crashes=$((crashes + 1))
record_retry_state "$crashes"
if (( crashes > 3 )); then
    printf 'Stopping after %s consecutive trainer crashes.\n' "$crashes" >&2
else
    replay
fi
exit "$status"
