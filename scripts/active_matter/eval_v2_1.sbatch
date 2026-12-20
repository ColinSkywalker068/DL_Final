#!/bin/bash
#SBATCH --requeue

set -eo pipefail
repo_root=$1
run=$2
pairs=$3
workspace=$4
device=${5:-cuda}
expected_update=${6:-}

if [[ -n "$expected_update" ]]; then
    jq -e --argjson update "$expected_update" '.update == $update' "$run/DONE" >/dev/null
fi

source "$repo_root/scripts/env_setup.sh"
source "$workspace/env/cluster.env"
export WANDB_MODE="${WANDB_MODE:-offline}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

eval_dir="$run/eval"
mkdir -p -- "$eval_dir"
exec {lock}>"$eval_dir/.eval.lock"
flock -x "$lock"

# The trainer publishes best-encoder.pth with atomic replacement. Pin it
# so a retry or an update during evaluation cannot mix two encoders.
stage=$(mktemp -d "$eval_dir/.eval.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
ln -- "$run/best-encoder.pth" "$stage/best-encoder.pth"
checkpoint="$stage/best-encoder.pth"
digest=$(sha256sum < "$checkpoint")
digest=${digest%% *}
development="$eval_dir/development.npz"
fingerprint="$eval_dir/fingerprint.json"
panel="$eval_dir/panel_J$pairs.json"
receipt_matches() {
    [[ -r "$1" && "$(< "$1")" == "$digest" ]]
}
write_receipt() {
    printf '%s\n' "$digest" > "$stage/receipt"
    mv -f -- "$stage/receipt" "$1"
}

data="${THE_WELL_DATA_DIR:-$workspace/data/the_well}/active_matter"
raw_split_exists() {
    local found
    [[ -d "$1" ]] || return 1
    found=$(find -L "$1" -maxdepth 1 -type f \( -name '*.h5' -o -name '*.hdf5' \) -print -quit)
    [[ -n "$found" ]]
}

raw_status=unavailable
if [[ -s "$development" && -s "$eval_dir/development.json" ]] &&
        receipt_matches "$eval_dir/.development.encoder"; then
    raw_status=complete
    printf 'Reusing %s\n' "$development"
elif raw_split_exists "$data/data/train" && raw_split_exists "$data/data/valid"; then
    if [[ "$device" == cpu ]]; then
        # CPU allocations can have a small shared-memory filesystem. Load the raw
        # windows in-process to avoid DataLoader worker bus errors.
        python -u -c 'from physics_jepa.v1 import evaluation
from physics_jepa.v2_1.run import main

evaluation.loader_kwargs = lambda workers: {"num_workers": 0}
raise SystemExit(main())' validate --device cpu --threads "${SLURM_CPUS_PER_TASK:-4}" \
            --data "$data" --checkpoint "$checkpoint" --output "$stage/development.npz"
    else
        python -u -m physics_jepa.v2_1.run validate --device "$device" --threads 1 \
            --data "$data" --checkpoint "$checkpoint" --output "$stage/development.npz"
    fi
    mv -f -- "$stage/development.json" "$eval_dir/development.json"
    mv -f -- "$stage/development.npz" "$development"
    write_receipt "$eval_dir/.development.encoder"
    raw_status=complete
else
    printf 'Skipping raw validation: train/valid HDF5 shards are unavailable under %s/data.\n' "$data"
fi
if [[ "$raw_status" == complete ]]; then
    if [[ -s "$fingerprint" ]] && receipt_matches "$eval_dir/.fingerprint.encoder"; then
        printf 'Reusing %s\n' "$fingerprint"
    else
        python -u -m physics_jepa.v2_1.fingerprint "$development" --output "$stage/fingerprint.json"
        mv -f -- "$stage/fingerprint.json" "$fingerprint"
        write_receipt "$eval_dir/.fingerprint.encoder"
    fi
fi
if [[ "$raw_status" == complete && ! -s "$eval_dir/official_val.txt" ]]; then
    printf '%s\n' 'Using development.json for validation MSE. The unmodified score.py CLI requires the test split even in validation mode.'
fi

if [[ -s "$panel" ]] && receipt_matches "$eval_dir/.panel_J$pairs.encoder"; then
    printf 'Reusing %s\n' "$panel"
else
    pack=${V2_1_PACK:-}
    if [[ -z "$pack" && -r "$run/run.json" ]]; then
        pack=$(jq -r '.pack // empty' "$run/run.json")
    fi
    pack=${pack:-$workspace/data/active_matter_v2_1_pack}
    python -u -m physics_jepa.v2_1.panel --device "$device" --split valid --threads 4 \
        --checkpoint "$checkpoint" --pack "$pack" --pairs "$pairs" --output "$stage/panel.json"
    mv -f -- "$stage/panel.json" "$panel"
    write_receipt "$eval_dir/.panel_J$pairs.encoder"
fi

if [[ ! "$checkpoint" -ef "$run/best-encoder.pth" ]]; then
    printf '%s\n' 'The best checkpoint changed during evaluation. Rerun to evaluate the new checkpoint.' >&2
    exit 1
fi
printf 'encoder %s\nraw_validation %s\npanel %s\n' "$digest" "$raw_status" "${panel##*/}" > "$stage/done"
mv -f -- "$stage/done" "$eval_dir/EVAL_DONE"
