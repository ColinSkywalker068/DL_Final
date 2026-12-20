#!/bin/bash
#SBATCH --requeue

set -euo pipefail
repo_root=$1
run=$2
workspace=$3
expected_update=$4

jq -e --argjson update "$expected_update" '.update == $update' "$run/DONE" >/dev/null
source "$repo_root/scripts/env_setup.sh"
source "$workspace/env/cluster.env"
export WANDB_MODE="${WANDB_MODE:-offline}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export HSCD_CODE_COMMIT="$(git rev-parse HEAD)"

checkpoint="$run/best-encoder.pth"
label=${run##*/}
seed=$(jq -er '.config.seed' "$run/run.json")
pack=$(jq -er '.pack' "$run/run.json")
digest=$(sha256sum < "$checkpoint")
digest=${digest%% *}
output="$run/eval/hscd"
mkdir -p -- "$output"
manifest=$(mktemp "$output/.manifest.XXXXXX.json")
trap 'rm -f -- "$manifest"' EXIT
jq -n --arg run_label "$label" --arg checkpoint "$checkpoint" --argjson seed "$seed" \
    '[{label:$run_label, family:"RhoReg V7 ablation", seed:$seed, checkpoint:$checkpoint}]' > "$manifest"

python -u -m physics_jepa.v2_1.hierarchy \
    --device cpu --batch-size 4 --manifest "$manifest" --pack "$pack" \
    --output-dir "$output" --skip-existing
jq -e --arg digest "$digest" \
    '.checkpoint_sha256 == $digest and .sampling.trajectories == 175 and .sampling.views_per_clip == 4 and .sampling.starts_per_trajectory == 74' \
    "$output/$label/hierarchy.json" >/dev/null
[[ $(sha256sum < "$checkpoint") == "$digest  -" ]]
