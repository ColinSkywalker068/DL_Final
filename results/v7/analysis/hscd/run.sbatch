#!/bin/bash
set -euo pipefail
repo=$1
workspace=$2
analysis=$3
source "$repo/scripts/env_setup.sh"
source "$workspace/env/cluster.env"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export HSCD_CODE_COMMIT="$(git rev-parse HEAD)"
python -u -m physics_jepa.v2_1.hierarchy --device cuda --batch-size 4 \
    --manifest "$analysis/runs.json" --pack "$workspace/data/active_matter_v2_1_pack" \
    --output-dir "$analysis/raw" --skip-existing
