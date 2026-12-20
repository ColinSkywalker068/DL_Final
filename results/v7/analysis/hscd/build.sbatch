#!/bin/bash
set -euo pipefail
repo=$1
workspace=$2
analysis=$3
source "$repo/scripts/env_setup.sh"
source "$workspace/env/cluster.env"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
exec {lock}>"$analysis/.report.lock"
flock -x "$lock"
if [[ -s "$analysis/report/VERIFIED" ]]; then
    cat "$analysis/report/VERIFIED"
    exit 0
fi
python -u -c 'import runpy,sys; sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name="__main__")' \
    "$analysis/report.py" "$analysis" "$workspace/logs/hscd-comparison-2026-12-12" "$workspace" \
    | tee "$analysis/verification.log"
