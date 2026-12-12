#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/e1-matplotlib}"

# Start with the audited, validation-only stage 2 tables. The original table
# builders read source documents and exports outside this analysis directory.
run_stage3() {
    nice /usr/bin/env python3 scripts/correlations.py
    nice /usr/bin/env python3 scripts/sources.py --add-concordance
    for script in twins counterexamples figures key_numbers provenance checks; do
        nice /usr/bin/env python3 "scripts/$script.py"
    done
}

run_stage3
if [[ "${1:-}" == "--verify-reproducibility" ]]; then
    first_hashes="$(/usr/bin/env python3 scripts/checks.py --hash-outputs)"
    run_stage3
    /usr/bin/env python3 scripts/checks.py --compare-hashes "$first_hashes"
fi
