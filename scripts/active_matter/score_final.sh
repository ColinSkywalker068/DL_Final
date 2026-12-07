#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/../env_setup.sh"

python instructions/score.py --test "$@" | awk '
    { print }
    /^usage: score\.py / { help = 1 }
    /^receipt / { received = 1 }
    END { if (!received && !help) exit 1 }
'
