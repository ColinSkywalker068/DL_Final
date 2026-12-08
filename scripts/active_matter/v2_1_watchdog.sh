#!/bin/bash
set -eo pipefail

script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export USER="${USER:-$(id -un)}"
workspace="/scratch/$USER/fall26"
root="$workspace/checkpoints/active_matter_v2_1"
log="$workspace/logs/v2_1_watchdog.log"
mode= default_root=1

while (( $# )); do
    case "$1" in
        --dry-run) mode=$1; shift ;;
        --output-root)
            [[ "$#" -ge 2 && "$2" == /* ]] || { printf '%s\n' 'Pass an absolute --output-root' >&2; exit 2; }
            root=${2%/}
            default_root=
            shift 2
            ;;
        --help)
            printf 'Usage: %s [--dry-run [--output-root DIR]]\n' "$0"
            exit 0
            ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
done
[[ -n "$default_root" || -n "$mode" ]] || { printf '%s\n' '--output-root requires --dry-run' >&2; exit 2; }

if [[ -z "$mode" ]]; then
    mkdir -p -- "$workspace/logs"
fi
status=0
shopt -s nullglob
for record in "$root"/*/submission.json; do
    output=${record%/submission.json}
    [[ ! -e "$output/DONE" && ! -e "$output/FAILED" ]] || continue
    if ! jq -e '.pending != null or (.history | length > 0)' "$record" >/dev/null; then
        continue
    fi
    # The launcher checks the queue inside the same lock used by competing retries.
    # A recovery request for an already queued experiment reports no action.
    options=(--resume "$output")
    [[ -z "$mode" ]] || options+=("$mode")
    if result=$("$script_dir/submit_v2_1.sh" "${options[@]}" 2>&1); then
        [[ -n "$result" ]] || continue
    else
        status=1
        result="Recovery failed for ${output##*/}: $result"
    fi
    if [[ -n "$mode" ]]; then
        printf '%s\n' "$result"
    else
        printf '[%s] %s\n' "$(date -Is)" "$result" >>"$log"
    fi
done
exit "$status"
