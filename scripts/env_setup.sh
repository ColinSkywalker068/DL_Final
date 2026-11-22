#!/bin/bash
# Shared setup for the launch scripts.
_dl_final_setup() {
    local repo_root workspace env_bin
    repo_root=$(CDPATH= builtin cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P) || return
    cd -- "$repo_root" || return

    workspace=$(CDPATH= builtin cd -- "$repo_root/../.." && pwd -P) || return
    env_bin="$workspace/env/DL_Final/bin"
    if [[ ${DL_FINAL_CONTAINER:-} != 1 && -x "$env_bin/dl-final" ]]; then
        case ":$PATH:" in
            *":$env_bin:"*) ;;
            *) export PATH="$env_bin:$PATH" ;;
        esac
    fi
    if [[ ${_DL_FINAL_DEFAULT_DATA:-} == 1 && ${THE_WELL_DATA_DIR:-} == "$workspace/data" ]]; then
        THE_WELL_DATA_DIR="$workspace/data/the_well"
    fi
    export THE_WELL_DATA_DIR="${THE_WELL_DATA_DIR:-$workspace/data/the_well}"
}

if ! _dl_final_setup; then
    unset -f _dl_final_setup
    return 1
fi
unset -f _dl_final_setup
