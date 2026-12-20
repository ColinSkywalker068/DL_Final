#!/bin/bash
#SBATCH --requeue

set -euo pipefail
repo_root=$1
run=$2
workspace=$3
expected_update=$4

source "$repo_root/scripts/env_setup.sh"
source "$workspace/env/cluster.env"
export WANDB_MODE="${WANDB_MODE:-offline}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

jq -e --argjson update "$expected_update" '.update == $update' "$run/DONE" >/dev/null
data="$THE_WELL_DATA_DIR/active_matter"
eval_dir="$run/eval"
checkpoint="$run/best-encoder.pth"
development="$eval_dir/development.npz"
archive="$run/team.npz"
exec {lock}>"$eval_dir/.official-score.lock"
flock -x "$lock"
digest=$(sha256sum < "$checkpoint")
digest=${digest%% *}
[[ -s "$development" && "$(< "$eval_dir/.development.encoder")" == "$digest" ]]

stage=$(mktemp -d "$eval_dir/.official-score.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
ln -- "$checkpoint" "$stage/best-encoder.pth"
[[ $(sha256sum < "$stage/best-encoder.pth") == "$digest  -" ]]

if [[ -s "$archive" ]]; then
    [[ "$(< "$eval_dir/.official.encoder")" == "$digest" ]]
else
    # Reuse the exact CPU FP32 train/validation embeddings from the development
    # evaluation and encode only the held-out windows with the same checkpoint.
    python -u - "$data" "$stage/best-encoder.pth" "$development" "$stage/team.npz" <<'PY'
import os
import sys
from pathlib import Path

import numpy as np
import torch

from physics_jepa.v1.data import FRAMES, Observations
from physics_jepa.v1.evaluation import extract, write_embedding_archive
from physics_jepa.v1.model import Encoder
from physics_jepa.v1.training import ChannelNormalization, seed_everything
from physics_jepa.v2_1.config import encoder_options

data, checkpoint, development, output = map(Path, sys.argv[1:])
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
device = torch.device("cpu")
saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
config = saved["config"]
seed_everything(config["seed"])
encoder = Encoder(**encoder_options(config["model"])).requires_grad_(False).eval()
encoder.load_state_dict(saved["encoder"])
normalize = ChannelNormalization(saved["stats"], device)

with np.load(development, allow_pickle=False) as cached:
    if int(cached["num_frames"]) != FRAMES:
        raise ValueError("Development archive uses a different clip length")
    splits = {
        split: {
            "embeddings": torch.from_numpy(cached[f"X_{split}"]),
            "labels": torch.from_numpy(cached[f"y_{split}"]),
            "ids": cached[f"ids_{split}"].tolist(),
        }
        for split in ("train", "val")
    }

test = Observations(data, "test", labels=True)
splits["test"], _ = extract(encoder, test, normalize, device, config["train"]["eval_batch"], 0, False)
write_embedding_archive(output, FRAMES, splits)
print(f"Wrote official embedding archive to {output}", flush=True)
PY
    [[ "$checkpoint" -ef "$stage/best-encoder.pth" ]]
    printf '%s\n' "$digest" > "$stage/encoder.sha256"
    mv -f -- "$stage/encoder.sha256" "$eval_dir/.official.encoder"
    mv -f -- "$stage/team.npz" "$archive"
fi

if [[ ! -s "$eval_dir/official_val.txt" ]]; then
    python instructions/score.py --data "$data" "$archive" > "$stage/official_val.txt"
    awk 'NR == 1 && $0 == "MSE on val" {header=1} NR == 3 && NF == 10 && $2 == 4 {score=1}
         END {exit !(header && score)}' "$stage/official_val.txt"
    mv -f -- "$stage/official_val.txt" "$eval_dir/official_val.txt"
fi
cat "$eval_dir/official_val.txt"

if [[ ! -s "$eval_dir/official_test.txt" ]]; then
    python instructions/score.py --test --data "$data" "$archive" > "$stage/official_test.txt"
    read -r archive_hash _ < <(sha256sum "$archive")
    grep -Fq "receipt team.npz  file ${archive_hash:0:12}  score.py " "$stage/official_test.txt"
    mv -f -- "$stage/official_test.txt" "$eval_dir/official_test.txt"
fi
cat "$eval_dir/official_test.txt"
