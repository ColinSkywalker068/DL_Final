"""Extract the example's native frames and verify them against the train pack."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def example_draw(data, refresh, min_start):
    """Take query 81's first eligible draw in training order after the refresh."""
    with (data / "draws.csv").open(newline="") as handle:
        rows = ({key: (float(value) if key == "partner_probability" else int(value))
                 for key, value in row.items()} for row in csv.DictReader(handle))
        eligible = (row for row in rows if row["update"] > refresh
                    and row["query_trajectory"] == 81 and row["start"] >= min_start)
        return min(eligible, key=lambda row: (row["update"], row["batch_position"]))


def main():
    import h5py
    import numpy as np
    import torch

    from physics_jepa.v1.data import raw_frames, resize_frames
    from physics_jepa.v1.frame_cache import CHUNK_FRAMES
    from physics_jepa.v2_1.data import Pack
    from physics_jepa.v2_1.replicas import train_trajectory_ids

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("train", type=Path, help="Official active_matter/data/train directory")
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()
    train = args.train.resolve(strict=True)
    if train.parts[-3:] != ("active_matter", "data", "train"):
        raise ValueError("Expected the active_matter training split")
    torch.set_num_threads(1)
    pack = Pack(args.pack)
    table = json.loads((args.data / "partners_u3000.json").read_text())
    if pack.identity != table["meta"]["pack_identity"]:
        raise ValueError("Training pack identity differs from the saved table")
    run = json.loads((args.data / "run.json").read_text())
    min_start = run["config"]["sampling"]["replica_mining"]["min_start"]
    draw = example_draw(args.data, table["meta"]["update"], min_start)
    trajectories = [draw[key] for key in ("query_trajectory", "sampled_partner")]
    frames = [draw[key] for key in ("start", "partner_start")]
    if frames[0] != frames[1]:
        raise ValueError("Expected a shared start for the example")
    rows = [pack.meta["splits"]["train"]["trajectories"][i] for i in trajectories]
    packed = pack.memmap("train")
    if packed.dtype != np.float16:
        raise ValueError("Expected the float16 training pack")
    mean = pack.stats["channel_mean"][:, None, None]
    scale = pack.stats["channel_scale"][:, None, None]
    fields, packed_fields, normalized_fields = [], [], []
    errors, field_errors, shard_sizes, rounded_mismatches = [], [], [], []
    pack_error = pack.meta["splits"]["train"]["verification"]["max_abs_error_vs_fp32"]
    for trajectory, frame, (file, obj) in zip(trajectories, frames, rows, strict=True):
        path = (train / file).resolve(strict=True)
        if path.parent != train or path.name != file or path.suffix not in {".h5", ".hdf5"}:
            raise ValueError(f"Expected a training shard in {train}")
        with h5py.File(path, "r") as shard:
            shard_sizes.append(shard["t0_fields/concentration"].shape[0])
            block = frame // CHUNK_FRAMES * CHUNK_FRAMES
            raw = raw_frames(shard, obj, block, min(block + CHUNK_FRAMES, packed.shape[1]))
        if raw.shape[1:] != (packed.shape[2], 256, 256):
            raise ValueError(f"Unexpected native frame shape for {file}:{obj}:{frame}")
        index = frame - block
        fields.append(raw[index].float().numpy().copy())
        normalized = ((resize_frames(raw)[index].float() - mean) / scale).numpy()
        reference = packed[trajectory, frame]
        error = np.abs(normalized - reference.astype(np.float32))
        if not np.isfinite(error).all() or error.max() > pack_error:
            raise ValueError(f"Frame error exceeds the pack's recorded float16 error for {file}:{obj}:{frame}")
        errors.append(error.max().item())
        field_errors.append(error[0].max().item())
        rounded_mismatches.append(int(np.count_nonzero(normalized.astype(np.float16) != reference)))
        normalized_fields.append(normalized.copy())
        packed_fields.append(np.array(reference))
        print(f"Train {file}:{obj}:{frame} (trajectory {trajectory}) | "
              f"max abs error {errors[-1]:.9g} across channels, {field_errors[-1]:.9g} for concentration | "
              f"{rounded_mismatches[-1]} differences after float16 rounding")
    np.savez_compressed(
        args.data / "snapshots.npz",
        raw_fields=np.stack(fields), trajectory=trajectories, frame=frames,
        shard_file=[row[0] for row in rows], object_index=[row[1] for row in rows],
        shard_trajectories=shard_sizes, pack_identity=pack.identity,
        pack_trajectory_ids=train_trajectory_ids(pack),
        channel_mean=mean[:, 0, 0], channel_scale=scale[:, 0, 0],
        packed_fields=np.stack(packed_fields), normalized_fields=np.stack(normalized_fields),
        concentration_max_abs_error=field_errors, all_channels_max_abs_error=errors,
        pack_verification_max_abs_error=pack_error, rounded_mismatches=rounded_mismatches,
        saved_table_sha256=hashlib.sha256((args.data / "partners_u3000.json").read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()
