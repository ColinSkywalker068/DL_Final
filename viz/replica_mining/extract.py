"""Align development train embeddings to the pack and export post-hoc labels."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile

import h5py
import numpy as np
import torch

from physics_jepa.v2_1.replicas import train_trajectory_ids
from physics_jepa.v2_1.data import Pack


def posthoc_labels(train_dir, trajectories):
    shard_labels = {}
    rows = []
    for index, (filename, obj) in enumerate(trajectories):
        if filename not in shard_labels:
            path = train_dir / filename
            if path.parent != train_dir or path.suffix not in {".h5", ".hdf5"}:
                raise ValueError(f"Invalid training shard {path}")
            with h5py.File(path, "r") as shard:
                labels = tuple(float(shard.attrs[key]) for key in ("alpha", "zeta"))
                shard_labels[filename] = labels, int(shard.attrs["n_trajectories"])
        (alpha, zeta), n = shard_labels[filename]
        if not 0 <= obj < n:
            raise ValueError(f"Object {obj} absent from {filename}")
        rows.append({"trajectory": index, "alpha": alpha, "zeta": zeta})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("raw_train", type=Path)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()
    pack = Pack(args.pack)
    train = pack.meta["splits"]["train"]
    table_path = args.run / "replicas/partners_u3000.json"
    table = json.loads(table_path.read_text())
    run_path = args.run / "run.json"
    run = json.loads(run_path.read_text())
    pack_ids = train_trajectory_ids(pack)
    if (pack.identity != table["meta"]["pack_identity"]
            or pack.identity != run["pack_identity"]
            or set(pack_ids) != table["partners"].keys()
            or table["meta"]["update"] != 3000):
        raise ValueError("Pack, run, and saved partner table disagree")

    checkpoint_path = args.run / "best-encoder.pth"
    with checkpoint_path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
        handle.seek(0)
        checkpoint = torch.load(handle, map_location="cpu", weights_only=True)
    receipt = (args.run / "eval/.development.encoder").read_text().strip()
    if (digest != receipt or checkpoint["update"] != table["meta"]["update"]
            or checkpoint["manifest"] != pack.identity or checkpoint["config"] != run["config"]):
        raise ValueError("Development export and refresh checkpoint provenance disagree")

    with np.load(args.run / "eval/development.npz", allow_pickle=False) as archive:
        ids = archive["ids_train"].tolist()
        positions = {key: index for index, key in enumerate(ids)}
        if len(positions) != len(ids) or positions.keys() != set(train["ids"]):
            raise ValueError("Archive and pack train-window IDs disagree")
        order = [positions[key] for key in train["ids"]]
        x = archive["X_train"][order].astype(np.float32, copy=False)
        archive_labels = archive["y_train"][order]

    lookup = {tuple(pair): index for index, pair in enumerate(train["trajectories"])}
    rows = (key.rsplit(":", 2) for key in train["ids"])
    codes, starts = np.array([(lookup[file, int(obj)], int(t)) for file, obj, t in rows], dtype=np.int64).T
    if x.shape != (12950, run["config"]["model"]["latent_dim"]) or not np.isfinite(x).all():
        raise ValueError("Unexpected train embedding shape or nonfinite values")

    labels = posthoc_labels(args.raw_train, train["trajectories"])
    expected = np.asarray([(r["alpha"], r["zeta"]) for r in labels])
    np.testing.assert_array_equal(archive_labels, expected[codes])
    args.data.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.data / "embeddings.npz", X_train=x, trajectory=codes, start=starts,
        pack_identity=pack.identity, pack_dtype=pack.meta["dtype"],
        pack_max_abs_frame_error_vs_fp32=train["verification"]["max_abs_error_vs_fp32"],
        development_checkpoint_sha256=digest, development_checkpoint_update=checkpoint["update"],
    )
    (args.data / "labels_posthoc.json").write_text(json.dumps(labels, indent=2, allow_nan=False) + "\n")
    copyfile(table_path, args.data / table_path.name)
    copyfile(run_path, args.data / run_path.name)
    print(f"Pack/table/run identity {pack.identity}; {x.shape} {x.dtype}; {len(labels)} training trajectories")
    print(f"Development receipt matches checkpoint update {checkpoint['update']} ({digest})")
    print(f"Raw training HDF5 labels agree for all {len(codes)} archive rows")


if __name__ == "__main__":
    main()
