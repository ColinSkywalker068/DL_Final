"""Copy one four-frame clip (all 11 channels, raw values) out of a Well active_matter HDF5 file."""

import argparse
from pathlib import Path

import h5py
import numpy as np


# The loader's channel order: t0, t1, t2 fields, alphabetical inside each group, components row-major.
FIELDS = ("t0_fields/concentration", "t1_fields/velocity", "t2_fields/D", "t2_fields/E")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True, help="active_matter_L_*_zeta_*_alpha_*.hdf5")
    parser.add_argument("--trajectory", type=int, default=0)
    parser.add_argument("--start", type=int, default=40)
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    window = slice(args.start, args.start + args.frames)
    with h5py.File(args.file, "r") as handle:
        parts = [handle[name][args.trajectory, window] for name in FIELDS]
        frames, nx, ny = parts[0].shape
        values = np.concatenate([p.reshape(frames, nx, ny, -1) for p in parts], axis=-1)
        np.savez_compressed(
            args.output,
            values=np.moveaxis(values, -1, 1).astype(np.float32),  # frame, channel, x, y
            time=handle["dimensions/time"][window],
            start=args.start, trajectory=args.trajectory, source=args.file.name,
            alpha=float(handle.attrs["alpha"]), zeta=float(handle.attrs["zeta"]), L=float(handle.attrs["L"]),
        )


if __name__ == "__main__":
    main()
