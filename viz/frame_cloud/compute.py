"""Compute raw-window PCA and distances from a V2.1 frame pack on CPU."""

import argparse
import json
from pathlib import Path
import re
import sys


DEFAULT_TRAJECTORIES = [
    ("active_matter_L_10.0_zeta_1.0_alpha_-1.0.hdf5", 0),
    ("active_matter_L_10.0_zeta_17.0_alpha_-5.0.hdf5", 0),
]
GROUP_LABELS = ("original", "rot90", "rot180", "rot270", "flip", "flip_rot90", "flip_rot180", "flip_rot270")
FRAMES = 4


def trajectory_spec(value):
    name, separator, index = value.rpartition(":")
    if not name or not separator or not index.isdecimal():
        raise argparse.ArgumentTypeError("expected NAME:INDEX with a nonnegative index")
    return name, int(index)


def window_starts(value):
    starts = set()
    for item in value.split(","):
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", item.strip())
        if match is None:
            raise argparse.ArgumentTypeError("expected starts such as 66-73 or 66,70,73")
        first = int(match[1])
        last = int(match[2]) if match[2] is not None else first
        if first > last:
            raise argparse.ArgumentTypeError("window ranges must be ascending")
        starts.update(range(first, last + 1))
    return sorted(starts)


def group_ids(value):
    try:
        groups = [int(item) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated D4 group IDs") from exc
    if any(group not in range(len(GROUP_LABELS)) for group in groups) or len(set(groups)) != len(groups):
        raise argparse.ArgumentTypeError("D4 group IDs must be distinct integers from 0 to 7")
    return groups


def compute(args, parser):
    import numpy as np
    import torch

    sys.path.insert(0, str(args.code.resolve()))
    from physics_jepa.v2_1.d4 import D4Transform
    from physics_jepa.v2_1.data import Pack

    torch.set_num_threads(args.threads)
    pack = Pack(args.pack)
    if args.split not in pack.meta["splits"]:
        parser.error(f"unknown pack split {args.split!r}")
    frames = pack.memmap(args.split)
    listed = [tuple(item) for item in pack.meta["splits"][args.split]["trajectories"]]
    starts = args.starts
    if starts[-1] + FRAMES > frames.shape[1]:
        parser.error(f"window starts must be at most {frames.shape[1] - FRAMES} for this pack")
    transform = D4Transform(frames.shape[-1], pack.stats, "cpu")

    vectors, points = [], []
    first, last = starts[0], starts[-1] + FRAMES
    for name, number in args.trajectory:
        if (name, number) not in listed:
            parser.error(f"trajectory {name}:{number} is absent from the {args.split!r} split")
        index = listed.index((name, number))
        block = torch.from_numpy(np.array(frames[index, first:last], dtype=np.float32))
        clips = torch.stack([block[s - first:s - first + FRAMES].transpose(0, 1) for s in starts])
        zeta = float(name.split("zeta_")[1].split("_")[0])
        alpha = float(name.split("alpha_")[1].rsplit(".", 1)[0])
        for group in args.groups:
            out = transform(clips, torch.full((len(starts),), group))
            if group == 0:
                # Check the FP32 round trip through physical units and keep exact pack values.
                drift = (out - clips).abs().max().item()
                if drift > 1e-3:
                    raise RuntimeError(f"identity D4 element drifted by {drift}")
                out = clips
            for start, clip in zip(starts, out):
                vectors.append(clip.flatten())
                points.append({"trajectory": f"{name}:{number}", "alpha": alpha, "zeta": zeta,
                               "start": start, "augmentation": GROUP_LABELS[group]})

    windows = torch.stack(vectors)
    n, dim = windows.shape
    gram = torch.zeros((n, n), dtype=torch.float64)
    for offset in range(0, dim, 262144):
        chunk = windows[:, offset:offset + 262144].double()
        gram += chunk @ chunk.T
    center = torch.eye(n, dtype=torch.float64) - 1.0 / n
    centered = center @ gram @ center
    values, vecs = torch.linalg.eigh(centered)
    values, vecs = values.flip(0).clamp_min(0), vecs.flip(1)
    coords = vecs[:, :3] * values[:3].sqrt()
    diag = gram.diagonal()
    dist = (diag[:, None] + diag[None, :] - 2 * gram).clamp_min(0).sqrt() / dim ** 0.5
    total_variance = values.sum()
    explained = values / total_variance if total_variance > 0 else values

    return {
        "dim": dim, "points": points, "coords": coords.tolist(), "explained": explained.tolist()[:12],
        "rms_distance": dist.tolist(), "rms_norm": (diag.sqrt() / dim ** 0.5).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # With source piped over SSH, use --code or run from the desired checkout.
    repo_root = Path.cwd() if __file__ == "<stdin>" else Path(__file__).resolve().parents[2]
    parser.add_argument("--pack", required=True, type=Path, help="path to the V2.1 frame pack")
    parser.add_argument("--code", type=Path, default=repo_root,
                        help="checkout containing physics_jepa/v2_1 (default: repo root)")
    parser.add_argument("--split", default="train", help="pack split (default: train)")
    parser.add_argument("--trajectory", type=trajectory_spec, action="append", metavar="NAME:INDEX",
                        help="repeat for each trajectory (default: the two trajectories in the README)")
    parser.add_argument("--starts", type=window_starts, default="66-73",
                        help="comma-separated starts or inclusive ranges (default: 66-73)")
    parser.add_argument("--groups", type=group_ids, default="0,1,2,4",
                        help="comma-separated D4 group IDs (default: 0,1,2,4)")
    parser.add_argument("--output", type=Path, help="write JSON to this path (default: stdout)")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads (default: 4)")
    args = parser.parse_args()
    args.trajectory = args.trajectory or DEFAULT_TRAJECTORIES
    if len(set(args.trajectory)) != len(args.trajectory):
        parser.error("trajectories must be distinct")
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not (args.code / "physics_jepa" / "v2_1" / "d4.py").is_file():
        parser.error("--code must point to a checkout containing physics_jepa/v2_1/d4.py")

    data = compute(args, parser)
    if args.output is None:
        json.dump(data, sys.stdout)
    else:
        with args.output.open("w", encoding="utf-8") as target:
            json.dump(data, target)


if __name__ == "__main__":
    main()
