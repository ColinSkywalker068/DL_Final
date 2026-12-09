#!/usr/bin/env python3
"""Mine replica partners from frozen train-window embeddings."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from physics_jepa.v2_1.replicas import mine_partners, resolve_lda_dims, trajectory_descriptors, trajectory_id


def trajectory_rows(ids):
    trajectories, starts = [], []
    for window in ids.astype(str):
        file, obj, start = window.rsplit(":", 2)
        trajectories.append(trajectory_id(file, int(obj)))
        starts.append(int(start))
    unique, first, codes = np.unique(trajectories, return_index=True, return_inverse=True)
    return unique, first, codes.ravel(), np.array(starts)


def select_partners(features, codes, eligible, counts, k, rng, shuffle):
    n = len(counts)
    if shuffle:
        # Map a uniform sample of n-1 candidates onto indices excluding the query.
        rows = []
        for query in range(n):
            choices = rng.choice(n - 1, k, replace=False)
            rows.append(choices + (choices >= query))
        return np.stack(rows)

    descriptors = trajectory_descriptors(features, codes, eligible, counts)
    norm = np.linalg.norm(descriptors, axis=1, keepdims=True)
    unit = np.divide(descriptors, norm, out=np.zeros_like(descriptors), where=norm > 0)
    order = rng.permutation(n)
    scores = unit @ unit[order].T
    scores[order, np.arange(n)] = -np.inf
    return order[np.argsort(-scores, axis=1, kind="stable")[:, :k]]


def print_purity(labels, first, codes, neighbors):
    if labels.shape != (len(codes), 2) or not np.isfinite(labels).all():
        raise ValueError("Invalid train labels for purity diagnostics")
    run_labels = labels[first]
    if np.any(labels != run_labels[codes]):
        raise ValueError("A training trajectory has inconsistent labels")
    delta = np.abs(run_labels[:, None, :] - run_labels[neighbors])
    sd = labels.std(axis=0)
    alpha, zeta = np.divide(delta.mean(axis=(0, 1)), sd, out=np.full(2, np.nan), where=sd > 0)
    purity = np.all(delta == 0, axis=-1).mean()
    print(f"pairs={neighbors.size} same_group_rate={purity:.6f} "
          f"mean_abs_delta_alpha_sd={alpha:.6f} mean_abs_delta_zeta_sd={zeta:.6f}")


def write_table(path, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(table, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Stage-1 run directory with eval/development.npz")
    parser.add_argument("--out", type=Path, required=True, help="Output partner-table JSON")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--min-start", type=int, default=20)
    parser.add_argument("--descriptor", choices=("mean", "lda"), default="mean")
    parser.add_argument("--lda-dims", type=int, help="Fisher projection dimensions with --descriptor lda (default: 8)")
    parser.add_argument("--shuffle-control", action="store_true")
    parser.add_argument("--seed", type=int, default=0, help="Seed for shuffle control and cosine ties")
    args = parser.parse_args()
    if args.k < 1 or args.min_start < 0 or args.seed < 0:
        parser.error("--k must be positive and --min-start and --seed must be nonnegative")

    source = args.run / "eval" / "development.npz"
    with np.load(source, allow_pickle=False) as archive:
        features = archive["X_train"].astype(np.float64)
        ids = archive["ids_train"]
        if (features.ndim != 2 or not features.size or not np.isfinite(features).all()
                or ids.shape != (len(features),) or ids.dtype.kind not in "SU"):
            raise ValueError(f"Invalid train embedding or ID arrays in {source}")
        try:
            lda_dims = resolve_lda_dims(args.descriptor, args.lda_dims, features.shape[1])
        except ValueError as exc:
            parser.error(str(exc))
        trajectories, first, codes, starts = trajectory_rows(ids)
        if args.k >= len(trajectories):
            parser.error(f"--k must be smaller than the number of train trajectories ({len(trajectories)})")
        eligible = starts >= args.min_start
        counts = np.bincount(codes[eligible], minlength=len(trajectories))
        if not counts.all():
            parser.error(f"{np.count_nonzero(counts == 0)} train trajectories have no windows at --min-start or later")
        with threadpool_limits(limits=1):
            if lda_dims is not None and not args.shuffle_control:
                neighbors = np.asarray(mine_partners(
                    codes, starts, features, k=args.k, min_start=args.min_start, metric="cosine",
                    mutual=False, control=False, seed=args.seed, descriptor=args.descriptor, lda_dims=lda_dims,
                ))
            else:
                neighbors = select_partners(features, codes, eligible, counts, args.k,
                                            np.random.default_rng(args.seed), args.shuffle_control)

        meta = {"source_run": str(args.run.resolve()), "k": args.k, "min_start": args.min_start,
                "metric": "uniform-random" if args.shuffle_control else "cosine", "seed": args.seed,
                "created": datetime.now(timezone.utc).isoformat()}
        if lda_dims is not None:
            meta.update(descriptor=args.descriptor, lda_dims=lda_dims)
        run_meta = args.run / "run.json"
        if run_meta.is_file():
            pack_identity = json.loads(run_meta.read_text()).get("pack_identity")
            if pack_identity:
                meta["pack_identity"] = pack_identity
        partners = dict(zip(trajectories.tolist(), trajectories[neighbors].tolist(), strict=True))
        write_table(args.out, {"meta": meta, "partners": partners})
        print(f"Wrote {args.out} (metric={meta['metric']}, trajectories={len(trajectories)}, k={args.k})")
        if "y_train" in archive.files:
            print_purity(archive["y_train"].astype(np.float64), first, codes, neighbors)
        else:
            print("Train labels unavailable for purity diagnostics")


if __name__ == "__main__":
    main()
