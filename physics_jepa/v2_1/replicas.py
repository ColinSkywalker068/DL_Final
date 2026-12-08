"""Train trajectory IDs, replica partner mining and diagnostic table loading."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler
from torch import distributed as dist


def trajectory_id(file, obj):
    """Identify a pack (shard, object index) without exporting its shard name."""
    return sha256(f"{file}:{obj}".encode()).hexdigest()


def train_trajectory_ids(pack):
    entry = pack.meta["splits"]["train"]
    ids = [trajectory_id(*pair) for pair in entry["trajectories"]]
    if len(ids) != entry["shape"][0] or len(set(ids)) != len(ids):
        raise ValueError("Invalid training pack trajectory index")
    return ids


def mine_partners(trajectory_ids, starts, embeddings, *, k, min_start, metric, mutual, control, seed, fallback="top1"):
    """Find distinct partners in train pack order using only unlabeled window encodings."""
    features = np.asarray(embeddings, dtype=np.float64)
    if (features.ndim != 2 or not features.size or not np.isfinite(features).all()
            or trajectory_ids.shape != (len(features),) or starts.shape != (len(features),)):
        raise ValueError("Invalid train window IDs, starts or embeddings for replica mining")
    # Trajectory IDs are contiguous indices into the train frame pack.
    n = len(np.unique(trajectory_ids))
    if n < 2 or trajectory_ids.min() != 0 or trajectory_ids.max() != n - 1:
        raise ValueError("Replica mining requires at least two indexed training trajectories")
    eligible = starts >= min_start
    counts = np.bincount(trajectory_ids[eligible], minlength=n)
    if not counts.all():
        raise ValueError(f"Every training trajectory needs a replica mining window at start >= {min_start}")
    z = StandardScaler().fit(features).transform(features[eligible])
    means = np.zeros((n, features.shape[1]))
    np.add.at(means, trajectory_ids[eligible], z)
    means /= counts[:, None]

    if metric == "cosine":
        norm = np.linalg.norm(means, axis=1, keepdims=True)
        unit = np.divide(means, norm, out=np.zeros_like(means), where=norm > 0)
        scores = unit @ unit.T
    else:
        scores = -euclidean_distances(means, squared=True)
    np.fill_diagonal(scores, -np.inf)
    rng = np.random.default_rng(seed)
    # Resolve equal scores without preferring pack order, which can correlate with the physics.
    order = rng.permutation(n)
    top = order[np.argsort(-scores[:, order], axis=1, kind="stable")[:, :min(k, n - 1)]].tolist()
    if mutual:
        reciprocal = [[j for j in neighbors if i in top[j]] for i, neighbors in enumerate(top)]
        if fallback == "top1":
            reciprocal = [matches or neighbors[:1] for matches, neighbors in zip(reciprocal, top, strict=True)]
        top = reciprocal
    if control:
        choices = [rng.choice(n - 1, len(neighbors), replace=False) for neighbors in top]
        top = [(row + (row >= i)).tolist() for i, row in enumerate(choices)]
    return tuple(tuple(neighbors) for neighbors in top)


def broadcast_partners(partners, world_size):
    if world_size == 1:
        return partners
    payload = [partners]
    dist.broadcast_object_list(payload, src=0)
    return payload[0]


def load_replica_partners(path, pack):
    raw = Path(path).read_bytes()
    table = json.loads(raw)
    if (not isinstance(table, dict) or not isinstance(table.get("meta"), dict)
            or not isinstance(table.get("partners"), dict)):
        raise ValueError("Replica table requires meta and partners mappings")
    identity = table["meta"].get("pack_identity")
    if identity is not None and identity != pack.identity:
        raise ValueError("Replica table pack identity differs from the training pack")

    ids = {key: index for index, key in enumerate(train_trajectory_ids(pack))}
    partners = table["partners"]
    if partners.keys() - ids.keys():
        raise ValueError("Replica table contains unknown source trajectory IDs")
    if ids.keys() - partners.keys():
        raise ValueError("Replica table is missing training trajectories")
    resolved = []
    for key in ids:
        neighbors = partners[key]
        if not isinstance(neighbors, list) or not neighbors:
            raise ValueError(f"Replica trajectory {key} must have a non-empty partner list")
        if any(not isinstance(other, str) or other not in ids for other in neighbors):
            raise ValueError(f"Replica trajectory {key} has unknown partner IDs")
        if key in neighbors:
            raise ValueError(f"Replica trajectory {key} has a self-partner")
        if len(neighbors) != len(set(neighbors)):
            raise ValueError(f"Replica trajectory {key} must have distinct partners")
        resolved.append(tuple(ids[other] for other in neighbors))
    return tuple(resolved), sha256(raw).hexdigest()
