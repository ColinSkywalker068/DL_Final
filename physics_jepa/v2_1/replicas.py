"""Train trajectory IDs, replica partner mining and diagnostic table loading."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler
from torch import distributed as dist


def soft_temperature(soft, prefix):
    if not isinstance(soft, dict) or soft.keys() != {"temperature"}:
        raise ValueError(f"{prefix} must specify temperature")
    tau = soft["temperature"]
    if type(tau) not in (int, float) or not 0 < tau < float("inf"):
        raise ValueError(f"{prefix}.temperature must be a positive finite number")
    return tau


@dataclass(frozen=True)
class SoftPartnerTable:
    neighbors: tuple[tuple[int, ...], ...]
    similarities: tuple[tuple[float, ...], ...]
    temperature: float

    def probabilities(self, index):
        scores = np.asarray(self.similarities[index], dtype=np.float64)
        # Very small temperatures can drive nonmaximal logits to -inf.
        with np.errstate(over="ignore", under="ignore"):
            weights = np.exp((scores - scores.max()) / self.temperature)
        return weights / weights.sum()

    def mean_entropy(self):
        total = 0.0
        for index, row in enumerate(self.neighbors):
            if len(row) > 1:
                probabilities = self.probabilities(index)
                positive = probabilities[probabilities > 0]
                total -= float(positive @ np.log(positive))
        return total / len(self.neighbors)


def top1_partner_overlap(previous, current):
    if previous is None:
        return None

    def top1(table):
        if isinstance(table, SoftPartnerTable):
            return (row[np.argmax(scores)] if row else None
                    for row, scores in zip(table.neighbors, table.similarities, strict=True))
        return (row[0] if row else None for row in table)

    matches = [before is not None and before == after
               for before, after in zip(top1(previous), top1(current), strict=True)]
    return sum(matches) / len(matches)


def trajectory_id(file, obj):
    """Identify a pack (shard, object index) without exporting its shard name."""
    return sha256(f"{file}:{obj}".encode()).hexdigest()


def train_trajectory_ids(pack):
    entry = pack.meta["splits"]["train"]
    ids = [trajectory_id(*pair) for pair in entry["trajectories"]]
    if len(ids) != entry["shape"][0] or len(set(ids)) != len(ids):
        raise ValueError("Invalid training pack trajectory index")
    return ids


def resolve_lda_dims(descriptor, lda_dims, latent_dim):
    if descriptor not in ("mean", "lda"):
        raise ValueError("descriptor must be mean or lda")
    if descriptor == "mean":
        if lda_dims is not None:
            raise ValueError("lda_dims requires descriptor=lda")
        return None
    if lda_dims is None:
        lda_dims = 8
    if type(lda_dims) is not int or not 1 <= lda_dims <= latent_dim:
        raise ValueError(f"lda_dims must be an integer between 1 and the latent dimension ({latent_dim})")
    return lda_dims


def trajectory_descriptors(features, codes, eligible, counts, lda_dims=None):
    """Compute late-window means, optionally projected onto Fisher directions."""
    z = StandardScaler().fit(features).transform(features[eligible])
    eligible_codes = codes[eligible]
    means = np.zeros((len(counts), features.shape[1]))
    np.add.at(means, eligible_codes, z)
    means /= counts[:, None]
    if lda_dims is None:
        return means

    residuals = z - means[eligible_codes]
    within = residuals.T @ residuals / len(z)
    centered = means - means.mean(axis=0)
    between = centered.T @ centered / len(means)
    eigenvalues, eigenvectors = np.linalg.eigh(within)
    if eigenvalues[-1] > 0:
        floor = eigenvalues[-1] * 1e-6
        whiten = (eigenvectors * np.maximum(eigenvalues, floor) ** -0.5) @ eigenvectors.T
    else:
        # With no variation within trajectories, use the between covariance directly.
        whiten = np.eye(features.shape[1])
    _, directions = np.linalg.eigh(whiten @ between @ whiten)
    return means @ whiten @ directions[:, -lda_dims:][:, ::-1]


def mine_partners(trajectory_ids, starts, embeddings, *, k, min_start, metric, mutual, control, seed,
                  fallback="top1", descriptor="mean", lda_dims=None, soft=None):
    """Find distinct partners in train pack order using only unlabeled window encodings."""
    tau = None
    if soft is not None:
        tau = soft_temperature(soft, "soft")
        if k < 2:
            raise ValueError("soft replica mining requires k >= 2")
    features = np.asarray(embeddings, dtype=np.float64)
    if (features.ndim != 2 or not features.size or not np.isfinite(features).all()
            or trajectory_ids.shape != (len(features),) or starts.shape != (len(features),)):
        raise ValueError("Invalid train window IDs, starts or embeddings for replica mining")
    lda_dims = resolve_lda_dims(descriptor, lda_dims, features.shape[1])
    # Trajectory IDs are contiguous indices into the train frame pack.
    n = len(np.unique(trajectory_ids))
    if n < 2 or trajectory_ids.min() != 0 or trajectory_ids.max() != n - 1:
        raise ValueError("Replica mining requires at least two indexed training trajectories")
    eligible = starts >= min_start
    counts = np.bincount(trajectory_ids[eligible], minlength=n)
    if not counts.all():
        raise ValueError(f"Every training trajectory needs a replica mining window at start >= {min_start}")
    descriptors = trajectory_descriptors(features, trajectory_ids, eligible, counts, lda_dims)

    if metric == "cosine" or tau is not None:
        norm = np.linalg.norm(descriptors, axis=1, keepdims=True)
        unit = np.divide(descriptors, norm, out=np.zeros_like(descriptors), where=norm > 0)
    if metric == "cosine":
        scores = unit @ unit.T
    else:
        scores = -euclidean_distances(descriptors, squared=True)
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
    neighbors = tuple(tuple(row) for row in top)
    if tau is None:
        return neighbors
    similarities = tuple(
        tuple(np.clip(scores[i, row] if metric == "cosine" else unit[list(row)] @ unit[i], -1, 1).tolist())
        for i, row in enumerate(neighbors)
    )
    return SoftPartnerTable(neighbors, similarities, tau)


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
    tau = None
    if "soft" in table["meta"] or "cosine_similarities" in table:
        tau = soft_temperature(table["meta"].get("soft"), "Replica table meta.soft")
        scores = table.get("cosine_similarities")
        if not isinstance(scores, dict) or scores.keys() != partners.keys():
            raise ValueError("Replica table cosine_similarities must cover all partner rows")
    resolved = []
    similarities = []
    for key in ids:
        neighbors = partners[key]
        if not isinstance(neighbors, list) or (tau is None and not neighbors):
            raise ValueError(f"Replica trajectory {key} must have a non-empty partner list")
        if any(not isinstance(other, str) or other not in ids for other in neighbors):
            raise ValueError(f"Replica trajectory {key} has unknown partner IDs")
        if key in neighbors:
            raise ValueError(f"Replica trajectory {key} has a self-partner")
        if len(neighbors) != len(set(neighbors)):
            raise ValueError(f"Replica trajectory {key} must have distinct partners")
        resolved.append(tuple(ids[other] for other in neighbors))
        if tau is not None:
            row = scores[key]
            if (not isinstance(row, list) or len(row) != len(neighbors)
                    or any(type(score) not in (int, float) or not -1 <= score <= 1 for score in row)):
                raise ValueError(f"Replica trajectory {key} must have one cosine similarity per partner in [-1, 1]")
            similarities.append(tuple(row))
    result = tuple(resolved) if tau is None else SoftPartnerTable(tuple(resolved), tuple(similarities), tau)
    return result, sha256(raw).hexdigest()
