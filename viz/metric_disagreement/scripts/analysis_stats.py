"""Configuration-cluster bootstrap and rank correlations."""

import numpy as np
from scipy import stats

from analysis_common import value

BOOTSTRAPS = 5000


def complete(rows, *fields, positive=()):
    selected = []
    for row in rows:
        nums = [value(row, field) for field in fields]
        if None in nums or any(nums[i] <= 0 for i in positive):
            continue
        selected.append((row, nums))
    if not selected:
        return [], np.empty((len(fields), 0), dtype=float)
    records, numbers = zip(*selected)
    return records, np.asarray(numbers, dtype=float).T


def clustered_weights(rows):
    """Each draw samples C configuration labels uniformly, with replacement."""
    if not rows:
        return np.empty((BOOTSTRAPS + 1, 0))
    _, indices = np.unique([r["config_id"] for r in rows], return_inverse=True)
    n = int(indices.max()) + 1
    draws = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=BOOTSTRAPS)
    draws = np.vstack((np.ones(n), draws))
    return draws[:, indices]


def weighted_ranks(x, w):
    """Average ranks in each expanded bootstrap sample, including ties."""
    order = np.argsort(x, kind="stable")
    cuts = np.r_[0, 1 + np.flatnonzero(np.diff(x[order]))]
    indexes = np.cumsum(np.r_[True, np.diff(x[order]) != 0]) - 1
    mass = np.add.reduceat(w[:, order], cuts, axis=1)
    midranks = np.cumsum(mass, axis=1) - (mass - 1) / 2
    result = np.empty_like(w)
    result[:, order] = midranks[:, indexes]
    return result, np.count_nonzero(mass, axis=1)


def inner(x, y, weights):
    return np.einsum("ij,ij->i", x * weights, y)


def remove_mean(x, weights):
    return x - (np.sum(x * weights, axis=1) / weights.sum(axis=1))[:, None]


def within_groups(x, weights, groups):
    residual = np.empty_like(x)
    for group in sorted(set(groups)):
        idx = np.asarray(groups) == group
        w = weights[:, idx]
        total = w.sum(axis=1)
        mean = divide((x[:, idx] * w).sum(axis=1), total, default=0)
        residual[:, idx] = x[:, idx] - mean[:, None]
    return residual


def divide(a, b, default=np.nan):
    return np.divide(a, b, out=np.full_like(a, default, dtype=float), where=b != 0)


def projection_residual(x, z, weights):
    return x - divide(inner(x, z, weights), inner(z, z, weights), default=0)[:, None] * z


def weighted_corr(x, y, w):
    xx, yy = inner(x, x, w), inner(y, y, w)
    return np.clip(divide(inner(x, y, w), np.sqrt(xx * yy)), -1, 1)


def interval(name, results):
    clean = results[1:][np.isfinite(results[1:])]
    low, high = np.percentile(clean, [2.5, 97.5]) if len(clean) else (None, None)
    return {name: results[0] if np.isfinite(results[0]) else None,
            f"{name}_ci95_low": low, f"{name}_ci95_high": high,
            f"{name}_bootstrap_dropped_share": 1 - len(clean) / BOOTSTRAPS}


def blank_interval(name):
    return dict.fromkeys((name, f"{name}_ci95_low", f"{name}_ci95_high", f"{name}_bootstrap_dropped_share"))


def correlation_intervals(x, y, weights, x_transform, *, groups=None, control=None):
    rx, distinct_x = weighted_ranks(x, weights)
    ry, distinct_y = weighted_ranks(y, weights)
    valid = (distinct_x >= 3) & (distinct_y >= 3)
    valid[0] = True
    x = np.log10(x) if x_transform == "log10" else x
    p = weighted_corr(remove_mean(x, weights), remove_mean(np.log10(y), weights), weights)
    rxc, ryc = remove_mean(rx, weights), remove_mean(ry, weights)
    s = weighted_corr(rxc, ryc, weights)
    p[~valid] = s[~valid] = np.nan
    result = {**interval("pearson", p), **interval("spearman", s)}
    if groups is not None:
        p = weighted_corr(within_groups(rx, weights, groups), within_groups(ry, weights, groups), weights)
        p[~valid] = np.nan
        result.update(interval("partial_spearman", p))
    if control is not None:
        rz, distinct_z = weighted_ranks(control, weights)
        rz = remove_mean(rz, weights)
        p = weighted_corr(projection_residual(rxc, rz, weights), projection_residual(ryc, rz, weights), weights)
        valid_control = distinct_z >= 3
        valid_control[0] = distinct_z[0] >= 2
        p[~(valid & valid_control)] = np.nan
        result.update(interval("partial_spearman", p))
    return result


def concordance(x, y, weights, direction):
    """Score each outcome pair separated by 1.25x; break metric ties with half credit."""
    candidate = y[:, None] >= 1.25 * y[None, :]
    diff = (x[None, :] - x[:, None]) * (1 if direction == "higher" else -1)
    valid_pairs = int(candidate.sum())
    ties = int((candidate & (diff == 0)).sum())
    earned = candidate * ((diff > 0) + 0.5 * (diff == 0))
    denominator = inner(weights @ candidate.astype(float), weights, np.ones_like(weights))
    numerator = inner(weights @ earned, weights, np.ones_like(weights))
    result = divide(numerator, denominator)
    for values in (x, y):
        _, distinct = weighted_ranks(values, weights)
        result[1:][distinct[1:] < 3] = np.nan
    return {"n_pairs": valid_pairs, "n_metric_ties": ties, **interval("concordance", result)}


def simple_spearman(x, y, control=None):
    """Spearman using midranks, optionally residualized on the control midrank."""
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    ranks = stats.rankdata(np.asarray([x, y] if control is None else [x, y, control]), axis=1)
    ranks -= ranks.mean(axis=1, keepdims=True)
    rx, ry = ranks[:2]
    if control is not None:
        if len(x) < 4 or len(set(control)) < 2:
            return None
        z = ranks[2]
        rx = rx - (rx @ z) / (z @ z) * z
        ry = ry - (ry @ z) / (z @ z) * z
    norm = np.linalg.norm(rx) * np.linalg.norm(ry)
    return float(np.clip((rx @ ry) / norm, -1, 1)) if norm > 0 else None
