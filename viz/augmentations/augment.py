"""Raw-unit augmentations for arrays shaped [..., 11, x, y]."""

from pathlib import Path

import numpy as np


CLIP_PATH = Path(__file__).resolve().parents[1] / "clip_stack/clip.npz"


def shift(values, dx, dy):
    """Roll both spatial axes by the same offsets for every frame and channel."""
    return np.roll(values, (dx, dy), axis=(-2, -1))


def d4(values, group):
    """Rotate, optionally reflect x, and transform vector and tensor components."""
    if not 0 <= group < 8:
        raise ValueError("D4 group ID must be in 0–7")
    if values.shape[-3] != 11 or values.shape[-2] != values.shape[-1]:
        raise ValueError("D4 requires 11 channels and a square spatial grid")

    reflected, k = divmod(group, 4)
    spatial = np.rot90(values, k, axes=(-2, -1))
    axes, signs = (
        ((0, 1), (1, 1)),
        ((1, 0), (-1, 1)),
        ((0, 1), (-1, -1)),
        ((1, 0), (1, -1)),
    )[k]
    if reflected:
        spatial = np.flip(spatial, axis=-2)
        signs = (-signs[0], signs[1])

    # For a signed permutation R, each tensor component of R T R^T reads one source.
    tensor_axes = [2 * a + b for a in axes for b in axes]
    tensor_signs = [a * b for a in signs for b in signs]
    channels = [0, *(1 + a for a in axes), *(3 + a for a in tensor_axes), *(7 + a for a in tensor_axes)]
    factors = np.array([1, *signs, *tensor_signs, *tensor_signs], dtype=values.dtype)
    return np.take(spatial, channels, axis=-3) * factors[:, None, None]
