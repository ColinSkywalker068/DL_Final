"""Check the raw-unit augmentations against the V2.1 training transforms."""

import ast
import sys

sys.dont_write_bytecode = True

import numpy as np

from augment import CLIP_PATH, d4, shift


REPO = CLIP_PATH.parents[3] / "wt-v63"
SHIFTS = ((96, 64), (0, 173), (-37, 293))


def source_members(path, names, **dependencies):
    """Load unchanged repository definitions when unrelated imports are missing."""
    source = ast.parse(path.read_text(), filename=str(path))
    keep = []
    for node in source.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            keep.append(node)
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in names for target in node.targets
        ):
            keep.append(node)
    module = ast.Module(body=keep, type_ignores=[])
    exec(compile(module, str(path), "exec"), dependencies)
    return tuple(dependencies[name] for name in names)


def torch_references(torch):
    sys.path.insert(0, str(REPO))
    try:
        from physics_jepa.v2_1.d4 import D4Transform, channel_action
        from physics_jepa.v2_1.data import PackedSplit
    except ModuleNotFoundError as error:
        print(f"Repository dependency {error.name!r} absent. Loading unchanged source definitions.")
        package = REPO / "physics_jepa"
        (frames,) = source_members(package / "v1/data.py", ("FRAMES",))
        (PackedSplit,) = source_members(package / "v2_1/data.py", ("PackedSplit",), torch=torch, FRAMES=frames)
        D4Transform, channel_action, _ = source_members(
            package / "v2_1/d4.py", ("D4Transform", "channel_action", "D4_ORDER"), torch=torch,
        )
    print(f"Torch {torch.__version__} on CPU ({sys.executable})")
    device = torch.device("cpu")

    def reference_shift(clip, dx, dy):
        packed = PackedSplit.from_tensor(torch.from_numpy(clip[None]))
        return packed.clips([[0, 0, dx, dy]])[0].transpose(0, 1).numpy()

    def reference_d4(clip, group):
        # Identity normalization makes D4Transform operate directly on physical values.
        stats = {"channel_mean": torch.zeros(11, device=device), "channel_scale": torch.ones(11, device=device)}
        transform = D4Transform(clip.shape[-1], stats, device)
        return transform(torch.from_numpy(clip[None]).transpose(1, 2), [group])[0].transpose(0, 1).numpy()

    return reference_shift, reference_d4, channel_action


def gather(clip, indices):
    return clip.reshape(*clip.shape[:-2], -1)[..., indices].reshape(clip.shape)


def numpy_reference_shift(clip, dx, dy):
    nx, ny = clip.shape[-2:]
    x, y = np.divmod(np.arange(nx * ny), ny)
    return gather(clip, ((x - dx) % nx) * ny + (y - dy) % ny)


def numpy_reference_d4(clip, group):
    reflected, k = divmod(group, 4)
    matrix = np.linalg.matrix_power(np.array([[0, -1], [1, 0]]), k)
    if reflected:
        matrix = np.diag([-1, 1]) @ matrix

    # Invert the map on centered pixel coordinates, doubled to keep indices integral.
    size = clip.shape[-1]
    output = np.indices((size, size)).reshape(2, -1)
    sx, sy = (matrix.T @ (2 * output - (size - 1)) + (size - 1)) // 2
    spatial = gather(clip, sx * size + sy)
    basis = matrix.astype(clip.dtype)
    result = spatial.copy()
    result[:, 1:3] = np.einsum("ij,tjxy->tixy", basis, spatial[:, 1:3])
    for start in (3, 7):
        tensor = spatial[:, start:start + 4].reshape(-1, 2, 2, size, size)
        result[:, start:start + 4] = np.einsum("ij,tjlxy,kl->tikxy", basis, tensor, basis).reshape(
            -1, 4, size, size,
        )
    return result


def check_periodicity(clip):
    c = clip[:, 0]
    for axis, name in ((1, "x"), (2, "y")):
        seam = np.abs(c.take(0, axis) - c.take(-1, axis)).mean(axis=1)
        interior = np.abs(np.diff(c, axis=axis)).mean(axis=(1, 2))
        ratio = seam / interior
        assert np.all((0.5 <= ratio) & (ratio <= 2)), f"Unexpected {name} seam: {ratio}"
        print(f"{name} wrap/interior mean jump by frame: " + ", ".join(f"{r:.3f}×" for r in ratio))


def main():
    with np.load(CLIP_PATH, allow_pickle=False) as source:
        clip = source["values"]
    assert clip.shape == (4, 11, 256, 256) and clip.dtype == np.float32

    try:
        import torch
    except ImportError:
        print("Torch unavailable in this interpreter. Using independent NumPy flattened gathers and D4 matrices.")
        reference_shift, reference_d4, channel_action = numpy_reference_shift, numpy_reference_d4, None
    else:
        torch.set_num_threads(1)
        reference_shift, reference_d4, channel_action = torch_references(torch)

    original_sorted = np.sort(clip[:, 0].reshape(len(clip), -1), axis=1)
    # Distinct channel values expose permutations even when real tensor components match.
    coded = np.arange(1, 1 + 11 * 3 * 3, dtype=np.float32).reshape(1, 11, 3, 3)
    channel_codes = np.broadcast_to(coded[:, :, :1, :1], coded.shape)
    for group in range(8):
        actual = d4(clip, group)
        np.testing.assert_array_equal(actual, reference_d4(clip, group), err_msg=f"D4 g={group}")
        np.testing.assert_array_equal(d4(coded, group), reference_d4(coded, group), err_msg=f"Coded D4 g={group}")
        if channel_action is not None:
            reflected, k = divmod(group, 4)
            source, signs = channel_action(k, reflected)
            np.testing.assert_array_equal(d4(channel_codes, group)[0, :, 0, 0], coded[0, source, 0, 0] * signs)
        np.testing.assert_array_equal(np.sort(actual[:, 0].reshape(len(clip), -1), axis=1), original_sorted)

    for dx, dy in SHIFTS:
        actual = shift(clip, dx, dy)
        np.testing.assert_array_equal(actual, reference_shift(clip, dx, dy), err_msg=f"Shift {(dx, dy)}")
        np.testing.assert_array_equal(np.sort(actual[:, 0].reshape(len(clip), -1), axis=1), original_sorted)

    print("Exact match for 8 D4 groups and 3 shifts across all 11 channels and 4 frames.")
    print("Sorted concentration values identical for every tested transform and frame.")
    check_periodicity(clip)


if __name__ == "__main__":
    main()
