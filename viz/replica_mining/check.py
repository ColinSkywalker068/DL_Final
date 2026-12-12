"""Independently verify numerical values and data access for the replica-mining slide."""

import ast
import bisect
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def check_label_isolation():
    allowed_imports = {
        "argparse", "json", "pathlib", "numpy", "sklearn.preprocessing",
        "physics_jepa.v2_1.data", "physics_jepa.v2_1.replicas",
    }
    expected_inputs = {"embeddings.npz", "partners_u3000.json", "run.json"}
    checked_inputs = set()
    selection_calls = {
        "figure.py": {
            "first_batch_anchors": {"(data / 'draws.csv').open", "sorted", "int", "csv.DictReader"},
            "select_contrasts": {"np.square", "np.square(z_windows - means[trajectories]).sum",
                                 "np.bincount", "sorted", "np.all", "selected.append", "len", "ValueError"},
        },
        "snapshots.py": {
            "example_draw": {"(data / 'draws.csv').open", "min", "int", "float", "csv.DictReader", "row.items"},
        },
    }
    for filename, functions in selection_calls.items():
        tree = ast.parse((ROOT / filename).read_text())
        for name, calls in functions.items():
            (function,) = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
            assert {ast.unparse(node.func) for node in ast.walk(function) if isinstance(node, ast.Call)} == calls
    for node in ast.walk(ast.parse((ROOT / "mine.py").read_text())):
        if isinstance(node, ast.Import):
            assert set(alias.name for alias in node.names) <= allowed_imports
        elif isinstance(node, ast.ImportFrom):
            assert node.module in allowed_imports
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert "labels" not in node.value
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if isinstance(node.left, ast.Attribute) and ast.unparse(node.left) == "args.data":
                assert isinstance(node.right, ast.Constant)
                if node.right.value != "mined.npz":
                    checked_inputs.add(node.right.value)
        elif isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            assert name not in {"open", "exec", "eval", "__import__", "getattr", "np.fromfile"}
            if name.endswith((".open", ".read_text", ".read_bytes", ".load")):
                assert ast.unparse(node) in {
                    "saved_path.read_text()", "(args.data / 'run.json').read_text()",
                    "np.load(args.data / 'embeddings.npz', allow_pickle=False)",
                }
    assert checked_inputs == expected_inputs


def check_snapshots(snap, values, table, identity, pack_max):
    meta = values["snapshots"]
    raw, packed = snap["raw_fields"], snap["packed_fields"]
    normalized = snap["normalized_fields"]
    assert raw.shape == (2, 11, 256, 256) and raw.dtype == np.float32 and np.isfinite(raw).all()
    assert packed.shape == (2, 11, 224, 224) and packed.dtype == np.float16
    assert normalized.shape == packed.shape
    assert snap["pack_identity"].item() == table["meta"]["pack_identity"] == identity
    assert snap["saved_table_sha256"].item() == hashlib.sha256((DATA / "partners_u3000.json").read_bytes()).hexdigest()
    example = values["example"]
    assert snap["trajectory"].tolist() == meta["trajectory"] == [example["query_trajectory"], example["sampled_partner"]]
    assert snap["frame"].tolist() == meta["frame"] == [example["start"], example["partner_start"]]
    assert meta["shape"] == list(raw.shape[1:])
    assert snap["shard_file"].tolist() == meta["file"]
    assert snap["object_index"].tolist() == meta["object_index"]
    for index, file, obj, count in zip(snap["trajectory"], snap["shard_file"], snap["object_index"],
                                       snap["shard_trajectories"], strict=True):
        assert 0 <= obj < count and Path(file).name == file and file.endswith((".hdf5", ".h5"))
        assert hashlib.sha256(f"{file}:{obj}".encode()).hexdigest() == snap["pack_trajectory_ids"][index]

    # Independent half-pixel bilinear reconstruction in float64, followed by normalization.
    position = (np.arange(packed.shape[-1]) + 0.5) * raw.shape[-1] / packed.shape[-1] - 0.5
    lower = position.astype(int)
    weight = position - lower
    top, bottom = raw[..., lower, :], raw[..., lower + 1, :]
    tl, tr = top[..., lower], top[..., lower + 1]
    bl, br = bottom[..., lower], bottom[..., lower + 1]
    left = (1 - weight[:, None]) * tl + weight[:, None] * bl
    right = (1 - weight[:, None]) * tr + weight[:, None] * br
    resized = (1 - weight) * left + weight * right
    mean, scale = snap["channel_mean"][:, None, None], snap["channel_scale"][:, None, None]
    independent = (resized - mean) / scale
    # Bound float32 roundoff in source coordinates by the adjacent pixel gradients.
    eps = np.finfo(np.float32).eps
    coordinate_error = 2 * eps * (position + 0.5)
    vertical = np.maximum(np.abs(bl - tl), np.abs(br - tr)) * coordinate_error[:, None]
    horizontal = np.maximum(np.abs(tr - tl), np.abs(br - bl)) * coordinate_error
    # Interpolation and normalization also round before the final float16 store.
    amplitude = np.max(np.abs(raw), axis=(0, 2, 3))[:, None, None]
    resize_tolerance = (vertical + horizontal + 4 * eps * amplitude) / scale
    assert np.all(np.abs(independent - normalized) <= resize_tolerance)
    error = np.abs(normalized - packed.astype(np.float32))
    concentration_errors = error[:, 0].max(axis=(1, 2))
    errors = error.max(axis=(1, 2, 3))
    np.testing.assert_array_equal(concentration_errors, snap["concentration_max_abs_error"])
    np.testing.assert_array_equal(concentration_errors, meta["concentration_max_abs_pack_error"])
    np.testing.assert_array_equal(errors, snap["all_channels_max_abs_error"])
    np.testing.assert_array_equal(errors, meta["max_abs_pack_error"])
    assert snap["pack_verification_max_abs_error"].item() == pack_max
    assert np.all(snap["all_channels_max_abs_error"] <= pack_max)
    for frame, (direct, stored) in enumerate(zip(independent, packed, strict=True)):
        toward = np.where(direct < stored, -np.inf, np.inf).astype(np.float16)
        spacing = np.abs(np.nextafter(stored, toward).astype(np.float32) - stored)
        tolerance = resize_tolerance[frame] + spacing / 2
        assert np.all(np.abs(direct - stored) <= tolerance), f"Pack mismatch in snapshot {frame}"
    concentration = np.abs(raw[:, 0] - 1)
    percentiles = [interpolated_quantile(frame, 0.99) for frame in concentration]
    np.testing.assert_allclose(meta["concentration_abs_p99"], percentiles, rtol=0, atol=1e-10)
    assert meta["concentration_factor_limit"] == 1.6
    assert meta["concentration_color_abs_percentile"] == 99.5
    use_concentration = max(percentiles) <= 1.6 * min(percentiles)
    assert meta["shown_channel"] == (0 if use_concentration else 3)
    assert meta["shown_field"] == ("Concentration field" if use_concentration else "Orientation field D_xx")
    rows = meta["contact_sheet_rows"]
    assert [(row["channel"], row["name"], row["component"]) for row in rows] == [
        (0, "c", ""), (1, "v", "x"), (3, "D", "xx"), (4, "D", "xy"),
    ]
    half_span = interpolated_quantile(concentration, 0.995)
    np.testing.assert_allclose(rows[0]["limits"], [1 - half_span, 1 + half_span], rtol=0, atol=1e-10)
    velocity_peak = interpolated_quantile(np.abs(raw[:, 1]), 0.995)
    np.testing.assert_allclose(rows[1]["limits"], [-velocity_peak, velocity_peak], rtol=0, atol=1e-10)
    assert [row["limits"] for row in rows[2:]] == [[0, 1], [-0.5, 0.5]]
    assert [row["ramp"] for row in rows] == ["diverging", "diverging", "sequential", "diverging"]
    return errors


def interpolated_quantile(values, quantile):
    ordered = np.sort(values.ravel())
    return np.interp((ordered.size - 1) * quantile, np.arange(ordered.size), ordered)


def check_windows(archive, raw, trajectory, starts, threshold, ids, anchors, values):
    eligible = starts >= threshold
    np.testing.assert_array_equal(archive["eligible_mask"], eligible)
    codes, eligible_starts = trajectory[eligible], starts[eligible]
    standardized = ((raw - raw.mean(axis=0)) / raw.std(axis=0))[eligible]
    projected = standardized @ archive["projection"]
    np.testing.assert_allclose(standardized, archive["z_eligible"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(projected, archive["projected_windows"][eligible], rtol=0, atol=1e-10)
    grouped = [codes == i for i in range(int(codes.max()) + 1)]
    means_by_space = []
    for key, data, stats_key in (("1", standardized, "z_scored_64d"), ("2", projected, "lda_8d")):
        means = np.stack([data[mask].mean(axis=0) for mask in grouped])
        means_by_space.append(means)
        between = np.var(means, axis=0).sum()
        within = np.square(data - means[codes]).sum() / len(data)
        ratio = between / within
        stats = json.loads((DATA / "stats.json").read_text())["between_within_variance"][stats_key]
        display = values["window_panels"][key]
        np.testing.assert_allclose([ratio, stats["trace_ratio"]], display["variance_ratio"], rtol=1e-12)
        assert display["ratio_text"] == f"{ratio:,.0f}×"
        assert display["input_dimensions"] == data.shape[1] and display["display_dimensions"] == 2
        plotted_means = np.asarray(display["means"])
        center = means[ids].mean(axis=0)
        centered = means[ids] - center
        eig, basis = np.linalg.eigh(centered.T @ centered)
        basis = basis[:, eig.argsort()[-2:]]
        view_means = centered @ basis
        rms = np.sqrt(np.square(view_means).sum() / len(ids))
        normalized_means = view_means / rms
        rotation = np.linalg.lstsq(normalized_means, plotted_means, rcond=None)[0]
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(normalized_means @ rotation, plotted_means, atol=1e-12)
        for index, series in zip(ids, display["windows"], strict=True):
            samples = data[grouped[index]]
            time = eligible_starts[grouped[index]]
            order = time.argsort()
            assert series["trajectory"] == index and series["starts"] == time[order].tolist()
            np.testing.assert_allclose(((samples[order] - center) @ basis @ rotation) / rms,
                                       series["xy"], atol=1e-11)
    _, descriptors = means_by_space
    left, right = [np.array(values["window_panels"][key]["means"]) for key in ("1", "2")]
    cross = left.T @ right
    np.testing.assert_allclose(np.trace(cross), np.linalg.svd(cross, compute_uv=False).sum(), atol=1e-12)
    np.testing.assert_allclose(descriptors, archive["descriptors"], rtol=0, atol=1e-10)
    products = descriptors @ descriptors.T
    norm = np.sqrt(np.diag(products))
    cosine = (products / np.outer(norm, norm)).clip(-1, 1)
    np.testing.assert_allclose(cosine, archive["cosine"], atol=1e-12, rtol=0)

    paths = [series["xy"] for panel in values["window_panels"].values() for series in panel["windows"]]
    points = np.vstack([left, right, *paths])
    limits = values["window_limits"]
    bounds = np.array([limits["x"], limits["y"]])
    np.testing.assert_allclose(bounds.mean(axis=1), (points.min(axis=0) + points.max(axis=0)) / 2)
    np.testing.assert_allclose(np.ptp(bounds, axis=1), 1.16 * np.ptp(points, axis=0).max())
    assert limits["padding"] == 0.08
    panel = values["window_panels"]["1"]
    mark = panel["sampled_window"]
    series = panel["windows"][0]
    assert mark["start"] == values["example"]["start"]
    assert mark["xy"] == series["xy"][series["starts"].index(mark["start"])]

    query = ids[0]
    # Compute the independent contrast ordering from per-trajectory samples.
    temporal = [np.var(standardized[mask], axis=0).sum() for mask in grouped]
    candidate_order = sorted(set(anchors), key=lambda i: (-temporal[i], i))
    candidates = [i for i in candidate_order if i != query and cosine[query, i] < 0.9]
    first = candidates[0]
    second = next(i for i in candidates[1:] if cosine[first, i] < 0.9)
    assert values["contrasts"] == [first, second] == ids[2:]
    return cosine


def check_partners_and_rings(archive, table, table_order, values, cosine):
    example, plotted = values["example"], values["partners"]
    query = example["query_trajectory"]
    key = table_order[query]
    ordered = table["partners"][key]
    partners = [table_order.index(index) for index in ordered]
    scores = table["cosine_similarities"][key]
    temperature = table["meta"]["soft"]["temperature"]
    assert values["temperature"] == temperature
    # Compute each probability from ratios to the other logits.
    probabilities = [1 / sum(np.exp((other - score) / temperature) for other in scores) for score in scores]
    np.testing.assert_allclose(probabilities, archive["saved_probabilities"][query], rtol=0, atol=1e-15)
    for i, (index, score, probability, mark) in enumerate(zip(partners, scores, probabilities, plotted, strict=True), 1):
        assert mark["rank"] == i and mark["trajectory"] == index and mark["cosine"] == score
        assert mark["cosine_text"] == f"{score:.4f}" and mark["probability_text"] == f"{probability:.3f}"
        np.testing.assert_allclose(mark["probability"], probability, rtol=0, atol=1e-15)
        assert mark["sampled"] == (index == example["sampled_partner"])
    assert partners[example["partner_rank"] - 1] == example["sampled_partner"]

    bull = values["bullseye"]
    rings = [ring["cosine"] for ring in bull["rings"]]
    assert rings == [0.999, 0.99, 0.9, 0]
    np.testing.assert_allclose([ring["radius"] for ring in bull["rings"]], [1, 2, 3, 4], atol=1e-12)
    assert [row["trajectory"] for row in bull["points"]] == [index for index in range(len(cosine)) if index != query]
    saved = dict(zip(partners, scores, strict=True))
    partner_angles = []
    for row in bull["points"]:
        index = row["trajectory"]
        expected = saved.get(index, cosine[query, index])
        np.testing.assert_allclose(row["cosine"], expected, rtol=0, atol=1e-12)
        radius = np.log10(max(1 - expected, 10**-3.7)) + 4
        np.testing.assert_allclose(row["radius"], radius, rtol=0, atol=1e-9)
        assert row["rings_inside"] == bisect.bisect_right(sorted(rings), expected)
        if index in saved:
            partner_angles.append(row["angle_rad"] % (2 * np.pi))
    sorted_angles = sorted(partner_angles)
    angle_gaps = np.diff([*sorted_angles, sorted_angles[0] + 2 * np.pi])
    assert np.degrees(angle_gaps.min()) >= 70
    print(f"Bullseye: {len(bull['points'])} points verified; minimum partner separation {np.degrees(angle_gaps.min()):.1f}°")


def check_posthoc(table, table_order, values):
    labels = {
        row["trajectory"]: (row["alpha"], row["zeta"])
        for row in json.loads((DATA / "labels_posthoc.json").read_text())
    }
    indices = {key: i for i, key in enumerate(table_order)}
    assert labels.keys() == set(indices.values())
    matches = [
        [labels[i] == labels[indices[partner]] for partner in table["partners"][key]]
        for i, key in enumerate(table_order)
    ]
    query = values["example"]["query_trajectory"]
    alpha, zeta = labels[query]
    result = values["footer"]
    assert labels[query] == (result["query_alpha"], result["query_zeta"]) == (-2, 17)
    assert sum(matches[query]) == result["matching_partners"] == len(matches[query]) == 3
    top1 = sum(row[0] for row in matches)
    top3 = sum(all(row) for row in matches)
    aggregate = values["aggregate"]
    assert (len(matches), top1, top3) == (aggregate["queries"], aggregate["top1_matches"], aggregate["top3_matches"])
    print(f"Post-hoc: 3/3 partners share α = {alpha:g}, ζ = {zeta:g}. "
          f"Across {len(matches)} queries, {top1} match rank 1 and {top3} match all three.")


def main():
    values = json.loads((DATA / "figure_values.json").read_text())
    table = json.loads((DATA / "partners_u3000.json").read_text())
    run = json.loads((DATA / "run.json").read_text())
    example = values["example"]
    query = example["query_trajectory"]
    threshold = run["config"]["sampling"]["replica_mining"]["min_start"]
    refresh = table["meta"]["update"]
    with (DATA / "draws.csv").open(newline="") as handle:
        rows = sorted(csv.DictReader(handle), key=lambda row: (int(row["update"]), int(row["batch_position"])))
    anchors = [int(row["query_trajectory"]) for row in rows if int(row["update"]) == refresh + 1]
    draw = next(row for row in rows if int(row["query_trajectory"]) == query
                and int(row["update"]) > refresh and int(row["start"]) >= threshold)
    assert query == 81 and all(float(val) == example[key] for key, val in draw.items())
    assert example["start"] == example["partner_start"]
    assert example["seed"] == run["config"]["seed"]
    ids = [query, example["sampled_partner"], *values["contrasts"]]
    assert ids == values["selected_trajectories"]
    assert threshold == values["mining_min_start"]

    check_label_isolation()
    print("Label isolation: mine.py inputs and draw and contrast selection functions verified")
    with (np.load(DATA / "embeddings.npz", allow_pickle=False) as source,
          np.load(DATA / "mined.npz", allow_pickle=False) as archive,
          np.load(DATA / "snapshots.npz", allow_pickle=False) as snapshots):
        cosines = check_windows(archive, source["X_train"].astype(np.float64), source["trajectory"],
                                source["start"], threshold, ids, anchors, values)
        check_partners_and_rings(archive, table, snapshots["pack_trajectory_ids"].tolist(), values, cosines)
        errors = check_snapshots(snapshots, values, table, source["pack_identity"].item(),
                                 source["pack_max_abs_frame_error_vs_fp32"].item())
        check_posthoc(table, snapshots["pack_trajectory_ids"].tolist(), values)
    print(f'Draw verified: update {example["update"]}, t = {example["start"]}, '
          f'replica {ids[1]}, rank {example["partner_rank"]}, p = {example["partner_probability"]:.3f}')
    print(f"Contrasts {ids[2:]}, panel coordinates, saved cosines, probabilities and variance ratios verified")
    print("Independent snapshot and pack check passed across all 11 channels; max abs errors "
          + " / ".join(f"{error:.9g}" for error in errors))
    print(f'Field verified: {values["snapshots"]["shown_field"]}')


if __name__ == "__main__":
    main()
