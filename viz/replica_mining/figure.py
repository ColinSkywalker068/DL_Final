"""Build the replica-mining slide from the stage-1 data and native snapshots."""

import argparse
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import colors, font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.path import Path as PlotPath
from matplotlib.transforms import Bbox
import numpy as np
from scipy.optimize import isotonic_regression

from snapshots import example_draw

ROOT = Path(__file__).resolve().parent
STYLE = ROOT.parent / "clip_stack/style.py"
LATO_DIR = Path("/usr/share/fonts/truetype/lato")
TEXT, SECONDARY, GREY = "#1f2430", "#6b7280", "#c9ced6"
PURPLE, GREEN, ORANGE, BLUE = "#5b2fc9", "#17a673", "#ef7d22", "#4aa3ee"
TRAJECTORY_COLORS = (PURPLE, GREEN, ORANGE, BLUE)
RING_LEVELS = (0.999, 0.99, 0.9, 0)
RING_COLOR = "#e1e4e9"
WIDTH = HEIGHT = 10.0
MARGIN, VERTICAL_MARGIN = 0.35, 0.27
COLUMN_GAP, ROW_GAP = 0.44, 0.24
CELL_WIDTH = (WIDTH - 2 * MARGIN - COLUMN_GAP) / 2
CELL_HEIGHT = (HEIGHT - 2 * VERTICAL_MARGIN - ROW_GAP) / 2
SIDE = 3.4
ORIGINAL_SIDE = 2.98
MARK_SCALE = SIDE / ORIGINAL_SIDE
LABEL_SIZE = 14
WINDOW_PADDING = 0.08
FIELD_CHANNELS = (0, 1, 3, 4)


def read_json(data, name):
    return json.loads((data / name).read_text())


def first_batch_anchors(data, refresh):
    with (data / "draws.csv").open(newline="") as handle:
        return sorted({int(row["query_trajectory"]) for row in csv.DictReader(handle)
                       if int(row["update"]) == refresh + 1})


def select_contrasts(query, anchors, means, z_windows, trajectories, cosines):
    """Choose distinct descriptors from the anchors with the most temporal variance."""
    residual_energy = np.square(z_windows - means[trajectories]).sum(axis=1)
    variance = np.bincount(trajectories, weights=residual_energy) / np.bincount(trajectories)
    selected = []
    for index in sorted(anchors, key=lambda i: (-variance[i], i)):
        if index != query and np.all(cosines[index, [query, *selected]] < 0.9):
            selected.append(index)
            if len(selected) == 2:
                return selected
    raise ValueError("Fewer than two trajectories meet the contrast criteria")


def panel_view(windows, means, codes, starts, ids, target=None):
    selected = means[ids]
    center = selected.mean(axis=0)
    _, _, directions = np.linalg.svd(selected - center, full_matrices=False)
    basis = directions[:2].T
    coordinates = (selected - center) @ basis
    normalizer = np.sqrt(np.mean(np.square(coordinates).sum(axis=1)))
    coordinates /= normalizer
    if target is None:
        # Choose the display signs so that Query is left and the first contrast is lower.
        transform = np.diag([-np.sign(coordinates[0, 0]), -np.sign(coordinates[2, 1])])
    else:
        u, _, vt = np.linalg.svd(coordinates.T @ target)
        transform = u @ vt
    series = []
    for index in ids:
        mask = codes == index
        time = starts[mask]
        order = np.argsort(time)
        path = ((windows[mask][order] - center) @ basis @ transform) / normalizer
        series.append({"trajectory": index, "starts": time[order].tolist(), "xy": path.tolist()})
    return coordinates @ transform, series


def cosine_radius(cosine):
    with np.errstate(divide="ignore"):
        return np.maximum(0.3, np.log10(1 - np.asarray(cosine)) + 4)


def spread_angles(raw_angles, minimum):
    """Keep circular order and use the minimum least-squares adjustment at the largest gap."""
    sorted_indices = np.argsort(raw_angles, kind="stable")
    ordered_angles = raw_angles[sorted_indices]
    gaps = np.diff(np.r_[ordered_angles, ordered_angles[0] + 2 * np.pi])
    order = np.roll(sorted_indices, -(gaps.argmax() + 1))
    first = raw_angles[order[0]]
    unwrapped = first + (raw_angles[order] - first) % (2 * np.pi)
    offsets = minimum * np.arange(len(raw_angles))
    adjusted = isotonic_regression(unwrapped - offsets).x + offsets
    if adjusted[-1] - adjusted[0] > 2 * np.pi - minimum + 1e-12:
        raise ValueError("Angle separation cannot fit between the ends of the largest gap")
    result = np.empty_like(raw_angles)
    result[order] = adjusted
    return result


def bullseye(descriptors, query, partners, scores, cosine):
    unit = descriptors / np.linalg.norm(descriptors, axis=1, keepdims=True)
    ids = np.arange(len(unit))
    other = ids[ids != query]
    direction = unit[query]
    tangents = unit[other] - (unit[other] @ direction)[:, None] * direction
    _, _, basis = np.linalg.svd(tangents - tangents.mean(axis=0), full_matrices=False)
    for vector in basis[:2]:
        vector *= np.sign(vector[np.argmax(np.abs(vector))])
    plane = tangents @ basis[:2].T
    raw = np.arctan2(plane[:, 1], plane[:, 0])
    is_partner = np.isin(other, partners)
    angles = np.empty_like(raw)
    angles[~is_partner] = spread_angles(raw[~is_partner], np.deg2rad(1.65))
    angles[is_partner] = spread_angles(raw[is_partner], np.deg2rad(75))
    exact = cosine[query, other].copy()
    exact[np.searchsorted(other, partners)] = scores
    return {
        "source": "Saved partners from partners_u3000.json; all other points from mined.npz cosine",
        "angle_source": "mined.npz descriptors, tangent-plane PCA with angular separation for display",
        "guide_source": "Fixed cosine levels specified for the slide",
        "rings": [{"cosine": level, "radius": float(cosine_radius(level))} for level in RING_LEVELS],
        "points": [
            {"trajectory": int(index), "cosine": float(score), "radius": float(radius),
             "angle_rad": float(angle), "rings_inside": int(sum(score >= level for level in RING_LEVELS))}
            for index, score, radius, angle in zip(other, exact, cosine_radius(exact), angles, strict=True)
        ],
    }


def posthoc_result(data, query, partners):
    labels = {row["trajectory"]: (row["alpha"], row["zeta"])
              for row in read_json(data, "labels_posthoc.json")}
    alpha, zeta = labels[query]
    matches = sum(labels[index] == (alpha, zeta) for index in partners)
    pair = f"α = {alpha:g}, ζ = {zeta:g}".replace("-", "−")
    prefix = "Labels were not used for mining. Post-hoc check"
    if matches == len(partners):
        line = f"{prefix}: the query and all three partners share {pair}."
    else:
        line = f"{prefix}: {matches} of {len(partners)} partners share the query’s {pair}."
    return {"source": "labels_posthoc.json", "text": line, "matching_partners": matches,
            "query_alpha": alpha, "query_zeta": zeta}


def field_display(fields, style):
    concentration = np.abs(fields[:, 0].astype(np.float64) - 1)
    percentiles = np.percentile(concentration, 99, axis=(1, 2))
    half_span = float(np.percentile(concentration, 99.5))
    rows = []
    for channel in FIELD_CHANNELS:
        _, ramp, low, high = style.scale(channel)
        name, component = style.CHANNELS[channel]
        if channel == 0:
            low, high = 1 - half_span, 1 + half_span
        elif channel == 1:
            peak = float(np.percentile(np.abs(fields[:, channel].astype(np.float64)), 99.5))
            low, high = -peak, peak
        rows.append({"channel": channel, "name": name, "component": component,
                     "ramp": ramp, "limits": [low, high]})
    use_concentration = percentiles.max() <= 1.6 * percentiles.min()
    return {
        "concentration_abs_p99": percentiles.tolist(),
        "concentration_factor_limit": 1.6,
        "concentration_color_abs_percentile": 99.5,
        "contact_sheet_rows": rows,
        "shown_channel": 0 if use_concentration else 3,
        "shown_field": "Concentration field" if use_concentration else "Orientation field D_xx",
    }


def load_values(data, style):
    saved = read_json(data, "partners_u3000.json")
    stats = read_json(data, "stats.json")
    run = read_json(data, "run.json")
    refresh = saved["meta"]["update"]
    min_start = run["config"]["sampling"]["replica_mining"]["min_start"]
    draw = example_draw(data, refresh, min_start)
    anchors = first_batch_anchors(data, refresh)
    query, partner = draw["query_trajectory"], draw["sampled_partner"]
    with np.load(data / "mined.npz", allow_pickle=False) as archive:
        eligible = archive["eligible_mask"]
        z, projected = archive["z_eligible"], archive["projected_windows"][eligible]
        means, descriptors = archive["trajectory_means"], archive["descriptors"]
        codes, starts = archive["trajectory"][eligible], archive["start"][eligible]
        contrasts = select_contrasts(query, anchors, means, z, codes, archive["cosine"])
        selected = [query, partner, *contrasts]
        with np.load(data / "snapshots.npz", allow_pickle=False) as snapshots:
            fields = snapshots["raw_fields"]
            table_order = snapshots["pack_trajectory_ids"].tolist()
            if (saved["meta"]["pack_identity"] != snapshots["pack_identity"].item()
                    or sha256((data / "partners_u3000.json").read_bytes()).hexdigest()
                    != snapshots["saved_table_sha256"].item()
                    or snapshots["trajectory"].tolist() != [query, partner]
                    or snapshots["frame"].tolist() != [draw["start"], draw["partner_start"]]):
                raise ValueError("Snapshot provenance disagrees with the example or saved table")
            snapshot_values = {
                "source": "snapshots.npz raw_fields, shard_file, object_index, frame and pack verification; style.py ramps",
                "trajectory": snapshots["trajectory"].tolist(), "frame": snapshots["frame"].tolist(),
                "file": snapshots["shard_file"].tolist(), "object_index": snapshots["object_index"].tolist(),
                "shape": list(fields.shape[1:]),
                "max_abs_pack_error": snapshots["all_channels_max_abs_error"].tolist(),
                "concentration_max_abs_pack_error": snapshots["concentration_max_abs_error"].tolist(),
                **field_display(fields, style),
            }
        key = table_order[query]
        partners = [table_order.index(key) for key in saved["partners"][key]]
        scores = saved["cosine_similarities"][key]
        probabilities = archive["saved_probabilities"][query]  # SoftPartnerTable.probabilities in mine.py.
        if (partners != archive["saved_top3"][query].tolist()
                or scores != archive["saved_similarities"][query].tolist()
                or partner != partners[draw["partner_rank"] - 1]
                or draw["partner_probability"] != probabilities[draw["partner_rank"] - 1]):
            raise ValueError("Replayed draw or exported soft probabilities disagree with the saved table")

        xy, series = panel_view(z, means, codes, starts, selected)
        projected_xy, projected_series = panel_view(projected, descriptors, codes, starts, selected, xy)
        panel3 = bullseye(descriptors, query, partners, scores, archive["cosine"])

    panels = {}
    for i, coordinates, paths, dim, ratio_key in (
        (1, xy, series, z.shape[1], "z_scored_64d"),
        (2, projected_xy, projected_series, projected.shape[1], "lda_8d"),
    ):
        ratios = stats["between_within_variance"][ratio_key]
        ratio = ratios["trace_ratio"]
        panels[str(i)] = {
            "source": "mined.npz eligible windows and trajectory means",
            "ratio_source": f"stats.json between_within_variance.{ratio_key}.trace_ratio",
            "input_dimensions": dim, "display_dimensions": coordinates.shape[1],
            "variance_ratio": ratio, "ratio_text": f"{ratio:,.0f}×",
            "means": coordinates.tolist(), "windows": paths,
        }
    positions = np.vstack([xy, projected_xy, *(path["xy"] for path in series + projected_series)])
    low, high = positions.min(axis=0), positions.max(axis=0)
    midpoint = (low + high) / 2
    half_side = (0.5 + WINDOW_PADDING) * (high - low).max()
    limits = np.column_stack((midpoint - half_side, midpoint + half_side))
    query_series = series[0]
    sample_index = query_series["starts"].index(draw["start"])
    panels["1"]["sampled_window"] = {"start": draw["start"], "xy": query_series["xy"][sample_index]}
    partners_values = [
        {"rank": rank, "trajectory": index, "cosine": score, "probability": float(prob),
         "cosine_text": f"{score:.4f}", "probability_text": f"{prob:.3f}", "sampled": index == partner}
        for rank, (index, score, prob) in enumerate(zip(partners, scores, probabilities, strict=True), 1)
    ]
    remine = stats["mining_agreement"]
    values = {
        "example": {"source": "draws.csv, run.json, and partners_u3000.json meta",
                    "seed": run["config"]["seed"], **draw},
        "selected_trajectories": selected,
        "contrast_source": "draws.csv anchors at the first update after refresh; "
                           "mined.npz temporal z-space variance and descriptor cosine (see figure.py select_contrasts)",
        "contrasts": contrasts,
        "partners_source": "partners_u3000.json, mapped by snapshots.npz pack_trajectory_ids. "
                           "Probabilities from SoftPartnerTable.probabilities, exported in mined.npz.",
        "partners": partners_values,
        "temperature": saved["meta"]["soft"]["temperature"],
        "mining_min_start": min_start,
        "window_limits": {"padding": WINDOW_PADDING, "x": limits[0].tolist(), "y": limits[1].tolist()},
        "window_panels": panels, "bullseye": panel3, "snapshots": snapshot_values,
        "footer": posthoc_result(data, query, partners),
        "aggregate": {
            "source": "stats.json",
            "queries": remine["queries"], "same_top3_sets": remine["identical_unordered_top3_rows"],
            "top1_matches": stats["top1_match_count"], "top3_matches": stats["all_top3_match_count"],
        },
    }
    return values, fields


def setup_style(font_dir):
    for path in sorted(font_dir.glob("Lato-*.ttf")):
        font_manager.fontManager.addfont(path)
    matplotlib.rcParams.update({
        "font.family": "Lato", "font.size": 11, "text.color": TEXT, "axes.facecolor": "white",
        "pdf.fonttype": 42, "svg.fonttype": "path", "svg.hashsalt": "replica-mining",
    })


def set_square(ax, limit):
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
    ax.set_axis_off()


def plot_windows(ax, panel, limits):
    ax.set(xlim=limits["x"], ylim=limits["y"], aspect="equal")
    ax.set_axis_off()
    means = np.asarray(panel["means"])
    for i in (1, 0, 2, 3):
        color = TRAJECTORY_COLORS[i]
        x, y = np.asarray(panel["windows"][i]["xy"]).T
        rgba = [colors.to_rgba(color, a) for a in np.linspace(0.25, 1, len(x))]
        ax.plot(x, y, color=color, alpha=0.55, lw=1.2 * MARK_SCALE, zorder=1)
        ax.scatter(x, y, s=(40 if i == 1 else 16) * MARK_SCALE**2,
                   color=rgba, linewidths=0, zorder=2)

    separation = np.linalg.norm(means[0] - means[1]) * SIDE * 72 / np.ptp(limits["x"])
    halves = ("left", "right") if means[0, 0] < means[1, 0] else ("right", "left")
    for i in (2, 3, 1, 0):
        # Give coincident means separate half markers centered on their actual positions.
        fill = halves[i] if i < 2 and separation < 9 * MARK_SCALE else "full"
        for size, edge, stroke, face, order in (
            (9.2, TEXT, 0.5, "none", 3), (8.4, "white", 0.8, TRAJECTORY_COLORS[i], 4),
        ):
            ax.plot(*means[i], ls="none", marker="o", markersize=size * MARK_SCALE,
                    markeredgewidth=stroke * MARK_SCALE,
                    markerfacecolor=face, markerfacecoloralt="none", markeredgecolor=edge,
                    fillstyle=fill, zorder=order)

    sample = panel.get("sampled_window")
    offsets = [(26, 3), (9, -13)] if sample else [(9, 9), (9, -9)]
    for i, label in enumerate(("Query", "Partner")):
        dx, dy = offsets[i]
        ax.annotate(label, means[i], xytext=(dx * MARK_SCALE, dy * MARK_SCALE),
                    textcoords="offset points", va="bottom" if dy > 0 else "top", fontsize=LABEL_SIZE,
                    fontweight="bold", color=TRAJECTORY_COLORS[i], zorder=5)
    ax.annotate("Other", means[2], xytext=(10 * MARK_SCALE, 0), textcoords="offset points",
                va="center", fontsize=LABEL_SIZE, fontweight="bold", color="#ac4b09", zorder=5)
    blue_dy, blue_va = (8, "bottom") if sample else (3, "center")
    ax.annotate("Other", means[3], xytext=(-10 * MARK_SCALE, blue_dy * MARK_SCALE),
                textcoords="offset points", ha="right", va=blue_va, fontsize=LABEL_SIZE,
                fontweight="bold", color="#226aa8", zorder=5)
    if sample:
        ax.scatter(*sample["xy"], s=16 * MARK_SCALE**2, c=PURPLE, linewidths=0, zorder=6)
        for edge, width in (("white", 1.6), (TEXT, 0.65)):
            ax.scatter(*sample["xy"], s=36 * MARK_SCALE**2, facecolors="none", edgecolors=edge,
                       linewidths=width * MARK_SCALE, zorder=6)
        ax.annotate(f't = {sample["start"]}', sample["xy"], xytext=(0, 11 * MARK_SCALE),
                    textcoords="offset points", ha="center", va="bottom", fontsize=LABEL_SIZE, zorder=6)


def box_distance(points, box):
    """Distances from points to the nearest point in a text bounding box."""
    return np.linalg.norm(points - np.clip(points, box[0], box[1]), axis=-1)


def label_box(ax, artist, padding=1.6):
    pad = padding * ax.figure.dpi / 72
    box = artist.get_window_extent(ax.figure.canvas.get_renderer()).padded(pad)
    return ax.transData.inverted().transform(box.get_points())


def plot_bullseye_labels(ax, rings, points, sizes, strokes, partner_points, scores):
    units_per_point = np.ptp(ax.get_xlim()) / (72 * SIDE)
    point_padding = (np.sqrt(sizes) + strokes) / 2 * units_per_point
    spokes = [PlotPath([[0, 0], point]) for point in partner_points]

    def is_clear(box, placed_boxes):
        bounds = Bbox(box)
        spoke_bounds = bounds.padded(MARK_SCALE / 2 * units_per_point)
        return (np.all(box_distance(points, box) > point_padding)
                and not any(spoke.intersects_bbox(spoke_bounds, filled=False) for spoke in spokes)
                and not any(bounds.overlaps(Bbox(other)) for other in placed_boxes))

    labels = [(point, score, GREEN) for point, score in zip(partner_points, scores, strict=True)]
    labels.append((np.zeros(2), "Query", PURPLE))
    boxes = []
    for point, label, color in labels:
        artist = ax.text(*point, label, ha="center", va="center", fontsize=LABEL_SIZE,
                         fontweight="bold", color=color, zorder=6)
        if color == GREEN:
            initial = label_box(ax, artist) - point
            angle = np.arctan2(point[1], point[0])
            offsets = np.deg2rad(np.arange(-60, 61, 5))
        else:
            initial = label_box(ax, artist, padding=3.2) - point
            angle = np.deg2rad(-145)
            offsets = np.deg2rad(np.arange(-180, 180, 5))
        directions = np.column_stack((np.cos(angle + offsets), np.sin(angle + offsets)))
        distances = np.arange(0.25, 1.85, 0.025)
        candidates = point + distances[:, None, None] * directions
        # Rank by the gap from the marker to the text box, then favor the radial direction.
        candidate_boxes = candidates[:, :, None, :] + initial
        gaps = np.linalg.norm(point - np.clip(point, candidate_boxes[:, :, 0], candidate_boxes[:, :, 1]), axis=-1)
        ranking = np.argsort((gaps + 0.055 * np.abs(offsets)).ravel(), kind="stable")
        for location in candidates.reshape(-1, 2)[ranking]:
            box = initial + location
            if is_clear(box, boxes):
                artist.set_position(location)
                boxes.append(box)
                break
        else:
            raise ValueError(f"Could not place {label} without touching marks")

    ring_radii = np.array([ring["radius"] for ring in rings])
    guide_labels = [ax.text(0, 0, f'{ring["cosine"]:g}', ha="center", va="center",
                            fontsize=12, color=SECONDARY, zorder=3) for ring in rings]
    for offset in sorted(range(-180, 180), key=abs):
        angle = np.deg2rad(150 + offset)
        direction = np.array([np.cos(angle), np.sin(angle)])
        for label, point in zip(guide_labels, ring_radii[:, None] * direction, strict=True):
            label.set_position(point)
        guides = [label_box(ax, label) for label in guide_labels]
        text_boxes = [Bbox(label_box(ax, label, padding=0.5)) for label in guide_labels]
        if (all(is_clear(box, boxes) for box in guides)
                and not any(box.overlaps(other) for i, box in enumerate(text_boxes) for other in text_boxes[:i])):
            boxes.extend(guides)
            break
    else:
        raise ValueError("Could not place the ring guides without touching marks or labels")

    # Begin in the guide gap so each visible arc can be drawn as a continuous path.
    theta = angle + np.linspace(0, 2 * np.pi, 1441)
    angle_step = theta[1] - theta[0]
    track = np.column_stack((np.cos(theta), np.sin(theta)))
    for radius in ring_radii:
        line = radius * track
        occluded = np.any([box_distance(line, box) == 0 for box in boxes], axis=0)
        edges = np.flatnonzero(np.diff(~occluded, prepend=False, append=False))
        for start, stop in edges.reshape(-1, 2):
            # Suppress short fragments between neighboring label gaps.
            if (stop - start - 1) * radius * angle_step >= 4 * units_per_point:
                ax.plot(*line[start:stop].T, color=RING_COLOR, lw=0.6 * MARK_SCALE, zorder=1)


def plot_bullseye(ax, values):
    bull = values["bullseye"]
    set_square(ax, 4.52)
    points = bull["points"]
    ids = [point["trajectory"] for point in points]
    radii = np.array([point["radius"] for point in points])
    angles = np.array([point["angle_rad"] for point in points])
    xy = radii[:, None] * np.column_stack((np.cos(angles), np.sin(angles)))
    partners = values["partners"]
    partner_ids = [row["trajectory"] for row in partners]
    contrast_ids = values["contrasts"]

    sizes = np.full(len(ids), 6)
    sizes[np.isin(ids, partner_ids)] = 45
    sizes[np.isin(ids, contrast_ids)] = 40
    strokes = np.select([sizes == 45, sizes == 40], [0.75, 0.7], default=0)
    ordinary = sizes == 6
    sizes, strokes = sizes * MARK_SCALE**2, strokes * MARK_SCALE
    ax.scatter(*xy[ordinary].T, s=sizes[ordinary], c=GREY, lw=0, zorder=2)
    for key, color in zip(contrast_ids, (ORANGE, BLUE), strict=True):
        i = ids.index(key)
        ax.scatter(*xy[i], s=sizes[i], c=color, edgecolors="white", lw=strokes[i], zorder=4)
    partner_indices = [ids.index(key) for key in partner_ids]
    for i in partner_indices:
        point = xy[i]
        ax.plot([0, point[0]], [0, point[1]], color=GREEN, lw=MARK_SCALE, alpha=0.75, zorder=3)
        ax.scatter(*point, s=sizes[i], c=GREEN, edgecolors="white", lw=strokes[i], zorder=4)
    query_size, query_stroke = 75 * MARK_SCALE**2, 0.85 * MARK_SCALE
    ax.scatter(0, 0, s=query_size, c=PURPLE, edgecolors="white", lw=query_stroke, zorder=5)
    plot_bullseye_labels(ax, bull["rings"], np.vstack((xy, [0, 0])),
                         np.r_[sizes, query_size], np.r_[strokes, query_stroke],
                         xy[partner_indices], [row["cosine_text"] for row in partners])


def field_image(ax, field, row, style):
    ramp = row["ramp"]
    cmap = colors.LinearSegmentedColormap.from_list(f"clip_stack_{ramp}", style.RAMPS[ramp], N=256)
    low, high = row["limits"]
    ax.set_axis_off()
    return ax.imshow(field.T, origin="lower", cmap=cmap, vmin=low, vmax=high,
                     interpolation="nearest")


def render_contact_sheet(values, fields, style, output):
    fig, axes = plt.subplots(4, 2, figsize=(5.2, 9.0))
    fig.subplots_adjust(left=0.14, right=0.80, bottom=0.03, top=0.94, hspace=0.12, wspace=0.12)
    for axes_row, row in zip(axes, values["snapshots"]["contact_sheet_rows"], strict=True):
        for ax, field in zip(axes_row, fields[:, row["channel"]], strict=True):
            image = field_image(ax, field, row, style)
        pos = axes_row[0].get_position()
        y = (pos.y0 + pos.y1) / 2
        component = rf'$_{{{row["component"]}}}$' if row["component"] else ""
        fig.text(0.105, y, f'{row["name"]}{component}', ha="right", va="center")
        colorbar_ax = fig.add_axes([0.825, pos.y0, 0.024, pos.height])
        fig.colorbar(image, cax=colorbar_ax, ticks=row["limits"], format="%.5g")
    for ax, title, color in zip(axes[0], ("Query", "Replica"), (PURPLE, GREEN), strict=True):
        ax.set_title(title, fontweight="bold", color=color, pad=9)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "fields.png", dpi=200, metadata={"Software": "Matplotlib"})
    plt.close(fig)


def plot_replica(fig, ax, values, fields, style):
    snapshots = values["snapshots"]
    shown = snapshots["shown_channel"]
    row = next(row for row in snapshots["contact_sheet_rows"] if row["channel"] == shown)
    ax.set(xlim=(0, CELL_WIDTH), ylim=(0, SIDE))
    ax.set_axis_off()
    side, base, image_gap = 1.52, 1.55, 0.26
    left = (CELL_WIDTH - 2 * side - image_gap) / 2
    anchor = ax.get_position()
    images = []
    for x, label, color, field in zip((left, left + side + image_gap), ("Query", "Replica"),
                                      (PURPLE, GREEN), fields[:, shown], strict=True):
        ax.text(x + side / 2, 3.29, label, ha="center", va="center",
                fontsize=LABEL_SIZE, fontweight="bold", color=color)
        image_ax = fig.add_axes([anchor.x0 + x / WIDTH, anchor.y0 + base / HEIGHT,
                                 side / WIDTH, side / HEIGHT])
        field_image(image_ax, field, row, style)
        image_ax.add_patch(Rectangle((0, 0), 1, 1, transform=image_ax.transAxes, fill=False,
                                     edgecolor=color, lw=3 * MARK_SCALE, clip_on=False))
        images.append(image_ax)

    start = ax.text(CELL_WIDTH / 2, 1.29, f'same start, t = {snapshots["frame"][0]}',
                    ha="center", va="center", fontsize=LABEL_SIZE, color=TEXT)
    ys = (0.96, 0.59, 0.23)
    renderer = fig.canvas.get_renderer()
    inset, gap = 0.04, 0.10
    tag_pad = 0.25 * LABEL_SIZE / 72
    ranks, probabilities = [], []
    for row, y in zip(values["partners"], ys, strict=True):
        sampled = row["sampled"]
        ranks.append(ax.text(inset, y, f'Rank {row["rank"]}', va="center", fontsize=LABEL_SIZE))
        probabilities.append(ax.text(0, y, row["probability_text"], ha="right", va="center",
                                     fontsize=LABEL_SIZE, fontweight="bold" if sampled else "regular"))
        if sampled:
            tag = ax.text(CELL_WIDTH - inset - tag_pad, y, "sampled", ha="right", va="center",
                          fontsize=LABEL_SIZE, color="#0c7652", fontweight="bold",
                          bbox={"boxstyle": "round,pad=0.25", "fc": "#e9f6f0", "ec": "none"})
    tag.update_bbox_position_size(renderer)
    tag_left = tag.get_bbox_patch().get_window_extent(renderer).x0
    probability_x = (tag_left - ax.bbox.x0) / fig.dpi - gap
    for probability in probabilities:
        probability.set_x(probability_x)
    bar_left = (max(rank.get_window_extent(renderer).x1 for rank in ranks) - ax.bbox.x0) / fig.dpi + gap
    bar_right = (min(prob.get_window_extent(renderer).x0 for prob in probabilities) - ax.bbox.x0) / fig.dpi - gap
    scale = (bar_right - bar_left) / max(row["probability"] for row in values["partners"])
    for row, y in zip(values["partners"], ys, strict=True):
        ax.barh(y, scale * row["probability"], left=bar_left, height=0.12,
                color=GREEN if row["sampled"] else "#b7e3d4")
    return images, start, [*ranks, *probabilities, tag]


def check_spacing(fig, axes, panel_texts, marks, boxes, replica, down_chevron):
    """Measure the vertical clearances against the rendered artist extents."""
    images, start, bar_labels = replica
    bar_top = max(box.y1 for box in [*marks[axes[3]], *(boxes[text] for text in bar_labels)])
    image_bottom = min(box.y0 for ax in images for box in marks[ax])
    image_gap = (image_bottom - boxes[start].y1) / fig.dpi
    bar_gap = (boxes[start].y0 - bar_top) / fig.dpi
    if min(image_gap, bar_gap) <= 0 or abs(image_gap - bar_gap) > 0.03:
        raise ValueError(f"Panel 4 start label has uneven gaps: {image_gap:.3f} and {bar_gap:.3f} in")

    def require_gap(label, upper_edge, lower_edge, minimum):
        gap = (upper_edge - lower_edge) / fig.dpi
        if gap < minimum:
            raise ValueError(f"{label}: {gap:.3f} in of clearance (minimum {minimum:.2f} in)")
        return gap

    for i, (ax, (title, caption, *ratio)) in enumerate(zip(axes, panel_texts, strict=True), 1):
        content = [*marks[ax], *(boxes[text] for text in ax.texts)]
        if i == 4:
            content.extend(box for image_ax in images for box in marks[image_ax])
        plot_top = max(ax.bbox.y1, *(box.y1 for box in content))
        plot_bottom = min(box.y0 for box in content)
        title_gap = require_gap(f"Panel {i} title to plot", boxes[title].y0, plot_top, 0.15)
        if ratio:
            ratio_box = Bbox.union([boxes[text] for text in ratio])
            ratio_gap = require_gap(f"Panel {i} plot to ratio", plot_bottom, ratio_box.y1, 0.25)
            caption_gap = require_gap(f"Panel {i} ratio to caption", ratio_box.y0, boxes[caption].y1, 0.10)
            print(f"Panel {i} gaps (in): title {title_gap:.3f}, ratio {ratio_gap:.3f}, caption {caption_gap:.3f}")
        else:
            caption_gap = require_gap(f"Panel {i} plot to caption", plot_bottom, boxes[caption].y1, 0.22)
            print(f"Panel {i} gaps (in): title {title_gap:.3f}, caption {caption_gap:.3f}")

    top_captions = min(boxes[texts[1]].y0 for texts in panel_texts[:2])
    bottom_titles = max(boxes[texts[0]].y1 for texts in panel_texts[2:])
    row_gap = require_gap("Top-row captions to bottom-row titles", top_captions, bottom_titles, 0.60)
    chevron = down_chevron.get_window_extent(fig.canvas.get_renderer())
    if abs(chevron.y0 + chevron.y1 - top_captions - bottom_titles) > 1:
        raise ValueError("Down chevron is not centred between the captions and titles")
    print(f"Row gap: {row_gap:.3f} in; panel 4 start label gaps: {image_gap:.3f} / {bar_gap:.3f} in")


def check_layout(fig, axes, cells, panel_texts, replica, down_chevron):
    """Reject overlaps and insufficient clearances before exporting any format."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px_per_point = renderer.points_to_pixels(1)
    clearance = 0.5 * px_per_point
    panel_bounds = {text: ax.bbox for ax in axes for text in ax.texts}
    for cell, texts in zip(cells, panel_texts, strict=True):
        bounds = cell.transformed(fig.dpi_scale_trans)
        panel_bounds.update({text: bounds for text in texts})

    lines = [*fig.lines, *(artist for artist in fig.artists if isinstance(artist, Line2D))]
    paths, disks, rectangles = [], [], []
    marks = {ax: [] for ax in fig.axes}
    for ax in fig.axes:
        lines.extend(ax.lines)
        for dots in ax.collections:  # Every collection in this figure is a circular scatter.
            centers = dots.get_offset_transform().transform(dots.get_offsets())
            radii = (np.sqrt(dots.get_sizes()) + dots.get_linewidths()) / 2 * px_per_point
            disks.append((centers, radii))
            low = np.min(centers - radii[:, None], axis=0)
            high = np.max(centers + radii[:, None], axis=0)
            marks[ax].append(Bbox([low, high]))
        for patch in ax.patches:
            stroke = patch.get_linewidth() if patch.get_edgecolor()[-1] else 0
            box = patch.get_window_extent(renderer).padded(stroke / 2 * px_per_point)
            marks[ax].append(box)
            rectangles.append(box)
        for image in ax.images:
            box = image.get_window_extent(renderer)
            marks[ax].append(box)
            rectangles.append(box)
    for line in lines:
        path = line.get_path().transformed(line.get_transform())
        if line.get_linestyle().lower() != "none":
            radius = line.get_linewidth() / 2 * px_per_point
            paths.append((path.cleaned(remove_nans=True, simplify=False), radius))
            if line.axes is not None:
                marks[line.axes].append(path.get_extents().padded(radius))
        if line.get_marker() == "o":
            radius = (line.get_markersize() + line.get_markeredgewidth()) / 2 * px_per_point
            disks.append((path.vertices, radius))
            marks[line.axes].append(path.get_extents().padded(radius))

    boxes = {}
    texts = [*fig.texts, *(text for ax in fig.axes for text in ax.texts)]
    for text in texts:
        label = text.get_text()
        box = text.get_window_extent(renderer)
        if text.get_bbox_patch() is not None:
            box = Bbox.union([box, text.get_bbox_patch().get_window_extent(renderer)])
        bounds = panel_bounds[text]
        tolerance = 0.05 * px_per_point
        if (box.x0 < bounds.x0 - tolerance or box.x1 > bounds.x1 + tolerance
                or box.y0 < bounds.y0 - tolerance or box.y1 > bounds.y1 + tolerance):
            raise ValueError(f"Text crosses its panel or figure boundary: {label!r}")
        padded = box.padded(clearance)
        for other, other_box in boxes.items():
            if padded.overlaps(other_box):
                raise ValueError(f"Text overlap: {label!r} and {other.get_text()!r}")
        if (any(padded.overlaps(rectangle) for rectangle in rectangles)
                or any(np.any(box_distance(centers, padded.get_points()) <= radii) for centers, radii in disks)
                or any(path.intersects_bbox(padded.padded(radius), filled=False) for path, radius in paths)):
            raise ValueError(f"Text overlaps a mark: {label!r}")
        boxes[text] = box
    check_spacing(fig, axes, panel_texts, marks, boxes, replica, down_chevron)
    print(f"Layout: {len(boxes)} text boxes clear of text, marks and panel boundaries")


def add_chevron(fig, x, y, down=False):
    xs = np.array([-3.5, 3.5, -3.5]) / 72
    ys = np.array([-7, 0, 7]) / 72
    if down:
        xs, ys = ys, -xs
    return fig.add_artist(Line2D((x + xs) / WIDTH, (y + ys) / HEIGHT,
                                 transform=fig.transFigure, lw=1.5, color="#9aa1ad", solid_capstyle="round"))


def render(values, fields, style, output):
    fig = plt.figure(figsize=(WIDTH, HEIGHT), dpi=400, facecolor="white")
    top_row = VERTICAL_MARGIN + CELL_HEIGHT + ROW_GAP
    cells = [Bbox.from_bounds(x, y, CELL_WIDTH, CELL_HEIGHT)
             for y in (top_row, VERTICAL_MARGIN) for x in (MARGIN, MARGIN + CELL_WIDTH + COLUMN_GAP)]
    plot_bottoms = (5.88, 5.88, 0.665, 0.665)
    axes = []
    for i, (cell, y) in enumerate(zip(cells, plot_bottoms, strict=True)):
        width = SIDE if i < 3 else CELL_WIDTH
        left = cell.x0 + (cell.width - width) / 2
        axes.append(fig.add_axes([left / WIDTH, y / HEIGHT, width / WIDTH, SIDE / HEIGHT]))
    for ax, index in zip(axes[:2], ("1", "2"), strict=True):
        plot_windows(ax, values["window_panels"][index], values["window_limits"])
    plot_bullseye(axes[2], values)
    replica = plot_replica(fig, axes[3], values, fields, style)
    captions = ("Windows over time, with trajectory means", "Time variation shrinks, identity stays",
                f'Top-{len(values["partners"])} partners by cosine similarity',
                f'Drawn by softmax of cosine (τ = {values["temperature"]:g})')
    titles = ("Encode", "Fisher projection", "Find neighbours", "Sample replica")
    renderer = fig.canvas.get_renderer()
    panel_texts = []
    for i, (cell, title, caption) in enumerate(zip(cells, titles, captions, strict=True), 1):
        title_y, caption_y = (9.58, 5.13) if i <= 2 else (4.365, 0.32)
        x = cell.x0 / WIDTH
        texts = [
            fig.text(x, title_y / HEIGHT, f"{i}  {title}", fontsize=22, fontweight="bold", va="center"),
            fig.text(x, caption_y / HEIGHT, caption, fontsize=16, va="bottom"),
        ]
        if i <= 2:
            baseline = 5.515 / HEIGHT
            number = fig.text(x, baseline, values["window_panels"][str(i)]["ratio_text"],
                              fontsize=30, fontweight="bold", va="baseline")
            label_left = number.get_window_extent(renderer).x1 + renderer.points_to_pixels(6)
            label = fig.text(label_left / fig.bbox.width, baseline, "between ÷ within variance",
                             fontsize=LABEL_SIZE, color=SECONDARY, va="baseline")
            texts.extend((number, label))
        panel_texts.append(texts)
    for y in plot_bottoms[::2]:
        add_chevron(fig, WIDTH / 2, y + SIDE / 2)
    gap_top = min(texts[1].get_window_extent(renderer).y0 for texts in panel_texts[:2])
    gap_bottom = max(texts[0].get_window_extent(renderer).y1 for texts in panel_texts[2:])
    down_chevron = add_chevron(fig, WIDTH / 2, (gap_top + gap_bottom) / (2 * fig.dpi), down=True)
    check_layout(fig, axes, cells, panel_texts, replica, down_chevron)
    for extension, metadata in (
        ("png", {"Software": "Matplotlib"}),
        ("pdf", {"CreationDate": None, "ModDate": None}),
        ("svg", {"Date": None}),
    ):
        fig.savefig(output / f"replica_mining.{extension}", dpi=400, metadata=metadata)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--style", type=Path, default=STYLE)
    parser.add_argument("--font-dir", type=Path, default=LATO_DIR)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("clip_stack_style", args.style)
    style = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(style)
    setup_style(args.font_dir)
    values, fields = load_values(args.data, style)
    render(values, fields, style, args.output)
    render_contact_sheet(values, fields, style, args.output / "scratch")
    (args.data / "figure_values.json").write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
    snapshots = values["snapshots"]
    print(f'{snapshots["shown_field"]}; concentration |c − 1| p99 (query / replica): '
          + " / ".join(f"{p:.9g}" for p in snapshots["concentration_abs_p99"]))
    print(values["footer"]["text"])


if __name__ == "__main__":
    main()
