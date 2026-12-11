"""Build the interactive frame cloud and optionally render a static preview."""

import argparse
import html
from itertools import combinations, cycle
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go


COLORS = ("#257de0", "#f47230")
MARKERS = {
    "original": ("original", "circle", "o"),
    "rot90": ("rotate 90°", "diamond", "D"),
    "rot180": ("rotate 180°", "square", "s"),
    "flip": ("mirror", "x", "x"),
    "rot270": ("rotate 270°", "circle-open", "^"),
    "flip_rot90": ("mirror with 90° rotation", "diamond-open", "v"),
    "flip_rot180": ("mirror with 180° rotation", "square-open", "P"),
    "flip_rot270": ("mirror with 270° rotation", "cross", "+"),
}


def label(point):
    return f"α {point['alpha']:g}, ζ {point['zeta']:g}".replace("-", "−")


def point_lookup(points):
    lookup = {}
    for row, point in enumerate(points):
        groups = lookup.setdefault(point["trajectory"], {})
        groups.setdefault(point["augmentation"], {})[point["start"]] = row
    return lookup


def distance_rows(data):
    """Return the full-space RMS distance comparisons shared by HTML and Markdown."""
    points = data["points"]
    distances = np.array(data["rms_distance"])
    lookup = point_lookup(points)
    rows = []
    originals = []
    for groups in lookup.values():
        original = groups.get("original")
        if not original:
            continue
        starts = sorted(original)
        who = label(points[original[starts[0]]])
        originals.append((who, original))
        adjacent = [distances[original[s], original[s + 1]] for s in starts if s + 1 in original]
        if adjacent:
            rows.append((who, "next window (t → t+1, 3 of 4 frames shared)", float(np.mean(adjacent))))
        first, last = starts[0], starts[-1]
        if first != last:
            rows.append((who, f"first → last window (t = {first} → {last})", distances[original[first], original[last]]))
        for aug in MARKERS:
            if aug == "original" or aug not in groups:
                continue
            other = groups[aug]
            same_start = [distances[original[s], other[s]] for s in starts if s in other]
            if same_start:
                rows.append((who, f"same window, {MARKERS[aug][0]}", float(np.mean(same_start))))

    for (who_a, first), (who_b, second) in combinations(originals, 2):
        same_start = [distances[first[s], second[s]] for s in sorted(first.keys() & second.keys())]
        if same_start:
            rows.append(("both", f"{who_a} vs {who_b}, same start", float(np.mean(same_start))))
    return rows


def plot_series(points):
    for color, (trajectory, groups) in zip(cycle(COLORS), point_lookup(points).items()):
        for aug in MARKERS:
            if aug in groups:
                rows = [row for _, row in sorted(groups[aug].items())]
                yield color, trajectory, aug, rows


def interactive_figure(points, xyz, explained, axes):
    fig = go.Figure()
    for color, trajectory, aug, rows in plot_series(points):
        name, symbol, _ = MARKERS[aug]
        who = label(points[rows[0]])
        hover = [f"{label(points[i])}<br>window start t = {points[i]['start']}<br>{name}" for i in rows]
        original = aug == "original"
        fig.add_trace(go.Scatter3d(
            x=xyz[rows, 0], y=xyz[rows, 1], z=xyz[rows, 2], name=f"{who} · {name}", legendgroup=trajectory,
            mode="lines+markers" if original else "markers",
            line=dict(color=color, width=5) if original else None,
            marker=dict(color=color, symbol=symbol, size=5 if original else 4,
                        line=dict(color="#ffffff", width=1), opacity=1 if original else 0.8),
            text=hover, hoverinfo="text"))
        if original:
            end = rows[-1]
            fig.add_trace(go.Scatter3d(
                x=[xyz[end, 0]], y=[xyz[end, 1]], z=[xyz[end, 2]], mode="text", showlegend=False,
                text=[f"  {who}, t = {points[rows[0]]['start']}→{points[end]['start']}"],
                textposition="middle right", textfont=dict(color="#191919", size=12), hoverinfo="skip"))
        else:
            fig.add_trace(go.Scatter3d(
                x=xyz[rows, 0], y=xyz[rows, 1], z=xyz[rows, 2], mode="lines", legendgroup=trajectory,
                name=f"{who} · {name} path", visible="legendonly",
                line=dict(color=color, width=2, dash="dot"), hoverinfo="skip"))

    axis = dict(backgroundcolor="#ffffff", gridcolor="#e6e6e6", zerolinecolor="#cccccc",
                color="#666666", showspikes=False)
    count = len(point_lookup(points))
    trajectories = {1: "one trajectory", 2: "two trajectories"}.get(count, f"{count} trajectories")
    fig.update_layout(
        template="plotly_white", height=720, margin=dict(l=0, r=0, t=70, b=0),
        title=dict(text=(f"Raw model-input windows of {trajectories}, PCA to 3D "
                         f"({sum(explained):.0%} of variance shown)"), font=dict(size=17, color="#191919")),
        legend=dict(font=dict(color="#191919", size=12), itemsizing="constant", groupclick="toggleitem",
                    title=dict(text="Click to show or hide; dotted paths start hidden")),
        scene=dict(xaxis=dict(title=axes[0], **axis), yaxis=dict(title=axes[1], **axis),
                   zaxis=dict(title=axes[2], **axis), aspectmode="data"))
    return fig


def write_html(data, fig, target, plotlyjs):
    points = data["points"]
    table = "\n".join(f"<tr><td>{html.escape(a)}</td><td>{html.escape(b)}</td><td>{c:.2f}</td></tr>"
                      for a, b, c in distance_rows(data))
    norms = np.array(data["rms_norm"])
    baselines = []
    for groups in point_lookup(points).values():
        if "original" in groups:
            rows = list(groups["original"].values())
            baselines.append(f"{np.sqrt(2) * norms[rows].mean():.2f} for {label(points[rows[0]])}")
    comparison = (f". Two unrelated fields of this size sit at about √2 × their size, "
                  f"{' and '.join(baselines)}" if baselines else "")

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Frame cloud: raw windows</title>
<style>
body {{ font-family: system-ui, sans-serif; color: #191919; background: #ffffff; margin: 24px auto; max-width: 1100px; }}
p, li {{ color: #333333; line-height: 1.5; }}
table {{ border-collapse: collapse; margin-top: 8px; }}
td, th {{ padding: 4px 12px; border-bottom: 1px solid #e6e6e6; text-align: left; }}
td:last-child, th:last-child {{ text-align: right; font-variant-numeric: tabular-nums; }}
</style></head><body>
{fig.to_html(full_html=False, include_plotlyjs="cdn" if plotlyjs == "cdn" else True, div_id="frame-cloud")}
<p>Each dot is one pack-normalized 4-frame window from 11 physical channels on a 224 × 224 grid
({data['dim']:,} values). The solid curves join original windows in time. Copies use <code>D4Transform</code>,
which rotates velocity and tensor channels with the field. Across all {len(points)} points, the first three PCs keep
{sum(data['explained'][:3]):.0%} of the variance.</p>
<p>The table gives root-mean-square differences per value in normalized units{comparison}.</p>
<table><thead><tr><th>Trajectory</th><th>Pair</th><th>Distance</th></tr></thead><tbody>
{table}
</tbody></table>
</body></html>"""
    target.write_text(page, encoding="utf-8")


def write_png(points, xyz, explained, axes, target):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    figure = Figure(figsize=(16, 7.2), dpi=100, facecolor="white")
    FigureCanvasAgg(figure)
    figure.subplots_adjust(left=0.035, right=0.94, bottom=0.14, top=0.88, wspace=0.05)
    figure.suptitle(f"Raw active-matter windows and their D4 copies\nPCA keeps {sum(explained):.0%} of variance",
                    fontsize=19, y=0.956)

    series = list(plot_series(points))
    span = np.ptp(xyz, axis=0)
    for i, (elev, azim) in enumerate(((22, -62), (20, 34)), start=1):
        ax = figure.add_subplot(1, 2, i, projection="3d")
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect(np.where(span > 0, span, 1))
        ax.set(xlabel=axes[0], ylabel=axes[1], zlabel=axes[2])
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((1, 1, 1, 1))
            axis.set_major_locator(MaxNLocator(nbins=5))
        for color, _, aug, rows in series:
            x, y, z = xyz[rows].T
            original = aug == "original"
            if original:
                ax.plot(x, y, z, color=color, linewidth=1.8)
            style = {} if MARKERS[aug][2] in {"x", "+"} else {"edgecolors": "white"}
            ax.scatter(x, y, z, color=color, marker=MARKERS[aug][2], s=36 if original else 29,
                       alpha=1 if original else 0.8, linewidths=0.8, depthshade=False, **style)

    trajectory_handles = {}
    for color, trajectory, _, rows in series:
        trajectory_handles.setdefault(trajectory, Line2D([], [], color=color, lw=2, label=label(points[rows[0]])))
    present = {aug for _, _, aug, _ in series}
    marker_handles = [Line2D([], [], color="#444444", marker=marker, linestyle="none", label=name)
                      for aug, (name, _, marker) in MARKERS.items() if aug in present]
    handles = [*trajectory_handles.values(), *marker_handles]
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.045),
                  ncols=min(6, len(handles)), fontsize=12, frameon=False)
    figure.savefig(target, facecolor="white")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json", type=Path, help="JSON generated by compute.py")
    parser.add_argument("html", type=Path, help="output HTML page")
    parser.add_argument("--plotlyjs", choices=("cdn", "inline"), default="cdn")
    parser.add_argument("--png", type=Path, metavar="PATH", help="output a Matplotlib preview")
    args = parser.parse_args()

    data = json.loads(args.json.read_text(encoding="utf-8"))
    xyz = np.array(data["coords"])
    xyz = np.pad(xyz, ((0, 0), (0, 3 - xyz.shape[1])))
    explained = (data["explained"][:3] + [0.0] * 3)[:3]
    axes = [f"PC{i} ({share:.0%})" for i, share in enumerate(explained, start=1)]
    fig = interactive_figure(data["points"], xyz, explained, axes)
    write_html(data, fig, args.html, args.plotlyjs)
    print(f"wrote {args.html}")
    if args.png is not None:
        write_png(data["points"], xyz, explained, axes, args.png)
        print(f"wrote {args.png}")


if __name__ == "__main__":
    main()
