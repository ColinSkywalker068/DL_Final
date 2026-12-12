"""Build the augmentation figures from the local active_matter training clip."""

import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True

import numpy as np

from augment import CLIP_PATH, d4, shift


ROOT = Path(__file__).resolve().parent
DPI = 300
WIDTH = 4000
MARGIN = 100
PANEL_BOTTOM = 270
CAPTION_BASELINE = 124
CAPTION_SIZE = 31.25
INK = "#1f2430"
FONT = "/usr/share/fonts/truetype/lato/Lato-Bold.ttf"
CAPTIONS = ("Original", "Shift", "D4")
MAIN_SHIFT = (96, 64)
MAIN_GROUP = 1
OVERVIEW_SHIFTS = (
    (0, 85), (0, 170),
    (85, 0), MAIN_SHIFT,
    (85, 170), (170, 0),
    (170, 85), (170, 170),
)
MARKER = (194, 104)


def canvas(content_height):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    height = MARGIN + content_height + PANEL_BOTTOM
    figure = Figure(figsize=(WIDTH / DPI, height / DPI), dpi=DPI, facecolor="white")
    FigureCanvasAgg(figure)
    return figure


def panel(figure, field, left, bottom, side, style):
    height = figure.get_figheight() * DPI
    x0, x1 = left / WIDTH, (left + side) / WIDTH
    y0, y1 = bottom / height, (bottom + side) / height
    # Keep float rounding from adding a pixel when Agg rounds up image bounds.
    x1, y1 = np.nextafter((x1, y1), (x0, y0))
    axes = figure.add_axes((x0, y0, x1 - x0, y1 - y0), frameon=False)
    axes.set_axis_off()
    # The axes are already square in pixels.
    axes.imshow(field.T, origin="lower", interpolation="none", aspect="auto", **style)
    return axes


def caption(figure, text, center):
    height = figure.get_figheight() * DPI
    figure.text(center / WIDTH, CAPTION_BASELINE / height, text, ha="center", va="baseline",
                color=INK, fontsize=CAPTION_SIZE, fontfamily="Lato", fontweight="bold")


def main_layout(frames, style):
    gap, side = 100, 1200
    figure = canvas(side)
    panels = []
    for i, (frame, text) in enumerate(zip(frames, CAPTIONS, strict=True)):
        left = MARGIN + i * (side + gap)
        panels.append(panel(figure, frame[0], left, PANEL_BOTTOM, side, style))
        caption(figure, text, left + side / 2)
    return figure, panels


def panel_points(points, size):
    """Positions of the same samples in the original, shifted and g=1 fields."""
    x, y = points.T
    return points, (points + MAIN_SHIFT) % size, np.column_stack((size - 1 - y, x))


def mark_panels(panels, size):
    shifted = panels[1]
    for line, offset in zip((shifted.axvline, shifted.axhline), MAIN_SHIFT, strict=True):
        line(offset - 0.5, color=INK, linewidth=2.25, linestyle=(0, (4, 3)), alpha=0.7)
    for axes, points in zip(panels, panel_points(np.array([MARKER]), size), strict=True):
        x, y = points[0]
        axes.plot(x, y, marker="o", markersize=19.6, markerfacecolor="white", markeredgecolor=INK,
                  markeredgewidth=1.35, linestyle="none")


def draw_velocity(panels, frames):
    from matplotlib import patheffects

    # Leave room for the arrowheads both before and after the periodic shift.
    offsets = 27 * np.arange(9)
    gx, gy = np.meshgrid(14 + offsets, 15 + offsets, indexing="ij")
    points = np.column_stack((gx.ravel(), gy.ravel()))
    grids = panel_points(points, frames[0].shape[-1])
    scale = 0.26 / 2.2
    min_speed = 4 * scale
    halo = [patheffects.withStroke(linewidth=0.8, foreground="white", joinstyle="round")]
    for axes, frame, grid in zip(panels, frames, grids, strict=True):
        x, y = grid.T
        vx, vy = frame[1:3, x, y]
        speed = np.hypot(vx, vy)
        stretch = np.ones_like(speed)
        np.divide(min_speed, speed, out=stretch, where=(speed > 0) & (speed < min_speed))
        axes.quiver(x, y, vx * stretch, vy * stretch,
                    angles="xy", scale_units="xy", scale=scale, pivot="middle",
                    units="inches", width=0.0286, headwidth=4.3, headlength=4.6, headaxislength=4.0,
                    minshaft=1.6, minlength=0, color=INK, path_effects=halo)


def overview(frame, style):
    tile, gap = 400, 44
    block_width, block_height = 2 * tile + gap, 4 * tile + 3 * gap
    block_gap = (WIDTH - 2 * MARGIN - block_height - 2 * block_width) // 2
    figure = canvas(block_height)
    panel(figure, frame[0], MARGIN, PANEL_BOTTOM, block_height, style)
    caption(figure, "Original", MARGIN + block_height / 2)

    shifted = [shift(frame, dx, dy)[0] for dx, dy in OVERVIEW_SHIFTS]
    dihedral = [d4(frame, group)[0] for k in range(4) for group in (k, k + 4)]
    for i, (fields, text) in enumerate(((shifted, "Shift"), (dihedral, "D4"))):
        left = MARGIN + block_height + block_gap + i * (block_width + block_gap)
        for index, field in enumerate(fields):
            row, col = divmod(index, 2)
            panel(figure, field, left + col * (tile + gap), PANEL_BOTTOM + (3 - row) * (tile + gap), tile, style)
        caption(figure, text, left + block_width / 2)
    return figure


def save(figure, stem):
    metadata = {"png": {}, "pdf": {"CreationDate": None, "ModDate": None}, "svg": {"Date": None}}
    for suffix, fields in metadata.items():
        figure.savefig(ROOT / f"{stem}.{suffix}", dpi=DPI, facecolor="white", metadata=fields)
    figure.clear()
    print(f"Wrote {stem}.{{png,pdf,svg}}")


def build():
    import matplotlib as mpl
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap

    font_manager.fontManager.addfont(FONT)
    mpl.rcParams.update({"svg.hashsalt": "active-matter-augmentations", "svg.fonttype": "path", "pdf.fonttype": 42})
    source_style = runpy.run_path(str(CLIP_PATH.with_name("style.py")))
    _, ramp, vmin, vmax = source_style["scale"](0)
    cmap = LinearSegmentedColormap.from_list(ramp, source_style["RAMPS"][ramp], N=512)
    style = {"cmap": cmap, "vmin": vmin, "vmax": vmax}

    with np.load(CLIP_PATH, allow_pickle=False) as source:
        frame = source["values"][0]
    frames = frame, shift(frame, *MAIN_SHIFT), d4(frame, MAIN_GROUP)

    figure, _ = main_layout(frames, style)
    save(figure, "augmentations")
    figure, panels = main_layout(frames, style)
    mark_panels(panels, frame.shape[-1])
    save(figure, "augmentations_marked")
    save(overview(frame, style), "augmentations_all")
    figure, panels = main_layout(frames, style)
    draw_velocity(panels, frames)
    save(figure, "augmentations_velocity")


if __name__ == "__main__":
    with TemporaryDirectory(dir=ROOT, prefix=".matplotlib-") as cache:
        os.environ["MPLCONFIGDIR"] = cache
        os.environ["XDG_CACHE_HOME"] = cache
        build()
