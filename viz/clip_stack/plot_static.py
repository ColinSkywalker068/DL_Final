"""Draw the clip as four stacks of 11 tilted heat maps (PNG and PDF)."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon
from matplotlib.transforms import Affine2D
import numpy as np

from style import BLOCKS, CHANNELS, GROUPS, RAMPS, scale

INK, MUTED, LINE = "#191919", "#666666", "#c2c2c2"
W, H, SHEAR = 1.2, 0.43, 0.40      # sheet width, foreshortened depth, sideways lean of the far edge
STEP, GAP, PITCH = 0.365, 0.12, 1.70  # layer spacing, extra space between fields, frame spacing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("output", type=Path, help="PNG path; a PDF is written beside it")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    for path in font_manager.findSystemFonts():
        if Path(path).name.startswith("Lato-"):
            font_manager.fontManager.addfont(path)
    family = "Lato" if "Lato" in font_manager.get_font_names() else "DejaVu Sans"
    plt.rcParams.update({"font.family": family, "mathtext.fontset": "custom", "mathtext.it": f"{family}:italic",
                         "mathtext.rm": family, "mathtext.cal": family, "pdf.fonttype": 42})
    cmaps = {name: LinearSegmentedColormap.from_list(name, stops, N=512) for name, stops in RAMPS.items()}
    clip = np.load(args.clip)
    values, time, start = clip["values"], clip["time"], int(clip["start"])
    frames = len(values)

    level, z = [], 0.0
    for b, (_, members) in enumerate(BLOCKS):
        z -= GAP if b else 0
        for _ in members:
            level.append(z)
            z -= STEP
    bottom, top = level[-1], level[0] + H

    # 16:9 canvas with one unit the same length in x and y.
    y0, y1 = bottom - 0.46, top + 0.14
    span = (y1 - y0) * 16 / 9
    content = (-1.22, PITCH * (frames - 1) + W + SHEAR + 0.98)
    x0 = (content[0] + content[1] - span) / 2
    x1 = x0 + span
    assert x0 <= content[0] and x1 >= content[1], "content is wider than 16:9"
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.axis("off")

    order = 0
    for f in range(frames):
        left = f * PITCH
        for c in reversed(range(len(CHANNELS))):     # bottom sheet first, so upper sheets cover lower ones
            order += 1
            _, ramp, low, high = scale(c)
            corner = (left, level[c])
            # Unit square -> tilted sheet: x runs right, y runs away from the viewer.
            sheet = Affine2D(np.array([[W, SHEAR, corner[0]], [0, H, corner[1]], [0, 0, 1]])) + ax.transData
            image = ax.imshow(values[f, c].T, origin="lower", extent=(0, 1, 0, 1), cmap=cmaps[ramp],
                              vmin=low, vmax=high, interpolation="bilinear", zorder=order, aspect="auto")
            image.set_transform(sheet)
            ax.add_patch(Polygon([(0, 0), (1, 0), (1, 1), (0, 1)], closed=True, transform=sheet, fill=False,
                                 edgecolor="white", linewidth=1.6, zorder=order + 0.5))
        ax.text(left + W / 2, bottom - 0.10, f"Frame {start + f}", ha="center", va="top", fontsize=17, color=INK,
                fontweight="bold")
        ax.text(left + W / 2, bottom - 0.27, f"t = {time[f]:.2f}", ha="center", va="top", fontsize=15, color=MUTED)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)

    for title, members in BLOCKS:
        hi, lo = level[members[0]] + 0.17, level[members[-1]] - 0.01
        mid = (level[members[0]] + level[members[-1]]) / 2 + 0.08
        ax.plot([-0.27, -0.27], [lo, hi], color=LINE, lw=1.2, solid_capstyle="butt")
        ax.text(-0.33, mid, title.replace(" tensor", "\ntensor"), ha="right", va="center", fontsize=16, color=INK,
                linespacing=1.15)
        for c in members:
            symbol, sub = CHANNELS[c]
            ax.text(-0.06, level[c] + 0.08, f"${symbol}_{{{sub}}}$" if sub else f"${symbol}$", ha="right",
                    va="center", fontsize=17, color=INK)

    sign = lambda value: f"{value:g}".replace("-", "−")
    ax.text(-0.33, bottom - 0.10, f"α = {sign(float(clip['alpha']))}, ζ = {sign(float(clip['zeta']))}", ha="right", va="top",
            fontsize=15, color=MUTED)
    ax.text(-0.33, bottom - 0.27, f"trajectory {int(clip['trajectory'])}", ha="right", va="top", fontsize=15, color=MUTED)

    # One colour bar per scale, level with the sheets it belongs to.
    right = PITCH * (frames - 1) + W + SHEAR + 0.10
    rows = {0: [0], 1: [1, 2], 2: [3], 3: [5], 4: [7, 8, 9, 10]}
    names = {0: "$c$", 1: "$v$", 2: "$D_{xx}, D_{yy}$", 3: "$D_{xy}, D_{yx}$", 4: "$E$"}
    for g, (_, _, ramp, low, high, ticks) in enumerate(GROUPS):
        y = np.mean([level[c] for c in rows[g]]) + 0.10
        ax.imshow(np.linspace(0, 1, 512)[None], extent=(right, right + 0.84, y, y + 0.06), cmap=cmaps[ramp],
                  aspect="auto", zorder=5)
        ax.text(right, y + 0.095, names[g], ha="left", va="bottom", fontsize=15, color=INK)
        for k, tick in enumerate(ticks):
            ax.text(right + 0.42 * k, y - 0.03, tick, ha=("left", "center", "right")[k], va="top", fontsize=12.5,
                    color=MUTED)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)

    fig.savefig(args.output, dpi=args.dpi)
    fig.savefig(args.output.with_suffix(".pdf"), dpi=args.dpi)


if __name__ == "__main__":
    main()
