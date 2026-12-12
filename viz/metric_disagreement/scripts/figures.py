"""Render the stage 3 figures and export their plotted observations."""

from collections import defaultdict
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.patches import Patch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib import patheffects
from matplotlib.transforms import Bbox
import numpy as np

from analysis_common import ABS_CORR, LOSS, ROOT, VARIANCE, cohorts, csv_read, csv_write, value
from analysis_stats import simple_spearman
from stage3_common import (
    ENERGY, FAMILIES, FIGURE_NAMES, F_METRICS, F_RUNS, G_RUNS, H_METRICS, H_PAIRS, MINING_OFF,
    MSE, NORMALIZED, PR, RANK, REGRET_COHORTS, REGRET_CSV, REGRET_METRICS, RHO, S1_FRACTIONS,
    S1_RUNS, S1_VALIDATION, SD, TOP1, healthy_correlation, h_rows, method, one, ordered, point,
    run_row, supplied,
)

INK, GREY, LIGHT = "#1f2430", "#5b6270", "#c3c8d1"
ORANGE, AQUA, VIOLET = "#f47230", "#00b894", "#6a4ce2"
STYLE = {"VICReg": (ORANGE, "s", False), "SIGReg": (AQUA, "o", False),
         "SIGReg + D4": (AQUA, "o", True), RHO: (VIOLET, "D", False),
         MINING_OFF: (VIOLET, "D", True), "JEPA only": (INK, "x", False)}
FOLDER = ROOT / "figures"
DATA = FOLDER / "data"
FIGSIZE = (13.333, 7.5)
MARKER_SIZE = 13
SOURCE_COLORS = ("#2a6fdb", "#d1495b", "#8f9bb3", "#e3c567")


def configure():
    font_dir = Path("/usr/share/fonts/truetype/lato")
    for face in ("Regular", "Bold", "Italic", "BoldItalic"):
        font_manager.fontManager.addfont(font_dir / f"Lato-{face}.ttf")
    mpl.rcParams.update({
        "font.family": "Lato", "font.size": 16, "axes.labelsize": 16, "axes.titlesize": 18,
        "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK, "axes.edgecolor": LIGHT,
        "figure.facecolor": "white", "savefig.facecolor": "white", "xtick.color": GREY, "ytick.color": GREY,
        "mathtext.fontset": "custom", "mathtext.rm": "Lato", "mathtext.it": "Lato:italic",
        "mathtext.bf": "Lato:bold", "mathtext.cal": "Lato",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "svg.fonttype": "none", "svg.hashsalt": "e1-metric-disagreement", "pdf.fonttype": 42,
    })


class Figure:
    def __init__(self, name, title, note, note_size=16):
        self.name = name
        self.fig = plt.figure(figsize=FIGSIZE)
        self.fig.text(.038, .946, title, fontsize=24, weight="bold", va="top")
        self.fig.text(.038, .032, note, color=GREY, fontsize=note_size, va="bottom")
        self.markers = []
        self.labels = []

    def axes(self, bounds, *, grid=True, **kwargs):
        ax = self.fig.add_axes(bounds, **kwargs)
        if grid:
            ax.grid(axis="y", color="#e8eaee", linewidth=.55)
        return ax

    def mark(self, ax, x, y, marker, color, size=MARKER_SIZE, hollow=False, alpha=1, *, clip_on=True):
        edge = color if hollow or marker == "x" else "white"
        width = 2.5 if hollow or marker == "x" else 1.5 if size > 6 else 0
        ax.plot(x, y, linestyle="none", marker=marker, markersize=size, color=color,
                markeredgecolor=edge, markeredgewidth=width, markerfacecolor="white" if hollow else color,
                alpha=alpha, zorder=4 if size > 6 else 2, clip_on=clip_on)
        shape = MarkerStyle(marker)
        extent = shape.get_path().get_extents(shape.get_transform())
        marker_extent = Bbox.from_extents(*(extent.extents * size)).padded(width / 2)
        for xval, yval in zip(np.atleast_1d(x), np.atleast_1d(y)):
            self.markers.append((ax, xval, yval, marker_extent))

    def label(self, ax, x, y, text, **kwargs):
        artist = ax.text(x, y, text, zorder=9, **kwargs)
        self.labels.append((ax, artist))
        return artist

    def marker_boxes(self, ax=None):
        result = []
        for owner, x, y, extent in self.markers:
            if ax is not None and ax is not owner:
                continue
            px, py = owner.transData.transform((x, y))
            assert owner.bbox.contains(px, py), (self.name, "marker outside the axes", x, y)
            bounds = extent.extents * (self.fig.dpi / 72) + [px, py, px, py]
            result.append(Bbox.from_extents(*bounds))
        return result

    def verify(self):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        boxes = []
        texts = [(None, t) for t in self.fig.texts] + self.labels
        known = {id(t) for _, t in texts}
        for ax in self.fig.axes:
            tick_texts = []
            for axis in (ax.xaxis, ax.yaxis):
                low, high = sorted(axis.get_view_interval())
                for tick in axis.get_major_ticks():
                    if low - abs(low) * 1e-10 <= tick.get_loc() <= high + abs(high) * 1e-10:
                        tick_texts.extend((tick.label1, tick.label2))
            texts.extend((None, t) for t in
                         [ax.xaxis.label, ax.yaxis.label, ax.title, ax._left_title, ax._right_title,
                          *tick_texts, *ax.texts] if id(t) not in known)
            if ax.get_legend():
                texts.extend((None, t) for t in ax.get_legend().get_texts())
        markers = self.marker_boxes()
        for owner, artist in texts:
            if not artist.get_visible() or not artist.get_text():
                continue
            box = artist.get_window_extent(renderer)
            name = artist.get_text().replace("\n", " ")
            assert contains(self.fig.bbox, box, 2), (self.name, "clipped text", name, box.bounds)
            for other, other_name in boxes:
                assert not box.overlaps(other), (self.name, "overlapping text", name, other_name)
            boxes.append((box, name))
            assert not any(box.overlaps(marker) for marker in markers), (self.name, "text over marker", name)
            if owner is not None:
                assert contains(owner.bbox, box, 3), (self.name, "text crossing an axis", name)
        for _, artist in self.labels:
            assert artist.get_fontsize() >= 16

    def save(self, rows):
        self.verify()
        csv_write(DATA / f"{self.name}.csv", rows)
        self.fig.savefig(FOLDER / f"{self.name}.svg", metadata={"Date": None})
        self.fig.savefig(FOLDER / f"{self.name}.pdf", metadata={"CreationDate": None, "ModDate": None})
        self.fig.savefig(FOLDER / f"{self.name}.png", dpi=300)
        plt.close(self.fig)
        print(f"Figure {self.name}: {len(rows)} CSV rows, rendered labels checked")


def contains(outer, inner, margin):
    return (outer.x0 + margin <= inner.x0 <= inner.x1 <= outer.x1 - margin
            and outer.y0 + margin <= inner.y0 <= inner.y1 <= outer.y1 - margin)


def numbers(row, *fields):
    return tuple(float(row[f]) for f in fields)


def plot_scatter(fig, ax, rows, x, y, *, clip_on=True):
    named = {}
    for family in (None, *FAMILIES):
        group = [r for r in rows if (method(r) == family if family else method(r) not in STYLE)
                 and value(r, x) is not None and value(r, y) is not None]
        if not group:
            continue
        xpos, ypos = np.asarray([numbers(r, x, y) for r in group]).T
        circ = (LIGHT, "o", False)
        color, marker, hollow = STYLE[family] if family else circ
        fig.mark(ax, xpos, ypos, marker, color, MARKER_SIZE if family else 5, hollow, 1 if family else .6,
                 clip_on=clip_on)
        if family:
            named[family] = (group, np.column_stack((xpos, ypos)))
    return named


def direct_labels(fig, ax, named, *, mse=False, fixed=None, anchor_rightmost=(), clear=None):
    """Place labels near their clusters in rendered coordinates."""
    fig.fig.canvas.draw()
    renderer = fig.fig.canvas.get_renderer()
    reserved = [t.get_window_extent(renderer).padded(3) for owner, t in fig.labels if owner is ax]
    markers = [box.padded(2) for box in fig.marker_boxes(ax)]
    obstacles = {}
    for family, other_families in (clear or {}).items():
        centers = [p for other in other_families for p in ax.transData.transform(named[other][1])]
        obstacles[family] = [box for box in markers if any(box.contains(*p) for p in centers)]
    anchors = []
    for family, (group, positions) in named.items():
        name = family.replace(" without mining", " without\nmining")
        if mse:
            errors = [value(r, MSE) for r in group]
            name = family + f"\nMSE {min(errors):.3f}–{max(errors):.3f}"
        target = np.median(ax.transData.transform(positions), axis=0)
        if fixed and family in fixed:
            preferred = ax.transAxes.transform(fixed[family])
        else:
            preferred = target
        anchors.append((family, name, preferred))
    for family, name, preferred in anchors:
        artist = fig.label(ax, 0, 0, name, transform=ax.transAxes, va="center", ha="center",
                           linespacing=1.07, weight="bold")
        bbox = artist.get_window_extent(renderer)
        w, h = bbox.width / 2, bbox.height / 2
        # A label's center must leave both its complete text box and padding inside the axes.
        xs = np.arange(ax.bbox.x0 + w + 7, ax.bbox.x1 - w - 6, 5)
        ys = np.arange(ax.bbox.y0 + h + 7, ax.bbox.y1 - h - 6, 5)
        candidates = sorted(((x, y) for x in xs for y in ys),
                            key=lambda p: (p[0] - preferred[0]) ** 2 + (p[1] - preferred[1]) ** 2)
        for x, y in candidates:
            box = Bbox.from_extents(x - w, y - h, x + w, y + h)
            if any(box.overlaps(other) for other in (*reserved, *markers)):
                continue
            targets = sorted(ax.transData.transform(named[family][1]),
                             key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)
            if family in anchor_rightmost:
                targets = [max(targets, key=lambda p: p[0])]
            leader = None
            for target in targets:
                edge = np.clip(target, (box.x0 - 4, box.y0 - 4), (box.x1 + 4, box.y1 + 4))
                delta = target - edge
                length = np.linalg.norm(delta)
                if length <= 23:
                    if family in anchor_rightmost:
                        continue
                    break
                end = target - delta * 10 / length
                segment = MplPath([edge, end])
                if any(segment.intersects_bbox(m, filled=False) for m in obstacles.get(family, ())):
                    continue
                leader = ax.transAxes.inverted().transform((edge, end))
                break
            else:
                continue
            artist.set_position(ax.transAxes.inverted().transform((x, y)))
            reserved.append(box.padded(4))
            if leader is not None:
                start, end = leader
                ax.add_line(Line2D(*zip(start, end), transform=ax.transAxes, color=GREY,
                                   lw=.75, alpha=.75, zorder=3))
            break
        else:
            raise ValueError(f"{fig.name}: cannot place {name}")


def corr_text(row, *, counts=False):
    rho, low, high = numbers(row, "spearman", "spearman_ci95_low", "spearman_ci95_high")
    result = f"Spearman ρ {rho:+.2f}   (95% CI {low:+.2f} to {high:+.2f})".replace("-", "−")
    if counts:
        result += f"\n{row['n_runs']} healthy runs · {row['n_configurations']} configurations"
    return result


def foot(level, rows, convention=""):
    return f"{level} · n = {len(rows)}" + (f" · {convention}" if convention else "")


def scatter_points(rows, x, y):
    return [point(r, x, y, "scale_collapsed") for r in rows if value(r, x) is not None and value(r, y) is not None]


def rank_limits(ax):
    ax.set(xlim=(0, 64), xticks=[0, 16, 32, 48, 64], xlabel="Centered effective rank (max 64)")


def mse_axis(ax):
    ax.set(yscale="log", ylabel="Combined validation MSE", ylim=(.0037, .9),
           yticks=[.005, .01, .02, .05, .1, .2, .5])
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_locator(ticker.NullLocator())


def figure_a(rows):
    fig = Figure(FIGURE_NAMES[0], "High effective rank does not mean a healthy representation",
                 foot("Frozen validation, d = 64", rows, "Conventional ranking favors higher rank and variance"))
    ax = fig.axes((.11, .19, .85, .67))
    rank_limits(ax)
    ax.set(yscale="log", ylim=(1e-5, 300), ylabel="Raw centered total variance")
    ax.axhspan(1e-5, .01, color="#f1f2f5", zorder=0)
    fig.label(ax, .027, .355, "Scale-collapsed: variance < 0.01", color=GREY, transform=ax.transAxes)
    named = plot_scatter(fig, ax, rows, RANK, VARIANCE)
    direct_labels(fig, ax, named, mse=True, fixed={
        "VICReg": (.87, .72), "SIGReg": (.355, .941), "SIGReg + D4": (.17, .65),
        RHO: (.43, .63), MINING_OFF: (.63, .65), "JEPA only": (.69, .23),
    }, anchor_rightmost=("SIGReg", "SIGReg + D4"))
    fig.save([point(r, RANK, VARIANCE, MSE, "scale_collapsed") for r in rows])


def format_number(num, digits=3):
    return f"{num:.{digits}g}" if abs(num) >= .001 else f"{num:.{digits - 1}e}"


def scientific(num):
    mantissa, exponent = f"{num:.1e}".split("e")
    superscripts = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{mantissa}×10{str(int(exponent)).translate(superscripts)}"


def checkpoint_label(field, number):
    if field == RANK:
        return f"{number:.1f}"
    if field == MSE:
        return f"{number:.4f}"
    if field == LOSS or (field == VARIANCE and number < .001):
        return scientific(number)
    return f"{number:.3g}"


def figure_a2(table):
    rows = supplied(table)
    fig = Figure(FIGURE_NAMES[1], "In the supplied baselines, the highest rank belongs to a collapsed encoder",
                 foot("Documented validation, d = 128", rows, "Median across channels for the SD panel"))
    left = fig.axes((.18, .22, .35, .58))
    right = fig.axes((.60, .22, .35, .58), sharey=left)
    left.set(xlim=(0, 128), xticks=[0, 32, 64, 96, 128], xlabel="Centered effective rank (max 128)")
    right.set(xscale="log", xlim=(6e-7, .22), xlabel="Median per-channel SD",
              xticks=[1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    right.xaxis.set_minor_locator(ticker.NullLocator())
    names = ("VICReg", "SIGReg", "JEPA only")
    left.set(ylim=(2.6, -.6), yticks=range(3), yticklabels=names)
    right.tick_params(axis="y", labelleft=False, length=0)
    for i, family in enumerate(names):
        row = next(r for r in rows if method(r) == family)
        for ax, field in ((left, RANK), (right, SD)):
            number = value(row, field)
            color, marker, hollow = STYLE[family]
            fig.mark(ax, number, i, marker, color, hollow=hollow)
            left_of_dot = field == SD and number > .01
            x = number + 7 if field == RANK else number / 1.6 if left_of_dot else number * 1.6
            label = f"{number:.2f}" if field == RANK else format_number(number)
            fig.label(ax, x, i, label, ha="right" if left_of_dot else "left", va="center")
    fig.save([point(r, RANK, SD, "scale_collapsed", "representation", "n_windows") for r in rows])


def figure_b(rows):
    stat = healthy_correlation(RANK)
    fig = Figure(FIGURE_NAMES[2], "Across methods, higher effective rank goes with worse prediction of physics",
                 foot("Frozen validation, d = 64", rows, "Conventional ranking favors higher rank and lower MSE"))
    ax = fig.axes((.11, .19, .85, .67))
    rank_limits(ax)
    mse_axis(ax)
    fig.label(ax, .03, .95, corr_text(stat, counts=True) + "\nA useful rank metric would slope down",
              transform=ax.transAxes, va="top", color=GREY)
    direct_labels(fig, ax, plot_scatter(fig, ax, rows, RANK, MSE), fixed={
        "VICReg": (.86, .61), "SIGReg": (.15, .40), "SIGReg + D4": (.16, .08),
        RHO: (.53, .058), MINING_OFF: (.53, .47), "JEPA only": (.84, .84),
    })
    fig.save(scatter_points(rows, RANK, MSE))


def panel_break(left, right):
    for ax, x in ((left, 1), (right, 0)):
        half_dx = .0036 / ax.get_position().width
        ax.plot([x - half_dx, x + half_dx], [-.014, .014], transform=ax.transAxes,
                color=GREY, linewidth=1.1, clip_on=False)


def figure_c(rows):
    stat = healthy_correlation(VARIANCE)
    fig = Figure(FIGURE_NAMES[3], "Total variance says almost nothing about downstream error",
                 foot("Frozen validation, d = 64", rows, "Conventional ranking favors higher variance and lower MSE"))
    left = fig.axes((.11, .22, .245, .60))
    right = fig.axes((.378, .22, .582, .60), sharey=left)
    low = [r for r in rows if r["scale_collapsed"] == "True"]
    high = [r for r in rows if r["scale_collapsed"] == "False"]
    mse_axis(left)
    left.set(xscale="log", xlim=(2e-5, .0016), xticks=[1e-4, 1e-3])
    right.set(xscale="log", xlim=(.85, 210), xticks=[1, 10, 100])
    assert all(ax.get_xlim()[0] <= value(r, VARIANCE) <= ax.get_xlim()[1]
               for ax, group in ((left, low), (right, high)) for r in group)
    right.tick_params(axis="y", labelleft=False, length=0)
    right.spines["left"].set_visible(False)
    panel_break(left, right)
    fig.fig.text(.535, .122, "Raw centered total variance", ha="center")
    left.set_title("Scale-collapsed", loc="left", pad=9)
    right.set_title("Healthy", loc="left", pad=9)
    for ax in (left, right):
        ax.xaxis.set_minor_locator(ticker.NullLocator())
    fig.label(right, .03, .95, corr_text(stat, counts=True), transform=right.transAxes, va="top", color=GREY)
    direct_labels(fig, left, plot_scatter(fig, left, low, VARIANCE, MSE), fixed={"JEPA only": (.5, .75)})
    direct_labels(fig, right, plot_scatter(fig, right, high, VARIANCE, MSE), fixed={
        "VICReg": (.79, .72), "SIGReg": (.87, .32), "SIGReg + D4": (.84, .085),
        RHO: (.44, .055), MINING_OFF: (.37, .40),
    })
    fig.save([dict(point(r, VARIANCE, MSE, "scale_collapsed"), panel="collapsed" if r in low else "healthy")
              for r in rows])


def figure_d(rows):
    fig = Figure(FIGURE_NAMES[4], "JEPA only has the lowest raw loss and the worst validation error",
                 foot("Frozen val., d = 64", rows, "Lower loss and MSE preferred · Training-batch loss · Augmentation varies"))
    left = fig.axes((.105, .205, .40, .56))
    right = fig.axes((.557, .205, .40, .56), sharey=left)
    mse_axis(left)
    right.tick_params(axis="y", labelleft=False)
    for ax, field, subtitle, limits in (
            (left, LOSS, "Raw loss", (1.4e-6, 1.4)),
            (right, NORMALIZED, "Loss divided by latent variance", (.0005, 10))):
        ax.set(xscale="log", xlim=limits)
        ax.set_title(subtitle, loc="left", weight="bold", pad=46)
        stat = healthy_correlation(field)
        ax.text(0, 1.055, f"Healthy {corr_text(stat)}", transform=ax.transAxes, color=GREY, va="bottom")
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        named = plot_scatter(fig, ax, rows, field, MSE)
        fixed = ({
            "VICReg": (.79, .73), "SIGReg": (.42, .33), "SIGReg + D4": (.41, .14),
            RHO: (.72, .055), MINING_OFF: (.76, .42), "JEPA only": (.18, .79),
        } if field == LOSS else {
            "VICReg": (.62, .67), "SIGReg": (.19, .38), "SIGReg + D4": (.19, .095),
            RHO: (.36, .055), MINING_OFF: (.53, .38), "JEPA only": (.81, .79),
        })
        direct_labels(fig, ax, named, fixed=fixed)
    fig.save([point(r, LOSS, NORMALIZED, MSE, "augmentation", "d4_prob") for r in rows
              if value(r, LOSS) is not None or value(r, NORMALIZED) is not None])


def figure_e(rows):
    fields = ((RANK, "Effective rank", 1), (PR, "Participation ratio", 1), (VARIANCE, "Total variance", 1),
              (ENERGY, "Centered energy share", 1), (ABS_CORR, "Low |off-diag. corr.|", -1),
              (TOP1, "Low top-1 share", -1), (LOSS, "Low raw loss", -1),
              (NORMALIZED, "Low normalized loss", -1), (MSE, "Low validation MSE", -1))
    pairs = []
    for i, (y, y_label, y_sign) in enumerate(fields):
        for j, (x, x_label, x_sign) in enumerate(fields[:i + 1]):
            complete = [(value(r, x), value(r, y)) for r in rows if value(r, x) is not None and value(r, y) is not None]
            xx, yy = zip(*complete)
            rho = simple_spearman([x_sign * n for n in xx], [y_sign * n for n in yy])
            pairs.append(dict(row_metric=y, column_metric=x, row_label=y_label, column_label=x_label,
                              row_sign=y_sign, column_sign=x_sign, n_runs=len(complete), spearman=rho, row=i, column=j))
    geometry = [p["spearman"] for p in pairs if p["column"] < p["row"] < 6]
    downstream = [p["spearman"] for p in pairs if p["row"] == 8 and p["column"] < 6]
    assert min(geometry) > 0 and max(downstream) < min(geometry)
    fig = Figure(FIGURE_NAMES[5], "Geometry metrics agree with each other, not with downstream error",
                 foot("Frozen healthy validation, d = 64", rows, "Higher = conventionally better · +1 means identical ordering"))
    ax = fig.axes((.195, .21, .73, .65), grid=False)
    cmap = LinearSegmentedColormap.from_list("agreement", ("#2a6fdb", "#eef0f3", "#d1495b"))
    norm = mpl.colors.Normalize(-1, 1)
    position = [*range(8), 8.43]
    ax.set(xlim=(-.5, 9), ylim=(9, -.5))
    for p in pairs:
        x, y = position[p["column"]], position[p["row"]]
        rho = p["spearman"]
        diagonal = p["row"] == p["column"]
        ax.add_patch(Rectangle((x - .5, y - .5), 1, 1, facecolor="#eef0f3" if diagonal else cmap(norm(rho)),
                               edgecolor="white", linewidth=1.1))
        if not diagonal:
            fig.label(ax, x, y, f"{rho:+.2f}".replace("-", "−"), ha="center", va="center",
                      color="white" if abs(rho) >= .75 else INK)
    ax.set_xticks(position, ["Effective\nrank", "Particip.\nratio", "Total\nvariance",
                             "Centered\nenergy", "Low\n|corr.|", "Low top-1\nshare",
                             "Low raw\nloss", "Low norm.\nloss", "Low val.\nMSE"])
    ax.set_yticks(position, [label for _, label, _ in fields])
    ax.tick_params(length=0, pad=9)
    ax.set_frame_on(False)
    cax = fig.axes((.703, .784, .209, .024), grid=False)
    bar = fig.fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                           orientation="horizontal", ticks=[-1, 0, 1])
    bar.ax.set_title("Spearman ρ", loc="left", fontsize=16, pad=5)
    bar.outline.set_visible(False)
    fig.save(pairs)


def figure_f(table):
    rows = [run_row(table, run) for run in F_RUNS]
    alternative = run_row(table, G_RUNS[1][1])
    jepa, vicreg = rows[:2]
    assert value(vicreg, RANK) < value(jepa, RANK) < value(alternative, RANK)
    tolerance = 3
    assert max(value(jepa, RANK) / value(vicreg, RANK), value(alternative, RANK) / value(jepa, RANK)) <= 1 + tolerance / 100
    schedule = sorted({int(r["schedule_updates"]) for r in rows})
    seed, = {r["seed"] for r in rows}
    fig = Figure(FIGURE_NAMES[6], "The encoders that top rank and redundancy finish last downstream",
                 f"Frozen validation checkpoints, seed {seed} (JEPA only at update {jepa['update']}, its best). "
                 f"SIGReg + D4 trained for {schedule[0]:,} updates.\n"
                 f"Others had {schedule[1]:,}-update schedules. JEPA only and VICReg are within {tolerance}% on effective rank; "
                 "their order flips between replicates.")
    ax = fig.axes((.026, .125, .949, .675), grid=False)
    ax.set(xlim=(-1.69, 6.83), ylim=(5.55, .34), xticks=[], yticks=[])
    ax.set_frame_on(False)
    xpos = [0, 1.15, 2.30, 3.45, 5.0]
    ax.axvspan(xpos[-1] - .43, xpos[-1] + .43, color="#f1f2f5", zorder=0)
    coords = defaultdict(list)
    paths = []
    exported = []
    for x, (field, label, direction) in zip(xpos, F_METRICS):
        better = "↑ higher" if direction == "higher" else "↓ lower"
        ax.text(x, 1.013, f"{label}\n{better}", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", linespacing=1.16, weight="bold")
        for position, row in enumerate(ordered(rows, field, direction), 1):
            coords[row["run"]].append(position)
            exported.append(dict(point(row, field, "schedule_updates"), metric=field, value=row[field],
                                 convention=direction, position=position, column_label=label))
    for row in rows:
        family = method(row)
        positions = coords[row["run"]]
        color, marker, hollow = STYLE[family]
        t = np.linspace(0, 1, 65)
        blend = (1 - np.cos(np.pi * np.clip((t - .24) / .52, 0, 1))) / 2
        path = np.vstack([np.column_stack((start_x + (end_x - start_x) * t,
                                           start_y + (end_y - start_y) * blend))
                          for start_x, end_x, start_y, end_y in zip(xpos, xpos[1:], positions, positions[1:])])
        ax.plot(*path.T, color=color, lw=3, zorder=2)
        paths.append(MplPath(ax.transData.transform(path)))
        fig.mark(ax, xpos, positions, marker, color, hollow=hollow)
        fig.label(ax, -.145, positions[0], family, ha="right", va="center", weight="bold")
        fig.label(ax, 5.47, positions[-1], family, va="center", weight="bold")
    fig.fig.canvas.draw()
    renderer = fig.fig.canvas.get_renderer()
    reserved = fig.marker_boxes(ax) + [a.get_window_extent(renderer) for _, a in fig.labels]
    for row in rows:
        for x, position, (field, _, _) in zip(xpos, coords[row["run"]], F_METRICS):
            number = value(row, field)
            label = checkpoint_label(field, number)
            if field == VARIANCE and number >= .001:
                label = f"{number:.1f}"
            if field == ABS_CORR:
                label = f"{number:.3f}"
            artist = fig.label(ax, x, position, label,
                               ha="center", va="bottom",
                               path_effects=[patheffects.withStroke(linewidth=2.2, foreground="white")])
            origin = ax.transData.transform((x, position))
            offsets = [(dx, dy) for dx in range(-56, 57, 4) for dy in range(12, 64, 4)]
            for dx, dy in sorted(offsets, key=lambda p: p[0] ** 2 + (p[1] - 12) ** 2):
                artist.set_position(ax.transData.inverted().transform(origin + [dx, dy]))
                box = artist.get_window_extent(renderer).padded(1)
                if (contains(ax.bbox, box, 3) and not any(box.overlaps(b) for b in reserved)
                        and not any(path.intersects_bbox(box.padded(1.5), filled=False) for path in paths)):
                    reserved.append(box)
                    break
            else:
                raise ValueError(f"{fig.name}: cannot place {field} for {row['run']}")
    fig.save(exported)


def figure_g(by_run):
    rows = [r for group in G_RUNS for run in group for r in by_run[run]]
    n = len({r["run"] for r in rows})
    sigreg = G_RUNS[2]
    rises = sum(value(max(by_run[run], key=lambda r: int(r["update"])), MSE)
                / value(ordered(by_run[run], MSE, "lower")[0], MSE) >= 1.25 for run in sigreg)
    fig = Figure(FIGURE_NAMES[7], "Rank and loss can keep improving after downstream error turns",
                 f"In-run validation · n = {n} runs · SIGReg MSE rises ≥25% after its best in {rises} of {len(sigreg)} long runs"
                 " · Rings mark each bold run’s lowest validation MSE", note_size=14)
    exports = []
    names = ("JEPA only", "VICReg", "SIGReg", RHO)
    fields = ((RANK, "Effective rank", (0, 62)), (LOSS, "Raw JEPA loss", None),
              (MSE, "Validation MSE", (.004, 1.1)))
    bands = ((.654, .167), (.423, .167), (.176, .185))
    # Put each annotation in open space relative to its panel's curves.
    label_y = ((.20, .17, .72, .73), (.88, .88, .88, .88), (.34, .21, .64, .79))
    for col, (family, runs) in enumerate(zip(names, G_RUNS)):
        color, _, _ = STYLE[family]
        bold = sorted(by_run[runs[0]], key=lambda r: int(r["update"]))
        best = ordered(bold, MSE, "lower")[0]
        peak = ordered(bold, RANK, "higher")[0]
        last = bold[-1]
        for row_i, (field, label, limits) in enumerate(fields):
            bottom, height = bands[row_i]
            ax = fig.axes((.088 + .230 * col, bottom, .181, height))
            ax.set(xlim=(100, 3270), xticks=[1000, 2000, 3000])
            ax.tick_params(axis="both", labelsize=14)
            ax.tick_params(axis="x", labelbottom=row_i == 2)
            if row_i != 1:
                ax.set(ylim=limits)
                if col > 0:
                    ax.tick_params(axis="y", labelleft=False)
            if row_i != 0:
                ax.set_yscale("log")
                ax.yaxis.set_minor_locator(ticker.NullLocator())
            if row_i == 1:
                ax.margins(y=.37)
                ax.yaxis.set_major_locator(ticker.LogLocator(numticks=3))
            if row_i == 0:
                ax.set_yticks([0, 25, 50])
                ax.set_title(family, loc="left", weight="bold", pad=10)
            elif row_i == 2:
                ax.set_yticks([.01, .1, 1])
                ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
            if col == 0:
                ax.set_ylabel(label)
            for run in reversed(runs):
                group = sorted(by_run[run], key=lambda r: int(r["update"]))
                clean = [r for r in group if value(r, field) is not None]
                x, y = np.asarray([numbers(r, "update", field) for r in clean]).T
                is_bold = run == runs[0]
                ax.plot(x, y, color=color, lw=2.7 if is_bold else 1.5, alpha=1 if is_bold else .35)
                if is_bold:
                    size = 7
                    fig.mark(ax, float(best["update"]), value(best, field), "o", color, size=size, hollow=True)
                if row_i == 0:
                    exports.extend(dict(point(r, RANK, LOSS, MSE), panel=family,
                                        emphasis="bold" if is_bold else "faint",
                                        marked_minimum_mse=is_bold and r == best,
                                        first_of_bold=is_bold and r == bold[0], last_of_bold=is_bold and r == last,
                                        peak_rank_of_bold=is_bold and r == peak) for r in group)
            start = best
            prefix = ""
            if family == "VICReg" and best == last:
                start = peak if field == RANK else bold[0]
                prefix = "peak " if field == RANK else ""
            values = [value(r, field) for r in (start, last)]
            if field == LOSS:
                first, final = map(scientific, values)
            else:
                decimals = 0 if field == RANK else 3
                first, final = (f"{v:.{decimals}f}" for v in values)
            fig.label(ax, .97, label_y[row_i][col], f"{prefix}{first} → {final}",
                      ha="right", va="center", transform=ax.transAxes,
                      path_effects=[patheffects.withStroke(linewidth=3, foreground="white")])
    fig.fig.text(.515, .08, "Training update", ha="center")
    fig.save(exports)


def figure_h(table):
    update = 3000
    marker_size = 12.8
    plotted = []
    for i, pair in enumerate(H_PAIRS):
        for field, label in H_METRICS:
            numerator, denominator = h_rows(table, pair, field)
            fields = ("run", "host", "update", "level", "seed", "copies", field)
            row = {f"{side}_{'value' if k == field else k}": r[k]
                   for side, r in (("without", numerator), ("with", denominator)) for k in fields}
            plotted.append(dict(row, pair=i + 1, metric=field, metric_label=label,
                                ratio=value(numerator, field) / value(denominator, field),
                                hollow=any(int(r["update"]) != update for r in (numerator, denominator))))
    ratios = [r["ratio"] for r in plotted if r["metric"] == MSE]
    fig = Figure(FIGURE_NAMES[8], f"Near-identical metrics, {min(ratios):.1f}–{max(ratios):.1f}× the error",
                 f"Validation at update {update:,}, {len(H_PAIRS)} pairs. Correlation comes from the saved best checkpoints; "
                 f"hollow markers are not at update {update:,}.")
    ax = fig.axes((.244, .18, .712, .65))
    pos = [0, 1, 2, 3, 4, 4.70]
    ax.set(xscale="log", xlim=(.45, 5.65), ylim=(4.90, -.52), yticks=pos, xticks=[.5, 1, 2, 5],
           yticklabels=[label for _, label in H_METRICS], xlabel="Ratio: RhoReg without mining ÷ RhoReg V6.3")
    ax.set_xticklabels(["0.5×", "1×", "2×", "5×"])
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.axvline(1, color=GREY, lw=1.4, zorder=1)
    ax.axhspan(4.53, 4.90, color="#f1f2f5", zorder=0)
    handles = []
    markers = ("o", "s", "^", "D")
    offsets = (-.35, -.125, .1, .375)
    for i, (marker, offset) in enumerate(zip(markers, offsets), 1):
        group = [r for r in plotted if r["pair"] == i]
        label = f"Seed {group[0]['without_seed']}" + (" · one copy" if group[0]["without_copies"] == "1" else "")
        handles.append(Line2D([], [], ls="none", marker=marker, markersize=marker_size, color=VIOLET, label=label))
        for y, r in zip(pos, group):
            r["plot_row"] = y if r["metric"] == MSE else y + offset
            fig.mark(ax, r["ratio"], r["plot_row"], marker, VIOLET, marker_size, hollow=r["hollow"])
    ax.legend(handles=handles, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.025),
              frameon=False, columnspacing=1.6, borderaxespad=0)
    markers = fig.marker_boxes(ax)
    for i, box in enumerate(markers):
        for j, other in enumerate(markers[:i]):
            assert not box.overlaps(other), (fig.name, i, j, box.bounds, other.bounds)
    fig.save(plotted)


def figure_s1(table, source):
    rows = list(reversed(ordered([run_row(table, run) for run in S1_RUNS], MSE, "lower")))
    hscd = {r["run"]: r for r in source if r["source_kind"] == "hscd" and r["split"] == "train"
            and r["embedding"] == "raw"}
    vicreg, sigreg = (value(hscd[next(r["run"] for r in rows if method(r) == family)], "grp_fraction")
                      for family in ("VICReg", "SIGReg"))
    fig = Figure(FIGURE_NAMES[9],
                 f"Only {vicreg:.0%} of VICReg's variance separates physics groups; SIGReg's is {sigreg:.0%}",
                 foot("HSCD", rows, "Fractions from training embeddings · Variance, rank and MSE from validation"
                      " · Hatching marks unreliable fractions"))
    ax = fig.axes((.219, .15, .742, .64), grid=False)
    ax.set(xlim=(-2, 174), ylim=(len(rows) - .65, -.65), xticks=[], yticks=[])
    ax.set_frame_on(False)
    component_names = ("Group", "Fingerprint", "Dynamics", "Nuisance")
    ax.legend(handles=[Patch(facecolor=color, edgecolor="none", label=name)
                       for color, name in zip(SOURCE_COLORS, component_names)],
              loc="lower left", bbox_to_anchor=(-.01, 1.038), ncol=4, frameon=False,
              handlelength=1, handletextpad=.45, columnspacing=.55)
    cols = (113, 137, 161)
    for label, x in zip(("Total\nvariance", "Effective\nrank", "Validation\nMSE"), cols):
        ax.text(x, 1.03, label, transform=ax.get_xaxis_transform(), weight="bold", ha="center")
    exported = []
    for i, row in enumerate(rows):
        item = hscd[row["run"]]
        family = method(row)
        ax.text(-2.5, i, family, ha="right", va="center", weight="bold")
        fractions = np.array(numbers(item, *S1_FRACTIONS))
        assert np.isclose(fractions.sum(), 1) and np.all(fractions >= 0), item["run"]
        start = 0
        unreliable = item["unreliable"] == "True"
        for fraction, color, ink in zip(fractions, SOURCE_COLORS, ("white", "white", INK, INK)):
            width = 100 * fraction
            ax.barh(i, width, height=.63, left=start, color=color, edgecolor="white", linewidth=.48, zorder=1)
            if width >= 6:
                fig.label(ax, start + width / 2, i, f"{width:.0f}%", ha="center", va="center",
                          weight="bold", color=ink)
            start += width
        if unreliable:
            ax.barh(i, 100, height=.63, color="none", edgecolor="#ffffff99", hatch="////", linewidth=0)
        for field, x in zip(S1_VALIDATION, cols):
            fig.label(ax, x, i, checkpoint_label(field, value(row, field)), va="center", ha="center")
        exported.append(dict(point(row, *S1_VALIDATION), **{f: item[f] for f in S1_FRACTIONS},
                             fraction_split=item["split"], fraction_embedding=item["embedding"],
                             validation_split=row["split"], unreliable=item["unreliable"], hscd_file=item["source"]))
    fig.save(exported)


def figure_s2(rows, source):
    fingerprint = {r["run"]: r for r in source if r["source_kind"] == "fingerprint" and r["split"] == "train"
                   and r["embedding"] == "raw"}
    data = [dict(row, fp_fraction=fingerprint[row["run"]]["fp_fraction"]) for row in rows]
    stat = healthy_correlation("fp_fraction", "data/source_correlations.csv")
    fig = Figure(FIGURE_NAMES[10], "Fingerprint share tracks the error that rank and variance miss",
                 foot("Frozen healthy validation, d = 64", data, "Share uses training group and trajectory identities (label-informed)"))
    ax = fig.axes((.11, .19, .85, .67))
    mse_axis(ax)
    ax.set(xlim=(0, .55), xlabel="Fingerprint share of total variance", xticks=[*np.arange(0, .51, .1), .55])
    ax.xaxis.set_major_formatter(ticker.PercentFormatter(1))
    fig.label(ax, .03, .95, corr_text(stat, counts=True), transform=ax.transAxes, va="top", color=GREY)
    direct_labels(fig, ax, plot_scatter(fig, ax, data, "fp_fraction", MSE, clip_on=False), fixed={
        "VICReg": (.71, .68), "SIGReg": (.16, .37), "SIGReg + D4": (.11, .055),
        RHO: (.35, .13), MINING_OFF: (.58, .42),
    }, clear={"SIGReg + D4": (RHO, MINING_OFF)})
    fig.save([dict(point(r, "fp_fraction", MSE), fingerprint_file=fingerprint[r["run"]]["source"]) for r in data])


def figure_i(groups):
    table = csv_read(REGRET_CSV)
    exports = []
    sizes = {}
    for cohort in REGRET_COHORTS:
        group = groups[cohort]
        sizes[cohort] = len(group)
        for field, label in REGRET_METRICS:
            row = one(table, scope="across_run", cohort=cohort, metric=field)
            picked = run_row(group, row["picked_run"], level="in_run_val", update=row["picked_update"])
            exports.append(dict(row, metric_label=label, picked_method=method(picked)))
    geometry = [value(r, "regret_ratio") for r in exports if r["metric"] in (RANK, VARIANCE)]
    note = (f"Validation · 2,100-update cohort n = {sizes['final_2100']} · "
            f"3,000-update cohort n = {sizes['u3000']} · Only checkpoints where the metric is logged")
    fig = Figure(FIGURE_NAMES[11],
                 f"Pick a model by rank or variance and the error is {min(geometry):.0f}–{max(geometry):.0f}× higher",
                 note)
    xmax = 1.16 * max(value(r, "regret_ratio") for r in exports)
    for col, (cohort, panel_title) in enumerate(zip(REGRET_COHORTS, ("2,100 updates", "3,000 updates"))):
        ax = fig.axes((.225 + .39 * col, .226, .232, .555))
        ax.set(xscale="log", xlim=(1, xmax), ylim=(3.6, -.6), yticks=range(len(REGRET_METRICS)),
               xticks=[1, 2, 5, 10, 25, 100])
        ax.set_xticklabels(["1×", "2×", "5×", "10×", "25×", "100×"])
        ax.set_yticklabels([label for _, label in REGRET_METRICS] if col == 0 else [])
        ax.tick_params(axis="y", length=0, pad=10)
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.set_title(panel_title, loc="left", weight="bold", pad=12)
        for i, row in enumerate(r for r in exports if r["cohort"] == cohort):
            ratio = value(row, "regret_ratio")
            ax.barh(i, ratio - 1, left=1, height=.43, color=INK)
            decimals = 0 if ratio >= 100 else 1
            label = f"{ratio:.{decimals}f}×  {row['picked_method']}"
            ax.annotate(label, (ratio, i), xytext=(7, 0), textcoords="offset points",
                        va="center", annotation_clip=False)
    fig.fig.text(.54, .116, "Validation MSE of the metric’s pick ÷ best in cohort", ha="center")
    fig.save(exports)


def main():
    configure()
    DATA.mkdir(exist_ok=True)
    table = csv_read("all_metrics.csv")
    groups, _ = cohorts(table)
    source = csv_read("data/source_decomposition.csv")
    from analysis_common import checkpoints

    frozen, healthy = (groups[key] for key in ("frozen_all", "frozen_healthy"))
    figure_a(frozen)
    figure_a2(table)
    figure_b(frozen)
    figure_c(frozen)
    figure_d(frozen)
    figure_e(healthy)
    figure_f(table)
    figure_g(checkpoints(table))
    figure_h(table)
    figure_s1(table, source)
    figure_s2(healthy, source)
    figure_i(groups)


if __name__ == "__main__":
    main()
