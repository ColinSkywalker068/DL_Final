"""Build the self-contained interactive version of the clip stack."""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from style import BLOCKS, CHANNELS, GROUPS, RAMPS, scale

# Dark-theme ramps: the neutral end recedes into the dark page, extremes are light.
DARK = {
    "diverging": ["#cce3fd", "#84b9f3", "#338ced", "#24598f", "#383838", "#7d3436", "#e2514f", "#f39a96", "#fdd9d6"],
    "sequential": ["#23272d", "#1c4674", "#2370cd", "#6aabf1", "#cce3fd"],
}
NAMES = {"c": "Concentration", "v": "Velocity", "D": "Orientation tensor", "E": "Strain-rate tensor"}
LABELS = ["<i>c</i>", "<i>v</i>", "<i>D</i><sub>xx</sub>, <i>D</i><sub>yy</sub>", "<i>D</i><sub>xy</sub>, <i>D</i><sub>yx</sub>", "<i>E</i>"]
ROWS = [[0], [1, 2], [3], [5], [7, 8, 9, 10]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    clip = np.load(args.clip)
    values = clip["values"]
    frames, channels, n, _ = values.shape

    # One greyscale atlas: channels down, frames across. Row 0 of each tile is the largest y, so y points up.
    atlas = np.zeros((channels * n, frames * n), np.uint8)
    meta = []
    for c, (symbol, sub) in enumerate(CHANNELS):
        group, _, low, high = scale(c)
        unit = (values[:, c] - low) / (high - low)
        if unit.min() < 0 or unit.max() > 1:
            raise SystemExit(f"colour limits clip channel {symbol}{sub}")
        for f in range(frames):
            atlas[c * n:(c + 1) * n, f * n:(f + 1) * n] = np.rint(1 + 254 * unit[f].T[::-1])
        meta.append({"s": symbol, "sub": sub, "g": group, "name": NAMES[symbol], "d": 4 if symbol == "c" else 2,
                     "min": float(values[:, c].min()), "max": float(values[:, c].max())})
    buffer = io.BytesIO()
    Image.fromarray(atlas).save(buffer, "PNG", optimize=True)

    data = {
        "time": clip["time"].tolist(), "start": int(clip["start"]), "trajectory": int(clip["trajectory"]),
        "alpha": float(clip["alpha"]), "zeta": float(clip["zeta"]), "L": float(clip["L"]), "channels": meta,
        "groups": [{"ramp": ramp, "lo": low, "hi": high, "ticks": ticks, "label": LABELS[g], "at": ROWS[g]}
                   for g, (_, _, ramp, low, high, ticks) in enumerate(GROUPS)],
        "blocks": [{"name": name, "members": members} for name, members in BLOCKS],
        "ramps": {"light": RAMPS, "dark": DARK},
    }
    page = Path(__file__).with_name("template.html").read_text(encoding="utf-8")
    page = page.replace("/*META*/null", json.dumps(data, ensure_ascii=False))
    page = page.replace("/*ATLAS*/", "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode())
    args.output.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
