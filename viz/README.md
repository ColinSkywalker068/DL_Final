# Visualizations

- [Frame cloud](#frame-cloud) · [Interactive 3D plot](frame_cloud/raw_windows.html) · [Source geometry](frame_cloud/raw_windows.json)

## Frame cloud

Each dot is one official 4-frame window as the model sees it. The pack-normalized window contains 11 channels × 4 frames × 224 × 224 pixels, or 2,207,744 values. The plot shows two trajectories from the training split at the last eight official window starts (66–73). Both have trajectory index 0, with α −1 and ζ 1 for the weak trajectory and α −5 and ζ 17 for the strong one.

Each original window has three D4 copies (`rot90`, `rot180`, and mirror). `D4Transform` transforms the velocity vectors and tensor channels along with the spatial field. Solid lines join the original windows in time. PCA on the centered Gram matrix of all 64 flattened windows gives the 3D coordinates. The top three PCs keep 34% of the variance.

![Two 3D views of the active-matter frame cloud with trajectory colors and D4 markers](frame_cloud/raw_windows_preview.png)

### What it shows

- D4 copies sit at roughly the unrelated-field distance from their originals.
- The weak trajectory traces a short, tight curve.
- The strong trajectory decorrelates within eight windows and dominates the PCA projection.

### Distances

Distances are root-mean-square differences per value in the full pack-normalized window.

<!-- distance-table:start -->
| Trajectory | Pair | Distance |
| --- | --- | ---: |
| α −1, ζ 1 | next window (t → t+1, 3 of 4 frames shared) | 0.07 |
| α −1, ζ 1 | first → last window (t = 66 → 73) | 0.45 |
| α −1, ζ 1 | same window, rotate 90° | 0.98 |
| α −1, ζ 1 | same window, rotate 180° | 0.90 |
| α −1, ζ 1 | same window, mirror | 1.10 |
| α −5, ζ 17 | next window (t → t+1, 3 of 4 frames shared) | 0.76 |
| α −5, ζ 17 | first → last window (t = 66 → 73) | 1.66 |
| α −5, ζ 17 | same window, rotate 90° | 1.70 |
| α −5, ζ 17 | same window, rotate 180° | 1.64 |
| α −5, ζ 17 | same window, mirror | 1.80 |
| both | α −1, ζ 1 vs α −5, ζ 17, same start | 1.38 |
<!-- distance-table:end -->

### Regeneration

From the repository root on a cluster with the frame pack and the existing V2.1 Python environment, regenerate the JSON with the defaults above. The `--code` argument points to the checkout that supplies `physics_jepa/v2_1` and `D4Transform`.

```bash
"/scratch/$USER/fall26/env/DL_Final/bin/python" viz/frame_cloud/compute.py \
  --pack "/scratch/$USER/fall26/data/v2_1_pack" \
  --code "/scratch/$USER/fall26/code/DL_Final-v6.3" \
  --output viz/frame_cloud/raw_windows.json
```

From the repository root on a machine with NumPy, Plotly, and Matplotlib, regenerate the HTML and PNG from the JSON. Use `--plotlyjs inline` for an offline HTML file.

```bash
python3 viz/frame_cloud/plot.py viz/frame_cloud/raw_windows.json \
  viz/frame_cloud/raw_windows.html --plotlyjs cdn \
  --png viz/frame_cloud/raw_windows_preview.png
```

Refresh the README table with the same distance calculation used in the HTML.

```bash
PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
import json
from pathlib import Path

from viz.frame_cloud.plot import distance_rows

data = json.loads(Path("viz/frame_cloud/raw_windows.json").read_text(encoding="utf-8"))
path = Path("viz/README.md")
before, remaining = path.read_text(encoding="utf-8").split("<!-- distance-table:start -->\n", 1)
_, after = remaining.split("<!-- distance-table:end -->", 1)
lines = ["| Trajectory | Pair | Distance |", "| --- | --- | ---: |"]
lines.extend(f"| {who} | {pair} | {distance:.2f} |" for who, pair, distance in distance_rows(data))
path.write_text(before + "<!-- distance-table:start -->\n" + "\n".join(lines) + "\n"
                + "<!-- distance-table:end -->" + after, encoding="utf-8")
PY
```
