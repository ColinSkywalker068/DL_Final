# Training augmentations on one active_matter clip

All four figures use frame index 0 (simulation frame 40) of the raw training clip in `../clip_stack/clip.npz` (α = −5, ζ = 1, trajectory 0, frames 40–43). The 256 × 256 concentration field uses the diverging ramp from the adjacent `style.py` and limits 0.9955–1.0045. Array x increases to the right and y increases upward.

- `augmentations` shows the original, the cyclic shift `(96, 64)`, and the 90° counterclockwise rotation `g = 1`.
- `augmentations_marked` adds a 19.6 pt ring at the same material point in each panel. The centres in `(x, y)` are `(194, 104)`, `(34, 168)`, and `(151, 194)`. The 2.25 pt dashed lines mark the moved left and bottom edges at `x = 95.5` and `y = 63.5` in the shifted array's pixel coordinates.
- `augmentations_all` shows eight shifts in row-major order `(0, 85)`, `(0, 170)`, `(85, 0)`, `(96, 64)`, `(85, 170)`, `(170, 0)`, `(170, 85)`, and `(170, 170)`. The D4 block has groups `0–3` in the left column and `4–7` in the right, from top to bottom. Each group applies `g % 4` quarter turns followed by an x reflection for `g >= 4`. The 1732 px Original square aligns with both tile blocks. Tile gaps are 44 px and block gaps are 190 px.
- `augmentations_velocity` samples the augmented velocity channels on a 9 × 9 grid. Original anchors start at `(14, 15)` with 27-cell spacing on both axes. The same anchors wrap under Shift and rotate under D4. The shared scale is `0.26 / 2.2` velocity units per plotted grid cell of arrow length. Nonzero vectors have a minimum displayed length of four grid cells and retain their direction.

`clip.npz` is not in the repository; `../clip_stack/extract.py` recreates it.

Run `python3 -B make.py` from this folder with NumPy, Matplotlib and system Lato Bold available. The three single-row figures are 4000 × 1570 px, with 1200 px square panels and 100 px gaps. The overview is 4000 × 2102 px. All exports have a white canvas, approximately 100 px outer margins, and 31.25 pt captions on a shared baseline. Each figure is saved as a 300 dpi PNG and as PDF and SVG.

The transform code lives on the `v6.3` branch, so the check expects a checkout of it at `wt-v63`, next to this repository's folder. Run `python3 -B check.py` to check all four frames and 11 channels against the V2.1 shift and D4 gathers. With a Torch-capable interpreter, the check runs the repository's CPU transforms with identity normalization. If unrelated imports are missing, it loads the original definitions directly from source. With NumPy alone, it uses independent index arithmetic and D4 matrices. It also verifies the concentration value multisets and compares wrap and interior jumps on both spatial axes.
