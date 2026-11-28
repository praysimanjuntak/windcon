"""Figure: where two spiral fits count differently, by radius and angle (from local_agreement.py --by-angle).

One polar panel per fit: rings of radius about the axis, sectors of angle, coloured by the median winding difference
to the reference minus the fit's own middle-zone value (the median over the rings of --middle, where the difference
is one number per ring). White = the same count from the middle zone outwards as the reference; blue = fewer
windings than the reference, red = more. The panels look down the scroll's axis: angle 0 along +x, +90 along +y
(image rows grow downwards, so +y is drawn downwards).

    plot_by_angle.py --panel "<title>" <local_agreement json> "<run label in it>" [--panel ...] --out figure.png
        [--middle 400 700] [--limit 6] [--max-radius 1400]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--panel", nargs=3, action="append", required=True, metavar=("TITLE", "JSON", "RUN"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--middle", type=float, nargs=2, default=(400.0, 700.0), metavar=("R0", "R1"))
    parser.add_argument("--limit", type=float, default=6.0, help="colour scale: +- this many windings")
    parser.add_argument("--max-radius", type=float, default=1400.0)
    parser.add_argument("--columns", type=int, default=2)
    args = parser.parse_args()

    count = len(args.panel)
    columns = min(args.columns, count)
    rows = -(-count // columns)
    figure, axes = plt.subplots(rows, columns, subplot_kw={"projection": "polar"},
                                figsize=(6.4 * columns, 6.2 * rows), squeeze=False,
                                gridspec_kw={"wspace": 0.32, "hspace": 0.28})
    mesh = None
    for axis, (title, path, run) in zip(axes.ravel(), args.panel, strict=False):
        table = json.loads(Path(path).read_text())["runs"][run]["by_angle"]
        width, sectors = table["ring_voxels"], table["sectors"]
        names = [name for name in table["median_difference"] if float(name.split("-")[0]) < args.max_radius]
        values = np.array([[np.nan if v is None else v for v in table["median_difference"][name]] for name in names])
        inner = np.array([float(name.split("-")[0]) for name in names])
        middle = (inner >= args.middle[0]) & (inner + width <= args.middle[1])
        base = float(np.nanmedian(values[middle]))
        # local_agreement.py's sector s covers angles -180 + 360 s / sectors onwards, the angle being atan2(y, x)
        edges_angle = np.radians(-180 + 360 * np.arange(sectors + 1) / sectors)
        edges_radius = np.r_[inner, inner[-1] + width]
        mesh = axis.pcolormesh(edges_angle, edges_radius, values - base, cmap="RdBu_r", vmin=-args.limit,
                               vmax=args.limit, shading="flat")
        for ring, row in zip(inner, values - base, strict=True):
            for sector in range(sectors):
                if np.isfinite(row[sector]) and ring >= args.middle[1] and abs(row[sector]) >= 1.0:
                    axis.text(np.radians(-180 + 360 * (sector + 0.5) / sectors), ring + width / 2,
                              f"{row[sector]:+.0f}", ha="center", va="center", fontsize=6.5,
                              color="white" if abs(row[sector]) > 0.6 * args.limit else "black")
        axis.set_theta_direction(-1)  # +y downwards, as in a slice image
        axis.set_ylim(0, args.max_radius)
        axis.set_yticks([400, 700, 1000, 1300])
        axis.set_yticklabels(["400", "700", "1000", "1300"], fontsize=7, color="0.25")
        axis.set_rlabel_position(45)  # along a sector edge, clear of the numbers at the sector centres
        axis.set_xticks(np.radians([0, 90, 180, 270]))
        axis.set_xticklabels(["0°", "+90°", "180°", "−90°"], fontsize=8)
        axis.set_title(f"{title}\n(zero = its value at radius {args.middle[0]:.0f}-{args.middle[1]:.0f}: "
                       f"{base:+.1f} windings)", fontsize=9.5)
    for axis in axes.ravel()[count:]:
        axis.set_visible(False)
    bar = figure.colorbar(mesh, ax=axes.ravel().tolist(), shrink=0.6, pad=0.06)
    bar.set_label("windings counted from the middle zone outwards (and inwards), minus the reference's", fontsize=9)
    figure.suptitle("Winding number minus the reference fit's: median per 100-voxel ring and 45° sector, seen down "
                    "the axis\n(angle 0° along +x, +90° along +y; numbers: differences of one winding or more "
                    "beyond the middle zone)", fontsize=10.5)
    figure.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
