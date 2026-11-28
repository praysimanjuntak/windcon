#!/usr/bin/env python3
"""Figure F1: fitted spirals' sheets in the CT section of a hand-traced line of PHerc. 0332 (does a fit count the
papyrus sheets, and does it jump across them?).

For each line one figure: the CT on the plane the line was traced in, cropped to the line's extent, one column per
fit. Each panel draws the fit's sheets, the whole-number level sets of its winding coordinate on that plane (as
plot_fit_sheets.py does in a slice), and the line's points coloured by the scorer's rule (line_windings.py, the
team's eval/slice_eval.py): the fit's W (winding number with the turns along the line taken out) within a quarter
winding of the line's median, within half, or beyond; a cross marks a step of over half a winding between
consecutive points (a jump across sheets). The second row zooms on the outer part of the line (its quarter of
points farthest from the umbilicus) where the first two fits' residuals differ most (with one fit, where its
residual is largest); --zoom LINE X Y centres it by hand.

The 0332 lines were traced on oblique slices: each lies on a plane z = c0 + c1 x + c2 y tilted 2.2 degrees from the
scan's slices (z spans about 85 slices along a line), so the plane is fitted to the line's points and the scan is
read on it, linearly between slices; the figure states how far the points lie from it. A line drawn over one
z-slice instead would leave the papyrus wherever it is more than about 5 slices away. The points are coloured by the
fit at their own position, so points and numbers are those of line_windings.py. The fit's sheets are drawn only
where the scan is not masked out.

    run.sh plot_lines_on_fit.py --fit minimal_s1 <run>/checkpoint_fitted.ckpt --fit LABEL CHECKPOINT [...] \
        --umbilicus <umbilicus.json> --lines <folder of line JSONs> --scale 4 [--line 001006 --line 001041] \
        --volume <URL of the scan level the fits were made in> --out-dir <folder> [--tag NAME]

Writes <out-dir>/F1_cross_section_<line>__<tag>.png per line.
"""

from __future__ import annotations

import argparse
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mesh_windings import winding_coordinate
from plot_line_residuals import (
    DEFAULT_LINES,
    HALF,
    QUARTER,
    LineReading,
    axis_xy,
    cpu_device,
    read_fits,
    select_lines,
    turns_and_radius,
)
from plot_score_charts import family, plt
from scipy import ndimage
from store_vs_fit import fitted_transform

from windcon.zarr_io import ZarrArray

SHEETS = "#00E5FF"  # the fit's sheets
CLASSES = ("#76FF03", "#FFAB00", "#FF1744")  # line points within a quarter winding, within half, beyond
JUMP = "#FF00FF"
UNSCORED = "#9E9E9E"


@dataclass
class View:
    name: str
    zyx: np.ndarray
    plane: np.ndarray  # c0, c1, c2 of z = c0 + c1 x + c2 y
    box: tuple[int, int, int, int]  # x0, x1, y0, y1 round the whole line
    zoom: tuple[int, int, int, int]
    ct: np.ndarray
    ct_zoom: np.ndarray
    width: float  # one winding in the zoom, between the line's turns (voxels)


def fit_plane(zyx: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares plane z = c0 + c1 x + c2 y through the points, and their largest distance from it in z."""
    a = np.column_stack([np.ones(len(zyx)), zyx[:, 2], zyx[:, 1]])
    plane, *_ = np.linalg.lstsq(a, zyx[:, 0], rcond=None)
    return plane, float(np.abs(zyx[:, 0] - a @ plane).max())


def plane_z(plane: np.ndarray, x, y):
    return plane[0] + plane[1] * x + plane[2] * y


def section(volume: ZarrArray, plane: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """The scan on the plane over the box (x0, x1, y0, y1), one value per voxel column, linear between slices; read
    by chunk column, so that only the slices the plane crosses there are read."""
    x0, x1, y0, y1 = box
    out = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    cy, cx = volume.chunks[1], volume.chunks[2]
    for ty in range(y0 - y0 % cy, y1, cy):
        for tx in range(x0 - x0 % cx, x1, cx):
            ya, yb, xa, xb = max(ty, y0), min(ty + cy, y1), max(tx, x0), min(tx + cx, x1)
            ys, xs = np.mgrid[ya:yb, xa:xb]
            z = plane_z(plane, xs, ys)
            below = np.floor(z).astype(int)
            first = int(below.min())
            block = volume.read(((first, int(below.max()) + 2), (ya, yb), (xa, xb))).astype(np.float32)
            lower = np.take_along_axis(block, (below - first)[None], axis=0)[0]
            upper = np.take_along_axis(block, (below - first + 1)[None], axis=0)[0]
            out[ya - y0 : yb - y0, xa - x0 : xb - x0] = lower + (z - below) * (upper - lower)
    return out


def across_line(ct: np.ndarray, box, zyx: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Mean CT value at the line's points moved by each offset (voxels) along the line's normal in the plane."""
    x0, _, y0, _ = box
    xy = zyx[:, [2, 1]]
    tangent = np.gradient(xy, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    return np.array([ndimage.map_coordinates(ct, [xy[:, 1] + o * normal[:, 1] - y0, xy[:, 0] + o * normal[:, 0] - x0],
                                             order=1).mean() for o in offsets])


def classes(residual: np.ndarray) -> np.ndarray:
    """0 within a quarter winding, 1 within half, 2 beyond, -1 not scored."""
    size = np.abs(residual)
    return np.where(~np.isfinite(size), -1, np.where(size < QUARTER, 0, np.where(size < HALF, 1, 2)))


def pick_zoom(zyx: np.ndarray, radius: np.ndarray, readings: list[LineReading], size: int) -> tuple[float, float]:
    """Centre of the zoom: the point of the line's outer quarter (by distance from the umbilicus) whose box holds
    line points where the first two fits' residuals differ most on average (one fit: its largest residuals)."""
    first = [r for r in readings if r is not None][:2]
    xy = zyx[:, [2, 1]]
    if not first:  # no fit reads this line: the outermost point
        return float(xy[np.argmax(radius), 0]), float(xy[np.argmax(radius), 1])
    gap = np.abs(first[0].residual - first[1].residual) if len(first) == 2 else np.abs(first[0].residual)
    best, score = int(np.argmax(radius)), -np.inf
    for c in np.flatnonzero(radius >= np.percentile(radius, 75))[::4]:
        near = gap[np.all(np.abs(xy - xy[c]) <= size / 2, axis=1)]
        if np.isfinite(near).any() and np.nanmean(near) > score:
            best, score = c, float(np.nanmean(near))
    return float(xy[best, 0]), float(xy[best, 1])


def inside(zyx: np.ndarray, box) -> np.ndarray:
    x0, x1, y0, y1 = box
    return (zyx[:, 2] >= x0) & (zyx[:, 2] < x1) & (zyx[:, 1] >= y0) & (zyx[:, 1] < y1)


def winding_width(zyx: np.ndarray, turns: np.ndarray, box) -> float:
    """One winding's width in the box as the line itself measures it: the median distance (voxels) from its points
    there to the nearest of its points one turn before or after (within a quarter turn of that)."""
    xy, gaps = zyx[:, [2, 1]], []
    for i in np.flatnonzero(inside(zyx, box)):
        other = np.abs(np.abs(turns - turns[i]) - 1) < 0.25
        if other.any():
            gaps.append(np.linalg.norm(xy[other] - xy[i], axis=1).min())
    return float(np.median(gaps)) if gaps else float("nan")


def sheet_spacing(grid, zyx: np.ndarray, box) -> float:
    """The fit's distance between its sheets (voxels) at the line's points in the box: 1 / |grad s| at the nearest
    grid nodes, median (which skips the one-winding step at theta = 0)."""
    xs, ys, s, _ = grid
    magnitude = np.hypot(*np.gradient(s, ys, xs))
    near = inside(zyx, box)
    rows = np.clip(np.searchsorted(ys, zyx[near, 1]), 0, len(ys) - 1)
    cols = np.clip(np.searchsorted(xs, zyx[near, 2]), 0, len(xs) - 1)
    return float(1 / np.median(magnitude[rows, cols]))


def winding_grid(transform, dr_per_winding, plane: np.ndarray, box: tuple[int, int, int, int], step: float, device):
    """The fit's winding coordinate and angle round its spiral on a grid over the box (x0, x1, y0, y1) of the plane."""
    x0, x1, y0, y1 = box
    xs, ys = np.arange(x0, x1, step), np.arange(y0, y1, step)
    gx, gy = np.meshgrid(xs, ys)
    xyz = np.stack([gx.ravel(), gy.ravel(), plane_z(plane, gx, gy).ravel()], axis=1)
    s, theta = winding_coordinate(transform, dr_per_winding, xyz, device)
    return xs, ys, s.reshape(gx.shape), theta.reshape(gx.shape)


def draw_ct(ax, ct: np.ndarray, box, window, interpolation: str):
    x0, x1, y0, y1 = box
    ax.imshow(ct, cmap="gray", vmin=window[0], vmax=window[1], extent=(x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5),
              interpolation=interpolation)
    ax.set_xlim(x0 - 0.5, x1 - 0.5)
    ax.set_ylim(y1 - 0.5, y0 - 0.5)
    ax.set_axis_off()


def draw_sheets(ax, grid, ct: np.ndarray, box, lw: float):
    """Whole-number level sets of s. s steps by one winding where the angle theta wraps at 0, so it is contoured
    away from there, and s + (theta >= pi), which has the same whole-number level sets and steps at theta = pi
    instead, round theta = 0; the two overlap by a tenth of a turn. Contouring s itself, not sin(2 pi s), keeps
    sheets that crowd into a fold continuous. Level 0, the clamped centre, is left out."""
    xs, ys, s, theta = grid
    x0, _, y0, _ = box
    rows = np.clip(np.rint(ys - y0).astype(int), 0, ct.shape[0] - 1)
    cols = np.clip(np.rint(xs - x0).astype(int), 0, ct.shape[1] - 1)
    masked_out = ct[np.ix_(rows, cols)] == 0
    levels = np.arange(1, np.ceil(s.max()) + 2)
    halves = ((s, np.abs(theta - np.pi) < 0.55 * np.pi), (s + (theta >= np.pi), np.abs(theta - np.pi) > 0.45 * np.pi))
    for field, keep in halves:
        ax.contour(xs, ys, np.ma.masked_where(~keep | masked_out, field), levels=levels, colors=[SHEETS],
                   linewidths=lw)


def draw_line(ax, zyx: np.ndarray, reading: LineReading, lw: float, dot: float, cross: float):
    """The line's points coloured by class, joined where consecutive points are both scored and not a jump."""
    xy = zyx[:, [2, 1]]
    cls = classes(reading.residual)
    joined = (cls[:-1] >= 0) & (cls[1:] >= 0)
    joined[reading.jumps[:, 0][reading.jumps[:, 1] == reading.jumps[:, 0] + 1]] = False
    worse = np.maximum(cls[:-1], cls[1:])
    for k in range(3):
        keep = joined & (worse == k)
        segments = np.stack([xy[:-1][keep], xy[1:][keep]], axis=1)
        ax.add_collection(LineCollection(segments, colors=CLASSES[k], linewidths=lw, zorder=3 + k))
        if dot:
            ax.plot(*xy[cls == k].T, "o", ms=dot, color=CLASSES[k], mec="black", mew=0.3, zorder=3 + k)
    if (cls < 0).any():
        ax.plot(*xy[cls < 0].T, ".", ms=max(dot, 1.5), color=UNSCORED, zorder=2)
    middle = xy[reading.jumps].mean(axis=1)
    ax.plot(*middle.T, "x", ms=cross, mew=max(1.0, cross / 4), color=JUMP, zorder=7)


def scale_bar(ax, box, pixels: float, text: str):
    x0, x1, _, y1 = box
    pad = 0.04 * (x1 - x0)
    ax.plot([x0 + pad, x0 + pad + pixels], [y1 - pad, y1 - pad], "-", color="white", lw=3, solid_capstyle="butt")
    ax.text(x0 + pad + pixels / 2, y1 - 1.6 * pad, text, color="white", ha="center", va="bottom", fontsize=10)


def wrap(text: str, inches: float) -> str:
    """The text's lines broken to fit a column `inches` wide at 10 points."""
    return "\n".join(textwrap.fill(part, max(24, int(inches * 72 / 5.6))) for part in text.split("\n"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fit", nargs=2, action="append", required=True, metavar=("LABEL", "CHECKPOINT"))
    ap.add_argument("--umbilicus", type=Path, required=True)
    ap.add_argument("--lines", type=Path, required=True, help="folder of line JSONs")
    ap.add_argument("--line", action="append", help="sequence number ending a line's file name (default 001006, 001041)")
    ap.add_argument("--scale", type=float, required=True, help="level-0 voxels per voxel of the fit's frame (4 at level 2)")
    ap.add_argument("--step", type=int, default=8, help="use every Nth point of a line (line_windings.py's default)")
    ap.add_argument("--volume", required=True, help="URL of the scan level the fits were made in (zarr, z y x)")
    ap.add_argument("--voxel-um", type=float, default=9.596, help="voxel size of --volume in µm, for the scale bars")
    ap.add_argument("--margin", type=int, default=40, help="voxels round the line's extent")
    ap.add_argument("--grid-step", type=float, default=2.0, help="winding grid spacing over the whole crop (voxels)")
    ap.add_argument("--zoom-size", type=int, default=240, help="side of the zoom (voxels)")
    ap.add_argument("--zoom", nargs=3, action="append", default=[], metavar=("LINE", "X", "Y"),
                    help="centre the zoom of this line here instead")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tag", help="file name suffix (default: the fit labels)")
    args = ap.parse_args()

    import torch

    labels = [label for label, _ in args.fit]
    tag = args.tag or "__".join(re.sub(r"[^A-Za-z0-9_.-]+", "_", label) for label in labels)
    device = cpu_device(args.device)
    lines = select_lines(args.lines, args.umbilicus, args.scale, args.step, args.line or list(DEFAULT_LINES))
    readings = read_fits(args.fit, args.umbilicus, lines, device)
    volume = ZarrArray(args.volume, workers=torch.get_num_threads())  # chunk reads within the thread budget
    manual = {seq: (float(x), float(y)) for seq, x, y in args.zoom}

    views = []
    for name, zyx in lines:
        seq = name[-6:]
        turns, radius = turns_and_radius(zyx, args.umbilicus)
        plane, off = fit_plane(zyx)
        x0, y0 = (max(0, int(np.floor(zyx[:, k].min())) - args.margin) for k in (2, 1))
        x1, y1 = (min(volume.shape[k], int(np.ceil(zyx[:, k].max())) + args.margin + 1) for k in (2, 1))
        cx, cy = manual.get(seq) or pick_zoom(zyx, radius, [readings[label][name] for label in labels], args.zoom_size)
        half = args.zoom_size // 2
        zoom = (int(cx) - half, int(cx) + half, int(cy) - half, int(cy) + half)
        view = View(name, zyx, plane, (x0, x1, y0, y1), zoom, section(volume, plane, (x0, x1, y0, y1)),
                    section(volume, plane, zoom), winding_width(zyx, turns, zoom))
        views.append(view)
        offsets = np.arange(-12, 13, 2)
        middle = int(np.rint(np.median(zyx[:, 0])))
        flat = volume.read(((middle, middle + 1), (y0, y1), (x0, x1)))[0].astype(np.float32)
        print(f"{seq}: plane z = {plane[0]:.2f} {plane[1]:+.5f} x {plane[2]:+.5f} y (points within {off:.2f} slices of "
              f"it), crop x {x0}-{x1} y {y0}-{y1}, zoom x {zoom[0]}-{zoom[1]} y {zoom[2]}-{zoom[3]}, one winding "
              f"there {view.width:.1f} voxels between the line's turns")
        print(f"{seq}: mean CT across the line, offsets {offsets.tolist()} voxels along its normal: on the plane "
              f"{' '.join(f'{v:.1f}' for v in across_line(view.ct, view.box, zyx, offsets))}; in the z-slice {middle} "
              f"(its median z) {' '.join(f'{v:.1f}' for v in across_line(flat, view.box, zyx, offsets))}")

    grids = {}  # (label, line) -> (whole crop, zoom)
    for label, checkpoint in args.fit:
        with torch.inference_mode():
            transform, dr_per_winding, (z_begin, z_end) = fitted_transform(Path(checkpoint), args.umbilicus, device)
            for v in views:
                z = v.zyx[:, 0]
                if z.min() < z_begin or z.max() >= z_end:
                    print(f"note: line {v.name[-6:]} (z {z.min():.0f}-{z.max():.0f}) leaves {label}'s z-range "
                          f"{z_begin}-{z_end}")
                grids[label, v.name] = (winding_grid(transform, dr_per_winding, v.plane, v.box, args.grid_step, device),
                                        winding_grid(transform, dr_per_winding, v.plane, v.zoom, 0.5, device))
        del transform

    ncol = len(labels)
    for v in views:
        seq, (x0, x1, y0, y1) = v.name[-6:], v.box
        window = np.percentile(v.ct[v.ct > 0], [1, 99.5])
        width = 16 / ncol  # inches per column
        size = min(1.0, width / 8)  # markers shrink with the columns
        fig = plt.figure(figsize=(16, width * ((y1 - y0) / (x1 - x0) + 1) + 2.8), dpi=200, layout="constrained")
        grid = fig.add_gridspec(2, ncol, height_ratios=[(y1 - y0) / (x1 - x0), 1])
        middle = axis_xy(args.umbilicus, np.array([np.median(v.zyx[:, 0])]))[0]
        centre = axis_xy(args.umbilicus, np.array([plane_z(v.plane, *middle)]))[0]  # where the axis meets the plane
        for col, label in enumerate(labels):
            reading = readings[label][v.name]
            whole, zoomed = grids[label, v.name]
            top, bottom = fig.add_subplot(grid[0, col]), fig.add_subplot(grid[1, col])
            draw_ct(top, v.ct, v.box, window, "antialiased")
            draw_sheets(top, whole, v.ct, v.box, lw=0.25)
            draw_ct(bottom, v.ct_zoom, v.zoom, window, "bilinear")
            draw_sheets(bottom, zoomed, v.ct_zoom, v.zoom, lw=max(0.6, 1.2 * size))
            top.plot(*centre, "P", ms=max(5, 9 * size), mfc="white", mec="black", mew=0.8, zorder=8)
            zx0, zx1, zy0, zy1 = v.zoom
            top.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, ec="white", lw=1.4, zorder=8))
            scale_bar(top, v.box, 5000 / args.voxel_um, "5 mm")
            scale_bar(bottom, v.zoom, 500 / args.voxel_um, "0.5 mm")
            spacing = sheet_spacing(zoomed, v.zyx, v.zoom)
            if reading is None:
                top.set_title(wrap(f"{label}\nunder 200 points of this line in the fit's z-range", width), fontsize=10)
                bottom.set_title(f"zoom x {zx0}–{zx1}, y {zy0}–{zy1}", fontsize=10)
                continue
            draw_line(top, v.zyx, reading, lw=0.9, dot=0, cross=max(2.5, 4 * size))
            draw_line(bottom, v.zyx, reading, lw=max(0.8, 1.8 * size), dot=max(1.5, 4 * size), cross=max(5, 11 * size))
            top.set_title(wrap(f"{label}\nthis line: {reading.share(QUARTER):.1%} within ¼, {reading.share(HALF):.1%} "
                               f"within ½ winding, {len(reading.jumps)} jumps ({reading.jumps_per_1000:.1f} per 1,000 "
                               f"points), {reading.windings_per_turn:.2f} windings per turn", width), fontsize=10)
            bottom.set_title(wrap(f"zoom x {zx0}–{zx1}, y {zy0}–{zy1}: at the line the fit's sheets are {spacing:.1f} "
                                  f"voxels apart, one winding (the line's own turns) {v.width:.1f}", width), fontsize=10)
            print(f"{seq} {label}: {reading.points} points, {reading.summary()}; at the line in the zoom its sheets are "
                  f"{spacing:.1f} voxels apart, one winding {v.width:.1f}")
        handles = [
            Line2D([], [], color=SHEETS, lw=1.5, label="the fit's sheets: whole-number level sets of its winding "
                                                     "coordinate on the plane"),
            Line2D([], [], color=CLASSES[0], lw=3, label="line: W within ¼ winding of the line's median"),
            Line2D([], [], color=CLASSES[1], lw=3, label="within ½"),
            Line2D([], [], color=CLASSES[2], lw=3, label="beyond ½"),
            Line2D([], [], ls="", marker="x", ms=8, mew=2, color=JUMP, label="jump: over ½ winding between "
                                                                             "consecutive points"),
            Line2D([], [], ls="", marker="P", ms=9, mfc="white", mec="black", label="umbilicus"),
            Line2D([], [], ls="", marker="s", ms=9, mfc="none", mec="0.3", label="zoom (bottom row)"),
        ]
        fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=10, frameon=False)
        corners = plane_z(v.plane, np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]))
        tilt = np.degrees(np.arctan(np.hypot(v.plane[1], v.plane[2])))
        fig.suptitle(f"PHerc. 0332, line {seq} (family {family(v.name)}, {len(v.zyx)} points, every {args.step}th): "
                     f"the CT on the plane the line was traced in, x {x0}–{x1}, y {y0}–{y1}, z {corners.min():.0f}–"
                     f"{corners.max():.0f}\n(tilted {tilt:.1f}° from the scan's slices; level 2, {args.voxel_um:.1f} µm "
                     f"voxels). Points coloured by the fit at their own position (line_windings.py, the team's "
                     f"slice_eval.py rule)", fontsize=11)
        out = args.out_dir / f"F1_cross_section_{seq}__{tag}.png"
        fig.savefig(out)
        plt.close(fig)
        print(f"-> {out}")


if __name__ == "__main__":
    main()
