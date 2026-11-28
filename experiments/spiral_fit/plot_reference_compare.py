#!/usr/bin/env python3
"""Figures of a PHerc. 0332 fit against the Scroll Prize team's reference fit (from the outputs of
compare_with_reference.py, whose route to the fits it uses). CPU only.

  cross    One z slice that the hand-traced lines of both families cross (default: the grid slice with the most
           crossings of the less-crossed family). Left: the slice's scroll (level 3 of the masked scan, cropped to its
           largest connected part). Right: a zoom (level 2) on the family-A crossings where they are packed
           tightest (most crossing points in the box among the outer half by radius; --zoom X Y places it by hand).
           Both carry the reference fit's windings (orange) and one run's (cyan) as curves: the whole-number level
           sets of each fit's winding number q, contoured as plot_lines_on_fit.draw_sheets does (away from the fit's
           angle-zero cut, and q + (theta >= pi) round it), and the lines' points within half a slice of z, coloured
           by family. One row per --cross-run.
  diff     The difference map of step 5 on that slice for each --diff-run: D - k, where D is the run's winding number
           minus the reference's with the two angle cuts taken out and k is the run's best whole-number offset. Shown
           on the grid nodes of compare_with_reference.py (every 4th voxel) inside the mask and both fits' valid
           range, with a dashed circle at the team's track_inner_exclusion_radius (230 voxels) round the axis.
  core     The scan round the axis (--core-size voxels square, level 2) on that slice with the reference's windings and
           one --core-run's per panel, the lines' points within half a slice and a dashed circle at 230 voxels.
  radius   D against radius (median and quartiles per 25-voxel ring) for every --curve, one chart.
  winding  D against the reference's winding number (median and quartiles per winding) for every --curve, one chart.

Reads   compare_with_reference.py's JSON outputs (--compare-dir), its grid caches (--cache-dir), the checkpoints named
        in them, the slice lines, the masked scan (levels 2, 3 and 4; chunks cached under --cache-dir/zarr).
Writes  <out-dir>/team_cross_z<z>__<runs>.png, team_core_z<z>__<runs>.png, team_diff_z<z>__<runs>.png,
        team_radius__<runs>.png, team_winding__<runs>.png (200 dpi), and <out-dir>/figures_report.json (slice, boxes,
        crossings, map shares).

    P=~/Documents/postel/vesuvius_challenge
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$P/windcon/src nice -n 19 \
      $P/villa/spiral-fitting/.venv/bin/python plot_reference_compare.py --compare-dir $P/team332/compare \
      --reference-label team_s1 --z 3137 --cross-run T1r36_s1 --cross-run minimal_s1 --core-run minimal_s1 \
      --core-run T1_s1 --core-run T0_s1 --core-run T1r36_s1 --diff-run minimal_s1 --diff-run T1_s1 \
      --diff-run T1r36_s1 --curve minimal_s1 --curve T1_s1 --curve T0_s1 --curve T1r36_s1 --curve team_s2 \
      --out-dir $P/team332/figures
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MKL_CBWR", "COMPATIBLE")

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402
from scipy import ndimage  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_with_reference import (  # noqa: E402
    DATA,
    MASK_SCALE,
    P,
    RADIUS_BANDS,
    Team,
    axis_yx,
    family,
    grid_zyx,
    load_fit,
)

VOXEL_UM = 9.596  # level 2
EXCLUSION = 230  # the team's track_inner_exclusion_radius (voxels), in its checkpoints' cfg
VOLUME = ("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0332/volumes/"
          "20251211183505-2.399um-0.2m-78keV-masked.zarr")
REF_COLOUR, RUN_COLOUR = "#FF9100", "#00E5FF"  # reference windings, run windings
LINE_COLOURS = {"A": "#76FF03", "B": "#FF4081", "other": "#FFFFFF"}
CURVE_COLOURS = ["#1f77b4", "#2ca02c", "#9467bd", "#d62728", "#4d4d4d", "#8c564b"]
LABELS = {
    "team_s1": "team MSEM6 s1 (all annotations)",
    "team_s2": "team MSEM6 s2 (all annotations)",
    "minimal_s1": "minimal_s1 (tracks only, fitter defaults)",
    "T1_s1": "T1_s1 (tracks only, team settings)",
    "T0_s1": "T0_s1 (team settings, shell at 62)",
    "T1r36_s1": "T1r36_s1 (team settings + rays)",
}
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 11})


def label(name: str) -> str:
    return LABELS.get(name, name)


def mm(voxels):
    return np.asarray(voxels) * VOXEL_UM / 1000


def voxels(millimetres):
    return np.asarray(millimetres) * 1000 / VOXEL_UM


def scale_bar(ax, x0, x1, y1, length_mm: float, colour="white"):
    pixels = length_mm * 1000 / VOXEL_UM
    pad = 0.05 * (x1 - x0)
    ax.plot([x0 + pad, x0 + pad + pixels], [y1 - pad, y1 - pad], "-", color=colour, lw=5, solid_capstyle="butt",
            zorder=8)
    ax.text(x0 + pad + pixels / 2, y1 - 1.4 * pad, f"{length_mm:g} mm", color=colour, ha="center", va="bottom",
            fontsize=14, fontweight="bold", zorder=8)


def load_compare(compare_dir: Path, name: str, reference: str) -> dict:
    return json.loads((compare_dir / f"{name}__vs__{reference}.json").read_text())


# ------------------------------------------------------------------------------------------------------------ lines

def line_points(lines_dir: Path) -> dict[str, np.ndarray]:
    """Every point of every line, level-2 (z, y, x) (the files hold level-0 x, y, z)."""
    out = {}
    for path in sorted(glob.glob(f"{lines_dir}/*.json")):
        j = json.loads(Path(path).read_text())
        xyz = np.array([p["position"] if isinstance(p, dict) else p for p in j["line_points"]], float) / 4.0
        out[Path(path).stem.rsplit("_", 1)[-1]] = np.ascontiguousarray(xyz[:, ::-1])
    return out


def crossings(lines: dict[str, np.ndarray], z: float) -> dict[str, np.ndarray]:
    return {seq: zyx[np.abs(zyx[:, 0] - z) < 0.5] for seq, zyx in lines.items() if np.any(np.abs(zyx[:, 0] - z) < 0.5)}


def pick_slice(lines: dict[str, np.ndarray], zs: np.ndarray) -> int:
    """The grid slice whose crossings of family A and of family B are both most numerous (max of the smaller)."""
    best, score = int(zs[0]), -1
    for z in zs:
        c = crossings(lines, float(z))
        a = sum(len(v) for s, v in c.items() if family(s) == "A")
        b = sum(len(v) for s, v in c.items() if family(s) == "B")
        if min(a, b) > score:
            best, score = int(z), min(a, b)
    return best


def sites(points: np.ndarray, near: float = 200.0) -> list[np.ndarray]:
    """Groups of a line's crossing points (consecutive turns crossing the slice side by side), joined when closer
    than `near` voxels."""
    groups: list[list[np.ndarray]] = []
    for p in points[:, 1:]:
        for g in groups:
            if np.linalg.norm(np.mean(g, axis=0) - p) < near:
                g.append(p)
                break
        else:
            groups.append([p])
    return [np.array(g) for g in groups]


def pick_zoom(cross: dict[str, np.ndarray], axis: np.ndarray, size: int) -> tuple[float, float]:
    """Centre (x, y) of the zoom box holding the most family-A crossing points, among centres on those points in
    the outer half by radius: where the family-A sheet's turns are packed tightest."""
    yx = np.concatenate([v[:, 1:] for s, v in cross.items() if family(s) == "A"])
    radius = np.linalg.norm(yx - axis, axis=1)
    best, score = yx[np.argmax(radius)], -1
    for c in yx[radius >= np.median(radius)][::3]:
        n = int(np.sum(np.all(np.abs(yx - c) <= 0.4 * size, axis=1)))
        if n > score:
            best, score = c, n
    return float(best[1]), float(best[0])


# ------------------------------------------------------------------------------------------------------------- scan

def read_slice(level: int, z2: int, box2: tuple[int, int, int, int], cache: Path) -> np.ndarray:
    """The masked scan at level-2 slice z2 over the level-2 box (y0, y1, x0, x1), read at `level` (2, 3 or 4)."""
    from windcon.zarr_io import ZarrArray

    f = 2 ** (level - 2)
    vol = ZarrArray(f"{VOLUME}/{level}", cache_dir=cache / "zarr", workers=4)
    y0, y1, x0, x1 = (v // f for v in box2)
    zl = z2 // f
    return vol.read(((zl, zl + 1), (y0, min(y1, vol.shape[1])), (x0, min(x1, vol.shape[2]))))[0].astype(np.float32)


def scroll_box(z: int, cache: Path, margin: int = 40) -> tuple[int, int, int, int]:
    """Level-2 box (y0, y1, x0, x1) round the largest connected part of the mask (level 4 > 0) of slice z."""
    m4 = read_slice(4, z, (0, 4096, 0, 4096), cache) > 0
    lab, n = ndimage.label(m4)
    big = lab == 1 + int(np.argmax(ndimage.sum(m4, lab, range(1, n + 1))))
    yy, xx = np.nonzero(big)
    s = MASK_SCALE
    box = (max(0, yy.min() * s - margin), min(3940, (yy.max() + 1) * s + margin),
           max(0, xx.min() * s - margin), min(3940, (xx.max() + 1) * s + margin))
    return tuple(int(v) - int(v) % 2 for v in box)


def fit_slice(fit, z: float, ys: np.ndarray, xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    zyx = np.stack([np.full(gy.size, z), gy.ravel(), gx.ravel()], -1).astype(np.float32)
    q, theta = fit.winding(zyx, chunk=1 << 16)
    return q.reshape(gy.shape), theta.reshape(gy.shape)


def draw_windings(ax, xs, ys, q, theta, outside, colour, lw):
    """Whole-number level sets of q: q steps by one where theta wraps at 0, so it is contoured away from there, and
    q + (theta >= pi), which has the same whole-number level sets and steps at theta = pi instead, round theta = 0
    (plot_lines_on_fit.draw_sheets). Level 0, the clamped centre, is left out."""
    levels = np.arange(1, np.ceil(np.nanmax(q)) + 2)
    halves = ((q, np.abs(theta - np.pi) < 0.55 * np.pi), (q + (theta >= np.pi), np.abs(theta - np.pi) > 0.45 * np.pi))
    for field, keep in halves:
        ax.contour(xs, ys, np.ma.masked_where(~keep | outside, field), levels=levels, colors=[colour], linewidths=lw)


def cross_panel(ax, ct, extent, grids, xs, ys, outside, cross, axis, lw, dot, window, name_sites=False):
    x0, x1, y0, y1 = extent
    ax.imshow(ct, cmap="gray", vmin=window[0], vmax=window[1], extent=(x0, x1, y1, y0), interpolation="nearest")
    for (q, theta), colour in grids:
        draw_windings(ax, xs, ys, q, theta, outside, colour, lw)
    for seq, zyx in cross.items():
        inside = (zyx[:, 2] >= x0) & (zyx[:, 2] < x1) & (zyx[:, 1] >= y0) & (zyx[:, 1] < y1)
        if not inside.any():
            continue
        ax.plot(zyx[inside, 2], zyx[inside, 1], "o", ms=dot, color=LINE_COLOURS[family(seq)], mec="black",
                mew=0.4, zorder=5)
        if name_sites:
            for g in sites(zyx[inside]):
                c = g.mean(axis=0)
                out = (c - axis) / max(np.linalg.norm(c - axis), 1.0)
                ax.text(c[1] + 70 * out[1], c[0] + 70 * out[0], seq, color=LINE_COLOURS[family(seq)], fontsize=11,
                        ha="center", va="center", fontweight="bold", zorder=9,
                        path_effects=[pe.withStroke(linewidth=2.5, foreground="black")])
    if x0 <= axis[1] < x1 and y0 <= axis[0] < y1:
        ax.plot(axis[1], axis[0], "+", color="white", ms=14, mew=2.5, zorder=6)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_xticks([])
    ax.set_yticks([])


def figure_cross(ref, runs: list, z: int, umbilicus: Path, lines, cache: Path, zoom_size: int, zoom_xy, out: Path):
    cross = crossings(lines, z)
    axis = axis_yx(umbilicus, np.array([float(z)]))[0]
    box = scroll_box(z, cache)
    y0, y1, x0, x1 = box
    ct3 = read_slice(3, z, box, cache)
    ys, xs = y0 + 2 * np.arange(ct3.shape[0]) + 0.5, x0 + 2 * np.arange(ct3.shape[1]) + 0.5  # level-3 voxel centres
    outside = ct3 == 0
    window = np.percentile(ct3[~outside], [1, 99.5])
    if zoom_xy is None:
        zoom_xy = pick_zoom(cross, axis, zoom_size)
    zx0, zy0 = int(round(zoom_xy[0] - zoom_size / 2)), int(round(zoom_xy[1] - zoom_size / 2))
    zbox = (zy0, zy0 + zoom_size, zx0, zx0 + zoom_size)
    ct2 = read_slice(2, z, zbox, cache)
    zys, zxs = np.arange(zbox[0], zbox[1], dtype=float), np.arange(zbox[2], zbox[3], dtype=float)
    zout = ct2 == 0
    zwindow = np.percentile(ct2[~zout], [1, 99.5]) if (~zout).any() else window
    grids = {"ref": (fit_slice(ref, z, ys, xs), fit_slice(ref, z, zys, zxs))}
    for run in runs:
        grids[run.label] = (fit_slice(run, z, ys, xs), fit_slice(run, z, zys, zxs))
    height = 8.0  # inches per row
    width = height * ct3.shape[1] / ct3.shape[0]
    title, legend = 0.9, 1.0
    fig = plt.figure(figsize=(width + height + 0.2, len(runs) * (height + title) + legend))
    gs = fig.add_gridspec(len(runs) + 1, 2, width_ratios=[width, height], height_ratios=[height] * len(runs) + [legend],
                          wspace=0.02, hspace=title / height, left=0.0, right=1.0, top=1.0, bottom=0.0)
    extent3 = (x0 - 0.5, x0 - 0.5 + 2 * ct3.shape[1], y0 - 0.5, y0 - 0.5 + 2 * ct3.shape[0])
    extent2 = (zbox[2] - 0.5, zbox[3] - 0.5, zbox[0] - 0.5, zbox[1] - 0.5)
    for row, run in enumerate(runs):
        ax, az = fig.add_subplot(gs[row, 0]), fig.add_subplot(gs[row, 1])
        cross_panel(ax, ct3, extent3, [(grids["ref"][0], REF_COLOUR), (grids[run.label][0], RUN_COLOUR)], xs, ys,
                    outside, cross, axis, lw=0.45, dot=3.0, window=window, name_sites=True)
        ax.add_patch(Rectangle((zbox[2], zbox[0]), zoom_size, zoom_size, fill=False, ec="yellow", lw=2, zorder=7))
        scale_bar(ax, extent3[0], extent3[1], extent3[3], 5)
        ax.set_title(f"z = {z}: {label(ref.label)} (orange), {label(run.label)} (cyan)", loc="left")
        cross_panel(az, ct2, extent2, [(grids["ref"][1], REF_COLOUR), (grids[run.label][1], RUN_COLOUR)], zxs, zys,
                    zout, cross, axis, lw=1.4, dot=5.5, window=zwindow)
        scale_bar(az, extent2[0], extent2[1], extent2[3], 0.5)
        az.set_title(f"yellow box: x {zbox[2]}-{zbox[3]}, y {zbox[0]}-{zbox[1]}", loc="left")
    handles = [Line2D([], [], color=REF_COLOUR, lw=3, label=f"{label(ref.label)}: windings (whole-number level sets)"),
               Line2D([], [], color=RUN_COLOUR, lw=3, label="our fit named in the row title: windings"),
               Line2D([], [], ls="", marker="o", ms=9, color=LINE_COLOURS["A"], mec="black",
                      label="hand-traced family-A line, points within half a slice"),
               Line2D([], [], ls="", marker="o", ms=9, color=LINE_COLOURS["B"], mec="black",
                      label="hand-traced family-B line, points within half a slice"),
               Line2D([], [], ls="", marker="+", ms=12, mew=2.5, color="black", label="axis (umbilicus)")]
    lax = fig.add_subplot(gs[len(runs), :])
    lax.axis("off")
    lax.legend(handles=handles, loc="center", ncol=2, frameon=False, fontsize=13)
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    zcross = {s: int(np.sum((v[:, 1] >= zbox[0]) & (v[:, 1] < zbox[1]) & (v[:, 2] >= zbox[2]) & (v[:, 2] < zbox[3])))
              for s, v in cross.items()}
    return dict(z=z, box=box, zoom=zbox, axis_yx=[float(v) for v in axis],
                crossings={s: len(v) for s, v in cross.items()}, zoom_crossings={s: n for s, n in zcross.items() if n})


# ------------------------------------------------------------------------------------------------------- difference

def figure_diff(umbilicus: Path, compares: list[dict], cache: Path, z: int, out: Path):
    grid = compares[0]["dense"]["grid"]
    g = dict(np.load(cache / f"grid_{grid}.npz"))
    sel = g["iz"] == int(np.flatnonzero(g["zs"] == z)[0])
    j, i = g["j"][sel].astype(int), g["i"][sel].astype(int)
    zyx = grid_zyx(g)[sel]
    axis = axis_yx(umbilicus, np.array([float(z)]))[0]
    radius = np.linalg.norm(zyx[:, 1:] - axis, axis=-1)
    ref = compares[0]["reference"]
    rf = np.load(cache / f"winding_{ref['sha256'][:16]}_{grid}.npz")
    q_ref, th_ref = rf["q"][sel].astype(np.float64), rf["theta"][sel].astype(np.float64)
    ok_ref = (radius < ref["flow_bounds_radius"]) & (q_ref > 0) & (q_ref < ref["num_windings"] - 1)
    s = int(g["yxstep"])
    # crop to the nodes valid for the reference (largest part of the slice)
    jm, jM, im, iM = j[ok_ref].min(), j[ok_ref].max(), i[ok_ref].min(), i[ok_ref].max()
    shape = (jM - jm + 1, iM - im + 1)
    extent = (im * s - s / 2, (iM + 1) * s - s / 2, (jM + 1) * s - s / 2, jm * s - s / 2)
    bounds = [-5.5, -4.5, -3.5, -2.5, -1.5, -0.5, -0.25, 0.25, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    colours = plt.get_cmap("RdBu_r")(np.linspace(0.0, 1.0, len(bounds) + 1))
    cmap = ListedColormap(colours[1:-1])
    cmap.set_under(colours[0])
    cmap.set_over(colours[-1])
    cmap.set_bad("#d9d9d9")
    norm = BoundaryNorm(bounds, cmap.N)
    panel = 6.6
    aspect = shape[0] / shape[1]
    fig, axes = plt.subplots(1, len(compares), figsize=(panel * len(compares), panel * aspect + 2.2), squeeze=False)
    stats = {}
    image = None
    for ax, c in zip(axes[0], compares, strict=True):
        run = c["run"]
        f = np.load(cache / f"winding_{run['sha256'][:16]}_{grid}.npz")
        q, th = f["q"][sel].astype(np.float64), f["theta"][sel].astype(np.float64)
        ok = ok_ref & (radius < run["flow_bounds_radius"]) & (q > 0) & (q < run["num_windings"] - 1)
        k = c["dense"]["offset"]
        d = q - q_ref + np.round((th - th_ref) / (2 * np.pi)) - k
        img = np.full(shape, np.nan)
        img[j[ok] - jm, i[ok] - im] = d[ok]
        image = ax.imshow(img, cmap=cmap, norm=norm, extent=extent, interpolation="nearest")
        ax.plot(axis[1], axis[0], "+", color="black", ms=12, mew=2)
        ax.add_patch(Circle((axis[1], axis[0]), EXCLUSION, fill=False, ec="black", lw=1.2, ls="--"))
        ax.set_xticks([])
        ax.set_yticks([])
        a = np.abs(d[ok])
        stats[run["label"]] = dict(nodes=int(ok.sum()), offset=k, within_quarter=float(np.mean(a < 0.25)),
                                   within_half=float(np.mean(a < 0.5)))
        ax.set_title(f"{label(run['label'])}\nminus {ref['label']}, less k = {k:+d} (z = {z})", loc="left")
        scale_bar(ax, extent[0], extent[1], extent[2], 5, colour="black")
    cb = fig.colorbar(image, ax=list(axes[0]), orientation="horizontal", fraction=0.06, pad=0.03, aspect=60,
                      extend="both", ticks=bounds, spacing="uniform")
    cb.set_ticklabels([f"{b:g}" for b in bounds])
    cb.set_label("our fit's winding number minus the team fit's, less our fit's whole-number offset k (windings)\n"
                 "grey: outside the scan mask or a fit's valid range; dashed circle: 230 voxels from the axis")
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    return stats


# ------------------------------------------------------------------------------------------------------------- core

def figure_core(ref, runs: list, z: int, umbilicus: Path, lines, cache: Path, size: int, out: Path):
    """The scan round the axis (size x size level-2 voxels, level 2) with the reference's windings (orange), each
    run's (cyan, one panel per run), the lines' points within half a slice of z and a circle at 230 voxels."""
    cross = crossings(lines, z)
    axis = axis_yx(umbilicus, np.array([float(z)]))[0]
    y0, x0 = int(round(axis[0] - size / 2)), int(round(axis[1] - size / 2))
    box = (y0, y0 + size, x0, x0 + size)
    ct = read_slice(2, z, box, cache)
    ys, xs = np.arange(box[0], box[1], dtype=float), np.arange(box[2], box[3], dtype=float)
    outside = ct == 0
    window = np.percentile(ct[~outside], [1, 99.5])
    extent = (box[2] - 0.5, box[3] - 0.5, box[0] - 0.5, box[1] - 0.5)
    ref_grid = fit_slice(ref, z, ys, xs)
    cols = 2 if len(runs) > 1 else 1
    rows = (len(runs) + cols - 1) // cols
    panel = 7.5
    fig, axes = plt.subplots(rows, cols, figsize=(cols * panel, rows * (panel + 0.5)), squeeze=False,
                             gridspec_kw=dict(wspace=0.03, hspace=0.08))
    for ax, run in zip(axes.flat, runs, strict=False):
        cross_panel(ax, ct, extent, [(ref_grid, REF_COLOUR), (fit_slice(run, z, ys, xs), RUN_COLOUR)], xs, ys,
                    outside, cross, axis, lw=0.9, dot=3.5, window=window)
        ax.add_patch(Circle((axis[1], axis[0]), EXCLUSION, fill=False, ec="yellow", lw=1.8, ls="--", zorder=7))
        scale_bar(ax, extent[0], extent[1], extent[3], 1)
        ax.set_title(f"z = {z}: {label(run.label)} (cyan)", loc="left")
    for ax in list(axes.flat)[len(runs):]:
        ax.axis("off")
    handles = [Line2D([], [], color=REF_COLOUR, lw=3, label=f"{label(ref.label)}: windings"),
               Line2D([], [], color=RUN_COLOUR, lw=3, label="our fit named in the panel title: windings"),
               Line2D([], [], color="gold", lw=2, ls="--", label="230 voxels from the axis (the team's "
                      "track_inner_exclusion_radius)"),
               Line2D([], [], ls="", marker="+", ms=12, mew=2.5, color="black", label="axis (umbilicus)")]
    shown = {family(s) for s, v in cross.items()
             if np.any((v[:, 1] >= box[0]) & (v[:, 1] < box[1]) & (v[:, 2] >= box[2]) & (v[:, 2] < box[3]))}
    handles += [Line2D([], [], ls="", marker="o", ms=8, color=LINE_COLOURS[f], mec="black",
                       label=f"family-{f} line points within half a slice") for f in ("A", "B") if f in shown]
    fig.canvas.draw()
    bottom = min(ax.get_position().y0 for ax in axes.flat[:len(runs)])
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, bottom - 0.005), ncol=2, frameon=False,
               fontsize=12)
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    return dict(z=z, box=box, axis_yx=[float(v) for v in axis], line_families_in_box=sorted(shown))


# ----------------------------------------------------------------------------------------------------------- curves

def figure_curve(compares: list[dict], out: Path, key: str):
    """key 'radius_curve' (D per 25-voxel ring) or 'winding_curve' (D per winding of the reference)."""
    fig, ax = plt.subplots(figsize=(12, 7))
    for n, c in enumerate(compares):
        rows = [r for r in c["dense"][key] if r["n"] >= 200]
        x = np.array([(r["r0"] + r["r1"]) / 2 for r in rows]) if key == "radius_curve" else \
            np.array([r["w"] + 0.5 for r in rows])
        colour = CURVE_COLOURS[n % len(CURVE_COLOURS)]
        ax.fill_between(x, [r["p25"] for r in rows], [r["p75"] for r in rows], color=colour, alpha=0.15, lw=0)
        ax.plot(x, [r["median"] for r in rows], "-", color=colour, lw=2.2,
                label=f"{label(c['run']['label'])} (k = {c['dense']['offset']:+d})")
    ax.axhline(0, color="black", lw=0.8)
    if key == "radius_curve":
        for a, _ in RADIUS_BANDS[1:]:
            ax.axvline(a, color="black", lw=0.7, ls=":")
        ax.axvline(EXCLUSION, color="black", lw=1.2, ls="--")
        ax.text(EXCLUSION + 8, 0.2, "230 voxels: the team's\ntrack_inner_exclusion_radius",
                transform=ax.get_xaxis_transform(), va="bottom", fontsize=10)
        ax.set_xlabel("distance from the axis (level-2 voxels of 9.596 µm)")
        top = ax.secondary_xaxis("top", functions=(mm, voxels))
        top.set_xlabel("distance from the axis (mm)")
        note = ("lines: median per 25-voxel ring; bands: quartiles; dotted: radius bands 400, 700, 1000; "
                "grid: every 25th slice of z 2500-3500, every 4th voxel, inside the mask")
    else:
        ax.set_xlabel(f"winding number of {label(compares[0]['reference']['label'])}")
        note = ("lines: median per winding of the team's fit; bands: quartiles; "
                "grid: every 25th slice of z 2500-3500, every 4th voxel, inside the mask")
    ax.set_ylabel(f"D: the fit's winding number minus {compares[0]['reference']['label']}'s (windings)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, title=note, title_fontsize=9)
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--compare-dir", type=Path, required=True)
    ap.add_argument("--reference-label", default="team_s1")
    ap.add_argument("--cross-run", action="append", default=[])
    ap.add_argument("--diff-run", action="append", default=[])
    ap.add_argument("--curve", action="append", default=[])
    ap.add_argument("--core-run", action="append", default=[], help="runs of the core figure, one panel each")
    ap.add_argument("--core-size", type=int, default=800, help="side of the core figure's box (level-2 voxels)")
    ap.add_argument("--z", type=int, help="slice of figures cross, diff and core (default: picked from the lines)")
    ap.add_argument("--zoom", type=float, nargs=2, metavar=("X", "Y"), help="centre of the zoom (level-2 voxels)")
    ap.add_argument("--zoom-size", type=int, default=200)
    ap.add_argument("--lines", type=Path, default=DATA / "slice_lines/PHerc0332_vcslices.volpkg.json")
    ap.add_argument("--team-work", type=Path, default=P / "arms4/team")
    ap.add_argument("--spiral-root", type=Path, default=P / "villa/spiral-fitting")
    ap.add_argument("--cache-dir", type=Path, default=P / "team332/cache")
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    team = Team(a.team_work, a.spiral_root, int(os.environ.get("OMP_NUM_THREADS", "4")))
    report = {}
    first = load_compare(a.compare_dir, (a.cross_run or a.diff_run or a.curve or a.core_run)[0], a.reference_label)
    g = np.load(a.cache_dir / f"grid_{first['dense']['grid']}.npz")
    lines = line_points(a.lines)
    z = a.z or pick_slice(lines, g["zs"])
    report["z"] = z
    ref = load_fit(team, Path(first["reference"]["checkpoint"]), a.reference_label) if a.cross_run or a.core_run \
        else None
    fits = {r: load_fit(team, Path(load_compare(a.compare_dir, r, a.reference_label)["run"]["checkpoint"]), r)
            for r in dict.fromkeys(a.cross_run + a.core_run)}
    if a.cross_run:
        out = a.out_dir / f"team_cross_z{z}__{'__'.join(a.cross_run)}.png"
        report["cross"] = figure_cross(ref, [fits[r] for r in a.cross_run], z, team.umbilicus, lines, a.cache_dir,
                                       a.zoom_size, a.zoom, out)
        print(f"wrote {out}: {report['cross']}", flush=True)
    if a.core_run:
        out = a.out_dir / f"team_core_z{z}__{'__'.join(a.core_run)}.png"
        report["core"] = figure_core(ref, [fits[r] for r in a.core_run], z, team.umbilicus, lines, a.cache_dir,
                                     a.core_size, out)
        print(f"wrote {out}: {report['core']}", flush=True)
    if a.diff_run:
        out = a.out_dir / f"team_diff_z{z}__{'__'.join(a.diff_run)}.png"
        report["diff"] = figure_diff(team.umbilicus, [load_compare(a.compare_dir, r, a.reference_label)
                                                      for r in a.diff_run], a.cache_dir, z, out)
        print(f"wrote {out}: {report['diff']}", flush=True)
    if a.curve:
        compares = [load_compare(a.compare_dir, r, a.reference_label) for r in a.curve]
        for key, name in (("radius_curve", "radius"), ("winding_curve", "winding")):
            out = a.out_dir / f"team_{name}__{'__'.join(a.curve)}.png"
            figure_curve(compares, out, key)
            print(f"wrote {out}", flush=True)
    (a.out_dir / "figures_report.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
