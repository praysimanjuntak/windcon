#!/usr/bin/env python3
"""Figures of a whole-scroll spiral fit of PHerc. 0332 (z 690-8395) beside other fits and the Scroll Prize team's
annotated fit, for the annotation-free recipe's README. One subcommand per figure. The fits are named on the command
line in plain words (--fit LABEL ..., the team's fit as --reference) and drawn in that order in blue, orange and green
(Okabe-Ito colours, one marker each), the reference in black, so that a figure can be drawn again for another
checkpoint. Figures are 9 inches wide at 150 dpi (1,350 px) and lettered to be read at 900 px.

  lines      Every hand-traced line (each one sheet followed for about three turns on an oblique slice): the share of
             its points within a quarter winding of the line's median W, the fit's winding number with the turns
             taken out (line_windings.py, the rule of the team's eval/slice_eval.py), against the line's mean z; one
             panel per series of lines (001001-001021, 001022-001051), the pooled share over all lines in the legend.
             Reads line_windings.py --out reports and the team's published scores file (slice.windows.all.per_line).
  anchors    The team's winding anchors (points with an absolute winding number): the median of the fit's winding
             coordinate minus that number per ring round the umbilicus (--radius-out) and, in one zone of radius, per
             band of z (--height-out, the z range of the hand-traced lines shaded). The reference, numbered as the
             anchors are, lies near zero; the axis is broken between it and fits that number from the axis with about
             ten windings more. The lowest panel counts the anchors. Reads anchor_windings.py --out reports (--height).
  section    The scan on the plane a hand-traced line was traced in (z = c0 + c1 x + c2 y fitted to its points, 2.2
             degrees from the scan's slices): the whole scroll (from a coarser level of the scan, --overview-volume)
             and a zoom at level 2 (by default round the line's point at the median radius of its points beyond
             --zoom-radius), with the whole-number level sets of two fits' winding numbers (one curve per sheet a fit
             draws) and the line. Reads the checkpoints and the scan through chunk caches that are only read
             (--shared-cache, repeatable); chunks missing from them are fetched into --own-cache.
  residuals  Along hand-traced lines, each fit's winding number with the turns taken out minus the line's median (the
             residual the team's scorer bins at a quarter and a half winding) against the turns along the line, jumps
             of over half a winding between consecutive points ticked along the top. Reads the checkpoints, as
             plot_line_residuals.py does (every 8th point of a line).
  sectors    The median winding difference to the reference per 100-voxel ring and 45-degree sector (all grid slices
             of a z window pooled), minus its median over the rings of radius 400-700, seen down the axis; one panel
             per window. Reads local_agreement.py --by-angle outputs.
  anchor-map The team's winding anchors by ring of radius (columns, unequal widths drawn equal, edges labelled) and
             band of z (rows, rising upwards), one panel per fit: the median of the fit's winding coordinate minus
             the anchor's number, printed in each cell, coloured by its difference from the panel's zero (the
             fit's median over the cells of rings 300-700 at z 1000-4500, in the title) on a diverging scale; cells
             with under --min-anchors anchors blank. Reads anchor_windings.py --height 500 --zones 0 230 300 400 500
             600 700 800 1000 reports.

    plot_whole_scroll.py lines --fit LABEL lines_<run>.json [--fit ...] --reference LABEL scores.json --out F.png
    plot_whole_scroll.py anchors --fit LABEL anchors_<run>.json [--fit ...] --reference LABEL anchors_team.json \
        --radius-out R.png --height-out H.png [--zone 300-800] [--lines-z 1900 4400]
    plot_whole_scroll.py section --fit LABEL CHECKPOINT --reference LABEL CHECKPOINT --umbilicus <umbilicus.json> \
        --lines <folder of line JSONs> --line 001006 --volume <level-2 zarr URL> --overview-volume <level-4 URL> \
        --shared-cache DIR [--shared-cache DIR] --own-cache DIR --out F.png [--zoom X Y] [--zoom-size 400]
    plot_whole_scroll.py residuals --fit LABEL CHECKPOINT [--fit ...] --reference LABEL CHECKPOINT \
        --umbilicus <umbilicus.json> --lines <folder of line JSONs> [--line 001006 --line 001041] --out F.png
    plot_whole_scroll.py sectors --panel TITLE <local_agreement json> RUN [--panel ...] --out F.png
    plot_whole_scroll.py anchor-map --fit LABEL anchors_fine_<run>.json [--fit ...] --out F.png [--min-anchors 20] \
        [--limit 2]

section and residuals need villa's spiral-fitting environment (run.sh); the others numpy and matplotlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

COLOURS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00")  # blue, orange, green, ...
MARKERS = ("o", "^", "s", "D", "v", "P")
REFERENCE = "#000000"
WIDTH, DPI = 9.0, 150
SERIES = {"A": (1001, 1021), "B": (1022, 1051)}  # the two series of hand-traced lines, one traced sheet each
VOXEL_UM = 9.596  # level 2 of the scan
QUARTER, HALF = 0.25, 0.5

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8.5,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.titlelocation": "left"})


def save(fig, out: Path, colours: int | None = None) -> None:
    """The figure as PNG; with `colours`, reduced to that many colours (a scan in a PNG is large otherwise)."""
    if colours is None:
        fig.savefig(out, dpi=DPI)
    else:
        from PIL import Image

        buffer = io.BytesIO()
        fig.savefig(buffer, dpi=DPI, format="png")
        image = Image.open(buffer).convert("RGB")
        image.quantize(colors=colours, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(out, optimize=True)
    plt.close(fig)
    print(f"-> {out} ({out.stat().st_size / 1024:.0f} KB)")


def series_of(seq: str) -> str:
    return next(name for name, (first, last) in SERIES.items() if first <= int(seq) <= last)


def style(index: int) -> dict:
    return {"color": COLOURS[index % len(COLOURS)], "marker": MARKERS[index % len(MARKERS)]}


# ---------------------------------------------------------------------------------------------------------- lines
def line_report(path: Path) -> dict[str, tuple[float, float, float]]:
    """{line: (median z, scored points, points within a quarter winding)} from a line_windings.py --out report."""
    rows = json.loads(path.read_text())["lines"]
    return {name[-6:]: (r["z"], r["points"], r["within_a_quarter"] * r["points"]) for name, r in rows.items()}


def team_scores(path: Path) -> dict[str, tuple[float, float]]:
    """{line: (scored points, points within a quarter winding)} from the team's scores file."""
    rows = json.loads(path.read_text())["slice"]["windows"]["all"]["per_line"]
    return {r["seq"]: (r["scored"], r["n025"]) for r in rows}


def lines(args) -> None:
    fits = [(label, line_report(Path(path))) for label, path in args.fit]
    reference = (args.reference[0], team_scores(Path(args.reference[1]))) if args.reference else None
    z = {}
    for _, rows in fits:
        for seq, row in rows.items():
            z.setdefault(seq, row[0])
    share = {label: {seq: 100 * row[2] / row[1] for seq, row in rows.items()} for label, rows in fits}
    pooled = {label: 100 * sum(r[2] for r in rows.values()) / sum(r[1] for r in rows.values()) for label, rows in fits}
    if reference:
        label, rows = reference
        share[label] = {seq: 100 * near / scored for seq, (scored, near) in rows.items()}
        pooled[label] = 100 * sum(near for _, near in rows.values()) / sum(scored for scored, _ in rows.values())
    groups = {name: sorted((seq for seq in z if series_of(seq) == name), key=z.get) for name in SERIES}

    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 7.6), sharex=True, layout="constrained")
    order = [(label, {**style(i), "lw": 1.1, "ms": 4.5, "zorder": 3}) for i, (label, _) in enumerate(fits)]
    order += [(label, {"color": REFERENCE, "marker": "s", "lw": 1.8, "ms": 3.5, "zorder": 2}) for label, _ in
              ([reference] if reference else [])]
    for ax, (name, seqs) in zip(axes, groups.items(), strict=True):
        first, last = SERIES[name]
        for label, kw in order:
            have = [seq for seq in seqs if seq in share[label]]
            ax.plot([z[seq] for seq in have], [share[label][seq] for seq in have], ls="-", label=label, **kw)
        top = ax.secondary_xaxis("top")
        top.set_xticks([z[seq] for seq in seqs], [seq[-2:] for seq in seqs], rotation=90, fontsize=7)
        top.tick_params(length=0, pad=2)
        top.set_xlabel("line 0010.. (its last two digits)", fontsize=8)
        ax.set_title(f"series {name}: lines {first:06d}–{last:06d} ({len(seqs)} lines)", pad=4)
        ax.set_ylabel("points within ¼ winding of the line's median (%)")
        ax.grid(color="0.88", lw=0.6)
        for label, _ in order:  # the series' pooled share, for the log
            have = [seq for seq in seqs if seq in share[label]]
            if reference and label == reference[0]:
                rows = reference[1]
                value = 100 * sum(rows[s][1] for s in have) / sum(rows[s][0] for s in have)
            else:
                rows = dict(fits)[label]
                value = 100 * sum(rows[s][2] for s in have) / sum(rows[s][1] for s in have)
            print(f"series {name} ({len(have)} lines, z {min(z[s] for s in have):.0f}-{max(z[s] for s in have):.0f}):"
                  f" {label}: pooled {value:.2f} %, per line {min(share[label][s] for s in have):.1f}-"
                  f"{max(share[label][s] for s in have):.1f} %")
    axes[1].set_xlabel("z of the line (slice; the mean of its points; each line spans about 84 slices)")
    low = min(min(values.values()) for values in share.values())
    high = max(max(values.values()) for values in share.values())
    for ax in axes:
        ax.set_ylim(5 * np.floor(low / 5) - 2, 5 * np.ceil(high / 5) + 2)
    handles, labels = axes[0].get_legend_handles_labels()
    labels = [f"{label}: {pooled[label]:.1f} % of all {len(z)} lines' points" for label in labels]
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    for label, value in pooled.items():
        print(f"pooled over all lines: {label}: {value:.2f} %")
    save(fig, args.out)


# -------------------------------------------------------------------------------------------------------- anchors
def bands(table: dict) -> list[tuple[float, float, dict]]:
    """[(low, high, row)] of a by_radius or by_height table, keys 'low-high', in order."""
    out = []
    for key, row in table.items():
        low, high = (float(v) for v in key.split("-"))
        out.append((low, high, row))
    return sorted(out, key=lambda item: item[0])


def broken_axes(fig, spec, ranges: tuple[tuple[float, float], tuple[float, float]], counts: float):
    """Three panels sharing x: the upper two one y axis broken between ranges[0] (top) and ranges[1], at the same
    windings per inch, and below them a panel for counts. Returns (top, middle, bottom)."""
    (a0, a1), (b0, b1) = ranges
    grid = spec.subgridspec(3, 1, height_ratios=[a1 - a0, b1 - b0, counts], hspace=0.06)
    top = fig.add_subplot(grid[0])
    middle = fig.add_subplot(grid[1], sharex=top)
    bottom = fig.add_subplot(grid[2], sharex=top)
    top.set_ylim(a0, a1)
    middle.set_ylim(b0, b1)
    top.spines["bottom"].set_visible(False)
    middle.spines["top"].set_visible(False)
    top.tick_params(axis="x", bottom=False, labelbottom=False)
    middle.tick_params(axis="x", labelbottom=False)
    marks = {"marker": [(-1, -0.5), (1, 0.5)], "markersize": 9, "linestyle": "none", "color": "k", "mec": "k",
             "mew": 1, "clip_on": False}
    top.plot([0, 1], [0, 0], transform=top.transAxes, **marks)
    middle.plot([0, 1], [1, 1], transform=middle.transAxes, **marks)
    for ax in (top, middle, bottom):
        ax.grid(color="0.88", lw=0.6)
    return top, middle, bottom


def value_range(values: list[float], pad: float, least: float) -> tuple[float, float]:
    low, high = min(values) - pad, max(values) + pad
    if high - low < least:
        middle = (low + high) / 2
        low, high = middle - least / 2, middle + least / 2
    return float(np.floor(low * 2) / 2), float(np.ceil(high * 2) / 2)


def anchors(args) -> None:
    fits = [(label, json.loads(Path(path).read_text())) for label, path in args.fit]
    reference = (args.reference[0], json.loads(Path(args.reference[1]).read_text())) if args.reference else None
    everything = ([reference] if reference else []) + fits

    # (a) by ring of radius round the umbilicus
    rings = {label: bands(report["by_radius"]) for label, report in everything}
    ours = [row["fit_minus_true_median"] for label, _ in fits for _, _, row in rings[label]]
    theirs = [row["fit_minus_true_median"] for _, _, row in rings[reference[0]]] if reference else [0.0]
    fig = plt.figure(figsize=(WIDTH, 6.6), layout="constrained")
    top, middle, bottom = broken_axes(fig, fig.add_gridspec(1, 1)[0], (value_range(ours, 0.5, 4),
                                      value_range(theirs, 0.25, 1.0)), 2.4)
    for ax in (top, middle):
        ax.axvline(args.core_radius, color="0.45", lw=1.0, ls="--", zorder=1)
    for i, (label, _) in enumerate(fits):
        centre = [(low + high) / 2 for low, high, _ in rings[label]]
        top.plot(centre, [row["fit_minus_true_median"] for _, _, row in rings[label]], ls="-", lw=1.3, ms=5,
                 label=label, **style(i))
    if reference:
        label = reference[0]
        middle.plot([(low + high) / 2 for low, high, _ in rings[label]],
                    [row["fit_minus_true_median"] for _, _, row in rings[label]], "-s", color=REFERENCE, lw=1.8,
                    ms=4, label=label)
        middle.axhline(0, color="0.5", lw=0.6)
    source = rings[everything[0][0]]
    bottom.bar([(low + high) / 2 for low, high, _ in source], [row["anchors"] for _, _, row in source],
               width=0.85 * (source[0][1] - source[0][0]), color="0.65")
    bottom.set_ylabel("anchors\nper ring")
    bottom.set_xlabel("distance from the umbilicus (voxels of 9.6 µm; rings of "
                      f"{source[0][1] - source[0][0]:.0f} voxels)")
    top.set_ylabel("fit's winding coordinate minus the\nanchor's winding number (median, windings)")
    top.yaxis.set_label_coords(-0.065, 0.3)
    top.set_title("the team's winding anchors per ring of radius round the umbilicus (axis broken between the "
                  "fits)", pad=4)
    handles = top.get_legend_handles_labels()[0] + middle.get_legend_handles_labels()[0]
    handles.append(Line2D([], [], color="0.45", lw=1.0, ls="--",
                          label=f"radius {args.core_radius:g}: the core the recipe leaves out (no ray crossing, no "
                                "track with both ends inside it)"))
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    for label, _ in everything:
        print(f"by radius: {label}: " + ", ".join(f"{low:g}-{high:g} {row['fit_minus_true_median']:+.2f} "
                                                  f"({row['anchors']})" for low, high, row in rings[label]))
    save(fig, args.radius_out)

    # (b) by band of z, one zone of radius
    heights = {label: [(low, high, row[args.zone]) for low, high, row in bands(report["by_height"]) if args.zone in row]
               for label, report in everything}
    ours = [row["fit_minus_true_median"] for label, _ in fits for _, _, row in heights[label]]
    theirs = [row["fit_minus_true_median"] for _, _, row in heights[reference[0]]] if reference else [0.0]
    fig = plt.figure(figsize=(WIDTH, 6.6), layout="constrained")
    top, middle, bottom = broken_axes(fig, fig.add_gridspec(1, 1)[0], (value_range(ours, 0.4, 3),
                                      value_range(theirs, 0.25, 1.0)), 2.4)
    for ax in (top, middle, bottom):
        ax.axvspan(*args.lines_z, color="0.86", lw=0, zorder=0)

    def stairs(ax, rows, **kw):
        """One horizontal step per band, joined where bands touch, a marker at each band's centre."""
        runs, current = [], [rows[0]]
        for row in rows[1:]:
            if row[0] == current[-1][1]:
                current.append(row)
            else:
                runs.append(current)
                current = [row]
        runs.append(current)
        marker = kw.pop("marker")
        ms = kw.pop("ms")
        label = kw.pop("label")
        for run in runs:
            edges = [run[0][0]] + [high for _, high, _ in run]
            ax.stairs([row["fit_minus_true_median"] for _, _, row in run], edges, baseline=None, **kw)
        ax.plot([(low + high) / 2 for low, high, _ in rows], [row["fit_minus_true_median"] for _, _, row in rows],
                ls="none", marker=marker, ms=ms, color=kw["color"])
        return Line2D([], [], marker=marker, ms=ms, label=label, **kw)

    handles = [stairs(top, heights[label], lw=1.5, ms=5, label=label, **style(i)) for i, (label, _) in enumerate(fits)]
    if reference:
        handles.append(stairs(middle, heights[reference[0]], color=REFERENCE, marker="s", lw=1.8, ms=4,
                              label=reference[0]))
        middle.axhline(0, color="0.5", lw=0.6)
    source = heights[everything[0][0]]
    bottom.bar([(low + high) / 2 for low, high, _ in source], [row["anchors"] for _, _, row in source],
               width=0.85 * (source[0][1] - source[0][0]), color="0.65")
    bottom.set_ylabel("anchors\nper band")
    bottom.set_xlabel(f"z (slice; bands of {source[0][1] - source[0][0]:.0f} slices)")
    top.set_ylabel("fit's winding coordinate minus the\nanchor's winding number (median, windings)")
    top.yaxis.set_label_coords(-0.065, 0.3)
    inner, outer = args.zone.split("-")
    top.set_title(f"the team's winding anchors {inner}–{outer} voxels from the umbilicus, per band of z (axis broken "
                  "between the fits)", pad=4)
    handles = handles[:]
    handles.append(Patch(color="0.86", label=f"z {args.lines_z[0]:g}–{args.lines_z[1]:g}: where the hand-traced "
                                             "lines lie"))
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    for label, _ in everything:
        print(f"by height, r {args.zone}: {label}: " + ", ".join(
            f"{low:g}-{high:g} {row['fit_minus_true_median']:+.2f} ({row['anchors']}, "
            f"{100 * row['within_half_of_median']:.0f} % within ½)" for low, high, row in heights[label]))
    save(fig, args.height_out)


# -------------------------------------------------------------------------------------------------------- section
def layered_volume(url: str, shared: list[Path], own: Path, workers: int):
    """windcon.zarr_io.ZarrArray reading its chunks from the chunk caches `shared` (windcon's data/cache and the like),
    which it never writes; chunks missing from all of them are fetched into `own` and counted in .fetched."""
    from windcon.zarr_io import ZarrArray

    class Layered(ZarrArray):
        def where(self, idx) -> Path | None:
            name = "_".join(map(str, idx))
            for folder in (*self.shared, self.cache):
                if (folder / name).exists() or (folder / f"{name}.missing").exists():
                    return folder
            return None

        def _fetch(self, idx) -> None:
            if self.where(idx) is None:
                self.fetched += 1
                super()._fetch(idx)  # into own

        def _decode(self, idx):
            folder = self.where(idx)
            path = None if folder is None else folder / "_".join(map(str, idx))
            if path is None or not path.exists():
                return None
            buf = path.read_bytes()
            if self.compressor is not None:
                buf = self.compressor.decode(buf)
            for flt in reversed(self.filters):
                buf = flt.decode(buf)
            return np.frombuffer(buf, dtype=self.dtype).reshape(self.chunks, order=self.order)

    key = hashlib.sha1(url.rstrip("/").encode()).hexdigest()[:16]
    (own / key).mkdir(parents=True, exist_ok=True)
    for folder in shared:
        if (folder / key / ".zarray").exists() and not (own / key / ".zarray").exists():
            shutil.copyfile(folder / key / ".zarray", own / key / ".zarray")

    Layered.shared, Layered.fetched = [folder / key for folder in shared], 0  # a class of its own per call
    return Layered(url, own, workers)


def contour_windings(ax, grid, keep: np.ndarray, colour: str, lw: float) -> None:
    """Whole-number level sets of the winding number s on a grid (xs, ys, s, theta), as plot_lines_on_fit.draw_sheets
    draws them: s steps by one where theta wraps at 0, so it is contoured away from there and s + (theta >= pi), which
    has the same whole-number level sets, round there; only where `keep` (inside the scroll). Level 0 left out."""
    xs, ys, s, theta = grid
    levels = np.arange(1, np.ceil(np.nanmax(s)) + 2)
    halves = ((s, np.abs(theta - np.pi) < 0.55 * np.pi), (s + (theta >= np.pi), np.abs(theta - np.pi) > 0.45 * np.pi))
    for field, near in halves:
        ax.contour(xs, ys, np.ma.masked_where(~near | ~keep, field), levels=levels, colors=[colour], linewidths=lw)


def section_figure(args) -> None:
    import torch
    from plot_line_residuals import axis_xy, cpu_device, select_lines  # (puts spiral_fit on the path for axis_xy)
    from plot_lines_on_fit import fit_plane, plane_z, section, winding_grid
    from scipy import ndimage
    from store_vs_fit import fitted_transform

    device = cpu_device("cpu")
    ((name, zyx),) = select_lines(args.lines, args.umbilicus, 4.0, args.step, [args.line])
    seq = name[-6:]
    plane, off = fit_plane(zyx)
    threads = torch.get_num_threads()
    volume = layered_volume(args.volume, args.shared_cache, args.own_cache, threads)
    # The whole view from a coarser level of the scan: its voxel (xo, yo, zo) is centred on the fit-frame point
    # s xo + h (h = (s - 1) / 2), so the line's plane there is zo = (c0 + h c1 + h c2 - h) / s + c1 xo + c2 yo.
    over = layered_volume(args.overview_volume, args.shared_cache, args.own_cache, threads)
    s, h = args.overview_scale, (args.overview_scale - 1) / 2
    plane_over = np.array([(plane[0] + h * plane[1] + h * plane[2] - h) / s, plane[1], plane[2]])
    whole = section(over, plane_over, (0, over.shape[2], 0, over.shape[1]))
    blobs, count = ndimage.label(whole > 0)
    largest = blobs == 1 + np.argmax(ndimage.sum(np.ones_like(blobs), blobs, range(1, count + 1)))
    rows, cols = np.flatnonzero(largest.any(axis=1)), np.flatnonzero(largest.any(axis=0))
    ob = (max(0, cols[0] - 6), min(over.shape[2], cols[-1] + 7), max(0, rows[0] - 6), min(over.shape[1], rows[-1] + 7))
    ct = whole[ob[2]:ob[3], ob[0]:ob[1]]
    box = tuple(int(v * s) for v in ob)  # the whole view in the fit's frame (level-2 voxels)
    x0, x1, y0, y1 = box
    axis = axis_xy(args.umbilicus, np.array([np.median(zyx[:, 0])]))[0]
    for _ in range(3):  # where the axis meets the plane
        axis = axis_xy(args.umbilicus, np.array([plane_z(plane, *axis)]))[0]
    xy = zyx[:, [2, 1]]
    radius = np.hypot(*(xy - axis_xy(args.umbilicus, zyx[:, 0])).T)
    half = args.zoom_size // 2

    def inside_scroll(cx: float, cy: float) -> float:
        """Share of the zoom box round (cx, cy) inside the scan's mask, from the whole view."""
        rows_, cols_ = slice(max(0, int((cy - half) // s)), int((cy + half) // s)), \
            slice(max(0, int((cx - half) // s)), int((cx + half) // s))
        part = whole[rows_, cols_]
        return float(np.mean(part > 0)) if part.size else 0.0

    if args.zoom:
        cx, cy = args.zoom
    else:  # the line's point nearest the median radius of its points beyond --zoom-radius whose box is in the scroll
        outer = np.flatnonzero(radius >= args.zoom_radius)
        middle_radius = np.median(radius[outer])
        for pick in outer[np.argsort(np.abs(radius[outer] - middle_radius))]:
            if inside_scroll(*xy[pick]) >= 0.98:
                break
        cx, cy = xy[pick]
        print(f"zoom: the line's point {pick} at radius {radius[pick]:.0f} (median radius of its points beyond "
              f"{args.zoom_radius:g}: {middle_radius:.0f}); box {100 * inside_scroll(cx, cy):.1f} % inside the scroll")
    zoom = (int(cx) - half, int(cx) + half, int(cy) - half, int(cy) + half)
    ct_zoom = section(volume, plane, zoom)
    print(f"line {seq}: {len(zyx)} points, median z {np.median(zyx[:, 0]):.1f}, plane z = {plane[0]:.2f} "
          f"{plane[1]:+.5f} x {plane[2]:+.5f} y (points within {off:.3f} slices of it); the axis meets it at x "
          f"{axis[0]:.0f} y {axis[1]:.0f} z {plane_z(plane, *axis):.1f}; whole view x {x0}-{x1} y {y0}-{y1} (scan "
          f"level of {s:g} voxels); zoom x {zoom[0]}-{zoom[1]} y {zoom[2]}-{zoom[3]} (centre x {cx:.0f} y {cy:.0f}); "
          f"chunks fetched outside the shared caches: {over.fetched} (whole view), {volume.fetched} (zoom)")

    if len(args.fit) != 1:
        raise SystemExit("section draws one --fit beside the --reference")
    fits = [tuple(args.fit[0]), tuple(args.reference)]
    grids = {}
    for label, checkpoint in fits:
        with torch.inference_mode():
            transform, dr_per_winding, (z_begin, z_end) = fitted_transform(Path(checkpoint), args.umbilicus, device)
            grids[label] = (winding_grid(transform, dr_per_winding, plane, (x0 + h, x1, y0 + h, y1), s, device),
                            winding_grid(transform, dr_per_winding, plane, zoom, 1.0, device))
        del transform
        at = grids[label][1]
        print(f"{label}: z range {z_begin}-{z_end}; in the zoom, inside the scroll, its winding numbers run "
              f"{np.nanmin(at[2][ct_zoom > 0]):.2f}-{np.nanmax(at[2][ct_zoom > 0]):.2f}; at the zoom's centre "
              f"{at[2][half, half]:.3f}")

    keep_whole = ct > 0  # one grid node per voxel of the whole view, at its centre
    keep_zoom = ct_zoom > 0
    corners = plane_z(plane, np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]))
    tilt = np.degrees(np.arctan(np.hypot(plane[1], plane[2])))

    fig = plt.figure(figsize=(WIDTH, 4.8), layout="constrained")
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [(x1 - x0) / (y1 - y0), 1]})
    for ax, image, (a0, a1, b0, b1), interpolation in ((left, ct, box, "antialiased"),
                                                       (right, ct_zoom, zoom, "bilinear")):
        window = np.percentile(image[image > 0], [1, 99.5])
        ax.imshow(image, cmap="gray", vmin=window[0], vmax=window[1], extent=(a0 - 0.5, a1 - 0.5, b1 - 0.5, b0 - 0.5),
                  interpolation=interpolation)
        ax.set_xlim(a0 - 0.5, a1 - 0.5)
        ax.set_ylim(b1 - 0.5, b0 - 0.5)
        ax.set_xlabel("x (voxels of 9.6 µm)")
        ax.tick_params(labelsize=7.5)
    left.set_ylabel("y (voxels of 9.6 µm)")
    (label_fit, _), (label_ref, _) = fits
    contour_windings(left, grids[label_ref][0], keep_whole, args.reference_colour, 0.3)
    contour_windings(left, grids[label_fit][0], keep_whole, args.fit_colour, 0.3)
    contour_windings(right, grids[label_ref][1], keep_zoom, args.reference_colour, 1.1)
    contour_windings(right, grids[label_fit][1], keep_zoom, args.fit_colour, 1.1)
    outline = [patheffects.Stroke(linewidth=3.2, foreground="black"), patheffects.Normal()]
    left.plot(*xy.T, "-", color=args.line_colour, lw=1.4, zorder=5, path_effects=outline)
    inside = (xy[:, 0] >= zoom[0]) & (xy[:, 0] < zoom[1]) & (xy[:, 1] >= zoom[2]) & (xy[:, 1] < zoom[3])
    outline = [patheffects.Stroke(linewidth=3.8, foreground="black"), patheffects.Normal()]
    right.plot(*np.where(inside[:, None], xy, np.nan).T, "-", color=args.line_colour, lw=2.0, zorder=5,
               path_effects=outline)
    left.plot(*axis, "P", ms=8, mfc="white", mec="black", mew=0.8, zorder=6)
    left.add_patch(Rectangle((zoom[0], zoom[2]), zoom[1] - zoom[0], zoom[3] - zoom[2], fill=False, ec="white", lw=1.5,
                             zorder=6))
    gx, gy = np.meshgrid(np.arange(zoom[0], zoom[1]), np.arange(zoom[2], zoom[3]))
    r_zoom = np.hypot(gx - axis[0], gy - axis[1])
    left.set_title(f"the scan on the slice of line {seq}: z {corners.min():.0f}–{corners.max():.0f} "
                   f"(tilted {tilt:.1f}°)", fontsize=9)
    right.set_title(f"zoom (white box), {r_zoom.min():.0f}–{r_zoom.max():.0f} voxels from the axis", fontsize=9)
    handles = [Line2D([], [], color=args.fit_colour, lw=2, label=f"{label_fit}: its windings"),
               Line2D([], [], color=args.reference_colour, lw=2, label=f"{label_ref}: its windings"),
               Line2D([], [], color=args.line_colour, lw=2.5, label=f"hand-traced line {seq} (one sheet, about three "
                                                                    "turns)", path_effects=outline),
               Line2D([], [], ls="", marker="P", ms=8, mfc="white", mec="black", label="umbilicus (the scroll's axis)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    save(fig, args.out, colours=args.colours)


# ------------------------------------------------------------------------------------------------------ residuals
def residuals(args) -> None:
    from matplotlib.transforms import blended_transform_factory
    from plot_line_residuals import cpu_device, read_fits, select_lines, turns_and_radius

    device = cpu_device("cpu")
    wanted = args.line or ["001006", "001041"]
    chosen = select_lines(args.lines, args.umbilicus, 4.0, args.step, wanted)
    fits = [tuple(fit) for fit in args.fit] + ([tuple(args.reference)] if args.reference else [])
    readings = read_fits(fits, args.umbilicus, chosen, device)
    looks = [{**style(i), "lw": 1.0} for i in range(len(args.fit))]
    looks += [{"color": REFERENCE, "marker": None, "lw": 1.4}] if args.reference else []

    fig, axes = plt.subplots(len(chosen), 1, figsize=(WIDTH, 3.2 * len(chosen) + 1.0), layout="constrained",
                             squeeze=False)
    for ax, (name, zyx) in zip(axes[:, 0], chosen, strict=True):
        seq = name[-6:]
        turns, _ = turns_and_radius(zyx, args.umbilicus)
        found = [(label, look, readings[label][name]) for (label, _), look in zip(fits, looks, strict=True)]
        found = [item for item in found if item[2] is not None]
        reach = max([1.0] + [float(np.nanmax(np.abs(r.residual))) for _, _, r in found])
        reach = float(np.ceil(reach / HALF) * HALF)
        ax.axhspan(-HALF, HALF, color="0.90", lw=0, zorder=0)
        ax.axhspan(-QUARTER, QUARTER, color="0.78", lw=0, zorder=0)
        ax.axhline(0, color="0.4", lw=0.6, zorder=1)
        top = blended_transform_factory(ax.transData, ax.transAxes)
        ax.text(0, 1.015, "points within ¼ winding (jumps):", transform=ax.transAxes, fontsize=8.5, va="bottom")
        for row, (label, look, reading) in enumerate(found):
            ax.plot(turns, reading.residual, "-", color=look["color"], lw=look["lw"],
                    zorder=2 if look["color"] == REFERENCE else 3)  # the fits over the reference
            at = turns[reading.jumps].mean(axis=1)
            ax.plot(at, np.full(len(at), 0.965 - 0.06 * row), "|", ms=7, mew=1.5, color=look["color"], transform=top)
            ax.text(0.3 + 0.13 * row, 1.015, f"{100 * reading.share(QUARTER):.1f} % ({len(reading.jumps)})",
                    color=look["color"], fontsize=8.5, fontweight="bold", transform=ax.transAxes, va="bottom")
            print(f"{seq} {label}: {reading.points} points, {reading.summary()}")
        ax.set_ylim(-reach, reach + (0.06 + 0.08 * len(found)) * 2 * reach)  # room for the rows of jump ticks
        ax.set_xlim(0, turns.max())
        ax.set_ylabel("winding number, turns taken\nout, minus the line's median\n(windings)")
        ax.set_xlabel("turns along the line, round the umbilicus from its first point")
        ax.set_title(f"line {seq} (series {series_of(seq)}), z {zyx[:, 0].min():.0f}–{zyx[:, 0].max():.0f}, "
                     f"{turns.max():.2f} turns, {len(zyx)} points", fontsize=9.5, pad=17)
        ax.grid(axis="x", color="0.85", lw=0.5)
    handles = [Line2D([], [], color=look["color"], lw=2, label=label) for (label, _), look in zip(fits, looks,
                                                                                                  strict=True)]
    handles += [Patch(color="0.78", label="within ¼ winding of the line's median"),
                Patch(color="0.90", label="within ½ winding"),
                Line2D([], [], ls="", marker="|", ms=8, mew=1.5, color="0.3",
                       label="at the top: jumps of over ½ winding between consecutive points, one row per fit")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    save(fig, args.out)


# -------------------------------------------------------------------------------------------------------- sectors
def sectors(args) -> None:
    from matplotlib.colors import Normalize

    count = len(args.panel)
    fig, axes = plt.subplots(1, count, subplot_kw={"projection": "polar"}, figsize=(WIDTH, 5.0), layout="constrained",
                             squeeze=False)
    norm = Normalize(-args.limit, args.limit)
    mesh = None
    for ax, (title, path, run) in zip(axes[0], args.panel, strict=True):
        table = json.loads(Path(path).read_text())["runs"][run]["by_angle"]
        width, count_sectors = table["ring_voxels"], table["sectors"]
        names = [key for key in table["median_difference"] if float(key.split("-")[0]) < args.max_radius]
        values = np.array([[np.nan if v is None else v for v in table["median_difference"][key]] for key in names])
        inner = np.array([float(key.split("-")[0]) for key in names])
        middle = (inner >= args.middle[0]) & (inner + width <= args.middle[1])
        base = float(np.nanmedian(values[middle]))
        shown = values - base
        # local_agreement.py's sector s covers the angles -180 + 360 s / sectors onwards (atan2(y, x) round the axis)
        edges_angle = np.radians(-180 + 360 * np.arange(count_sectors + 1) / count_sectors)
        mesh = ax.pcolormesh(edges_angle, np.r_[inner, inner[-1] + width], shown, cmap="RdBu_r", norm=norm,
                             shading="flat")
        for ring, row in zip(inner, shown, strict=True):
            if ring < args.numbers_from or args.middle[0] <= ring < args.middle[1]:
                continue
            for sector, value in enumerate(row):
                if np.isfinite(value) and abs(value) >= 0.5:
                    rounded = int(np.floor(abs(value) + 0.5)) * (1 if value > 0 else -1)  # half away from zero
                    ax.text(np.radians(-180 + 360 * (sector + 0.5) / count_sectors), ring + width / 2,
                            f"{rounded:+d}".replace("-", "−"), ha="center", va="center", fontsize=7.5,
                            color="white" if abs(value) > 0.6 * args.limit else "black")
        ax.set_theta_direction(-1)  # +y downwards, as in an image of a slice
        ax.set_facecolor("0.8")  # cells without a value (local_agreement.py: under 200 grid nodes)
        ax.set_ylim(0, args.max_radius)
        ax.set_yticks([400, 700, 1000, 1300])
        ax.set_yticklabels(["400", "700", "1000", "1300"], fontsize=7.5, color="0.3")
        ax.set_rlabel_position(45)  # on a sector edge, clear of the numbers at the sector centres
        ax.set_xticks(np.radians([0, 90, 180, 270]))
        ax.set_xticklabels(["0°", "90°", "180°", "270°"], fontsize=8)
        ax.grid(color="0.55", lw=0.5)
        ax.set_title(f"{title}\nzero: its median at radius {args.middle[0]:g}–{args.middle[1]:g}, {base:+.1f} "
                     "windings", fontsize=9, loc="center", pad=10)
        print(f"{title}: base {base:+.2f}; " + "; ".join(
            f"{ring:g}: " + " ".join("." if not np.isfinite(v) else f"{v:+.2f}" for v in row)
            for ring, row in zip(inner, shown, strict=True)))
    bar = fig.colorbar(mesh, ax=axes.ravel().tolist(), shrink=0.75, pad=0.02, extend="both")
    bar.set_label("winding number minus the team's annotated fit's,\nminus its median at radius "
                  f"{args.middle[0]:g}–{args.middle[1]:g} (windings)", fontsize=8)
    fig.suptitle("Fit minus the team's annotated fit: median winding difference per 100-voxel ring and 45° sector, seen "
                 "down the axis\n(angle from +x towards +y; radius in voxels of 9.6 µm; numbers: whole windings; grey: "
                 "under 200 grid nodes).\nBeyond the middle zone, blue means fewer windings than the team's fit counts "
                 "from the middle zone out to that ring;\nnearer the axis, blue means more windings between that ring "
                 "and the middle zone.", fontsize=8.5)
    save(fig, args.out)


# ----------------------------------------------------------------------------------------------------- anchor-map
def anchor_map(args) -> None:
    import textwrap

    from matplotlib.colors import Normalize

    def low(name: str) -> float:
        return float(name.split("-")[0])

    def high(name: str) -> float:
        top = name.split("-")[1]
        return np.inf if top == "end" else float(top)

    fits = [(label, json.loads(Path(path).read_text())["by_height"]) for label, path in args.fit]
    zones = sorted({zone for _, table in fits for row in table.values() for zone in row}, key=low)
    bands = sorted({band for _, table in fits for band in table}, key=low)
    y_edges = np.array([low(b) for b in bands] + [high(bands[-1])])
    if not np.allclose(np.diff(y_edges), y_edges[1] - y_edges[0]):
        raise SystemExit(f"bands not contiguous and equal: {bands}")
    column = {edge: i for i, edge in enumerate([low(z) for z in zones])}  # a radius edge -> its column boundary
    norm = Normalize(-args.limit, args.limit)
    fig, axes = plt.subplots(1, len(fits), figsize=(WIDTH, 7.4), sharey=True, layout="constrained", squeeze=False)
    for ax, (label, table) in zip(axes[0], fits, strict=True):
        value = np.full((len(bands), len(zones)), np.nan)
        count = np.zeros((len(bands), len(zones)), dtype=int)
        for i, band in enumerate(bands):
            for j, zone in enumerate(zones):
                cell = table.get(band, {}).get(zone)
                if cell:
                    count[i, j] = cell["anchors"]
                    if cell["anchors"] >= args.min_anchors:
                        value[i, j] = cell["fit_minus_true_median"]
        in_base = np.outer([low(b) >= args.base_z[0] and high(b) <= args.base_z[1] for b in bands],
                           [low(z) >= args.base_rings[0] and high(z) <= args.base_rings[1] for z in zones])
        base = float(np.nanmedian(value[in_base]))
        mesh = ax.pcolormesh(np.arange(len(zones) + 1), y_edges, value - base, cmap="RdBu_r", norm=norm)
        for i in range(len(bands)):
            for j in range(len(zones)):
                if np.isfinite(value[i, j]):
                    ax.text(j + 0.5, (y_edges[i] + y_edges[i + 1]) / 2, f"{value[i, j]:+.1f}", ha="center",
                            va="center", fontsize=5.6,
                            color="white" if abs(value[i, j] - base) > 0.55 * args.limit else "black")
        ax.axvline(column[args.core_radius], color="0.15", lw=1.3, ls="--")
        x0 = column[args.lines_radius]
        ax.add_patch(Rectangle((x0, args.lines_z[0]), len(zones) - x0, args.lines_z[1] - args.lines_z[0], fill=False,
                               ec="black", lw=1.8, zorder=5,
                               path_effects=[patheffects.Stroke(linewidth=3.6, foreground="white"),
                                             patheffects.Normal()]))
        names = [f"{low(z):g}" for z in zones] + ["end"]
        ax.set_xticks(np.arange(len(zones) + 1), names, rotation=90, fontsize=7.5)
        ax.set_xlim(0, len(zones))
        ax.set_ylim(y_edges[0], y_edges[-1])
        ax.set_yticks(np.arange(np.ceil(y_edges[0] / 1000) * 1000, y_edges[-1] + 1, 1000))
        ax.set_title("\n".join(textwrap.wrap(f"{label}: {base:+.1f}", 30)), fontsize=8.5, loc="center")
        ax.set_xlabel("ring of radius (voxels of 9.6 µm)", fontsize=8)
        print(f"{label}: zero {base:+.3f} (median of {int(np.isfinite(value[in_base]).sum())} cells); per band, the "
              "cells' medians minus the zero, zones " + " ".join(zones))
        for i in range(len(bands) - 1, -1, -1):
            print(f"  {bands[i]:>9}: " + " ".join("     ." if not np.isfinite(v) else f"{v - base:+6.2f}"
                                                 for v in value[i]) + "   anchors " + " ".join(map(str, count[i])))
    axes[0, 0].set_ylabel("z (slice; bands of 500)")
    bar = fig.colorbar(mesh, ax=axes.ravel().tolist(), shrink=0.6, pad=0.015, extend="both")
    bar.set_label("the cell's median minus the panel's zero (windings)", fontsize=8)
    handles = [Line2D([], [], color="0.15", lw=1.3, ls="--", label=f"radius {args.core_radius:g}: the core the recipe "
                                                                   "leaves out"),
               Patch(fill=False, ec="black", lw=1.8, label=f"z {args.lines_z[0]:g}–{args.lines_z[1]:g} beyond radius "
                                                           f"{args.lines_radius:g}: where the hand-traced lines lie"),
               Patch(fc="white", ec="0.6", lw=0.6, label=f"blank: under {args.min_anchors} anchors")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    fig.suptitle("The team's winding anchors per ring (columns; unequal widths drawn equal) and band of z (rows): the "
                 "median of the fit's winding\ncoordinate minus the anchor's number (printed); colour: that minus the "
                 f"panel's zero, the median over rings {args.base_rings[0]:g}–{args.base_rings[1]:g} at z "
                 f"{args.base_z[0]:g}–{args.base_z[1]:g} (in the title)", fontsize=8.5)
    save(fig, args.out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("lines", help="per-line shares within a quarter winding, by series and z")
    p.add_argument("--fit", nargs=2, action="append", required=True, metavar=("LABEL", "REPORT"))
    p.add_argument("--reference", nargs=2, metavar=("LABEL", "SCORES"))
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=lines)

    p = sub.add_parser("anchors", help="anchors by ring of radius and by band of z")
    p.add_argument("--fit", nargs=2, action="append", required=True, metavar=("LABEL", "REPORT"))
    p.add_argument("--reference", nargs=2, metavar=("LABEL", "REPORT"))
    p.add_argument("--zone", default="300-800", help="the radius zone of the by-height table")
    p.add_argument("--lines-z", type=float, nargs=2, default=(1900, 4400), help="z range of the hand-traced lines")
    p.add_argument("--core-radius", type=float, default=230, help="the recipe's core radius, marked by a line")
    p.add_argument("--radius-out", type=Path, required=True)
    p.add_argument("--height-out", type=Path, required=True)
    p.set_defaults(run=anchors)

    for name, function, help_text in (("section", section_figure, "the scan on a line's slice with two fits"),
                                      ("residuals", residuals, "residuals along lines")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--fit", nargs=2, action="append", required=True, metavar=("LABEL", "CHECKPOINT"))
        p.add_argument("--reference", nargs=2, required=name == "section", metavar=("LABEL", "CHECKPOINT"))
        p.add_argument("--umbilicus", type=Path, required=True)
        p.add_argument("--lines", type=Path, required=True, help="folder of line JSONs")
        p.add_argument("--step", type=int, default=8, help="every Nth point of a line (line_windings.py's default)")
        p.add_argument("--out", type=Path, required=True)
        p.set_defaults(run=function)
        if name == "residuals":
            p.add_argument("--line", action="append", help="sequence number ending a line's file name (default "
                                                           "001006, 001041)")
            continue
        p.add_argument("--line", default="001006")
        p.add_argument("--volume", required=True, help="URL of the scan's level 2 (zarr, z y x): the zoom")
        p.add_argument("--overview-volume", required=True, help="URL of a coarser level: the whole view")
        p.add_argument("--overview-scale", type=int, default=4, help="level-2 voxels per voxel of --overview-volume")
        p.add_argument("--shared-cache", type=Path, action="append", required=True,
                       help="a chunk cache folder that is read, never written (repeatable)")
        p.add_argument("--own-cache", type=Path, required=True, help="where chunks missing there are fetched")
        p.add_argument("--zoom", type=float, nargs=2, metavar=("X", "Y"), help="centre of the zoom")
        p.add_argument("--zoom-radius", type=float, default=700.0)
        p.add_argument("--zoom-size", type=int, default=400)
        p.add_argument("--fit-colour", default="#2EE6B8")
        p.add_argument("--reference-colour", default="#FF5FD2")
        p.add_argument("--line-colour", default="#FFE14D")
        p.add_argument("--colours", type=int, default=160, help="colours of the PNG")

    p = sub.add_parser("sectors", help="winding difference by ring and sector")
    p.add_argument("--panel", nargs=3, action="append", required=True, metavar=("TITLE", "JSON", "RUN"))
    p.add_argument("--middle", type=float, nargs=2, default=(400.0, 700.0))
    p.add_argument("--limit", type=float, default=4.0, help="colour scale: +- this many windings")
    p.add_argument("--max-radius", type=float, default=1400.0)
    p.add_argument("--numbers-from", type=float, default=200.0, help="write numbers in rings from this radius out")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=sectors)

    p = sub.add_parser("anchor-map", help="anchors by ring of radius and band of z, one panel per fit")
    p.add_argument("--fit", nargs=2, action="append", required=True, metavar=("LABEL", "REPORT"),
                   help="a fit's anchor_windings.py --height 500 --zones 0 230 300 ... 1000 report")
    p.add_argument("--min-anchors", type=int, default=20, help="cells with fewer anchors are left blank")
    p.add_argument("--limit", type=float, default=2.0, help="colour scale: +- this many windings round the zero")
    p.add_argument("--base-rings", type=float, nargs=2, default=(300.0, 700.0), help="rings of the panel's zero")
    p.add_argument("--base-z", type=float, nargs=2, default=(1000.0, 4500.0), help="z bands of the panel's zero")
    p.add_argument("--lines-z", type=float, nargs=2, default=(1900, 4400), help="z range of the hand-traced lines")
    p.add_argument("--lines-radius", type=float, default=700, help="the hand-traced lines lie beyond this radius")
    p.add_argument("--core-radius", type=float, default=230, help="the recipe's core radius, marked by a line")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=anchor_map)

    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
