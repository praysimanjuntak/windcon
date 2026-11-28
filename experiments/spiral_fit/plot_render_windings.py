#!/usr/bin/env python3
"""Figures and the papyrus table from render_windings.py's outputs (no fit is loaded; CPU, numpy and matplotlib).

For each --line and each --fit, the line's winding w (render_windings.py's rule) and the next two outward. On a
winding the line is drawn as one of its turns (the line split where it crosses the fit's angle-zero cut): the turn
whose median winding number q is nearest to w, each point coloured by d = q - w (green |d| < 1/4: on the surface;
amber < 1/2; red beyond), as rails of ticks just above and below its points so that the papyrus under it stays
visible. Every panel uses the same grey window (threshold.json: the 1st and 99.5th percentile of the masked scan's
histogram inside the scroll); pixels outside the valid area are a flat blue.

  render_<line>_winding.png     the line's winding, one row per fit, the full turn: x the fit's angle (columns at
                                equal steps of length, so the angle ticks are uneven), y the fit's own z; the three
                                crop windows boxed; a 5 mm bar.
  render_<line>_outward.png     the same for w + 1 and w + 2.
  render_<line>_crop<k>.png     k = 1, 2, 3: the thirds of the turn by angle, [0, 120), [120, 240), [240, 360) degrees,
                                numbered along the line; 256 rows centred on the median z of the marked turn's points
                                in the window; one image pixel per sample (no resampling); a 1 mm bar.
  render_measure.md             the share of the surface area on papyrus, (a) the scan above the threshold, (b) within
                                2 voxels of an m7 sheet, by fit (every 8th winding, from --every-dir) and per rendered
                                winding, overall and by radius band.
  render_measure_by_winding.png (a) and (b) per measured winding against its median distance from the axis.
  render_threshold.png          the histogram behind (a).
  render_figures.json           the numbers of the figures and of the table.

A crop marks, of the line's turns (numbered along it), the one with the most points inside the crop with |d| < 1/2
(tie: the smaller median |d| there), not the turn by median; the title says when rows mark different turns.

Each --fit NAME=LABEL, repeated, is a fit in row order: NAME is its folder under --out-dir and --every-dir (the first
value of render_windings.py's --fit), LABEL the words the figures give it (NAME when left out; the table names the
fits by NAME); the measure figure colours the fits in that order. experiments/annotation_free/score/render332.sh
writes a fit's line windings and its every 8th winding into one folder: give its <out dir> as both --out-dir and
--every-dir.

    P=~/Documents/postel/vesuvius_challenge
    nice -n 19 $P/villa/spiral-fitting/.venv/bin/python plot_render_windings.py --out-dir $P/render332/out \
      --every-dir $P/render332/every --fig-dir $P/render332/figures --fit NAME=LABEL [--fit NAME=LABEL ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

VOXEL_UM = 9.596
LABELS: dict[str, str] = {}  # each fit's words in the figures, from --fit NAME=LABEL
PALETTE = ("#9467bd", "#2ca02c", "#d62728", "#000000", "#1f77b4", "#ff7f0e")  # the fits' colours, in row order
CLASSES = ("#76FF03", "#FFAB00", "#FF1744")  # |d| < 1/4, < 1/2, beyond (plot_lines_on_fit.py's)
INVALID = (0.15, 0.20, 0.42)
BANDS = ("0-400", "400-700", "700-1000", "1000-end")
WINDOWS = ((0, 120), (120, 240), (240, 360))
CROP_ROWS = 256
MIN_TURN_POINTS = 100
Z_WINDOW = "z 2500-3500"  # the rendered z range in the titles and the legend; main reads it from the render's files


def label(fit: str) -> str:
    return LABELS.get(fit, fit)


class Winding:
    """One rendered winding: composite, validity, column angles, grid and numbers."""

    def __init__(self, folder: Path, w: int):
        stem = folder / f"w{w:03d}"
        self.w, self.info = w, json.loads(stem.with_suffix(".json").read_text())
        self.img = np.asarray(Image.open(stem.with_suffix(".png")), np.float32) / 256
        self.valid = np.asarray(Image.open(f"{stem}_valid.png")) == 255
        self.theta = np.load(f"{stem}_theta.npy")
        g = self.info["grid"]
        self.z0, self.step = g["first_row_z"], g.get("step_voxels", 1)
        self.voxels_per_column = self.info["voxels_per_column"].get("median", 1.0)

    def column(self, theta: np.ndarray) -> np.ndarray:
        return np.interp(theta, self.theta, np.arange(len(self.theta)))

    def row(self, z: np.ndarray) -> np.ndarray:
        return (z - self.z0) / self.step

    def rgb(self, window, rows: slice = slice(None), cols: slice = slice(None)) -> np.ndarray:
        g = np.clip((self.img[rows, cols] - window[0]) / (window[1] - window[0]), 0, 1)
        out = np.repeat(g[..., None], 3, axis=-1)
        out[~self.valid[rows, cols]] = INVALID
        return out


class Line:
    """A line's points as one fit reads them (render_windings.py's lines.npz)."""

    def __init__(self, npz: Path, seq: str):
        f = np.load(npz)
        self.seq = seq
        self.spiral_z, self.theta = f[f"{seq}__spiral_z"], f[f"{seq}__theta"]
        self.q, self.turn = f[f"{seq}__q"].astype(np.float64), f[f"{seq}__turn"]
        unwrapped = np.unwrap(self.theta.astype(np.float64))
        self.direction = int(np.sign(unwrapped[-1] - unwrapped[0]))

    def turn_on(self, w: int) -> dict:
        """The turn whose median q is nearest to w (turns of at least MIN_TURN_POINTS points)."""
        turns = [t for t in np.unique(self.turn) if (self.turn == t).sum() >= MIN_TURN_POINTS]
        t = min(turns, key=lambda t: (abs(np.median(self.q[self.turn == t]) - w), -(self.turn == t).sum()))
        m = self.turn == t
        d = self.q[m] - w
        return dict(turn=int(t), mask=m, d=d, median_q=float(np.median(self.q[m])), points=int(m.sum()),
                    theta_range_deg=[float(np.degrees(self.theta[m].min())), float(np.degrees(self.theta[m].max()))],
                    quarter=float(np.mean(np.abs(d) < 0.25)), half=float(np.mean(np.abs(d) < 0.5)),
                    median_abs_d=float(np.median(np.abs(d))))

    def place(self, t: int) -> tuple[int, int]:
        """Turn t's place along the line (counted from 1 in the line's direction) and the line's number of turns."""
        turns = sorted(np.unique(self.turn), reverse=self.direction < 0)
        return turns.index(t) + 1, len(turns)


def classes(d: np.ndarray) -> np.ndarray:
    a = np.abs(d)
    return np.where(a < 0.25, 0, np.where(a < 0.5, 1, 2))


def rails(ax, x, y, d, gap: float, length: float, lw: float, every: int = 1):
    """Ticks from gap to gap + length above and below each point (data units), coloured by class."""
    x, y, cls = x[::every], y[::every], classes(d)[::every]
    for k, colour in enumerate(CLASSES):
        m = cls == k
        if not m.any():
            continue
        up = np.stack([np.stack([x[m], y[m] - gap], -1), np.stack([x[m], y[m] - gap - length], -1)], 1)
        down = np.stack([np.stack([x[m], y[m] + gap], -1), np.stack([x[m], y[m] + gap + length], -1)], 1)
        ax.add_collection(LineCollection(np.concatenate([up, down]), colors=colour, linewidths=lw, zorder=4 + k))


def scale_bar(ax, x0: float, y0: float, pixels: float, text: str, lw: float = 4, fontsize: float = 11):
    ax.plot([x0, x0 + pixels], [y0, y0], "-", color="white", lw=lw, solid_capstyle="butt", zorder=8)
    ax.text(x0 + pixels / 2, y0 - 6, text, color="white", ha="center", va="bottom", fontsize=fontsize,
            fontweight="bold", zorder=8)


def angle_ticks(ax, wd: Winding, every_deg: int = 60):
    degs = np.arange(0, 361, every_deg)
    ax.set_xticks(wd.column(np.radians(degs)))
    ax.set_xticklabels([f"{d}°" for d in degs])


def legend_handles(invalid: bool = True):
    h = [Line2D([], [], color=CLASSES[0], lw=3, label="the line on this surface: |d| < ¼ winding"),
         Line2D([], [], color=CLASSES[1], lw=3, label="¼ ≤ |d| < ½"),
         Line2D([], [], color=CLASSES[2], lw=3, label="|d| ≥ ½ (off this winding)")]
    if invalid:
        h.append(Rectangle((0, 0), 1, 1, fc=INVALID, ec="none", label=f"not valid: outside the scan mask or {Z_WINDOW}"))
    return h


def window_columns(wd: Winding, k: int, direction: int) -> tuple[int, int, tuple[int, int]]:
    """Columns [c0, c1) of the k-th third of the turn along the line (k = 0, 1, 2)."""
    a, b = WINDOWS[k] if direction > 0 else WINDOWS[2 - k]
    c0, c1 = np.searchsorted(wd.theta, np.radians([a, b]))
    return int(c0), int(c1), (a, b)


# ---------------------------------------------------------------------------------------------------------- figures

def figure_winding(rows: list[tuple[str, Winding, Line, dict]], window, out: Path, title: str,
                   crops: dict[str, list] | None) -> None:
    width, head, legend, gap = 16.0, 0.75, 0.6, 0.62  # inches
    heights = [width * r[1].img.shape[0] / r[1].img.shape[1] for r in rows]  # one pixel's aspect kept
    H = head + sum(heights) + gap * len(rows) + legend
    fig = plt.figure(figsize=(width / 0.94, H))
    gs = fig.add_gridspec(len(rows) + 1, 1, height_ratios=heights + [legend], hspace=gap / np.mean(heights + [legend]),
                          left=0.05, right=0.99, top=1 - (head + gap) / H, bottom=0.05 / H)
    for i, (fit, wd, line, drawn) in enumerate(rows):
        ax = fig.add_subplot(gs[i])
        ax.imshow(wd.rgb(window), interpolation="antialiased", aspect="auto")
        m = drawn["mask"]
        x, y = wd.column(line.theta[m]), wd.row(line.spiral_z[m])
        rails(ax, x, y, drawn["d"], gap=10, length=22, lw=0.9)
        if crops is not None:
            for k, (c0, c1, r0, r1) in enumerate(crops[fit]):
                ax.add_patch(Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, ec="yellow", lw=1.3, zorder=7))
                ax.text(c0 + 25, r0 + 18, str(k + 1), color="yellow", fontsize=12, fontweight="bold", va="top", zorder=7)
        angle_ticks(ax, wd)
        zt = np.arange(np.ceil(wd.z0 / 100) * 100, wd.z0 + wd.img.shape[0] * wd.step, 100)
        ax.set_yticks(wd.row(zt))
        ax.set_yticklabels([f"{z:.0f}" for z in zt], fontsize=8)
        ax.set_ylabel("the fit's z", fontsize=9)
        ax.tick_params(axis="x", labelsize=9)
        px_mm = 1000 / (VOXEL_UM * wd.voxels_per_column)
        scale_bar(ax, wd.img.shape[1] * 0.012, wd.img.shape[0] * 0.92, 5 * px_mm, "5 mm")
        ax.set_xlim(-0.5, wd.img.shape[1] - 0.5)
        ax.set_ylim(wd.img.shape[0] - 0.5, -0.5)
        meas = wd.info["measure"]["all"]
        ax.set_title(f"{label(fit)}; winding {wd.w}, {wd.img.shape[1]:,} columns (median {wd.voxels_per_column:.2f} "
                     f"voxels), papyrus (a) {meas['a_scan']:.1%}, (b) {meas['b_prediction']:.1%} of "
                     f"{meas['area_cm2']:.1f} cm²; line {line.seq} turn {drawn['turn']}: {drawn['quarter']:.0%} "
                     f"within ¼, {drawn['half']:.0%} within ½ winding, median |d| {drawn['median_abs_d']:.2f}",
                     loc="left", fontsize=9.5)
    lax = fig.add_subplot(gs[len(rows)])
    lax.axis("off")
    extra = [Rectangle((0, 0), 1, 1, fill=False, ec="yellow", lw=1.5, label="crop windows 1-3 (thirds along the line)")]
    lax.legend(handles=legend_handles() + (extra if crops is not None else []), loc="center", ncol=3, frameon=False,
               fontsize=10)
    fig.suptitle(title, fontsize=11, x=0.05, y=1 - 0.12 / H, ha="left", va="top")
    fig.savefig(out, dpi=200)
    plt.close(fig)


def crop_box(wd: Winding, line: Line, m: np.ndarray, k: int) -> tuple[int, int, int, int]:
    c0, c1, (a, b) = window_columns(wd, k, line.direction)
    deg = np.degrees(line.theta[m])
    inside = (deg >= a) & (deg < b)
    z = np.median(line.spiral_z[m][inside]) if inside.any() else np.median(line.spiral_z[m])
    rc = int(np.round(wd.row(z)))
    r0 = int(np.clip(rc - CROP_ROWS // 2, 0, max(0, wd.img.shape[0] - CROP_ROWS)))
    return c0, c1, r0, r0 + CROP_ROWS


def crop_turn(wd: Winding, line: Line, drawn: dict, k: int) -> dict:
    """The turn crop k marks: of the line's turns, the one with the most points inside its crop (crop_box) with
    |d| < 1/2; tie: the smaller median |d| of its points there. Its box and the mask of those points; with no point of
    the line inside, the whole-turn figure's turn (drawn) and no point."""
    x, y = wd.column(line.theta), wd.row(line.spiral_z)
    best = None
    for t in np.unique(line.turn):
        box = crop_box(wd, line, line.turn == t, k)
        c0, c1, r0, r1 = box
        m = (line.turn == t) & (x >= c0) & (x < c1) & (y >= r0) & (y < r1)
        if m.any():
            a = np.abs(line.q[m] - wd.w)
            key = (int((a < 0.5).sum()), -float(np.median(a)))
            if best is None or key > best[0]:
                best = key, int(t), box, m
    if best is None:
        return dict(turn=drawn["turn"], box=crop_box(wd, line, drawn["mask"], k), mask=np.zeros_like(drawn["mask"]))
    return dict(turn=best[1], box=best[2], mask=best[3])


def figure_crop(rows: list[tuple[str, Winding, Line, dict]], marks: list[dict], k: int, window, out: Path,
                title: str) -> list[dict]:
    """One image pixel per sample: axes sized in pixels of a figure saved at DPI; each row marks its crop_turn."""
    dpi, margin, head, gap = 100, 24, 64, 46
    W = max(mk["box"][1] - mk["box"][0] for mk in marks) + 2 * margin
    H = head + len(rows) * (gap + CROP_ROWS) + 70
    if len({mk["turn"] for mk in marks}) > 1:
        title += ("\nThe rows do not all mark the same turn of the line: each marks the turn with the most points "
                  "within ½ winding of its surface in this window.")
    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
    fig.text(margin / W, 1 - 12 / H, title, fontsize=10, va="top")
    stats = []
    for i, ((fit, wd, line, _), mk) in enumerate(zip(rows, marks, strict=True)):
        c0, c1, r0, r1 = mk["box"]
        top = head + i * (gap + CROP_ROWS) + gap
        w = c1 - c0
        ax = fig.add_axes([margin / W, 1 - (top + CROP_ROWS) / H, w / W, CROP_ROWS / H])
        ax.imshow(wd.rgb(window, slice(r0, r1), slice(c0, c1)), interpolation="nearest", aspect="auto",
                  extent=(c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5))
        m = mk["mask"]
        x, y, d = wd.column(line.theta[m]), wd.row(line.spiral_z[m]), line.q[m] - wd.w
        rails(ax, x, y, d, gap=4, length=5, lw=1.0)
        ax.set_xlim(c0 - 0.5, c1 - 0.5)
        ax.set_ylim(r1 - 0.5, r0 - 0.5)
        ax.set_axis_off()
        px_mm = 1000 / (VOXEL_UM * wd.voxels_per_column)
        scale_bar(ax, c0 + 12, r1 - 14, px_mm, "1 mm", lw=3, fontsize=9)
        a, b = window_columns(wd, k, line.direction)[2]
        valid = wd.valid[r0:r1, c0:c1]
        place, turns = line.place(mk["turn"])
        s = dict(fit=fit, winding=wd.w, turn=mk["turn"], turn_along_line=[place, turns], columns=[c0, c1],
                 rows=[r0, r1], z=[wd.z0 + r0 * wd.step, wd.z0 + r1 * wd.step], angle_deg=[a, b], points=int(m.sum()),
                 quarter=float(np.mean(np.abs(d) < 0.25)) if len(d) else None,
                 half=float(np.mean(np.abs(d) < 0.5)) if len(d) else None, valid_share=float(valid.mean()),
                 median_grey_valid=float(np.median(wd.img[r0:r1, c0:c1][valid])) if valid.any() else None)
        stats.append(s)
        mark = (f", turn {place} of {turns}: {s['points']} points, {s['quarter']:.0%} within ¼, {s['half']:.0%} within "
                "½ winding" if s["points"] else ": no point in this window")
        fig.text(margin / W, 1 - (top - 6) / H, f"{label(fit)}; winding {wd.w}, angle {a}-{b}° ({w} columns), the "
                 f"fit's z {s['z'][0]:.0f}-{s['z'][1]:.0f}; line {line.seq}{mark}", fontsize=9, va="bottom")
    fig.legend(handles=legend_handles(), loc="lower left", bbox_to_anchor=(margin / W, 0.0), ncol=4, frameon=False,
               fontsize=9)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return stats


# ------------------------------------------------------------------------------------------------------------ table

def pooled(rows: list[dict]) -> dict:
    """Area-weighted shares over windings, overall and per band, from each winding's measure."""
    out = {}
    for key in ("all", *BANDS):
        area = sum(r["measure"][key]["area_cm2"] for r in rows)
        a = sum(r["measure"][key]["area_cm2"] * (r["measure"][key]["a_scan"] or 0) for r in rows)
        b = sum(r["measure"][key]["area_cm2"] * (r["measure"][key]["b_prediction"] or 0) for r in rows)
        out[key] = dict(area_cm2=area, a=a / area if area else None, b=b / area if area else None)
    return out


def cell(x: dict) -> str:
    if not x["area_cm2"]:
        return "–"
    return f"{x['area_cm2']:.1f} cm²: {x['a']:.1%} / {x['b']:.1%}"


def measure_tables(every_dir: Path, out_dir: Path, fits: list[str], picks: dict) -> tuple[str, dict]:
    res = {"every": {}, "rendered": {}}
    lines = ["## Every 8th winding of each fit (2-voxel grid), share of the valid area on papyrus, (a) / (b)", "",
             "| fit | windings measured (skipped: no pre-pass point in the scroll) | all | r 0-400 | 400-700 | 700-1000 "
             "| > 1000 |", "|---|---|---|---|---|---|---|"]
    for fit in fits:
        ev = json.loads((every_dir / fit / "every.json").read_text())
        rows = [json.loads((every_dir / fit / f"w{w:03d}.json").read_text()) for w in ev["measured"]]
        p = pooled(rows)
        res["every"][fit] = dict(measured=ev["measured"], skipped=ev["skipped_outside"], pooled=p,
                                 per_winding={r["winding"]: dict(radius_median=r["radius"].get("median"),
                                                                 **{k: r["measure"]["all"][k] for k in
                                                                    ("area_cm2", "a_scan", "b_prediction")})
                                              for r in rows})
        lines.append(f"| {fit} | {', '.join(map(str, ev['measured']))} ({', '.join(map(str, ev['skipped_outside']))}) "
                     f"| {cell(p['all'])} | " + " | ".join(cell(p[b]) for b in BANDS) + " |")
    lines += ["", "## The rendered windings (1-voxel grid), (a) / (b)", "",
              "| fit | line | winding | all | r 0-400 | 400-700 | 700-1000 | > 1000 |", "|---|---|---|---|---|---|---|---|"]
    for fit in fits:
        res["rendered"][fit] = {}
        for seq, pk in picks[fit]["picks"].items():
            for w in pk["windings"]:
                r = json.loads((out_dir / fit / f"w{w:03d}.json").read_text())
                p = pooled([r])
                res["rendered"][fit][f"{seq}/w{w:03d}"] = p
                lines.append(f"| {fit} | {seq} | {w} | {cell(p['all'])} | " + " | ".join(cell(p[b]) for b in BANDS)
                             + " |")
    return "\n".join(lines) + "\n", res


def figure_measure(res: dict, fits: list[str], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    for ax, key, name in ((axes[0], "a_scan", "(a) scan above the threshold"),
                          (axes[1], "b_prediction", "(b) within 2 voxels of an m7 sheet")):
        for i, fit in enumerate(fits):
            pw = res["every"][fit]["per_winding"]
            ws = sorted(pw, key=int)
            ax.plot([pw[w]["radius_median"] for w in ws], [pw[w][key] for w in ws], "o-",
                    color=PALETTE[i % len(PALETTE)], label=label(fit), lw=1.6, ms=5)
        for x in (400, 700, 1000):
            ax.axvline(x, color="0.5", lw=0.8, ls=":")
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("the winding's median distance from the axis (level-2 voxels of 9.596 µm)")
        ax.grid(alpha=0.3)
        top = ax.secondary_xaxis("top", functions=(lambda v: v * VOXEL_UM / 1000, lambda v: v * 1000 / VOXEL_UM))
        top.set_xlabel("mm")
    axes[0].set_ylabel("share of the winding's valid area")
    axes[0].set_ylim(0, 1)
    axes[0].legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def figure_threshold(th: dict, out: Path) -> None:
    h = np.array(th["histogram"], float)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(np.arange(256), h / h.sum(), width=1.0, color="0.35")
    ax.axvline(th["threshold"], color="#d62728", lw=1.8, label=f"Otsu threshold: papyrus above {th['threshold']}")
    for v in th["window"]:
        ax.axvline(v, color="#1f77b4", lw=1, ls="--")
    ax.plot([], [], color="#1f77b4", ls="--", label=f"grey window of the figures: {th['window'][0]}-{th['window'][1]}")
    ax.set_xlim(0, 255)
    ax.set_xlabel("masked scan, level 2 (uint8), voxels inside the scroll (value > 0)")
    ax.set_ylabel("share of voxels")
    ax.legend(fontsize=9)
    ax.set_title(f"{len(th['slices'])} slices (z {th['slices'][0]}-{th['slices'][-1]}, every 25th), "
                 f"{th['voxels_inside']:,} voxels; {th['share_above']:.1%} above the threshold", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    global Z_WINDOW
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", type=Path, required=True, help="render_windings.py's --out-dir of the line windings")
    ap.add_argument("--every-dir", type=Path, required=True, help="its --out-dir of the --every windings")
    ap.add_argument("--fig-dir", type=Path, required=True)
    ap.add_argument("--fit", action="append", required=True, metavar="NAME=LABEL",
                    help="a fit, repeated in row order: NAME its folder under --out-dir and --every-dir, LABEL its "
                         "words in the figures (left out: NAME)")
    ap.add_argument("--lines", nargs="+", default=["001006", "001041"])
    a = ap.parse_args()
    a.fits = []
    for f in a.fit:
        name, _, text = f.partition("=")
        a.fits.append(name)
        LABELS[name] = text or name
    a.fig_dir.mkdir(parents=True, exist_ok=True)
    th = json.loads((a.out_dir / "threshold.json").read_text())
    window = th["window"]
    picks = {fit: json.loads((a.out_dir / fit / "picks.json").read_text()) for fit in a.fits}
    report = {"window": window, "threshold": th["threshold"], "lines": {}}
    for seq in a.lines:
        rows, outward, rep = [], [], {}
        for fit in a.fits:
            line = Line(a.out_dir / fit / "lines.npz", seq)
            ws = picks[fit]["picks"][seq]["windings"]
            for k, w in enumerate(ws):
                wd = Winding(a.out_dir / fit, w)
                drawn = line.turn_on(w)
                (rows if k == 0 else outward).append((fit, wd, line, drawn))
                rep[f"{fit}/w{w:03d}"] = {x: v for x, v in drawn.items() if x not in ("mask", "d")}
        outward.sort(key=lambda r: (picks[r[0]]["picks"][seq]["windings"].index(r[1].w), a.fits.index(r[0])))
        directions = {r[2].direction for r in rows}
        assert len(directions) == 1, f"line {seq}: the fits read its direction differently {directions}"
        marks = {fit: [crop_turn(wd, line, drawn, k) for k in range(3)] for fit, wd, line, drawn in rows}
        crops = {fit: [mk["box"] for mk in mks] for fit, mks in marks.items()}
        Z_WINDOW = "z {:g}-{:g}".format(*rows[0][1].info["z_window"])
        z = f"{Z_WINDOW} of PHerc. 0332, level 2 (9.596 µm)"
        axes = ("the scan averaged over ±2 voxels along the surface normal; x: the fit's angle (columns at equal steps "
                "of the turn's length, about one voxel, so the angle ticks are uneven); y: the fit's own z")
        figure_winding(rows, window, a.fig_dir / f"render_{seq}_winding.png",
                       f"Line {seq}'s winding in each fit (the fit's median winding number along the line, rounded), "
                       f"unwrapped; {z}\n{axes}", crops)
        figure_winding(outward, window, a.fig_dir / f"render_{seq}_outward.png",
                       f"The two windings outward of line {seq}'s, each with the line's turn nearest to it; {z}\n{axes}",
                       None)
        rep["crops"] = {}
        for k in range(3):
            rep["crops"][k + 1] = figure_crop(
                rows, [marks[r[0]][k] for r in rows], k, window, a.fig_dir / f"render_{seq}_crop{k + 1}.png",
                f"Line {seq}'s winding, window {k + 1} of 3 (the turn's thirds by angle, numbered along the line), one "
                f"image pixel per sample (about one level-2 voxel); {z}")
        report["lines"][seq] = rep
        print(f"{seq}: figures written", flush=True)
    figure_threshold(th, a.fig_dir / "render_threshold.png")
    if all((a.every_dir / fit / "every.json").exists() for fit in a.fits):
        text, res = measure_tables(a.every_dir, a.out_dir, a.fits, picks)
        (a.fig_dir / "render_measure.md").write_text(text)
        report["measure"] = res
        figure_measure(res, a.fits, a.fig_dir / "render_measure_by_winding.png")
        print(text)
    else:
        print(f"{a.every_dir}: every.json missing for some fit, the measure table is not written", flush=True)
    (a.fig_dir / "render_figures.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
