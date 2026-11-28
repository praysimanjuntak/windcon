#!/usr/bin/env python3
"""The scan rendered on whole windings of a PHerc. 0332 spiral fit (the unwrapped surface), and how much of a fit's
surfaces lies on papyrus. CPU only.

threshold  The masked scan's level-2 histogram inside the scroll (values > 0: the masked scan is zero outside it) on
           every 25th slice of --z-window (z0 + 12, z0 + 37, ...), and Otsu's threshold on it: the value t that best
           splits the histogram into a dark class (air in the core, cracks and gaps between sheets) and a bright
           class (papyrus). Measure (a) counts a surface point as papyrus when the scan there exceeds t + 0.5 (the
           boundary between the integer classes <= t and > t). Also the 1st and 99.5th percentiles, the grey window
           of every figure.
render     One checkpoint, read by compare_with_reference.load_fit (the pin's own loader), and a list of whole
           windings w. The surface of winding w is Fit.surface(w, z, theta): the spiral point (z, r sin theta,
           r cos theta), r = (w + theta / 2 pi) dr, through the inverse map. It is sampled on a grid of
             rows     one per slice of the fit's own (spiral) z over --z-window +- --z-margin; the flow moves z (the
                      team's fit by up to about 45 slices), so the margin lets every fit cover the whole scan window;
             columns  the full turn theta in [0, 2 pi) at equal steps of its length in scan voxels (a pre-pass of
                      4,096 angles x 9 rows, lengths averaged over the rows), n columns for a length of n voxels:
                      the scroll is oval and the flow uneven, so equal angles would give columns 0.4-3 voxels long.
                      A pixel is thus about one level-2 voxel along the sheet and along z (the JSON gives the
                      measured lengths per column and per row); w<NNN>_theta.npy holds each column's angle.
           On that grid:
             composite  the level-2 scan, trilinear, at -2, -1, 0, +1, +2 voxels along the surface normal
                        (normalised dp/dtheta x dp/dz), averaged. A papyrus sheet is 3-5 voxels thick at 9.6 um, so a
                        surface inside its sheet averages papyrus, and a surface in a gap or half off its sheet turns
                        darker. A maximum over the layers would show papyrus wherever any layer touches a sheet and
                        hide exactly that.
             validity   inside the scan's mask (the nearest level-2 voxel > 0) and inside the fit (scan z in
                        --z-window and in the fit's [z_begin, z_end), as the fitter's own surface export cuts it;
                        radius from the axis below the fit's flow bound).
             measure    on the valid area, weighted by the true area elements |dp/dj x dp/di| (voxels^2):
                        (a) the scan at the surface point (trilinear, the composite's middle layer) above the
                            threshold of `threshold`;
                        (b) the public m7 surface prediction set (255) at one of the nearest voxels at -2, -1, 0,
                            +1, +2 voxels along the normal: the surface lies within 2 voxels of a predicted sheet
                            (a surface that crosses a sheet steeply counts where it crosses);
                        overall and in radius bands of 0-400, 400-700, 700-1000 and beyond 1000 voxels from the axis.
             check      the forward map on every 16th row and column: |q(surface(w)) - w| and the angle error.
           Windings come from --windings, from --line (the fit's winding number q at the line's points, the team's
           slice_eval.load_lines with every 8th point inside [z_begin + 2, z_end - 2), median, rounded, and the
           --outward windings beyond it) and from --every N (N, 2N, ... below the fit's last winding, measure only:
           on a grid of --every-step voxels and slices (default 2: a quarter of the points; the shares are area
           weighted either way), no surface points, and skipped when no pre-pass point is inside the scroll and the
           window). --line also stores the line's points as the fit reads them (spiral z, angle, q, turn) for
           plot_render_windings.py.

Reads   --fit LABEL CHECKPOINT; the masked scan's level 2 and the m7 surface prediction for PHerc. 0332 (level-2 grid)
        through windcon's chunk cache (windcon.zarr_io: missing chunks are fetched and kept); the slice lines; the
        team's unchanged scorer modules (--team-work) and the published umbilicus they point at.
Writes  <out-dir>/threshold.json (threshold), and per fit under <out-dir>/<label>/:
          w<NNN>.png        the composite, 16-bit grey (scan value x 256), 0 where not valid;
          w<NNN>_valid.png  8-bit: 255 valid; else the sum of 1 outside the scan's mask, 2 outside the fit's z (or the
                            window), 4 beyond the flow bound, 8 not finite;
          w<NNN>_theta.npy  each column's angle (radians);
          w<NNN>.json       grid, lengths, z shift, validity, measure by band, check, time and memory;
          surfaces/w<NNN>/  the surface points as tifxyz (the pin's tifxyz.save_tifxyz: x, y, z.tif, level-2 voxels,
                            -1 where not valid), for --windings and --line windings;
          lines.npz, picks.json (--line), every.json (--every).

    experiments/annotation_free/score/render332.sh names every input from VILLA, WINDCON and TEAM_DIR:
    render332.sh <checkpoint> <label> <out dir> [<z begin> <z end>]   (threshold, then render: lines 001006 and 001041,
                                                                       two windings beyond each, every 8th winding)
A path option of render left out (--lines, --team-work, --spiral-root) falls back to a folder of the author's machine
(compare_with_reference.P), and the script says so on stderr.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # never the GPU
os.environ.setdefault("MKL_CBWR", "COMPATIBLE")

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import OrderedDict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_with_reference import DATA, P, RADIUS_BANDS, Team, author_default, axis_yx, load_fit  # noqa: E402

VOXEL_UM = 9.596  # level 2
CM2_PER_VOXEL2 = (VOXEL_UM * 1e-4) ** 2
OPEN_DATA = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0332"
SCAN = f"{OPEN_DATA}/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/2"
PREDICTION = (f"{OPEN_DATA}/representations/predictions/surfaces/"
              "20251211183505-surface-20260413222639-surface-m7-L2-th0.2.zarr/0")
LAYERS = (-2.0, -1.0, 0.0, 1.0, 2.0)  # voxels along the normal
MIDDLE = LAYERS.index(0.0)
OUTSIDE_MASK, OUTSIDE_FIT, BEYOND_BOUND, NOT_FINITE = 1, 2, 4, 8
VALID = 255
TILE_ROWS, TILE_COLS = 256, 128
MAX_BOX = 1 << 27  # voxels of one box read round a tile's points (128 MB of uint8), else the tile is split
PREPASS_ANGLES = 4096
CHECK_STEP = 16
TWO_PI = 2 * np.pi


def band_name(lo: int, hi: int | None) -> str:
    return f"{lo}-{hi if hi else 'end'}"


def rss_mb() -> float:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KiB on Linux


def quantiles(x: np.ndarray) -> dict:
    if len(x) == 0:
        return dict(n=0)
    q = np.percentile(x, [1, 5, 50, 95, 99])
    return dict(n=int(len(x)), p1=float(q[0]), p5=float(q[1]), median=float(q[2]), p95=float(q[3]), p99=float(q[4]),
                min=float(x.min()), max=float(x.max()))


# ------------------------------------------------------------------------------------------------------------ volume

class Volume:
    """One zarr level read through windcon's chunk cache, whole chunks kept decoded in a small LRU so that
    neighbouring tiles of a surface do not decode a chunk twice."""

    def __init__(self, url: str, cache_dir: Path | None, keep: int):
        from windcon.zarr_io import ZarrArray

        self.za = ZarrArray(url, cache_dir=cache_dir, workers=4) if cache_dir else ZarrArray(url, workers=4)
        self.shape = np.array(self.za.shape, np.int64)
        self.chunks = np.array(self.za.chunks, np.int64)
        self.keep, self.lru = keep, OrderedDict()

    def chunk(self, idx: tuple[int, ...]) -> np.ndarray:
        a = self.lru.get(idx)
        if a is not None:
            self.lru.move_to_end(idx)
            return a
        lo = np.array(idx) * self.chunks
        a = self.za.read(tuple((int(l0), int(l0 + c)) for l0, c in zip(lo, self.chunks, strict=True)))
        self.lru[idx] = a
        if len(self.lru) > self.keep:
            self.lru.popitem(last=False)
        return a

    def read(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """The half-open box [lo, hi) (z, y, x); outside the array reads as its fill value."""
        out = np.full(tuple(hi - lo), self.za.fill_value, self.za.dtype)
        clo, chi = np.maximum(lo, 0), np.minimum(hi, self.shape)
        if np.any(chi <= clo):
            return out
        ranges = [range(int(a // c), int((b - 1) // c) + 1) for a, b, c in zip(clo, chi, self.chunks, strict=True)]
        for idx in itertools.product(*ranges):
            c0 = np.array(idx) * self.chunks
            s0, s1 = np.maximum(c0, clo), np.minimum(c0 + self.chunks, chi)
            out[tuple(slice(a, b) for a, b in zip(s0 - lo, s1 - lo, strict=True))] = \
                self.chunk(idx)[tuple(slice(a, b) for a, b in zip(s0 - c0, s1 - c0, strict=True))]
        return out

    def nearest(self, pts: np.ndarray) -> np.ndarray:
        """The value of the nearest voxel at scattered points (M, 3), grouped by chunk; fill outside."""
        idx = np.rint(pts).astype(np.int64)
        out = np.full(len(pts), self.za.fill_value, self.za.dtype)
        inb = np.flatnonzero(np.all((idx >= 0) & (idx < self.shape), axis=1))
        ci = idx[inb] // self.chunks
        key = (ci[:, 0] * 4096 + ci[:, 1]) * 4096 + ci[:, 2]
        order = np.argsort(key, kind="stable")
        _, starts = np.unique(key[order], return_index=True)
        for s, e in zip(starts, np.append(starts[1:], len(order)), strict=True):
            sel = inb[order[s:e]]
            c = ci[order[s]]
            local = idx[sel] - c * self.chunks
            out[sel] = self.chunk(tuple(int(v) for v in c))[local[:, 0], local[:, 1], local[:, 2]]
        return out


def otsu(hist: np.ndarray) -> int:
    """Otsu's threshold t of an integer histogram (classes <= t and > t)."""
    v = np.arange(len(hist), dtype=np.float64)
    h = hist.astype(np.float64)
    w0 = np.cumsum(h)
    w1 = h.sum() - w0
    s0 = np.cumsum(h * v)
    m0 = s0 / np.maximum(w0, 1)
    m1 = (s0[-1] - s0) / np.maximum(w1, 1)
    return int(np.argmax(w0 * w1 * (m0 - m1) ** 2))


def cmd_threshold(a) -> None:
    t0 = time.time()
    scan = Volume(SCAN, a.cache_dir, keep=0)
    zs = np.arange(a.z_window[0] + 12, a.z_window[1], 25)
    hist = np.zeros(256, np.int64)
    for z in zs:
        s = scan.za.read(((int(z), int(z) + 1), (0, int(scan.shape[1])), (0, int(scan.shape[2]))))[0]
        hist += np.bincount(s.ravel(), minlength=256)
    inside = hist.copy()
    inside[0] = 0  # the masked scan is zero outside the scroll
    t = otsu(inside)
    cum = np.cumsum(inside) / inside.sum()
    pct = {str(p): int(np.searchsorted(cum, p / 100)) for p in (1, 5, 25, 50, 75, 95, 99, 99.5)}
    out = dict(source=SCAN, slices=[int(z) for z in zs], voxels_inside=int(inside.sum()), zeros=int(hist[0]),
               otsu=t, threshold=t + 0.5, share_above=float(inside[t + 1:].sum() / inside.sum()),
               dark_mode=int(np.argmax(inside[: t + 1])), bright_mode=int(t + 1 + np.argmax(inside[t + 1:])),
               percentiles=pct, window=[pct["1"], pct["99.5"]], histogram=inside.tolist(),
               wall_seconds=round(time.time() - t0, 1))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "threshold.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(zs)} slices, {out['voxels_inside']:,} voxels inside the scroll: Otsu t = {t} (papyrus: value > "
          f"{t + 0.5}), {out['share_above']:.3f} of the voxels above; modes {out['dark_mode']} / {out['bright_mode']}; "
          f"percentiles {pct}", flush=True)


# ------------------------------------------------------------------------------------------------------------- lines

def read_lines(fit, lines_path: Path, seqs: list[str], step: int) -> dict[str, dict]:
    """Each line's points (every `step`-th, level-2 z, y, x) as the fit reads them: spiral z, angle theta, winding
    number q, and the turn (how often the line has crossed the fit's angle-zero cut since its first point)."""
    torch, ss = fit.team.torch, fit.team.sample_spiral
    lines = dict(fit.team.S.load_lines(str(lines_path), step))
    out = {}
    for seq in seqs:
        key = next(k for k in lines if str(k).endswith(seq))
        zyx = np.asarray(lines[key], np.float32)
        sp = fit.spiral(zyx)
        with torch.inference_mode():
            theta, _, shifted = ss.get_theta_and_radii(sp[:, 1:], fit.dr_t)
            q = (shifted / fit.dr_t).numpy()
        theta = theta.numpy()
        unwrapped = np.unwrap(theta.astype(np.float64))
        turn = np.rint((unwrapped - theta) / TWO_PI).astype(np.int32)
        scored = (zyx[:, 0] >= fit.z_begin + 2) & (zyx[:, 0] < fit.z_end - 2)
        out[seq] = dict(zyx=zyx, spiral_z=sp[:, 0].numpy(), theta=theta, q=q, turn=turn, scored=scored,
                        median_q=float(np.median(q[scored])), winding=int(np.round(np.median(q[scored]))))
    return out


# ----------------------------------------------------------------------------------------------------------- surface

def surface_grid(fit, w: int, rows: np.ndarray, theta: np.ndarray, block: int = 64) -> np.ndarray:
    pts = np.empty((len(rows), len(theta), 3), np.float32)
    for i in range(0, len(rows), block):
        pts[i:i + block] = fit.surface(np.float64(w), rows[i:i + block, None].astype(np.float64), theta[None, :])
    return pts


def prepass(fit, w: int, rows: np.ndarray, step: int, scan: Volume, zlo: float, zhi: float) -> dict:
    """PREPASS_ANGLES angles x 9 rows of the fit's z. The turn's length in scan voxels as a function of the angle,
    averaged over the rows, places the columns: n = its total / step, rounded, and column j at the angle where the
    length reaches (j + 1/2) / n of the total (the scroll is oval and the flow uneven, so equal angles would give
    columns of 0.4-3 voxels). Also whether any pre-pass point lies in the scroll and the window."""
    th = np.linspace(0.0, TWO_PI, PREPASS_ANGLES + 1)
    zz = np.linspace(rows[0], rows[-1], 9)
    pts = fit.surface(np.float64(w), zz[:, None], th[None, :])
    seg = np.linalg.norm(np.diff(pts, axis=1).astype(np.float64), axis=-1)
    length = np.concatenate([np.zeros(1), np.cumsum(seg, axis=1).mean(0)])
    n = max(8, int(np.round(length[-1] / step)))
    theta = np.interp((np.arange(n) + 0.5) * (length[-1] / n), length, th)
    inside = (scan.nearest(pts.reshape(-1, 3)) > 0).reshape(pts.shape[:2])
    inz = (pts[..., 0] >= zlo) & (pts[..., 0] < zhi)
    return dict(theta=theta, lengths=[float(v) for v in seg.sum(1)], share_in=float(np.mean(inside & inz)))


def sample_points(layers: np.ndarray, scan: Volume, pred: Volume) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """At layer points (K, M, 3): the scan, trilinear (K, M); the scan's nearest voxel (K, M); whether the prediction
    is set at the nearest voxel (K, M). One box is read round the points, split in two while larger than MAX_BOX."""
    K, M = layers.shape[:2]
    flat = layers.reshape(-1, 3)
    lo = np.floor(flat.min(0)).astype(np.int64) - 1
    hi = np.floor(flat.max(0)).astype(np.int64) + 3
    if np.prod(hi - lo) > MAX_BOX and M > 1:
        parts = [sample_points(layers[:, :M // 2], scan, pred), sample_points(layers[:, M // 2:], scan, pred)]
        return tuple(np.concatenate([p[i] for p in parts], axis=1) for i in range(3))
    local = flat - lo
    block = scan.read(lo, hi)
    v = ndimage.map_coordinates(block, local.T, order=1, mode="nearest", output=np.float32, prefilter=False)
    idx = np.clip(np.rint(local).astype(np.int64), 0, np.array(block.shape) - 1)
    near = block[idx[:, 0], idx[:, 1], idx[:, 2]]
    hit = pred.read(lo, hi)[idx[:, 0], idx[:, 1], idx[:, 2]] > 0
    return v.reshape(K, M), near.reshape(K, M), hit.reshape(K, M)


def sample_tiles(pts: np.ndarray, nrm: np.ndarray, scan: Volume, pred: Volume):
    """Per pixel: the composite (mean over LAYERS, trilinear), the trilinear value at the surface, the nearest scan
    voxel at the surface, and whether the prediction is set at the nearest voxel of any layer. Tiles of
    TILE_ROWS x TILE_COLS pixels; points outside the volume (or not finite) read as its fill value, 0."""
    R, C, _ = pts.shape
    comp = np.zeros((R, C), np.float32)
    mid = np.zeros((R, C), np.float32)
    near = np.zeros((R, C), np.uint8)
    hit = np.zeros((R, C), bool)
    offs = np.array(LAYERS, np.float32)[:, None, None]
    box_lo, box_hi = np.full(3, -2.0, np.float32), (scan.shape + 1).astype(np.float32)
    for c in range(0, C, TILE_COLS):
        for r in range(0, R, TILE_ROWS):
            p = pts[r:r + TILE_ROWS, c:c + TILE_COLS]
            h, w = p.shape[:2]
            layers = p.reshape(1, -1, 3) + offs * nrm[r:r + TILE_ROWS, c:c + TILE_COLS].reshape(1, -1, 3)
            layers = np.clip(np.nan_to_num(layers, nan=-2.0), box_lo, box_hi)
            v, nn, ht = sample_points(layers, scan, pred)
            comp[r:r + h, c:c + w] = v.mean(0).reshape(h, w)
            mid[r:r + h, c:c + w] = v[MIDDLE].reshape(h, w)
            near[r:r + h, c:c + w] = nn[MIDDLE].reshape(h, w)
            hit[r:r + h, c:c + w] = ht.any(0).reshape(h, w)
    return comp, mid, near, hit


def measure(valid: np.ndarray, area: np.ndarray, radius: np.ndarray, mid: np.ndarray, hit: np.ndarray,
            threshold: float | None) -> dict:
    out = {}
    for lo, hi in ((0, None), *RADIUS_BANDS):
        name = "all" if (lo, hi) == (0, None) else band_name(lo, hi)
        m = valid & (radius >= lo) & (radius < (hi or np.inf))
        wa = area[m].astype(np.float64)
        total = float(wa.sum())
        hist = np.bincount(np.clip(mid[m], 0, 255).astype(np.int64), weights=wa, minlength=256)
        row = dict(pixels=int(m.sum()), area_cm2=total * CM2_PER_VOXEL2,
                   b_prediction=float(wa[hit[m]].sum() / total) if total else None,
                   value_histogram_voxel2=[round(float(x), 3) for x in hist])
        if threshold is not None:
            bright = mid[m] > threshold
            row["a_scan"] = float(wa[bright].sum() / total) if total else None
            row["a_and_b"] = float(wa[bright & hit[m]].sum() / total) if total else None
        out[name] = row
    return out


def render_winding(fit, w: int, a, scan: Volume, pred: Volume, threshold: float | None, umbilicus: Path,
                   out_dir: Path, purposes: list[str], with_points: bool, step: int) -> dict | None:
    """One winding on a grid of `step` voxels (1: the render; measure-only windings may use a coarser step, and are
    skipped when no pre-pass point lies in the scroll and the window)."""
    t0, c0, rss0 = time.time(), time.process_time(), rss_mb()
    rows = np.arange(a.z_window[0] - a.z_margin, a.z_window[1] + a.z_margin, step, dtype=np.float64)
    zlo, zhi = max(a.z_window[0], fit.z_begin), min(a.z_window[1], fit.z_end)
    pre = prepass(fit, w, rows, step, scan, zlo, zhi)
    if not with_points and pre["share_in"] == 0:
        print(f"{fit.label} w{w:03d}: no pre-pass point inside the scroll and the window, skipped", flush=True)
        return None
    theta = pre["theta"]
    pts = surface_grid(fit, w, rows, theta)
    t_surface = time.time() - t0
    dj, di = np.gradient(pts, axis=1), np.gradient(pts, axis=0)
    nrm = np.cross(dj, di)
    area = np.linalg.norm(nrm, axis=-1)
    nrm /= np.maximum(area, 1e-12)[..., None]
    per_column, per_row = np.linalg.norm(dj, axis=-1), np.linalg.norm(di, axis=-1)
    del dj, di
    t1 = time.time()
    comp, mid, near, hit = sample_tiles(pts, nrm, scan, pred)
    del nrm
    t_sample = time.time() - t1
    finite = np.isfinite(pts).all(-1)
    radius = np.full(finite.shape, np.inf, np.float32)
    for i in range(0, len(rows), 64):
        p, f = pts[i:i + 64], finite[i:i + 64]
        axis = axis_yx(umbilicus, np.where(f, p[..., 0], 0.0).ravel()).reshape(*f.shape, 2)
        radius[i:i + 64] = np.where(f, np.linalg.norm(p[..., 1:] - axis, axis=-1), np.inf)
    code = np.zeros(finite.shape, np.uint8)
    code[near == 0] |= OUTSIDE_MASK
    code[~((pts[..., 0] >= zlo) & (pts[..., 0] < zhi))] |= OUTSIDE_FIT
    code[~(radius < fit.radius_bound)] |= BEYOND_BOUND
    code[~finite] |= NOT_FINITE
    valid = code == 0
    # the forward map on every CHECK_STEP-th row and column of the valid grid
    sub = (slice(None, None, CHECK_STEP), slice(None, None, CHECK_STEP))
    ok = valid[sub]
    q2, th2 = fit.winding(np.ascontiguousarray(pts[sub][ok]))
    d_theta = np.mod(th2.astype(np.float64) - np.broadcast_to(theta[sub[1]], ok.shape)[ok] + np.pi, TWO_PI) - np.pi
    check = dict(points=int(ok.sum()), winding_error=quantiles(np.abs(q2.astype(np.float64) - w)),
                 angle_error_rad=quantiles(np.abs(d_theta)))
    stem = f"w{w:03d}"
    img = np.where(valid, np.rint(comp * 256), 0).astype(np.uint16)
    Image.fromarray(img).save(out_dir / f"{stem}.png")
    Image.fromarray(np.where(valid, VALID, code).astype(np.uint8)).save(out_dir / f"{stem}_valid.png")
    np.save(out_dir / f"{stem}_theta.npy", theta)
    files = [f"{stem}.png", f"{stem}_valid.png", f"{stem}_theta.npy"]
    if with_points:
        import tifxyz  # the pin's writer (spiral-fitting is on sys.path once Team has imported the scorer)

        assert Path(tifxyz.__file__).resolve().parent == Path(a.spiral_root).resolve(), tifxyz.__file__
        tifxyz.save_tifxyz(np.where(valid[..., None], pts, np.float32(-1)), str(out_dir / "surfaces"), stem, 1,
                           VOXEL_UM, "render_windings.py")
        files.append(f"surfaces/{stem}")
    shift = pts[..., 0][valid] - np.broadcast_to(rows[:, None], valid.shape)[valid]
    res = dict(fit=fit.info, winding=w, purposes=purposes, z_window=list(a.z_window), fit_z=[zlo, zhi],
               grid=dict(step_voxels=step, rows=int(len(rows)), first_row_z=float(rows[0]), columns=int(len(theta)),
                         theta_of_column=f"{stem}_theta.npy (radians, at equal steps of the turn's length)",
                         prepass_turn_lengths=pre["lengths"], prepass_share_inside=pre["share_in"]),
               voxels_per_column=quantiles(per_column[valid]), voxels_per_row=quantiles(per_row[valid]),
               scan_z_minus_row_z=quantiles(shift), radius=quantiles(radius[valid]),
               valid=dict(pixels=int(valid.sum()), of=int(valid.size), outside_mask=int((code & OUTSIDE_MASK > 0).sum()),
                          outside_fit=int((code & OUTSIDE_FIT > 0).sum()),
                          beyond_bound=int((code & BEYOND_BOUND > 0).sum()), not_finite=int((~finite).sum())),
               layers=list(LAYERS), threshold=threshold,
               measure=measure(valid, area, radius, mid, hit, threshold), check=check, files=files)
    res["time"] = dict(surface_s=round(t_surface, 1), sample_s=round(t_sample, 1), total_s=round(time.time() - t0, 1),
                       cpu_s=round(time.process_time() - c0, 1))
    res["memory"] = dict(rss_before_mb=round(rss0), rss_after_mb=round(rss_mb()), process_peak_mb=round(peak_rss_mb()))
    (out_dir / f"{stem}.json").write_text(json.dumps(res, indent=1) + "\n")
    m = res["measure"]["all"]
    print(f"{fit.label} {stem}: {len(rows)} x {len(theta)} px, valid {res['valid']['pixels'] / valid.size:.3f}, "
          f"{m['area_cm2']:.2f} cm2, (a) {m.get('a_scan')} (b) {m['b_prediction']}; median column "
          f"{res['voxels_per_column'].get('median', float('nan')):.3f} voxels; check max |dq| "
          f"{check['winding_error'].get('max', float('nan')):.4f}; {res['time']}; {res['memory']}", flush=True)
    return res


def cmd_render(a) -> None:
    label, ckpt = a.fit
    team = Team(a.team_work, a.spiral_root, a.threads)
    fit = load_fit(team, Path(ckpt), label)
    out_dir = a.out_dir / label
    out_dir.mkdir(parents=True, exist_ok=True)
    threshold = None
    if a.threshold_json.exists():
        threshold = float(json.loads(a.threshold_json.read_text())["threshold"])
    else:
        print(f"no {a.threshold_json}: measure (a) left out", flush=True)
    purposes: dict[int, list[str]] = {}
    with_points: set[int] = set()
    for w in a.windings or []:
        purposes.setdefault(w, []).append("given")
        with_points.add(w)
    if a.line:
        lines = read_lines(fit, a.lines, a.line, a.step)
        np.savez(out_dir / "lines.npz", **{f"{seq}__{k}": v for seq, d in lines.items() for k, v in d.items()
                                           if isinstance(v, np.ndarray)})
        picks = {}
        for seq, d in lines.items():
            ws = [d["winding"] + k for k in range(a.outward + 1)]
            picks[seq] = dict(median_q=d["median_q"], windings=ws, points=int(d["scored"].sum()))
            for k, w in enumerate(ws):
                purposes.setdefault(w, []).append(f"line {seq}" + (f" +{k}" if k else " (median q, rounded)"))
                with_points.add(w)
            print(f"{label} line {seq}: median q {d['median_q']:.3f} -> windings {ws}", flush=True)
        (out_dir / "picks.json").write_text(json.dumps(dict(fit=fit.info, rule="round(median q over the line's points"
                                                            " in [z_begin + 2, z_end - 2)) and the next --outward",
                                                            step=a.step, picks=picks), indent=1) + "\n")
    every = []
    if a.every:
        every = list(range(a.every, fit.num_windings - 1, a.every))
        for w in every:
            purposes.setdefault(w, []).append(f"every {a.every}th")
    scan = Volume(SCAN, a.cache_dir, keep=96)
    pred = Volume(PREDICTION, a.cache_dir, keep=40)
    print(f"{label}: {fit.num_windings} windings, dr {fit.dr:.3f}, z {fit.z_begin}-{fit.z_end}; rendering "
          f"{sorted(purposes)}; rss {rss_mb():.0f} MB", flush=True)
    done, skipped = [], []
    for w in sorted(purposes, key=lambda x: (x not in with_points, x)):
        res = render_winding(fit, w, a, scan, pred, threshold, team.umbilicus, out_dir, purposes[w], w in with_points,
                             1 if w in with_points else a.every_step)
        (done if res is not None else skipped).append(w)
    if a.every:
        (out_dir / "every.json").write_text(json.dumps(dict(fit=fit.info, every=a.every, windings=every,
                                                            measured=[w for w in every if w in done],
                                                            skipped_outside=skipped), indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("threshold", "render"):
        s = sub.add_parser(name)
        s.add_argument("--out-dir", type=Path, required=True)
        s.add_argument("--z-window", type=int, nargs=2, default=[2500, 3500], metavar=("Z0", "Z1"),
                       help="scan z window (level-2 slices)")
        s.add_argument("--cache-dir", type=Path, help="chunk cache (default: windcon's, windcon/data/cache)")
        if name == "render":
            s.add_argument("--fit", nargs=2, required=True, metavar=("LABEL", "CHECKPOINT"))
            s.add_argument("--windings", type=int, nargs="+", help="whole windings to render with their points")
            s.add_argument("--line", action="append", help="slice line (sequence number) whose winding to render")
            s.add_argument("--outward", type=int, default=2, help="windings beyond each --line's")
            s.add_argument("--every", type=int, help="also every Nth winding, measure only")
            s.add_argument("--every-step", type=int, default=2,
                           help="grid step (voxels along the sheet and slices of z) of the --every windings")
            s.add_argument("--z-margin", type=int, default=64, help="rows of the fit's z beyond the window")
            s.add_argument("--threshold-json", type=Path, help="default: <out-dir>/threshold.json")
            s.add_argument("--lines", type=Path, help="the team's slice_lines/PHerc0332_vcslices.volpkg.json")
            s.add_argument("--step", type=int, default=8, help="every Nth point of a line (the team's scorer: 8)")
            s.add_argument("--team-work", type=Path, help="the team's scorer files and D/dataset/umbilicus.json")
            s.add_argument("--spiral-root", type=Path, help="villa's spiral-fitting at 5a4388f")
            s.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "4")))
    a = ap.parse_args()
    if a.cmd == "threshold":
        cmd_threshold(a)
    else:
        for option, default in (("lines", DATA / "slice_lines/PHerc0332_vcslices.volpkg.json"),
                                ("team_work", P / "arms4/team"), ("spiral_root", P / "villa/spiral-fitting")):
            if getattr(a, option) is None:
                setattr(a, option, author_default("--" + option.replace("_", "-"), default))
        a.threshold_json = a.threshold_json or a.out_dir / "threshold.json"
        cmd_render(a)


if __name__ == "__main__":
    main()
