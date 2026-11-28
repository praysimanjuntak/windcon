#!/usr/bin/env python3
"""How many windings does a scroll have per voxel of radius, by radius, angle and height?

A winding-inference store (build_store.py) holds rays across the sheets: the positions where the
winding model's phase passes whole numbers, with their levels. Two neighbouring crossings of a ray
are one winding apart (their level difference) and some voxels apart in distance from the
umbilicus. In each bin of radius, angle and height this script sums both over the ray pieces whose
midpoint lies in the bin and divides: windings per voxel of radius. A ratio of sums, because a
missed crossing then takes one winding out of the bin's sum and a doubled crossing adds one, each
1/n of the bin; a mean of per-piece ratios would weigh a doubled crossing, a piece a few voxels
long, like dozens of good pieces. (See store_pieces for how a ray's windings become windings per
voxel of radius.)

Two other sources give pieces of the same kind, so every source yields the same profile file:
  --source lasagna  the Lasagna gradient-magnitude volume (windings per voxel, as fit_spiral.py's
                    grad_mag spacing loss decodes it) sampled along radial lines from the umbilicus;
                    a sample's windings are density x step (the team's line integral), or with
                    --projection normal density x step x |n . r| with n the Lasagna normal there;
  --source surface  the binarized surface prediction (e.g. m7) on slices: along radial lines from
                    the umbilicus, one winding between the centres of neighbouring predicted sheets
                    (villa PR #2603's estimate_winding_pitch.py, kept per radius, angle and height).

The frame is the fit's: radius and angle about the umbilicus smoothed along z as fit_spiral.py
smooths it (Gaussian of 75 slices over the fit's z-range), the angle that of the spiral (x mirrored
for an ACW scroll), so that profile_start.py can put the profile into a start spiral unchanged.

The sums are smoothed across angle and height (and a little across radius) before they are
divided, and each bin is shrunk towards its ring's value over all angles and heights by a prior of
--prior voxels, so a bin with few pieces takes its neighbours' value; a ring without pieces (inside
the first rays, or beyond the scroll) takes the nominal spacing, as do the bins of a sector and
height band that lie beyond the outermost piece of that sector and band.

    run.sh count_profile.py --store <store> --umbilicus <umbilicus.json> --z-range 2500 3500 --sense ACW \\
        --out <prefix> [--anchors <records.json> ...] [--checkpoint <run>/checkpoint_fitted.ckpt ...]
    run.sh count_profile.py --source lasagna --dataset <root> ...      (spiral-scroll.json's Lasagna paths)
    run.sh count_profile.py --source surface --surface <zarr array URL or path, fit voxels> ...

Writes <prefix>.npz (the profile profile_start.py reads), <prefix>.json (the report) and, with
--anchors, <prefix>_anchors.npz: the same estimator on pairs of anchors, the anchors' own profile.
Prints the density by ring, the cumulative winding index by radius per sector, a recommended scalar
model_initial_dr_per_winding, the outer winding index per sector, and for every --checkpoint the
fit's windings per store winding (store) or per predicted sheet (surface) by ring.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TWO_PI = 2 * np.pi


class Frame:
    """fit_spiral.py's frame: the umbilicus of umbilicus.json, smoothed over the fit's z-range."""

    def __init__(self, umbilicus: Path, z_range: tuple[int, int], sense: str):
        from scipy.interpolate import interp1d
        from scipy.ndimage import gaussian_filter1d

        # umbilicus.json_umbilicus_z_to_yx, sampled at every slice of the fit's z-range, then
        # transforms.UmbilicusTransform's smoothing
        points = sorted(json.loads(Path(umbilicus).read_text())["control_points"], key=lambda p: p["z"])
        zs = np.array([p["z"] for p in points], dtype=np.float32)
        yxs = np.array([(p["y"], p["x"]) for p in points], dtype=np.float32)
        self.z = np.arange(*z_range).astype(np.float64)
        raw = interp1d(zs, yxs, axis=0, fill_value="extrapolate")(self.z).astype(np.float32)
        self.yx = gaussian_filter1d(raw, sigma=75.0, axis=0, mode="nearest").astype(np.float64)
        self.z_range = tuple(int(v) for v in z_range)
        if sense not in ("CW", "ACW"):
            raise ValueError(f"sense must be CW or ACW, not {sense!r}")
        self.sense = sense

    def centre(self, z: np.ndarray) -> np.ndarray:
        """Umbilicus (y, x) at heights z: linear between slices, the end segments extended (geom_utils.interp1d)."""
        index = np.clip(np.searchsorted(self.z, z) - 1, 0, len(self.z) - 2)
        t = (z - self.z[index]) / (self.z[index + 1] - self.z[index])
        return self.yx[index] + t[:, None] * (self.yx[index + 1] - self.yx[index])

    def polar(self, zyx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Distance from the umbilicus and the spiral's angle in [0, 2 pi) (sample_spiral.get_theta) of points (z, y, x)."""
        centre = self.centre(zyx[:, 0])
        y, x = zyx[:, 1] - centre[:, 0], zyx[:, 2] - centre[:, 1]
        if self.sense == "ACW":
            x = -x  # SpiralAndTransform mirrors x between the spiral and the scan for an ACW scroll
        return np.hypot(y, x), np.arctan2(y, x) % TWO_PI

    def outward(self, zyx: np.ndarray) -> np.ndarray:
        """Unit vectors (z, y, x) away from the umbilicus in the slice plane."""
        centre = self.centre(zyx[:, 0])
        out = np.zeros_like(zyx)
        out[:, 1:] = zyx[:, 1:] - centre
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)

    def inside(self, z: np.ndarray) -> np.ndarray:
        return (z >= self.z_range[0]) & (z < self.z_range[1])


def store_pieces(store: Path, frame: Frame, min_cos: float, r_min: float, projection: str = "normal",
                 dataset: Path | None = None) -> dict[str, np.ndarray]:
    """The pieces between neighbouring crossings of every ray: windings, voxels of radius outward, midpoint.

    A ray is used if it runs within acos(min_cos) of the outward direction at its middle; a piece
    if both its crossings lie in the fit's z-range and its midpoint at least r_min from the axis.

    projection "radial" takes a piece's voxels of radius as the difference of its ends' distances
    from the axis. That is the radial gap only where the sheets face the axis: a ray that runs
    along a sheet normal at angle a to the outward direction crosses sheets g_n apart along the
    ray, so its ends differ by g_n cos a in radius, while a radial line meets the same sheets
    g_n / cos a apart; the ratio overstates the density by 1 / cos^2 a. projection "normal" (the
    default) takes the rays for the sheet normals they were cast along (build_store.py casts them
    along the seed fit's normals): windings per voxel along the ray (the density across the
    sheets) times cos a (the outward component of that gradient), i.e. windings x cos a summed
    over voxels along the ray summed.
    """
    from build_store import load_store

    rays, _ = load_store(store)
    counts = rays["crossing_counts"].astype(np.int64)
    ray = np.repeat(np.arange(len(counts)), counts)
    zyx = rays["ray_origin_zyx"][ray].astype(np.float64) + rays["crossing_t"].astype(np.float64)[:, None] * rays[
        "ray_step_zyx"
    ][ray].astype(np.float64)
    level = rays["crossing_level"].astype(np.int64)
    radius, theta = frame.polar(zyx)
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])
    last = first + counts - 1
    middle = 0.5 * (zyx[first] + zyx[last])
    direction = rays["ray_step_zyx"].astype(np.float64)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    cosine = np.abs((direction * frame.outward(middle)).sum(1))
    a = np.flatnonzero((ray[1:] == ray[:-1]) & frame.inside(zyx[1:, 0]) & frame.inside(zyx[:-1, 0]))
    a = a[cosine[ray[a]] >= min_cos]
    b = a + 1
    dl, dr = level[b] - level[a], radius[b] - radius[a]
    # +1 for a ray whose levels grow outward, -1 inward
    orientation = np.sign(np.bincount(ray[a], weights=dl * dr, minlength=len(counts)))[ray[a]]
    mid = 0.5 * (zyx[a] + zyx[b])
    mid_r, mid_theta = frame.polar(mid)
    keep = (orientation != 0) & (mid_r >= r_min)
    a, b, dl, dr, orientation, mid = a[keep], b[keep], dl[keep], dr[keep], orientation[keep], mid[keep]
    if projection == "radial":
        windings, radial = np.abs(dl).astype(np.float64), orientation * np.sign(dl) * dr
    elif projection in ("normal", "lasagna"):
        along = np.linalg.norm(zyx[b] - zyx[a], axis=1)
        d = direction[ray[a]]
        e = frame.outward(mid)
        de = np.abs((d * e).sum(1))
        windings, radial = np.abs(dl) * de, along
        if projection == "lasagna":
            # the sheet normal n from the Lasagna nx, ny volumes instead of the ray direction d: a ray meets the sheets
            # g_n / |d.n| apart, and a radial line g_n / |n.e| apart, so a piece's radial windings are dl |n.e| / |d.n|
            # (|d.n| floored at 0.5); where Lasagna has no normal the ray stays the normal
            volumes, z0, scale = lasagna_volumes(dataset, frame, ("nx", "ny"))
            index = np.rint(mid / scale).astype(np.int64)
            index[:, 0] -= z0
            shape = np.array(volumes["nx"].shape)
            inside = np.all((index >= 0) & (index < shape), axis=1)
            index = np.where(inside[:, None], index, 0)
            nx_u8 = volumes["nx"][index[:, 0], index[:, 1], index[:, 2]]
            ny_u8 = volumes["ny"][index[:, 0], index[:, 1], index[:, 2]]
            valid = inside & ((nx_u8 != 0) | (ny_u8 != 0))
            nx, ny = (nx_u8 - 128.0) / 127.0, (ny_u8 - 128.0) / 127.0
            n = np.stack([np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, None)), ny, nx], 1)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            ne, dn = np.abs((n * e).sum(1)), np.maximum(np.abs((d * n).sum(1)), 0.5)
            windings = np.where(valid, np.abs(dl) * ne / dn, windings)
    else:
        raise ValueError(f"projection must be radial, normal or lasagna, not {projection!r}")
    return {
        "windings": windings,
        "radial": radial,
        "r": mid_r[keep],
        "theta": mid_theta[keep],
        "z": 0.5 * (zyx[a, 0] + zyx[b, 0]),
        "zyx_a": zyx[a],
        "zyx_b": zyx[b],
        "sign": (orientation * np.sign(dl)).astype(np.float64),  # +1 where b is the outer end of the piece
        "levels": np.abs(dl).astype(np.float64),  # the store's windings between the piece's ends
        "rays_used": np.int64(len(np.unique(ray[a]))),
        "rays": np.int64(len(counts)),
        "crossing_r": radius[frame.inside(zyx[:, 0])],
        "crossing_theta": theta[frame.inside(zyx[:, 0])],
        "crossing_z": zyx[frame.inside(zyx[:, 0]), 0],
    }


def anchor_pieces(paths: list[Path], frame: Frame, max_angle: float, max_dz: float, max_dr: float, r_min: float):
    """Pairs of anchors on different sheets at nearly the same angle and height: the anchors' own pieces.

    An anchor's w_cont is its sheet's winding plus its angle in turns, i.e. the spiral's unrolled
    coordinate; between two anchors at one angle it grows by the windings between them. A pair
    longer than one ring spreads its windings and radius over the rings it spans (see bin_sums).
    """
    records = [record for path in paths for record in json.loads(Path(path).read_text())]
    xyz = np.array([record["p"] for record in records], dtype=np.float64)
    sheet = np.array([record["wind_a"] for record in records], dtype=np.float64)
    unrolled = np.array([record["w_cont"] for record in records], dtype=np.float64)
    zyx = np.ascontiguousarray(xyz[:, ::-1])
    keep = frame.inside(zyx[:, 0])
    zyx, sheet, unrolled = zyx[keep], sheet[keep], unrolled[keep]
    radius, theta = frame.polar(zyx)
    order = np.argsort(theta)
    zyx, sheet, unrolled, radius, theta = zyx[order], sheet[order], unrolled[order], radius[order], theta[order]
    first, second = [], []
    n = len(theta)
    for i in range(n):  # partners by angle, wrapping round
        for j in range(i + 1, i + n):
            k = j % n
            gap = (theta[k] - theta[i]) % TWO_PI
            if gap > max_angle:
                break
            first.append(i)
            second.append(k)
    i, j = np.array(first, dtype=np.int64), np.array(second, dtype=np.int64)
    dr = radius[j] - radius[i]
    m = (sheet[i] != sheet[j]) & (np.abs(zyx[i, 0] - zyx[j, 0]) <= max_dz) & (np.abs(dr) <= max_dr) & (np.abs(dr) >= 2)
    i, j, dr = i[m], j[m], dr[m]
    inner = np.where(dr > 0, i, j)
    outer = np.where(dr > 0, j, i)
    keep = 0.5 * (radius[inner] + radius[outer]) >= r_min
    inner, outer = inner[keep], outer[keep]
    mid_theta = np.arctan2(np.sin(theta[inner]) + np.sin(theta[outer]), np.cos(theta[inner]) + np.cos(theta[outer]))
    return {
        "windings": unrolled[outer] - unrolled[inner],
        "radial": radius[outer] - radius[inner],
        "r": 0.5 * (radius[inner] + radius[outer]),
        "r_inner": radius[inner],
        "r_outer": radius[outer],
        "theta": mid_theta % TWO_PI,
        "z": 0.5 * (zyx[inner, 0] + zyx[outer, 0]),
        "anchors": np.int64(n),
    }


def radial_lines(frame: Frame, z: float, angles: int, radii: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points (z, y, x) on `angles` lines from the umbilicus at height z, `radii` along each: (angles, radii, 3),
    and every point's distance from the axis and spiral angle."""
    centre = frame.centre(np.array([float(z)]))[0]
    phi = np.arange(angles) * TWO_PI / angles
    zyx = np.empty((angles, len(radii), 3))
    zyx[..., 0] = z
    zyx[..., 1] = centre[0] + radii[None] * np.sin(phi)[:, None]
    zyx[..., 2] = centre[1] + radii[None] * np.cos(phi)[:, None]
    r, theta = frame.polar(zyx.reshape(-1, 3))
    return zyx, r.reshape(angles, -1), theta.reshape(angles, -1)


def edge_samples(r: np.ndarray, theta: np.ndarray, z: float, valid: np.ndarray) -> tuple[np.ndarray, ...]:
    """The outermost valid point of every line (for the scroll's edge per sector and band)."""
    has = valid.any(1)
    last = valid.shape[1] - 1 - np.argmax(valid[:, ::-1], axis=1)
    rows = np.flatnonzero(has)
    return r[rows, last[rows]], theta[rows, last[rows]], np.full(len(rows), float(z))


def lasagna_volumes(dataset: Path, frame: Frame, names) -> tuple[dict, int, int]:
    """The Lasagna volumes `names` (grad_mag, nx, ny) of spiral-scroll.json over the fit's z-range: arrays, their first
    z in Lasagna voxels, and fit voxels per Lasagna voxel."""
    import sys

    import zarr
    from vesuvius.neural_tracing.winding_models import infer_winding_volume as villa

    sys.path.insert(0, villa._spiral_scripts_dir())
    from fit_session import conventional_input_paths, load_scroll_spec

    spec = load_scroll_spec(dataset)
    paths = conventional_input_paths(dataset, spec)
    scale = int(spec.lasagna_scale)
    z0 = max(int(np.floor(frame.z_range[0] / scale)) - 1, 0)
    z1 = int(np.ceil(frame.z_range[1] / scale)) + 2
    where = {"grad_mag": paths.gradient_magnitude, "nx": paths.normal_x, "ny": paths.normal_y}
    volumes = {name: np.asarray(zarr.open_array(f"{where[name]}/{spec.normal_zarr_group}", mode="r")[z0:z1]) for name in names}
    return volumes, z0, scale


def lasagna_pieces(dataset: Path, frame: Frame, projection: str, r_min: float, r_max: float, step: float,
                   angles: int, z_step: int) -> dict:
    """Radial-line samples of the Lasagna gradient magnitude: windings = density x step (x |n . r| for "normal").

    The density is fit_spiral.py's decode (losses.iter_lasagna_losses): grad_mag u8 x dense_grad_mag_factor /
    dense_grad_mag_encode_scale x lasagna_scale windings per fit voxel, read at the nearest Lasagna voxel, zero = no data.
    """
    volumes, z0, scale = lasagna_volumes(dataset, frame, ("grad_mag", "nx", "ny"))  # also puts villa's scripts on the path
    from config import Config

    defaults = Config().as_dict()
    decode = defaults["dense_grad_mag_factor"] / defaults["dense_grad_mag_encode_scale"] * scale
    shape = np.array(volumes["grad_mag"].shape)
    radii = np.arange(r_min, r_max, step)
    out = {key: [] for key in ("windings", "radial", "r", "theta", "z", "crossing_r", "crossing_theta", "crossing_z")}
    for z in np.arange(frame.z_range[0] + z_step / 2, frame.z_range[1], z_step):
        zyx, r, theta = radial_lines(frame, z, angles, radii)
        index = np.rint(zyx / scale).astype(np.int64)
        index[..., 0] -= z0
        inside = np.all((index >= 0) & (index < shape), axis=-1)
        index = np.where(inside[..., None], index, 0)
        g = volumes["grad_mag"][index[..., 0], index[..., 1], index[..., 2]].astype(np.float64)
        valid = inside & (g > 0)
        windings = g * decode * step
        if projection == "normal":
            nx = (volumes["nx"][index[..., 0], index[..., 1], index[..., 2]] - 128.0) / 127.0
            ny = (volumes["ny"][index[..., 0], index[..., 1], index[..., 2]] - 128.0) / 127.0
            nz = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, None))
            norm = np.sqrt(nx * nx + ny * ny + nz * nz)
            centre = frame.centre(np.array([float(z)]))[0]
            ey, ex = zyx[..., 1] - centre[0], zyx[..., 2] - centre[1]
            length = np.maximum(np.hypot(ey, ex), 1e-9)
            windings = windings * np.abs(ny * ey / length + nx * ex / length) / np.maximum(norm, 1e-9)
        elif projection != "radial":
            raise ValueError(f"projection must be radial or normal, not {projection!r}")
        out["windings"].append(windings[valid])
        out["radial"].append(np.full(int(valid.sum()), step))
        out["r"].append(r[valid])
        out["theta"].append(theta[valid])
        out["z"].append(np.full(int(valid.sum()), float(z)))
        for key, value in zip(("crossing_r", "crossing_theta", "crossing_z"), edge_samples(r, theta, z, valid)):
            out[key].append(value)
    pieces = {key: np.concatenate(value) for key, value in out.items()}
    pieces.update(rays_used=np.int64(len(pieces["crossing_r"])), rays=np.int64(angles * len(np.arange(
        frame.z_range[0] + z_step / 2, frame.z_range[1], z_step))))
    return pieces


def surface_pieces(source: str, frame: Frame, r_min: float, r_max: float, step: float, angles: int, z_step: int,
                   scale: float = 1.0) -> dict:
    """Pieces between the centres of neighbouring predicted sheets on radial lines, one winding each.

    source is a zarr array of the binarized surface prediction (URL: read through windcon's chunk cache), in
    voxels `scale` times coarser than the fit's. Slices every z_step of the fit's z-range; each chunk layer of the
    prediction is decoded once.
    """
    from windcon.zarr_io import ZarrArray

    array = ZarrArray(source, workers=8) if "://" in source else None
    if array is None:
        import zarr

        local = zarr.open_array(source, mode="r")
        read = lambda box: np.asarray(local[tuple(slice(a, b) for a, b in box)])  # noqa: E731
        chunks, shape = local.chunks, local.shape
    else:
        read, chunks, shape = array.read, array.chunks, array.shape
    radii = np.arange(r_min, r_max, step)
    heights = np.arange(frame.z_range[0] + z_step / 2, frame.z_range[1], z_step).astype(np.int64)
    out = {key: [] for key in ("windings", "radial", "r", "theta", "z", "crossing_r", "crossing_theta", "crossing_z",
                                "zyx_a", "zyx_b")}
    planes = np.rint(heights / scale).astype(np.int64)
    for layer in np.unique(planes // chunks[0]):
        members = heights[planes // chunks[0] == layer]
        z_lo, z_hi = int(planes[planes // chunks[0] == layer].min()), int(planes[planes // chunks[0] == layer].max()) + 1
        centre = frame.centre(members.astype(np.float64))
        y_lo = max(int((centre[:, 0].min() - r_max) / scale) - 2, 0)
        y_hi = min(int((centre[:, 0].max() + r_max) / scale) + 3, shape[1])
        x_lo = max(int((centre[:, 1].min() - r_max) / scale) - 2, 0)
        x_hi = min(int((centre[:, 1].max() + r_max) / scale) + 3, shape[2])
        block = read(((z_lo, z_hi), (y_lo, y_hi), (x_lo, x_hi))) > 0
        for z in members:
            plane = block[int(round(z / scale)) - z_lo]
            zyx, r, theta = radial_lines(frame, float(z), angles, radii)
            y = np.rint(zyx[..., 1] / scale).astype(np.int64) - y_lo
            x = np.rint(zyx[..., 2] / scale).astype(np.int64) - x_lo
            inside = (y >= 0) & (y < plane.shape[0]) & (x >= 0) & (x < plane.shape[1])
            line = np.zeros(y.shape, dtype=np.int8)
            line[inside] = plane[y[inside], x[inside]]
            edges = np.diff(np.concatenate([np.zeros((angles, 1), np.int8), line, np.zeros((angles, 1), np.int8)], 1), axis=1)
            for k in range(angles):
                begin, end = np.flatnonzero(edges[k] == 1), np.flatnonzero(edges[k] == -1)
                if len(begin) < 2:
                    continue
                centre_r = 0.5 * (radii[begin] + radii[end - 1])
                a, b = centre_r[:-1], centre_r[1:]
                mid = 0.5 * (a + b)
                index = np.clip(np.rint((mid - r_min) / step).astype(np.int64), 0, len(radii) - 1)
                out["windings"].append(np.ones(len(a)))
                out["radial"].append(b - a)
                out["r"].append(mid)
                out["theta"].append(theta[k, index])
                out["z"].append(np.full(len(a), float(z)))
                out["crossing_r"].append(centre_r[-1:])
                out["crossing_theta"].append(theta[k, np.clip(np.rint((centre_r[-1:] - r_min) / step).astype(np.int64),
                                                              0, len(radii) - 1)])
                out["crossing_z"].append(np.array([float(z)]))
                point = lambda radius, k=k: np.stack([np.full(len(radius), float(z)),  # noqa: E731
                                                      np.interp(radius, radii, zyx[k, :, 1]),
                                                      np.interp(radius, radii, zyx[k, :, 2])], 1)
                out["zyx_a"].append(point(a))
                out["zyx_b"].append(point(b))
    pieces = {key: np.concatenate(value) if value else np.zeros((0, 3) if key.startswith("zyx") else 0)
              for key, value in out.items()}
    keep = pieces["r"] >= r_min
    for key in ("windings", "radial", "r", "theta", "z", "zyx_a", "zyx_b"):
        pieces[key] = pieces[key][keep]
    pieces["levels"] = pieces["windings"].copy()
    pieces["sign"] = np.ones(len(pieces["r"]))
    pieces.update(rays_used=np.int64(len(pieces["crossing_r"])), rays=np.int64(angles * len(heights)))
    return pieces


class Grid:
    def __init__(self, ring: float, rings: int, sectors: int, bands: int, z_range: tuple[int, int]):
        self.ring, self.rings, self.sectors, self.bands = float(ring), int(rings), int(sectors), int(bands)
        self.ring_edges = np.arange(rings + 1) * self.ring
        self.ring_centres = self.ring_edges[:-1] + 0.5 * self.ring
        self.band_edges = np.linspace(z_range[0], z_range[1], bands + 1)
        self.band_centres = 0.5 * (self.band_edges[:-1] + self.band_edges[1:])
        self.sector_centres = (np.arange(sectors) + 0.5) * TWO_PI / sectors

    def index(self, theta: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sector = np.clip((theta / TWO_PI * self.sectors).astype(np.int64), 0, self.sectors - 1)
        band = np.clip(np.searchsorted(self.band_edges, z, side="right") - 1, 0, self.bands - 1)
        return sector, band


def bin_sums(pieces: dict, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """Windings and voxels of radius summed per (ring, sector, band). A piece that spans several rings
    (anchor pairs) is shared among them in proportion to the radius it covers in each."""
    shape = (grid.rings, grid.sectors, grid.bands)
    windings, radial = np.zeros(shape), np.zeros(shape)
    sector, band = grid.index(pieces["theta"], pieces["z"])
    if "r_inner" not in pieces:
        ring = np.clip((pieces["r"] / grid.ring).astype(np.int64), 0, grid.rings - 1)
        np.add.at(windings, (ring, sector, band), pieces["windings"])
        np.add.at(radial, (ring, sector, band), pieces["radial"])
        return windings, radial
    low, high = pieces["r_inner"], pieces["r_outer"]
    for k in range(grid.rings):
        overlap = np.clip(np.minimum(high, grid.ring_edges[k + 1]) - np.maximum(low, grid.ring_edges[k]), 0, None)
        share = overlap / (high - low)
        np.add.at(windings[k], (sector, band), pieces["windings"] * share)
        np.add.at(radial[k], (sector, band), pieces["radial"] * share)
    return windings, radial


def scroll_edge(pieces: dict, grid: Grid) -> np.ndarray:
    """The outermost crossing per (sector, band), the largest of it and its two neighbours in angle."""
    sector, band = grid.index(pieces["crossing_theta"], pieces["crossing_z"])
    edge = np.zeros((grid.sectors, grid.bands))
    np.maximum.at(edge, (sector, band), pieces["crossing_r"])
    return np.maximum(edge, np.maximum(np.roll(edge, 1, axis=0), np.roll(edge, -1, axis=0)))


def smooth(values: np.ndarray, sigma_rings: float, sigma_sectors: float, sigma_bands: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter1d

    out = values
    if sigma_rings > 0:
        out = gaussian_filter1d(out, sigma_rings, axis=0, mode="nearest")
    if sigma_sectors > 0 and out.shape[1] > 1:
        out = gaussian_filter1d(out, sigma_sectors, axis=1, mode="wrap")
    if sigma_bands > 0 and out.shape[2] > 1:
        out = gaussian_filter1d(out, sigma_bands, axis=2, mode="nearest")
    return out


def density(windings, radial, grid: Grid, nominal: float, prior: float, sigmas, edge=None, r_min: float = 0.0):
    """Windings per voxel per (ring, sector, band): smoothed sums, each bin shrunk towards its ring's value over
    all sectors and bands (prior voxels of radius), each ring towards the nominal spacing; nominal inside r_min
    and beyond the scroll's edge of each sector and band."""
    sigma_rings, sigma_sectors, sigma_bands = sigmas
    ring_w = smooth(windings.sum((1, 2))[:, None, None], sigma_rings, 0, 0)
    ring_r = smooth(radial.sum((1, 2))[:, None, None], sigma_rings, 0, 0)
    ring_value = (ring_w + prior / nominal) / (ring_r + prior)
    local_w, local_r = smooth(windings, *sigmas), smooth(radial, *sigmas)
    rho = (local_w + prior * ring_value) / (np.maximum(local_r, 0) + prior)
    outside = grid.ring_centres[:, None, None] < r_min
    if edge is not None:
        outside = outside | (grid.ring_edges[:-1, None, None] > edge[None])
    return np.where(outside, 1.0 / nominal, rho)


class Profile:
    """The start spiral of a density profile: its unrolled winding coordinate u(r, theta, z) = integral of the
    density from the axis out to r, the density linear in radius between ring centres, in angle between sector
    centres and in height between band centres; nominal beyond the grid."""

    def __init__(self, path_or_arrays):
        data = np.load(path_or_arrays) if isinstance(path_or_arrays, (str, Path)) else path_or_arrays
        self.density = np.asarray(data["density"], dtype=np.float64)  # (rings, sectors, bands)
        self.ring = float(data["ring"])
        self.nominal = float(data["nominal"])
        self.band_centres = np.asarray(data["band_centres"], dtype=np.float64)
        rings, self.sectors, self.bands = self.density.shape
        self.step = 0.5
        self.r = np.arange(0, rings * self.ring + self.step / 2, self.step)
        centres = (np.arange(rings) + 0.5) * self.ring
        fine = np.empty((self.sectors, self.bands, len(self.r)))
        for s in range(self.sectors):
            for b in range(self.bands):
                fine[s, b] = np.interp(self.r, centres, self.density[:, s, b], right=1.0 / self.nominal)
        # trapezoid rule on the fine grid; the curves are what u() interpolates
        self.curves = np.concatenate(
            [np.zeros((self.sectors, self.bands, 1)), np.cumsum(0.5 * (fine[..., 1:] + fine[..., :-1]) * self.step, -1)], -1
        )
        self.r_end = self.r[-1]

    def _weights(self, theta, z):
        position = theta / TWO_PI * self.sectors - 0.5
        s0 = np.floor(position).astype(np.int64)
        a = position - s0
        s0 %= self.sectors
        s1 = (s0 + 1) % self.sectors
        if self.bands == 1:
            b0 = b1 = np.zeros(len(z), dtype=np.int64)
            c = np.zeros(len(z))
        else:
            position = np.interp(z, self.band_centres, np.arange(self.bands))
            b0 = np.clip(np.floor(position).astype(np.int64), 0, self.bands - 2)
            c = position - b0
            b1 = b0 + 1
        return ((s0, b0, (1 - a) * (1 - c)), (s1, b0, a * (1 - c)), (s0, b1, (1 - a) * c), (s1, b1, a * c))

    def u(self, r, theta, z):
        """Unrolled winding coordinate at radius r, spiral angle theta and height z (arrays of one shape)."""
        r, theta, z = (np.broadcast_to(np.asarray(v, dtype=np.float64), np.broadcast(r, theta, z).shape).ravel()
                       for v in (r, theta, z))
        inner = np.minimum(r, self.r_end)
        index = np.minimum((inner / self.step).astype(np.int64), len(self.r) - 2)
        frac = inner / self.step - index
        total = np.zeros(len(r))
        for s, b, w in self._weights(theta, z):
            low, high = self.curves[s, b, index], self.curves[s, b, index + 1]
            total += w * (low + frac * (high - low))
        return total + np.maximum(r - self.r_end, 0) / self.nominal

    def radius(self, u, theta, z, iterations: int = 60):
        """The radius where the unrolled coordinate reaches u at (theta, z): bisection (u grows with r)."""
        u, theta, z = (np.broadcast_to(np.asarray(v, dtype=np.float64), np.broadcast(u, theta, z).shape).ravel()
                       for v in (u, theta, z))
        low = np.zeros(len(u))
        high = np.full(len(u), self.r_end) + np.maximum(u * self.nominal, 0) + 4 * self.nominal
        for _ in range(iterations):
            middle = 0.5 * (low + high)
            above = self.u(middle, theta, z) > u
            high = np.where(above, middle, high)
            low = np.where(above, low, middle)
        return 0.5 * (low + high)


def coordinate(profile: Profile, zyx: np.ndarray, frame: Frame) -> tuple[np.ndarray, np.ndarray]:
    """A start spiral's winding coordinate (what mesh_windings.winding_coordinate reads from a fit) and angle."""
    r, theta = frame.polar(zyx)
    return profile.u(r, theta, zyx[:, 0]) - theta / TWO_PI, theta


def fit_per_store_winding(checkpoint: Path, umbilicus: Path, pieces: dict, grid: Grid) -> dict:
    """The fit's windings per store winding by ring: its winding difference across the pieces over theirs."""
    import sys

    import torch
    from vesuvius.neural_tracing.winding_models import infer_winding_volume as villa

    sys.path.insert(0, villa._spiral_scripts_dir())
    from mesh_windings import winding_coordinate
    from store_vs_fit import fitted_transform

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    with torch.inference_mode():
        transform, dr_per_winding, _ = fitted_transform(checkpoint, umbilicus, device)
        ends = np.concatenate([pieces["zyx_a"], pieces["zyx_b"]])
        c, theta = winding_coordinate(transform, dr_per_winding, np.ascontiguousarray(ends[:, ::-1]), device)
    n = len(pieces["zyx_a"])
    unrolled = c + theta / TWO_PI
    turn = theta[n:] - theta[:n]
    turn = (turn + np.pi) % TWO_PI - np.pi
    fit = pieces["sign"] * (unrolled[n:] - unrolled[:n] - turn / TWO_PI)  # windings outward across each piece
    ring = np.clip((pieces["r"] / grid.ring).astype(np.int64), 0, grid.rings - 1)
    fit_sum = np.bincount(ring, weights=fit, minlength=grid.rings)
    store_sum = np.bincount(ring, weights=pieces["levels"], minlength=grid.rings)
    return {"fit_windings": fit_sum, "store_windings": store_sum}


def cumulative_table(profile: Profile, grid: Grid, radii, edge) -> dict:
    """Unrolled winding index u at the given radii per sector (median over the bands' centres)."""
    table = {}
    for s, theta in enumerate(grid.sector_centres):
        values = [profile.u(np.full(grid.bands, r), np.full(grid.bands, theta), grid.band_centres) for r in radii]
        table[f"{np.degrees(theta):.0f}"] = [float(np.median(v)) for v in values]
    outer = profile.u(edge.ravel(), np.repeat(grid.sector_centres, grid.bands), np.tile(grid.band_centres, grid.sectors))
    outer = outer.reshape(edge.shape) - grid.sector_centres[:, None] / TWO_PI
    return table, outer


def build(pieces, grid, args, edge):
    windings, radial = bin_sums(pieces, grid)
    rho = density(windings, radial, grid, args.nominal, args.prior,
                  (args.smooth_rings, args.smooth_sectors, args.smooth_bands), edge=edge, r_min=args.r_min)
    arrays = {
        "density": rho,
        "windings": windings,
        "radial": radial,
        "ring": np.float64(grid.ring),
        "nominal": np.float64(args.nominal),
        "band_centres": grid.band_centres,
        "band_edges": grid.band_edges,
        "sector_centres": grid.sector_centres,
        "z_range": np.array(args.z_range),
        "sense": np.array(args.sense),
        "edge": edge,
    }
    return arrays, Profile(arrays)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", choices=("store", "lasagna", "surface"), default="store")
    ap.add_argument("--store", type=Path, help="winding-inference store (--source store)")
    ap.add_argument("--dataset", type=Path,
                    help="dataset root whose spiral-scroll.json names the Lasagna volumes (--source lasagna, --projection lasagna)")
    ap.add_argument("--surface", help="binarized surface-prediction zarr array, local path or URL (--source surface)")
    ap.add_argument("--surface-scale", type=float, default=1.0, help="fit voxels per surface-prediction voxel")
    ap.add_argument("--angles", type=int, default=720, help="radial lines per slice (lasagna, surface)")
    ap.add_argument("--z-step", type=int, default=8, help="slices between the radial-line slices (lasagna, surface)")
    ap.add_argument("--line-step", type=float, default=0.5, help="voxels between samples on a radial line (lasagna, surface)")
    ap.add_argument("--r-max", type=float, default=1800.0, help="radial lines end here (lasagna, surface)")
    ap.add_argument("--umbilicus", type=Path, required=True)
    ap.add_argument("--z-range", type=int, nargs=2, required=True, metavar=("BEGIN", "END"), help="the fit's z-range")
    ap.add_argument("--sense", choices=("CW", "ACW"), required=True, help="spiral_outward_sense of spiral-scroll.json")
    ap.add_argument("--out", type=Path, required=True, help="prefix of the .npz and .json written")
    ap.add_argument("--ring", type=float, default=25.0, help="width of a ring, voxels")
    ap.add_argument("--rings", type=int, default=0, help="rings in the grid (default: to the outermost crossing)")
    ap.add_argument("--sectors", type=int, default=24)
    ap.add_argument("--bands", type=int, default=4, help="height bands over the z-range")
    ap.add_argument("--nominal", type=float, default=16.0, help="voxels per winding where nothing is measured")
    ap.add_argument("--prior", type=float, default=200.0,
                    help="voxels of radius of evidence a bin needs to outweigh its ring's value (and a ring the nominal)")
    ap.add_argument("--smooth-rings", type=float, default=1.0, help="Gaussian sigma across rings, in rings")
    ap.add_argument("--smooth-sectors", type=float, default=1.0, help="... across sectors (wrapping round), in sectors")
    ap.add_argument("--smooth-bands", type=float, default=1.0, help="... across height bands, in bands")
    ap.add_argument("--min-cos", type=float, default=0.5, help="rays further than acos(this) from outward are not used")
    ap.add_argument("--projection", choices=("normal", "radial", "lasagna"), default="normal",
                    help="how a piece's windings become windings per voxel of radius (see store_pieces); lasagna: the store's "
                         "pieces with the Lasagna sheet normal (needs --dataset)")
    ap.add_argument("--r-min", type=float, default=100.0,
                    help="pieces nearer the axis than this are not used; the nominal spacing holds inside it")
    ap.add_argument("--anchors", type=Path, action="append", default=[],
                    help="anchor records (x, y, z, wind_a, w_cont): also build the anchors' own profile")
    ap.add_argument("--anchor-pair", type=float, nargs=3, default=[0.1, 40.0, 200.0], metavar=("RAD", "DZ", "DR"),
                    help="anchors pair up within this angle (radians), height and radius of each other")
    ap.add_argument("--checkpoint", type=Path, action="append", default=[],
                    help="report this fit's windings per store winding (store) or per predicted sheet (surface) by ring")
    ap.add_argument("--report-radii", type=float, nargs="+", default=[200, 400, 600, 800, 1000, 1200, 1400])
    args = ap.parse_args()

    frame = Frame(args.umbilicus, tuple(args.z_range), args.sense)
    if args.source == "store":
        if args.store is None:
            ap.error("--source store needs --store")
        if args.projection == "lasagna" and args.dataset is None:
            ap.error("--projection lasagna needs --dataset")
        pieces = store_pieces(args.store, frame, args.min_cos, args.r_min, args.projection, args.dataset)
        name = str(args.store)
    elif args.source == "lasagna":
        if args.dataset is None:
            ap.error("--source lasagna needs --dataset")
        pieces = lasagna_pieces(args.dataset, frame, args.projection, args.r_min, args.r_max, args.line_step, args.angles,
                                args.z_step)
        name = f"Lasagna grad_mag of {args.dataset} ({args.projection} projection)"
    else:
        if args.surface is None:
            ap.error("--source surface needs --surface")
        pieces = surface_pieces(args.surface, frame, args.r_min, args.r_max, args.line_step, args.angles, args.z_step,
                                args.surface_scale)
        name = f"surface prediction {args.surface}"
    rings = args.rings or int(np.ceil((pieces["crossing_r"].max() + 2 * args.ring) / args.ring))
    grid = Grid(args.ring, rings, args.sectors, args.bands, tuple(args.z_range))
    edge = scroll_edge(pieces, grid)
    arrays, profile = build(pieces, grid, args, edge)
    np.savez(args.out.with_suffix(".npz"), **arrays)

    windings, radial = arrays["windings"], arrays["radial"]
    print(f"{name}: {int(pieces['rays_used']):,} of {int(pieces['rays']):,} lines or rays used, {len(pieces['r']):,} pieces "
          f"in z {args.z_range[0]}-{args.z_range[1]}, radius >= {args.r_min:g}")
    report = {
        "source": name, "umbilicus": str(args.umbilicus), "z_range": args.z_range, "sense": args.sense,
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
                     if k not in ("store", "umbilicus", "checkpoint", "anchors", "out")},
        "pieces": len(pieces["r"]), "rays_used": int(pieces["rays_used"]),
    }

    # density by ring: the plain ratio of the ring's sums, and the profile's median over sectors and bands
    print("\nring       pieces  windings/100 vox (raw)  voxels/winding (raw)  profile median (10th-90th over sectors x bands)")
    by_ring = {}
    ring_index = np.clip((pieces["r"] / grid.ring).astype(np.int64), 0, grid.rings - 1)
    count = np.bincount(ring_index, minlength=grid.rings)
    for k in range(grid.rings):
        w, r = windings[k].sum(), radial[k].sum()
        rho = arrays["density"][k].ravel()
        by_ring[f"{grid.ring_edges[k]:g}-{grid.ring_edges[k + 1]:g}"] = {
            "pieces": int(count[k]),
            "raw_windings_per_100": float(100 * w / r) if r > 0 else None,
            "profile_windings_per_100_median": float(100 * np.median(rho)),
            "profile_windings_per_100_p10_p90": [float(100 * np.percentile(rho, 10)), float(100 * np.percentile(rho, 90))],
        }
        if count[k] or k % 4 == 0:
            raw = f"{100 * w / r:6.2f}  {r / w:7.2f}" if r > 0 and w > 0 else "     -        -"
            print(f"{grid.ring_edges[k]:5.0f}-{grid.ring_edges[k + 1]:<5.0f} {count[k]:7d}  {raw:>30s}             "
                  f"{100 * np.median(rho):6.2f} ({100 * np.percentile(rho, 10):.2f}-{100 * np.percentile(rho, 90):.2f})")
    report["density_by_ring"] = by_ring

    table, outer = cumulative_table(profile, grid, args.report_radii, edge)
    print("\nunrolled winding index u by radius per sector (spiral angle, degrees; median over height bands):")
    print("sector  " + " ".join(f"{r:7.0f}" for r in args.report_radii) + "    outer index at the sector's edge (bands)")
    for s, (name, values) in enumerate(table.items()):
        print(f"{name:>6}  " + " ".join(f"{v:7.1f}" for v in values) + "    "
              + " ".join(f"{v:5.1f}" for v in outer[s]) + f"   edge {np.median(edge[s]):.0f}")
    report["cumulative_index_by_radius_per_sector"] = {"radii": args.report_radii, "sectors": table}
    report["outer_winding_index"] = {
        "per_sector_band": outer.tolist(),
        "median": float(np.median(outer)), "p10": float(np.percentile(outer, 10)), "p90": float(np.percentile(outer, 90)),
        "edge_radius_per_sector_band": edge.tolist(),
    }
    print(f"outer winding index at the scroll's edge: median {np.median(outer):.1f} "
          f"(10th-90th {np.percentile(outer, 10):.1f}-{np.percentile(outer, 90):.1f})")

    # one number: the spacing that puts as many windings between r_min and the edge as the store does
    total_w, total_r = pieces["windings"].sum(), pieces["radial"].sum()
    scalar = float(total_r / total_w)
    inner = profile.u(np.full(edge.size, args.r_min), np.repeat(grid.sector_centres, grid.bands),
                      np.tile(grid.band_centres, grid.sectors))
    span = outer.ravel() + np.repeat(grid.sector_centres, grid.bands) / TWO_PI - inner
    matched = float(np.median((edge.ravel() - args.r_min) / span))
    report["recommended_initial_dr_per_winding"] = {
        "pooled_ratio": scalar,
        "matched_count_r_min_to_edge": matched,
        "note": "voxels per winding; capacity windings x this must exceed the scroll's outer radius "
                f"({float(edge.max()):.0f})",
    }
    print(f"\nrecommended model_initial_dr_per_winding (one number): {scalar:.2f} voxels per winding (all pieces pooled); "
          f"{matched:.2f} gives the profile's count from radius {args.r_min:g} to the edge (median over sectors x bands)")

    if args.anchors:
        a = anchor_pieces(args.anchors, frame, *args.anchor_pair, r_min=args.r_min)
        anchor_arrays, anchor_profile = build(a, grid, args, edge)
        np.savez(args.out.parent / (args.out.name + "_anchors.npz"), **anchor_arrays)
        aw, ar = anchor_arrays["windings"], anchor_arrays["radial"]
        print(f"\nanchors' own profile: {int(a['anchors'])} anchors, {len(a['r']):,} pairs; "
              "density by ring, anchors against the store (windings per 100 voxels, raw ratio of sums):")
        compare = {}
        for k in range(grid.rings):
            if ar[k].sum() > 0 and radial[k].sum() > 0:
                compare[f"{grid.ring_edges[k]:g}-{grid.ring_edges[k + 1]:g}"] = {
                    "anchors": float(100 * aw[k].sum() / ar[k].sum()), "store": float(100 * windings[k].sum() / radial[k].sum()),
                    "anchor_radius": float(ar[k].sum()),
                }
        for name, row in compare.items():
            print(f"  {name:>10}: anchors {row['anchors']:6.2f}  store {row['store']:6.2f}  ({row['anchor_radius']:.0f} voxels of anchor pairs)")
        a_table, a_outer = cumulative_table(anchor_profile, grid, args.report_radii, edge)
        report["anchors"] = {"pairs": len(a["r"]), "density_by_ring": compare, "cumulative_index_by_radius_per_sector": a_table,
                             "outer_winding_index_median": float(np.median(a_outer))}

    for checkpoint in args.checkpoint:
        if "zyx_a" not in pieces:
            print(f"\n{checkpoint}: no pieces with two ends in this source; fit comparison skipped")
            continue
        sums = fit_per_store_winding(checkpoint, args.umbilicus, pieces, grid)
        rows = {}
        coarse = max(1, int(round(100 / grid.ring)))  # report in rings of about 100 voxels
        for k in range(0, grid.rings, coarse):
            f, s = sums["fit_windings"][k:k + coarse].sum(), sums["store_windings"][k:k + coarse].sum()
            if s >= 200:
                rows[f"{grid.ring_edges[k]:g}-{grid.ring_edges[min(k + coarse, grid.rings)]:g}"] = float(f / s)
        print(f"\n{checkpoint}: fit windings per store winding by ring\n  "
              + " ".join(f"{name}:{value:.2f}" for name, value in rows.items()))
        report.setdefault("fit_per_store_winding", {})[str(checkpoint)] = rows

    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {args.out.with_suffix('.npz')} and {args.out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
