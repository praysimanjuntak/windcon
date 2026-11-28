#!/usr/bin/env python3
"""Write a store without the crossings near the scroll's axis.

    filter_rays_core.py <store> <umbilicus.json> <radius> <out>

Every crossing closer than <radius> to the axis is dropped, the axis taken at the crossing's own z by
linear interpolation of the control points of <umbilicus.json>; a ray left with fewer than two crossings
goes with them. Radius, store and umbilicus are in the same voxels (the fit level's). The crossings that
stay keep their positions and levels, so every pair fit_spiral.py draws from them keeps its target. A ray
that would keep crossings on both sides of dropped ones is refused: pairs across the gap would carry the
count through the core (none of PHerc. 0332's 249,953 rays does at radius 230 or 400).

It is the ray-store counterpart of `../spiral_fit/filter_tracks_core.py`, which applies villa main's
`track_inner_exclusion_radius` to a track store. <out> must not exist; it is written as <out>.partial and
renamed when complete. Needs numpy only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from build_store import load_store, save_store

PER_CROSSING = ("crossing_t", "crossing_level")
SET_BY_SAVE = ("artifact_type", "format_version", "coordinate_order", "coordinate_space", "num_rays",
               "num_crossings", "shards", "fingerprint")  # fmt: skip


def axis_distance(rays: dict[str, np.ndarray], umbilicus: Path) -> np.ndarray:
    """Distance of every crossing from the axis at its own z."""
    points = sorted(json.loads(umbilicus.read_text())["control_points"], key=lambda point: point["z"])
    axis_z, axis_y, axis_x = (np.array([point[name] for point in points], dtype=np.float64) for name in "zyx")
    ray = np.repeat(np.arange(len(rays["crossing_counts"])), rays["crossing_counts"])
    zyx = rays["ray_origin_zyx"][ray].astype(np.float64) + rays["crossing_t"][:, None] * rays["ray_step_zyx"][ray]
    return np.hypot(zyx[:, 1] - np.interp(zyx[:, 0], axis_z, axis_y), zyx[:, 2] - np.interp(zyx[:, 0], axis_z, axis_x))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("store", type=Path)
    ap.add_argument("umbilicus", type=Path)
    ap.add_argument("radius", type=float)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    rays, manifest = load_store(args.store)
    counts = rays["crossing_counts"]
    ray = np.repeat(np.arange(len(counts)), counts)
    outside = axis_distance(rays, args.umbilicus) >= args.radius
    left = np.bincount(ray[outside], minlength=len(counts))
    # The kept crossings of a ray must be one run: its dropped ones all at one end.
    position = np.arange(len(ray)) - np.repeat(np.cumsum(counts) - counts, counts)
    first = np.full(len(counts), len(ray))
    last = np.full(len(counts), -1)
    np.minimum.at(first, ray[outside], position[outside])
    np.maximum.at(last, ray[outside], position[outside])
    split = int(np.count_nonzero(left != np.where(left > 0, last - first + 1, 0)))
    if split:
        raise SystemExit(f"{split:,} rays keep crossings on both sides of the core; this tool does not split rays")
    keep = left >= 2
    crossing_keep = outside & keep[ray]
    result = {name: rays[name][crossing_keep if name in PER_CROSSING else keep] for name in rays}
    result["crossing_counts"] = left[keep].astype(counts.dtype)
    record = {key: value for key, value in manifest.items() if key not in SET_BY_SAVE}
    record |= {
        "core_filter_of": str(args.store),
        "core_filter_source_fingerprint": manifest["fingerprint"],
        "core_filter_radius": args.radius,
        "core_filter_umbilicus_sha256": hashlib.sha256(args.umbilicus.read_bytes()).hexdigest(),
        "core_filter_crossings_dropped": int((~crossing_keep).sum()),
        "core_filter_rays_dropped": int((~keep).sum()),
    }
    partial = args.out.with_name(args.out.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    written = save_store(partial, result, record)
    partial.rename(args.out)
    print(
        f"{args.out}: {written['num_rays']:,} of {manifest['num_rays']:,} rays, "
        f"{written['num_crossings']:,} of {manifest['num_crossings']:,} crossings "
        f"({int((~outside).sum()):,} crossings within {args.radius:g} of the axis)"
    )


if __name__ == "__main__":
    main()
