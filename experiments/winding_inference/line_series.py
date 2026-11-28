#!/usr/bin/env python3
"""Where the two series of PHerc. 0332's hand-traced lines lie against each other.

The team's 51 lines (`slice_lines/` of its spiral dataset) come in two series, 001001-001021 and 001022-001051
(the two panels of `plot_whole_scroll.py lines`). This script reads the line files alone, no fit: per line its
mean height, its turns round the umbilicus (signed) and its radius; and for each line of the first series the
line of the second series nearest in mean height, if within --pair-dz slices: the difference of the two lines'
radius sector by sector.

    python line_series.py --lines <folder of line JSONs> --umbilicus <umbilicus.json> --scale 4 --out report.json

A line JSON holds `line_points` with positions (x, y, z) in voxels of the scan's level 0; --scale divides them
(4 for level 2). The radius is the distance from the umbilicus at the point's height. Plain numpy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SERIES = {"A": (1001, 1021), "B": (1022, 1051)}  # as plot_whole_scroll.py


def read_line(path: Path, zs: np.ndarray, xs: np.ndarray, ys: np.ndarray, scale: float) -> dict:
    points = json.loads(path.read_text())["line_points"]
    xyz = np.array([p["position"] if isinstance(p, dict) else p for p in points], dtype=np.float64) / scale
    dx, dy = xyz[:, 0] - np.interp(xyz[:, 2], zs, xs), xyz[:, 1] - np.interp(xyz[:, 2], zs, ys)
    angle = np.unwrap(np.arctan2(dy, dx))
    return {"number": int(path.stem.split("_")[-1]), "z": xyz[:, 2], "radius": np.hypot(dx, dy),
            "sector_angle": np.degrees(angle) % 360.0, "turns": float((angle[-1] - angle[0]) / (2 * np.pi))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lines", type=Path, required=True, help="folder of line JSONs")
    ap.add_argument("--umbilicus", type=Path, required=True)
    ap.add_argument("--scale", type=float, default=4.0, help="level-0 voxels per voxel of the frame reported")
    ap.add_argument("--pair-dz", type=float, default=30.0, help="pair lines whose mean heights differ by at most this")
    ap.add_argument("--sector", type=float, default=10.0, help="degrees per sector")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    axis = sorted((p["z"], p["x"], p["y"]) for p in json.loads(args.umbilicus.read_text())["control_points"])
    zs, xs, ys = (np.array(column, dtype=np.float64) for column in zip(*axis))
    lines = [read_line(path, zs, xs, ys, args.scale) for path in sorted(args.lines.glob("*.json"))]
    by_series = {name: [line for line in lines if low <= line["number"] <= high] for name, (low, high) in SERIES.items()}

    report: dict = {"lines": len(lines), "scale": args.scale, "pair_dz": args.pair_dz, "sector_degrees": args.sector,
                    "series": {}, "pairs": []}
    for name, members in by_series.items():
        medians = [float(np.median(line["radius"])) for line in members]
        report["series"][name] = {
            "lines": len(members), "first": SERIES[name][0], "last": SERIES[name][1],
            "z_mean_min_max": [round(min(float(line["z"].mean()) for line in members), 2),
                               round(max(float(line["z"].mean()) for line in members), 2)],
            "turns_min_max": [round(min(line["turns"] for line in members), 3), round(max(line["turns"] for line in members), 3)],
            "radius_min": round(min(float(line["radius"].min()) for line in members), 1),
            "radius_max": round(max(float(line["radius"].max()) for line in members), 1),
            "line_median_radius_min_median_max": [round(min(medians), 1), round(float(np.median(medians)), 1), round(max(medians), 1)],
        }
    edges = np.arange(0.0, 360.0, args.sector)
    for a in by_series["A"]:
        b = min(by_series["B"], key=lambda line: abs(float(line["z"].mean()) - float(a["z"].mean())))
        if abs(float(b["z"].mean()) - float(a["z"].mean())) > args.pair_dz:
            continue
        differences = []
        for start in edges:
            ra = a["radius"][(a["sector_angle"] >= start) & (a["sector_angle"] < start + args.sector)]
            rb = b["radius"][(b["sector_angle"] >= start) & (b["sector_angle"] < start + args.sector)]
            if len(ra) and len(rb):
                differences.append(float(np.median(ra) - np.median(rb)))
        d = np.array(differences)
        report["pairs"].append({
            "A": a["number"], "B": b["number"], "z_mean_A": round(float(a["z"].mean()), 2), "z_mean_B": round(float(b["z"].mean()), 2),
            "sectors": len(d), "sectors_A_further_out": int((d > 0).sum()),
            "radius_A_minus_B_median": round(float(np.median(d)), 2),
            "radius_A_minus_B_10th_90th": [round(float(np.percentile(d, 10)), 2), round(float(np.percentile(d, 90)), 2)],
        })
    medians = [pair["radius_A_minus_B_median"] for pair in report["pairs"]]
    report["pairs_summary"] = {"pairs": len(medians), "median_min_max": [min(medians), max(medians)] if medians else None,
                               "pairs_with_A_further_out_in_every_sector": sum(p["sectors"] == p["sectors_A_further_out"] for p in report["pairs"])}
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    for name, block in report["series"].items():
        print(f"series {name}: {block['lines']} lines {block['first']:06d}-{block['last']:06d}, z {block['z_mean_min_max'][0]:.0f}-"
              f"{block['z_mean_min_max'][1]:.0f}, turns {block['turns_min_max'][0]:+.2f} to {block['turns_min_max'][1]:+.2f}, "
              f"line median radius {block['line_median_radius_min_median_max']}")
    for pair in report["pairs"]:
        print(f"{pair['A']:06d} / {pair['B']:06d} at z {pair['z_mean_A']:.0f}: A further out in {pair['sectors_A_further_out']} of "
              f"{pair['sectors']} sectors, by {pair['radius_A_minus_B_median']:+.0f} voxels (median; 10th-90th "
              f"{pair['radius_A_minus_B_10th_90th'][0]:+.0f} to {pair['radius_A_minus_B_10th_90th'][1]:+.0f})")
    print(f"{report['pairs_summary']} -> {args.out}")


if __name__ == "__main__":
    main()
