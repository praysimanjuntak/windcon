"""How many windings does a fit put inside a radius, at each height?

A fit that numbers its windings from the axis can put one winding more inside a radius at one height than at another.
Outside that radius its numbering is then one off against a fit that does not, although both may draw the same
surfaces. This reads the cached windings that compare_with_reference.py writes (q and theta of a fit on a grid of scan
nodes) and prints, per grid slice and per radius R, the fit's winding number q + theta / 2 pi averaged round the turn at
radius R: the mean over the nodes within --width voxels of R, each of 72 angle bins of 5 degrees weighing the same.
Its change along z is the change of the count inside R; its difference between two fits at one height and radius is
their offset there.

    ring_count_by_height.py --cache <dir> --umbilicus <umbilicus.json> --grid <grid name> [--grid ...] \
        --fit <label> <checkpoint or sha> [--fit ...] [--radii 300 400 500 600 700 800] [--out <report.json>]

A fit is named as in local_agreement.py: by its checkpoint file (its sha256 is computed) or by the first characters of
the sha256 in the cache file's name. A value is followed by * where some angle bins hold no node (the mean is then not
taken round the whole turn). CPU only; seconds per fit and grid.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from local_agreement import axis_yx, windings

BINS = 72


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--umbilicus", type=Path, required=True)
    parser.add_argument("--grid", action="append", required=True, help="a grid's name, as in grid_<name>.npz")
    parser.add_argument("--fit", nargs=2, action="append", required=True, metavar=("LABEL", "CHECKPOINT"))
    parser.add_argument("--radii", type=float, nargs="+", default=[300.0, 400.0, 500.0, 600.0, 700.0, 800.0])
    parser.add_argument("--width", type=float, default=12.0, help="nodes within this many voxels of a radius count")
    parser.add_argument("--every", type=int, default=4, help="every Nth grid slice")
    parser.add_argument("--out", type=Path, help="write the table here as JSON")
    args = parser.parse_args()

    report = {}
    for label, name in args.fit:
        print(f"\n== {label}: winding number averaged round the turn at radius R, by z")
        print("     z | " + " ".join(f"R={radius:<6.0f}" for radius in args.radii))
        rows = report[label] = []
        for grid_name in args.grid:
            grid = np.load(args.cache / f"grid_{grid_name}.npz")
            step = int(grid["yxstep"])
            centre = axis_yx(args.umbilicus, grid["zs"][grid["iz"]].astype(np.float64))
            dy, dx = grid["j"] * step - centre[:, 0], grid["i"] * step - centre[:, 1]
            radius = np.hypot(dy, dx)
            sector = np.floor((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * BINS).astype(int) % BINS
            fit = windings(args.cache, grid_name, name)
            number = fit["q"] + fit["theta"] / (2 * np.pi)
            valid = np.isfinite(number)
            for index in range(0, len(grid["zs"]), args.every):
                here = valid & (grid["iz"] == index)
                cells, row = [], {"z": int(grid["zs"][index])}
                for ring in args.radii:
                    pick = here & (np.abs(radius - ring) < args.width)
                    counts = np.bincount(sector[pick], minlength=BINS)
                    filled = counts > 0
                    if pick.sum() < 200:
                        cells.append(" " * 8)
                        continue
                    sums = np.bincount(sector[pick], weights=number[pick], minlength=BINS)
                    mean = float((sums[filled] / counts[filled]).mean())
                    row[f"{ring:.0f}"] = {"mean": mean, "angle_bins_filled": int(filled.sum())}
                    cells.append(f"{mean:7.2f}" + (" " if filled.all() else "*"))
                rows.append(row)
                print(f"{row['z']:6d} | " + " ".join(cells))
    if args.out:
        args.out.write_text(json.dumps({"radii": args.radii, "width": args.width, "fits": report}, indent=1) + "\n")


if __name__ == "__main__":
    main()
