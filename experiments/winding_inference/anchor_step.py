#!/usr/bin/env python3
"""The step of a fit's winding numbers against the anchors between two heights, from per-cell medians.

`anchor_windings.py --height` with fine rings writes, per band of z and ring of radius, the median of the fit's
winding number minus the anchor's (`by_height[<z band>][<ring>]["fit_minus_true_median"]`). This script takes
those files and reports, for the cells of the given rings, the median of the cells in an upper range of z, the
median of the cells below a lower height, their difference (the step), how many upper cells are at a level or
more, how many are under +10.3, and the highest upper cell. Every cell with a median counts, whatever its number
of anchors (the anchor figures leave out cells under 20 anchors).

    python anchor_step.py LABEL=anchors_fine.json [LABEL=anchors_fine.json ...] --out report.json \
        [--rings 300-400,400-500,500-600,600-700] [--upper 5000 8000] [--lower-below 4500] [--level 10.5]

The defaults are the pocket of the README: rings 300 to 700, cells from z 5000 to 8000 against the cells below
z 4500. Plain Python.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("fits", nargs="+", help="LABEL=per-cell file of anchor_windings.py")
    ap.add_argument("--rings", default="300-400,400-500,500-600,600-700")
    ap.add_argument("--upper", type=float, nargs=2, default=(5000.0, 8000.0), metavar=("Z0", "Z1"))
    ap.add_argument("--lower-below", type=float, default=4500.0)
    ap.add_argument("--level", type=float, default=10.5)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rings = args.rings.split(",")
    report = {"rings": rings, "upper_z": list(args.upper), "lower_below_z": args.lower_below, "level": args.level, "fits": {}}
    for item in args.fits:
        label, _, path = item.partition("=")
        cells = json.loads(Path(path).read_text())["by_height"]
        upper, lower = [], []
        for band, by_ring in cells.items():
            z0 = float(band.split("-")[0])
            for ring in rings:
                value = (by_ring.get(ring) or {}).get("fit_minus_true_median")
                if value is None:
                    continue
                if args.upper[0] <= z0 < args.upper[1]:
                    upper.append(value)
                elif z0 < args.lower_below:
                    lower.append(value)
        row = {"file": Path(path).name, "upper_cells": len(upper), "lower_cells": len(lower),
               "upper_median": round(statistics.median(upper), 4), "lower_median": round(statistics.median(lower), 4),
               "step": round(statistics.median(upper) - statistics.median(lower), 4),
               "upper_cells_at_level_or_more": sum(value >= args.level for value in upper),
               "upper_highest": round(max(upper), 4), "upper_cells_under_10.3": sum(value < 10.3 for value in upper)}
        report["fits"][label] = row
        print(f"{label}: step {row['step']:+.2f} (upper median {row['upper_median']:+.2f} of {row['upper_cells']} cells, lower "
              f"{row['lower_median']:+.2f} of {row['lower_cells']}); {row['upper_cells_at_level_or_more']} upper cells at "
              f"{args.level:+g} or more; highest {row['upper_highest']:+.2f}")
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
