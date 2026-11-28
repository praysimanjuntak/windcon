#!/usr/bin/env python3
"""Along hand-traced lines, how alike are two fits' residuals?

The team's line scorer bins, per point of a hand-traced line, the fit's winding number with the turns taken out minus
the line's median (a quarter and a half winding). Two fits can have the same share within a quarter winding with
different points inside it. This reads that residual for a reference fit and for other fits on the same points
(plot_line_residuals.py's reader, the rule of line_windings.py) and reports, for each fit against the reference:

  correlation   Pearson, per line, between the two residuals: its median and 10th-90th percentile over the lines;
  rms           of each residual, and of their difference: when the difference is the smallest of the three, the two
                fits are nearer each other than either is to the lines;
  same side     the share of points where both fits are within a quarter winding or both are outside it, beside the
                share two independent fits with those shares would have.

    run.sh line_residual_agreement.py --umbilicus <umbilicus.json> --lines <folder of line JSONs> \
        --reference <label> <checkpoint> --fit <label> <checkpoint> [--fit ...] [--step 8] [--out <report.json>]

Needs villa's spiral-fitting environment (run.sh); runs on the CPU, about ten seconds per fit for 51 lines.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from plot_line_residuals import cpu_device, read_fits, select_lines

QUARTER = 0.25


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--umbilicus", type=Path, required=True)
    parser.add_argument("--lines", type=Path, required=True, help="folder of line JSONs")
    parser.add_argument("--reference", nargs=2, required=True, metavar=("LABEL", "CHECKPOINT"))
    parser.add_argument("--fit", nargs=2, action="append", required=True, metavar=("LABEL", "CHECKPOINT"))
    parser.add_argument("--step", type=int, default=8, help="every Nth point of a line (line_windings.py's default)")
    parser.add_argument("--scale", type=float, default=4.0, help="line voxels per voxel of the fit (level 2: 4)")
    parser.add_argument("--min-points", type=int, default=50, help="lines with fewer points read by both fits are left out")
    parser.add_argument("--out", type=Path, help="write the report here as JSON")
    args = parser.parse_args()

    wanted = sorted(path.stem[-6:] for path in args.lines.glob("*.json") if path.is_file())
    chosen = select_lines(args.lines, args.umbilicus, args.scale, args.step, wanted)
    fits = [tuple(args.reference)] + [tuple(fit) for fit in args.fit]
    readings = read_fits(fits, args.umbilicus, chosen, cpu_device("cpu"))
    reference = fits[0][0]
    report = {}
    for label, _ in fits[1:]:
        rows = []
        for name, _points in chosen:
            ours, theirs = readings[label][name], readings[reference][name]
            if ours is None or theirs is None:
                continue
            x, y = np.asarray(theirs.residual, dtype=np.float64), np.asarray(ours.residual, dtype=np.float64)
            both = np.isfinite(x) & np.isfinite(y)
            if both.sum() < args.min_points:
                continue
            x, y = x[both], y[both]
            inside_x, inside_y = np.abs(x) < QUARTER, np.abs(y) < QUARTER
            rows.append({
                "line": name[-6:], "points": int(both.sum()), "correlation": float(np.corrcoef(x, y)[0, 1]),
                "same_side": float(np.mean(inside_x == inside_y)),
                "reference_within_a_quarter": float(inside_x.mean()), "fit_within_a_quarter": float(inside_y.mean()),
                "mean_square_reference": float(np.mean(x**2)), "mean_square_fit": float(np.mean(y**2)),
                "mean_square_difference": float(np.mean((y - x) ** 2)),
            })  # fmt: skip
        if not rows:
            raise SystemExit(f"{label}: no line with {args.min_points} points read by both fits")
        points = sum(row["points"] for row in rows)

        def pooled(key: str, rows=rows, points=points) -> float:
            return sum(row[key] * row["points"] for row in rows) / points

        correlation = np.array([row["correlation"] for row in rows])
        share_x, share_y = pooled("reference_within_a_quarter"), pooled("fit_within_a_quarter")
        summary = {
            "lines": len(rows), "points": points,
            "correlation_median": float(np.median(correlation)),
            "correlation_10th_90th": [float(np.percentile(correlation, 10)), float(np.percentile(correlation, 90))],
            "rms_reference": float(np.sqrt(pooled("mean_square_reference"))),
            "rms_fit": float(np.sqrt(pooled("mean_square_fit"))),
            "rms_difference": float(np.sqrt(pooled("mean_square_difference"))),
            "same_side_of_a_quarter": pooled("same_side"),
            "same_side_if_independent": share_x * share_y + (1 - share_x) * (1 - share_y),
        }  # fmt: skip
        report[label] = {**summary, "per_line": rows}
        low, high = summary["correlation_10th_90th"]
        print(f"{label} against {reference}: {len(rows)} lines, {points} points; correlation per line: median "
              f"{summary['correlation_median']:.2f} (10th-90th {low:.2f} to {high:.2f}); rms residual "
              f"{summary['rms_reference']:.3f} ({reference}) and {summary['rms_fit']:.3f}, of their difference "
              f"{summary['rms_difference']:.3f}; same side of a quarter winding {100 * summary['same_side_of_a_quarter']:.1f} % "
              f"(independent: {100 * summary['same_side_if_independent']:.1f} %)")  # fmt: skip
    if args.out:
        args.out.write_text(json.dumps({"reference": reference, "step": args.step, "fits": report}, indent=1) + "\n")


if __name__ == "__main__":
    main()
