"""The winding number a fit gives the scroll's outer boundary, by angle: does it count the same on every side?

A spiral has the same number of windings between its axis and its outermost sheet in every direction. The outer
boundary of the masked scan (the tifxyz that make_outer_shell.py reads off the mask, or the team's outer_shell/) lies
just outside that sheet all the way round, so a fit that counts right gives it one winding number, up to the one step
where the outermost sheet ends. A spread of several windings across the angle sectors means windings are missing or
surplus on one side. No annotation is read: the mask, the axis and the fit.

    shell_count.py --fit <label> <checkpoint> [--fit ...] --shell <outer_shell folder> [--z Z0 Z1] [--inset 24]
        [--sectors 8] [--out <name>]                                      prints a table; writes <name>.json / .md

The shell's points are moved --inset voxels towards the axis first (the boundary itself lies on the edge of the
scan's data and of the fit's range). Checkpoints are read with the pin's loader, as compare_with_reference.py reads
them (same --team-work and --spiral-root); CPU only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from compare_with_reference import P, Team, axis_yx, load_fit
from PIL import Image


def shell_points(folder: Path) -> np.ndarray:
    """The shell's valid grid points as (z, y, x)."""
    x, y, z = (np.asarray(Image.open(folder / f"{name}.tif"), dtype=np.float64) for name in "xyz")
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (z > 0) & (x > 0) & (y > 0)
    return np.stack([z[valid], y[valid], x[valid]], axis=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--fit", nargs=2, action="append", required=True, metavar=("LABEL", "CHECKPOINT"))
    parser.add_argument("--shell", type=Path, required=True, help="tifxyz folder of the outer boundary")
    parser.add_argument("--z", type=float, nargs=2, metavar=("Z0", "Z1"), help="default: each fit's own z range")
    parser.add_argument("--inset", type=float, default=24.0, help="voxels the points are moved towards the axis")
    parser.add_argument("--sectors", type=int, default=8)
    parser.add_argument("--team-work", type=Path, default=P / "arms4/team")
    parser.add_argument("--spiral-root", type=Path, default=P / "villa/spiral-fitting")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    team = Team(args.team_work, args.spiral_root, args.threads)
    points = shell_points(args.shell)
    centre = axis_yx(team.umbilicus, points[:, 0])
    offset = points[:, 1:] - centre
    radius = np.hypot(offset[:, 0], offset[:, 1])
    inner = points.copy()
    inner[:, 1:] = centre + offset * ((radius - args.inset) / radius)[:, None]
    angle = np.degrees(np.arctan2(offset[:, 0], offset[:, 1]))
    sector = ((angle + 180) / 360 * args.sectors).astype(np.int64).clip(0, args.sectors - 1)
    centres = [(s + 0.5) * 360 / args.sectors - 180 for s in range(args.sectors)]
    report = {"shell": str(args.shell), "inset_voxels": args.inset, "sector_centres_deg": centres, "fits": {}}
    lines = [f"Winding number at the outer boundary ({args.shell}), {args.inset:g} voxels inside it: median per angle "
             "sector (centres in degrees, atan2(y, x) about the axis); spread = largest minus smallest sector median.",
             "", "| fit | z | points | " + " | ".join(f"{c:+.0f}" for c in centres) + " | spread | all: median "
             "(10th-90th) |", "|---|---|---|" + "---|" * (args.sectors + 2)]
    for label, checkpoint in args.fit:
        fit = load_fit(team, Path(checkpoint), label)
        z0, z1 = args.z or (fit.z_begin, fit.z_end)
        z0, z1 = max(z0, fit.z_begin) + 2, min(z1, fit.z_end) - 2
        pick = (inner[:, 0] >= z0) & (inner[:, 0] < z1)
        q, _theta = fit.winding(inner[pick].astype(np.float32))
        ok = np.isfinite(q)
        q, where, shell_radius = q[ok].astype(np.float64), sector[pick][ok], radius[pick][ok]
        medians = [float(np.median(q[where == s])) if (where == s).sum() >= 20 else None for s in range(args.sectors)]
        known = [value for value in medians if value is not None]
        low, mid, high = (float(v) for v in np.percentile(q, [10, 50, 90]))
        report["fits"][label] = {
            "checkpoint": str(checkpoint), "z": [z0, z1], "points": int(len(q)), "sector_median": medians,
            "sector_radius_median": [float(np.median(shell_radius[where == s])) if (where == s).any() else None
                                     for s in range(args.sectors)],
            "spread": max(known) - min(known), "median": mid, "p10": low, "p90": high,
            "shell_outer_winding_idx": fit.info["shell_outer_winding_idx"], "num_windings": fit.num_windings,
        }
        cells = " | ".join("" if value is None else f"{value:.2f}" for value in medians)
        lines.append(f"| {label} | {z0:g}-{z1:g} | {len(q):,} | {cells} | {max(known) - min(known):.2f} | "
                     f"{mid:.2f} ({low:.2f}-{high:.2f}) |")
    radii = next(iter(report["fits"].values()))["sector_radius_median"]
    lines += ["", "Radius of the boundary per sector, voxels (median): "
              + ", ".join("-" if value is None else f"{value:.0f}" for value in radii)]
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.with_suffix(".json").write_text(json.dumps(report, indent=1))
        args.out.with_suffix(".md").write_text(text + "\n")


if __name__ == "__main__":
    main()
