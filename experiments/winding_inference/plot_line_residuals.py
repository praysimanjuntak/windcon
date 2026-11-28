#!/usr/bin/env python3
"""Figure F2: a fit's winding along hand-traced lines of PHerc. 0332, minus the line's median, against turns.

A line of the spiral dataset's `slice_lines/` follows one sheet round the scroll, so along it a fit's winding number
with the turns taken out (W) must stay constant (line_windings.py, the rule of the team's eval/slice_eval.py). One
axis per line, one curve per fit: a slope is a wrong count (the fit's windings per turn are 1 + the slope), a step
of more than half a winding between consecutive points is a jump across sheets (ticked along the top of the axis,
one row per fit), and the bands are the scorer's quarter and half winding. The points and the numbers are
line_windings.py's (every --step-th point, inside the fit's z-range, points over three windings off left out), so
each legend entry repeats that line's row of the fit's line_windings.py report.

    run.sh plot_line_residuals.py --fit minimal_s1 <run>/checkpoint_fitted.ckpt [--fit LABEL CHECKPOINT ...] \
        --umbilicus <umbilicus.json> --lines <folder of line JSONs> --scale 4 [--line 001006 --line 001041] \
        --out F2.png

Of the window z 2500-3500, lines 001002-001013 are family A and 001033-001051 family B (yardstick_0332.md); the
default lines 001006 (A) and 001041 (B) both lie at z 3103-3187. The x axis counts turns round the umbilicus from
the line's first point, the same for every fit.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from line_windings import load_lines
from matplotlib.transforms import blended_transform_factory, offset_copy
from mesh_windings import winding_coordinate
from plot_score_charts import FIT_COLOURS, family, plt
from store_vs_fit import fitted_transform

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spiral_fit"))
from make_outer_shell import axis_xy

DEFAULT_LINES = ("001006", "001041")  # one line of each family (plot_score_charts.FAMILIES), at the same height
QUARTER, HALF = 0.25, 0.5  # the scorer's bands, in windings


@dataclass
class LineReading:
    """One fit read along one line as line_windings.py reads it."""

    residual: np.ndarray  # W minus the line's median per point; nan outside the z-range or over three windings off
    jumps: np.ndarray  # (J, 2) indices of consecutive scored points more than half a winding apart
    windings_per_turn: float

    @property
    def points(self) -> int:
        return int(np.isfinite(self.residual).sum())

    def share(self, limit: float) -> float:
        """Share of the scored points within `limit` windings of the line's median."""
        return float(np.mean(np.abs(self.residual[np.isfinite(self.residual)]) < limit))

    @property
    def jumps_per_1000(self) -> float:
        return 1000 * len(self.jumps) / self.points

    def summary(self) -> str:
        return (f"{self.share(QUARTER):.1%} within ¼, {self.share(HALF):.1%} within ½, {len(self.jumps)} jumps "
                f"({self.jumps_per_1000:.1f} per 1,000 points), {self.windings_per_turn:.2f} windings per turn")


def select_lines(folder: Path, umbilicus: Path, scale: float, step: int, wanted: list[str]) -> list[tuple[str, np.ndarray]]:
    """(name, points z y x in the fit's frame) of the wanted lines, read as line_windings.py reads every line."""
    lines = load_lines(folder, umbilicus, scale, step)
    chosen = []
    for seq in wanted:
        found = [(name, zyx) for name, zyx in lines if name.endswith(seq)]
        if len(found) != 1:
            raise SystemExit(f"line {seq}: {len(found)} non-degenerate lines in {folder} end with it")
        chosen.append(found[0])
    return chosen


def turns_and_radius(zyx: np.ndarray, umbilicus: Path) -> tuple[np.ndarray, np.ndarray]:
    """Turns round the umbilicus from the line's first point (growing along the line) and distance from it."""
    centre = axis_xy(umbilicus, zyx[:, 0])
    dx, dy = zyx[:, 2] - centre[:, 0], zyx[:, 1] - centre[:, 1]
    angle = np.unwrap(np.arctan2(dy, dx))
    return (angle - angle[0]) * np.sign(angle[-1] - angle[0]) / (2 * np.pi), np.hypot(dx, dy)


def read_line(transform, dr_per_winding, z_range: tuple[int, int], zyx: np.ndarray, device) -> LineReading | None:
    """line_windings.py's reading of one line by one fit; None when under 200 of its points lie in the z-range."""
    z_begin, z_end = z_range
    inside = np.flatnonzero((zyx[:, 0] >= z_begin + 2) & (zyx[:, 0] < z_end - 2))
    if len(inside) < 200:
        return None
    s, theta = winding_coordinate(transform, dr_per_winding, zyx[inside, ::-1], device)
    along = np.unwrap(theta) / (2 * np.pi)  # turns round the fit's spiral along the line
    winding = s - np.rint(along - theta / (2 * np.pi))  # the turns taken out
    residual = winding - np.median(winding)
    scored = np.abs(residual) <= 3
    index, winding, along = inside[scored], winding[scored], along[scored]
    steps = np.flatnonzero(np.abs(np.diff(winding)) > HALF)
    full = np.full(len(zyx), np.nan)
    full[index] = residual[scored]
    per_turn = float(1 + np.polyfit(along, winding, 1)[0])
    return LineReading(full, np.column_stack([index[steps], index[steps + 1]]), per_turn)


def read_fits(fits: list[tuple[str, str]], umbilicus: Path, lines: list[tuple[str, np.ndarray]], device) -> dict:
    """{fit label: {line name: LineReading or None}}."""
    import torch

    readings = {}
    for label, checkpoint in fits:
        with torch.inference_mode():
            transform, dr_per_winding, z_range = fitted_transform(Path(checkpoint), umbilicus, device)
            readings[label] = {name: read_line(transform, dr_per_winding, z_range, zyx, device) for name, zyx in lines}
        del transform
    return readings


def cpu_device(name: str):
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    return torch.device(name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fit", nargs=2, action="append", required=True, metavar=("LABEL", "CHECKPOINT"))
    ap.add_argument("--umbilicus", type=Path, required=True)
    ap.add_argument("--lines", type=Path, required=True, help="folder of line JSONs")
    ap.add_argument("--line", action="append", help="sequence number ending a line's file name (default 001006, 001041)")
    ap.add_argument("--scale", type=float, required=True, help="level-0 voxels per voxel of the fit's frame (4 at level 2)")
    ap.add_argument("--step", type=int, default=8, help="use every Nth point of a line (line_windings.py's default)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    lines = select_lines(args.lines, args.umbilicus, args.scale, args.step, args.line or list(DEFAULT_LINES))
    readings = read_fits(args.fit, args.umbilicus, lines, cpu_device(args.device))
    labels = [label for label, _ in args.fit]

    height = 0.6 + (3.9 + 0.22 * len(labels)) * len(lines)
    fig, axes = plt.subplots(len(lines), 1, figsize=(16, height), dpi=150, layout="constrained", squeeze=False)
    for ax, (name, zyx) in zip(axes[:, 0], lines):
        turns, _ = turns_and_radius(zyx, args.umbilicus)
        found = [(label, colour, readings[label][name]) for label, colour in zip(labels, FIT_COLOURS)]
        found = [item for item in found if item[2] is not None]
        reach = max([1.0] + [np.nanmax(np.abs(r.residual)) for _, _, r in found])
        reach = np.ceil(reach / HALF) * HALF
        ax.axhspan(-HALF, HALF, color="#FFD600", alpha=0.20, lw=0)
        ax.axhspan(-QUARTER, QUARTER, color="#00C853", alpha=0.20, lw=0)
        ax.axhline(0, color="0.35", lw=0.6)
        top = blended_transform_factory(ax.transData, ax.transAxes)
        for row, (label, colour, reading) in enumerate(found):
            ax.plot(turns, reading.residual, "-", lw=0.8, color=colour, label=f"{label}: {reading.summary()}")
            at = turns[reading.jumps].mean(axis=1)
            ax.plot(at, np.full(len(at), 0.965 - 0.045 * row), "|", ms=7, mew=1.0, color=colour, transform=top)
            print(f"{name} {label}: {reading.points} points, {reading.summary()}")
        ax.set_ylim(-reach, reach * (1 + 0.12 * len(found)))
        ax.set_xlim(0, turns.max())
        ax.set_ylabel("W − line median (windings)")
        ax.set_title(f"line {name[-6:]} (family {family(name)}), z {zyx[:, 0].min():.0f}–{zyx[:, 0].max():.0f}, "
                     f"{turns.max():.2f} turns; ticks along the top: jumps of over ½ winding between consecutive "
                     f"points; bands: within ¼ and ½ winding", fontsize=11, loc="left")
        below = offset_copy(ax.transAxes, fig=fig, y=-40, units="points")  # under the tick labels and axis label
        ax.legend(loc="upper left", bbox_to_anchor=(0, 0), bbox_transform=below, fontsize=10, frameon=False)
        ax.grid(axis="x", color="0.85", lw=0.5)
        ax.tick_params(labelsize=10)
        ax.set_xlabel("turns along the line, round the umbilicus from its first point", fontsize=10)
    fig.suptitle("PHerc. 0332: a fit's winding number along hand-traced lines (one sheet each), turns taken out, "
                 "minus the line's median", fontsize=12)
    fig.savefig(args.out)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
