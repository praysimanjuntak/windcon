#!/usr/bin/env python3
"""Figure F3: fits of PHerc. 0332 scored per hand-traced line, by line family, against the team's fit.

From per-line score files only: our fits' line_windings.py --out reports (`lines.<name>`: `points`,
`within_a_quarter`, `steps_over_half_a_winding`) and a scores file the Scroll Prize team publishes with its fits
(`slice.windows.all.per_line`: `scored`, `n025`, `jumps`), drawn as a black line. Top: each line's share of points
within a quarter winding of its median (the team's f025); bottom: steps of over half a winding between consecutive
points (jumps) per 1,000 points, on a scale linear below 1 and logarithmic above. Lines are grouped by family
(A 001002-001013 and B 001033-001051 of the window z 2500-3500, one traced sheet each, then any other line the
reports share); the side panels pool each family as the scorers pool, by summing over its lines.

    plot_score_charts.py --scores minimal_s1 lines_minimal_s1.json [--scores LABEL REPORT ...] \
        --reference "team MSEM6 s1" scores_trim.json --out F3.png

The team scores each whole line in its fit's z 690-8395; our reports score the part in the fit's z-range, so lines
that leave it (001002, 001014 and 001033 at z 2500-3500) have fewer points in ours.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FAMILIES = {"A": (1002, 1013), "B": (1033, 1051)}  # the window's two line families, one traced sheet each
FIT_COLOURS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000")


def family(name: str) -> str:
    """Family of a line from the sequence number that ends its name: A, B or other."""
    seq = int(name[-6:])
    return next((f for f, (first, last) in FAMILIES.items() if first <= seq <= last), "other")


def ours(path: Path) -> dict[str, tuple[float, float, float]]:
    """{line: (points, points within a quarter winding, jumps)} from a line_windings.py report."""
    rows = json.loads(path.read_text())["lines"]
    return {name[-6:]: (r["points"], r["within_a_quarter"] * r["points"], r["steps_over_half_a_winding"])
            for name, r in rows.items()}


def teams(path: Path) -> dict[str, tuple[float, float, float]]:
    """The same from the team's scores file."""
    rows = json.loads(path.read_text())["slice"]["windows"]["all"]["per_line"]
    return {r["seq"]: (r["scored"], r["n025"], r["jumps"]) for r in rows}


def pooled(rows: dict, lines: list[str]) -> tuple[float, float]:
    """f025 (%) and jumps per 1,000 points summed over the lines."""
    points, near, jumps = (sum(rows[line][k] for line in lines if line in rows) for k in range(3))
    return 100 * near / points, 1000 * jumps / points


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scores", nargs=2, action="append", required=True, metavar=("LABEL", "REPORT"),
                    help="a fit's line_windings.py --out report")
    ap.add_argument("--reference", nargs=2, metavar=("LABEL", "SCORES"), help="the team's scores_trim.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    fits = [(label, ours(Path(path))) for label, path in args.scores]
    reference = (args.reference[0], teams(Path(args.reference[1]))) if args.reference else None
    shared = sorted(set.union(*(set(rows) for _, rows in fits)))
    groups = [(f, [line for line in shared if family(line) == f]) for f in (*FAMILIES, "other")]
    groups = [(f, lines) for f, lines in groups if lines]
    x, at, ticks = {}, 0.0, []
    for f, lines in groups:
        for line in lines:
            x[line] = at
            ticks.append(line)
            at += 1
        at += 1.5  # gap between families

    fig = plt.figure(figsize=(16, 9.5), dpi=150, layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[4.6, 1.4])
    per_line = (fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0]))
    per_family = (fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1]))
    values = (lambda r: 100 * r[1] / r[0], lambda r: 1000 * r[2] / r[0])  # f025 (%), jumps per 1,000 points
    spread = np.linspace(-0.25, 0.25, len(fits)) if len(fits) > 1 else np.zeros(1)
    for ax, value in zip(per_line, values):
        for (label, rows), colour, shift in zip(fits, FIT_COLOURS, spread):
            for f, lines in groups:
                have = [line for line in lines if line in rows]
                ax.plot([x[line] + shift for line in have], [value(rows[line]) for line in have], "o-", ms=5,
                        lw=0.8, color=colour, label=label if f == groups[0][0] else None)
        if reference:
            label, rows = reference
            for f, lines in groups:
                have = [line for line in lines if line in rows]
                ax.plot([x[line] for line in have], [value(rows[line]) for line in have], "s-", ms=3.5, lw=2.2,
                        color="black", label=label if f == groups[0][0] else None, zorder=1)
        ax.set_xticks([x[line] for line in ticks], ticks, rotation=90, fontsize=8)
        ax.grid(axis="y", color="0.85", lw=0.6)
        ax.set_xlim(-1, at - 1.5)
    for f, lines in groups:
        name = f"family {f}" if f in FAMILIES else "other"
        per_line[0].text((x[lines[0]] + x[lines[-1]]) / 2, 1.0, f"{name} ({len(lines)} line{'s' * (len(lines) > 1)})",
                         transform=per_line[0].get_xaxis_transform(), ha="center", va="bottom", fontsize=10)
    per_line[0].tick_params(labelbottom=False)
    per_line[0].set_ylabel("points within ¼ winding of the line's median (%)", fontsize=11)
    per_line[1].set_ylabel("jumps of over ½ winding per 1,000 points", fontsize=11)
    per_line[1].set_yscale("symlog", linthresh=1)
    per_line[1].set_ylim(0, 2 * per_line[1].get_ylim()[1])
    per_line[1].set_xlabel("line (sequence number)", fontsize=10)
    per_line[0].set_title("per line, family by family", fontsize=11, loc="left", pad=18)

    pools = [(f, lines) for f, lines in groups if f in FAMILIES] + [("all", shared)]
    width = 0.8 / (len(fits) + 1)
    for ax, k in zip(per_family, range(2)):
        for i, (label, rows) in enumerate(fits):
            heights = [pooled(rows, lines)[k] for _, lines in pools]
            bars = ax.bar(np.arange(len(pools)) + (i - (len(fits) - 1) / 2) * width, heights, width,
                          color=FIT_COLOURS[i])
            ax.bar_label(bars, fmt="%.1f", fontsize=8, rotation=90, padding=2)
        if reference:
            for j, (_, lines) in enumerate(pools):
                level = pooled(reference[1], lines)[k]
                ax.plot([j - 0.4, j + 0.4], [level, level], "-", lw=2.2, color="black")
                ax.text(j + 0.4, level, f" {level:.1f}", fontsize=8, va="center")
        ax.set_xticks(range(len(pools)), [f if f == "all" else f"family {f}" for f, _ in pools], fontsize=10)
        ax.set_xlim(-0.6, len(pools) - 0.25)
        ax.grid(axis="y", color="0.85", lw=0.6)
    per_family[0].set_ylim(0, 1.2 * per_family[0].get_ylim()[1])
    per_family[1].set_yscale("symlog", linthresh=1)
    per_family[1].set_ylim(0, 3 * per_family[1].get_ylim()[1])
    per_family[0].set_title("pooled (sum over the lines)", fontsize=11, loc="left", pad=18)
    fig.legend(*per_line[0].get_legend_handles_labels(), loc="outside lower center", ncol=min(4, len(fits) + 1),
               fontsize=10, frameon=False)
    reach = f"; {reference[0]} over each whole line" if reference else ""
    fig.suptitle(f"PHerc. 0332: fits scored on the team's hand-traced lines (line_windings.py, the rule of the team's "
                 f"slice_eval.py){reach}", fontsize=12)
    fig.savefig(args.out)
    first_label, first = fits[0]
    for label, rows in fits + ([reference] if reference else []):
        parts = []
        for f, lines in pools:
            have = [line for line in lines if line in rows]
            share, jumps = ([value(rows[line]) for line in have] for value in values)
            above = sum(values[0](rows[line]) > values[0](first[line]) for line in have if line in first)
            versus = f", above {first_label} on {above} of {len(have)} lines" if rows is not first else ""
            parts.append(f"{f}: f025 {pooled(rows, lines)[0]:.1f} % (per line {min(share):.1f}-{max(share):.1f}"
                         f"{versus}), {pooled(rows, lines)[1]:.2f} jumps per 1,000 (per line {min(jumps):.1f}-"
                         f"{max(jumps):.1f})")
        print(f"{label} -- " + "; ".join(parts))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
