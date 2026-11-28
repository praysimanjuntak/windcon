"""Do two spiral fits draw the same surfaces, whatever numbers they give them?

compare_with_reference.py asks whether a fit has the reference's winding numbers after one offset for the whole fit.
A fit that follows the same sheets but counts differently in one zone (extra windings near the core, say) fails that
everywhere outside the zone the offset was chosen in. This reads the same cached windings (q and theta of each fit on
the grid of scan nodes, written by compare_with_reference.py) and asks two weaker questions per node:

  same surfaces    |D - round(D)| < 1/4, with D = q_run - q_ref + round((theta_run - theta_ref) / 2 pi): the fit's
                   winding surfaces coincide with surfaces of the reference to a quarter winding, under any numbering.
                   Two unrelated fits score 50 %.
  locally constant |D - m| < 1/4 and < 1/2, with m the median of D over the node's cell (a 25-voxel ring of radius
                   about the axis, one of 16 sectors, one grid slice): the numbering differs from the reference's by a
                   constant near the node. A zone where the two fits count differently lowers it.

    local_agreement.py --cache <dir> --grid <grid name> --umbilicus <umbilicus.json> --reference <checkpoint or sha> \
        --run <label> <checkpoint or sha> [--run ...] --out <name> [--by-angle] [--by-height]
                                                                                 writes <name>.json and <name>.md

A fit is named by its checkpoint file (its sha256 is computed) or by the first characters of the sha256 in the cache
file's name. Two tables are always in the json and are printed on request:

  --by-angle   the median of D by 100-voxel ring and 45-degree sector: when a ring's sectors differ, the two fits
               count different numbers of windings from the axis on different sides of the scroll;
  --by-height  the median of D by grid slice and radius band, and the whole numbers the nodes between radius 400 and
               700 round to: when the median moves along z, the surfaces of one fit pass from one sheet of the other
               to the next along the scroll. The reference may be any fit: two fits without annotation show each
               other's steps this way, with no truth.

CPU only; under a minute per fit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

BANDS = ((0, 100), (100, 230), (230, 400), (400, 700), (700, 1000), (1000, None))
RING = 25
SECTORS = 16
ANGLE_RING = 100  # the ring width and the sector count of the --by-angle table
ANGLE_SECTORS = 8
MIDDLE = (400, 700)  # the band whose nodes' whole numbers the --by-height table lists


def sha_of(name: str) -> str:
    path = Path(name)
    if not path.is_file():
        return name
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def windings(cache: Path, grid: str, name: str) -> dict[str, np.ndarray]:
    sha = sha_of(name)
    found = sorted(cache.glob(f"winding_{sha[:16]}*_{grid}.npz")) or sorted(cache.glob(f"winding_{sha}*_{grid}.npz"))
    if len(found) != 1:
        raise SystemExit(f"{name}: {len(found)} cache files for sha {sha[:16]} and grid {grid} in {cache}")
    data = np.load(found[0])
    return {"q": data["q"].astype(np.float64), "theta": data["theta"].astype(np.float64), "file": found[0].name}


def axis_yx(path: Path, z: np.ndarray) -> np.ndarray:
    """The umbilicus (y, x) at heights z: its control points ({"x", "y", "z"} in the fit's voxels), linear between."""
    points = json.loads(path.read_text())["control_points"]
    height = np.array([point["z"] for point in points], dtype=np.float64)
    order = np.argsort(height)
    across = np.array([[point["y"], point["x"]] for point in points], dtype=np.float64)[order]
    return np.stack([np.interp(z, height[order], across[:, 0]), np.interp(z, height[order], across[:, 1])], axis=1)


def shares(values: np.ndarray) -> dict[str, float]:
    if not len(values):
        return {"nodes": 0}
    return {"nodes": int(len(values)), "lt_quarter": float(np.mean(np.abs(values) < 0.25)),
            "lt_half": float(np.mean(np.abs(values) < 0.5))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--grid", required=True, help="the grid's name, as in grid_<name>.npz")
    parser.add_argument("--umbilicus", type=Path, required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--run", nargs=2, action="append", required=True, metavar=("LABEL", "CHECKPOINT"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--by-angle", action="store_true",
                        help="also print, per run, the median difference by radius ring and angle sector")
    parser.add_argument("--by-height", action="store_true",
                        help="also print, per run, the median difference by grid slice and radius band")
    args = parser.parse_args()

    grid = np.load(args.cache / f"grid_{args.grid}.npz")
    step = int(grid["yxstep"])
    z = grid["zs"][grid["iz"]].astype(np.float64)
    y, x = grid["j"].astype(np.float64) * step, grid["i"].astype(np.float64) * step
    centre = axis_yx(args.umbilicus, z)
    radius = np.hypot(y - centre[:, 0], x - centre[:, 1])
    angle = np.arctan2(y - centre[:, 0], x - centre[:, 1])
    cell = (grid["iz"].astype(np.int64) * 100_000 + (radius // RING).astype(np.int64) * SECTORS
            + ((angle + np.pi) / (2 * np.pi) * SECTORS).astype(np.int64).clip(0, SECTORS - 1))
    reference = windings(args.cache, args.grid, args.reference)
    report = {"grid": args.grid, "nodes": int(len(z)), "reference": reference["file"], "ring_voxels": RING,
              "sectors": SECTORS, "runs": {}}
    rows = []
    for label, name in args.run:
        run = windings(args.cache, args.grid, name)
        difference = run["q"] - reference["q"] + np.round((run["theta"] - reference["theta"]) / (2 * np.pi))
        ok = np.isfinite(difference)
        d, r, c = difference[ok], radius[ok], cell[ok]
        order = np.argsort(c, kind="stable")
        starts = np.flatnonzero(np.r_[True, c[order][1:] != c[order][:-1]])
        medians = np.empty(len(d))
        for begin, end in zip(starts, np.r_[starts[1:], len(d)], strict=True):
            members = order[begin:end]
            medians[members] = np.median(d[members])
        to_surface, to_cell = d - np.round(d), d - medians
        entry = {"file": run["file"], "nodes": int(ok.sum()), "bands": {}}
        for low, high in BANDS:
            pick = (r >= low) & (r < (high or np.inf))
            key = f"{low}-{high or 'end'}"
            entry["bands"][key] = {"same_surfaces": shares(to_surface[pick]), "locally_constant": shares(to_cell[pick]),
                                   "median_difference": float(np.median(d[pick])) if pick.any() else None}
        entry["all"] = {"same_surfaces": shares(to_surface), "locally_constant": shares(to_cell)}
        # The median difference by ring and angle sector (all slices pooled). A fit that has the reference's
        # surfaces under another numbering has one value per ring; a spread across the sectors of a ring means the
        # two fits count a different number of windings from the axis to that radius on different sides.
        sector = ((angle[ok] + np.pi) / (2 * np.pi) * ANGLE_SECTORS).astype(np.int64).clip(0, ANGLE_SECTORS - 1)
        ring = (r // ANGLE_RING).astype(np.int64)
        by_angle = {}
        for index in range(int(ring.max()) + 1):
            in_ring = ring == index
            row = [float(np.median(d[in_ring & (sector == s)])) if (in_ring & (sector == s)).sum() >= 200 else None
                   for s in range(ANGLE_SECTORS)]
            by_angle[f"{index * ANGLE_RING}-{(index + 1) * ANGLE_RING}"] = row
        entry["by_angle"] = {"ring_voxels": ANGLE_RING, "sectors": ANGLE_SECTORS,
                             "sector_centres_deg": [(s + 0.5) * 360 / ANGLE_SECTORS - 180 for s in range(ANGLE_SECTORS)],
                             "median_difference": by_angle}
        # The median difference by grid slice and band, and the two whole numbers most nodes of the middle band round
        # to. A fit whose surfaces pass from one sheet of the reference to the next along z shows a median that moves.
        slice_of = grid["iz"][ok]
        by_slice = np.argsort(slice_of, kind="stable")
        bounds = np.searchsorted(slice_of[by_slice], np.arange(len(grid["zs"]) + 1))
        by_height = {"z": [int(value) for value in grid["zs"]],
                     "median_difference": {f"{low}-{high or 'end'}": [] for low, high in BANDS},
                     "middle_band": f"{MIDDLE[0]}-{MIDDLE[1]}", "middle_whole_numbers": []}
        for begin, end in zip(bounds[:-1], bounds[1:], strict=True):
            d_here, r_here = d[by_slice[begin:end]], r[by_slice[begin:end]]
            for low, high in BANDS:
                values = d_here[(r_here >= low) & (r_here < (high or np.inf))]
                by_height["median_difference"][f"{low}-{high or 'end'}"].append(
                    float(np.median(values)) if len(values) >= 200 else None)
            whole, counts = np.unique(np.round(d_here[(r_here >= MIDDLE[0]) & (r_here < MIDDLE[1])]).astype(np.int64),
                                      return_counts=True)
            top = sorted(np.argsort(counts)[::-1][:2])
            by_height["middle_whole_numbers"].append(
                {f"{int(whole[i]):+d}": float(counts[i] / counts.sum()) for i in top})
        entry["by_height"] = by_height
        report["runs"][label] = entry
        cells = [entry["all"]] + [entry["bands"][f"{low}-{high or 'end'}"] for low, high in BANDS]
        rows.append((label, "same surfaces, within 1/4",
                     [f"{100 * cell_['same_surfaces'].get('lt_quarter', float('nan')):.1f}" for cell_ in cells]))
        rows.append((label, "locally constant, within 1/4 / 1/2",
                     [f"{100 * cell_['locally_constant'].get('lt_quarter', float('nan')):.1f} / "
                      f"{100 * cell_['locally_constant'].get('lt_half', float('nan')):.1f}" for cell_ in cells]))
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1))
    heads = ["all"] + [f"r {low}-{high or 'end'}" for low, high in BANDS]
    lines = [f"Nodes: {report['nodes']:,}; cells: {RING}-voxel rings x {SECTORS} sectors x grid slices; "
             f"reference {reference['file']}. Shares in %.", "",
             "| fit | measure | " + " | ".join(heads) + " |", "|---|---|" + "---|" * len(heads)]
    lines += [f"| {label} | {measure} | " + " | ".join(values) + " |" for label, measure, values in rows]
    if args.by_angle:
        for label, entry in report["runs"].items():
            table = entry["by_angle"]
            lines += ["", f"{label}: median winding difference by radius ring and angle sector (sector centres in "
                      "degrees, atan2(y, x) about the axis); last column: largest minus smallest of the ring.", "",
                      "| ring | " + " | ".join(f"{c:+.0f}" for c in table["sector_centres_deg"]) + " | spread |",
                      "|---|" + "---|" * (ANGLE_SECTORS + 1)]
            for name, row in table["median_difference"].items():
                known = [value for value in row if value is not None]
                if len(known) < 2:
                    continue
                cells = " | ".join("" if value is None else f"{value:+.2f}" for value in row)
                lines.append(f"| {name} | {cells} | {max(known) - min(known):.2f} |")
    if args.by_height:
        for label, entry in report["runs"].items():
            table = entry["by_height"]
            lines += ["", f"{label}: median winding difference by grid slice and radius band; last column: the share of "
                      f"the nodes between radius {MIDDLE[0]} and {MIDDLE[1]} at the two whole numbers most of them "
                      "round to.", "",
                      "| z | " + " | ".join(f"r {name}" for name in table["median_difference"]) + " | middle zone |",
                      "|---|" + "---|" * (len(table["median_difference"]) + 1)]
            for k, height in enumerate(table["z"]):
                cells = " | ".join("" if row[k] is None else f"{row[k]:+.2f}" for row in table["median_difference"].values())
                whole = ", ".join(f"{name}: {100 * share:.0f} %" for name, share in table["middle_whole_numbers"][k].items())
                lines.append(f"| {height} | {cells} | {whole} |")
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
