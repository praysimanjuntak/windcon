#!/usr/bin/env python3
"""How many of the team's annotated fibres does an annotation-free PHerc. 0332 fit need to get the winding numbers
right? One table and one chart from compare_with_reference.py's outputs, one run per number of fibres used.

For each --run LABEL FIBRES SERIES it reads <compare-dir>/<LABEL>__vs__<reference>.json (compare_with_reference.py
against the team's s1 checkpoint; --no-grid is enough for everything but the radius columns, which need its dense
grid) and takes, in the z window --window:
  held anchors   the team's held records (never an input of any arm), scored by the team's frozen scorer
                 (s1_score.score_anchors): correct as defined, after the run's best whole-number offset k, and
                 median-centred; and the held fibres' consistency (share of a fibre's records within 1/2 winding of
                 the fibre's own median of q + theta/2pi - w_cont, pooled over fibres with >= 20 records; fibres above
                 90 %);
  train anchors  correct as defined (the arms read these records: an input, not a test);
  lines          the 51 hand-traced lines' points in the window by slice_eval.score's rule: within 1/4 and 1/2
                 winding, jumps per 1,000 points;
  radius         D = q_run - q_team (angle-cut corrected) at radius 230, 400, 700 and 1000 voxels (median of the
                 25-voxel ring nearest each radius), when the JSON holds the dense comparison.
The reference (team s1, every annotation) is read from the same files and must be identical in all of them.

    anchor_curve.py --compare-dir DIR --run T1r36_s1 0 rays --run T1_s1 0 "no rays" ... --out PREFIX
writes PREFIX.md (the table), PREFIX.json (the numbers) and PREFIX.png (held anchors correct against fibres used,
the team's fit as a horizontal line). Standard library, numpy and matplotlib only; no GPU, no model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RADII = ("230", "400", "700", "1000")
READINGS = (("as_defined", "as defined", "-", "o"), ("best_offset", "after best offset", "--", "s"),
            ("median_centred", "median-centred", ":", "^"))
SERIES_COLOURS = {"rays": "tab:blue", "no rays": "tab:orange", "control": "tab:gray"}


def pct(x) -> str:
    return "" if x is None else f"{100 * x:.1f}"


def num(x, fmt="+.2f") -> str:
    return "" if x is None else format(x, fmt)


def row_of(fit: dict, dense: dict | None) -> dict:
    held, train, lines = fit["anchors"]["held"], fit["anchors"]["train"], fit["lines"]
    cons = held["fibre_consistency"]["continuous"]
    out = dict(k=fit["anchor_offset"],
               held={r: held[r]["correct_fraction"] for r, *_ in READINGS},
               held_records=held["as_defined"]["evaluated"], held_fibres=held["as_defined"]["n_fibers"],
               held_consistency=cons["pooled_share"], held_consistency_fibres=cons["fibres"],
               held_consistency_above_90=cons["fibres_above_90"],
               train_as_defined=train["as_defined"]["correct_fraction"], train_records=train["as_defined"]["evaluated"],
               f025=lines.get("f025"), f05=lines.get("f05"), jumps_per_1k=lines.get("jumps_per_1k"),
               line_points=lines.get("scored"), lines=lines.get("lines"))
    if dense is not None:
        out.update(D={r: dense["departure"]["median_at"][r] for r in RADII}, dense_k=dense["offset"],
                   dense_within_half=dense["all"]["within_half"], dense_nodes=dense["nodes"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--compare-dir", type=Path, required=True)
    ap.add_argument("--reference-label", default="team_s1")
    ap.add_argument("--window", default="2500-3500")
    ap.add_argument("--run", nargs=3, action="append", required=True, metavar=("LABEL", "FIBRES", "SERIES"),
                    help="a compare_with_reference.py label, the number of annotated fibres its anchors came from, "
                         "and its series (e.g. 'rays', 'no rays', 'control')")
    ap.add_argument("--out", type=Path, required=True, help="output prefix")
    a = ap.parse_args()

    rows, reference, sources = [], None, {}
    for label, fibres, series in a.run:
        path = a.compare_dir / f"{label}__vs__{a.reference_label}.json"
        d = json.loads(path.read_text())
        fits = d["windows"][a.window]["fits"]
        row = dict(label=label, fibres=int(fibres), series=series, source=str(path),
                   checkpoint_sha256=d["run"]["sha256"], **row_of(fits[label], d.get("dense")))
        rows.append(row)
        ref = row_of(fits[a.reference_label], None)
        # The train set may differ per run (an anchored run is compared on the train records it did not read), and
        # the reference's offset is chosen on both sets: only the held records' readings and the lines must agree.
        same = ("held", "held_records", "held_consistency", "held_consistency_above_90", "f025", "f05", "jumps_per_1k")
        if reference is None:
            reference, sources["reference_from"] = ref, str(path)
        elif any(ref[key] != reference[key] for key in same):
            raise SystemExit(f"{path}: the reference's numbers differ from {sources['reference_from']}")
    rows.sort(key=lambda r: (r["series"], r["fibres"], r["label"]))

    head = ("| run | series | fibres used | k | held correct: as defined / best offset / median-centred (%) | "
            "held fibre consistency (%) (fibres > 90 %) | train correct as defined (%) | lines <1/4 / <1/2 (%) | "
            "jumps per 1,000 | D at r 230 / 400 / 700 / 1000 (windings) |")
    table = [head, "|" + "---|" * 10]
    for r in rows:
        d = r.get("D")
        radius = " / ".join(num(d[x]) for x in RADII) if d else "(no dense grid)"
        table.append(
            f"| {r['label']} | {r['series']} | {r['fibres']} | {r['k']:+d} | "
            f"{' / '.join(pct(r['held'][x]) for x, *_ in READINGS)} | "
            f"{pct(r['held_consistency'])} ({r['held_consistency_above_90']} of {r['held_consistency_fibres']}) | "
            f"{pct(r['train_as_defined'])} | {pct(r['f025'])} / {pct(r['f05'])} | {num(r['jumps_per_1k'], '.2f')} | "
            f"{radius} |")
    ref = reference
    table.append(
        f"| {a.reference_label} (all annotations) | team | 172 (all train) | {ref['k']:+d} | "
        f"{' / '.join(pct(ref['held'][x]) for x, *_ in READINGS)} | {pct(ref['held_consistency'])} "
        f"({ref['held_consistency_above_90']} of {ref['held_consistency_fibres']}) | {pct(ref['train_as_defined'])} | "
        f"{pct(ref['f025'])} / {pct(ref['f05'])} | {num(ref['jumps_per_1k'], '.2f')} | 0 by definition |")
    notes = [
        "",
        f"z window {a.window}: {rows[0]['held_records']} held records of {rows[0]['held_fibres']} fibres, "
        f"{rows[0]['lines']} lines / {rows[0]['line_points']:,} points; train records per run: "
        + ", ".join(f"{r['label']} {r['train_records']:,}" for r in rows) + ". "
        "k = the run's best whole-number offset of the anchors; D = q_run - q_team at the radius (0 = the team's "
        "numbering). Held records are never an input; the train records are whatever each comparison was given "
        "(all train records, or those of the fibres outside an anchored run's subset).",
    ]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".md").write_text("\n".join(table + notes) + "\n")
    a.out.with_suffix(".json").write_text(json.dumps(dict(window=a.window, reference_label=a.reference_label,
                                                          reference=reference, runs=rows, **sources), indent=1) + "\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    for series in sorted({r["series"] for r in rows}):
        part = sorted((r for r in rows if r["series"] == series), key=lambda r: r["fibres"])
        colour = SERIES_COLOURS.get(series, "tab:green")
        x = [r["fibres"] for r in part]
        for key, name, style, marker in READINGS:
            ax.plot(x, [100 * r["held"][key] for r in part], linestyle=style if len(part) > 1 else "none",
                    marker=marker, color=colour, label=f"{series}: {name}")
    ax.axhline(100 * ref["held"]["as_defined"], color="black", linewidth=1.2,
               label=f"team s1, every annotation: as defined ({pct(ref['held']['as_defined'])} %)")
    ticks = sorted({r["fibres"] for r in rows})
    ax.set_xticks(ticks)
    ax.set_xlabel("annotated train fibres whose anchors the fit reads")
    ax.set_ylabel(f"held anchors correct (%), z {a.window}")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="center right")
    ax.set_title("PHerc. 0332: held winding anchors against annotation used", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out.with_suffix(".png"))
    print("\n".join(table + notes))
    print(f"wrote {a.out.with_suffix('.md')}, {a.out.with_suffix('.json')}, {a.out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
