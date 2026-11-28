#!/usr/bin/env python3
"""A PHerc. 0332 fit beside the Scroll Prize team's published fits, line by line and fibre by fibre, scored with the
team's own published scorer: eval/frozen_s1_scorer/s1_score.py of the PHerc0332 spiral dataset (with
slice_eval_frozen.py and slice_eval.py; sha256 equal to work/s1/s1_score.py, work/slice_eval_frozen.py and
work/slice_eval.py of eval/frozen_source_s1_f327248db2c1f694.tar.zst), imported unchanged from <team>/, the folder
fetch_team_scorer.sh fills; only slice_eval.D, the folder holding dataset/umbilicus.json, is pointed at <team>/D. The
model is the pin's (SPIRAL_ROOT = villa/spiral-fitting at 5a4388f), as for every fit of ours.

Slice lines: s1_score.slice_window (= slice_eval_frozen.score_frozen) for the windows of the team's score files (all,
z1900_2900, z2902_5098, z3350_4300). Per line: points in the window, inside (z_begin + 2 <= z < z_end - 2 of OUR fit),
scored (inside and within 3 windings of the line's median), n025, n05, jumps. The team pools a window over the lines
with inside >= 200 (s1_score.slice_stats); so do we. Beside each team fit both sides are pooled over exactly the lines
both count (inside >= 200 on both sides; the team's fits cover z 690-8395, so on theirs every line with 200 points in
the window counts), f025 = sum n025 / sum scored, f05 likewise, jumps per 1,000 = 1000 sum jumps / sum scored, and the
lines on which our share is the larger are counted. A team window none of whose lines has 2 or more points in
[z_begin + 2, z_end - 2) of our fit is reported as having no line and not passed to score_frozen (it evaluates a line
only with 2 such points, and with none at all it fails on an empty array).

Anchors: s1_score.score_anchors on anchors_{train,held}_records.json (the files the team scored: sha256 checked).
Records with z in [z_begin, z_end) of our fit are evaluated: t = round(w_cont - phi/2pi), rho = w_cont - phi/2pi - t,
accepted iff |rho| <= 0.4, off iff not finite, not accepted or |q - t| >= 0.5 with q = shifted radius / dr;
correct_fraction = 1 - pooled off rate; equal_fiber_off_rate = mean over fibres of off / evaluated;
legacy_median_centred = mean(|dev - median(dev)| < 0.5), dev = q - w_cont. Our fits carry no absolute winding number,
so three readings: (i) as defined; (ii) with q + k for the one whole number k that makes the most records of both
sets correct (s1_score.anchor_rule applied to q + k); (iii) legacy_median_centred. The team's fits are read from their
per-fibre counts (evaluated, off) on the fibres whose records all lie in our z range; ours on the same fibres.

    cd <villa>/spiral-fitting && SPIRAL_ROOT=$PWD .venv/bin/python score332_vs_team.py <run dir> --team <team dir> \
        --out <prefix>     # writes <prefix>.json and <prefix>.md
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import sys
from pathlib import Path

LINES = "slice_lines/PHerc0332_vcslices.volpkg.json"
FITS = {  # file stem in <team>/scores -> label
    "MSEM6_s1": "team MSEM6 s1 (villa main, all annotations)",
    "MSEM6_s2": "team MSEM6 s2",
    "ref81_s1": "team #81 s1 (2026-11-03)",
    "refM6_s1": "team M6 s1",
    "refM8_s1": "team M8 s1",
}
MIN_POINTS = 200


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def team_modules(team: Path):
    """The team's scorer modules, unchanged; slice_eval.D pointed at <team>/D."""
    os.environ["WORK_ROOT"] = str(team)  # s1_score puts WORK_ROOT (slice_eval, slice_eval_frozen) on sys.path
    sys.path.insert(0, str(team))
    import s1_score as T  # noqa: E402  (sets CUDA_VISIBLE_DEVICES='' and its own thread count)
    import slice_eval as S
    import slice_eval_frozen as SF
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    S.D = str(team / "D")
    assert Path(S.D, "dataset/umbilicus.json").exists(), S.D
    return T, S, SF


def pool(rows: list[dict]) -> dict:
    scored = sum(r["scored"] for r in rows)
    if not scored:
        return {"lines": len(rows), "scored": 0, "points": sum(r["points"] for r in rows),
                "f025": None, "f05": None, "jumps_per_1k": None}
    return {"lines": len(rows), "scored": scored, "points": sum(r["points"] for r in rows),
            "f025": sum(r["n025"] for r in rows) / scored, "f05": sum(r["n05"] for r in rows) / scored,
            "jumps_per_1k": 1000.0 * sum(r["jumps"] for r in rows) / scored}


def share(row: dict, key: str):
    return row[key] / row["scored"] if row["scored"] else None


def compare_lines(ours: dict | None, theirs: dict) -> dict:
    """Both sides pooled over the lines both count (inside >= 200 on both sides)."""
    mine = {r["seq"]: r for r in (ours or {}).get("per_line", []) if r["inside"] >= MIN_POINTS}
    team = {r["seq"]: r for r in theirs["per_line"] if r["inside"] >= MIN_POINTS}
    both = sorted(set(mine) & set(team))
    out = {"lines": both, "ours": pool([mine[s] for s in both]), "theirs": pool([team[s] for s in both])}
    for key in ("n025", "n05"):
        a = [(share(mine[s], key), share(team[s], key)) for s in both]
        out[f"ours_above_{key}"] = sum(1 for x, y in a if x is not None and y is not None and x > y)
        out[f"ties_{key}"] = sum(1 for x, y in a if x is not None and y is not None and x == y)
    return out


def anchor_arrays(T, recs: list[dict], model, ck: dict):
    """phi, q, w_cont of the records in [z_begin, z_end): the first lines of s1_score.score_anchors."""
    import numpy as np
    import torch

    t_fn, dr = model
    z = np.array([r["p"][2] for r in recs])
    inz = (z >= ck["z_begin"]) & (z < ck["z_end"])
    pts = torch.tensor(np.array([r["p"][::-1] for r in recs], np.float32)[inz])
    with torch.inference_mode():
        sp = (torch.cat([t_fn(pts[i:i + 20000]) for i in range(0, len(pts), 20000)])
              if len(pts) else torch.zeros((0, 3)))
        phi, _, shifted = T.sample_spiral.get_theta_and_radii(sp[:, 1:], dr)
        q = (shifted / dr).numpy()
        phi = phi.numpy()
    w = np.array([r["w_cont"] for r in recs], np.float64)[inz]
    names = np.array([r["source_fiber"] for r in recs])
    return inz, phi, q, w, names


def fibre_counts(T, names, inz, phi, q, w, k: int = 0) -> dict:
    """Per fibre as s1_score.score_anchors counts them, with q + k."""
    _, _, _, off, nonfinite, rejected = T.anchor_rule(phi, q + k, w)
    evaluated_names = names[inz]
    fibres = {}
    for f in sorted(set(names.tolist())):
        m = evaluated_names == f
        total = int((names == f).sum())
        fibres[f] = {"records": total, "outside_z": total - int(m.sum()), "evaluated": int(m.sum()),
                     "off": int(off[m].sum()), "rejected": int(rejected[m].sum()), "nonfinite": int(nonfinite[m].sum())}
    return fibres


def legacy(q, w, mask=None) -> float | None:
    import numpy as np

    q = np.asarray(q, np.float64)
    if mask is not None:
        q, w = q[mask], w[mask]
    fin = np.isfinite(q) & np.isfinite(w)
    dev = q[fin] - w[fin]
    return float(np.mean(np.abs(dev - np.median(dev)) < 0.5)) if len(dev) else None


def subset_stats(fibres: dict, names: list[str]) -> dict:
    ev = [fibres[f] for f in names if fibres[f]["evaluated"] > 0]
    n = sum(f["evaluated"] for f in ev)
    o = sum(f["off"] for f in ev)
    return {"fibres": len(ev), "evaluated": n, "off": o, "correct_fraction": 1 - o / n if n else None,
            "equal_fiber_off_rate": sum(f["off"] / f["evaluated"] for f in ev) / len(ev) if ev else None}


def scored_lines(lines, ck: dict, z0f: float, z1f: float) -> int:
    """Lines of a window that score_frozen evaluates: 2 or more of their points in the window lie in
    [z_begin + 2, z_end - 2) of the run (slice_eval_frozen.score_frozen: `if inside.sum() >= 2`)."""
    zb, ze = ck["z_begin"], ck["z_end"]
    count = 0
    for _, zyx in lines:
        z = zyx[:, 0]
        z = z[(z >= z0f) & (z < z1f)]
        count += int(((z >= zb + 2) & (z < ze - 2)).sum() >= 2)
    return count


def pct(x, digits=1):
    return "-" if x is None else f"{100 * x:.{digits}f}"


def num(x, digits=2):
    return "-" if x is None else f"{x:.{digits}f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--team", type=Path, required=True, help="the folder fetch_team_scorer.sh filled")
    ap.add_argument("--lines", type=Path, help=f"default: <team>/{LINES}")
    ap.add_argument("--train-records", type=Path, help="default: <team>/anchors/anchors_train_records.json")
    ap.add_argument("--held-records", type=Path, help="default: <team>/anchors/anchors_held_records.json")
    ap.add_argument("--step", type=int, default=8)
    ap.add_argument("--offsets", type=int, default=40, help="whole-number offsets k searched: -N..N")
    ap.add_argument("--out", type=Path, required=True, help="prefix of the .json and .md outputs")
    args = ap.parse_args()
    args.team = args.team.resolve()
    args.lines = args.lines or args.team / LINES
    args.train_records = args.train_records or args.team / "anchors/anchors_train_records.json"
    args.held_records = args.held_records or args.team / "anchors/anchors_held_records.json"

    T, S, SF = team_modules(args.team)
    import numpy as np
    import torch

    run = args.run.resolve()
    ck = S.load_checkpoint_cpu(str(run / "checkpoint_fitted.ckpt"))
    cached = functools.lru_cache(maxsize=1)(lambda p: ck)
    SF.load_checkpoint_cpu = lambda p: cached(str(p))  # as s1_score.main: one load for every window
    lines = S.load_lines(str(args.lines), args.step)
    windows = {k: T.slice_window(str(run), lines, ck, *z) if scored_lines(lines, ck, *z) else None
               for k, z in T.WINDOWS.items()}
    report = {"run": str(run), "z_begin": int(ck["z_begin"]), "z_end": int(ck["z_end"]),
              "completed_steps": ck.get("completed_iterations"), "scorer": {
                  f: sha256(args.team / f) for f in ("s1_score.py", "slice_eval_frozen.py", "slice_eval.py")},
              "slice": {"lines_dir": str(args.lines), "step": args.step, "lines_loaded": len(lines),
                        "windows": windows,
                        "windows_without_lines": [k for k, v in windows.items() if v is None]}}
    team = {}
    for stem, label in FITS.items():
        path = args.team / "scores" / f"{stem}.json"
        if path.exists():
            team[stem] = json.loads(path.read_text())
    report["team_files"] = {stem: str(args.team / "scores" / f"{stem}.json") for stem in team}

    compare = {}
    for name in T.WINDOWS:
        compare[name] = {stem: compare_lines(windows[name], d["slice"]["windows"][name]) for stem, d in team.items()}
    report["compare_lines"] = compare

    # anchors
    m = T.fsc._build_model(ck, T.fsc._checkpoint_config(ck), T.fsc.Path(f"{S.D}/dataset/umbilicus.json"),
                           torch.device("cpu"))
    model = (m.get_slice_to_spiral_transform(), m.get_dr_per_winding().detach())
    sets = {}
    for key, path in (("anchors_train", args.train_records), ("anchors_held", args.held_records)):
        recs = json.loads(path.read_text())
        official = T.score_anchors(recs, model, ck)  # the team's function, reading (i) and (iii)
        inz, phi, q, w, names = anchor_arrays(T, recs, model, ck)
        mine0 = fibre_counts(T, names, inz, phi, q, w, 0)
        assert mine0 == official["fibers"], f"{key}: per-fibre counts differ from s1_score.score_anchors"
        sets[key] = {"path": str(path), "sha256": sha256(path), "official": official,
                     "arrays": (inz, phi, q, w, names)}
    ks = range(-args.offsets, args.offsets + 1)
    correct = {}
    for k in ks:
        total = 0
        for key, s in sets.items():
            inz, phi, q, w, names = s["arrays"]
            _, _, _, off, _, _ = T.anchor_rule(phi, q + k, w)
            total += int((~off).sum())
        correct[k] = total
    best = max(ks, key=lambda k: (correct[k], -abs(k)))
    report["anchors"] = {"offset_k": best, "correct_records_by_k": {str(k): v for k, v in correct.items() if v}}
    for key, s in sets.items():
        inz, phi, q, w, names = s["arrays"]
        official = s["official"]
        at_k = fibre_counts(T, names, inz, phi, q, w, best)
        stats_k = T.anchor_stats(at_k)
        whole = [f for f, c in official["fibers"].items() if c["outside_z"] == 0 and c["evaluated"] > 0]
        in_whole = np.isin(names[inz], whole)
        per_set_best = max(ks, key=lambda k: (int((~T.anchor_rule(phi, q + k, w)[3]).sum()), -abs(k)))
        block = {
            "records_file": s["path"], "records_sha256": s["sha256"],
            "records": len(names), "in_range": official["evaluated"], "fibres_in_range": official["n_fibers"],
            "i": {"correct_fraction": official["correct_fraction"],
                  "equal_fiber_off_rate": official["equal_fiber_off_rate"],
                  "rejected": official["rejected"], "nonfinite": official["nonfinite"]},
            "ii": {"k": best, "correct_fraction": stats_k["correct_fraction"],
                   "equal_fiber_off_rate": stats_k["equal_fiber_off_rate"], "best_k_of_this_set_alone": per_set_best},
            "iii": {"legacy_median_centred": official["legacy_median_centred"]},
            "wholly_inside": {
                "fibres": whole,
                "ours_i": subset_stats(official["fibers"], whole),
                "ours_ii": subset_stats(at_k, whole),
                "ours_iii": legacy(q, w, in_whole),
                "team": {},
            },
            "per_fibre": {"i": official["fibers"], "ii": at_k},
        }
        for stem, d in team.items():
            t = d[key]
            same = t["records_sha256"] == s["sha256"]
            block["wholly_inside"]["team"][stem] = dict(subset_stats(t["fibers"], whole), same_records=same)
            block.setdefault("team_whole_scroll", {})[stem] = {
                k2: t[k2] for k2 in ("evaluated", "n_fibers", "correct_fraction", "equal_fiber_off_rate",
                                     "legacy_median_centred")}
        report["anchors"][key] = block

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    md = render(report, team)
    args.out.with_suffix(".md").write_text(md)
    print(md)


def render(report: dict, team: dict) -> str:
    z0, z1 = report["z_begin"], report["z_end"]
    out = [f"# {Path(report['run']).name} (z {z0}-{z1}, {report['completed_steps']} steps) beside the team's fits",
           "",
           "Slice lines, the team's scorer (s1_score.slice_window). Each row pools both sides over the lines both count "
           "(200 or more points inside the fit on both sides); 'above' = lines on which our share is the larger.",
           "",
           "| window | fit | lines | points ours / theirs | <1/4 ours / theirs | <1/2 ours / theirs "
           "| jumps per 1,000 ours / theirs | lines ours above: <1/4, <1/2 |",
           "|---|---|---|---|---|---|---|---|"]
    for name, w in report["slice"]["windows"].items():
        if w is None:
            out.append(f"| {name} | ours: no line of this window has 2 or more points in z [{z0 + 2}, {z1 - 2}) "
                       "| 0 | | | | | |")
            continue
        counted = pool([r for r in w["per_line"] if r["inside"] >= MIN_POINTS])
        out.append(f"| {name} | ours, the team's own pooling | {w['lines_f025']} of {w['lines']} | {counted['scored']:,} "
                   f"| {pct(w['f025'])} | {pct(w['f05'])} | {num(w['jumps_per_1k'])} | |")
        if not w["lines_f025"]:
            continue  # no line with 200 points inside the fit: nothing to pool on either side
        for stem, c in report["compare_lines"][name].items():
            a, b = c["ours"], c["theirs"]
            n = len(c["lines"])
            out.append(f"| {name} | {FITS[stem]} | {n} | {a['scored']:,} / {b['scored']:,} "
                       f"| {pct(a['f025'])} / {pct(b['f025'])} | {pct(a['f05'])} / {pct(b['f05'])} "
                       f"| {num(a['jumps_per_1k'])} / {num(b['jumps_per_1k'])} "
                       f"| {c['ours_above_n025']}, {c['ours_above_n05']} of {n} |")
    an = report["anchors"]
    out += ["", f"Anchors, the team's rule (s1_score.score_anchors) on records with z in [{z0}, {z1}). (i) as defined; "
            f"(ii) with the run's one whole-number offset k = {an['offset_k']:+d} (most records of both sets correct); "
            "(iii) legacy median-centred.", "",
            "| records | in range: records / fibres | (i) correct % | (i) equal-fibre off % | (ii) correct % "
            "| (ii) equal-fibre off % | (iii) median-centred % |", "|---|---|---|---|---|---|---|"]
    for key in ("anchors_held", "anchors_train"):
        b = an[key]
        out.append(f"| {key.split('_')[1]} | {b['in_range']:,} / {b['fibres_in_range']} | {pct(b['i']['correct_fraction'])} "
                   f"| {pct(b['i']['equal_fiber_off_rate'])} | {pct(b['ii']['correct_fraction'])} "
                   f"| {pct(b['ii']['equal_fiber_off_rate'])} | {pct(b['iii']['legacy_median_centred'])} |")
    out += ["", "Fibres whose records all lie in the range: ours beside the team's per-fibre counts (correct % / "
            "equal-fibre off %; the team's fits cover z 690-8395).", "",
            "| records | fibres / records | ours (i) | ours (ii) | ours (iii) median-centred % | "
            + " | ".join(FITS[s] for s in team) + " |",
            "|---|---|---|---|---|" + "---|" * len(team)]
    for key in ("anchors_held", "anchors_train"):
        wi = an[key]["wholly_inside"]
        a, b = wi["ours_i"], wi["ours_ii"]
        cells = [f"{pct(t['correct_fraction'])} / {pct(t['equal_fiber_off_rate'])}" + ("" if t["same_records"] else " (other records)")
                 for t in wi["team"].values()]
        out.append(f"| {key.split('_')[1]} | {a['fibres']} / {a['evaluated']:,} "
                   f"| {pct(a['correct_fraction'])} / {pct(a['equal_fiber_off_rate'])} "
                   f"| {pct(b['correct_fraction'])} / {pct(b['equal_fiber_off_rate'])} | {pct(wi['ours_iii'])} | "
                   + " | ".join(cells) + " |")
    out += ["", "The team's fits on every record (whole scroll): correct % / equal-fibre off % / median-centred %.", "",
            "| records | " + " | ".join(FITS[s] for s in team) + " |", "|---|" + "---|" * len(team)]
    for key in ("anchors_held", "anchors_train"):
        cells = [f"{pct(t['correct_fraction'])} / {pct(t['equal_fiber_off_rate'])} / {pct(t['legacy_median_centred'])} "
                 f"({t['evaluated']:,} records, {t['n_fibers']} fibres)"
                 for t in an[key].get("team_whole_scroll", {}).values()]
        out.append(f"| {key.split('_')[1]} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
