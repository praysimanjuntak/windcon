#!/usr/bin/env python3
"""Check that the files of configs/ compose into the override files our fits were made with, key for key, and,
optionally, that every fit setting in them has the value of the team's published override files.

    check_configs.py <folder>...                                  # run configs, found by name below the folders
    check_configs.py --published <folder>                         # every overrides*.json below it, by content
    check_configs.py <folder>... --team <stage-1.json> <stage-2.json> [--team <stage-1.json> <stage-2.json>]
    check_configs.py <folder>... --villa <villa checkout>         # also: does the pinned fitter accept them?

Each run config named in RUNS is rebuilt with compose_overrides.compose() from the files of configs/ listed there and
the run's own keys (z range, seed; for Paris 4 and 0139 the gradient-magnitude input; for a few runs of "What did not
help" the key they change), then compared with the file of that name: equal, or the keys that differ. A name that is
not found is listed and does not fail the check; a difference does (exit 1), and so does finding no file at all
(exit 2). A file of that name with no key of the composed config (a result file named after its run) is skipped.

The core is not a key of these files. store_from_fit.sh takes it out of the dataset the fit with rays reads
(store_core<R>/ and tracks_core<R>/ in place of the store and the tracks; <dataset>/CORE_RADIUS records R), so one
override file serves a fit with the core in and one with it out: WSrel_Va.json is the first stage of the whole-scroll
fit with the core in (WSrel_Va) and of the recipe's (WSc230_Va); the window fits X1c230 and X2c230 (core out) ran
with the settings of X1rel.json and X2rel.json. No config check can show the core; the dataset can.

--team compares, stage by stage, the keys of team_fit_V{a,b}.json other than the input_use_* inputs (the inputs are
this recipe's choice: tracks and normals only), and every key of team_count_PHerc0332.json and scroll_PHerc0332.json,
with the team's published override files of the two stages, and lists the team's keys that our files leave out.

--villa builds villa's own Config (spiral-fitting/config.py of that checkout, 5a4388f) from every composed config of
RUNS, which refuses unknown keys and invalid values (exit 1 if it refuses one).

--published reads every overrides*.json below a folder (results/annotation_free holds each run's override file as it
ran) and names the composition of RUNS it equals, the z range and the seed aside; for a file that equals none, the
nearest composition and the keys that differ (runs with another input or setting). Such a file does not fail the
check; finding no file does (exit 2).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compose_overrides import compose  # noqa: E402

CONFIGS = HERE / "configs"
STAGES = {"Va": "team_fit_Va", "Vb": "team_fit_Vb"}
RUN_KEYS = ("z_begin", "z_end", "optimizer_random_seed")


def run(z0: int, z1: int, seed: int, **extra) -> dict:
    return {"z_begin": z0, "z_end": z1, "optimizer_random_seed": seed, **extra}


def two_stage(name: str, parts: list[str], keys: dict) -> list[tuple[str, list[str], dict]]:
    """The two stage configs of one run: <name>_Va and <name>_Vb."""
    return [(f"{name}_{stage}", [base, *parts], keys) for stage, base in STAGES.items()]


# Run config name -> (files of configs/ in order, the run's own keys). Names as the configs were named for the fits.
RUNS = [
    # PHerc. 0332, window 1 (z 2500-3500); T1_s2r: seed 2 again, on the rented card
    ("W1_defaults", [("minimal_s1", ["baseline_defaults"], run(2500, 3500, 1))]),
    ("W1_team", two_stage("T1_s1", ["scroll_PHerc0332"], run(2500, 3500, 1))
     + two_stage("T1_s2", ["scroll_PHerc0332"], run(2500, 3500, 2))
     + two_stage("T1_s2r", ["scroll_PHerc0332"], run(2500, 3500, 2))),
    ("W1_rays", two_stage("T1r36_s1", ["rays_w36", "scroll_PHerc0332"], run(2500, 3500, 1))
     + two_stage("T1r36_s2", ["rays_w36", "scroll_PHerc0332"], run(2500, 3500, 2))),
    ("W1_count", two_stage("T0_s1", ["team_count_PHerc0332", "scroll_PHerc0332"], run(2500, 3500, 1))),
    # PHerc. 0332, window 2 (z 3500-4500) and all 51 lines (z 1820-4470)
    ("W2", [("W2min_s1", ["baseline_defaults"], run(3500, 4500, 1))]
     + two_stage("W2T1_s1", ["scroll_PHerc0332"], run(3500, 4500, 1))
     + two_stage("W2T1r36_s1", ["rays_w36", "scroll_PHerc0332"], run(3500, 4500, 1))),
    ("all_lines", two_stage("ALT1_s1", ["scroll_PHerc0332"], run(1820, 4470, 1))
     + two_stage("ALT1r36_s1", ["rays_w36", "scroll_PHerc0332"], run(1820, 4470, 1))),
    # the rays' pair term only (configs/rays_pair36.json, RAYS's default; with the core out, the recipe): first stages
    # on z 2500-3500 and z 3500-4500 (seeds 1 and 2), their second stages, the pair term at 12 and 72, and the whole
    # scroll (seeds 1 and 2 in two stages, seeds 3 and 4 first stages)
    ("pair_term", [("X1rel", ["team_fit_Va", "rays_pair36", "scroll_PHerc0332"], run(2500, 3500, 1)),
                   ("X1rel_Vb", ["team_fit_Vb", "rays_pair36", "scroll_PHerc0332"], run(2500, 3500, 1)),
                   ("X1rel_seed2", ["team_fit_Va", "rays_pair36", "scroll_PHerc0332"], run(2500, 3500, 2)),
                   ("X2rel", ["team_fit_Va", "rays_pair36", "scroll_PHerc0332"], run(3500, 4500, 1)),
                   ("X2rel_Vb", ["team_fit_Vb", "rays_pair36", "scroll_PHerc0332"], run(3500, 4500, 1)),
                   ("X2rel_seed2", ["team_fit_Va", "rays_pair36", "scroll_PHerc0332"], run(3500, 4500, 2)),
                   ("X2rel12", ["team_fit_Va", "rays_pair36", "scroll_PHerc0332"],
                    run(3500, 4500, 1, loss_weight_dense_spacing=12.0)),
                   ("X2rel72", ["team_fit_Va", "rays_pair36", "scroll_PHerc0332"],
                    run(3500, 4500, 1, loss_weight_dense_spacing=72.0))]
     + two_stage("WSrel", ["rays_pair36", "scroll_PHerc0332"], run(690, 8395, 1))
     + two_stage("WSrel_seed2", ["rays_pair36", "scroll_PHerc0332"], run(690, 8395, 2))
     + [(f"WSrel_seed{s}_Va", ["team_fit_Va", "rays_pair36", "scroll_PHerc0332"], run(690, 8395, s)) for s in (3, 4)]),
    # both ray terms (configs/rays_w36.json): the first stage of z 3500-4500 on the rented card, and with a Huber delta
    # of 0.25 on both windows
    ("both_terms", [("X2base", ["team_fit_Va", "rays_w36", "scroll_PHerc0332"], run(3500, 4500, 1))]
     + [(f"{name}{suffix}", [f"team_fit_{stage}", "rays_w36", "scroll_PHerc0332"],
         run(z0, z1, 1, winding_model_huber_delta=0.25))
        for name, z0, z1 in (("X1h25", 2500, 3500), ("X2h25", 3500, 4500))
        for suffix, stage in (("", "Va"), ("_Vb", "Vb"))]),
    # first stages of the windows z 1560-2560 (Y0), 2500-3500 (Y1) and 3500-4500 (Y2): the pair term with seeds 1 to 5,
    # both terms with seeds 1 and 2
    ("window_seeds", [(f"Y{w}{rays_name}_s{s}", ["team_fit_Va", rays, "scroll_PHerc0332"], run(z0, z1, s))
                      for w, (z0, z1) in enumerate(((1560, 2560), (2500, 3500), (3500, 4500)))
                      for rays_name, rays, seeds in (("", "rays_pair36", range(1, 6)), ("w36", "rays_w36", (1, 2)))
                      for s in seeds]),
    # other scrolls: the pin's flow bounds (3200) and first output winding (10)
    ("Paris4", two_stage("P4T1_s1", [], run(9900, 10900, 1, input_use_gradient_magnitude=True))
     + two_stage("P4T1r36_s1", ["rays_w36"], run(9900, 10900, 1))),
    ("0139", two_stage("139T1_s1", [], run(4500, 6000, 1, input_use_gradient_magnitude=False))
     + two_stage("139T1r36_s1", ["rays_w36"], run(4500, 6000, 1))),
]


def load(name: str) -> dict:
    return json.loads((CONFIGS / f"{name}.json").read_text())


def find(folders: list[Path], name: str) -> list[Path]:
    hits: list[Path] = []
    for folder in folders:
        hits += sorted(folder.rglob(f"{name}.json"))
    return hits


def differences(expected: dict, actual: dict) -> list[str]:
    out = []
    for key in sorted(set(expected) | set(actual)):
        a, b = expected.get(key, "<absent>"), actual.get(key, "<absent>")
        if a != b or type(a) is not type(b):  # strict: 1 and true, or 20 and 20.0, count as different
            out.append(f"{key}: composed {json.dumps(a)}, file {json.dumps(b)}")
    return out


def check_runs(folders: list[Path]) -> tuple[int, int, int]:
    found = same = 0
    missing = 0
    for group, entries in RUNS:
        for name, parts, keys in entries:
            composed = compose([load(p) for p in parts], keys)
            configs = []
            for path in find(folders, name):
                actual = json.loads(path.read_text())
                if isinstance(actual, dict) and set(actual) & set(composed):
                    configs.append((path, actual))
                else:  # a result file named after its run (anchors by height, scores): no key of an override file
                    print(f"{group:10s} {name:16s} skipped, not an override file: {path}")
            if not configs:
                print(f"{group:10s} {name:16s} not found")
                missing += 1
                continue
            for path, actual in configs:
                found += 1
                diff = differences(composed, actual)
                per_run = ", ".join(f"{k} {json.dumps(keys[k])}" for k in keys)
                if diff:
                    print(f"{group:10s} {name:16s} DIFFERS ({path}): " + "; ".join(diff))
                else:
                    same += 1
                    print(f"{group:10s} {name:16s} equal, key for key ({len(composed)} keys; "
                          f"= {' + '.join(parts)} + {per_run}) [{path}]")
    return found, same, missing


def check_published(folder: Path) -> tuple[int, int]:
    """Every overrides*.json below the folder against the compositions of RUNS, the z range and the seed aside."""
    settings: dict[str, tuple[str, dict]] = {}
    for _, entries in RUNS:
        for _, parts, keys in entries:
            composed = {k: v for k, v in compose([load(p) for p in parts], keys).items() if k not in RUN_KEYS}
            label = " + ".join(parts) + "".join(f" + {k} {json.dumps(v)}" for k, v in keys.items() if k not in RUN_KEYS)
            settings.setdefault(json.dumps(composed, sort_keys=True), (label, composed))
    paths = sorted(folder.rglob("overrides*.json"))
    same = 0
    for path in paths:
        actual = json.loads(path.read_text())
        ran = {k: v for k, v in actual.items() if k not in RUN_KEYS}
        hit = settings.get(json.dumps(ran, sort_keys=True))  # as strict as differences(): 1 is not true, 20 not 20.0
        if hit:
            same += 1
            print(f"published {path}: = {hit[0]} (z {actual.get('z_begin')}-{actual.get('z_end')}, "
                  f"seed {actual.get('optimizer_random_seed')})")
        else:
            label, composed = min(settings.values(), key=lambda item: len(differences(item[1], ran)))
            keys = [line.split(":")[0] for line in differences(composed, ran)]
            print(f"published {path}: no composition equals it; nearest {label}, {len(keys)} keys differ: "
                  + ", ".join(keys))
    print(f"published override files: {len(paths)} found, {same} equal to a composition of configs/ but for the z "
          f"range and the seed, {len(paths) - same} not")
    return len(paths), same


def check_team(pairs: list[list[Path]]) -> int:
    bad = 0
    ours_by_stage = {stage: compose([load(base), load("team_count_PHerc0332"), load("scroll_PHerc0332")])
                     for stage, base in STAGES.items()}
    for va, vb in pairs:
        for stage, path in (("Va", va), ("Vb", vb)):
            team = json.loads(path.read_text())
            ours = ours_by_stage[stage]
            compared = [k for k in ours if not k.startswith("input_use_") or k == "input_use_outer_shell"]
            wrong = [f"{k}: ours {json.dumps(ours[k])}, team {json.dumps(team.get(k, '<absent>'))}"
                     for k in compared if team.get(k, "<absent>") != ours[k]]
            left_out = sorted(k for k in team if k not in ours and k not in RUN_KEYS)
            status = "DIFFERS: " + "; ".join(wrong) if wrong else "every fit setting has the team's value"
            print(f"team {stage} {path.name}: {len(compared)} keys compared, {status}")
            print(f"  the team's keys our files leave out ({len(left_out)}): {', '.join(left_out)}")
            bad += bool(wrong)
    return bad


def check_villa(villa: Path) -> int:
    """Every composed config of RUNS through villa's Config, which raises on unknown keys and invalid values."""
    sys.path.insert(0, str(villa / "spiral-fitting"))
    from config import Config

    total = bad = 0
    for _, entries in RUNS:
        for name, parts, keys in entries:
            total += 1
            try:
                Config(compose([load(p) for p in parts], keys))
            except (KeyError, ValueError) as err:
                bad += 1
                print(f"villa's Config refuses {name}: {err}")
    print(f"villa's Config ({villa}): {total - bad} of {total} composed configs accepted")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folders", type=Path, nargs="*", help="folders holding the run configs (searched recursively)")
    ap.add_argument("--published", type=Path, help="a folder of overrides*.json files as the runs read them")
    ap.add_argument("--team", type=Path, nargs=2, action="append", default=[], metavar=("STAGE1", "STAGE2"),
                    help="the team's published override files of the two stages")
    ap.add_argument("--villa", type=Path, help="a villa checkout at 5a4388f: validate every composed config")
    args = ap.parse_args()
    if not (args.folders or args.published or args.team or args.villa):
        ap.error("nothing to check: name folders, --published, --team or --villa")
    found = same = 0
    if args.folders:
        found, same, missing = check_runs(args.folders)
        print(f"run configs: {found} found, {same} equal, {found - same} different, {missing} names not found")
    published = check_published(args.published)[0] if args.published else None
    bad_team = check_team(args.team) if args.team else 0
    bad_villa = check_villa(args.villa) if args.villa else 0
    if (args.folders and found == 0) or published == 0:
        sys.exit(2)
    sys.exit(1 if found != same or bad_team or bad_villa else 0)


if __name__ == "__main__":
    main()
