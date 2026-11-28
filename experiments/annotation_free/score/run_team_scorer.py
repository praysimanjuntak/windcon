#!/usr/bin/env python3
"""Run the Scroll Prize team's own slice_eval.py (eval/frozen_s1_scorer/slice_eval.py of the PHerc. 0332 spiral
dataset) on our checkpoints, unchanged except for the two workstation paths it hard-codes: the module is loaded from
<team>/slice_eval.py, and its D, the folder holding dataset/umbilicus.json, is set to <team>/D.

    cd <villa>/spiral-fitting && SPIRAL_ROOT=$PWD .venv/bin/python run_team_scorer.py [--team <team dir>] \
        <run dir>... --lines <team dir>/slice_lines/PHerc0332_vcslices.volpkg.json --tsv <out.tsv> \
        --per-line <out_per_line.tsv>

<team dir> (default: $TEAM_DIR) is the folder fetch_team_scorer.sh filled. Every other argument goes to slice_eval.py's
own command line unchanged.
"""

import argparse
import importlib.util
import os
import sys

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--team", default=os.environ.get("TEAM_DIR"))
args, rest = parser.parse_known_args()
if not args.team:
    sys.exit("give --team <dir> or set TEAM_DIR: the folder fetch_team_scorer.sh filled")
team = os.path.abspath(args.team)
spec = importlib.util.spec_from_file_location("slice_eval", os.path.join(team, "slice_eval.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.D = os.path.join(team, "D")  # holds dataset/umbilicus.json
sys.argv = ["slice_eval.py", *rest]
m.main()
