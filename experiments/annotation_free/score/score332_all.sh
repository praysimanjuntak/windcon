#!/usr/bin/env bash
# CPU: score a finished PHerc. 0332 fit of any z range as score332_team.sh does, then lay it beside the Scroll Prize
# team's published fits on exactly the same lines, windows and anchor fibres:
#   score332_all.sh <run dir> [<out dir>]         (<out dir> default: <run dir>/scores)
# 1. score332_team.sh: <out>/lines_<run>.json, <out>/anchors_<run>.json, <out>/team_<run>.tsv and
#    <out>/team_<run>_per_line.tsv. Skipped when <out>/lines_<run>.json and <out>/team_<run>.tsv are both newer than
#    the run's checkpoint, so a second call rewrites none of them; RESCORE=1 runs it anyway.
# 2. score332_vs_team.py: the team's published frozen scorer (TEAM_DIR: s1_score.py, slice_eval_frozen.py,
#    slice_eval.py, unchanged) on the run for the team's four windows (all, z1900_2900, z2902_5098, z3350_4300) and
#    both anchor record sets, beside the team's published score files (TEAM_DIR/scores: MSEM6 s1 and s2, #81, M6, M8)
#    -> <out>/vs_team_<run>.json and <out>/vs_team_<run>.md.
# Needs VILLA, WINDCON and TEAM_DIR (../paths.sh). Exit 0 when the lines report, the team's TSV and the table exist.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../paths.sh
source "$here/../paths.sh"
if [ $# -lt 1 ] || [ $# -gt 2 ]; then
  echo "usage: score332_all.sh <run dir> [<out dir>]" >&2
  exit 2
fi
need_paths VILLA WINDCON TEAM_DIR
rundir=$(abs_path "${1%/}"); run=$(basename "$rundir"); out=$(abs_path "${2:-$rundir/scores}")
C=$rundir/checkpoint_fitted.ckpt
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
if [ ! -f "$C" ] || ! grep -q '^exit=0' "$rundir/DONE" 2> /dev/null; then
  echo "$run is not finished"; exit 1
fi
if [ "${RESCORE:-0}" != 1 ] && [ "$out/lines_$run.json" -nt "$C" ] && [ "$out/team_$run.tsv" -nt "$C" ]; then
  echo "== $run: score332_team.sh ran on this checkpoint before ($out/lines_$run.json, $out/team_$run.tsv): kept"
else
  bash "$here/score332_team.sh" "$rundir" "$out"
fi
echo "== $run: beside the team's published fits"
(cd "$VILLA/spiral-fitting" && SPIRAL_ROOT=$PWD nice -n 19 .venv/bin/python "$here/score332_vs_team.py" "$rundir" \
  --team "$TEAM_DIR" --out "$out/vs_team_$run" 2>&1 | grep -v Warning)
[ -s "$out/lines_$run.json" ] && [ -s "$out/team_$run.tsv" ] && [ -s "$out/vs_team_$run.md" ]
