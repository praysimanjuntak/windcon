#!/usr/bin/env bash
# CPU: score a finished PHerc. 0332 fit of any z window with windcon's readings and with the Scroll Prize team's own
# slice_eval.py (eval/frozen_s1_scorer/slice_eval.py of its spiral dataset, fetched by fetch_team_scorer.sh):
#   score332_team.sh <run dir> [<out dir>]        (<out dir> default: <run dir>/scores)
# 1. score332_windcon.sh: line_windings.py and anchor_windings.py -> <out>/lines_<run>.json, <out>/anchors_<run>.json;
# 2. the team's slice_eval.py, unchanged, through run_team_scorer.py of this folder (run from villa's spiral-fitting
#    with SPIRAL_ROOT there; it loads slice_eval.py from TEAM_DIR and points its D at TEAM_DIR/D) ->
#    <out>/team_<run>.tsv (lines, points, shares of line points within 1/4 and 1/2 winding, median and 90th percentile
#    of the distance, jumps per 1,000 points, share of lines whose median is within 1/4) and
#    <out>/team_<run>_per_line.tsv.
# Both read the z range from the checkpoint. <run> is the name of <run dir>. Needs VILLA, WINDCON and TEAM_DIR
# (../paths.sh). Exit 0 when the lines report and the team's TSV exist.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../paths.sh
source "$here/../paths.sh"
if [ $# -lt 1 ] || [ $# -gt 2 ]; then
  echo "usage: score332_team.sh <run dir> [<out dir>]" >&2
  exit 2
fi
need_paths VILLA WINDCON TEAM_DIR
rundir=$(abs_path "${1%/}"); run=$(basename "$rundir"); out=$(abs_path "${2:-$rundir/scores}")
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
mkdir -p "$out" || exit 1
bash "$here/score332_windcon.sh" "$rundir" "$out"
echo "== $run: the team's slice_eval.py"
(cd "$VILLA/spiral-fitting" && SPIRAL_ROOT=$PWD nice -n 19 .venv/bin/python "$here/run_team_scorer.py" \
  --team "$TEAM_DIR" "$rundir" --lines "$TEAM_DIR/slice_lines/PHerc0332_vcslices.volpkg.json" \
  --tsv "$out/team_$run.tsv" --per-line "$out/team_${run}_per_line.tsv" 2>&1 | grep -v Warning | tail -n 5)
[ -s "$out/lines_$run.json" ] && [ -s "$out/team_$run.tsv" ]
