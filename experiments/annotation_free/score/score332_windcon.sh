#!/usr/bin/env bash
# CPU: windcon's own readings of a PHerc. 0332 fit on the team's hand-traced lines and winding anchors:
#   score332_windcon.sh <run dir> <out dir>
# 1. experiments/winding_inference/line_windings.py (the rule of the team's eval/slice_eval.py, plus the fit's windings
#    per turn along each line) -> <out>/lines_<run>.json;
# 2. experiments/winding_inference/anchor_windings.py on the train and held anchor records (fit windings per true
#    winding in true windings 0-20, 20-40 and 40-70, and the fit's winding number minus the anchors' by radius)
#    -> <out>/anchors_<run>.json.
# Both read the z range from the run's checkpoint, so any window of 0332 is scored. <run> is the name of <run dir>.
# Needs VILLA and WINDCON (../paths.sh) and TEAM_DIR, the folder fetch_team_scorer.sh filled (lines, anchors and the
# published umbilicus). Exit 0 when both reports exist.
# These are the first two steps of the script our results were scored with, with the same arguments. Its two other
# steps are left out: the fit against our earlier ray stores by ring (store_vs_fit.py; those stores are not
# published) and a printout of the anchors by radius, which anchor_windings.py's by_radius already holds.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../paths.sh
source "$here/../paths.sh"
if [ $# -ne 2 ]; then
  echo "usage: score332_windcon.sh <run dir> <out dir>" >&2
  exit 2
fi
need_paths VILLA WINDCON TEAM_DIR
rundir=$(abs_path "${1%/}"); out=$(abs_path "${2%/}"); run=$(basename "$rundir")
ckpt=$rundir/checkpoint_fitted.ckpt; umb=$TEAM_DIR/D/dataset/umbilicus.json
export VILLA WINDCON TEAM_DIR CUDA_VISIBLE_DEVICES="" VC_SHIM_DEVICE=cpu OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} \
  MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
mkdir -p "$out" || exit 1
echo "== $run: line_windings.py"
nice -n 19 bash -c 'source "$1/../paths.sh"; shift; villa_run "$@"' _ "$here" line_windings.py --checkpoint "$ckpt" --umbilicus "$umb" \
  --lines "$TEAM_DIR/slice_lines/PHerc0332_vcslices.volpkg.json" --scale 4 --out "$out/lines_$run.json"
echo "== $run: anchor_windings.py"
nice -n 19 bash -c 'source "$1/../paths.sh"; shift; villa_run "$@"' _ "$here" anchor_windings.py --checkpoint "$ckpt" --umbilicus "$umb" \
  --anchors "$TEAM_DIR/anchors/anchors_train_records.json" --anchors "$TEAM_DIR/anchors/anchors_held_records.json" \
  --out "$out/anchors_$run.json" > /dev/null
[ -s "$out/lines_$run.json" ] && [ -s "$out/anchors_$run.json" ]
