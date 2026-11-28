#!/usr/bin/env bash
# CPU: along the team's 51 hand-traced lines of PHerc. 0332, how alike the residuals of fits are
# (experiments/winding_inference/line_residual_agreement.py; every 8th point of a line, the rule of line_windings.py):
#   residuals332.sh <out json> <reference label> <reference run dir or checkpoint> <label> <run dir or checkpoint> \
#       [<label> <run dir or checkpoint>]...
# For each fit against the reference: the per-line correlation of the two residuals (median, 10th-90th percentile over
# the lines), the rms of each residual and of their difference, and the share of points on the same side of a quarter
# winding. The README's reference is the team's annotated fit, TEAM_DIR/checkpoints/MSEM6_s1.ckpt
# (FETCH_CHECKPOINT=1 fetch_team_scorer.sh); a fit of ours as the reference compares two of our fits (the two seeds).
# Needs VILLA, WINDCON and TEAM_DIR (../paths.sh). About ten seconds per fit.
# DRY=1 prints the command and runs nothing. Exit 0 when the report exists, 1 when it does not, 2 for wrong arguments
# or a missing input.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../paths.sh
source "$here/../paths.sh"
if [ $# -lt 5 ] || [ $(( ($# - 3) % 2 )) -ne 0 ]; then
  echo "usage: residuals332.sh <out json> <reference label> <reference run dir or checkpoint> <label> <run dir or" \
    "checkpoint> [<label> <run dir or checkpoint>]..." >&2
  exit 2
fi
need_paths VILLA WINDCON TEAM_DIR
out=$(abs_path "$1"); reference=(--reference "$2" "$(checkpoint_of "$(abs_path "${3%/}")")")
shift 3
fits=(); ckpts=("${reference[2]}")
while [ $# -gt 0 ]; do
  ckpt=$(checkpoint_of "$(abs_path "${2%/}")")
  fits+=(--fit "$1" "$ckpt"); ckpts+=("$ckpt")
  shift 2
done
umb=$TEAM_DIR/D/dataset/umbilicus.json; lines=$TEAM_DIR/slice_lines/PHerc0332_vcslices.volpkg.json
export CUDA_VISIBLE_DEVICES="" VC_SHIM_DEVICE=cpu OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} \
  MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
[ "${DRY:-0}" = 1 ] && echo "DRY RUN: residuals332.sh (runs nothing)"
need_files "$umb" "$lines" "${ckpts[@]}"
[ "${DRY:-0}" = 1 ] || mkdir -p "$(dirname "$out")" || exit 1
run_or_show villa_run line_residual_agreement.py --umbilicus "$umb" --lines "$lines" "${reference[@]}" "${fits[@]}" \
  --out "$out"
[ "${DRY:-0}" = 1 ] && exit 0
[ -s "$out" ] || { echo "missing: $out" >&2; exit 1; }
echo "done: $out"
