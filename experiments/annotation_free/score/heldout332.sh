#!/usr/bin/env bash
# CPU: the team's held-out patch measure (its s1_score.held_patches: satisfied area over frozen area) on a PHerc. 0332
# fit, through the villa pin's own code (experiments/spiral_fit/heldout_patches.py):
#   heldout332.sh <run dir or checkpoint> <z begin> <z end> <out dir>
# 1. The eval sets, made once into <out>/eval_sets/ by heldout_patches.py eval-set from the 600 held-out patches of
#    the team's hold-out (eval/holdout.json): whole.json for z 690-8395 (the same 597 patches and areas as the frozen
#    set the team's scores use) and, for another z range, z<z begin>-<z end>.json (every held-out patch with area in
#    the range).
# 2. heldout_patches.py score over [z begin, z end) with both sets -> <out>/<run>/satisfied_fitted.json and
#    <out>/<run>/heldout_patches.json (the fraction of each set). For the whole scroll give 690 8395.
# <run> is the run folder's name (for a checkpoint file given alone, its own name). Needs VILLA, WINDCON and TEAM_DIR
# (../paths.sh), TEAM_DIR filled with FETCH_HELDOUT=1 (fetch_team_scorer.sh: heldout/holdout.json and the 600 patch
# folders in heldout/patches/). Minutes per fit and some GB of host memory; no GPU.
# DRY=1 prints every command and runs nothing. Exit 0 when the report exists, 1 when it does not, 2 for wrong
# arguments or a missing input.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../paths.sh
source "$here/../paths.sh"
if [ $# -ne 4 ]; then
  echo "usage: heldout332.sh <run dir or checkpoint> <z begin> <z end> <out dir>" >&2
  exit 2
fi
need_paths VILLA WINDCON TEAM_DIR
fit=$(abs_path "${1%/}"); z0=$2; z1=$3; out=$(abs_path "${4%/}"); ckpt=$(checkpoint_of "$fit"); run=$(name_of "$fit")
[[ $z0 =~ ^[0-9]+$ && $z1 =~ ^[0-9]+$ && $z0 -lt $z1 ]] || { echo "the z range is two whole numbers, begin < end" >&2; exit 2; }
patches=$TEAM_DIR/heldout/patches; holdout=$TEAM_DIR/heldout/holdout.json; sets=$out/eval_sets
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
[ "${DRY:-0}" = 1 ] && echo "DRY RUN: heldout332.sh $* (runs nothing)"
need_files "$ckpt" "$patches" "$holdout" "$TEAM_DIR/s1_score.py"
[ "${DRY:-0}" = 1 ] || mkdir -p "$sets" || exit 1
eval_sets=()
windows=("whole 690 8395")
[ "$z0-$z1" = 690-8395 ] || windows+=("z$z0-$z1 $z0 $z1")
for w in "${windows[@]}"; do
  set -- $w
  if [ ! -s "$sets/$1.json" ]; then
    run_or_show spiral_fit_run heldout_patches.py eval-set --patches "$patches" --holdout "$holdout" --window "$2" "$3" \
      --out "$sets/$1.json" --spiral-root "$VILLA/spiral-fitting"
  fi
  eval_sets+=(--eval-set "$1=$sets/$1.json")
done
if [ -s "$out/$run/heldout_patches.json" ]; then
  echo "kept: $out/$run/heldout_patches.json"
else
  run_or_show spiral_fit_run heldout_patches.py score --checkpoint "$ckpt" --label "$run" --patches "$patches" \
    --window "$z0" "$z1" --out-run "$out/$run" "${eval_sets[@]}" --spiral-root "$VILLA/spiral-fitting" \
    --team-work "$TEAM_DIR"
fi
[ "${DRY:-0}" = 1 ] && exit 0
[ -s "$out/$run/heldout_patches.json" ] || { echo "missing: $out/$run/heldout_patches.json" >&2; exit 1; }
echo "done: $out/$run/heldout_patches.json"
