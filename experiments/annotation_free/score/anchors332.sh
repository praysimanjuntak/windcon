#!/usr/bin/env bash
# CPU: the team's winding anchors (24,452 points with an absolute winding number, train and held records) read by a
# PHerc. 0332 fit, by band of z and zone of radius (experiments/winding_inference/anchor_windings.py --height 500):
#   anchors332.sh <run dir or checkpoint> <out dir>
# -> <out>/anchors_height_<run>.json  --zones 0 300 800: the radius zone 300-800 of the README's tables and of its
#                                     figure of the anchors by height;
#    <out>/anchors_fine_<run>.json    --zones 0 230 300 400 500 600 700 800 1000: the 100-voxel rings of "A pocket one
#                                     winding off" and of the figure of the anchors by ring and height.
# Both also hold by_radius (100-voxel rings, all heights) and by_true_winding. A report that exists is not made again.
# <run> is the run folder's name (for a checkpoint file given alone, its own name: MSEM6_s1 for the team's). Needs
# VILLA, WINDCON and TEAM_DIR (../paths.sh).
# DRY=1 prints every command and runs nothing. Exit 0 when both reports exist, 1 when one is missing, 2 for wrong
# arguments or a missing input.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../paths.sh
source "$here/../paths.sh"
if [ $# -ne 2 ]; then
  echo "usage: anchors332.sh <run dir or checkpoint> <out dir>" >&2
  exit 2
fi
need_paths VILLA WINDCON TEAM_DIR
fit=$(abs_path "${1%/}"); out=$(abs_path "${2%/}"); ckpt=$(checkpoint_of "$fit"); run=$(name_of "$fit")
umb=$TEAM_DIR/D/dataset/umbilicus.json
anchors=(--anchors "$TEAM_DIR/anchors/anchors_train_records.json" --anchors "$TEAM_DIR/anchors/anchors_held_records.json")
export CUDA_VISIBLE_DEVICES="" VC_SHIM_DEVICE=cpu OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} \
  MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
[ "${DRY:-0}" = 1 ] && echo "DRY RUN: anchors332.sh $* (runs nothing)"
need_files "$ckpt" "$umb" "$TEAM_DIR/anchors/anchors_train_records.json" "$TEAM_DIR/anchors/anchors_held_records.json"
[ "${DRY:-0}" = 1 ] || mkdir -p "$out" || exit 1
sink=/dev/null  # anchor_windings.py prints its report too; with DRY=1 the command is the output
[ "${DRY:-0}" = 1 ] && sink=/dev/stdout
for kind in height fine; do
  report=$out/anchors_${kind}_$run.json
  if [ -s "$report" ]; then
    echo "kept: $report"
    continue
  fi
  zones=(0 300 800)
  [ "$kind" = fine ] && zones=(0 230 300 400 500 600 700 800 1000)
  run_or_show villa_run anchor_windings.py --checkpoint "$ckpt" --umbilicus "$umb" "${anchors[@]}" --height 500 \
    --zones "${zones[@]}" --out "$report" > "$sink"
done
[ "${DRY:-0}" = 1 ] && exit 0
for kind in height fine; do
  [ -s "$out/anchors_${kind}_$run.json" ] || { echo "missing: $out/anchors_${kind}_$run.json" >&2; exit 1; }
done
echo "done: $out/anchors_height_$run.json $out/anchors_fine_$run.json"
