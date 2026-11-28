#!/usr/bin/env bash
# CPU: a PHerc. 0332 fit beside the Scroll Prize team's annotated fit (MSEM6, seed 1, its published checkpoint):
#   compare332.sh <run dir or checkpoint> <out dir> [<grid z begin> <grid z end>]
# 1. experiments/spiral_fit/compare_with_reference.py: the hand-traced lines on the same points and the winding
#    anchors (as defined, after one whole-number offset, median-centred) in the fit's z range; with a grid z range
#    also the dense comparison on every 25th slice from z begin + 12 and every 4th voxel inside the scan's mask
#    -> <out>/<run>__vs__team_s1.json. The grid and each fit's windings on it are kept in CACHE (default
#    <out>/cache) for later calls; the scan mask's level 4 is read over the network the first time.
# 2. With a grid z range, on those cached windings (seconds to a minute each):
#    a. local_agreement.py --by-angle --by-height, the fit against the team's: same surfaces under any numbering, the
#       winding difference by ring and 45-degree sector and by grid slice -> <out>/local_<run>_z<z0>-<z1>.json, .md;
#    b. ring_count_by_height.py, the fit and the team's: the winding number round the turn at radii 300-800 per grid
#       slice -> <out>/rings_<run>_z<z0>-<z1>.json;
#    c. with AGAINST=<run dir or checkpoint> of another fit compared on the same grid with the same CACHE before, the
#       fit against that one (no truth) -> <out>/local_<run>_vs_<other>_z<z0>-<z1>.json, .md, and that fit in b.
# <run> is the run folder's name (for a checkpoint file given alone, its own name). Needs VILLA, WINDCON and TEAM_DIR
# (../paths.sh) with the team's checkpoint (FETCH_CHECKPOINT=1 fetch_team_scorer.sh).
# DRY=1 prints every command and runs nothing. Exit 0 when every report of the call exists, 1 when one is missing,
# 2 for wrong arguments or a missing input.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../paths.sh
source "$here/../paths.sh"
if [ $# -ne 2 ] && [ $# -ne 4 ]; then
  echo "usage: compare332.sh <run dir or checkpoint> <out dir> [<grid z begin> <grid z end>]" >&2
  exit 2
fi
need_paths VILLA WINDCON TEAM_DIR
fit=$(abs_path "${1%/}"); out=$(abs_path "${2%/}"); ckpt=$(checkpoint_of "$fit"); run=$(name_of "$fit")
cache=$(abs_path "${CACHE:-$out/cache}")
team=$TEAM_DIR/checkpoints/MSEM6_s1.ckpt; umb=$TEAM_DIR/D/dataset/umbilicus.json
grid=(--no-grid)
if [ $# -eq 4 ]; then
  z0=$3; z1=$4
  [[ $z0 =~ ^[0-9]+$ && $z1 =~ ^[0-9]+$ && $z0 -lt $z1 ]] || { echo "the grid z range is two whole numbers, begin < end" >&2; exit 2; }
  grid=(--grid-window "$z0" "$z1")
fi
other=""
if [ -n "${AGAINST:-}" ]; then
  [ $# -eq 4 ] || { echo "AGAINST needs a grid z range" >&2; exit 2; }
  other=$(abs_path "${AGAINST%/}")
fi
export VILLA WINDCON TEAM_DIR OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
[ "${DRY:-0}" = 1 ] && echo "DRY RUN: compare332.sh $* (CACHE=$cache${other:+, AGAINST=$other}; runs nothing)"
need_files "$ckpt" "$team" "$umb" "$TEAM_DIR/s1_score.py" "$TEAM_DIR/slice_lines/PHerc0332_vcslices.volpkg.json" \
  "$TEAM_DIR/anchors/anchors_held_records.json" "$TEAM_DIR/anchors/anchors_train_records.json" \
  ${other:+"$(checkpoint_of "$other")"}
[ "${DRY:-0}" = 1 ] || mkdir -p "$out" "$cache" || exit 1

nice -n 10 bash -c 'source "$1/../paths.sh"; shift; run_or_show "$@"' _ "$here" spiral_fit_run compare_with_reference.py \
  --run "$ckpt" --label "$run" --reference "$team" --reference-label team_s1 \
  --lines "$TEAM_DIR/slice_lines/PHerc0332_vcslices.volpkg.json" \
  --anchors-held "$TEAM_DIR/anchors/anchors_held_records.json" \
  --anchors-train "$TEAM_DIR/anchors/anchors_train_records.json" --team-work "$TEAM_DIR" \
  --spiral-root "$VILLA/spiral-fitting" --cache-dir "$cache" --out-dir "$out" "${grid[@]}"
reports=("$out/${run}__vs__team_s1.json")

if [ $# -eq 4 ]; then
  g=z${z0}-${z1}_dz25_o12_dyx4  # compare_with_reference.py's grid name with its default steps
  fits=(--fit team_s1 "$team" --fit "$run" "$ckpt")
  run_or_show spiral_fit_run local_agreement.py --cache "$cache" --grid "$g" --umbilicus "$umb" --reference "$team" \
    --run "$run" "$ckpt" --out "$out/local_${run}_z${z0}-${z1}" --by-angle --by-height
  reports+=("$out/local_${run}_z${z0}-${z1}.json")
  if [ -n "$other" ]; then
    oname=$(name_of "$other")
    run_or_show spiral_fit_run local_agreement.py --cache "$cache" --grid "$g" --umbilicus "$umb" \
      --reference "$(checkpoint_of "$other")" --run "$run" "$ckpt" --out "$out/local_${run}_vs_${oname}_z${z0}-${z1}" \
      --by-angle --by-height
    reports+=("$out/local_${run}_vs_${oname}_z${z0}-${z1}.json")
    fits+=(--fit "$oname" "$(checkpoint_of "$other")")
  fi
  run_or_show spiral_fit_run ring_count_by_height.py --cache "$cache" --umbilicus "$umb" --grid "$g" "${fits[@]}" \
    --out "$out/rings_${run}_z${z0}-${z1}.json"
  reports+=("$out/rings_${run}_z${z0}-${z1}.json")
fi

[ "${DRY:-0}" = 1 ] && exit 0
for f in "${reports[@]}"; do
  [ -s "$f" ] || { echo "missing: $f" >&2; exit 1; }
done
echo "done: ${reports[*]}"
