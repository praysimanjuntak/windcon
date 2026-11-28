#!/usr/bin/env bash
# CPU: the scan rendered on whole windings of a PHerc. 0332 fit, and the share of its surfaces on papyrus
# (experiments/spiral_fit/render_windings.py):
#   render332.sh <run dir or checkpoint> <out dir> [<z begin> <z end>]        (default z 2500-3500)
# 1. render_windings.py threshold, once per <out dir>: Otsu's threshold of the masked scan's level 2 inside the scroll
#    over the z range -> <out>/threshold.json;
# 2. render_windings.py render: the windings of lines 001006 and 001041 and two beyond each, with their surfaces, and
#    every 8th winding measured only -> <out>/<run>/ (w<NNN>.png, w<NNN>.json, ...; see render_windings.py).
# The scan and the public surface prediction are read through windcon's chunk cache (missing chunks are fetched).
# <run> is the run folder's name (for a checkpoint file given alone, its own name). Needs VILLA, WINDCON and TEAM_DIR
# (../paths.sh).
# DRY=1 prints every command and runs nothing. Exit 0 when the threshold and the render's report exist, 1 when not,
# 2 for wrong arguments or a missing input.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../paths.sh
source "$here/../paths.sh"
if [ $# -ne 2 ] && [ $# -ne 4 ]; then
  echo "usage: render332.sh <run dir or checkpoint> <out dir> [<z begin> <z end>]" >&2
  exit 2
fi
need_paths VILLA WINDCON TEAM_DIR
fit=$(abs_path "${1%/}"); out=$(abs_path "${2%/}"); ckpt=$(checkpoint_of "$fit"); run=$(name_of "$fit")
z0=${3:-2500}; z1=${4:-3500}
[[ $z0 =~ ^[0-9]+$ && $z1 =~ ^[0-9]+$ && $z0 -lt $z1 ]] || { echo "the z range is two whole numbers, begin < end" >&2; exit 2; }
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
[ "${DRY:-0}" = 1 ] && echo "DRY RUN: render332.sh $* (runs nothing)"
need_files "$ckpt" "$TEAM_DIR/s1_score.py" "$TEAM_DIR/slice_lines/PHerc0332_vcslices.volpkg.json"
[ "${DRY:-0}" = 1 ] || mkdir -p "$out" || exit 1
if [ -s "$out/threshold.json" ]; then
  echo "kept: $out/threshold.json"
else
  run_or_show spiral_fit_run render_windings.py threshold --out-dir "$out" --z-window "$z0" "$z1"
fi
run_or_show spiral_fit_run render_windings.py render --fit "$run" "$ckpt" --line 001006 --line 001041 --outward 2 \
  --every 8 --z-window "$z0" "$z1" --out-dir "$out" --lines "$TEAM_DIR/slice_lines/PHerc0332_vcslices.volpkg.json" \
  --team-work "$TEAM_DIR" --spiral-root "$VILLA/spiral-fitting"
[ "${DRY:-0}" = 1 ] && exit 0
[ -s "$out/threshold.json" ] && [ -s "$out/$run/picks.json" ] || { echo "missing: $out/threshold.json or $out/$run/picks.json" >&2; exit 1; }
echo "done: $out/$run"
