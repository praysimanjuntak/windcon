#!/usr/bin/env bash
# CPU: the README's seven whole-scroll figures (experiments/winding_inference/plot_whole_scroll.py) for a fit of the
# whole of PHerc. 0332 (z 690-8395) made with the recipe, beside three others: the team's settings alone (tracks and
# normals), the fit with rays and the core in, and the team's annotated fit (MSEM6, seed 1):
#   figures332.sh <out dir> <recipe run dir> <tracks-only run dir> <core-in run dir>
# 1. Reports, made once into <out>/reports/ and kept: line_windings.py on the three fits (lines_<run>.json, as
#    score332_windcon.sh makes them), and anchors332.sh on the three and on the team's checkpoint
#    (anchors_height_<run>.json, anchors_fine_<run>.json).
# 2. Figures into <out>/:
#      lines        whole_scroll_lines.png: each line's share within a quarter winding, four fits (the team's from its
#                   published scores, TEAM_DIR/scores/MSEM6_s1.json);
#      anchors      anchors_by_radius.png, anchors_by_height.png: the anchor median per ring and per 500 slices
#                   (zone 300-800);
#      section      cross_section_z3149.png: the scan on the slice of line 001006 with the windings of the recipe and
#                   of the team's fit (the scan over the network into <out>/cache/zarr, windcon's chunk cache read
#                   first; ZOOM="X Y" places the zoom);
#      residuals    line_residuals_whole_scroll.png: residuals along lines 001006 and 001041, four fits;
#      anchor-map   anchors_by_ring_and_height.png: the anchor median per ring and band of z, the three fits;
#      sectors      by_ring_and_sector_whole_scroll.png: local_agreement.py --by-angle on z 1560-2560 and 2500-3500,
#                   from the windings compare332.sh cached for the recipe and the team's fit in CACHE (made by
#                   `compare332.sh <recipe run dir> <dir> 1560 2560` and `... 2500 3500` with that CACHE); a grid
#                   without them is skipped with a note.
# FIGURES picks them (default "lines anchors section residuals anchor-map sectors"). Labels: RECIPE, TRACKS, CORE_IN,
# TEAM (the README's by default). The team's checkpoint is TEAM_DIR/checkpoints/MSEM6_s1.ckpt (FETCH_CHECKPOINT=1
# fetch_team_scorer.sh). Needs VILLA, WINDCON and TEAM_DIR (../paths.sh).
# DRY=1 prints every command and runs nothing. Exit 0 when every picked figure exists, 1 when one is missing, 2 for
# wrong arguments or a missing input.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../paths.sh
source "$here/../paths.sh"
if [ $# -ne 4 ]; then
  echo "usage: figures332.sh <out dir> <recipe run dir> <tracks-only run dir> <core-in run dir>" >&2
  exit 2
fi
need_paths VILLA WINDCON TEAM_DIR
out=$(abs_path "${1%/}"); rep=$out/reports
recipe=$(abs_path "${2%/}"); tracks=$(abs_path "${3%/}"); core_in=$(abs_path "${4%/}")
RECIPE=${RECIPE:-"with rays, core out (the recipe)"} TRACKS=${TRACKS:-"tracks and normals"}
CORE_IN=${CORE_IN:-"with rays, core in"} TEAM=${TEAM:-"the team's annotated fit"}
figures=" ${FIGURES:-lines anchors section residuals anchor-map sectors} "
team=$TEAM_DIR/checkpoints/MSEM6_s1.ckpt; scores=$TEAM_DIR/scores/MSEM6_s1.json
umb=$TEAM_DIR/D/dataset/umbilicus.json; lines=$TEAM_DIR/slice_lines/PHerc0332_vcslices.volpkg.json
cache=$(abs_path "${CACHE:-$out/cache}")
volume=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0332/volumes
volume=$volume/20251211183505-2.399um-0.2m-78keV-masked.zarr
export VILLA WINDCON TEAM_DIR CUDA_VISIBLE_DEVICES="" VC_SHIM_DEVICE=cpu MKL_CBWR=COMPATIBLE \
  OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
dry=${DRY:-0}
[ "$dry" = 1 ] && echo "DRY RUN: figures332.sh $* (FIGURES=${FIGURES:-lines anchors section residuals anchor-map sectors}; runs nothing)"
need_files "$recipe/checkpoint_fitted.ckpt" "$tracks/checkpoint_fitted.ckpt" "$core_in/checkpoint_fitted.ckpt" \
  "$team" "$scores" "$umb" "$lines"
[ "$dry" = 1 ] || mkdir -p "$rep" "$out/cache/zarr" || exit 1
want() { [[ $figures == *" $1 "* ]]; }
name() { name_of "$1"; }

# 1. reports
for fit in "$recipe" "$tracks" "$core_in"; do
  report=$rep/lines_$(name "$fit").json
  [ -s "$report" ] || run_or_show villa_run line_windings.py --checkpoint "$fit/checkpoint_fitted.ckpt" \
    --umbilicus "$umb" --lines "$lines" --scale 4 --out "$report"
done
for fit in "$recipe" "$tracks" "$core_in" "$team"; do
  bash "$here/anchors332.sh" "$fit" "$rep" || [ "$dry" = 1 ] || exit 1
done
r=$(name "$recipe"); t=$(name "$tracks"); c=$(name "$core_in"); m=$(name "$team")
made=()

# 2. figures
if want lines; then
  run_or_show villa_run plot_whole_scroll.py lines --fit "$TRACKS" "$rep/lines_$t.json" \
    --fit "$CORE_IN" "$rep/lines_$c.json" --fit "$RECIPE" "$rep/lines_$r.json" --reference "$TEAM" "$scores" \
    --out "$out/whole_scroll_lines.png"
  made+=(whole_scroll_lines.png)
fi
if want anchors; then
  run_or_show villa_run plot_whole_scroll.py anchors --fit "$TRACKS" "$rep/anchors_height_$t.json" \
    --fit "$CORE_IN" "$rep/anchors_height_$c.json" --fit "$RECIPE" "$rep/anchors_height_$r.json" \
    --reference "$TEAM" "$rep/anchors_height_$m.json" --radius-out "$out/anchors_by_radius.png" \
    --height-out "$out/anchors_by_height.png"
  made+=(anchors_by_radius.png anchors_by_height.png)
fi
if want section; then
  zoom=()
  [ -n "${ZOOM:-}" ] && zoom=(--zoom ${ZOOM})
  run_or_show villa_run plot_whole_scroll.py section --fit "$RECIPE" "$recipe/checkpoint_fitted.ckpt" \
    --reference "$TEAM" "$team" --umbilicus "$umb" --lines "$lines" --line 001006 --volume "$volume/2" \
    --overview-volume "$volume/4" --overview-scale 4 --shared-cache "$WINDCON/data/cache" \
    --own-cache "$out/cache/zarr" ${zoom[@]+"${zoom[@]}"} --out "$out/cross_section_z3149.png"
  made+=(cross_section_z3149.png)
fi
if want residuals; then
  run_or_show villa_run plot_whole_scroll.py residuals --fit "$TRACKS" "$tracks/checkpoint_fitted.ckpt" \
    --fit "$CORE_IN" "$core_in/checkpoint_fitted.ckpt" --fit "$RECIPE" "$recipe/checkpoint_fitted.ckpt" \
    --reference "$TEAM" "$team" --umbilicus "$umb" --lines "$lines" --line 001006 --line 001041 \
    --out "$out/line_residuals_whole_scroll.png"
  made+=(line_residuals_whole_scroll.png)
fi
if want anchor-map; then
  run_or_show villa_run plot_whole_scroll.py anchor-map --fit "$TRACKS" "$rep/anchors_fine_$t.json" \
    --fit "$CORE_IN" "$rep/anchors_fine_$c.json" --fit "$RECIPE" "$rep/anchors_fine_$r.json" \
    --out "$out/anchors_by_ring_and_height.png"
  made+=(anchors_by_ring_and_height.png)
fi
if want sectors; then
  sha=""
  if [ -f "$recipe/checkpoint_fitted.ckpt" ]; then
    sha=$( (sha256sum "$recipe/checkpoint_fitted.ckpt" 2> /dev/null || shasum -a 256 "$recipe/checkpoint_fitted.ckpt") |
      cut -c1-16)
  fi
  panels=()
  for range in 1560-2560 2500-3500; do
    grid=z${range}_dz25_o12_dyx4
    if [ "$dry" = 1 ] || [ -f "$cache/winding_${sha}_$grid.npz" ]; then
      [ "$dry" = 1 ] && echo "(z $range: needs $cache/winding_<the recipe's sha256, 16 digits>_$grid.npz from compare332.sh)"
      run_or_show spiral_fit_run local_agreement.py --cache "$cache" --grid "$grid" --umbilicus "$umb" \
        --reference "$team" --run fit "$recipe/checkpoint_fitted.ckpt" --out "$rep/sectors_z$range" --by-angle
      panels+=(--panel "z ${range/-/–}: $RECIPE" "$rep/sectors_z$range.json" fit)
    else
      echo "no windings of the recipe's checkpoint for z $range in $cache: run compare332.sh $recipe <dir>" \
        "${range/-/ } with CACHE=$cache first; the panel is left out" >&2
    fi
  done
  if [ ${#panels[@]} -gt 0 ]; then
    run_or_show villa_run plot_whole_scroll.py sectors "${panels[@]}" --out "$out/by_ring_and_sector_whole_scroll.png"
    made+=(by_ring_and_sector_whole_scroll.png)
  fi
fi

[ "$dry" = 1 ] && exit 0
missing=0
for f in ${made[@]+"${made[@]}"}; do
  [ -s "$out/$f" ] || { echo "missing: $out/$f" >&2; missing=1; }
done
[ "$missing" = 0 ] || exit 1
echo "done: ${made[*]:-no figure} in $out"
