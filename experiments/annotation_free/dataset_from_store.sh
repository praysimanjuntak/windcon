#!/usr/bin/env bash
# The dataset that the fit with rays (step 3 of the recipe) reads, made from a ray store that exists already, such as
# the published store of PHerc. 0332, without the tracks-only fit the store was seeded on:
#   dataset_from_store.sh <dataset> <store folder>
# <dataset> is the fit_spiral.py dataset folder the store was built on (spiral-scroll.json, umbilicus.json, tracks/,
# lasagna_inputs/; fetch_dataset_PHerc0332.sh makes PHerc. 0332's). <store folder> holds store/, a ray store with a
# complete manifest.json, and outer_shell/, the mask shell with its meta.json: what store_from_fit.sh leaves in its
# <out dir>, and what the published store's tar unpacks to. Needs VILLA and WINDCON (paths.sh); reads nothing from the
# network.
# Steps 3 and 6d-6e of store_from_fit.sh, with the same tools and the same arguments:
# 1. <store folder>/seed_dataset links four items of <dataset> at their real paths: spiral-scroll.json,
#    umbilicus.json, tracks/ and lasagna_inputs/.
# 2. With CORE_RADIUS above 0 (the default: 230; voxels of the fit level; 0 keeps everything), the core taken out of
#    what the fit reads, each only when it is not there yet: <store folder>/store_core<R>, the store without the
#    crossings nearer than R to the axis (windcon's filter_rays_core.py; the published store holds store_core230/),
#    and <store folder>/tracks_core<R>, the dataset's track store without the tracks whose two ends both lie within
#    R of the axis (windcon's filter_tracks_core.py; a second track store, 2.54 GiB for PHerc. 0332).
# 3. <store folder>/dataset: umbilicus.json and lasagna_inputs/ linked, spiral-scroll.json copied, the store (2's, or
#    store/) linked as winding_inference, the tracks (2's, or the dataset's) as tracks and outer_shell/ as
#    outer_shell; <store folder>/dataset/CORE_RADIUS records the radius. A dataset made with another radius is
#    refused: the fit that reads it must not get other inputs when it resumes.
# The fit with rays then reads <store folder>/dataset (fit_two_stage.sh; README of this folder, "Run it").
# Exit 0 when <store folder>/dataset holds every item the fit reads; 1 when a step failed or the dataset is not
# complete (a stop, exit 130, 137 or 143, is passed on); 2 for wrong arguments or a missing input (an item of
# <dataset>, a complete store/manifest.json, outer_shell/meta.json); 3 when refused.
# DRY=1 prints every command and writes nothing.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=paths.sh
source "$here/paths.sh"
if [ $# -ne 2 ]; then
  echo "usage: dataset_from_store.sh <dataset> <store folder>" >&2
  exit 2
fi
need_paths VILLA WINDCON
W=$WINDCON/experiments/winding_inference; S=$WINDCON/experiments/spiral_fit
seed=$(abs_path "${1%/}"); out=$(abs_path "${2%/}")
dry=${DRY:-0}; core=${CORE_RADIUS:-230}
[[ $core =~ ^[0-9]+$ ]] || { echo "CORE_RADIUS is a whole number of voxels (0: keep the core), not $core" >&2; exit 2; }
# the store folder as store_from_fit.sh names its <out dir> (cd and pwd): filter_rays_core.py records the path it reads
[ -d "$out" ] && out=$(cd "$out" && pwd)
view=$out/seed_dataset
log() { if [ "$dry" = 1 ]; then echo "# $*"; else echo "$(date '+%F %T') dataset_from_store: $*"; fi; }

manifest_ok() {  # manifest_ok <file>: a complete store manifest (build_store.py writes it last)
  python3 -c 'import json, sys; m = json.load(open(sys.argv[1])); sys.exit(0 if m.get("num_rays") is not None and m.get("shards") else 1)' \
    "$1" 2> /dev/null
}
made_with() {  # made_with: the CORE_RADIUS <out>/dataset was made with (0 before the setting existed); empty: no dataset
  [ -e "$out/dataset/winding_inference" ] || [ -L "$out/dataset/winding_inference" ] || return 0
  cat "$out/dataset/CORE_RADIUS" 2> /dev/null || echo 0
}
do_or_show() {  # do_or_show [--in <folder>] <command>...: the command, run in <folder> when one is given; with DRY=1
  # the command, printed, and nothing run
  local dir=""
  if [ "$1" = --in ]; then dir=$2; shift 2; fi
  if [ "$dry" = 1 ]; then
    [ -n "$dir" ] && printf '(cd %q && ' "$dir"
    printf '%q' "$1"
    [ $# -gt 1 ] && printf ' %q' "${@:2}"
    [ -n "$dir" ] && printf ')'
    echo
    return 0
  fi
  if [ -n "$dir" ]; then (cd "$dir" && "$@"); else "$@"; fi
}
failed() {  # failed <status>: the end of this call; a stop's status (130, 137, 143) is passed on, any other is 1
  case "$1" in 130 | 137 | 143) log "stopped (exit $1)"; exit "$1" ;; esac
  log "failed (exit $1): see the messages above"
  exit 1
}

[ "$dry" = 1 ] && echo "DRY RUN $(date '+%F %T'): dataset_from_store.sh $seed $out (CORE_RADIUS=$core; writes nothing)"
need_files "$seed/spiral-scroll.json" "$seed/umbilicus.json" "$seed/tracks" "$seed/lasagna_inputs" \
  "$out/store/manifest.json" "$out/outer_shell/meta.json"
if [ -f "$out/store/manifest.json" ] && ! manifest_ok "$out/store/manifest.json"; then
  [ "$dry" = 1 ] || { echo "not a complete store manifest: $out/store/manifest.json" >&2; exit 2; }
  echo "(not complete now: $out/store/manifest.json)"
fi
made=$(made_with)
if [ -n "$made" ] && [ "$made" != "$core" ]; then
  echo "$out/dataset was made with CORE_RADIUS=$made, this call has $core: call with CORE_RADIUS=$made, or use" \
    "another store folder" >&2
  exit 3
fi

# 1. the scroll inputs of <dataset>, its four items only
log "1. $view: spiral-scroll.json, umbilicus.json, tracks and lasagna_inputs of $seed"
do_or_show mkdir -p "$view" || failed $?
for item in spiral-scroll.json umbilicus.json tracks lasagna_inputs; do
  do_or_show ln -sfn "$(readlink -f "$seed/$item" || echo "$seed/$item")" "$view/$item" || failed $?
done

# 2. the core taken out of what the fit reads
rays_store=$out/store; tracks=$view/tracks
if [ "$core" = 0 ]; then
  log "2. the core kept (CORE_RADIUS=0)"
else
  rays_store=$out/store_core$core; tracks=$out/tracks_core$core/tracks
  if [ -f "$rays_store/manifest.json" ]; then
    log "2. kept: $rays_store (it has manifest.json)"
  else
    log "2. $rays_store: the store without the ray crossings within $core voxels of the axis"
    do_or_show "$WINDCON/.venv/bin/python" "$W/filter_rays_core.py" "$out/store" "$view/umbilicus.json" "$core" \
      "$rays_store" || failed $?
  fi
  if [ -f "$out/tracks_core$core/filter_tracks_core.json" ]; then
    log "2. kept: $out/tracks_core$core (it has filter_tracks_core.json)"
  else
    log "2. $out/tracks_core$core: the track store without the tracks whose two ends lie within $core voxels of" \
      "the axis"
    # what a stop of filter_tracks_core.py leaves; it refuses to overwrite it
    do_or_show rm -rf "$out/tracks_core$core.partial" || failed $?
    do_or_show --in "$VILLA/spiral-fitting" .venv/bin/python "$S/filter_tracks_core.py" "$view" "$core" \
      "$out/tracks_core$core" || failed $?
  fi
fi

# 3. the dataset the fit with rays reads
log "3. $out/dataset (core radius $core)"
do_or_show mkdir -p "$out/dataset" || failed $?
if [ "$dry" = 1 ]; then  # the radius first: made_with reads it once the store's link is there
  echo "echo $core > $out/dataset/CORE_RADIUS"
else
  echo "$core" > "$out/dataset/CORE_RADIUS" || failed 1
fi
for item in umbilicus.json lasagna_inputs; do
  do_or_show ln -sfn "$view/$item" "$out/dataset/$item" || failed $?
done
do_or_show cp "$view/spiral-scroll.json" "$out/dataset/spiral-scroll.json" || failed $?
do_or_show ln -sfn "$tracks" "$out/dataset/tracks" || failed $?
do_or_show ln -sfn "$rays_store" "$out/dataset/winding_inference" || failed $?
do_or_show ln -sfn "$out/outer_shell" "$out/dataset/outer_shell" || failed $?
if [ "$dry" = 1 ]; then
  echo "# then: exit 0 only when $out/dataset holds every item the fit reads"
  exit 0
fi

# 4. done only with every item the fit reads
missing=""
for item in spiral-scroll.json umbilicus.json tracks lasagna_inputs winding_inference/manifest.json \
  outer_shell/meta.json; do
  [ -e "$out/dataset/$item" ] || missing="$missing $item"
done
complete=yes
manifest_ok "$out/dataset/winding_inference/manifest.json" || complete=no
if [ -n "$missing" ] || [ "$complete" = no ]; then
  log "not done: missing in $out/dataset:${missing:- none}; winding_inference/manifest.json complete: $complete"
  exit 1
fi
kept=$(python3 -c 'import json, sys; m = json.load(open(sys.argv[1]))
print("{:,} rays, {:,} crossings".format(m["num_rays"], m["num_crossings"]))' \
  "$out/dataset/winding_inference/manifest.json")
log "done: $out/dataset (core radius $core: the fit reads $kept)"
