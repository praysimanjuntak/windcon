#!/usr/bin/env bash
# The ray store, mask shell and dataset that a fit with winding-model rays reads, built from a finished tracks-only fit.
# It can serve as that fit's pre.sh (fit_two_stage.sh runs <runs>/<run>/pre.sh before the stages and goes on only when
# it exits 0):
#   store_from_fit.sh <tracks-only run dir> <out dir> <masked scan zarr URL> <fit level> <voxel um>
# <voxel um> is the voxel size at <fit level>: 9.596 for level 2 of a 2.399 um scan, 9.362 for level 0 of a 9.362 um
# scan. Needs VILLA, WINDCON and MODEL (paths.sh); the build runs the model and the scan's interpolation on the card.
#
# 1. Waits, sleeping, until <run dir>/FINISHED exists (fit_two_stage.sh writes it after the run's last stage and the
#    first try of its scoring). A run that gave up, or whose last stage has no exit=0 in DONE, no
#    checkpoint_fitted.ckpt or no overrides.json, is an error (exit 3).
# 2. One call per <out> at a time (flock on <out>/.store_from_fit.lock, taken after the wait): a second call on the
#    same <out> waits for the first, then finds the store and redoes only the links. A store, or a store.partial,
#    seeded on another checkpoint is refused (exit 3).
# 3. <out>/seed_dataset links four items of the dataset the run was fitted on, read off the "Command being timed" line
#    that /usr/bin/time writes at the end of <run dir>/fit.log (or <run dir>_Va/fit.log; both stages must name the
#    same dataset): spiral-scroll.json, umbilicus.json, tracks/ and lasagna_inputs/. No outer shell, store or
#    annotation of that dataset reaches the new one, so the shell is always the one made from the scan's mask.
# 4. Repairs what a stop can leave half-written in build_store.py's <out>/store.partial: an unreadable arguments.json
#    (removed with seed_rays.npz, so the seeds are drawn again), a final save cut short (shard_00000 without a complete
#    manifest.json: removed, the finished parts stay), a store saved but not moved (moved to <out>/store).
# 5. Unless the store exists: (a) with PREFETCH=1 (the default; 0 skips it), fetches every chunk row of the scan level
#    that the run's z range meets (plus 96 slices) into windcon's chunk cache with PREFETCH_THREADS threads (default
#    24), by prefetch_scan_rows.py of this folder, because the build's own 8 reading threads are bound by the network on
#    rows not yet on disk (on PHerc. 0332 window 2: 1.1 to 2.6 slabs per second, against 3.3 to 6.0 with the rows on
#    disk); a failed fetch does not stop the build, which fetches what it lacks itself; (b) unless MIN_FREE_MIB is 0,
#    waits until that many MiB of the card are free (default 6000; a build on PHerc. 0332 held 5,326 MiB ninety
#    seconds after its start). Without nvidia-smi it does not wait.
# 6. Steps 1-4 of windcon's experiments/winding_inference/rays_for_scroll.sh as of commit 4584848, as NO_FIT=1 runs
#    them on <out>/seed_dataset: the same tools with the same arguments in the same order, with VILLA, WINDCON and MODEL
#    in place of that script's fixed folders and run.sh's environment made by villa_run (paths.sh):
#    a. the scan's chunk cache folder for <URL>/<fit level> (windcon.zarr_io; fetches the .zarray the first time);
#    b. unless <out>/store/manifest.json exists, build_store.py --checkpoint <run>/checkpoint_fitted.ckpt --umbilicus
#       <seed_dataset>/umbilicus.json --volume <cache> --model $MODEL --out <out>/store --winding-step 8 --seed-spacing
#       96 --columns 3 --step <9.6 / voxel um, 4 decimals> --outside cut --batch-size 1 --extract-threads 8: a ray slab
#       every 96 voxels on every 8th winding of the fit, from its output_first_winding; 3 x 3 rays per slab, sampled at
#       9.6 um, each cut where it leaves the masked scroll;
#    c. unless <out>/outer_shell/meta.json exists, make_outer_shell.py --volume <URL> --mask-level 5 --fit-level <fit
#       level> --umbilicus <seed_dataset>/umbilicus.json --z-begin <z0> --z-end <z1> --out <out>/outer_shell, with z0
#       and z1 from <run>/overrides.json: the outer shell read off the scan's mask;
#    d. with CORE_RADIUS above 0 (the default: 230; voxels of the fit level; 0 keeps everything), the core taken out
#       of what the fit with rays reads: <out>/store_core<R>, the store without the crossings nearer than R to the
#       axis (windcon's filter_rays_core.py), and <out>/tracks_core<R>, the seed dataset's track store without the
#       tracks whose two ends both lie within R of the axis (windcon's filter_tracks_core.py: the rule of villa
#       main's track_inner_exclusion_radius, which the pinned fitter does not have; it writes a second track store,
#       2.54 GiB for PHerc. 0332). Each is made once;
#    e. <out>/dataset: the seed dataset's items linked, spiral-scroll.json copied, the store (d's, or b's) linked as
#       winding_inference, the tracks (d's, or the seed dataset's) as tracks and the shell as outer_shell;
#       <out>/dataset/CORE_RADIUS records the radius. A dataset made with another radius is refused (exit 3): the
#       fit that reads it must not get other inputs when it resumes;
#    f. <out>/rays.json: <run>/overrides.json with the eight keys of configs/$RAYS.json (default rays_pair36: the
#       rays' pair term at weight 36, the adjacent-crossing term off, the shell's own loss off, its confidence gate at
#       0); a one-stage fit with rays can read it.
# 7. Exits 0 only when step 6 exited 0, <out>/store/manifest.json is complete and <out>/dataset holds every item the
#    fit reads. A stop (exit 130, 137 or 143) is passed on, so fit_two_stage.sh does not count it as a failure.
# Resumable: build_store.py keeps each finished part of 512 slabs in <out>/store.partial, and a call with the same
# arguments goes on from there.
# DRY=1 prints what it would do with every command; it writes nothing, waits for nothing and reads nothing from the
# network. While the seed run has no fit.log or overrides.json yet, DRY_DATASET and DRY_Z ("<z0> <z1>") stand in for
# the dataset and the z range it will have.
# POLL: seconds between looks at FINISHED and at the card (default 60).
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=paths.sh
source "$here/paths.sh"
if [ $# -ne 5 ]; then
  echo "usage: store_from_fit.sh <tracks-only run dir> <out dir> <masked scan zarr URL> <fit level> <voxel um>" >&2
  exit 2
fi
need_paths VILLA WINDCON MODEL
W=$WINDCON/experiments/winding_inference; S=$WINDCON/experiments/spiral_fit
run=$(abs_path "${1%/}"); out=$(abs_path "${2%/}"); url=${3%/}; level=$4; voxel_um=$5
[[ $url =~ ^https?:// ]] || { echo "not a URL: $url" >&2; exit 2; }
[[ $level =~ ^[0-9]+$ ]] || { echo "the fit level is a whole number, not $level" >&2; exit 2; }
[[ $voxel_um =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "the voxel size is a number of um, not $voxel_um" >&2; exit 2; }
dry=${DRY:-0}; poll=${POLL:-60}; min_free=${MIN_FREE_MIB:-6000}; prefetch=${PREFETCH:-1}; rays=${RAYS:-rays_pair36}
core=${CORE_RADIUS:-230}
[ -f "$here/configs/$rays.json" ] || { echo "RAYS: no file $here/configs/$rays.json" >&2; exit 2; }
[[ $core =~ ^[0-9]+$ ]] || { echo "CORE_RADIUS is a whole number of voxels (0: keep the core), not $core" >&2; exit 2; }
prefetch_threads=${PREFETCH_THREADS:-24}
view=$out/seed_dataset; partial=$out/store.partial
log() { echo "$(date '+%F %T') store_from_fit: $*"; }

dataset_of() {  # dataset_of <stage dir>: the --dataset of the fit that wrote <stage dir>/fit.log, empty if not there
  [ -f "$1/fit.log" ] || return 0
  tr '\r' '\n' < "$1/fit.log" | grep -a 'Command being timed' | sed -n 's/.*fit_spiral\.py --dataset \(.*\)"$/\1/p' |
    tail -n 1
}
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2> /dev/null | head -n 1; }
manifest_ok() {  # manifest_ok <file>: a complete store manifest (build_store.py writes it last)
  python3 -c 'import json, sys; m = json.load(open(sys.argv[1])); sys.exit(0 if m.get("num_rays") is not None and m.get("shards") else 1)' \
    "$1" 2> /dev/null
}
z_range_of() {  # z_range_of <overrides.json>: "<z_begin> <z_end>"
  python3 -c 'import json, sys; o = json.load(open(sys.argv[1])); print(o["z_begin"], o["z_end"])' "$1" 2> /dev/null
}
made_with() {  # made_with: the CORE_RADIUS <out>/dataset was made with (0 before the setting existed); empty: no dataset
  [ -e "$out/dataset/winding_inference" ] || [ -L "$out/dataset/winding_inference" ] || return 0
  cat "$out/dataset/CORE_RADIUS" 2> /dev/null || echo 0
}

if [ "$dry" = 1 ]; then
  echo "DRY RUN $(date '+%F %T'): store_from_fit.sh $run $out $url $level $voxel_um (writes nothing, does not wait)"
  if [ -f "$run/FINISHED" ]; then
    echo "1. wait: $run/FINISHED exists ($(cat "$run/FINISHED")): no wait"
  else
    echo "1. wait: until $run/FINISHED exists, a look every $poll s; now missing (last line of $run/run.log:" \
      "$(tail -n 1 "$run/run.log" 2> /dev/null || echo none))"
  fi
  echo "2. lock: flock $out/.store_from_fit.lock"
  seed=$(dataset_of "$run"); from=$run/fit.log
  if [ -z "$seed" ]; then seed=$(dataset_of "${run}_Va"); from="${run}_Va/fit.log (the run's last stage has not finished)"; fi
  if [ -z "$seed" ] && [ -n "${DRY_DATASET:-}" ]; then
    seed=$(abs_path "$DRY_DATASET"); from="DRY_DATASET (the run has written no fit.log yet)"
  fi
  echo "3. seed dataset: ${seed:-unknown until the run has finished} (from $from)"
  for item in spiral-scroll.json umbilicus.json tracks lasagna_inputs; do
    if [ -n "$seed" ] && [ -e "$seed/$item" ]; then
      echo "   ln -sfn $(readlink -f "$seed/$item") $view/$item"
    else
      echo "   ln -sfn ${seed:-<seed dataset>}/$item $view/$item   (now: $([ -n "$seed" ] && echo "missing in $seed" || echo 'dataset unknown'))"
    fi
  done
  ov=$run/overrides.json; [ -f "$ov" ] || ov=${run}_Va/overrides.json
  read -r z0 z1 < <(z_range_of "$ov")
  zfrom=$ov
  if [ -z "${z0:-}" ] && [ -n "${DRY_Z:-}" ]; then read -r z0 z1 <<< "$DRY_Z"; zfrom="DRY_Z (the run has no overrides.json yet)"; fi
  if [ -f "$out/store/manifest.json" ]; then
    echo "4. repairs: none needed, the store exists"
    echo "5. scan rows and card: nothing to do, the store exists"
  else
    echo "4. repairs of $partial: $([ -e "$partial" ] && echo "checked before the build" || echo "none (no $partial)")"
    if [ "$prefetch" = 0 ]; then
      echo "5a. scan rows: not fetched ahead (PREFETCH=0)"
    else
      echo "5a. nice -n 19 env PYTHONPATH=$WINDCON/src $WINDCON/.venv/bin/python $here/prefetch_scan_rows.py" \
        "$url/$level ${z0:-?} ${z1:-?} --threads $prefetch_threads"
    fi
    if [ "$min_free" = 0 ]; then
      echo "5b. card: no wait (MIN_FREE_MIB=0)"
    else
      free=$(free_mib)
      echo "5b. card: wait until $min_free MiB are free (now ${free:-?} MiB free$([ -n "$free" ] || echo '; no nvidia-smi answer, so no wait'))"
    fi
  fi
  step=${STEP:-$(python3 -c "print(round(9.6 / $voxel_um, 4))")}
  key=$(python3 -c 'import hashlib, sys; print(hashlib.sha1(sys.argv[1].encode()).hexdigest()[:16])' "$url/$level")
  cache=$WINDCON/data/cache/$key
  echo "6. rays_for_scroll.sh steps 1-4 on $view (z ${z0:-?}-${z1:-?} from $zfrom; step $step voxels)"
  echo "   a. scan cache: $WINDCON/.venv/bin/python -c 'from windcon.zarr_io import ZarrArray; print(ZarrArray(\"$url/$level\").cache)'" \
    "= $cache ($([ -f "$cache/SOURCE" ] && echo "exists, $(cat "$cache/SOURCE")" || echo 'not there yet: it fetches the .zarray'))"
  if [ -f "$out/store/manifest.json" ]; then
    echo "   b. skipped: $out/store/manifest.json exists"
  else
    state="new"
    if [ -f "$partial/arguments.json" ]; then
      parts=$(find "$partial" -maxdepth 1 -name 'part_*.npz' ! -name '*.tmp.npz' | wc -l | tr -d ' ')
      state="resumes $partial: $parts parts of 512 slabs done"
    fi
    echo "   b. cd $VILLA/spiral-fitting && SPIRAL_SCRIPTS_DIR=$VILLA/spiral-fitting VC_SHIM_DEVICE=${VC_SHIM_DEVICE:-cuda}" \
      "PYTHONPATH=$VILLA/vesuvius/src:$WINDCON/src:$W/vc_shim .venv/bin/python $W/build_store.py" \
      "--checkpoint $run/checkpoint_fitted.ckpt --umbilicus $view/umbilicus.json --volume $cache --model $MODEL" \
      "--out $out/store --winding-step 8 --seed-spacing 96 --columns 3 --step $step --outside cut --batch-size 1" \
      "--extract-threads 8   ($state; model $([ -f "$MODEL" ] && echo exists || echo MISSING))"
  fi
  if [ -d "$view/outer_shell" ]; then
    echo "   c. skipped: the seed dataset has outer_shell/"
  elif [ -f "$out/outer_shell/meta.json" ]; then
    echo "   c. skipped: $out/outer_shell/meta.json exists"
  else
    echo "   c. $WINDCON/.venv/bin/python $S/make_outer_shell.py --volume $url --mask-level 5 --fit-level $level" \
      "--umbilicus $view/umbilicus.json --z-begin ${z0:-?} --z-end ${z1:-?} --out $out/outer_shell"
  fi
  rays_store=$out/store; tracks=$view/tracks
  if [ "$core" = 0 ]; then
    echo "   d. core: kept (CORE_RADIUS=0)"
  else
    rays_store=$out/store_core$core; tracks=$out/tracks_core$core/tracks
    echo "   d. core out to $core voxels:"
    echo "      $WINDCON/.venv/bin/python $W/filter_rays_core.py $out/store $view/umbilicus.json $core $rays_store" \
      "  ($([ -f "$rays_store/manifest.json" ] && echo 'skipped: exists' || echo new))"
    echo "      (cd $VILLA/spiral-fitting && .venv/bin/python $S/filter_tracks_core.py $view $core $out/tracks_core$core)" \
      "  ($([ -f "$out/tracks_core$core/filter_tracks_core.json" ] && echo 'skipped: exists' || echo new))"
  fi
  made=$(made_with)
  if [ -n "$made" ] && [ "$made" != "$core" ]; then
    echo "   e. REFUSED (exit 3): $out/dataset was made with CORE_RADIUS=$made, this call has $core"
  else
    echo "   e. mkdir -p $out/dataset; ln -sfn $view/{lasagna_inputs,umbilicus.json} $out/dataset/;" \
      "cp $view/spiral-scroll.json $out/dataset/; ln -sfn $tracks $out/dataset/tracks;" \
      "ln -sfn $rays_store $out/dataset/winding_inference; ln -sfn $out/outer_shell $out/dataset/outer_shell;" \
      "echo $core > $out/dataset/CORE_RADIUS"
  fi
  echo "   f. python3 $here/compose_overrides.py $out/rays.json $run/overrides.json $here/configs/$rays.json"
  echo "7. exit 0 only with a complete $out/store/manifest.json and a full $out/dataset"
  exit 0
fi

# 1. the seed run
if [ ! -f "$run/FINISHED" ]; then
  log "waiting for $run/FINISHED (a look every $poll s)"
  n=0
  while [ ! -f "$run/FINISHED" ]; do
    sleep "$poll"; n=$((n + 1))
    [ $((n % 60)) -eq 0 ] && log "still waiting for $run/FINISHED"
  done
fi
log "$run: $(cat "$run/FINISHED")"
if grep -q '^gave up' "$run/FINISHED"; then log "the seed run gave up: no store"; exit 3; fi
grep -q '^exit=0' "$run/DONE" 2> /dev/null || { log "no exit=0 in $run/DONE"; exit 3; }
[ -s "$run/checkpoint_fitted.ckpt" ] || { log "no $run/checkpoint_fitted.ckpt"; exit 3; }
[ -f "$run/overrides.json" ] || { log "no $run/overrides.json (the z range is read there)"; exit 3; }

# 2. one build per <out>; a store seeded on another run, or a dataset made with another core radius, is refused
mkdir -p "$out" || exit 3
# the folders as rays_for_scroll.sh names them (cd and pwd), so that the paths build_store.py records are the same
run=$(cd "$run" && pwd); out=$(cd "$out" && pwd); view=$out/seed_dataset; partial=$out/store.partial
exec 9>> "$out/.store_from_fit.lock"
if ! flock -n 9; then
  log "another store_from_fit.sh works on $out: waiting for it"
  flock 9
fi
ckpt=$run/checkpoint_fitted.ckpt
for doc in "$out/store/manifest.json:seed_checkpoint" "$partial/manifest.json:seed_checkpoint" "$partial/arguments.json:checkpoint"; do
  had=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get(sys.argv[2]) or "")' "${doc%:*}" "${doc##*:}" 2> /dev/null)
  if [ -n "$had" ] && [ "$had" != "$ckpt" ]; then log "${doc%:*} is seeded on $had, not $ckpt"; exit 3; fi
done
made=$(made_with)
if [ -n "$made" ] && [ "$made" != "$core" ]; then
  log "$out/dataset was made with CORE_RADIUS=$made, this call has $core: call with CORE_RADIUS=$made, or use another <out dir>"
  exit 3
fi

# 3. the seed run's dataset, its scroll inputs only
seed=$(dataset_of "$run"); from=$run/fit.log
if [ -z "$seed" ]; then seed=$(dataset_of "${run}_Va"); from=${run}_Va/fit.log; fi
[ -n "$seed" ] && [ -d "$seed" ] || { log "cannot tell the run's dataset from $run/fit.log or ${run}_Va/fit.log"; exit 3; }
other=$(dataset_of "${run}_Va")
if [ -n "$other" ] && [ "$other" != "$seed" ]; then log "the run's stages read two datasets: $seed and $other"; exit 3; fi
mkdir -p "$view" || exit 3
for item in spiral-scroll.json umbilicus.json tracks lasagna_inputs; do
  [ -e "$seed/$item" ] || { log "$seed has no $item"; exit 3; }
  ln -sfn "$(readlink -f "$seed/$item")" "$view/$item" || exit 3
done
log "seed dataset $seed (from $from): $view links spiral-scroll.json, umbilicus.json, tracks, lasagna_inputs"

# 4. what a stop can leave half-written in build_store.py's folder
if [ ! -f "$out/store/manifest.json" ]; then
  if [ -e "$out/store" ]; then log "$out/store exists without manifest.json: look at it by hand"; exit 3; fi
  if [ -f "$partial/arguments.json" ] && ! python3 -c 'import json, sys; json.load(open(sys.argv[1]))' "$partial/arguments.json" 2> /dev/null; then
    log "unreadable $partial/arguments.json (a stop while it was written): removed with seed_rays.npz"
    rm -f "$partial/arguments.json" "$partial/seed_rays.npz"
  fi
  if [ -e "$partial/shard_00000" ]; then
    if manifest_ok "$partial/manifest.json"; then
      log "$partial holds a store saved but not moved (a stop after the final save): moved to $out/store"
      mv "$partial" "$out/store" || exit 3
    else
      log "$partial holds a final save cut short: shard_00000, ray_source.npy and manifest.json removed, parts kept"
      rm -rf "$partial/shard_00000" "$partial/ray_source.npy" "$partial/manifest.json"
    fi
  fi
fi

# 5. the scan rows on disk, and room on the card for the build
read -r z0 z1 < <(z_range_of "$run/overrides.json")
if [ ! -f "$out/store/manifest.json" ] && [ "$prefetch" != 0 ]; then
  log "fetching the scan rows of z $z0-$z1 into the cache ($prefetch_threads threads)"
  nice -n 19 env PYTHONPATH="$WINDCON/src${PYTHONPATH:+:$PYTHONPATH}" "$WINDCON/.venv/bin/python" \
    "$here/prefetch_scan_rows.py" "$url/$level" "$z0" "$z1" --threads "$prefetch_threads" 2>&1 | tail -n 1
fi
if [ ! -f "$out/store/manifest.json" ] && [ "$min_free" != 0 ]; then
  free=$(free_mib)
  if [ -n "$free" ] && [ "$free" -lt "$min_free" ]; then
    log "waiting until $min_free MiB of the card are free (now $free MiB free)"
    while free=$(free_mib) && [ -n "$free" ] && [ "$free" -lt "$min_free" ]; do
      sleep "$poll"
    done
  fi
  log "the card: ${free:-?} MiB free"
fi

# 6. rays_for_scroll.sh steps 1-4 (NO_FIT=1), on the seed dataset view
log "rays_for_scroll.sh steps 1-4: $view $run $out $url $level $voxel_um"
(
  set -euo pipefail
  dataset=$view
  STEP=${STEP:-$(python3 -c "print(round(9.6 / $voxel_um, 4))")}
  read -r z0 z1 < <(z_range_of "$run/overrides.json")
  cache=$("$WINDCON/.venv/bin/python" -c 'import sys
sys.path.insert(0, sys.argv[1])
from windcon.zarr_io import ZarrArray
print(ZarrArray(sys.argv[2]).cache)' "$WINDCON/src" "$url/$level")
  if [ ! -f "$out/store/manifest.json" ]; then
    log "rays: step $STEP voxels, z $z0-$z1"
    villa_run build_store.py --checkpoint "$run/checkpoint_fitted.ckpt" --umbilicus "$dataset/umbilicus.json" \
      --volume "$cache" --model "$MODEL" --out "$out/store" --winding-step 8 --seed-spacing 96 --columns 3 \
      --step "$STEP" --outside cut --batch-size 1 --extract-threads 8
  fi
  shell="$dataset/outer_shell"
  if [ ! -d "$shell" ]; then
    shell="$out/outer_shell"
    [ -f "$shell/meta.json" ] || "$WINDCON/.venv/bin/python" "$S/make_outer_shell.py" --volume "$url" \
      --mask-level 5 --fit-level "$level" --umbilicus "$dataset/umbilicus.json" --z-begin "$z0" --z-end "$z1" \
      --out "$shell"
  fi
  rays_store=$out/store; tracks=$dataset/tracks
  if [ "$core" != 0 ]; then
    rays_store=$out/store_core$core
    if [ ! -f "$rays_store/manifest.json" ]; then
      log "core: the ray crossings within $core voxels of the axis taken out"
      "$WINDCON/.venv/bin/python" "$W/filter_rays_core.py" "$out/store" "$dataset/umbilicus.json" "$core" "$rays_store"
    fi
    if [ ! -f "$out/tracks_core$core/filter_tracks_core.json" ]; then
      log "core: the tracks with both ends within $core voxels of the axis taken out"
      rm -rf "$out/tracks_core$core.partial"  # what a stop of filter_tracks_core.py leaves; it refuses to overwrite
      (cd "$VILLA/spiral-fitting" && .venv/bin/python "$S/filter_tracks_core.py" "$dataset" "$core" "$out/tracks_core$core")
    fi
    tracks=$out/tracks_core$core/tracks
  fi
  mkdir -p "$out/dataset"
  echo "$core" > "$out/dataset/CORE_RADIUS"  # before the store's link: made_with reads it once that link is there
  for item in "$dataset"/*; do
    case "$(basename "$item")" in winding_inference | outer_shell | spiral-scroll.json | tracks) continue ;; esac
    ln -sfn "$item" "$out/dataset/$(basename "$item")"
  done
  cp "$dataset/spiral-scroll.json" "$out/dataset/spiral-scroll.json"
  ln -sfn "$tracks" "$out/dataset/tracks"
  ln -sfn "$rays_store" "$out/dataset/winding_inference"
  ln -sfn "$shell" "$out/dataset/outer_shell"
  python3 "$here/compose_overrides.py" "$out/rays.json" "$run/overrides.json" "$here/configs/$rays.json"
  log "dataset $out/dataset (core radius $core), overrides $out/rays.json ($rays)"
)
code=$?
case "$code" in 130 | 137 | 143) log "stopped (exit $code)"; exit "$code" ;; esac

# 7. done only with the store and the whole dataset
missing=""
for item in spiral-scroll.json umbilicus.json tracks lasagna_inputs winding_inference/manifest.json outer_shell/meta.json; do
  [ -e "$out/dataset/$item" ] || missing="$missing $item"
done
if [ "$code" = 0 ] && manifest_ok "$out/store/manifest.json" && manifest_ok "$out/dataset/winding_inference/manifest.json" && [ -z "$missing" ]; then
  summary=$(python3 -c 'import json, sys; m = json.load(open(sys.argv[1])); print("{:,} rays, {:,} crossings, {:,} slabs".format(m["num_rays"], m["num_crossings"], m["num_slabs"]))' "$out/store/manifest.json")
  kept=$(python3 -c 'import json, sys; m = json.load(open(sys.argv[1])); print("{:,} rays, {:,} crossings".format(m["num_rays"], m["num_crossings"]))' "$out/dataset/winding_inference/manifest.json")
  log "done: $out/store ($summary), dataset $out/dataset (core radius $core: the fit reads $kept)"
  exit 0
fi
log "not done: steps 1-4 exit $code; store manifest $([ -f "$out/store/manifest.json" ] && echo present || echo missing); missing in $out/dataset:${missing:- none}"
[ "$code" = 0 ] && exit 1
exit "$code"
