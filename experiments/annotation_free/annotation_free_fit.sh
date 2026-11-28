#!/usr/bin/env bash
# The recipe in one command: a fit with tracks and normals only, a winding-model ray store built from it, and a fit
# with the rays in the loss under the team's fit settings. Resumable at every step: after a stop, call it again with
# the same arguments.
#   annotation_free_fit.sh <dataset> <out dir> <masked scan zarr URL> <fit level> <voxel um> <z begin> <z end>
# <dataset> is a fit_spiral.py dataset folder (spiral-scroll.json, umbilicus.json, tracks/, lasagna_inputs/); <voxel
# um> is the voxel size at <fit level> (9.596 for level 2 of a 2.399 um scan). Needs VILLA, WINDCON and MODEL
# (paths.sh) and a card (fit_two_stage.sh, store_from_fit.sh).
#
# Environment:
#   SEED_FIT     the fit the store is seeded on (step 1): "team" (the default) or "defaults".
#                team: the team's fit settings, configs/team_fit_V{a,b}.json with SCROLL_KEYS, in two stages (stage 1
#                  to step 10,000, stage 2 on to step 25,000), run <out>/runs/team_s<SEED>. Step 1 is then the
#                  tracks-only fit of the README's tables, and with output_first_winding 1 the store's rays start at
#                  winding 1.
#                defaults: the fitter's defaults on tracks, normals and the gradient magnitude (its density term at the
#                  pin's weight 12), configs/baseline_defaults.json, one stage of 30,000 steps, run
#                  <out>/runs/defaults_s<SEED>; its store's rays start at winding 10. On PHerc. 0332 z 2500-3500 a store
#                  seeded this way and one seeded on the team's settings gave one fit (README, "It reproduces").
#   RAYS         the keys the fit with rays adds (step 3): the name of a file in configs/ without ".json".
#                rays_pair36 (the default): the rays' pair term at weight 36 (crossings 3 to 15 apart on one ray), the
#                  adjacent-crossing term off. With the core out (CORE_RADIUS) it is the recipe: on the whole of
#                  PHerc. 0332, 57.01 % of the line points within a quarter winding after two stages (seed 1), 55.89
#                  and 56.00 % after the first (seeds 1 and 2). A single window depends on the seed: on z 3500-4500,
#                  core in, first stage, 51.98 % with seed 1 and 35.16 % with seed 2 (README, "Single windows").
#                rays_w36: both terms at weight 36, our first setting. On the whole scroll with the core out it
#                  scores as the pair term does (56.35 %, first stage); with the core in, 39.96 % against 43.64 %
#                  (README, "What each step adds").
#   SEED         optimizer_random_seed of both fits (default 1).
#   SCROLL_KEYS  a JSON file of per-scroll keys added to the team's settings (steps 1 with "team", and 3); none by
#                default. PHerc. 0332: configs/scroll_PHerc0332.json. They are not added to the fitter-defaults fit.
#   SCORE        a scoring command run once after each fit, with {run} and {dir} as in fit_two_stage.sh (default '-':
#                none). PHerc. 0332: 'bash <this folder>/score/score332_team.sh {dir}'.
#   CORE_RADIUS  a radius in voxels of the fit level (default 230; 0 keeps the core). The fit with rays (step 3) does
#                not read the ray crossings nearer than this to the axis, nor the tracks whose two ends both lie
#                within it (the rule of villa main's track_inner_exclusion_radius, 230 in the team's settings for
#                PHerc. 0332). store_from_fit.sh makes both filtered copies; the fit of step 1 reads every track.
#                With the core in, one fit of the whole of PHerc. 0332 lost the hand-traced lines above z 3000
#                (README, "The whole scroll in one fit"). Leaving out either of the two is enough: with the ray
#                crossings read, or with those tracks read, the fit scores as the recipe ("Which part of the core").
#   MIN_FREE_MIB, POLL, STEP, VC_SHIM_DEVICE: passed on to store_from_fit.sh.
#   DRY=1        prints every command of the three steps, from fit_two_stage.sh and store_from_fit.sh, and writes
#                nothing (no network either).
# Steps:
#   0. <out>/configs/: the override files of the two fits, made by compose_overrides.py with z begin, z end and SEED
#      (written once; a later call whose settings compose to other files stops, exit 2, rather than resume a run under
#      other settings);
#   1. fit_two_stage.sh <seed run> <dataset> <out>/runs <stage-1 overrides> <stage-2 overrides|-> - "$SCORE";
#   2. store_from_fit.sh <out>/runs/<seed run> <out>/store_<seed run> <URL> <fit level> <voxel um>;
#   3. fit_two_stage.sh rays_<seed run> <out>/store_<seed run>/dataset <out>/runs <team stage 1 + rays> <team stage
#      2 + rays> - "$SCORE": the fit with rays, from scratch, its result in <out>/runs/rays_<seed run>.
# Exit 0 when the fit with rays has finished; 1 when a step is not finished yet (call again); 2 for wrong arguments
# or settings; 3 when a step gave up or was refused (its log says why).
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=paths.sh
source "$here/paths.sh"
if [ $# -ne 7 ]; then
  echo "usage: annotation_free_fit.sh <dataset> <out dir> <masked scan zarr URL> <fit level> <voxel um> <z begin>" \
    "<z end>" >&2
  exit 2
fi
need_paths VILLA WINDCON MODEL
dataset=$(abs_path "${1%/}"); out=$(abs_path "${2%/}"); url=${3%/}; level=$4; voxel_um=$5; z0=$6; z1=$7
[[ $z0 =~ ^[0-9]+$ && $z1 =~ ^[0-9]+$ && $z0 -lt $z1 ]] || { echo "z begin and z end are whole numbers, begin < end" >&2; exit 2; }
seed=${SEED:-1}; seed_fit=${SEED_FIT:-team}; score=${SCORE:--}; dry=${DRY:-0}; rays=${RAYS:-rays_pair36}
core=${CORE_RADIUS:-230}
[[ $core =~ ^[0-9]+$ ]] || { echo "CORE_RADIUS is a whole number of voxels (0: keep the core), not $core" >&2; exit 2; }
[[ $seed =~ ^[0-9]+$ ]] || { echo "SEED is a whole number, not $seed" >&2; exit 2; }
keys=()
if [ -n "${SCROLL_KEYS:-}" ]; then
  [ -f "$SCROLL_KEYS" ] || { echo "SCROLL_KEYS: no file $SCROLL_KEYS" >&2; exit 2; }
  keys=("$(abs_path "$SCROLL_KEYS")")
fi
C=$here/configs; runs=$out/runs; cfg=$out/configs
[ -f "$C/$rays.json" ] || { echo "RAYS: no file $C/$rays.json" >&2; exit 2; }
export RAYS=$rays CORE_RADIUS=$core  # store_from_fit.sh writes <store folder>/rays.json and the dataset from them
set_run=(--set "z_begin=$z0" "z_end=$z1" "optimizer_random_seed=$seed")
case "$seed_fit" in
  defaults)
    seed_run=defaults_s$seed
    seed_cfgs=("$seed_run.json:$C/baseline_defaults.json") ;;
  team)
    seed_run=team_s$seed
    seed_cfgs=("${seed_run}_Va.json:$C/team_fit_Va.json" "${seed_run}_Vb.json:$C/team_fit_Vb.json") ;;
  *) echo "SEED_FIT is defaults or team, not $seed_fit" >&2; exit 2 ;;
esac
rays_run=rays_$seed_run
store=$out/store_$seed_run
rays_cfgs=("${rays_run}_Va.json:$C/team_fit_Va.json" "${rays_run}_Vb.json:$C/team_fit_Vb.json")
log() { echo "$(date '+%F %T') annotation_free_fit: $*"; }

compose_cmd() {  # compose_cmd <target in configs/> <first file> <with keys?>: the compose_overrides.py arguments
  local parts=("$2")
  case "$1" in
    "$seed_run.json") ;;  # the fitter-defaults fit: no per-scroll keys
    rays_*) parts+=("$C/$rays.json" ${keys[@]+"${keys[@]}"}) ;;
    *) parts+=(${keys[@]+"${keys[@]}"}) ;;
  esac
  printf '%q ' python3 "$here/compose_overrides.py" "$cfg/$1" "${parts[@]}" "${set_run[@]}"
}

if [ "$dry" = 1 ]; then
  echo "DRY RUN $(date '+%F %T'): annotation_free_fit.sh $dataset $out $url $level $voxel_um $z0 $z1" \
    "(SEED_FIT=$seed_fit, RAYS=$rays, CORE_RADIUS=$core, SEED=$seed, SCROLL_KEYS=${SCROLL_KEYS:-none}, SCORE=$score;" \
    "writes nothing)"
  echo "== step 0: the override files"
  for item in "${seed_cfgs[@]}" "${rays_cfgs[@]}"; do
    target=${item%%:*}; first=${item#*:}
    eval "set -- $(compose_cmd "$target" "$first")"
    state="new"; [ -f "$cfg/$target" ] && state="exists: kept if equal, else the call stops"
    echo "$* ($state)"
    "${@:1:2}" - "${@:4}" | python3 -c 'import json, sys
o = json.load(sys.stdin)
print("   ", len(o), "keys:", ", ".join(f"{k} {json.dumps(v)}" for k, v in o.items()))'
  done
  echo "== step 1: the fit the store is seeded on ($seed_fit)"
  if [ "$seed_fit" = defaults ]; then
    DRY=1 bash "$here/fit_two_stage.sh" "$seed_run" "$dataset" "$runs" "$cfg/$seed_run.json" - - "$score"
  else
    DRY=1 bash "$here/fit_two_stage.sh" "$seed_run" "$dataset" "$runs" "$cfg/${seed_run}_Va.json" \
      "$cfg/${seed_run}_Vb.json" - "$score"
  fi
  echo "== step 2: the ray store, mask shell and dataset"
  DRY=1 DRY_DATASET=$dataset DRY_Z="$z0 $z1" bash "$here/store_from_fit.sh" "$runs/$seed_run" "$store" "$url" \
    "$level" "$voxel_um"
  echo "== step 3: the fit with rays"
  DRY=1 bash "$here/fit_two_stage.sh" "$rays_run" "$store/dataset" "$runs" "$cfg/${rays_run}_Va.json" \
    "$cfg/${rays_run}_Vb.json" - "$score"
  exit 0
fi

[ -f "$dataset/spiral-scroll.json" ] || { echo "no fit_spiral.py dataset at $dataset (no spiral-scroll.json)" >&2; exit 2; }

# 0. the override files, written once
mkdir -p "$cfg" "$runs" || exit 2
for item in "${seed_cfgs[@]}" "${rays_cfgs[@]}"; do
  target=${item%%:*}; first=${item#*:}
  eval "set -- $(compose_cmd "$target" "$first")"
  tmp=$cfg/.$target.new
  "${@:1:2}" "$tmp" "${@:4}" || exit 2
  if [ ! -f "$cfg/$target" ]; then
    mv "$tmp" "$cfg/$target"
    log "wrote $cfg/$target"
  elif cmp -s "$tmp" "$cfg/$target"; then
    rm -f "$tmp"
  else
    rm -f "$tmp"
    echo "$cfg/$target holds other settings than this call composes (diff it with: $*). Use another <out dir>," \
      "or remove the file if its run has not started." >&2
    exit 2
  fi
done

fit() {  # fit <run> <dataset> <stage-1 overrides> <stage-2 overrides|->: 0 finished, 1 not yet, 2 or 3 stop for good
  local code
  bash "$here/fit_two_stage.sh" "$1" "$2" "$runs" "$3" "$4" - "$score"; code=$?
  if [ -f "$runs/$1/FINISHED" ]; then
    if grep -q '^gave up' "$runs/$1/FINISHED"; then log "$1 gave up: $runs/$1/run.log"; return 3; fi
    return 0
  fi
  [ "$code" = 2 ] && return 2
  log "$1 is not finished yet (fit_two_stage.sh exit $code): call again to resume"
  return 1
}

# 1. the fit the store is seeded on
log "step 1: $seed_run ($seed_fit) on $dataset"
if [ "$seed_fit" = defaults ]; then
  fit "$seed_run" "$dataset" "$cfg/$seed_run.json" - || exit $?
else
  fit "$seed_run" "$dataset" "$cfg/${seed_run}_Va.json" "$cfg/${seed_run}_Vb.json" || exit $?
fi

# 2. the ray store, the mask shell and the dataset with both
log "step 2: the store $store from $runs/$seed_run (core radius $core)"
bash "$here/store_from_fit.sh" "$runs/$seed_run" "$store" "$url" "$level" "$voxel_um"; code=$?
case "$code" in
  0) ;;
  2 | 3) log "store_from_fit.sh exit $code: see its messages above"; exit "$code" ;;
  *) log "the store is not finished (store_from_fit.sh exit $code): call again to resume"; exit 1 ;;
esac

# 3. the fit with rays
log "step 3: $rays_run on $store/dataset"
fit "$rays_run" "$store/dataset" "$cfg/${rays_run}_Va.json" "$cfg/${rays_run}_Vb.json" || exit $?
log "finished: $runs/$rays_run/checkpoint_fitted.ckpt"
