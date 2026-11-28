#!/usr/bin/env bash
# One spiral fit in the two stages of the team's settings, resumable after a stop:
#   fit_two_stage.sh <run> <dataset> <runs folder> <stage-1 overrides> <stage-2 overrides|-> <start checkpoint|-> \
#       '<scoring command>|-'
# Needs VILLA (paths.sh): villa at 5a4388f with spiral-fitting/.venv. Runs on Linux with an NVIDIA card, nvidia-smi,
# GNU time (/usr/bin/time -v) and flock.
#
# Stage 1 runs the stage-1 overrides for their steps (10,000 in configs/team_fit_Va.json), from scratch or from
# <start checkpoint>, in <runs>/<run>_Va. Stage 2 resumes from stage 1's final checkpoint with the stage-2 overrides up
# to their steps (25,000 in configs/team_fit_Vb.json), in <runs>/<run>. With '-' for the stage-2 overrides there is
# one stage, in <runs>/<run>.
# A stage is one call of fit_spiral.py as windcon's experiments/spiral_fit/run_fit.sh makes it (run_fit below, with
# VILLA in place of that script's fixed folder): the overrides in FIT_SPIRAL_CONFIG_OVERRIDES and copied to
# <stage>/overrides.json, FIT_SPIRAL_RUN_DIR=<stage>, no meshes (FIT_SPIRAL_SKIP_SAVE_MESH=1), the fitter's output in
# <stage>/fit.log under /usr/bin/time -v (whose "Command being timed" line names the dataset), the card's memory in
# use every 0.5 s in <stage>/gpu_mem.log, and <stage>/DONE with "exit=<status> elapsed=... peak_gpu_MiB=...".
# Resume: fit_spiral.py rewrites <stage>/checkpoint_fitted.ckpt every 1,000 steps. A stage that starts again and finds
# that file (an earlier attempt was stopped) renames it autosave_<n>.ckpt (the newest two autosaves are kept; fit.log
# and gpu_mem.log become fit_part<n>.log and gpu_mem_part<n>.log) and resumes from it (FIT_SPIRAL_RESUME_PATH); without
# it, from the newest autosave. A start checkpoint (for stage 2: stage 1's final checkpoint) is copied in as
# autosave_0.ckpt only while the stage holds no checkpoint and no autosave at all.
# Failures: a stage that ends without exit=0 in DONE is run again by the next call. A stop (exit 130, 137 or 143, or no
# DONE) is not counted; any other exit status is, in <stage>/failures, and after three the run is given up.
# To stop a fit: `kill -INT <pid of its ".venv/bin/python fit_spiral.py">`. The fitter is started with SIGINT at its
# default (DEFAULT_INT of paths.sh), also when this script runs in the background, and ends with exit 130; the next
# call resumes from the newest autosave. Under NVIDIA MPS never TERM or KILL one fit: a client killed that way can
# take the MPS server and every other fit on the card with it.
# Optional <runs>/<run>/pre.sh (for example a store_from_fit.sh call that builds the ray store this run reads; it may
# use the card and must be resumable): it runs before the stages, its output in pre.log, until it has exited 0 once
# (PRE_DONE). A stop or a failure ends this call with exit 1; three failures (pre_failures) give the run up.
# After the last stage the scoring command runs under nice 19 with 4 threads: {run} in it becomes <run>, {dir}
# <runs>/<run>; its output goes to <runs>/<run>/score.log. Exit 0 writes <runs>/<run>/SCORED ("exit=0 <time>"). Any
# other exit is a line in <runs>/<run>/score_failures (a stop, exit 130, 137 or 143, is not counted), and the next call
# scores again, only that (the stages are done), until three failures; then the run stays unscored. '-': no scoring.
# <runs>/<run>/FINISHED marks the end of the fit: "finished <time>", written once whatever the scoring did, or
# "gave up <time>" after three failures of a stage. The log of the calls is <runs>/<run>/run.log. One call per run at
# a time (flock on <runs>/<run>/.fit_two_stage.lock; the fit inherits the lock, so it also outlives a killed caller).
# Exit 0 when the run is finished and scored (or has no scoring command, or its scoring failed three times), also when
# it was before or when another call holds its lock; 1 when it is not finished yet, was given up, or its scoring did
# not end with exit 0 in this call; 2 for wrong arguments.
# DRY=1 prints what this call would do, with every command, and writes nothing.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=paths.sh
source "$here/paths.sh"
if [ $# -ne 7 ]; then
  echo "usage: fit_two_stage.sh <run> <dataset> <runs folder> <stage-1 overrides> <stage-2 overrides|->" \
    "<start checkpoint|-> '<scoring command>|-'" >&2
  exit 2
fi
need_paths VILLA
run=$1; ds=$(abs_path "$2"); runs=$(abs_path "$3"); ova=$(abs_path "$4"); ovb=$5; start=$6; score=$7
[ "$ovb" = "-" ] || ovb=$(abs_path "$ovb")
if [ "$start" = "-" ]; then start=""; else start=$(abs_path "$start"); fi
[ "$score" = "-" ] && score=""
final=$runs/$run
scored() {  # scored: 0 when no scoring is left: no scoring command, SCORED with exit=0, or three scoring failures
  [ -z "$score" ] || grep -q '^exit=0' "$final/SCORED" 2> /dev/null ||
    [ "$(cat "$final/score_failures" 2> /dev/null | wc -l)" -ge 3 ]
}

if [ "${DRY:-0}" = 1 ]; then
  plan() {  # plan <stage dir> <overrides> <start checkpoint or empty> <first|then>: the next attempt of one stage
    local dir=$1 ov=$2 from=$3 when=$4 resume="" n=0 f what after=""
    [ "$when" = then ] && after="once stage 1 has finished: "
    what=$(python3 -c 'import json, sys
o = json.load(open(sys.argv[1])); g = lambda k: o.get(k, "?")
print("%s steps, z %s-%s, seed %s" % (g("optimizer_num_training_steps"), g("z_begin"), g("z_end"),
                                      g("optimizer_random_seed")))' "$ov" 2> /dev/null || echo "overrides not readable now")
    echo "stage $(basename "$dir") ($what):"
    if grep -q '^exit=0' "$dir/DONE" 2> /dev/null; then
      echo "  finished before ($(cat "$dir/DONE")): skipped"
      return
    fi
    if [ "$(cat "$dir/failures" 2> /dev/null | wc -l)" -ge 3 ]; then
      echo "  three failures in $dir/failures: the run would be given up"
      return
    fi
    if [ -f "$dir/checkpoint_fitted.ckpt" ]; then
      for f in "$dir"/autosave_*.ckpt; do
        [ -e "$f" ] || continue
        f=${f##*/autosave_}; f=${f%.ckpt}
        [[ $f =~ ^[0-9]+$ ]] && [ "$f" -ge "$n" ] && n=$((f + 1))
      done
      echo "  mv $dir/checkpoint_fitted.ckpt $dir/autosave_$n.ckpt (fit.log and gpu_mem.log to fit_part$n.log and" \
        "gpu_mem_part$n.log; the newest two autosaves kept)"
      resume=$dir/autosave_$n.ckpt
    elif compgen -G "$dir/autosave_*.ckpt" > /dev/null; then
      resume=$(ls -t "$dir"/autosave_*.ckpt | head -n 1)
    elif [ -n "$from" ]; then
      echo "  ${after}cp $from $dir/autosave_0.ckpt"
      resume=$dir/autosave_0.ckpt
    fi
    echo "  mkdir -p $dir; cp $ov $dir/overrides.json"
    echo "  cd $VILLA/spiral-fitting && FIT_SPIRAL_CONFIG_OVERRIDES=\"\$(cat $ov)\" FIT_SPIRAL_RUN_DIR=$dir" \
      "FIT_SPIRAL_SKIP_SAVE_MESH=1${resume:+ FIT_SPIRAL_RESUME_PATH=$resume} PYTHONUNBUFFERED=1" \
      "$DEFAULT_INT_SHOWN /usr/bin/time -v .venv/bin/python fit_spiral.py --dataset $ds > $dir/fit.log 2>&1"
    echo "  beside it: nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $dir/gpu_mem.log;" \
      "then $dir/DONE"
  }
  echo "DRY RUN $(date '+%F %T'): fit_two_stage.sh $run (writes nothing)"
  echo "  dataset $ds$([ -f "$ds/spiral-scroll.json" ] || echo ' (no spiral-scroll.json there now)'); villa" \
    "$VILLA$([ -x "$VILLA/spiral-fitting/.venv/bin/python" ] || echo ' (no spiral-fitting/.venv there now)')"
  if [ -f "$final/FINISHED" ] && { grep -q '^gave up' "$final/FINISHED" || scored; }; then
    echo "$final/FINISHED exists ($(cat "$final/FINISHED")): nothing to do"
    exit 0
  fi
  if [ -f "$final/FINISHED" ]; then
    echo "$final/FINISHED exists ($(cat "$final/FINISHED")) and $final/SCORED does not say exit=0: only the" \
      "scoring is left"
  else
    if [ -f "$final/pre.sh" ] && [ ! -f "$final/PRE_DONE" ]; then
      echo "pre.sh first: bash $final/pre.sh >> $final/pre.log 2>&1 (until it exits 0 once)"
    fi
    if [ "$ovb" = "-" ]; then
      plan "$final" "$ova" "$start" first
    else
      plan "$runs/${run}_Va" "$ova" "$start" first
      plan "$final" "$ovb" "$runs/${run}_Va/checkpoint_fitted.ckpt" then
    fi
  fi
  if [ -n "$score" ]; then
    cmd=${score//\{run\}/$run}; cmd=${cmd//\{dir\}/$final}
    echo "scoring: OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 nice -n 19" \
      "bash -c '$cmd' > $final/score.log 2>&1; exit 0 writes $final/SCORED, another exit a line in" \
      "$final/score_failures ($(cat "$final/score_failures" 2> /dev/null | wc -l | tr -d ' ') so far; the third ends" \
      "the tries)"
  else
    echo "scoring: none"
  fi
  echo "then: $final/FINISHED, unless it exists"
  exit 0
fi

mkdir -p "$final" || exit 1
if [ -f "$final/FINISHED" ] && { grep -q '^gave up' "$final/FINISHED" || scored; }; then exit 0; fi
exec 8>> "$final/.fit_two_stage.lock"  # one call per run; the fit inherits the lock, so it also outlives a killed caller
if ! flock -n 8; then
  echo "$(date '+%F %T') $run: another fit_two_stage.sh call runs this run ($final/.fit_two_stage.lock)" >&2
  exit 0
fi
log() { echo "$(date '+%F %T') $run: $*" | tee -a "$final/run.log"; }

run_fit() (  # run_fit <dataset> <stage dir> <overrides> [<resume checkpoint>]: one fit_spiral.py call, as windcon's
  # experiments/spiral_fit/run_fit.sh makes it
  root=$1; run_dir=$2; overrides=$3
  mkdir -p "$run_dir"
  cp "$overrides" "$run_dir/overrides.json"
  cd "$VILLA/spiral-fitting" || exit 1
  FIT_SPIRAL_CONFIG_OVERRIDES=$(cat "$overrides")
  export FIT_SPIRAL_CONFIG_OVERRIDES
  export FIT_SPIRAL_RUN_DIR="$run_dir"
  export FIT_SPIRAL_SKIP_SAVE_MESH=1
  export PYTHONUNBUFFERED=1
  if [ -n "${4:-}" ]; then export FIT_SPIRAL_RESUME_PATH="$4"; else unset FIT_SPIRAL_RESUME_PATH; fi
  # Whole-card memory in use, sampled every 0.5 s (includes any other process on the card).
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$run_dir/gpu_mem.log" &
  smi=$!
  trap 'kill $smi 2> /dev/null || true' EXIT
  began=$(date +%s)
  status=0
  "${DEFAULT_INT[@]}" /usr/bin/time -v .venv/bin/python fit_spiral.py --dataset "$root" > "$run_dir/fit.log" 2>&1 \
    || status=$?
  echo "exit=$status elapsed=$(( $(date +%s) - began ))s peak_gpu_MiB=$(sort -n "$run_dir/gpu_mem.log" | tail -n 1)" \
    | tee "$run_dir/DONE"
  exit "$status"
)

stage() {  # stage <stage dir> <overrides>: one attempt, resumed from the newest autosave if there is one
  local dir=$1 ov=$2 resume="" n=0 f
  rm -f "$dir"/checkpoint_fitted.ckpt.tmp-*  # a save the stop interrupted (fit_spiral.py writes a temporary, then renames)
  if [ -f "$dir/checkpoint_fitted.ckpt" ]; then
    for f in "$dir"/autosave_*.ckpt; do
      [ -e "$f" ] || continue
      f=${f##*/autosave_}; f=${f%.ckpt}
      [[ $f =~ ^[0-9]+$ ]] && [ "$f" -ge "$n" ] && n=$((f + 1))
    done
    mv "$dir/checkpoint_fitted.ckpt" "$dir/autosave_$n.ckpt"
    [ -f "$dir/fit.log" ] && mv "$dir/fit.log" "$dir/fit_part$n.log"
    [ -f "$dir/gpu_mem.log" ] && mv "$dir/gpu_mem.log" "$dir/gpu_mem_part$n.log"
    ls -t "$dir"/autosave_*.ckpt | tail -n +3 | xargs -r rm -f
    resume=$dir/autosave_$n.ckpt
  elif compgen -G "$dir/autosave_*.ckpt" > /dev/null; then
    resume=$(ls -t "$dir"/autosave_*.ckpt | head -n 1)
  fi
  rm -f "$dir/DONE"
  if [ -n "$resume" ]; then log "$(basename "$dir"): resuming from $(basename "$resume")"; else log "$(basename "$dir"): fresh start"; fi
  run_fit "$ds" "$dir" "$ov" "$resume"
}

attempt() {  # attempt <stage dir> <overrides> <start checkpoint or empty>: 0 finished, 1 not yet, 2 gave up
  local dir=$1 ov=$2 from=$3 code
  mkdir -p "$dir"
  grep -q '^exit=0' "$dir/DONE" 2> /dev/null && return 0
  [ "$(cat "$dir/failures" 2> /dev/null | wc -l)" -ge 3 ] && return 2
  if [ -n "$from" ] && [ ! -e "$dir/checkpoint_fitted.ckpt" ] && ! compgen -G "$dir/autosave_*.ckpt" > /dev/null; then
    cp "$from" "$dir/.autosave_0.part" && mv "$dir/.autosave_0.part" "$dir/autosave_0.ckpt"
    log "$(basename "$dir") starts from $from"
  fi
  stage "$dir" "$ov"
  grep -q '^exit=0' "$dir/DONE" 2> /dev/null && return 0
  code=$(sed -n 's/^exit=\([0-9]*\).*/\1/p' "$dir/DONE" 2> /dev/null)
  case "$code" in
    '' | 130 | 137 | 143) ;;
    *) echo "$(date '+%F %T') exit=$code" >> "$dir/failures"; log "$(basename "$dir") failed with exit=$code" ;;
  esac
  return 1
}

if [ -f "$final/pre.sh" ] && [ ! -f "$final/PRE_DONE" ]; then
  if [ "$(cat "$final/pre_failures" 2> /dev/null | wc -l)" -ge 3 ]; then
    log "gave up after three failed attempts of pre.sh"; echo "gave up $(date '+%F %T')" > "$final/FINISHED"; exit 1
  fi
  log "pre.sh starts"
  bash "$final/pre.sh" >> "$final/pre.log" 2>&1; code=$?
  case "$code" in
    0) echo "done $(date '+%F %T')" > "$final/PRE_DONE"; log "pre.sh done" ;;
    130 | 137 | 143) exit 1 ;;
    *) echo "$(date '+%F %T') exit=$code" >> "$final/pre_failures"; log "pre.sh failed with exit=$code"; exit 1 ;;
  esac
fi

if [ "$ovb" = "-" ]; then
  attempt "$final" "$ova" "$start"; status=$?
else
  attempt "$runs/${run}_Va" "$ova" "$start"; status=$?
  [ "$status" -eq 0 ] && { attempt "$final" "$ovb" "$runs/${run}_Va/checkpoint_fitted.ckpt"; status=$?; }
fi
case "$status" in
  0) ;;
  2) log "gave up after three failed attempts"; echo "gave up $(date '+%F %T')" > "$final/FINISHED"; exit 1 ;;
  *) exit 1 ;;
esac
if ! scored; then
  cmd=${score//\{run\}/$run}
  cmd=${cmd//\{dir\}/$final}
  rm -f "$final/SCORED"  # one written before SCORED meant exit 0 holds the failed exit
  log "scoring: $cmd"
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
    nice -n 19 bash -c "$cmd" > "$final/score.log" 2>&1
  code=$?
  case "$code" in
    0) echo "exit=0 $(date '+%F %T')" > "$final/SCORED"; log "scored ($final/score.log)" ;;
    130 | 137 | 143) log "scoring stopped (exit=$code): the next call scores again" ;;
    *)
      echo "$(date '+%F %T') exit=$code" >> "$final/score_failures"
      if scored; then
        log "scoring failed with exit=$code, the third time: the run stays unscored ($final/score_failures)"
      else
        log "scoring failed with exit=$code ($final/score.log): the next call scores again"
      fi
      ;;
  esac
fi
[ -f "$final/FINISHED" ] || echo "finished $(date '+%F %T')" > "$final/FINISHED"
log "finished: $(cat "$final/DONE")"
[ -z "$score" ] || grep -q '^exit=0' "$final/SCORED" 2> /dev/null || exit 1
