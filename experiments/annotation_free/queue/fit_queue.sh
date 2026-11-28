#!/usr/bin/env bash
# A queue that keeps several fits running side by side on one card, each one fit_two_stage.sh call:
#   fit_queue.sh [--dry-run] <list file>
# List: one run per line in priority order, read every round (# comments and blank lines skipped), fields separated by
# blanks, the scoring command being the rest of the line; the fields are fit_two_stage.sh's arguments in its order:
#   <name> <dataset> <runs folder> <stage-1 overrides> <stage-2 overrides|-> <start checkpoint|-> <scoring command|->
# In the scoring command {run} stands for the name and {dir} for <runs folder>/<name>. <runs folder>/<name>/FINISHED
# is a run's done test.
# Width: at most QUEUE_WIDTH runs at once (default 2), or the number on the first line of the file QUEUE_WIDTH_FILE
# names, read every round.
# Memory: a new run starts only while MIN_FREE_MIB of the card are free (default 4000, by nvidia-smi; on 1,000 slices
# of PHerc. 0332 a fit with the team's settings took 0.65 GB of the card and one with the fitter's defaults 2.1 GB) and
# MIN_HOST_MIB of host memory are available (default 14000, MemAvailable of /proc/meminfo; a Paris 4 fit took 10.5 GB
# of host memory). 0 switches a rule off; a reading that fails counts as 0 MiB free.
# WAIT_FOR: a run whose folder holds a file WAIT_FOR is not started while the path on that file's first line does not
# exist (for example another run's FINISHED, for a run whose pre.sh builds its ray store from that run); it takes no
# place in the width meanwhile.
# A run that a fit_two_stage.sh call already runs (the same name and runs folder, started by this queue or elsewhere)
# counts towards the width and is left alone. Runs start QUEUE_START_GAP seconds apart (default 45); the list is read
# again every QUEUE_POLL seconds (default 20). A stop of the queue's process group stops its runs; the next start of
# the queue resumes every unfinished run. A line that does not check out (missing field, file or folder) is logged
# once and skipped. QUEUE_RUNNER names the script each line runs (default ../fit_two_stage.sh).
# --dry-run checks every line, prints what it would start now and starts nothing. Log: queue.log beside the list.
# Exit 0 when every valid run has finished, 1 when lines were skipped.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
dry=0
if [ "${1:-}" = "--dry-run" ]; then dry=1; shift; fi
if [ $# -ne 1 ]; then
  echo "usage: fit_queue.sh [--dry-run] <list file>" >&2
  exit 2
fi
list=$1
[ -f "$list" ] || { echo "no list $list" >&2; exit 2; }
qlog=$(dirname "$list")/queue.log
runner=${QUEUE_RUNNER:-$here/../fit_two_stage.sh}
min_free=${MIN_FREE_MIB:-4000}; min_host=${MIN_HOST_MIB:-14000}
gap=${QUEUE_START_GAP:-45}; poll=${QUEUE_POLL:-20}

log() { echo "$(date '+%F %T') queue: $*" | tee -a "$qlog"; }
entries() { grep -v '^[[:space:]]*#' "$list" | awk 'NF'; }
rx() { printf '%s' "$1" | sed 's/[][\.*^$+?(){}|]/\\&/g'; }  # a path as a literal in a pgrep pattern
check() {  # check <name> <dataset> <runs> <stage 1> <stage 2> <start> <score>: why the line cannot run, or nothing
  [ -n "$7" ] || { echo "fewer than seven fields"; return; }
  [ -f "$2/spiral-scroll.json" ] || { echo "no dataset at $2"; return; }
  [ -d "$3" ] || { echo "no runs folder $3"; return; }
  [ -f "$4" ] || { echo "no stage-1 overrides $4"; return; }
  [ "$5" = "-" ] || [ -f "$5" ] || { echo "no stage-2 overrides $5"; return; }
  [ "$6" = "-" ] || [ -f "$6" ] || { echo "no start checkpoint $6"; return; }
}
running() {  # running <name> <runs>: pid of a fit_two_stage.sh call running this run, empty if none
  pgrep -f -- "$(rx "$(basename "$runner")") $(rx "$1") [^ ]+ $(rx "$2") " | head -n 1
}
width() {
  local w=""
  [ -n "${QUEUE_WIDTH_FILE:-}" ] && w=$(sed -n 1p "$QUEUE_WIDTH_FILE" 2> /dev/null)
  [[ $w =~ ^[0-9]+$ ]] || w=${QUEUE_WIDTH:-2}
  echo "$w"
}
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2> /dev/null | head -n 1; }
host_mib() { awk '/^MemAvailable/ {print int($2 / 1024)}' /proc/meminfo 2> /dev/null; }
no_room() {  # no_room: why the memory rules hold a start back now, or nothing
  local free host
  if [ "$min_free" != 0 ]; then
    free=$(free_mib)
    [ "${free:-0}" -ge "$min_free" ] || { echo "${free:-0} MiB of the card free, under $min_free"; return; }
  fi
  if [ "$min_host" != 0 ]; then
    host=$(host_mib)
    [ "${host:-0}" -ge "$min_host" ] || { echo "${host:-0} MiB of host memory available, under $min_host"; return; }
  fi
}
not_ready() {  # not_ready <run dir>: its WAIT_FOR names a path that does not exist yet
  [ -f "$1/WAIT_FOR" ] || return 1
  local w
  w=$(head -n 1 "$1/WAIT_FOR")
  [ -n "$w" ] && [ ! -e "$w" ]
}

if [ "$dry" = 1 ]; then
  w=$(width); why=$(no_room)
  echo "dry run of $list at $(date '+%F %T'): width $w; memory: ${why:-room for a start}"
  active=0; pending=(); first=""; n=0
  while read -r name ds runs va vb start score; do
    n=$((n + 1))
    why=$(check "$name" "$ds" "$runs" "$va" "$vb" "$start" "$score")
    if [ -n "$why" ]; then printf '%2d %-14s INVALID, would be skipped: %s\n' "$n" "$name" "$why"; continue; fi
    if [ -f "$runs/$name/FINISHED" ]; then
      printf '%2d %-14s finished (%s)\n' "$n" "$name" "$(cat "$runs/$name/FINISHED")"; continue
    fi
    p=$(running "$name" "$runs")
    if [ -n "$p" ]; then
      active=$((active + 1)); printf '%2d %-14s running (pid %s): counts towards the width\n' "$n" "$name" "$p"; continue
    fi
    if not_ready "$runs/$name"; then
      printf '%2d %-14s waits for %s\n' "$n" "$name" "$(head -n 1 "$runs/$name/WAIT_FOR")"; continue
    fi
    pending+=("$name"); printf '%2d %-14s pending\n' "$n" "$name"
    [ -z "$first" ] && first=$(printf 'bash %q' "$runner"; printf ' %q' "$name" "$ds" "$runs" "$va" "$vb" "$start" "$score")
  done < <(entries)
  echo "running: $active; pending: ${#pending[@]}"
  if [ "${#pending[@]}" -eq 0 ]; then
    echo "would start nothing: no pending run"
  elif [ "$active" -ge "$w" ]; then
    echo "would start nothing now: $active runs at width $w; next when one ends: ${pending[0]}"
  elif [ -n "$(no_room)" ]; then
    echo "would start nothing now: $(no_room); next: ${pending[0]}"
  else
    echo "would start now: ${pending[0]}, as"
    echo "  $first"
    echo "then one run every $gap s while fewer than $w run and the memory rules allow: ${pending[*]:1}"
  fi
  exit 0
fi

log "started with list $list"
warned=" "
last_width=""
while true; do
  active=0; pending=0; invalid=0; waiting=0; next=()
  while read -r name ds runs va vb start score; do
    why=$(check "$name" "$ds" "$runs" "$va" "$vb" "$start" "$score")
    if [ -n "$why" ]; then
      invalid=$((invalid + 1))
      case "$warned" in *" $name "*) ;; *) log "$name skipped: $why"; warned="$warned$name " ;; esac
      continue
    fi
    [ -f "$runs/$name/FINISHED" ] && continue
    if [ -n "$(running "$name" "$runs")" ]; then active=$((active + 1)); continue; fi
    if not_ready "$runs/$name"; then waiting=$((waiting + 1)); continue; fi
    pending=$((pending + 1))
    [ "${#next[@]}" -eq 0 ] && next=("$name" "$ds" "$runs" "$va" "$vb" "$start" "$score")
  done < <(entries)
  if [ "$active" = 0 ] && [ "$pending" = 0 ]; then
    if [ "$waiting" -gt 0 ]; then sleep "$poll"; continue; fi  # what they wait for is run by someone else
    if [ "$invalid" -gt 0 ]; then log "every valid run finished; $invalid lines skipped"; exit 1; fi
    log "all runs finished"; exit 0
  fi
  w=$(width)
  [ "$w" != "$last_width" ] && { log "width $w"; last_width=$w; }
  if [ "${#next[@]}" -gt 0 ] && [ "$active" -lt "$w" ] && [ -z "$(no_room)" ]; then
    bash "$runner" "${next[@]}" &
    log "${next[0]} started (pid $!; $active running, width $w)"
    sleep "$gap"
    continue
  fi
  sleep "$poll"
done
