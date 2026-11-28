#!/usr/bin/env bash
# Done test of a fit_queue.sh list: exit 0 when every run of the list has its <runs folder>/<name>/FINISHED file.
# A line with fewer than seven fields counts as not done (it can never finish; fit_queue.sh --dry-run shows why).
#   queue_done.sh <list file>
if [ $# -ne 1 ]; then
  echo "usage: queue_done.sh <list file>" >&2
  exit 2
fi
list=$1
[ -f "$list" ] || exit 1
while read -r name ds runs va vb start score; do
  [ -n "$score" ] || exit 1
  [ -f "$runs/$name/FINISHED" ] || exit 1
done < <(grep -v '^[[:space:]]*#' "$list" | awk 'NF')
exit 0
