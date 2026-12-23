#!/usr/bin/env bash
# Third window, z 8000-9000: the 1,000 slices with the most human points. No fit here trains on any human point,
# so every same-winding arc in the window scores.
set -uo pipefail
source "$HOME/Documents/postel/vesuvius_challenge/env.sh"
S="$POSTEL/windcon/experiments/spiral_fit"; W1="$POSTEL/data/PHercParis4"; W3="$POSTEL/w3"; D3="$W3/data/PHercParis4"
Z0=8000; Z1=9000
mkdir -p "$D3" "$W3/pcls"; cd "$POSTEL/windcon"
for f in umbilicus.json abs_winding.json relative_windings.json same_windings.json outer_shell winding_inference eval_fibers _patch_meta tracks; do
  [ -e "$D3/$f" ] || ln -s "$W1/$f" "$D3/$f"
done
for try in 1 2 3 4 5 6; do nice -n 10 uv run python "$S/fetch_dataset.py" --out "$D3" --z-begin $Z0 --z-end $Z1 --workers 32 --parts normals patches > "$POSTEL/logs/fetch_w3.log" 2>&1 && break; sleep 20; done
tail -3 "$POSTEL/logs/fetch_w3.log"
python3 - "$D3/same_windings.json" "$W3/pcls" $Z0 $Z1 <<'PY'
import json, sys
from pathlib import Path
src, out, a, b = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
d = json.loads(src.read_text()); c = d["collections"]
def inside(v):
    p = v["points"]; p = list(p.values()) if isinstance(p, dict) else p
    return bool(p) and all(a <= q["p"][2] < b for q in p)
keep = {k: v for k, v in c.items() if inside(v)}; rest = {k: v for k, v in c.items() if k not in keep}
for n, x in (("heldout_same", keep), ("human_train", rest), ("empty", {})): (out / f"{n}.json").write_text(json.dumps(d | {"collections": x}))
print("arcs", len(keep), "points", sum(len(v["points"]) for v in keep.values()), "outside", len(rest))
PY
python3 "$S/setup_ab.py" --postel "$W3" --z-begin $Z0 --z-end $Z1 | tail -1 | cut -c1-300
ls "$D3/verified_patches" | wc -l; du -sh "$D3"; df -h / | tail -1; echo WINDOW3 READY
