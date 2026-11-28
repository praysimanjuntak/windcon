#!/usr/bin/env bash
# Download the Scroll Prize team's PHerc. 0332 scorer, scoring truth and published score files into a folder outside
# this repository, which the wrappers of this folder read as TEAM_DIR:
#   fetch_team_scorer.sh <folder>
# From the team's spiral dataset, https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/ :
#   s1_score.py, slice_eval_frozen.py, slice_eval.py, winding_gauge.json   eval/frozen_s1_scorer/ (the frozen scorer)
#   scores/MSEM6_s1.json, scores/MSEM6_s2.json                            main/results/s{1,2}/scores_trim.json
#   scores/ref81_s1.json, scores/refM6_s1.json, scores/refM8_s1.json      repro/recipes/{81,M6,M8}/s1/Vb/scores_trim.json
#   slice_lines/PHerc0332_vcslices.volpkg.json/                           slice_lines/ (51 hand-traced lines, 3.8 MiB each)
#   anchors/anchors_train_records.json, anchors/anchors_held_records.json anchors/
#   D/dataset/umbilicus.json                                              umbilicus/umbilicus.json (slice_eval.py reads
#                                                                         the umbilicus under D/dataset/)
#   overrides/ref81_s1_V{a,b}.json                                        repro/recipes/81/s1/V{a,b}/overrides.json
#   overrides/MSEM6_s1_V{a,b}.json                                        main/inputs/overrides_V{a,b}_MSEM6_s1_{10k,25k}.json
#   with FETCH_CHECKPOINT=1 also checkpoints/MSEM6_s1.ckpt (1.4 GiB)      main/results/s1/checkpoint_fitted.ckpt
#   with FETCH_HELDOUT=1 also heldout/holdout.json                         eval/holdout.json (the team's hold-out)
#     and heldout/patches/<name>/{meta.json,x.tif,y.tif,z.tif}            graph_patches/v1/band_graph_4000/<name>/, for
#                                                                         the 600 names of its held_patches (2,400
#                                                                         files, for score/heldout332.sh)
# Files with a known SHA-256 (the scorer, the score files, the override files) are checked; a file that is already
# there with the right hash, or, for the others, with any content, is not fetched again. Needs curl (and python3 with
# FETCH_HELDOUT=1).
# DRY=1 prints every URL and target and fetches nothing.
set -uo pipefail
if [ $# -ne 1 ]; then
  echo "usage: fetch_team_scorer.sh <folder>" >&2
  exit 2
fi
dir=${1%/}
B=https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505
LINES=slice_lines/PHerc0332_vcslices.volpkg.json
dry=${DRY:-0}
sha256() { if command -v sha256sum > /dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

failed=0
get() {  # get <path under the dataset> <target under <folder>> [<sha256>]
  local url=$B/$1 target=$dir/$2 want=${3:-}
  if [ "$dry" = 1 ]; then
    echo "curl -fsSL $url -o $target${want:+   (sha256 $want)}"
    return
  fi
  if [ -s "$target" ] && { [ -z "$want" ] || [ "$(sha256 "$target")" = "$want" ]; }; then
    return
  fi
  mkdir -p "$(dirname "$target")"
  if ! curl -fsSL --retry 5 -o "$target.part" "$url"; then
    echo "failed: $url" >&2; failed=$((failed + 1)); rm -f "$target.part"; return
  fi
  if [ -n "$want" ] && [ "$(sha256 "$target.part")" != "$want" ]; then
    echo "wrong sha256: $url (kept as $target.part)" >&2; failed=$((failed + 1)); return
  fi
  mv "$target.part" "$target"
  echo "fetched $target"
}

get eval/frozen_s1_scorer/s1_score.py s1_score.py 5b960e36606cbaecbae1194529b8a6c831445f4071abb7d620c6b1498fabca83
get eval/frozen_s1_scorer/slice_eval_frozen.py slice_eval_frozen.py efdb0db7e12161680a617d9963c4ec5119b2fa36e8ffbf5b2d7bd7d224d25282
get eval/frozen_s1_scorer/slice_eval.py slice_eval.py a7be8db31dda357eeb00ac44a05487495e4b819813d5430e55ef91ec23d70022
get eval/frozen_s1_scorer/winding_gauge.json winding_gauge.json 53a77e462f4f34e580b4623f38f2899fe64474e18e1ef9cef8aeca103ce6c583
get main/results/s1/scores_trim.json scores/MSEM6_s1.json f20003ddf20a63a22ebf02d25c61673c752a355c57164083045d5db2aafb7df2
get main/results/s2/scores_trim.json scores/MSEM6_s2.json 19e43b9e817064c65ee4b263eeaae9ad388ef3051d0b532aa00c8977ee8671ee
get repro/recipes/81/s1/Vb/scores_trim.json scores/ref81_s1.json 59364d49d0159896f6ecf3e8bcf7463059a3524d0ae131b09be10fd9ee55ce2c
get repro/recipes/M6/s1/Vb/scores_trim.json scores/refM6_s1.json 3396be9ad5e61bc82f2a8dbf83120f3f289fd45c80bc6402c59b570b09c30076
get repro/recipes/M8/s1/Vb/scores_trim.json scores/refM8_s1.json b5c84d421d29e61239d03d503508c79575f7ab9af85bf5db1204b21cc594fa8d
get anchors/anchors_train_records.json anchors/anchors_train_records.json
get anchors/anchors_held_records.json anchors/anchors_held_records.json
get umbilicus/umbilicus.json D/dataset/umbilicus.json
get repro/recipes/81/s1/Va/overrides.json overrides/ref81_s1_Va.json a6195701d7808d06336c056e7169165e24605a3435ec2ed327610572266b1881
get repro/recipes/81/s1/Vb/overrides.json overrides/ref81_s1_Vb.json 65e8e9c90b81f446d0ca96a47e3f99f9d2529459a564f74a38ed31c23049f40f
get main/inputs/overrides_Va_MSEM6_s1_10k.json overrides/MSEM6_s1_Va.json 9a2cd674d867a4f3992b5461824fdb7dc73bdccc8cbb124e595b6e1dcd290f05
get main/inputs/overrides_Vb_MSEM6_s1_25k.json overrides/MSEM6_s1_Vb.json bb78fc857fd810273994ad2e509eab2804e3acea70415e9cc65f0ecf06580bee
if [ "${FETCH_CHECKPOINT:-0}" = 1 ]; then
  get main/results/s1/checkpoint_fitted.ckpt checkpoints/MSEM6_s1.ckpt
fi
if [ "${FETCH_HELDOUT:-0}" = 1 ]; then
  get eval/holdout.json heldout/holdout.json
  if [ "$dry" = 1 ]; then
    echo "then for each of the 600 names of heldout/holdout.json's held_patches and each of meta.json, x.tif, y.tif," \
      "z.tif: curl -fsSL $B/graph_patches/v1/band_graph_4000/<name>/<file> -o $dir/heldout/patches/<name>/<file>"
  elif [ -s "$dir/heldout/holdout.json" ]; then
    for name in $(python3 -c 'import json, sys; print("\n".join(json.load(open(sys.argv[1]))["held_patches"]))' \
      "$dir/heldout/holdout.json"); do
      for file in meta.json x.tif y.tif z.tif; do
        get "graph_patches/v1/band_graph_4000/$name/$file" "heldout/patches/$name/$file"
      done
    done
  fi
fi

# The 51 slice lines: the names come from the folder's index page.
if [ "$dry" = 1 ]; then
  echo "curl -fsSL $B/$LINES/ (the index), then for each of its 51 *.json: curl -fsSL $B/$LINES/<name> -o $dir/$LINES/<name>"
  exit 0
fi
names=$(curl -fsSL --retry 5 "$B/$LINES/" | grep -o 'href="[^"/?]*\.json"' | sed 's/^href="//; s/"$//' | sort -u)
count=$(printf '%s\n' "$names" | grep -c '\.json$')
if [ "$count" -ne 51 ]; then
  echo "the index of $B/$LINES/ lists $count line files, not 51" >&2
  failed=$((failed + 1))
fi
for name in $names; do
  get "$LINES/$name" "$LINES/$name"
done
if [ "$failed" -gt 0 ]; then
  echo "$failed downloads failed or did not check out; call again" >&2
  exit 1
fi
echo "complete: $dir"
