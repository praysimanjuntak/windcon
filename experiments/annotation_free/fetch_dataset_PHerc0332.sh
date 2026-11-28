#!/usr/bin/env bash
# The fit_spiral.py dataset folder of PHerc. 0332, built from the parts the Scroll Prize team publishes in its spiral
# dataset, https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/ :
#   fetch_dataset_PHerc0332.sh <folder>
# <folder> gets the layout fit_spiral.py --dataset reads (villa's conventional paths; the team's folder names differ):
#   spiral-scroll.json                                    spiral-scroll.json (names the track store below)
#   umbilicus.json                                        umbilicus/umbilicus.json
#   tracks/<DBM>                                          tracks/<DBM>, 1.30 GiB
#   lasagna_inputs/las_008_nx.ome.zarr.respool_g4_pair/   lasagna_sidecars/las_008_nx.ome.zarr.respool_g4_pair/,
#                                                         the packed normals, 1.03 GiB
#   lasagna_inputs/las_008_grad_mag.ome.zarr.respool_g4/  lasagna_sidecars/las_008_grad_mag.ome.zarr.respool_g4/, the
#                                                         packed gradient magnitude, 0.52 GiB
# with DBM = PHerc0332_20251211183505_surface_m7_tta_L2_th0.3.dbm. Every file is checked against the SHA-256 that the
# dataset's INVENTORY.json lists for it; a file already there with that hash is not fetched again.
# Then tracks/<DBM>.vctracks/, the packed track store that the fitter loads instead of reading the DBM key by key, is
# made from the DBM by villa's convert_track_store.py (skipped when it exists). The team's own copy,
# tracks/<DBM>.vctracks/, answers 403. Left out: tracks/<DBM>.crossings.npz, the team's crossing cache: villa accepts
# it only while the DBM file has the team's size and modification time, which a download does not keep, and then builds
# the crossings in memory at the start of each fit; the results of the README were made that way. The fitter needs no
# Lasagna OME-Zarr store besides the two packed sidecars, and no other part of the dataset.
# Needs curl and VILLA (paths.sh: villa at 5a4388f with spiral-fitting/.venv). DRY=1 prints every URL, target and
# command and fetches nothing.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=paths.sh
source "$here/paths.sh"
if [ $# -ne 1 ]; then
  echo "usage: fetch_dataset_PHerc0332.sh <folder>" >&2
  exit 2
fi
need_paths VILLA
dir=$(abs_path "${1%/}")
B=https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505
DBM=PHerc0332_20251211183505_surface_m7_tta_L2_th0.3.dbm
NX=las_008_nx.ome.zarr.respool_g4_pair
GM=las_008_grad_mag.ome.zarr.respool_g4
dry=${DRY:-0}
sha256() { if command -v sha256sum > /dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

failures=$dir/.fetch_failures
get() {  # get <path in the team's dataset> <target under <folder>> <sha256>: one file
  local url=$B/$1 target=$dir/$2 want=$3
  if [ "$dry" = 1 ]; then
    echo "curl -fsSL -C - $url -o $target   (sha256 $want)"
    return
  fi
  if [ -s "$target" ] && [ "$(sha256 "$target")" = "$want" ]; then
    return
  fi
  mkdir -p "$(dirname "$target")"
  if ! curl -fsSL --retry 5 -C - -o "$target.part" "$url"; then
    echo "failed: $url (the partial file $target.part is resumed by the next call)" >&2; echo "$url" >> "$failures"
    return
  fi
  if [ "$(sha256 "$target.part")" != "$want" ]; then
    echo "wrong sha256: $url (removed $target.part)" >&2; rm -f "$target.part"; echo "$url" >> "$failures"; return
  fi
  mv "$target.part" "$target"
  echo "fetched $target"
}
fetch() {  # fetch <get arguments>: get in the background (all files at once: one download from the team's server is
  # slow), in the foreground with DRY=1
  if [ "$dry" = 1 ]; then get "$@"; else get "$@" & fi
}
[ "$dry" = 1 ] || { mkdir -p "$dir" && rm -f "$failures"; } || exit 1

fetch spiral-scroll.json spiral-scroll.json 88d1d2cb5e0c7413991c40dcf06e76eee847d95d16505de713694bb6fa23236e
fetch umbilicus/umbilicus.json umbilicus.json c00ac929eb4760834412b76e41b121fcc58e509953aa17eb2acb0be3104f8978
fetch "tracks/$DBM" "tracks/$DBM" 51b452d21795c31b2eae2fc605c1a062577f25999c25cd72a007be9a28dc1e8f
for f in meta.json:eb1efb2b9df6e6b7f09b77f470de56b217daca9b9bfd65d3e99983dbe36bbbd8 \
  table.npy:02360af7c4eefd84f0e3cfd41b4b8128c8049d56ff47996c92e7f5236033f5b5 \
  brick_coords.npy:c9b8c31c42255045c622ce1733928a94f7914e42e74548eaf651c50e0ee42603 \
  channel_0.u8:8bc636cf030db646fb2beea952f2761b4b81bbabd251461e4667c55f4b425c97 \
  channel_1.u8:fe87393634d7fd722ff468d47582efc6fe92bfc127b71fb0d1deb147a4e8e996; do
  fetch "lasagna_sidecars/$NX/${f%%:*}" "lasagna_inputs/$NX/${f%%:*}" "${f#*:}"
done
for f in meta.json:dffc63f268a28a9a43fd97ee5e244f173a76f23a5e426705f5d9d3aec5a736aa \
  table.npy:02360af7c4eefd84f0e3cfd41b4b8128c8049d56ff47996c92e7f5236033f5b5 \
  brick_coords.npy:c9b8c31c42255045c622ce1733928a94f7914e42e74548eaf651c50e0ee42603 \
  channel_0.u8:f4b80c6aea36eac7b2e4faeadc4d8d7bfba7890ded8aed64542fd57bbc7a7243; do
  fetch "lasagna_sidecars/$GM/${f%%:*}" "lasagna_inputs/$GM/${f%%:*}" "${f#*:}"
done
wait
failed=$(cat "$failures" 2> /dev/null | wc -l)

store=$dir/tracks/$DBM.vctracks
convert=(.venv/bin/python convert_track_store.py "$dir/tracks/$DBM" --quiet)
if [ "$dry" = 1 ]; then
  echo "then, unless $store/metadata.json exists: cd $VILLA/spiral-fitting && ${convert[*]}"
  exit 0
fi
if [ "$failed" -gt 0 ]; then
  echo "$failed downloads failed or did not check out; call again" >&2
  exit 1
fi
if [ ! -f "$store/metadata.json" ]; then
  echo "packing the track store: $store"
  (cd "$VILLA/spiral-fitting" && "${convert[@]}") || { echo "convert_track_store.py failed" >&2; exit 1; }
fi
echo "complete: $dir"
