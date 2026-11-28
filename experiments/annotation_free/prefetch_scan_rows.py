#!/usr/bin/env python3
"""Fill windcon's chunk cache for whole z rows of a scan level before a ray-store build needs them.

build_store.py reads the scan through windcon.zarr_io.ZarrArray, which fetches a chunk the first time a slab touches
it; with 8 reading threads a store build over rows that are not cached yet is bound by the network (PHerc. 0332
window 2, 22 Nov: 2.6 slabs/s). This fetches every chunk of the named rows with more threads, into the same cache,
with the reader's own fetch (same file names, `.missing` markers for chunks the masked scan does not have), so a
build started later finds them on disk. A chunk already there is skipped; two processes may fetch into one cache.

    PYTHONPATH=<windcon>/src prefetch_scan_rows.py <array URL (…zarr/<level>)> <first z> <last z> [--threads 24] \
        [--margin 96]

windcon's src/ must be importable (store_from_fit.sh sets PYTHONPATH); the cache is the one of that checkout
(data/cache/), which store_from_fit.sh passes to build_store.py. Rows are chunk rows along z: every chunk whose z
extent meets [first z - margin, last z + margin]. Network and disk only; no GPU.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product

from windcon.zarr_io import ZarrArray


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("url")
    parser.add_argument("z_first", type=int)
    parser.add_argument("z_last", type=int)
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--margin", type=int, default=96)
    args = parser.parse_args()

    array = ZarrArray(args.url)
    cz, cy, cx = array.chunks
    rows = range(max(0, (args.z_first - args.margin) // cz), min(array.shape[0] - 1, args.z_last + args.margin) // cz + 1)
    indices = [
        idx
        for idx in product(rows, range((array.shape[1] - 1) // cy + 1), range((array.shape[2] - 1) // cx + 1))
        if not array._chunk_path(idx).exists() and not array._chunk_path(idx, ".missing").exists()
    ]
    print(f"{array.url}: rows {rows.start}-{rows.stop - 1} (z {rows.start * cz}-{rows.stop * cz - 1}), "
          f"{len(indices):,} chunks not in {array.cache} yet, {args.threads} threads", flush=True)
    started = time.time()
    done = 0
    with ThreadPoolExecutor(args.threads) as pool:
        for _ in pool.map(array._fetch, indices):
            done += 1
            if done % 250 == 0:
                print(f"{time.strftime('%H:%M:%S')} {done:,}/{len(indices):,} chunks, "
                      f"{done / (time.time() - started):.1f} per s", flush=True)
    present = sum(array._chunk_path(idx).exists() for idx in indices)
    print(f"done: {len(indices):,} chunks asked in {time.time() - started:.0f} s, {present:,} exist "
          f"({present * cz * cy * cx * array.dtype.itemsize / 2**30:.1f} GiB if stored raw), "
          f"{len(indices) - present:,} missing in the scan", flush=True)


if __name__ == "__main__":
    main()
