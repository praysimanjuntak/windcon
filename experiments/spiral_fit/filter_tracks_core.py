#!/usr/bin/env python3
"""Copy a spiral dataset with villa main's inner-radius track rule applied to its track store, for fits at the pin.

villa main (c8f3ba4; its spiral-fitting tree is that of f29334cd8, which the team's MSEM6 fits of PHerc. 0332 ran)
has the fit setting `track_inner_exclusion_radius` (both team override sets for 0332: 230.0). After the tracks of the
z window are loaded and the outer-shell filter has run (fit_spiral.py:1512-1525), `filter_tracks_inside_umbilicus_radius`
(tracks.py:723-739, through `_filter_tracks_by_endpoints`, tracks.py:656-696) drops every track whose first and last
point (z, y, x, fit voxels) both lie at a distance < R from the umbilicus, the axis evaluated at each endpoint's own z
(umbilicus.py `json_umbilicus_z_to_yx`); a track with one endpoint at distance >= R stays whole. The villa pin (5a4388f)
has no such key: its Config refuses it. The rule needs nothing but the track and the axis, so it can be applied to the
store once, for the whole scroll, and every z range a fit selects from the copy holds exactly the tracks main keeps.

    filter_tracks_core.py <dataset> <radius> <out dataset> [--dry-run] [--max-gb 15]
    filter_tracks_core.py <dataset> <radius> <out dataset> --store-from <a dataset this tool wrote>

Run with the villa pin's spiral-fitting folder as the working directory (or --villa / SPIRAL_SCRIPTS_DIR) and its
environment; the pin's own code reads and writes the store. <out dataset> is new: the store named by <dataset>'s
spiral-scroll.json (same relative path and file name) without the dropped tracks; every other fit input <dataset>
provides (umbilicus.json, outer_shell, winding_inference, verified_patches, fibers, fiber_directions.npz, the point
collections, and the folders its spiral-scroll.json paths name, e.g. lasagna_inputs) as a link to the real path of
<dataset>'s; a copy of spiral-scroll.json; filter_tracks_core.json (rule, inputs, counts, files). The store:

  - the DBM, written with the source's own dbm module (dbm.sqlite3 for PHerc0332): every key, in the source's key
    order; a key's value is the source's bytes when the rule drops none of its tracks, else its list re-pickled with
    the source's pickle protocol and each dropped track replaced by an empty (0, 3) array of its dtype. Keys and list
    positions stay, so every kept track keeps its source id (key ordinal << 32 | list index, pin tracks.py:427-430)
    and its place in the order; every DBM reader of the pin skips empty entries (tracks.py:259-263, 476-479, 500,
    547-550, 1198-1203; grow_track_grids.py:171-174; tracks_to_ome_zarr.py `_decode_tracks`).
  - <dbm>.vctracks, the packed store the pin's loader reads first, written by the pin's own write_packed_track_store
    from the new DBM (its source_db_signature is the new DBM's).
  - <dbm>.crossings.npz when the source has one: its CSR restricted to the kept tracks by the pin's
    _restrict_crossing_partner_csr, written by the pin's write_track_crossing_cache with the source cache's metadata.
    Its standing is kept: a cache the pin accepts for the source DBM is signed for the new DBM; a cache it refuses
    (PHerc0332: built on the team's copy of the DBM, another mtime) keeps the recorded signature and is refused in
    the same way, so the fit rebuilds crossings from the window's tracks exactly as it does on the source.

--dry-run reads and decides, prints the counts and the size the store would take, and writes nothing; a real run
decides first too and refuses to write a store estimated above --max-gb (default 15) or above the free space.
--store-from makes <out dataset> with <dataset>'s other inputs and its tracks folder a link to the filtered store of
an earlier run, after checking that both name the same source store (signature and md5), umbilicus (md5, scale) and
radius: one store serves every dataset that reads the same tracks.
"""

from __future__ import annotations

import argparse
import dbm
import hashlib
import importlib
import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np

SPEC = "spiral-scroll.json"
REPORT = "filter_tracks_core.json"
RULE = ("drop a track when its first and last point (z, y, x) both lie at hypot(y - cy, x - cx) < radius, (cy, cx) "
        "the umbilicus at that point's z (villa main c8f3ba4 tracks.py:723-739, fit_spiral.py:1520-1525)")


def villa_folder(argument: str | None) -> Path:
    """The pin's spiral-fitting folder: --villa, else $SPIRAL_SCRIPTS_DIR, else the working directory."""
    for candidate in (argument, os.environ.get("SPIRAL_SCRIPTS_DIR"), os.getcwd()):
        if candidate and (Path(candidate) / "tracks.py").is_file() and (Path(candidate) / "fit_session.py").is_file():
            return Path(candidate).resolve()
    sys.exit("no villa spiral-fitting folder: pass --villa, set SPIRAL_SCRIPTS_DIR or run from it")


def md5(path: Path, block: int = 1 << 24) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()


def outside(endpoints: np.ndarray, umbilicus, radius: float) -> np.ndarray:
    """main's `outside` (tracks.py:732-736): per track, True when an endpoint lies at radius >= `radius`.
    `endpoints` is float32 (N, 2, 3), first and last point of each track, z y x."""
    points = endpoints.reshape(-1, 3).astype(np.float64)
    centre = np.asarray(umbilicus(points[:, 0]), dtype=np.float64)
    distance = np.hypot(points[:, 1] - centre[:, 0], points[:, 2] - centre[:, 1])
    return (distance >= radius).reshape(-1, 2).any(axis=1)


def decide(entries: list, umbilicus, radius: float) -> np.ndarray:
    """Keep flag per list position; empty entries (never loaded by any reader) are kept as they are."""
    positions = [index for index, entry in enumerate(entries) if len(entry)]
    keep = np.ones(len(entries), dtype=bool)
    if positions:
        endpoints = np.stack([np.stack([entries[i][0], entries[i][-1]]) for i in positions])
        keep[positions] = outside(endpoints.astype(np.float32, copy=False), umbilicus, radius)
    return keep


def source_dataset(dataset: Path) -> dict:
    """The dataset as the pin's CLI resolves it (fit_session.load_scroll_spec, conventional_input_paths)."""
    import fit_session
    from tracks import normalize_tracks_dbm_path

    spec = fit_session.load_scroll_spec(dataset)
    paths = fit_session.conventional_input_paths(dataset, spec)
    document = json.loads((dataset / SPEC).read_text())
    overrides = document.get("paths") or {}
    relative = overrides.get("tracks_dbm") or fit_session._CONVENTIONAL_INPUT_RELATIVES["tracks_dbm"]
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        sys.exit(f"{dataset / SPEC}: tracks_dbm {relative!r} is not a path inside the dataset; a copy of the spec "
                 "would still read the source store")
    logical = normalize_tracks_dbm_path(paths.tracks_dbm)
    if relative.endswith(".db") and not logical.endswith(".db"):
        relative = relative[:-3]
    names = {Path(spec_.conventional_relative).parts[0] for spec_ in fit_session.FIT_INPUT_CATALOG
             if spec_.conventional_relative}
    names |= {filename for _role, filename in fit_session.PCL_ROLE_CONVENTIONS}
    names |= {Path(value).parts[0] for key, value in overrides.items()
              if key != "tracks_dbm" and not Path(value).is_absolute()}
    tracks_top = Path(relative).parts[0]
    links = sorted(name for name in names - {tracks_top, SPEC} if os.path.lexists(dataset / name))
    absolute = sorted(key for key, value in overrides.items() if Path(value).is_absolute())
    return {"spec": spec, "paths": paths, "relative_dbm": relative, "dbm": Path(logical), "links": links,
            "absolute_overrides": absolute, "tracks_top": tracks_top}


def signature(logical: Path) -> list:
    from tracks import _tracks_db_signature

    return [list(item) for item in _tracks_db_signature(logical)]


def scan(source_db, order: list, umbilicus, radius: float) -> dict:
    """One pass over the source DBM: the rule per track, counts, and the dropped list positions per key."""
    ordinal = {key: index for index, key in enumerate(sorted(order))}  # tracks.py:255-256, 461
    drops, kept_ids = {}, []
    counts = dict(keys=len(order), keys_changed=0, empty_entries=0, tracks_read=0, points_read=0,
                  tracks_dropped=0, points_dropped=0, value_bytes_read=0, value_bytes_written=0)
    for key in order:
        value = source_db[key]
        entries = pickle.loads(value)
        keep = decide(entries, umbilicus, radius)
        lengths = np.array([len(entry) for entry in entries], dtype=np.int64)
        nonempty = lengths > 0
        dropped = np.flatnonzero(~keep & nonempty)
        counts["empty_entries"] += int((~nonempty).sum())
        counts["tracks_read"] += int(nonempty.sum())
        counts["points_read"] += int(lengths.sum())
        counts["tracks_dropped"] += len(dropped)
        counts["points_dropped"] += int(lengths[dropped].sum())
        counts["value_bytes_read"] += len(value)
        positions = np.flatnonzero(keep & nonempty).astype(np.uint64)
        kept_ids.append((np.uint64(ordinal[key]) << np.uint64(32)) | positions)
        if len(dropped):
            drops[key] = dropped
            counts["keys_changed"] += 1
            counts["value_bytes_written"] += len(rewrite(value, entries, dropped))
        else:
            counts["value_bytes_written"] += len(value)
    counts["tracks_kept"] = counts["tracks_read"] - counts["tracks_dropped"]
    counts["points_kept"] = counts["points_read"] - counts["points_dropped"]
    return {"counts": counts, "drops": drops, "kept_ids": np.sort(np.concatenate(kept_ids))}


def rewrite(value: bytes, entries: list, dropped: np.ndarray) -> bytes:
    if value[:1] != b"\x80":
        raise ValueError("a DBM value without a pickle protocol header; its protocol cannot be kept")
    dropped = set(int(index) for index in dropped)
    replaced = [entry[:0] if index in dropped else entry for index, entry in enumerate(entries)]
    return pickle.dumps(replaced, protocol=value[1])


def load_crossings(path: Path) -> tuple[dict, str] | None:
    """The source's crossing sidecar as stored (the pin's load_track_crossing_cache refuses a stale one)."""
    from tracks import _validate_crossing_partner_csr

    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as stored:
        metadata = str(stored["metadata"].item())
        csr = {name: stored[name] for name in ("source_ids", "offsets", "partners", "self_local", "partner_local",
                                               "positions", "clearances")}
    _validate_crossing_partner_csr(csr, require_sorted_source_ids=True)
    return csr, metadata


def restrict_crossings(csr: dict, kept_ids: np.ndarray) -> dict | None:
    from tracks import _restrict_crossing_partner_csr

    try:
        return _restrict_crossing_partner_csr(csr, kept_ids)
    except ValueError as error:
        print(f"crossing sidecar not copied: {error}")
        return None


def estimate_bytes(source: dict, counts: dict, restricted: dict | None) -> dict:
    """Bytes the new store will take: the DBM at the source's file size per value byte, the packed store's nine
    files exactly, the crossing sidecar from the restricted arrays."""
    dbm_files = [Path(str(source["dbm"]) + suffix) for suffix in ("", ".db", ".dat", ".dir", ".bak", ".pag")]
    dbm_size = sum(path.stat().st_size for path in dbm_files if path.is_file())
    ratio = dbm_size / max(1, counts["value_bytes_read"])
    tracks, points = counts["tracks_kept"], counts["points_kept"]
    sizes = {"dbm": int(counts["value_bytes_written"] * ratio),
             "vctracks": points * 12 + (tracks + 1) * 8 + tracks * (8 + 1 + 8 + 8 + 8) + 64 + 512}
    if restricted is not None:
        records = len(restricted["partners"])
        sizes["crossings"] = len(restricted["source_ids"]) * 16 + 8 + records * 28 + 4096
    sizes["total"] = sum(sizes.values())
    return sizes


def write_store(source: dict, source_db, order: list, drops: dict, target: Path) -> None:
    module = importlib.import_module(dbm.whichdb(str(source["dbm"])))
    target.parent.mkdir(parents=True, exist_ok=True)
    new_db = module.open(str(target), "n")
    try:
        for key in order:
            value = source_db[key]
            if key in drops:
                value = rewrite(value, pickle.loads(value), drops[key])
            new_db[key] = value
    finally:
        new_db.close()


def verify_store(source_db, order: list, drops: dict, target: Path) -> dict:
    """Read the new DBM back: same keys in the same order, untouched values byte-equal, every kept entry equal in
    dtype and points, every dropped entry an empty (0, 3) array of the same dtype."""
    checked = dict(keys=0, bytes_equal=0, entries_equal=0, entries_emptied=0)
    with dbm.open(str(target), "r") as new_db:
        if list(new_db.keys()) != order:
            raise RuntimeError("the new DBM lists its keys in another order")
        for key in order:
            old, new = source_db[key], new_db[key]
            checked["keys"] += 1
            if key not in drops:
                if old != new:
                    raise RuntimeError(f"value of {key!r} changed")
                checked["bytes_equal"] += 1
                continue
            old_entries, new_entries = pickle.loads(old), pickle.loads(new)
            dropped = set(int(index) for index in drops[key])
            if len(old_entries) != len(new_entries):
                raise RuntimeError(f"list length of {key!r} changed")
            for index, (a, b) in enumerate(zip(old_entries, new_entries)):
                if index in dropped:
                    if b.shape != (0, 3) or b.dtype != a.dtype:
                        raise RuntimeError(f"{key!r}[{index}] is not an empty placeholder")
                    checked["entries_emptied"] += 1
                elif a.dtype != b.dtype or not np.array_equal(a, b):
                    raise RuntimeError(f"{key!r}[{index}] changed")
                else:
                    checked["entries_equal"] += 1
    return checked


def write_crossings(source: dict, cached: tuple[dict, str], restricted: dict, target: Path) -> dict:
    from tracks import write_track_crossing_cache

    _csr, text = cached
    metadata = json.loads(text)
    accepted_for_source = metadata.get("db_signature") == signature(source["dbm"])
    sign = None if accepted_for_source else [tuple(item) for item in metadata["db_signature"]]
    z_lo, z_hi = (metadata.get("z_range") or [None, None])
    destination = write_track_crossing_cache(target, restricted, source_signature=sign, z_lo=z_lo, z_hi=z_hi)
    with np.load(destination, allow_pickle=False) as stored:
        written = str(stored["metadata"].item())
    same = written == text
    if not accepted_for_source and not same:
        raise RuntimeError("the copied crossing sidecar's metadata differs from the source's")
    return {"path": source["relative_dbm"] + ".crossings.npz", "accepted_for_source": accepted_for_source,
            "signed_for": "the new DBM" if accepted_for_source else "the source cache's recorded DBM (kept)",
            "metadata_identical": same, "tracks": int(len(restricted["source_ids"])),
            "directed_records": int(len(restricted["partners"]))}


def link_inputs(dataset: Path, source: dict, out: Path) -> dict:
    made = {}
    for name in source["links"]:
        target = os.path.realpath(dataset / name)
        os.symlink(target, out / name)
        made[name] = target
    shutil.copyfile(dataset / SPEC, out / SPEC)
    return made


def files_of(folder: Path) -> dict:
    return {str(path.relative_to(folder)): path.stat().st_size
            for path in sorted(folder.rglob("*")) if path.is_file() and not path.is_symlink()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("radius", type=float, help="fit voxels; tracks with both endpoints closer to the axis are dropped")
    ap.add_argument("out", type=Path, help="the new dataset folder (must not exist)")
    ap.add_argument("--store-from", type=Path, help="a dataset this tool wrote: link its filtered store")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-gb", type=float, default=15.0)
    ap.add_argument("--villa", help="the villa pin's spiral-fitting folder")
    args = ap.parse_args()
    started = time.time()
    villa = villa_folder(args.villa)
    sys.path.insert(0, str(villa))
    sys.dont_write_bytecode = True
    from umbilicus import json_umbilicus_z_to_yx

    dataset, out = args.dataset.resolve(), Path(os.path.abspath(args.out))
    if not args.radius > 0:
        sys.exit("the radius must be positive (main: 0 keeps every track)")
    if os.path.lexists(out) or os.path.lexists(str(out) + ".partial"):
        sys.exit(f"{out} (or {out}.partial) exists; this tool only makes new datasets")
    source = source_dataset(dataset)
    if source["absolute_overrides"]:
        print(f"note: spiral-scroll.json paths with absolute values are read from where they point: "
              f"{source['absolute_overrides']}")
    spec, paths = source["spec"], source["paths"]
    scale = float(spec.umbilicus_coordinate_scale)
    umbilicus = json_umbilicus_z_to_yx(paths.umbilicus, coordinate_scale=scale)
    report = {
        "tool": {"path": str(Path(__file__).resolve()), "md5": md5(Path(__file__).resolve())},
        "villa": str(villa), "rule": RULE, "radius": args.radius,
        "source": {"dataset": str(dataset), "dbm": str(source["dbm"]), "dbm_kind": dbm.whichdb(str(source["dbm"])),
                   "relative_dbm": source["relative_dbm"], "signature": signature(source["dbm"]),
                   "dbm_md5": md5(source["dbm"]) if Path(source["dbm"]).is_file() else None},
        "umbilicus": {"path": str(Path(paths.umbilicus).resolve()), "md5": md5(Path(paths.umbilicus)),
                      "coordinate_scale": scale},
        "links": {},
    }
    partial = Path(str(out) + ".partial")

    if args.store_from is not None:
        owner_dir = args.store_from.resolve()
        owner = json.loads((owner_dir / REPORT).read_text())
        if "store_from" in owner:
            sys.exit(f"{owner_dir} links its store itself; name the dataset that holds it: {owner['store_from']}")
        mismatch = [name for name, a, b in (
            ("radius", owner["radius"], args.radius),
            ("relative DBM path", owner["source"]["relative_dbm"], source["relative_dbm"]),
            ("source DBM signature", owner["source"]["signature"], report["source"]["signature"]),
            ("source DBM md5", owner["source"]["dbm_md5"], report["source"]["dbm_md5"]),
            ("umbilicus md5", owner["umbilicus"]["md5"], report["umbilicus"]["md5"]),
            ("umbilicus scale", owner["umbilicus"]["coordinate_scale"], scale)) if a != b]
        if mismatch:
            sys.exit(f"{owner_dir} filtered another store or with another rule: {', '.join(mismatch)} differ")
        if args.dry_run:
            print(f"dry run: would link {out}/{source['tracks_top']} -> {owner_dir / source['tracks_top']} and "
                  f"{source['links']}; counts {json.dumps(owner['counts'])}")
            return
        partial.mkdir(parents=True)
        report["links"] = link_inputs(dataset, source, partial)
        store_dir = os.path.realpath(owner_dir / source["tracks_top"])
        os.symlink(store_dir, partial / source["tracks_top"])
        report["links"][source["tracks_top"]] = store_dir
        report.update(store_from=str(owner_dir), counts=owner["counts"], store_files=owner.get("store_files"),
                      seconds=round(time.time() - started, 1))
        (partial / REPORT).write_text(json.dumps(report, indent=1) + "\n")
        os.replace(partial, out)
        print(f"{out}: links {sorted(report['links'])}, tracks -> {store_dir} (filtered store of {owner_dir})")
        print(json.dumps(owner["counts"]))
        return

    with dbm.open(str(source["dbm"]), "r") as source_db:
        order = list(source_db.keys())  # the DBM's own order, which the pin's DBM loader iterates (tracks.py:456-462)
        t = time.time()
        decided = scan(source_db, order, umbilicus, args.radius)
        counts = decided["counts"]
        print(f"read {counts['tracks_read']:,} tracks, {counts['points_read']:,} points in {counts['keys']:,} keys "
              f"({counts['empty_entries']} empty entries) in {time.time() - t:.0f} s")
        print(f"dropped {counts['tracks_dropped']:,} tracks "
              f"({counts['tracks_dropped'] / max(1, counts['tracks_read']):.2%}), {counts['points_dropped']:,} points "
              f"({counts['points_dropped'] / max(1, counts['points_read']):.2%}); kept {counts['tracks_kept']:,} "
              f"tracks, {counts['points_kept']:,} points; {counts['keys_changed']} keys changed")
        from tracks import track_crossing_cache_path

        cached = load_crossings(track_crossing_cache_path(source["dbm"]))
        restricted = restrict_crossings(cached[0], decided["kept_ids"]) if cached is not None else None
        if cached is not None:
            report["source"]["crossings_accepted_by_the_pin"] = json.loads(cached[1]).get(
                "db_signature") == report["source"]["signature"]
        sizes = estimate_bytes(source, counts, restricted)
        existing = next(folder for folder in (out.parent, *out.parent.parents) if folder.exists())
        free = shutil.disk_usage(existing).free
        print("estimated size of the filtered store: " + ", ".join(
            f"{name} {value / 2**30:.2f} GiB" for name, value in sizes.items()) + f"; free {free / 2**30:.0f} GiB")
        report.update(counts=counts, estimated_bytes=sizes)
        if args.dry_run:
            print(json.dumps(report, indent=1))
            return
        if sizes["total"] > args.max_gb * 1e9 or sizes["total"] > 0.9 * free:
            sys.exit(f"refusing to write {sizes['total'] / 1e9:.2f} GB (limit {args.max_gb} GB, free {free / 1e9:.0f})")

        from tracks import write_packed_track_store

        partial.mkdir(parents=True)
        target = partial / source["relative_dbm"]
        t = time.time()
        write_store(source, source_db, order, decided["drops"], target)
        report["write_seconds"] = round(time.time() - t, 1)
        t = time.time()
        report["verified"] = verify_store(source_db, order, decided["drops"], target)
        print(f"DBM written and read back in {report['write_seconds'] + time.time() - t:.0f} s: "
              f"{json.dumps(report['verified'])}")
    t = time.time()
    store = write_packed_track_store(target, show_progress=False)
    stored = json.loads((store / "metadata.json").read_text())
    if (stored["track_count"], stored["point_count"]) != (counts["tracks_kept"], counts["points_kept"]):
        raise RuntimeError(f"packed store holds {stored['track_count']} tracks, {stored['point_count']} points")
    print(f"packed store in {time.time() - t:.0f} s")
    if restricted is not None:
        report["crossings"] = write_crossings(source, cached, restricted, target)
        print(f"crossing sidecar: {json.dumps(report['crossings'])}")
    else:
        report["crossings"] = None if cached is None else "not copied: the source sidecar does not cover the kept tracks"
    report["links"] = link_inputs(dataset, source, partial)
    report["new_dbm"] = {"relative": source["relative_dbm"], "signature": signature(target), "md5": md5(target)}
    report["store_files"] = files_of(partial / source["tracks_top"])
    report["seconds"] = round(time.time() - started, 1)
    (partial / REPORT).write_text(json.dumps(report, indent=1) + "\n")
    os.replace(partial, out)
    print(f"{out}: store {source['relative_dbm']} ({sum(report['store_files'].values()) / 2**30:.2f} GiB), "
          f"links {sorted(report['links'])}, {report['seconds']:.0f} s")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
