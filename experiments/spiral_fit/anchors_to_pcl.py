#!/usr/bin/env python3
"""The Scroll Prize team's PHerc. 0332 winding anchors as an input of a villa spiral fit at the pin (5a4388f).

The team's records (anchors_train_records.json: per record source_fiber, src_index, p = [x, y, z] in dataset voxels,
wind_a, phi_ref, w_cont) become what the pin reads as absolute winding anchors:

  abs_winding.json   a VC3D point-collection document (vc_pointcollections_json_version "1"), one collection per
                     fibre, its points the fibre's records with z in [z0, z1) in src_index order, each with "p" and
                     "wind_a" (pin: fit_session.PCL_ROLE_CONVENTIONS names the file of the absolute role,
                     point_collection.load_point_collection reads p and wind_a);
  verified_patches/  one carrier patch per record. At the pin an absolute point acts only through the verified
                     patch it attaches to: the role is off without verified patches (fit_session.pcl_input_enabled),
                     points that attach to no patch are dropped (fit_spiral.py:1764-1804), and the loss
                     (losses.get_patch_abs_winding_loss) evaluates the sampled points of that patch. A carrier is a
                     one-quad tifxyz patch (2 x 2 vertices) of 2h x 2h voxels centred on its record, spanned by the
                     scroll axis z and the azimuthal direction about the umbilicus at the record's z (the sheet's
                     tangent plane up to the sheet's tilt; at h = 1 every point of it lies within sqrt(2) h of the
                     record). Written by the pin's own tifxyz.save_tifxyz.

wind_a is the convention the pin's loss needs: it compares the branch label q = (r - theta / 2pi dr) / dr of the
carrier's samples, lifted into the record's own theta = 0 branch, with wind_a; the records' wind_a is
round(w_cont - phi_ref / 2pi), the branch label at the undeformed angle phi_ref (the team's frozen
winding_convention.py; |w_cont - phi_ref / 2pi - wind_a| <= 0.036 in the train records). The pin's target is static:
where a fit moves a record across its angle-zero cut (theta = 0), the record's label in that fit is wind_a -+ 1 and
the target is a winding off (the team's scorer takes t = round(w_cont - phi / 2pi) at the fit's own angle phi). So
records whose phi_ref lies within --cut-margin radians of the cut are not converted (default 0.25: the largest
|phi - phi_ref| of the annotation-free fit T1r36_s1 at the train records of z 2500-3500 is 0.24 rad; arms7_report.md).

A fit that reads these must switch off every other effect of patches by its settings (the arms7 configs:
loss_weight_patch_radius 0, loss_weight_patch_dt 0, loss_start_patch_dt 25000, loss_weight_rel_winding 0,
track_exclusion_radius 0, patch_erode_patches 0); this is the pin's patch-based absolute loss, not the team's
point loss (their frozen tree's abs_winding_eval_at_point, which the pin does not have).

  anchors_to_pcl.py subsets --records R --dataset D --z Z0 Z1 --min-records 20 --seed 1 --sizes 5 15 40 --out S
      the train fibres with at least --min-records records in [z0, z1), sorted by name and permuted once by
      numpy.random.default_rng(seed); subset a<n> = the first n of them for each --sizes n, and a<all> = every fibre
      with a record in [z0, z1); per subset the fibres, the records, and their spread over radius (200-voxel bands,
      radius from the dataset's umbilicus at the record's z) and over phi_ref (45-degree bands). Reads no held record.
  anchors_to_pcl.py write <source dataset> <out dataset> --records R --subsets S --subset NAME [--half-size 1]
                    [--cut-margin 0.25]
      a new dataset folder: links to every input of <source dataset> the pin can read (the conventional inputs of
      fit_session.FIT_INPUT_CATALOG and the folders spiral-scroll.json names), a copy of spiral-scroll.json,
      abs_winding.json and verified_patches/ for the subset's records outside the cut margin, and anchors_to_pcl.json
      (inputs, counts, the converted records' spread, every carrier with its record). Built as <out>.partial and
      renamed; refuses an existing output, a source that already holds patches or point collections, and a records
      file named like the held set.

Run with the pin's spiral-fitting folder as the working directory (or SPIRAL_SCRIPTS_DIR), in its environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np

SPEC = "spiral-scroll.json"
ABS_FILE = "abs_winding.json"
PATCH_DIR = "verified_patches"
REPORT = "anchors_to_pcl.json"
TRUTH = ("anchors", "eval", "slice_lines")  # never linked into a fit dataset
RADIUS_BAND = 200
ANGLE_BANDS = 8
HEIGHT_BAND = 500
POCKET_Z, POCKET_R = 4700, (300, 700)
CARRIER_SOURCE = "windcon anchors_to_pcl.py carrier"


def villa_folder() -> Path:
    for candidate in (os.environ.get("SPIRAL_SCRIPTS_DIR"), os.getcwd()):
        if candidate and (Path(candidate) / "fit_session.py").is_file() and (Path(candidate) / "tifxyz.py").is_file():
            return Path(candidate).resolve()
    sys.exit("run from the villa pin's spiral-fitting folder or set SPIRAL_SCRIPTS_DIR")


def digest(path: Path, kind: str = "sha256") -> str:
    h = hashlib.new(kind)
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def load_records(path: Path) -> list[dict]:
    if "held" in path.name:
        sys.exit(f"{path}: the held records are truth and never an input")
    records = json.loads(path.read_text())
    for r in records:
        if not (float(r["wind_a"]).is_integer() and r["wind_a"] >= 1):
            sys.exit(f"{path}: wind_a {r['wind_a']!r} of {r['source_fiber']} is not an integer >= 1")
    return records


def in_window(records: list[dict], z0: float, z1: float) -> list[dict]:
    """Records with z in [z0, z1), as the team's scorer selects a window."""
    return [r for r in records if z0 <= r["p"][2] < z1]


def axis(dataset: Path):
    """The pin's umbilicus of a dataset: z -> (y, x) (umbilicus.json_umbilicus_z_to_yx with the spec's scale)."""
    import fit_session
    from umbilicus import json_umbilicus_z_to_yx

    spec = fit_session.load_scroll_spec(dataset)
    paths = fit_session.conventional_input_paths(dataset, spec)
    scale = float(spec.umbilicus_coordinate_scale)
    return json_umbilicus_z_to_yx(paths.umbilicus, coordinate_scale=scale), Path(paths.umbilicus), scale, spec


def polar(records: list[dict], z_to_yx) -> tuple[np.ndarray, np.ndarray]:
    """Radius from the umbilicus at each record's z, and the unit radial direction (y, x)."""
    p = np.array([r["p"] for r in records], np.float64).reshape(-1, 3)
    centre = np.asarray(z_to_yx(p[:, 2]), np.float64).reshape(-1, 2)
    d = p[:, [1, 0]] - centre
    radius = np.hypot(d[:, 0], d[:, 1])
    return radius, d / np.maximum(radius, 1e-12)[:, None]


def spread(records: list[dict], radius: np.ndarray) -> dict:
    top = int(math.ceil(max(radius.max(), 1) / RADIUS_BAND)) * RADIUS_BAND
    bands = {f"{a}-{a + RADIUS_BAND}": int(((radius >= a) & (radius < a + RADIUS_BAND)).sum())
             for a in range(0, top, RADIUS_BAND)}
    phi = np.array([r["phi_ref"] for r in records], np.float64)
    width = 360 // ANGLE_BANDS
    deg = np.degrees(phi) % 360
    angles = {f"{a}-{a + width}": int(((deg >= a) & (deg < a + width)).sum()) for a in range(0, 360, width)}
    wind = np.array([r["wind_a"] for r in records], np.float64)
    per_fibre = {}
    for r in records:
        per_fibre[r["source_fiber"]] = per_fibre.get(r["source_fiber"], 0) + 1
    counts = np.array(sorted(per_fibre.values()))
    z = np.array([r["p"][2] for r in records])
    z_bands = {f"{a}-{a + HEIGHT_BAND}": int(((z >= a) & (z < a + HEIGHT_BAND)).sum())
               for a in range(int(z.min()) // HEIGHT_BAND * HEIGHT_BAND, int(z.max()) + 1, HEIGHT_BAND)}
    # radius bands per height band, and the zone where the whole-scroll recipe is one winding off (z >= 4700,
    # radius 300-700; yardstick_0332.md, 23 Nov 02:20 WIB)
    grid = {zb: {rb: int(((z >= int(zb.split("-")[0])) & (z < int(zb.split("-")[1]))
                          & (radius >= int(rb.split("-")[0])) & (radius < int(rb.split("-")[1]))).sum())
                 for rb in bands} for zb in z_bands}
    above, ring = z >= POCKET_Z, (radius >= POCKET_R[0]) & (radius < POCKET_R[1])
    pocket = dict(z_from=POCKET_Z, radius=list(POCKET_R), records=int((above & ring).sum()),
                  fibres=len({r["source_fiber"] for r, m in zip(records, above & ring) if m}),
                  records_above_inside_700=int((above & (radius < POCKET_R[1])).sum()))
    return dict(records=len(records), fibres=len(per_fibre), records_per_radius_band=bands,
                records_per_phi_ref_band_deg=angles, records_per_height_band=z_bands,
                records_per_height_and_radius_band=grid, pocket_zone=pocket,
                wind_a=dict(min=int(wind.min()), median=float(np.median(wind)), max=int(wind.max())),
                radius=dict(min=float(radius.min()), median=float(np.median(radius)), max=float(radius.max())),
                records_per_fibre=dict(min=int(counts.min()), median=float(np.median(counts)), max=int(counts.max())),
                z=dict(min=float(z.min()), max=float(z.max())))


def cmd_subsets(a) -> None:
    records = load_records(a.records)
    window = in_window(records, a.z[0], a.z[1])
    z_to_yx, umbilicus, scale, _ = axis(a.dataset)
    count: dict[str, int] = {}
    for r in window:
        count[r["source_fiber"]] = count.get(r["source_fiber"], 0) + 1
    total: dict[str, int] = {}
    for r in records:
        total[r["source_fiber"]] = total.get(r["source_fiber"], 0) + 1
    eligible = sorted(f for f, n in count.items() if n >= a.min_records)
    order = np.random.default_rng(a.seed).permutation(len(eligible))
    shuffled = [eligible[i] for i in order]
    everyone = sorted(count)
    if any(n > len(eligible) for n in a.sizes):
        sys.exit(f"only {len(eligible)} fibres have >= {a.min_records} records")
    subsets = {f"a{n}": shuffled[:n] for n in a.sizes}
    subsets[f"a{len(everyone)}"] = everyone
    out = dict(records=str(a.records), records_sha256=digest(a.records), z=list(a.z), min_records=a.min_records,
               seed=a.seed, rule=(f"fibres with >= {a.min_records} records with z in [{a.z[0]}, {a.z[1]}), sorted by "
                                  f"name, permuted by numpy.random.default_rng({a.seed}).permutation; a<n> = the first "
                                  f"n; a{len(everyone)} = every fibre with a record in the window"),
               umbilicus=str(umbilicus), umbilicus_md5=digest(umbilicus, "md5"), umbilicus_scale=scale,
               tool_md5=digest(Path(__file__), "md5"), eligible=eligible, shuffled=shuffled, subsets={}, fibres={})
    for f in everyone:
        out["fibres"][f] = dict(in_window=count[f], total=total[f], outside_window=total[f] - count[f])
    for name, fibres in subsets.items():
        chosen = set(fibres)
        recs = [r for r in window if r["source_fiber"] in chosen]
        radius, _ = polar(recs, z_to_yx)
        cut = sum(total[f] - count[f] for f in fibres)
        out["subsets"][name] = dict(names=fibres, records_outside_window=cut, **spread(recs, radius))
        s = out["subsets"][name]
        print(f"{name}: {s['fibres']} fibres, {s['records']} records in the window ({cut} of their records outside "
              f"it), wind_a {s['wind_a']['min']}-{s['wind_a']['max']}, radius "
              f"{s['radius']['min']:.0f}-{s['radius']['max']:.0f}; per 200 voxels {s['records_per_radius_band']}; "
              f"per 500 slices {s['records_per_height_band']}; z >= {POCKET_Z} at radius {POCKET_R[0]}-{POCKET_R[1]}: "
              f"{s['pocket_zone']['records']} records of {s['pocket_zone']['fibres']} fibres "
              f"({s['pocket_zone']['records_above_inside_700']} inside radius {POCKET_R[1]})")
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {a.out}")


def fit_input_entries(source: Path) -> list[str]:
    """Top-level entries of <source> the pin can read as fit inputs: the conventional relatives of the input catalog
    (all but verified_patches) and the first component of every spiral-scroll.json path."""
    import fit_session

    names = {Path(spec.conventional_relative).parts[0] for spec in fit_session.FIT_INPUT_CATALOG
             if spec.conventional_relative and spec.key != "verified_patches"}
    spec = json.loads((source / SPEC).read_text())
    names |= {Path(p).parts[0] for p in spec.get("paths", {}).values() if not Path(p).is_absolute()}
    return sorted(n for n in names if (source / n).exists() and n not in TRUTH)


def carrier_grid(zyx: np.ndarray, radial_yx: np.ndarray, h: float) -> np.ndarray:
    """2 x 2 vertices (z, y, x): rows along z, columns along the azimuthal direction, the record at the centre."""
    tangent = np.array([0.0, -radial_yx[1], radial_yx[0]])  # (z, y, x), perpendicular to the radial direction
    up = np.array([1.0, 0.0, 0.0])
    grid = np.empty((2, 2, 3), np.float64)
    for i, s in enumerate((-1.0, 1.0)):
        for j, t in enumerate((-1.0, 1.0)):
            grid[i, j] = zyx + h * (s * up + t * tangent)
    return grid.astype(np.float32)


def cmd_write(a) -> None:
    villa_folder()
    import fit_session
    import point_collection
    import tifxyz

    source, out = a.source.resolve(), Path(os.path.abspath(a.out))
    partial = out.with_name(out.name + ".partial")
    if out.exists() or partial.exists():
        sys.exit(f"{out} (or .partial) exists")
    for name in (PATCH_DIR, *(f for _, f in fit_session.PCL_ROLE_CONVENTIONS)):
        if (source / name).exists():
            sys.exit(f"{source / name} exists: the source already holds patches or point collections")
    subsets = json.loads(a.subsets.read_text())
    if subsets["records_sha256"] != digest(a.records):
        sys.exit("the subsets file was made from another records file")
    fibres = subsets["subsets"][a.subset]["names"]
    z0, z1 = subsets["z"]
    records = in_window(load_records(a.records), z0, z1)
    chosen = set(fibres)
    records = sorted((r for r in records if r["source_fiber"] in chosen),
                     key=lambda r: (r["source_fiber"], r["src_index"]))
    near = [min(r["phi_ref"], 2 * math.pi - r["phi_ref"]) < a.cut_margin for r in records]
    dropped: dict[str, int] = {}
    for r, n in zip(records, near):
        if n:
            dropped[r["source_fiber"]] = dropped.get(r["source_fiber"], 0) + 1
    in_subset = len(records)
    records = [r for r, n in zip(records, near) if not n]
    z_to_yx, umbilicus, scale, spec = axis(source)
    radius, radial = polar(records, z_to_yx)
    if radius.min() <= 2 * a.half_size:
        sys.exit(f"a record lies {radius.min():.2f} voxels from the axis: no azimuthal direction")

    partial.mkdir(parents=True)
    links = {}
    for name in fit_input_entries(source):
        target = os.path.realpath(source / name)
        os.symlink(target, partial / name)
        links[name] = target
    shutil.copyfile(source / SPEC, partial / SPEC)

    collections, carriers = {}, []
    by_fibre: dict[str, list[int]] = {}
    for k, r in enumerate(records):
        by_fibre.setdefault(r["source_fiber"], []).append(k)
    point_id = 0
    (partial / PATCH_DIR).mkdir()
    for cid, fibre in enumerate(sorted(by_fibre)):
        points = {}
        for k in by_fibre[fibre]:
            r = records[k]
            points[str(point_id)] = {"p": [float(v) for v in r["p"]], "wind_a": int(r["wind_a"]), "creation_time": 0}
            name = f"c{cid:03d}_{point_id:05d}"
            zyx = np.array([r["p"][2], r["p"][1], r["p"][0]], np.float64)
            grid = carrier_grid(zyx, radial[k], a.half_size)
            tifxyz.save_tifxyz(grid, str(partial / PATCH_DIR), name, 2 * a.half_size, spec.voxel_size_um,
                               f"{CARRIER_SOURCE} of {fibre} src_index {r['src_index']}")
            carriers.append(dict(carrier=name, collection=cid, point=point_id, fibre=fibre,
                                 src_index=r["src_index"], p=points[str(point_id)]["p"], wind_a=int(r["wind_a"]),
                                 w_cont=r["w_cont"], phi_ref=r["phi_ref"], radius=float(radius[k])))
            point_id += 1
        collections[str(cid)] = {"name": fibre, "color": [0.0, 0.0, 0.0],
                                 "metadata": {"winding_is_absolute": True, "source_fiber": fibre,
                                              "records": len(by_fibre[fibre])},
                                 "points": points}
    document = {"vc_pointcollections_json_version": "1", "collections": collections}
    (partial / ABS_FILE).write_text(json.dumps(document, indent=1) + "\n")

    # read back with the pin's own loaders
    loaded = point_collection.load_point_collection(str(partial / ABS_FILE))
    assert loaded is not None and len(loaded) == len(collections), "abs_winding.json does not load"
    back = {(c["name"], pid): p for c in loaded.values() for pid, p in c["points"].items()}
    for c in carriers:
        p = back[(c["fibre"], c["point"])]
        assert p["p"] == c["p"] and p["winding_annotation"] == c["wind_a"], c
    worst = 0.0
    for c in carriers:
        patch = tifxyz.load_tifxyz(str(partial / PATCH_DIR / c["carrier"]))
        assert int(patch.valid_quad_mask.sum()) == 1 and float(patch.area) == (2 * a.half_size) ** 2, c["carrier"]
        centre = patch.zyxs.double().mean(dim=(0, 1)).numpy()
        worst = max(worst, float(np.abs(centre - np.array(c["p"][::-1])).max()))
    report = dict(
        tool=str(Path(__file__).resolve()), tool_md5=digest(Path(__file__), "md5"), villa=str(villa_folder()),
        source=str(source), out=str(out), subset=a.subset, fibres=fibres, z=[z0, z1],
        records=str(a.records), records_sha256=digest(a.records), subsets=str(a.subsets),
        subsets_sha256=digest(a.subsets), umbilicus=str(umbilicus), umbilicus_md5=digest(umbilicus, "md5"),
        umbilicus_scale=scale, half_size=a.half_size, carrier_step=2 * a.half_size, cut_margin=a.cut_margin,
        counts=dict(records_in_window=in_subset, within_cut_margin=in_subset - len(records),
                    collections=len(collections), points=len(carriers), carriers=len(carriers),
                    fibres_without_records=sorted(set(fibres) - set(by_fibre))),
        dropped_near_cut_per_fibre=dropped, given=spread(records, radius),
        abs_winding_sha256=digest(partial / ABS_FILE), links=links, spec_md5=digest(partial / SPEC, "md5"),
        readback=dict(collections=len(loaded), points=len(back), carrier_centre_max_error_voxels=worst),
        carriers=carriers)
    (partial / REPORT).write_text(json.dumps(report, indent=1) + "\n")
    partial.rename(out)
    print(f"{out}: {in_subset} records in the window, {in_subset - len(records)} within {a.cut_margin} rad of the "
          f"angle-zero cut left out; {len(collections)} collections, {len(carriers)} points and carriers; links "
          f"{sorted(links)}; read back by the pin's loaders (carrier centre error {worst:.2e} voxels)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("subsets")
    s.add_argument("--records", type=Path, required=True)
    s.add_argument("--dataset", type=Path, required=True, help="dataset whose umbilicus gives the radius")
    s.add_argument("--z", type=float, nargs=2, required=True)
    s.add_argument("--min-records", type=int, default=20)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--sizes", type=int, nargs="+", required=True)
    s.add_argument("--out", type=Path, required=True)
    w = sub.add_parser("write")
    w.add_argument("source", type=Path)
    w.add_argument("out", type=Path)
    w.add_argument("--records", type=Path, required=True)
    w.add_argument("--subsets", type=Path, required=True)
    w.add_argument("--subset", required=True)
    w.add_argument("--half-size", type=float, default=1.0, help="carrier half width in voxels")
    w.add_argument("--cut-margin", type=float, default=0.25,
                   help="radians: records whose phi_ref lies this close to the angle-zero cut are not converted")
    a = ap.parse_args()
    sys.path.insert(0, str(villa_folder()))
    sys.dont_write_bytecode = True
    (cmd_subsets if a.cmd == "subsets" else cmd_write)(a)


if __name__ == "__main__":
    main()
