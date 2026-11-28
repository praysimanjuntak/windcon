#!/usr/bin/env python3
"""The Scroll Prize team's held-out patch measure (s1_score.held_patches: satisfied area over frozen area) on any
PHerc. 0332 checkpoint, on the CPU, through the villa pin's own code.

What the fitter does at the end of a fit (fit_spiral.py:5396 -> satisfaction_metrics.save_overlay_and_print_
satisfaction), done here for a given folder of patches the fit never read:
  patches  FitContext._load_patches_from_dir on a bare FitContext (the loader, its z prefilter and its erosion,
           patch_erode_patches from the checkpoint's own config), FitContext._prepare_patch_sampling_cache and
           PatchAtlas on the CPU;
  model    the checkpoint read by compare_with_reference.load_fit (flatten_spiral_checkpoint._build_model with the
           config the checkpoint stores, the call the team's frozen scorer makes);
  measure  satisfaction_metrics.evaluate_patch_satisfaction_packed over [z0, z1) (default the checkpoint's own
           z range), its strict profile, written as the fitter writes it: <out-run>/satisfied_fitted.json
           {patches: [{id, satisfied_area, total_area, fraction}], pcls: []} with id = the patch folder name;
  score    the team's unchanged s1_score.held_patches(<out-run>, eval set) for every --eval-set (arms4/team, the
           file of eval/frozen_s1_scorer/): fraction = sum satisfied_area / sum frozen area over the set's patches,
           a patch absent from satisfied_fitted.json counting 0 (missing).
A frozen eval set for a z window (subcommand eval-set) is built as the team's eval/window_eval_set.json (z 1600-4700)
is: every held-out patch with area inside the window, its frozen area = the area the measure counts there
(satisfaction_metrics: patch area x valid quads touching [z0, z1) / all valid quads; independent of the model);
patches with none are listed as excluded. --compare checks such a set against a published one.

    cd <villa pin>/spiral-fitting
    heldout_patches.py eval-set --patches DIR --window Z0 Z1 --holdout holdout.json --out SET.json [--compare PUB.json]
        [--spiral-root DIR]
    heldout_patches.py score --checkpoint CK --label L --patches DIR --out-run DIR --eval-set NAME=SET.json ...
        [--window Z0 Z1] [--reference-satisfied satisfied_fitted.json] [--json REPORT.json] [--spiral-root DIR]
        [--team-work DIR]
experiments/annotation_free/score/heldout332.sh names every input from VILLA, WINDCON and TEAM_DIR. Left out,
--spiral-root (villa's spiral-fitting) and --team-work (the team's unchanged scorer files) fall back to folders of the
author's machine (P below), and the script says so on stderr.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # never the GPU
os.environ.setdefault("MKL_CBWR", "COMPATIBLE")
os.environ.setdefault("FIT_SPIRAL_PATCH_LOAD_WORKERS", "1")  # the patch loader in this process, no worker pool
os.environ.setdefault("FIT_SPIRAL_PATCH_LOAD_IO_THREADS", "4")
os.cpu_count = lambda: 4  # the pin's native helpers size their thread pools by os.cpu_count

import argparse  # noqa: E402
import contextlib  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

P = Path.home() / "Documents/postel/vesuvius_challenge"  # the author's folder (the defaults of the path options)
TOOLS = Path(__file__).resolve().parent  # compare_with_reference.py's folder (this one)


def author_default(option: str, path: Path) -> Path:
    """The value of a path option left out: a folder of the author's machine, said on stderr."""
    print(f"{Path(sys.argv[0]).name}: {option} not given, using the author's folder {path}", file=sys.stderr,
          flush=True)
    return path


CONFIG_KEYS = ("input_use_verified_patches", "loss_weight_patch_radius", "loss_weight_patch_dt", "loss_start_patch_dt",
               "patch_erode_patches", "track_exclusion_radius", "patch_sampling_area_exponent",
               "sample_count_patches_per_step", "sample_count_patches_per_step_for_dt", "sample_count_points_per_patch",
               "patch_radius_loss_margin", "patch_dt_loss_margin", "patch_loss_z_margin", "dt_target_mode",
               "patch_sampling_core_radius", "patch_sampling_core_weight", "patch_sampling_name_weights",
               "track_inner_exclusion_radius", "z_begin", "z_end")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def load_patches(patches_dir: Path, z0: int, z1: int, erode: int) -> tuple[dict, object, dict]:
    """The fitter's patch loading for [z0, z1) on a bare FitContext (no __init__, no CUDA), then its sampling cache
    and the patch atlas on the CPU. Returns (patches by folder name, atlas, info)."""
    import torch
    from config import Config
    from fit_spiral import FitContext, PatchAtlas

    config = Config(dict(z_begin=int(z0), z_end=int(z1), patch_erode_patches=int(erode))).as_dict()
    ctx = object.__new__(FitContext)
    ctx.config, ctx.progress, ctx.interactive_driver = config, None, None
    ctx.dist = types.SimpleNamespace(world_size=1, is_main_process=True, rank=0)
    ctx.device = torch.device("cpu")
    log = io.StringIO()
    t0 = time.time()
    with contextlib.redirect_stdout(log):
        patches = ctx._load_patches_from_dir(str(patches_dir), "held-out patches")
        ctx._prepare_patch_sampling_cache(list(patches.values()))
        atlas = PatchAtlas(patches, device="cpu")
    info = dict(on_disk=len(os.listdir(patches_dir)), loaded=len(patches), window=[int(z0), int(z1)],
                patch_erode_patches=int(erode), seconds=round(time.time() - t0, 1),
                loader_log=[ln for ln in log.getvalue().splitlines() if ln.strip()][:20])
    return patches, atlas, info


def window_areas(patches: dict, atlas, z0: int, z1: int) -> dict:
    """The measure's total_area per patch for [z0, z1): area x ROI quads / all valid quads (satisfaction_metrics.
    evaluate_patch_satisfaction_packed, lines 170-248), from the same native packed layout; no model involved."""
    layout = atlas.satisfaction_atlas(z0, z1).packed_layout()
    offsets = np.asarray(layout["patch_offsets"], dtype=np.int64)
    full = np.asarray(layout["full_valid_counts"], dtype=np.int64)
    roi = np.diff(offsets)
    areas = np.asarray([float(p.area) for p in patches.values()], dtype=np.float64)
    total = areas * roi.astype(np.float64) / np.maximum(full, 1)
    return {name: float(t) for name, t in zip(patches, total)}


def cmd_eval_set(a) -> None:
    held = json.loads(a.holdout.read_text())["held_patches"]
    patches, atlas, info = load_patches(a.patches, a.window[0], a.window[1], a.erode)
    areas = window_areas(patches, atlas, *a.window)
    kept = {n: areas[n] for n in sorted(held) if areas.get(n, 0.0) > 0}
    excluded = sorted(n for n in held if n not in kept)
    out = dict(patches=kept, excluded=excluded, source=dict(
        holdout=str(a.holdout), holdout_sha256=sha256(a.holdout), patches_dir=str(a.patches), window=list(a.window),
        rule="heldout_patches.py eval-set: area x valid quads touching [z0, z1) / all valid quads, the pin's "
             "satisfaction_metrics total_area; held-out patches with none are excluded", loading=info))
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    report = dict(held=len(held), loaded=len(patches), in_set=len(kept), excluded=len(excluded),
                  area_sum=float(sum(kept.values())), seconds=info["seconds"])
    if a.compare:
        pub = json.loads(a.compare.read_text())
        pp = pub["patches"]
        common = sorted(set(pp) & set(kept))
        rel = [abs(kept[n] - pp[n]) / max(pp[n], 1e-9) for n in common]
        report["compare"] = dict(
            file=str(a.compare), published=len(pp), published_excluded=len(pub.get("excluded", [])),
            common=len(common), n_only_published=len(set(pp) - set(kept)), n_only_ours=len(set(kept) - set(pp)),
            only_published=sorted(set(pp) - set(kept))[:20], only_ours=sorted(set(kept) - set(pp))[:20],
            equal_area=int(sum(r < 1e-9 for r in rel)),
            max_relative_area_difference=float(max(rel)) if rel else None,
            excluded_equal=sorted(pub.get("excluded", [])) == excluded,
            published_area_sum=float(sum(pp.values())))
    print(json.dumps(report, indent=1))
    print(f"wrote {a.out}")


def held_patches_score(team, run_dir: Path, eval_set: Path) -> dict:
    """s1_score.held_patches, unchanged, from the team's frozen scorer file."""
    res = team.T.held_patches(str(run_dir), str(eval_set))
    pp = res["patches"]
    return dict(eval_set=str(eval_set), eval_set_sha256=res["eval_set_sha256"], patches=len(pp),
                missing=res["missing"], fraction=res["fraction"],
                satisfied_area=float(sum(p["satisfied_area"] for p in pp.values())),
                frozen_area=float(sum(p["frozen_area"] for p in pp.values())))


def cmd_score(a) -> None:
    import torch

    sys.path.insert(0, str(TOOLS))
    import compare_with_reference as cwr
    from satisfaction_metrics import evaluate_patch_satisfaction_packed

    torch.set_num_threads(a.threads)
    t0 = time.time()
    team = cwr.Team(a.team_work, a.spiral_root, a.threads)
    load_checkpoint_cpu, seen = team.S.load_checkpoint_cpu, {}

    def loader(path):  # load_fit reads the checkpoint once; keep the config it stores
        ck = load_checkpoint_cpu(path)
        seen["config"] = team.fsc._checkpoint_config(ck)
        return ck

    team.S.load_checkpoint_cpu = loader
    try:
        fit = cwr.load_fit(team, a.checkpoint, a.label)
    finally:
        team.S.load_checkpoint_cpu = load_checkpoint_cpu
    erode = int(seen["config"].get("patch_erode_patches", 1))
    z0, z1 = (a.window if a.window else (fit.z_begin, fit.z_end))
    t_model = time.time() - t0
    patches, atlas, info = load_patches(a.patches, z0, z1, erode)
    names = list(patches)
    t1 = time.time()
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        ev = evaluate_patch_satisfaction_packed(fit.t, fit.dr_t, list(patches.values()), atlas, z0, z1,
                                                include_splicing=True, verbose=True)
    strict = ev.profiles["strict"]
    sat, tot = strict.satisfied_areas.tolist(), strict.total_areas.tolist()
    entries = [dict(id=n, satisfied_area=s, total_area=t, fraction=s / t if t > 0 else 0.0)
               for n, s, t in zip(names, sat, tot)]
    entries.sort(key=lambda e: e["fraction"])
    a.out_run.mkdir(parents=True, exist_ok=True)
    with open(a.out_run / "satisfied_fitted.json", "w") as f:
        json.dump(dict(patches=entries, pcls=[]), f, indent=2)
    total_area, satisfied_area = float(sum(tot)), float(sum(sat))
    flags = strict.satisfied_patches.tolist()
    summary = dict(
        satisfied_patches=int(sum(flags)), total_patches=len(names), satisfied_area=satisfied_area,
        total_area=total_area, satisfied_area_fraction=satisfied_area / max(total_area, 1e-9),
        satisfied_patches_area_weighted_fraction=float(sum(t for t, f in zip(tot, flags) if f)) / max(total_area, 1e-9),
        quad_centres=int(ev.patch_offsets[-1]) if len(ev.patch_offsets) else 0,
        forward_batches=ev.forward_batches, inverse_batches=ev.inverse_batches, seconds=round(ev.elapsed_seconds, 1))
    lines = log.getvalue().splitlines()
    report = dict(label=a.label, checkpoint=str(a.checkpoint), fit=fit.info, window=[int(z0), int(z1)],
                  cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), cuda_available=torch.cuda.is_available(),
                  mkl_cbwr=os.environ.get("MKL_CBWR"), torch_threads=torch.get_num_threads(), loading=info,
                  measure=summary, measure_log=[ln for ln in lines if "Warning" not in ln][:10],
                  disconnected_warnings=sum("disconnected" in ln for ln in lines), out_run=str(a.out_run), scores={},
                  checkpoint_config={k: seen["config"].get(k, "(absent)") for k in CONFIG_KEYS})
    for spec in a.eval_set:
        name, _, path = spec.partition("=")
        report["scores"][name] = held_patches_score(team, a.out_run, Path(path))
    if a.reference_satisfied:
        ref = {e["id"]: e for e in json.loads(a.reference_satisfied.read_text())["patches"]}
        common = [e for e in entries if e["id"] in ref]
        ds = np.asarray([e["satisfied_area"] - ref[e["id"]]["satisfied_area"] for e in common])
        dt = np.asarray([e["total_area"] - ref[e["id"]]["total_area"] for e in common])
        report["reference"] = dict(
            file=str(a.reference_satisfied), sha256=sha256(a.reference_satisfied), common=len(common),
            total_area_equal=int((np.abs(dt) < 1e-6).sum()), satisfied_area_equal=int((np.abs(ds) < 1e-6).sum()),
            satisfied_area_abs_diff=dict(max=float(np.abs(ds).max()) if len(ds) else None, sum=float(ds.sum())),
            ours_satisfied=float(sum(e["satisfied_area"] for e in common)),
            reference_satisfied=float(sum(ref[e["id"]]["satisfied_area"] for e in common)),
            differing=[dict(id=e["id"], ours=e["satisfied_area"], reference=ref[e["id"]]["satisfied_area"],
                            total=e["total_area"]) for e, d in zip(common, ds) if abs(d) >= 1e-6][:20])
    report["seconds"] = dict(model=round(t_model, 1), patches=info["seconds"], measure=round(time.time() - t1, 1),
                             total=round(time.time() - t0, 1))
    report["peak_rss_gb"] = round(peak_rss_gb(), 2)
    out_json = a.json or (a.out_run / "heldout_patches.json")
    out_json.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("measure_log", "loading")}, indent=1))
    print(f"wrote {a.out_run / 'satisfied_fitted.json'} and {out_json}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval-set", help="a frozen eval set of held-out patch areas inside a z window")
    e.add_argument("--patches", type=Path, required=True, help="folder of the held-out patches (tifxyz folders)")
    e.add_argument("--holdout", type=Path, required=True, help="the team's hold-out definition (held_patches list)")
    e.add_argument("--window", type=int, nargs=2, required=True)
    e.add_argument("--erode", type=int, default=1, help="patch_erode_patches (the pin's and the team's default 1)")
    e.add_argument("--compare", type=Path, help="a published eval set for the same window, to check the rule")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--spiral-root", type=Path, help="villa's spiral-fitting at 5a4388f")
    s = sub.add_parser("score", help="the held-out measure of one checkpoint")
    s.add_argument("--checkpoint", type=Path, required=True)
    s.add_argument("--label", required=True)
    s.add_argument("--patches", type=Path, required=True)
    s.add_argument("--window", type=int, nargs=2, help="default: the checkpoint's z range")
    s.add_argument("--out-run", type=Path, required=True, help="folder for satisfied_fitted.json (a new folder)")
    s.add_argument("--eval-set", action="append", default=[], metavar="NAME=FILE")
    s.add_argument("--reference-satisfied", type=Path, help="a published satisfied_fitted.json to compare per patch")
    s.add_argument("--json", type=Path)
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--spiral-root", type=Path, help="villa's spiral-fitting at 5a4388f")
    s.add_argument("--team-work", type=Path, help="the team's unchanged scorer files (s1_score.py, slice_eval*.py)")
    a = ap.parse_args()
    if a.spiral_root is None:
        a.spiral_root = author_default("--spiral-root", P / "villa/spiral-fitting")
    if a.cmd == "score" and a.team_work is None:
        a.team_work = author_default("--team-work", P / "arms4/team")
    sys.path.insert(0, str(a.spiral_root))
    sys.dont_write_bytecode = True
    {"eval-set": cmd_eval_set, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
