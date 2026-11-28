#!/usr/bin/env python3
"""A PHerc. 0332 spiral fit against a reference fit (the Scroll Prize team's published checkpoint), on the team's
scorer terms within z windows (step 4) and densely over the scan (step 5). CPU only.

One function reads every fit, load_fit(): villa spiral-fitting's own checkpoint loader (flatten_spiral_checkpoint.
_build_model with the config stored in the checkpoint, the call the team's frozen scorer makes) from --spiral-root,
by default our villa pin 5a4388f. With that tree the team's own runner (main/scripts/run_main.sh score) reproduces the
published scores_trim.json of both team seeds leaf for leaf under MKL_CBWR=COMPATIBLE, which this script sets
(notes/research/nov_pp/team_ckpt_report.md), so the team's checkpoints and ours are read by the same code. A Fit gives
  Fit.winding(zyx)          the fit's winding number q = shifted radius / dr and its spiral angle theta at scan points
                            (level-2 voxels z, y, x);
  Fit.surface(w, z, theta)  the scan point (z, y, x) of winding w at the fit's own z and angle (the inverse map the
                            fitter's surface export uses).

Step 4, per z window [z0, z1) (--window, repeatable; default the run's z range), for the run and the reference:
  lines    the 51 hand-traced slice lines (the team's slice_eval.load_lines, every 8th point) by slice_eval.score's
           rule on each line's points with z in [z0 + 2, z1 - 2) inside the fit's range, on lines with at least 200
           of them: W = (r - unwrap(theta) / 2pi dr) / dr, residual W - median W, points over 3 windings off dropped
           (off model); pooled share within 1/4 and 1/2 winding, jumps (|dW| > 1/2 between kept consecutive points)
           per 1,000 points. A run whose z range is the window is read exactly as slice_eval.py reads it; the
           reference is read on the same points.
  anchors  the team's held and train records with p z in [z0, z1), scored by the team's frozen scorer functions
           (s1_score.score_anchors, anchor_rule, anchor_stats; section 2 of its docstring): correct_fraction,
           equal_fiber_off_rate, legacy_median_centred, rejected, read three ways:
             as defined;
             best offset: q + k for the one whole number k that makes the most records of both sets correct;
             median-centred: q - t shifted by its median over each set's accepted records before the |.| < 1/2 test
             (legacy_median_centred is unchanged by any shift of q: the same all three ways);
           and, per fibre with at least 20 records in the window, the share of its records whose fit winding minus
           w_cont lies within 1/2 winding of the fibre's own median (does a traced fibre stay on one fitted winding,
           whatever its number?), pooled over those fibres, and the number of fibres above 90 %; the fit winding is
           taken as q + theta / 2pi (= radius / dr: w_cont grows with the angle along a sheet, t = round(w_cont -
           phi / 2pi)) and, literally, as q.
Step 5, on the grid z = z0 + 12 + 25 i, y, x = 0, 4, 8, ... (level-2 voxels) of --grid-window, inside the scan mask
  (level 4 of the masked scan, one voxel per grid node, > 0) and inside both fits' valid range (radius from the axis
  below the fit's flow bounds, 0 < q < num_windings - 1): D = q_run - q_ref + round((theta_run - theta_ref) / 2pi), the
  run's winding number minus the reference's with the two fits' different angle-zero cuts taken out; the best whole-
  number offset k (most points with |D - k| < 1/2); the share within 1/4 and 1/2 of k overall, by radius band
  (0-400, 400-700, 700-1000, beyond 1000 voxels from the axis) and by z band; D against radius (median and quartiles
  per 25-voxel ring), against z and against the reference's winding number; where the radius curve leaves zero
  (both fits number windings from the axis) and the windings gained per radius band (0-230-400-700-1000-outermost);
  the run's windings per reference winding over reference windings 0-20, 20-40 and 40-62 (the bands of the
  anchor-by-winding reading); a round-trip self-test of Fit.winding and Fit.surface on both fits.

Reads   --run (a run folder name under --runs, a run folder or a checkpoint), --reference (a checkpoint), --lines,
        --anchors-held, --anchors-train, --team-work (the team's unchanged s1_score.py, slice_eval.py and
        slice_eval_frozen.py, and D/dataset/umbilicus.json, the published umbilicus), the masked scan's level 4
        (--mask-url; chunks cached under --cache-dir/zarr).
Writes  <out-dir>/<label>__vs__<reference label>.json (every number), <cache-dir>/grid_<grid>.npz (the grid nodes in
        the mask), <cache-dir>/winding_<checkpoint sha256[:16]>_<grid>.npz (q and theta of a fit on that grid; reused
        by later calls and by plot_reference_compare.py).

Every path has an option. experiments/annotation_free/score/compare332.sh names them all from VILLA, WINDCON and
TEAM_DIR, the folder fetch_team_scorer.sh fills (--team-work is that folder, --reference its
checkpoints/MSEM6_s1.ckpt):
    compare332.sh <run dir> <out dir> [<grid z begin> <grid z end>]
A path option left out falls back to a folder of the author's machine (P below), and the script says so on stderr.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # never the GPU
os.environ.setdefault("MKL_CBWR", "COMPATIBLE")  # MKL's CPU-independent path: the team's scores to the last bit

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

P = Path.home() / "Documents/postel/vesuvius_challenge"  # the author's folder: the defaults of the path options
DATA = P / "data/PHerc0332"
MASK_URL = ("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0332/volumes/"
            "20251211183505-2.399um-0.2m-78keV-masked.zarr/4")
MASK_SCALE = 4  # level-2 voxels per voxel of the mask level (level 4)
FAMILIES = {"A": (1002, 1013), "B": (1033, 1051)}  # the line families of z 2500-3500 (plot_score_charts.py)
RADIUS_BANDS = ((0, 400), (400, 700), (700, 1000), (1000, None))
DEPARTURE_RADII = (100, 230, 400, 700, 1000)  # 230: the team's track_inner_exclusion_radius
WINDING_BANDS = ((0, 20), (20, 40), (40, 62))  # reference windings; 62 = the team's outer shell
MIN_POINTS = 200  # slice_eval.score's line filter
MIN_FIBRE_RECORDS = 20
CHUNK = 20000  # points per call of the transform, as the team's scorer
GRID_CHUNK = 1 << 16
RING = 25  # voxels per ring of the radius curve
TWO_PI = 2 * np.pi


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def author_default(option: str, path: Path) -> Path:
    """The value of a path option left out: a folder of the author's machine, said on stderr so that a run elsewhere
    sees which input it did not name."""
    print(f"{Path(sys.argv[0]).name}: {option} not given, using the author's folder {path}", file=sys.stderr,
          flush=True)
    return path


def family(seq: str) -> str:
    n = int(seq[-6:])
    return next((f for f, (a, b) in FAMILIES.items() if a <= n <= b), "other")


class Team:
    """The team's frozen scorer modules, unchanged (s1_score imports slice_eval from WORK_ROOT and the model code from
    SPIRAL_ROOT); slice_eval.D points at <team-work>/D, which holds dataset/umbilicus.json."""

    def __init__(self, team_work: Path, spiral_root: Path, threads: int):
        os.environ["WORK_ROOT"] = str(team_work)
        os.environ["SPIRAL_ROOT"] = str(spiral_root)
        sys.path.insert(0, str(team_work))
        import s1_score
        import slice_eval
        import torch

        torch.set_num_threads(threads)
        slice_eval.D = str(team_work / "D")
        self.umbilicus = Path(slice_eval.D, "dataset/umbilicus.json")
        assert self.umbilicus.exists(), self.umbilicus
        self.T, self.S, self.torch = s1_score, slice_eval, torch
        self.fsc, self.sample_spiral = s1_score.fsc, s1_score.sample_spiral
        assert Path(self.fsc.__file__).resolve().parent == spiral_root.resolve(), self.fsc.__file__


class Fit:
    """One fitted spiral, read as the team's scorer reads it."""

    def __init__(self, team: Team, path: Path, label: str):
        torch = team.torch
        ck = team.S.load_checkpoint_cpu(str(path))
        cfg = team.fsc._checkpoint_config(ck)
        self.model = team.fsc._build_model(ck, cfg, team.fsc.Path(str(team.umbilicus)), torch.device("cpu"))
        self.t = self.model.get_slice_to_spiral_transform()
        self.dr_t = self.model.get_dr_per_winding().detach()
        self.dr = float(self.dr_t)
        self.z_begin, self.z_end = int(ck["z_begin"]), int(ck["z_end"])
        self.num_windings = int(cfg["model_gap_expander_num_windings"])
        self.radius_bound = int(cfg["model_flow_bounds_radius"])
        self.sense = str(ck.get("spiral_outward_sense") or "CW")
        self.info = dict(label=label, checkpoint=str(path), sha256=sha256(path), steps=ck.get("completed_iterations"),
                         z_begin=self.z_begin, z_end=self.z_end, dr_per_winding=self.dr, num_windings=self.num_windings,
                         shell_outer_winding_idx=cfg.get("shell_outer_winding_idx"),
                         flow_field_type=cfg.get("model_flow_field_type"), flow_bounds_radius=self.radius_bound,
                         spiral_outward_sense=self.sense)
        self.label, self.team = label, team
        del ck

    def spiral(self, zyx: np.ndarray, chunk: int = CHUNK):
        torch = self.team.torch
        if len(zyx) == 0:
            return torch.zeros((0, 3))
        with torch.inference_mode():
            return torch.cat([self.t(torch.tensor(zyx[i:i + chunk], dtype=torch.float32))
                              for i in range(0, len(zyx), chunk)])

    def winding(self, zyx: np.ndarray, chunk: int = CHUNK) -> tuple[np.ndarray, np.ndarray]:
        """q (shifted radius / dr, the fit's winding number) and theta (its spiral angle) at scan points z, y, x."""
        torch, ss = self.team.torch, self.team.sample_spiral
        q, theta = np.empty(len(zyx), np.float32), np.empty(len(zyx), np.float32)
        block = max(chunk, GRID_CHUNK)
        for i in range(0, len(zyx), block):
            sp = self.spiral(zyx[i:i + block], chunk)
            with torch.inference_mode():
                th, _, shifted = ss.get_theta_and_radii(sp[:, 1:], self.dr_t)
                q[i:i + block], theta[i:i + block] = (shifted / self.dr_t).numpy(), th.numpy()
        return q, theta

    def surface(self, w, z, theta) -> np.ndarray:
        """Scan points (z, y, x) of winding w at the fit's own (z, angle theta): the spiral point
        (z, r sin theta, r cos theta), r = (w + theta / 2pi) dr, through the inverse map."""
        torch = self.team.torch
        w, z, theta = (np.asarray(a, np.float64) for a in np.broadcast_arrays(w, z, theta))
        r = (w + theta / TWO_PI) * self.dr
        sp = np.stack([z, r * np.sin(theta), r * np.cos(theta)], -1).reshape(-1, 3).astype(np.float32)
        with torch.inference_mode():
            out = torch.cat([self.t.inv(torch.from_numpy(sp[i:i + CHUNK])) for i in range(0, len(sp), CHUNK)])
        return out.numpy().reshape(*w.shape, 3)


def load_fit(team: Team, path: Path, label: str) -> Fit:
    """The forward-map route: a checkpoint read by the pin's own loader with the config it stores."""
    return Fit(team, path, label)


# ----------------------------------------------------------------------------------------------------- step 4: lines

def score_lines(fit: Fit, lines, z0: float, z1: float) -> dict:
    """slice_eval.score's rule on the line points with z in [z0 + 2, z1 - 2) inside the fit's own range."""
    torch, ss = fit.team.torch, fit.team.sample_spiral
    lo, hi = max(z0, fit.z_begin) + 2, min(z1, fit.z_end) - 2
    rows, pooled = [], []
    for seq, zyx in lines:
        P_ = zyx[(zyx[:, 0] >= lo) & (zyx[:, 0] < hi)]
        if len(P_) < MIN_POINTS:
            continue
        sp = fit.spiral(P_)
        with torch.inference_mode():
            th = ss.get_theta(sp[:, 1:])
            theta, radius = th[0].numpy(), torch.linalg.norm(th[1], dim=-1).numpy()
        W = (radius - np.unwrap(theta) / (2 * np.pi) * fit.dr) / fit.dr
        res = W - np.median(W)
        off = np.abs(res) > 3
        res, W = res[~off], W[~off]
        a = np.abs(res)
        rows.append(dict(seq=seq, family=family(seq), z=float(P_[:, 0].mean()), points=len(P_), off_model=int(off.sum()),
                         scored=len(res), n025=int((a < 0.25).sum()), n05=int((a < 0.5).sum()),
                         jumps=int(np.sum(np.abs(np.diff(W)) > 0.5)), w_median=float(np.median(W))))
        pooled.append(a)
    if not rows:
        return dict(lines=0)
    out = pool_lines(rows, np.concatenate(pooled))
    out["by_family"] = {f: pool_lines([r for r in rows if r["family"] == f]) for f in ("A", "B")
                        if any(r["family"] == f for r in rows)}
    out["per_line"] = rows
    return out


def pool_lines(rows: list[dict], pooled: np.ndarray | None = None) -> dict:
    sc = sum(r["scored"] for r in rows)
    out = dict(lines=len(rows), points=sum(r["points"] for r in rows), off_model=sum(r["off_model"] for r in rows),
               scored=sc, n025=sum(r["n025"] for r in rows), n05=sum(r["n05"] for r in rows),
               jumps=sum(r["jumps"] for r in rows))
    out.update(f025=out["n025"] / sc, f05=out["n05"] / sc, jumps_per_1k=1000.0 * out["jumps"] / sc,
               line_median_f025=float(np.median([r["n025"] / r["scored"] for r in rows])))
    if pooled is not None:
        out.update(med=float(np.median(pooled)), p90=float(np.percentile(pooled, 90)))
    return out


# --------------------------------------------------------------------------------------------------- step 4: anchors

def score_anchor_set(fit: Fit, recs: list[dict]) -> dict:
    """The team's score_anchors on these records, and the arrays behind it for the other readings."""
    T, torch, ss = fit.team.T, fit.team.torch, fit.team.sample_spiral
    ck = {"z_begin": fit.z_begin, "z_end": fit.z_end}
    defined = T.score_anchors(recs, (fit.t, fit.dr_t), ck)
    # the same arrays as score_anchors computes them
    z = np.array([r["p"][2] for r in recs])
    inz = (z >= fit.z_begin) & (z < fit.z_end)
    pts = torch.tensor(np.array([r["p"][::-1] for r in recs], np.float32)[inz])
    with torch.inference_mode():
        sp = torch.cat([fit.t(pts[i:i + CHUNK]) for i in range(0, len(pts), CHUNK)]) if len(pts) else torch.zeros((0, 3))
        phi, radius, shifted = ss.get_theta_and_radii(sp[:, 1:], fit.dr_t)
        q, phi, rcont = (shifted / fit.dr_t).numpy(), phi.numpy(), (radius / fit.dr_t).numpy()
    w = np.array([r["w_cont"] for r in recs], np.float64)[inz]
    names = np.array([r["source_fiber"] for r in recs])
    return dict(defined=defined, q=q, phi=phi, rcont=rcont, w=w, names=names, inz=inz)


def fibre_table(arr: dict, off: np.ndarray, rej: np.ndarray, nonf: np.ndarray) -> dict:
    """score_anchors' per-fibre counts for another off vector."""
    names, inz = arr["names"], arr["inz"]
    ev_names = names[inz]
    fibers = {}
    for f in sorted(set(names)):
        m = ev_names == f
        fibers[f] = dict(records=int((names == f).sum()), outside_z=int((names == f).sum() - m.sum()),
                         evaluated=int(m.sum()), off=int(off[m].sum()), rejected=int(rej[m].sum()),
                         nonfinite=int(nonf[m].sum()))
    return fibers


def readings(team: Team, arr: dict, k: int) -> dict:
    T = team.T
    q, phi, w = arr["q"], arr["phi"], arr["w"]
    t, rho, acc, off, nonf, rej = T.anchor_rule(phi, q, w)
    defined = T.anchor_stats(fibre_table(arr, off, rej, nonf))
    for key in ("evaluated", "off", "rejected", "correct_fraction", "equal_fiber_off_rate"):  # = the team's function
        assert defined[key] == arr["defined"][key], (key, defined[key], arr["defined"][key])
    _, _, _, off_k, _, _ = T.anchor_rule(phi, q + np.float32(k), w)
    offset = T.anchor_stats(fibre_table(arr, off_k, rej, nonf))
    q64 = np.asarray(q, np.float32).astype(np.float64)
    good = acc & np.isfinite(q64)
    c = float(np.median(q64[good] - t[good])) if good.any() else 0.0
    with np.errstate(invalid="ignore"):
        off_c = ~acc | (np.abs(q64 - t - c) >= 0.5)
    centred = T.anchor_stats(fibre_table(arr, off_c, rej, nonf))
    keep = ("n_fibers", "evaluated", "off", "rejected", "nonfinite", "outside_z", "correct_fraction",
            "equal_fiber_off_rate")
    return dict(as_defined={x: defined[x] for x in keep}, best_offset={x: offset[x] for x in keep},
                median_centred={x: centred[x] for x in keep}, median_shift=c,
                legacy_median_centred=arr["defined"]["legacy_median_centred"],
                fibre_consistency=dict(continuous=fibre_consistency(arr, arr["rcont"].astype(np.float64)),
                                       q=fibre_consistency(arr, q.astype(np.float64))))


def fibre_consistency(arr: dict, winding: np.ndarray) -> dict:
    """Per fibre with >= MIN_FIBRE_RECORDS evaluated records: the share whose winding - w_cont lies within 1/2 of the
    fibre's own median; pooled over those fibres, and the fibres above 90 %."""
    names = arr["names"][arr["inz"]]
    dev = winding - arr["w"]
    within = total = above = 0
    per = {}
    for f in sorted(set(names)):
        d = dev[(names == f) & np.isfinite(dev)]
        if len(d) < MIN_FIBRE_RECORDS:
            continue
        s = np.abs(d - np.median(d)) < 0.5
        per[f] = dict(records=len(d), share=float(s.mean()), median=float(np.median(d)))
        within += int(s.sum())
        total += len(d)
        above += int(s.mean() > 0.9)
    return dict(fibres=len(per), records=total, pooled_share=within / total if total else None,
                fibres_above_90=above, per_fibre=per)


def best_offset(team: Team, sets: list[dict]) -> tuple[int, dict]:
    """The whole number k for which q + k makes the most records of all sets correct (ties: the smallest |k|)."""
    T = team.T
    score = {}
    for k in range(-40, 41):
        n = 0
        for arr in sets:
            _, _, _, off, _, _ = T.anchor_rule(arr["phi"], arr["q"] + np.float32(k), arr["w"])
            n += int((~off).sum())
        score[k] = n
    k = max(score, key=lambda x: (score[x], -abs(x)))
    return k, score


# ------------------------------------------------------------------------------------------------------ step 5: grid

def axis_yx(umbilicus: Path, z: np.ndarray) -> np.ndarray:
    """The axis at z, as slice_eval.load_lines interpolates it (control points, linear)."""
    u = json.loads(umbilicus.read_text())["control_points"]
    uz = np.array([p["z"] for p in u])
    o = np.argsort(uz)
    uy, ux = np.array([p["y"] for p in u])[o], np.array([p["x"] for p in u])[o]
    return np.stack([np.interp(z, uz[o], uy), np.interp(z, uz[o], ux)], -1)


def grid_name(z0: int, z1: int, zstep: int, yxstep: int, zoff: int) -> str:
    return f"z{z0}-{z1}_dz{zstep}_o{zoff}_dyx{yxstep}"


def make_grid(z0: int, z1: int, zstep: int, yxstep: int, zoff: int, mask_url: str, cache: Path) -> dict:
    """Grid nodes (z, y, x) = (z0 + zoff + zstep i, yxstep j, yxstep k) inside the scan mask (mask level > 0)."""
    name = grid_name(z0, z1, zstep, yxstep, zoff)
    path = cache / f"grid_{name}.npz"
    if path.exists():
        g = dict(np.load(path))
        g["name"] = name
        return g
    assert yxstep == MASK_SCALE, "the mask level must have one voxel per grid node"
    from windcon.zarr_io import ZarrArray

    vol = ZarrArray(mask_url, cache_dir=cache / "zarr", workers=4)
    zs = np.arange(z0 + zoff, z1, zstep)
    iz, jj, ii = [], [], []
    for n, z in enumerate(zs):
        m = vol.read(((int(z) // MASK_SCALE, int(z) // MASK_SCALE + 1), (0, vol.shape[1]), (0, vol.shape[2])))[0] > 0
        j, i = np.nonzero(m)
        iz.append(np.full(len(j), n, np.int16))
        jj.append(j.astype(np.int16))
        ii.append(i.astype(np.int16))
    g = dict(zs=zs, iz=np.concatenate(iz), j=np.concatenate(jj), i=np.concatenate(ii),
             shape=np.array([len(zs), vol.shape[1], vol.shape[2]]), yxstep=np.array(yxstep))
    np.savez(path, **g)
    g["name"] = name
    return g


def grid_zyx(g: dict) -> np.ndarray:
    s = int(g["yxstep"])
    return np.stack([g["zs"][g["iz"]], g["j"].astype(np.int32) * s, g["i"].astype(np.int32) * s], -1).astype(np.float32)


def fit_on_grid(fit: Fit, g: dict, cache: Path) -> tuple[np.ndarray, np.ndarray]:
    path = cache / f"winding_{fit.info['sha256'][:16]}_{g['name']}.npz"
    if path.exists():
        f = np.load(path)
        return f["q"], f["theta"]
    t0 = time.time()
    q, theta = fit.winding(grid_zyx(g), chunk=GRID_CHUNK)
    np.savez(path, q=q, theta=theta, checkpoint=str(fit.info["checkpoint"]), sha256=fit.info["sha256"])
    print(f"{fit.label}: {len(q):,} grid nodes in {time.time() - t0:.0f} s -> {path}", flush=True)
    return q, theta


def wrap_angle(a: np.ndarray) -> np.ndarray:
    """Angles wrapped to [-pi, pi)."""
    return np.mod(a + np.pi, TWO_PI) - np.pi


def winding_difference(q_run, th_run, q_ref, th_ref) -> tuple[np.ndarray, np.ndarray]:
    """D = q_run - q_ref + round((theta_run - theta_ref) / 2pi) and the angle difference wrapped to [-pi, pi)."""
    d_theta = th_run.astype(np.float64) - th_ref.astype(np.float64)
    D = q_run.astype(np.float64) - q_ref.astype(np.float64) + np.round(d_theta / TWO_PI)
    return D, wrap_angle(d_theta)


def offset_for(D: np.ndarray) -> int:
    c = int(np.round(np.median(D)))
    return max(range(c - 10, c + 11), key=lambda k: (np.mean(np.abs(D - k) < 0.5), -abs(k - c)))


def shares(x: np.ndarray) -> dict:
    a = np.abs(x)
    return dict(n=int(len(x)), within_quarter=float(np.mean(a < 0.25)) if len(x) else None,
                within_half=float(np.mean(a < 0.5)) if len(x) else None,
                median=float(np.median(x)) if len(x) else None)


def quantiles(x: np.ndarray) -> dict:
    if len(x) == 0:
        return dict(n=0)
    q = np.percentile(x, [10, 25, 50, 75, 90])
    return dict(n=int(len(x)), mean=float(x.mean()), p10=float(q[0]), p25=float(q[1]), median=float(q[2]),
                p75=float(q[3]), p90=float(q[4]))


def dense_agreement(run: Fit, ref: Fit, g: dict, umbilicus: Path, cache: Path) -> dict:
    q_run, th_run = fit_on_grid(run, g, cache)
    q_ref, th_ref = fit_on_grid(ref, g, cache)
    zyx = grid_zyx(g)
    radius = np.linalg.norm(zyx[:, 1:] - axis_yx(umbilicus, zyx[:, 0]), axis=-1)

    def valid(fit: Fit, q: np.ndarray) -> np.ndarray:
        return ((zyx[:, 0] >= fit.z_begin + 2) & (zyx[:, 0] < fit.z_end - 2) & (radius < fit.radius_bound)
                & (q > 0) & (q < fit.num_windings - 1))

    v_run, v_ref = valid(run, q_run), valid(ref, q_ref)
    ok = v_run & v_ref
    D, d_theta = winding_difference(q_run[ok], th_run[ok], q_ref[ok], th_ref[ok])
    k = offset_for(D)
    r, z = radius[ok], zyx[ok, 0]
    out = dict(grid=g["name"], nodes_in_mask=int(len(q_run)), valid_run=int(v_run.sum()), valid_reference=int(v_ref.sum()),
               nodes=int(ok.sum()), slices=int(len(g["zs"])), offset=k, all=shares(D - k),
               angle_difference=dict(median_abs_rad=float(np.median(np.abs(d_theta))),
                                     share_over_half_pi=float(np.mean(np.abs(d_theta) > np.pi / 2))))
    out["by_radius"] = {f"{a}-{b if b else 'end'}": shares(D[(r >= a) & (r < (b or np.inf))] - k)
                        for a, b in RADIUS_BANDS}
    z0 = int(g["zs"][0]) - int(g["zs"][0]) % 250
    out["by_z"] = {f"{a}-{a + 250}": shares(D[(z >= a) & (z < a + 250)] - k)
                   for a in range(z0, int(g["zs"][-1]) + 1, 250)}
    out["per_slice"] = {str(int(zz)): dict(**shares(D[z == zz] - k), **{"D": quantiles(D[z == zz])})
                        for zz in g["zs"]}
    edges = np.arange(0, float(r.max()) + RING, RING)
    out["radius_curve"] = [dict(r0=float(a), r1=float(a + RING), **quantiles(D[(r >= a) & (r < a + RING)]))
                           for a in edges[:-1] if np.any((r >= a) & (r < a + RING))]
    w_ref = np.floor(q_ref[ok]).astype(int)
    out["winding_curve"] = [dict(w=int(b), **quantiles(D[w_ref == b])) for b in range(int(w_ref.max()) + 1)
                            if np.any(w_ref == b)]
    out["departure"] = departure(out["radius_curve"])
    out["per_reference_winding"] = per_reference_winding(out["winding_curve"])
    return out


def departure(curve: list[dict], min_nodes: int = 50) -> dict:
    """Where the radius curve leaves zero (both fits number their windings from the axis, q = 0 at the spiral's
    centre): the inner edge of the first ring (from the axis out) whose median D reaches 0.5 and 1 winding in size,
    the median D of the ring nearest each radius of DEPARTURE_RADII and of the outermost ring, and the windings the
    run gains against the reference per radius band (median D at the band's outer radius minus at its inner)."""
    rows = [c for c in curve if c["n"] >= min_nodes]

    def at(radius: float) -> float:
        return min(rows, key=lambda c: abs((c["r0"] + c["r1"]) / 2 - radius))["median"]

    def first(size: float):
        return next((c["r0"] for c in rows if abs(c["median"]) >= size), None)

    inner, outer = (rows[0]["r0"] + rows[0]["r1"]) / 2, (rows[-1]["r0"] + rows[-1]["r1"]) / 2
    edges = [inner, *[x for x in DEPARTURE_RADII if inner < x < outer], outer]
    return dict(innermost_ring=rows[0], first_ring_half=first(0.5), first_ring_one=first(1.0),
                median_at={str(x): at(x) for x in DEPARTURE_RADII}, median_outermost=rows[-1]["median"],
                gain_by_band={f"{a:.0f}-{b:.0f}": at(b) - at(a) for a, b in zip(edges[:-1], edges[1:], strict=True)})


def per_reference_winding(curve: list[dict], min_nodes: int = 200) -> dict:
    """The run's windings per winding of the reference over bands of the reference's winding number:
    1 + (median D at the band's last winding - at its first) / (its width)."""
    rows = {c["w"]: c["median"] for c in curve if c["n"] >= min_nodes}
    out = {}
    for a, b in WINDING_BANDS:
        have = [w for w in rows if a <= w <= b]
        if len(have) >= 2:
            lo, hi = min(have), max(have)
            out[f"{a}-{b}"] = dict(first=lo, last=hi, ratio=1 + (rows[hi] - rows[lo]) / (hi - lo))
    return out


def self_test(fit: Fit, g: dict, n: int = 2000) -> dict:
    """Round trips through the two functions on grid nodes: surface(winding(p)) = p, and winding of the surface point
    of the whole-number winding next to p is that whole number."""
    rng = np.random.default_rng(0)
    zyx = grid_zyx(g)
    zyx = zyx[rng.choice(len(zyx), size=min(n, len(zyx)), replace=False)]
    sp = fit.spiral(zyx).numpy()
    q, theta = fit.winding(zyx)
    ok = (q > 0) & (q < fit.num_windings - 1)
    back = fit.surface(q[ok], sp[ok, 0], theta[ok])
    whole = np.round(q[ok])
    q2, th2 = fit.winding(fit.surface(whole, sp[ok, 0], theta[ok]))
    err = np.abs(q2.astype(np.float64) - whole)
    return dict(points=int(ok.sum()), max_roundtrip_voxels=float(np.abs(back - zyx[ok]).max()),
                max_whole_winding_error=float(err.max()), share_whole_winding_error_over_1e3=float(np.mean(err > 1e-3)),
                max_angle_error_rad=float(np.abs(wrap_angle(th2.astype(np.float64) - theta[ok])).max()),
                spiral_z_minus_scan_z=quantiles(sp[ok, 0] - zyx[ok, 0]))


# -------------------------------------------------------------------------------------------------------------- main

def run_checkpoint(arg: str, runs: Path | None) -> tuple[Path, str]:
    p = Path(arg)
    if p.suffix == ".ckpt":
        return p, p.parent.name
    if not p.exists():
        p = (runs or author_default("--runs", P / "p332/runs")) / arg
    return p / "checkpoint_fitted.ckpt", p.name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="run folder name under --runs, a run folder or a checkpoint")
    ap.add_argument("--label", help="name of the run in the output (default: its folder)")
    ap.add_argument("--reference", type=Path, required=True, help="reference checkpoint")
    ap.add_argument("--reference-label", default="reference")
    ap.add_argument("--runs", type=Path, help="folder of run folders, for a --run given by name")
    ap.add_argument("--window", type=int, nargs=2, action="append", metavar=("Z0", "Z1"),
                    help="z window of step 4 (repeatable; default the run's z range)")
    ap.add_argument("--grid-window", type=int, nargs=2, metavar=("Z0", "Z1"),
                    help="z window of step 5 (default the run's z range inside the reference's)")
    ap.add_argument("--grid-z-step", type=int, default=25)
    ap.add_argument("--grid-z-offset", type=int, default=12)
    ap.add_argument("--grid-yx-step", type=int, default=4)
    ap.add_argument("--no-grid", action="store_true", help="step 4 only")
    ap.add_argument("--lines", type=Path, help="the team's slice_lines/PHerc0332_vcslices.volpkg.json")
    ap.add_argument("--step", type=int, default=8, help="every Nth point of a line (the team's scorer: 8)")
    ap.add_argument("--anchors-held", type=Path, help="the team's anchors/anchors_held_records.json")
    ap.add_argument("--anchors-train", type=Path, help="the team's anchors/anchors_train_records.json")
    ap.add_argument("--team-work", type=Path, help="the team's unchanged scorer files and D/dataset/umbilicus.json")
    ap.add_argument("--spiral-root", type=Path, help="villa's spiral-fitting at 5a4388f")
    ap.add_argument("--mask-url", default=MASK_URL)
    ap.add_argument("--cache-dir", type=Path, help="the grid and the fits' windings on it, kept for later calls")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "4")))
    a = ap.parse_args()
    for option, default in (("lines", DATA / "slice_lines/PHerc0332_vcslices.volpkg.json"),
                            ("anchors_held", DATA / "anchors/anchors_held_records.json"),
                            ("anchors_train", DATA / "anchors/anchors_train_records.json"),
                            ("team_work", P / "arms4/team"), ("spiral_root", P / "villa/spiral-fitting"),
                            ("cache_dir", P / "team332/cache")):
        if getattr(a, option) is None:
            setattr(a, option, author_default("--" + option.replace("_", "-"), default))
    a.cache_dir.mkdir(parents=True, exist_ok=True)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    team = Team(a.team_work, a.spiral_root, a.threads)
    ckpt, folder = run_checkpoint(a.run, a.runs)
    label = a.label or folder
    run, ref = load_fit(team, ckpt, label), load_fit(team, a.reference, a.reference_label)
    if run.sense != ref.sense:
        raise SystemExit(f"spiral senses differ ({run.sense} / {ref.sense}): winding numbers do not compare")
    out = dict(run=run.info, reference=ref.info, spiral_root=str(a.spiral_root), team_work=str(a.team_work),
               mkl_cbwr=os.environ.get("MKL_CBWR"), threads=a.threads, lines_dir=str(a.lines), step=a.step,
               anchors=dict(held=str(a.anchors_held), held_sha256=sha256(a.anchors_held),
                            train=str(a.anchors_train), train_sha256=sha256(a.anchors_train)))

    # step 4
    lines = team.S.load_lines(str(a.lines), a.step)
    records = {"held": json.loads(a.anchors_held.read_text()), "train": json.loads(a.anchors_train.read_text())}
    windows = a.window or [[run.z_begin, run.z_end]]
    out["windows"] = {}
    for z0, z1 in windows:
        w = {}
        fits = [f for f in (run, ref) if f.z_begin <= z0 and z1 <= f.z_end]
        for fit in fits:
            arrs = {}
            for key, recs in records.items():
                sel = [r for r in recs if z0 <= r["p"][2] < z1]
                arrs[key] = score_anchor_set(fit, sel)
            k, by_k = best_offset(team, list(arrs.values()))
            w[fit.label] = dict(lines=score_lines(fit, lines, z0, z1), anchor_offset=k,
                                anchor_offset_correct={str(x): n for x, n in by_k.items() if abs(x - k) <= 3},
                                anchors={key: dict(records_in_window=len(arr["names"]), **readings(team, arr, k))
                                         for key, arr in arrs.items()})
            s = w[fit.label]
            print(f"[{z0}, {z1}) {fit.label}: lines {s['lines']['lines']} points {s['lines'].get('scored')} "
                  f"f025 {s['lines'].get('f025', float('nan')):.4f} f05 {s['lines'].get('f05', float('nan')):.4f}; "
                  f"anchor offset {k}; held correct {s['anchors']['held']['as_defined']['correct_fraction']} / "
                  f"{s['anchors']['held']['best_offset']['correct_fraction']}", flush=True)
        skipped = [f.label for f in (run, ref) if f not in fits]
        out["windows"][f"{z0}-{z1}"] = dict(fits=w, outside_range=skipped)

    # step 5
    if not a.no_grid:
        gz = a.grid_window or [max(run.z_begin, ref.z_begin), min(run.z_end, ref.z_end)]
        g = make_grid(gz[0], gz[1], a.grid_z_step, a.grid_yx_step, a.grid_z_offset, a.mask_url, a.cache_dir)
        out["dense"] = dense_agreement(run, ref, g, team.umbilicus, a.cache_dir)
        out["self_test"] = {fit.label: self_test(fit, g) for fit in (run, ref)}
        d = out["dense"]
        print(f"dense {g['name']}: {d['nodes']:,} nodes, offset {d['offset']}, within 1/4 {d['all']['within_quarter']:.4f}, "
              f"within 1/2 {d['all']['within_half']:.4f}", flush=True)
    out["wall_seconds"] = round(time.time() - t_start, 1)
    dest = a.out_dir / f"{label}__vs__{a.reference_label}.json"
    dest.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
