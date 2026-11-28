#!/usr/bin/env python3
"""zones_residuals.py GEOM_DIR OUT_DIR LABEL=CHECKPOINT [...]: the residuals of the satisfaction test of each quad
centre, summarised per patch, for Spiral checkpoints on every patch, on the CPU.

Reads: what zones_eval_cpu.py reads (GEOM_DIR/patches_geometry.npz and quads/quads_partKK.npz of zones_geometry.py,
each checkpoint_fitted.ckpt, ZONES_VILLA, ZONES_INPUTS, ZONES_FIT_LEVEL, ZONES_PROCS, ZONES_Z_BEGIN / ZONES_Z_END);
it imports zones_eval_cpu.py from its own folder for the model, the saved quads and the shards.
Does: the evaluation of zones_eval_cpu.py with the core of villa main's
satisfaction_metrics._evaluate_patch_satisfaction_packed restated (same calls in the same order) so that it keeps, per
quad centre with a target winding, w = the signed spiral-space residual to the snapped target winding in windings
(outward positive) and v = the test's scan-space distance in voxels with the sign of w, and the strict test itself
(|w| <= 0.45, |v| <= 6).
Writes: OUT_DIR/resid_<LABEL>.npz, per patch: quads, quads with a target, median and MAD of w and of v, 5/16/84/95th
percentiles of v, satisfied quads, quads failing only the 6-voxel distance, quads failing the 0.45-winding test, and
quads that pass with the patch's own median taken out (|w - median w| <= 0.45 and |v - median v| <= 6; the distance
to that level approximated by v - median v); OUT_DIR/satisfied_<LABEL>.json in fit_spiral.py's format.
Time here: 1,050 to 1,520 s per checkpoint for 135,475 patches / 87.5 million quad centres on 29 processes.
Check it makes: the native layout against the saved quads (as zones_eval_cpu.py). Its satisfied_<LABEL>.json must
equal zones_eval_cpu.py's for the same checkpoint patch for patch (it did here, on 400 patches and on whole runs).
"""
import os
import sys
import time
import types

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import zones_eval_cpu as E  # noqa: E402  (the sibling script: model, saved quads, shards)
from sample_spiral import get_theta_and_radii  # noqa: E402
from satisfaction_metrics import _patch_aligned_chunks, metrics_config  # noqa: E402

TOL_W = metrics_config['satisfaction_radius_tolerance']
TOL_V = metrics_config['satisfaction_distance_tolerance']


@torch.inference_mode()
def residuals(transform, dr_per_winding, atlas, z_begin, z_end):
    dr = dr_per_winding.detach()
    native_atlas = atlas.satisfaction_atlas(z_begin, z_end)
    layout = native_atlas.packed_layout()
    offsets_np = np.asarray(layout['patch_offsets'], dtype=np.int64)
    corners = torch.from_numpy(np.asarray(layout['corner_vertex_ids'], dtype=np.int64))
    count = int(offsets_np[-1]) if len(offsets_np) else 0
    center_scroll = torch.empty((count, 3), dtype=torch.float32)
    center_spiral = torch.empty_like(center_scroll)
    for begin, end in _patch_aligned_chunks(offsets_np):
        centers = atlas.vertex_zyxs(corners[begin:end]).mean(dim=1)
        center_scroll[begin:end] = centers
        center_spiral[begin:end] = transform(centers)
    theta, radius, shifted = get_theta_and_radii(center_spiral[..., 1:], dr)
    unwrap = native_atlas.unwrap_targets(np.ascontiguousarray(theta.float().cpu().numpy()),
                                         np.ascontiguousarray(shifted.float().cpu().numpy()), float(dr.cpu().item()))
    target_raw = torch.from_numpy(np.asarray(unwrap['target_raw_shifted'], dtype=np.float32))
    target_winding = torch.from_numpy(np.asarray(unwrap['target_winding_indices'], dtype=np.int64))
    target_set = target_winding >= 0
    safe_target_raw = torch.where(target_set, target_raw, shifted)
    scan_residual = torch.empty(count, dtype=torch.float32)
    for begin, end in _patch_aligned_chunks(offsets_np):
        theta_batch = theta[begin:end]
        target_radius = safe_target_raw[begin:end] + theta_batch / (2 * np.pi) * dr
        target_spiral = torch.stack([center_spiral[begin:end, 0], torch.sin(theta_batch) * target_radius,
                                     torch.cos(theta_batch) * target_radius], dim=-1)
        target_scroll = transform.inv(target_spiral)
        scan_residual[begin:end] = torch.linalg.norm(target_scroll - center_scroll[begin:end], dim=-1)
    signed = shifted - safe_target_raw
    satisfied = target_set & (signed.abs() <= dr * TOL_W) & (scan_residual <= TOL_V)
    w = (signed / dr).numpy().astype(np.float64)
    v = (np.sign(w) * scan_residual.numpy()).astype(np.float64)
    return offsets_np, target_set.numpy(), w, v, satisfied.numpy()


STAT_KEYS = ('n', 'n_target', 'med_w', 'mad_w', 'med_v', 'mad_v', 'p05_v', 'p16_v', 'p84_v', 'p95_v', 'sat',
             'fail_scan_only', 'fail_winding', 'offset_sat')


def shard(k):
    a, b = E.Q['shards'][k]
    t = time.time()
    v0, v1 = int(E.Q['voff'][a]), int(E.Q['voff'][b])
    atlas = E.QuadCentreAtlas(E.Q['masks'][a:b], E.Q['shapes'][a:b], E.Q['cbv'][v0:v1])
    offs, tset, w, v, sat = residuals(E.MODEL['transform'], E.MODEL['dr'], atlas, E.Z0, E.Z1)
    counts = E.Q['counts'][a:b]
    assert np.array_equal(np.diff(offs), counts), f'shard {k}: layout counts differ from the saved quads'
    out = {key: np.full(b - a, np.nan) for key in STAT_KEYS}
    for p in range(b - a):
        s, e = offs[p], offs[p + 1]
        m = tset[s:e]
        ww, vv = w[s:e][m], v[s:e][m]
        out['n'][p], out['n_target'][p], out['sat'][p] = e - s, m.sum(), sat[s:e].sum()
        if len(ww) == 0:
            out['offset_sat'][p] = out['fail_scan_only'][p] = out['fail_winding'][p] = 0
            continue
        mw, mv = np.median(ww), np.median(vv)
        out['med_w'][p], out['med_v'][p] = mw, mv
        out['mad_w'][p], out['mad_v'][p] = np.median(np.abs(ww - mw)), np.median(np.abs(vv - mv))
        out['p05_v'][p], out['p16_v'][p], out['p84_v'][p], out['p95_v'][p] = np.percentile(vv, [5, 16, 84, 95])
        out['fail_winding'][p] = (np.abs(ww) > TOL_W).sum()
        out['fail_scan_only'][p] = ((np.abs(ww) <= TOL_W) & (np.abs(vv) > TOL_V)).sum()
        out['offset_sat'][p] = ((np.abs(ww - mw) <= TOL_W) & (np.abs(vv - mv) <= TOL_V)).sum()
    total_area = E.Q['areas'][a:b] * counts / np.maximum(E.Q['nqs'][a:b], 1)
    sat_area = total_area * out['sat'] / np.maximum(counts, 1)
    return k, out, sat_area, total_area, time.time() - t


def main():
    geom, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    E.load_quads(geom)
    for label, ckpt in (arg.split('=', 1) for arg in sys.argv[3:]):
        t = time.time()
        model, info = E.build_model(ckpt)
        with torch.no_grad():
            E.MODEL['transform'] = model.get_slice_to_spiral_transform()
            E.MODEL['dr'] = model.get_dr_per_winding()
        E.log(f'{label}: model built from {ckpt} (dr_per_winding {float(E.MODEL["dr"]):.6f}); {E.PROCS} processes')
        n = len(E.Q['uuids'])
        stats = {key: np.full(n, np.nan) for key in STAT_KEYS}
        sat_area, tot_area = np.zeros(n), np.zeros(n)
        with mp.get_context('fork').Pool(E.PROCS) as pool:
            for k, out, sa, ta, secs in pool.imap_unordered(shard, range(len(E.Q['shards']))):
                a, b = E.Q['shards'][k]
                for key in STAT_KEYS:
                    stats[key][a:b] = out[key]
                sat_area[a:b], tot_area[a:b] = sa, ta
        np.savez_compressed(f'{outdir}/resid_{label}.npz', uuid=np.array(E.Q['uuids']), sat_area=sat_area,
                            total_area=tot_area, dr_per_winding=float(E.MODEL['dr']), **stats)
        entries = [{'id': u, 'satisfied_area': float(x), 'total_area': float(y), 'fraction': float(x / y) if y > 0 else 0.0}
                   for u, x, y in zip(E.Q['uuids'], sat_area, tot_area)]
        entries.sort(key=lambda e: e['fraction'])
        json.dump({'patches': entries, 'pcls': []}, open(f'{outdir}/satisfied_{label}.json', 'w'))
        summary = {'label': label, **info, 'patches': n, 'satisfied_area_fraction': float(sat_area.sum() / tot_area.sum()),
                   'dr_per_winding': float(E.MODEL['dr']), 'seconds': time.time() - t, 'processes': E.PROCS}
        json.dump(summary, open(f'{outdir}/satisfied_{label}.summary.json', 'w'), indent=1, default=str)
        E.log(f'{label}: pooled {summary["satisfied_area_fraction"]:.6f}; residuals in {outdir}/resid_{label}.npz '
              f'({summary["seconds"]:.0f}s)')
        E.MODEL.clear()
        del model


if __name__ == '__main__':
    main()
