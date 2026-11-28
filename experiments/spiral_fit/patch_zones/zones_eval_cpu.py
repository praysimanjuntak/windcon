#!/usr/bin/env python3
"""zones_eval_cpu.py GEOM_DIR OUT_DIR LABEL=CHECKPOINT [...]: score Spiral checkpoints on every patch, on the CPU,
with villa main's own satisfaction code, from the quad centres zones_geometry.py saved (no object store, no GPU).

Reads: GEOM_DIR/patches_geometry.npz and GEOM_DIR/quads/quads_partKK.npz; each checkpoint_fitted.ckpt;
ZONES_VILLA (villa main's spiral-fitting folder; run with its .venv python), ZONES_INPUTS (the fit's inputs manifest:
umbilicus path and coordinate_scale), ZONES_FIT_LEVEL (default 2), ZONES_PROCS (forked processes, default 32),
ZONES_Z_BEGIN / ZONES_Z_END (default 690 / 8395).
Does: rebuilds the model as fit_spiral.py does (transforms.SpiralAndTransform from the checkpoint's cfg after
checkpoint_migrations.tolerate_checkpoint_config and expand_gap_checkpoint_capacity), then runs
satisfaction_metrics.evaluate_patch_satisfaction_packed (strict profile) unchanged, with a patch atlas built from the
saved quad centres (its native layout is checked against the saved quads before any evaluation), in shards of
patches, one torch thread per process (the transform does not use more).
Writes: OUT_DIR/satisfied_<LABEL>.json in fit_spiral.py's format, and satisfied_<LABEL>.summary.json.
Time here: about 21 minutes per checkpoint for 135,475 patches / 87.5 million quad centres on 30 processes.
Check it makes: the native layout against the saved quads. To trust a route, score a checkpoint whose fit wrote its
own satisfied_fitted.json and compare per patch (here: pooled 0.6087360 against 0.6087366 and 0.7120050 against
0.7120047; total areas identical; under 10 of 135,432 patches differ by more than 1 point of fraction).
"""
import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
import glob
import json
import multiprocessing as mp
import sys
import time
import types

import numpy as np
import torch

torch.set_num_threads(1)
sys.path.insert(0, os.environ['ZONES_VILLA'])
from checkpoint_io import load_checkpoint_cpu  # noqa: E402
from checkpoint_migrations import expand_gap_checkpoint_capacity, tolerate_checkpoint_config  # noqa: E402
from config import Config  # noqa: E402
from satisfaction_metrics import evaluate_patch_satisfaction_packed  # noqa: E402
from spiral_sampling import load_spiral_sampling  # noqa: E402
from transforms import SpiralAndTransform  # noqa: E402
from umbilicus import json_umbilicus_z_to_yx  # noqa: E402

INPUTS = os.environ['ZONES_INPUTS']  # the fit's inputs manifest (umbilicus path, coordinate_scale)
FIT_LEVEL = int(os.environ.get('ZONES_FIT_LEVEL', '2'))
Z0 = float(os.environ.get('ZONES_Z_BEGIN', 690))
Z1 = float(os.environ.get('ZONES_Z_END', 8395))
PROCS = int(os.environ.get('ZONES_PROCS', '32'))
T0 = time.time()


def log(*a):
    print(f'[{time.strftime("%H:%M:%S", time.gmtime())} +{time.time() - T0:7.1f}s]', *a, flush=True)


def build_model(path):
    ck = load_checkpoint_cpu(path)
    ck, notes = tolerate_checkpoint_config(ck)
    cfg = Config().as_dict()
    cfg.update({k: v for k, v in ck['cfg'].items() if k in cfg})
    zb, ze = int(ck['z_begin']), int(ck['z_end'])
    umb = json.load(open(INPUTS))['umbilicus']
    z_to_yx = json_umbilicus_z_to_yx(umb['path'], coordinate_scale=float(umb['coordinate_scale']) / (1 << FIT_LEVEL))
    all_zs = np.arange(zb, ze)
    umbilicus_zyx = torch.from_numpy(np.concatenate([all_zs[:, None], z_to_yx(all_zs)], axis=-1).astype(np.float32))
    r = cfg['model_flow_bounds_radius']
    margin = cfg['model_flow_bounds_z_margin']
    model = SpiralAndTransform(
        flow_integration_steps=cfg['model_num_flow_integration_steps'],
        flow_integration_solver=cfg['model_flow_integration_solver'],
        umbilicus_zyx=umbilicus_zyx,
        flow_min_corner_zyx=torch.tensor([zb - margin, -r, -r], dtype=torch.int64),
        flow_max_corner_zyx=torch.tensor([ze + margin, r, r], dtype=torch.int64),
        config=cfg,
        spiral_outward_sense=ck.get('spiral_outward_sense') or 'CW',
    )
    ck = expand_gap_checkpoint_capacity(ck, cfg['model_gap_expander_capacity_windings'])
    model.load_state_dict(ck['spiral_and_transform'])
    model.eval()
    info = {'checkpoint': path, 'z_begin': zb, 'z_end': ze, 'sense': ck.get('spiral_outward_sense'),
            'tolerate_notes': [str(n) for n in notes][:20], 'completed_iterations': ck.get('completed_iterations'),
            'model_state_sha256': ck.get('model_state_sha256'), 'umbilicus': umb,
            'model_cfg': {k: cfg[k] for k in sorted(cfg) if k.startswith('model_')}}
    return model, info


class QuadCentreAtlas:
    """The two methods evaluate_patch_satisfaction_packed reads of a patch atlas, from saved quad centres."""

    def __init__(self, masks, shapes, centre_by_vertex):
        self.masks, self.shapes = masks, shapes
        self.centre_by_vertex = torch.from_numpy(centre_by_vertex)
        self._native = {}

    def satisfaction_atlas(self, z_begin, z_end):
        key = (float(z_begin), float(z_end))
        if key not in self._native:
            mid = np.float32(0.5 * (z_begin + z_end))
            zs = [np.full(s, mid, dtype=np.float32) for s in self.shapes]
            self._native[key] = load_spiral_sampling().PatchSatisfactionAtlas(self.masks, zs, *key)
        return self._native[key]

    def vertex_zyxs(self, vertex_ids):
        ids = torch.as_tensor(vertex_ids, dtype=torch.int64)
        top_left = ids.min(dim=1).values
        return self.centre_by_vertex[top_left].unsqueeze(1).expand(-1, ids.shape[1], -1)


Q = {}  # the saved quads, filled before the forks


def load_quads(geom):
    g = np.load(f'{geom}/patches_geometry.npz')
    nq_by_uuid = dict(zip(g['uuid'], g['n_quads']))
    uuids, areas, nqs, masks, shapes, ijs, centres = [], [], [], [], [], [], []
    limit = int(os.environ.get('ZONES_MAX_PATCHES', '0'))  # smoke tests only
    for p in sorted(glob.glob(f'{geom}/quads/quads_part*.npz')):
        if limit and len(uuids) >= limit:
            break
        q = np.load(p)
        off, ij_all, zyx_all = q['offsets'], q['ij'].astype(np.int64), q['zyx']
        for k, u in enumerate(q['uuid']):
            if limit and len(uuids) >= limit:
                break
            h, w = (int(x) for x in q['grid_hw'][k])
            ij = ij_all[off[k]:off[k + 1]]
            m = np.zeros((h - 1, w - 1), dtype=bool)
            m[ij[:, 0], ij[:, 1]] = True
            uuids.append(str(u))
            areas.append(float(q['area'][k]))
            nqs.append(int(nq_by_uuid[u]))
            masks.append(m)
            shapes.append((h, w))
            ijs.append(ij)
            centres.append(zyx_all[off[k]:off[k + 1]])
        log(f'read {p}: {len(q["uuid"])} patches')
    counts = np.array([len(x) for x in ijs], dtype=np.int64)
    sizes = np.array([h * w for h, w in shapes], dtype=np.int64)
    voff = np.concatenate([[0], np.cumsum(sizes)])
    cbv = np.zeros((int(voff[-1]), 3), dtype=np.float32)
    widths = np.array([w for _, w in shapes], dtype=np.int64)
    for k in range(len(uuids)):
        cbv[voff[k] + ijs[k][:, 0] * widths[k] + ijs[k][:, 1]] = centres[k]
    cum = np.concatenate([[0], np.cumsum(counts)])
    bounds = np.searchsorted(cum, np.linspace(0, cum[-1], PROCS + 1)[1:-1])
    edges = [0, *sorted(set(int(b) for b in bounds)), len(uuids)]
    Q.update(uuids=uuids, areas=np.array(areas), nqs=np.array(nqs), masks=masks, shapes=shapes, ijs=ijs,
             counts=counts, voff=voff, cbv=cbv, widths=widths, shards=list(zip(edges[:-1], edges[1:])))
    log(f'{len(uuids)} patches, {int(counts.sum())} quad centres, {len(cbv)} grid vertices, {len(Q["shards"])} shards')


MODEL = {}


def eval_shard(k):
    a, b = Q['shards'][k]
    t = time.time()
    v0, v1 = int(Q['voff'][a]), int(Q['voff'][b])
    atlas = QuadCentreAtlas(Q['masks'][a:b], Q['shapes'][a:b], Q['cbv'][v0:v1])
    counts = Q['counts'][a:b]
    layout = atlas.satisfaction_atlas(Z0, Z1).packed_layout()
    offs = np.asarray(layout['patch_offsets'], dtype=np.int64)
    assert np.array_equal(np.diff(offs), counts), f'shard {k}: native layout counts differ from the saved quads'
    qij = np.asarray(layout['quad_ijs'], dtype=np.int64).reshape(-1, 2)
    assert np.array_equal(qij, np.concatenate(Q['ijs'][a:b])), f'shard {k}: native quad order differs'
    corners = np.asarray(layout['corner_vertex_ids'], dtype=np.int64).reshape(-1, 4)
    pidx = np.repeat(np.arange(b - a), counts)
    expect = (Q['voff'][a:b] - v0)[pidx] + qij[:, 0] * Q['widths'][a:b][pidx] + qij[:, 1]
    assert np.array_equal(corners.min(1), expect), f'shard {k}: corner ids are not the grid vertices assumed'
    full = np.asarray(layout['full_valid_counts'], dtype=np.int64)
    total_area = Q['areas'][a:b] * counts / np.maximum(Q['nqs'][a:b], 1)
    patches = [types.SimpleNamespace(area=x) for x in total_area * np.maximum(full, 1) / np.maximum(counts, 1)]
    ev = evaluate_patch_satisfaction_packed(MODEL['transform'], MODEL['dr'], patches, atlas, Z0, Z1,
                                            include_splicing=False)
    prof = ev.profiles['strict']
    return (k, prof.satisfied_areas.numpy().astype(np.float64), prof.total_areas.numpy().astype(np.float64),
            int(counts.sum()), time.time() - t)


def main():
    geom, out = sys.argv[1], sys.argv[2]
    jobs = [arg.split('=', 1) for arg in sys.argv[3:]]
    os.makedirs(out, exist_ok=True)
    native = load_spiral_sampling()
    assert native is not None and hasattr(native, 'PatchSatisfactionAtlas'), 'native spiral sampling missing'
    load_quads(geom)
    for label, ckpt in jobs:
        t = time.time()
        try:
            model, info = build_model(ckpt)
            with torch.no_grad():
                MODEL['transform'] = model.get_slice_to_spiral_transform()
                MODEL['dr'] = model.get_dr_per_winding()
        except Exception as exc:  # noqa: BLE001  (reported, then the next checkpoint)
            log(f'{label}: the checkpoint does not load into main\'s model: {exc!r}')
            json.dump({'label': label, 'checkpoint': ckpt, 'error': repr(exc)},
                      open(f'{out}/satisfied_{label}.summary.json', 'w'), indent=1)
            continue
        log(f'{label}: model built from {ckpt} (dr_per_winding {float(MODEL["dr"]):.6f}); {PROCS} processes')
        sat = np.zeros(len(Q['uuids']))
        tot = np.zeros(len(Q['uuids']))
        n_done = 0
        with mp.get_context('fork').Pool(PROCS) as pool:
            for k, s, a_, nq, secs in pool.imap_unordered(eval_shard, range(len(Q['shards']))):
                a, b = Q['shards'][k]
                sat[a:b], tot[a:b] = s, a_
                n_done += 1
                if n_done in (1, len(Q['shards'])):
                    log(f'{label}: shard {k} ({b - a} patches, {nq} quads) in {secs:.0f}s; {n_done} shards done')
        entries = [{'id': u, 'satisfied_area': float(x), 'total_area': float(y), 'fraction': float(x / y) if y > 0 else 0.0}
                   for u, x, y in zip(Q['uuids'], sat, tot)]
        entries.sort(key=lambda e: e['fraction'])
        json.dump({'patches': entries, 'pcls': []}, open(f'{out}/satisfied_{label}.json', 'w'))
        summary = {'label': label, **info, 'patches': len(entries), 'quad_centres': int(Q['counts'].sum()),
                   'satisfied_area': float(sat.sum()), 'total_area': float(tot.sum()),
                   'satisfied_area_fraction': float(sat.sum() / tot.sum()), 'dr_per_winding': float(MODEL['dr']),
                   'seconds': time.time() - t, 'processes': PROCS, 'z_begin_eval': Z0, 'z_end_eval': Z1}
        json.dump(summary, open(f'{out}/satisfied_{label}.summary.json', 'w'), indent=1, default=str)
        log(f'{label}: pooled {summary["satisfied_area_fraction"]:.6f} over {len(entries)} patches in '
            f'{summary["seconds"]:.0f}s; wrote {out}/satisfied_{label}.json')
        MODEL.clear()
        del model


if __name__ == '__main__':
    main()
