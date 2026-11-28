#!/usr/bin/env python3
"""zones_geometry.py OUT_DIR: the geometry of every patch a Spiral fit loads from a vc_object_store, read the fitter's way.

Reads (environment): ZONES_VILLA (villa's spiral-fitting folder, villa main f29334cd8; run with its .venv python),
ZONES_STORE (the store file, opened read_only=True), ZONES_OVERRIDES (a fit configuration override JSON holding
object_store_input_position, z_begin, z_end, fit_volume_level), ZONES_INPUTS (the fit's inputs manifest with the
umbilicus path and coordinate_scale), optional ZONES_HOLDOUT_UUIDS (JSON {"patches": {name: uuid}}: those patches'
full vertex grids are kept), ZONES_WORKERS (default 32). CPU only.
Does: resolves the surfaces at the configuration's store position with object_store_inputs.resolve_selection and
read_snapshot (surfaces only), then per surface the body of object_store_inputs.materialize_patches (_surface_zyxs,
tifxyz.Patch, patch_intersects_z_roi, prepare_patch_for_fit with patch_erode_patches 1), in forked workers.
Writes to OUT_DIR: patches_geometry.csv / .npz (one row per selected surface: status loaded or why not; grid, valid
quads, the area the satisfaction pass counts, z / radius about the umbilicus / angle / bounding box of the valid
vertices in fit voxels), quads/quads_partKK.npz + quads_index.csv (the quad centres the satisfaction pass evaluates:
valid quads touching [z_begin, z_end), mean of four corners, float32 zyx, grid row/col), held_vertices.npz,
selection.json (counts, frames, timings).
Time here (PHerc0332, 135,491 surfaces, 256-core machine, 32 workers): 550 s to resolve the selection at the position
(it reads every object record of that commit, tracks included), 93 s for the snapshot, 28 s to read all surfaces.
Check it makes: none on its own; compare the counts in selection.json with the fit log ("surfaces: N selected",
"patches N, patches dropped by erosion N, patches without valid quads N") and the quad count with the fit's
"patch satisfaction: N patches, M quad centers" (after leaving out the patches its non_liftable_patches.txt lists).
"""
import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('OMP_NUM_THREADS', '1')
import csv
import json
import multiprocessing as mp
import re
import sys
import time
from collections import Counter

import numpy as np
import torch

torch.set_num_threads(1)
sys.path.insert(0, os.environ['ZONES_VILLA'])
import object_store_inputs as osi  # noqa: E402
from spiral_helpers import patch_intersects_z_roi, prepare_patch_for_fit  # noqa: E402
from tifxyz import Patch  # noqa: E402
from umbilicus import json_umbilicus_z_to_yx  # noqa: E402
from vc_object_store import ObjectStore  # noqa: E402

STORE = os.environ['ZONES_STORE']
OVERRIDES = os.environ['ZONES_OVERRIDES']
INPUTS = os.environ['ZONES_INPUTS']
HOLDOUT_UUIDS = os.environ.get('ZONES_HOLDOUT_UUIDS', '')
ERODE_DEFAULT = 1  # config.py default of patch_erode_patches (not overridden by the arm)
FIT_LEVEL = 2
WORKERS = int(os.environ.get('ZONES_WORKERS', '32'))
TASK = 500
PART = 20000

OUT = sys.argv[1]
T0 = time.time()


def log(*a):
    print(f'[{time.strftime("%H:%M:%S", time.gmtime())} +{time.time() - T0:7.1f}s]', *a, flush=True)


ov = json.load(open(OVERRIDES))
Z0, Z1 = float(ov['z_begin']), float(ov['z_end'])
POS = ov['object_store_input_position']
assert ov['fit_volume_level'] == FIT_LEVEL and not ov['object_store_patch_exclude_uuids']
inputs = json.load(open(INPUTS))
umb = inputs['umbilicus']
# fit_session.scroll_at_fit_level: umbilicus_coordinate_scale / 2^level
UMB_SCALE = float(umb['coordinate_scale']) / (1 << FIT_LEVEL)
Z_TO_YX = json_umbilicus_z_to_yx(umb['path'], coordinate_scale=UMB_SCALE)
HELD = {u: n for n, u in json.load(open(HOLDOUT_UUIDS))['patches'].items()} if HOLDOUT_UUIDS else {}


def family(name):
    out = []
    for tok in (name or '').split('-'):
        if tok.isdigit():
            break
        m = re.fullmatch(r'([A-Za-z]+)(\d+)', tok)
        if m:
            out.append(m.group(1))
            break
        out.append(tok)
    return '-'.join(out) if out else ''


def circ_stats(theta):
    """(circular mean deg, median of the offsets about it + mean deg, span of the offsets deg)"""
    c, s = np.cos(theta).mean(), np.sin(theta).mean()
    mean = np.arctan2(s, c)
    off = np.angle(np.exp(1j * (theta - mean)))
    return (float(np.degrees(mean)), float(np.degrees(np.angle(np.exp(1j * (mean + np.median(off)))))),
            float(np.degrees(off.max() - off.min())))


def radial(zyx):
    yx = Z_TO_YX(zyx[:, 0].astype(np.float64))
    dy = zyx[:, 1] - yx[:, 0]
    dx = zyx[:, 2] - yx[:, 1]
    return np.hypot(dy, dx), np.arctan2(dy, dx)


SURFACES = []  # filled in main before the fork
STORE_W = None


def init_worker():
    global STORE_W
    torch.set_num_threads(1)
    STORE_W = ObjectStore.open(STORE, read_only=True)


def one(obj):
    rec = obj.record
    src = (obj.meta.get('source') or {}) if isinstance(obj.meta, dict) else {}
    row = {'uuid': obj.uuid, 'name': obj.name, 'family': family(obj.name),
           'held_out': obj.uuid in HELD, 'src_holdout': src.get('holdout'),
           'tags': '|'.join(obj.tags or []), 'approval_state': rec.get('approval_state'),
           'version': obj.version, 'geometry_revision': obj.geometry_revision,
           'storage_dir': os.path.dirname(rec.get('storage_ref') or ''),
           'src_keys': ','.join(sorted(src)), 'grid_stride': src.get('grid_stride'),
           'loss_weight_scale': src.get('loss_weight_scale'),
           'erode_cells': src.get('spiral_patch_erode_cells'),
           'source_strip': os.path.basename(src.get('source_strip') or '') or None,
           'to_fit': obj.frame.to_fit, 'scale_factor': obj.frame.scale_factor}
    zyxs, invalid, scale = osi._surface_zyxs(STORE_W, obj, 'patch')
    row.update(grid_h=int(zyxs.shape[0]), grid_w=int(zyxs.shape[1]), grid_scale_i=float(scale[0]),
               grid_scale_j=float(scale[1]), n_vert_stored=int((~invalid).sum()))
    vq = (~invalid[:-1, :-1] & ~invalid[1:, :-1] & ~invalid[:-1, 1:] & ~invalid[1:, 1:])
    row['n_quads_stored'] = int(vq.sum())
    if not vq.any():
        row['status'] = 'no valid quads'
        return row, None, None
    patch = Patch(torch.from_numpy(zyxs), torch.tensor(scale), None, None, obj.uuid, src.get('spiral_patch_erode_cells'))
    patch.name = obj.name
    row['area_stored'] = float(patch.area)
    if not patch_intersects_z_roi(patch, Z0, Z1):
        row['status'] = 'outside z ROI'
        return row, None, None
    reason = prepare_patch_for_fit(patch, Z0, Z1, ERODE_DEFAULT)
    if reason is not None:
        row['status'] = f'dropped by {reason}'
        return row, None, None
    row['status'] = 'loaded'
    z = patch.zyxs.numpy()
    vmask = patch.valid_vertex_mask.numpy()
    qmask = patch.valid_quad_mask.numpy()
    area = float(patch.area)
    nq = int(qmask.sum())
    c00, c10, c01, c11 = z[:-1, :-1], z[1:, :-1], z[:-1, 1:], z[1:, 1:]
    qz = np.stack([c00[..., 0], c10[..., 0], c01[..., 0], c11[..., 0]])
    roi = qmask & (qz.max(0) >= Z0) & (qz.min(0) < Z1)
    ii, jj = np.nonzero(roi)
    centres = ((c00[ii, jj] + c10[ii, jj] + c01[ii, jj] + c11[ii, jj]) / 4).astype(np.float32)
    nroi = int(roi.sum())
    row.update(n_vert=int(vmask.sum()), n_quads=nq, area=area, n_roi_quads=nroi,
               total_area_fitter=area * nroi / max(nq, 1))
    v = z[vmask].astype(np.float64)
    r, th = radial(v)
    am, amed, aspan = circ_stats(th)
    row.update(z_min=float(v[:, 0].min()), z_med=float(np.median(v[:, 0])), z_max=float(v[:, 0].max()),
               y_min=float(v[:, 1].min()), y_max=float(v[:, 1].max()),
               x_min=float(v[:, 2].min()), x_max=float(v[:, 2].max()),
               r_min=float(r.min()), r_med=float(np.median(r)), r_max=float(r.max()),
               ang_mean_deg=am, ang_med_deg=amed, ang_span_deg=aspan)
    if nroi:
        rq, _ = radial(centres.astype(np.float64))
        row.update(qc_z_min=float(centres[:, 0].min()), qc_z_med=float(np.median(centres[:, 0])),
                   qc_z_max=float(centres[:, 0].max()), qc_r_min=float(rq.min()), qc_r_med=float(np.median(rq)),
                   qc_r_max=float(rq.max()))
    grid = None
    if obj.uuid in HELD:
        grid = z.astype(np.float32).copy()
        grid[~vmask] = np.nan
    return row, (centres, np.stack([ii, jj], 1)), grid


def task(bounds):
    lo, hi = bounds
    rows, qcs, grids, errors = [], [], {}, []
    for k in range(lo, hi):
        obj = SURFACES[k]
        try:
            row, qc, grid = one(obj)
        except Exception as exc:  # noqa: BLE001  (reported, never silently dropped)
            errors.append((obj.uuid, repr(exc)))
            row, qc, grid = {'uuid': obj.uuid, 'name': obj.name, 'status': f'error {exc!r}'}, None, None
        row['index'] = k
        rows.append(row)
        qcs.append(qc)
        if grid is not None:
            grids[obj.uuid] = grid
    return lo, hi, rows, qcs, grids, errors


def main():
    global SURFACES
    os.makedirs(f'{OUT}/quads', exist_ok=True)
    store = ObjectStore.open(STORE, read_only=True)
    status = store.status()
    log('store status', {k: status[k] for k in ('store', 'generation', 'commit_sequence')})
    position = osi.InputPosition(POS['store'], POS['generation'], int(POS['commit_sequence']))
    request = osi.InputRequest(
        selectors={'surface': osi.Selector(), 'point_collection': osi._NONE, 'fiber': osi._NONE, 'track': osi._NONE},
        fit_volume_uuid=None, approved_links_only=False, pins=osi.InputPins(position), outer_shell='off',
        fit_volume_level=FIT_LEVEL)
    selected = osi.resolve_selection(store, request)
    log('selection resolved:', {k: len(selected[k]) for k in osi.KINDS}, 'position', position.describe())
    snapshot = osi.read_snapshot(store, request, selected)
    SURFACES = sorted(snapshot.objects_of('surface'), key=lambda o: o.uuid)
    n = len(SURFACES)
    log(f'snapshot: {n} surfaces, volume {snapshot.volume_uuid} ({snapshot.volume_source}), notes {snapshot.notes}')
    frames = Counter((o.frame.scale_factor, o.frame.to_fit) for o in SURFACES)
    log('frames (scale_factor, to_fit):', dict(frames))
    store.close()
    bounds = [(lo, min(lo + TASK, n)) for lo in range(0, n, TASK)]
    rows = [None] * n
    qcs = [None] * n
    grids, errors = {}, []
    statuses = Counter()
    done = 0
    next_report = 2000
    next_part = 0
    index_rows = []
    gofs = 0
    t_read = time.time()

    def flush_part(k):
        nonlocal gofs
        lo, hi = k * PART, min((k + 1) * PART, n)
        keep = [i for i in range(lo, hi) if rows[i].get('status') == 'loaded']
        counts = np.array([len(qcs[i][0]) for i in keep], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        zyx = np.concatenate([qcs[i][0] for i in keep]).astype(np.float32) if keep else np.zeros((0, 3), np.float32)
        ij = np.concatenate([qcs[i][1] for i in keep]) if keep else np.zeros((0, 2), np.int64)
        assert ij.size == 0 or (ij.max() < 32767 and ij.min() >= 0)
        ij = ij.astype(np.int16)
        uu = np.array([rows[i]['uuid'] for i in keep])
        nm = np.array([rows[i]['name'] for i in keep])
        gh = np.array([[rows[i]['grid_h'], rows[i]['grid_w']] for i in keep], dtype=np.int32)
        ar = np.array([rows[i]['area'] for i in keep], dtype=np.float64)
        path = f'{OUT}/quads/quads_part{k:02d}.npz'
        np.savez(path + '.tmp.npz', zyx=zyx, ij=ij, offsets=offsets, uuid=uu, name=nm, grid_hw=gh, area=ar,
                 z_begin=np.float64(Z0), z_end=np.float64(Z1))
        os.replace(path + '.tmp.npz', path)
        for m, i in enumerate(keep):
            index_rows.append({'uuid': rows[i]['uuid'], 'name': rows[i]['name'], 'part': k,
                               'start': int(offsets[m]), 'end': int(offsets[m + 1]),
                               'global_start': gofs + int(offsets[m]), 'global_end': gofs + int(offsets[m + 1]),
                               'grid_h': rows[i]['grid_h'], 'grid_w': rows[i]['grid_w'], 'area': rows[i]['area']})
        gofs += int(offsets[-1])
        for i in keep:
            qcs[i] = None
        log(f'wrote {path}: {len(keep)} patches, {int(offsets[-1])} quad centres, {os.path.getsize(path) / 1e6:.1f} MB')

    ctx = mp.get_context('fork')
    with ctx.Pool(WORKERS, initializer=init_worker) as pool:
        for lo, hi, r, q, g, e in pool.imap(task, bounds):
            for k, (row, qc) in enumerate(zip(r, q)):
                rows[lo + k] = row
                qcs[lo + k] = qc
                statuses[row['status'] if not row['status'].startswith('error') else 'error'] += 1
            grids.update(g)
            errors.extend(e)
            done = hi
            if done >= next_report or done == n:
                el = time.time() - t_read
                log(f'{done}/{n} surfaces read in {el:.0f}s ({done / el:.0f}/s); statuses {dict(statuses)}')
                next_report += 10000 if next_report >= 10000 else 8000
            while next_part * PART < n and done >= min((next_part + 1) * PART, n):
                flush_part(next_part)
                next_part += 1
    log('errors:', len(errors), errors[:5])
    # per-patch table
    cols = []
    for row in rows:
        for c in row:
            if c not in cols:
                cols.append(c)
    with open(f'{OUT}/patches_geometry.csv.tmp', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow(row)
    os.replace(f'{OUT}/patches_geometry.csv.tmp', f'{OUT}/patches_geometry.csv')
    arrays = {}
    for c in cols:
        vals = [row.get(c) for row in rows]
        if all(isinstance(x, (int, float, bool, np.integer, np.floating)) or x is None for x in vals) and \
                any(x is not None for x in vals) and not all(isinstance(x, bool) or x is None for x in vals):
            arrays[c] = np.array([np.nan if x is None else float(x) for x in vals])
        else:
            arrays[c] = np.array(['' if x is None else str(x) for x in vals])
    np.savez(f'{OUT}/patches_geometry.npz', **arrays)
    with open(f'{OUT}/quads/quads_index.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(index_rows[0]))
        w.writeheader()
        w.writerows(index_rows)
    held_names = np.array([HELD[u] for u in sorted(grids)])
    np.savez(f'{OUT}/held_vertices.npz', uuids=np.array(sorted(grids)), names=held_names,
             **{f'grid_{u}': grids[u] for u in sorted(grids)})
    loaded = [r for r in rows if r.get('status') == 'loaded']
    summary = {
        'store': STORE, 'position': POS, 'store_status': {k: status[k] for k in ('store', 'generation', 'commit_sequence')},
        'z_begin': Z0, 'z_end': Z1, 'fit_volume_level': FIT_LEVEL, 'erode_default': ERODE_DEFAULT,
        'umbilicus': umb, 'umbilicus_scale_in_fit_voxels': UMB_SCALE,
        'surfaces_selected': n, 'statuses': dict(statuses), 'errors': errors,
        'frames': {str(k): v for k, v in frames.items()},
        'loaded': len(loaded), 'quad_centres_loaded': gofs,
        'held_grids': len(grids), 'held_uuids': len(HELD),
        'families': dict(Counter(r.get('family') for r in rows)),
        'families_loaded': dict(Counter(r.get('family') for r in loaded)),
        'src_holdout': dict(Counter(str(r.get('src_holdout')) for r in rows)),
        'storage_dirs': dict(Counter(r.get('storage_dir') for r in rows)),
        'src_keys': dict(Counter(r.get('src_keys') for r in rows)),
        'tags': dict(Counter(r.get('tags') for r in rows)),
        'seconds': time.time() - T0,
    }
    json.dump(summary, open(f'{OUT}/selection.json', 'w'), indent=1, default=str)
    log('done', json.dumps({k: summary[k] for k in ('surfaces_selected', 'statuses', 'loaded', 'quad_centres_loaded',
                                                      'held_grids')}))


def test(uuids):
    """Run one() in-process on a few current records (no selection at the position): a smoke test of the reader."""
    global STORE_W
    STORE_W = ObjectStore.open(STORE, read_only=True)
    for u in uuids:
        t = time.time()
        revision = STORE_W.current_object_revision(u)
        meta = revision['record']['meta']
        frame = osi.object_frame(meta, meta['coordinates']['volume_uuid'], 1 << FIT_LEVEL)
        obj = osi.StoredObject(revision, frame)
        row, qc, grid = one(obj)
        log(json.dumps(row, default=str))
        log('quad centres', None if qc is None else (qc[0].shape, qc[0][:2].tolist(), qc[1][:2].tolist()),
            'grid', None if grid is None else (grid.shape, int(np.isnan(grid[..., 0]).sum())), f'{time.time() - t:.3f}s')


if __name__ == '__main__':
    if sys.argv[2:3] == ['--test']:
        test(sys.argv[3:])
    else:
        main()
