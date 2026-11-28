#!/usr/bin/env python3
"""zones_axes.py GEOM_DIR: the long grid axis of every loaded patch and its direction, from the saved quad centres.

Per patch (the in-window valid quads of quads/quads_partKK.npz, centres in fit voxels):
  - the step along each grid axis: median distance between neighbouring quad centres along rows (i) and columns (j);
  - the extent along each axis: number of quad rows (columns) spanned x that step;
  - long axis = the axis of larger extent; its centre line = per index along the long axis the mean of the quad centres
    across the short axis; long_len = path length of that line (voxels), long_dz = its z extent;
  - z_fraction = long_dz / long_len and the fitter's geometric H/V rule for fibre strips
    (spiral_helpers.classify_fiber_hv: 'V' when z_fraction >= 0.8, 'H' when <= 0.2, else untagged; 0.8 is
    config pcl_vertical_fiber_min_z_fraction); the strips carry no VC3D H/V tag in the store (meta.source has none);
  - long_angle_to_z = angle between the centre line's end-to-end vector and the z axis (0 = along z, 90 = level).
Writes GEOM_DIR/patches_axes.npz and patches_axes.csv.gz. Plain numpy.
"""
import csv
import glob
import gzip
import sys

import numpy as np

GEOM = sys.argv[1]
MIN_Z_FRACTION = 0.8
rows = []
for p in sorted(glob.glob(f'{GEOM}/quads/quads_part*.npz')):
    q = np.load(p)
    off, ij_all, zyx_all, uu = q['offsets'], q['ij'].astype(np.int64), q['zyx'].astype(np.float64), q['uuid']
    for k, u in enumerate(uu):
        ij, c = ij_all[off[k]:off[k + 1]], zyx_all[off[k]:off[k + 1]]
        row = {'uuid': str(u)}
        if len(ij) == 0:
            rows.append(row)
            continue
        i0, j0 = ij.min(0)
        hq, wq = ij.max(0) - ij.min(0) + 1
        g = np.full((hq, wq, 3), np.nan)
        g[ij[:, 0] - i0, ij[:, 1] - j0] = c
        di = np.linalg.norm(g[1:] - g[:-1], axis=-1) if hq > 1 else np.full((0,), np.nan)
        dj = np.linalg.norm(g[:, 1:] - g[:, :-1], axis=-1) if wq > 1 else np.full((0,), np.nan)
        si = float(np.nanmedian(di)) if np.isfinite(di).any() else 0.0
        sj = float(np.nanmedian(dj)) if np.isfinite(dj).any() else 0.0
        ext_i, ext_j = hq * si, wq * sj
        long_axis = 'i' if ext_i >= ext_j else 'j'
        line = np.nanmean(g, axis=1 if long_axis == 'i' else 0)  # mean across the short axis
        line = line[np.isfinite(line).all(1)]
        if len(line) >= 2:
            seg = np.linalg.norm(np.diff(line, axis=0), axis=-1)
            long_len = float(seg.sum())
            dz = float(line[:, 0].max() - line[:, 0].min())
            e2e = line[-1] - line[0]
            ang = float(np.degrees(np.arccos(min(1.0, abs(e2e[0]) / max(np.linalg.norm(e2e), 1e-9)))))
            zf = dz / long_len if long_len > 0 else np.nan
            hv = 'V' if zf >= MIN_Z_FRACTION else ('H' if zf <= 1 - MIN_Z_FRACTION else '')
        else:
            long_len, dz, ang, zf, hv = 0.0, 0.0, np.nan, np.nan, ''
        row.update(step_i=si, step_j=sj, extent_i=ext_i, extent_j=ext_j, long_axis=long_axis,
                   long_extent=max(ext_i, ext_j), short_extent=min(ext_i, ext_j), long_len=long_len, long_dz=dz,
                   z_fraction=zf, hv_geom=hv, long_angle_to_z=ang)
        rows.append(row)
    print(p, len(uu), flush=True)
cols = ['uuid', 'step_i', 'step_j', 'extent_i', 'extent_j', 'long_axis', 'long_extent', 'short_extent', 'long_len',
        'long_dz', 'z_fraction', 'hv_geom', 'long_angle_to_z']
out = {}
for c in cols:
    vals = [r.get(c) for r in rows]
    if c in ('uuid', 'long_axis', 'hv_geom'):
        out[c] = np.array(['' if v is None else str(v) for v in vals])
    else:
        out[c] = np.array([np.nan if v is None else float(v) for v in vals])
np.savez_compressed(f'{GEOM}/patches_axes.npz', **out)
with gzip.open(f'{GEOM}/patches_axes.csv.gz', 'wt', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(cols)
    for k in range(len(rows)):
        w.writerow([out[c][k] for c in cols])
print('patches', len(rows), 'hv', {h: int((out['hv_geom'] == h).sum()) for h in ('V', 'H', '')})
