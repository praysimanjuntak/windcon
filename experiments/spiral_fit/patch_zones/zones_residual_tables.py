#!/usr/bin/env python3
"""zones_residual_tables.py JOINED_NPZ RESID_DIR OUT_DIR [LABEL=description ...]: the residual table (t6) from the
per-patch residuals of zones_residuals.py.

Reads: JOINED_NPZ (patches_joined.npz of zones_join.py, with the fits joined under the names ours_Va, team_s1 and
team_s2 and the long-axis columns of zones_axes.py) and every RESID_DIR/resid_<LABEL>.npz. Optional LABEL=description
arguments name the fits in the table (else the label is the name).
Does: patches = loaded and present in ours_Va, team_s1 and team_s2; sets = vertical strips and horizontal strips by
the fitter's geometric H/V rule on each strip's long-axis centre line (column hv_geom) and the bands (family
band-seed, held out or not). Per fit: the distribution over the set's patches of the per-patch median signed residual
(windings, voxels) and of its spread (MAD); the share of patches more than 6 voxels off as a whole; the area-weighted
satisfied share as tested and with each patch's own median taken out; the area failing only the 6-voxel distance or
the 0.45-winding test; and where vertical and horizontal strips share a cell (ring of 100 voxels, 500 slices, 45
degrees) the difference of their median residuals.
Writes: OUT_DIR/tables/t6_residuals.json and .md. Time here: about 5 s per fit.
Check it makes: none beyond its inputs; its satisfied shares as tested equal the tables of zones_tables.py for the
same fit and set.
"""
import glob
import json
import os
import sys

import numpy as np

JOINED, RESID, OUT = sys.argv[1:4]
NAMES = dict(arg.split('=', 1) for arg in sys.argv[4:])  # LABEL=description (optional)
T = os.path.join(OUT, 'tables')
os.makedirs(T, exist_ok=True)
d = np.load(JOINED)
cols = {k: d[k] for k in ('uuid', 'family', 'status', 'hv_geom', 'r_med', 'z_med', 'ang_med_deg', 'total_area_fitter',
                          'sat_ours_Va', 'sat_team_s1', 'sat_team_s2')}
base = (cols['status'] == 'loaded') & np.isfinite(cols['sat_ours_Va']) & np.isfinite(cols['sat_team_s1']) \
    & np.isfinite(cols['sat_team_s2'])
fam = cols['family'].astype(str)
strip = np.char.startswith(fam, 'strip')
hv = cols['hv_geom'].astype(str)
SETS = {'V strips': base & strip & (hv == 'V'), 'H strips': base & strip & (hv == 'H'),
        'bands (held out or not)': base & (fam == 'band-seed')}
pos = {u: i for i, u in enumerate(cols['uuid'])}
P = [5, 25, 50, 75, 95]
result, md = {}, ''
for path in sorted(glob.glob(f'{RESID}/resid_*.npz')):
    label = os.path.basename(path)[len('resid_'):-len('.npz')]
    r = np.load(path)
    idx = np.array([pos[u] for u in r['uuid']])
    stat = {k: np.full(len(cols['uuid']), np.nan) for k in r.files if k not in ('uuid', 'dr_per_winding')}
    for k in stat:
        stat[k][idx] = r[k]
    res = {'dr_per_winding': float(r['dr_per_winding']), 'sets': {}}
    for s, m in SETS.items():
        m = m & np.isfinite(stat['med_v'])
        tot, n = stat['total_area'][m], stat['n'][m]
        unit = tot / np.maximum(n, 1)  # area per evaluated quad of each patch
        half_1684 = (stat['p84_v'] - stat['p16_v']) / 2
        res['sets'][s] = {
            'patches': int(m.sum()), 'area': float(tot.sum()),
            'med_w_percentiles': np.percentile(stat['med_w'][m], P).tolist(),
            'med_v_percentiles': np.percentile(stat['med_v'][m], P).tolist(),
            'mad_v_percentiles': np.percentile(stat['mad_v'][m], P).tolist(),
            'half_p16_p84_v_percentiles': np.percentile(half_1684[m], P).tolist(),
            'share_patches_abs_med_v_over_6': float((np.abs(stat['med_v'][m]) > 6).mean()),
            'share_area_abs_med_v_over_6': float(tot[np.abs(stat['med_v'][m]) > 6].sum() / tot.sum()),
            'satisfied_strict': float((unit * stat['sat'][m]).sum() / tot.sum()),
            'satisfied_offset_removed': float((unit * stat['offset_sat'][m]).sum() / tot.sum()),
            'area_failing_only_6_voxels': float((unit * stat['fail_scan_only'][m]).sum() / tot.sum()),
            'area_failing_0.45_winding': float((unit * stat['fail_winding'][m]).sum() / tot.sum()),
        }
    # 3. V - H in shared cells
    cell = (np.floor(cols['r_med'] / 100).astype(np.int64) * 100000
            + np.floor(cols['z_med'] / 500).astype(np.int64) * 100
            + np.floor((cols['ang_med_deg'] + 180) / 45).astype(np.int64))
    Vm, Hm = SETS['V strips'] & np.isfinite(stat['med_v']), SETS['H strips'] & np.isfinite(stat['med_v'])
    diffs_v, diffs_w, sizes = [], [], []
    for c in np.intersect1d(np.unique(cell[Vm]), np.unique(cell[Hm])):
        a, b = Vm & (cell == c), Hm & (cell == c)
        if a.sum() >= 5 and b.sum() >= 5:
            diffs_v.append(np.median(stat['med_v'][a]) - np.median(stat['med_v'][b]))
            diffs_w.append(np.median(stat['med_w'][a]) - np.median(stat['med_w'][b]))
            sizes.append(int(a.sum() + b.sum()))
    diffs_v, diffs_w, sizes = np.array(diffs_v), np.array(diffs_w), np.array(sizes)
    res['v_minus_h'] = {
        'cells': int(len(diffs_v)), 'strips_in_cells': int(sizes.sum()),
        'voxels_percentiles': np.percentile(diffs_v, P).tolist() if len(diffs_v) else None,
        'windings_percentiles': np.percentile(diffs_w, P).tolist() if len(diffs_w) else None,
        'share_cells_positive': float((diffs_v > 0).mean()) if len(diffs_v) else None,
        'strip_weighted_mean_voxels': float((diffs_v * sizes).sum() / sizes.sum()) if len(diffs_v) else None,
    }
    result[label] = res
    f = lambda xs, nd=2: ' / '.join(f'{x:+.{nd}f}' for x in xs)  # noqa: E731
    md += f'**{NAMES[label]} ({label})**' if label in NAMES else f'**{label}**'
    md += f' (dr_per_winding {res["dr_per_winding"]:.3f} voxels per winding)\n\n'
    md += ('| set | patches | median residual, windings (p5 / p25 / p50 / p75 / p95) | median residual, voxels '
           '(p5 / p25 / p50 / p75 / p95) | spread MAD, voxels (p25 / p50 / p75) | patches with abs(median) over 6 '
           'voxels % | satisfied % | satisfied, own median removed % | area failing only the 6 voxels % | area '
           'failing 0.45 winding % |\n|---|---|---|---|---|---|---|---|---|---|\n')
    for s, x in res['sets'].items():
        md += (f'| {s} | {x["patches"]} | {f(x["med_w_percentiles"], 3)} | {f(x["med_v_percentiles"], 1)} | '
               f'{" / ".join(f"{y:.1f}" for y in x["mad_v_percentiles"][1:4])} | '
               f'{100 * x["share_patches_abs_med_v_over_6"]:.1f} | {100 * x["satisfied_strict"]:.1f} | '
               f'{100 * x["satisfied_offset_removed"]:.1f} | {100 * x["area_failing_only_6_voxels"]:.1f} | '
               f'{100 * x["area_failing_0.45_winding"]:.1f} |\n')
    vh = res['v_minus_h']
    if vh['cells']:
        md += (f'\nV minus H in shared cells: {vh["cells"]} cells ({vh["strips_in_cells"]} strips); per-cell '
               f'difference of the median residual, voxels p5 / p25 / p50 / p75 / p95 = {f(vh["voxels_percentiles"], 2)}; '
               f'windings = {f(vh["windings_percentiles"], 3)}; cells with V outward of H: '
               f'{100 * vh["share_cells_positive"]:.0f} %; strip-weighted mean {vh["strip_weighted_mean_voxels"]:+.2f} '
               'voxels.\n\n')
payload = {'title': 'Residuals of the satisfaction test per patch: V strips, H strips, bands',
           'source': {'joined': os.path.abspath(JOINED), 'residuals': sorted(glob.glob(f'{RESID}/resid_*.npz'))},
           'computed': __doc__, 'results': result}
json.dump(payload, open(f'{T}/t6_residuals.json', 'w'), indent=1)
open(f'{T}/t6_residuals.md', 'w').write(f'### {payload["title"]}\n\n{md}')
print(md)
