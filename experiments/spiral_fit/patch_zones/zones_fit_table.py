#!/usr/bin/env python3
"""zones_fit_table.py JOINED_NPZ RESID_DIR OUT_DIR FIT[:RESID]=description [...]: one row per fit (t7).

Reads: JOINED_NPZ (patches_joined.npz of zones_join.py, with ours_Va, team_s1 and team_s2 among its fits and the
columns of zones_axes.py) and RESID_DIR/resid_<RESID>.npz of zones_residuals.py when it exists. Each argument names a
fit's columns in the joined table (sat_FIT, tot_FIT), optionally the label of its residual file (default FIT, or FIT
without "cpu_"), and the row's name.
Does: area-weighted satisfied % over the held-out bands, the bands the fit read, horizontal strips, vertical strips
and all strips (patches loaded and present in ours_Va, team_s1 and team_s2; H / V by the fitter's geometric rule);
for vertical strips, horizontal strips and bands, the median over patches of the per-patch median residual in voxels
and the satisfied share with each patch's own median taken out (blank when there is no residual file).
Writes: OUT_DIR/tables/t7_by_fit.json and .md. Time here: about 10 s.
Check it makes: none beyond its inputs (a fit missing from the joined table is reported and left out).
"""
import json
import os
import sys

import numpy as np

JOINED, RESID, OUT = sys.argv[1:4]
d = np.load(JOINED)
# FIT[:RESID]=description: FIT is the fit's name in the joined table (columns sat_FIT, tot_FIT); RESID the label of
# its resid_<RESID>.npz (default: FIT, or FIT without its "cpu_" prefix); the description names the row.
SPECS = []
for arg in sys.argv[4:]:
    key, desc = arg.split('=', 1)
    fit, _, res = key.partition(':')
    SPECS.append((fit, res or (fit[4:] if fit.startswith('cpu_') else fit), desc))
missing = [fit for fit, _, _ in SPECS if f'sat_{fit}' not in d.files]
if missing:
    print('not in the joined table, left out:', missing)
SPECS = [s for s in SPECS if s[0] not in missing]
status, fam, hv = d['status'], d['family'].astype(str), d['hv_geom'].astype(str)
base = status == 'loaded'
for f in ('ours_Va', 'team_s1', 'team_s2'):
    base &= np.isfinite(d[f'sat_{f}'])
h600 = d['in_holdout600'].astype(bool)
strip = np.char.startswith(fam, 'strip') & base & ~h600
SETS = {'bands held out': base & d['in_eval597'].astype(bool), 'bands read': base & ~h600 & (fam == 'band-seed'),
        'H strips': strip & (hv == 'H'), 'V strips': strip & (hv == 'V'), 'all strips': strip}
RSETS = {'V': strip & (hv == 'V'), 'H': strip & (hv == 'H'), 'bands': base & (fam == 'band-seed')}
pos = {u: i for i, u in enumerate(d['uuid'])}
rows = []
for f, label, name in SPECS:
    sat, tot = d[f'sat_{f}'], d[f'tot_{f}']
    row = {'fit': f, 'name': name}
    for s, m in SETS.items():
        m = m & np.isfinite(sat)
        row[s] = float(sat[m].sum() / tot[m].sum()) if m.any() else None
    path = f'{RESID}/resid_{label}.npz'
    if os.path.exists(path):
        r = np.load(path)
        idx = np.array([pos[u] for u in r['uuid']])
        full = {k: np.full(len(d['uuid']), np.nan) for k in ('med_v', 'offset_sat', 'n', 'total_area')}
        for k in full:
            full[k][idx] = r[k]
        for s, m in RSETS.items():
            m = m & np.isfinite(full['med_v'])
            unit = full['total_area'][m] / np.maximum(full['n'][m], 1)
            row[f'{s} median residual (voxels)'] = float(np.median(full['med_v'][m]))
            row[f'{s} own median out'] = float((unit * full['offset_sat'][m]).sum() / full['total_area'][m].sum())
        row['residuals'] = os.path.basename(path)
    rows.append(row)
cols = list(SETS) + [f'{s} median residual (voxels)' for s in RSETS] + [f'{s} own median out' for s in RSETS]
md = ('### Satisfied % by fit: bands held out / read, H / V / all strips; residuals of V, H, bands\n\n'
      'From results/patches_joined.npz (sat_<fit>, tot_<fit>) and resid/resid_<label>.npz (zones_residuals.py); '
      f'{int(base.sum())} analysed patches. Blank: not measured (no residual file for that fit).\n\n'
      '| fit | ' + ' | '.join(cols) + ' |\n|' + '---|' * (len(cols) + 1) + '\n')
for row in rows:
    vals = []
    for c in cols:
        v = row.get(c)
        vals.append('' if v is None else (f'{v:+.1f}' if 'voxels' in c else f'{100 * v:.1f}'))
    md += f'| {row["name"]} | ' + ' | '.join(vals) + ' |\n'
os.makedirs(f'{OUT}/tables', exist_ok=True)
json.dump({'source': {'joined': os.path.abspath(JOINED), 'residuals': os.path.abspath(RESID)}, 'computed': __doc__,
           'rows': rows}, open(f'{OUT}/tables/t7_by_fit.json', 'w'), indent=1)
open(f'{OUT}/tables/t7_by_fit.md', 'w').write(md)
print(md)
