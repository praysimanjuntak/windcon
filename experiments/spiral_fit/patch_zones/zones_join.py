#!/usr/bin/env python3
"""zones_join.py GEOM_DIR OUT_DIR NAME=SATISFIED_JSON [...]: join zones_geometry.py's per-patch table with the
satisfied areas of one or more fits.

Reads: GEOM_DIR/patches_geometry.npz (and patches_axes.npz of zones_axes.py when present); each NAME=path, a
satisfied_fitted.json as fit_spiral.py writes it (patches: id, satisfied_area, total_area; ids are uuids or, after
the team's held_ids.py, held-out names); ZONES_EVAL_SET, ZONES_HOLDOUT, ZONES_HOLDOUT_UUIDS (the held-out lists);
optional ZONES_NON_LIFTABLE_<NAME> (a fit's non_liftable_patches.txt). Writes OUT_DIR/patches_joined.npz / .csv.gz
(one row per surface: geometry, sat_<NAME>, tot_<NAME>, held-out flags) and join_summary.json (matches, pooled value
of each file over its own entries). Time here: under a minute. Check it makes: every id of every file must match a
surface (unmatched ids are counted in join_summary.json); zones_tables.py then recomputes the pooled values.
"""
import csv
import gzip
import glob
import json
import os
import re
import sys

import numpy as np

GEOM, OUT = sys.argv[1], sys.argv[2]
FITS = dict(arg.split('=', 1) for arg in sys.argv[3:])  # name=satisfied_fitted.json (uuid ids, or held-out names)
NON_LIFTABLE = {k[len('ZONES_NON_LIFTABLE_'):]: v for k, v in os.environ.items() if k.startswith('ZONES_NON_LIFTABLE_')}
EVAL = os.environ['ZONES_EVAL_SET']          # {"patches": {name: frozen area}, "excluded": [...]}
HOLDOUT = os.environ['ZONES_HOLDOUT']        # {"held_patches": [names], "frac": ..., "seed": ...}
HOLDOUT_UUIDS = os.environ['ZONES_HOLDOUT_UUIDS']  # {"patches": {name: uuid}}
UUID = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$')

g = dict(np.load(f'{GEOM}/patches_geometry.npz'))
n = len(g['uuid'])
pos = {u: i for i, u in enumerate(g['uuid'])}
if os.path.exists(f'{GEOM}/patches_axes.npz'):  # zones_axes.py: long grid axis of each loaded patch
    ax = np.load(f'{GEOM}/patches_axes.npz')
    rows_ax = np.array([pos[u] for u in ax['uuid']])
    for c in ax.files:
        if c == 'uuid':
            continue
        col = np.full(n, '', dtype=ax[c].dtype) if ax[c].dtype.kind == 'U' else np.full(n, np.nan)
        col[rows_ax] = ax[c]
        g[c] = col
name_to_uuid = json.load(open(HOLDOUT_UUIDS))['patches']
ev = json.load(open(EVAL))
holdout = json.load(open(HOLDOUT))
eval_names = set(ev['patches'])
held600 = set(holdout['held_patches'])
summary = {'geometry_rows': n, 'fits': FITS, 'eval_set': EVAL, 'holdout': HOLDOUT, 'holdout_uuids': HOLDOUT_UUIDS,
           'eval_excluded': ev['excluded'], 'holdout_frac': holdout['frac'], 'holdout_seed': holdout['seed']}
summary['holdout600_in_uuid_map'] = sum(nm in name_to_uuid for nm in held600)
summary['eval597_in_uuid_map'] = sum(nm in name_to_uuid for nm in eval_names)
in_eval = np.zeros(n, bool)
in_h600 = np.zeros(n, bool)
frozen = np.full(n, np.nan)
for nm in held600:
    u = name_to_uuid.get(nm)
    if u in pos:
        in_h600[pos[u]] = True
for nm, a in ev['patches'].items():
    u = name_to_uuid.get(nm)
    if u in pos:
        in_eval[pos[u]] = True
        frozen[pos[u]] = a
summary['eval597_in_geometry'] = int(in_eval.sum())
summary['holdout600_in_geometry'] = int(in_h600.sum())
cols = {'in_eval597': in_eval, 'in_holdout600': in_h600, 'frozen_area': frozen}
for fit, path in FITS.items():
    d = json.load(open(path))
    sat = np.full(n, np.nan)
    tot = np.full(n, np.nan)
    unmatched, kinds = [], {'uuid': 0, 'name': 0}
    for p in d['patches']:
        pid = p['id']
        if UUID.match(pid):
            u = pid
            kinds['uuid'] += 1
        else:
            u = name_to_uuid.get(pid) or name_to_uuid.get(pid + '.tifxyz')
            kinds['name'] += 1
        if u not in pos:
            unmatched.append(pid)
            continue
        i = pos[u]
        assert np.isnan(sat[i]), f'{fit}: duplicate {pid}'
        sat[i], tot[i] = p['satisfied_area'], p['total_area']
    cols[f'sat_{fit}'] = sat
    cols[f'tot_{fit}'] = tot
    summary[f'{fit}_entries'] = len(d['patches'])
    summary[f'{fit}_id_kinds'] = kinds
    summary[f'{fit}_unmatched'] = unmatched[:50]
    summary[f'{fit}_unmatched_count'] = len(unmatched)
    summary[f'{fit}_pooled_all_entries'] = float(sum(p['satisfied_area'] for p in d['patches'])
                                                 / sum(p['total_area'] for p in d['patches']))
for fit, path in NON_LIFTABLE.items():
    nl = np.zeros(n, bool)
    if fit in FITS and os.path.exists(path):
        for u in open(path).read().split():
            if u in pos:
                nl[pos[u]] = True
        summary[f'{fit}_non_liftable'] = int(nl.sum())
    cols[f'non_liftable_{fit}'] = nl
out = {**g, **cols}
os.makedirs(OUT, exist_ok=True)
np.savez_compressed(f'{OUT}/patches_joined.npz', **out)
keys = list(out)
with gzip.open(f'{OUT}/patches_joined.csv.gz', 'wt', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(keys)
    for i in range(n):
        w.writerow([out[k][i] for k in keys])
json.dump(summary, open(f'{OUT}/join_summary.json', 'w'), indent=1, default=str)
print(json.dumps(summary, indent=1, default=str)[:4000])
