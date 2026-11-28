#!/usr/bin/env python3
"""zones_shares.py JOINED_NPZ FIT [FIT ...] --out FILE.json: the share of patch area on one winding by class and
strip family, for the named fits, every row over the same patches.

Reads patches_joined.npz of zones_join.py (family, hv_geom, in_eval597, and sat_<FIT> / tot_<FIT> for each fit).
A row takes the patches with a finite value in every named fit, so a fit that did not load a class (a stage file
has no held-out band; a fit that excluded a family has none of it) empties that row: name fewer fits for it.
Rows: the 597 held-out bands, the bands the team's fit read, the strips round the scroll (H) and up it (V) by the
fitter's own rule, all strips, the four families whose tracer the dataset names (strip-auto, strip-v2b, strip-v2f,
strip-v2s) together and by direction, strip-auto, the three v2 families, the strip-net families, and every strip
family alone. A fit can also be given as LABEL=SATISFIED_JSON (a satisfied_fitted.json not yet joined).
Prints the table and writes it to FILE.json. Plain numpy.
"""
import json
import sys

import numpy as np

args = sys.argv[2:]
if len(sys.argv) < 3 or '--out' not in args:
    sys.exit(__doc__)
out_path = args[args.index('--out') + 1]
del args[args.index('--out'):args.index('--out') + 2]
joined = sys.argv[1]
j = np.load(joined, allow_pickle=True)
uuid, name = j['uuid'].astype(str), j['name'].astype(str)
fam, hv = j['family'].astype(str), j['hv_geom'].astype(str)
held = np.char.lower(j['in_eval597'].astype(str)) == 'true'
cols = {}
for arg in args:
    if '=' in arg:
        label, path = arg.split('=', 1)
        fit = {p['id']: p for p in json.load(open(path))['patches']}
        sat, tot = np.full(len(uuid), np.nan), np.full(len(uuid), np.nan)
        for i, (u, n) in enumerate(zip(uuid, name)):
            p = fit.get(u) or fit.get(n) or fit.get(n + '.tifxyz')
            if p:
                sat[i], tot[i] = p['satisfied_area'], p['total_area']
        cols[label] = (sat, tot)
    else:
        cols[arg] = (j[f'sat_{arg}'].astype(float), j[f'tot_{arg}'].astype(float))
base = np.ones(len(uuid), dtype=bool)
for s, t in cols.values():
    base &= np.isfinite(s) & np.isfinite(t)
band = base & (fam == 'band-seed')
strip = base & np.char.startswith(fam, 'strip')
named = strip & np.isin(fam, ['strip-auto', 'strip-v2b', 'strip-v2f', 'strip-v2s'])
v2 = strip & np.isin(fam, ['strip-v2b', 'strip-v2f', 'strip-v2s'])
auto = strip & (fam == 'strip-auto')
net = strip & np.char.startswith(fam, 'strip-net')
H, V = hv == 'H', hv == 'V'
rows = [('bands held out', band & held), ('bands the team\'s fit read', band & ~held),
        ('strips round the scroll (H)', strip & H), ('strips up the scroll (V)', strip & V), ('all strips', strip),
        ('the four named families', named), ('the four named families, H', named & H),
        ('the four named families, V', named & V), ('strip-auto', auto), ('strip-auto, H', auto & H),
        ('strip-auto, V', auto & V), ('the three v2 families', v2), ('the three v2 families, H', v2 & H),
        ('the three v2 families, V', v2 & V), ('the strip-net families', net)]
rows += [(f'family {f}', strip & (fam == f)) for f in sorted(set(fam[strip].tolist()))]
print(f'rows over the patches common to {", ".join(cols)}')
print('%-30s %8s' % ('class', 'patches') + ''.join('%16s' % c[:15] for c in cols))
out = {'joined': joined, 'fits': list(cols), 'computed': 'sum(satisfied_area) / sum(total_area), percent, over the '
       'patches of the class with a finite value in every fit named', 'rows': {}}
for tag, m in rows:
    vals = [100 * s[m].sum() / t[m].sum() if m.any() and t[m].sum() > 0 else None for s, t in cols.values()]
    print('%-30s %8d' % (tag, int(m.sum())) + ''.join('%16s' % ('' if v is None else f'{v:.2f}') for v in vals))
    out['rows'][tag] = {'patches': int(m.sum()), **{c: None if v is None else round(v, 4) for c, v in zip(cols, vals)}}
with open(out_path, 'w') as f:
    json.dump(out, f, indent=1)
print('wrote', out_path)
