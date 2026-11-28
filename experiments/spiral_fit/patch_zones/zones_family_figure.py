#!/usr/bin/env python3
"""zones_family_figure.py JOINED_NPZ OUT_PNG NAME=LABEL[|READ] [NAME=LABEL[|READ] ...]: the satisfied share by
patch family, with the families a fit did not draw into its loss shown hatched.

Reads patches_joined.npz of zones_join.py: family, in_eval597, and for each NAME the columns sat_NAME and tot_NAME.
READ says what the fit drew into its loss: "all" (the default), "none", or a comma-separated list of family names
(band-seed, strip-auto, strip-v2b, ...; a name matches every family that starts with it). A patch a fit loaded at
sampling weight 0, or scored in a held-out pass, is not drawn. The held-out bands (the 597 of the evaluation set)
are drawn by no fit.
One group of bars per class: the bands the team's fit read, the bands it held out, then every strip family; one bar
per fit, the area-weighted share printed on it. A class is taken over the patches with a finite value in every fit
that has any value in it; a fit with no value in a class (it did not load those patches) has no bar there.
Writes OUT_PNG and OUT_PNG with ".json" in place of ".png" (the numbers of the bars). Plain numpy and matplotlib (Agg).
"""
import json
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

if len(sys.argv) < 4:
    sys.exit(__doc__)
joined, out = sys.argv[1], sys.argv[2]
fits = []
for arg in sys.argv[3:]:
    name, rest = arg.split('=', 1)
    label, _, read = rest.partition('|')
    fits.append((name, label, [r for r in (read or 'all').split(',') if r]))
colour = {n: '#000000' if n.startswith('team') else None for n, _, _ in fits}  # the team's fit black, as elsewhere
COLOURS = ['#0072B2', '#009E73', '#E69F00', '#CC79A7', '#56B4E9', '#000000', '#D55E00']

j = np.load(joined, allow_pickle=True)
family = j['family'].astype(str)
held = np.char.lower(j['in_eval597'].astype(str)) == 'true'
sat = {n: j[f'sat_{n}'].astype(float) for n, _, _ in fits}
tot = {n: j[f'tot_{n}'].astype(float) for n, _, _ in fits}
finite = {n: np.isfinite(sat[n]) & np.isfinite(tot[n]) for n, _, _ in fits}
classes = [('bands the team\'s\nfit read', (family == 'band-seed') & ~held, 'band-seed'),
           ('bands the team\nheld out', (family == 'band-seed') & held, None)]
classes += [(f, family == f, f) for f in sorted(set(family[np.char.startswith(family, 'strip')].tolist()))]


def reads(read, fam):
    return fam is not None and (read == ['all'] or (read != ['none'] and any(fam.startswith(r) for r in read)))


record = {'joined': joined, 'fits': {n: {'label': lab, 'read': read} for n, lab, read in fits}, 'classes': {}}
fig, ax = plt.subplots(figsize=(13, 4.8))
width = 0.84 / len(fits)
for c, (text, mask, fam) in enumerate(classes):
    present = [n for n, _, _ in fits if (mask & finite[n]).any()]
    common = mask.copy()
    for n in present:
        common &= finite[n]
    entry = {'patches': int(common.sum()), 'area': float(tot[present[0]][common].sum()) if present else 0.0, 'fits': {}}
    for k, (n, _, read) in enumerate(fits):
        if n not in present or not common.any():
            continue
        value = 100 * sat[n][common].sum() / tot[n][common].sum()
        read_it = reads(read, fam)
        x = c - 0.42 + width * (k + 0.5)
        col = colour[n] or COLOURS[k % len(COLOURS)]
        ax.bar(x, value, width, color=col if read_it else 'white', edgecolor=col,
               hatch=None if read_it else '////', linewidth=0.8)
        ax.text(x, value + 0.8, f'{value:.0f}', ha='center', fontsize=6.5)
        entry['fits'][n] = {'share': round(float(value), 4), 'read': bool(read_it)}
    record['classes'][text.replace('\n', ' ')] = entry
ax.set_xticks(range(len(classes)))
counts = [record['classes'][text.replace('\n', ' ')]['patches'] for text, _, _ in classes]
ax.set_xticklabels([f'{text}\n({count:,})' for (text, _, _), count in zip(classes, counts)], fontsize=8)
ax.set_ylim(0, 100)
ax.set_ylabel("share of the patches' area on one winding (%)")
ax.grid(axis='y', alpha=0.3)
handles = [plt.Rectangle((0, 0), 1, 1, color=colour[n] or COLOURS[k % len(COLOURS)])
           for k, (n, _, _) in enumerate(fits)]
handles.append(plt.Rectangle((0, 0), 1, 1, facecolor='white', edgecolor='grey', hatch='////'))
ax.legend(handles, [label for _, label, _ in fits] + ['hatched: the fit did not draw these patches'], fontsize=7.5,
          loc='upper center', bbox_to_anchor=(0.5, 1.2), ncol=3, frameon=False)
fig.tight_layout()
fig.savefig(out, dpi=130)
with open(out.rsplit('.', 1)[0] + '.json', 'w') as f:
    json.dump(record, f, indent=1)
print('wrote', out)
