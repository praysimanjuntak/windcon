#!/usr/bin/env python3
"""zones_figure.py JOINED_NPZ OUT_PNG NAME=LABEL [NAME=LABEL ...]: one figure of the satisfied share by patch class.

Reads patches_joined.npz of zones_join.py (with the columns of zones_axes.py): family, hv_geom, in_eval597, qc_r_med,
and for each NAME the columns sat_NAME and tot_NAME (satisfied and total area of each patch in that fit).
Left panel: for the four classes (bands the team held out, bands its fit read, strips along horizontal fibres, strips
along vertical fibres) the area-weighted satisfied share of each fit, with the value printed on each bar.
Right panel: the same share for the strips by ring of radius (the strip's median radius about the axis), one line per
fit and direction; rings with fewer than 20 strips are left out.
Only patches with finite sat and tot in every fit given are used, so every bar and line is over the same patches.
Plain numpy and matplotlib (Agg). Colours: Okabe-Ito, in the order the fits are given.
"""
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

if len(sys.argv) < 4:
    sys.exit(__doc__)
joined, out = sys.argv[1], sys.argv[2]
fits = [a.split('=', 1) for a in sys.argv[3:]]
COLOURS = ['#0072B2', '#009E73', '#E69F00', '#CC79A7', '#56B4E9', '#000000', '#D55E00']
RINGS = [0, 230, 300, 400, 500, 600, 700, 800, 900, 1000, 1200, np.inf]
MIN_N = 20

j = np.load(joined, allow_pickle=True)
family = j['family'].astype(str)
hv = j['hv_geom'].astype(str)
held = np.char.lower(j['in_eval597'].astype(str)) == 'true'
radius = j['qc_r_med'].astype(float)
common = np.ones(len(family), dtype=bool)
for name, _ in fits:
    common &= np.isfinite(j[f'sat_{name}'].astype(float)) & np.isfinite(j[f'tot_{name}'].astype(float))
band = common & (family == 'band-seed')
strip = common & np.char.startswith(family, 'strip')
classes = [('bands the team\nheld out', band & held), ('bands its fit\nread', band & ~held),
           ('strips round\nthe scroll', strip & (hv == 'H')), ('strips up\nthe scroll', strip & (hv == 'V'))]


def share(name, mask):
    sat, tot = j[f'sat_{name}'].astype(float), j[f'tot_{name}'].astype(float)
    return (100 * sat[mask].sum() / tot[mask].sum(), int(mask.sum())) if mask.any() and tot[mask].sum() > 0 else (np.nan, 0)


fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={'width_ratios': [1.15, 1]})
width = 0.8 / len(fits)
for k, (name, label) in enumerate(fits):
    values = [share(name, mask)[0] for _, mask in classes]
    xs = np.arange(len(classes)) - 0.4 + width * (k + 0.5)
    bars = left.bar(xs, values, width, color=COLOURS[k % len(COLOURS)], label=label)
    for bar, value in zip(bars, values):
        if np.isfinite(value):
            left.text(bar.get_x() + bar.get_width() / 2, value + 1, f'{value:.0f}', ha='center', fontsize=7)
left.set_xticks(np.arange(len(classes)))
left.set_xticklabels([f'{text}\n({share(fits[0][0], mask)[1]:,})' for text, mask in classes], fontsize=8)
left.set_ylim(0, 100)
left.set_ylabel("share of the patches' area on one winding (%)")
left.grid(axis='y', alpha=0.3)
left.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, 1.22), ncol=2, frameon=False)

ring_labels = [f'{int(RINGS[i])}-{int(RINGS[i + 1])}' if np.isfinite(RINGS[i + 1]) else f'{int(RINGS[i])}+'
               for i in range(len(RINGS) - 1)]
for k, (name, label) in enumerate(fits):
    for direction, style, marker in (('V', '-', 'o'), ('H', '--', 's')):
        ys = []
        for i in range(len(RINGS) - 1):
            value, count = share(name, strip & (hv == direction) & (radius >= RINGS[i]) & (radius < RINGS[i + 1]))
            ys.append(value if count >= MIN_N else np.nan)
        right.plot(range(len(ys)), ys, style, marker=marker, ms=3.5, lw=1.3, color=COLOURS[k % len(COLOURS)])
right.plot([], [], '-', marker='o', ms=3.5, color='grey', label='strips up the scroll')
right.plot([], [], '--', marker='s', ms=3.5, color='grey', label='strips round the scroll')
right.set_xticks(range(len(ring_labels)))
right.set_xticklabels(ring_labels, rotation=45, fontsize=8)
right.set_xlabel("ring of radius about the axis (voxels), by the strip's median radius")
right.set_ylabel("share of the strips' area on one winding (%)")
right.set_ylim(20, 90)
right.grid(alpha=0.3)
right.legend(fontsize=7, loc='lower center', frameon=False, title='colours as on the left', title_fontsize=7)
fig.tight_layout()
fig.savefig(out, dpi=130)
print(f'wrote {out}')
for name, label in fits:
    print(label.replace('\n', ' '), ' / '.join(f'{share(name, mask)[0]:.1f}' for _, mask in classes))
