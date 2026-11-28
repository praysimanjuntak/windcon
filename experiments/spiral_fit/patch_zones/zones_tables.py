#!/usr/bin/env python3
"""zones_tables.py JOINED_NPZ OUT_DIR: satisfied fraction by place, size and class; reweighting; deficit; the figure.

Input: patches_joined.npz of zones_join.py (one row per selected surface: geometry of zones_geometry.py, the satisfied and
total areas of each fit from its satisfied_fitted.json, the held-out flags). Every number is computed from columns
sat_<fit> (satisfied_area) and tot_<fit> (total_area) of that file, binned by the geometry columns r_med / z_med (median
radius about the umbilicus / median z of the patch's valid vertices, fit voxels), tot_team_s1 (the patch's total_area,
equal in every fit), r_max - r_min, z_max - z_min and family (the name family: the name up to its first number).
Fraction of a cell = sum(sat) / sum(tot) over its patches (area-weighted). Cells with fewer than 20 patches are left
blank (None in JSON).

Analysis rows: status == loaded and present in ours_Va, team_s1 and team_s2. A later fit (ours_Vb, cpu_*, or a name
listed in ZONES_MORE_FITS, space-separated: any other fit zones_join.py was given) lacking an analysed patch leaves
it out of its own sums (count in pooled_checks: missing_in_base).
Sets: held = the 597 of holdout_eval_set.json; others = every analysed patch not among holdout.json's 600 names;
band_rest = the patches of the held-out class (family column == HELD_CLASS) not among the 600; strips = every
strip-* patch; and each strip family alone. Strip direction / long-axis tables use the columns of zones_axes.py.
Writes OUT_DIR/tables/*.json and *.md and OUT_DIR/satisfied_by_zone.png. Plain numpy + matplotlib (Agg).
"""
import json
import os
import sys

import numpy as np

JOINED, OUT = sys.argv[1], sys.argv[2]
HELD_CLASS = os.environ.get('ZONES_HELD_CLASS', 'band-seed')
MIN_N = 20
RING_EDGES = [0, 230, 300, 400, 500, 600, 700, 800, 900, 1000, 1200, np.inf]
RING_LABELS = ['0-230', '230-300', '300-400', '400-500', '500-600', '600-700', '700-800', '800-900', '900-1000',
               '1000-1200', '1200+']
T = os.path.join(OUT, 'tables')
os.makedirs(T, exist_ok=True)
d = dict(np.load(JOINED, allow_pickle=False))
FITS = [f for f in ('ours_Va', 'ours_Vb', 'team_s1', 'team_s2') if f'sat_{f}' in d] + sorted(
    k[4:] for k in d if k.startswith('sat_cpu_'))
FITS += [f for f in os.environ.get('ZONES_MORE_FITS', '').split() if f'sat_{f}' in d and f not in FITS]
# every fit but the published team fits gets a column "minus team_s1" and a deficit table (step 5)
OURS = [f for f in FITS if f not in ('team_s1', 'team_s2')]
SRC = {'joined': os.path.abspath(JOINED)}

loaded = d['status'] == 'loaded'
CORE = [f for f in ('ours_Va', 'team_s1', 'team_s2') if f in FITS]
present = np.ones(len(loaded), bool)
for f in CORE:
    present &= np.isfinite(d[f'sat_{f}']) & np.isfinite(d[f'tot_{f}'])
base = loaded & present
MISSING = {}
for f in FITS:  # a fit without a value for an analysed patch: left out of that fit's sums only
    miss = base & ~(np.isfinite(d[f'sat_{f}']) & np.isfinite(d[f'tot_{f}']))
    MISSING[f] = int(miss.sum())
    d[f'miss_{f}'] = miss
    d[f'sat_{f}'] = np.where(miss, 0.0, d[f'sat_{f}'])
    d[f'tot_{f}'] = np.where(miss, 0.0, d[f'tot_{f}'])
held = base & d['in_eval597'].astype(bool)
h600 = d['in_holdout600'].astype(bool)
family = d['family'].astype(str)
is_strip = np.char.startswith(family, 'strip')
others = base & ~h600
band_rest = base & ~h600 & (family == HELD_CLASS)
strips = base & ~h600 & is_strip
STRIP_FAMILIES = sorted(set(family[strips].tolist()))
# the fitter's geometric H/V rule on each strip's long-axis centre line (zones_axes.py), when its columns are joined
hv = d['hv_geom'].astype(str) if 'hv_geom' in d else np.full(len(family), '')
HV_SETS = {'strips_V': strips & (hv == 'V'), 'strips_H': strips & (hv == 'H'),
           'strips_untagged': strips & (hv != 'V') & (hv != 'H')} if 'hv_geom' in d else {}
SETS = {'held': held, 'band_rest': band_rest, 'strips': strips, 'others': others, **HV_SETS,
        **{f: base & ~h600 & (family == f) for f in STRIP_FAMILIES}}
SET_TEXT = {'held': f'the 597 held-out patches (holdout_eval_set.json; all of family {HELD_CLASS!r})',
            'band_rest': f'patches of the held-out class (family {HELD_CLASS!r}) not among the 600 of holdout.json',
            'strips': 'every patch of a strip-* family (none is held out)',
            'others': 'all analysed patches not among the 600 of holdout.json (band_rest + strips)',
            'strips_V': 'strips the fitter\'s H/V rule calls vertical (long-axis z extent >= 0.8 of its length)',
            'strips_H': 'strips the fitter\'s H/V rule calls horizontal (long-axis z extent <= 0.2 of its length)',
            'strips_untagged': 'strips between the two (untagged by that rule)',
            **{f: f'family {f!r} (none is held out)' for f in STRIP_FAMILIES}}
STRIP_SETS = ['strips', *HV_SETS] + STRIP_FAMILIES
r_med, z_med = d['r_med'], d['z_med']
# the zone of the team's 51 hand-traced lines of PHerc. 0332: median z in [1900, 4400) and median radius >= 690
LINES_ZONE = (z_med >= 1900) & (z_med < 4400) & (r_med >= 690)
LINES_ZONE_TEXT = 'hand-traced lines zone (1900 <= z_med < 4400, r_med >= 690)'
z_lo = int(np.floor(np.nanmin(z_med[base]) / 500) * 500)
z_hi = int(np.ceil((np.nanmax(z_med[base]) + 1e-6) / 500) * 500)
Z_EDGES = list(range(z_lo, z_hi + 1, 500))
Z_LABELS = [f'{a}-{b}' for a, b in zip(Z_EDGES[:-1], Z_EDGES[1:])]
ring = np.clip(np.searchsorted(RING_EDGES, r_med, side='right') - 1, 0, len(RING_LABELS) - 1)
zb = np.clip(np.searchsorted(Z_EDGES, z_med, side='right') - 1, 0, len(Z_LABELS) - 1)


def cell(mask, fits=FITS, min_n=MIN_N):
    """n, area, fraction per fit over the patches of mask (fractions None when n < MIN_N)."""
    nn = int(mask.sum())
    out = {'n': nn, 'area': float(d['tot_team_s1'][mask].sum()) if 'tot_team_s1' in d else None}
    for f in fits:
        s, t = d[f'sat_{f}'][mask].sum(), d[f'tot_{f}'][mask].sum()
        out[f] = float(s / t) if nn >= min_n and t > 0 else None
    for o in OURS:
        out[f'{o}_minus_team_s1'] = (out[o] - out['team_s1']) if out[o] is not None else None
    return out


def pct(x, nd=1):
    return '' if x is None else f'{100 * x:.{nd}f}'


def val(c, x, nd=1):
    """a fraction in percent; a difference column in signed percentage points"""
    if x is None:
        return ''
    return f'{100 * x:+.{nd}f}' if 'minus' in c else f'{100 * x:.{nd}f}'


def md_table(header, rows):
    s = '| ' + ' | '.join(header) + ' |\n|' + '|'.join('---' for _ in header) + '|\n'
    for r in rows:
        s += '| ' + ' | '.join(str(v) for v in r) + ' |\n'
    return s


def save(name, title, payload, md):
    payload = {'title': title, 'source': SRC, 'fits': FITS, 'min_patches': MIN_N, **payload}
    json.dump(payload, open(f'{T}/{name}.json', 'w'), indent=1)
    open(f'{T}/{name}.md', 'w').write(f'### {title}\n\n{md}\n')


VAL_COLS = FITS + [f'{o}_minus_team_s1' for o in OURS]
COMPUTED = ('fraction = sum(sat_<fit>) / sum(tot_<fit>) of patches_joined.npz over the cell; area = sum(tot_team_s1) '
            '(the total_area of satisfied_fitted.json, equal for every fit); n = patch count; blank when n < 20')


def one_dim(name, title, labels, idx, binned_by, sets=None):
    rows, md = {}, ''
    for s in (sets or list(SETS)):
        m = SETS[s]
        rows[s] = []
        for k, lab in enumerate(labels):
            rows[s].append({'bin': lab, **cell(m & (idx == k))})
        tot = sum(r['area'] for r in rows[s]) or 1.0
        md += f'**{s}** ({SET_TEXT[s]}): {int(m.sum())} patches\n\n' + md_table(
            ['bin', 'patches', 'area (Mvox²)', 'area share %'] + [f'{c} %' for c in VAL_COLS],
            [[r['bin'], r['n'], f'{r["area"] / 1e6:.1f}', f'{100 * r["area"] / tot:.1f}']
             + [val(c, r[c]) for c in VAL_COLS] for r in rows[s]]) + '\n'
    save(name, title, {'binned_by': binned_by, 'computed': COMPUTED,
                       'sets': {s: SET_TEXT[s] for s in (sets or list(SETS))}, 'rows': rows}, md)
    return rows


# --- pooled checks -------------------------------------------------------------------------------------------------
checks = {}
for s, m in [*SETS.items(), ('all_analysed', base)]:
    checks[s] = cell(m)
for f in FITS:
    m = loaded & np.isfinite(d[f'sat_{f}'])
    checks[f'{f}_own_entries'] = {'n': int(m.sum()), f: float(d[f'sat_{f}'][m].sum() / d[f'tot_{f}'][m].sum())}
pair = loaded & np.isfinite(d['sat_ours_Va']) & np.isfinite(d['sat_team_s1'])
checks['common_ours_Va_team_s1'] = {'n': int(pair.sum()), **{f: float(d[f'sat_{f}'][pair].sum() / d[f'tot_{f}'][pair].sum())
                                                             for f in ('ours_Va', 'team_s1')}}
tot_dev = {f: float(np.nanmax(np.abs(d[f'tot_{f}'][base & ~d[f'miss_{f}']] - d['tot_team_s1'][base & ~d[f'miss_{f}']])))
           for f in FITS}
checks['missing_in_base'] = MISSING
geo_dev = d['total_area_fitter'][base] - d['tot_ours_Va'][base]
eval_dev = d['frozen_area'][held] - d['tot_ours_Va'][held]
save('pooled_checks', 'Pooled satisfied fractions recomputed from patches_joined.npz',
     {'computed': COMPUTED, 'checks': checks, 'max_abs_total_area_difference_vs_team_s1': tot_dev,
      'geometry_total_area_minus_ours_Va_total_area': {'max_abs': float(np.abs(geo_dev).max()),
                                                       'sum_geometry': float(d['total_area_fitter'][base].sum()),
                                                       'sum_ours_Va': float(d['tot_ours_Va'][base].sum())},
      'frozen_area_minus_total_area_held': {'max_abs': float(np.abs(eval_dev).max()), 'n': int(held.sum())}},
     md_table(['set', 'patches', 'area (Mvox²)'] + [f'{f} %' for f in FITS],
              [[s, c['n'], f'{c["area"] / 1e6:.1f}' if c.get('area') else ''] + [pct(c.get(f), 2) for f in FITS]
               for s, c in checks.items() if 'area' in c]))

# --- 2a: rings x z bands ------------------------------------------------------------------------------------------
grid = {}
md = ''
for s, m in SETS.items():
    grid[s] = [[cell(m & (ring == i) & (zb == j)) for j in range(len(Z_LABELS))] for i in range(len(RING_LABELS))]
    for c in ['n', 'area'] + VAL_COLS:
        def fmt(v):
            if v is None:
                return ''
            if c == 'n':
                return str(v)
            if c == 'area':
                return f'{v / 1e6:.1f}' if v else ''
            return f'{100 * v:+.1f}' if 'minus' in c else f'{100 * v:.1f}'
        what = {'n': 'patch count', 'area': 'total area (Mvox²)'}.get(c, f'{c} satisfied %')
        md += f'**{s}: {what}** (rows: median radius ring; columns: median z band)\n\n' + md_table(
            ['ring \\ z'] + Z_LABELS, [[RING_LABELS[i]] + [fmt(grid[s][i][j][c]) for j in range(len(Z_LABELS))]
                                       for i in range(len(RING_LABELS))]) + '\n'
save('t2a_ring_x_zband', 'Satisfied fraction by ring (median radius) x z band (median z)',
     {'binned_by': 'r_med (ring edges ' + str(RING_EDGES[:-1]) + ' +inf), z_med (bands of 500 from ' + str(z_lo) + ')',
      'computed': COMPUTED, 'sets': SET_TEXT, 'rings': RING_LABELS, 'z_bands': Z_LABELS, 'grid': grid}, md)

rings = one_dim('t2b_rings', 'Satisfied fraction by ring of median radius', RING_LABELS, ring, 'r_med')
zbands = one_dim('t2c_zbands', 'Satisfied fraction by z band of median z', Z_LABELS, zb, 'z_med')
FAMILIES = sorted(set(d['family'][base].tolist()))
family_idx = np.array([FAMILIES.index(f) if f in FAMILIES else -1 for f in d['family'].tolist()])
families = one_dim('t2f_families', 'Satisfied fraction by patch class (name family in the store)', FAMILIES, family_idx,
                   'family')


def quart(col_values, name, title, binned_by):
    """Quartiles twice: edges over all analysed patches (common) and within each set."""
    rows, md, edges = {}, '', {}
    allq = np.quantile(col_values[base], [0, .25, .5, .75, 1])
    edges['all_analysed'] = allq.tolist()
    for mode in ('common', 'within_set'):
        rows[mode] = {}
        for s, m in SETS.items():
            q = allq if mode == 'common' else np.quantile(col_values[m], [0, .25, .5, .75, 1])
            if mode == 'within_set':
                edges[s] = q.tolist()
            idx = np.searchsorted(q[1:4], col_values, side='right')
            rows[mode][s] = []
            for k in range(4):
                lab = f'Q{k + 1} [{q[k]:.0f}, {q[k + 1]:.0f}{"]" if k == 3 else ")"}'
                rows[mode][s].append({'bin': lab, **cell(m & (idx == k))})
            md += f'**{s}, quartile edges {"of all analysed patches" if mode == "common" else "within the set"}**\n\n' + \
                md_table(['quartile', 'patches', 'area (Mvox²)'] + [f'{c} %' for c in VAL_COLS],
                         [[r['bin'], r['n'], f'{r["area"] / 1e6:.1f}']
                          + [(f'{100 * r[c]:+.1f}' if r[c] is not None else '') if 'minus' in c else pct(r[c])
                             for c in VAL_COLS] for r in rows[mode][s]]) + '\n'
    save(name, title, {'binned_by': binned_by, 'computed': COMPUTED, 'edges': edges, 'sets': SET_TEXT, 'rows': rows}, md)


quart(d['tot_team_s1'], 't2d_area_quartiles', 'Satisfied fraction by patch area quartile', 'tot_team_s1 (total_area)')
quart(d['r_max'] - d['r_min'], 't2e_radial_extent_quartiles', 'Satisfied fraction by radial extent quartile',
      'r_max - r_min (voxels)')
quart(d['z_max'] - d['z_min'], 't2e_z_extent_quartiles', 'Satisfied fraction by z extent quartile',
      'z_max - z_min (voxels)')

# fixed bins of the patch's z extent (slices), every set
ZEXT_EDGES = [0, 60, 150, 300, np.inf]
ZEXT_LABELS = ['0-60', '60-150', '150-300', '300+']
zext = d['z_max'] - d['z_min']
one_dim('t2i_z_extent_bins', 'Satisfied fraction by the patch\'s z extent (z_max - z_min, slices), fixed bins',
        ZEXT_LABELS, np.searchsorted(ZEXT_EDGES, zext, side='right') - 1, 'z_max - z_min of the valid vertices')

# strips only: direction of the long grid axis and extent along it (patches_axes of zones_axes.py)
if 'long_angle_to_z' in d:
    HV_LABELS = ['V', 'H', 'untagged']
    one_dim('t2g_strip_hv', 'Strips by direction: the fitter\'s geometric H/V rule on the long-axis centre line '
            '(V: z extent >= 0.8 of its length, H: <= 0.2)', HV_LABELS,
            np.select([hv == 'V', hv == 'H'], [0, 1], 2), 'hv_geom (zones_axes.py)',
            sets=['strips'] + STRIP_FAMILIES)
    ANG_EDGES = [0, 15, 30, 45, 60, 75, 90.0001]
    ANG_LABELS = ['0-15', '15-30', '30-45', '45-60', '60-75', '75-90']
    one_dim('t2g_strip_angle', 'Strips by the angle between the long grid axis and z (degrees; 0 = along z)',
            ANG_LABELS, np.searchsorted(ANG_EDGES, d['long_angle_to_z'], side='right') - 1,
            'long_angle_to_z (zones_axes.py)', sets=STRIP_SETS)
    ll = d['long_len']
    LL_Q = np.quantile(ll[strips], [0, .25, .5, .75, 1])
    LL_LABELS = [f'Q{k + 1} [{LL_Q[k]:.0f}, {LL_Q[k + 1]:.0f}{"]" if k == 3 else ")"}' for k in range(4)]
    one_dim('t2h_strip_long_extent', 'Strips by the length of the long-axis centre line (voxels), quartiles of all '
            'strips', LL_LABELS, np.searchsorted(LL_Q[1:4], ll, side='right'), 'long_len (zones_axes.py)',
            sets=STRIP_SETS)
    # strips all / V / H / untagged: everywhere, inside the hand-traced lines' zone, outside it
    zone_rows, md = {}, ''
    for s in ['strips', *HV_SETS]:
        zone_rows[s] = [{'bin': lab, **cell(SETS[s] & m)} for lab, m in (
            ('all', np.ones_like(LINES_ZONE)), (LINES_ZONE_TEXT, LINES_ZONE), ('outside that zone', ~LINES_ZONE))]
    md += md_table(['set', 'where', 'patches', 'area (Mvox²)'] + [f'{c} %' for c in VAL_COLS],
                   [[s, r['bin'], r['n'], f'{r["area"] / 1e6:.1f}'] + [val(c, r[c]) for c in VAL_COLS]
                    for s, rs in zone_rows.items() for r in rs]) + '\n'
    save('t2j_strip_hv_lines_zone', 'Strips all / V / H / untagged, everywhere and in the hand-traced lines\' zone',
         {'binned_by': 'hv_geom (zones_axes.py), z_med, r_med', 'computed': COMPUTED,
          'sets': {s: SET_TEXT[s] for s in zone_rows}, 'zone': LINES_ZONE_TEXT, 'rows': zone_rows}, md)

# the bands (the held-out class, held out or not: every loaded band-seed patch): how large a band is
bands_all = loaded & (family == HELD_CLASS)
size_cols = {'z extent (z_max - z_min, slices)': d['z_max'] - d['z_min'],
             'angular extent (ang_span_deg, degrees about the axis)': d['ang_span_deg'],
             'radial extent (r_max - r_min, voxels)': d['r_max'] - d['r_min'],
             'area (total_area_fitter, voxels²)': d['total_area_fitter']}
band_q = {k: np.quantile(v[bands_all], [0, .25, .5, .75, 1]).tolist() for k, v in size_cols.items()}
save('t2k_band_sizes', f'How large a band is: quartiles over the {int(bands_all.sum())} loaded {HELD_CLASS} patches',
     {'computed': 'min, Q1, median, Q3, max of each column of patches_geometry over loaded band-seed patches (held '
                  'out or not)', 'n': int(bands_all.sum()), 'quartiles': band_q},
     md_table(['quantity', 'min', 'Q1', 'median', 'Q3', 'max'],
              [[k] + [f'{x:.0f}' for x in q] for k, q in band_q.items()]))

# --- 3: where the held-out patches lie ----------------------------------------------------------------------------
share = {}
md = ''
SHARE_SETS = [('held', held), ('band_rest', band_rest), ('strips', strips), ('others', others), ('all', base)]
for name, labels, idx in (('ring', RING_LABELS, ring), ('z_band', Z_LABELS, zb)):
    share[name] = []
    totals = {s: float(d['tot_team_s1'][m].sum()) for s, m in SHARE_SETS}
    for k, lab in enumerate(labels):
        r = {'bin': lab}
        for s, m in SHARE_SETS:
            mm = m & (idx == k)
            r[f'{s}_n'] = int(mm.sum())
            r[f'{s}_area_share'] = float(d['tot_team_s1'][mm].sum() / totals[s])
        share[name].append(r)
    md += f'**Share of patch area per {name}**\n\n' + md_table(
        [name] + [x for s, _ in SHARE_SETS for x in (f'{s} patches', f'{s} area %')],
        [[r['bin']] + [x for s, _ in SHARE_SETS for x in (r[f'{s}_n'], pct(r[f'{s}_area_share']))]
         for r in share[name]]) + '\n'
save('t3_heldout_spread', 'Where the held-out patches lie: share of patch area per ring and per z band',
     {'computed': 'area share = sum(tot_team_s1) of the set in the bin / sum over the set', 'sets': SET_TEXT,
      'share': share}, md)


# --- 4: reweighting -----------------------------------------------------------------------------------------------
def reweight(src, dst, fit, min_n):
    """fit's fraction over src patches, cells (ring x z band) weighted by dst's area share; cells where src has
    fewer than min_n patches are dropped and the weights renormalised (coverage = dst area share kept)."""
    num = cov = 0.0
    dst_area = d['tot_team_s1'][dst].sum()
    for i in range(len(RING_LABELS)):
        for j in range(len(Z_LABELS)):
            c = (ring == i) & (zb == j)
            w = d['tot_team_s1'][dst & c].sum() / dst_area
            ms = src & c
            if w == 0 or ms.sum() < max(min_n, 1):
                continue
            num += w * d[f'sat_{fit}'][ms].sum() / d[f'tot_{fit}'][ms].sum()
            cov += w
    return {'value': num / cov if cov else None, 'coverage': cov}


rw = {}
for f in FITS:
    rw[f] = {
        'others_raw': cell(others)[f] if others.sum() >= MIN_N else None,
        'held_raw': cell(held)[f],
        'others_reweighted_to_held_min1': reweight(others, held, f, 1),
        'others_reweighted_to_held_min20': reweight(others, held, f, MIN_N),
        'held_reweighted_to_others_min1': reweight(held, others, f, 1),
        'held_reweighted_to_others_min20': reweight(held, others, f, MIN_N),
        'band_rest_raw': cell(band_rest)[f],
        'band_rest_reweighted_to_held_min1': reweight(band_rest, held, f, 1),
        'band_rest_reweighted_to_held_min20': reweight(band_rest, held, f, MIN_N),
        'strips_raw': cell(strips)[f],
        'strips_reweighted_to_held_min1': reweight(strips, held, f, 1),
        'strips_reweighted_to_held_min20': reweight(strips, held, f, MIN_N),
    }
md = md_table(['quantity'] + [f'{f} %' for f in FITS] + ['coverage of the target spread %'],
              [[k] + [pct(rw[f][k]['value'] if isinstance(rw[f][k], dict) else rw[f][k], 2) for f in FITS]
               + [pct(rw[FITS[0]][k]['coverage'], 1) if isinstance(rw[FITS[0]][k], dict) else '']
               for k in rw[FITS[0]]])
save('t4_reweighted', 'Like-for-like: fractions reweighted to the other set\'s area spread over ring x z band cells',
     {'computed': 'sum over cells of w_dst(c) * sum(sat)/sum(tot) of the source set in c, w_dst = area share of the '
                  'target set; cells where the source has fewer than min_n patches dropped, weights renormalised; '
                  'coverage = target area share in the kept cells', 'sets': SET_TEXT, 'values': rw}, md)


# --- 5: where our fit loses ---------------------------------------------------------------------------------------
def deficit(o, setname):
    team = 'team_s1'
    S = SETS[setname]
    D_patch = np.where(d[f'miss_{o}'], 0.0, d[f'sat_{team}'] - d[f'sat_{o}'])
    total = float(D_patch[S].sum())
    cells = []
    for i in range(len(RING_LABELS)):
        for j in range(len(Z_LABELS)):
            m = S & (ring == i) & (zb == j)
            if m.sum() < MIN_N:
                continue
            c = cell(m)
            cells.append({'ring': RING_LABELS[i], 'z_band': Z_LABELS[j], 'n': c['n'], 'area': c['area'],
                          o: c[o], team: c[team], 'deficit_area': float(D_patch[m].sum()),
                          'share_of_total_deficit': float(D_patch[m].sum() / total)})
    cells.sort(key=lambda r: -r['deficit_area'])
    regions = {
        'inside radius 230 (r_med < 230)': r_med < 230,
        'radius 300-700 above z 4700 (300 <= r_med < 700, z_med >= 4700)': (r_med >= 300) & (r_med < 700) & (z_med >= 4700),
        'beyond radius 1000 (r_med >= 1000)': r_med >= 1000,
        'below z 1500 (z_med < 1500)': z_med < 1500,
        'above z 6500 (z_med >= 6500)': z_med >= 6500,
        LINES_ZONE_TEXT: LINES_ZONE,
    }
    reg = {}
    A = d['tot_team_s1'][S].sum()
    for k, m in regions.items():
        mm = S & m
        reg[k] = {'n': int(mm.sum()), 'area_share': float(d['tot_team_s1'][mm].sum() / A),
                  'deficit_share': float(D_patch[mm].sum() / total),
                  o: float(d[f'sat_{o}'][mm].sum() / d[f'tot_{o}'][mm].sum()) if mm.any() else None,
                  team: float(d[f'sat_{team}'][mm].sum() / d[f'tot_{team}'][mm].sum()) if mm.any() else None}
    return {'set': setname, 'total_deficit_area': total, 'set_area': float(A),
            o: float(d[f'sat_{o}'][S].sum() / A), team: float(d[f'sat_{team}'][S].sum() / A),
            'cells_ours_behind': cells[:10], 'cells_ours_ahead': sorted(cells, key=lambda r: r['deficit_area'])[:10],
            'regions': reg}


for o in OURS:
    for setname in ('others', 'strips', *[s for s in ('strips_V', 'strips_H') if s in SETS]):
        res = deficit(o, setname)
        md = (f'Total deficit over {setname}: sum(sat_team_s1 - sat_{o}) = {res["total_deficit_area"] / 1e6:.1f} Mvox² '
              f'of {res["set_area"] / 1e6:.1f} Mvox² ({100 * res[o]:.2f} % against {100 * res["team_s1"]:.2f} %).\n\n')
        for k, title in (('cells_ours_behind', 'Ten cells where ours is furthest behind (area x difference)'),
                         ('cells_ours_ahead', 'Ten cells where ours is furthest ahead')):
            md += f'**{title}**\n\n' + md_table(
                ['ring', 'z band', 'patches', 'area (Mvox²)', f'{o} %', 'team_s1 %', 'deficit (Mvox²)',
                 'share of total deficit %'],
                [[r['ring'], r['z_band'], r['n'], f'{r["area"] / 1e6:.1f}', pct(r[o]), pct(r['team_s1']),
                  f'{r["deficit_area"] / 1e6:+.2f}', f'{100 * r["share_of_total_deficit"]:+.1f}'] for r in res[k]]) + '\n'
        md += '**Regions (by the patch\'s median radius / median z)**\n\n' + md_table(
            ['region', 'patches', 'area share %', f'{o} %', 'team_s1 %', 'share of total deficit %'],
            [[k, r['n'], pct(r['area_share']), pct(r[o]), pct(r['team_s1']), f'{100 * r["deficit_share"]:+.1f}']
             for k, r in res['regions'].items()]) + '\n'
        save(f't5_deficit_{o}_{setname}', f'Where {o} loses against team_s1 on {setname} ({SET_TEXT[setname]})',
             {'computed': f'deficit of a cell = sum(sat_team_s1 - sat_<ours>) over its {setname} patches (area '
                          'units); share = cell deficit / total deficit; cells with fewer than 20 patches not listed',
              **res}, md)

# --- 7: figure ----------------------------------------------------------------------------------------------------
import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

o = 'ours_Va'
# No cell of the 2a grid holds 20 held-out patches (597 patches over its cells), so the held-out row of the figure
# shows the cells with at least FIG_MIN['held'] patches; the row's titles say so. The tables keep the 20-patch rule.
FIG_MIN = {'others': MIN_N, 'held': 5}
fig, axes = plt.subplots(2, 3, figsize=(30, 15), constrained_layout=True)
for row, s in enumerate(('others', 'held')):
    fgrid = [[cell(SETS[s] & (ring == i) & (zb == j), min_n=FIG_MIN[s]) for j in range(len(Z_LABELS))]
             for i in range(len(RING_LABELS))]
    mats = {}
    for c in (o, 'team_s1', f'{o}_minus_team_s1'):
        mats[c] = np.array([[np.nan if fgrid[i][j][c] is None else 100 * fgrid[i][j][c]
                             for j in range(len(Z_LABELS))] for i in range(len(RING_LABELS))])
    for col, (c, label) in enumerate(((o, 'our fit (first stage, WD_s1 Hx_Va)'), ('team_s1', "the team's fit (seed 1)"),
                                      (f'{o}_minus_team_s1', "our fit minus the team's fit"))):
        ax = axes[row, col]
        m = mats[c]
        if 'minus' in c:
            lim = max(1.0, np.nanmax(np.abs(m))) if np.isfinite(m).any() else 1.0
            im = ax.imshow(m, cmap='RdBu', norm=TwoSlopeNorm(0, -lim, lim), aspect='auto', origin='lower')
            unit = 'percentage points'
        else:
            im = ax.imshow(m, cmap='viridis', vmin=0, vmax=100, aspect='auto', origin='lower')
            unit = 'percent of the area satisfied'
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                if np.isfinite(m[i, j]):
                    ax.text(j, i, f'{m[i, j]:+.0f}' if 'minus' in c else f'{m[i, j]:.0f}', ha='center', va='center',
                            fontsize=8, color='black' if ('minus' in c or m[i, j] > 50) else 'white')
        ax.set_xticks(range(len(Z_LABELS)), Z_LABELS, rotation=60, fontsize=8)
        ax.set_yticks(range(len(RING_LABELS)), RING_LABELS, fontsize=9)
        ax.set_xlabel('Median height of the patch, z band (voxels of 9.6 micrometres)')
        ax.set_ylabel('Median radius of the patch about the scroll axis (voxels of 9.6 micrometres)')
        which = ('patches not held out, cells with 20 or more patches' if s == 'others'
                 else 'the 597 held-out patches, cells with 5 or more patches')
        ax.set_title(f'{label}: {which}', fontsize=12)
        fig.colorbar(im, ax=ax, shrink=0.8, label=unit)
fig.suptitle('Area-weighted satisfied fraction of the patches by ring and z band (cells with fewer patches left blank)',
             fontsize=15)
fig.savefig(os.path.join(OUT, 'satisfied_by_zone.png'), dpi=110)
print('fits', FITS, 'analysed', int(base.sum()), {s: int(m.sum()) for s, m in SETS.items()})
print(json.dumps({s: checks[s] for s in ('held', 'band_rest', 'strips', 'others', 'all_analysed')}, indent=1))
