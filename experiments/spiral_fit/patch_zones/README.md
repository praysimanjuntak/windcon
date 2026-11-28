# Patch zones: satisfied area of a Spiral fit by patch class, direction, ring, height and extent

These scripts measure where on the scroll a Spiral fit (villa main's `fit_spiral.py`) satisfies the patches it is
scored on, using villa main's own loader and satisfaction code. The results for PHerc. 0332 are in
[`../../annotation_free/README.md`](../../annotation_free/README.md) ("On the team's patches").

The scripts:
- `zones_geometry.py` reads the patches out of the team's object store exactly as the fitter loads them. It writes a
  per-patch table and the quad centres the satisfaction test evaluates.
- `zones_axes.py` adds each patch's long grid axis and the fitter's horizontal / vertical rule.
- `zones_join.py` joins any number of `satisfied_fitted.json` files.
- `zones_tables.py` writes the tables by class (name family), direction, ring, height, size and z extent.
- `zones_figure.py` draws one figure from the joined table: the four classes (bands held out, bands read, strips
  round the scroll, strips up it) for any fits, and the strips by ring.
- `zones_family_figure.py` draws the share by patch family (the bands read, the bands held out, each strip family)
  for any fits, hatched where a fit did not read the family.
- `zones_shares.py` prints the shares by class and strip family for the fits you name, every row over the patches
  common to them (the tables of `zones_tables.py` let each fit keep its own patches).
- `zones_eval_cpu.py` scores a checkpoint on every patch on the CPU, from the saved quad centres, for a reader
  without a free graphics card.
- `zones_residuals.py` does the same evaluation as `zones_eval_cpu.py` and keeps the residuals of the test per
  patch: the median signed distance from the winding the patch is snapped to, its spread, and the satisfied quads
  with the patch's own median taken out.
- `zones_residual_tables.py` writes the residual table (t6) from those files.
- `zones_fit_table.py` writes one row per fit (t7): satisfied % of the held-out bands, the bands read, the
  horizontal, vertical and all strips, with the residuals of the vertical strips, horizontal strips and bands.

Each script's header says what it reads, what it writes, how long it took here and the check it makes.

How they were checked here, on 23 November 2026:
- `zones_geometry.py`, `zones_axes.py`, `zones_join.py` and `zones_tables.py`, run as they are in this order (796 s,
  57 s, 43 s and 9 s on a 256-core machine with 24 workers), gave the same 15,680 numbers in 20 tables as the
  scripts they were copied from.
- `zones_eval_cpu.py`, on one checkpoint (1,337 s on 24 processes), gave the same satisfied area for every one of
  135,475 patches.
- `zones_residuals.py`, on one checkpoint (1,689 s on 29 processes), gave the same per-patch residual file as the
  script it was copied from: 18 arrays, 2,303,076 values over 135,475 patches, none different. It also gave the same
  satisfied and total area for every patch.
- `zones_residual_tables.py` gave the same 792 numbers of the residual table, and `zones_fit_table.py` the same 88
  numbers of the per-fit table.
- On 24 November, on another machine with plain numpy: `zones_axes.py`, `zones_join.py` and `zones_tables.py` gave
  again the published `pooled_checks`, `t2f_families` and `t2g_strip_hv` (1,947 numbers, none different), also after
  `zones_tables.py` learned `ZONES_MORE_FITS`; with six more fits named, the eight tables it shares with the
  published ones repeated all their 9,573 numbers. `zones_family_figure.py` and `zones_shares.py` were written that
  day; the second gave the same numbers as the script it was copied from.

## Run

```
export ZONES_VILLA=/path/to/villa/spiral-fitting          # villa main f29334cd8, after `uv sync`
export ZONES_STORE=/path/to/store.vcobj ZONES_INPUTS=/path/to/inputs.json ZONES_OVERRIDES=/path/to/overrides.json
export ZONES_HOLDOUT_UUIDS=/path/to/holdout_uuids.json ZONES_HOLDOUT=/path/to/holdout.json ZONES_EVAL_SET=/path/to/holdout_eval_set.json
PY=$ZONES_VILLA/.venv/bin/python
CUDA_VISIBLE_DEVICES= $PY zones_geometry.py geom          # per-patch table + quad centres (~11 min here)
$PY zones_axes.py geom                                    # long grid axis and H/V of each patch (~1 min)
$PY zones_join.py geom out ours_Va=/path/a/satisfied_fitted.json team_s1=/path/s1/satisfied_fitted.json team_s2=/path/s2/satisfied_fitted.json
$PY zones_tables.py out/patches_joined.npz out           # every table under out/tables/ (~1 min)
python zones_figure.py out/patches_joined.npz classes.png "ours_Va=our fit" "team_s1=the team's fit"   # numpy, matplotlib
python zones_family_figure.py out/patches_joined.npz families.png "ours_Va=our fit|none" "team_s1=the team's fit|all"   # by family; hatched where a fit did not read the family
python zones_shares.py out/patches_joined.npz ours_Va team_s1 --out shares.json   # class and family shares on common patches; numpy
CUDA_VISIBLE_DEVICES= ZONES_PROCS=30 $PY zones_eval_cpu.py geom scores LABEL=/path/checkpoint_fitted.ckpt   # optional, ~21 min per checkpoint
CUDA_VISIBLE_DEVICES= ZONES_PROCS=29 $PY zones_residuals.py geom resid LABEL=/path/checkpoint_fitted.ckpt   # ~18-28 min per checkpoint
$PY zones_residual_tables.py out/patches_joined.npz resid out "LABEL=what the fit is"          # t6 (seconds)
$PY zones_fit_table.py out/patches_joined.npz resid out "team_s1:LABEL=the team's annotated fit, seed 1 (published)" "ours_Va=our fit"   # t7 (seconds)
```

`overrides.json` must hold:
- `object_store_input_position`: the store position the fit read;
- `z_begin`, `z_end` and `fit_volume_level`;
- `object_store_patch_exclude_uuids`, empty.

`inputs.json` is the fit's inputs manifest; its `umbilicus` block gives the path and coordinate_scale.

Pass the three reference fits under the names `ours_Va`, `team_s1` and `team_s2`. The tables compute against those
names: a row must be present in all three, and the "minus team_s1" columns use the last.

In `zones_fit_table.py` an argument `FIT[:RESID]=description` names a fit's columns in the joined table and the label
of its `resid_<RESID>.npz`. RESID defaults to FIT, or to FIT without "cpu_".

A score from `zones_eval_cpu.py` or `zones_residuals.py` joins as a fit of its own: pass its `satisfied_<LABEL>.json`
to `zones_join.py` as `cpu_<LABEL>=...`. Any other fit joins under a name of your choice (`NAME=its
satisfied_fitted.json`); `zones_tables.py` gives it columns when the name is in `ZONES_MORE_FITS` (space-separated).
Without that variable the tables are the published ones.

The tables cited are in [`../../../results/annotation_free/patches/`](../../../results/annotation_free/patches/).

## Files a reader must download

The team's PHerc0332 bundle, https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/:

| file | bytes | used by |
|---|---|---|
| main/m6seam22.vcobj | 16,742,969,344 | zones_geometry.py (ZONES_STORE) |
| main/results/s1/satisfied_fitted.json | 41,388,502 | zones_join.py (team_s1) |
| main/results/s2/satisfied_fitted.json | 41,387,513 | zones_join.py (team_s2) |
| main/results/s1/checkpoint_fitted.ckpt | 1,540,486,529 | zones_eval_cpu.py / zones_residuals.py (to check the route against the s1 file) |
| main/scripts/holdout_uuids.json | 52,946 | ZONES_HOLDOUT_UUIDS |
| eval/holdout.json | 29,761 | ZONES_HOLDOUT |
| umbilicus/umbilicus.json | 13,143 | via ZONES_INPUTS |

You also need `holdout_eval_set.json` (35,107 bytes: the 597 held-out names with their frozen areas). Here it was the
one the team's frozen scorer builds from the bundle's `eval/` folder; I did not check whether the bundle also holds it
as a file. You also need villa main at commit f29334cd8 (github.com/ScrollPrize/villa) with its `spiral-fitting`
environment.

Not checked: whether the downloaded `m6seam22.vcobj` already holds the store position the fits here read, commit
1508188. Here the fits read a run copy of it made by the team's `run_main.sh`, with store uuid 0e4a7a39… and
generation ed699f4a…. Pass the position your own fit recorded.
