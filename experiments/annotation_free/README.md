# Spiral fits of PHerc. 0332 without annotation

## What this is

A recipe, its code and one command (`annotation_free_fit.sh`) for fitting the Scroll Prize team's spiral model
(`fit_spiral.py`, villa at `5a4388f`, "the pin" below) to PHerc. 0332 without human annotation of that scroll: no
traced patches, no fibres, no winding anchors as inputs. Given by hand are the axis (`umbilicus.json`), the winding
sense, the z range, the team's two per-scroll keys (`model_flow_bounds_radius` 2000, `output_first_winding` 1) and
the radius of the team's track rule for this scroll (`track_inner_exclusion_radius`, 230). The tracks and the
normals come from the team's spiral dataset, the mask from the published masked scan. The winding model the recipe
runs was trained by the team on three other scrolls: PHerc. 0139 and 1667 with their traced segments as labels,
Paris 4 with a spiral fit of it.

The recipe has three steps:

1. Fit with the team's published settings (the keys that exist at the pin), reading tracks and normals only.
2. Run the team's winding model on the scan along rays that start on the sheets of that fit, and store where each
   ray crosses a sheet (the ray store).
3. Fit again from scratch with the ray store in the loss, through the fitter's relative-pair ray term only ("the
   pair term" below; `loss_weight_dense_spacing` 36: crossings 3 to 15 apart on a ray should lie that many windings
   apart; the adjacent-crossing term, `loss_weight_dense_spacing_density`, at 0). This fit reads no track with both
   ends within 230 voxels of the axis (the rule of the team's settings on villa main,
   `track_inner_exclusion_radius`; the pin lacks it, so the recipe applies it to the track store) and no ray
   crossing within that radius. That region is "the core" below; a fit that reads neither is "core out", one that
   reads both "core in". Leaving out either one is enough; the fit that reads both fails (below).

**Whose work is what.** The fitter, its loss, the winding model, the fit settings, the tracks and normals of the
spiral dataset, the bands and strips, the scorers, the hand-traced lines and anchors, and the rule and the radius
that take the core's tracks out are the team's; so is reading patches in place of tracks, which our fits that read
the team's patches (below) take over unchanged. Ours are the ray store built without annotation (seeded on a
tracks-only fit; rays cut at the scan's mask; the outer shell read off the mask; no minimum crossing confidence,
`shell_min_confidence` 0), the two core filters (the one for tracks applies the team's rule at the pin; the one for
ray crossings is our own), the measurements and the tools.

**The result.** One fit of the whole scroll (z 690-8395; two stages: 10,000 steps, then 15,000 with the coarse flow
field frozen) puts 57.0 % of the points of the team's 51 hand-traced lines within a quarter winding of their line's
median and 85.1 % within half, with 1.20 jumps of over half a winding per 1,000 points. On the same 51 lines the
team's annotated fit (two stages) has 57.0 %, 85.8 % and 1.04; the team's settings without rays (two stages) 47.1 %,
78.3 % and 0.23. Three more seeds of the recipe give 56.89, 56.75 and 56.83 % within a quarter winding and 85.11,
85.02 and 85.07 % within half (the team's second seed, as published, 57.1 % and 86.0 %). After the first stage the
four seeds had 55.89 to 56.00 %; the three steps to that first stage took 6.7 hours of a rented RTX 4090, about
$2.40. From the ray store that steps 1 and 2 made, which we publish, step 3 alone, both stages, ran on our 12 GB
card in 3.7 hours and scored 56.9 % and 85.2 % ("From our ray store" below). With the rays, the fit fails only when
it reads both the core's tracks and its ray crossings: 43.64 and 44.66 % (two seeds, first stage). Without the
core's tracks (the team's rule) it has 55.95 %, without its ray crossings (our filter) 55.84 % (seed 1, first
stage, each), and without both, as the recipe runs, 55.89 to 56.00 % (four seeds, first stage). With the core out
the choice of ray term does not matter (56.35 % with both of the fitter's ray terms, first stage). On villa main,
with its track rule on, the recipe has 56.05 % after its first stage and 56.88 % after two (`f29334cd8`, where the
team's fits ran; a rented card); on the head of villa main (`ee9198c85`, 28 November; our 12 GB card), with the
same rule and the ray store as published, uncut, 56.03 % after the first stage and 56.70 % after two; without the
rule (the key's default) the same first stage has 44.09 %. The team's annotated fit, as published, has 54.39 % and
56.97 %.

It is not the annotated fit. No line was held out: the ray term was chosen and the core taken out on these same
51 lines. The fit with the core out is higher than the fit with the core in on 45 of the 51 lines in each of two
seeds, but unevenly: by about 18 points on the 30 inner lines (series B below), by 3 to 4 on the 21 outer ones
(series A), and on the nine lowest lines, below z 2600, it is 0.3 to 0.8 points lower. The fit's winding numbers
are its own, about ten more than the team's; against the team's winding anchors it counts about three windings
fewer from radius 1000 out (the lines lie between radius 691 and 1,434); and above z 4700 it is one winding off
between radius 300 and 700 ("What that number does not show" below).

We also ran the recipe on villa main reading the patches of the team's dataset that nobody drew (bands grown from
surface tracks, strips built around automatically traced fibres; three quarters of the strips come from a fibre
model trained on regions of 30 scrolls, this one among them), in place of nearly all the tracks as the team's fit
does. Two seeds of that fit hold 69.4 and 68.7 % of the area of those strips on one winding, where the recipe
alone holds 54.9 % and the annotated fit 70.4 %, and have a quarter and a sixth of the recipe's jumps; on the
lines they are 1.2 and 1.0 points higher within half a winding and 0.7 and 0.9 lower within a quarter ("With the
team's automatic patches" below).

The result files behind the numbers of this README are in
[`../../results/annotation_free/`](../../results/annotation_free/README.md), listed sentence by sentence and table
row by table row; its README names the few numbers without a file here (the team's own published scores among
them).

![Each line's share within a quarter winding, four fits](figures/whole_scroll_lines.png)
*Each line's share within ¼ winding, by its mean height, seed 1. The recipe, "tracks and normals" (the team's
settings alone) and the team's fit have two stages, the fit with the core in (pair term) one. Not shown: seeds 2-4,
½ winding, jumps.*

- On the 597 scored of the 600 patches the team holds out of its own fit (bands grown from surface tracks; the
  recipe reads no patch), 78 % of the area lies on one winding of the recipe's fit and 70 % on one of the team's.
  That is not evidence of a better fit: the bands are grown from an earlier set of tracks of the same surface model
  as the tracks every fit reads, every fit of ours with rays and no other input on which it was measured has 78 to
  82 %, and on villa main the share falls once a fit also reads the team's strips (from 81 to 73 % after one stage
  and from 79 to 74 % after two for a fit that reads every strip; to 75 % after two for one that reads the
  automatic strips); a fit that reads the bands and one tracer's strips only has 81 %.
- Along the lines the recipe's fit and the team's wobble together (their residuals differ by 0.25 windings rms,
  less than either residual), and two seeds of the recipe, after their first stage, lie on each other's surfaces
  at 98 % of a dense grid over z 1560-3500 and at 95.0 and 95.5 % on z 4500-5500 and z 5500-6500 ("The whole
  scroll in one fit", "It reproduces").

**What that number does not show.**

- From radius 700 outward the fit loses windings against the team's winding anchors (which the dataset says are
  "derived from the manual network" of hand-annotated fibres), counted from its +10.4 at radius 400-600: 0.5 at
  radius 700-800, 1.4 at 800-900, about 3 from radius 1000 out. The lines lie there, and the line score is blind
  to such a slow drift.
- The lines lie between z 1900 and 4400. Above z 4700, between radius 300 and 700, the fit numbers its windings
  one higher than it does below z 4500 at the same radii (its number minus the anchors': +11 instead of +10; "the
  pocket" below), in all four seeds; no line reaches there. Reading the team's automatic patches does not remove
  it reliably: of the four fits that read them in place of the tracks, two have no step at z 4700 and two a
  weaker one ("The pocket comes and goes" below).
- The fit settings are the team's, published for this scroll, and the tracks and normals come from the team's
  models. Whether the settings were tuned on this scroll's lines or anchors, and whether those models saw annotation
  of this scroll in training, we do not know. With only the per-scroll keys changed the settings also ran on two
  other scrolls ("Other scrolls").
- The team's fit also reads about 131,000 strips built around fibres, which the dataset's README calls
  automatically traced; the recipe reads no strip and no fibre. Of the area of the strips that run up the scroll, 48 %
  lies on one winding of the recipe's fit and 71 % on one of the team's; of those that run round it, as the
  hand-traced lines do, 60 % and 71 %: 23 and 11 points behind (two stages, villa main; after the first stage 52
  and 62 %). Reading the automatic strips closes these gaps to 1.6 and 0.5 points on the strips read in one seed
  and to 2.3 and 1.1 in the other (below).
- Inside radius 230 the recipe reads no ray crossing and no track with both ends there: only the normals and the
  tracks that cross that radius hold its windings there.
- A fit of one 1,000-slice window depends on the seed: on z 2500-3500 five seeds of the recipe's step 3 (on the
  whole-scroll store) gave 43 to 52 % of the points inside the window after the first stage; the whole-scroll fit's
  first stage scores those 32 lines, whole, at 57 %.

![The scan on the surface of one winding, four fits](figures/render_001006_crop1.png)
*The scan on the surface of one winding in four fits of the whole scroll (two stages each; top to bottom: the
team's settings alone, the recipe, the recipe reading the team's automatic patches (the next paragraph; seed 1),
the team's annotated fit): the winding of the second of line 001006's four turns (60 in our numbering, 52 in the
team's), the first third of that turn, 256 rows of the fit's own height, one pixel per voxel (`score/render332.sh`
at its default z 2500-3500, `plot_render_windings.py`). Ticks: the line's points, green within ¼ winding of the
surface, amber within ½, red beyond. Crossing fibres show that a surface lies within one sheet, swirls that it
passes through sheets; the ticks tell whether that sheet is the line's. The team's fit and the fit that reads the
automatic patches show fibres nearly everywhere. The recipe shows them over the last third, where its ticks are
mostly amber and red, and below the line on the left; above the line on the left and through the middle it shows
swirls, with mostly green ticks. The team's settings alone show fibres in patches. The line score sees only the
ticks: 58, 58, 44 and 52 % of them green, top to bottom; what the texture shows is what the strips above measure.
The other two thirds of the turn, and the three of line 001041, are among the result files. Not shown: other
windings.*

**With the team's automatic patches.** The team's dataset also holds patches that nobody drew: 4,000 bands grown
from surface tracks and 131,491 strips that its README calls "built around automatically traced fibres". The
team's fit reads them, with its anchors and fibres; the recipe reads none of it. A fit of the recipe on villa main
that reads the bands and the strips as the team's fit does, in place of the tracks near them (but for the 600
bands the team holds out and 280 strips, both left out; still no anchor, fibre or point collection; "Reading the
patches" below) has, after two stages:

| whole scroll, two stages | the recipe reading the automatic patches, seed 1 | the same, seed 2 | the recipe alone, on villa main | the team's annotated fit |
|---|---|---|---|---|
| line points within a quarter / half winding; jumps per 1,000 | 56.2 % / 86.3 %; 0.30 | 56.0 % / 86.1 %; 0.21 | 56.9 % / 85.1 %; 1.25 | 57.0 % / 85.8 %; 1.04 |
| the automatic strips the patch-reading fits read: share of area on one winding (round the scroll; up it) | 69.4 % (69.7; 69.5) | 68.7 % (69.1; 68.8) | 54.9 % (59.9; 48.2) | 70.4 % (70.2; 71.1) |
| the bands the team's fit reads (3,387); the 597 it holds out | 79.6 %; 74.8 % | 79.5 %; no held-out pass | 79.6 %; 79.1 % | 74.6 %; 70.3 % |
| fit minus the anchor's number at radius 300-800: up to z 4500; z 5000-6500 | +9.9 to +10.2; +10.1 | +9.9 to +10.1; +10.7 to +10.9 | +10.0 to +10.25; +10.9 to +11.1 | 0.0 to +0.1 |

Against the recipe alone, reading the patches costs 0.7 and 0.9 points within a quarter winding and gains 1.2 and
1.0 within half, with a quarter and a sixth of the jumps. Against the annotated fit the two seeds are 0.8 and 1.0
below within a quarter winding (the recipe alone: 0.1 below) and 0.5 and 0.3 above within half (the recipe: 0.7
below). Most of all the patches bring the strips: from 15.5 points under the annotated fit to 1.0 and 1.6 under
(70.37 % against 69.38 and 68.75 %; 1.6 and 2.3 under on the strips that run up the scroll). The pocket above
z 4700 is gone in seed 1 and there in seed 2: the patches make a fit without the pocket possible, not certain.

![Each line's share within a quarter winding: the automatic patches with and without the rays, the team's fit](figures/lines_patch_fits.png)
*Each line's share within ¼ winding, by its mean height, after two stages: the two seeds of the table, the same
fit without the rays, the team's annotated fit (`plot_whole_scroll.py lines`). The 51 lines follow one sheet:
series A (upper panel, lines 001001-001021) is the outer stretch of the trace, series B (lower panel, lines
001022-001051) the inner ("Without the rays" below). Not shown: ½ winding, jumps, the other patch-reading fits.*

- With the fitter's default `track_exclusion_radius` (16 voxels), as in the team's fit, a fit drops every track
  point within 16 voxels of a patch in its patch list: the fits of the table keep 362,128 of the 109.6 million
  track points the recipe reads, so the patches stand in for the tracks. A fit that keeps every track beside the
  same patches lies between the recipe and the table's fits on the lines and on the strips ("Beside every track"
  below).
- The rays carry the line score. Without the rays the same fit has 51.4 % and 83.1 % on the lines; the rays
  without the patches have 56.9 % and 85.1 %. All of that loss is on the 21 lines of series A (43.4 % against 56.4
  and 56.1 %), where the fit without the rays counts 0.70 windings per turn along the lines and seed 1 counts 0.99
  (a line follows one sheet, so the truth is 1); on the 30 lines of series B it has 57.3 % against 56.1 and 56.0 %.
  On the strips the patches do most of it: 64.2 % without the rays, 54.9 % for the rays alone, 69.4 and 68.7 %
  with both. Like the team's settings alone, the fit without the rays counts over two windings too many between
  radius 300 and 700 (ten above the anchors' at radius 300-400, twelve from 400 to 800; the fits with rays: ten
  throughout).
- Three quarters of the strips by count (60 % of their area) come from the Qualzz v2 fibre model, trained on
  regions of 30 scrolls, PHerc. 0332 among them (its model card); the other quarter from the Lasagna presence
  model, whose training the dataset's README does not state. A fit that draws the bands and only the Lasagna
  model's strips holds the 99,000 Qualzz v2 strips it never drew at 63.7 % of their area, between the recipe's
  56.0 % and the 70.2 % of the fit that reads them.
- The patches do not bring the team's winding numbers: the table's fits stay ten higher, and after that one offset
  55 and 41 % of the 3,522 anchors the team holds out of its own fit are right (83 % in the team's fit). Nor do
  they bring back the windings missing from radius 700 outward.
- The fit of the table has two seeds; every other fit named in these bullets is one fit, seed 1.

## Results on PHerc. 0332

Line scores: the team's line scorer (`eval/frozen_s1_scorer/slice_eval.py` of its dataset, via `score/score332_team.sh`)
on its hand-traced lines, each one sheet followed for about three turns; a point counts within a quarter (half) winding
of its line's median, turns taken out, and a jump is a step of over half a winding. `line_windings.py` applies the
same rule and adds the fit's windings per turn along the lines ("per turn": median, 10th-90th percentile; the truth
is 1). In five places this README has `line_windings.py`'s number and the team's scorer's is 0.01 off: 55.89 (the
scorer: 55.90) and seed 4's 55.95 (55.96) on the whole scroll; 54.86 (54.87), 80.29 (80.28) and 26.74 (26.73) on
windows. Rays: here the pair term. Core out: no ray crossing within radius 230 of the axis is read, nor a track
with both ends there. Core in: both are read. "The team's settings alone" is step 1: tracks and normals, no rays
(the legends of the line and anchor figures call it "tracks and normals").

### The whole scroll in one fit

z 690-8395, all 51 lines (152,122-152,139 points of our fits, 152,082 of the team's), seed 1 unless said; a first
stage is 10,000 steps, two stages 25,000.
Dense: grid nodes within half a winding of the team's fit after one whole-number offset, in the three windows of the
next section (`compare_with_reference.py`). Anchors: for the team's winding anchors 300-800 voxels from the axis, the
median of the fit's winding coordinate minus the anchor's number, per 500 slices (`anchor_windings.py`). Held-out
patches: the team's third measure, the share of the area of the automatic patches it holds out of its fit (600; 597
scored) that the fitter's own test finds on one winding of the fit (within 0.45 winding and 6 voxels;
`heldout_patches.py`). No fit in this table reads a patch.

| fit | stages | lines <1/4 / <1/2 / jumps per 1,000 | per turn | dense: all / radius 400-700 | anchors by height | held-out patches |
|---|---|---|---|---|---|---|
| the team's settings alone (tracks and normals) | two | 47.14 / 78.31 / 0.23 | 0.797 (0.63-0.91) | — | +11.5 to +12.5 at every height | 75.2 % (first stage 76.6 %) |
| + rays (pair term), core in, seeds 1; 2 | first | 43.64 / 73.72 / 0.67; 44.66 / 74.64 / 0.58 | 0.984 (0.87-1.07); 0.987 (0.87-1.07) | 31.0-40.6 / 66.4-89.8 % (seed 1) | +9.1 to +9.4 up to z 3000, +9.6 to +10.4 above (both seeds) | 81.3 %; 81.3 % |
| **+ rays (pair term), core out: the recipe** | first | **55.89 / 84.69 / 0.78** | 0.954 (0.89-1.02) | 47.3-48.7 / 91.9-95.0 % | +10.0 to +10.3 from z 500 to 5000, +10.25 to +11.1 above | 80.2 % |
| the recipe, seed 2 | first | **56.00 / 84.79 / 0.91** | 0.954 (0.89-1.02) | 47.2-48.6 / 90.8-95.0 % | +10.0 to +10.3 from z 500 to 5000, +10.3 to +11.1 above | 80.9 % |
| the recipe, seeds 3; 4 | first | 55.95 / 84.79 / 0.92; 55.95 / 84.77 / 0.93 | 0.952 (0.89-1.01); 0.955 (0.89-1.01) | — | +10.0 to +10.2 from z 500 to 5000, +10.2 to +11.1 above (both) | 80.3 %; 80.5 % |
| + rays (pair term), the core's tracks out, its ray crossings read (the published `store/`, uncut; our 12 GB card) | first | 55.95 / 84.81 / 0.68 | 0.954 (0.88-1.02) | — | — | — |
| + rays (pair term), the core's tracks read (every track), its ray crossings out (`store_core230/`; our 12 GB card) | first | 55.84 / 84.67 / 0.72 | 0.951 (0.89-1.01) | — | — | — |
| + rays, both terms at 36, core out | first | 56.35 / 85.09 / 0.87 | 0.955 (0.89-1.02) | 47.4-49.2 / 92.2-95.0 % | +10.0 to +10.2 from z 500 to 5000, +10.2 to +11.1 above | 80.8 % |
| + rays, both terms at 36, core in (stopped after its first stage) | first | 39.96 / 70.72 / 0.65 | 1.006 | — | +9.0 to +9.25 up to z 5000, +9.8 to +10.1 above | 82.1 % |
| the recipe from a start spiral with the store's count profile (`profile_start.py`) | first | 53.36 / 82.91 / 0.74 | 0.977 (0.90-1.04) | 41.5-50.0 / 90.3-95.0 % | +5.6 to +6.2 from z 500 to 6500, +4.6 to +5.5 above | 79.2 % |
| **the recipe, two stages** (seed 1) | two | **57.01 / 85.15 / 1.20** | 0.954 (0.89-1.01) | 47.2-48.6 / 91.7-94.7 % | +10.0 to +10.3 from z 500 to 5000, +10.25 to +11.1 above | 78.4 % |
| the recipe, seed 2, two stages | two | **56.89 / 85.11 / 1.26** | 0.954 (0.89-1.01) | 47.2-48.5 / 90.5-94.7 % | +10.0 to +10.3 from z 500 to 5000, +10.3 to +11.1 above | 79.2 % |
| the recipe, seeds 3; 4, two stages (the second stage on our 12 GB card, from the rented card's first stage) | two | 56.75 / 85.02 / 1.17; 56.83 / 85.07 / 1.25 | 0.956 (0.89-1.01); 0.951 (0.89-1.01) | — | +10.0 to +10.3 from z 500 to 5000, +10.2 to +11.1 above (both) | — |
| the recipe on villa main (`f29334cd8`; "On villa main" below) | first; two | 56.05 / 84.88 / 0.76; 56.88 / 85.11 / 1.25 | — | — | first stage: +10.0 to +10.25 up to z 4500, +10.9 to +11.1 at z 5000-6500 | 80.7 %; 79.1 % |
| the recipe's settings on the head of villa main (`ee9198c85`), main's track rule on, the core's ray crossings read (the published `store/`, uncut; our 12 GB card) | first; two | 56.03 / 84.71 / 0.79; 56.70 / 84.95 / 1.21 | 0.954 (0.88-1.02); 0.953 (0.89-1.01) | — | — | — |
| the same without main's track rule (`track_inner_exclusion_radius` 0, the key's default): every track and the uncut store read | first | 44.09 / 74.30 / 0.58 | 0.978 (0.86-1.07) | — | — | — |
| the team's annotated fit, its first stage as published | first | 54.39 / 83.98 / — | — | — | — | 68.0 % |
| the team's annotated fit (its recipe MSEM6, seed 1) | two | 56.97 / 85.81 / 1.04 | — | the reference | +0.01 to +0.06 up to z 8000; +0.24 in the top band (20 anchors) | 70.3 % |
| the team's annotated fit, seed 2, as published | two | 57.12 / 86.03 / — | — | — | — | 70.0 % |

With the recipe's two stages every line lies between 48 % and 63 %. The team's own script (`s1_score.py`, through
`score/score332_all.sh`), beside its published score file, gives the same pooled numbers: 57.0 / 85.1 / 1.20 against
57.0 / 85.8 / 1.04, ours higher on 25 of the 51 lines (after the first stage: 55.9 / 84.7 / 0.78, higher on 17).

**Which part of the core.** The fits "with the core in" read its tracks and its ray crossings, the recipe neither.
Two first stages at the pin on our 12 GB card (28 November; seed 1, pair term, the recipe's override file) leave
out one of the two: with the tracks out and the ray crossings read (the published `store/`, uncut) the fit has
55.95 %, with every track read and the ray crossings out 55.84 %; the recipe's first stage on that card had
56.02 %. On the lines they lie nearly as close to the recipe as its seeds to each other: no line is more than 4.1
and 2.8 points from any of the recipe's five first stages (those among themselves: at most 2.3), and up to 33
from the fit with the core in. So either the team's track rule or our ray filter is enough, and the recipe did not
need both; what loses the lines above z 3000 is reading the core's tracks and its ray crossings together. On the
head of villa main (`ee9198c85`), with main's track rule on, the fit from the uncut store has 56.03 % (56.70 %
after two stages); with the core's ray crossings dropped as well, by a loader key we added for that one fit (not in
villa), 55.93 %; and without the track rule, both parts read, 44.09 %, with no line more than 4.4 points from the
pin's fit with the core in ("On villa main"). So the failure is not the pin's, and villa main's own key cures it.

The held-out patches do not rank these fits as the lines do. Every fit of ours with rays and no other input on
which they were measured has 78 to 82 %, the fits with the core in the most; the team's settings alone have 75 %,
the team's annotated fit 70 %.
The patches are grown automatically from surface tracks of the model whose tracks every fit here reads, the team's
too (an earlier set of them, by the dataset's README). The measure says how closely a fit follows those tracks
over a patch, not whether it keeps a sheet's number round the turn, and a lower share is not a worse fit: the fit
of every strip ("Reading the patches" below) follows the team's strips far better than the recipe (66 against
58 %, first stages) and has 73 % here. The team's store holds two kinds of patch: 4,000 such bands and about
131,000 strips built around fibres. On the bands the recipe's
first stage on villa main has 81 %, whether the team's fit read them (its own share: 75 %) or held them out (70 %).
On the strips, which the team's fit reads and the recipe has no like of, it has 58 % against 71 % ("On the team's
patches" below).

Along the lines the recipe's fit and the team's are nearer each other than either is to the lines
(`line_residual_agreement.py`). The residual the scorer bins (winding number with the turns taken out, minus the
line's median) has an rms of 0.36 windings for the recipe's two-stage fit and 0.35 for the team's fit; the rms of
their difference is 0.25, and per line the two residuals correlate at 0.78 (median; 0.70-0.82 for the 10th-90th
percentile of the 51 lines; 0.79 after the first stage). For the team's settings alone the correlation with the
team's fit is 0.63, with the core in 0.71. Between seeds 1 and 2 of the recipe it is 0.98 with an rms difference of 0.07,
and the same between its first stage and its two stages. Of the points, 72 % are within a quarter winding in both
the recipe's fit and the team's or beyond it in both; 51 % would be if the two fits' errors were unrelated.

Limits:

- The lines lie between z 1900 and 4400 and between radius 691 and 1,434 voxels; elsewhere only the team's winding
  anchors test the fit.
- Above z 4700 the fit lies one winding off between radius 300 and 700, in all four seeds. Anchor median, fit minus
  the anchor's number: +9.7 to +10.3 in every 100-voxel ring from 300 to 700 up to z 4500; from z 5000 up, +10.7 to
  +11.5 in the rings 300-600 and +9.7 to +10.3 in the ring 700-800 ("A pocket one winding off" below). With the core
  in, the same step starts near z 3000 and costs the lines above.
- From radius 700 outward the recipe counts fewer sheets than the anchors: anchor median +10.4 at radius 400-600,
  +9.9 at 700-800, +9.0 at 800-900, +7.5 at 1000-1100 (the same after one stage and after two). Summed outwards, the
  ray store is 3.7 windings short of the anchors by radius 1,125.
- Inside radius 230 the fit reads no ray crossing and no track with both ends there; only the normals and the tracks
  that cross that radius hold its windings there.
- All four seeds have both stages; seeds 3 and 4 ran their second on our 12 GB card, from the rented card's
  first-stage checkpoints. The figures show seed 1. Where a reading is of a first stage the text says so.

![Residuals along two hand-traced lines, four fits](figures/line_residuals_whole_scroll.png)
*Residual along lines 001006 and 001041 for four fits (the recipe: two stages). Not shown: the other 49 lines, seeds 2-4.*

![The anchor median per band of z, four fits](figures/anchors_by_height.png)
*Anchor median per 500 slices at radius 300-800; grey: the lines' heights. Not shown: radius beyond 800, spread, seeds.*

![The anchor median per ring of radius, four fits](figures/anchors_by_radius.png)
*Anchor median per 100-voxel ring, all heights pooled. Not shown: spread, height. The team's fit read its train
anchors.*

![The scan on the slice of line 001006 with the windings of two fits](figures/cross_section_z3149.png)
*Line 001006's slice (z 3149): whole windings of the recipe (green) and of the team's fit (pink); the zoom lies 770 to
1,190 voxels from the axis, where the recipe counts fewer sheets. Not shown: other heights and places.*

### Single windows

The ray settings were chosen on z 2500-3500 and the pair term on z 3500-4500. No setting was chosen on z 1560-2560 as
a window, but its nine lines are among the 51 on which the core was taken out. Lines <1/4 / <1/2 / jumps per 1,000
points (per turn); seed 1 and the window's own store unless said.

| fit | z 1560-2560: 9 lines, 25,734 points | z 2500-3500: 32 lines, 91,789 points | z 3500-4500: 14 lines, 36,830 points |
|---|---|---|---|
| the fitter's defaults, one stage of 30,000 steps | | 43.3 / 66.2 / 19.63 (0.79) | |
| the team's settings alone, two stages | 38.58 / 72.74 / 0.39 (0.684) | 49.41 / 80.29 / 0.25 (0.804); seed 2: 49.47 | 54.29 / 80.39 / 0.41 (0.82) |
| + rays, both terms at 36 (our first setting), two stages | not run | 5 fits: 55.75-56.39 / 84.3-85.0 / 1.0-1.2 (0.985-1.005) | 34.66 / 66.44 / 1.09 (1.03) |
| + rays, pair term, core in, first stage | 49.54 / 80.45 / 0.82 (0.884) | 55.27 / 84.42 / 0.63 (0.989) | 51.98 / 79.10 / 1.03 (0.953); seed 2: 35.16 / 64.88 / 1.00 (1.028) |
| the same, two stages | 50.00 / 80.62 / 1.20 (0.884) | 56.34 / 84.73 / 1.17 (0.985) | 52.98 / 79.61 / 1.76 (0.953) |
| + rays, pair term, core out, first stage (the one command) | 54.20 / 82.59 / 1.32 (0.916) | | |
| the same, two stages | 54.40 / 82.57 / 1.71 (0.920) | | |
| the team's annotated fit, same points | 56.11 / 83.91 / — (25,715 points) | 56.74 / 85.26 / 0.81 (1.015) | 54.25 / 82.71 / — (1.033) |

Each window fitted alone on the whole-scroll store, by seed: first stages, lines <1/4 in %, seeds 1 / 2 / 3 / 4 / 5,
with the range of the fits' windings per turn in brackets (`score/` on each run):

| window | core in, pair term | core out, pair term (the recipe's step 3) | core out, both terms at 36, seeds 1 / 2 |
|---|---|---|---|
| z 1560-2560 | 40.25 / 39.02 / 38.88 / 39.15 / 41.35 (0.96-0.98) | 54.86 / 51.75 / 54.80 / 54.61 / 53.98 (0.87-0.93) | 54.72 / 54.39 (0.89-0.92) |
| z 2500-3500 | 55.12 / 40.25 / 55.09 / 55.18 / 55.49 (0.98-1.00; seed 2: 1.07) | 42.88 / 49.39 / 49.97 / 52.48 / 48.47 (1.02-1.03) | 34.80 / 34.23 (1.04) |
| z 3500-4500 | 45.27 / 47.60 / 45.34 / 40.40 / 40.25 (0.95-0.99) | 52.68 / 52.97 / 53.10 / 53.36 / 53.03 (0.94-0.95) | 52.96 / 53.35 (0.95) |

Grid nodes within half a winding of the team's fit after one whole-number offset (`compare_with_reference.py`: every
25th slice, every 4th voxel, inside the scan's mask), %: all radii, then radius 0-400 / 400-700 / 700-1000 / beyond,
and the offset in brackets; where a cell has two numbers they are all radii and radius 400-700:

| fit | z 1560-2560 | z 2500-3500 | z 3500-4500 |
|---|---|---|---|
| the team's settings alone, two stages | 26.2: 0.7 / 63.7 / 22.5 / 1.3 (11) | 25.5: 14.0 / 65.7 / 15.9 / 1.1 | 22.6: 2.5 / 53.2 / 22.5 / 0.7 |
| + rays, both terms at 36, two stages | not run | four of the five fits (the fifth has no comparison): 41.9-44.5; the first, 43.1: 20.5 / 91.9 / 39.5 / 4.9 (9) | 37.5: 33.8 / 89.0 / 27.2 / 1.3 |
| + rays, pair term, core in, two stages | 49.3: 25.8 / 92.9 / 50.8 / 6.2 (9) | 44.1: 29.2 / 92.0 / 39.4 / 4.8 (9) | 43.2: 23.7 / 89.8 / 41.6 / 6.6 (10) |
| the same, first stage, seeds 1; 2 | | | 43.3; 90.1. Seed 2: 26.8: 3.3 / 69.7 / 22.2 / 0.7 (10) |
| the same, first stage, on the whole-scroll store, seeds 1; 2 | | | 42.6; 90.3. Seed 2: 42.8; 89.7 |
| + rays, pair term, core out, the whole-scroll store, first stage, seeds 1; 2 | | 41.7: 33.8 / 91.3 / 33.6 / 1.8 (10). Seed 2: 41.5: 31.3 / 91.4 / 33.9 / 1.8 (10) | 47.1; 91.4 (10) |
| the whole-scroll fit with the core in, first stage, seed 1 | 40.6; 80.1 | 31.0; 66.4 | 36.4; 89.8 |
| **the whole-scroll fit with the core out (the recipe), first stage, seed 1** | **48.7**: 36.9 / 95.0 / 46.1 / 2.7 (10) | **47.3**: 49.9 / 93.1 / 40.0 / 4.8 (10) | **47.8**: 48.5 / 91.9 / 44.1 / 6.8 (10) |

- **A single window depends on the seed and on the core.** On its own store, z 3500-4500 with the pair term and the
  core in gave 51.98 % with seed 1 and 35.16 % with seed 2, and the loss prefers the second state. On the
  whole-scroll store the core out lifts z 1560-2560 by 13 to 16 points (on the window's own store: 4.7) and z
  3500-4500 by 5 to 13, seed by seed, and its seeds lie within 0.7 points on z 3500-4500 and 3.1 on z 1560-2560. z
  2500-3500 fitted alone goes the other way: 55 % with the core in for seeds 1, 3, 4 and 5 (seed 2: 40 %), 43 to
  52 % with the core out and 34 to 35 % with both ray terms, each core-out fit counting 2 to 4 % too many windings
  per turn along the lines. The whole-scroll recipe scores those same 32 lines at 57 % (below).
- **Between radius 400 and 700 the fits with rays lie on the team's surfaces under one offset**: 89-95 % of the nodes
  wherever measured above, but the seed-2 window fit (69.7 %) and the whole-scroll fit with the core in (66.4-89.8 %).

The same lines in the whole-scroll fits (each window's lines whole and pooled, <1/4 / <1/2; the team's from its
published per-line counts):

| lines with points in | the team's settings alone, two stages | + rays, core in, first stage | the recipe, first stage, seeds 1; 2; two stages (seed 1) | the team's annotated fit, two stages |
|---|---|---|---|---|
| z 1560-2560: 9 lines, 27,711 points | 35.22 / 71.64 | 57.42 / 86.33 | 56.62 / 85.01; 57.11 / 85.46; **57.16 / 84.95** | 58.01 / 86.67 |
| z 2500-3500: 32 lines, 95,431 points | 47.09 / 78.77 | 46.95 / 76.92 | 56.87 / 86.01; 56.83 / 86.06; **57.91 / 86.43** | 57.48 / 86.29 |
| z 3500-4500: 14 lines, 41,150 points | 52.55 / 79.72 | 27.65 / 58.81 | 53.10 / 81.67; 53.53 / 81.68; **54.79 / 82.52** | 55.54 / 84.53 |

On z 2500-3500 the whole-scroll fit follows the window's lines far better than the recipe's fits of that window alone
(43 to 52 %). On z 1560-2560 the single fits (51.7 to 54.9 %) lie 1.8 to 5.4 points under the whole-scroll first
stages of seeds 1 and 2; on z 3500-4500 (52.7 to 53.4 %) they are within 0.9 of them. The whole-scroll numbers pool
whole lines, the window fits' the points inside the window.

### What each step adds

Lines within a quarter winding (the team's line scorer), per turn in brackets, seed 1 unless said. Each row is the row
above with one step added, but for "one part of the core read again", which is the recipe with one part read (the
row after it builds on the recipe); where a cell says "first stage" or names another store, the rows are not like
for like.

| change | whose | z 2500-3500 | z 3500-4500 | whole scroll | what it does |
|---|---|---|---|---|---|
| the fitter's defaults → the team's settings | team | 43.3 → 49.41 % (0.79 → 0.804); jumps per 1,000 19.63 → 0.25 | 54.29 % (0.82) | 47.14 % (0.797) | jumps across sheets almost gone; too few windings per turn |
| + rays, both terms at 36 | ours: the store without annotation (loss and model: the team's) | 55.75-56.39 % (0.985-1.005) | 34.66 % (1.03) | 39.96 %, first stage (1.006) | the count along the lines right; z 3500-4500 lost with seed 1 |
| + the core out, radius 230 (still both ray terms): no track with both ends there, no ray crossing there | the rule for the tracks and the radius: the team's (the pin lacks the rule; our filter applies it); leaving out the ray crossings: ours; with the pair term either alone is enough (two rows down) | first stage, whole-scroll store, seeds 1 / 2: 34.80 / 34.23 % (1.036 / 1.035) | first stage, whole-scroll store, seeds 1 / 2: 52.96 / 53.35 % (0.947) | 56.35 %, first stage (0.955) | the whole scroll in one fit: the lines above z 3000 are kept; z 2500-3500 fitted alone is lost |
| the pair term in place of both terms (the recipe) | ours | core in: 56.34 % (0.985); core out, first stage, whole-scroll store, five seeds: 42.88-52.48 % (1.02-1.03) | core in: 52.98 % (0.953), seed 2, first stage: 35.16 %; core out, first stage, whole-scroll store, five seeds: 52.68-53.36 % (0.94-0.95) | core in, first stage, seeds 1 / 2: 43.64 / 44.66 % (0.984 / 0.987); core out: 55.89 / 56.00 %, first stage (0.954), 57.01 / 56.89 % after two stages | on the whole scroll with the core out it changes nothing (55.9-56.0 against 56.35 %); with the core in it gained 4 points; on z 2500-3500 fitted alone with the core out it kept 8 to 18 points more than both terms |
| one part of the core read again (the pin, our 12 GB card, seed 1): its ray crossings (the published `store/`, uncut); its tracks (every track; `store_core230/`) | the measurement: ours | not run | not run | first stages: 55.95 % (0.954); 55.84 % (0.951). On the head of villa main (`ee9198c85`), first stage: 56.03 % with main's track rule on and the core's ray crossings read, 55.93 % with them dropped as well by our loader key (not in villa), 44.09 % with the track rule off and both parts read | nothing: leaving out either part is enough; only the fit that reads both (43.64 % at the pin, 44.09 % on villa main) loses the lines |
| + the team's automatic patches in place of nearly all the tracks, as the team's fit reads them (villa main, where the recipe has 56.88 %; not part of the one command) | the patches and the way of reading them: the team's | not run | not run | 56.20 / 56.00 % after two stages, two seeds (0.958 / 0.962); the same without the rays: 51.38 % (0.839) | 0.7 and 0.9 points under the recipe on main within a quarter winding, 1.2 and 1.0 over it within half, a quarter and a sixth of its jumps; the automatic strips followed within 1.0 and 1.6 points of the annotated fit; the rays are worth 4.8 and 4.6 points of the line score, all of it on the 21 lines of series A, where the fit without them counts 0.70 windings per turn |

## Run it

### What it needs

- Linux, an NVIDIA card (12 GB is enough for a window of 1,000 slices and, with nothing else on the card, for step 3
  of the whole scroll from our ray store, which peaks at 11.4 of 12.0 GiB at the end of each stage; steps 1 and 2 of
  the whole scroll ran on a rented RTX 4090), `nvidia-smi`, GNU time as `/usr/bin/time`, `flock`, `curl`, `git`,
  `uv`, `python3`, and this repository with its environment (`uv sync` at its root).
- villa at commit `5a4388f`, with the environment of `spiral-fitting/` and the winding model's code in `vesuvius/src/`:
  ```bash
  git clone --filter=blob:none --sparse https://github.com/ScrollPrize/villa
  cd villa && git checkout 5a4388f && git sparse-checkout set spiral-fitting vesuvius/src
  cd spiral-fitting && uv sync
  ```
- The winding model, `ckpt_final.pth` (146,441,803 bytes, SHA-256
  `805a868c5ef518e4edb567ac2ddc63dfbf870f21b1164ae1642baa1781ad8f02`), by `curl` or by `hf` (the command line of the
  `huggingface_hub` Python package):
  ```bash
  curl -fL -o <folder>/ckpt_final.pth https://huggingface.co/scrollprize/winding_model_9um/resolve/main/ckpt_final.pth
  hf download scrollprize/winding_model_9um --local-dir <folder>
  ```
- A `fit_spiral.py` dataset: `spiral-scroll.json` (with the winding sense), `umbilicus.json` (the hand-placed axis),
  `tracks/` and `lasagna_inputs/` (the packed normals and gradient magnitude). `fetch_dataset_PHerc0332.sh <folder>`
  builds the one of PHerc. 0332 from the team's
  [spiral dataset](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/). It and
  `score/fetch_team_scorer.sh` fetch each file on one connection and do not fetch again a file that is in place (with
  the right SHA-256, where the script has one): on a slow route to that server, bring the large files (the track
  store, 1.30 GiB; the packed normals, 1.03 GiB; the gradient magnitude, 0.52 GiB; with `FETCH_CHECKPOINT=1` the
  team's checkpoint, 1.43 GiB) to their paths first with any downloader (`DRY=1` prints every URL and target).
- The masked scan's URL, the fit level and the voxel size at that level (PHerc. 0332: `U` below, level 2, 9.596 µm);
  for scoring, the team's scorer and truth (`score/fetch_team_scorer.sh`). The scripts read `VILLA`, `WINDCON` (this
  repository), `MODEL` (`ckpt_final.pth`) and `TEAM_DIR`, and stop, naming them, while one they use is unset.

| step: the whole of PHerc. 0332 on a rented RTX 4090, beside other fits (the last row: alone on our 12 GB card) | size | time | memory |
|---|---|---|---|
| 1. the team's settings, two stages (25,000 steps) | | 7,673 s of fitting (04:48-07:53 UTC) | card peak 12.3 GiB (12,629 MiB), other fits included |
| 2. the ray store; the core filters at radius 230 | 106,684 slabs (the model's input blocks, each seeded on a sheet of the first fit), 249,953 rays, 3,555,865 crossings; a second track store of 2.5 GiB | 07:53-10:18 UTC, 10 slabs per second at its start; 40 s for the tracks | |
| 3. the fit with rays, first stage (10,000 steps) | 0.39 GB per whole-scroll checkpoint | 4,464 s beside five other fits | host memory peak 8.1 GiB (GNU time); while training about 3.6 GB of the card and 4.8 GiB of host memory under NVIDIA MPS (sampled by hand, no file) |
| 3 again, both stages, from our ray store, alone on a 12 GB RTX 4070 SUPER ("From our ray store" below) | the store's tar: 71 MB | 5,037 s, then 8,228 s | card 3.4 GiB (3,480 MiB) while training and up to 11.4 GiB (11,662 MiB) of its 12.0 for 1.5 s at the end of each stage (sampled every 0.5 s); host memory peak 8.4 GiB (GNU time) |

The three steps to that first stage took 6.7 hours of the rented card (3.1, 2.4 and 1.2 hours) while other fits shared
it: about $2.40 at $0.36 an hour if all of the card is counted. Alone on that card the second stage of a whole-scroll
fit ran at 3.3 steps a second.

### One command

```bash
export VILLA=<villa checkout> WINDCON=<this repository> MODEL=<folder>/ckpt_final.pth TEAM_DIR=<team folder>
A=$WINDCON/experiments/annotation_free
U=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0332/volumes
U=$U/20251211183505-2.399um-0.2m-78keV-masked.zarr                      # the masked scan of PHerc. 0332
bash $A/score/fetch_team_scorer.sh $TEAM_DIR                            # the team's scorer and truth, for SCORE
export SCROLL_KEYS=$A/configs/scroll_PHerc0332.json SCORE="bash $A/score/score332_team.sh {dir}"
bash $A/annotation_free_fit.sh <dataset> <out> $U 2 9.596 1560 2560     # one window of 1,000 slices
bash $A/annotation_free_fit.sh <dataset> <out2> $U 2 9.596 690 8395     # the whole scroll
```

Arguments: the dataset, an output folder, the masked scan's URL, the fit level, the voxel size in µm at that level,
the z range. `DRY=1` prints every command and writes nothing. Exit 0: the fit with rays has finished; 1: not finished,
call again; 2: wrong arguments or settings; 3: a step gave up or was refused. After a stop the same call resumes each
fit from its newest autosave (every 1,000 steps), the store from its last part of 512 slabs. It writes `<out>/configs/`
(the override files), `<out>/runs/team_s1_Va/`, `team_s1/` (step 1), `<out>/store_team_s1/` (the store, the mask shell,
`store_core230/`, `tracks_core230/`, `dataset/`) and `<out>/runs/rays_team_s1_Va/`, `rays_team_s1/` (step 3, scored).

The window call made the z 1560-2560 rows above: the core-in rows when keeping the core was the default (now
`CORE_RADIUS=0`), the core-out rows from the same step 1 and store (54.20 % after the first stage, 54.40 % after two).
The command scores the end of each run; a first-stage row is `bash $A/score/score332_team.sh
<out>/runs/rays_team_s1_Va`. Run once more on 23 November from a fresh clone of this repository on another rented
RTX 4090, by this section as it stands, the window call gave 38.90 / 72.62 / 0.43 for step 1 (above: 38.58 / 72.74 /
0.39) and 54.31 / 82.72 / 0.97, then 54.36 / 82.49 / 1.63 for the fit with rays (54.20 / 82.59 / 1.32, then 54.40 /
82.57 / 1.71), in 2 hours 48 minutes beside two whole-scroll fits.
The whole-scroll recipe rows: steps 1 and 2 of this command, then step 3's two stages with the same settings in a
queue on the rented card (55.89 % after the first stage, 57.01 % after two).

### The single commands

```bash
C=$A/configs; O=<out>; R=$O/runs; Z="z_begin=1560 z_end=2560 optimizer_random_seed=1"
# 0. the override files: the team's two stages, without and with the eight keys of rays_pair36.json
for s in Va Vb; do
  python3 $A/compose_overrides.py $O/configs/team_s1_$s.json $C/team_fit_$s.json $C/scroll_PHerc0332.json --set $Z
  python3 $A/compose_overrides.py $O/configs/rays_team_s1_$s.json $C/team_fit_$s.json $C/rays_pair36.json \
    $C/scroll_PHerc0332.json --set $Z
done
# 1. the fit the store is seeded on: the team's settings, tracks and normals, two stages
bash $A/fit_two_stage.sh team_s1 <dataset> $R $O/configs/team_s1_Va.json $O/configs/team_s1_Vb.json - -
# 2. the ray store, the mask shell, the core filters (CORE_RADIUS, default 230) and the dataset with all of them
bash $A/store_from_fit.sh $R/team_s1 $O/store_team_s1 $U 2 9.596
# 3. the fit with rays, from scratch, on that dataset
bash $A/fit_two_stage.sh rays_team_s1 $O/store_team_s1/dataset $R $O/configs/rays_team_s1_Va.json \
  $O/configs/rays_team_s1_Vb.json - -
```

`fit_two_stage.sh` runs stage 1 in `<runs>/<run>_Va` and stage 2 from its end in `<runs>/<run>`, an optional
`<runs>/<run>/pre.sh` first and the scoring last; three failures of a stage give the run up (a stop is not one). A
scoring that exits 0 writes `SCORED`; a failed one is a line in `score_failures`, and the next call scores again, up
to three failures.
`store_from_fit.sh` waits for the seed fit, fetches the scan rows of its z range, builds the store and the shell as
`rays_for_scroll.sh` does, takes the core out and repairs what a stop leaves half-written.

### From our ray store

Steps 1 and 2 are 5.5 of the 6.7 hours above. For the whole of PHerc. 0332 they can be skipped: the ray store they
made is a release asset of this repository,
[`PHerc0332_whole_scroll_ray_store.tar`](https://github.com/praysimanjuntak/windcon/releases/download/annotation-free-0332/PHerc0332_whole_scroll_ray_store.tar)
(70,973,952 bytes): `store/`, `store_core230/` and the mask shell of the whole-scroll rows. `dataset_from_store.sh`
makes the rest, the track store without the core's tracks (2.5 GiB, from the team's tracks in half a minute) and
the dataset folder; neither the winding model nor the scan is read. With villa set up as in "What it needs":

```bash
export VILLA=<villa checkout> WINDCON=<this repository> TEAM_DIR=<team folder>
A=$WINDCON/experiments/annotation_free; C=$A/configs; O=<a new output folder>; R=$O/runs
bash $A/score/fetch_team_scorer.sh $TEAM_DIR                  # the team's scorer and truth
bash $A/fetch_dataset_PHerc0332.sh <dataset>                  # the team's tracks and normals
T=PHerc0332_whole_scroll_ray_store.tar
curl -fLO https://github.com/praysimanjuntak/windcon/releases/download/annotation-free-0332/$T
echo "07e2a6231eeffcc5008b5962a26de08908bfc9f53af85ab00bdcf5c6a8958b0b  $T" | sha256sum -c
mkdir -p $O/store_team_s1 && tar xf $T --strip-components=1 -C $O/store_team_s1
bash $A/dataset_from_store.sh <dataset> $O/store_team_s1      # tracks_core230/ and dataset/
Z="z_begin=690 z_end=8395 optimizer_random_seed=1"
for s in Va Vb; do
  python3 $A/compose_overrides.py $O/configs/rays_team_s1_$s.json $C/team_fit_$s.json $C/rays_pair36.json \
    $C/scroll_PHerc0332.json --set $Z
done
bash $A/fit_two_stage.sh rays_team_s1 $O/store_team_s1/dataset $R $O/configs/rays_team_s1_Va.json \
  $O/configs/rays_team_s1_Vb.json - "bash $A/score/score332_team.sh {dir}"   # step 3, scored at its end
```

Run that way on 27 November from a fresh clone of this repository, alone on a 12 GB RTX 4070 SUPER, the two stages
took 1.4 and 2.3 hours and scored 56.02 / 84.82 / 0.74, then 56.89 / 85.16 / 1.26 (on the rented card, where the
store was made: 55.89 / 84.69 / 0.78, then 57.01 / 85.15 / 1.20). That run unpacked a first build of the tar
(SHA-256 `0c2b46b2…`): the same store files, another `README.txt`.

Either part of the core can be read again. With `<dataset>/winding_inference` pointing at `store/` in place of
`store_core230/` (the tracks still from `tracks_core230/`), the first stage on the same card has 55.95 / 84.81 /
0.68; with `store_core230/` and the dataset's own tracks, every one of them, 55.84 / 84.67 / 0.72 (the recipe on
that card: 56.02 / 84.82 / 0.74). On the head of villa main (`ee9198c85`), with main's track rule on, `store/`,
uncut, has 56.03 / 84.71 / 0.79 after its first stage and 56.70 / 84.95 / 1.21 after two; with that key left at
its default 0 it has 44.09 / 74.30 / 0.58 ("On villa main"). With the uncut store, set
`track_inner_exclusion_radius`.

### Settings

| setting | default | what it does |
|---|---|---|
| `SEED_FIT` | `team` | the fit the store is seeded on: `team` (the team's settings with `SCROLL_KEYS`, two stages) or `defaults` (the fitter's defaults: tracks, normals and the gradient magnitude, which its density term reads at the pin's weight 12; one stage of 30,000 steps, named `defaults_s1`; its rays start at winding 10) |
| `RAYS` | `rays_pair36` | the keys the fit with rays adds, a file of `configs/`: `rays_pair36` (the pair term at 36, the adjacent-crossing term off) or `rays_w36` (both terms at 36, our first setting); with the core out the two score alike on the whole scroll (55.9-56.0 and 56.35 %, first stages) |
| `CORE_RADIUS` | 230 | voxels of the fit level: the fit with rays reads no track with both ends nearer the axis (the rule of villa main's `track_inner_exclusion_radius`, 230 in the team's settings for PHerc. 0332) and no ray crossing nearer; with the pair term either alone is enough (first stages: 55.95 % with the crossings read, 55.84 % with those tracks read, 55.89 % with neither read, 43.64 % with both read; not run with `rays_w36`); 0 reads both; step 1 reads every track |
| `SEED` | 1 | `optimizer_random_seed` of both fits |
| `SCROLL_KEYS` | none | a JSON file of per-scroll keys added to the team's settings (steps 1 and 3); PHerc. 0332: `configs/scroll_PHerc0332.json` |
| `SCORE` | `-` | a command run once after each fit, with `{run}` and `{dir}`; PHerc. 0332: `bash $A/score/score332_team.sh {dir}` |
| `MIN_FREE_MIB`, `POLL`, `STEP`, `VC_SHIM_DEVICE`, `PREFETCH`, `PREFETCH_THREADS` | 6000, 60, 9.6 / voxel size, `cuda`, 1, 24 | read by `store_from_fit.sh`: the card memory (MiB) the build waits for, seconds between looks, the model's sampling step in voxels, its device; whether and with how many threads to fetch the scan rows of the z range before the build |

The fit settings are the files of `configs/`: `team_fit_Va.json`, `team_fit_Vb.json` (the team's settings that exist at
the pin, and our inputs: tracks and normals on, all patch, fibre, point collection, shell and store inputs off),
`rays_pair36.json` (our eight ray keys: the pair term at 36, the adjacent-crossing term at 0, 36 in `rays_w36.json`, the
mask shell an input of the ray terms only, no gradient magnitude), `scroll_PHerc0332.json` (the team's per-scroll keys),
`baseline_defaults.json` (the fitter-defaults fit of `SEED_FIT=defaults`) and `team_count_PHerc0332.json` (the team's
count keys: `shell_outer_winding_idx` 62, a gap expander of 70 windings, 20 voxels per winding at the start; checked
against the team's files, used by no fit of the recipe). `check_configs.py --published ../../results/annotation_free`
reads the override files of the runs in the result files (147 files; not those of the clean-checkout test) and names
the composition of `configs/` it equals, the z range and the seed aside: 101 do; the other 46, files of 24 runs,
have another input or setting (anchors, the team's graph patches, the density term, the shell at 66 windings,
villa main's keys, the team's patch keys, no rays, every track kept, the loader key we added for one fit) and are
listed with the keys that differ.
`--villa $VILLA` adds villa's `Config` check, `--team <stage 1> <stage 2>` the team's published override files;
`check_configs.py <folder>...` checks our queues' config files by name. At the pin the core is not a key: the core
filters take it out of the dataset the fit with rays reads (`store_core230/`, `tracks_core230/`, recorded in
`<dataset>/CORE_RADIUS`), so the recipe's stage 1 has the same override file as the fit with the core in and as the
two fits that read one part of it. On villa main the tracks' part is a key, `track_inner_exclusion_radius`.

### Stopping, scoring, the queue

To stop a fit or a store build, send SIGINT to its python process (`kill -INT <pid>`): exit 130, a stop, not a failure;
the same command resumes it. Under NVIDIA MPS never TERM or KILL one fit: that can end every other fit on the card.

```bash
bash $A/score/fetch_team_scorer.sh $TEAM_DIR   # the team's scorer and truth; FETCH_CHECKPOINT=1 adds its checkpoint
bash $A/score/score332_team.sh <run dir>       # <run dir>/scores: lines_<run>.json, anchors_<run>.json, team_<run>.tsv
bash $A/score/score332_all.sh <run dir>        # the same, and vs_team_<run>.md beside the team's published fits
```

`queue/fit_queue.sh [--dry-run] <list file>` runs several `fit_two_stage.sh` calls (one per line) on one card: at most
`QUEUE_WIDTH` (default 2), and only while `MIN_FREE_MIB` (default 4000) and `MIN_HOST_MIB` (default 14000) are free.

### Measure it

The measurements and figures of this README, each from a finished run, on the CPU, through the same `VILLA`,
`WINDCON` and `TEAM_DIR` (`FETCH_CHECKPOINT=1` for the team's checkpoint, `FETCH_HELDOUT=1` for its held-out
patches); `DRY=1` prints the commands.

```bash
bash $A/score/compare332.sh <run dir> <out> 1560 2560   # beside the team's fit: lines, anchors, the dense grid of
                                                        # z 1560-2560; local_agreement.py and ring_count_by_height.py
AGAINST=<run dir 2> bash $A/score/compare332.sh <run dir> <out> 1560 2560   # also fit against fit, no truth
# CACHE=<folder> keeps the grids between calls (the team's fit on a window takes about 7 minutes the first time);
# for AGAINST, compare <run dir 2> first, with the same CACHE
bash $A/score/anchors332.sh <run dir> <out>              # the anchors by height: zone 300-800, and every ring
bash $A/score/residuals332.sh <out>.json team $TEAM_DIR/checkpoints/MSEM6_s1.ckpt recipe <run dir>  # residuals
bash $A/score/heldout332.sh <run dir> 690 8395 <out>     # the team's held-out patch measure
bash $A/score/render332.sh <run dir> <out> 3100 3150     # the scan on whole windings of the fit, z 3100-3150 (the
                                                        # default, z 2500-3500, reads about 15 GB of the scan);
# its figures, one --fit per row, top first:
#   $VILLA/spiral-fitting/.venv/bin/python $WINDCON/experiments/spiral_fit/plot_render_windings.py --out-dir <out> \
#     --every-dir <out> --fig-dir <figures> --fit <run>="<the words for its row>" [--fit ...]
bash $A/score/figures332.sh <out> <recipe run> <tracks-only run> <core-in run>   # this README's seven whole-scroll figures
```

The other tools of `../winding_inference` (`store_vs_lines.py`, `count_profile.py`, ...) run through its `run.sh`
with `VILLA` and `WINDCON` set. The measurements on all of the team's patches ("On the team's patches") need villa
main and the team's object store (16.7 GB) and have their own folder and commands:
[`../spiral_fit/patch_zones/`](../spiral_fit/patch_zones/).

## How it was measured, and what each measure sees

- **The team's line scorer.** It sees whether a fit's surface stays on one sheet along a traced line; it is blind to
  sheets missing beside the line and to a slow drift. On z 3500-4500 the team's settings alone score 54.29 %, as the
  team's fit (54.25 %), with 22.6 % of the grid on its surfaces; our first ray setting has the count (1.03 per turn),
  scores 34.66 % and lies nearer it (37.5 %).
- **The team's held-out patches** (`heldout_patches.py`). It sees whether a fit keeps a band (median 537 slices tall
  and 52° round the turn) on one of its windings to within 6 voxels. The bands are grown automatically from the
  surface tracks, so it rewards following the tracks, and it is blind to the numbering round a turn: the whole-scroll
  fit with the core in has 82.1 % and 40 % of the line points. It moves with the count: on z 2500-3500 the team's
  settings have 74.1 %, with the shell set at 66 windings 85.4 %, with rays 87.3 %; the team's fit 70.6 %. And it
  falls when a fit reads the team's strips, which lie 1 to 3 voxels outward of the bands in every fit (the fit of
  every strip: 80.7 to 72.7 % after one stage, 79.1 to 74.3 % after two; the fit of the automatic patches 74.8 %
  after two); the fit of the bands and one tracer has 81.3 %.
- **The team's strips** (main's own pass over its store, the same test; `patch_zones/`). They see whether a fit
  keeps a strip built around a fibre on one winding to within 6 voxels; by count about half of them run up the scroll
  and half round it. They are an input of the team's fit and not of the recipe; six fits of ours read all or part
  of them (five settings, one with two seeds; "Reading the patches").
- **Windings per turn** (`line_windings.py`). It sees the count along the lines (the team's fit: 1.015 on z
  2500-3500), not where sheets go missing: the recipe has 0.954 per turn on the whole scroll and 0.78 fit windings per
  true winding in the anchors' true windings 40-70.
- **The dense comparison with the team's fit** (`compare_with_reference.py`; `local_agreement.py --by-angle` per ring
  and sector, `--by-height` per grid slice). It sees surfaces everywhere in a window, not which fit is right. The
  recipe's middle zone (radius 400-700) sits at one offset at 89-96 % of the nodes of every grid slice from z 1572 to
  3412 (first stage); with the core in: 86 % at +9 at z 1572, 47 % / 53 % at +9 / +10 at z 2712, 89 % at +10 at z
  3412.
- **The anchors by radius and by height** (`anchor_windings.py --height 500 --zones 0 300 800`, and
  `--zones 0 230 300 400 500 600 700 800 1000` for every ring; `score/anchors332.sh` makes both; the team's 24,452
  anchor points, absolute winding numbers the dataset derives from its network of hand-annotated fibres). With
  truth, only they see missing sheets and steps along z over the whole height; they are blind to the spread in a
  band (in the bands from z 500 to 5000 the recipe has 50-84 % of a band's anchors within half a winding of its
  median, the team's fit 88-96 %), and the team's train anchors were inputs of its fit.
- **Fit against fit by height** (`local_agreement.py --by-height`, one of our fits as the reference). It sees steps
  along z with no truth, not which fit is right: on z 3500-4500 the seed-2 pair-term fit and our first setting's fit
  are the same state slice by slice.

## Where it fails

**From radius 700 outward** both the fit and its ray store count fewer sheets than the anchors. The recipe's
anchor median per ring, after two stages: +10.4 at radius 400-600, +9.9 at 700-800, then +9.0, +8.2 and +7.5 at
1000-1100 (the first stage within 0.02 of each; the team's settings alone: from +12.2 to +6.6). The store, windings
per 100 voxels of radius against the anchors' (`count_profile.py --anchors`):
6.52 / 7.15 at 700-725, 6.65 / 7.52 at 800-825; summed outwards, 1.0 winding short by radius 725, 3.7 by 1125. It counts
two successive turns of a traced line, crossed by one ray, as one winding at 57-63 % where they lie under 8 voxels
apart, 96-98 % at 8-16, 64-91 % at 16-25, 41-47 % at 25-40 (`store_vs_lines.py`). Sheets under 8 voxels apart are often
read as one, and sampling at 4.8 µm in place of 9.6 did not separate them.

![The recipe's winding number minus the team's, by ring and sector](figures/by_ring_and_sector_whole_scroll.png)
*The recipe (two stages) minus the team's fit per ring and 45° sector, less its value at 400-700. Not shown: spread, z
above 3500.*

**The core.** Inside radius 230 the recipe reads no ray crossing and no track with both ends there (121,004 of 3,555,865
crossings, 3,901 of 249,953 rays, 42,307 of 1,372,687 tracks dropped). Its windings there are free: anchor median +8.1
at radius 100-200, +9.2 at 200-300 (two stages). With ray crossings left out to radius 400, one fit of z 3500-4500
scored 26.74 %.

**A pocket one winding off.** Above z 4700 the recipe's numbering between radius 300 and 700 is one winding higher
than in the rest of the scroll. Anchor median, fit minus the anchor's number, per 100-voxel ring and 500 slices
(`anchor_windings.py --height 500 --zones 0 230 300 400 500 600 700 800 1000`); the ranges hold for the first stages
of all four seeds and for the two-stage fit:

- up to z 4500: +9.7 to +10.3 in each of the four rings from 300 to 700;
- from z 5000 up: +10.7 to +11.5 in the rings 300-600 (and in the ring 600-700 up to z 6000), while the ring 700-800
  stays at +9.7 to +10.3;
- z 4500-5000 is the transition (+10.4 to +10.8 in the rings 400-600).

So above z 4700 the fit counts one sheet more than the anchors inside radius 400 and one fewer between radius 600
and 800. The four seeds agree within 0.45 in every cell of the rings 400-800 (seeds 1 and 2 within 0.25); in the
ring 300-400 they differ by up to 0.8.

![The anchor median per ring and band of z, three fits](figures/anchors_by_ring_and_height.png)
*Anchor median per ring and 500 slices; colour: minus each panel's zero (its median over rings 300-700, z 1000-4500).
The recipe's fit has two stages, the core-in fit one (seed 1 both). Not shown: the spread in a cell, true ring widths,
cells under 20 anchors. The team's fit is 0 everywhere.*

Inside the pocket the fit still follows the team's surfaces locally (first stage): on z 5500-6500, radius 400-700,
95 % of the grid nodes are within half a winding of a locally constant difference to the team's fit, and 69 % lie
within a quarter winding of one of its surfaces, whatever its number. The team's fit has the same number of windings
inside radius 300 at the two heights compared (11.82 at z 3500-4000, 11.65 at z 5500-6400, averaged round the turn;
`ring_count_by_height.py`); ours, after its first stage, has one more at the upper (21.22, then 22.05), inside
radius 300: the core it does not read and the first ring outside it. With the core in, the same happens from z 3000
(rings 400-700: +9.0 to +9.35 up to z 2000, +9.9 to +10.2 from z 3000 to 6500, up to +10.9 above z 7000), its outer
edge near
radius 700 lies among the hand-traced lines, and from z 3400 up that fit's lines fall to 21-39 %, with either seed. The
team's settings alone keep +11.6 to +12.3 in the rings 400-700 up to z 6500 and read +12.6 to +13.1 in the rings 400-600
above.

A second start (one fit) moved the fault and did not remove it. From a start spiral with the store's count profile
(looser in the core; `profile_start.py`) the fit keeps one offset in the rings 300-600 from z 500 to 7500 (+5.6 to
+6.3) and is one winding lower beyond radius 700 above z 4500; the change begins near z 3800 and costs the eight lines
from there up (35-49 % against 47-60 %; 53.36 % over all lines). Ring by ring the two fits differ by 4.0 windings
below z 4000 and by 5.0 from z 5000 to 6500, at every radius from 300 out: the same radial structure, with one more
winding of difference in the core above z 4700. So above z 4700 both fits lose one winding against the anchors
between radius 600 and 800; the default start keeps the outer rings in step with the heights below, the profile
start the inner ones.

**The second stage kept what the first settled**, in the twelve fits at the pin that have both: it added 0.2 to 1.1
points. It freezes the coarse flow field (`model_flow_field_low_res_lr_scale` 3.0, then 0.0): lines <1/4, first
stage → two stages, the whole scroll with the recipe 55.89 → 57.01 % and, with seeds 2 to 4, 56.00 → 56.89 %, 55.95
→ 56.75 % and 55.95 → 56.83 % (the anchors by height unchanged, the pocket with them; seed 1 again from the
published ray store 56.02 → 56.89 %), z 1560-2560 with the core out 54.20 → 54.40 % and with the core in 49.54
→ 50.00 %, z 2500-3500 55.27 → 56.34 % (the team's settings alone 48.85 → 49.41 %), z 3500-4500 51.98 → 52.98 %
(both terms with a Huber delta 52.18 → 53.01 %), the whole scroll with the team's settings alone 46.98 → 47.14 %. On
main the window fit gained 1.2 points and the whole-scroll fit 0.8 (0.7 on the head of villa main, from the uncut
store); the team's own annotated fit gains 2.6.

**Two states of a window.** On z 3500-4500, same settings and store, seed 1 keeps the lines (51.98 %) and seed 2 does
not (35.16 %; nodes within half a winding of the team's fit at radius 400-700 / 700-1000: 90.1 / 41.8 % against 69.7 /
22.2 %). The loss prefers the state the lines dislike: its mean over steps 7,000-9,800 is 83.34 for seed 1 and 81.71 for
seed 2 (ray pairs 10.04 and 9.45; the track terms equal), so the total loss does not pick the first. Our first setting
(both terms at 36) scored 27.6 and 34.7 % in its two fits of this window (seed 1, two machines; 35.0 % with rays in the
first stage only); with seed 1 the pair term, and both terms with a Huber delta, kept the lines. The seed series on
the whole-scroll store ("Single windows") shows the same on another window: z 2500-3500 with the core in has 55.1 to
55.5 % with four seeds and 40.25 % with seed 2, which counts 1.07 windings per turn along the lines. With the
core out no seed of z 1560-2560 or z 3500-4500 fell out of its group (51.7 to 54.9 % and 52.7 to 53.4 %).

**The absolute numbering.** No fit of ours carries the team's winding numbers. After the best whole-number offset the
whole scroll's anchors (held 3,522 / train 20,930 records, none an input of ours) are within tolerance at 36.7 / 28.1 %
for the team's settings alone (two stages), 40.9 / 29.0 % with the core in (first stage), 38.1 / 34.8 % for the
recipe (first stage; 38.1 / 34.6 % after two); the team's fit, as defined, 83.3 / 94.4 %.

The anchors of a few annotated fibres bring the numbering to within one winding of the team's and cost the lines.
Added to the recipe on the whole scroll (first stages; 535, 1,970 and 5,408 records of 5, 15 and 40 of the team's 172
training fibres):

| | the recipe | + the anchors of 5 fibres | + of 15 fibres | + of 40 fibres | the team's fit (two stages; its first stage: lines 54.39 / 83.98, bands 68.0 %) |
|---|---|---|---|---|---|
| offset to the team's numbering | 10 | 1 | 1 | 0 | 0 |
| lines <1/4 / <1/2 | 55.89 / 84.69 | 48.13 / 77.43 | 50.32 / 79.15 | 47.04 / 77.52 | 56.97 / 85.81 |
| held-out bands on one winding | 80.2 % | 76.1 % | 75.6 % | 72.6 % | 70.3 % |
| held-out anchors right as defined; after one offset | 0.0; 38.1 % | 16.9; 40.9 % | 19.2; 54.1 % | 32.6; 32.6 % | 83.3; 83.3 % |
| anchors of the training fibres not given: as defined; after one offset | 0.0; 34.8 % | 18.1; 41.3 % | 23.0; 45.1 % | 47.7; 47.7 % | 94.4 % (all given to it) |
| a held-out fibre stays on one winding (its anchors within half a winding of the fibre's own median) | 79.5 % | 72.3 % | 76.1 % | 71.4 % | 85.6 % |

With 5 and with 15 fibres the pocket above z 4700 is gone (one offset of +1 from z 1000 to 6500); with 40 a step of
one winding remains from z 6000 up (rings 400-700: 0.0 to +0.5 up to z 5000, 0.0 to +0.9 between z 5000 and 6000, and
from +0.9 to +1.9 above). The fit's count along the lines rises from 0.954 to 1.02-1.04 per turn, and the ray store
counts fewer windings than the anchors from radius 700 out (above): the two inputs disagree there. On z 2500-3500 it
was the same with our first ray setting: lines 46.4 to 49.1 % with the anchors of 5 to 75 fibres against 56.0 %
without, and of the held-out anchors (the fit without anchors after one offset, the others as defined):

| annotated fibres whose anchors are added | none | 5 | 15 | 39 | 75 | 75, no rays | the team's fit |
|---|---|---|---|---|---|---|---|
| held-out anchors correct | 13.7 % | 39.1 % | 39.6 % | 46.0 % | 54.9 % | 56.9 % | 84.5 % |

## It reproduces

- **Two chains agree at 93 %.** With our first ray setting on z 2500-3500, two chains with different seed fits,
  stores and machines (a store seeded on a fitter-defaults fit on our 12 GB card; the one command on a rented RTX
  4090) put their surfaces on each other's, to a quarter winding whatever the numbering (`local_agreement.py`; two
  unrelated fits score 50 %), at 93.4 % of the grid nodes; the team's two seeds agree at 99.0 %, ours with theirs at
  63.5 %.
- **Line scores.** Our first ray setting, five fits on two machines and two seeds: 55.75-56.39 / 84.3-85.0 / 1.0-1.2.
  The pair term's first stage on z 2500-3500: 55.27 % on our card (the window's own store), 55.12 % on the rented card
  (the whole-scroll store), 54.65 % on villa main.
  The team's settings alone: 49.41 and 49.47 % (seeds 1 and 2) on our card, 47.34-47.58 % in the rented card's queue
  and 48.83 % in its one command; we have not found why the rented card's are lower.
- **Seeds of the whole scroll.** Four seeds of the recipe agree on the lines after the first stage: 55.89, 56.00,
  55.95 and 55.95 %, at most 2.3 points apart on any line, with the same anchors by height and the same pocket;
  after two stages 57.01, 56.89, 56.75 and 56.83 %, at most 2.2 points apart on any line, anchors and pocket as before.
  The residuals of seeds 1 and 2 along the lines correlate at 0.98. Fit against fit by the same test, those two lie on
  the same surfaces at 98.1 % (z 1560-2560), 98.3 % (z 2500-3500), 95.0 % (z 4500-5500) and 95.5 % (z 5500-6500) of
  the grid nodes; between radius 400 and 700 at 99.5, 99.8, 95.7 and 99.3 %, there with the same winding numbers
  (one winding apart at up to 8 % of a slice's nodes on z 4500-5500 and up to 3 % on z 5500-6500, at under 0.2 %
  below), so the pocket above z 4700 is the same in both.
  Inside radius 230, which the fit does not read, 61 to 97 %. With the core in the two seeds repeat as well: 43.64
  and 44.66 %, within 5 points per line.
- **From the published store, on our 12 GB card.** Step 3 with seed 1 again, from the ray store's tar and a fresh
  clone ("From our ray store"), on another machine than the one that built the store: 56.02 % after the first stage
  and 56.89 % after two, at most 2.3 and 1.9 points from the rented card's seed 1 on any line (the rented card's
  seeds 1 and 2 among themselves: 2.3 and 2.2), with 0.956 and 0.954 windings per turn.

## On villa main

The team's fits ran on villa main (`f29334cd8`), ours at the pin. Villa main has `track_inner_exclusion_radius` (we
set the team's 230 in every fit of ours there but one, on `ee9198c85`, left at the default 0), takes the outer
shell from its object store (we added our mask shell) and loads `store_core230/` as it is (of the uncut `store/` it
turns round the 235 rays that point inward, which the pin reads as they are). The rows are of `f29334cd8` on rented
cards, except the two on `ee9198c85` (the row that names it and the next), the head of villa main on 28 November,
which we built on the machine with our 12 GB card.

| what (the team's frozen scorer or its rule; z 2500-3500 unless said) | on main | for comparison: the team's, ours at the pin, or the recipe on main |
|---|---|---|
| score replay of the team's published fit (the 4,139 values of its score file) | 0 differences | |
| the team's smoke run, first stage (200 steps); second stage (400 steps): lines <1/4, held-out patches, held-out anchors off their winding (mean per fibre) | 14.54 / 26.00 / 76.74 %; 16.68 / 27.42 / 73.91 % | the team's: 14.51 / 25.66 / 76.64 %; 16.62 / 27.21 / 73.41 % |
| the team's settings alone (the keys of the pin and main's track rule), first stage; two stages | 47.07 / 79.03 / 0.03; 47.29 / 78.98 / 0.13 | at the pin, every track read: 48.85 / 79.97 / 0.08; 49.41 / 80.29 / 0.25 (our card), 47.3-48.8 (rented card) |
| with pair-term rays (the window's store, uncut), our shell, main's track rule, first stage; two stages | 54.65 / 83.77 / 0.86; 55.87 / 84.38 / 1.29 | at the pin, every track read: first stage 55.27 / 84.42 / 0.63 (our card), 55.12 / 84.19 / 0.65 (rented card); two stages 56.34 / 84.73 / 1.17 |
| the recipe (main's track rule; the ray store without the core, `store_core230/`), whole scroll, first stage; two stages | 56.05 / 84.88 / 0.76, held-out patches 80.7 % of 597; 56.88 / 85.11 / 1.25, 79.1 % | ours at the pin, first stage, seeds 1; 2: 55.89 / 84.69 / 0.78; 56.00 / 84.79 / 0.91; two stages 57.01 / 85.15 / 1.20, 78.4 %. The team's annotated fit as published: first stage 54.39 / 83.98, held-out patches 68.0 %; two stages 56.97 / 85.81 / 1.04, 70.3 % |
| the same from the published `store/`, uncut (main's track rule; the core's ray crossings read), whole scroll, on `ee9198c85` and our 12 GB card, first stage; two stages | 56.03 / 84.71 / 0.79; 56.70 / 84.95 / 1.21 | the first stage of the same fit with the core's ray crossings left out at load, by a key we added to the loader for this one fit (not in villa): 55.93 / 84.74 / 0.85. Two stages of the recipe on `f29334cd8`: 56.88 / 85.11 / 1.25; at the pin, four seeds: 56.75 to 57.01 % |
| the same without main's track rule (`track_inner_exclusion_radius` 0, the key's default; every track and the uncut store read), first stage | 44.09 / 74.30 / 0.58 | at the pin, every track and the uncut store read: 43.64 / 73.72 / 0.67 (seed 2: 44.66 / 74.64 / 0.58). No line is more than 4.4 points from the pin's seed 1 (the pin's two seeds among themselves: 4.7); with the rule on, the head is higher on 47 of the 51 lines |
| the recipe reading the team's automatic patches (the bands and the four automatic strip families; no anchors, no fibres), whole scroll, first stage; two stages | 52.84 / 83.28 / 0.32; 56.20 / 86.32 / 0.30, held-out patches 74.8 %. Seed 2: 52.77 / 83.41 / 0.26; 56.00 / 86.07 / 0.21 | the recipe on main 56.05 / 84.88 / 0.76; 56.88 / 85.11 / 1.25. The team's annotated fit 54.39 / 83.98; 56.97 / 85.81 / 1.04 |
| the same reading the 280 `strip-net` strips as well | 52.93 / 83.82 / 0.21, held-out patches 72.7 %; 56.24 / 86.27 / 0.20, 74.3 % | |
| the recipe drawing the bands and the `strip-auto` strips only (the other strips loaded at weight 0), whole scroll | 53.75 / 84.23 / 0.37; 55.92 / 85.56 / 0.42, held-out patches 81.3 % | |
| the recipe reading the automatic patches without the rays (the store not read: `input_use_winding_inference` false, `loss_weight_dense_spacing` 0, the manifest without its `winding_inference` key), whole scroll, first stage; two stages | 48.68 / 81.32 / 0.12; 51.38 / 83.15 / 0.13 | |
| the recipe reading the automatic patches with every track kept (`track_exclusion_radius` 0), whole scroll, first stage; two stages | 54.86 / 84.96 / 0.23; 56.56 / 85.71 / 0.40 | |
| the recipe with the bands drawn as well and every track kept (`track_exclusion_radius` 0; the strips loaded at weight 0), whole scroll, first stage | 54.59 / 83.47 / 0.61 | the recipe on main, first stage: 56.05 / 84.88 / 0.76 |
| the team's runner unchanged, whole scroll | not run: stopped after 57 minutes of reading its store, too long for the time the rented card had | 56.97 / 85.81 / 1.04 |

On main the recipe gives the line score it gives at the pin, and the same anchors by height up to z 7500 (radius
300-800: +10.0 to +10.25 up to z 4500, +10.9 to +11.1 at z 5000-6500). First stage against first stage, the recipe on
main is above the team's annotated fit on the lines (56.05 against 54.39 %). The team's second stage adds 2.6 points;
ours added 0.2 to 1.2 on single windows, 1.1 on the whole scroll at the pin and 0.8 on main: after two stages the
two fits are within 0.1 on main (56.88 against 56.97 %), as at the pin (57.01). In the scorer's own three windows of
lines (z 1900-2900, 2902-5098, 3350-4300) the two-stage recipe has 55.28, 56.56 and 54.72 % within a quarter winding,
the team's fit 55.26, 56.85 and 55.04 %, the recipe reading the automatic patches 54.96, 55.78 and 55.47 % (seed
1). Some entries of the patch-reading rows are from the checkpoint with `score/compare332.sh`, which applies the
scorer's rule: both stages of seed 2 of the fit of the automatic patches, the first stage of its seed 1 and of the
fit of the bands and one tracer, the second stage of the fit of every strip (whose 74.3 % is of its checkpoint
evaluated on every patch on the CPU), the fit with the bands added, and the fits without the rays and with every
track kept. The rest come from the frozen scorer on held-out passes. Where both ran they agree (56.20 / 86.32 /
0.30, 55.92 / 85.56 / 0.42 and 52.93 / 83.82 / 0.21 from either).

**To repeat it on villa main.** Our runs were `fit_spiral.py` with an input manifest and an override file per stage,
as the team's `run_main.sh` calls it:

- The input manifest is the team's for PHerc. 0332 with one more key, `"winding_inference": "<the ray store>"`
  (`store_core230/`: the core's ray crossings are already out of it). Main loads that store as the pin does
  (246,052 rays, 3,434,861 crossings, none flipped). On the head of villa main the uncut `store/` loads too: main
  reads its 249,953 rays and 3,555,865 crossings and turns round the 235 that point inward. With main's track rule
  on, that fit has 56.03 % after its first stage (at the pin, the uncut store with the core's tracks out: 55.95 %)
  and 56.70 % after two; its first stage with the core's ray crossings dropped by our loader key has 55.93 %. With
  the track rule left at its default 0 and the uncut store read, the first stage has 44.09 %.
- The override files are the pin's (`configs/team_fit_Va.json` or `team_fit_Vb.json`, `scroll_PHerc0332.json`,
  `rays_pair36.json`) plus `fit_volume_level` 2, `input_use_patch_overlaps` false, `track_inner_exclusion_radius`
  230, `object_store_refresh_links` false, the z range, the seed and the store position of the next bullet.
- Main wants exactly one store surface tagged `spiral-outer-shell`. We ingested our mask shell into a run copy of
  the team's object store, retired the team's shell there and read that position (`object_store_input_position`):
  [`shell_into_object_store.py`](../spiral_fit/shell_into_object_store.py) makes the three commits, checks each,
  restores the team's shell at the head and writes the position. With the team's own shell in place of ours the
  fits with rays were not run.
- The fits that read patches set `input_use_verified_patches` to true and add four of the team's patch keys:
  `object_store_patch_exclude_uuids` (its 600 held-out ids), `patch_sampling_name_weights`,
  `patch_sampling_core_radius` and `patch_sampling_core_weight`. The fit of the automatic patches adds the ids of
  the 280 `strip-net` strips to the excluded ones. The fit of the bands and one tracer sets
  `patch_sampling_name_weights` to `{"strip-": 0.3, "strip-net-": 0.0, "strip-v2": 0.0}`: the fitter takes the
  longest prefix that matches a patch's name, and a patch at weight 0 is loaded and scored but never drawn. With
  `track_exclusion_radius` left at the fitter's default (16 voxels), every loaded patch, drawn or not, removes the
  track points within 16 voxels of it: the five patch-reading fits that leave it there keep 349,270 to 362,128
  of the recipe's 109.6 million track points; the two that set it to 0 keep them all. The override files, as they
  ran, are in the result files:
  [`villa_main/WG_s1/`](../../results/annotation_free/villa_main/WG_s1/) (the automatic patches; its second seed in
  `WG_s2/`), [`WH_s1/`](../../results/annotation_free/villa_main/WH_s1/) (the bands and one tracer) and
  [`WE_s1/`](../../results/annotation_free/villa_main/WE_s1/) (every strip); the recipe's own (not among the result
  files) are the last's with `input_use_verified_patches` set to false and without the four patch keys. Three
  more: `WN_s1/` (the fit of the automatic patches without the rays: `input_use_winding_inference` false,
  `loss_weight_dense_spacing` 0 and the input manifest without its `winding_inference` key,
  `inputs_no_rays.json`), `WM_s1/` (the same fit with every track kept: `track_exclusion_radius` 0) and `WL_s1/`
  (the bands added to the tracks: `track_exclusion_radius` 0, every strip loaded at weight 0).
- Loading the team's store took 26 to 52 minutes per stage of a whole-scroll fit (27 to 30 for a window; a held-out
  pass, which loads every patch, 32 to 64) on the two rented machines; each stage then averaged 1.0 to 2.7 steps a
  second, depending on what else the card held. A whole-scroll fit that reads the patches held up to 36 GB of host
  memory while loading, about 26 GB while training, and up to 9.2 GiB of the card (9,378 MiB); two of them ran side
  by side on one 24 GB card with 70 GB of host memory.
- On the machine with our 12 GB card the head of villa main was built without root (conda-forge packages for the
  native parts). A first stage of the recipe there (the fit with the added key) took 1.6 hours: 7.6 minutes before
  the first step, the team's store read from a local copy, then 10,000 steps in 85 minutes (2.0 steps a second),
  3.3 GiB of the card while training (3,374 MiB; 10.5 GiB for a moment at the end) and up to 24.3 GiB of host
  memory (the pin: 8.4). The fit from the uncut store was stopped and resumed twice in its first stage; its second
  stage (15,000 steps) took 2.5 hours at 1.8 steps a second, with the same memory.

## On the team's patches

The team's store holds 4,000 bands grown from surface tracks (600 held out, 597 of them scored) and 131,491 strips,
131,430 of which the test below analyses. The dataset's
[README](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/README.md) calls the strips "short
sheet strips built around automatically traced fibres" and names the tracer of four families: `strip-auto`
("Lasagna presence model"; 32,431 strips analysed) and `strip-v2b`, `strip-v2s`, `strip-v2f` ("Qualzz v2 model";
98,719). The other 280 are named `strip-net` (147) and `strip-net-m1106` (133; `strip-net-m` in our tables) and hold
1.8 % of the strips' area. That README does not say outright what they follow: it lists "192 strip-net strips"
beside the bands (the store holds 147 and 133; the README does not explain the difference) and a family
`strip-man` among the strips, and the dataset keeps an archive
`fibers/manual/variants/strip_man_hub1030b.tar.zst`. The team's settings sample the 280 at weight 1.0, as the
bands, against 0.3 for the other strips, and the team's fit holds them at 92 and 90 % of their area against 70 to
74 % for the other families. We take them to be built around the team's hand-annotated fibres; the team has not
confirmed that. The Qualzz v2 fibre model was trained on regions of 30 scrolls, PHerc. 0332 among them (its model
card, `predictions/qualzz_v2/model/README.md` in the dataset); what the Lasagna presence model was trained on the
dataset's README does not say. The team's fit reads bands and strips; the recipe reads neither; the recipe reading
the automatic patches reads the bands and the strips of the four named families ("Reading the patches" below). The
table gives the share of their area on one winding of a fit, by the fitter's own test of a patch (on one winding
to within 6 voxels; the recipe is the fit on villa main, its first stage unless said). The team's fit is read from
its
published per-patch file, the fit of the automatic patches from its held-out pass on villa main, the other columns
from their checkpoints evaluated on every patch on the CPU (`patch_zones/zones_eval_cpu.py`, which gave main's own
number for every patch of the checkpoint it was checked on):

| the team's patches | patches | the team's settings alone (two stages, at the pin) | the recipe | the recipe, two stages | the recipe reading the automatic patches, two stages | the team's annotated fit |
|---|---|---|---|---|---|---|
| bands the team held out | 597 | 75.2 % | 80.7 % | 79.1 % | 74.8 % | 70.3 % |
| bands the team's fit read | 3,387 | 74.7 % | 80.8 % | 79.6 % | 79.6 % | 74.6 % |
| strips round the scroll (horizontal fibres, by the fitter's own rule) | 60,758 | 55.5 % | 62.3 % | 59.8 % | 69.6 % | 70.6 % |
| strips up the scroll (vertical fibres) | 63,275 | 46.3 % | 51.6 % | 48.0 % | 69.3 % | 71.4 % |
| all strips | 131,435 | 51.5 % | 57.6 % | 54.8 % | 69.3 % | 70.8 % |

The strip rows hold the 280 `strip-net` strips, which the fit reading the automatic patches does not read. Over the
strips it reads (131,155 here) it has 69.7, 69.5 and 69.4 %; the team's fit 70.2, 71.1 and 70.4 %. The rows take
the patches common to the table's fits, a few more than the 131,430 strips the tool's own tables analyse.

By count about half the strips run up the scroll and half round it (39 % and 58 % of their area); 7,402 oblique
strips (3 % of the area) are in neither row.

![The team's patches by class, four fits](figures/patches_by_class.png)
*Left: the table's first four rows, the two-stage columns (patches under each class). Right: the strips by ring
after two stages, solid up the scroll, dashed round it. The text below reads the first stage of the recipe, where
its gaps to the team's fit are a few points smaller. Not shown: the team's seed 2, the second seed of the fit of
the automatic patches, height, the spread between patches.*

Two stages against two stages, the rays add 2 to 5 points over the team's settings alone (the pin's two-stage recipe
reads 78.4, 79.4, 59.7, 48.2 and 54.7 %); the second stage itself takes 1 to 4 off. The readings from here on are of
the first stage. Per held-out band the recipe is higher than the team's fit on 416 and lower on 174. On the strips
the gap to the team's fit depends on the fibre's direction more than on the place. The vertical strips' gap is 19 to
23 points in every ring from radius 300 out and 18 to 23 at every height up to z 7500. The horizontal strips' gap is
4 to 6 points in the rings from 300 to 700 and 8 to 12 beyond, where the fit counts fewer windings than the
anchors; inside radius 300 the recipe is ahead on them. Where the hand-traced lines lie (z 1900-4400, radius from
690) the horizontal strips give 65.5 against 76.1 % and the vertical 52.0 against 71.4 %. The pocket above z 4700
holds 9 % of the strips' gap on 13 % of their area. The bands are tall as well (median 537 slices) and the recipe
keeps them, so height alone is not it.

The residuals of the test (a patch's median distance from the winding it is snapped to, outward positive) show two
things. First, where the surfaces lie: the vertical strips lie about 2 voxels outward of the horizontal ones in
either fit (median 1.8). The recipe's windings sit on the bands (median -0.1 voxel; horizontal strips +1.1,
vertical +2.9), the team's between the two kinds of strip (bands -1.9, horizontal -0.6, vertical +1.1). Second, the
scatter: about its own median a strip wanders 2.6 to 2.9 voxels (median absolute deviation) in the recipe's fit and
1.9 in the team's, a band 1.7 in both; 36 % of the vertical strips and 24 % of the horizontal lie more than 6
voxels from the recipe's nearest winding, 16 and 18 % from the team's. With each patch's own offset taken out, the
recipe has 70 % of the vertical strips' area, 72 % of the horizontal and 84 % of the bands on one winding; the
team's fit 84, 82 and 87 %. So taking each strip's own offset out closes 6 of the 20 points on the vertical strips;
the other 14 are a fit that follows the fibres less closely than one that reads their strips. Over all 3,984 bands
the recipe is ahead (81 against 74 %) because of where its surface sits; with the offsets out the team's fit is 3
points ahead.

**Reading the patches.** Three fits of the recipe on villa main read patches as the team's fit does
(`input_use_verified_patches` and four of its patch keys, the 600 held-out bands left out), with the recipe's rays
and without the anchor, fibre and point-collection inputs. Two words below: a patch is *loaded* when it is in the
fit's patch list (it is then scored at the end of a stage, and at the fitter's default `track_exclusion_radius`
the fitter drops every track point within 16 voxels of it); it is *drawn* when the fit samples it into its loss.
The three fits keep 349,270 to 362,128 of the 109.6 million track points the recipe reads, as the team's fit
does: the patches stand in for the tracks. They differ in the strips they draw:

- **the automatic patches**: the bands and the strips of the four families whose tracer the dataset names (131,211
  in the store); the 280 `strip-net` strips are left out by id, not loaded.
- **every strip**: the bands and all 131,491 strips, the 280 at weight 1.0 as in the team's settings. It ran first.
- **the bands and one tracer**: the bands and the 32,444 `strip-auto` strips. The three v2 families and the 280 are
  loaded at sampling weight 0: the fit never draws them and its test scores them, but being loaded they remove the
  track points near them. Where they lie, this fit reads neither them nor the tracks.

The first has two seeds; the others are one fit each, seed 1. Three more fits, one seed each, follow further
down: the automatic patches without the rays, then, beside every track, the automatic patches and the bands
alone. After two stages (after the first stage in brackets):

| | reading the automatic patches, seed 1 | the same, seed 2 | reading every strip | reading the bands and one tracer | the recipe (no patch) | the team's annotated fit |
|---|---|---|---|---|---|---|
| line points within a quarter winding | 56.20 % (52.84) | 56.00 % (52.77) | 56.24 % (52.93) | 55.92 % (53.75) | 56.88 % (56.05) | 56.97 % (54.39) |
| within half a winding | 86.32 % (83.28) | 86.07 % (83.41) | 86.27 % (83.82) | 85.56 % (84.23) | 85.11 % (84.88) | 85.81 % (83.98) |
| jumps per 1,000 points | 0.30 (0.32) | 0.21 (0.26) | 0.20 (0.21) | 0.42 (0.37) | 1.25 (0.76) | 1.04 |
| bands the team's fit read (3,387) | 79.6 % (76.5) | 79.5 % (76.8) | 79.1 % (76.1) | 87.7 % (85.6) | 79.6 % (80.8) | 74.6 % |
| bands the team held out (597) | 74.8 % | no held-out pass | 74.3 % (72.7) | 81.3 % | 79.1 % (80.7) | 70.3 % |
| `strip-auto` (32,431) | 68.1 % (65.6) | 67.5 % (64.8) | 67.3 % (64.8) | 64.7 % (64.2) | 53.1 % (55.9) | 69.9 % |
| the three v2 families (98,722) | 70.2 % (67.8) | 69.6 % (67.0) | 69.4 % (66.9) | *63.7 % (63.6)* | 56.0 % (58.8) | 70.7 % |
| `strip-net`; `strip-net-m` (147; 133) | *68.1; 54.7 %* | no held-out pass | 69.6; 56.3 % | *61.7; 50.9 %* | 50.5; 48.7 % | 92.0; 89.6 % |
| held-out anchors right after one offset | 54.8 % (53.2) | 41.2 % (40.4) | 44.0 % (43.2) | 53.5 % (53.2) | 38.0 % (38.4) | 83.3 % |
| a held-out fibre's anchors on one winding | 82.9 % (80.1) | 82.3 % (80.6) | 85.4 % (84.0) | 82.3 % (81.7) | 79.8 % (79.6) | 85.6 % |
| fit minus the anchor's number, radius 300-800, z 5000-6500 | +10.14 to +10.15 | +10.68 to +10.89 | +10.61 to +10.83 | +10.15 to +10.16 | +10.87 to +11.10 | 0.0 to +0.1 |

In italics: strips a patch-reading fit did not draw (the recipe draws none). Lines: the team's frozen scorer, or
`score/compare332.sh` on the checkpoint ("On villa main"). Patches: the fit of the automatic patches and the fit
of the bands and one tracer from their own end-of-stage files, but for seed 1's and the one-tracer fit's
two-stage bands and 280 strips, which are from their held-out passes (seed 2 had none: its bands are from its
stage file); the recipe and the fit of every strip from their checkpoints evaluated on every patch on the CPU
(`patch_zones/zones_residuals.py`, `zones_eval_cpu.py`); the team's fit from its published file. A row is over
the patches common to its columns, so its count can differ by a few from the 131,430 strips (98,719 of the v2
families) that the tool's own tables analyse.

![The team's patches by family, five fits](figures/patches_by_family.png)
*Each family's share of area on one winding after two stages, hatched where the fit did not draw the family. Not
shown: first stages, the strips' direction, the second seeds.*

**What the patches change: better on the strips, the jumps and the half winding, worse within a quarter
winding.** Against the
recipe on main (56.88 / 85.11 / 1.25) seed 1 is 0.7 lower within a quarter winding and 1.2 higher within half,
with a quarter of the jumps (0.30); seed 2 is 0.9 lower and 1.0 higher, with a sixth (0.21). Against the team's
fit they are 0.8 and 1.0 below within a quarter winding and 0.5 and 0.3 above within half, with 0.28 and 0.20 of
its jumps (1.04); the recipe on main is 0.1 and 0.7 below. On the strips they read, the seeds come from
the recipe's 15.5 points under the team's fit to 1.0 and 1.6 under (round the scroll 0.5 and 1.1, up it 1.6 and
2.3), and to within 0.7 and 1.6 on each v2 family (`strip-v2b`, `v2f` and `v2s`: 71.9, 69.0 and 73.9 % and 72.2,
68.1 and 73.8 % against 72.4, 69.6 and 73.8 %). On the bands they are 5 points above the team's fit, as the recipe
is. Line by line (the share within a quarter winding of each of the 51 lines) the two seeds are less
than 2 points apart. Each is higher than the team's fit on 20 lines and lower on 31, from about 8 points below to
about 6 above; the recipe on main is higher on 24 and lower on 27, from about 6 below to about 6 above. Point by
point along the lines (`score/residuals332.sh`; the residual is the winding number with the turns and the line's
median taken out), each seed's residual differs from the team's by 0.18 windings rms, where the recipe's at the
pin differs by 0.25; the seeds' own residuals are 0.34 and 0.35 rms, the team's 0.35. Of the points, 78.7 and
78.5 % are within a quarter winding in both fits or beyond it in both (the recipe at the pin 72 %; 51 % if the two
fits' errors were unrelated). The two seeds differ from each other by 0.08 rms, with 91.7 % of the points on the
same side. Without the rays the fit differs from the team's by 0.29 rms, with 64.0 % on the same side.

![Residuals along two hand-traced lines: the fit without the rays, the two seeds, the team's fit](figures/line_residuals_patch_fits.png)
*Residual along lines 001006 and 001041 after two stages (`plot_whole_scroll.py residuals`): the fit of the
automatic patches without the rays, its two seeds with them (seed 2, then seed 1), the team's fit. Within a
quarter winding on line 001006: 49.0 %, 57.7 and 56.5 %, 56.4 %; on line 001041: 53.3 %, 52.0 and 53.7 %, 57.8 %.
These are the two lines of the whole-scroll residual figure; for the fit without the rays 001006 is its best line
of series A (its worst, 001002, has 38.5 %) and 001041 its second-worst of series B, so the figure shows the
smallest difference between the two series. Not shown: the other 49 lines.*

**The 280 strips are not what does it.** The fit that also read them has the same line score (56.24 / 86.27
against 56.20 / 86.32) and 0.8 points less on the automatic strips. And the fit that never loaded them holds them
about as well as the fit that drew them at weight 1.0 (68.1 and 54.7 % against 69.6 and 56.3 %), where the team's
fit holds them at 92.0 and 89.6 %.

**Strips a fit never drew.** The fit of the bands and one tracer holds the three v2 families at 63.7 %: 7.7 points
over the recipe (56.0 %) and 6.5 under the fit that reads them (70.2 %). Up the scroll it is 60.4 % against 49.5
and 71.1 %, round it 66.1 % against 60.5 and 70.0 %. So about half of what the strips give is there on strips of
another tracer that the fit never drew. Two things keep this from being a clean held-out test. Those strips were
loaded, so the fit lost the tracks near them: the comparison is with a recipe that reads tracks there. And the two
tracers may follow the same fibres. This fit draws its bands far more often than the other two and holds them at
87.7 %; the strips it does draw stay at 64.7 % (68.1 % in the fit of the automatic patches), and its second stage
moved the four families together by 0.2 points (its own `strip-auto` by 0.5).

**The pocket comes and goes.** Take the medians of fit minus anchor per 100-voxel ring and 500 slices at radius
300 to 700: 22 cells from z 5000 to 8000 and 31 below z 4500 (one of these holds 18 anchors and is blank on the
anchor figures, which leave out cells under 20), and call the median of the upper cells minus the median of the
lower ones the step (`anchor_step.py` on the per-cell files). The recipe at the pin has a step of +0.97 after two
stages, with 18 of the 22 upper cells at +10.5 or more (the highest +11.43; 18 also in the first stage of each of
the four seeds). Of the four fits of the table, which read patches in place of the tracks, two have no step: seed
1 of the fit of the automatic patches (+0.12; its highest cell +10.49, 20 cells under +10.3; after its first
stage +10.48 and 19 cells) and the fit of the bands and one tracer (+0.06; the highest +10.33, 21 cells under
that same +10.3). Two have a weaker step than the recipe's: seed 2 of the fit of the automatic patches (+0.70;
15 cells at +10.5 or more after either stage, the highest +11.05 and +11.02) and the fit of every strip (+0.66;
16 cells, highest +10.98). So neither the seed alone nor the 280 strips explain which fit has it. Among these
four the held-out anchors go with it: 55 and 54 % right after one offset without the pocket, 44 and 41 % with it.

The three other fits do not count for or against the patches. The fit with every track kept has no step (+0.06),
but it is eleven above the anchors in the rings from 300 to 700 on both sides of z 4700 (+11.0 to +11.2 by ring)
and where the other fits are from radius 800 out (+9.1 at 800-900). We read that as the pocket's extra winding at
all heights, not at none; three of its upper cells are half a winding or more above its lower median (the highest
is 12.00 above the anchors). The fit with the bands added to every track keeps the step (+0.83 after its first
stage; 17 cells): the bands alone do not remove it. And neither whole-scroll fit without the rays has it: the
fit without the rays has -0.07 (twelve above on both sides) and the team's settings alone +0.16. The team's fit
has none (0.00).

![The anchors by ring and height: the recipe and the two seeds of the fit of the automatic patches](figures/anchors_patch_fits.png)
*Fit minus the anchor's number per ring and 500 slices, coloured against each panel's own zero: the recipe at the
pin, then the two seeds of the fit of the automatic patches, all after two stages
(`plot_whole_scroll.py anchor-map`). The pocket is the red block above z 5000; the blue columns beyond radius 800
are the windings missing outward, alike in all three. The numbers are printed to one decimal: seed 1's highest
cell, +10.49, shows as +10.5. Not shown: first stages, the other patch-reading fits.*

**On a dense grid.** `score/compare332.sh` with a grid window sets a fit beside the team's on every 25th slice and
every 4th voxel of the window (about ten million nodes). For the two seeds of the fit of the automatic patches
after two stages (seed 1; seed 2), with the recipe at the pin after two stages where it was computed:

| grid window | within half a winding of the team's fit after one offset (+10), radius 400-700 | the same, all radii | on the team's surfaces under any numbering (within a quarter winding), all radii | seed 1 on seed 2's surfaces under any numbering: all radii; radius 400-700 |
|---|---|---|---|---|
| z 1560-2560 | 98.6; 98.1 % (the recipe 94.7 %) | 49.3; 49.2 % (48.6 %) | 74.4; 74.0 % (65.8 %) | 97.7; 99.5 % (the recipe's two seeds after their first stage: 98.1; 99.5 %) |
| z 2500-3500 | 97.4; 97.4 % (92.6 %) | 47.0; 47.2 % (47.2 %) | 73.8; 73.4 % (63.8 %) | 96.5; 99.8 % (98.3; 99.8 %) |
| z 3500-4500 | 96.7; 96.4 % (91.7 %) | 47.6; 47.6 % (47.7 %) | 73.1; 72.4 % | 93.9; 96.4 % |
| z 4500-5500 | 96.7; 61.1 % (the recipe's first stage 57.6 %) | 48.1; 37.3 % (37.1 %) | 71.0; 68.5 % | 83.9; 76.8 % (95.0; 95.7 %) |
| z 5500-6500 | 94.7; 40.1 % (the recipe's first stage 31.5 %) | 54.4; 36.6 % (35.0 %) | 74.0; 70.9 % | 80.8; 71.1 % (95.5; 99.3 %) |

In the three windows that hold the lines, the patch-reading fits lie within half a winding of the team's fit at 96
to 99 % of the nodes of the middle zone (radius 400-700) and within a quarter winding at 83 to 89 % (the recipe 92
to 95 % and 67 to 71 %). Over all radii the share after one offset does not move: the count still differs in the
core and from radius 700 out. Under any numbering the fits are on the team's surfaces at 72 to 74 % of the nodes,
8 to 10
points more than the recipe (two fits with nothing in common score 50 %), and the two seeds are on each other's
at 94 to 98 %. From z 4500 up the seeds part: in the middle zone seed 1 keeps the team's offset (96.7 and 94.7 %
in the two upper windows), seed 2 does not (61.1 and 40.1 %), and they lie on each other's surfaces at 77 and
71 % only. That is the pocket on the grid. In seed 2 it is about 0.6 to 0.8 of a winding: its anchor medians at
z 5500-6500 are +10.8 to +11.0 in seven of the eight cells of radius 300 to 700 (seed 1: +10.1 to +10.2), and on
the grid of that window it lies 0.61 above seed 1 in the middle zone (median). So the seeds' surfaces fall between
each other's there, though their difference is locally constant to a quarter winding at 96 and 95 % of the
middle zone's nodes.

**What the patches do not bring.** The numbering: the winding numbers of the four fits of the table stay ten
above the team's, and after that one offset 41 to 55 % of the held-out anchors are right, against 83 % in the
team's fit, which reads the other anchors. And the outer windings: from radius 700 out the patch-reading fits are
as short as the recipe (+8.9 and +9.0 at radius 800-900 and +7.5 and +7.6 at 1000-1100 for the two seeds of the
fit of the automatic patches, +9.0 and +7.6 for the fit of the bands and one tracer; the recipe +9.0 and +7.5).

**Without the rays.** One fit is the fit of the automatic patches with the ray store taken away and nothing else
changed (same patches, same 362,128 track points; the store is not read and the pair term is at weight 0). After
two stages it has 51.38 % and 83.15 % on the lines with 0.13 jumps, against 56.20 and 56.00 % (86.32 and 86.07 %)
for the two seeds with rays: 4.8 and 4.6 points lower within a quarter winding, 3.2 and 2.9 within half. The rays
without the patches, the recipe on main, have 56.88 % and 85.11 %. After its first stage it has 48.68 % and
81.32 % (with rays 52.84 and 52.77 %; 83.28 and 83.41 %). It holds the automatic strips at 64.2 % (69.4 and
68.7 % with rays; the recipe, rays without patches, 54.9 %) and the bands at 74.9 % (79.5 % in both seeds with
rays, by their stage files).

The loss on the lines is all on one of the two series of lines. The 51 lines follow one sheet at successive
heights: in the team's fit every line has its median on the same winding (50.8 to 51.0, with the turns taken
out). They come in two series that run round the umbilicus in opposite senses, each line for about three turns:
series A (lines 001001-001021, mean heights z 1918 to 3559) and series B (lines 001022-001051, z 2738 to 4378).
At the eleven heights where both have a line (to within a slice) the series-A line lies further out
than the series-B line in every 10° sector round the umbilicus, by 38 to 49 voxels (the median over the sectors;
`line_series.py`): series A is the outer stretch of the trace, series B the inner. On series A the fit without the
rays has 43.4 % where the two seeds with rays have 56.4 and 56.1 % and the team's fit 55.9 %; on series B it has
57.3 % against 56.1 and 56.0 % (the team's fit 57.8 %). The count along the lines goes with it: 0.84 windings per
turn (10th-90th percentile of the lines 0.68 to 0.90) where the two seeds with rays have 0.96 (0.90 to 1.01), the
recipe 0.954 and the team's settings alone 0.797; that is 0.70 against seed 1's 0.99 on series A and 0.87 against
0.95 on series B. Per true winding of the anchors in true windings 40 to 70 it has 0.65 fit windings, the seeds
0.81 and 0.82.

Against the anchors the fit without the rays is ten above at radius 300-400 (+9.9; seed 1 +10.0), twelve above in
the rings from 400 to 800 (+11.7 to +12.4, either stage) and +7.5 at radius 1000-1100: it counts over two
windings too many between radius 300 and 700 and then loses 4.9 between the rings 700-800 and 1000-1100, where
seed 1 with rays (+9.9 to +10.1 in the rings from 400 to 800, +7.5 at 1000-1100) loses 2.3. The team's settings
alone, with neither patches nor rays, have the same shape (+9.9 at radius 300-400, +11.9 at 400-500; 5.1 lost
between the same rings). The lines lie in that outer zone (radius 691 to 1,434), and over the two-stage fits the
windings lost there put the series-A scores in order, while series B stays between 55.6 and 57.8 %:

| two stages | windings lost against the anchors between the rings 700-800 and 1000-1100 | series A: within a quarter winding; windings per turn | series B: the same |
|---|---|---|---|
| the automatic patches, seed 1; seed 2 | 2.34; 2.32 | 56.4 %; 0.99 and 56.1 %; 0.98 | 56.1 %; 0.95 and 56.0 %; 0.95 |
| the bands and one tracer | 2.36 | 56.4 %; 0.97 | 55.6 %; 0.94 |
| the recipe at the pin | 2.45 | 56.5 %; 0.95 | 57.4 %; 0.97 |
| the automatic patches with every track kept | 3.11 | 54.9 %; 0.87 | 57.8 %; 0.99 |
| the automatic patches without the rays | 4.86 | 43.4 %; 0.70 | 57.3 %; 0.87 |
| the team's settings alone | 5.09 | 34.6 %; 0.64 | 56.4 %; 0.86 |

So from radius 700-800 out a fit without the rays loses windings twice as fast as one with them, and the outer
stretch of the traced sheet shows it: up to 2.5 windings lost there cost nothing on series A (the team's fit,
which loses none, has 55.9 %), 3.1 cost a point and a half, 4.9 and 5.1 cost 13 and 22. The fit without the rays
has no step at z 4700 in its numbering (-0.07 by the measure above).

On the dense grid of z 2500-3500 it lies within half a winding of the team's fit, after its own offset (+12), at
51.6 % of the middle zone's nodes, where the seeds with rays have 97.4 %. Under any numbering it is on the team's
surfaces at 63.4 % of all nodes (75.0 % in the middle zone). The recipe at the pin, rays without patches, has
63.8 % (70.0 %), and the seeds with both 73.8 and 73.4 % (87.0 and 86.7 %): over all nodes the patches without
the rays and the rays without the patches are level (in the middle zone the patches are ahead, 75.0 against
70.0 %), and the two together are 10 points higher. So the rays carry the line score and set the count from the
middle of the scroll outward, and the patches do most of the strips. One fit, one seed.

**Beside every track.** The fits of the table take over the team's rule that a loaded patch removes the
tracks near it. Two fits keep every track instead (`track_exclusion_radius` 0), with the rays: one reads the
automatic patches beside the tracks, the other draws only the bands.

The first, after two stages, has 56.56 % and 85.71 % on the lines with 0.40 jumps: between the two seeds that
read patches in place of tracks (56.20 and 56.00 %; 86.32 and 86.07 %) and the recipe on main (56.88 % and
85.11 %, 1.25 jumps), and 0.4 and 0.1 under the team's fit. It holds the bands at 86.0 %, 6.4 to 6.5 points over
the recipe and the two seeds, and the strips at 62.1 %, half-way from the recipe's 54.9 % to the seeds' 69.4 and
68.7 %: 67.1 % round the scroll (69.7 and 69.1 %; the recipe 59.9 %) but 55.4 % up it (69.5 and 68.8 %; the
recipe 48.2 %). Its winding numbers are eleven above the anchors' at every height (+10.8 to +11.5 at radius
300-800 from z 500 to 8000, but for +10.5 at z 4500-5000, after either stage): one more than the other fits,
with no step at z 4700, and 37 % of the held-out anchors are right after that offset. On the dense grid of z
2500-3500 it lies within half a winding of the team's fit, after its own offset (+11), at 92.9 % of the middle
zone's nodes (the recipe at the pin 92.6 %, the seeds 97.4 %), and under any numbering on the team's surfaces at
67.3 % of all nodes (the recipe at the pin 63.8 %; the seeds 73.8 and 73.4 %). Along the lines its residual
differs from the team's by 0.24 windings rms, with 72.2 % of the points on the same side: as the recipe's at the
pin does (0.25; 72 %), not as the seeds' do (0.18; 78.7 and 78.5 %). After its first stage it had 54.86 % and
84.96 % with 0.23 jumps (2.0 and 2.1 points above the seeds' first stages, 1.2 below the recipe's 56.05 %), the
bands at 85.2 % and the strips up the scroll at 57.8 %: the second stage added 1.7 points on the lines and took
2.3 off those strips (57.77 to 55.42 %). So beside the tracks the
patches move the lines and the strips about half as far as in their place, and take out most of the jumps. One
fit, one seed.

The second draws the bands and no strip (the strips are loaded at weight 0 and scored): the recipe with the bands
added, with nothing from a fibre model. It has a first stage only (we stopped its second stage as it loaded, to
free the card for other fits; its arm log ends with that stop, exit 130, which our runner on main logs as
FAILED). There it has 54.59 % and 83.47 % on the lines with 0.61 jumps (the recipe on main 56.05 %, 84.88 % and
0.76), holds the bands it draws at 90.5 % (the recipe 80.8 %) and the strips, none drawn, at 55.4 % (the recipe
57.7 %; round the scroll 60.2 against 62.3 %, up it 49.1 against 51.8 %), and keeps the pocket (step +0.83; 17
of the 22 cells at +10.5 or more). Drawing the bands on top of the tracks holds the bands better, costs 1.5
points on the lines and 2.3 on the strips, and leaves the pocket.

**First stage, second stage.** After their first stage the four fits of the table are 2.3 to 3.3 points down on
the lines (52.8 to 53.8 % against the recipe's 56.05 %; the team's own first stage has 54.39 %). The second stage
brings the lines back (3.2 to 3.4 points; 2.2 for the fit of the bands and one tracer) and adds about 2.5 points
on the strips and 3 on the bands (for the fit of the bands and one tracer 0.2 and 2.1). Without the rays the
second stage adds 2.7 points on the lines, 2.5 on the strips and 3.4 on the bands.

**Where the surface sits** (the fit of every strip, the one with the residual pass). After its first stage its
windings sit between the classes as the team's do (median residual -1.3 voxels on the bands, -0.3 on the
horizontal strips, +1.2 on the vertical). With each patch's own offset taken out it has 82 % of the vertical
strips' area, 80 % of the horizontal and 87 % of the bands on one winding after one stage and 85, 82 and 89 % after
two: up to two points above the team's fit (84, 82 and 87 %), so what is left of the strips' gap is where the two
surfaces sit.

## What did not help

Single fits unless said. With the pair term a window's lines moved by up to 17 points between seeds, so a difference
of a few points in this table is not a finding.

| change | measured | against |
|---|---|---|
| the pair term alone in place of both ray terms, once the core is out | whole scroll, first stage: 55.89 / 56.00 % (seeds 1 / 2) | both terms: 56.35 % (per line -1.2 to +2.5 points against the pair term) |
| both ray terms at 36 (our first setting) in place of the pair term, core in | whole scroll, first stage: 39.96 %; z 3500-4500, seed 1: 34.66 % (first stage on the rented card: 27.61 %) | the pair term: whole scroll 43.64 / 44.66 %; z 3500-4500 seed 1 52.98 %, seed 2, first stage, 35.16 % |
| both ray terms with a Huber delta of 0.25 | z 2500-3500, first stage: 54.06 %; z 3500-4500: 52.18 %, two stages 53.01 % | the pair term: 55.27 %; 51.98 %, 52.98 % |
| the pair term at 12 or 72 in place of 36 | z 3500-4500, first stage: 52.15 / 52.32 % (0.924 / 0.954 per turn) | 51.98 % (0.953) |
| rays (both terms) in the first stage only, the team's settings alone in the second | z 2500-3500 56.11 %, z 3500-4500 34.96 % | 55.75-56.39 %; 34.66 %: the second stage kept what the first settled |
| ray crossings out to radius 400 (tracks to 230) | z 3500-4500, first stage: 26.74 % | radius 230: 52.68 % |
| the team's track rule (radius 230) on z 2500-3500 fitted alone, the core's ray crossings read | 48.42 % without rays, 55.76 % with both terms | 49.41 %; 55.75-56.39 %. On the whole scroll the fit with rays needs that rule or a store without the core's ray crossings: 43.64 % with neither the rule nor that store, 55.95 % with the rule, 55.84 % with that store (pair term, first stage); on the head of villa main 44.09 % without the rule, 56.03 % with it |
| leaving out both parts of the core rather than one (the recipe does) | whole scroll, first stage: 55.89 / 56.00 % (seeds 1 / 2); on the head of villa main, main's track rule on, the ray crossings dropped by our loader key (not in villa): 55.93 % | one part read (seed 1): the ray crossings 55.95 %, the tracks 55.84 %; on the head of villa main, the ray crossings read: 56.03 % |
| the fitter's density term (Lasagna gradient magnitude) at 12 / 36 in place of rays | z 2500-3500: 41.48 / 52.94 % (1.014 per turn at 36); grid 24.1 % (radius 400-700: 51.9 %) | rays: grid 44.1 % (92.0 %) |
| the team's automatic graph patches as an input | z 2500-3500: 53.68 % with rays, 47.0 % without | 55.75-56.39 %; 49.41 % |
| the anchors of 5, 15 or 40 annotated fibres | whole scroll, first stage: 48.13 / 50.32 / 47.04 %; the numbering comes to within one winding of the team's ("The absolute numbering") | 55.89 % |
| a finer or multi-scale ray store | the winding model's phase is a ramp set by its sampling step; fused sheets are not resolved at 9.6 or 4.8 µm | |
| the recipe from a start spiral with the store's count profile in place of an even spiral (`count_profile.py`, `profile_start.py`) | whole scroll, first stage: 53.36 %, the eight lines from z 3800 up at 35-49 %; z 2500-3500 (core in), first stage: 54.54 % | 55.89 / 56.00 %, those lines at 47-60 %; 55.27 % |
| the team's bands drawn on top of every track (no strip drawn, no track dropped near a patch) | whole scroll on villa main, first stage: 54.59 / 83.47 %; the strips 55.4 %; the pocket in 17 of 22 cells | the recipe on main: 56.05 / 84.88 %; 57.7 %; 18 of 22 at the pin |

## Other scrolls

No hand-traced lines exist for the other scrolls; the truth is traced surface. Both below are among the three training
scrolls of the winding model (the third is PHerc. 1667; PHerc. 0332 is not one); both fits with rays used both terms.

| PHerc. Paris 4, z 9900-10900, the curated middle band | the team's settings, tracks and normals | + rays, both terms |
|---|---|---|
| band rows within 1/4 / 1/2 winding | 21.2 / 43.1 % | 33.9 / 52.8 % |
| fit windings per turn, median | 1.415 | 1.112 |
| steps over half a winding per 1,000 points | 10.55 | 5.45 |
| crossings one traced winding apart counted as one | 63.0 % | 92.5 % |

| PHerc. 0139, z 4500-6000: 37 traced meshes, 66,843 pairs of crossings one traced winding apart | the fitter's defaults, tracks and normals | the team's settings + rays, both terms |
|---|---|---|
| pairs counted as one / as none / as two or more | 76.9 / 8.4 / 14.7 % | 87.4 / 1.7 / 10.9 % |
| fit windings per traced winding | 1.115 | 1.087 |
| counted as one where the sheets are 0-115 / 115-145 / 145-175 / 175-230 / over 230 µm apart | 77.1 / 80.6 / 79.2 / 77.1 / 71.0 % | 93.7 / 95.6 / 91.6 / 86.2 / 69.3 % |
| spread of the fit's winding number over a traced mesh, median | 1.14 | 0.95 |

The team's settings without rays have not run on PHerc. 0139 yet. Another scroll needs the dataset, the masked scan's
URL, the fit level, the voxel size at that level (`STEP` is 9.6 divided by it) and a z range; per-scroll keys go into
`SCROLL_KEYS`, and `model_flow_bounds_radius` should reach beyond the outer wrap. Our keys (`check_configs.py`):

| scroll | z ranges fitted | `model_flow_bounds_radius` | `output_first_winding` | `input_use_gradient_magnitude`, tracks-only fit |
|---|---|---|---|---|
| PHerc. 0332 | 690-8395, 1560-2560, 2500-3500, 3500-4500 | 2000 (`scroll_PHerc0332.json`) | 1 | not set |
| PHerc. Paris 4 | 9900-10900 | not set (3200) | not set (10) | true |
| PHerc. 0139 | 4500-6000 | not set (3200) | not set (10) | false |

## Limits

- One scroll with human truth; its 51 lines lie between z 1900 and 4400, and outside that range only the anchors test
  the fit. The axis is hand-placed and the winding sense is given; the tracks, the normals, the fit settings and the
  winding model are the team's, the model trained on traced segments and a spiral fit of three other scrolls.
- No line was held out from every choice. The ray settings were chosen on the lines of z 2500-3500 and z 3500-4500,
  and the core was taken out, tracks and ray crossings together, on the whole-scroll score of all 51 lines (the fit
  with the core in lost those above z 3000); that leaving out either of the two is enough was measured afterwards,
  on the same lines. No setting was chosen on z 1560-2560 as a window; its nine lines are part of that score. First
  stage against first stage, the fit with the core out is higher on 45 of the 51 lines in each of two seeds (the
  six others are lines of series A below z 2600, lower by at most 2.6 points), by 12.1 and 12.4 points on the odd-
  and on the even-numbered lines alone (seed 2: 11.0 and 11.7); those interleave along the one sheet, so they
  are not two independent samples. By place it is uneven: 18.6 points on series B and 3.7 on series A (17.6 and
  2.9), and over the nine lines of z 1560-2560 the whole-scroll fit is 0.8 and 0.3 points lower with the core out,
  though that window fitted alone gains from it (54.20 against 49.54 %; the four fits' per-line files of
  `line_windings.py`).
- The whole-scroll result is four seeds of one recipe with both stages, on the lines within 0.3 points of each
  other (56.75 to 57.01 %); a single window depends on the seed. Above z 4700 the fit lies one winding off between
  radius 300 and 700; from radius 700 out it counts fewer sheets than the anchors; inside radius 230 only the
  normals and the tracks that cross that radius hold its windings; its absolute winding numbers are not the team's.
  On villa main, one seed each: the recipe on the whole scroll, both stages, and one window fit that read the core's
  ray crossings; on the head of villa main, one fit with both stages (the core's ray crossings read) and two first
  stages (the ray crossings dropped; the track rule off).
- On the team's own patches the recipe is ahead of the annotated fit on the bands grown from tracks (79 to 80
  against 70 to 75 %) and behind on the strips built around fibres (48 and 60 % against 71 %), which the team's fit
  reads. Reading the team's automatic patches in place of nearly all the tracks, still without anchors or fibres,
  two seeds have 69.4 and 68.7 % on the strips they read (the team's fit 70.4 %) and 56.2 / 86.3 and 56.0 / 86.1 %
  on the lines after two stages: 0.7 and 0.9 points under the recipe on main within a quarter winding, 1.2 and
  1.0 over it within half. The numbering and the outer deficit stay, and the pocket is gone in one seed and there
  in the other. Without the rays that fit has 51.4 % on the lines. Three quarters of the strips by count (60 % of
  their area) come from a fibre model trained on regions of 30 scrolls, this one among them; the fit of the bands
  and one tracer, which draws none of those strips, has 55.9 / 85.6 % on the lines and holds them at 63.7 %,
  without the tracks near them. Every variant of the patch-reading fit (every strip, one tracer, no rays, every
  track kept, the bands added) is one fit, one seed. The anchors of 5 to 40 fibres brought the numbering to within
  one winding of the team's and lowered the lines by 6 to 9 points.

## Files

| file | what it does |
|---|---|
| [`../../results/annotation_free/`](../../results/annotation_free/README.md) | the result files: each row of this README with the files behind it; checkpoints and files over 5 MB are listed there with their sizes, not stored |
| [`annotation_free_fit.sh`](annotation_free_fit.sh) | the three steps in one resumable command |
| [`fit_two_stage.sh`](fit_two_stage.sh), [`store_from_fit.sh`](store_from_fit.sh) | one fit in two stages; the store, the shell, the core filters and the dataset from a finished tracks-only fit |
| [`dataset_from_store.sh`](dataset_from_store.sh) | step 3's dataset from a ray store that exists already (our published one of PHerc. 0332): the core filters and the links; no fit, no winding model, no scan |
| [`prefetch_scan_rows.py`](prefetch_scan_rows.py), [`paths.sh`](paths.sh) | the scan rows of a z range into windcon's chunk cache; `VILLA`, `WINDCON`, `MODEL`, `TEAM_DIR` and villa's environment |
| [`compose_overrides.py`](compose_overrides.py), [`configs/`](configs/), [`check_configs.py`](check_configs.py) | the override files of the fits, and their check |
| [`fetch_dataset_PHerc0332.sh`](fetch_dataset_PHerc0332.sh) | PHerc. 0332's dataset folder, from the team's published parts |
| [`score/`](score/), [`queue/`](queue/) | the team's scorer and windcon's readings on a fit; the measurements and figures of "Measure it"; several fits side by side on one card |
| [`build_store.py`](../winding_inference/build_store.py), [`make_outer_shell.py`](../spiral_fit/make_outer_shell.py) | the ray store, from any fitted checkpoint; the outer shell, from the scan's mask |
| [`filter_tracks_core.py`](../spiral_fit/filter_tracks_core.py), [`filter_rays_core.py`](../winding_inference/filter_rays_core.py) | the core taken out: tracks by the rule of villa main's `track_inner_exclusion_radius`, which the pin lacks; ray crossings within a radius of the axis (either alone is enough) |
| [`shell_into_object_store.py`](../spiral_fit/shell_into_object_store.py) | villa main only: our mask shell into a copy of the team's object store, at a position a fit can read |
| [`line_windings.py`](../winding_inference/line_windings.py), [`anchor_windings.py`](../winding_inference/anchor_windings.py) | the team's line rule with windings per turn; the anchors by true winding, by ring and (`--height`) by height |
| [`line_series.py`](../winding_inference/line_series.py), [`anchor_step.py`](../winding_inference/anchor_step.py) | the two series of hand-traced lines against each other (radius, sector by sector; no fit); the step of a fit's numbering against the anchors between two heights, from the per-cell file of `score/anchors332.sh` (`anchors_fine_<run>.json`) |
| [`compare_with_reference.py`](../spiral_fit/compare_with_reference.py), [`local_agreement.py`](../spiral_fit/local_agreement.py) | a fit beside the team's checkpoint (lines, anchors, dense grid); two fits' surfaces under any numbering (`--by-angle`, `--by-height`) |
| [`line_residual_agreement.py`](../winding_inference/line_residual_agreement.py), [`ring_count_by_height.py`](../spiral_fit/ring_count_by_height.py) | two fits' residuals along the hand-traced lines (correlation, rms of the difference); a fit's winding number at fixed radii by height, from the dense grid's caches |
| [`store_vs_lines.py`](../winding_inference/store_vs_lines.py), [`count_profile.py`](../winding_inference/count_profile.py) | a ray store against the lines, with no fit; windings per voxel of radius in a store or between anchors |
| [`heldout_patches.py`](../spiral_fit/heldout_patches.py), [`render_windings.py`](../spiral_fit/render_windings.py), [`plot_render_windings.py`](../spiral_fit/plot_render_windings.py), [`plot_whole_scroll.py`](../winding_inference/plot_whole_scroll.py) | the team's held-out patch measure; the scan on whole windings of a fit, and the figures of those renders; this README's whole-scroll figures |
| [`patch_zones/`](../spiral_fit/patch_zones/) | on villa main: every patch of the team's store by class, direction, ring and height for any fits; a scorer of a checkpoint on all patches on the CPU; the residuals of the test per patch and the table of fits; the figure of "On the team's patches" |
| [`rays_for_scroll.sh`](../winding_inference/rays_for_scroll.sh), [`run.sh`](../winding_inference/run.sh) | the store recipe as one script, whose steps 1-4 `store_from_fit.sh` runs; a script of `winding_inference` in villa's environment |
| [`profile_start.py`](../winding_inference/profile_start.py) | a start checkpoint whose spiral has a store's count profile (the profile-start rows) |
| [`plot_line_residuals.py`](../winding_inference/plot_line_residuals.py), [`plot_lines_on_fit.py`](../winding_inference/plot_lines_on_fit.py) | read by `line_residual_agreement.py` and `plot_whole_scroll.py`: a fit's residual along the hand-traced lines; a fit's sheets on the plane of a line |

## Credits

The fitter (`fit_spiral.py`), the winding-inference loss, the winding model (`scrollprize/winding_model_9um`), the fit
settings, and the rule and the radius that keep the core's tracks out of a fit (`track_inner_exclusion_radius`, 230)
are the Scroll Prize team's, public in [villa](https://github.com/ScrollPrize/villa); so are the tracks and normals,
the scorers, the hand-traced lines, the winding anchors, the object store with its bands and strips, and the
reference fits of PHerc. 0332's
[spiral dataset](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/). Ours: the store recipe
without annotation (a store seeded on a tracks-only fit; rays cut at the scan's mask; the outer shell read off the
mask; no minimum crossing confidence), the two core filters (the one for tracks applies the team's rule at the
pin), the measurements and the tools.
