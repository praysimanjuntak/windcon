# X2h25_b (z 3500-4500, 25000 steps) beside the team's fits

Slice lines, the team's scorer (s1_score.slice_window). Each row pools both sides over the lines both count (200 or more points inside the fit on both sides); 'above' = lines on which our share is the larger.

| window | fit | lines | points ours / theirs | <1/4 ours / theirs | <1/2 ours / theirs | jumps per 1,000 ours / theirs | lines ours above: <1/4, <1/2 |
|---|---|---|---|---|---|---|---|
| all | ours, the team's own pooling | 14 of 51 | 36,830 | 53.0 | 80.3 | 1.49 | |
| all | team MSEM6 s1 (villa main, all annotations) | 14 | 36,830 / 41,112 | 53.0 / 55.5 | 80.3 / 84.5 | 1.49 / 1.41 | 2, 2 of 14 |
| all | team MSEM6 s2 | 14 | 36,830 / 41,110 | 53.0 / 55.6 | 80.3 / 84.5 | 1.49 / 1.48 | 3, 1 of 14 |
| all | team #81 s1 (2026-11-03) | 14 | 36,830 / 41,091 | 53.0 / 55.9 | 80.3 / 85.0 | 1.49 / 1.10 | 3, 0 of 14 |
| all | team M6 s1 | 14 | 36,830 / 41,107 | 53.0 / 56.6 | 80.3 / 85.4 | 1.49 / 1.07 | 2, 0 of 14 |
| all | team M8 s1 | 14 | 36,830 / 41,109 | 53.0 / 56.3 | 80.3 / 85.4 | 1.49 / 1.00 | 3, 0 of 14 |
| z1900_2900 | ours: no line of this window has 2 or more points in z [3502, 4498) | 0 | | | | | |
| z2902_5098 | ours, the team's own pooling | 14 of 35 | 36,830 | 53.0 | 80.3 | 1.49 | |
| z2902_5098 | team MSEM6 s1 (villa main, all annotations) | 14 | 36,830 / 41,112 | 53.0 / 55.5 | 80.3 / 84.5 | 1.49 / 1.41 | 2, 2 of 14 |
| z2902_5098 | team MSEM6 s2 | 14 | 36,830 / 41,110 | 53.0 / 55.6 | 80.3 / 84.5 | 1.49 / 1.48 | 3, 1 of 14 |
| z2902_5098 | team #81 s1 (2026-11-03) | 14 | 36,830 / 41,091 | 53.0 / 55.9 | 80.3 / 85.0 | 1.49 / 1.10 | 3, 0 of 14 |
| z2902_5098 | team M6 s1 | 14 | 36,830 / 41,107 | 53.0 / 56.6 | 80.3 / 85.4 | 1.49 / 1.07 | 2, 0 of 14 |
| z2902_5098 | team M8 s1 | 14 | 36,830 / 41,109 | 53.0 / 56.3 | 80.3 / 85.4 | 1.49 / 1.00 | 3, 0 of 14 |
| z3350_4300 | ours, the team's own pooling | 13 of 18 | 32,532 | 52.3 | 79.2 | 1.57 | |
| z3350_4300 | team MSEM6 s1 (villa main, all annotations) | 13 | 32,532 / 36,814 | 52.3 / 54.6 | 79.2 / 82.5 | 1.57 / 1.58 | 3, 3 of 13 |
| z3350_4300 | team MSEM6 s2 | 13 | 32,532 / 36,812 | 52.3 / 54.8 | 79.2 / 82.5 | 1.57 / 1.68 | 4, 2 of 13 |
| z3350_4300 | team #81 s1 (2026-11-03) | 13 | 32,532 / 36,792 | 52.3 / 54.8 | 79.2 / 83.0 | 1.57 / 1.14 | 4, 1 of 13 |
| z3350_4300 | team M6 s1 | 13 | 32,532 / 36,809 | 52.3 / 55.6 | 79.2 / 83.5 | 1.57 / 1.22 | 3, 1 of 13 |
| z3350_4300 | team M8 s1 | 13 | 32,532 / 36,811 | 52.3 / 55.1 | 79.2 / 83.4 | 1.57 / 1.11 | 4, 1 of 13 |

Anchors, the team's rule (s1_score.score_anchors) on records with z in [3500, 4500). (i) as defined; (ii) with the run's one whole-number offset k = -10 (most records of both sets correct); (iii) legacy median-centred.

| records | in range: records / fibres | (i) correct % | (i) equal-fibre off % | (ii) correct % | (ii) equal-fibre off % | (iii) median-centred % |
|---|---|---|---|---|---|---|
| held | 564 / 11 | 0.0 | 100.0 | 47.9 | 57.6 | 37.8 |
| train | 3,926 / 76 | 0.0 | 100.0 | 41.1 | 70.1 | 22.9 |

(iv) Per fibre with 20 or more records in range: the share of its records whose fit winding minus w_cont lies within half a winding of the fibre's own median, pooled over those fibres (records within / records); their count and how many have a share above 90 %. A whole-number offset does not change it.

| records | fibres with 20+ records in range | their records | (iv) within 1/2 of own median % | fibres above 90 % |
|---|---|---|---|---|
| held | 11 | 564 | 73.8 | 1 of 11 |
| train | 60 | 3,726 | 72.0 | 13 of 60 |

Fibres whose records all lie in the range: ours beside the team's per-fibre counts (correct % / equal-fibre off %; the team's fits cover z 690-8395).

| records | fibres / records | ours (i) | ours (ii) | ours (iii) median-centred % | team MSEM6 s1 (villa main, all annotations) | team MSEM6 s2 | team #81 s1 (2026-11-03) | team M6 s1 | team M8 s1 |
|---|---|---|---|---|---|---|---|---|---|
| held | 2 / 353 | 0.0 / 100.0 | 51.3 / 53.8 | 27.8 | 81.0 / 18.5 | 82.4 / 17.1 | 89.0 / 11.3 | 89.8 / 10.4 | 90.1 / 10.1 |
| train | 13 / 2,012 | 0.0 / 100.0 | 47.2 / 61.7 | 33.0 | 94.1 / 25.0 | 93.9 / 25.1 | 96.7 / 3.3 | 96.7 / 3.8 | 97.0 / 2.4 |

The team's fits on every record (whole scroll): correct % / equal-fibre off % / median-centred %.

| records | team MSEM6 s1 (villa main, all annotations) | team MSEM6 s2 | team #81 s1 (2026-11-03) | team M6 s1 | team M8 s1 |
|---|---|---|---|---|---|
| held | 83.3 / 23.3 / 70.2 (3,522 records, 22 fibres) | 83.6 / 22.7 / 70.0 (3,522 records, 22 fibres) | 85.2 / 20.2 / 71.5 (3,522 records, 22 fibres) | 85.0 / 19.8 / 71.8 (3,522 records, 22 fibres) | 85.4 / 19.1 / 71.6 (3,522 records, 22 fibres) |
| train | 94.4 / 10.9 / 84.4 (20,930 records, 172 fibres) | 94.4 / 10.9 / 84.4 (20,930 records, 172 fibres) | 97.3 / 4.0 / 85.5 (20,930 records, 172 fibres) | 97.0 / 4.2 / 85.2 (20,930 records, 172 fibres) | 97.1 / 3.7 / 85.1 (20,930 records, 172 fibres) |
