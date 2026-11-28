# rays_team_s1 (z 1560-2560, 25000 steps) beside the team's fits

Slice lines, the team's scorer (s1_score.slice_window). Each row pools both sides over the lines both count (200 or more points inside the fit on both sides); 'above' = lines on which our share is the larger.

| window | fit | lines | points ours / theirs | <1/4 ours / theirs | <1/2 ours / theirs | jumps per 1,000 ours / theirs | lines ours above: <1/4, <1/2 |
|---|---|---|---|---|---|---|---|
| all | ours, the team's own pooling | 9 of 51 | 25,734 | 50.0 | 80.6 | 1.09 | |
| all | team MSEM6 s1 (villa main, all annotations) | 9 | 25,734 / 27,692 | 50.0 / 58.0 | 80.6 / 86.7 | 1.09 / 1.37 | 0, 2 of 9 |
| all | team MSEM6 s2 | 9 | 25,734 / 27,692 | 50.0 / 58.1 | 80.6 / 86.9 | 1.09 / 1.01 | 0, 1 of 9 |
| all | team #81 s1 (2026-11-03) | 9 | 25,734 / 27,667 | 50.0 / 57.7 | 80.6 / 86.8 | 1.09 / 1.12 | 0, 0 of 9 |
| all | team M6 s1 | 9 | 25,734 / 27,696 | 50.0 / 58.4 | 80.6 / 87.5 | 1.09 / 0.72 | 0, 0 of 9 |
| all | team M8 s1 | 9 | 25,734 / 27,708 | 50.0 / 59.0 | 80.6 / 87.5 | 1.09 / 0.58 | 0, 0 of 9 |
| z1900_2900 | ours, the team's own pooling | 9 of 18 | 24,682 | 49.7 | 80.3 | 1.13 | |
| z1900_2900 | team MSEM6 s1 (villa main, all annotations) | 9 | 24,682 / 26,640 | 49.7 / 58.0 | 80.3 / 86.7 | 1.13 / 1.43 | 0, 2 of 9 |
| z1900_2900 | team MSEM6 s2 | 9 | 24,682 / 26,640 | 49.7 / 58.3 | 80.3 / 87.1 | 1.13 / 1.01 | 0, 0 of 9 |
| z1900_2900 | team #81 s1 (2026-11-03) | 9 | 24,682 / 26,615 | 49.7 / 57.6 | 80.3 / 86.7 | 1.13 / 1.13 | 0, 0 of 9 |
| z1900_2900 | team M6 s1 | 9 | 24,682 / 26,644 | 49.7 / 58.3 | 80.3 / 87.5 | 1.13 / 0.75 | 0, 0 of 9 |
| z1900_2900 | team M8 s1 | 9 | 24,682 / 26,656 | 49.7 / 59.0 | 80.3 / 87.5 | 1.13 / 0.56 | 0, 0 of 9 |
| z2902_5098 | ours: no line of this window has 2 or more points in z [1562, 2558) | 0 | | | | | |
| z3350_4300 | ours: no line of this window has 2 or more points in z [1562, 2558) | 0 | | | | | |

Anchors, the team's rule (s1_score.score_anchors) on records with z in [1560, 2560). (i) as defined; (ii) with the run's one whole-number offset k = -9 (most records of both sets correct); (iii) legacy median-centred.

| records | in range: records / fibres | (i) correct % | (i) equal-fibre off % | (ii) correct % | (ii) equal-fibre off % | (iii) median-centred % |
|---|---|---|---|---|---|---|
| held | 574 / 11 | 0.0 | 100.0 | 72.5 | 50.7 | 66.0 |
| train | 4,081 / 76 | 0.0 | 100.0 | 54.1 | 63.4 | 41.0 |

Fibres whose records all lie in the range: ours beside the team's per-fibre counts (correct % / equal-fibre off %; the team's fits cover z 690-8395).

| records | fibres / records | ours (i) | ours (ii) | ours (iii) median-centred % | team MSEM6 s1 (villa main, all annotations) | team MSEM6 s2 | team #81 s1 (2026-11-03) | team M6 s1 | team M8 s1 |
|---|---|---|---|---|---|---|---|---|---|
| held | 1 / 371 | 0.0 / 100.0 | 85.2 / 14.8 | 71.2 | 92.5 / 7.5 | 91.6 / 8.4 | 91.4 / 8.6 | 90.3 / 9.7 | 91.1 / 8.9 |
| train | 13 / 2,251 | 0.0 / 100.0 | 67.7 / 59.7 | 54.2 | 97.6 / 3.0 | 97.7 / 3.1 | 98.1 / 2.1 | 97.9 / 2.5 | 97.7 / 2.6 |

The team's fits on every record (whole scroll): correct % / equal-fibre off % / median-centred %.

| records | team MSEM6 s1 (villa main, all annotations) | team MSEM6 s2 | team #81 s1 (2026-11-03) | team M6 s1 | team M8 s1 |
|---|---|---|---|---|---|
| held | 83.3 / 23.3 / 70.2 (3,522 records, 22 fibres) | 83.6 / 22.7 / 70.0 (3,522 records, 22 fibres) | 85.2 / 20.2 / 71.5 (3,522 records, 22 fibres) | 85.0 / 19.8 / 71.8 (3,522 records, 22 fibres) | 85.4 / 19.1 / 71.6 (3,522 records, 22 fibres) |
| train | 94.4 / 10.9 / 84.4 (20,930 records, 172 fibres) | 94.4 / 10.9 / 84.4 (20,930 records, 172 fibres) | 97.3 / 4.0 / 85.5 (20,930 records, 172 fibres) | 97.0 / 4.2 / 85.2 (20,930 records, 172 fibres) | 97.1 / 3.7 / 85.1 (20,930 records, 172 fibres) |
