# Held-out patch measure on z 2500-3500 (the team's 600-patch hold-out, the 126 with area in the window)

Frozen area = the window area of each patch (heldout_patches.py eval-set, the rule of the team's eval/window_eval_set.json); fraction = sum satisfied / sum frozen (s1_score.held_patches).

| fit | all 126 | wholly inside (n) | crossing an end (n) | r 0-400 | 400-700 | 700-1000 | > 1000 |
|---|---|---|---|---|---|---|---|
| team_s1_z2500_3500 | 70.6 % (126) | 61.0 % (28) | 73.5 % (98) | 45.0 % (16) | 75.8 % (34) | 73.2 % (44) | 75.1 % (32) |
| team_s2_z2500_3500 | 70.7 % (126) | 61.0 % (28) | 73.6 % (98) | 44.4 % (16) | 75.7 % (34) | 74.1 % (44) | 74.3 % (32) |
| T1_s1 | 74.1 % (126) | 66.4 % (28) | 76.4 % (98) | 69.0 % (16) | 88.8 % (34) | 81.3 % (44) | 34.9 % (32) |
| T1r36_s1 | 87.3 % (126) | 85.2 % (28) | 87.9 % (98) | 81.8 % (16) | 90.7 % (34) | 87.2 % (44) | 84.8 % (32) |

The team's published per-patch numbers (whole patches, the fit over z 690-8395), same 126 patches:

| team seed | published fraction, 597 patches | the 126 patches with window area (whole patches) |
|---|---|---|
| s1 | 70.27 % | 70.2 % (126) |
| s2 | 69.97 % | 69.8 % (126) |

Per patch, window fraction (satisfied / window area): how many patches each fit satisfies more than the team's s1 restricted to the window, equal, less:

| fit | more | equal | less | median per-patch fraction |
|---|---|---|---|---|
| team_s1_z2500_3500 | 0 | 126 | 0 | 76.6 % |
| team_s2_z2500_3500 | 47 | 18 | 61 | 74.1 % |
| T1_s1 | 80 | 4 | 42 | 84.0 % |
| T1r36_s1 | 93 | 5 | 28 | 92.3 % |
