| run | series | fibres used | k | held correct: as defined / best offset / median-centred (%) | held fibre consistency (%) (fibres > 90 %) | train correct as defined (%) | lines <1/4 / <1/2 (%) | jumps per 1,000 | D at r 230 / 400 / 700 / 1000 (windings) |
|---|---|---|---|---|---|---|---|---|---|
| WSc230_Va | rays, core out | 0 | -10 | 0.0 / 38.1 / 38.2 | 79.5 (2 of 22) | 0.0 | 55.9 / 84.7 | 0.78 | (no dense grid) |
| WSa5_Va | rays, core out | 5 | -1 | 16.9 / 40.9 / 43.5 | 72.3 (1 of 22) | 18.1 | 48.1 / 77.4 | 0.92 | (no dense grid) |
| WSa15_Va | rays, core out | 15 | -1 | 19.2 / 54.1 / 53.0 | 76.1 (0 of 22) | 23.0 | 50.3 / 79.2 | 1.28 | (no dense grid) |
| WSa40_Va | rays, core out | 40 | +0 | 32.6 / 32.6 / 42.1 | 71.4 (0 of 22) | 47.7 | 47.0 / 77.5 | 1.02 | (no dense grid) |
| team_s1 (all annotations) | team | 172 (all train) | +0 | 83.3 / 83.3 / 83.4 | 85.6 (8 of 22) | 94.4 | 57.0 / 85.8 | 1.04 | 0 by definition |

z window 690-8395: 3522 held records of 22 fibres, 51 lines / 152,137 points; train records per run: WSc230_Va 20,930, WSa5_Va 20,395, WSa15_Va 18,865, WSa40_Va 15,109. k = the run's best whole-number offset of the anchors; D = q_run - q_team at the radius (0 = the team's numbering). Held records are never an input; the train records are whatever each comparison was given (all train records, or those of the fibres outside an anchored run's subset).
