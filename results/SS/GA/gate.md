# Guided MAPS: the gate (validation episodes, 4 seeds per arm)

| round | arm | deciding success | per seed | without disturbances |
|---|---|---:|---|---:|
| GA10 | maps | 81.1 | 75.6, 82.8, 81.4, 84.6 | 90.5 |
| GA10 | copy | 84.5 | 85.1, 83.0, 84.0, 85.8 | 93.3 |
| GA10 | guided_0 | 82.4 | 86.0, 75.6, 87.0, 81.0 | 89.8 |
| GA10 | guided_1 | 83.0 | 83.9, 87.6, 73.8, 86.8 | 86.1 |
| GA10 | guided_2 | 79.7 | 82.9, 80.4, 86.0, 69.5 | 85.6 |
| GA10 | guided_3 | 88.8 | 89.0, 89.8, 88.5, 87.8 | 97.2 |
| GA10 | guided_4 | 89.4 | 89.4, 90.5, 88.1, 89.6 | 97.2 |
| GA10 | guided_5 | 88.3 | 85.4, 89.9, 89.4, 88.5 | 97.0 |
| GA12 | maps | 77.0 | 81.9, 63.7, 85.0, 77.5 | 77.0 |
| GA12 | copy | 47.7 | 46.9, 41.2, 44.4, 58.1 | 47.7 |
| GA12 | guided_0 | 82.5 | 82.5, 82.5, 82.5, 82.5 | 82.5 |
| GA12 | guided_1 | 62.8 | 65.6, 61.9, 56.9, 66.9 | 62.8 |
| GA12 | guided_2 | 79.1 | 83.1, 78.1, 78.1, 76.9 | 79.1 |
| GA12 | guided_3 | 74.7 | 68.8, 75.0, 73.1, 81.9 | 74.7 |
| GA12 | guided_4 | 60.3 | 57.5, 60.6, 58.1, 65.0 | 60.3 |
| GA12 | guided_5 | 65.0 | 62.5, 63.7, 60.6, 73.1 | 65.0 |

Room to the limits (points; the smaller of the two rounds): guided_0 -1.1, guided_1 -12.2, guided_2 -3.8, guided_3 -0.3, guided_4 -14.7, guided_5 -10.0

Chosen setting: guided_3 (`--guide-weight 1 --guide-final 0.1 --guide-episodes 6000 --guide-margin 0.1`). Gate: FAIL
