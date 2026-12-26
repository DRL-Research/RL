# DL: delays under one second

## Tested (one-sided, alpha 0.025, Holm over 8)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| 10 cars, 0.2 s, message one step old | maps (45) | scheduler (1) | 86.7 | 96.9 | -10.1 [-11.9, -8.4] | [-14.3, -5.5] | 1.0000 | 1.0000 | no |
| 10 cars, 0.4 s, message one step old | maps (45) | scheduler (1) | 86.7 | 94.4 | -7.6 [-9.4, -5.9] | [-11.7, -3.7] | 1.0000 | 1.0000 | no |
| 10 cars, 0.6 s, message one step old | maps (45) | scheduler (1) | 86.7 | 89.4 | -2.6 [-4.4, -0.9] | [-7.8, +3.0] | 1.0000 | 1.0000 | no |
| 10 cars, 0.8 s, message one step old | maps (45) | scheduler (1) | 86.7 | 90.0 | -3.3 [-5.0, -1.6] | [-7.7, +1.4] | 1.0000 | 1.0000 | no |
| 12 cars, 0.2 s, message one step old | maps (30) | scheduler (1) | 80.2 | 81.9 | -1.7 [-5.1, +1.1] | [-7.9, +4.0] | 1.0000 | 1.0000 | no |
| 12 cars, 0.4 s, message one step old | maps (30) | scheduler (1) | 80.2 | 81.2 | -1.1 [-4.5, +1.8] | [-8.6, +7.1] | 1.0000 | 1.0000 | no |
| 12 cars, 0.6 s, message one step old | maps (30) | scheduler (1) | 80.2 | 73.8 | +6.4 [+3.0, +9.3] | [-2.0, +15.2] | 0.0013 | 0.0016 | yes |
| 12 cars, 0.8 s, message one step old | maps (30) | scheduler (1) | 80.2 | 68.8 | +11.4 [+8.0, +14.3] | [+1.0, +22.9] | 0.0000 | 0.0000 | yes |

## Described, no tests

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| 8 cars, 0.2 s, message one step old | maps (10) | scheduler (1) | 88.9 | 99.4 | -10.5 [-14.7, -6.6] | [-16.1, -5.6] |
| 8 cars, 0.4 s, message one step old | maps (10) | scheduler (1) | 88.9 | 100.0 | -11.1 [-15.4, -7.2] | [-16.3, -6.7] |
| 8 cars, 0.6 s, message one step old | maps (10) | scheduler (1) | 88.9 | 97.5 | -8.6 [-12.9, -4.7] | [-14.3, -3.6] |
| 8 cars, 0.8 s, message one step old | maps (10) | scheduler (1) | 88.9 | 96.2 | -7.4 [-11.6, -3.4] | [-13.2, -1.9] |
| 8 cars, 0.4 s, MAPS waits too | maps (10) | scheduler (1) | 92.9 | 100.0 | -7.1 [-8.3, -5.6] | [-9.6, -4.7] |
| 8 cars, 0.8 s, MAPS waits too | maps (10) | scheduler (1) | 86.6 | 96.2 | -9.6 [-12.6, -6.2] | [-15.4, -4.0] |
| 10 cars, 0.4 s, MAPS waits too | maps (45) | scheduler (1) | 91.6 | 94.4 | -2.8 [-4.2, -1.4] | [-6.5, +1.1] |
| 10 cars, 0.8 s, MAPS waits too | maps (45) | scheduler (1) | 87.8 | 90.0 | -2.2 [-4.2, -0.3] | [-6.8, +2.9] |
| 12 cars, 0.4 s, MAPS waits too | maps (30) | scheduler (1) | 85.8 | 81.2 | +4.6 [+2.0, +6.8] | [-2.3, +12.4] |
| 12 cars, 0.8 s, MAPS waits too | maps (30) | scheduler (1) | 82.3 | 68.8 | +13.6 [+10.3, +16.2] | [+3.7, +23.8] |
