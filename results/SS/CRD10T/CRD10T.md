# CRD10: realistic conditions, 10 cars, DI10RW

## primary family (one-sided, alpha 0.025, Holm over 3)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | maps_real (20) | copa_real (20) | 65.3 | 50.7 | +14.5 [+9.6, +18.8] | [+8.9, +19.7] | 0.0000 | 0.0000 | yes |
| mix | maps_real (20) | central_q_real (20) | 65.3 | 52.7 | +12.5 [+7.9, +16.4] | [+7.6, +17.1] | 0.0000 | 0.0000 | yes |
| mix | maps_real (20) | imitate_real (20) | 65.3 | 78.8 | -13.6 [-17.9, -10.1] | [-18.9, -8.9] | 1.0000 | 1.0000 | no |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| ideal | maps_real (20) | copa_real (20) | 71.4 | 53.7 | +17.7 [+13.0, +22.0] | [+12.2, +23.2] |
| ideal | maps_real (20) | central_q_real (20) | 71.4 | 57.7 | +13.7 [+8.9, +18.2] | [+8.2, +19.3] |
| ideal | maps_real (20) | imitate_real (20) | 71.4 | 87.8 | -16.4 [-20.5, -12.8] | [-22.0, -11.6] |
| mix | copa_real (20) | scheduler (1) | 50.7 | 62.3 | -11.5 [-14.0, -9.1] | [-16.8, -6.3] |
| mix | central_q_real (20) | scheduler (1) | 52.7 | 62.3 | -9.5 [-11.4, -7.8] | [-14.2, -5.1] |
| mix | imitate_real (20) | scheduler (1) | 78.8 | 62.3 | +16.6 [+15.9, +17.3] | [+13.1, +20.0] |
| ideal | copa_real (20) | scheduler (1) | 53.7 | 93.8 | -40.0 [-42.7, -37.4] | [-47.5, -32.5] |
| ideal | central_q_real (20) | scheduler (1) | 57.7 | 93.8 | -36.0 [-39.0, -33.2] | [-41.8, -30.2] |
| ideal | imitate_real (20) | scheduler (1) | 87.8 | 93.8 | -6.0 [-7.2, -4.7] | [-11.3, -1.1] |
| mix | maps_real (20) | scheduler (1) | 65.3 | 62.3 | +3.0 [-1.3, +6.3] | [-2.9, +8.4] |
| ideal | maps_real (20) | scheduler (1) | 71.4 | 93.8 | -22.3 [-26.3, -19.0] | [-29.4, -15.9] |
