# CR10: realistic conditions, 10 cars, SC10RW

## primary family (one-sided, alpha 0.025, Holm over 3)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | maps_real (20) | copa_real (20) | 77.8 | 61.2 | +16.6 [+12.9, +20.1] | [+11.4, +22.4] | 0.0000 | 0.0000 | yes |
| mix | maps_real (20) | central_q_real (20) | 77.8 | 66.7 | +11.1 [+7.2, +15.0] | [+6.8, +15.5] | 0.0000 | 0.0000 | yes |
| mix | maps_real (20) | imitate_real (20) | 77.8 | 85.2 | -7.4 [-10.1, -4.8] | [-10.8, -4.2] | 1.0000 | 1.0000 | no |

## secondary family (one-sided, alpha 0.025, Holm over 3)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| new_patterns_mix | maps_real (20) | copa_real (20) | 66.9 | 42.2 | +24.7 [+19.6, +29.5] | [+19.0, +30.3] | 0.0000 | 0.0000 | yes |
| new_patterns_mix | maps_real (20) | central_q_real (20) | 66.9 | 54.5 | +12.4 [+7.2, +17.5] | [+7.0, +17.8] | 0.0000 | 0.0000 | yes |
| new_patterns_mix | maps_real (20) | imitate_real (20) | 66.9 | 75.6 | -8.7 [-12.9, -4.9] | [-13.4, -4.3] | 1.0000 | 0.9998 | no |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| ideal | maps_real (20) | copa_real (20) | 85.4 | 68.4 | +17.0 [+12.7, +21.2] | [+10.8, +23.8] |
| ideal | maps_real (20) | central_q_real (20) | 85.4 | 79.2 | +6.2 [+2.1, +10.2] | [+1.2, +11.0] |
| ideal | maps_real (20) | imitate_real (20) | 85.4 | 95.1 | -9.7 [-12.6, -6.9] | [-14.0, -5.8] |
| mix | copa_real (20) | scheduler (1) | 61.2 | 76.9 | -15.6 [-18.1, -13.1] | [-21.0, -10.5] |
| mix | central_q_real (20) | scheduler (1) | 66.7 | 76.9 | -10.2 [-13.2, -7.4] | [-14.2, -6.2] |
| mix | imitate_real (20) | scheduler (1) | 85.2 | 76.9 | +8.3 [+7.7, +8.9] | [+5.3, +11.6] |
| ideal | copa_real (20) | scheduler (1) | 68.4 | 99.4 | -31.0 [-34.2, -27.7] | [-38.3, -24.3] |
| ideal | central_q_real (20) | scheduler (1) | 79.2 | 99.4 | -20.2 [-23.1, -17.2] | [-24.6, -16.0] |
| ideal | imitate_real (20) | scheduler (1) | 95.1 | 99.4 | -4.3 [-5.2, -3.5] | [-7.4, -1.5] |
| new_patterns_mix | copa_real (20) | scheduler (1) | 42.2 | 64.0 | -21.7 [-25.0, -18.4] | [-26.9, -16.6] |
| new_patterns_mix | central_q_real (20) | scheduler (1) | 54.5 | 64.0 | -9.5 [-13.2, -6.0] | [-14.2, -4.8] |
| new_patterns_mix | imitate_real (20) | scheduler (1) | 75.6 | 64.0 | +11.7 [+10.2, +13.2] | [+7.8, +15.8] |
| mix | maps_real (20) | scheduler (1) | 77.8 | 76.9 | +0.9 [-1.8, +3.4] | [-3.0, +4.9] |
| ideal | maps_real (20) | scheduler (1) | 85.4 | 99.4 | -14.0 [-16.8, -11.3] | [-18.2, -10.2] |
| new_patterns_mix | maps_real (20) | scheduler (1) | 66.9 | 64.0 | +2.9 [-1.0, +6.4] | [-2.1, +7.8] |
