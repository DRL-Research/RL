# RM10: realistic conditions, 10 cars, SC10RW

## primary family (one-sided, alpha 0.025, Holm over 1)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | maps_real (50) | zero_real (50) | 79.0 | 71.0 | +8.0 [+5.7, +10.3] | [+4.2, +12.1] | 0.0000 | 0.0000 | yes |

## secondary family (one-sided, alpha 0.025, Holm over 1)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| new_patterns_mix | maps_real (50) | zero_real (50) | 70.0 | 56.2 | +13.7 [+10.4, +17.1] | [+10.0, +17.6] | 0.0000 | 0.0000 | yes |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| ideal | maps_real (50) | zero_real (50) | 85.6 | 78.6 | +7.0 [+4.2, +9.9] | [+2.0, +12.6] |
| mix | zero_real (50) | scheduler (1) | 71.0 | 76.9 | -5.8 [-7.8, -3.9] | [-10.1, -1.7] |
| ideal | zero_real (50) | scheduler (1) | 78.6 | 99.4 | -20.8 [-23.1, -18.6] | [-27.2, -15.5] |
| new_patterns_mix | zero_real (50) | scheduler (1) | 56.2 | 64.0 | -7.7 [-10.6, -4.9] | [-12.4, -3.0] |
| mix | maps_real (50) | scheduler (1) | 79.0 | 76.9 | +2.1 [+0.9, +3.3] | [-0.7, +5.3] |
| ideal | maps_real (50) | scheduler (1) | 85.6 | 99.4 | -13.8 [-15.5, -12.1] | [-16.6, -10.9] |
| new_patterns_mix | maps_real (50) | scheduler (1) | 70.0 | 64.0 | +6.0 [+4.2, +7.7] | [+2.7, +9.5] |
