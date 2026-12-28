# SA12: realistic conditions, 12 cars, SC12RW

## primary family (one-sided, alpha 0.025, Holm over 1)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | maps_real (20) | social_real (20) | 72.3 | 68.8 | +3.4 [+0.8, +6.1] | [-0.1, +7.2] | 0.0050 | 0.0105 | yes |

## secondary family (one-sided, alpha 0.025, Holm over 1)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| new_patterns_mix | maps_real (20) | social_real (20) | 66.2 | 60.6 | +5.6 [+2.1, +9.2] | [+1.6, +9.7] | 0.0007 | 0.0024 | yes |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| ideal | maps_real (20) | social_real (20) | 80.4 | 76.9 | +3.5 [+0.9, +6.3] | [-1.1, +8.4] |
| mix | social_real (20) | scheduler (1) | 68.8 | 58.5 | +10.3 [+8.0, +12.5] | [+4.1, +16.4] |
| ideal | social_real (20) | scheduler (1) | 76.9 | 86.9 | -10.0 [-12.4, -7.7] | [-18.1, -2.0] |
| new_patterns_mix | social_real (20) | scheduler (1) | 60.6 | 49.8 | +10.8 [+7.7, +13.7] | [+5.7, +15.8] |
| mix | maps_real (20) | scheduler (1) | 72.3 | 58.5 | +13.8 [+12.3, +15.2] | [+8.9, +18.4] |
| ideal | maps_real (20) | scheduler (1) | 80.4 | 86.9 | -6.4 [-7.8, -5.0] | [-12.0, -0.3] |
| new_patterns_mix | maps_real (20) | scheduler (1) | 66.2 | 49.8 | +16.4 [+14.4, +18.3] | [+12.5, +20.3] |
