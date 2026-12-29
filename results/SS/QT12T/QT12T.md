# QT12: realistic conditions, 12 cars, SC12RW

## primary family (one-sided, alpha 0.025, Holm over 1)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | maps_real (20) | qmix_ideal (50) | 72.3 | 65.0 | +7.3 [+5.4, +9.2] | [+4.6, +10.1] | 0.0000 | 0.0000 | yes |

## secondary family (one-sided, alpha 0.025, Holm over 1)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| new_patterns_mix | maps_real (20) | qmix_ideal (50) | 66.2 | 58.0 | +8.2 [+5.7, +10.6] | [+5.2, +11.1] | 0.0000 | 0.0000 | yes |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| ideal | maps_real (20) | qmix_ideal (50) | 80.4 | 81.0 | -0.6 [-2.7, +1.6] | [-4.4, +3.3] |
| mix | qmix_ideal (50) | scheduler (1) | 65.0 | 58.5 | +6.5 [+5.2, +7.6] | [+1.5, +11.2] |
| ideal | qmix_ideal (50) | scheduler (1) | 81.0 | 86.9 | -5.9 [-7.6, -4.2] | [-12.8, +1.7] |
| new_patterns_mix | qmix_ideal (50) | scheduler (1) | 58.0 | 49.8 | +8.2 [+6.7, +9.7] | [+4.6, +11.8] |
| mix | maps_real (20) | scheduler (1) | 72.3 | 58.5 | +13.8 [+12.3, +15.2] | [+8.9, +18.4] |
| ideal | maps_real (20) | scheduler (1) | 80.4 | 86.9 | -6.4 [-7.8, -5.0] | [-11.9, -0.2] |
| new_patterns_mix | maps_real (20) | scheduler (1) | 66.2 | 49.8 | +16.4 [+14.4, +18.3] | [+12.6, +20.2] |
