# QT10: realistic conditions, 10 cars, SC10RW

## primary family (one-sided, alpha 0.025, Holm over 1)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | maps_real (50) | qmix_ideal (40) | 79.0 | 74.7 | +4.3 [+2.7, +5.9] | [+1.9, +6.7] | 0.0000 | 0.0000 | yes |

## secondary family (one-sided, alpha 0.025, Holm over 1)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| new_patterns_mix | maps_real (50) | qmix_ideal (40) | 70.0 | 63.2 | +6.8 [+4.3, +9.4] | [+3.9, +9.7] | 0.0000 | 0.0000 | yes |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| ideal | maps_real (50) | qmix_ideal (40) | 85.6 | 88.2 | -2.6 [-5.1, -0.0] | [-6.1, +1.3] |
| mix | qmix_ideal (40) | scheduler (1) | 74.7 | 76.9 | -2.2 [-3.3, -1.1] | [-4.9, +0.6] |
| ideal | qmix_ideal (40) | scheduler (1) | 88.2 | 99.4 | -11.2 [-13.1, -9.3] | [-15.9, -7.0] |
| new_patterns_mix | qmix_ideal (40) | scheduler (1) | 63.2 | 64.0 | -0.8 [-2.7, +0.9] | [-4.6, +3.2] |
| mix | maps_real (50) | scheduler (1) | 79.0 | 76.9 | +2.1 [+0.9, +3.3] | [-0.7, +5.3] |
| ideal | maps_real (50) | scheduler (1) | 85.6 | 99.4 | -13.8 [-15.5, -12.1] | [-16.7, -10.9] |
| new_patterns_mix | maps_real (50) | scheduler (1) | 70.0 | 64.0 | +6.0 [+4.2, +7.7] | [+2.7, +9.4] |
