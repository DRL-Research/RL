# QTD10: realistic conditions, 10 cars, DI10RW

## primary family (one-sided, alpha 0.025, Holm over 1)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | maps_real (20) | qmix_ideal (20) | 65.3 | 64.2 | +1.1 [-3.8, +5.5] | [-4.2, +6.1] | 0.3113 | 0.3279 | no |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| ideal | maps_real (20) | qmix_ideal (20) | 71.4 | 69.9 | +1.5 [-4.0, +6.9] | [-4.9, +8.2] |
| mix | qmix_ideal (20) | scheduler (1) | 64.2 | 62.3 | +1.9 [-0.8, +4.2] | [-3.1, +6.8] |
| ideal | qmix_ideal (20) | scheduler (1) | 69.9 | 93.8 | -23.8 [-28.1, -19.9] | [-31.1, -17.0] |
| mix | maps_real (20) | scheduler (1) | 65.3 | 62.3 | +3.0 [-1.3, +6.4] | [-3.1, +8.3] |
| ideal | maps_real (20) | scheduler (1) | 71.4 | 93.8 | -22.3 [-26.2, -19.0] | [-29.5, -15.8] |
