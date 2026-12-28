# SA10: realistic conditions, 10 cars, SC10RW

## primary family (one-sided, alpha 0.025, Holm over 1)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | maps_real (20) | social_real (20) | 77.8 | 77.7 | +0.1 [-3.3, +3.5] | [-3.8, +4.1] | 0.4681 | 0.4735 | no |

## secondary family (one-sided, alpha 0.025, Holm over 1)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| new_patterns_mix | maps_real (20) | social_real (20) | 66.9 | 65.9 | +1.0 [-4.1, +6.0] | [-4.4, +6.2] | 0.3452 | 0.3524 | no |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| ideal | maps_real (20) | social_real (20) | 85.4 | 82.2 | +3.2 [-0.2, +6.6] | [-1.1, +7.7] |
| mix | social_real (20) | scheduler (1) | 77.7 | 76.9 | +0.8 [-1.5, +2.9] | [-3.4, +5.1] |
| ideal | social_real (20) | scheduler (1) | 82.2 | 99.4 | -17.2 [-19.2, -15.1] | [-21.6, -13.1] |
| new_patterns_mix | social_real (20) | scheduler (1) | 65.9 | 64.0 | +1.9 [-1.6, +5.3] | [-3.2, +7.1] |
| mix | maps_real (20) | scheduler (1) | 77.8 | 76.9 | +0.9 [-1.8, +3.4] | [-3.0, +5.0] |
| ideal | maps_real (20) | scheduler (1) | 85.4 | 99.4 | -14.0 [-16.8, -11.3] | [-18.1, -10.2] |
| new_patterns_mix | maps_real (20) | scheduler (1) | 66.9 | 64.0 | +2.9 [-1.0, +6.4] | [-2.2, +7.8] |
