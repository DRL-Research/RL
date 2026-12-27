# IMR12: realistic conditions, 12 cars, SC12RW

## primary family (one-sided, alpha 0.025, Holm over 1)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | maps_real (20) | imitate_real (20) | 72.3 | 70.5 | +1.7 [-0.2, +3.6] | [-2.7, +6.7] | 0.0385 | 0.0457 | no |

## secondary family (one-sided, alpha 0.025, Holm over 1)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| new_patterns_mix | maps_real (20) | imitate_real (20) | 66.2 | 58.9 | +7.3 [+4.7, +9.8] | [+3.7, +11.1] | 0.0000 | 0.0000 | yes |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| ideal | maps_real (20) | imitate_real (20) | 80.4 | 81.9 | -1.4 [-4.0, +1.3] | [-6.2, +3.5] |
| mix | imitate_real (20) | scheduler (1) | 70.5 | 58.5 | +12.0 [+10.8, +13.2] | [+7.6, +16.4] |
| ideal | imitate_real (20) | scheduler (1) | 81.9 | 86.9 | -5.0 [-7.3, -2.9] | [-10.8, +1.3] |
| new_patterns_mix | imitate_real (20) | scheduler (1) | 58.9 | 49.8 | +9.1 [+7.5, +10.8] | [+6.1, +12.2] |
| mix | maps_real (20) | scheduler (1) | 72.3 | 58.5 | +13.8 [+12.3, +15.2] | [+8.9, +18.4] |
| ideal | maps_real (20) | scheduler (1) | 80.4 | 86.9 | -6.4 [-7.8, -5.0] | [-12.0, -0.3] |
| new_patterns_mix | maps_real (20) | scheduler (1) | 66.2 | 49.8 | +16.4 [+14.4, +18.3] | [+12.5, +20.3] |
