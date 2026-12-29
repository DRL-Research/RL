# HR10: realistic conditions, 10 cars, SC10RW

## primary family (one-sided, alpha 0.025, Holm over 1)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | maps_real (20) | hammer_real (20) | 77.8 | 42.2 | +35.6 [+32.2, +38.8] | [+29.0, +42.2] | 0.0000 | 0.0000 | yes |

## secondary family (one-sided, alpha 0.025, Holm over 1)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| new_patterns_mix | maps_real (20) | hammer_real (20) | 66.9 | 19.1 | +47.8 [+43.7, +51.5] | [+42.7, +52.6] | 0.0000 | 0.0000 | yes |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| ideal | maps_real (20) | hammer_real (20) | 85.4 | 50.7 | +34.7 [+30.7, +38.8] | [+26.7, +42.6] |
| mix | hammer_real (20) | scheduler (1) | 42.2 | 76.9 | -34.7 [-36.7, -32.5] | [-41.3, -28.1] |
| ideal | hammer_real (20) | scheduler (1) | 50.7 | 99.4 | -48.7 [-51.7, -45.7] | [-57.1, -40.0] |
| new_patterns_mix | hammer_real (20) | scheduler (1) | 19.1 | 64.0 | -44.9 [-46.0, -43.7] | [-49.2, -40.1] |
| mix | maps_real (20) | scheduler (1) | 77.8 | 76.9 | +0.9 [-1.8, +3.4] | [-3.0, +5.0] |
| ideal | maps_real (20) | scheduler (1) | 85.4 | 99.4 | -14.0 [-16.8, -11.3] | [-18.1, -10.2] |
| new_patterns_mix | maps_real (20) | scheduler (1) | 66.9 | 64.0 | +2.9 [-1.0, +6.4] | [-2.2, +7.8] |
