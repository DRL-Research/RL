# HR12: realistic conditions, 12 cars, SC12RW

## primary family (one-sided, alpha 0.025, Holm over 1)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | maps_real (20) | hammer_real (20) | 72.3 | 28.2 | +44.1 [+41.4, +46.5] | [+37.5, +49.7] | 0.0000 | 0.0000 | yes |

## secondary family (one-sided, alpha 0.025, Holm over 1)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| new_patterns_mix | maps_real (20) | hammer_real (20) | 66.2 | 18.0 | +48.2 [+45.5, +50.7] | [+43.6, +52.3] | 0.0000 | 0.0000 | yes |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| ideal | maps_real (20) | hammer_real (20) | 80.4 | 33.5 | +47.0 [+43.4, +50.3] | [+38.3, +54.9] |
| mix | hammer_real (20) | scheduler (1) | 28.2 | 58.5 | -30.3 [-32.2, -28.1] | [-36.7, -23.6] |
| ideal | hammer_real (20) | scheduler (1) | 33.5 | 86.9 | -53.4 [-56.4, -50.1] | [-63.5, -42.8] |
| new_patterns_mix | hammer_real (20) | scheduler (1) | 18.0 | 49.8 | -31.8 [-33.4, -29.9] | [-36.6, -26.8] |
| mix | maps_real (20) | scheduler (1) | 72.3 | 58.5 | +13.8 [+12.3, +15.2] | [+8.9, +18.4] |
| ideal | maps_real (20) | scheduler (1) | 80.4 | 86.9 | -6.4 [-7.8, -5.0] | [-12.0, -0.3] |
| new_patterns_mix | maps_real (20) | scheduler (1) | 66.2 | 49.8 | +16.4 [+14.4, +18.3] | [+12.5, +20.3] |
