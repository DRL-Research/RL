# CMR12: realistic conditions, 12 cars, SC12RW

## primary family (one-sided, alpha 0.025, Holm over 3)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | maps_real (20) | hammer_real (20) | 72.3 | 17.3 | +54.9 [+50.0, +59.8] | [+48.7, +60.8] | 0.0000 | 0.0000 | yes |
| mix | maps_real (20) | copa_real (20) | 72.3 | 49.4 | +22.9 [+18.7, +27.0] | [+17.7, +28.1] | 0.0000 | 0.0000 | yes |
| mix | maps_real (20) | central_q_real (20) | 72.3 | 52.8 | +19.5 [+16.8, +22.1] | [+16.0, +23.0] | 0.0000 | 0.0000 | yes |

## secondary family (one-sided, alpha 0.025, Holm over 3)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| new_patterns_mix | maps_real (20) | hammer_real (20) | 66.2 | 13.2 | +53.0 [+49.2, +56.5] | [+48.8, +57.0] | 0.0000 | 0.0000 | yes |
| new_patterns_mix | maps_real (20) | copa_real (20) | 66.2 | 39.6 | +26.6 [+22.1, +31.1] | [+21.6, +31.8] | 0.0000 | 0.0000 | yes |
| new_patterns_mix | maps_real (20) | central_q_real (20) | 66.2 | 43.6 | +22.6 [+19.2, +26.0] | [+18.9, +26.3] | 0.0000 | 0.0000 | yes |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| ideal | maps_real (20) | hammer_real (20) | 80.4 | 20.2 | +60.3 [+53.8, +66.5] | [+52.2, +67.6] |
| ideal | maps_real (20) | copa_real (20) | 80.4 | 59.3 | +21.1 [+15.4, +27.0] | [+13.7, +29.3] |
| ideal | maps_real (20) | central_q_real (20) | 80.4 | 69.2 | +11.2 [+7.9, +14.6] | [+6.7, +15.8] |
| mix | hammer_real (20) | scheduler (1) | 17.3 | 58.5 | -41.2 [-45.8, -36.3] | [-48.3, -33.8] |
| mix | copa_real (20) | scheduler (1) | 49.4 | 58.5 | -9.1 [-13.0, -5.2] | [-15.8, -2.9] |
| mix | central_q_real (20) | scheduler (1) | 52.8 | 58.5 | -5.7 [-7.9, -3.5] | [-11.0, -0.5] |
| ideal | hammer_real (20) | scheduler (1) | 20.2 | 86.9 | -66.7 [-72.7, -60.3] | [-76.4, -55.8] |
| ideal | copa_real (20) | scheduler (1) | 59.3 | 86.9 | -27.6 [-33.3, -22.0] | [-37.6, -17.6] |
| ideal | central_q_real (20) | scheduler (1) | 69.2 | 86.9 | -17.7 [-20.8, -14.7] | [-25.3, -9.5] |
| new_patterns_mix | hammer_real (20) | scheduler (1) | 13.2 | 49.8 | -36.6 [-39.5, -33.4] | [-41.6, -31.6] |
| new_patterns_mix | copa_real (20) | scheduler (1) | 39.6 | 49.8 | -10.2 [-14.2, -6.1] | [-15.5, -4.7] |
| new_patterns_mix | central_q_real (20) | scheduler (1) | 43.6 | 49.8 | -6.2 [-9.0, -3.4] | [-10.5, -2.0] |
