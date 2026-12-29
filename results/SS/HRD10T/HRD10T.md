# HRD10: realistic conditions, 10 cars, DI10RW

## primary family (one-sided, alpha 0.025, Holm over 1)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | maps_real (20) | hammer_real (20) | 65.3 | 40.5 | +24.8 [+20.2, +28.7] | [+18.2, +30.8] | 0.0000 | 0.0000 | yes |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| ideal | maps_real (20) | hammer_real (20) | 71.4 | 45.3 | +26.1 [+21.6, +30.2] | [+20.2, +32.0] |
| mix | hammer_real (20) | scheduler (1) | 40.5 | 62.3 | -21.8 [-23.7, -20.1] | [-27.3, -16.2] |
| ideal | hammer_real (20) | scheduler (1) | 45.3 | 93.8 | -48.5 [-50.6, -46.2] | [-56.4, -40.3] |
| mix | maps_real (20) | scheduler (1) | 65.3 | 62.3 | +3.0 [-1.3, +6.4] | [-3.1, +8.3] |
| ideal | maps_real (20) | scheduler (1) | 71.4 | 93.8 | -22.3 [-26.2, -19.0] | [-29.5, -15.8] |
