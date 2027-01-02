# XCD10: realistic conditions, 10 cars, DI10RW

## primary test (one-sided, alpha 0.025)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | imitate_real (20) | central_copy (20) | 79.3 | 62.5 | +16.9 [+15.7, +18.1] | [+13.9, +20.0] | 0.0000 | 0.0000 | yes |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| ideal | imitate_real (20) | central_copy (20) | 88.7 | 84.2 | +4.5 [+2.6, +6.4] | [+1.1, +7.8] |
| mix | central_copy (20) | scheduler (1) | 62.5 | 62.3 | +0.2 [-0.6, +1.0] | [-3.4, +3.7] |
| mix | imitate_real (20) | scheduler (1) | 79.3 | 62.3 | +17.1 [+16.2, +17.9] | [+13.5, +20.5] |
| mix | central_q_real (20) | scheduler (1) | 52.7 | 62.3 | -9.5 [-11.4, -7.8] | [-14.3, -5.1] |
| ideal | central_copy (20) | scheduler (1) | 84.2 | 93.8 | -9.5 [-11.1, -8.1] | [-14.7, -4.6] |
| ideal | imitate_real (20) | scheduler (1) | 88.7 | 93.8 | -5.1 [-6.3, -3.9] | [-9.7, -0.5] |
| ideal | central_q_real (20) | scheduler (1) | 57.7 | 93.8 | -36.0 [-39.0, -33.2] | [-41.8, -30.2] |
| mix | central_copy (20) | central_q_real (20) | 62.5 | 52.7 | +9.7 [+7.8, +11.7] | [+6.1, +13.3] |
| ideal | central_copy (20) | central_q_real (20) | 84.2 | 57.7 | +26.5 [+23.2, +29.8] | [+21.4, +31.8] |
