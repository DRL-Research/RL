# IZ10: copying the scheduler in realistic conditions, 10 cars, SC10RW

## primary family (one-sided, alpha 0.025, Holm over 2)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | imitate_real (20) | scheduler (1) | 85.0 | 76.9 | +8.1 [+7.6, +8.7] | [+5.0, +11.5] | 0.0000 | 0.0000 | yes |
| mix | imitate_real (20) | imitate_zero (20) | 85.0 | 48.0 | +37.0 [+35.7, +38.3] | [+32.2, +41.9] | 0.0000 | 0.0000 | yes |

## secondary family (one-sided, alpha 0.025, Holm over 2)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| new_patterns_mix | imitate_real (20) | scheduler (1) | 75.8 | 64.0 | +11.8 [+10.8, +12.8] | [+8.2, +15.7] | 0.0000 | 0.0000 | yes |
| new_patterns_mix | imitate_real (20) | imitate_zero (20) | 75.8 | 29.2 | +46.6 [+44.4, +48.7] | [+43.1, +49.9] | 0.0000 | 0.0000 | yes |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| ideal | imitate_real (20) | scheduler (1) | 96.4 | 99.4 | -3.0 [-4.1, -1.9] | [-5.4, -0.7] |
| ideal | imitate_real (20) | imitate_zero (20) | 96.4 | 63.0 | +33.4 [+30.0, +36.9] | [+25.1, +42.1] |
| mix | imitate_zero (20) | scheduler (1) | 48.0 | 76.9 | -28.9 [-30.0, -27.7] | [-33.6, -24.5] |
| ideal | imitate_zero (20) | scheduler (1) | 63.0 | 99.4 | -36.4 [-39.7, -33.1] | [-45.4, -27.3] |
| new_patterns_mix | imitate_zero (20) | scheduler (1) | 29.2 | 64.0 | -34.8 [-36.6, -32.8] | [-39.2, -30.2] |
