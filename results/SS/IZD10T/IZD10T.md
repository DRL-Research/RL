# IZD10: copying the scheduler in realistic conditions, 10 cars, DI10RW

## primary family (one-sided, alpha 0.025, Holm over 2)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | imitate_real (20) | scheduler (1) | 79.3 | 62.3 | +17.1 [+16.2, +17.9] | [+13.5, +20.4] | 0.0000 | 0.0000 | yes |
| mix | imitate_real (20) | imitate_zero (20) | 79.3 | 56.9 | +22.5 [+21.2, +23.7] | [+18.8, +26.2] | 0.0000 | 0.0000 | yes |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| ideal | imitate_real (20) | scheduler (1) | 88.7 | 93.8 | -5.1 [-6.3, -3.9] | [-9.9, -0.5] |
| ideal | imitate_real (20) | imitate_zero (20) | 88.7 | 67.8 | +20.9 [+18.9, +23.0] | [+15.8, +26.0] |
| mix | imitate_zero (20) | scheduler (1) | 56.9 | 62.3 | -5.4 [-6.3, -4.5] | [-10.0, -0.9] |
| ideal | imitate_zero (20) | scheduler (1) | 67.8 | 93.8 | -26.0 [-27.7, -24.3] | [-32.7, -19.0] |
