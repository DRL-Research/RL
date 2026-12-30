# IZ12: copying the scheduler in realistic conditions, 12 cars, SC12RW

## primary family (one-sided, alpha 0.025, Holm over 2)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | imitate_real (20) | scheduler (1) | 68.7 | 58.5 | +10.2 [+9.4, +11.1] | [+5.6, +14.7] | 0.0000 | 0.0000 | yes |
| mix | imitate_real (20) | imitate_zero (20) | 68.7 | 36.3 | +32.4 [+30.3, +34.2] | [+27.7, +36.7] | 0.0000 | 0.0000 | yes |

## secondary family (one-sided, alpha 0.025, Holm over 2)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| new_patterns_mix | imitate_real (20) | scheduler (1) | 57.8 | 49.8 | +8.1 [+6.9, +9.3] | [+5.1, +11.0] | 0.0000 | 0.0000 | yes |
| new_patterns_mix | imitate_real (20) | imitate_zero (20) | 57.8 | 23.9 | +34.0 [+31.8, +35.9] | [+30.8, +37.1] | 0.0000 | 0.0000 | yes |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| ideal | imitate_real (20) | scheduler (1) | 80.3 | 86.9 | -6.5 [-8.0, -5.0] | [-12.2, -0.2] |
| ideal | imitate_real (20) | imitate_zero (20) | 80.3 | 47.3 | +33.1 [+28.5, +37.2] | [+26.4, +39.7] |
| mix | imitate_zero (20) | scheduler (1) | 36.3 | 58.5 | -22.2 [-23.7, -20.3] | [-26.1, -18.0] |
| ideal | imitate_zero (20) | scheduler (1) | 47.3 | 86.9 | -39.6 [-43.5, -35.3] | [-48.4, -30.5] |
| new_patterns_mix | imitate_zero (20) | scheduler (1) | 23.9 | 49.8 | -25.9 [-27.4, -24.1] | [-29.5, -22.3] |
