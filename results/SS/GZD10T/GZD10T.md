# GZD10: guided MAPS (guided_3) in realistic conditions, DI10RW

## primary family (one-sided, alpha 0.025, Holm over 2)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | guided (20) | scheduler (1) | 78.9 | 62.3 | +16.6 [+15.6, +17.5] | [+13.0, +19.9] | 0.0000 | 0.0000 | yes |
| mix | guided (20) | copying - 2 points (20) | 78.9 | 77.4 | +1.5 [+0.2, +2.7] | [-0.7, +3.9] | 0.0117 | 0.0147 | yes |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| mix | guided (20) | imitate_real (20) | 78.9 | 79.3 | -0.5 [-1.8, +0.8] | [-2.7, +1.9] |
| ideal | guided (20) | imitate_real (20) | 90.5 | 88.7 | +1.8 [+0.2, +3.4] | [-1.0, +4.7] |
| ideal | guided (20) | scheduler (1) | 90.5 | 93.8 | -3.3 [-4.3, -2.3] | [-8.0, +0.9] |
