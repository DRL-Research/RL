# GZ10: guided MAPS (guided_3) in realistic conditions, SC10RW

## primary family (one-sided, alpha 0.025, Holm over 2)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | guided (20) | scheduler (1) | 88.3 | 76.9 | +11.4 [+10.9, +12.0] | [+8.3, +14.6] | 0.0000 | 0.0000 | yes |
| mix | guided (20) | copying - 2 points (20) | 88.3 | 83.0 | +5.3 [+4.5, +6.1] | [+3.7, +7.0] | 0.0000 | 0.0000 | yes |

## secondary family (one-sided, alpha 0.025, Holm over 2)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| new_patterns_mix | guided (20) | scheduler (1) | 84.6 | 64.0 | +20.6 [+19.9, +21.3] | [+17.1, +24.4] | 0.0000 | 0.0000 | yes |
| new_patterns_mix | guided (20) | copying - 2 points (20) | 84.6 | 73.8 | +10.8 [+9.6, +12.0] | [+8.4, +13.4] | 0.0000 | 0.0000 | yes |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| mix | guided (20) | imitate_real (20) | 88.3 | 85.0 | +3.3 [+2.5, +4.1] | [+1.7, +5.0] |
| ideal | guided (20) | imitate_real (20) | 96.1 | 96.4 | -0.3 [-1.7, +1.1] | [-2.3, +1.8] |
| new_patterns_mix | guided (20) | imitate_real (20) | 84.6 | 75.8 | +8.8 [+7.6, +10.0] | [+6.4, +11.3] |
| ideal | guided (20) | scheduler (1) | 96.1 | 99.4 | -3.3 [-4.2, -2.6] | [-5.3, -1.2] |
