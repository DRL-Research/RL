# XC10: realistic conditions, 10 cars, SC10RW

## primary test (one-sided, alpha 0.025)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | imitate_real (20) | central_copy (20) | 85.0 | 75.9 | +9.1 [+8.1, +10.0] | [+6.0, +12.2] | 0.0000 | 0.0000 | yes |

## secondary test (one-sided, alpha 0.025)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| new_patterns_mix | imitate_real (20) | central_copy (20) | 75.8 | 69.4 | +6.4 [+5.1, +7.6] | [+3.9, +8.8] | 0.0000 | 0.0000 | yes |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| ideal | imitate_real (20) | central_copy (20) | 96.4 | 94.8 | +1.6 [+0.2, +3.0] | [-0.5, +3.8] |
| mix | central_copy (20) | scheduler (1) | 75.9 | 76.9 | -0.9 [-1.7, -0.1] | [-4.0, +1.8] |
| mix | imitate_real (20) | scheduler (1) | 85.0 | 76.9 | +8.1 [+7.6, +8.7] | [+5.0, +11.4] |
| mix | central_q_real (20) | scheduler (1) | 66.7 | 76.9 | -10.2 [-13.2, -7.4] | [-14.4, -6.3] |
| ideal | central_copy (20) | scheduler (1) | 94.8 | 99.4 | -4.6 [-5.6, -3.7] | [-7.1, -2.2] |
| ideal | imitate_real (20) | scheduler (1) | 96.4 | 99.4 | -3.0 [-4.1, -1.9] | [-5.5, -0.7] |
| ideal | central_q_real (20) | scheduler (1) | 79.2 | 99.4 | -20.2 [-23.1, -17.2] | [-24.6, -16.0] |
| new_patterns_mix | central_copy (20) | scheduler (1) | 69.4 | 64.0 | +5.4 [+4.7, +6.1] | [+1.9, +9.2] |
| new_patterns_mix | imitate_real (20) | scheduler (1) | 75.8 | 64.0 | +11.8 [+10.8, +12.8] | [+8.2, +15.8] |
| new_patterns_mix | central_q_real (20) | scheduler (1) | 54.5 | 64.0 | -9.5 [-13.2, -6.0] | [-14.3, -4.8] |
| mix | central_copy (20) | central_q_real (20) | 75.9 | 66.7 | +9.3 [+6.4, +12.4] | [+5.5, +13.3] |
| ideal | central_copy (20) | central_q_real (20) | 94.8 | 79.2 | +15.6 [+12.4, +18.7] | [+11.7, +19.8] |
| new_patterns_mix | central_copy (20) | central_q_real (20) | 69.4 | 54.5 | +14.9 [+11.4, +18.7] | [+10.8, +19.2] |
