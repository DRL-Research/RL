# RZ12: realistic conditions, 12 cars, SC12RW

## primary family (one-sided, alpha 0.025, Holm over 1)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | maps_real (20) | zero_real (20) | 72.3 | 65.6 | +6.7 [+3.7, +10.2] | [+2.8, +11.0] | 0.0000 | 0.0002 | yes |

## secondary family (one-sided, alpha 0.025, Holm over 1)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| new_patterns_mix | maps_real (20) | zero_real (20) | 66.2 | 58.0 | +8.2 [+4.5, +12.3] | [+4.0, +12.9] | 0.0000 | 0.0002 | yes |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| mild | maps_real (20) | zero_real (20) | 76.8 | 72.3 | +4.5 [+1.4, +7.9] | [+0.3, +8.9] |
| ideal | maps_real (20) | zero_real (20) | 80.4 | 77.7 | +2.7 [-0.1, +5.8] | [-2.3, +7.9] |
| noise | maps_real (20) | zero_real (20) | 79.6 | 75.8 | +3.8 [+0.9, +7.0] | [-0.5, +8.6] |
| dynamics | maps_real (20) | zero_real (20) | 79.8 | 76.0 | +3.8 [+0.4, +7.8] | [-0.9, +9.0] |
| uncontrolled | maps_real (20) | zero_real (20) | 74.0 | 68.6 | +5.4 [+2.5, +8.3] | [+1.0, +9.8] |
| delay | maps_real (20) | zero_real (20) | 79.9 | 77.7 | +2.2 [-0.8, +5.3] | [-2.5, +7.3] |
| loss | maps_real (20) | zero_real (20) | 79.3 | 77.7 | +1.6 [-1.4, +4.8] | [-3.4, +6.8] |
| mix | zero_real (20) | scheduler (1) | 65.6 | 58.5 | +7.1 [+3.9, +9.7] | [+1.2, +12.4] |
| mild | zero_real (20) | scheduler (1) | 72.3 | 68.2 | +4.1 [+1.0, +6.6] | [-1.6, +9.5] |
| ideal | zero_real (20) | scheduler (1) | 77.7 | 86.9 | -9.2 [-11.9, -6.7] | [-17.5, -0.4] |
| noise | zero_real (20) | scheduler (1) | 75.8 | 88.1 | -12.3 [-15.1, -9.9] | [-17.8, -7.1] |
| dynamics | zero_real (20) | scheduler (1) | 76.0 | 89.4 | -13.4 [-17.0, -10.4] | [-20.6, -6.3] |
| uncontrolled | zero_real (20) | scheduler (1) | 68.6 | 76.6 | -8.0 [-10.2, -5.8] | [-13.7, -2.3] |
| delay | zero_real (20) | scheduler (1) | 77.7 | 63.4 | +14.3 [+11.5, +16.8] | [+5.8, +23.2] |
| loss | zero_real (20) | scheduler (1) | 77.7 | 76.6 | +1.1 [-1.6, +3.6] | [-5.6, +8.3] |
| new_patterns_mix | zero_real (20) | scheduler (1) | 58.0 | 49.8 | +8.2 [+4.5, +11.3] | [+3.1, +12.9] |
