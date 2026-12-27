# RW10: realistic conditions, 10 cars, SC10RW

## primary family (one-sided, alpha 0.025, Holm over 3)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | maps_real (20) | scheduler (1) | 77.8 | 76.9 | +0.9 [-1.8, +3.4] | [-3.1, +4.9] | 0.2336 | 0.2515 | no |
| mix | maps_real (20) | qmix_real (20) | 77.8 | 70.6 | +7.2 [+3.7, +10.5] | [+2.7, +12.2] | 0.0001 | 0.0004 | yes |
| mix | maps_real (20) | zero_real (20) | 77.8 | 72.5 | +5.3 [+0.6, +10.6] | [-0.1, +11.2] | 0.0259 | 0.0525 | no |

## secondary family (one-sided, alpha 0.025, Holm over 3)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| new_patterns_mix | maps_real (20) | scheduler (1) | 66.9 | 64.0 | +2.9 [-1.0, +6.4] | [-2.1, +7.8] | 0.0676 | 0.0743 | no |
| new_patterns_mix | maps_real (20) | qmix_real (20) | 66.9 | 54.4 | +12.5 [+7.3, +17.5] | [+6.9, +17.9] | 0.0000 | 0.0001 | yes |
| new_patterns_mix | maps_real (20) | zero_real (20) | 66.9 | 58.4 | +8.5 [+2.4, +15.0] | [+2.3, +15.3] | 0.0052 | 0.0141 | yes |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| mild | maps_real (20) | scheduler (1) | 82.4 | 84.4 | -2.0 [-4.6, +0.3] | [-6.2, +2.4] |
| mild | maps_real (20) | qmix_real (20) | 82.4 | 75.1 | +7.2 [+3.7, +10.7] | [+2.5, +12.8] |
| mild | maps_real (20) | zero_real (20) | 82.4 | 76.0 | +6.4 [+0.7, +13.2] | [-0.1, +13.8] |
| ideal | maps_real (20) | scheduler (1) | 85.4 | 99.4 | -14.0 [-16.8, -11.4] | [-18.1, -10.3] |
| ideal | maps_real (20) | qmix_real (20) | 85.4 | 79.3 | +6.2 [+2.3, +9.9] | [+0.3, +12.6] |
| ideal | maps_real (20) | zero_real (20) | 85.4 | 79.1 | +6.3 [+0.3, +13.7] | [-1.0, +15.2] |
| noise | maps_real (20) | scheduler (1) | 85.3 | 97.5 | -12.2 [-15.0, -9.6] | [-16.0, -8.7] |
| noise | maps_real (20) | qmix_real (20) | 85.3 | 79.5 | +5.9 [+2.1, +9.5] | [+0.4, +12.0] |
| noise | maps_real (20) | zero_real (20) | 85.3 | 79.2 | +6.1 [+1.1, +11.7] | [-0.0, +13.1] |
| dynamics | maps_real (20) | scheduler (1) | 85.9 | 95.6 | -9.7 [-12.5, -7.1] | [-14.2, -5.6] |
| dynamics | maps_real (20) | qmix_real (20) | 85.9 | 78.4 | +7.5 [+3.4, +11.6] | [+1.8, +13.8] |
| dynamics | maps_real (20) | zero_real (20) | 85.9 | 78.1 | +7.8 [+1.8, +14.7] | [+0.7, +15.9] |
| uncontrolled | maps_real (20) | scheduler (1) | 80.0 | 87.8 | -7.8 [-11.2, -4.8] | [-13.3, -2.8] |
| uncontrolled | maps_real (20) | qmix_real (20) | 80.0 | 72.7 | +7.3 [+3.2, +11.2] | [+1.9, +13.2] |
| uncontrolled | maps_real (20) | zero_real (20) | 80.0 | 73.6 | +6.4 [+0.1, +13.7] | [-0.7, +14.3] |
| delay | maps_real (20) | scheduler (1) | 84.1 | 81.6 | +2.5 [+0.3, +4.6] | [-2.5, +8.2] |
| delay | maps_real (20) | qmix_real (20) | 84.1 | 79.3 | +4.8 [+1.4, +8.2] | [-0.5, +11.0] |
| delay | maps_real (20) | zero_real (20) | 84.1 | 79.1 | +5.0 [-0.7, +12.1] | [-2.0, +13.4] |
| loss | maps_real (20) | scheduler (1) | 84.9 | 89.4 | -4.5 [-7.2, -2.0] | [-9.0, +0.0] |
| loss | maps_real (20) | qmix_real (20) | 84.9 | 79.3 | +5.6 [+1.9, +9.3] | [+0.1, +12.2] |
| loss | maps_real (20) | zero_real (20) | 84.9 | 79.1 | +5.8 [-0.2, +13.1] | [-1.2, +14.3] |
| mix | zero_real (20) | scheduler (1) | 72.5 | 76.9 | -4.4 [-9.1, -0.5] | [-10.1, +0.8] |
| mild | zero_real (20) | scheduler (1) | 76.0 | 84.4 | -8.4 [-14.8, -3.4] | [-15.5, -2.2] |
| ideal | zero_real (20) | scheduler (1) | 79.1 | 99.4 | -20.3 [-27.2, -15.0] | [-28.9, -12.8] |
| noise | zero_real (20) | scheduler (1) | 79.2 | 97.5 | -18.3 [-23.2, -14.1] | [-25.7, -12.0] |
| dynamics | zero_real (20) | scheduler (1) | 78.1 | 95.6 | -17.5 [-23.9, -12.3] | [-25.9, -10.1] |
| uncontrolled | zero_real (20) | scheduler (1) | 73.6 | 87.8 | -14.2 [-20.8, -9.0] | [-23.3, -6.6] |
| delay | zero_real (20) | scheduler (1) | 79.1 | 81.6 | -2.5 [-9.3, +2.8] | [-11.7, +6.1] |
| loss | zero_real (20) | scheduler (1) | 79.1 | 89.4 | -10.3 [-17.2, -5.0] | [-19.9, -1.8] |
| new_patterns_mix | zero_real (20) | scheduler (1) | 58.4 | 64.0 | -5.6 [-11.0, -1.0] | [-12.1, +0.4] |
| mix | maps_real (20) | maps_ideal (45) | 77.8 | 74.9 | +2.9 [-0.0, +5.6] | [-0.5, +6.2] |
| mix | maps_real (20) | qmix_ideal (30) | 77.8 | 74.2 | +3.6 [+0.5, +6.5] | [-0.1, +7.1] |
| new_patterns_mix | maps_real (20) | maps_ideal (45) | 66.9 | 64.5 | +2.4 [-2.0, +6.4] | [-2.3, +6.7] |
| new_patterns_mix | maps_real (20) | qmix_ideal (30) | 66.9 | 62.2 | +4.7 [+0.1, +9.1] | [-0.3, +9.4] |
