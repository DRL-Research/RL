# RW12: trained and tested in realistic conditions, 12 cars

## primary family (one-sided, alpha 0.025, Holm over 2)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | maps_real (20) | scheduler (1) | 72.3 | 58.5 | +13.8 [+12.3, +15.2] | [+9.0, +18.4] | 0.0000 | 0.0000 | yes |
| mix | maps_real (20) | qmix_real (20) | 72.3 | 60.8 | +11.5 [+7.2, +16.1] | [+6.4, +17.2] | 0.0000 | 0.0000 | yes |

## secondary family (one-sided, alpha 0.025, Holm over 2)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| new_patterns_mix | maps_real (20) | scheduler (1) | 66.2 | 49.8 | +16.4 [+14.4, +18.3] | [+12.5, +20.3] | 0.0000 | 0.0000 | yes |
| new_patterns_mix | maps_real (20) | qmix_real (20) | 66.2 | 52.3 | +13.9 [+9.0, +19.2] | [+8.4, +19.8] | 0.0000 | 0.0000 | yes |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| mild | maps_real (20) | scheduler (1) | 76.8 | 68.2 | +8.6 [+6.9, +10.2] | [+3.9, +13.3] |
| mild | maps_real (20) | qmix_real (20) | 76.8 | 68.5 | +8.3 [+4.2, +12.8] | [+3.4, +13.8] |
| ideal | maps_real (20) | scheduler (1) | 80.4 | 86.9 | -6.4 [-7.8, -5.0] | [-12.1, -0.2] |
| ideal | maps_real (20) | qmix_real (20) | 80.4 | 74.7 | +5.7 [+1.6, +10.2] | [+0.2, +12.0] |
| noise | maps_real (20) | scheduler (1) | 79.6 | 88.1 | -8.5 [-10.2, -7.0] | [-12.6, -4.3] |
| noise | maps_real (20) | qmix_real (20) | 79.6 | 72.1 | +7.5 [+3.1, +12.4] | [+1.9, +13.9] |
| dynamics | maps_real (20) | scheduler (1) | 79.8 | 89.4 | -9.6 [-11.3, -8.0] | [-14.5, -4.3] |
| dynamics | maps_real (20) | qmix_real (20) | 79.8 | 70.8 | +8.9 [+4.8, +13.4] | [+3.5, +14.9] |
| uncontrolled | maps_real (20) | scheduler (1) | 74.0 | 76.6 | -2.6 [-4.6, -0.7] | [-8.2, +2.5] |
| uncontrolled | maps_real (20) | qmix_real (20) | 74.0 | 65.2 | +8.7 [+4.8, +13.0] | [+3.5, +14.5] |
| delay | maps_real (20) | scheduler (1) | 79.9 | 63.4 | +16.4 [+14.8, +18.0] | [+8.7, +24.3] |
| delay | maps_real (20) | qmix_real (20) | 79.9 | 74.7 | +5.1 [+0.9, +9.7] | [-0.2, +11.4] |
| loss | maps_real (20) | scheduler (1) | 79.3 | 76.6 | +2.7 [+1.1, +4.3] | [-2.0, +7.8] |
| loss | maps_real (20) | qmix_real (20) | 79.3 | 74.7 | +4.6 [+0.3, +9.1] | [-0.9, +10.5] |
| mix | maps_real (20) | maps_ideal (30) | 72.3 | 66.4 | +5.8 [+3.3, +8.6] | [+2.8, +8.9] |
| mix | maps_real (20) | qmix_ideal (20) | 72.3 | 65.7 | +6.6 [+4.4, +8.8] | [+3.5, +9.8] |
| mild | maps_real (20) | maps_ideal (30) | 76.8 | 77.1 | -0.3 [-2.6, +2.2] | [-3.1, +2.6] |
| mild | maps_real (20) | qmix_ideal (20) | 76.8 | 74.4 | +2.4 [-0.2, +5.1] | [-0.9, +5.9] |
| new_patterns_mix | maps_real (20) | maps_ideal (30) | 66.2 | 59.2 | +7.0 [+3.9, +10.3] | [+3.3, +10.6] |
| new_patterns_mix | maps_real (20) | qmix_ideal (20) | 66.2 | 58.2 | +8.0 [+5.1, +11.1] | [+4.5, +11.6] |
| mix | maps_ideal (30) | scheduler (1) | 66.4 | 58.5 | +7.9 [+5.5, +9.9] | [+3.1, +12.7] |
| mild | maps_ideal (30) | scheduler (1) | 77.1 | 68.2 | +8.8 [+7.0, +10.4] | [+4.6, +13.3] |
| new_patterns_mix | maps_ideal (30) | scheduler (1) | 59.2 | 49.8 | +9.4 [+6.7, +11.7] | [+5.3, +13.5] |
