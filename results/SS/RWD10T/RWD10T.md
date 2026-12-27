# RWD10: realistic conditions, 10 cars, DI10RW

## primary family (one-sided, alpha 0.025, Holm over 3)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---|---|---:|---:|---|---|---:|---:|---|
| mix | maps_real (20) | scheduler (1) | 65.3 | 62.3 | +3.0 [-1.3, +6.4] | [-2.9, +8.3] | 0.1492 | 0.1541 | no |
| mix | maps_real (20) | qmix_real (20) | 65.3 | 58.2 | +7.1 [+1.9, +11.6] | [+1.4, +12.6] | 0.0153 | 0.0131 | yes |
| mix | maps_real (20) | zero_real (20) | 65.3 | 61.6 | +3.6 [-1.6, +8.4] | [-2.4, +9.4] | 0.1492 | 0.1541 | no |

## Everything else (described, no tests)

| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| mild | maps_real (20) | scheduler (1) | 67.7 | 80.6 | -12.9 [-17.2, -9.4] | [-17.9, -8.5] |
| mild | maps_real (20) | qmix_real (20) | 67.7 | 60.3 | +7.4 [+2.0, +12.5] | [+1.5, +13.2] |
| mild | maps_real (20) | zero_real (20) | 67.7 | 64.1 | +3.7 [-1.9, +8.8] | [-2.5, +9.5] |
| ideal | maps_real (20) | scheduler (1) | 71.4 | 93.8 | -22.3 [-26.2, -19.0] | [-29.5, -15.8] |
| ideal | maps_real (20) | qmix_real (20) | 71.4 | 62.3 | +9.1 [+3.9, +14.0] | [+2.9, +15.2] |
| ideal | maps_real (20) | zero_real (20) | 71.4 | 66.0 | +5.4 [-0.5, +11.0] | [-1.3, +12.1] |
| noise | maps_real (20) | scheduler (1) | 70.9 | 93.8 | -22.8 [-26.5, -19.6] | [-29.8, -15.9] |
| noise | maps_real (20) | qmix_real (20) | 70.9 | 61.2 | +9.7 [+4.9, +14.3] | [+3.9, +15.5] |
| noise | maps_real (20) | zero_real (20) | 70.9 | 66.3 | +4.6 [-0.5, +9.5] | [-1.3, +10.5] |
| dynamics | maps_real (20) | scheduler (1) | 71.1 | 95.6 | -24.5 [-28.8, -20.6] | [-30.0, -19.5] |
| dynamics | maps_real (20) | qmix_real (20) | 71.1 | 62.7 | +8.5 [+2.5, +14.2] | [+1.7, +15.0] |
| dynamics | maps_real (20) | zero_real (20) | 71.1 | 65.8 | +5.3 [-0.5, +11.1] | [-1.3, +11.7] |
| uncontrolled | maps_real (20) | scheduler (1) | 65.8 | 88.4 | -22.6 [-26.7, -19.4] | [-28.4, -17.2] |
| uncontrolled | maps_real (20) | qmix_real (20) | 65.8 | 58.5 | +7.3 [+2.2, +12.0] | [+1.4, +12.9] |
| uncontrolled | maps_real (20) | zero_real (20) | 65.8 | 62.7 | +3.1 [-2.2, +8.0] | [-3.1, +9.1] |
| delay | maps_real (20) | scheduler (1) | 69.6 | 77.5 | -7.9 [-12.4, -4.3] | [-16.6, +1.1] |
| delay | maps_real (20) | qmix_real (20) | 69.6 | 62.3 | +7.3 [+1.7, +12.4] | [+0.7, +13.4] |
| delay | maps_real (20) | zero_real (20) | 69.6 | 66.0 | +3.7 [-2.6, +9.5] | [-3.3, +10.3] |
| loss | maps_real (20) | scheduler (1) | 70.2 | 81.6 | -11.3 [-15.5, -8.0] | [-17.3, -5.9] |
| loss | maps_real (20) | qmix_real (20) | 70.2 | 62.3 | +7.9 [+2.5, +12.9] | [+1.8, +13.9] |
| loss | maps_real (20) | zero_real (20) | 70.2 | 66.0 | +4.2 [-1.8, +9.9] | [-2.4, +10.6] |
| mix | zero_real (20) | scheduler (1) | 61.6 | 62.3 | -0.6 [-3.9, +2.6] | [-6.8, +5.7] |
| mild | zero_real (20) | scheduler (1) | 64.1 | 80.6 | -16.6 [-20.2, -12.9] | [-21.9, -11.1] |
| ideal | zero_real (20) | scheduler (1) | 66.0 | 93.8 | -27.8 [-32.2, -23.3] | [-35.4, -19.9] |
| noise | zero_real (20) | scheduler (1) | 66.3 | 93.8 | -27.5 [-31.0, -23.8] | [-35.6, -19.7] |
| dynamics | zero_real (20) | scheduler (1) | 65.8 | 95.6 | -29.8 [-33.9, -25.7] | [-35.5, -24.1] |
| uncontrolled | zero_real (20) | scheduler (1) | 62.7 | 88.4 | -25.7 [-29.2, -22.2] | [-32.0, -19.5] |
| delay | zero_real (20) | scheduler (1) | 66.0 | 77.5 | -11.5 [-15.9, -7.0] | [-21.2, -1.3] |
| loss | zero_real (20) | scheduler (1) | 66.0 | 81.6 | -15.6 [-19.9, -11.1] | [-22.6, -8.9] |
