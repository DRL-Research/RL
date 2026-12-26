# DT: uncontrolled cars, roadside failure, safety, car order

## Primary: MAPS minus scheduler with 2 uncontrolled cars (one-sided, alpha 0.025, Holm over 8 / 10 / 12 cars)

| cars | MAPS (seeds) | scheduler | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |
|---|---:|---:|---|---|---:|---:|---|
| 8 | 81.2 (10) | 81.2 | -0.1 [-2.4, +2.0] | [-8.1, +7.9] | 1.0000 | 1.0000 | no |
| 10 | 76.9 (45) | 77.5 | -0.6 [-2.0, +0.8] | [-7.2, +5.9] | 1.0000 | 1.0000 | no |
| 12 | 60.3 (30) | 70.0 | -9.7 [-11.9, -7.6] | [-17.6, -2.1] | 1.0000 | 1.0000 | no |

## All conditions (descriptive, no tests)

Success % over all cars; 'obeying' = every car that is not uncontrolled arrived. Change = against the same method undisturbed, paired.

| cars | condition | method (seeds) | success | obeying | an obeying car crashed | change [95% CI, seeds] |
|---|---|---|---:|---:|---:|---|
| 8 | none | q_both (10) | 93.9 | 93.9 | 6.1 | +0.0 [+0.0, +0.0] |
| 8 | k1 | q_both (10) | 87.4 | 87.4 | 12.6 | -6.5 [-9.4, -3.9] |
| 8 | k2 | q_both (10) | 81.2 | 81.2 | 15.5 | -12.7 [-16.2, -9.8] |
| 8 | k4 | q_both (10) | 73.8 | 73.8 | 13.5 | -20.2 [-24.7, -16.6] |
| 8 | out25_zero | q_both (10) | 77.1 | 77.1 | 22.9 | -16.8 [-21.3, -11.8] |
| 8 | out50_zero | q_both (10) | 85.1 | 85.1 | 14.9 | -8.9 [-12.5, -5.6] |
| 8 | outrand_zero | q_both (10) | 85.6 | 85.6 | 14.4 | -8.4 [-11.2, -5.3] |
| 8 | out25_hold | q_both (10) | 75.1 | 75.1 | 24.9 | -18.8 [-26.1, -13.3] |
| 8 | out50_hold | q_both (10) | 88.3 | 88.3 | 11.7 | -5.6 [-7.1, -4.2] |
| 8 | outrand_hold | q_both (10) | 85.5 | 85.5 | 14.5 | -8.4 [-11.3, -5.8] |
| 8 | order1 | q_both (10) | 94.4 | 94.4 | 5.6 | +0.5 [-1.6, +2.7] |
| 8 | order2 | q_both (10) | 93.0 | 93.0 | 7.0 | -0.9 [-2.7, +0.8] |
| 8 | order3 | q_both (10) | 93.7 | 93.7 | 6.3 | -0.2 [-1.8, +1.3] |
| 8 | netorder1 | q_both (10) | 93.5 | 93.5 | 6.5 | -0.4 [-2.3, +1.2] |
| 8 | netorder2 | q_both (10) | 93.5 | 93.5 | 6.5 | -0.4 [-1.6, +0.7] |
| 8 | netorder3 | q_both (10) | 94.3 | 94.3 | 5.7 | +0.4 [-1.1, +2.3] |
| 8 | none | qmix (20) | 83.9 | 83.9 | 16.1 | +0.0 [+0.0, +0.0] |
| 8 | k1 | qmix (20) | 78.6 | 78.6 | 21.4 | -5.3 [-6.5, -4.2] |
| 8 | k2 | qmix (20) | 70.6 | 70.6 | 26.4 | -13.3 [-14.6, -12.1] |
| 8 | k4 | qmix (20) | 60.0 | 60.8 | 26.2 | -23.9 [-25.8, -22.2] |
| 8 | none | scheduler (1) | 97.5 | 97.5 | 2.5 | +0.0 |
| 8 | k1 | scheduler (1) | 91.2 | 91.2 | 8.8 | -6.2 |
| 8 | k2 | scheduler (1) | 81.2 | 81.2 | 14.4 | -16.2 |
| 8 | k4 | scheduler (1) | 61.9 | 61.9 | 23.1 | -35.6 |
| 8 | k1_informed | scheduler (1) | 92.5 | 92.5 | 7.5 | -5.0 |
| 8 | k2_informed | scheduler (1) | 87.5 | 87.5 | 8.8 | -10.0 |
| 8 | k4_informed | scheduler (1) | 65.6 | 65.6 | 21.9 | -31.9 |
| 8 | out25_hold | scheduler (1) | 57.5 | 57.5 | 42.5 | -40.0 |
| 8 | out50_hold | scheduler (1) | 85.6 | 85.6 | 14.4 | -11.9 |
| 8 | outrand_hold | scheduler (1) | 82.5 | 82.5 | 17.5 | -15.0 |
| 8 | out25_idm | scheduler (1) | 78.1 | 78.1 | 21.9 | -19.4 |
| 8 | out50_idm | scheduler (1) | 90.6 | 90.6 | 9.4 | -6.9 |
| 8 | outrand_idm | scheduler (1) | 83.8 | 83.8 | 16.2 | -13.8 |
| 8 | order1 | scheduler (1) | 97.5 | 97.5 | 2.5 | +0.0 |
| 8 | order2 | scheduler (1) | 97.5 | 97.5 | 2.5 | +0.0 |
| 8 | order3 | scheduler (1) | 97.5 | 97.5 | 2.5 | +0.0 |
| 8 | all_idm | scheduler (1) | 33.1 | 100.0 | 0.0 | -64.4 |
| 10 | none | q_both (45) | 92.7 | 92.7 | 7.3 | +0.0 [+0.0, +0.0] |
| 10 | k1 | q_both (45) | 84.0 | 84.0 | 16.0 | -8.7 [-9.6, -7.8] |
| 10 | k2 | q_both (45) | 76.9 | 76.9 | 20.2 | -15.8 [-17.3, -14.3] |
| 10 | k4 | q_both (45) | 62.4 | 62.4 | 27.3 | -30.3 [-32.4, -28.4] |
| 10 | out25_zero | q_both (45) | 74.8 | 74.8 | 25.2 | -17.9 [-21.8, -14.2] |
| 10 | out50_zero | q_both (45) | 87.4 | 87.4 | 12.6 | -5.3 [-6.7, -4.0] |
| 10 | outrand_zero | q_both (45) | 82.6 | 82.6 | 17.4 | -10.1 [-12.0, -8.2] |
| 10 | out25_hold | q_both (45) | 73.4 | 73.4 | 26.6 | -19.3 [-22.0, -16.7] |
| 10 | out50_hold | q_both (45) | 87.8 | 87.8 | 12.2 | -4.9 [-6.2, -3.8] |
| 10 | outrand_hold | q_both (45) | 81.0 | 81.0 | 19.0 | -11.7 [-13.0, -10.4] |
| 10 | order1 | q_both (45) | 92.9 | 92.9 | 7.1 | +0.2 [-0.7, +1.1] |
| 10 | order2 | q_both (45) | 93.0 | 93.0 | 7.0 | +0.3 [-0.6, +1.2] |
| 10 | order3 | q_both (45) | 92.6 | 92.6 | 7.4 | -0.2 [-0.9, +0.6] |
| 10 | netorder1 | q_both (45) | 93.3 | 93.3 | 6.7 | +0.6 [-0.0, +1.3] |
| 10 | netorder2 | q_both (45) | 92.8 | 92.8 | 7.2 | +0.1 [-0.7, +0.9] |
| 10 | netorder3 | q_both (45) | 92.7 | 92.7 | 7.3 | -0.0 [-0.7, +0.7] |
| 10 | none | qmix (30) | 86.3 | 86.3 | 13.7 | +0.0 [+0.0, +0.0] |
| 10 | k1 | qmix (30) | 75.4 | 75.4 | 24.6 | -10.9 [-12.8, -9.1] |
| 10 | k2 | qmix (30) | 67.5 | 67.5 | 30.7 | -18.8 [-21.9, -16.0] |
| 10 | k4 | qmix (30) | 53.2 | 53.3 | 36.8 | -33.1 [-37.1, -29.3] |
| 10 | none | scheduler (1) | 99.4 | 99.4 | 0.6 | +0.0 |
| 10 | k1 | scheduler (1) | 86.2 | 86.2 | 13.8 | -13.1 |
| 10 | k2 | scheduler (1) | 77.5 | 77.5 | 17.5 | -21.9 |
| 10 | k4 | scheduler (1) | 54.4 | 54.4 | 31.9 | -45.0 |
| 10 | k1_informed | scheduler (1) | 91.2 | 91.2 | 8.8 | -8.1 |
| 10 | k2_informed | scheduler (1) | 81.9 | 81.9 | 12.5 | -17.5 |
| 10 | k4_informed | scheduler (1) | 54.4 | 54.4 | 31.2 | -45.0 |
| 10 | out25_hold | scheduler (1) | 57.5 | 57.5 | 42.5 | -41.9 |
| 10 | out50_hold | scheduler (1) | 85.0 | 85.0 | 15.0 | -14.4 |
| 10 | outrand_hold | scheduler (1) | 78.1 | 78.1 | 21.9 | -21.2 |
| 10 | out25_idm | scheduler (1) | 64.4 | 64.4 | 35.6 | -35.0 |
| 10 | out50_idm | scheduler (1) | 86.2 | 86.2 | 13.8 | -13.1 |
| 10 | outrand_idm | scheduler (1) | 76.2 | 76.2 | 23.8 | -23.1 |
| 10 | order1 | scheduler (1) | 98.8 | 98.8 | 1.2 | -0.6 |
| 10 | order2 | scheduler (1) | 96.9 | 96.9 | 3.1 | -2.5 |
| 10 | order3 | scheduler (1) | 97.5 | 97.5 | 2.5 | -1.9 |
| 10 | all_idm | scheduler (1) | 15.6 | 100.0 | 0.0 | -83.8 |
| 12 | none | q_both (30) | 87.0 | 87.0 | 13.0 | +0.0 [+0.0, +0.0] |
| 12 | k1 | q_both (30) | 72.6 | 72.6 | 27.4 | -14.4 [-16.7, -12.0] |
| 12 | k2 | q_both (30) | 60.3 | 60.3 | 37.9 | -26.7 [-29.5, -23.9] |
| 12 | k4 | q_both (30) | 44.9 | 44.9 | 43.6 | -42.1 [-46.1, -38.1] |
| 12 | out25_zero | q_both (30) | 61.7 | 61.7 | 38.3 | -25.4 [-31.7, -19.4] |
| 12 | out50_zero | q_both (30) | 81.9 | 81.9 | 18.1 | -5.1 [-7.2, -3.2] |
| 12 | outrand_zero | q_both (30) | 75.6 | 75.6 | 24.4 | -11.5 [-14.4, -8.7] |
| 12 | out25_hold | q_both (30) | 56.8 | 56.8 | 43.2 | -30.3 [-34.5, -25.9] |
| 12 | out50_hold | q_both (30) | 82.8 | 82.8 | 17.2 | -4.2 [-5.8, -2.8] |
| 12 | outrand_hold | q_both (30) | 73.5 | 73.5 | 26.5 | -13.5 [-15.4, -11.7] |
| 12 | order1 | q_both (30) | 87.1 | 87.1 | 12.9 | +0.1 [-0.7, +0.9] |
| 12 | order2 | q_both (30) | 87.7 | 87.7 | 12.3 | +0.7 [-0.2, +1.6] |
| 12 | order3 | q_both (30) | 87.1 | 87.1 | 12.9 | +0.0 [-1.1, +1.2] |
| 12 | netorder1 | q_both (30) | 87.6 | 87.6 | 12.4 | +0.6 [-0.3, +1.5] |
| 12 | netorder2 | q_both (30) | 86.6 | 86.6 | 13.4 | -0.5 [-1.5, +0.5] |
| 12 | netorder3 | q_both (30) | 87.6 | 87.6 | 12.4 | +0.6 [-0.3, +1.5] |
| 12 | none | qmix (20) | 81.8 | 81.8 | 18.2 | +0.0 [+0.0, +0.0] |
| 12 | k1 | qmix (20) | 67.4 | 67.4 | 32.6 | -14.4 [-16.3, -12.5] |
| 12 | k2 | qmix (20) | 54.5 | 54.5 | 43.4 | -27.3 [-29.8, -24.8] |
| 12 | k4 | qmix (20) | 37.3 | 37.3 | 49.7 | -44.5 [-47.4, -41.6] |
| 12 | none | scheduler (1) | 86.9 | 86.9 | 13.1 | +0.0 |
| 12 | k1 | scheduler (1) | 80.6 | 80.6 | 19.4 | -6.2 |
| 12 | k2 | scheduler (1) | 70.0 | 70.0 | 28.1 | -16.9 |
| 12 | k4 | scheduler (1) | 43.8 | 43.8 | 47.5 | -43.1 |
| 12 | k1_informed | scheduler (1) | 83.1 | 83.1 | 16.9 | -3.8 |
| 12 | k2_informed | scheduler (1) | 72.5 | 72.5 | 24.4 | -14.4 |
| 12 | k4_informed | scheduler (1) | 47.5 | 47.5 | 41.2 | -39.4 |
| 12 | out25_hold | scheduler (1) | 36.2 | 36.2 | 63.7 | -50.6 |
| 12 | out50_hold | scheduler (1) | 65.6 | 65.6 | 34.4 | -21.2 |
| 12 | outrand_hold | scheduler (1) | 63.1 | 63.1 | 36.9 | -23.8 |
| 12 | out25_idm | scheduler (1) | 46.2 | 46.2 | 53.8 | -40.6 |
| 12 | out50_idm | scheduler (1) | 76.2 | 76.2 | 23.8 | -10.6 |
| 12 | outrand_idm | scheduler (1) | 71.2 | 71.2 | 28.7 | -15.6 |
| 12 | order1 | scheduler (1) | 87.5 | 87.5 | 12.5 | +0.6 |
| 12 | order2 | scheduler (1) | 88.1 | 88.1 | 11.9 | +1.2 |
| 12 | order3 | scheduler (1) | 87.5 | 87.5 | 12.5 | +0.6 |
| 12 | all_idm | scheduler (1) | 5.0 | 100.0 | 0.0 | -81.9 |

## MAPS against the others under the same condition (descriptive)

| cars | MAPS under | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |
|---|---|---|---:|---:|---|---|
| 8 | none | scheduler none | 93.9 | 97.5 | -3.6 [-5.9, -1.4] | [-7.4, +0.3] |
| 8 | none | qmix none | 93.9 | 83.9 | +10.0 [+6.5, +13.5] | [+4.6, +15.8] |
| 8 | k1 | scheduler k1 | 87.4 | 91.2 | -3.8 [-5.8, -1.9] | [-9.6, +1.7] |
| 8 | k1 | qmix k1 | 87.4 | 78.6 | +8.9 [+6.0, +11.8] | [+2.9, +14.9] |
| 8 | k2 | scheduler k2 | 81.2 | 81.2 | -0.1 [-2.5, +2.0] | [-7.9, +7.9] |
| 8 | k2 | qmix k2 | 81.2 | 70.6 | +10.6 [+7.2, +13.8] | [+3.9, +16.9] |
| 8 | k4 | scheduler k4 | 73.8 | 61.9 | +11.9 [+8.6, +14.9] | [+1.9, +20.9] |
| 8 | k4 | qmix k4 | 73.8 | 60.0 | +13.8 [+9.8, +17.6] | [+6.7, +21.4] |
| 8 | k1 | scheduler k1_informed | 87.4 | 92.5 | -5.1 [-7.0, -3.1] | [-10.9, +0.5] |
| 8 | k2 | scheduler k2_informed | 81.2 | 87.5 | -6.3 [-8.7, -4.2] | [-12.9, +0.0] |
| 8 | k4 | scheduler k4_informed | 73.8 | 65.6 | +8.1 [+4.9, +11.2] | [-0.8, +16.8] |
| 8 | out25_zero | scheduler out25_hold | 77.1 | 57.5 | +19.6 [+15.2, +24.1] | [+10.8, +27.9] |
| 8 | out25_zero | scheduler out25_idm | 77.1 | 78.1 | -1.0 [-5.4, +3.6] | [-10.3, +8.4] |
| 8 | out25_hold | scheduler out25_hold | 75.1 | 57.5 | +17.6 [+11.1, +22.6] | [+7.2, +27.6] |
| 8 | out25_hold | scheduler out25_idm | 75.1 | 78.1 | -3.0 [-9.6, +1.9] | [-13.1, +7.2] |
| 8 | out50_zero | scheduler out50_hold | 85.1 | 85.6 | -0.6 [-4.7, +3.2] | [-6.8, +5.4] |
| 8 | out50_zero | scheduler out50_idm | 85.1 | 90.6 | -5.6 [-9.7, -1.8] | [-12.8, +0.7] |
| 8 | out50_hold | scheduler out50_hold | 88.3 | 85.6 | +2.7 [-0.2, +5.4] | [-3.2, +8.3] |
| 8 | out50_hold | scheduler out50_idm | 88.3 | 90.6 | -2.3 [-5.3, +0.4] | [-8.0, +2.9] |
| 8 | outrand_zero | scheduler outrand_hold | 85.6 | 82.5 | +3.1 [+0.1, +6.2] | [-3.7, +10.1] |
| 8 | outrand_zero | scheduler outrand_idm | 85.6 | 83.8 | +1.8 [-1.2, +4.9] | [-4.2, +8.1] |
| 8 | outrand_hold | scheduler outrand_hold | 85.5 | 82.5 | +3.0 [+0.6, +5.5] | [-3.1, +9.5] |
| 8 | outrand_hold | scheduler outrand_idm | 85.5 | 83.8 | +1.7 [-0.7, +4.2] | [-3.2, +7.0] |
| 8 | out25_zero | qmix none | 77.1 | 83.9 | -6.8 [-12.0, -1.5] | [-13.3, -0.5] |
| 8 | out25_hold | qmix none | 75.1 | 83.9 | -8.8 [-15.8, -3.0] | [-17.6, -0.5] |
| 8 | out50_zero | qmix none | 85.1 | 83.9 | +1.2 [-3.8, +5.8] | [-5.7, +7.7] |
| 8 | out50_hold | qmix none | 88.3 | 83.9 | +4.4 [+0.4, +8.3] | [-2.1, +10.7] |
| 8 | outrand_zero | qmix none | 85.6 | 83.9 | +1.7 [-2.4, +5.8] | [-3.8, +7.4] |
| 8 | outrand_hold | qmix none | 85.5 | 83.9 | +1.6 [-2.1, +5.3] | [-4.3, +7.6] |
| 10 | none | scheduler none | 92.7 | 99.4 | -6.7 [-8.0, -5.4] | [-9.0, -4.4] |
| 10 | none | qmix none | 92.7 | 86.3 | +6.4 [+3.5, +9.6] | [+2.3, +11.4] |
| 10 | k1 | scheduler k1 | 84.0 | 86.2 | -2.3 [-3.6, -1.0] | [-7.3, +3.2] |
| 10 | k1 | qmix k1 | 84.0 | 75.4 | +8.6 [+6.0, +11.3] | [+4.3, +13.2] |
| 10 | k2 | scheduler k2 | 76.9 | 77.5 | -0.6 [-2.0, +0.8] | [-7.2, +5.9] |
| 10 | k2 | qmix k2 | 76.9 | 67.5 | +9.4 [+6.7, +12.2] | [+5.1, +13.6] |
| 10 | k4 | scheduler k4 | 62.4 | 54.4 | +8.0 [+6.3, +9.7] | [+1.0, +15.0] |
| 10 | k4 | qmix k4 | 62.4 | 53.2 | +9.2 [+6.4, +12.1] | [+4.8, +13.5] |
| 10 | k1 | scheduler k1_informed | 84.0 | 91.2 | -7.3 [-8.6, -6.0] | [-11.1, -3.4] |
| 10 | k2 | scheduler k2_informed | 76.9 | 81.9 | -5.0 [-6.4, -3.6] | [-11.4, +2.3] |
| 10 | k4 | scheduler k4_informed | 62.4 | 54.4 | +8.0 [+6.3, +9.7] | [+0.6, +15.1] |
| 10 | out25_zero | scheduler out25_hold | 74.8 | 57.5 | +17.3 [+13.2, +21.2] | [+7.2, +27.8] |
| 10 | out25_zero | scheduler out25_idm | 74.8 | 64.4 | +10.4 [+6.4, +14.3] | [+1.6, +18.9] |
| 10 | out25_hold | scheduler out25_hold | 73.4 | 57.5 | +15.9 [+13.5, +18.2] | [+6.9, +24.9] |
| 10 | out25_hold | scheduler out25_idm | 73.4 | 64.4 | +9.0 [+6.6, +11.4] | [+0.3, +17.2] |
| 10 | out50_zero | scheduler out50_hold | 87.4 | 85.0 | +2.4 [+0.8, +3.9] | [-3.5, +9.2] |
| 10 | out50_zero | scheduler out50_idm | 87.4 | 86.2 | +1.2 [-0.4, +2.7] | [-4.3, +7.1] |
| 10 | out50_hold | scheduler out50_hold | 87.8 | 85.0 | +2.8 [+1.5, +4.0] | [-2.7, +8.7] |
| 10 | out50_hold | scheduler out50_idm | 87.8 | 86.2 | +1.5 [+0.3, +2.7] | [-4.1, +7.4] |
| 10 | outrand_zero | scheduler outrand_hold | 82.6 | 78.1 | +4.5 [+2.2, +6.7] | [-2.0, +11.1] |
| 10 | outrand_zero | scheduler outrand_idm | 82.6 | 76.2 | +6.4 [+4.1, +8.6] | [-0.1, +12.7] |
| 10 | outrand_hold | scheduler outrand_hold | 81.0 | 78.1 | +2.9 [+1.4, +4.3] | [-2.8, +8.8] |
| 10 | outrand_hold | scheduler outrand_idm | 81.0 | 76.2 | +4.8 [+3.3, +6.2] | [-1.5, +10.8] |
| 10 | out25_zero | qmix none | 74.8 | 86.3 | -11.5 [-16.3, -6.7] | [-17.5, -5.6] |
| 10 | out25_hold | qmix none | 73.4 | 86.3 | -12.9 [-16.5, -9.2] | [-18.5, -7.2] |
| 10 | out50_zero | qmix none | 87.4 | 86.3 | +1.1 [-2.0, +4.4] | [-3.3, +5.9] |
| 10 | out50_hold | qmix none | 87.8 | 86.3 | +1.5 [-1.4, +4.6] | [-2.8, +6.6] |
| 10 | outrand_zero | qmix none | 82.6 | 86.3 | -3.7 [-7.1, -0.1] | [-8.1, +0.9] |
| 10 | outrand_hold | qmix none | 81.0 | 86.3 | -5.2 [-8.2, -2.1] | [-9.5, -1.0] |
| 12 | none | scheduler none | 87.0 | 86.9 | +0.2 [-1.8, +1.9] | [-5.4, +6.5] |
| 12 | none | qmix none | 87.0 | 81.8 | +5.2 [+2.3, +8.1] | [+0.9, +9.6] |
| 12 | k1 | scheduler k1 | 72.6 | 80.6 | -8.0 [-9.6, -6.3] | [-14.5, -1.1] |
| 12 | k1 | qmix k1 | 72.6 | 67.4 | +5.2 [+2.6, +7.9] | [+1.7, +8.8] |
| 12 | k2 | scheduler k2 | 60.3 | 70.0 | -9.7 [-11.9, -7.6] | [-17.3, -2.6] |
| 12 | k2 | qmix k2 | 60.3 | 54.5 | +5.8 [+2.9, +8.6] | [+1.1, +10.3] |
| 12 | k4 | scheduler k4 | 44.9 | 43.8 | +1.2 [-1.6, +4.0] | [-6.6, +8.1] |
| 12 | k4 | qmix k4 | 44.9 | 37.3 | +7.6 [+4.0, +11.2] | [+2.9, +12.5] |
| 12 | k1 | scheduler k1_informed | 72.6 | 83.1 | -10.5 [-12.1, -8.8] | [-17.4, -3.7] |
| 12 | k2 | scheduler k2_informed | 60.3 | 72.5 | -12.2 [-14.4, -10.1] | [-19.4, -5.3] |
| 12 | k4 | scheduler k4_informed | 44.9 | 47.5 | -2.6 [-5.3, +0.3] | [-9.8, +4.0] |
| 12 | out25_zero | scheduler out25_hold | 61.7 | 36.2 | +25.4 [+19.5, +31.1] | [+17.1, +33.8] |
| 12 | out25_zero | scheduler out25_idm | 61.7 | 46.2 | +15.4 [+9.6, +21.1] | [+7.7, +23.1] |
| 12 | out25_hold | scheduler out25_hold | 56.8 | 36.2 | +20.5 [+17.1, +24.0] | [+14.4, +26.3] |
| 12 | out25_hold | scheduler out25_idm | 56.8 | 46.2 | +10.5 [+7.1, +13.9] | [+3.6, +17.2] |
| 12 | out50_zero | scheduler out50_hold | 81.9 | 65.6 | +16.3 [+14.2, +18.3] | [+9.0, +24.0] |
| 12 | out50_zero | scheduler out50_idm | 81.9 | 76.2 | +5.7 [+3.6, +7.7] | [-1.3, +13.0] |
| 12 | out50_hold | scheduler out50_hold | 82.8 | 65.6 | +17.2 [+15.3, +18.9] | [+9.7, +25.0] |
| 12 | out50_hold | scheduler out50_idm | 82.8 | 76.2 | +6.5 [+4.7, +8.3] | [-0.5, +13.9] |
| 12 | outrand_zero | scheduler outrand_hold | 75.6 | 63.1 | +12.5 [+9.5, +15.2] | [+5.8, +20.4] |
| 12 | outrand_zero | scheduler outrand_idm | 75.6 | 71.2 | +4.3 [+1.4, +7.1] | [-2.4, +10.9] |
| 12 | outrand_hold | scheduler outrand_hold | 73.5 | 63.1 | +10.4 [+8.6, +12.1] | [+4.3, +17.4] |
| 12 | outrand_hold | scheduler outrand_idm | 73.5 | 71.2 | +2.2 [+0.5, +4.0] | [-4.2, +8.1] |
| 12 | out25_zero | qmix none | 61.7 | 81.8 | -20.2 [-26.4, -14.1] | [-27.4, -13.0] |
| 12 | out25_hold | qmix none | 56.8 | 81.8 | -25.1 [-29.1, -21.0] | [-31.7, -18.9] |
| 12 | out50_zero | qmix none | 81.9 | 81.8 | +0.1 [-2.9, +3.1] | [-4.4, +4.7] |
| 12 | out50_hold | qmix none | 82.8 | 81.8 | +0.9 [-1.8, +3.9] | [-3.5, +5.8] |
| 12 | outrand_zero | qmix none | 75.6 | 81.8 | -6.3 [-9.9, -2.6] | [-12.1, -0.6] |
| 12 | outrand_hold | qmix none | 73.5 | 81.8 | -8.3 [-11.1, -5.5] | [-13.9, -2.7] |

## Safety (descriptive)

TTC: constant speed and heading, car rectangles, every simulation frame (15 Hz), limit 1.5 s. Hard braking: a car loses at least 4.5 m/s within one 1 s decision step; 'own' leaves out steps in which the simulator's priority rule stopped the car.

| cars | method | condition | median min TTC, s | episodes TTC < 1.5 s | same, successes only | time with TTC < 1.5 s | median min gap, m | hard braking, % of car-steps | own | simulator stop, % of car-steps |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | q_both | none | 0.23 | 99.4 | 99.4 | 7.5 | 1.26 | 3.7 | 3.0 | 2.4 |
| 8 | q_both | k2 | 0.19 | 99.6 | 99.5 | 10.8 | 1.09 | 5.0 | 3.4 | 4.6 |
| 8 | qmix | none | 0.12 | 99.6 | 99.5 | 14.6 | 1.05 | 4.5 | 2.8 | 3.5 |
| 8 | qmix | k2 | 0.10 | 99.9 | 99.9 | 16.1 | 0.91 | 5.8 | 3.1 | 5.6 |
| 8 | scheduler | none | 0.35 | 98.8 | 98.7 | 3.5 | 1.26 | 1.7 | 1.6 | 0.2 |
| 8 | scheduler | k2 | 0.30 | 98.8 | 98.5 | 5.8 | 1.12 | 2.9 | 2.0 | 1.3 |
| 10 | q_both | none | 0.20 | 99.6 | 99.5 | 6.6 | 1.17 | 3.0 | 2.4 | 1.7 |
| 10 | q_both | k2 | 0.16 | 99.8 | 99.8 | 10.6 | 1.00 | 4.0 | 2.7 | 4.5 |
| 10 | qmix | none | 0.14 | 99.5 | 99.4 | 9.4 | 1.07 | 1.8 | 0.9 | 1.9 |
| 10 | qmix | k2 | 0.12 | 99.9 | 99.9 | 12.3 | 0.92 | 2.8 | 1.4 | 5.0 |
| 10 | scheduler | none | 0.30 | 99.4 | 99.4 | 4.1 | 1.34 | 2.4 | 2.1 | 0.8 |
| 10 | scheduler | k2 | 0.20 | 100.0 | 100.0 | 6.5 | 0.96 | 3.4 | 2.4 | 2.0 |
| 12 | q_both | none | 0.15 | 100.0 | 100.0 | 8.7 | 1.08 | 3.3 | 2.6 | 2.0 |
| 12 | q_both | k2 | 0.10 | 100.0 | 100.0 | 13.7 | 0.72 | 4.1 | 2.8 | 5.1 |
| 12 | qmix | none | 0.12 | 100.0 | 100.0 | 11.9 | 0.97 | 1.1 | 0.2 | 1.7 |
| 12 | qmix | k2 | 0.08 | 100.0 | 100.0 | 16.5 | 0.49 | 2.1 | 0.7 | 5.2 |
| 12 | scheduler | none | 0.25 | 100.0 | 100.0 | 6.4 | 1.13 | 2.7 | 2.5 | 1.1 |
| 12 | scheduler | k2 | 0.16 | 100.0 | 100.0 | 8.5 | 0.85 | 3.7 | 2.8 | 2.4 |

### Which manoeuvres collide (undisturbed)

| cars | method | turns and approaches of the two cars | share of collisions, % | collisions per 1000 such pairs |
|---|---|---|---:|---:|
| 8 | q_both | left+right, opposite approaches | 21.6 | 5.83 |
| 8 | q_both | left+straight, side approaches | 16.5 | 2.67 |
| 8 | q_both | right+right, side approaches | 12.4 | 6.00 |
| 8 | q_both | left+right, side approaches | 11.3 | 1.62 |
| 8 | q_both | right+straight, side approaches | 9.3 | 4.50 |
| 8 | q_both | left+left, side approaches | 7.2 | 1.01 |
| 8 | q_both | left+left, same approach | 5.1 | 2.94 |
| 8 | q_both | right+straight, opposite approaches | 5.1 | 7.14 |
| 8 | qmix | left+right, opposite approaches | 24.1 | 17.22 |
| 8 | qmix | right+right, side approaches | 20.6 | 26.50 |
| 8 | qmix | right+straight, side approaches | 17.9 | 23.00 |
| 8 | qmix | left+straight, side approaches | 14.0 | 6.00 |
| 8 | qmix | straight+straight, side approaches | 6.2 | 11.43 |
| 8 | qmix | right+right, same approach | 5.2 | 33.75 |
| 8 | qmix | right+straight, opposite approaches | 2.5 | 9.29 |
| 8 | qmix | left+right, same approach | 2.1 | 2.29 |
| 8 | scheduler | left+right, side approaches | 50.0 | 2.94 |
| 8 | scheduler | left+left, side approaches | 25.0 | 1.45 |
| 8 | scheduler | left+straight, side approaches | 25.0 | 1.67 |
| 10 | q_both | left+right, opposite approaches | 22.5 | 4.52 |
| 10 | q_both | left+straight, side approaches | 17.5 | 2.38 |
| 10 | q_both | right+right, side approaches | 9.3 | 4.54 |
| 10 | q_both | right+straight, side approaches | 8.2 | 2.65 |
| 10 | q_both | left+right, side approaches | 7.2 | 0.77 |
| 10 | q_both | right+straight, opposite approaches | 7.0 | 4.84 |
| 10 | q_both | left+left, side approaches | 6.1 | 0.66 |
| 10 | q_both | straight+straight, side approaches | 5.5 | 2.93 |
| 10 | qmix | left+right, opposite approaches | 25.5 | 9.65 |
| 10 | qmix | left+straight, side approaches | 15.5 | 3.95 |
| 10 | qmix | right+right, side approaches | 14.7 | 13.47 |
| 10 | qmix | straight+straight, side approaches | 10.2 | 10.15 |
| 10 | qmix | right+straight, side approaches | 9.1 | 5.56 |
| 10 | qmix | right+straight, opposite approaches | 8.5 | 10.98 |
| 10 | qmix | right+right, same approach | 8.2 | 18.00 |
| 10 | qmix | left+right, same approach | 2.7 | 1.67 |
| 10 | scheduler | straight+straight, same approach | 100.0 | 20.00 |
| 12 | q_both | right+right, side approaches | 21.1 | 12.48 |
| 12 | q_both | right+straight, side approaches | 20.9 | 11.71 |
| 12 | q_both | left+right, opposite approaches | 19.8 | 4.82 |
| 12 | q_both | left+straight, side approaches | 15.1 | 2.18 |
| 12 | q_both | right+straight, opposite approaches | 5.3 | 6.47 |
| 12 | q_both | straight+straight, side approaches | 4.2 | 3.47 |
| 12 | q_both | left+left, side approaches | 4.2 | 0.45 |
| 12 | q_both | right+right, same approach | 2.6 | 4.10 |
| 12 | qmix | left+right, opposite approaches | 34.9 | 11.94 |
| 12 | qmix | right+right, side approaches | 19.3 | 16.00 |
| 12 | qmix | right+straight, side approaches | 16.4 | 12.84 |
| 12 | qmix | left+straight, side approaches | 15.0 | 3.02 |
| 12 | qmix | straight+straight, side approaches | 4.5 | 5.20 |
| 12 | qmix | right+right, same approach | 2.9 | 6.54 |
| 12 | qmix | right+straight, opposite approaches | 2.4 | 4.12 |
| 12 | qmix | left+right, same approach | 2.4 | 1.40 |
| 12 | scheduler | right+right, side approaches | 33.3 | 20.00 |
| 12 | scheduler | right+straight, side approaches | 23.8 | 13.51 |
| 12 | scheduler | left+straight, side approaches | 14.3 | 2.08 |
| 12 | scheduler | left+left, side approaches | 9.5 | 1.03 |
| 12 | scheduler | right+straight, opposite approaches | 4.8 | 5.88 |
| 12 | scheduler | right+right, same approach | 4.8 | 7.69 |
| 12 | scheduler | left+right, opposite approaches | 4.8 | 1.18 |
| 12 | scheduler | left+left, same approach | 4.8 | 1.43 |

## Car order (descriptive)

Three random orders per episode. 'outcomes changed' = share of episodes whose success differs from the original order.

| cars | method | reordered | success, original | reordered | change [95% CI, seeds] | outcomes changed |
|---|---|---|---:|---:|---|---:|
| 8 | q_both | everything the Master reads | 93.9 | 93.7 | -0.2 [-1.9, +1.5] | 10.3 |
| 8 | q_both | network rows, frame of car 0 kept | 93.9 | 93.8 | -0.2 [-1.5, +1.2] | 8.0 |
| 8 | scheduler | everything the scheduler reads | 97.5 | 97.5 | +0.0  | 0.0 |
| 10 | q_both | everything the Master reads | 92.7 | 92.8 | +0.1 [-0.6, +0.8] | 11.3 |
| 10 | q_both | network rows, frame of car 0 kept | 92.7 | 92.9 | +0.2 [-0.4, +0.9] | 9.5 |
| 10 | scheduler | everything the scheduler reads | 99.4 | 97.7 | -1.7  | 1.7 |
| 12 | q_both | everything the Master reads | 87.0 | 87.3 | +0.3 [-0.5, +1.0] | 17.3 |
| 12 | q_both | network rows, frame of car 0 kept | 87.0 | 87.3 | +0.2 [-0.5, +1.0] | 14.4 |
| 12 | scheduler | everything the scheduler reads | 86.9 | 87.7 | +0.8  | 2.1 |

## Computation time per decision step, one CPU thread

| cars | part | mean, ms | 95th percentile, ms |
|---|---|---:|---:|
| 8 | master | 0.86 | 1.20 |
| 8 | maps_step | 1.05 | 1.76 |
| 8 | scheduler_step | 0.93 | 1.75 |
| 10 | master | 0.49 | 0.52 |
| 10 | maps_step | 0.73 | 0.78 |
| 10 | scheduler_step | 1.08 | 2.22 |
| 12 | master | 0.50 | 0.53 |
| 12 | maps_step | 0.74 | 0.79 |
| 12 | scheduler_step | 1.27 | 2.92 |
