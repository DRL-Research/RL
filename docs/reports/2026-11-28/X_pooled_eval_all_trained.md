| method | n seeds | SR [95% CI] | collision | timeout | censored TT | joint-solved TT* |
|---|---:|---|---:|---:|---:|---:|
| d1 | 16 | 0.565 [0.394, 0.736] | 0.435 | 0.000 | 21.97 | 14.16 |
| d2 | 16 | 0.576 [0.342, 0.809] | 0.425 | 0.000 | 22.40 | 13.43 |
| maps_star | 20 | 0.685 [0.514, 0.855] | 0.317 | 0.000 | 18.32 | 9.54 |
| master_hides_background | 16 | 0.569 [0.319, 0.818] | 0.433 | 0.000 | 24.19 | 8.91 |
| train_random_z | 20 | 0.765 [0.593, 0.936] | 0.236 | 0.000 | 15.80 | 9.19 |
| train_zero_z | 20 | 0.258 [0.130, 0.387] | 0.742 | 0.000 | 35.67 | 20.61 |

*joint-solved TT is over each method's own successes; compare only with censored TT.

Paired hierarchical bootstrap vs **maps_star** (B=10000; seeds resampled per method, scenarios shared):

| method | ΔSR vs ref [95% CI] | p (boot) | p (Holm) |
|---|---|---:|---:|
| d1 | -0.120 [-0.341, +0.099] | 0.2830 | 1.0000 |
| d2 | -0.109 [-0.373, +0.155] | 0.4254 | 1.0000 |
| master_hides_background | -0.116 [-0.392, +0.154] | 0.4091 | 1.0000 |
| train_random_z | +0.080 [-0.145, +0.300] | 0.4767 | 1.0000 |
| train_zero_z | -0.426 [-0.617, -0.217] | 0.0001 | 0.0005 |
