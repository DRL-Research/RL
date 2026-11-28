| method | n seeds | SR [95% CI] | collision | timeout | censored TT | joint-solved TT* |
|---|---:|---|---:|---:|---:|---:|
| d1 | 16 | 0.597 [0.411, 0.783] | 0.403 | 0.000 | 21.48 | 13.34 |
| d2 | 16 | 0.591 [0.359, 0.823] | 0.411 | 0.000 | 21.57 | 12.09 |
| maps_star | 20 | 0.515 [0.286, 0.745] | 0.485 | 0.000 | 26.53 | 10.06 |
| train_random_z | 20 | 0.549 [0.334, 0.763] | 0.451 | 0.000 | 24.11 | 14.52 |
| train_zero_z | 20 | 0.216 [0.167, 0.265] | 0.785 | 0.000 | 36.73 | 22.21 |

*joint-solved TT is over each method's own successes; compare only with censored TT.

Paired hierarchical bootstrap vs **d1** (B=10000; seeds resampled per method, scenarios shared):

| method | ΔSR vs ref [95% CI] | p (boot) | p (Holm) |
|---|---|---:|---:|
| d2 | -0.006 [-0.274, +0.260] | 0.9638 | 1.0000 |
| maps_star | -0.082 [-0.348, +0.181] | 0.5601 | 1.0000 |
| train_random_z | -0.049 [-0.304, +0.213] | 0.7234 | 1.0000 |
| train_zero_z | -0.381 [-0.551, -0.199] | 0.0001 | 0.0004 |
