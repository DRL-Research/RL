| method | n seeds | SR [95% CI] | collision | timeout | censored TT | joint-solved TT* |
|---|---:|---|---:|---:|---:|---:|
| maps_star | 20 | 0.673 [0.501, 0.845] | 0.327 | 0.000 | 18.23 | 9.33 |
| master_hides_background | 16 | 0.583 [0.329, 0.837] | 0.421 | 0.000 | 23.62 | 8.76 |
| train_random_z | 20 | 0.753 [0.583, 0.923] | 0.247 | 0.000 | 16.06 | 9.25 |
| train_zero_z | 20 | 0.263 [0.130, 0.397] | 0.737 | 0.000 | 34.94 | 20.27 |

*joint-solved TT is over each method's own successes; compare only with censored TT.

Paired hierarchical bootstrap vs **maps_star** (B=10000; seeds resampled per method, scenarios shared):

| method | ΔSR vs ref [95% CI] | p (boot) | p (Holm) |
|---|---|---:|---:|
| master_hides_background | -0.090 [-0.367, +0.187] | 0.5212 | 0.9672 |
| train_random_z | +0.080 [-0.150, +0.303] | 0.4836 | 0.9672 |
| train_zero_z | -0.410 [-0.613, -0.193] | 0.0002 | 0.0006 |
