| method | n seeds | SR [95% CI] | collision | timeout | censored TT | joint-solved TT* |
|---|---:|---|---:|---:|---:|---:|
| maps_star | 20 | 0.114 [0.013, 0.215] | 0.886 | 0.000 | 44.14 | 22.13 |
| train_random_z | 20 | 0.152 [0.043, 0.260] | 0.849 | 0.000 | 42.14 | 22.89 |

*joint-solved TT is over each method's own successes; compare only with censored TT.

Paired hierarchical bootstrap vs **train_random_z** (B=10000; seeds resampled per method, scenarios shared):

| method | ΔSR vs ref [95% CI] | p (boot) | p (Holm) |
|---|---|---:|---:|
| maps_star | -0.038 [-0.171, +0.102] | 0.5841 | 0.5841 |
