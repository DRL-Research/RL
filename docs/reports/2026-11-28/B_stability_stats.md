| method | n seeds | SR [95% CI] | collision | timeout | censored TT | joint-solved TT* |
|---|---:|---|---:|---:|---:|---:|
| lr3e-4_ent0.01_g0.99_return_min__ep1800 | 8 | 0.352 [-0.031, 0.736] | 0.648 | 0.000 | 32.83 | 12.19 |
| lr3e-4_ent0.01_g0.99_return_min__ep3600 | 8 | 0.273 [-0.070, 0.615] | 0.727 | 0.000 | 36.91 | 18.70 |
| lr3e-4_ent0.01_g0.99_step_min__ep1800 | 8 | 0.627 [0.280, 0.974] | 0.373 | 0.000 | 21.35 | 11.21 |
| lr3e-4_ent0.01_g0.99_step_min__ep3600 | 8 | 0.681 [0.305, 1.056] | 0.319 | 0.000 | 19.01 | 11.13 |
| lr3e-4_ent0.05_g0.99_return_min__ep1800 | 8 | 0.675 [0.388, 0.963] | 0.326 | 0.000 | 18.37 | 11.18 |
| lr3e-4_ent0.05_g0.99_return_min__ep3600 | 8 | 0.189 [-0.096, 0.474] | 0.812 | 0.000 | 39.48 | 20.27 |
| lr3e-4_ent0.05_g0.99_step_min__ep1800 | 8 | 0.443 [0.100, 0.785] | 0.557 | 0.000 | 28.31 | 15.87 |
| lr3e-4_ent0.05_g0.99_step_min__ep3600 | 8 | 0.613 [0.233, 0.993] | 0.387 | 0.000 | 21.28 | 9.67 |

*joint-solved TT is over each method's own successes; compare only with censored TT.

Paired hierarchical bootstrap vs **lr3e-4_ent0.01_g0.99_step_min__ep3600** (B=10000; seeds resampled per method, scenarios shared):

| method | ΔSR vs ref [95% CI] | p (boot) | p (Holm) |
|---|---|---:|---:|
| lr3e-4_ent0.01_g0.99_return_min__ep1800 | -0.328 [-0.722, +0.104] | 0.1213 | 0.6065 |
| lr3e-4_ent0.01_g0.99_return_min__ep3600 | -0.408 [-0.780, +0.017] | 0.0465 | 0.2790 |
| lr3e-4_ent0.01_g0.99_step_min__ep1800 | -0.054 [-0.450, +0.354] | 0.7924 | 1.0000 |
| lr3e-4_ent0.05_g0.99_return_min__ep1800 | -0.005 [-0.368, +0.373] | 0.9799 | 1.0000 |
| lr3e-4_ent0.05_g0.99_return_min__ep3600 | -0.491 [-0.828, -0.106] | 0.0075 | 0.0525 |
| lr3e-4_ent0.05_g0.99_step_min__ep1800 | -0.238 [-0.625, +0.179] | 0.2462 | 0.9848 |
| lr3e-4_ent0.05_g0.99_step_min__ep3600 | -0.068 [-0.477, +0.354] | 0.7600 | 1.0000 |
