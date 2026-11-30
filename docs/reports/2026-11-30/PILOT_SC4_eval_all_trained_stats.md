| method | n seeds | SR [95% CI] | collision | timeout | censored TT | joint-solved TT* |
|---|---:|---|---:|---:|---:|---:|
| ippo | 5 | 0.258 [0.068, 0.447] | 0.742 | 0.000 | 34.89 | 8.57 |
| mappo | 5 | 0.547 [0.440, 0.665] | 0.453 | 0.000 | 23.66 | 9.04 |
| maps_q | 5 | 0.668 [0.628, 0.715] | 0.333 | 0.000 | 18.20 | 9.82 |
| maps_q3 | 5 | 0.672 [0.625, 0.722] | 0.328 | 0.000 | 18.55 | 9.22 |
| maps_q3_zero_z | 5 | 0.688 [0.670, 0.713] | 0.312 | 0.000 | 17.26 | 9.49 |
| qmix | 5 | 0.703 [0.655, 0.740] | 0.297 | 0.000 | 16.97 | 8.93 |
| vdn | 5 | 0.715 [0.690, 0.740] | 0.285 | 0.000 | 16.58 | 9.46 |

*joint-solved TT is over each method's own successes; compare only with censored TT.

Paired hierarchical bootstrap vs **maps_q3** (B=10000; seeds resampled per method, scenarios shared):

| method | ΔSR vs ref [95% CI] | p (boot) | p (Holm) |
|---|---|---:|---:|
| ippo | -0.415 [-0.625, -0.195] | 0.0001 | 0.0006 |
| mappo | -0.125 [-0.275, +0.027] | 0.0992 | 0.4960 |
| maps_q | -0.005 [-0.108, +0.097] | 0.9197 | 1.0000 |
| maps_q3_zero_z | +0.015 [-0.075, +0.108] | 0.7389 | 1.0000 |
| qmix | +0.030 [-0.062, +0.130] | 0.5317 | 1.0000 |
| vdn | +0.042 [-0.047, +0.135] | 0.3445 | 1.0000 |
