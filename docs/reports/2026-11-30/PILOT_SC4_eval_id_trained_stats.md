| method | n seeds | SR [95% CI] | collision | timeout | censored TT | joint-solved TT* |
|---|---:|---|---:|---:|---:|---:|
| ippo | 5 | 0.260 [0.060, 0.460] | 0.740 | 0.000 | 33.53 | 8.79 |
| mappo | 5 | 0.580 [0.450, 0.690] | 0.420 | 0.000 | 21.89 | 9.22 |
| maps_q | 5 | 0.580 [0.510, 0.650] | 0.420 | 0.000 | 20.72 | 9.93 |
| maps_q3 | 5 | 0.650 [0.600, 0.710] | 0.350 | 0.000 | 18.97 | 9.28 |
| maps_q3_zero_z | 5 | 0.690 [0.610, 0.790] | 0.310 | 0.000 | 16.55 | 9.55 |
| qmix | 5 | 0.660 [0.600, 0.700] | 0.340 | 0.000 | 18.02 | 8.97 |
| vdn | 5 | 0.690 [0.670, 0.700] | 0.310 | 0.000 | 16.52 | 9.72 |

*joint-solved TT is over each method's own successes; compare only with censored TT.

Paired hierarchical bootstrap vs **maps_q3** (B=10000; seeds resampled per method, scenarios shared):

| method | ΔSR vs ref [95% CI] | p (boot) | p (Holm) |
|---|---|---:|---:|
| ippo | -0.390 [-0.650, -0.120] | 0.0030 | 0.0180 |
| mappo | -0.070 [-0.290, +0.160] | 0.5389 | 1.0000 |
| maps_q | -0.070 [-0.270, +0.120] | 0.4811 | 1.0000 |
| maps_q3_zero_z | +0.040 [-0.140, +0.230] | 0.6531 | 1.0000 |
| qmix | +0.010 [-0.160, +0.190] | 0.9071 | 1.0000 |
| vdn | +0.040 [-0.120, +0.210] | 0.5867 | 1.0000 |
