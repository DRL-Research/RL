# Pipeline 6 auto-report (hidden-traffic layouts SCH / SC4H)

Rules: `PIPELINE6_PREREG.md`. Seed = unit; CIs = 95% percentile bootstrap over seeds. Primary test: paired hierarchical bootstrap + Holm in `<layout>_<eval>_stats.md`. No method re-tuned (SC hyper-parameters).

Arm groups: **own-state execution**: vdn, qmix, mappo, ippo; **global state at execution**: vdn_full, qmix_full, uncompressed, central_ppo; **MAPS-Q v3 + controls**: maps_q3, maps_q3_mixz, maps_q3_zero_z, maps_q3_blind

## SCH: held-out eval_id

| method | SR | 95% CI | n |
|---|---:|---|---:|
| vdn | 0.748 | [0.71, 0.78] | 5 |
| maps_q3 | 0.743 | [0.71, 0.77] | 10 |
| maps_q3_zero_z | 0.726 | [0.67, 0.78] | 10 |
| mappo | 0.711 | [0.65, 0.77] | 5 |
| qmix | 0.685 | [0.61, 0.76] | 5 |
| maps_q3_blind | 0.663 | [0.61, 0.71] | 5 |
| maps_q3_mixz | 0.659 | [0.61, 0.73] | 5 |
| qmix_full | 0.563 | [0.48, 0.64] | 5 |
| ippo | 0.448 | [0.28, 0.62] | 5 |
| vdn_full | 0.441 | [0.37, 0.51] | 5 |
| uncompressed | 0.333 | [0.26, 0.41] | 5 |
| central_ppo | 0.300 | [0.25, 0.36] | 5 |

| maps_q3 − other | Δ | 95% CI (seed bootstrap) |
|---|---:|---|
| central_ppo | +0.443 | [+0.378, +0.504] |
| ippo | +0.294 | [+0.115, +0.472] |
| mappo | +0.031 | [-0.033, +0.094] |
| maps_q3_blind | +0.080 | [+0.026, +0.143] |
| maps_q3_mixz | +0.083 | [+0.013, +0.144] |
| maps_q3_zero_z | +0.017 | [-0.043, +0.080] |
| qmix | +0.057 | [-0.022, +0.137] |
| qmix_full | +0.180 | [+0.098, +0.269] |
| uncompressed | +0.409 | [+0.322, +0.485] |
| vdn | -0.006 | [-0.052, +0.041] |
| vdn_full | +0.302 | [+0.226, +0.380] |

Paired hierarchical bootstrap + Holm: `SCH_eval_id_trained_stats.md`.

## SCH: eval_all

| method | SR | 95% CI | n |
|---|---:|---|---:|
| vdn | 0.720 | [0.67, 0.77] | 5 |
| maps_q3_zero_z | 0.714 | [0.69, 0.73] | 10 |
| maps_q3 | 0.710 | [0.69, 0.73] | 10 |
| qmix | 0.682 | [0.65, 0.71] | 5 |
| maps_q3_mixz | 0.680 | [0.62, 0.72] | 5 |
| mappo | 0.669 | [0.60, 0.73] | 5 |
| maps_q3_blind | 0.668 | [0.65, 0.69] | 5 |
| qmix_full | 0.653 | [0.61, 0.69] | 5 |
| vdn_full | 0.645 | [0.61, 0.69] | 5 |
| ippo | 0.437 | [0.29, 0.56] | 5 |
| central_ppo | 0.358 | [0.31, 0.42] | 5 |
| uncompressed | 0.341 | [0.30, 0.39] | 5 |

| maps_q3 − other | Δ | 95% CI (seed bootstrap) |
|---|---:|---|
| central_ppo | +0.351 | [+0.287, +0.401] |
| ippo | +0.273 | [+0.146, +0.423] |
| mappo | +0.040 | [-0.025, +0.108] |
| maps_q3_blind | +0.042 | [+0.014, +0.066] |
| maps_q3_mixz | +0.030 | [-0.018, +0.094] |
| maps_q3_zero_z | -0.004 | [-0.034, +0.025] |
| qmix | +0.027 | [-0.010, +0.067] |
| qmix_full | +0.057 | [+0.017, +0.100] |
| uncompressed | +0.369 | [+0.314, +0.414] |
| vdn | -0.011 | [-0.060, +0.045] |
| vdn_full | +0.064 | [+0.015, +0.104] |

Paired hierarchical bootstrap + Holm: `SCH_eval_all_trained_stats.md`.

### SCH: eval_id SR per hidden value h (background shift along lane, m)

| arm | h=-40 | h=0 | h=30 |
|---|---:|---:|---:|
| central_ppo | 0.322 | 0.156 | 0.422 |
| uncompressed | 0.378 | 0.222 | 0.400 |
| ippo | 0.522 | 0.433 | 0.389 |
| vdn_full | 0.600 | 0.344 | 0.378 |
| qmix_full | 0.711 | 0.467 | 0.511 |
| maps_q3_blind | 0.744 | 0.689 | 0.556 |
| maps_q3_mixz | 0.778 | 0.722 | 0.478 |
| qmix | 0.778 | 0.678 | 0.600 |
| maps_q3 | 0.844 | 0.794 | 0.589 |
| mappo | 0.844 | 0.756 | 0.533 |
| maps_q3_zero_z | 0.844 | 0.794 | 0.539 |
| vdn | 0.889 | 0.833 | 0.522 |

### SCH: eval-time z probes (eval_id)

| arm | Master z | zero z | random z |
|---|---|---|---|
| maps_q3 | 0.743 (n=10) | 0.752 (n=10) | 0.709 (n=10) |
| maps_q3_mixz | 0.659 (n=5) | 0.659 (n=5) | 0.707 (n=5) |
| maps_q3_blind | 0.663 (n=5) | 0.670 (n=5) | 0.711 (n=5) |

## SC4H: held-out eval_id

| method | SR | 95% CI | n |
|---|---:|---|---:|
| maps_q3_zero_z | 0.653 | [0.60, 0.70] | 5 |
| maps_q3_blind | 0.630 | [0.60, 0.66] | 5 |
| vdn | 0.577 | [0.52, 0.62] | 5 |
| maps_q3 | 0.567 | [0.54, 0.60] | 5 |
| qmix | 0.550 | [0.50, 0.60] | 5 |
| maps_q3_mixz | 0.517 | [0.48, 0.56] | 5 |
| qmix_full | 0.417 | [0.38, 0.47] | 5 |
| vdn_full | 0.377 | [0.34, 0.41] | 5 |
| mappo | 0.357 | [0.22, 0.49] | 5 |
| ippo | 0.277 | [0.14, 0.48] | 5 |
| central_ppo | 0.193 | [0.16, 0.23] | 5 |
| uncompressed | 0.167 | [0.14, 0.19] | 5 |

| maps_q3 − other | Δ | 95% CI (seed bootstrap) |
|---|---:|---|
| central_ppo | +0.373 | [+0.330, +0.417] |
| ippo | +0.290 | [+0.080, +0.433] |
| mappo | +0.210 | [+0.077, +0.360] |
| maps_q3_blind | -0.063 | [-0.107, -0.020] |
| maps_q3_mixz | +0.050 | [+0.003, +0.093] |
| maps_q3_zero_z | -0.087 | [-0.140, -0.027] |
| qmix | +0.017 | [-0.040, +0.080] |
| qmix_full | +0.150 | [+0.093, +0.200] |
| uncompressed | +0.400 | [+0.367, +0.437] |
| vdn | -0.010 | [-0.060, +0.050] |
| vdn_full | +0.190 | [+0.147, +0.233] |

Paired hierarchical bootstrap + Holm: `SC4H_eval_id_trained_stats.md`.

## SC4H: eval_all

| method | SR | 95% CI | n |
|---|---:|---|---:|
| maps_q3_zero_z | 0.664 | [0.63, 0.70] | 5 |
| maps_q3_blind | 0.662 | [0.64, 0.68] | 5 |
| vdn | 0.618 | [0.59, 0.64] | 5 |
| maps_q3 | 0.604 | [0.55, 0.65] | 5 |
| qmix | 0.581 | [0.56, 0.60] | 5 |
| vdn_full | 0.537 | [0.52, 0.55] | 5 |
| maps_q3_mixz | 0.518 | [0.47, 0.57] | 5 |
| qmix_full | 0.485 | [0.46, 0.51] | 5 |
| mappo | 0.332 | [0.19, 0.44] | 5 |
| ippo | 0.251 | [0.11, 0.40] | 5 |
| central_ppo | 0.205 | [0.18, 0.23] | 5 |
| uncompressed | 0.172 | [0.12, 0.21] | 5 |

| maps_q3 − other | Δ | 95% CI (seed bootstrap) |
|---|---:|---|
| central_ppo | +0.399 | [+0.340, +0.454] |
| ippo | +0.353 | [+0.190, +0.502] |
| mappo | +0.272 | [+0.148, +0.414] |
| maps_q3_blind | -0.058 | [-0.116, -0.009] |
| maps_q3_mixz | +0.086 | [+0.013, +0.152] |
| maps_q3_zero_z | -0.060 | [-0.123, -0.003] |
| qmix | +0.023 | [-0.032, +0.072] |
| qmix_full | +0.119 | [+0.059, +0.170] |
| uncompressed | +0.432 | [+0.363, +0.501] |
| vdn | -0.013 | [-0.071, +0.040] |
| vdn_full | +0.067 | [+0.010, +0.115] |

Paired hierarchical bootstrap + Holm: `SC4H_eval_all_trained_stats.md`.

### SC4H: eval_id SR per hidden value h (background shift along lane, m)

| arm | h=-40 | h=0 | h=30 |
|---|---:|---:|---:|
| central_ppo | 0.230 | 0.120 | 0.230 |
| uncompressed | 0.240 | 0.070 | 0.190 |
| ippo | 0.350 | 0.210 | 0.270 |
| vdn_full | 0.430 | 0.320 | 0.380 |
| mappo | 0.440 | 0.320 | 0.310 |
| qmix_full | 0.570 | 0.330 | 0.350 |
| maps_q3_mixz | 0.670 | 0.560 | 0.320 |
| maps_q3 | 0.680 | 0.670 | 0.350 |
| vdn | 0.710 | 0.650 | 0.370 |
| qmix | 0.730 | 0.640 | 0.280 |
| maps_q3_blind | 0.800 | 0.710 | 0.380 |
| maps_q3_zero_z | 0.830 | 0.710 | 0.420 |

### SC4H: eval-time z probes (eval_id)

| arm | Master z | zero z | random z |
|---|---|---|---|
| maps_q3 | 0.567 (n=5) | 0.590 (n=5) | 0.550 (n=5) |
| maps_q3_mixz | 0.517 (n=5) | 0.507 (n=5) | 0.507 (n=5) |
| maps_q3_blind | 0.630 (n=5) | 0.620 (n=5) | 0.603 (n=5) |

Significance escalation (SCH): `{"triggered": [{"vs": "maps_q3_zero_z", "delta": -0.05555555555555558, "ci": [-0.11851851851851858, 0.011111111111111072]}]}`

## SCH generalisation to held-out turn classes (loto)

| fold | maps_q3 | vdn | qmix | vdn_full |
|---|---:|---:|---:|---:|
| loto_f0 | 0.790 (n=5) | 0.723 (n=5) | 0.727 (n=5) | 0.400 (n=5) |
| loto_f1 | 0.733 (n=5) | 0.727 (n=5) | 0.647 (n=5) | 0.480 (n=5) |
| loto_f2 | 0.600 (n=5) | 0.546 (n=5) | 0.600 (n=5) | 0.433 (n=5) |
| loto_f3 | 0.600 (n=5) | 0.658 (n=5) | 0.558 (n=5) | 0.429 (n=5) |

## Oracle check (pre-run)

See `HIDDEN_ORACLE.md`.

