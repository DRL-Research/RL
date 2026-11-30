# Pipeline 5 auto-report (MAPS-Q v3 on SC + more-cars pilot)

Rules: `PIPELINE5_PREREG.md`. Seed = unit; CIs = 95% percentile bootstrap over seeds. Primary test: paired hierarchical bootstrap + Holm in the `*_stats.md` files.

## C1: MAPS-Q v3 screen (SC val SR, seeds 100-104)

**Decision:** `A` — `--method maps_q --mixer vdn --lr 0.001 --eps-decay-episodes 450 --z-noise 0.1 --z-residual --z-dropout 0.3 --z-warmup-frac 0.3 --master-lr 0.0001`

| config | val SR | per seed | random z | zero z | z-use | seeds < 0.5 |
|---|---:|---|---:|---:|---:|---:|
| A | 0.811 | 0.72, 0.78, 0.94, 0.89, 0.72 | 0.716 | 0.778 | +0.096 | 0 |
| A_res_only | 0.711 | 0.67, 0.67, 0.83, 0.56, 0.83 | 0.631 | 0.622 | +0.080 | 0 |
| AB | 0.778 | 0.61, 0.72, 0.94, 0.83, 0.78 | 0.729 | 0.789 | +0.049 | 0 |
| AB_qmix | 0.789 | 0.83, 0.89, 0.83, 0.67, 0.72 | 0.731 | 0.789 | +0.058 | 0 |
| AB_qmix_mixz | 0.822 | 0.89, 0.83, 0.89, 0.67, 0.83 | 0.729 | 0.833 | +0.093 | 0 |
| ABC_k2 | 0.744 | 0.78, 0.72, 0.78, 0.78, 0.67 | 0.676 | 0.756 | +0.069 | 0 |
| ABC_k4 | 0.733 | 0.67, 0.78, 0.72, 0.67, 0.83 | 0.658 | 0.767 | +0.076 | 0 |
| ABC_k4_ib | 0.711 | 0.78, 0.44, 0.72, 0.83, 0.78 | 0.680 | 0.800 | +0.031 | 1 |
| ref_zero_z | 0.844 | 0.83, 0.83, 0.83, 0.83, 0.89 | 0.000 | 0.000 | +0.844 | 0 |

`ref_zero_z` = P4 MAPS-Q with z ≡ 0 (reference, not selectable). P4 MAPS-Q (`mapsq_vdn_znoise0.1`) val SR was 0.633.

## F4: final comparison on SC, held-out eval_id

`maps_q3` = C1 winner; `maps_q3_zero_z` = same, z ≡ 0; `maps_q` / `maps_q_zero_z` = P4; baselines from P3/F2.

| method | SR | 95% CI | n |
|---|---:|---|---:|
| maps_q_zero_z | 0.878 | [0.84, 0.91] | 5 |
| maps_q3 | 0.867 | [0.83, 0.91] | 5 |
| vdn | 0.867 | [0.79, 0.96] | 5 |
| qmix | 0.867 | [0.81, 0.91] | 5 |
| maps_q3_zero_z | 0.811 | [0.79, 0.83] | 5 |
| maps_q | 0.700 | [0.64, 0.74] | 5 |
| mappo | 0.644 | [0.54, 0.76] | 5 |
| ippo | 0.633 | [0.46, 0.79] | 5 |
| maps_v2 | 0.500 | [0.33, 0.64] | 5 |
| maps_v2_zero_z | 0.500 | [0.40, 0.61] | 5 |
| vdn_full | 0.356 | [0.26, 0.43] | 5 |
| uncompressed | 0.200 | [0.07, 0.37] | 5 |
| central_ppo | 0.178 | [0.12, 0.23] | 5 |

| maps_q3 − other | Δ | 95% CI (seed bootstrap) |
|---|---:|---|
| central_ppo | +0.689 | [+0.622, +0.756] |
| ippo | +0.233 | [+0.078, +0.411] |
| mappo | +0.222 | [+0.111, +0.333] |
| maps_q | +0.167 | [+0.111, +0.233] |
| maps_q3_zero_z | +0.056 | [+0.011, +0.100] |
| maps_q_zero_z | -0.011 | [-0.067, +0.044] |
| maps_v2 | +0.367 | [+0.222, +0.533] |
| maps_v2_zero_z | +0.367 | [+0.256, +0.478] |
| qmix | +0.000 | [-0.067, +0.067] |
| uncompressed | +0.667 | [+0.500, +0.811] |
| vdn | +0.000 | [-0.089, +0.089] |
| vdn_full | +0.511 | [+0.422, +0.611] |

Paired hierarchical bootstrap + Holm: `F4_eval_id_trained_stats.md`.

## F4: final comparison on SC, eval_all

`maps_q3` = C1 winner; `maps_q3_zero_z` = same, z ≡ 0; `maps_q` / `maps_q_zero_z` = P4; baselines from P3/F2.

| method | SR | 95% CI | n |
|---|---:|---|---:|
| maps_q3 | 0.853 | [0.84, 0.87] | 5 |
| vdn | 0.847 | [0.82, 0.88] | 5 |
| qmix | 0.831 | [0.82, 0.85] | 5 |
| maps_q3_zero_z | 0.825 | [0.81, 0.84] | 5 |
| maps_q_zero_z | 0.819 | [0.79, 0.84] | 5 |
| maps_q | 0.767 | [0.71, 0.81] | 5 |
| vdn_full | 0.678 | [0.62, 0.73] | 5 |
| mappo | 0.658 | [0.59, 0.73] | 5 |
| ippo | 0.572 | [0.41, 0.72] | 5 |
| maps_v2_zero_z | 0.531 | [0.40, 0.66] | 5 |
| maps_v2 | 0.494 | [0.38, 0.61] | 5 |
| uncompressed | 0.275 | [0.12, 0.46] | 5 |
| central_ppo | 0.258 | [0.23, 0.29] | 5 |

| maps_q3 − other | Δ | 95% CI (seed bootstrap) |
|---|---:|---|
| central_ppo | +0.594 | [+0.558, +0.628] |
| ippo | +0.281 | [+0.131, +0.444] |
| mappo | +0.194 | [+0.119, +0.267] |
| maps_q | +0.086 | [+0.042, +0.147] |
| maps_q3_zero_z | +0.028 | [+0.003, +0.056] |
| maps_q_zero_z | +0.033 | [+0.000, +0.067] |
| maps_v2 | +0.358 | [+0.242, +0.472] |
| maps_v2_zero_z | +0.322 | [+0.192, +0.458] |
| qmix | +0.022 | [-0.006, +0.047] |
| uncompressed | +0.578 | [+0.383, +0.744] |
| vdn | +0.006 | [-0.031, +0.039] |
| vdn_full | +0.175 | [+0.125, +0.236] |

Paired hierarchical bootstrap + Holm: `F4_eval_all_trained_stats.md`.

## F4: eval-time z probes on maps_q3 (eval_id)

| Workers receive | SR | 95% CI | n |
|---|---:|---|---:|
| Master z | 0.867 | [0.83, 0.91] | 5 |
| zero z | 0.900 | [0.87, 0.93] | 5 |
| random z | 0.829 | [0.78, 0.88] | 5 |

Significance escalation: `{"best_baseline": "vdn", "triggered": []}`

## G4: generalisation to held-out turn classes (loto)

| fold | maps_q3 | maps_q (P4) | maps_v2 | qmix | mappo |
|---|---:|---:|---:|---:|---:|
| loto_f0 | 0.860 (n=5) | 0.750 (n=5) | 0.560 (n=5) | 0.750 (n=5) | 0.820 (n=5) |
| loto_f1 | 0.720 (n=5) | 0.630 (n=5) | 0.500 (n=5) | 0.790 (n=5) | 0.430 (n=5) |
| loto_f2 | 0.775 (n=5) | 0.575 (n=5) | 0.475 (n=5) | 0.762 (n=5) | 0.738 (n=5) |
| loto_f3 | 0.825 (n=5) | 0.713 (n=5) | 0.350 (n=5) | 0.863 (n=5) | 0.700 (n=5) |

## Pilot SC4: eval_id (untuned: SC hyper-parameters)

| method | SR | 95% CI | n |
|---|---:|---|---:|
| maps_q3_zero_z | 0.690 | [0.61, 0.79] | 5 |
| vdn | 0.690 | [0.67, 0.70] | 5 |
| qmix | 0.660 | [0.60, 0.70] | 5 |
| maps_q3 | 0.650 | [0.60, 0.71] | 5 |
| maps_q | 0.580 | [0.51, 0.65] | 5 |
| mappo | 0.580 | [0.45, 0.69] | 5 |
| ippo | 0.260 | [0.06, 0.46] | 5 |

| maps_q3 − other | Δ | 95% CI (seed bootstrap) |
|---|---:|---|
| ippo | +0.390 | [+0.200, +0.590] |
| mappo | +0.070 | [-0.050, +0.210] |
| maps_q | +0.070 | [-0.020, +0.160] |
| maps_q3_zero_z | -0.040 | [-0.150, +0.060] |
| qmix | -0.010 | [-0.080, +0.070] |
| vdn | -0.040 | [-0.100, +0.020] |

Paired hierarchical bootstrap + Holm: `PILOT_SC4_eval_id_trained_stats.md`.

## Pilot SC4: eval_all (untuned: SC hyper-parameters)

| method | SR | 95% CI | n |
|---|---:|---|---:|
| vdn | 0.715 | [0.69, 0.74] | 5 |
| qmix | 0.703 | [0.65, 0.74] | 5 |
| maps_q3_zero_z | 0.688 | [0.67, 0.72] | 5 |
| maps_q3 | 0.672 | [0.62, 0.72] | 5 |
| maps_q | 0.668 | [0.63, 0.72] | 5 |
| mappo | 0.547 | [0.44, 0.67] | 5 |
| ippo | 0.258 | [0.07, 0.45] | 5 |

| maps_q3 − other | Δ | 95% CI (seed bootstrap) |
|---|---:|---|
| ippo | +0.415 | [+0.220, +0.617] |
| mappo | +0.125 | [+0.005, +0.240] |
| maps_q | +0.005 | [-0.062, +0.068] |
| maps_q3_zero_z | -0.015 | [-0.070, +0.037] |
| qmix | -0.030 | [-0.093, +0.035] |
| vdn | -0.043 | [-0.098, +0.012] |

Paired hierarchical bootstrap + Holm: `PILOT_SC4_eval_all_trained_stats.md`.

Reference policies (SC4):

```
Reference policies on layout SC4 (scripts/build_conflict_pool_n.py --reference).
SR = fraction of manifest episodes (config x rep, frozen env seeds) where every controlled car
arrives without a crash. best_plan = the config's best open-loop delay plan from the 200-plan search (an oracle per config, not a single policy).

eval_id   n= 100  always-go SR=0.000  always-yield SR=0.000  best-plan SR=1.000
eval_val  n= 100  always-go SR=0.000  always-yield SR=0.000  best-plan SR=1.000
eval_all  n= 400  always-go SR=0.000  always-yield SR=0.000  best-plan SR=1.000
pool: 20 templates x 4 rotations; delay-plan success fraction per (template, rotation parity) over the 200-plan subset: min 0.06 median 0.20 max 0.43; selection max 100/200
```

## Pilot SC6: eval_id (untuned: SC hyper-parameters)

| method | SR | 95% CI | n |
|---|---:|---|---:|
| maps_q3 | 0.840 | [0.79, 0.89] | 5 |
| maps_q3_zero_z | 0.830 | [0.77, 0.89] | 5 |
| vdn | 0.810 | [0.75, 0.87] | 5 |
| mappo | 0.710 | [0.65, 0.75] | 5 |
| maps_q | 0.660 | [0.52, 0.76] | 5 |
| qmix | 0.630 | [0.45, 0.78] | 5 |
| ippo | 0.050 | [0.00, 0.15] | 5 |

| maps_q3 − other | Δ | 95% CI (seed bootstrap) |
|---|---:|---|
| ippo | +0.790 | [+0.680, +0.880] |
| mappo | +0.130 | [+0.060, +0.200] |
| maps_q | +0.180 | [+0.060, +0.320] |
| maps_q3_zero_z | +0.010 | [-0.070, +0.090] |
| qmix | +0.210 | [+0.040, +0.400] |
| vdn | +0.030 | [-0.050, +0.110] |

Paired hierarchical bootstrap + Holm: `PILOT_SC6_eval_id_trained_stats.md`.

## Pilot SC6: eval_all (untuned: SC hyper-parameters)

| method | SR | 95% CI | n |
|---|---:|---|---:|
| maps_q3_zero_z | 0.832 | [0.81, 0.86] | 5 |
| vdn | 0.828 | [0.78, 0.86] | 5 |
| maps_q3 | 0.795 | [0.76, 0.83] | 5 |
| mappo | 0.728 | [0.68, 0.77] | 5 |
| maps_q | 0.727 | [0.65, 0.81] | 5 |
| qmix | 0.643 | [0.45, 0.77] | 5 |
| ippo | 0.040 | [0.00, 0.12] | 5 |

| maps_q3 − other | Δ | 95% CI (seed bootstrap) |
|---|---:|---|
| ippo | +0.755 | [+0.672, +0.825] |
| mappo | +0.068 | [+0.010, +0.125] |
| maps_q | +0.068 | [-0.020, +0.153] |
| maps_q3_zero_z | -0.037 | [-0.078, +0.007] |
| qmix | +0.152 | [+0.017, +0.345] |
| vdn | -0.032 | [-0.085, +0.027] |

Paired hierarchical bootstrap + Holm: `PILOT_SC6_eval_all_trained_stats.md`.

Reference policies (SC6):

```
Reference policies on layout SC6 (scripts/build_conflict_pool_n.py --reference).
SR = fraction of manifest episodes (config x rep, frozen env seeds) where every controlled car
arrives without a crash. best_plan = the config's best open-loop delay plan from the 200-plan search (an oracle per config, not a single policy).

eval_id   n= 100  always-go SR=0.000  always-yield SR=0.000  best-plan SR=1.000
eval_val  n= 100  always-go SR=0.000  always-yield SR=0.000  best-plan SR=1.000
eval_all  n= 400  always-go SR=0.000  always-yield SR=0.000  best-plan SR=1.000
pool: 20 templates x 4 rotations; delay-plan success fraction per (template, rotation parity) over the 200-plan subset: min 0.43 median 0.68 max 0.74; selection max 150/200
```

