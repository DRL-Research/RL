# Pipeline 4 auto-report (extension: surpass the baselines on SC)

Rules: `PIPELINE4_PREREG.md`. Seed = unit; CIs = 95% percentile bootstrap over seeds.

## B1: screen (val SR, seeds 100-104)

**Decision:** `mapsq_vdn_znoise0.1` — `--method maps_q --mixer vdn --lr 0.001 --eps-decay-episodes 450 --z-noise 0.1`

| config | val SR | random z | zero z | z-use | seeds < 0.5 |
|---|---:|---:|---:|---:|---:|
| mapsq_vdn | 0.611 | 0.540 | 0.267 | +0.071 | 0 |
| mapsq_vdn_lrx0.5 | 0.556 | 0.384 | 0.544 | +0.171 | 2 |
| mapsq_vdn_lrx2 | 0.567 | 0.529 | 0.411 | +0.038 | 1 |
| mapsq_vdn_znoise0.1 | 0.633 | 0.576 | 0.422 | +0.058 | 0 |
| mapsq_qmix | 0.589 | 0.260 | 0.522 | +0.329 | 0 |
| mapsq_qmix_lrx0.5 | 0.544 | 0.293 | 0.711 | +0.251 | 1 |
| mapsq_qmix_lrx2 | 0.556 | 0.316 | 0.467 | +0.240 | 0 |
| mapsq_qmix_znoise0.1 | 0.656 | 0.604 | 0.578 | +0.051 | 0 |
| mapsv2_clip10 | 0.256 | 0.182 | 0.167 | +0.073 | 5 |

## F3: final comparison, held-out eval_id

`maps_q` = the B1 winner; `maps_q_zero_z` = same architecture, z ≡ 0; `<mixer>_full` = agents see the full 25-D state (no bottleneck).

| method | SR | 95% CI | n |
|---|---:|---|---:|
| maps_q_zero_z | 0.878 | [0.84, 0.91] | 5 |
| vdn | 0.867 | [0.79, 0.96] | 5 |
| qmix | 0.867 | [0.81, 0.91] | 5 |
| maps_q | 0.700 | [0.64, 0.74] | 5 |
| mappo | 0.644 | [0.54, 0.76] | 5 |
| ippo | 0.633 | [0.47, 0.79] | 5 |
| maps_v2 | 0.500 | [0.33, 0.64] | 5 |
| maps_v2_zero_z | 0.500 | [0.40, 0.61] | 5 |
| vdn_full | 0.356 | [0.26, 0.43] | 5 |
| uncompressed | 0.200 | [0.07, 0.37] | 5 |
| central_ppo | 0.178 | [0.12, 0.23] | 5 |

| maps_q − other | Δ | 95% CI |
|---|---:|---|
| central_ppo | +0.522 | [+0.444, +0.600] |
| ippo | +0.067 | [-0.100, +0.244] |
| mappo | +0.056 | [-0.056, +0.167] |
| maps_q_zero_z | -0.178 | [-0.233, -0.122] |
| maps_v2 | +0.200 | [+0.044, +0.367] |
| maps_v2_zero_z | +0.200 | [+0.078, +0.322] |
| qmix | -0.167 | [-0.233, -0.100] |
| uncompressed | +0.500 | [+0.333, +0.644] |
| vdn | -0.167 | [-0.267, -0.067] |
| vdn_full | +0.344 | [+0.256, +0.456] |

Paired hierarchical bootstrap + Holm: `F3_eval_id_trained_stats.md`.

## F3: final comparison, eval_all

`maps_q` = the B1 winner; `maps_q_zero_z` = same architecture, z ≡ 0; `<mixer>_full` = agents see the full 25-D state (no bottleneck).

| method | SR | 95% CI | n |
|---|---:|---|---:|
| vdn | 0.847 | [0.82, 0.88] | 5 |
| qmix | 0.831 | [0.82, 0.85] | 5 |
| maps_q_zero_z | 0.819 | [0.79, 0.84] | 5 |
| maps_q | 0.767 | [0.71, 0.81] | 5 |
| vdn_full | 0.678 | [0.62, 0.72] | 5 |
| mappo | 0.658 | [0.59, 0.73] | 5 |
| ippo | 0.572 | [0.41, 0.72] | 5 |
| maps_v2_zero_z | 0.531 | [0.40, 0.66] | 5 |
| maps_v2 | 0.494 | [0.38, 0.61] | 5 |
| uncompressed | 0.275 | [0.10, 0.46] | 5 |
| central_ppo | 0.258 | [0.23, 0.29] | 5 |

| maps_q − other | Δ | 95% CI |
|---|---:|---|
| central_ppo | +0.508 | [+0.444, +0.558] |
| ippo | +0.194 | [+0.036, +0.369] |
| mappo | +0.108 | [+0.014, +0.192] |
| maps_q_zero_z | -0.053 | [-0.117, -0.000] |
| maps_v2 | +0.272 | [+0.144, +0.394] |
| maps_v2_zero_z | +0.236 | [+0.094, +0.378] |
| qmix | -0.064 | [-0.122, -0.019] |
| uncompressed | +0.492 | [+0.300, +0.669] |
| vdn | -0.081 | [-0.144, -0.031] |
| vdn_full | +0.089 | [+0.017, +0.161] |

Paired hierarchical bootstrap + Holm: `F3_eval_all_trained_stats.md`.

## F3: eval-time z probes on maps_q (eval_id)

| Workers receive | SR | 95% CI | n |
|---|---:|---|---:|
| Master z | 0.700 | [0.64, 0.74] | 5 |
| zero z | 0.433 | [0.14, 0.71] | 5 |
| random z | 0.682 | [0.58, 0.76] | 5 |

Significance escalation: `{"best_baseline": "vdn", "triggered": []}`

## G3: generalisation to held-out turn classes (loto)

| fold | maps_q | maps_v2 | qmix | mappo |
|---|---:|---:|---:|---:|
| loto_f0 | 0.750 (n=5) | 0.560 (n=5) | 0.750 (n=5) | 0.820 (n=5) |
| loto_f1 | 0.630 (n=5) | 0.500 (n=5) | 0.790 (n=5) | 0.430 (n=5) |
| loto_f2 | 0.575 (n=5) | 0.475 (n=5) | 0.762 (n=5) | 0.738 (n=5) |
| loto_f3 | 0.713 (n=5) | 0.350 (n=5) | 0.863 (n=5) | 0.700 (n=5) |

