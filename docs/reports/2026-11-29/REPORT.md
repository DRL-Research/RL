# Pipeline 3 auto-report (layout SC, MAPS-v2)

Rules: `PIPELINE3_PREREG.md`. Seeds are the unit; CIs = 95% percentile bootstrap over seeds.

## A: MAPS-v2 screen (val SR, seeds 100-104)

**Decision:** `lr1e-3_sched`

| config | val SR | random z | zero z | z-use (SR − random) | seeds < 0.5 |
|---|---:|---:|---:|---:|---:|
| lr1e-3_std0.2 | 0.433 | 0.371 | 0.389 | +0.062 | 3 |
| lr3e-3_std0.2 | 0.300 | 0.367 | 0.378 | -0.067 | 4 |
| lr1e-3_sched | 0.411 | 0.311 | 0.333 | +0.100 | 4 |
| lr3e-3_sched | 0.411 | 0.436 | 0.378 | -0.024 | 3 |
| diffz_lr1e-3_std0.2 | 0.389 | 0.429 | 0.400 | -0.040 | 4 |
| diffz_lr1e-3_sched | 0.356 | 0.391 | 0.411 | -0.036 | 4 |

## A′: grid-edge extension (val SR, seeds 100-101)

- **central_ppo** -> `lr0.003_ent0.01` (changed): lr0.0001_ent0.01=0.00, lr0.0001_ent0.05=0.00, lr0.0003_ent0.01=0.11, lr0.0003_ent0.05=0.03, lr0.001_ent0.01=0.33, lr0.001_ent0.05=0.08, lr0.003_ent0.01=0.44, lr0.003_ent0.05=0.22
- **mappo** -> `lr0.001_ent0.01` (unchanged): lr0.0001_ent0.01=0.28, lr0.0001_ent0.05=0.72, lr0.0003_ent0.01=0.64, lr0.0003_ent0.05=0.67, lr0.001_ent0.01=0.81, lr0.001_ent0.05=0.56, lr0.003_ent0.01=0.31, lr0.003_ent0.05=0.28
- **ippo** -> `lr0.001_ent0.05` (unchanged): lr0.0001_ent0.01=0.47, lr0.0001_ent0.05=0.28, lr0.0003_ent0.01=0.58, lr0.0003_ent0.05=0.69, lr0.001_ent0.01=0.53, lr0.001_ent0.05=0.75, lr0.003_ent0.01=0.28, lr0.003_ent0.05=0.47
- **uncompressed** -> `lr0.001_ent0.01` (unchanged): lr0.0001_ent0.01=0.03, lr0.0001_ent0.05=0.00, lr0.0003_ent0.01=0.25, lr0.0003_ent0.05=0.17, lr0.001_ent0.01=0.31, lr0.001_ent0.05=0.28, lr0.003_ent0.01=0.14, lr0.003_ent0.05=0.22
- **vdn** -> `lr0.001_eps450` (unchanged): lr0.0001_eps450=0.78, lr0.0001_eps900=0.83, lr0.0005_eps450=0.83, lr0.0005_eps900=0.83, lr0.001_eps450=0.89, lr0.001_eps900=0.78, lr0.003_eps450=0.75, lr0.003_eps900=0.78
- **qmix** -> `lr0.0001_eps900` (unchanged): lr0.0001_eps450=0.69, lr0.0001_eps900=0.81, lr0.0005_eps450=0.67, lr0.0005_eps900=0.72, lr0.001_eps450=0.81, lr0.001_eps900=0.81, lr3e-05_eps450=0.56, lr3e-05_eps900=0.75

## F2: final comparison, held-out eval_id

| method | SR | 95% CI | n |
|---|---:|---|---:|
| vdn | 0.867 | [0.79, 0.94] | 5 |
| qmix | 0.867 | [0.81, 0.91] | 5 |
| mappo | 0.644 | [0.54, 0.76] | 5 |
| ippo | 0.633 | [0.46, 0.79] | 5 |
| maps_v2_random_z | 0.596 | [0.48, 0.67] | 5 |
| maps_v2 | 0.500 | [0.33, 0.64] | 5 |
| maps_v2_zero_z | 0.500 | [0.40, 0.61] | 5 |
| uncompressed | 0.200 | [0.07, 0.37] | 5 |
| central_ppo | 0.178 | [0.12, 0.23] | 5 |

| maps_v2 − other | Δ | 95% CI |
|---|---:|---|
| central_ppo | +0.322 | [+0.156, +0.478] |
| ippo | -0.133 | [-0.356, +0.089] |
| mappo | -0.144 | [-0.333, +0.033] |
| maps_v2_random_z | -0.096 | [-0.280, +0.089] |
| maps_v2_zero_z | +0.000 | [-0.189, +0.178] |
| qmix | -0.367 | [-0.533, -0.211] |
| uncompressed | +0.300 | [+0.078, +0.511] |
| vdn | -0.367 | [-0.544, -0.200] |

Paired hierarchical bootstrap + Holm: `F2_eval_id_trained_stats.md`.

## F2: final comparison, eval_all (72 configs)

| method | SR | 95% CI | n |
|---|---:|---|---:|
| vdn | 0.847 | [0.82, 0.88] | 5 |
| qmix | 0.831 | [0.82, 0.85] | 5 |
| mappo | 0.658 | [0.59, 0.73] | 5 |
| maps_v2_random_z | 0.618 | [0.53, 0.69] | 5 |
| ippo | 0.572 | [0.41, 0.72] | 5 |
| maps_v2_zero_z | 0.531 | [0.40, 0.66] | 5 |
| maps_v2 | 0.494 | [0.38, 0.61] | 5 |
| uncompressed | 0.275 | [0.10, 0.46] | 5 |
| central_ppo | 0.258 | [0.23, 0.29] | 5 |

| maps_v2 − other | Δ | 95% CI |
|---|---:|---|
| central_ppo | +0.236 | [+0.119, +0.353] |
| ippo | -0.078 | [-0.269, +0.122] |
| mappo | -0.164 | [-0.303, -0.031] |
| maps_v2_random_z | -0.123 | [-0.258, +0.021] |
| maps_v2_zero_z | -0.036 | [-0.206, +0.139] |
| qmix | -0.336 | [-0.450, -0.219] |
| uncompressed | +0.219 | [-0.008, +0.428] |
| vdn | -0.353 | [-0.472, -0.239] |

Paired hierarchical bootstrap + Holm: `F2_eval_all_trained_stats.md`.

## F2: eval-time z probes on maps_v2 (eval_id)

| Workers receive | SR | 95% CI | n |
|---|---:|---|---:|
| Master z (trained) | 0.500 | [0.33, 0.64] | 5 |
| zero z | 0.411 | [0.27, 0.53] | 5 |
| random z | 0.400 | [0.26, 0.51] | 5 |
| Master z sampled | 0.487 | [0.31, 0.64] | 5 |
| swapped Master (seed i+1) | 0.344 | [0.18, 0.58] | 5 |

Significance escalation: {"best_baseline": "vdn", "triggered": [], "arms": []}

## G: robustness of maps_v2 (eval_id, 5 reps)

| condition | SR | 95% CI | n |
|---|---:|---|---:|
| clean | 0.500 | [0.33, 0.64] | 5 |
| lat1 | 0.522 | [0.34, 0.67] | 5 |
| lat3 | 0.489 | [0.31, 0.64] | 5 |
| lat5 | 0.511 | [0.32, 0.67] | 5 |
| loss0.1 | 0.498 | [0.34, 0.64] | 5 |
| loss0.5 | 0.502 | [0.34, 0.64] | 5 |
| loss0.9 | 0.502 | [0.32, 0.66] | 5 |
| pos2 | 0.473 | [0.29, 0.63] | 5 |
| pos4 | 0.462 | [0.29, 0.63] | 5 |
| pos8 | 0.456 | [0.29, 0.61] | 5 |
| vel0.5 | 0.491 | [0.32, 0.64] | 5 |
| vel1 | 0.487 | [0.31, 0.63] | 5 |
| vel2 | 0.500 | [0.33, 0.64] | 5 |

## G: generalisation (train on the fold's train split, eval on its held-out configs)

| fold | maps_v2 | qmix | mappo |
|---|---:|---:|---:|
| lobo_f0 | 0.683 (n=5) | 0.850 (n=5) | 0.767 (n=5) |
| lobo_f1 | 0.500 (n=5) | 0.783 (n=5) | 0.667 (n=5) |
| loto_f0 | 0.560 (n=5) | 0.750 (n=5) | 0.820 (n=5) |
| loto_f1 | 0.500 (n=5) | 0.790 (n=5) | 0.430 (n=5) |
| loto_f2 | 0.475 (n=5) | 0.762 (n=5) | 0.738 (n=5) |
| loto_f3 | 0.350 (n=5) | 0.863 (n=5) | 0.700 (n=5) |

## G: embedding size d (eval_id)

| d | SR | 95% CI | n |
|---|---:|---|---:|
| 1 | 0.356 | [0.20, 0.44] | 5 |
| 2 | 0.344 | [0.20, 0.52] | 5 |
| 8 | 0.367 | [0.17, 0.53] | 5 |
| 4 (maps_v2) | 0.500 | [0.36, 0.64] | 5 |

