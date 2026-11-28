# Overnight autopilot report — 2026-11-28 10:22

Unattended run; every decision below follows the pre-registered rules in `scripts/nightly/autopilot.py` (R-B, R-C, R-M, R-G). Seeds are the unit; CIs are percentile bootstrap over seeds.

## Decisions

```json
{
  "R-B_top_configs": {
    "configs": [
      "lr3e-4_ent0.01_g0.99_step_min",
      "lr3e-4_ent0.05_g0.99_step_min",
      "lr3e-4_ent0.01_g0.99_return_min",
      "lr3e-4_ent0.05_g0.99_return_min"
    ]
  },
  "R-C_canonical": {
    "cfg": "lr3e-4_ent0.05_g0.99_return_min",
    "budget": 1800,
    "mean_sr": 0.6753472222222222,
    "n": 8,
    "why": "1800 within 0.05 of best 3600"
  },
  "R-M_maps_star": {
    "arm": "return_min__team",
    "mean_sr": 0.6753472222222222,
    "n": 8,
    "args": "--agent-lr 3e-4 --ent-coef 0.05 --gamma 0.99 --gae-lambda 0.95 --master-reward return_min --worker-reward team",
    "budget": 1800,
    "below_reproduction_threshold": false
  }
}
```

## B — stability (top sweep configs × 8 seeds × {1800, 3600})

eval_all, trained z:

| arm | n | SR mean [95% CI over seeds] |
|---|---:|---|
| lr3e-4_ent0.01_g0.99_return_min__ep1800 | 8 | 0.352 [0.083, 0.663] |
| lr3e-4_ent0.01_g0.99_return_min__ep3600 | 8 | 0.273 [0.042, 0.578] |
| lr3e-4_ent0.01_g0.99_step_min__ep1800 | 8 | 0.627 [0.340, 0.870] |
| lr3e-4_ent0.01_g0.99_step_min__ep3600 | 8 | 0.681 [0.372, 0.938] |
| lr3e-4_ent0.05_g0.99_return_min__ep1800 | 8 | 0.675 [0.436, 0.882] |
| lr3e-4_ent0.05_g0.99_return_min__ep3600 | 8 | 0.189 [0.028, 0.439] |
| lr3e-4_ent0.05_g0.99_step_min__ep1800 | 8 | 0.443 [0.182, 0.708] |
| lr3e-4_ent0.05_g0.99_step_min__ep3600 | 8 | 0.613 [0.298, 0.899] |

eval_all, zero z (eval-time channel intervention):

| arm | n | SR mean [95% CI over seeds] |
|---|---:|---|
| lr3e-4_ent0.01_g0.99_return_min__ep1800 | 8 | 0.300 [0.042, 0.625] |
| lr3e-4_ent0.01_g0.99_return_min__ep3600 | 8 | 0.825 [0.575, 1.000] |
| lr3e-4_ent0.01_g0.99_step_min__ep1800 | 8 | 0.512 [0.203, 0.811] |
| lr3e-4_ent0.01_g0.99_step_min__ep3600 | 8 | 0.776 [0.458, 1.000] |
| lr3e-4_ent0.05_g0.99_return_min__ep1800 | 8 | 0.264 [0.000, 0.625] |
| lr3e-4_ent0.05_g0.99_return_min__ep3600 | 8 | 0.297 [0.000, 0.625] |
| lr3e-4_ent0.05_g0.99_step_min__ep1800 | 8 | 0.566 [0.271, 0.844] |
| lr3e-4_ent0.05_g0.99_step_min__ep3600 | 8 | 0.773 [0.465, 1.000] |

eval_all, random z:

| arm | n | SR mean [95% CI over seeds] |
|---|---:|---|
| lr3e-4_ent0.01_g0.99_return_min__ep1800 | 8 | 0.061 [0.022, 0.119] |
| lr3e-4_ent0.01_g0.99_return_min__ep3600 | 8 | 0.364 [0.172, 0.567] |
| lr3e-4_ent0.01_g0.99_step_min__ep1800 | 8 | 0.034 [0.015, 0.063] |
| lr3e-4_ent0.01_g0.99_step_min__ep3600 | 8 | 0.502 [0.311, 0.671] |
| lr3e-4_ent0.05_g0.99_return_min__ep1800 | 8 | 0.027 [0.011, 0.044] |
| lr3e-4_ent0.05_g0.99_return_min__ep3600 | 8 | 0.323 [0.090, 0.567] |
| lr3e-4_ent0.05_g0.99_step_min__ep1800 | 8 | 0.052 [0.021, 0.091] |
| lr3e-4_ent0.05_g0.99_step_min__ep3600 | 8 | 0.594 [0.397, 0.756] |

## C — objective × worker reward (canonical hyper-parameters, 8 seeds)

| arm | n | SR mean [95% CI over seeds] |
|---|---:|---|
| cvar__own | 8 | 0.295 [0.155, 0.453] |
| cvar__team | 8 | 0.253 [0.062, 0.486] |
| mean__own | 8 | 0.194 [0.076, 0.344] |
| mean__team | 8 | 0.332 [0.062, 0.625] |
| return_min__own | 8 | 0.220 [0.168, 0.280] |
| return_min__team | 8 | 0.675 [0.436, 0.882] |
| softmin__own | 8 | 0.321 [0.229, 0.441] |
| softmin__team | 8 | 0.568 [0.335, 0.799] |
| step_min__own | 8 | 0.349 [0.278, 0.425] |
| step_min__team | 8 | 0.443 [0.182, 0.708] |

zero z:

| arm | n | SR mean [95% CI over seeds] |
|---|---:|---|
| cvar__own | 8 | 0.177 [0.111, 0.245] |
| cvar__team | 8 | 0.264 [0.115, 0.493] |
| mean__own | 8 | 0.135 [0.076, 0.191] |
| mean__team | 8 | 0.375 [0.158, 0.627] |
| return_min__own | 8 | 0.186 [0.161, 0.215] |
| return_min__team | 8 | 0.264 [0.000, 0.625] |
| softmin__own | 8 | 0.182 [0.116, 0.248] |
| softmin__team | 8 | 0.351 [0.094, 0.663] |
| step_min__own | 8 | 0.135 [0.075, 0.191] |
| step_min__team | 8 | 0.566 [0.271, 0.844] |

## G — robustness of MAPS\* (eval-time)

| condition | n seeds | SR [95% CI] | collision |
|---|---:|---|---:|
| clean | 8 | 0.675 [0.436, 0.882] | – |
| rob_lat_1 | 8 | 0.667 [0.427, 0.875] | 0.333 |
| rob_lat_2 | 8 | 0.665 [0.425, 0.873] | 0.335 |
| rob_lat_3 | 8 | 0.672 [0.434, 0.878] | 0.328 |
| rob_lat_5 | 8 | 0.668 [0.431, 0.877] | 0.332 |
| rob_loss_0.1 | 8 | 0.673 [0.434, 0.878] | 0.329 |
| rob_loss_0.3 | 8 | 0.671 [0.431, 0.878] | 0.331 |
| rob_loss_0.5 | 8 | 0.670 [0.429, 0.878] | 0.331 |
| rob_loss_0.7 | 8 | 0.668 [0.429, 0.875] | 0.333 |
| rob_loss_0.9 | 8 | 0.669 [0.432, 0.876] | 0.331 |
| rob_pos_1 | 8 | 0.672 [0.433, 0.878] | 0.331 |
| rob_pos_2 | 8 | 0.668 [0.427, 0.877] | 0.335 |
| rob_pos_4 | 8 | 0.666 [0.424, 0.877] | 0.337 |
| rob_pos_8 | 8 | 0.670 [0.433, 0.874] | 0.335 |
| rob_vel_0.5 | 8 | 0.666 [0.425, 0.874] | 0.338 |
| rob_vel_1 | 8 | 0.668 [0.428, 0.876] | 0.335 |
| rob_vel_2 | 8 | 0.678 [0.439, 0.880] | 0.325 |

## D — generalisation (held-out configs)

| split | n seeds | held-out SR | same configs, trained on all | gap |
|---|---:|---|---|---:|
| lobo_f0 | 8 | 0.354 [0.083, 0.615] | 0.698 [0.448, 0.906] | -0.344 |
| lobo_f1 | 8 | 0.500 [0.167, 0.833] | 0.688 [0.438, 0.896] | -0.188 |
| lobo_f2 | 8 | 0.594 [0.344, 0.833] | 0.625 [0.385, 0.844] | -0.031 |
| lobo_f3 | 8 | 0.250 [0.052, 0.500] | 0.656 [0.417, 0.875] | -0.406 |
| lobo_f4 | 8 | 0.448 [0.146, 0.750] | 0.688 [0.458, 0.875] | -0.240 |
| lobo_f5 | 8 | 0.500 [0.167, 0.833] | 0.698 [0.458, 0.896] | -0.198 |
| loro_r0 | 5 | 0.589 [0.189, 0.989] | 0.660 [0.396, 0.889] | -0.071 |
| loro_r1 | 5 | 0.200 [0.000, 0.578] | 0.653 [0.410, 0.868] | -0.453 |
| loro_r2 | 5 | 0.533 [0.156, 0.911] | 0.708 [0.472, 0.903] | -0.175 |
| loro_r3 | 5 | 0.478 [0.133, 0.822] | 0.681 [0.451, 0.875] | -0.203 |
| loto_f0 | 8 | 0.762 [0.492, 0.965] | 0.676 [0.441, 0.875] | +0.086 |
| loto_f1 | 8 | 0.336 [0.078, 0.625] | 0.688 [0.438, 0.898] | -0.352 |
| loto_f2 | 8 | 0.146 [0.021, 0.312] | 0.656 [0.427, 0.854] | -0.510 |
| loto_f3 | 8 | 0.490 [0.146, 0.833] | 0.677 [0.427, 0.896] | -0.187 |

## E — controls

| arm | n | SR mean [95% CI over seeds] |
|---|---:|---|
| master_hides_background | 8 | 0.566 [0.243, 0.868] |
| train_random_z | 8 | 0.498 [0.201, 0.783] |
| train_zero_z | 8 | 0.255 [0.095, 0.488] |

## E — embedding dimension d (MAPS* uses 4)

| arm | n | SR mean [95% CI over seeds] |
|---|---:|---|
| d1 | 8 | 0.622 [0.382, 0.821] |
| d16 | 8 | 0.356 [0.083, 0.615] |
| d2 | 8 | 0.470 [0.205, 0.776] |
| d32 | 8 | 0.231 [0.000, 0.500] |
| d8 | 8 | 0.321 [0.092, 0.538] |

zero z:

| arm | n | SR mean [95% CI over seeds] |
|---|---:|---|
| d1 | 8 | 0.748 [0.594, 0.868] |
| d16 | 8 | 0.255 [0.066, 0.484] |
| d2 | 8 | 0.490 [0.210, 0.788] |
| d32 | 8 | 0.337 [0.095, 0.573] |
| d8 | 8 | 0.300 [0.090, 0.595] |

## H — filler

| arm | n | SR mean [95% CI over seeds] |
|---|---:|---|
| maps_star_ep3600 | 8 | 0.189 [0.028, 0.439] |
| maps_star_seeds8_9 | 2 | 0.264 [0.000, 0.528] |
| maps_star_update1 | 8 | 0.601 [0.314, 0.870] |
| maps_star_update5 | 8 | 0.262 [0.043, 0.542] |


## Shipped checkpoints (WP-S0, Workers now actually loaded)

See `results/S0_shipped_checkpoints/SUMMARY.md` in the night worktree.

## Job status

{'done': 500}

