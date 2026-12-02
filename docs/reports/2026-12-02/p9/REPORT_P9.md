# Pipeline 9 auto-report (own-frame observations + canonical Master; P1 gates + P2 screen)

Rules: `PIPELINE9_PREREG.md`.  Selection data only: train `tune_train`, evaluate `eval_val`. Seed = unit; CIs = 95% percentile bootstrap over seeds (5 seeds).

## Admission gates

| layout | global oracle | own-state est. | G1 | G2 | VDN val | VDN-priv val | priv − VDN | G3 | G4 | pass |
|---|---:|---:|---|---|---|---|---:|---|---|---|
| SCH | 1.000 | 0.722 | True | True | 0.707 [0.68, 0.73] (n=5) | 0.819 [0.80, 0.84] (n=5) | 0.111 | False | True | **False** |
| SC | 1.000 | 0.667 | True | True | 0.833 [0.77, 0.89] (n=5) | 0.822 [0.72, 0.91] (n=5) | -0.011 | False | False | **False** |

Gated layouts (screen order): none: stop rule 1

## P2 screen on SCH (eval_val) (EXPLORATORY: no layout passed the gates; not a pre-registered selection)

| arm | val SR | Master z − zero z | zero z SR | random z SR |
|---|---|---|---|---|
| M1_v3 | 0.752 [0.73, 0.79] (n=5) | 0.096 [0.02, 0.16] (n=5) | 0.656 [0.61, 0.72] (n=5) | 0.667 [0.63, 0.70] (n=5) |
| M2_plain | 0.767 [0.75, 0.79] (n=10) | 0.157 [0.08, 0.24] (n=10) | 0.609 [0.53, 0.68] (n=10) | 0.578 [0.52, 0.64] (n=10) |
| M3_attn_pa | 0.748 [0.68, 0.81] (n=5) | 0.189 [0.05, 0.41] (n=5) | 0.559 [0.35, 0.69] (n=5) | 0.615 [0.56, 0.66] (n=5) |
| M4_disc_pa | 0.719 [0.70, 0.74] (n=5) | 0.015 [-0.01, 0.05] (n=5) | 0.704 [0.67, 0.74] (n=5) | 0.678 [0.60, 0.76] (n=5) |
| M6_mixz | 0.674 [0.66, 0.69] (n=5) | -0.056 [-0.10, -0.02] (n=5) | 0.730 [0.69, 0.77] (n=5) | 0.596 [0.54, 0.66] (n=5) |
| C_zero_z | 0.696 [0.66, 0.74] (n=10) | – | – | – |
| C_randproj | 0.731 [0.71, 0.76] (n=10) | -0.006 [-0.03, 0.02] (n=10) | 0.737 [0.70, 0.77] (n=10) | 0.633 [0.57, 0.69] (n=10) |
| C_shuffled | 0.731 [0.70, 0.76] (n=10) | – | – | – |
| vdn | 0.748 [0.72, 0.78] (n=10) | – | – | – |
| vdn_priv | 0.809 [0.79, 0.83] (n=10) | – | – | – |
| vdn_full | 0.806 [0.76, 0.85] (n=10) | – | – | – |
| commnet | 0.759 [0.71, 0.79] (n=5) | – | – | – |
| tarmac | 0.800 [0.77, 0.83] (n=10) | – | – | – |

Selection (pre-registered rule): qualifying ['M1_v3', 'M2_plain', 'M3_attn_pa']; **selected: M2_plain**

## Sensing radius on SCH (VDN, eval_val) (EXPLORATORY: no layout passed the gates; not a pre-registered selection)

| radius | val SR |
|---|---|
| own state (0 m) | 0.748 [0.72, 0.78] (n=10) |
| 15 m | 0.748 [0.70, 0.80] (n=5) |
| 30 m | 0.767 [0.70, 0.82] (n=5) |
| 60 m | 0.789 [0.71, 0.86] (n=5) |
| ∞ (privileged) | 0.809 [0.79, 0.83] (n=10) |

## Failures / deadline skips

none

