# Pipeline 8 auto-report (ego Worker own state; P1 gates + P2 screen)

Rules: `PIPELINE8_PREREG.md`.  Selection data only: train `tune_train`, evaluate `eval_val`. Seed = unit; CIs = 95% percentile bootstrap over seeds (3 seeds: wide, descriptive).

## Admission gates

| layout | global oracle | own-state est. | G1 | G2 | VDN val | VDN-priv val | priv − VDN | G3 | G4 | pass |
|---|---:|---:|---|---|---|---|---:|---|---|---|
| SC | 1.000 | 0.667 | True | True | 0.833 [0.72, 0.89] (n=3) | 0.611 [0.39, 0.78] (n=3) | -0.222 | False | False | **False** |
| SCH | 1.000 | 0.722 | True | True | 0.685 [0.65, 0.70] (n=3) | 0.568 [0.52, 0.61] (n=3) | -0.117 | False | True | **False** |

Gated layouts (screen order): none: stop rule 1

## Failures / deadline skips

none

