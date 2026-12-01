# Pipeline 7 auto-report (plan phases P1 gates + P2 screen)

Rules: `PIPELINE7_PREREG.md`. Selection data only: train `tune_train`, evaluate `eval_val`. Seed = unit; CIs = 95% percentile bootstrap over seeds (3 seeds: wide, descriptive).

## Admission gates

| layout | global oracle | own-state est. | G1 | G2 | VDN val | VDN-priv val | priv − VDN | G3 | G4 | pass |
|---|---:|---:|---|---|---|---|---:|---|---|---|
| SCR | 0.986 | 0.775 | True | True | 0.737 [0.72, 0.75] (n=3) | 0.720 [0.69, 0.73] (n=3) | -0.017 | False | True | **False** |
| SC4R | – | – | False | False | 0.698 [0.65, 0.73] (n=3) | 0.653 [0.61, 0.69] (n=3) | -0.045 | False | True | **False** |
| SCR_J20 | – | – | False | False | 0.819 [0.78, 0.87] (n=3) | 0.689 [0.58, 0.77] (n=3) | -0.130 | False | False | **False** |
| SCR_J10 | – | – | False | False | 0.806 [0.79, 0.83] (n=3) | 0.643 [0.58, 0.69] (n=3) | -0.163 | False | False | **False** |

Gated layouts (screen order): none: stop rule 1

## Failures / deadline skips

none

