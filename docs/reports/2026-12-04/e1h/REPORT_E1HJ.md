# E1-hj: every P10 arm on E1-h's jittered episodes (descriptive)

## Setup
- **Rules:** `E1HJ_NOTE.md` (a84df72), committed before any episode ran.
- **Code:** `scripts/analysis/e1hj_arms.py` (cb7210f).
- **Run:** 2026-12-04 04:08–06:26. 50 / 50 jobs ran, one worker.
- **Episodes:** E1-h's 648 jittered episodes per seed, with arrival jitter of ±5 m: 72 eval_all cells × 3 h × 3 jitter draws. None was seen in P10 or E1.
- **Pipeline check:** it reproduces E1-h's M2_plain seed 100 row for row.
- **Labels:**
  - **Descriptive and unadjusted.** Independent seed bootstrap per arm.
  - **SCH was selected post hoc.**

## Results

| arm | seeds | SR P10 eval_all | SR jittered | change (paired by seed) |
|---|---:|---|---|---|
| M2_plain (MAPS-Q) | 20 | 0.802 | 0.767 | **−0.035 [−0.052, −0.020]** |
| C_zero_z | 20 | 0.741 | 0.760 | +0.019 [+0.009, +0.031] |
| C_randproj | 20 | 0.755 | 0.763 | +0.009 [−0.001, +0.019] |
| C_shuffled | 10 | 0.749 | 0.775 | +0.026 [+0.002, +0.049] |
| vdn | 10 | 0.766 | 0.769 | +0.003 [−0.007, +0.015] |
| vdn_full | 10 | 0.804 | 0.791 | −0.012 [−0.036, +0.012] |
| vdn_priv | 10 | 0.824 | 0.800 | −0.024 [−0.047, −0.004] |
| tarmac | 10 | 0.779 | 0.786 | +0.007 [−0.015, +0.033] |

| contrast (M2_plain seeds 100–119) | jittered Δ [95% CI] | P10 eval_all Δ |
|---|---|---|
| M2_plain − C_zero_z | +0.006 [−0.011, +0.028] | +0.061 [+0.031, +0.094] |
| M2_plain − vdn | −0.002 [−0.018, +0.013] | +0.036 [+0.014, +0.057] |
| M2_plain − tarmac | −0.020 [−0.039, +0.000] | +0.023 |
| M2_plain − vdn_full | −0.025 [−0.053, +0.006] | −0.002 |
| M2_plain − vdn_priv | −0.034 [−0.056, −0.012] | −0.022 |

- **Sensitivity on M2_plain seeds 100–109 only:** same pattern.
- **By h:** in `results/E1HJ/tables.md`.

## Reading
**Which pre-stated reading applies.** The jittered set did not move the arms equally. Among the arms that don't receive other cars' state (VDN, TarMAC and the three controls), the change is between −0.003 and +0.026, so these arms are unaffected. M2_plain drops by 0.035, the largest drop of any arm.

The arms that receive the global state also drop: vdn_priv by 0.024 and vdn_full by 0.012. So the pre-stated reading "only M2_plain drops" holds against the no-channel arms, and partly holds against the privileged ones.

**What this means:**
- **MAPS's P10 eval_all advantage is fragile to ±5 m timing perturbations.** On jittered episodes, MAPS-Q is level with VDN and with its own z = 0 control. Its gain over z = 0 falls from +0.061 to +0.006.
- **A likely explanation, not tested:** eval_all consists mostly of the exact training configs. Arms that use global state, which includes MAPS's z, seem to exploit exact training geometries, and that does not survive small perturbations.
  - This fits the null on the held-out eval_id split (+0.029, not significant).
  - It also fits E1-h: z encodes h, but the Workers' response to it is not the predicted yielding one.
- **For the paper:** the P10 claim "z improves coordination" should not be stated without this result. A pre-registered jittered eval belongs in E4 stage F as a third split.
