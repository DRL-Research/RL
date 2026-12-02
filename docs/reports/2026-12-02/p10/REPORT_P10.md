# Pipeline 10: held-out confirmation on SCH (auto-report)

Rules: `PIPELINE10_PREREG.md`. Train `id_train`, evaluate `eval_id` (primary) and `eval_all` (secondary). Seeds 100–119 (H1–H3 arms) / 100–109 (others). Contrasts: hierarchical bootstrap (seeds per arm, scenarios shared); z probes paired. Confirmatory family H1–H3, Holm-adjusted within each of eval_id and eval_all, α = 0.05, Δ > 0 required.

## eval_id (primary: held-out configs)

| arm | seeds | SR [95% CI] |
|---|---:|---|
| vdn_priv | 10 | 0.824 [0.774, 0.875] |
| tarmac | 10 | 0.819 [0.776, 0.861] |
| M2_plain | 20 | 0.792 [0.768, 0.815] |
| vdn_full | 10 | 0.783 [0.723, 0.843] |
| vdn | 10 | 0.770 [0.738, 0.802] |
| C_randproj | 20 | 0.768 [0.751, 0.784] |
| C_zero_z | 20 | 0.763 [0.730, 0.795] |
| C_shuffled | 10 | 0.759 [0.726, 0.792] |

| contrast | Δ | 95% CI | p | p (Holm) | confirmed |
|---|---:|---|---:|---:|---|
| H1 M2_plain - C_zero_z | +0.029 | [-0.039, +0.097] | 0.3894 | 0.7788 | False |
| H3 M2_plain - C_randproj | +0.024 | [-0.033, +0.083] | 0.3983 | 0.7788 | False |
| S1 M2_plain - vdn | +0.021 | [-0.048, +0.089] | 0.5128 | nan | – |
| S2 M2_plain - C_shuffled | +0.032 | [-0.038, +0.110] | 0.3752 | nan | – |
| S3 M2_plain - vdn_priv | -0.032 | [-0.121, +0.049] | 0.4414 | nan | – |
| S4 M2_plain - vdn_full | +0.008 | [-0.097, +0.107] | 0.8652 | nan | – |
| S5 M2_plain - tarmac | -0.027 | [-0.119, +0.049] | 0.5160 | nan | – |
| S6 vdn_priv - vdn | +0.054 | [-0.039, +0.152] | 0.2713 | nan | – |
| H2 M2_plain: Master z - zero z | +0.190 | [+0.078, +0.313] | 0.0022 | 0.0066 | True |
| S7 C_randproj: Master z - zero z | +0.003 | [-0.013, +0.022] | 0.6454 | nan | – |

M2_plain non-inferior to VDN at margin 0.03 (CI lower > −0.03): **False**

## eval_all (primary: all configs, new episodes)

| arm | seeds | SR [95% CI] |
|---|---:|---|
| vdn_priv | 10 | 0.824 [0.788, 0.860] |
| vdn_full | 10 | 0.804 [0.755, 0.853] |
| M2_plain | 20 | 0.802 [0.782, 0.822] |
| tarmac | 10 | 0.779 [0.749, 0.808] |
| vdn | 10 | 0.766 [0.751, 0.780] |
| C_randproj | 20 | 0.755 [0.740, 0.769] |
| C_shuffled | 10 | 0.749 [0.718, 0.779] |
| C_zero_z | 20 | 0.741 [0.713, 0.769] |

| contrast | Δ | 95% CI | p | p (Holm) | confirmed |
|---|---:|---|---:|---:|---|
| H1 M2_plain - C_zero_z | +0.061 | [+0.020, +0.104] | 0.0073 | 0.0146 | True |
| H3 M2_plain - C_randproj | +0.047 | [+0.010, +0.082] | 0.0106 | 0.0146 | True |
| S1 M2_plain - vdn | +0.036 | [-0.004, +0.073] | 0.0671 | nan | – |
| S2 M2_plain - C_shuffled | +0.053 | [+0.007, +0.099] | 0.0234 | nan | – |
| S3 M2_plain - vdn_priv | -0.022 | [-0.072, +0.024] | 0.3455 | nan | – |
| S4 M2_plain - vdn_full | -0.002 | [-0.064, +0.059] | 0.9552 | nan | – |
| S5 M2_plain - tarmac | +0.023 | [-0.022, +0.067] | 0.3066 | nan | – |
| S6 vdn_priv - vdn | +0.058 | [+0.006, +0.114] | 0.0352 | nan | – |
| H2 M2_plain: Master z - zero z | +0.201 | [+0.119, +0.294] | 0.0001 | 0.0003 | True |
| S7 C_randproj: Master z - zero z | +0.004 | [-0.004, +0.014] | 0.3582 | nan | – |

M2_plain non-inferior to VDN at margin 0.03 (CI lower > −0.03): **True**

## Failures / deadline skips

none


---

## Read-out (manual, 2026-12-03)

Added by hand after the run; everything above is the unedited auto-report.

**Verdict under the prereg.** The prereg's rule is "H1 and H2 confirmed on at least one primary split". That holds on eval_all (H1 +0.061, Holm p 0.015; H2 +0.201; H3 +0.047 also confirmed). So the pre-registered sentence applies: *"The Master's learned z is used by the Workers and improves coordination over the same architecture without it"*, and with H3, *"…and over a random projection of the same state"*.

**Caveats that must travel with that sentence:**
- **Not significant on the held-out split.** On eval_id (held-out config × rotation cells, the split reviewers asked for) H1 is +0.029 [−0.039, +0.097], Holm p 0.78, and H3 +0.024. Only H2 (z is used: +0.190 [+0.078, +0.313]) is confirmed there. The point estimates agree in sign; the eval_id test is underpowered (18 cells; CI half-width ≈ 0.068).
- **SCH only, chosen post hoc.** SCH failed gate G3 in P9 (priv − VDN +0.111 < 0.15) and was picked for P10 from P9's exploratory screen.
- **No baseline claim.** M2_plain does not beat VDN-full (eval_all −0.002, eval_id +0.008), VDN-priv (−0.022 / −0.032) or TarMAC (+0.023 / −0.027). Against VDN it is non-inferior at 0.03 on eval_all only (+0.036 [−0.004, +0.073]), not on eval_id.
- **Frozen random Master's z is unused** (S7 ≈ 0 on both splits), as predicted.

**Deviations and bookkeeping.**
- **Episode counts:** each eval ran the manifest as-is, 54 episodes on eval_id (18 cells × 3 h) and 216 on eval_all (72 × 3 h), not the 90 / 360 the prereg text states (× 5 reps). No contrast or arm changed.
- **Mixed HEAD sha:** knowledge commit 041c30e landed in RL-mq while P10 ran. 8 runs record 68d1efd and 102 record 041c30e (both `-dirty` from the uncommitted plan doc). 68d1efd → 041c30e touches only `docs/knowledge/*`, so the code is identical.

**Consequences.**
- **E6** (pre-registered rule 4 in `RL-e6/docs/reports/2026-12-02/e6/E6_PREREG.md`): the eval_id H1 CI half-width ≈ 0.068 > 0.05, so the E6 stage-S family arms get 20 seeds (0–19).
- **Next in RL-mq:** E1 (mechanism: counterfactual z, probes, failure taxonomy) on these P10 checkpoints.
