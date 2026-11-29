# Night 2 (2026-11-28 → 29): review summary

Layout SC (72 conflict configs). Seeds are the unit of analysis, 5 seeds per arm.
- "Held-out" = `eval_id` (18 test configs). "eval_all" = all 72 configs.
- **Primary test:** the pre-registered paired hierarchical bootstrap with Holm correction (`F2_*_stats.md`, `F3_*_stats.md`).
- The seed-only bootstrap CIs in the auto-reports ignore scenario variance and are narrower.
- Both pipelines finished at 06:32 with 0 failed jobs. No soft-skips were needed, and the escalation rule did not trigger.

Sources:
- `RL-sb/docs/reports/2026-11-29/REPORT.md` (P3: MAPS-v2, branch `stab-baselines`)
- `RL-mq/docs/reports/2026-11-29/REPORT_P4.md` (P4: MAPS-Q, branch `maps-q`)

## Bottom line

**The goal of surpassing the baselines was not met.**
- The best MAPS variant is **MAPS-Q**: the value-based MAPS with a VDN mixer and the Master trained end-to-end through the TD loss.
  - It reaches **0.70 held-out / 0.77 eval_all**.
  - It ties or beats MAPPO and IPPO: held-out not significant, eval_all ahead in direction.
  - It stays below VDN and QMIX (0.87 / 0.85). Δ ≈ −0.17 held-out, Holm p = 0.30–0.32, so not significant but consistent in direction.
- **The proto-plan z does not help.**
  - The same MAPS-Q architecture trained with z ≡ 0 gets **0.88**, which is VDN-level.
  - At eval, random z ≈ Master z (0.68 vs 0.70).
- **One positive finding.** Workers that get the 4-D Master compression do much better than agents given the full 25-D state: MAPS-Q 0.70 vs VDN-full 0.36 held-out (Holm p = 0.065; eval_all 0.77 vs 0.68). Compression beats raw full-state input, but no global input at all is best on SC.

## 1. MAPS-v2 (PPO path, stability fixes)

The screen (val, seeds 100–104) picked `lr1e-3_sched`: lr 1e-3 with the Master std scheduled 1→0.05.
- All six configs scored 0.30–0.43 on val. The 2-seed 0.70 probe from night 1 did not replicate across 5 seeds.
- Most configs had 3–4 of 5 seeds below 0.5, so instability across seeds remains.

| held-out eval_id | SR | Δ vs maps_v2, Holm p |
|---|---:|---|
| VDN | 0.867 | +0.37, **p = 0.015** |
| QMIX | 0.867 | +0.37, **p = 0.007** |
| MAPPO | 0.644 | +0.14, n.s. |
| IPPO | 0.633 | +0.13, n.s. |
| maps_v2 trained with random z | 0.596 | +0.10, n.s. |
| **maps_v2** | **0.500** | – |
| maps_v2 trained with z = 0 | 0.500 | 0.00, n.s. |
| uncompressed | 0.200 | −0.30, n.s. after Holm |
| central PPO | 0.178 | −0.32 (eval_all p = 0.014) |

- **Eval-time z probes** (held-out):

  | z given at eval | SR |
  |---|---:|
  | Master z | 0.50 |
  | zero z | 0.41 |
  | random z | 0.40 |
  | swapped Master | 0.34 |

  Workers now read z a little, but training with z = 0 performs the same, so z adds no information.
- **Diff-z (DIAL-style channel on PPO)** did not help on the screen: 0.36–0.39, with negative z-use.
- **Robustness:** flat. z latency 1–5 steps and z loss 10–90% leave SR at about 0.50, and position/velocity noise costs at most 0.04. This is consistent with z carrying little information, so it is not evidence of robustness.
- **d-sweep:**

  | d | 1 | 2 | 4 | 8 |
  |---|---:|---:|---:|---:|
  | SR | 0.36 | 0.34 | 0.50 | 0.37 |

  Overlapping CIs, no clear trend.
- **Generalisation (loto, lobo):** maps_v2 is 0.35–0.68 against QMIX 0.75–0.86 and MAPPO 0.43–0.82 on every fold.
- **Grid-edge fairness extension:** only central PPO changed (lr 3e-3, still 0.18 held-out). Every other baseline kept its selected config, so the baselines were not under-tuned.

## 2. MAPS-Q (extension)

The screen (val, seeds 100–104):
- Every MAPS-Q config scored 0.54–0.66 with 0–2 weak seeds, against 0.26 for `mapsv2_clip10`. The value-based path is far more stable.
- Winner: VDN mixer, lr 1e-3, ε-decay 450, z-noise 0.1.
- QMIX-mixer variants without z-noise showed the largest z-use: random z cost 0.24–0.33. Adding z-noise lifted SR slightly and removed that dependence.

| held-out eval_id | SR | Δ vs maps_q, Holm p | eval_all SR |
|---|---:|---|---:|
| maps_q trained with z = 0 | **0.878** | +0.18, p = 0.30 | 0.819 |
| VDN | 0.867 | +0.17, p = 0.32 | 0.847 |
| QMIX | 0.867 | +0.17, p = 0.30 | 0.831 |
| **maps_q** | **0.700** | – | **0.767** |
| MAPPO | 0.644 | −0.06, n.s. | 0.658 |
| IPPO | 0.633 | −0.07, n.s. | 0.572 |
| maps_v2 | 0.500 | −0.20, n.s. (eval_all **p = 0.005**) | 0.494 |
| VDN-full (agents see the 25-D s) | 0.356 | −0.34, p = 0.065 | 0.678 |
| uncompressed | 0.200 | −0.50, **p = 0.001** | 0.275 |
| central PPO | 0.178 | −0.52, **p = 0.001** | 0.258 |

- **Eval-time z probes on maps_q:**

  | z given at eval | SR |
  |---|---:|
  | Master z | 0.70 |
  | random z | 0.68 |
  | zero z | 0.43 (0.14–0.71, seed-dependent) |

  Workers rely on z being *in distribution*, not on its content.
- **Generalisation to held-out turn classes (loto):**

  | fold | maps_q | maps_v2 | QMIX | MAPPO |
  |---|---:|---:|---:|---:|
  | f0 | 0.75 | 0.56 | 0.75 | 0.82 |
  | f1 | 0.63 | 0.50 | 0.79 | 0.43 |
  | f2 | 0.58 | 0.48 | 0.76 | 0.74 |
  | f3 | 0.71 | 0.35 | 0.86 | 0.70 |

  MAPS-Q beats maps_v2 on every fold, ties or beats MAPPO on 3 of 4, and is at or below QMIX on all 4.

## 3. Interpretation for the resubmission

1. **Stability (reviewer concern), resolved for the value-based path.** MAPS-Q has low seed variance (held-out CI 0.64–0.74) and no failed seeds. The PPO-path MAPS-v2 is still seed-unstable.
2. **"Does the Master's proto-plan help?" On SC, no.** This is now well controlled:
   - training with z = 0 in both families;
   - eval-time zero, random and swapped z;
   - a full-state control.

   The honest claim the data support is narrower. A learned low-dimensional summary of s is a much better way to give agents global information than the raw global state (VDN-full; uncompressed and central PPO). But on SC the agents' own 4-D state, plus a good value-decomposition learner, is already enough.
3. **Novelty risk.** MAPS-Q trains the Master through the TD loss, which is DIAL-like. If it becomes the paper's method, the "is it just DIAL/CommNet?" question sharpens.
4. **Possible next step, not run.** SC may not *require* global information: VDN reaches 0.87 with own-state only. A layout where own-state-only agents provably fail would be needed to show any value from z. One example is occluded or delayed perception of the other cars, which is the setting the paper's collaborative-perception framing motivates.

## Caveats
- 5 seeds per arm. The MAPS-Q vs VDN/QMIX gap is consistent in direction but not significant after Holm. The escalation rule (|Δ| ≥ 0.10 with a CI crossing 0) did not trigger on the pre-registered seed-level check.
- Tuning asymmetry: MAPS-Q had a 9-config screen built on VDN/QMIX's own selected hyperparameters. `maps_q_zero_z` reused the winner's config without its own tuning, yet still scored best.
- All selections were made on val only. eval_id was touched only in F2/F3. Final weights only.
