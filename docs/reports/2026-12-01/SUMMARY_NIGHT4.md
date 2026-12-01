# Night 4 (2026-11-30 → 12-01) summary: hidden-traffic layouts SCH / SC4H

**Bottom line: negative.** The hidden background shift did not let the Master's global view pay off.
- MAPS-Q v3 ties VDN and QMIX on both new layouts.
- Neither control (z ≡ 0, background-blind Master) is worse than MAPS-Q v3.
- At eval, replacing the Master's z with zero changes nothing.
- None of the pre-registered hypotheses H1–H3 or H5 is supported.

Rules: `PIPELINE6_PREREG.md`. Full tables: `REPORT_P6.md`. Holm tests: `SCH_*_stats.md`, `SC4H_*_stats.md`.

## Run
- **Launched:** 23:53. **Finished:** 07:16, before the 07:50 cutoff.
- **Jobs:** 210 training jobs, 0 failures:
  - 120 for the main comparison (stages H + H4);
  - 10 extra seeds (stage E);
  - 80 for the held-out turn-class folds (stage G).
- **Probe evals:** 60.
- **Escalation (pre-registered rule):** fired once, for maps_q3 vs maps_q3_zero_z on SCH eval_id. At 5 seeds, Δ = −0.056 with CI [−0.119, +0.011]. Seeds 5–9 were added for both arms, so these two arms have n = 10 on SCH.
- **Verification:** I recomputed seed means from `results/P6/*/episodes.csv` and they match the report. Eval sizes are 54 episodes per seed on SCH eval_id (18 configs × 3 h) and 60 on SC4H.

## Pre-registered hypotheses

Δ below is maps_q3 minus the other arm. Holm p comes from the paired hierarchical bootstrap.

| # | test | SCH eval_id | SCH eval_all | verdict |
|---|---|---|---|---|
| H1 | maps_q3 > vdn | −0.006, p_Holm = 1.0 | −0.011, p_Holm = 1.0 | **not supported** |
| H1 | maps_q3 > qmix | +0.057, p_Holm = 1.0 | +0.027, p_Holm = 1.0 | **not supported** |
| H2 | maps_q3 > maps_q3_zero_z | +0.017 (n = 10), p_Holm = 1.0 | −0.004, p_Holm = 1.0 | **not supported** |
| H2 | maps_q3 > maps_q3_blind | +0.080, p_Holm = 0.93 | +0.042, p_Holm = 0.80 | **not supported** (right direction; the seed-bootstrap CI excludes 0, but Holm p does not) |
| H3 | Master z > zero z (eval probe) | −0.009 [−0.054, +0.037] | – | **not supported** |
| H3 | Master z > random z | +0.033 [−0.019, +0.094] | – | **not supported** |

**H4 (compression, no direction pre-registered).** maps_q3 beats every arm that sees the global state while acting:
- vdn_full: +0.30 on eval_id, p_Holm = 0.002 (+0.06 on eval_all, n.s.).
- qmix_full: +0.18 (p_Holm = 0.09).
- uncompressed: +0.41.
- central_ppo: +0.44.
- Both uncompressed and central_ppo have p_Holm = 0.001.

But maps_q3 does no better than an own-state VDN. So the advantage over the full-observation arms comes from the Workers acting on a small own-state input, which VDN also has, and not from the Master's z.

**H5 (SC4H replication).**
- **vs VDN / QMIX:** maps_q3 ties them (vs VDN, Δ −0.010 on eval_id and −0.013 on eval_all; p_Holm = 1.0).
- **vs the controls:** both are numerically *better* than maps_q3:
  - zero_z: 0.653 vs 0.567 on eval_id;
  - blind: 0.630.
  - Neither difference survives Holm (p_Holm 0.83 / 1.0), but the seed-bootstrap CIs exclude 0 against maps_q3.
- **Probes:** Master z − zero z = −0.023 [−0.077, +0.027].
- **Verdict:** not supported. If anything, the z channel slightly hurts on SC4H.

## Why: the per-h breakdown (SCH eval_id)

| arm | h = −40 | h = 0 | h = +30 |
|---|---:|---:|---:|
| vdn | 0.89 | 0.83 | 0.52 |
| maps_q3 | 0.84 | 0.79 | 0.59 |
| maps_q3_zero_z | 0.84 | 0.79 | 0.54 |
| maps_q3_blind | 0.74 | 0.69 | 0.56 |
| vdn_full | 0.60 | 0.34 | 0.38 |

The pre-registered signature of the effect was that own-state arms lose on some h and maps_q3 does not. That is not what we see.

1. **Everyone loses on h = +30**, including the arms that see h and including maps_q3. The loss is about the same for every arm, which is a learning problem, not an information problem. The oracle gave h = +30 the most solvable plans (37% of plans succeed), so it is not intrinsically hard.
2. **Learners stay far below even the h-blind bound.** The best arm reaches 0.75, the h-blind oracle bound is 0.87 and the global oracle is 1.00. The policies have not yet exhausted what is achievable without h, so extra information has nothing to unlock.
3. **The Master's z carries no usable h signal at execution.** The probes for maps_q3 show zero z ≈ Master z. The residual, zero-init z with dropout (v3 config A) lets Workers ignore z, and on SCH they do.
4. **Raw global observations hurt optimisation**, as on SC. vdn_full, qmix_full, uncompressed and central_ppo are 0.18–0.44 below maps_q3 on SCH eval_id.

## Secondary: held-out turn classes (G, SCH, 5 seeds, means only, no test)

| fold | maps_q3 | vdn | qmix | vdn_full |
|---|---:|---:|---:|---:|
| loto_f0 | 0.790 | 0.723 | 0.727 | 0.400 |
| loto_f1 | 0.733 | 0.727 | 0.647 | 0.480 |
| loto_f2 | 0.600 | 0.546 | 0.600 | 0.433 |
| loto_f3 | 0.600 | 0.658 | 0.558 | 0.429 |

- maps_q3 is highest on 3 of 4 folds; the mean over folds is 0.681 vs 0.664 for vdn.
- This is a small, not-tested edge, and it is exploratory only.

## What this means for the paper
- **A clean negative for the current design.** A hidden traffic variable that the global state reveals does not, by itself, make MAPS-Q's Master useful. With the present Worker training, z is ignored.
- **What can still be claimed:**
  - The compact plan + own-state Workers architecture beats every global-observation baseline. This is robust across SC, SCH and SC4H.
  - It matches the best own-state value-decomposition baselines.
- **What can't be claimed:** that the Master's global view adds performance. Three nights of controls (zero z, random z, blind Master) say it does not on these layouts.
- **If we want one more attempt** at the Master claim, the evidence points to the bottleneck being Worker learning on h = +30, not missing information. A test would need either:
  1. a z that Workers cannot ignore (no residual / dropout, e.g. the P5 C2 configs, which were weaker on SC); or
  2. a scenario where own-state learners already reach the h-blind ceiling, so the remaining gap is purely informational.
  - Neither is planned yet. This is a decision for the author.
