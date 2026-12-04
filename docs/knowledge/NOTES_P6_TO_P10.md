# MAPS z-coordination: notes on the later nights (2026-12-01 onward: P6 → P10 prereg)

Read-only extraction. Paths are relative to `/Users/gil/PycharmProjects/RL-mq/`. Abbreviations for sources:
- PLAN = `docs/EXPERIMENT_PLAN_Z_COORDINATION.md`
- D1 = `docs/reports/2026-12-01/`, D2 = `docs/reports/2026-12-02/`, D3 = `docs/reports/2026-12-03/`
- R = `results/`

SR = success rate (all controlled cars arrive, no crash). "(inferred)" marks my own reading rather than a statement in the source. Unless noted, CIs are 95% percentile bootstrap over seeds (the seed is the unit).

---

## 0. Timeline at a glance

| when (log time) | what | outcome | source |
|---|---|---|---|
| 11-30 23:53 → 12-01 07:16 | **P6 / night 4**: SCH and SC4H hidden-background layouts, 12 arms × 5 seeds, plus escalation and LOTO | negative: H1–H3 and H5 not supported | D1/SUMMARY_NIGHT4.md, R/P6/pipeline.log |
| 12-01 (day) | **Plan** written: claims C0–C5, gates G1–G4, phases P0–P7 | – | PLAN |
| 12-01 (day) | **P0** build and SCR jitter oracle (40-ep CV): gap 0.211 | fails G1 = 0.25; G1 amended to 0.20 | D1/p0/*, D2/PIPELINE7_PREREG.md |
| 12-01 17:53 → 18:47 | **P7** gate night (SCR, SC4R, SCR_J20, SCR_J10) | stop rule 1: no layout passes G3 | D2/REPORT_P7.md, R/P7 |
| 12-01 evening | **P7 diagnosis**: usable information is about +0.05–0.08, not 0.21 | – | D2/diag/DIAGNOSIS_P7.md |
| 12-01 evening | **Coarse-scenario design**: discrete hidden variables, plus ego (rotation-invariant) Worker obs | ego SC/SCH oracle gaps 0.333 / 0.278 | D2/coarse/SCENARIO_DESIGN.md |
| 12-01 23:03 → 23:29 | **P8** gates with `--own-obs ego` (SC, SCH) | stop rule 1: privileged arm *worse* (−0.22 / −0.12) | D3/REPORT_P8.md, R/P8 |
| 12-02 00:30 | **P8 diagnosis**: eval_val is a rotation-transfer test, and the privileged block is in world axes | fix: `egof` + `--master-canon` | D3/DIAGNOSIS_P8.md |
| 12-02 00:20 → 04:46 | **P9**: gates fail (SCH G3 +0.111 < 0.15); exploratory screen on SCH; M2_plain selected; extended to 10 seeds | exploratory positive z result | D2/p9/*, R/P9 |
| 12-02 08:30 | **P10 prereg**: held-out confirmation (eval_id, eval_all) of M2_plain vs C_zero_z / probe / C_randproj | scheduled 22:00; not run yet | D2/p10/PIPELINE10_PREREG.md |

Git (read-only): commits afaab6f (night 4 reports) → 1cc19fa (plan) → 13cf0d1 (P0 code) → 1ad9106 (P0 40-ep oracle, gap 0.211) → 016d0ff (G1 amended to 0.20) → 0d9a046 (P7 stop rule 1) → b5cc79e (P7 diagnosis) → f589374 (coarse design, ego obs, P8 prereg) → d321ac3 (P8 gates fail) → 549f8b6 (egof + master-canon) → aeb9bba (P9 gates fail; exploratory option) → 55d0304 / abd7251 / d7f8f81 (P9 reports, 10-seed extensions) → 4690cb7 (P10 prereg).

---

## 1. Per pipeline / phase

### 1.1 P6: night 4, hidden-traffic layouts SCH / SC4H (11-30 → 12-01)

**Goal.** Night 3 (P5) found that MAPS-Q v3 tied VDN/QMIX on SC (0.867 each), with zero z as good as Master z. P6 keeps SC's configs and adds one hidden per-episode variable that only the global state reveals, so the Master's view could matter. No MAPS change. (D1/PIPELINE6_PREREG.md)

**Design.** (D1/PIPELINE6_PREREG.md)
- **SCH = SC + a background-car shift.** Both background cars are shifted h ∈ {−40, 0, +30} m along their lanes. Training samples h uniformly. At eval, rep r plays h = H[r]: eval_id = 18 configs × 3, eval_all = 72 × 3. SC4H is the same on SC4 (4 controlled + 2 background).
- **Observations.** Controlled cars see only their own absolute 4-D [x, y, vx, vy], which is identical across h at t = 0. h is visible only in the global state.
- **Arms (12), all with SC hyper-parameters, no re-tuning.**
  - Own-state: vdn, qmix, mappo, ippo.
  - Global at execution: vdn_full, qmix_full, uncompressed, central_ppo.
  - MAPS-Q v3: maps_q3 (residual zero-init z, z dropout 0.3, warm-up 0.3, Master lr 1e-4) and maps_q3_mixz.
  - Controls: maps_q3_zero_z (trained with z ≡ 0) and maps_q3_blind (`--hide-background`).
- **Budget and seeds.** 3600 episodes per arm, seeds 0–4.
- **Escalation.** Once only: seeds 5–9 if the CI crosses 0 with |Δ| ≥ 0.05.
- **Stage G.** LOTO folds f0–f3 for maps_q3, vdn, qmix and vdn_full.
- **Hypotheses.**
  - H1: maps_q3 > vdn and > qmix.
  - H2: maps_q3 > zero_z and > blind.
  - H3: eval probes, Master z > zero z and > random z.
  - H4: compression, no direction pre-registered.
  - H5: replication of H1–H3 on SC4H.
- **Primary test.** Paired hierarchical bootstrap + Holm (`compare.py`).

**Pre-run oracle** (D1/HIDDEN_ORACLE.md): open-loop delay search, 512 plans, over all 72 SC configs.
- Global oracle 0.991 (1.00 on the eval_id configs).
- h-blind bound 0.870, so the gap is about 0.12.
- 28 of 72 configs have no plan robust to all h.
- Fraction of plans that succeed per h: −40 → 0.29, 0 → 0.10, +30 → 0.37.
- Background *speed* was rejected as the hidden variable: one plan covers all speeds in 89% of configs.

**Run.** 210 training jobs, 0 failures (R/P6/pipeline.log: 210 "ok rc=0"); 60 probe evals.

**Escalation.** Triggered once, maps_q3 vs maps_q3_zero_z on SCH eval_id: Δ = −0.0556, CI [−0.119, +0.011] at 5 seeds (R/P6/decisions.json). Seeds 5–9 were added for both arms.

**Key numbers, SCH eval_id** (D1/REPORT_P6.md; D1/SCH_eval_id_trained_stats.md):

| arm | SR [95% CI] | n |
|---|---|---:|
| vdn | 0.748 [0.71, 0.78] | 5 |
| maps_q3 | 0.743 [0.705, 0.780] | 10 |
| maps_q3_zero_z | 0.726 [0.662, 0.790] | 10 |
| mappo | 0.711 | 5 |
| qmix | 0.685 | 5 |
| maps_q3_blind | 0.663 | 5 |
| maps_q3_mixz | 0.659 | 5 |
| qmix_full | 0.563 | 5 |
| ippo | 0.448 | 5 |
| vdn_full | 0.441 | 5 |
| uncompressed | 0.333 | 5 |
| central_ppo | 0.300 | 5 |

**Hypothesis outcomes.** Δ is maps_q3 minus the other arm; Holm p from SUMMARY_NIGHT4.md and the stats files.

| test | SCH eval_id | SCH eval_all | verdict |
|---|---|---|---|
| H1 vs vdn | −0.006, p_Holm 1.0 | −0.011, p_Holm 1.0 | not supported |
| H1 vs qmix | +0.057, p_Holm 1.0 | +0.027, p_Holm 1.0 | not supported |
| H2 vs zero_z | +0.017 (n = 10), seed CI [−0.043, +0.080]; p_Holm 1.0 | −0.004 | not supported |
| H2 vs blind | +0.080, seed CI [+0.026, +0.143]; p_Holm 0.93 | +0.042, p_Holm 0.80 | not supported (right direction; seed CI excludes 0, Holm does not) |

**H3 probes, SCH eval_id** (D1/REPORT_P6.md, SUMMARY_NIGHT4.md):
- maps_q3: Master z 0.743, zero z 0.752, random z 0.709.
- Master − zero = −0.009 [−0.054, +0.037].
- Master − random = +0.033 [−0.019, +0.094].
- **Not supported.**

**H4.** maps_q3 beats every global-at-execution arm on SCH eval_id:
- vdn_full +0.302 (p_Holm 0.0018);
- qmix_full +0.180 (p_Holm 0.0896);
- uncompressed +0.409 and central_ppo +0.443 (p_Holm 0.0011 each).

maps_q3 does no better than own-state VDN, so the edge comes from the small own-state Worker input, not from z (SUMMARY_NIGHT4.md).

**H5, SC4H eval_id:**
- Every arm: maps_q3 0.567, maps_q3_zero_z 0.653, maps_q3_blind 0.630, vdn 0.577, qmix 0.550.
- Seed CIs: zero_z − maps_q3 = +0.087 [+0.027, +0.140] and blind − maps_q3 = +0.063 [+0.020, +0.107]. Both CIs exclude 0, but p_Holm is 0.83 and 1.0.
- Probe: Master − zero = −0.023 [−0.077, +0.027].
- **Not supported.** The z channel slightly hurts here. (D1/REPORT_P6.md; SC4H stats; SUMMARY_NIGHT4.md)

**Per-h breakdown, SCH eval_id** (h = −40 / 0 / +30):

| arm | h = −40 | h = 0 | h = +30 |
|---|---:|---:|---:|
| vdn | 0.889 | 0.833 | 0.522 |
| maps_q3 | 0.844 | 0.794 | 0.589 |
| maps_q3_zero_z | 0.844 | 0.794 | 0.539 |

- Every arm loses on h = +30, including the arms that see h.
- That is a learning problem: the oracle gives h = +30 the most solvable plans.
- Learners (best 0.75) sit below the h-blind bound (0.87).

(D1/REPORT_P6.md; SUMMARY_NIGHT4.md)

**LOTO (secondary, means only).** maps_q3 vs vdn on folds f0–f3: 0.790 / 0.733 / 0.600 / 0.600 vs 0.723 / 0.727 / 0.546 / 0.658. Fold means 0.681 vs 0.664; exploratory only. (D1/REPORT_P6.md)

**Conclusions** (SUMMARY_NIGHT4.md):
1. A clean negative for the v3 design: z is ignored.
2. Robust and claimable: compact plan + own-state Workers beats every global-observation baseline (SC, SCH, SC4H), and matches VDN/QMIX.
3. The suggested next steps were a z that cannot be ignored, or a scenario where own-state learners already reach the blind ceiling.

### 1.2 Plan written (12-01): `EXPERIMENT_PLAN_Z_COORDINATION.md`

**Claims** (PLAN §1):

| claim | statement | supports the paper if |
|---|---|---|
| C0 | negative control: SC is memorisable, no gain predicted | (already observed) |
| C1 | z is necessary | MAPS vs zero_z / blind; ΔSR > 0, Holm p < 0.05 on ≥ 2 gated scenarios |
| C2 | z is used causally | interventions (zero / shuffled / counterfactual z) and linear probes |
| C3 | compression helps | MAPS ≥ best raw-global arm, non-inferiority margin 0.03 |
| C4 | MAPS beats decentralised coordination | vs VDN/QMIX/MAPPO, local sensing, CommNet, TarMAC |
| C5 | the benefit scales | dose–response: MAPS − own-state gap grows with the oracle gap; N = 3 → 4 → 6 transfer |

**Gates** (PLAN §2.1), computed without MAPS:

| gate | rule |
|---|---|
| G1 | global oracle − own-state bound ≥ 0.25 (later amended to 0.20) |
| G2 | global oracle ≥ 0.90 |
| G3 | privileged VDN − own-state VDN ≥ 0.15 on eval_val, 3 seeds; the only learned gate |
| G4 | own-state VDN ≤ 0.80 |

**Scenario families:**
- F1 SCR: stochastic arrivals (primary).
- F2 SCI: hidden intentions.
- F3 SCO: occlusion / sensing radius.
- F4 CH2/CH3: chains of intersections.
- F5: density sweep on F1.

**MAPS variants M0–M9; controls** zero_z, blind, randproj, shuffled_z.

**Selection rule** (§3): the highest eval_val SR among variants whose probe "Master z − zero z" > 0.

**Phases:**

| phase | content |
|---|---|
| P0 | build |
| P1 | gates |
| P2 | make z usable (screen) |
| P3 | equal tuning, 12 configs × 2 seeds per method |
| P4 | main comparison, 5 seeds, held-out splits |
| P5 | dose–response and scale |
| P6 | mechanism (C2 analyses) |
| P7 | chain topology, only if P4 confirms C1 |

The plan's phase numbers P1–P7 differ from the pipeline numbers (P6–P10).

**Stop rules** (§7):
- Stop rule 1: P1 admits no scenario → stop and report.
- Stop rule 2: P2 finds no variant that uses z → "z is not exploitable".
- Scenarios added after P1 are labelled post hoc.

**Outcome table** (§8): what the paper can say for each combination of C1–C4.

### 1.3 P0: oracle work on SCR (12-01)

Tool: `scripts/jitter_oracle.py`. Every car's spawn is shifted independently per episode. Open-loop delays {0, 2, 4, 7, 11, 16} give 216 plans. The oracle is cross-validated: plans are fit on half the episodes and scored on the other half. Rotation-0, 18 configs.

| run | jitter (m) | eps/config | global | config-only | own-state est. | gap (global − own) | source |
|---|---|---:|---:|---:|---:|---:|---|
| **canonical** | [−40, +30] | 40 | **0.986** | 0.776 | 0.775 | **0.211** | D1/p0/jitter_oracle_SCR.json (= _e40cv.json) |
| W1 | [−40, +30] | 10 | 0.994 | 0.700 | 0.694 | 0.300 | D1/p0/sweep/jitter_oracle_SCR_W1.json |
| W2 | [0, +40] | 10 | 0.978 | 0.744 | 0.744 | 0.233 | …_W2.json |
| W3 | [−20, +40] | 10 | 0.994 | 0.767 | 0.733 | 0.261 | …_W3.json |
| e5 (non-CV, 512 plans) | [−40, +30] | 5 | 1.000 | 0.911 | 0.967 | 0.033 | D1/p0/jitter_oracle_SCR_e5.json |

Notes:
- Deadlines T ∈ {20, 22, 25, 30, 35} change nothing: every successful plan finishes by step 26 (sweep JSONs; PIPELINE7_PREREG.md).
- The 10-episode estimates are noisy and biased upward (PIPELINE7_PREREG.md).
- The e5 run without CV gives an implausibly small gap (inferred: a small-sample, non-CV artefact).
- **Key reading:** own shift adds nothing over the config (0.775 vs 0.776). All the value lies in the *other* cars' shifts (PIPELINE7_PREREG.md).
- **Per-config spread** (D1/p0/SCR_e40cv.log): global 1.00 on 16 of 18 configs; configs 13 RRR and 17 SSS have global 0.90 / 0.85 and own-state 0.50.

**Gate consequence.** 0.211 < 0.25, so G1 fails and stop rule 1 would have fired before training.

**Amendment** (PI decision, after the oracle, before training; disclosed in D2/PIPELINE7_PREREG.md and commit 016d0ff):
- G1 lowered from 0.25 to 0.20.
- Rationale: G1 is a lenient pre-check on an upper estimate; G3 is the binding gate.
- G2, G3, G4, the selection rule and the stop rules are unchanged.

### 1.4 P7: gate night P1 + P2 screen (12-01 17:53–18:47)

**Design** (D2/PIPELINE7_PREREG.md):
- Candidate layouts in priority order:

  | layout | cars | jitter |
  |---|---|---|
  | SCR | 3 + 2 | [−40, +30] |
  | SC4R | 4 + 2 | [−40, +30] |
  | SCR_J20 | 3 + 2 | [−20, +20] |
  | SCR_J10 | 3 + 2 | [−10, +10] |

- Seeds 0–2, 3600 episodes, tune_train → eval_val only.
- SC hyper-parameters: VDN lr 1e-3, ε-decay 450; MAPS-Q workers = P5 W_VDN.
- **VDN-priv** = VDN with `--sense-radius inf` (every other car's relative state).
- **Stage S screen** (if gated):
  - MAPS variants: M1_v3, M2_plain, M3_attn_pa, M4_disc_pa (K = 8), M6_mixz.
  - Controls: C_zero_z, C_randproj, C_shuffled.
  - References: vdn, vdn_priv, vdn_full, commnet, tarmac (message size 4).
- **Selection rule (P2):**
  - a candidate qualifies if its "Master z − zero z" seed mean is ≥ 0.02 and its CI lower bound is > 0;
  - the highest eval_val SR wins;
  - stop rule 2 if none qualify.
- **Stage K:** sensing radius 15 / 30 / 60 m (descriptive).
- At most two gated layouts are screened.

**Gate results** (D2/REPORT_P7.md; R/P7/decisions.json):

| layout | oracle global / own | G1 | G2 | VDN val (n=3) | VDN-priv val | priv − VDN [CI] | G3 | G4 | pass |
|---|---|---|---|---|---|---|---|---|---|
| SCR | 0.986 / 0.775 | T | T | 0.737 [0.72, 0.75] | 0.720 [0.69, 0.73] | −0.017 [−0.043, +0.007] | F | T | **F** |
| SC4R | – | F (no oracle) | F | 0.698 | 0.653 | −0.045 [−0.097, +0.007] | F | T | F |
| SCR_J20 | – | F | F | 0.819 | 0.689 | −0.130 [−0.233, −0.037] | F | F | F |
| SCR_J10 | – | F | F | 0.806 | 0.643 | −0.163 [−0.222, −0.111] | F | F | F |

**Stop rule 1 fired** (R/P7/pipeline.log 18:47:42: "gated layouts: NONE → stop rule; S skipped"). 24 jobs, 0 failures.

### 1.5 P7 diagnosis (D2/diag/DIAGNOSIS_P7.md, 12-01 evening)

**Question:** is the learner failing to use the information, or is the information hard for *any* decentralised policy?

**1. Training curves** (success per 450-episode block, 3 seeds):

| layout | arm | first block | second block | last block |
|---|---|---:|---:|---:|
| SCR | VDN | 0.58 | 0.74 | 0.80 |
| SCR | VDN-priv | 0.53 | 0.70 | 0.73 |
| SCR_J10 | VDN | 0.53 | 0.71 | 0.77 |
| SCR_J10 | VDN-priv | 0.46 | 0.65 | 0.78 |

Both arms plateau by about episode 900, so a bigger budget is unlikely to open a 0.15 gap.

**2. Supervised check with perfect labels** (D2/diag/diag_priv_supervised.json): a shared per-car MLP maps the step-0 observation to a delay class, trained on the oracle success table.

| input | dim | train | held-out |
|---|---:|---:|---:|
| own | 4 | 0.759 | 0.758 |
| own + id | 7 | 0.778 | 0.748 |
| nearest-first nbr (= VDN-priv) | 24 | 0.953 | 0.805 |
| slot / global (= vdn_full) | 32 | 0.965 | 0.808 |
| config + true shifts | 26 | 0.986 | 0.824 |

- Every privileged input fits its training set but generalises poorly. Perfect information adds only about **+0.05–0.07** held out.
- More data helps about +0.02 per doubling (learning curve at 90 / 180 / 360 episodes, e.g. true shifts 0.743 / 0.798 / 0.818).
- Plan success is a rough function of the shifts. A plan that solves one episode solves one 10–20 m away (L1) 77% of the time, one 40–80 m away 55%; a random plan succeeds 27% of the time.

**3. Closed-loop FCFS rule** (D2/diag/diag_fcfs.json; params on episodes 0–3, scored on 648 episodes):

| rule | success |
|---|---:|
| FCFS with full information, all cars | **0.858** |
| FCFS, controlled cars only | 0.778 |
| FCFS without the rear guard | 0.296 |

The usable gain is about **+0.08**, and it comes almost entirely from the **background** cars.

**Diagnosis:**
- Own-state VDN (0.737 val) is already near the own-state ceiling (0.775).
- The oracle gap of 0.21 is mostly *unlearnable precision*: open-loop timing over continuous shifts.
- G3 ≥ 0.15 could not pass on SCR with any learner we have, nor with any z (same information ceiling).
- Extra inputs *hurt* RL on J10/J20 (−0.13 to −0.16), though they are harmless when supervised. The cost is ε-exploration with a larger Q-input.

**Recommendations:**
- Gate on *usable* information (cheap rule: privileged rule − own-state rule ≥ 0.2).
- Make the hidden variable coarse and consequential: background presence, hidden routes (F2), discrete early/late.

### 1.6 Coarse-scenario design (D2/coarse/SCENARIO_DESIGN.md, 12-01)

**Tools:**
- Discrete `arrival_jitter` mode.
- `scripts/coarse_oracle.py`: exhaustive search; delays {0, 3, 6, 10, 15} give 125 plans; own-state table optimised exactly.
- `scripts/ego_oracle.py`: a shared table (distance [, turn] → delay), coordinate ascent; a lower bound on the own-state optimum.
- `--own-obs ego`: own block = [r, v_radial, v_tangential, speed].

**Results:**

| design | global | best own-state | config-only | gap | hedgeable | source |
|---|---:|---:|---:|---:|---:|---|
| A: every car early/late {−40, +30} (32 combos), absolute obs | 0.990 | 0.950 | 0.932 | 0.040 | 61% | coarse/coarse_A_all2.json |
| B: background {−40, 0, +30} independently (9 combos), absolute obs | 0.988 | 0.889 | 0.889 | 0.099 | 67% | coarse/coarse_B_bg3.json |
| A, B with deadline T = 14–24 | – | – | – | ≤ 0.105 | – | SCENARIO_DESIGN.md |
| SC, absolute obs | 1.000 | 1.000 | 1.000 | 0 | – | SCENARIO_DESIGN.md |
| **SC, ego obs** | **1.000** | **0.667** (0.556 without own turn) | 1.000 | **0.333** | – | coarse/jitter_oracle_SC.json |
| **SCH, ego obs** | **1.000** | **0.722** (0.630 without turn) | 0.889 | **0.278** | – | coarse/jitter_oracle_SCH.json |

**Why only ego works:**
- An absolute start position fingerprints the config, so VDN memorises per-config conventions.
- Timing noise is cheap to hedge (minimum speed 5 m/s, wide spacing).
- With rotation-invariant obs, configs and rotations with the same distances look alike to a Worker. Who yields depends on the *other* agents. This is coordination, not perception.

**Disclosures:**
- The ego obs is a design choice applied to every method.
- The 0.87 absolute-obs result stays in the paper.
- The own-state numbers are lower bounds from rotation-0 search.

### 1.7 P8: gates with ego Workers (12-01 23:03–23:29)

**Design** (D3/PIPELINE8_PREREG.md): pipeline 7 with `P7_VARIANT=ego`.
- Candidates SC (primary), then SCH.
- `--own-obs ego` on every arm.
- Gates, arms, seeds 0–2 and rules unchanged; G1 = 0.20.
- Oracle inputs fixed in advance: SC 1.000 / 0.667 (gap 0.333), SCH 1.000 / 0.722 (gap 0.278). Both pass G1/G2.

**Gate results** (D3/REPORT_P8.md; R/P8/decisions.json):

| layout | VDN val (n=3) | VDN-priv val | priv − VDN [CI] | G3 | G4 | pass |
|---|---|---|---|---|---|---|
| SC | 0.833 [0.72, 0.89] | 0.611 [0.39, 0.78] | −0.222 [−0.444, −0.037] | F | F (0.833 > 0.80) | F |
| SCH | 0.685 [0.65, 0.70] | 0.568 [0.52, 0.61] | −0.117 [−0.167, −0.068] | F | T | F |

**Stop rule 1** (R/P8/pipeline.log 23:29:06). 12 jobs, 0 failures.

Inferred observations:
- Ego-obs VDN on SC (0.833 val) far exceeds the ego own-state open-loop "bound" of 0.667. That bound is a lower bound on the own-state optimum from rotation-0 open-loop tables, and a closed-loop policy can do better, so oracle gaps overstate the learnable gap.
- The same holds on SCH in P9: VDN at 10 seeds scores 0.748 against a bound of 0.722.

### 1.8 P8 diagnosis (D3/DIAGNOSIS_P8.md, 12-02 00:30)

1. **No learning deficit.** Training success, first → last block:

   | layout | VDN | VDN-priv |
   |---|---|---|
   | SC | 0.53 → 0.82 | 0.46 → 0.81 |
   | SCH | 0.56 → 0.73 | 0.52 → 0.74 |

2. **eval_val is a rotation-transfer test.** All 18 eval_val configs share base config and turn combo with a tune_train config, and **0 of 18** share its rotation.
3. **Only the privileged block changes under rotation.** The ego own state is rotation-invariant; the privileged [dx, dy, dvx, dvy] is in world axes (up to 4.0 normalised units of difference). The Master's 25-D global state has the same flaw. That may partly explain the earlier "z ignored" findings (P5/P6).
4. **The P8 "gains" therefore measure rotation generalisation,** not information value.
5. **Simulator asymmetry.**
   - Step-0 states are exact 90° rotations, and r0/r2 (and r1/r3) stay identical.
   - Even vs odd rotations diverge 2–10 steps in.
   - The outcome flips (crash vs no crash) in 5 of 18 checked (config, plan) pairs.
   - This is irreducible noise for rotation-invariant policies; disclosed, not fixed.

**Fix:**
- `--own-obs egof`: the other-car and global blocks are rotated by −θ_i into each car's frame.
- `--master-canon`: the Master's global state is rotated so that car 0 starts on +x.
- Both are unit-tested for invariance (`tests/test_ego_obs.py`).

### 1.9 P9: own-frame obs + canonical Master (12-02 00:20–04:46)

**Design** (D2/p9/PIPELINE9_PREREG.md):
- `egof` on every arm; `--master-canon` on the MAPS-Q arms.
- Seeds 0–4.
- Candidates SCH first, then SC; screen on one gated layout.
- Gates, oracles, arms, probes and selection rule as in P7.
- Launched unattended under the standing approval.

**Gates** (D2/p9/REPORT_P9_seeds0-4.md; R/P9/decisions.json, 01:01:47):

| layout | VDN val (n=5) | VDN-priv val | priv − VDN [CI] | G3 | G4 | pass |
|---|---|---|---|---|---|---|
| SCH | 0.707 [0.68, 0.73] | 0.819 [0.80, 0.84] | **+0.111 [+0.078, +0.148]** | F (< 0.15) | T | F |
| SC | 0.833 [0.77, 0.89] | 0.822 [0.72, 0.91] | −0.011 [−0.122, +0.100] | F | F | F |

**Stop rule 1 held. The gates were not changed.**
- The fix flipped SCH from −0.12 (P8) to +0.111.

**Addendum 1 (01:05).** An exploratory screen was run on SCH (`P7_EXPLORE=SCH`). Everything from it is labelled exploratory; its z-probe "selection" is not a pre-registered P2 selection.

**Exploratory screen, seeds 0–4** (D2/p9/REPORT_P9_seeds0-4.md; R/P9/decisions.json P2 block):

| arm | val SR | Master z − zero z [CI] | zero-z SR | random-z SR |
|---|---|---|---|---|
| M1_v3 | 0.752 [0.73, 0.79] | +0.096 [0.02, 0.16] | 0.656 | 0.667 |
| **M2_plain** | **0.781 [0.75, 0.82]** | **+0.185 [0.07, 0.30]** | 0.596 | 0.633 |
| M3_attn_pa | 0.748 [0.68, 0.81] | +0.189 [0.05, 0.41] | 0.559 | 0.615 |
| M4_disc_pa | 0.719 | +0.015 [−0.01, 0.05] | 0.704 | 0.678 |
| M6_mixz | 0.674 | −0.056 [−0.10, −0.02] | 0.730 | 0.596 |
| C_zero_z | 0.715 [0.64, 0.79] | – | – | – |
| C_randproj | 0.722 | −0.019 [−0.07, 0.03] | 0.741 | 0.581 |
| C_shuffled | 0.719 | – | – | – |
| vdn | 0.707 | – | – | – |
| vdn_priv | 0.819 | – | – | – |
| vdn_full | 0.830 [0.76, 0.89] | – | – | – |
| commnet | 0.759 | – | – | – |
| tarmac | 0.819 | – | – | – |

- Qualifying: M1_v3, M2_plain, M3_attn_pa. **Selected: M2_plain** (log 02:49:21).
- At 5 seeds, M2_plain − C_zero_z = +0.067 [−0.011, +0.144], an interval that includes 0 (PIPELINE9_PREREG.md, Addendum 2).
- **Sensing radius, seeds 0–4** (VDN): own 0.707 → 15 m 0.748 → 30 m 0.767 → 60 m 0.789 → ∞ 0.819. Monotone (REPORT_P9_seeds0-4.md).

**Addendum 2 (03:22).** Declared before any seed 5–9 ran:
- Seeds 5–9 for M2_plain, C_zero_z, C_shuffled, C_randproj and VDN, plus probes.
- Primary contrast: M2_plain − C_zero_z (10 seeds, unpaired seed bootstrap).

**Addendum 3 (04:15).** VDN seeds 5–9 averaged 0.789 vs 0.707 for seeds 0–4, so vdn_priv, vdn_full and tarmac were extended to 10 seeds. The G3 decision stands.

Total: 130 jobs ok (R/P9/pipeline.log), 0 failures.

**Final, 10 seeds** (D2/p9/REPORT_P9.md, SUMMARY_P9.md):

| arm | n | val SR |
|---|---:|---|
| vdn_priv | 10 | 0.809 [0.79, 0.83] |
| vdn_full | 10 | 0.806 [0.76, 0.85] |
| tarmac | 10 | 0.800 [0.77, 0.83] |
| **M2_plain** | 10 | **0.767 [0.75, 0.79]** |
| commnet | 5 | 0.759 |
| vdn | 10 | 0.748 [0.72, 0.78] |
| C_shuffled | 10 | 0.731 [0.70, 0.76] |
| C_randproj | 10 | 0.731 [0.71, 0.76] |
| C_zero_z | 10 | 0.696 [0.66, 0.74] |

**Key contrasts, 10 v 10** (SUMMARY_P9.md):

| contrast | Δ [95% CI] |
|---|---|
| M2_plain probe: Master z − zero z | **+0.157 [+0.083, +0.239]** (zero z 0.609, random z 0.578) |
| M2_plain − C_zero_z | **+0.070 [+0.024, +0.117]** (seeds 5–9 alone: +0.074 [+0.030, +0.115]) |
| M2_plain − C_randproj | +0.035 [+0.002, +0.070] |
| M2_plain − C_shuffled | +0.035 [−0.004, +0.074] |
| M2_plain − VDN | +0.019 [−0.017, +0.057] |
| M2_plain − vdn_priv | −0.043 [−0.072, −0.011] |
| vdn_priv − VDN (G3 quantity, descriptive) | +0.061 [+0.024, +0.100] |
| C_randproj probe | −0.006 [−0.03, +0.02] |

**Conclusions** (SUMMARY_P9.md):
- **Supported (exploratory):** z is used and carries episode-specific information.
- **Not supported:** MAPS beats simpler baselines. It is level with VDN, below vdn_priv, and roughly level with TarMAC and vdn_full.
- z recovers about a third of the +0.06 global-information value. Most of that offsets the cost of the MAPS architecture without z (C_zero_z is 0.05 below VDN).
- The global-information effect shrank from +0.11 (5 seeds) to +0.06 (10 seeds).

### 1.10 P10: pre-registration (D2/p10/PIPELINE10_PREREG.md, 12-02 08:30). Ran 12-02 20:50 → 12-03 01:10; results in "P10 results" at the end

**Goal.** Confirm P9 on data that played no part in any selection, with fresh seeds. Any confirmed result is reported as "confirmed on a scenario chosen after the gate failed".

**Data:**
- **Train:** id_train, 54 SCH configs, 3600 episodes (contains the 36 tune_train configs).
- **Primary eval 1: eval_id.** 18 configs × 5 reps = 90 episodes; held-out config × rotation cells, whose base config and turn combo appear in training at other rotations.
- **Primary eval 2: eval_all.** 72 configs × 5 reps = 360 episodes, mostly seen configs.
- **Untouched:** lobo, loto, loro, eval_val.

**Arms (P9 flags; no SCH tuning, P3 skipped and disclosed):**

| arm | seeds |
|---|---|
| M2_plain, C_zero_z, C_randproj | 100–119 (20) |
| C_shuffled, vdn, vdn_priv, vdn_full, tarmac | 100–109 (10) |

Probes (zero z, random z) on M2_plain and C_randproj, both evals, every seed.

**Power** (hierarchical bootstrap; the P9 H1 CI under it is [−0.017, +0.154]):

| split | 10 seeds | 20 seeds |
|---|---|---|
| eval_id | ~0.4 | ~0.45 (scenario variance dominates) |
| eval_all | ~0.6 | ~0.8 |

**Confirmatory family.** Holm within each split, α = 0.05, two-sided hierarchical-bootstrap p, B = 10 000. Probes resample seeds and scenarios jointly.

| id | contrast | P9 value | prediction |
|---|---|---:|---|
| H1 | M2_plain − C_zero_z | +0.070 | > 0 |
| H2 | M2_plain probe, Master − zero | +0.157 | > 0 |
| H3 | M2_plain − C_randproj | +0.035 | > 0 (weakest) |

**Secondary (predictions stated):**

| id | contrast | prediction |
|---|---|---|
| S1 | M2_plain − VDN | ≈ 0; non-inferiority at margin 0.03 reported; superiority not predicted |
| S2 | M2_plain − C_shuffled | > 0, small |
| S3 | M2_plain − vdn_priv | < 0 |
| S4 | M2_plain − vdn_full | ≤ 0 |
| S5 | M2_plain − TarMAC | ≤ 0 |
| S6 | vdn_priv − VDN | ≈ +0.06 |
| S7 | C_randproj probe | ≈ 0 |

**Decision rules:**

| outcome | what the paper says |
|---|---|
| H1 + H2 confirmed on ≥ 1 split | "learned z is used and improves over the same architecture without it" (SCH only, post hoc). With H3: "…and over a random projection" |
| H2 only | a mechanism result ("used at test time"), not a performance claim |
| neither | P9 was a selection effect; report the null |

- No "MAPS beats VDN / TarMAC / full" claim unless S1 shows superiority with CI > 0.
- Fewer than 15 seeds on a family arm (deadline skips) means reported but not confirmed.
- No re-runs, no extra seeds and no change of contrasts after the results are seen.
- Size: 110 training jobs + 160 probe evals, about 5–5.5 h.
- Outputs: `results/P10/analysis.json`, `docs/reports/2026-12-02/p10/REPORT_P10.md`.

---

## 2. The causal story (why each step followed)

1. **P5 → P6.** On SC, z added nothing (MAPS-Q v3 = VDN = 0.867; zero z = Master z). Hypothesis: SC is memorisable from absolute own state, so no information is missing. → Add a hidden variable only the global state reveals: SCH, a background shift, oracle gap about 0.12. (PIPELINE6_PREREG.md)
2. **P6 negative.**
   - What happened: every learner stays below the h-blind bound (0.75 vs 0.87); every arm fails on h = +30; Master z ≈ zero z.
   - Lessons: information was not the binding constraint, and the v3 residual / dropout z is ignorable. (SUMMARY_NIGHT4.md)
   - → Write a formal plan: gates that require a big information gap (G1 0.25) and *learnability* (G3: a privileged learner must beat own-state by 0.15), plus non-ignorable z variants (M2_plain, M3, M4) and stronger controls (randproj, shuffled). (PLAN §0)
3. **P0.** Stochastic arrivals (SCR) give an oracle gap of 0.211, short of 0.25. → G1 amended to 0.20 and disclosed; G3 kept as the binding gate. (PIPELINE7_PREREG.md)
4. **P7.** Privileged VDN does *not* beat VDN on any SCR variant (−0.017 to −0.163) → stop rule 1. (REPORT_P7.md)
5. **P7 diagnosis.**
   - The oracle gap is mostly *unlearnable precision*: open-loop timing over continuous shifts. Usable value is +0.05 (supervised with perfect labels) to +0.08 (FCFS with full information).
   - Own-state VDN is already near the own-state ceiling.
   - → Gate on usable information; make the hidden variable coarse. (DIAGNOSIS_P7.md)
6. **Coarse design.**
   - Discrete hidden timings under absolute obs still give small gaps (0.04 / 0.10), because absolute position fingerprints the config and hedging is cheap.
   - The real lever: **rotation-invariant (ego) Worker observations**, so a Worker cannot tell which approach it is on and must learn who yields from the *others*. Gap 0.333 on SC, 0.278 on SCH. (SCENARIO_DESIGN.md)
7. **P8.** Under ego obs, privileged VDN was *worse* (−0.22 SC, −0.12 SCH) → stop rule 1. (REPORT_P8.md)
8. **P8 diagnosis.**
   - eval_val holds only unseen rotations, and the privileged / global blocks were in world axes, so the extra inputs failed to transfer across rotation. The Master had the same flaw.
   - Side finding: the simulator is not rotation-symmetric (even vs odd rotations).
   - → own-frame blocks (`egof`) and a canonical Master (`--master-canon`). (DIAGNOSIS_P8.md)
9. **P9.**
   - The fix worked: SCH privileged − own = +0.111. That is still below G3 (0.15) → stop rule 1, and the gates are unchanged.
   - Exploratory screen on SCH: M2_plain (plain concatenated z, canonical Master) uses z (probe +0.157) and beats C_zero_z by +0.070 and C_randproj by +0.035 at 10 seeds.
   - It does not beat VDN, and it is below vdn_priv.
   - Seed variance: VDN seeds 5–9 were much stronger, so the information value shrank to +0.06. (SUMMARY_P9.md)
10. **P10.** Pre-registered held-out confirmation (eval_id + eval_all, fresh seeds 100–119) of H1 / H2 / H3, explicitly labelled post hoc. (PIPELINE10_PREREG.md)

---

## 3. Oracle table per layout

| layout / obs | global oracle | own-state bound | config-only | gap (global − own) | type | source |
|---|---:|---:|---:|---:|---|---|
| SCH (abs obs), all 72 configs | 0.991 | 0.870 (h-blind) | – | ~0.12 | open-loop 512 plans, best single plan per config over h | D1/HIDDEN_ORACLE.md |
| SCH (abs), eval_id configs | 1.00 | 0.87 | – | 0.13 | same | D1/HIDDEN_ORACLE.md |
| SC4H | not computed (8⁴ plans too slow) | – | – | – | – | D1/HIDDEN_ORACLE.md |
| SCR [−40, 30], 40 eps CV (canonical) | 0.986 | 0.775 | 0.776 | 0.211 | open-loop 216 plans, CV; own = tertile bins of own shift | D1/p0/jitter_oracle_SCR.json |
| SCR [−40, 30], 10 eps CV | 0.994 | 0.694 | 0.700 | 0.300 | same, noisy | D1/p0/sweep/…_W1.json |
| SCR [0, 40], 10 eps | 0.978 | 0.744 | 0.744 | 0.233 | – | …_W2.json |
| SCR [−20, 40], 10 eps | 0.994 | 0.733 | 0.767 | 0.261 | – | …_W3.json |
| SCR, 5 eps, non-CV, 512 plans | 1.000 | 0.967 | 0.911 | 0.033 | – | D1/p0/jitter_oracle_SCR_e5.json |
| SC4R, SCR_J20, SCR_J10 | none | – | – | – | – | REPORT_P7.md |
| Coarse A: all cars ±{−40, +30}, abs | 0.990 | 0.950 | 0.932 | 0.040 | exhaustive, 125 plans | D2/coarse/coarse_A_all2.json |
| Coarse B: background {−40, 0, +30}, abs | 0.988 | 0.889 | 0.889 | 0.099 | exhaustive | D2/coarse/coarse_B_bg3.json |
| SC, abs obs | 1.000 | 1.000 | 1.000 | 0 | – | SCENARIO_DESIGN.md |
| **SC, ego obs** | 1.000 | 0.667 (0.556 distance only) | 1.000 | **0.333** | ego table, coordinate ascent | D2/coarse/jitter_oracle_SC.json |
| **SCH, ego obs** | 1.000 | 0.722 (0.630 distance only) | 0.889 | **0.278** | same | D2/coarse/jitter_oracle_SCH.json |

**Usable-information checks (SCR):**
- Supervised with perfect labels: own 0.758 → nbr 0.805 / slot 0.808 / true shifts 0.824 held out (+0.05–0.07).
- FCFS rule: all cars 0.858 vs controlled only 0.778 (+0.08). (D2/diag/*.json)

**Learned gaps (G3 quantity, eval_val):**

| night | layout | priv − VDN |
|---|---|---|
| P7 | SCR | −0.017 |
| P7 | SC4R | −0.045 |
| P7 | SCR_J20 | −0.130 |
| P7 | SCR_J10 | −0.163 |
| P8 | SC (ego) | −0.222 |
| P8 | SCH (ego) | −0.117 |
| P9 | SCH (egof) | +0.111 at 5 seeds; +0.061 [+0.024, +0.100] at 10 |
| P9 | SC (egof) | −0.011 |

**What the oracles can and cannot show:**
- **The global oracle is open-loop.** It is the best of a finite set of delay-then-go plans, chosen with full knowledge of the hidden variables. It is a lower bound on what full information enables (a closed loop could do more). Each episode picks among hundreds of plans, so success may hinge on precise continuous values a learner cannot extract (SCR: train 0.95–0.99 vs held-out 0.80–0.82 in the supervised check).
- **The own-state estimate is also a lower bound** on the decentralised optimum (open-loop, tertile bins or ego tables, coordinate ascent, rotation-0 only). So "global − own" is an **upper estimate** of the information gap (stated in every jitter_oracle JSON note). Learned closed-loop own-state policies can exceed it (inferred): ego VDN 0.833 on SC vs bound 0.667; VDN 0.748 on SCH vs 0.722.
- **Two lower bounds are being subtracted**, so the gap is neither an upper nor a lower bound on the learnable gap (inferred). That is why the plan made G3 (a learned privileged gap) the binding gate, and why the P7 diagnosis proposed a usable-information gate (privileged rule − own rule).
- **The oracles ignore rotation transfer and simulator asymmetry.** They are rotation-0 only, while eval_val tests unseen rotations (DIAGNOSIS_P8.md).
- **The CV estimate matters.** Non-CV / few-episode oracle runs swing a lot (0.033 → 0.30 on the same SCR layout).

---

## 4. Current best evidence for and against the paper's claim

**For (all exploratory; SCH chosen after the gate failed; eval_val only)**, from D2/p9/SUMMARY_P9.md and REPORT_P9.md:
- **The probe shows z is used.** Zeroing z in M2_plain costs **0.157 [+0.083, +0.239]** (10 seeds). The frozen random Master shows no probe effect (−0.006).
- **The ablation shows training with z helps.** M2_plain − C_zero_z = **+0.070 [+0.024, +0.117]**, replicated on independent seeds 5–9 (+0.074 [+0.030, +0.115]).
- **Learned beats random.** M2_plain − C_randproj = +0.035 [+0.002, +0.070]. M2_plain − C_shuffled = +0.035 [−0.004, +0.074], so a z unrelated to the episode is no substitute.
- **Several non-ignorable variants qualify.** In the 5-seed screen, three MAPS variants pass the probe rule: M2 +0.185, M3 +0.189, M1 +0.096 (R/P9/decisions.json).
- **Compact z beats raw global input under absolute obs.** maps_q3 beats raw-global arms by 0.18–0.44 on SCH eval_id (night 4). But under egof, vdn_full (0.806) ≥ M2_plain (0.767), so this advantage depends on the obs frame (inferred).

**Against:**
- **No performance advantage over simple baselines anywhere.**
  - Night 4: maps_q3 ≈ vdn (−0.006 / −0.011, p_Holm 1.0).
  - P9: M2_plain − VDN = +0.019 [−0.017, +0.057].
  - P9: M2_plain is below vdn_priv (−0.043 [−0.072, −0.011]) and nominally below TarMAC (0.800) and vdn_full (0.806).
- **v3 MAPS-Q ignores z.**
  - SCH probe −0.009; SC4H probe −0.023.
  - On SC4H, zero_z and blind are numerically better (+0.087 / +0.063; seed CI excludes 0, Holm n.s.).
- **No admissible scenario under the pre-registered gates.** P7, P8 and P9 all hit stop rule 1. The best learned privileged gain is +0.111 at 5 seeds, +0.061 at 10, against the 0.15 required.
- **Most of z's gain offsets an architectural cost.** C_zero_z is 0.05 below VDN, so z mainly repairs the MAPS architecture's own cost (SUMMARY_P9.md).
- **The value of global information is small on every layout tested.** SCR is about +0.05–0.08 usable; SCH (egof) about +0.06.
- **Nothing is held out yet.** Every positive number is selection data (eval_val). P10 is the first held-out test.

**Net (inferred).** The defensible claim is mechanism-level: z is used and helps relative to the same architecture without it, on SCH with rotation-invariant Workers, pending P10. "MAPS outperforms VDN / TarMAC / global-state baselines" is not supported. "The benefit scales" (C5) is untested.

---

## 5. Methodological lessons

1. **Gates before MAPS.** These are the plan's gates G1–G4. They stopped three nights (P7, P8, P9) before any confirmatory MAPS test and prevented "scenario shopping". Their cost: the only positive result is now labelled post hoc.
2. **Amendments are disclosed, never silent.**
   - G1 0.25 → 0.20 was made after the SCR oracle and before training, disclosed with rationale (PIPELINE7_PREREG.md; commit 016d0ff).
   - G3 was *not* changed after P9's +0.111 (PIPELINE9_PREREG.md, Addendum 1).
   - The exploratory screen and seed extensions were declared in timestamped addenda before the jobs ran.
3. **Open-loop oracles overstate usable information.** Gate on learnable / usable gaps: a supervised check with perfect labels, or a simple privileged rule vs an own-state rule (DIAGNOSIS_P7.md).
4. **Extra inputs can hurt RL.** A larger Q-input with ε-exploration cost −0.13 to −0.16 on SCR_J10/J20, while the same inputs are harmless when supervised (DIAGNOSIS_P7.md).
5. **The observation frame matters as much as the information.**
   - Absolute coordinates let own-state Workers memorise configs (SC VDN 0.87).
   - World-axis relative blocks break under rotation transfer (P8).
   - An own-frame / canonical encoding is required for the privileged arm and for the Master (DIAGNOSIS_P8.md). This may also explain the earlier "z ignored" findings (stated as possible there).
6. **Know what the split tests.** eval_val = unseen rotations of training configs; eval_id (P10) = held-out config × rotation cells. Check split semantics before reading a gate (DIAGNOSIS_P8.md; PIPELINE10_PREREG.md).
7. **Simulator asymmetry.** Even vs odd 90° rotations diverge 2–10 steps in; the outcome flips in 5 of 18 pairs. This is irreducible noise for rotation-invariant policies. Disclose it (DIAGNOSIS_P8.md).
8. **Seed variance is large.**
   - VDN seeds 0–4 averaged 0.707, seeds 5–9 0.789, which shrank the information value from +0.111 to +0.061 (PIPELINE9_PREREG.md, Addendum 3; SUMMARY_P9.md).
   - The P6 escalation flipped maps_q3 − zero_z from −0.056 (5 seeds) to +0.017 (10 seeds).
   - Extend reference arms when the main arms are extended.
9. **The seed bootstrap and the hierarchical bootstrap disagree.**
   - Seed CIs excluding 0 (P6 H2 blind +0.080; SC4H zero_z) did not survive the hierarchical bootstrap with Holm.
   - P9 H1 +0.070 has a seed-bootstrap CI of [+0.024, +0.117] but a hierarchical CI of [−0.017, +0.154].
   - Power on 18 eval_id scenarios is about 0.4–0.45 even with 20 seeds (scenario variance dominates), so eval_all was added as a co-primary split (PIPELINE10_PREREG.md).
10. **The right control.** A same-architecture model trained without z (C_zero_z) is the valid C1 control. Zeroing z at eval for a model trained with z only shows dependence (PLAN §0.4). randproj separates "z carries information" from "the Master learned a plan".
11. **The selection rule rewards z use, not raw SR.** This avoids selecting a variant that ignores z (PLAN §3; PIPELINE7_PREREG.md).
12. **Unattended-run discipline.** Held-out splits were never touched unattended; deadlines; failures listed (all 0 in P6–P9 logs).

---

## 6. Open items

**P10 (scheduled 22:00 on 12-02; do not touch).** It tests H1 (M2_plain > C_zero_z), H2 (probe > 0) and H3 (M2_plain > C_randproj) on eval_id and eval_all, Holm within each split. The decision rules are in §1.10. Expected weak spot: eval_id power is about 0.45 (inferred from the prereg power table).

**Plan phases not done** (PLAN §7; PIPELINE10_PREREG.md notes P3 was skipped):
- **Plan P3, equal tuning per method.** Never done; every method still uses SC-selected hyper-parameters. Disclosed as a limitation in P10.
- **Plan P4, main comparison.** P10 is a narrow version: SCH only, 8 arms. No local-sensing VDN-r / MAPPO-r at held-out, no MAPPO / QMIX / central_ppo under egof, no VDN-attn arm, no blind control under egof.
- **Plan P5, dose–response and scale (C5).** No density sweep, no gap-vs-benefit slope, no N = 3 → 4 → 6 zero-shot transfer, no z-size sweep (M8) or z-period sweep (M7).
- **Plan P6, mechanism (C2).** Only zero / random z probes exist. Not done: counterfactual z, linear probes on z, swapped per-agent z, I(z; action), figures.
- **Plan P7, chain topology (CH2/CH3, M9 hierarchy depth).** Not built; conditional on P4 confirming C1.
- **M5, grounded-z auxiliary loss.** Not implemented or run.
- **Classical baselines:** FCFS / AIM-style reservation, fixed-time traffic light, priority-to-right + IDM. Not run as learner-comparable arms; only the diagnostic FCFS rule on SCR oracle episodes (0.858).
- **Scenario families F2 (SCI hidden intentions) and F3 (SCO occlusion with radius sweep).** F2 not built. F3 exists only as the descriptive VDN sensing-radius sweep on SCH, 5 seeds.
- **A scenario with a larger usable gap that passes G3 ≥ 0.15.** Still missing (SUMMARY_P9.md §4.2).
- **SC4H under egof / canonical Master; SC4R oracle.** Not done.
- **SC under egof.** Fails G4 (VDN 0.833 > 0.80), so it is not usable as a gated scenario.

---

## 7. Glossary

### Layouts
| name | definition | source |
|---|---|---|
| SC | 3-car conflict pool (`3_cars_conflict`): 18 base configs × 4 rotations = 72 configs, fixed spawns; 3 controlled + background | PIPELINE6_PREREG.md; git 9e94d86 |
| SC4 / SC6 | N-car conflict layouts (4 / 6 controlled) | git 3ce5f86 |
| SCH | SC + hidden background shift h ∈ {−40, 0, +30} m on both background cars (10 m spawn rule); h uniform in training, one rep per h at eval | PIPELINE6_PREREG.md |
| SC4H | SCH applied to SC4 (4 controlled + 2 background); no oracle | PIPELINE6_PREREG.md |
| SCR | SC with every car independently shifted along its lane per episode, uniform [−40, +30] m (stochastic arrivals, plan family F1) | PIPELINE7_PREREG.md |
| SC4R | SC4 with the same jitter [−40, +30] | PIPELINE7_PREREG.md |
| SCR_J20 / SCR_J10 | SCR with jitter [−20, +20] / [−10, +10] m | PIPELINE7_PREREG.md |
| Coarse A / B | discrete jitter: A = every car {−40, +30} (32 combos); B = background {−40, 0, +30} independently (9 combos). Oracle only | SCENARIO_DESIGN.md |
| SCI, SCO, CH2/CH3 | plan families F2 (hidden routes), F3 (occlusion), F4 (chains); not built / run | PLAN §2.2 |

### Arms
| arm | definition | source |
|---|---|---|
| maps_q3 / M1_v3 | MAPS-Q v3 (P5 winner): VDN mixer, residual zero-init z, z dropout 0.3, z warm-up 0.3, Master lr 1e-4 | PIPELINE6/7_PREREG |
| maps_q3_mixz / M6_mixz | QMIX Workers, per-agent z, z-conditioned mixer (P5 runner-up) | same |
| maps_q3_zero_z | maps_q3 trained and run with z ≡ 0 | PIPELINE6_PREREG |
| maps_q3_blind | Master with `--hide-background` (cannot see h) | PIPELINE6_PREREG |
| M2_plain | MAPS-Q, z plainly concatenated (no residual / dropout / warm-up), Master lr 1e-4; P10 adds "VDN mixer, z-noise 0.1" | PIPELINE7_PREREG; PIPELINE10_PREREG |
| M3_attn_pa | M2 + attention Master over slots emitting per-agent z_i | PIPELINE7_PREREG |
| M4_disc_pa | M3 with discrete plan tokens, K = 8, straight-through Gumbel | PIPELINE7_PREREG |
| C_zero_z | M2 trained and run with z ≡ 0 (the main C1 control) | PIPELINE7_PREREG |
| C_randproj | M2 with a frozen random Master: z = a fixed random function of s | PIPELINE7_PREREG |
| C_shuffled | M2 fed z computed from another episode's state (train and act) | PIPELINE7_PREREG |
| vdn | own-state VDN (lr 1e-3, ε-decay 450) | PIPELINE7_PREREG |
| vdn_priv | VDN + every other car's relative state (`--sense-radius inf`); own frame under egof | PIPELINE7_PREREG; P9 |
| vdn_full | VDN with own state ++ raw global state | PIPELINE7_PREREG |
| qmix, mappo, ippo | own-state baselines (P2 selections) | PIPELINE6_PREREG |
| qmix_full, uncompressed, central_ppo | global-state-at-execution baselines | PIPELINE6_PREREG |
| commnet, tarmac | learned peer-to-peer communication, message size 4 = z size | PIPELINE7_PREREG |
| M5 grounded z, M7 z-period, M8 z-size / IB, M9 hierarchy depth, VDN-attn, VDN-r / MAPPO-r, AIM / FCFS / traffic light | plan-only | PLAN §3–4 |

### Flags
| flag | meaning | source |
|---|---|---|
| `--own-obs ego` | own block = [r, v_radial, v_tangential, speed] (rotation-invariant); other blocks stay in world axes | SCENARIO_DESIGN.md; DIAGNOSIS_P8.md |
| `--own-obs egof` | ego own block, plus every other-car (`nbr:*`) and `full` global block rotated by −θ_i into car i's frame | PIPELINE9_PREREG.md |
| `--master-canon` | the Master reads the global state rotated by −k·90°, k from controlled car 0's first-step position, fixed per episode; used when acting and on replayed states (MAPS arms only) | PIPELINE9_PREREG.md |
| `--sense-radius r` | VDN Workers see other cars within r m (15 / 30 / 60; inf = privileged) | PIPELINE7_PREREG.md |
| `--hide-background` | the Master cannot see the background cars (blind control) | PIPELINE6_PREREG.md |
| `--z-residual --z-dropout 0.3 --z-warmup-frac 0.3` | v3 options making z ignorable | PLAN §3 |
| `--per-agent-z`, `--mixer-z`, `--z-period`, `--embedding-size`, `--z-ib` | MAPS-Q v3 options | PLAN §3 |

### Splits
| split | meaning | source |
|---|---|---|
| tune_train | 36 configs used to train during selection / screens | PIPELINE10_PREREG.md |
| eval_val | 18 selection configs. Each shares base config and turn combo with a tune_train config but **never its rotation**, so it is a rotation-transfer test | DIAGNOSIS_P8.md |
| id_train | 54 configs (⊃ tune_train) for final training | PIPELINE10_PREREG.md |
| eval_id | 18 held-out config × rotation cells (absent from id_train, tune_train and eval_val; base config and turn combo seen at other rotations). P6: 18 × 3 h; P10: 18 × 5 reps = 90 episodes | PIPELINE6 / 10_PREREG |
| eval_all | all 72 configs (mostly seen). P6: 72 × 3; P10: 72 × 5 = 360 episodes | same |
| lobo / loto / loro | leave-one-base-config / turn-class / rotation-out folds (loto_f0..f3 used in P6 stage G); untouched in P10 | PIPELINE6_PREREG; PIPELINE10_PREREG (lobo / loro expansion inferred) |

### Gates and rules
| item | meaning | source |
|---|---|---|
| G1 | oracle gap ≥ 0.25, amended to 0.20 | PLAN; PIPELINE7_PREREG |
| G2 | global oracle ≥ 0.90 | PLAN |
| G3 | priv VDN − VDN ≥ 0.15 on eval_val | PLAN |
| G4 | VDN ≤ 0.80 on eval_val | PLAN |
| Stop rule 1 | no layout passes all gates → no screen | PIPELINE7_PREREG |
| Stop rule 2 | no MAPS variant with probe ≥ 0.02 and CI lower bound > 0 | PIPELINE7_PREREG |
| Escalation | add seeds 5–9 when the CI crosses 0 with \|Δ\| ≥ 0.05 | PLAN §6; PIPELINE6_PREREG |

---

## Addendum 2026-12-02 (day): E0 and the E2/E3 screen

### E0: why C_zero_z < VDN (code audit; `docs/reports/2026-12-02/e23/E0_ZERO_Z_AUDIT.md`)
- **Method:** a read-only audit of `src/baseline/qmix.py` plus an equivalence test (`scripts/analysis/zero_z_equiv_check.py`). The test copies VDN weights into the real columns of maps_q with z = 0, uses the same replay and RNG, and runs 300 TD steps.
- **Result:** loss difference 0.0, parameter difference 0.0. The extra z columns never change, the Master gets no gradient, and z-noise is never added to an overridden z.
- **Only real difference:** the Q-net init. The first layer is Linear(8, 128) instead of (4, 128), so it gets a different random draw and a 1/√2 smaller init scale.
- **P9 gap:** 0.748 vs 0.696 is Welch p 0.081 and permutation p 0.092. Seeds 0–4 give VDN 0.707 vs zero-z 0.715; the whole gap comes from seeds 5–9. Training curves overlap (arrival 78.1% vs 78.3%).
- **Consequence:** VDN and C_zero_z form one no-channel class. Pooled, 20 seeds, val SR 0.722.

### E2/E3 screen (`docs/reports/2026-12-02/e23/E23_REPORT.md`; `results/E23`)
- **Arms:** E2_cmd (attention Master, per-car 2-code discrete z = learned 1-bit command); E3_copa_k4 (attention Master, per-car z held 4 steps); M3 extended to 10 seeds.
- **Val SR:** E3 0.776, M3 0.774, M2 0.767, E2 0.731, no channel 0.722.
- **Probes:** all channels are used (+0.07 to +0.16).
- **Versus no channel:** M2 +0.044 [0.010, 0.081]. E2 +0.009 (n.s.).
- **Versus M2:** M2 − E2 +0.035 [−0.006, 0.078]; M2 ≈ E3 ≈ M3.
- **Conclusion:** broadcast continuous proto-plan ≈ COPA-style addressed strategies > direct commands ≈ no channel. All are below vdn_priv (0.809) and TarMAC (0.800). Exploratory, eval_val.


---

## E6 build and gate launch (2026-12-02 evening)

Source: E6 prereg (`RL-e6/docs/reports/2026-12-02/e6/E6_PREREG.md`) and this session.

**What was built**
- **Worktree.** E6 lives in its own git worktree, `RL-e6` (branch `e6-intention`), so the code P10 runs from in RL-mq stays frozen. Scripts insert their own repo at `sys.path[0]`, so each worktree imports its own `src/` and `highwayenv/` (checked).
- **Background cars could not turn.** They were kinematic `Vehicle`s, which drive straight and ignore `route`.
  - **First attempt:** `ControlledVehicle`. That put them under highway-env `RegulatedRoad` priority rules, so they started yielding. Rejected.
  - **Used:** `highwayenv/route_vehicle.py` `RouteVehicle`, a `Vehicle` with lane-following steering and zero acceleration. With straight-only routes, SCI is bit-identical to SC.
- **The intention code goes in the Master slot's id field,** which was always 0 before: right 1/3, straight 2/3, left 1.
  - **Why there:** the global-state width stays 25, and `canon_gs` / egof rotation leave it untouched.
  - **Who sees it:** only arms trained with `--intent` (Master, `full` Workers, mixer state).
- **Tests:** 15 new (`tests/test_intent_layouts.py`). 56 pass together with the hidden / jitter / ego suites.

**Design choices**
- **The open-loop oracle gates G1/G2 were dropped for E6.** The RL gate measures the learnable gap directly, and earlier oracles overstated it. Disclosed in the prereg.
- **New gate G5** (vdn_full_I − vdn_full ≥ 0.05, CI > 0) checks that the gain comes from the intention, not from positions.

---

## P10 results (2026-12-02 20:50 → 12-03 01:10)

Sources: `docs/reports/2026-12-02/p10/REPORT_P10.md` (auto-report + manual read-out), `results/P10/analysis.json`, `results/P10/pipeline.log`, prereg `docs/reports/2026-12-02/p10/PIPELINE10_PREREG.md`.

**Run**
- 110 training jobs + 160 probe evals, no failures, no deadline skips. Seeds 100–119 for M2_plain / C_zero_z / C_randproj, 100–109 for the rest. Trained on id_train (54 configs).
- **Episodes:** 54 per seed on eval_id (18 held-out cells × 3 h) and 216 on eval_all (72 × 3 h). The prereg text says 90 / 360 (× 5 reps); the pipeline ran the manifests as-is. Disclosed.
- **HEAD sha:** 8 runs record 68d1efd, 102 record 041c30e (knowledge commit landed mid-run; docs-only diff, code identical). All `-dirty` from the uncommitted plan doc.

**SR by split** (mean [95% CI])

| arm | seeds | eval_id | eval_all |
|---|---:|---|---|
| vdn_priv | 10 | 0.824 [0.774, 0.875] | 0.824 [0.788, 0.860] |
| tarmac | 10 | 0.819 [0.776, 0.861] | 0.779 [0.749, 0.808] |
| M2_plain | 20 | 0.792 [0.768, 0.815] | 0.802 [0.782, 0.822] |
| vdn_full | 10 | 0.783 [0.723, 0.843] | 0.804 [0.755, 0.853] |
| vdn | 10 | 0.770 [0.738, 0.802] | 0.766 [0.751, 0.780] |
| C_randproj | 20 | 0.768 [0.751, 0.784] | 0.755 [0.740, 0.769] |
| C_zero_z | 20 | 0.763 [0.730, 0.795] | 0.741 [0.713, 0.769] |
| C_shuffled | 10 | 0.759 [0.726, 0.792] | 0.749 [0.718, 0.779] |

**Confirmatory family** (hierarchical bootstrap, Holm within split)

| contrast | eval_id | eval_all |
|---|---|---|
| H1 M2_plain − C_zero_z | +0.029 [−0.039, +0.097], Holm p 0.78, **no** | +0.061 [+0.020, +0.104], Holm p 0.015, **yes** |
| H2 probe (Master z − zero z) | +0.190 [+0.078, +0.313], Holm p 0.007, **yes** | +0.201 [+0.119, +0.294], Holm p 0.0003, **yes** |
| H3 M2_plain − C_randproj | +0.024 [−0.033, +0.083], **no** | +0.047 [+0.010, +0.082], Holm p 0.015, **yes** |

**Secondary (reported as measured)**
- M2_plain − VDN: +0.021 (eval_id, not non-inferior at 0.03) / +0.036 [−0.004, +0.073] (eval_all, non-inferior, not superior).
- M2_plain − vdn_full +0.008 / −0.002; − vdn_priv −0.032 / −0.022; − TarMAC −0.027 / +0.023. All n.s.
- vdn_priv − VDN +0.054 (n.s.) / +0.058 [+0.006, +0.114]. The usable value of global state on SCH stays about +0.06, as in P9.
- C_randproj probe ≈ 0 on both splits: a frozen Master's z is ignored.

**Reading**
- **Prereg verdict:** "H1 and H2 confirmed on at least one primary split" holds (eval_all), so the pre-registered sentence applies, with H3: learned z beats both z = 0 and a random projection of the same state.
- **But on the held-out split** (the one R2 asked for) only "z is used" is confirmed; the training gain is +0.029, n.s. Point estimates agree in sign; 18 cells make eval_id underpowered (CI half-width ≈ 0.068).
- **SCH was chosen post hoc** (failed G3 in P9). Exploratory-to-confirmatory chain: P9 val +0.070 → P10 eval_all +0.061 → eval_id +0.029.
- **No baseline claim (C4):** M2_plain ≈ vdn_full ≈ VDN, below vdn_priv and (on eval_id) TarMAC.

**Consequences**
- **E6:** prereg rule 4 → stage-S family arms get 20 seeds (0–19), because the eval_id H1 CI half-width 0.068 > 0.05.
- **Next in RL-mq:** E1 mechanism on P10 checkpoints (counterfactual z, linear probes, failure taxonomy; per-cell breakdown of the eval_id H1).


## E6 gate result (2026-12-03 01:25)
- **Gate results:** 30/30 jobs ok; the gate finished before P10's 07:30 deadline.

  | layout | vdn | vdn_full | vdn_full_I | G3 | G5 |
  |---|---:|---:|---:|---:|---:|
  | SCI | 0.917 | 0.878 | 0.894 | −0.022 | +0.017 |
  | SCIS | 0.844 | 0.920 | 0.927 | +0.082 [+0.017, +0.149] | +0.007 |

- **Decision:** no layout passes, so the stop rule fires and stage S does not run. P10's seed rule (20 seeds) is moot.
- **Why:** random background routes mostly remove conflicts, so the scenarios are easy for own-state Workers. The intention bit adds nothing over positions.
- **Not run:** SCHI. It was built but not pre-registered as a candidate, so running it now would be post hoc.
- **Report:** `RL-e6/docs/reports/2026-12-02/e6/REPORT_E6_GATE.md`.


## E1 mechanism (2026-12-03 09:25 → 09:49)
- **Setup:** prereg `docs/reports/2026-12-03/e1/E1_PREREG.md`, deviations in its §5 (committed 09:35, before the full run). 100 eval jobs, 13 min on 8 cores. All runs match P10's episodes.csv exactly (0 / 13 500 success mismatches).
- **Results:**

  | test | eval_id | eval_all | verdict |
  |---|---|---|---|
  | E1a: counterfactual z − randproj | −0.031 [−0.062, +0.001] | −0.019 | null |
  | E1b: arrival-order probe − randproj | −0.091 | −0.052 | reversed |
  | E1c: shuffled-z SR drop | +0.113 [+0.073, +0.151] | +0.153 [+0.128, +0.178] | confirmed |

- **E1a detail:** M2's counterfactual sign agreement is 0.49 / 0.50. Moving a car shifts Q(slow) − Q(go) by about 5% and flips the greedy action in 1.4% of cases.
- **E1b detail:** episode-level CV leaks within a cell. Under cell-grouped CV, both arms sit at about the majority rate.
- **Surprise:** C_randproj's z variance is 0.004, against 0.58 for M2. The control is effectively a constant z, which weakens P10's H3 as stated.
- **Exploratory:**
  - z decodes h (0.43 vs randproj 0.27, chance 0.33);
  - M2's crash reduction vs C_zero_z comes mostly from controlled–background crashes, at h = +30;
  - the eval_id H1 split by cell gives 8 + / 7 − / 3 tie, so the gain is not broad.
- **Reading:** z carries episode context, possibly background timing, and the Workers depend on it, but there is no evidence of a who-goes-first plan. Any "z encodes h" claim needs its own pre-registered test.


## Night 12-03 → 12-04: E4 tuning, E5, E1-h, E8 (four sub-agents in parallel)
**E5: rule baselines** (prereg ac89d3c → results 2e11a6b)
- **AIM/FCFS reservation rule:**
  - It sees only the Master's 25-d state, plus a hand-coded model of the speed controller.
  - Success: SC 100% (id and all); SCH 90.7% id, 92.6% all.
  - Collisions are 0–9%. It is slower (ATT 8.2–8.8 s vs 7.4–7.9 s).
  - All 21 SCH failures are at h = +30 and against background cars. Learners solve about half of those episodes.
- **Fixed-time light:** 72–82% success, ATT 12.6–13.9 s.
- **IDM:** re-run, and it reproduces exactly.
- **Caveats:**
  - Untuned smoke runs on tune_train configs (which are part of eval_all) happened before the prereg. They are disclosed, and no design change followed.
  - Tuning is weak: 7 of 9 FCFS combos tied at 100%, so the pick came down to ATT.

**E1-h: does z carry h?** (prereg 7f319a8 → deviations e40eb33 → report 561d862)
- **Why jitter:** SCH is deterministic given (cell, h), so new env seeds would replay old episodes. New episodes therefore use arrival_jitter ±5 m: 648 per seed.
- **Probe folds:** grouped by base config. Master-canon makes the 4 rotations identical, so E1's cell-grouped CV still leaked.
- **Results:**

  | test | Δ | verdict |
  |---|---:|---|
  | H1h-a: h probe vs chance | +0.136 | confirmed |
  | H1h-b: h probe vs random 4-d projection | +0.113 | confirmed |
  | H2h: counterfactual background shift | agreement −0.026 | n.s. |
  | H3h: gain larger at h = +30 | +0.034 | n.s. |

- **Exploratory:**
  - A linear probe on the raw 25-d state scores below chance, so the Master builds a nonlinear h feature.
  - Workers' Q-values respond about 50× more than under C_randproj, but in the opposite direction: "background early → go now"?
  - **Jitter fragility:** on the jittered set, M2_plain − C_zero_z is +0.007 (M2 0.767, C_zero_z 0.760), against +0.061 on P10 eval_all. Reviewers will ask about this. E4 stage F and E7/E8 should include a jittered eval.
- **Reading:** z encodes the hidden background timing, but there is no evidence the Workers use it to yield correctly, or that it explains the advantage.

**E8: robustness** (prereg b848cde → results d9b590c → report d5cfe69)
- **Report:** written by the parent session from the sub-agent's text, because the sub-agent could not write report files. Q1 numbers were checked against analysis.json.
- **Q1 (perturbed M2 − clean C_zero_z):**
  - confirmed only for eval_all with loss 0.3: +0.049 [+0.021, +0.083];
  - not confirmed for eval_all latency 2 (+0.026, Holm p 0.052) or for either eval_id condition.
- **Losing z while holding the last one is nearly free**, which fits z being an episode-level code.
- **Latency costs about 0.02 SR per step.** Latency 4 is worse than no z on eval_id (descriptive).
- **Noise:** noise on the Master's input is harmless. Under Worker noise the M2 − C_zero_z gap widens to +0.07–0.10.
- **Implementation:** maps_q z perturbations needed in-process patches, because eval_job exits on those flags for maps_q.

**E1-hj: all P10 arms on the jittered set** (note a84df72, code cb7210f, report 44a3880)
- **M2 dropped:** −0.035 (0.802 → 0.767).
- **Arms without other cars' state are flat or up:** vdn +0.003, tarmac +0.007, C_zero_z +0.019, C_randproj +0.009, C_shuffled +0.026.
- **Privileged arms dropped too:** vdn_priv −0.024, vdn_full −0.012.
- **Contrasts on the jittered set:**

  | contrast | jittered | P10 eval_all |
  |---|---:|---:|
  | M2 − z = 0 | +0.006 | +0.061 |
  | M2 − vdn | −0.002 | +0.036 |
  | M2 − vdn_priv | −0.034 | −0.022 |

- **Reading:** the eval_all gain looks like exploitation of exact training geometries. This fits the eval_id null.
- **Action:** E4 prereg addendum, made before stage F, adds eval_jit as a third primary split.
- **Run note:** the sub-agent handed back before its jobs ended, so the parent session ran `analyse` and wrote the report.

**E4 stage T: equal-budget tuning** (prereg 51f6d50 + addendum 4b29976; report committed 12-04 08:10)
- **Run:** 128 / 128 jobs, 02:26–08:05, no skips.
- **Selected configs (best mean val SR over 2 seeds):**

  | method | val SR | selected config |
  |---|---:|---|
  | CommNet | 0.870 | cfg 1 |
  | M2_plain | 0.852 | cfg 5: lr 3e-3, master-lr 3e-5, z-noise 0, hidden 64, target 100 |
  | vdn_priv | 0.843 | cfg 2 |
  | TarMAC | 0.833 | cfg 3 |
  | vdn_full | 0.806 | cfg 2 |
  | E3 | 0.806 | cfg 2 |
  | C_zero_z | 0.778 | cfg 6 |
  | VDN | 0.759 | default |

- **Caution:** each estimate is 108 episodes, with seed spread up to ±0.1, so the max over 8 is inflated for every method. These are selection data only, not results.
- **MAPS and its z = 0 control picked different learning rates** (3e-3 vs 3e-4). Stage F compares tuned against tuned, as pre-registered.
