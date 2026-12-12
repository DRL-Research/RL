# Research state: MAPS z-coordination (planning brief)

Last updated 2026-12-12 by Claude, through the scenario search up to C4 look 5, the final look (rounds R1–R9, M1–M1c, C1–C4), C5, and the 12-12 statistical test revision (one-sided Welch t-test replaces the seed-bootstrap p in every confirmatory round; SS_PLAN "Statistical test revision"). The round-by-round log and every pre-registration for the scenario search is `docs/reports/2026-12-04/ss/SS_PLAN.md`; its numbers come from `results/SS/<round>/tables*.md`. Earlier text (P2–P10, E-series, up to 12-04) is kept as it was and marked *superseded* where the scenario search changed the picture.

Paper-ready wording of the disclosures the scenario search needs: `docs/reports/2026-12-04/ss/2026-12-11-disclosures-draft.md`.

**Read this first when planning the next experiment.** Detailed evidence, with a source file for every number, is in the companion notes in this folder:

| file | covers |
|---|---|
| `NOTES_EARLY_NIGHTS.md` | night 1 → night 3 (11-27 → 11-30): legacy S, P2, P3/P4, P5 |
| `NOTES_P6_TO_P10.md` | night 4 → P10 results (11-30 → 12-03): P6, plan, P0, P7, diagnoses, P8, P9, E0, E2/E3, E6 build, P10 |
| `NOTES_CONVERSATIONS.md` | every user instruction, rule, decision, bug and open item, with dates |
| `FILE_MAP.md` | worktrees, code map, CLI flags, layouts, results registry, gotchas |

**How to keep this file useful:**
- After each night, update §3 (evidence), §5 (pending) and §6 (next-experiment menu).
- Mark anything superseded as *superseded* instead of deleting it.

---

## 1. The goal and where each claim stands

**User's goal (12-01):** prove the paper's claim that *the Master's z embedding of the global state helps coordination*. The agreed stance: give z its best fair chance with pre-registered gates, and report nulls honestly.

**Architecture.**
- **MAPS:** one Master reads the global state (5 slots × [x, y, vx, vy, type]) and broadcasts a 4-D z. Workers act on own state + z.
- **MAPS-Q (`maps_q`):** the value-based version that has been the main method since 11-29. Workers are Q-nets with a VDN/QMIX mixer, and the Master is trained end-to-end through the TD loss.
- **The PPO path:** MAPS / MAPS-v2 is kept only as an ablation.

| claim (plan §1) | statement                                                                 | status (12-03; 12-11 where marked)                                                                                                                                     |
| --------------- | ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| C0              | SC is memorisable: no gain from z expected                                | **Confirmed repeatedly.** P2, P4, P5: z unused, zero z ≥ Master z                                                                                      |
| C1              | z is necessary: MAPS > same net trained without z                         | **12-11 (scenario search):** on SC8RW and SC10RW the scheduling MAPS beats VDN, which is the same learner with z = 0, in every confirmatory round: +0.068 (C1), +0.233 (C2), +0.204 (C3a), +0.163 (C3b), +0.27 (C4, n = 10 vs n = 5), all significant. Its order aux adds +0.06 (C1, 8 cars) and +0.14 (C2, 10 cars) over the same Master without it. *Was (12-03, SCH):* **Confirmed by the prereg rule on eval_all only, SCH only (post hoc scenario), P10:** M2_plain − C_zero_z +0.061 [+0.020, +0.104], Holm p 0.015 (20 seeds); vs frozen random Master +0.047 confirmed. **Not significant on held-out eval_id:** +0.029 [−0.039, +0.097], Holm p 0.78. P9 val: +0.070 **12-04 E1-hj: on ±5 m jittered episodes the gain over z = 0 is +0.006 (gone); MAPS ≈ VDN.** |
| C2              | z is used causally (interventions, probes)                                | **Mixed (P10 + E1, SCH post hoc):** z is episode-specific and relied on: zero z costs 0.19–0.20, an eval-time shuffled z costs 0.11 / 0.15 (E1c, Holm-confirmed). **No who-goes-first mechanism found:** the counterfactual moves Q(slow) − Q(go) the wrong way or not at all (E1a agreement 0.49–0.50, n.s.); arrival order is decoded no better than a random projection (E1b reversed). Exploratory: z decodes the hidden background shift h (0.43 vs 0.27) |
| C3              | compression helps (MAPS ≥ raw-global arm)                                 | **True under absolute obs** (P4–P6: maps_q 0.70–0.87 vs vdn_full 0.36–0.44). **Not true under egof** (P9: vdn_full 0.806 ≥ M2_plain 0.767)             |
| C4              | MAPS beats decentralised coordination (VDN, QMIX, MAPPO, CommNet, TarMAC) | **12-12 (Welch test, see SS_PLAN "Statistical test revision"): confirmed on 8 cars by C3b (old QMIX config, all 5 baselines, all splits) and C5 (R9-tuned QMIX, all 5 on eval_id at the final look n = 10: vs QMIX +0.124 [+0.077, +0.170], p_Holm 0.0001; light baselines still n = 3, 7 more seeds each queued). C1 drops to 3 of 5 (QMIX +0.046, p_Holm 0.070; MAPPO p_Holm 0.070). Not confirmed on 10 cars (C4 vs tuned QMIX +0.035 [−0.020, +0.090], p_Holm 0.096; power ≈ 35% for that effect, so not evidence of equivalence).** *Before the revision (bootstrap p):* **confirmed on 8 cars (old QMIX config), not confirmed on 10 cars.** SC8RW: C1 (VDN-mixer scheduling MAPS 0.859; all 5 baselines significant after Holm; vs QMIX +0.046 [+0.001, +0.089]) and C3b (QMIX-mixer scheduling MAPS 0.924; vs QMIX +0.097 [+0.051, +0.142], p_Holm 1e-4). SC10RW: ties QMIX in C2 (−0.014) and C3a (+0.022). C4 (q_both vs tuned QMIX, final look 5, n = 10): 0.904 vs 0.869 on eval_id, +0.035 [−0.011, +0.084], p 0.075, **not significant** (needed p < 0.025); the pre-registered C4 test is a tie. Secondary splits favour q_both (eval_all +0.045, p 0.021; eval_val +0.067, p 0.0007) but are not the primary endpoint. VDN, MAPPO, IPPO and central PPO are beaten in every round. CommNet / TarMAC were not run in the scenario search. *Was (12-03, SCH):* Not supported anywhere. Best: ties VDN (P5 0.867 = 0.867; P9 +0.019 n.s.; P10 +0.021 eval_id, +0.036 eval_all, both n.s.); ≈ vdn_full, below vdn_priv / TarMAC on SCH |
| C5              | benefit scales with information gap / N                                   | **Partly supported (12-04 → 12-11).** The planner value of global information grows with N (hand-built scheduler minus IDM on eval_val: +0.63 on SC8RW, +0.80 on SC10RW, +0.75 on SC12RW). MAPS's gain over its matched no-message control (VDN) grows from +0.07 (8 cars) to +0.23 (10 cars), and the order-aux gain from +0.06 to +0.14. Its gain over tuned own-state QMIX does **not** grow with N (8 cars +0.05 to +0.10; 10 cars −0.01 to +0.04). 12 cars not yet tested with learners beyond the R1c / R2 gate.                                                                                                                                           |

**Verdict as of 12-11 (supersedes the 12-03 verdict below).**
- **What can be said:** on the 8-car jittered layout SC8RW, the scheduling MAPS beats all five original-paper baselines (VDN, QMIX, MAPPO, IPPO, central PPO), confirmed twice on fresh seeds (C1, C3b). On 8 and 10 cars, the Master's message plus its arrival-order aux beats the matched controls (no message, no aux) by a margin that grows with N.
- **Caveats that go with it:** the layout, the QMIX-mixer recipe and the q_both aux target were chosen after earlier rounds (disclosed in SS_PLAN and the disclosures draft). MAPS had more tuning configs than every baseline until R9 brought QMIX to 21 vs 22. Both 8-car confirmations used the old QMIX config (target update 50), which R9 showed is about 0.10 under-tuned on 10 cars, so the 8-car margin over tuned QMIX is untested. q_both (C4) uses the hand-built scheduler as a training-time teacher.
- **What cannot be said yet:** "MAPS beats all baselines on 10 cars". Tuned QMIX ties it in C2, C3a and the final C4 test (p 0.075 on eval_id).

**One-line verdict (12-03, superseded).** The defensible paper claim at the time was mechanism-level and narrow:
- **What can be said (P10, pre-registered wording):** "The Master's learned z is used by the Workers and improves coordination over the same architecture without it" (and over a random projection of the same state), on SCH with rotation-invariant Workers.
  - **Caveats that go with it:** confirmed on eval_all only; on held-out eval_id the gain is +0.029, not significant (only "z is used" is confirmed there). SCH was selected post hoc (failed G3 in P9). The gain is small (+0.03 to +0.06).
- **What cannot be said:** "MAPS outperforms the baselines." P10: M2_plain ≈ vdn_full (−0.002 eval_all), below vdn_priv (0.824) and TarMAC on eval_id; non-inferior to VDN at 0.03 on eval_all only.

---

## 2. The story so far, in one table

Status labels:
- *legacy*: buggy trainer or degenerate layout; not citable as method evidence.
- *valid*: pre-registered result.
- *exploratory*: selection data, or post hoc.

| when | experiment | layout | headline result | status |
|---|---|---|---|---|
| 11-27/28 | Night 1 autopilot (PPO MAPS*) | S | z "matters" (−0.43 without z); team reward > own reward; d = 4 best | **legacy.** Worker log-prob bug + S degenerate (always-go = 1.0) |
| 11-28 | P2: bug fix, SC built, baselines | SC | MAPS 0.04 → 0.42 after fix; VDN 0.86, QMIX 0.85, IDM 0.72, MAPPO 0.63; z +0.06 n.s. | valid |
| 11-28/29 | P3: MAPS-v2 (PPO + fixes) | SC | 0.50 held-out; still seed-unstable | valid |
| 11-28/29 | P4: MAPS-Q introduced | SC | 0.70; **zero z 0.878 > Master z**; random z ≈ Master z; beats vdn_full 0.356 | valid |
| 11-29/30 | P5: MAPS-Q v3 (residual z, dropout, warm-up, slow Master) | SC (+ SC4/SC6 pilot) | **0.867 = VDN = QMIX** (Holm p 1.0); zero z at eval 0.900; beats MAPPO/IPPO/full-state arms | valid |
| 11-30/12-01 | P6: hidden background shift | SCH, SC4H | maps_q3 0.743 ≈ VDN 0.748; z ignored (probe −0.009); SC4H zero z / blind numerically better | valid (negative) |
| 12-01 | P0: SCR jitter oracle | SCR | CV oracle gap 0.211 → G1 amended 0.25 → 0.20 (disclosed) | valid |
| 12-01 | P7: gate night | SCR, SC4R, J20, J10 | privileged VDN never beats VDN (−0.02 to −0.16) → stop rule 1 | valid (negative) |
| 12-01 | P7 diagnosis | SCR | usable value of others' state only +0.05 to +0.08; oracle gap is unlearnable precision | diagnostic |
| 12-01 | Coarse design + ego obs | SC, SCH | coarse hidden timing: gaps 0.04 / 0.10. Ego (rotation-invariant) Worker obs: gap 0.333 / 0.278 | oracle |
| 12-01/02 | P8: ego Workers | SC, SCH | privileged worse (−0.22 / −0.12) → stop rule 1 | valid (negative), confounded |
| 12-02 | P8 diagnosis | – | eval_val = unseen rotations; privileged block and Master input were in world axes → fix `egof` + `--master-canon` | diagnostic |
| 12-02 | P9: egof + canonical Master | SCH (SC) | gate: priv − VDN **+0.111** at 5 seeds (< 0.15 → stop rule 1); +0.061 at 10. Exploratory screen: M2_plain z used (+0.157), beats C_zero_z **+0.070**, C_randproj +0.035, VDN +0.019 n.s., below vdn_priv −0.043 | **exploratory** |
| 12-02 10:30 | **E0**: code audit of MAPS z = 0 vs VDN | SCH-egof | MAPS-Q with z = 0 trains **bit-identically** to VDN given the same weights; only the Q-net init draw differs. P9 gap (0.696 vs 0.748) is noise: p ≈ 0.08, all from seeds 5–9. **No architecture cost** | diagnostic (`docs/reports/2026-12-02/e23/E0_ZERO_Z_AUDIT.md`) |
| 12-02 10:42 | **E2/E3 screen** (R3's matched hierarchies) | SCH-egof | Direct per-car 1-bit commands (E2) 0.731 ≈ no channel 0.722 (VDN + z = 0 pooled, 20 seeds). COPA-style coach K = 4 (E3) 0.776 and K = 1 (M3) 0.774 ≈ broadcast proto-plan (M2) 0.767. Every learned channel beats no channel by +0.04–0.05 (CIs just above 0), except commands. All stay below vdn_priv 0.809 / TarMAC 0.800 | **exploratory** (`docs/reports/2026-12-02/e23/E23_REPORT.md`) |
| 12-02 20:50 → 12-03 01:10 | **P10: held-out confirmation** | SCH-egof | **eval_all:** H1 +0.061, H3 +0.047, H2 probe +0.201, all Holm-confirmed; non-inferior to VDN. **eval_id (held-out):** H1 +0.029 [−0.039, +0.097] and H3 +0.024 n.s.; H2 +0.190 confirmed; not non-inferior to VDN. vdn_priv best (0.824 both splits); M2_plain ≈ vdn_full | **valid** (pre-registered; scenario post hoc) (`docs/reports/2026-12-02/p10/REPORT_P10.md`) |
| 12-02 21:03 → 12-03 01:25 | **E6 gate**: announced turn intention (F2) | SCI, SCIS | own-state VDN 0.917 / 0.844 (> 0.80, no headroom); intention adds +0.017 / +0.007 over full state (n.s.); full state (no intention) +0.076 on SCIS, below 0.15 → **stop rule, no stage S** | **valid (negative)** (`RL-e6/docs/reports/2026-12-02/e6/REPORT_E6_GATE.md`) |
| 12-03 09:35 → 09:49 | **E1: mechanism** (eval-only, P10 checkpoints) | SCH-egof | E1c shuffled z drop +0.113 / +0.153 (confirmed); E1a counterfactual agreement − randproj −0.031 / −0.019 (n.s.; M2 ≈ 0.5); E1b order-probe − randproj −0.091 / −0.052 (reversed; ≈ majority under cell-grouped CV). eval_id H1 per cell: 8+ / 7− / 3 tie, carried by 3 cells. Exploratory: z tracks h; M2's crash reduction is mostly vs background cars | **valid** (pre-registered; scenario post hoc) (`docs/reports/2026-12-03/e1/REPORT_E1.md`) |
| 12-04 02:32 → 02:44 | **E5: rule baselines** (eval-only) | SC, SCH | **AIM/FCFS reservation rule (Master's information only) 100% SC, 91–93% SCH, beats every learner** (MAPS-Q 87 / 74–80). Fixed-time light 72–82%. FCFS fails only at h = +30 vs background cars. Rule params tuned once on SC eval_val | **valid** (pre-registered; descriptive comparison) (`docs/reports/2026-12-04/e5/REPORT_E5.md`) |
| 12-04 02:38 → 04:00 | **E1-h: does z carry h?** (eval-only, new jittered episodes) | SCH-egof | **z decodes h:** 0.47 vs chance 0.33 (+0.136) and vs a random 4-d projection (+0.113), both confirmed. Counterfactual background shift: Workers do not respond in the predicted direction (n.s.; they respond opposite, exploratory). Gain-at-h=+30 interaction n.s. **Under ±5 m jitter, M2_plain − C_zero_z shrinks to +0.007** (P10: +0.061) | **valid** (pre-registered re-test of an exploratory lead; scenario post hoc) (`docs/reports/2026-12-04/e1h/REPORT_E1H.md`) |
| 12-04 02:28 → 06:07 | **E8: robustness** (eval-only, P10 checkpoints) | SCH-egof | Q1 (degraded z ≥ no z): confirmed only for eval_all z-loss 0.3 (+0.049); others n.s.; never worse within the family. Held-z loss nearly free (p 0.5: −0.02); latency −0.02 SR/step (latency 4 worse than no z on eval_id, descriptive); Master-input noise harmless; under Worker sensing noise M2 degrades half as fast as z = 0, gap widens to +0.08–0.10 | **valid** (pre-registered; scenario post hoc) (`docs/reports/2026-12-04/e8/REPORT_E8.md`) |
| 12-04 04:08 → 06:26 | **E1-hj: all P10 arms on jittered episodes** (descriptive) | SCH-egof | ±5 m jitter: **M2_plain −0.035** (0.802 → 0.767); no-channel arms flat (vdn +0.003, tarmac +0.007, z = 0 +0.019); privileged arms −0.012 / −0.024. **M2 − z = 0: +0.006** (P10 +0.061); M2 ≈ VDN. MAPS's eval_all advantage does not survive small timing perturbations; likely exploits exact training geometries | descriptive (`docs/reports/2026-12-04/e1h/REPORT_E1HJ.md`) |
| 12-04 02:26 → 08:05 | **E4 stage T: equal-budget tuning** (8 methods × 8 configs × 2 seeds, eval_val) | SCH-egof | 128/128 jobs. Best val SR: CommNet 0.870, M2_plain 0.852 (cfg 5: lr 3e-3, master-lr 3e-5, z-noise 0, hidden 64), vdn_priv 0.843, TarMAC 0.833, vdn_full 0.806, E3 0.806, C_zero_z 0.778, VDN 0.759 (default). Best-of-8 on 2 seeds × 54 episodes is optimistic for every method (selection only) | selection data (`docs/reports/2026-12-04/e4/REPORT_E4_T.md`) |
| 12-04 14:45 | **Scenario search, Finding 0** | all SC-family | The legacy ±100 m / ±20 m/s observation clip hid far cars and all high speeds on every layout. New wide-clip layout family `<base>W` (±200 m / ±30 m/s); old layouts untouched | diagnostic (SS_PLAN) |
| 12-04 → 12-05 | **R1–R4 gates** (privileged vs own-state learner) | SCW…SC12RW | Only SC6W passes (VDN gap +0.30 on fresh seeds, R1conf), but own-state QMIX reaches 0.933 there, equal to privileged VDN. Once QMIX is on the own side, no layout passes (SC8RW +0.065, SC6RW +0.050 at 12k episodes). Lesson: gates must include QMIX | valid (negative) (`results/SS/R1…R4`) |
| 12-04 → 12-05 | **M1 / M1b / M1c screen** | SC6W | Best MAPS 0.867 (VDN mixer, z 8) vs tuned QMIX 0.933; PPO family ≤ 0.53 | selection data |
| 12-05 | **R5 architecture screen** | SC8RW | Scheduling MAPS (attention Master, per-agent z, arrival-order aux, VDN mixer) 0.902 vs own QMIX 0.802, priv QMIX 0.867. Aux adds ≈ +0.1. Hit the C1 trigger (+0.10) with zero margin | selection data |
| 12-05 16:53 | **C1: confirmatory** (seeds 10–19) | SC8RW | MAPS 0.859 beats VDN .791, QMIX .814 (+0.046, p_Holm 0.023), MAPPO .726, IPPO .671, central PPO .233; all Holm-significant on eval_id and eval_all; QMIX n.s. on eval_val | **valid** (scenario and config post hoc) (`results/SS/C1/tables.md`). *12-12 Welch re-analysis: 3 of 5 (QMIX and MAPPO p_Holm 0.070, n.s.); `tables_welch.md`* |
| 12-06 | **C2: out-of-sample replication** (seeds 20–29, C1 flags frozen) | SC10RW | MAPS 0.855 **ties QMIX** 0.869 (−0.014, n.s.); beats VDN (+0.233), MAPPO, IPPO, central PPO and priv QMIX (+0.071) | **valid** (partial replication) (`results/SS/C2/tables.md`) |
| 12-06 07:56 | **R6: QMIX-mixer scheduling MAPS** (seeds 0–2) | SC10RW, SC8RW | lr 1e-3: 0.875 / 0.950 vs own QMIX 0.808 / 0.802. Rule as written did not trigger; lr 1e-3 taken to C3 (disclosed deviation) | selection data, post hoc |
| 12-07 | **C3a: confirmatory** (seeds 30–39) | SC10RW | maps_sched_q 0.873 **ties QMIX** 0.851 (+0.022, n.s.); beats the other 4 and priv QMIX (+0.065). The R6 lead regressed on fresh seeds | **valid** (`results/SS/C3a/tables.md`) |
| 12-10 → 12-11 | **R7: 24k episodes** (seeds 0–2) | SC10RW | QMIX 0.865, MAPS 0.898; gap +0.033 < +0.05, so confirmations stay at 12k. Longer training helps QMIX more | selection data (`results/SS/R7/tables.md`) |
| 12-11 | **C3b: confirmatory** (seeds 40–49; paused at 45/80, resumed unchanged) | SC8RW | **maps_sched_q 0.924 beats all 5 baselines** after Holm: QMIX .827 (+0.097 [+0.051, +0.142], p_Holm 1e-4), VDN .761, MAPPO .786, IPPO .758, central PPO .276. Holds on eval_all and eval_val. Priv QMIX .841 | **valid** (recipe post hoc) (`results/SS/C3b/tables.md`) |
| 12-11 | **R8: aux targets** (seeds 0–2) | SC10RW, SC8RW | q_both (order + scheduler-decision aux) 0.923 / 0.925, tight seed spread; scheduler target alone unstable (one seed .563). Rule clauses conflicted; q_both taken as the SC10RW candidate (disclosed deviation) | selection data, post hoc (`results/SS/R8/tables.md`) |
| 12-11 | **R9: equal-budget QMIX tuning** (12 configs, seeds 0–2) | SC10RW | Best qT_tu100 (target update 100) 0.908 vs old qmix_H 0.808. QMIX now 21 configs vs MAPS 22. q_both's 3-seed lead shrinks to +0.015 | selection data (`results/SS/R9/tables.md`) |
| 12-11 | **C4: confirmatory, sequential** (seeds 50+) | SC10RW | Look 1 (n=3): q_both .879 vs tuned QMIX .915. Look 2 (n=5): .895 vs .906. **Look 3 (n=7): .904 vs .869, +0.036 [−0.018, +0.092], p 0.10** (needs < 0.005). VDN, MAPPO, IPPO, central PPO significant from look 1; priv QMIX .808. C3-recipe reference .898. Look 4 (n=9, seeds 57–58): .901 vs .862, +0.039 [−0.010, +0.091], p 0.060 (needs < 0.005). **Look 5, final (n=10, seed 59): .904 vs .869, +0.035 [−0.011, +0.084], p 0.075 (needs < 0.025): not significant, C4 ends without a win over tuned QMIX.** eval_all +0.045 (p 0.021), eval_val +0.067 (p 0.0007), secondary. C3-recipe reference .897 (+0.007, n.s.). | **valid** (final) (`results/SS/C4/tables_look*.md`) |
| 12-12 | **C5: confirmatory, sequential** (seeds 60–69) | SC8RW | **q_both beats all 5 baselines incl. R9-tuned QMIX, stopped at look 2 (n=5):** QMIX .818, +0.116 [+0.044, +0.176], p_Holm 0.0011 (< 0.005); VDN/MAPPO/IPPO/central PPO p < 1e-4. n=10 descriptive +0.124. Tuned QMIX setting does not help on 8 cars (.812). C3 recipe .924 ≈ q_both. *12-12 Welch re-analysis: no early stop (look 2 p_Holm 0.022); all 5 significant on eval_id at the final look n = 10 (QMIX +0.124 [+0.077, +0.170], p_Holm 0.0001; MAPPO, IPPO 0.016 with n = 3); `tables_welch_look*.md`* | **valid** (`results/SS/C5/tables_look*.md`) |

---

## 3. What we have learned

### 3.1 Science
1. **On SC, z has nothing to add.** Absolute own position fingerprints the config, so own-state learners memorise who yields. Own-state VDN reaches 0.87 there.
2. **Global information is worth little in every scenario tried, once you ask what is learnable.**
   - Open-loop oracle gaps (SCR 0.21, SCH abs 0.12, ego SC/SCH 0.33 / 0.28) overstate the usable gap.
   - Measured usable gaps: SCR +0.05–0.08 (supervised with perfect labels; FCFS rule); SCH-egof +0.06 (privileged VDN, 10 seeds).
   - Not one of 8 layout/obs combinations reached G3 (≥ 0.15).
3. **Most usable information is about background cars** (FCFS: 0.858 with all cars vs 0.778 controlled-only on SCR). Background cars never brake.
4. **Ignorable z gets ignored.** The v3 residual / dropout / warm-up design (M1, maps_q3) learned to ignore z (P5, P6). Only non-ignorable designs (M2_plain plain concat; M3 attention per-agent) used z (P9 probes +0.16 to +0.19).
5. **The observation frame matters as much as the information.**
   - Absolute coordinates let own-state Workers memorise configs.
   - World-axis relative inputs fail on unseen rotations.
   - Own-frame Workers (`egof`) plus a canonical Master (`--master-canon`) are required for rotation transfer. That flaw may have hurt the Master in every earlier night (P4–P6), which used world-axis global state. *Untested hypothesis.*
6. ~~MAPS without z costs about 0.05 against plain VDN.~~ **Corrected by E0 (12-02):** there is no architecture cost.
   - With z = 0, MAPS-Q trains exactly like VDN; only the random init differs.
   - The 0.05 gap was seed noise (p ≈ 0.08).
   - Treat VDN + C_zero_z as one no-channel class (20 seeds, 0.722). Against it, the broadcast proto-plan gains **+0.044 [0.010, 0.081]** (eval_val).
   - The obstacle to a C4 claim is therefore the **small size of the z gain** (+0.04–0.07), not an implementation cost. It is also below what privileged VDN reaches (+0.09 over no channel).
6b. **Channel form (E2/E3, 12-02):**
   - A continuous broadcast proto-plan ≈ per-agent COPA-style strategies (held 1 or 4 steps) > per-car 1-bit commands ≈ no channel.
   - Commands are used (probe +0.07) but add nothing.
   - The rich channel, not addressing, matters here.
7. **Compression beats raw global input only under absolute obs** (P4–P6). Under egof, raw global (vdn_full 0.806) ≥ MAPS (0.767).
8. **Learners sit below even the blind ceiling** (P6: best 0.75 vs h-blind bound 0.87). Every arm loses on SCH h = +30, which the oracle rates easiest. Learning, not information, is often the binding constraint.
9. **Extra inputs can hurt RL** (P7: −0.13 to −0.16 on J10/J20), while the same inputs are harmless when supervised. The cause is ε-exploration with a bigger Q-input.
10. **Team reward matters** (own reward −0.33 to −0.48, legacy). return_min vs softmin vs step_min cannot be separated.
11. **The sensing-radius sweep is monotone** on SCH-egof (VDN own 0.707 → 15 m 0.748 → 30 m 0.767 → 60 m 0.789 → ∞ 0.819, 5 seeds). This is a ready "local sensing" baseline curve.
12. **Turn intention is not usable information on SC-derived layouts** (E6 gate). Random background routes take cars out of conflicts (own-state VDN 0.84–0.92), and every car's announced turn adds ≤ +0.02 over full positions. This answers R-13 empirically for these layouts. A scenario where intention matters would need to be designed for it, and any such design is now post hoc.
13. **(12-11) With the clip fixed and arrivals jittered, the bottleneck is turning global state into precise actions, not access to it.** Privileged learners stay far below the hand-built scheduler (≈ 0.96–1.0 on 8–10 cars). The order aux, a target computed from the current state, is what made the Master useful (+0.06 to +0.14). Failures of MAPS and QMIX on SC10RW are all car–car collisions, spread evenly over configs.
14. **(12-11) Own-state QMIX is the baseline that matters.** Its mixer sees the state during training, so it absorbs most of the coordination. With no jitter (SC6W) it memorises the schedule; on SC10RW it ties MAPS. Tuning it properly (R9, target update 100) added +0.10.

### 3.2 Method and statistics
1. **Seeds disagree a lot.** VDN seeds 0–4 averaged 0.707, seeds 5–9 0.789 on the same setup. The P6 escalation flipped maps_q3 − zero_z from −0.056 to +0.017. When main arms are extended, extend the reference arms too.
2. **The seed bootstrap is far narrower than the protocol's hierarchical bootstrap** (seeds + scenarios + Holm). P9 H1: seed CI [0.024, 0.117] vs hierarchical [−0.017, 0.154].
   - With 18 scenarios, scenario variance dominates: power about 0.45 even at 20 seeds.
   - Use eval_all (72 configs) as co-primary, or design more scenarios.
3. **Oracles subtract two lower bounds,** so their gap is neither an upper nor a lower bound on the learnable gap.
   - Closed-loop learners beat the "own-state bound": ego VDN 0.833 vs 0.667.
   - Use CV, and ≥ 40 episodes per config (10-episode gaps swing 0.03 → 0.30).
   - Prefer **usable-information gates:** a privileged simple rule vs an own-state rule, or a supervised check with perfect labels. Both are cheap.
4. **Know what each split tests.**
   - eval_val = training configs at *unseen rotations*.
   - eval_id = held-out config × rotation cells.
   - eval_all = mostly seen configs.
5. **The simulator is not rotation-symmetric.** Even and odd rotations diverge mid-episode; the outcome flipped in 5 of 18 checked (config, plan) pairs. This is irreducible noise for rotation-invariant policies; disclose it.
6. **The right C1 control** is the same architecture *trained* without z (C_zero_z). Zeroing z at eval only shows dependence. Random projection separates "information" from "learned plan".
7. **Gates and pre-registration did their job.**
   - They stopped P7, P8 and P9 before any confirmatory MAPS test.
   - Amendments are disclosed (G1). G3 was never moved.
   - Exploratory work is labelled, with timestamped addenda written before the jobs ran.
   - The cost: the only positive result is post hoc.
8. **Tuning asymmetry favours MAPS** (more configs screened than for the baselines). It must be disclosed, or fixed with equal tuning (plan P3, never run).
9. **(12-11) Screen leads shrink on fresh seeds.** R6's +0.067 over QMIX became +0.022 in C3a; R8's q_both edge over the C3 recipe did not carry into C4 look 1. Treat a 3-seed screen lead below ≈ +0.05 as noise.
10. **(12-11) Sequential seed rule** (user, 12-10): 3 seeds per arm, +2 while the key contrast is not significant, up to 10. Looks at n = 3, 5, 7, 9, 10; significant only at one-sided p < 0.005 before n = 10 and p < 0.025 at n = 10; Holm over the baselines at every look. **Revised 12-12 (user-approved):** one-sided Welch t-test (not the seed-bootstrap p, which gave ≈ 10% false positives in simulation where 2.5% was intended), Holm, p_Holm < 0.005 at interim looks and < 0.020 at n = 10; every arm in the Holm family is run to the stopping look.

### 3.3 Bugs and quirks that changed conclusions
Full list of 24 in `NOTES_CONVERSATIONS.md` §5. The ones that changed conclusions:
- **Worker log-prob bug:** credited every transition with the first action. It invalidates all of night 1.
- **Not really PPO:** the "PPO" was one vanilla policy-gradient step, and the value gradient swamped the shared clip.
- **Unloaded weights:** SB3 `load()` is a classmethod, so legacy evals ran with random Workers.
- **Collision undercount:** only car 0 was counted (`info["crashed"]`).
- **Eval z-override bug:** zero/random-trained runs were evaluated with Master z.
- **Position clip:** positions are clipped at ±100 m (`features_range`) while SC spawns sit 71–131 m out; speeds are clipped at ±20 m/s while "go" is about 24 m/s.
  - **Fixed for the E6 layouts only (12-02):** ±150 m / ±30 m/s through `MAPS_POS_RANGE` / `MAPS_VEL_RANGE` (set by `layout_env_vars`).
  - **Every older layout is unchanged,** so earlier numbers still reproduce.
- **World-axis inputs:** these were the P8 confound.
- **Rotation asymmetry:** even and odd rotations behave differently.
- **Non-braking background cars:** yielding cars get rear-ended. Yield only slows to about 5 m/s; go is about 24 m/s.

---

## 4. Standing rules (from the user)
- **Seeds (updated 12-10):** the sequential rule in §3.2 item 10 (3 seeds, +2 per look, max 10). *Was:* 5 per arm by default. The seed is the unit of analysis.
- **Approvals:** present each night's plan for approval before launching; the user answers "Launch tonight". The exception is an explicit standing approval, as given for P9 ("continue with your recommended plan with my automatic approval").
- **Git (updated 12-11):** new work goes on `scenario-search`; commit and push there once the user has approved the plan. Old branches are archived as `archive/<name>` tags; never delete or rewrite them or the remote branches. Results policy: commit only conclusions (analysis.json, tables*.md, decisions.json, SUMMARY.md, per-run summary.json / config.json), never logs, CSVs or checkpoints. See `docs/BRANCHES.md`. *Was:* never push, never merge. Leave the user's own uncommitted edits alone.
- **Security:** a leaked `logger/token.json` is in the history of every branch (added and deleted 2026-06-08). The user decided on 12-11 to leave the history as it is. Never open, print or copy it.
- **Code safety:** never edit code that running or queued jobs import (`src/`, `highwayenv/`, `scripts/run_job.py`, `eval_job.py`, `scripts/nightly/*`). Commit before launching.
- **Scope:** perception (occlusion or sensing noise as the story) is **out of scope**. Keep the paper's core idea: one Master, a low-dimensional z, own-state Workers.
- **Statistics (updated 12-12):** confirmatory rounds use a one-sided Welch t-test on per-seed SR + Holm over the baselines (`scripts/nightly/ss_confirm.py`, default `--test welch`), reported with Welch 95% CIs, probability of improvement and the seed-bootstrap CI as a robustness column. Do not use bootstrap p-values with < 50 seeds. *Was:* paired hierarchical bootstrap + Holm (`scripts/analysis/compare.py`) primary (pre-scenario-search rounds). Select only on eval_val; touch eval_id / eval_all only in pre-registered confirmations. Label anything post hoc as exploratory.
- **Where work runs (12-11):** in the cloud environment "RL" only, sharding seeds over parallel cloud sessions where possible (`bash scripts/cloud_setup.sh` builds the venv). The Mac finishes only what is already running there (C4 look 4).
- **Wording:** in anything the professor or reviewers will see, never name FCFS; call it "a hand-built traffic scheduler".
- **Plans:** outline a plan and get the user's approval before multi-step work.
- **Working style (older):** use sub-agents for parallel work; write a review summary after each night; run nights in `screen` + `caffeinate` with a 07:50 deadline; keep cores free during the day where possible.

---

## 5. Pending right now

**As of 12-11 (current).**
- **C4 is finished (12-12).** Look 4 (n = 9): +0.039 [−0.010, +0.091], p 0.060, not significant (needed p < 0.005). Look 5, the final look (n = 10, seed 59 run in the cloud): q_both 0.904 vs tuned QMIX 0.869 on eval_id, +0.035 [−0.011, +0.084], p 0.075, not significant (needed p < 0.025). On 10 cars MAPS ties tuned QMIX on the primary endpoint; it beats VDN, MAPPO, IPPO and central PPO. Tables: `results/SS/C4/tables_look4.md`, `tables_look5.md`.
- **After C4:** an 8-car C4-style test against tuned QMIX (C3b used the old qmix_H config); an SC12RW confirmation; the open reviewer gaps in `REVIEWER_ALIGNMENT.md`; writing. Run seeds as parallel cloud sessions, with one session merging and analysing.
- **12-12 statistical test revision done** (SS_PLAN "Statistical test revision"). C5's light baselines (VDN, MAPPO, IPPO, central PPO) need seeds 63–69 (28 SC8RW jobs, queued on the Mac by another thread); then re-run `ss_confirm.py --plan docs/reports/2026-12-04/ss/C5.json --analyse-only --look 10` and update C5 here.
- **Disclosures** for the scenario search are drafted in `docs/reports/2026-12-04/ss/2026-12-11-disclosures-draft.md`.

**Log up to 12-10 (kept for the record; C3b and C4 updated in place).**
- **P10 is done** (2026-12-02 20:50 → 12-03 01:10, no failures or skips). Results in §1 / §2 and `NOTES_P6_TO_P10.md` (P10 results section).
  - **Outcome branch:** "H1 + H2 confirmed" (on eval_all). On eval_id only H2 holds, so the honest summary sits between the first two branches below.
  - **Bookkeeping:** 8 runs record HEAD 68d1efd, 102 record 041c30e (docs-only commit mid-run; code identical). Evals ran 54 / 216 episodes per seed (18 / 72 configs × 3 h), not the 90 / 360 the prereg text states.
- **E6 gate: done, stop rule fired** (RL-e6 `e6-intention`, 12-02 21:03 → 12-03 01:25, 30/30 jobs). Neither SCI nor SCIS passes G3/G4/G5, so stage S was **not run** (prereg). Read-out: `RL-e6/docs/reports/2026-12-02/e6/REPORT_E6_GATE.md` (commit e2fea37).
- **E1 done (12-03 09:49):** `docs/reports/2026-12-03/e1/REPORT_E1.md` (commits e3f644a / 59e139b prereg, 786c846 deviations, 72eeb54 code + report). Only E1c (shuffled z hurts) is confirmed; E1a is null and E1b reversed. None of the prereg §4 sentences applies cleanly.
- **Important for P10's H3:** C_randproj's z has ~150× less variance than M2_plain's (0.004 vs 0.58). The frozen random Master is effectively a *constant* z, so H3 ("learned beats random projection") is closer to "learned z beats a constant input". Fix in any future control by rescaling the random projection to match z variance.
- **Night 12-03 → 12-04 done:** E4 stage T, E5, E1-h, E8 and E1-hj (see §2).
- **Next: E4 stage F.** Best config per method, 10 seeds, id_train → eval_id + eval_all + eval_jit (prereg addendum 4b29976), the rules from E5, and a variance-matched random-Master control.
  - **Code still needed:** C_randproj_vm, the eval_jit split in the stage-F runner, and the stage-F runner itself (currently a stub).
- **Scenario search (12-04, worktree `RL-ss`, branch `scenario-search`; living prereg `RL-ss/docs/reports/2026-12-04/ss/SS_PLAN.md`):**
  - **Finding 0:** the legacy ±100 m / ±20 m/s observation clip hid far cars and all high speeds on every layout. The fix is a new layout family `<base>W` (±200 m / ±30 m/s).
  - **New layouts:** SC6R, and SC8/10/12 (+R/RW). The rules show information value grows with car count: FCFS vs IDM is 0.98 vs 0.35 (SC8RW), 0.96 vs 0.16 (SC10RW) and 0.84 vs 0.09 (SC12RW).
  - **R1 gate (privileged vs own-state VDN, 3 seeds):** only **SC6W** passes: +0.167 [+0.083, +0.250], own 0.683. The 3–4-car layouts are null, so with the clip fixed own state is enough there.
  - **New code:** `--worker-arch attn` (permutation-invariant per-car Q-net) and `--master-aux` (arrival-order auxiliary loss on per-agent z).
  - **SC6W confirmed on fresh seeds** for VDN: +0.300 [+0.220, +0.380].
  - **But own-state QMIX (lr 5e-4) reaches 0.933 there,** equal to privileged VDN. With no jitter, the schedule can be memorised from own state, so the information is needed only in training.
  - **MAPS on SC6W:** best 0.867 (VDN mixer, lr 1e-3, z 8). That is +0.10 over VDN and well above MAPPO/IPPO/central PPO (≤0.53), but below tuned QMIX. **Lesson:** gates must include QMIX on the own side.
  - **No other gate passes:**
    - jittered 6–12 cars (flat and attention learners): gaps +0.06 to +0.14;
    - SC8W / SC10W: wide CIs.
  - **Running:** R4, the jittered SC8RW/SC6RW layouts with 12 000 episodes and QMIX in the gate, with MAPS arms alongside but not part of the gate.
  - **R4 interim (12-05, SC8RW done):** own QMIX 0.802, priv QMIX 0.869, MAPS-QMIX 0.853; gap +0.067, CI includes 0, so the gate fails even at 12 000 episodes. Privileged learners stay far below FCFS (1.0): turning global state into a schedule is the bottleneck.
  - **R4 final:** the gate fails on SC8RW (+0.065) and SC6RW (+0.050). No layout in R1–R4 passes once QMIX is on the own side.
  - **R5 (SC8RW, 3 seeds):** the scheduling MAPS (attention Master, per-agent z, arrival-order aux 1.0, VDN mixer) reaches 0.902, above own QMIX 0.802 and privileged QMIX 0.867. The aux adds about +0.1 over the same Master without it. It met the pre-set +0.10 trigger exactly.
  - **C1 CONFIRMED (12-05, SC8RW, seeds 10–19, eval_id primary):** the scheduling MAPS (0.859) beats VDN 0.791, QMIX 0.814, MAPPO 0.726, IPPO 0.671 and central PPO 0.233, all significant after Holm.
    - Against QMIX: +0.046 [+0.001, +0.089], p_Holm 0.023. That margin is thin.
    - eval_all: all 5 significant. eval_val: QMIX n.s. (p 0.052).
    - MAPS ≈ privileged QMIX (0.853). The arrival-order aux contributes +0.06.
    - Post-hoc choices (layout, config, tuning asymmetry) are disclosed in SS_PLAN.
  - **C2 (12-06, SC10RW, frozen C1 configs, seeds 20–29): PARTIAL replication.** MAPS 0.855 beats VDN 0.622 (+0.233), MAPPO 0.491, IPPO 0.369 and central PPO 0.112, all significant.
    - **It ties own-state QMIX:** 0.869, −0.014 [−0.063, +0.031], n.s. on all three splits.
    - It beats privileged QMIX: +0.071 [+0.022, +0.118]. The aux matters more on 10 cars (+0.141 vs no-aux).
    - Collisions: MAPS 0.145 vs QMIX 0.131. Travel time: 14.6 vs 15.3 steps.
    - MAPS has two weak seeds (.725 and .756).
    - **Claim status:** "beats all baselines" holds on SC8RW only. "The Master message (+aux) beats matched no-message controls" holds on both layouts and grows with N.
    - **Next test:** a QMIX-mixer scheduling MAPS (post hoc, disclose).
  - **R6 (12-06, val, seeds 0–2), QMIX-mixer scheduling MAPS:**
    - SC10RW: 0.896 (lr 5e-4) and 0.875 (lr 1e-3), vs own QMIX 0.808.
    - SC8RW: 0.844 and 0.950 respectively, vs the current MAPS 0.902.
    - The rule as written did not trigger. lr 1e-3 was taken to C3 as a disclosed deviation.
  - **C3a (12-07, SC10RW, seeds 30–39):** the QMIX-mixer scheduling MAPS (0.873) beats VDN, MAPPO, IPPO and central PPO, all significant. **It ties QMIX** (0.851, +0.022 [−0.046, +0.089], n.s. on all splits) and beats priv QMIX by +0.065. The R6 lead regressed on fresh seeds.
  - **C3b (SC8RW) stopped by the user at 45/80 jobs.** *Update 12-11: resumed unchanged and finished; maps_sched_q 0.924 beats all 5 baselines (vs QMIX +0.097, p_Holm 1e-4). See §2.*
  - **Bottom line (12-11):** "beats all 5 baselines" holds on SC8RW (C1 and C3b). On 10 cars, QMIX tied MAPS three times (C2, C3a, and C4 at its final look, p 0.075).
  - **12-10 plan to beat QMIX everywhere** (status 12-11: steps 1, 2, 3 and 5 done as C3b, R7, R8 and R9; step 4 partly, as R8's pretrain/warm-up arms; step 6 is C4, finished 12-12 without a significant win):
    1. Resume C3b.
    2. R7: 24k episodes, 3 seeds.
    3. Scheduler-decision aux target (FCFS go/yield, training-time only), worktree RL-ss2, branch ss-sched-aux.
    4. Master aux pretrain/warm-up + master lr.
    5. Equal-budget tuning on SC10RW.
    6. Sequential-seed confirmation on 8/10/12 cars.
    - **Failure analysis (C2 + C3a, SC10RW eval_id):** MAPS and QMIX both fail ~13%, all car-car collisions, spread evenly over the 16 configs. FCFS reaches ~0.96, so the headroom is action precision, not information.
  - **Seed rule (user, 12-10):** 3 seeds; +2 per arm while not significant; max 10.
- **Decision tree after P10** (kept for the record; the paper wording is pre-registered):
  - **H1 + H2 confirmed (what happened, on eval_all):** C1 + partial C2 hold on SCH (post hoc scenario). Next: mechanism (E1, C2), then a pre-gated scenario (E6).
  - **H2 only (what happened on eval_id):** "z is used, but training with it does not beat training without it."
  - **Neither:** P9 was a selection effect.

---

## 6. Menu for next experiments
> **Superseded as the ordering (2026-12-02):** `REVIEWER_ALIGNMENT.md` now holds the experiment order, mapped to every reviewer request.
> - E0 = item B below: the architecture cost of MAPS without z. **Done.**
> - E1 = A. **Done 2026-12-03 (see §5).**
> - E2 / E3 = direct-command and COPA arms (new).
> - E4 = D + F.
> - E6 = intention in the Master input + hidden-intention scenario (new; part of C).
> - E7 = clean transfer.
> - E8 = robustness.
> - E9 = port the double intersection and roundabout.
>
> The item descriptions below remain valid.

Each item lists what it would decide, its cost, and its dependencies.

**A. NEXT. Mechanism on P10 checkpoints (eval-only, cheap; P10 done 12-03).** This is the C2 evidence reviewers will ask for.
- Counterfactual z: move one conflicting car and check whether the yielding Worker's P(slow) changes in the right direction.
- Linear probes on z: decode arrival order, time-to-conflict and h. Compare against randproj z and VDN hidden states.
- Swapped z across episodes, and z-variance analysis.
- Needs a small eval script, no training. Runs on the M2_plain / C_randproj checkpoints from P10 (`results/P10/<arm>/seed_1xx/model.pt`, 20 seeds each).
- Also worth doing: split eval_id by cell to see whether the small held-out H1 (+0.029) is broad or carried by a few cells.

**B. DONE (E0, 12-02): no architecture cost; the gap was noise (see §3.1 item 6).** Original text kept for the record. Why is MAPS-without-z worse than VDN? (about 1 night, diagnostic). C_zero_z (0.696) < VDN (0.748), and that cost is what keeps MAPS level with VDN.
- Check the code-path differences: input dim with zero z, the maps_q update path, z-noise, Master optimiser and learning rates, replay of plan states.
- Run VDN vs C_zero_z with identical seeds.
- If the cost is removed, M2_plain may beat VDN by about +0.07, which opens C4.

**C. A scenario that passes G3 under the usable-information gate (1–2 nights).** Everything so far is SCH-only and post hoc; a pre-gated scenario would make C1 confirmatory. Gate candidates cheaply first: a privileged rule − own-rule gap and the supervised check, about an hour each, no RL. Candidates:
- **SC4H / SC4R under egof:** more controlled cars, so more coordination is needed.
- **A decisive coarse hidden fact,** e.g. whether a non-braking background car exists in a lane.
- **Hidden routes (plan F2, SCI):** turn intention known only to the Master. That is not perception, so it is in scope.
- **Density sweep on SCH-egof** (plan F5 → C5 dose–response).
- **Fix the ±100 m position clip first,** because jittered or far cars are currently invisible.

**D. Equal tuning (plan P3, about 2 nights).** Required before any C4 claim and for fairness disclosure. 12 configs × 2 seeds per method on eval_val, then the best config at 5–10 seeds.

**E. Plan P5: scale and dose (C5).** N = 3 → 4 → 6 zero-shot transfer, a z-size sweep, a density sweep. Only after C1 is confirmed somewhere.

**F. Classical baselines.** An AIM / FCFS reservation manager, a fixed-time traffic light, priority-to-right + IDM. Cheap rules; the FCFS code already exists (`scripts/diag_fcfs.py`).

**G. Simulator hygiene.** Either restrict rotation-held-out evals to the same parity, or fix the even/odd asymmetry. Freeze `docs/PREREGISTRATION.md` (still a draft; its [DECIDE] items are listed in `NOTES_CONVERSATIONS.md` §6).

**Not recommended right now:**
- More screening of MAPS variants on SC or SCH-abs, where z is provably unused.
- Lowering G3 after the fact.
- Perception-based scenarios (out of scope).
- Chain topology (plan P7), until C1 is confirmed.

---

## 7. Things that need the user (not experiments)
- ~~Rotate the leaked token and purge it from history.~~ User decided 12-11: leave as is.
- ~~Branch consolidation.~~ Done 12-11: `scenario-search` holds everything; old branches tagged `archive/<name>`. *Was:* Four unmerged branches; `maps-q` is a superset. Decide whether and how `maps-q` becomes the paper branch, so that S1 holds: every number from one commit.
- Paper framing for each P10 outcome (see `PIPELINE10_PREREG.md`) and the related-work risk: MAPS-Q trains the Master through the TD loss, which is DIAL/CommNet-like.
- Disclosures to carry into the paper (scenario-search disclosures are drafted in `docs/reports/2026-12-04/ss/2026-12-11-disclosures-draft.md`):
  - the ego / egof observation choice (report absolute-obs SC 0.87 alongside);
  - SCH chosen post hoc;
  - tuning asymmetry;
  - simulator asymmetry;
  - the position clip.

---

## 8. Where things are (condensed; full map in `FILE_MAP.md`)

| what | where |
|---|---|
| Active branch (12-11) | `scenario-search` in the cloud environment "RL"; `ss-sched-aux` on the Mac (`~/PycharmProjects/RL-ss2`) until C4 is merged. Layout: `docs/BRANCHES.md` |
| Cloud setup | `bash scripts/cloud_setup.sh` (venv from `requirements-resub.lock.txt`); SessionStart hook in `.claude/settings.json` |
| Scenario search | plans and preregs `docs/reports/2026-12-04/ss/` (`SS_PLAN.md`, one `<round>.json` per round); runner `scripts/nightly/ss_confirm.py`; results `results/SS/<round>/` (`tables*.md`, `analysis.json`). Layout runs need `layout_env_vars` from `src/experiment/scenario_registry.py` |
| *Old (to 12-04)* worktree / branch | `/Users/gil/PycharmProjects/RL-mq` on `maps-q`, a superset of the other branches. Others: `RL` (`resubmission`, base), `RL-night` (night 1, legacy), `RL-sb` (`stab-baselines`; holds results P2/P3 only) |
| Python | `~/.venvs/maps-resub/bin/python` |
| Learners | `src/baseline/`: `qmix.py` (vdn, qmix, *_full, maps_q + all Master/z options), `comm.py` (commnet, tarmac), `ppo.py` (mappo, ippo, central_ppo, uncompressed), `idm.py`, `common.py` (env harness, obs kinds local/full/nbr:R, ego/, egof/; canon_gs) |
| Original MAPS (PPO) | `scripts/training/train_single_master.py`, `src/model/`, `src/training/` |
| Environment | `highwayenv/intersection_class.py` (scenario sets, rotations, hidden_bg, arrival_jitter incl. discrete mode) |
| Layouts and splits | `src/experiment/scenario_registry.py`; `eval_manifests/<LAYOUT>/` (S, SC, SC4, SC6, SCH, SC4H, SCR, SC4R, SCR_J10, SCR_J20) with tune_train / eval_val / id_train / eval_id / eval_all / lobo / loto / loro CSVs |
| One job | `scripts/run_job.py` (train + evals into a run dir; job-hash idempotent); `scripts/eval_job.py` (probes `--proto-plan zero/random`) |
| Night pipelines | `scripts/nightly/pipeline2..7.py`. Pipeline 7 is the gate → screen → sensing template (`P7_VARIANT=ego/egof`, `P7_EXPLORE`); then `p9_extend.py` and `p10_confirm.py` |
| Statistics | `scripts/analysis/compare.py` (hierarchical bootstrap + Holm) |
| Oracles and diagnostics | `scripts/hidden_oracle.py`, `jitter_oracle.py`, `coarse_oracle.py`, `ego_oracle.py`, `diag_priv.py`, `diag_fcfs.py` |
| Plans and preregs | `docs/EXPERIMENT_PLAN_Z_COORDINATION.md` (claims, gates, phases), `docs/PREREGISTRATION.md` (draft), `docs/NIGHTLY_RUNBOOK.md`, `docs/reports/<date>/PIPELINE*_PREREG.md` |
| Reports | `docs/reports/2026-11-28` (night 1), `-28b` (P2), `-29` (P3/P4), `-30` (P5), `2026-12-01` (P6, P0), `2026-12-02` (P7, diag, coarse, p9, p10), `2026-12-03` (P8) |
| Results | `results/P4..P10/<stage>/<layout>/<arm>/seed_<s>/` with `config.json`, `summary.json`, `episode_metrics.csv`, `eval_<split>_trained/episodes.csv`, `probe_*`; `decisions.json` and `pipeline.log` per pipeline. Gitignored; legacy night-1 dirs are force-tracked |

**Run-dir semantics.** A run dir is one (arm, seed). The training split is `tune` in screens and `id` in confirmations. Arm flag strings live in `pipeline7.SCREEN_ARMS` / `GATE_ARMS` and are listed in `FILE_MAP.md` §4.

---

## 9. Dated notes (12-11; folded into §1, §2 and §5 above)

### 12-11 R7 (train length, SC10RW val, seeds 0–2)
24k episodes: QMIX 0.865, MAPS-Q 0.898 (gap +0.033; at 12k it was +0.067). Rule → keep 12k. Longer training narrows the gap; not a lever for MAPS.

### 12-11 C3b (SC8RW confirmatory, maps_sched_q, seeds 40–49) — FIRST CLEAN WIN
eval_id SR 0.924; beats VDN .761, QMIX .827 (+0.097, p_Holm 1e-4), MAPPO .786, IPPO .758, central PPO .276 — all significant (Holm). Holds on eval_all (+0.088) and eval_val (+0.094) vs QMIX. On SC10RW (C3a) the same recipe ties QMIX (+0.022 n.s.). Open goal: SC10RW (and SC12RW).

### 12-11 R8 (aux targets, val, seeds 0–2) → R9 launched
q_both (order + FCFS-scheduler aux) is the best arm: SC10RW 0.923 (vs QMIX H 0.808 and maps_q 0.875), SC8RW 0.925, with tight seed spread. The sched target alone is unstable. q_both is the SC10RW candidate (disclosed deviation: rule clauses conflicted). R9: QMIX gets 12 more configs on SC10RW (equal budget, 21 vs 22). The winner faces q_both in C4 (SC10RW, fresh seeds, sequential rule).

### 12-11 R9 (equal-budget QMIX tuning, SC10RW val)
Tuned QMIX (target update 100) reaches 0.908 vs old config 0.808. The MAPS q_both lead shrinks to +0.015 on 3 seeds. The earlier 10-car "QMIX gap" partly reflected under-tuned QMIX. C4 (q_both vs tuned QMIX + 4 baselines, fresh seeds 50+, sequential rule) launched.
