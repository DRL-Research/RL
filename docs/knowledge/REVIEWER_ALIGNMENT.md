# Experiment plan aligned with the reviews

Written 2026-12-02. Source: the three AAAI reviews (R1 = BMY2, 4/10, conf 1; R2 = vkDr, 4/10, conf 4, the most influential; R3 = AI reviewer). They were pasted on 11-27 and quoted in the session transcript.

The plan below orders experiments by **how much reviewer concern each one answers**, given what we have learned (see `RESEARCH_STATE.md`).

**How scenarios are chosen** (kept on record for every experiment):
- We design scenarios in which coordination needs information an own-state agent lacks. That is the condition under which the paper's claim can be tested at all.
- Each scenario's selection path (pre-gated or post hoc) is recorded in its prereg and in these notes.

---

## 1. Reviewer requests → evidence we have → what is still needed

| # | request (who) | evidence so far | gap → planned experiment |
|---|---|---|---|
| R-1 | **Isolate the proto-plan as the source of gains**: matched hierarchy, same trainer, budget and network (R2 W3, R3) | Same-net controls: z = 0, frozen random Master, shuffled z. **P10 (pre-registered, 20 seeds):** eval_all M2_plain − z = 0 +0.061 [+0.020, +0.104] and − frozen random Master +0.047, Holm-confirmed; held-out eval_id +0.029 [−0.039, +0.097], n.s.; z probe confirmed on both (+0.19 / +0.20). SCH chosen post hoc | **Partly answered:** the prereg rule holds (eval_all), but not on the held-out split, and only on SCH. E1 (mechanism) next; a pre-gated scenario (E6) needed to make it general. E2/E3 screened (R-2, R-5) |
| R-2 | **Direct-command hierarchy**: Master assigns per-car go/yield (R3) | **E2 run 12-02 (exploratory, val):** 1-bit per-car commands 0.731 ≈ no channel 0.722; proto-plan +0.035 [−0.006, +0.078] over commands | Held-out confirmation of M2 vs E2 in the final comparison (E4) |
| R-3 | **Uncompressed context**: same Workers, raw global state (R3) | `vdn_full`, `uncompressed`: MAPS wins under absolute obs (+0.30 to +0.44 on SCH); under egof vdn_full 0.806 ≥ MAPS 0.767 | Report both. Fold `vdn_full` into every main comparison (already in P10) |
| R-4 | **Centralized PPO, same observations and budget** (R3) | `central_ppo` on SC / SCH: 0.18 / 0.30 | Done. Keep in the final table |
| R-5 | **COPA-style coach** (closest precedent) (R3) | **E3 run 12-02 (exploratory, val):** COPA-style K = 4 0.776, K = 1 0.774 ≈ broadcast proto-plan 0.767 | Include E3 in E4; the paper can say the broadcast matches a per-agent coach at 1/N the downlink |
| R-6 | **Compare to CommNet / TarMAC** (learned communication) (R1) | P9 val: TarMAC 0.800, CommNet 0.759 vs MAPS 0.767. **P10:** TarMAC 0.819 vs M2_plain 0.792 on eval_id (−0.027 n.s.); 0.779 vs 0.802 on eval_all (+0.023 n.s.) | MAPS does not beat TarMAC. Add CommNet to the final comparison (E4) |
| R-7 | **Compare to centralized intersection management (AIM)** (R1) | **E5 done (12-04):** AIM/FCFS reservation rule on the Master's information: SC 100%, SCH 91–93%, above every learner; fixed-time light 72–82% | **Answer:** report AIM/FCFS as an upper reference that needs per-step per-car central commands; do not claim MAPS competes with centralized management. Add the rows to the paper table (scripts updated; `docs/reports/2026-12-04/e5/paper_table_with_rules.md`) |
| R-8 | **Equal tuning protocol; hyper-parameters, observation spaces, implementation sources documented** (R2 Q2) | P2 tuned baselines (6–8 points × 2 seeds); MAPS had more tuning (asymmetry); `docs/obs_spec.md` exists | **E4**: equal-budget random search per method (same trials for MAPS) on the final scenario(s), then the main comparison. Required before any "MAPS vs baselines" claim |
| R-9 | **Define "identical inputs"** (R2 Q2) | `obs_spec.md` + the information-set column in RESULTS_TABLE | Writing task: one table of what each policy sees at train and at execution time |
| R-10 | **Out-of-distribution evaluation**; main results were in-distribution only (R2 W4) | eval_id = held-out config × rotation cells (P5, P6, P10); LOTO folds (P5, P6). **P10 eval_id:** z gain over z = 0 shrinks to +0.029 (n.s., 18 cells, CI half-width 0.068); z still used (probe +0.19) | Keep eval_id primary and report it next to eval_all; it is underpowered at 18 cells, so E6 uses 20 family seeds. Add LOTO for the final arms |
| R-11 | **Statistics**: seeds as unit, no pooled Fisher, multiplicity, CIs (R2, R3) | Hierarchical bootstrap + Holm, 5–20 seeds, preregs | Done. Use it everywhere |
| R-12 | **Travel time on mismatched subsets**; SR / Coll redundant (R2, R3) | Censored travel time, timeouts as a column; collision counts any car | Done. Paper table must show censored TT and timeouts |
| R-13 | **Global state omits turning intention, so it isn't Markov** (R3) | Master input = 5 × [x, y, vx, vy, type]; no route or intention | **E6 done (gate, 12-03):** `--intent` adds each car's turn to the Master slots. On hidden-intention layouts SCI/SCIS, intention gives a full-state learner only +0.017 / +0.007 (n.s.), and own-state VDN already reaches 0.84–0.92, so the stop rule fired and no MAPS screen ran. **Answer in writing:** the omission is real, but on these layouts it costs nothing measurable (table in `REPORT_E6_GATE.md`); the code path supports intention input |
| R-14 | **Maximin objective not implemented by Eq. 6** (R3) | `return_min` via return differencing fixes the per-step min bug; team reward ≫ own reward (legacy) | Writing fix + one ablation table (return_min vs mean) on the final scenario, folded into E4 |
| R-15 | **Clean 3 → 5 transfer**: confounded with background; Master padding unclear (R1, R2, R3) | Not redone since the legacy setup | **E7**: total vehicles fixed, controlled k ∈ {3, 4, 5}, background visible vs hidden; state the exact Master tensor. Needs N-generalising Master (attention Master exists) |
| R-16 | **Scalability claims**: uplink is O(N), N_max is a hard cap (R1, R2) | — | Writing qualification; E7 supplies the numbers |
| R-17 | **Robustness**: latency, packet loss, noise, stale z (R1, R3) | **E8 done (12-04, P10 checkpoints):** held-z loss nearly free (p = 0.5 costs ≤ 0.024); latency ~0.02 SR/step, gain over no z gone by 2 steps, reversed at 4 (eval_id); Master-input noise harmless; under Worker noise MAPS degrades half as fast as the z = 0 control | **Answer:** report curves; qualify that z must arrive within ~1 step (1 s); TarMAC message loss not testable in our code. Repeat on E4 stage-F checkpoints |
| R-18 | **Failure taxonomy; what z encodes**; Fig. 4 PCA impossible for tanh (R3) | Crash-type split only | **E1 done (12-03):** z is state-specific (shuffled z −0.11 / −0.15), but it does not encode arrival order (counterfactual null, probe ≤ random projection). Failure taxonomy: every failure is a crash; M2's gain over z = 0 is mostly fewer controlled–background crashes, at h = +30. Exploratory: z tracks the hidden background shift h. **E1-h (12-04, new episodes):** z decodes the hidden background shift h (0.47 vs 0.33 chance, +0.11 over a random projection; confirmed), but Workers do not respond to it in the predicted direction and the gain does not concentrate at h = +30. **Answer:** 'z encodes hidden scene timing; we found no evidence of a who-goes-first plan or of how Workers use it'; drop the PCA figure claim |
| R-19 | **Hard layouts ~50% SR; realism** (R1) | Double intersection and roundabout **not ported** to the single-Master protocol | **E9**: port the double intersection and roundabout (the paper's Table 1 has 3 layouts). Engineering-heavy; needed for the paper's scope |
| R-20 | **Novelty vs AIM, CommNet, TarMAC, FeUdal, COPA** (R1, R3) | — | Writing, backed by R-2, R-5, R-6 and R-7 runs |
| R-21 | **Code does not match the paper** (R2) | All new numbers come from `maps-q` under protocol v1; legacy relabelled | Freeze PREREGISTRATION, consolidate branches (user decision), table → script → commit map |

---

## 2. Revised order of experiments

Each experiment is run, then written up in the knowledge folder.

| order | id | what | answers | cost | depends on |
|---|---|---|---|---|---|
| done | **E0** | **Architecture cost of MAPS without z.** Result: none; maps_q z = 0 ≡ VDN up to init, the gap was noise. C_zero_z (0.696) < VDN (0.748). Ablations isolate the cause (audit of the code paths) | R-1, R-8 (fair matched control), and the precondition for any C4 claim | ½ day + about 3 h of compute | – |
| done | P10 | held-out confirmation of z use (H1–H3). Result (12-03): H1/H2/H3 confirmed on eval_all; on held-out eval_id only H2 (probe). M2_plain ≈ vdn_full, below vdn_priv / TarMAC. SCH post hoc | R-1, R-10, R-11 | ran 12-02 20:50 → 12-03 01:10 | – |
| **done (12-03)** | E1 | mechanism: counterfactual z, probes, failure taxonomy. Only shuffled-z confirmed; no order mechanism; C_randproj z ≈ constant (weakens P10 H3 as a control) | R-18, R-1 | eval-only, 15 min on 8 cores | P10 checkpoints |
| done (screen) | E2 + E3 | direct-command and COPA-style arms (built from existing flags; E23 screen 12-02) | R-2, R-5 | ~1 day code + 1 night | E0 fix |
| **done: stop rule (no stage S)** | E6 | intention in the Master input + hidden-intention scenario (F2). Built 12-02 (RL-e6 `e6-intention`): layouts SCI/SCIS (background turns random per episode, announced only to `--intent` arms), clip fixed for these layouts. RL gate (G3/G4 + new G5 "intention itself is usable") running next to P10; stage S after P10 if a layout passes | R-13, plus a pre-gated scenario where global information matters | built in ½ day; gate overnight | – |
| **stage T done 12-04; stage F next** | E4 | equal-budget tuning per method on the final scenario(s), then main comparison (≥ 10 seeds, eval_id + LOTO) incl. CommNet, TarMAC, VDN-full, central PPO, IDM, AIM (E5) | R-3/4/6/7/8/10/14 | ~3 nights | E0, E2/E3, scenario choice |
| then | E7, E8 | clean transfer; robustness sweep | R-15/16/17 | 1 night + eval | E4 checkpoints |
| parallel | E9 | port double intersection and roundabout | R-19, paper scope | multi-day engineering | – |

---

## 3. What changed in the plan versus the plan document

- **The direct-command (E2) and COPA (E3) arms are promoted.** They are R3's explicit ask, and `EXPERIMENT_PLAN_Z_COORDINATION.md` did not list them as runs.
- **Intention in the Master input (E6)** is promoted. It answers R3's Markov critique and gives a scenario family where only the Master has the decisive information.
- **E0 (the architecture cost) is first.** Without it, every matched-control comparison has a confound: "MAPS without z" is not equivalent to VDN.
- **Porting the double intersection and roundabout (E9)** is now on the list. The paper's main table covers three layouts.
