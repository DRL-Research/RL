# Scenario search: plan and pre-registration (living document)

Started 2026-12-04 ~14:50 on branch `scenario-search` (worktree `RL-ss`, from maps-q aaf1460 + the E6 branch merged for the observation-clip fix).

## Goal
- **Find scenarios where global information clearly matters to a learner.** The criterion is the gate below, measured before any MAPS run.
- **On those scenarios, test whether MAPS-Q beats the original paper's baselines.** The baselines are IPPO, MAPPO, VDN, QMIX, central PPO and IDM, plus the strong references kept from the resubmission (VDN-full, VDN-priv, TarMAC, CommNet and the E5 FCFS rule).

## How scenarios are chosen (disclosure, kept for the paper)
- **The search is deliberate:** we are looking for settings where infrastructure information should matter, because the paper's claim is conditional on that.
- **Every candidate and every round is listed here before it runs,** whether it passes or not, and the paper reports the full list.
- **MAPS results never decide which scenarios are kept.** Only the gate does (privileged vs own-state learners), and the gate never involves MAPS.
- **Confirmation follows selection.** Scenarios that pass are confirmed on fresh seeds before the MAPS comparison. The final comparison uses held-out configs (eval_id), all configs (eval_all) and new jittered or new-seed episodes.

## Finding 0 (12-04 ~14:45): the legacy observation clip hid information on every layout
- **What the check showed:**
  - In 95–100% of episodes on SC, SCH, SCR, SC4R, SC4H and SC6, at least one car spawns beyond the ±100 m position clip; the largest spawn distance is 111–171 m.
  - Every episode reaches speeds above the ±20 m/s velocity clip; cars cruise at up to 30 m/s.
  - So own-state and global inputs were both partly saturated. Script: `scratchpad clipcheck.py`, reproduced in the R1 report.
- **Fix:** a new layout family `<base>W` with the clip widened to ±200 m / ±30 m/s, with the same configs, manifests (renamed), hidden context and jitter. Base layouts are untouched, so old results stay reproducible.
- **New layout `SC6R`/`SC6RW`:** 6 controlled cars, no background, every car's arrival jittered U[−40, +30] m. Own state therefore says nothing about the other five cars' timing.
- **FCFS rule:** now reads the clip from the environment.

## Round R1: gate screen (plan `R1.json`)
- **Layouts:** SCW, SCHW, SCRW, SC4W, SC4HW, SC4RW, SC6W, SC6RW.
- **Arms:** own-state VDN (`egof`) and privileged VDN (`egof`, `--sense-radius inf`, every car's state). Each runs in two configs:
  - **A:** the P10 default: lr 1e-3, ε-decay 450, hidden 128, target 50.
  - **B:** the E4 best privileged config: lr 3e-3, ε-decay 900, hidden 256, target 25.
- **Budget:** both arms get the same 2 configs. 3 seeds (0–2), 3600 episodes, tune_train → eval_val.
- **Gate per layout:** best-config privileged mean minus best-config own mean. "Best" is the max of the 2 configs, applied symmetrically.
  - **G3:** gap ≥ 0.15 and the seed-bootstrap 95% CI lower bound > 0.
  - **G4:** best own ≤ 0.80.
- **Descriptive extras:**
  - FCFS (global information) and IDM (own and leader only) rules on eval_val, giving the information value for a planner;
  - sensing-radius curves later.
- **Decision after R1:**
  1. **Layouts that pass** are confirmed with 5 fresh seeds (10–14) at their best configs. A layout must pass again on fresh seeds.
  2. **If none passes,** the next round targets the bottleneck R1 points to. Information-limited points to more cars, more jitter or less sensing; learning-limited points to a larger budget or a better learner. That round is written here before it runs.

## Rounds log
(append below: round, time, what ran, result, decision)

### R1b (added 12-04 16:15, before any learner result on it): SC8RW gate
- **What it is:** 8 controlled cars, no background, every arrival jittered U[−40, +30] m, wide clip. Pool built by `build_conflict_pool_n.py`: 16 bases × 4 rotations.
- **Run:** same arms, configs, seeds and gate as R1 (plan `R1b.json`).
- **Already known (rules on eval_val):** FCFS 0.981, IDM 0.350. A planner with global information gains about +0.63 over the own-and-leader rule. This is the largest information value of any layout so far.
- **Partial R1 note** (3-car layouts, read before this was added): on SCW / SCHW, own-state VDN reaches 0.83–1.00 with the wide clip, and privileged information adds nothing (gap −0.09 / +0.01). This is why the larger layouts are being added.

### R1c (added 12-04 ~18:00, before any learner result on it): SC10RW and SC12RW gate
- **What it is:** 10 and 12 controlled cars, no background, U[−40, +30] m arrival jitter, wide clip. Same pool builder (`build_conflict_pool_n.py`). Of 300 candidates, 225 (SC10) and 265 (SC12) fail both always-go and always-yield; 16 bases × 4 rotations each. `tests/test_many_car_layouts.py`: 19 passed.
- **Run:** same arms, configs, seeds and gate as R1 (plan `R1c.json`).
- **Rules on eval_val:** SC10RW FCFS 0.963 / IDM 0.163; SC12RW FCFS 0.838 / IDM 0.088.
- **Interim R1 note (67/96 jobs, read before this was added):** no 3–4-car layout passes. The privileged VDN is often *below* the own-state VDN (SC4W −0.12, SC4RW −0.07), while the rules show large information value. That points to the flat-MLP privileged learner being learning-limited, not to the information being useless.

### R2 (added 12-04 ~18:20, before any attention-learner result): attention-learner gate
- **Why:** the interim R1 shows the flat-MLP privileged VDN is learning-limited: it is often *below* own-state VDN, while the rules show the information is worth +0.5 to +0.8 SR on 6–12 cars. Per the R1 decision rule, a learning-limited bottleneck gets a better learner.
- **New learner, `--worker-arch attn`:** a permutation-invariant per-car Q-net. It runs a 2-layer transformer (width 64) over the own token and the sensed neighbour tokens, masks empty slots, and adds an MLP head. Commit with this entry. Smoke test on SC8RW: 40 episodes, train, eval and reload OK. The own-state version has no neighbour tokens, so it is an MLP on the own token.
- **Run (plan `R2.json`):** layouts SC6RW, SC8RW, SC10RW, SC12RW; arms own_attn_A/B and priv_attn_A/B with the R1 configs A/B; seeds 0–2; 3600 episodes; tune → val.
- **Gate (analysis `R2g.json`, symmetric):** best of {own_A, own_B, own_attn_A, own_attn_B} vs best of {priv_A, priv_B, priv_attn_A, priv_attn_B}, using the R1/R1b/R1c VDN arms of the same layout. Same G3/G4. Each side gets 4 configs.
- **MAPS is not run before this gate is read.**

### R1 result (12-04 18:19, all 96 jobs, eval_val, 3 seeds)
| layout | best own | best priv | gap [95% CI] | G3 | G4 | pass |
|---|---:|---:|---|---|---|---|
| SCW | 1.000 (B) | 0.907 (B) | −0.093 [−0.167, +0.000] | no | no | no |
| SCHW | 0.833 (A) | 0.846 (B) | +0.012 [−0.025, +0.056] | no | no | no |
| SCRW | 0.793 (B) | 0.811 (B) | +0.019 [−0.011, +0.041] | no | yes | no |
| SC4W | 0.917 (A) | 0.800 (A) | −0.117 [−0.183, −0.017] | no | no | no |
| SC4HW | 0.728 (A) | 0.828 (A) | +0.100 [+0.078, +0.128] | no | yes | no |
| SC4RW | 0.780 (A) | 0.705 (A) | −0.075 [−0.115, −0.035] | no | yes | no |
| **SC6W** | 0.683 (A) | 0.850 (A) | **+0.167 [+0.083, +0.250]** | yes | yes | **yes** |
| SC6RW | 0.767 (A) | 0.825 (A) | +0.058 [+0.043, +0.082] | no | yes | no |

- **Decision (per rule 1):** SC6W goes to confirmation. Plan `R1conf.json`: own_A vs priv_A, fresh seeds 10–14, same gate.
- **Reading:** with 3 cars, own state is enough. The information gap opens at 6 cars. Config A beats B for the privileged learner everywhere except SCRW.

### M1 (added 12-04 ~18:30): MAPS-vs-baselines tuning screen on SC6W (plan `M1.json`)
- **Status:** tuning screen, not a confirmatory test. It runs in parallel with R1conf. If R1conf fails, SC6W is dropped whatever M1 shows.
- **Arms:** 3 seeds (0–2), 3600 episodes, tune → val. Every learner uses own-state `egof` except central PPO.
  - **MAPS:** 4 variants: broadcast z (the E4 M2_plain config); attention Master + per-agent z; the same + `--master-aux 0.1`; the same + attention Workers.
  - **VDN:** configs A/B (reused from R1 own_A/B, same seeds and flags) + attention-worker A/B.
  - **QMIX:** configs A, B, C (P6-tuned lr 1e-4), D.
  - **MAPPO and IPPO:** 4 (lr, entropy) configs each.
  - **Central PPO:** 2 configs. It is a global-state reference, not an own-state baseline.
- **Selection:** each method is represented by its best config on eval_val. The confirmatory comparison (pre-registered after M1) uses that one config per method on fresh seeds (≥5), with eval_id, eval_all and jittered episodes.

### Interim reads (12-04 22:55)
- **R1b (SC8RW, flat VDN gate, 3 seeds): fails.** +0.085 [−0.010, +0.181]; own 0.675, priv 0.760.
- **R1conf (SC6W, fresh seeds, 4/5 done):** +0.312 [+0.213, +0.400]; own 0.625, priv 0.938. Passing.
- **R2 (attention gate, 3 seeds, the 4 non-attention arms still to merge in R2g):** SC8RW passes on the attention arms alone (+0.265 [+0.012, +0.573]). SC6RW, SC10RW and SC12RW are positive but wide (+0.14 to +0.20, CIs include 0). Attention config A >> B.
- **M1 (SC6W, 40/66 jobs):** MAPS best 0.750 (attention per-agent z); QMIX up to 0.78–0.90 (1–2 seeds); privileged VDN 0.85–0.94. The M1 MAPS config has a Master lr of 3e-5, so the Master barely trains.

### M1b (added 12-04 22:55, before M1 finished): extra configs (plan `M1b.json`)
- **MAPS:** 4 configs at config A (lr 1e-3; the Master lr equals the lr unless stated; z of 8 or 16).
- **VDN, QMIX, MAPPO and IPPO:** 2 more configs each.
- **Tuning budget after M1 + M1b:** MAPS 8 configs; VDN, QMIX, MAPPO and IPPO 6 each; central PPO 2. This asymmetry is disclosed. The final comparison uses one config per method chosen on eval_val.

### R1conf result (12-04 23:05, 5/5 fresh seeds 10–14): **SC6W confirmed**
- own_A 0.630, priv_A 0.930, gap **+0.300 [+0.220, +0.380]**; G3 and G4 pass.
- SC6W is the first pre-gated, confirmed scenario where global information clearly matters to a learner. It is the primary layout for the MAPS comparison.

### R1c and R2g results (12-04 23:15; R2 at 46/48 jobs, the last 2 are SC12RW priv_attn)
Symmetric gate with the best of 4 configs per side (flat A/B + attention A/B), 3 seeds:

| layout | best own | best priv | gap [95% CI] | pass |
|---|---|---|---|---|
| SC6RW | own_A | priv_A | +0.058 [+0.043, +0.082] | no |
| SC8RW | own_B | priv_attn_A | +0.140 [+0.046, +0.233] | no (G3 0.15) |
| SC10RW | own_B | priv_A | +0.096 [+0.006, +0.185] | no |
| SC12RW | own_attn_A | priv_attn_B | +0.140 [−0.088, +0.317] | no |

- **Decision:** none of the jittered many-car layouts passes. SC6W stays the only confirmed layout.
- **Reading:** the planner information value on these layouts is large (FCFS − IDM = +0.6 to +0.8), but with 3600 episodes no learner, privileged or not, exceeds ~0.82. They are learning-limited. A follow-up with a larger budget could reopen them; it is not run now.

### R3 (added 12-04 23:25, before any learner result on these layouts): SC8W and SC10W gate
- **Why:** SC6W, the no-jitter wide layout, passed with a large margin, while every jittered layout fell short. R3 tests whether the no-jitter pattern generalises to more cars, to get a second confirmed scenario.
- **New layouts:** `SC8W`, `SC10W` and `SC12W`. They use the SC8/10/12 pools with no arrival jitter and the wide clip (manifests via `make_hidden_manifests.py`).
- **Rules on eval_val:** SC8W FCFS 1.000 / IDM 0.313; SC10W 0.938 / 0.125; SC12W 0.563 / 0.000. SC12W is not gated, since even the global planner fails 44%.
- **Arms:** flat A/B and attention A on each side (3 configs per side, symmetric); 3 seeds; same G3/G4. A layout that passes goes to a 5-fresh-seed confirmation, as SC6W did.

### M1 done, M1b at 33/36 (12-05 00:27): SC6W screen, eval_val, 3 seeds
- **Best config per method:**
  - MAPS: mA_bcast8 **0.867** (VDN mixer, lr 1e-3, broadcast z of 8).
  - QMIX: qmix_A 0.850; qmix_E 0.817.
  - VDN: vdn_F 0.767.
  - MAPPO: 0.533. IPPO: 0.467. Central PPO: 0.367.
  - Privileged VDN reached 0.85 (R1) and 0.93 (R1conf).
- **Reading:**
  - MAPS adds about +0.10 over its own base learner, VDN.
  - It only ties QMIX, the strongest own-state baseline.
  - The PPO family is far behind (0–0.53).
  - The M1 MAPS config (Master lr 3e-5) is clearly worse than config A, where the Master trains at lr 1e-3.

### M1c (added 12-05 00:30, before any result on it): MAPS on the QMIX mixer (plan `M1c.json`)
- **MAPS:** 3 configs with `--mixer qmix` at config A: broadcast z 8, broadcast z 16, attention per-agent z 8.
- **QMIX:** 3 more configs (target 25, lr 5e-4, attention worker).
- **Tuning budget after M1c:** MAPS 11 configs, QMIX 9, VDN 6, MAPPO 6, IPPO 6, central PPO 2. Disclosed.

### M1c result (12-05 01:54, SC6W, 3 seeds): own-state QMIX closes the SC6W gap
- **Results:**
  - **QMIX:** qmix_H (lr 5e-4) **0.933**; qmix_attnA 0.833; qmix_G 0.817.
  - **MAPS on the QMIX mixer:** 0.80 / 0.80 / 0.75.
- **SC6W screen summary:**
  - Best own-state QMIX is 0.933, equal to privileged VDN (0.930 in R1conf).
  - Best MAPS is 0.867 (VDN mixer), so MAPS does not beat QMIX on SC6W.
- **Reinterpretation, recorded honestly:**
  - The SC6W gate compared *VDN* learners only, so its +0.30 gap measures what VDN cannot learn from own state.
  - SC6W has no arrival jitter, so the schedule is deterministic per config. A strong own-state learner (QMIX, whose mixer sees the state during training) can memorise it. Global information is then needed in training but not in execution.
  - **Lesson for every later gate:** the own side must include QMIX.
- **SC6W is kept as a documented case** of "information matters for VDN but not for QMIX". It is not the primary MAPS scenario.

### R3 result (12-05 01:54, 3 seeds): no pass
- **SC8W:** +0.167 [−0.062, +0.354].
- **SC10W:** +0.250 [−0.125, +0.562]. Both CIs include 0; seed variance is very large.

### R4 (added 12-05 02:00, before any result on it): jittered layouts with a 4× budget (plan `R4.json`)
- **Why:** execution-time information can only be necessary when arrivals are hidden and random, as in the jittered `RW` layouts. There, planner information value is large (FCFS − IDM +0.45 on SC6RW, +0.63 on SC8RW), but every learner plateaued at ≤0.82 with 3600 episodes.
- **Design:**
  - **Layouts and budget:** SC8RW and SC6RW, 12 000 episodes, 3 seeds, tune → val.
  - **Gate:** the own side includes QMIX: best of {VDN A, QMIX H} vs best of {VDN A, attention VDN A, QMIX H}, all with `--sense-radius inf` on the privileged side. G3/G4 unchanged.
  - **MAPS arms in the same round:** VDN mixer z 8 at config A; QMIX mixer z 8 at config H. They are **not** part of the gate.
  - **Rule:** a MAPS result counts only on a layout whose gate passes, and is then re-tested on fresh seeds.

## R4 interim (12-05 04:25, 21/42 jobs) and R5 pre-registration
- **R4 SC8RW (eval_val, 2–3 seeds):** own VDN 0.696, own QMIX 0.802 (seeds 0.66 / 0.93 / 0.82), priv VDN 0.765, priv attention VDN 0.822, priv QMIX 0.869, MAPS-VDN 0.752, MAPS-QMIX 0.853. Gap +0.067 [−0.056, +0.206]: **gate fails** on SC8RW even at 12 000 episodes. SC6RW still running.
- **Reading:** the own-state side still reaches 0.80, and privileged learners stay far below the FCFS planner (1.0). The bottleneck is how well a learner turns global state into a schedule, not the information itself.
- **R5 (architecture screen, SC8RW, seeds 0–2, 12 000 episodes, tune → val), queued alongside R4:** can a Master built to schedule close the gap to FCFS? Arms (all `--mixer qmix` config H unless noted, attention Master, per-agent z 8):
  - `pa_qmix`: no aux;
  - `pa_qmix_aux01` / `pa_qmix_aux1`: `--master-aux` 0.1 / 1.0. The self-supervised target is each car's arrival-order rank and the time gap to the car ahead, both computed from the current global state, with no expert and no future;
  - `pa_vdn_aux1`: VDN config A + aux 1.0.
- **Comparison (exploratory):** against R4's own QMIX H, priv QMIX H and MAPS-QMIX 8 on the same seeds and split.
- **Decision rule, fixed now:** if the best R5 arm's mean is ≥ R4 own QMIX H + 0.10, run a confirmatory comparison (fresh seeds 10–19; train id; eval id, all + val) of that config against VDN, QMIX, MAPPO, IPPO and central PPO with Holm correction, privileged learners as references. The claim tested there would be "MAPS beats the baselines on SC8RW". The scenario was chosen after R1–R4, and that will be disclosed.

## R4 final and R5 results (12-05 07:08)
- **R4 SC8RW (3 seeds, eval_val):**
  - own VDN 0.696, own QMIX 0.802;
  - priv VDN 0.765, priv attention VDN 0.833, priv QMIX 0.867;
  - MAPS-VDN 0.752, MAPS-QMIX 0.833.
  - Gap +0.065 [−0.054, +0.200]: **fails**.
- **R4 SC6RW:**
  - own VDN 0.788, own QMIX 0.830;
  - priv VDN 0.822, priv attention VDN 0.843, priv QMIX 0.880;
  - MAPS-VDN 0.830, MAPS-QMIX 0.852.
  - Gap +0.050 [+0.033, +0.067]: **fails** G3 (size) and G4 (own 0.83 > 0.80).
- **The gate failed on every layout in R1–R4.** No layout shows a privileged-minus-own-state learner gap ≥ 0.15 once QMIX is on the own side.
- **R5 SC8RW (3 seeds, eval_val):**

  | arm | SR | per seed |
  |---|---:|---|
  | `pa_qmix` (no aux) | 0.769 | |
  | `pa_qmix_aux01` | 0.867 | |
  | `pa_qmix_aux1` | 0.844 | |
  | **`pa_vdn_aux1`** | **0.902** | 0.881 / 0.888 / 0.938 |

  - **Readings:**
    - The arrival-order auxiliary loss adds about +0.08–0.10 over the same Master without it.
    - The best arm exceeds every privileged learner (best: priv QMIX 0.867).
  - **Decision rule:** the best arm minus R4 own QMIX H is 0.9021 − 0.8021 = +0.100, exactly at the threshold, so the rule triggers C1. It met the threshold with zero margin, and the write-up will say so.

## C1 pre-registration (confirmatory, written before any C1 job)
- **Claim tested:** on SC8RW, the scheduling MAPS (`maps_sched` = R5 `pa_vdn_aux1`) has a higher success rate than each original-paper learning baseline.
- **Design:** fresh seeds 10–19 (n = 10 per arm); 12 000 episodes; train `id_train`; evaluate eval_id (primary), eval_all and eval_val.
- **Baselines (Holm family, 5):** VDN (config A), QMIX (config H), MAPPO and IPPO (config B), central PPO (config A). All are own-state `egof` except central PPO.
- **References (descriptive):** privileged QMIX, the same MAPS without aux (ablation), and broadcast-z MAPS-QMIX.
- **Test:** primary − baseline, seed bootstrap (B = 20 000), one-sided; Holm at α = 0.05 within each split. Primary split: eval_id. eval_all and eval_val are secondary.
- **Disclosures:**
  - SC8RW was chosen after R1–R4, and `maps_sched` after the R5 screen on seeds 0–2.
  - Tuning budget: MAPS 15 configs; QMIX 9; VDN 6; MAPPO 6; IPPO 6; central PPO 2.
  - The PPO configs were tuned on SC6W at 3600 episodes, not on SC8RW.
  - The auxiliary target (arrival-order rank and time gap from the current global state) is a hand-chosen inductive bias. It is computed from the state only, with no expert and no future.

## C1 results (12-05 16:53; 90/90 jobs; seeds 10–19; primary − baseline, seed bootstrap; Holm over 5 baselines)

| split | maps_sched | VDN | QMIX | MAPPO | IPPO | central PPO | priv QMIX (ref) | MAPS no aux (ref) | MAPS bcast QMIX (ref) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **eval_id (primary)** | **0.859** | 0.791 | 0.814 | 0.726 | 0.671 | 0.233 | 0.853 | 0.799 | 0.808 |
| eval_all | 0.864 | 0.780 | 0.820 | 0.713 | 0.645 | 0.245 | 0.855 | 0.794 | 0.813 |
| eval_val | 0.861 | 0.774 | 0.824 | 0.703 | 0.623 | 0.256 | 0.865 | 0.794 | 0.800 |

- **eval_id (primary): the claim is confirmed against all 5 baselines after Holm.**

  | baseline | maps_sched − baseline [95% CI] | p (Holm) |
  |---|---|---:|
  | VDN | +0.068 [+0.024, +0.109] | 0.005 |
  | QMIX | +0.046 [+0.001, +0.089] | 0.023 |
  | MAPPO | +0.134 [+0.020, +0.287] | 0.011 |
  | IPPO | +0.189 | < 0.001 |
  | central PPO | +0.626 | < 0.001 |

- **eval_all:** all 5 significant (QMIX +0.044 [+0.004, +0.083], p_Holm 0.016).
- **eval_val:** 4 of 5. QMIX +0.037 [−0.008, +0.081], p_Holm 0.052, is **not** significant.
- **Honest reading:**
  - The margin over tuned own-state QMIX is small (≈ +0.04), and its CI lower bound is close to 0.
  - MAPS equals privileged QMIX (+0.007, n.s.). So on SC8RW, global information (by either route) is worth ≈ +0.04 over own-state QMIX.
  - The arrival-order auxiliary loss is what makes MAPS work: +0.060 over the same Master without it.
  - Larger margins come against VDN, MAPPO, IPPO and central PPO.

## C2 pre-registration (out-of-sample replication on SC10RW; written before any C2 job)
- **Purpose:** test whether C1 survives on a layout that was **not** used to pick the config. Every arm's flags are copied unchanged from C1, with no tuning on SC10RW.
- **Design:** SC10RW (10 controlled cars, jitter U[−40, 30] m); fresh seeds 20–29; 12 000 episodes; train id; eval id (primary), all, val.
- **Arms:** the same as C1 minus the broadcast-MAPS reference.
- **Test:** same as C1, Holm over the 5 baselines, primary split eval_id.
- **Known about SC10RW beforehand:**
  - It was in R1b, R1c and R2g as a gate layout (3600 episodes, VDN and attention VDN only; gap +0.096, failed).
  - No MAPS or QMIX was ever run on it.

## C2 results (SC10RW, seeds 20–29, 12 000 episodes; read 2026-12-06)
- **Primary (eval_id), MAPS − arm, seed bootstrap, Holm over 5:**
  - VDN +0.233 [+0.174, +0.285], significant.
  - **QMIX −0.014 [−0.063, +0.031], p_Holm 0.73, NOT significant.**
  - MAPPO +0.364, significant.
  - IPPO +0.486, significant.
  - central PPO +0.743, significant.
  - **The C1 claim of beating all 5 baselines does not replicate on 10 cars: MAPS ties QMIX.**
- **eval_all:** QMIX +0.007, n.s. **eval_val:** QMIX +0.028, n.s. The other 4 are significant on both.
- **Success rate on eval_id:**

  | arm | SR | sd over seeds |
  |---|---:|---:|
  | MAPS | 0.855 | 0.071 |
  | QMIX | 0.869 | 0.035 |
  | VDN | 0.622 | – |
  | MAPPO | 0.491 | – |
  | IPPO | 0.369 | – |
  | central PPO | 0.112 | – |
  | priv QMIX (ref) | 0.784 | – |
  | MAPS no-aux (ref) | 0.714 | – |

- **Collision rate on eval_id:**

  | arm | collision |
  |---|---:|
  | MAPS | 0.145 |
  | QMIX | 0.131 |
  | VDN | 0.378 |
  | priv QMIX | 0.216 |
  | no-aux | 0.287 |

- **Censored travel time on eval_id (steps):**

  | arm | travel time |
  |---|---:|
  | MAPS | 14.62 |
  | QMIX | 15.32 |
  | VDN | 19.26 |
  | priv QMIX | 17.07 |
  | no-aux | 17.39 |

  No timeouts.
- **MAPS per-seed SR:** .938 .725 .919 .806 .756 .906 .888 .888 .869 .856. Two weak seeds (.725 and .756). QMIX ranges .81 to .92. Descriptive only; no seed exclusion.
- **What did replicate:**
  1. The message matters more as N grows. VDN is MAPS with z = 0: +0.068 on 8 cars and +0.233 on 10 cars.
  2. The arrival-order aux matters more: +0.060 on 8 cars and +0.141 on 10 cars.
  3. MAPS now beats privileged QMIX: +0.071 [+0.022, +0.118]. On 8 cars it was +0.007.
  4. MAPS has the lowest travel time.
- **Honest reading:**
  - Own-state QMIX's monotonic mixer recovers the coordination on SC10RW without any global input to the agents. The "global info beats every baseline" claim is therefore layout-dependent (SC8RW yes, SC10RW tie).
  - The strongest replicated claim is relative to the matched controls (VDN = no message; no-aux). It is not a claim of absolute superiority over QMIX.
  - **Obvious untested arm:** MAPS with a QMIX mixer and the arrival aux (R5 tested pa_qmix without per-agent aux only). It is the natural next test, and it would be a new config choice made after seeing C2, so it must be disclosed as post-hoc.

## R6 pre-registration (post hoc screen after C2; written before any R6 job)
- **Why:** on SC10RW, own-state QMIX ties the scheduling MAPS, which uses a VDN mixer. Question: does the scheduling Master plus a QMIX mixer beat own-state QMIX? **This config is chosen after seeing C2 and will be disclosed as post hoc.**
- **Prior evidence:** pa_qmix_aux1 (lr 5e-4) scored 0.844 vs pa_vdn_aux1 0.902 on SC8RW in R5 (3 seeds). So the QMIX mixer was not better on 8 cars.
- **Design:** SC10RW and SC8RW; seeds 0–2 (selection seeds, never confirmatory); 12 000 episodes; train tune, eval val.
- **Arms:**
  - qmix_H (own-state reference)
  - pa_vdn_aux1 (= C1/C2 maps_sched)
  - pa_qmix_aux1 at lr 5e-4
  - pa_qmix_aux1 at lr 1e-3
- **Decision rule:**
  - **Trigger:** let B be the best pa_qmix arm by SC10RW mean. If B − qmix_H ≥ +0.03 on SC10RW and B ≥ pa_vdn_aux1 − 0.02 on SC8RW, run confirmatory C3. C3 pits B against the same 5 baselines on SC10RW and SC8RW, with fresh seeds 30–39 and 40–49, the C1 test and Holm.
  - **Otherwise:** log a negative result. Next candidates are an aux on own-state QMIX, and TarMAC/CommNet on both layouts.

## R6 results (12-06 07:56; val, seeds 0–2)

| layout | own QMIX H | pa_vdn_aux1 (current MAPS) | pa_qmix_aux1 lr 5e-4 | pa_qmix_aux1 lr 1e-3 |
|---|---:|---:|---:|---:|
| SC10RW | 0.808 | 0.806 | **0.896** | 0.875 |
| SC8RW | 0.802 | 0.902 | 0.844 | **0.950** |

- Per-seed values, SC10RW:
  - lr 5e-4: .863 .894 .931
  - lr 1e-3: .850 .863 .913
  - QMIX: .831 .819 .775
- Per-seed values, SC8RW:
  - lr 5e-4: .906 .838 .788
  - lr 1e-3: .938 .944 .969
- **The pre-registered rule as written did NOT trigger.** B, the best pa_qmix arm by SC10RW mean, is lr 5e-4. It clears SC10RW (+0.088 ≥ 0.03) but fails the SC8RW condition (0.844 < 0.902 − 0.02).
- **Deviation (disclosed):** lr 1e-3 meets both conditions: SC10RW +0.067 over QMIX, and SC8RW 0.950 ≥ 0.882. Its SC10RW mean is only 0.021 below lr 5e-4 on 3 seeds. We take lr 1e-3 to C3.
  - This picks the config with a criterion that was not pre-registered (best on both layouts rather than best on SC10RW).
  - The selection uses seeds 0–2 only. C3 uses fresh seeds and keeps the C1 test, so the confirmatory test itself remains valid. The config choice is post hoc.

## C3 pre-registration (written before any C3 job)
- **Primary:** `maps_sched_q` = the scheduling MAPS with a QMIX mixer, lr 1e-3. All other flags are as in C1.
- **C3a:** SC10RW, seeds 30–39. **C3b:** SC8RW, seeds 40–49. 12 000 episodes, train id, eval id (primary), all and val.
- **Baselines:** VDN, QMIX, MAPPO, IPPO and central PPO, with flags unchanged from C1/C2.
- **References:** privileged QMIX, and the C1 scheduling MAPS (VDN mixer).
- **Test:** seed bootstrap, one-sided, Holm over the 5 baselines within each layout, primary split eval_id.
- **Claim if both pass:** "MAPS beats all five baselines on 8 and 10 cars", with the post-hoc config choice and the R6 deviation disclosed.
- **If C3a passes and C3b fails, or the reverse:** report per layout.

## C3 status (12-07): C3a complete, C3b stopped by the user at 45/80 jobs (C3b finished 12-11)
- **C3a (SC10RW, seeds 30–39, eval_id), maps_sched_q (QMIX-mixer scheduling MAPS) = 0.873:**
  - Beats four baselines, all significant after Holm:

    | baseline | SR | maps_sched_q − baseline |
    |---|---:|---:|
    | VDN | 0.669 | +0.204 |
    | MAPPO | 0.491 | +0.382 |
    | IPPO | 0.501 | +0.372 |
    | central PPO | 0.109 | +0.764 |

  - **QMIX 0.851: +0.022 [−0.046, +0.089], p_Holm 0.26, NOT significant.** eval_all +0.016 (n.s.), eval_val +0.009 (n.s.).
  - References:
    - priv QMIX 0.808: +0.065 [+0.014, +0.108]
    - VDN-mixer scheduling MAPS 0.863: +0.010, n.s.
  - The R6 screen's +0.067 over QMIX shrank to +0.022 on fresh seeds (regression to the mean). **On 10 cars MAPS still ties QMIX.**
- **C3b (SC8RW, seeds 40–49):** stopped at 45/80 jobs on the user's request. The analysis is not run, and partial results are not to be interpreted. Finishing it needs the remaining 35 jobs (the runner skips completed DONE jobs). *Update 12-11: resumed and finished (80/80); see "C3b results (12-11)" below.*

## Seed rule (user, 12-10) and R7 pre-registration
- **Seed rule from now on:** 3 seeds per arm. If the key contrast is not significant, add 2 seeds per arm until it is significant, up to a maximum of 10. This is sequential testing: confirmatory rounds use an O'Brien–Fleming-style alpha split, with looks at n = 3, 5, 7, 9 and 10. Concretely, a look is declared significant only at one-sided p < 0.005 for n < 10, and at p < 0.025 at n = 10. Holm over the baselines applies at every look.
- **C3b** is resumed as pre-registered (10 seeds; 35 jobs left at the time). *Done 12-11: 80/80 jobs; maps_sched_q 0.924 on eval_id beats all 5 baselines after Holm (vs QMIX +0.097 [+0.051, +0.142], p_Holm 0.0001). Full result under "C3b results (12-11)".*
- **R7 (screen, SC10RW, seeds 0–2, tune → val):** does longer training help MAPS more than QMIX?
  - Arms: maps_sched_q (C3 config) and qmix_H, both at 24 000 episodes.
  - Comparators: R6 at 12 000 episodes gave QMIX 0.808 and maps_q lr 1e-3 0.875.
  - **Rule:** if maps_q_24k − qmix_H_24k ≥ +0.05, the confirmatory recipe uses 24k episodes for **all** arms (equal budget). Otherwise it stays at 12k.

## R7 results (12-11) — training length 24k, SC10RW, seeds 0–2, eval_val
| arm | per-seed SR | mean |
|---|---|---:|
| qmix_H_24k | 0.838 0.863 0.894 | 0.865 |
| maps_q_24k | 0.906 0.931 0.856 | 0.898 |

Gap +0.033 < +0.05 → pre-registered rule: confirmation stays at **12k** episodes.
Note: both arms gain from 24k vs R6 12k (QMIX 0.808→0.865, MAPS 0.875→0.898); the MAPS lead shrinks (+0.067→+0.033). Longer training helps QMIX more, so it is not a route to separating the methods.

## C3b results (12-11) — SC8RW, maps_sched_q, seeds 40–49, confirmatory (pre-registered; resumed after pause at 45/80, no changes)
eval_id: maps_sched_q 0.924 vs VDN 0.761 (+0.163), QMIX 0.827 (+0.097 [+0.051,+0.142], p_Holm 0.0001), MAPPO 0.786 (+0.138), IPPO 0.758 (+0.166), central PPO 0.276 (+0.648). **All 5 significant after Holm.**
eval_all: vs QMIX +0.088 [+0.041,+0.133] sig. eval_val: vs QMIX +0.094 [+0.049,+0.140] sig.
References: priv QMIX 0.841 (+0.083), VDN-mixer MAPS 0.891 (+0.033 [−0.005,+0.071]).
Disclosure: recipe (QMIX mixer, lr 1e-3) was selected post-hoc in R6 (deviation from R6 rule); C3b uses fresh seeds 40–49. Run at 10 seeds under the earlier fixed-n protocol (pre-dates the sequential rule).
## R8 pre-registration (screen; branch ss-sched-aux dbf0639; written before any R8 job)
- **New, off-by-default options**, bit-identical to 5de22de with default flags (300-episode check):
  - `--aux-target sched|both`: the Master's aux head predicts the FCFS reservation scheduler's go/yield for each car. These are training-time targets only; FCFS margin 0.25 s, box 11 m (the E5-tuned values).
  - `--aux-pretrain-episodes 200`: the Master gets only aux gradients for the first 200 episodes.
  - `--aux-warmup-episodes 500`: the aux weight ramps up linearly.
- **Design:** SC10RW + SC8RW, seeds 0–2, 12 000 episodes, tune → val.
- **Arms:**
  - q_sched
  - q_both
  - q_order_pre (order aux + pretrain/warm-up)
  - q_sched_pre
- **Comparators:** R6, same seeds, split and budget, and default code identical:
  - maps_q (order, no pretrain): SC10RW 0.875, SC8RW 0.950
  - own QMIX H: SC10RW 0.808, SC8RW 0.802
- **Rule:**
  1. Let the best arm be the one with the highest mean over both layouts. It goes to confirmation if it is ≥ R6 maps_q − 0.01 on both layouts and ≥ QMIX + 0.05 on SC10RW.
  2. If no new arm beats R6 maps_q on SC10RW by ≥ +0.02, keep the C3 recipe.
- **Disclosure:** the sched target uses a hand-built scheduler as a training-time teacher. Execution is unchanged: each car sees its own state plus z_i.

## R8 results (12-11) — eval_val, seeds 0–2, 12k
| arm | SC10RW per seed | mean | SC8RW per seed | mean |
|---|---|---:|---|---:|
| q_sched | .781 .563 .975 | 0.773 | .775 .856 .900 | 0.844 |
| q_both | .925 .900 .944 | **0.923** | .931 .900 .944 | **0.925** |
| q_order_pre | .869 .888 .925 | 0.894 | .900 .725 .950 | 0.858 |
| q_sched_pre | .863 .919 .925 | 0.902 | .944 .938 .819 | 0.900 |
Comparators (R6): maps_q 0.875 / 0.950; QMIX H 0.808 / 0.802.

**Rule outcome.** The best arm is q_both (mean 0.924). Clause 1 is met on SC10RW (0.923 ≥ 0.865 and ≥ QMIX + 0.05) but missed on SC8RW (0.925 < 0.940). Clause 2 does not fire: q_both beats R6 maps_q on SC10RW by +0.048. The pre-registered rule did not cover this case (the clauses disagree).
**Decision (disclosed deviation):**
- SC8RW keeps the C3 recipe, which is already confirmed (C3b).
- q_both becomes the SC10RW candidate, since SC10RW is the open layout. It also fixes the weak-seed spread (SC10RW range .900–.944 vs .725–.931 before).
- The scheduler target alone is unstable (one seed at .563). It helps only when combined with the order target.

## R9 pre-registration — equal-budget QMIX tuning on SC10RW (written before any R9 job)
- **Why:** MAPS has now had 22 configs on these layouts (15 + R6 3 + R8 4), QMIX 9. R9 gives QMIX 12 more configs → 21. These are one-factor changes around qmix_H: lr, hidden size, target update, ε decay, mixer embed, updates/episode, batch, γ, plus 2 combos. See R9.json.
- **Design:** SC10RW, seeds 0–2, 12k episodes, tune → val. Comparator: qmix_H R6 0.808 (same seeds, split and code).
- **Rule:** the best QMIX config by SC10RW val mean (qmix_H included) is QMIX's arm in confirmatory C4.
- **C4 (pre-registered here):**
  - Arms:
    - q_both (primary).
    - 5 baselines: VDN, MAPPO, IPPO and central PPO as in C3, plus QMIX = the R9 winner.
    - References: priv QMIX and maps_sched_q (C3 recipe).
  - Data: SC10RW, fresh seeds 50+, eval_id primary.
  - Test: one-sided seed bootstrap, Holm over the 5.
  - Sequential seed rule: looks at n = 3, 5, 7, 9, 10; significant only at p < 0.005 for n < 10 and p < 0.025 at n = 10.
  - Stop for all baselines at the first look where all 5 are significant, or at n = 10.

## R9 results (12-11) — QMIX equal-budget tuning, SC10RW val, seeds 0–2
Best config: **qT_tu100** (target update every 100 episodes), 0.908 (.888 .900 .938). Next best: lr 2.5e-4 0.883, lr 1e-3 + h256 0.883, me64 0.865. Old qmix_H: 0.808.
Tuning lifts QMIX by +0.10. q_both's 3-seed lead shrinks to +0.015 (0.923 vs 0.908). The equal-budget question was material: the old QMIX config was under-tuned.
Per the R9 rule, QMIX in C4 = qT_tu100. Priv QMIX reference uses the same tu100 setting (disclosed: matched to the tuned QMIX).

## C4 launch — look 1 (n=3, seeds 50–52), SC10RW, sequential rule as pre-registered above
Look 1 (n=3, eval_id): q_both 0.879; QMIX(tuned) 0.915 (−0.035, n.s.); VDN .627, MAPPO .590, IPPO .429, central PPO .108 all sig. Refs: priv QMIX .823, C3 recipe maps_sched_q **0.942**.
Not all 5 significant → look 2: add seeds 53, 54 (n=5). Note: in these 3 seeds the C3 recipe beats q_both; R8's q_both edge did not carry over. Reported as is; primary unchanged per prereg.
Look 2 (n=5, eval_id): q_both 0.895; QMIX 0.906 (−0.011 [−0.057,+0.032], n.s.); VDN/MAPPO/IPPO/central PPO all sig (p_Holm<1e-4). Refs: priv QMIX .808 (+0.087), C3 recipe .891 (+0.004).
→ Look 3 (n=7, seeds 55–56). Compute saving (disclosed): VDN, MAPPO, IPPO, central PPO, and priv QMIX are already beaten at p≈0 and are not extended. Extra seeds run only for q_both, QMIX and the C3-recipe reference (C4_ext.json, same output dir). Holm stays over all 5, using the available seeds.
Look 3 (n=7 for q_both/QMIX/C3 ref): q_both 0.904; QMIX 0.869 (+0.036 [−0.018,+0.092], p 0.10 — needs <0.005). Other 4 still sig. → Look 4 (n=9, seeds 57–58).
Look 4 (n=9 for q_both/QMIX/C3 ref): q_both 0.901; QMIX 0.862 (+0.039 [−0.010,+0.091], p 0.060 — needs <0.005). eval_all +0.048 (p 0.023), eval_val +0.073 (p 0.0003). Other 4 still sig. C3 ref 0.899 (+0.002). → Look 5 (final, n=10, seed 59; sig at p < 0.025). Seed 59 added to C4_ext.json; to be run from the cloud env.

## C5 — pre-registered 12-11 (before any C5 job ran): SC8RW, q_both vs tuned QMIX, sequential
- **Why:** both 8-car confirmations (C1, C3b) used the old QMIX config (target update 50). R9 showed that config is ≈0.10 under-tuned on 10 cars. C5 asks whether the 8-car win survives the tuned QMIX.
- **Claim tested:** on SC8RW, q_both (the C4 primary: attention Master, per-agent z 8, QMIX mixer, order + scheduler-decision aux) has a higher eval_id success rate than each of VDN, QMIX (R9-tuned, target update 100), MAPPO, IPPO and central PPO.
- **Plan:** `C5.json`. Arms and flags copied from C4. References (descriptive, no correction): privileged QMIX (tu100) and the C3 recipe `ref_maps_sched_q` (the recipe confirmed on SC8RW in C3b). Fresh seeds 60–69 (C4 uses 50–59). 12 000 episodes, train id, eval id (primary), all, val.
- **Disclosures:** q_both and the tuned QMIX config were both selected on SC10RW (R8, R9), not on SC8RW; the QMIX tuning is transferred unchanged. R8 had q_both 0.925 vs C3 recipe 0.950 on SC8RW (3 selection seeds); the primary is q_both anyway, so one method is tested on both layouts.
- **Sequential rule (unchanged from C4):** looks at n = 3, 5, 7, 9, 10; a contrast is significant only at one-sided bootstrap p < 0.005 for n < 10 and p < 0.025 at n = 10; Holm over the 5 baselines at every look. Stop at the first look where all 5 are significant, else report n = 10.
- **Execution (compute deviation, disclosed; does not change the test):** to save wall-clock time in parallel cloud sessions, q_both, QMIX and the C3-recipe reference run all 10 seeds at once; VDN, MAPPO, IPPO, central PPO and privileged QMIX run seeds 60–62 only (they were beaten at p≈0 in every earlier round) and get extended only if not significant at look 1. Looks are analysed in order on the first n plan seeds only (`ss_confirm.py --look n`), and the result is the first look that crosses its threshold. Seeds beyond the stopping look are reported as descriptive. 45 jobs in 12 shards of ≤4 (`C5.json` "shards"; `scripts/cloud_shard.sh`).
## C6 pre-registration — SC12RW confirmation (12-11 22:20 UTC, written before any C6 job)
- **Why:** the planned 12-car confirmation after C4 (RESEARCH_STATE "After C4"). SC12RW has only been run in the R1c/R2 gates (seeds 0–2, 3600 episodes). No MAPS or QMIX config was tuned on SC12RW; all configs are carried over unchanged from C4.
- **Plan `C6.json`:** identical to C4 except layout SC12RW and seeds 50–59 (fresh for SC12RW). Arms: q_both (primary); baselines VDN, QMIX = R9-tuned qT_tu100, MAPPO, IPPO, central PPO; references priv QMIX (tu100) and maps_sched_q (C3 recipe). 12 000 episodes, train split id, evals id/all/val, eval_id primary.
- **Test:** unchanged from C4. One-sided seed bootstrap, Holm over the 5 baselines. Looks at n = 3, 5, 7, 9, 10; significant only at p_Holm < 0.005 for n < 10 and < 0.025 at n = 10. Stop for all baselines at the first look where all 5 are significant, or at n = 10.
- **Compute saving (as in C4, decided now):** VDN, MAPPO, IPPO, central PPO and priv QMIX run seeds 50–54 (n = 5). Seeds 55–59 run only for q_both, QMIX and maps_sched_q. A light baseline not significant at look 2 gets seeds 55+ added then.
- **Parallel cloud shards (disclosed):** 14 shards of ≤4 jobs (`shards` in C6.json), run as separate 4-core cloud sessions with `bash scripts/cloud_shard.sh docs/reports/2026-12-04/ss/C6.json K`. Seeds 55–59 start before looks 1–2 are read. This does not change the test: each look uses only the first n plan seeds (`ss_confirm.py --look n`), and the decision for a look is recorded here before the next look's table is made. If the round stops early, the later seeds are reported separately as post-stop data and not used for the test.

## R10cm pre-registration — CommNet / TarMAC equal-budget tuning on SC10RW (12-11 ~22:30 UTC, written before any R10cm result)
- **Why:** reviewer gap R-6. CommNet and TarMAC (learned peer-to-peer messages, `src/baseline/comm.py`, VDN mixer, own-state `egof` input, message size 4) were last run on SCH (P9/P10) and never in the scenario search.
- **Design (plan `R10cm.json`, 18 shards of 4 jobs):** SC10RW, seeds 0–2, 12 000 episodes, tune → val, the same seeds, split and budget as R9.
- **Arms:** 12 configs per method, mirroring R9's 12 QMIX configs. Base = R9's winning QMIX agent settings (lr 5e-4, ε-decay 450, hidden 128,128, target update 100). One-factor changes: target 50, lr 1e-3, lr 2.5e-4, hidden 256, ε-decay 1000, 4 updates/episode, batch 256, γ 0.98, plus the comm-specific message size 8, 2 communication rounds, and both. (R9's mixer-embed variant has no counterpart: the comm learners use a VDN mixer.)
- **Rule:** for each method, the config with the highest SC10RW val mean over seeds 0–2 is that method's arm in any later confirmatory comparison. No new code; all flags already existed.
- **Descriptive comparators (same seeds, split, budget):** R9 tuned QMIX 0.908, R8 q_both 0.923.
- **Disclosure:** CommNet/TarMAC get 12 configs each vs MAPS 22 and QMIX 21. Their earlier P9/P10 tuning used a different setup and is not counted.

## R11h pre-registration — matched-hierarchy controls for q_both (claims C1/C2), SC10RW screen (12-11 ~22:30 UTC, written before any R11h job)
- **Why:** the scenario-search evidence for claim C1 ("z is necessary") is MAPS vs VDN, which is not a matched control for q_both (QMIX mixer, attention Master, aux targets). This screen trains the same q_both net with the channel removed or broken.
- **Design (plan `R11h.json`, 3 shards):** SC10RW, seeds 0–2, 12 000 episodes, tune → val. Arms: q_both (rerun: also gives checkpoints for eval-time interventions), `qb_zero` (`--z-override zero`: Master and aux still train, Workers get z ≡ 0), `qb_randproj` (frozen random Master), `qb_shuffled` (z from another episode's state, train and eval).
- **Reading rule (screen, not confirmatory):** if q_both − best control ≥ +0.03 on val, run a confirmatory matched-control round on fresh seeds (see `2026-12-11-hierarchy-retest-plan.md`). If not, report that on SC10RW the gain does not need an episode-specific z.
- **Eval-time interventions (C2):** on the q_both reruns, evaluate with `--proto-plan zero` and `random` on eval_val (descriptive).

## C5 results (12-12) — SC8RW, q_both vs tuned QMIX, seeds 60–69, sequential (pre-registered above)
All 45 jobs ran as 12 parallel cloud shards. Shards were killed by container restarts several times; jobs restarted after 01:52 UTC used checkpoint/resume (bit-identical to an uninterrupted run, `tests/test_ckpt_resume.py`), and earlier killed jobs restarted from scratch with the same seed. Tables: `results/SS/C5/tables_look{3,5,7,9,10}.md` (their "sig" column uses 0.05; the decision below applies the look thresholds).
- **Look 1 (n=3, eval_id):** q_both 0.925; tuned QMIX 0.848 (+0.077 [−0.025, +0.156], p_Holm 0.037, needs < 0.005, not significant). VDN 0.775, MAPPO 0.567, IPPO 0.654, central PPO 0.263: all p_Holm < 1e-4. → continue.
- **Look 2 (n=5, eval_id): STOP — all 5 baselines significant.** q_both 0.934; QMIX 0.818, **+0.116 [+0.044, +0.176], p_Holm 0.0011 < 0.005**. VDN +0.159, MAPPO +0.367, IPPO +0.280, central PPO +0.671 (n=3 each, p_Holm < 1e-4). Holds on eval_all (vs QMIX +0.098, p 0.0010) and eval_val (+0.085, p 0.0001).
- **References (descriptive):** privileged QMIX (tu100) 0.848 (q_both +0.086); C3 recipe 0.920 (q_both +0.014 [−0.016, +0.047], n.s.).
- **Seeds past the stopping look (descriptive, already run in parallel):** n=10 q_both 0.936 vs QMIX 0.812, +0.124 [+0.081, +0.162]; C3 recipe 0.924.
- **Reading:** the 8-car win survives the R9-tuned QMIX. The tu100 setting tuned on 10 cars does not help QMIX on 8 cars (0.812 here vs old config 0.827 in C3b, different seeds). q_both and the C3 recipe are equal on 8 cars, so the 8-car claim does not depend on the scheduler-decision aux.

## Remaining rounds move to the Mac (12-12 ~10:40 UTC, before any C6, R10cm or R11h result)
- **Why:** cloud capacity ran out; no C6, R10cm or R11h job had finished anywhere. Gil (12-12): heavy compute runs on the Mac from now on.
- **How:** `scripts/nightly/mac_queue.py` runs the plans' shards on one machine (9 parallel jobs, checkpoint every 500 episodes) in this order: C6 seeds 50–54 → C5_ext → R11h → R10cm. Plans, arms, seeds and tests are unchanged.
- **C6:** seeds 55–59 (shards 10–13) are queued only if look 2 (n = 5) does not stop the round, i.e. after looks 1–2 are read. Stricter than the cloud plan above; the test is unchanged. All C6 jobs run on the Mac. The 4 stub folders left by the killed cloud shard 11 (job.json/config.json only, no results) were removed.
- **C5_ext (plan `C5_ext.json`):** VDN, MAPPO, IPPO and central PPO get seeds 63–69 (28 jobs) so every C5 arm has n = 10 for the Welch t-test re-analysis. The sequential C5 decision (stopped at look 2) is unchanged. These jobs run on the Mac; the other C5 jobs ran in the cloud.

## C6 look 1 (12-12 16:30 UTC, n = 3, seeds 50–52, eval_id) — continue
- q_both 0.796; QMIX (tu100) 0.794, **+0.002 [−0.113, +0.140], p_Holm 0.49, not significant** (rule needs < 0.005). VDN +0.317 (p_Holm 0.011, not significant at < 0.005), MAPPO +0.296 (p_Holm < 0.0001), IPPO +0.538 and central PPO +0.773 (both p_Holm < 0.0001). Significant at this look: MAPPO, IPPO, central PPO.
- Reference: privileged QMIX 0.715 (q_both +0.081); C3 recipe 0.860 (q_both −0.065, n.s.).
- **Decision: continue** to look 2 (n = 5, seeds 53–54 still to run). Stop rule (pre-registered): stop when all 5 baselines are significant at p_Holm < 0.005. QMIX is the blocker and is far from significant at n = 3 (eval_all +0.039, eval_val +0.025). Seeds 55–59 stay queued only if look 2 does not stop.
- Tables: `results/SS/C6/tables_look3.md`, `analysis_look3.json`.

## C6 results (12-14, SC12RW, all 55 jobs complete) — q_both vs tuned QMIX: not significant at the pre-registered final look
Looks on the pre-registered sequence (n = 3, 5, 7, 9, 10; eval_id; one-sided seed bootstrap; Holm over the 5 baselines). Tables: `results/SS/C6/tables_look{3,5,7,9,10}.md`.
- **Look 1 (n=3):** q_both 0.796; QMIX 0.794, p_Holm 0.49. Continue.
- **Look 2 (n=5):** q_both 0.836; QMIX 0.789, +0.047 [−0.054, +0.154], p_Holm 0.19. VDN, MAPPO, IPPO and central PPO are significant (all p_Holm < 0.0001). Stop rule not met (QMIX). Continue.
- **Look 3 (n=7):** QMIX 0.795, +0.039 [−0.038, +0.121], p 0.17. Continue.
- **Look 4 (n=9):** QMIX 0.801, +0.051 [−0.015, +0.119], p 0.065. Continue.
- **Look 5 (n=10, final, p < 0.025):** QMIX 0.805, **+0.047 [−0.012, +0.109], p 0.061: not significant.** q_both 0.853; ref priv QMIX 0.698 (q_both +0.155); C3 recipe 0.847 (q_both +0.006, n.s.).
- The light baselines have n = 5 only, as the plan allows: they were significant at look 2, so no extra seeds were needed.
- **Decision:** the claim "q_both beats the tuned own-state QMIX on SC12RW" is **not** confirmed under the pre-registered test. The point estimate favours q_both (+0.05), but its CI includes zero. The four light baselines are significantly below q_both. The round is reported as a non-confirmation of the QMIX comparison; the paper wording must not claim a 12-car win over tuned QMIX.
- Seeds 50–59 were all run; the 12-car result is final.

## R12sym screen result (12-14, val, seeds 0–2): sanity gate FAILED, C7 tuned arms paused
- Winners by the pre-registered rule: q_both → `qb_upe4` (0.954), QMIX → `qx_qb256` (0.871).
- **Gate:** `qb_base` mean 0.800, below the 0.85 threshold, so the pre-registered rule pauses C7 (the tuned-config fill and shards 10–19). R8 and R9 reference values were 0.923 and 0.908 for the same settings. The gap is unexplained and must be looked at before any C7 tuned arm is run.
- Not run: C7 shards 10–19 (pending the gate decision). C7 shards 0–9 (the fixed reference arm) are not affected by the gate.
## R12sym + C7 pre-registration — why QMIX ties on 10 cars, and a fair follow-up (12-13 ~21:50 UTC, written before any R12sym or C7 job)
- **Why:** on SC10RW, tuned QMIX ties q_both (C4 final +0.035, p 0.075). Analysis (doc "Why tuned QMIX ties MAPS on 10 and 12 cars"): both methods' good seeds sit at 0.91–0.96 next to the hand-built scheduler's 0.963; the gap is 3/10 QMIX seeds that collapse (~0.77); 10 seeds give ~35% power at +0.035. q_both never got R9's target-update knob (+0.10 for QMIX). Exploratory: training-time arrival over the whole run favours q_both by +10.5 points on SC10RW (C4 summaries), +7.9 for the order-only recipe. C4's result stands unchanged; nothing below re-reads it.
- **Machines:** BGU cluster (Gil, 12-13), no SLURM time limit. Code: branch `claude/project-thread-nwv9yx` (snapshot hook `MAPS_SNAPSHOT_AT`, eval-time `MAPS_JITTER_LO/HI`, both env vars, so training is unchanged; `tests/test_ckpt_resume.py::test_snapshot_leaves_training_unchanged`).
- **R12sym (screen, plan `R12sym.json`, 78 jobs, 20 shards):** SC10RW, seeds 0–2, 12 000 episodes, tune → val. q_both gets R9's 12 one-factor changes on its own base (lr 1e-3, target update 50): lr 5e-4, lr 2.5e-4, hidden 256, lr 5e-4 + hidden 256, target 20, target 100, ε-decay 1000, mixer embed 64, 4 updates/episode, batch 256, γ 0.98, hidden 256 + target 100. QMIX gets 12 new configs around its R9 winner (lr 5e-4, target 100): target 150, 200; lr 1e-3, 2.5e-4, 7.5e-4; ε-decay 250, 1000; mixer embed 64; 1 and 4 updates/episode; batch 256; γ 0.98. Both bases rerun on the cluster. Config totals after R12sym: MAPS 34, QMIX 33.
- **R12sym rule:** per method, the highest eval_val mean over seeds 0–2 among its 13 cluster configs (ties → base) becomes its C7 arm (`scripts/analysis/r12_pick.py --fill-c7`). **Sanity gate:** if the cluster's qb_base val mean is below 0.85 (R8 Mac 0.923; cf. R11h's unexplained 0.737), C7 is paused and the gap is investigated first.
- **C7 (confirmatory, plan `C7.json`):** SC10RW, fresh seeds 70–79, 12 000 episodes, train id. Arms: q_both and QMIX (R12sym winners), reference: C3 recipe (order aux only). Weights are saved at 2 000, 4 000 and 8 000 episodes and evaluated on eval_id, with the final model.
  - **Primary:** per-seed mean eval_id SR over the 4 checkpoints (2k, 4k, 8k, 12k; area under the learning curve), q_both − QMIX, one-sided seed bootstrap, sequential looks n = 3, 5, 7, 9, 10 at p < 0.005 (interim) / 0.025 (n = 10). One baseline, so Holm is the identity. Stop at the first significant look; seeds past it are descriptive.
  - **Secondary (reported, not gating):** eval_id SR at 12 000 (C4's endpoint on fresh seeds); SR at each checkpoint; eval_val.
  - **Robustness family (n = 10 only, 12 000-episode model, eval_id):** `noise2` (sensing noise σ 2 m / 1 m/s on every input), `noise5` (5 m / 2 m/s), `jit60` (arrival jitter widened from [−40, +30] m to [−60, +30] m). q_both − QMIX, Holm over the 3, alpha 0.025. Reported whatever the sign.
  - **Analysis:** `scripts/analysis/c7_analyse.py --look n`.
- **Also (diagnostic, no test):** QMIX seed-collapse read-out from training logs (C4 seeds 55–57 vs good seeds) where logs survive.

## R12sym result and C7 gate deviation (12-14 ~20:30 UTC, before any C7 q_both / QMIX job)
- **Screen (78/78, eval_val, seeds 0–2):** q_both winner `qb_upe4` (4 updates/episode) 0.954; QMIX winner `qx_qb256` (batch 256, target 100) 0.871. Bases on the cluster: qb_base 0.800, qx_base 0.779. Table: `results/SS/R12sym/tables.md`.
- **Sanity gate failed** (qb_base 0.800 < 0.85). **Deviation, disclosed:** C7 proceeds with the pre-registered winners. Reasons: (1) QMIX's base fell by the same amount on the same seeds and platform (0.779 vs R9 Mac 0.908; q_both −0.123, QMIX −0.129), so this is a seed-0–2 draw on this platform, not a q_both-specific deficit; (2) qb_base seeds 1 and 2 reproduce R11h's cluster q_both values and training summaries exactly (0.725 / 0.800), so R11h's low values were the same seed draws, not a resume artifact; (3) cluster q_both on seeds 3–9 averages 0.921 vs Mac 0.914 (matched-control thread). All C7 arms run on the cluster, so the comparison stays within one platform. Recorded in `C7.json` (`gate_override`).
- **Caveat:** best-of-13 on 3 seeds is optimistic for both winners (screen leads shrink on fresh seeds, §3.2 item 9). C7's fresh seeds are the test.
- **C7 reference arm (shards 0–9, done):** order-only recipe eval_id 0.928 at 12k (n = 10); descriptive.

## C7 gate held by Gil (12-14 20:29 UTC); R12gate diagnostic (written before any R12gate job)
- **Gil:** hold C7's tuned arms until the gate is explained. The gate deviation above is **withdrawn**; C7 shards 10–19 stay unsubmitted.
- **Known so far:** cluster q_both (R11r_bgu, same flags, seeds 3–9) val 0.921 vs Mac (R11r_mac) seeds 3–9 0.908 and seeds 0–9 0.914. Cluster seeds 0–2: R11h and R12sym qb_base give identical values on seeds 1–2 (0.725, 0.800), so these are deterministic cluster outcomes, not resume artifacts. Mac seeds 0–2: R8 0.923, R11r_mac 0.923.
- **R12gate (plan `R12gate.json`, 14 jobs):** qb_base and qx_base, seeds 3–9, cluster, tune → val, R12sym flags and code.
- **Cross-machine evaluation (eval only):** cluster qb_base seeds 0–2 models evaluated on the Mac, and Mac R11r_mac q_both seeds 0–2 models evaluated on the cluster, on eval_val. Also report each R12sym/R11r_bgu job's node and CPU model.
- **Reading (set now):** (a) if the models keep their scores on the other machine and the 10-seed cluster qb_base mean is ≥ 0.85, the 0.800 is a training draw on seeds 0–2; the gate's purpose (detect a cluster-wide q_both deficit) is met and Gil decides on C7. (b) If a model's score changes with the machine it is evaluated on, evaluation is machine-dependent; fix that before any cluster result is compared with a Mac result. (c) If seeds 0–2 ran on a different CPU type from seeds 3–9, training is node-dependent; pin C7 to one node type. In every case C7 compares arms run on the same machines only.

## More seeds, CommNet/TarMAC in C7, C4/C6 extensions (12-14 ~21:10 UTC, before any job named here)
Gil (12-14): run all proposed runs, add seeds, run everything possible tonight. Cluster, AMD cpu128 nodes for every arm of a comparison, no time limit.
- **C7 amended before any q_both / QMIX C7 job:** seeds 70–99 (30). Primary looks n = 10, 20, 30 at one-sided 0.005 / 0.005 / 0.025 (replaces 3, 5, 7, 9, 10). Robustness family read at n = 30. The reference arm already ran on seeds 70–79 (descriptive).
- **C7 secondary family, CommNet and TarMAC:** R10cm winners by its rule: CommNet `cn_msg8_r2` (val 0.785), TarMAC `tm_lr1e3` (val 0.804). Same snapshots and shifts as the other arms. q_both − CommNet and q_both − TarMAC on auc_id and on eval_id at 12k, Holm over the 2 per endpoint, alpha 0.025, at n = 30. The primary contrast is unchanged.
- **C7 shard map (`C7.json` shard_index):** 0–9 ref 70–79 (done); 10–19 q_both + QMIX 70–79 (held for R12gate); 20–39 CommNet + TarMAC 70–89 (tonight, 40 jobs); 40–49 CommNet + TarMAC 90–99 (after 20–39); 50–69 q_both + QMIX + ref 80–99 (held for R12gate).
- **C4x (`C4x.json`, SC10RW, seeds 100–119, 40 jobs) and C6x (`C6x.json`, SC12RW, seeds 60–79, 40 jobs):** extensions asked for by Gil. **C4 and C6 are not re-read; their final looks stay the confirmatory results.** Each extension is a separate fixed-n replication on fresh seeds: q_both vs tuned QMIX, flags copied unchanged, eval_id primary, original one-sided seed bootstrap, alpha 0.025, no interim looks. Pooled C4+C4x (n = 30) and C6+C6x (n = 30) are reported as descriptive only. Disclose that the extensions were run after C4/C6 were known to be ties.

## R13hp pre-registration — q_both vs QMIX under random tuning (12-14 ~21:25 UTC, before any R13hp job)
- **Why:** in the R12sym screen (exploratory, selection data) q_both's 13 configs averaged 0.893 on eval_val and QMIX's 13 averaged 0.785; 5/39 q_both runs vs 16/39 QMIX runs fell below 0.80. That is a robustness-to-tuning hypothesis, not a test. R12sym is not re-read; R13hp tests it on fresh seeds and fresh configs drawn from one shared space. Gil (12-14): run everything possible tonight.
- **Plan `R13hp.json`, generated by `scripts/analysis/r13hp_draw.py` (deterministic, draw seed 20261214), committed before any job.** SC10RW, 12 000 episodes, train id, evals id/all/val, fresh seeds 200–201. K = 12 configs; each knob drawn independently and uniformly from: lr {2.5e-4, 5e-4, 7.5e-4, 1e-3}, target update {20, 50, 100, 150, 200}, hidden {128,128; 256,256}, ε-decay {250, 450, 1000}, γ {0.98, 0.99}, batch {128, 256}, updates/episode {1, 2, 4}, mixer embed {32, 64}. Both methods get the same 12 draws. MAPS-only flags stay at the C4/C7 values (attention Master, per-agent z 8, QMIX mixer, aux 1.0 both), so MAPS gets no extra freedom. 48 jobs, 24 shards (one config, both methods, one seed).
- **Primary:** per config, d = mean eval_id SR over the 2 seeds (q_both) − same (QMIX); statistic = mean of d over the 12 configs; one-sided bootstrap over configs (10 000 resamples), p = P(mean ≤ 0), alpha 0.025, fixed n, no interim look. Only complete configs enter; the primary is read only when all 12 are complete. If jobs fail, they are rerun with the same flags and seed; no config is dropped or redrawn.
- **Descriptive only (no claim):** eval_all, eval_val, per-run share below 0.80, median and IQM, training arrival, best config per method. Analysis: `scripts/analysis/r13hp_analyse.py`.
- **Machines:** BGU cluster, AMD EPYC 7702P (`--constraint=cpu128`) for every job, no time limit, 4 CPUs per task.
- **Reading:** a significant result supports "q_both is less sensitive to hyperparameters than QMIX on SC10RW" (expected score under random tuning), not "q_both beats tuned QMIX". Reported whatever the sign, next to C4, C4x and C7.

## R12gate result (12-15 ~12:00 UTC) — read by the rule set on 12-14
- **(a) Evaluation:** all 6 cross-machine evals (3 cluster models on the Mac, 3 Mac models on the cluster) match their home-machine scores exactly. Evaluation is not machine-dependent.
- **10-seed cluster means (eval_val):** qb_base 0.850 (seeds 0–2 0.800, 3–9 0.871, incl. seed 9 at 0.613); qx_base 0.785. Mac q_both (R11r_mac, seeds 0–9) 0.914.
- **(c) Training is node-dependent:** the same config and seed on different cluster nodes gives different runs. R11r_bgu (Intel) vs R12gate on seeds 3–9: 0.921 vs 0.871; seed 9 0.906 vs 0.613, with different training curves. R12gate itself ran on mixed nodes (seeds 3–6 cpu128, 7–8 Intel, 9 cpu256). On the AMD cpu128 nodes only: qb_base 0.876 (seeds 0–6), qx_base 0.756.
- **Reading:** the 0.800 was run-to-run training variance on these seeds and nodes, not a q_both-specific cluster deficit. qb_base meets the 0.85 gate at 10 seeds (0.850), and QMIX's base is lower on the same nodes. Per rule (c), every C7 arm runs on cpu128 only (already the case for CommNet/TarMAC). C7's q_both/QMIX release is Gil's decision.

## C8 pre-registration — 12-car rematch with the tuned winners (12-15 ~12:20 UTC, before any C8 job)
- **Why:** C6 / C6x use the original configs. On SC12RW the scheduler teacher behind q_both's aux reaches only 0.838, and the order-only recipe did better there (C6 interim 0.834–0.860). Gil (12-15) approved a 12-car round with the lessons applied.
- **Design (plan `C8.json`, 60 jobs, one job per shard):** SC12RW, fresh seeds 100–119, 12 000 episodes, train id, cluster AMD cpu128 only. Arms: q_both = `qb_upe4` and QMIX = `qx_qb256`, each method's SC10RW R12sym winner carried over unchanged (neither method is tuned on 12 cars); reference = C6's order-only recipe.
- **Primary:** auc_id (eval_id SR averaged over 2k / 4k / 8k / 12k) q_both − QMIX, one-sided seed bootstrap, looks at n = 10 and 20, alpha 0.005 / 0.025. **Secondary:** eval_id at 12k; q_both vs order-only (descriptive). No robustness shifts (speed).
- **Analysis:** `python scripts/analysis/c7_analyse.py --plan docs/reports/2026-12-04/ss/C8.json --look n`.

## C7f, C8f, C9 pre-registration — every baseline at 8, 10 and 12 cars (12-16 ~09:30 UTC, before any job named here)
- **Why:** Gil (12-16) wants every baseline in the 8 → 10 → 12-car charts on the same footing as MAPS. C7 has no VDN/MAPPO/IPPO/central PPO; C8 has none of those and no CommNet/TarMAC; no tuned 8-car round exists. Gil approved a sequential, smaller version of the fill plan. **C7f and C8f are written after C7 and C8 were read (disclosed); they are add-on families and do not change C7's or C8's primary, robustness or CommNet/TarMAC results.**
- **Plans:** `C8f.json` (SC12RW, seeds 100–109: CommNet, TarMAC, VDN, MAPPO, IPPO, central PPO; 60 jobs max), `C7f.json` (SC10RW, seeds 70–79: VDN, MAPPO, IPPO, central PPO; 40 max), `C9.json` (SC8RW, fresh seeds 120–129: q_both, QMIX, CommNet, TarMAC, VDN, MAPPO, IPPO, central PPO; 80 max). 12 000 episodes, train id, evals id/val, snapshots at 2k/4k/8k (as C7/C8). Configs copied unchanged: q_both `qb_upe4`, QMIX `qx_qb256`, CommNet `cn_msg8_r2`, TarMAC `tm_lr1e3`, light baselines = the original-paper flags used in C4–C6 (identical in all three). No method is tuned on 8 or 12 cars.
- **Comparator:** C8f → C8's q_both on all 20 seeds; C7f → C7's q_both on all 30 seeds; C9 → its own q_both on all 10 seeds, run in the first batch.
- **Endpoint:** auc_id (per-seed mean eval_id SR over 2k/4k/8k/12k), comparator − arm, one-sided seed bootstrap (`ss_confirm.boot`). Secondary: eval_id at 12k and per checkpoint, descriptive.
- **Sequential rule:** looks at n = 3, 5, 7, 9, 10 (first n plan seeds), one-sided alpha 0.005 / 0.005 / 0.005 / 0.005 / 0.025. Holm over the round's family (C8f 6, C7f 4, C9 7 = all non-q_both arms, as C5). At each look active arms use their first n seeds, stopped arms keep the p of their stopping look; an active arm stops (significant) when p_Holm < alpha. At n = 10 an arm not below 0.025 is not significant. Batches are submitted per look, only for arms still running (`batches` in each plan; `scripts/analysis/seq_fill_analyse.py --plan P --look n` prints `next_shards`).
- **Machines:** BGU cluster AMD EPYC 7702P only (`--constraint=cpu128`), no time limit, no `--nice`. The comparators of C7f/C8f also ran on cpu128.
- **Expected cost:** ~67 jobs (light baselines stop at n = 3; CommNet/TarMAC and C9 QMIX at n = 3–5); worst case 180.
- **Caveats (to disclose):** arms that stop at n = 3 have wide CIs and a slightly inflated gap (stopping on large gaps); they support "MAPS beats X", not its exact size. The seed bootstrap at n = 3 is coarse and this rule's false-positive rate exceeds the nominal level (12-12 simulation); irrelevant for gaps of 0.2+, reported anyway. C9 is not a re-read of C5; C5 ran on other machines and is not pooled with C9.

## Final round of reviewer gaps: C7c, H1, top-ups, C8R/C9R, Z1 + C7z (12-17 ~12:00 UTC, before any job named here)
Gil (12-17): run steps 1–5 of the infographic's "What to run next" in parallel on the cluster. Gil chose (12-17 11:16 UTC) the fresh-seed confirmatory version of step 1. Machines for every job: BGU cluster AMD EPYC 7702P only (`--constraint=cpu128`), no time limit, no `--nice`, one job per task, 2 CPUs per task. Every comparison stays on cpu128 (all comparators below were trained there).
- **Step 1, C7c (`C7c.json`, confirmatory, claim C1 "the message is necessary"):** SC10RW, fresh seeds 70–79, C7's q_both flags (qb_upe4) with the channel broken: `qb_zero` (`--z-override zero`), `qb_randproj` (frozen random Master), `qb_shuffled` (z from another episode). Primary: auc_id, C7's q_both on all 30 seeds − control, one-sided seed bootstrap, sequential looks n = 3, 5, 7, 9, 10 at 0.005 / … / 0.025, Holm over the 3 (the C7f rule; `seq_fill_analyse.py`). Expected 9 jobs, worst 30. The R11h +0.03 bar is reported against the point estimates but is not the test. R11h / R11h10 are not re-read.
- **Step 2, H1 (`scripts/analysis/hier_confirm.py`, eval-only):** the protocol's hierarchical bootstrap (seeds resampled per arm, the 16 eval_id scenarios resampled jointly, reps collapsed per cell; as `compare.py`) on every confirmatory contrast already read: C7 (vs QMIX; vs CommNet/TarMAC), C8 (vs QMIX), C7f, C8f, C9, each at the seeds its round read and with its own endpoint (auc_id primary, 12k secondary), one-sided, Holm within family, alpha 0.025. Reported next to the seed-bootstrap results whatever it shows; it does not overturn a pre-registered read, but a contrast that loses significance is flagged in the paper. Needs the per-episode `episodes.csv` files that stay on the cluster.
- **Step 3, top-ups (`C7ft.json`, `C8ft.json`, `C9t.json`, 34 jobs):** every fill baseline gets plan seeds 4–5 (C7f 73–74, C8f 103–104, C9 123–124), written into the fill rounds' folders. Descriptive only: the sequential tests stay as read at n = 3.
- **Step 4, robustness on 8 and 12 cars (`C9R.json`, `C8R.json`, eval-only):** C7's three shifts (noise2, noise5, jit60 on eval_id, 12k model) on C8's q_both and QMIX (20 + 20 seeds) and C9's q_both (10) and QMIX (seeds 120–124, two of them from the C9t top-up). q_both − QMIX, one-sided seed bootstrap, Holm over 3 per layout, alpha 0.025 (`robust_analyse.py`). C9's QMIX has only 5 seeds; disclosed.
- **Step 5a, C7z (claim C2, "the message is used", eval-only):** on C7's 30 q_both models, eval_id with z set to zero, z random, z latency 1/2/4 steps and z loss 25%/50% (new eval-only code in this commit: `eval_job --z-latency/--z-loss-p` for maps_q; training is unchanged, the defaults are off). Per seed trained − intervention, one-sided bootstrap, Holm over 7, alpha 0.025. C2 holds if both zero and random are significant; latency/loss are dose-response.
- **Step 5b, Z1 probes (`scripts/analysis/zprobe.py`, eval-only):** on the q_both models of C7 (seeds 70–79), C8 (100–109) and C9 (120–129): per step and present, active car, ridge probes (λ = 1, standardised, 5-fold by episode) predicting the car's arrival rank, time gap to the previous arrival and the scheduler's go/yield call from (a) its own 4 Worker features, (b) z_i, (c) both. Read-out: per-seed gain (c) − (a) (R² for rank/gap, balanced accuracy for go), one-sided seed bootstrap vs 0, Holm over the 3 targets per layout, alpha 0.025. A significant gain means z carries information about the other cars that the car cannot see itself.

## C6 results (12-14, SC12RW, all 55 jobs complete) — q_both vs tuned QMIX: not significant at the pre-registered final look
Looks on the pre-registered sequence (n = 3, 5, 7, 9, 10; eval_id; one-sided seed bootstrap; Holm over the 5 baselines). Tables: `results/SS/C6/tables_look{3,5,7,9,10}.md`.
- **Look 1 (n=3):** q_both 0.796; QMIX 0.794, p_Holm 0.49. Continue.
- **Look 2 (n=5):** q_both 0.836; QMIX 0.789, +0.047 [−0.054, +0.154], p_Holm 0.19. VDN, MAPPO, IPPO and central PPO are significant (all p_Holm < 0.0001). Stop rule not met (QMIX). Continue.
- **Look 3 (n=7):** QMIX 0.795, +0.039 [−0.038, +0.121], p 0.17. Continue.
- **Look 4 (n=9):** QMIX 0.801, +0.051 [−0.015, +0.119], p 0.065. Continue.
- **Look 5 (n=10, final, p < 0.025):** QMIX 0.805, **+0.047 [−0.012, +0.109], p 0.061: not significant.** q_both 0.853; ref priv QMIX 0.698 (q_both +0.155); C3 recipe 0.847 (q_both +0.006, n.s.).
- The light baselines have n = 5 only, as the plan allows: they were significant at look 2, so no extra seeds were needed.
- **Decision:** the claim "q_both beats the tuned own-state QMIX on SC12RW" is **not** confirmed under the pre-registered test. The point estimate favours q_both (+0.05), but its CI includes zero. The four light baselines are significantly below q_both. The round is reported as a non-confirmation of the QMIX comparison; the paper wording must not claim a 12-car win over tuned QMIX.
- Seeds 50–59 were all run; the 12-car result is final.

## R12sym screen result (12-14, val, seeds 0–2): sanity gate FAILED, C7 tuned arms paused
- Winners by the pre-registered rule: q_both → `qb_upe4` (0.954), QMIX → `qx_qb256` (0.871).
- **Gate:** `qb_base` mean 0.800, below the 0.85 threshold, so the pre-registered rule pauses C7 (the tuned-config fill and shards 10–19). R8 and R9 reference values were 0.923 and 0.908 for the same settings. The gap is unexplained and must be looked at before any C7 tuned arm is run.
- Not run: C7 shards 10–19 (pending the gate decision). C7 shards 0–9 (the fixed reference arm) are not affected by the gate.

## TX + TXp pre-registration — zero-shot transfer across car counts (12-17 ~12:30 UTC, before any TX evaluation or TXp job)
- **Why:** reviewers R1-R3 (R-15, R-16) ask for clean transfer and scalability numbers. Gil approved (12-17 11:10 UTC) testing every transfer direction; plan discussed in doc "Plan: transfer across car counts and a second geometry".
- **Code (this branch):** `MAPS_TRANSFER=1` in `src.baseline.common.load_policy` loads only the execution nets (per-car Q-net / actor, plus the attention Master); the QMIX mixer and MAPPO critic, which depend on the training car count and are unused when acting, are skipped. The attention Master keeps its trained number of rows (`AttnMaster.model_slots`, from the checkpoint) and the env's rows are zero-padded up to it (an all-zero row = a car that has left, as in training). `MAPS_MODEL_SLOTS=M` trains a Master with M rows on fewer cars. Checks: native training is bit-identical with the variable unset; a native model evaluated with `MAPS_TRANSFER=1` on its own layout gives the identical episodes.csv sha256.
- **TX (eval only, plan `TX.json`, runner `scripts/analysis/transfer_eval.py`):** every source run's final 12k model, evaluated on the target layout's eval_id (primary) and eval_all (secondary), 160 / 640 episodes. Family **down** (18 contrasts): 12→10 and 12→8 from C8 (q_both, QMIX, seeds 100–119) and C8f (CommNet, TarMAC, VDN, MAPPO, IPPO, seeds 100–102); 10→8 from C7 (q_both, QMIX, CommNet, TarMAC, seeds 70–99) and C7f (VDN, MAPPO, IPPO, seeds 70–72). Family **up** (12 contrasts): 8→10 and 8→12 from TXp (q_both, 12-row Master, seeds 130–139) and C9 (QMIX, CommNet, TarMAC, VDN, MAPPO, IPPO, seeds 120–122). Central PPO cannot transfer (fixed global actor); the native 8-row C9 q_both cannot go up.
- **Primary:** target eval_id SR, q_both − arm, one-sided seed bootstrap (`ss_confirm.boot`), Holm within each family, significant if p_Holm < 0.025. One look at full n: every model exists before evaluation, so no sequential looks. **Secondary (descriptive):** eval_all; transfer cost = transferred q_both − native q_both at the target size (C7 / C9 / C8), 95% CI; TXp's own 8-car score vs C9 q_both (padding cost).
- **TXp (plan `TXp.json`, 10 jobs, 5 shards × 2 jobs):** SC8RW, fresh seeds 130–139, C9's q_both flags unchanged plus `MAPS_MODEL_SLOTS=12`, snapshots 2k/4k/8k, evals id, val. Run with `ss_confirm.py --shard K --ncores 2`.
- **Machines:** BGU cluster AMD EPYC 7702P only (`--constraint=cpu128`), no time limit, no `--nice`. Every source round also trained on cpu128.
- **Caveats (to disclose):** baselines from the fill rounds have 3 seeds (their rounds stopped at n = 3), where the seed bootstrap understates uncertainty; arms from different source rounds have different seeds (unpaired test). Row i of the Master always meant car i, whose starting arm differs across the 8-, 10- and 12-car configurations; a drop in q_both's transfer would be reported as a property of the design.

## D8 / D10 / D12 pre-registration: second geometry, the double intersection (2026-12-17)

Gil approved the second-geometry plan (12-17 11:10 UTC: both geometries, all car counts), chose the
double intersection first after the roundabout turned out to coordinate itself (12-17 12:02 UTC), and
left the night to my judgement (21:53 UTC). Written before any D-round job.

- **Road** "double" (highwayenv/roads.py `build_double`): two copies of the intersection's junction
  at x = ±51 m joined by an 80 m two-way connector; six outer arms (A_o0-2, B_o0/2/3). Only symmetry:
  the half-turn swapping the junctions, so each base template has 2 variants (not 4). Episode 60 s.
- **Pools** DI8 / DI10 / DI12 (scripts/build_conflict_pool_n.py, same criteria as SC8-12: always-go
  and always-yield fail, 3-75 of 100 random delay plans solve both variants; 32 templates x 2 = 64
  configs; built on the cluster, eval_manifests/DI<N>/pool_build.json). Layouts DI<N>RW = jitter
  U[-40, 30] m + observation clip 250 m / 30 m/s (farthest car ~217 m from the origin).
- **Splits** (deviation from the per-turn-combo rule, which would hold out half of every DI pool):
  eval_id = one variant of 16 random bases (16 configs x 10 reps), id_train = the other 48 configs,
  eval_val = 16 random id_train configs (tune_train 32). Same sizes as SC10RW / SC12RW.
- **Teacher / gate.** q_both's aux teacher is src/baseline/di_sched.py: one reservation box per
  junction (fcfs rules, car scheduled by the box it is in or next approaches), same-lane rule over
  all cars, and a 20 m/s speed cap that its predictions assume (without it crossing cars reach the
  second junction at ~29 m/s and cannot yield: DI8RW eval_val 0.750). Tuned on DI8RW / DI12RW
  eval_val over cap {20, 25, 30} x margin {0.5, 1.0} (box 11): chosen cap 20, margin 1.0 ->
  DI8RW 0.969, DI12RW 0.944 (gate 0.85 passed). DI10RW is checked with the same setting before D10
  is submitted; if it fails the gate, D10 is not run and that is reported.
- **Rounds** D8 (DI8RW, seeds 140-149), D10 (DI10RW, 150-159), D12 (DI12RW, 160-169): plans written by
  scripts/analysis/di_plans.py from C9.json. Arms and flags as C9 (SC10RW-tuned, no DI tuning for any
  learner; disclosed), except q_both adds `--aux-fcfs-margin 1.0` (its teacher's DI margin).
  `--master-canon` uses the half-turn (k in {0, 2}) on this road; egof's own frame rotates about the
  road centre (well defined, symmetric under the half-turn).
- **Endpoint and test** as C9: primary auc_id (mean eval_id SR over 2k/4k/8k/12k checkpoints),
  comparator q_both (10 seeds in batch 1), 7 baselines sequential at looks n = 5 (alpha 0.005) and
  n = 10 (alpha 0.025), one-sided seed bootstrap, Holm over 7. Analysis:
  `python scripts/analysis/seq_fill_analyse.py --plan docs/reports/2026-12-04/ss/D<N>.json --look L`.
- **Platform**: cluster AMD cpu128 only, no time limit, no --nice; each round on one CPU family.
