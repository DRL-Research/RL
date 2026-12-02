# E6 pre-registration: turn intention in the Master input, on hidden-intention scenarios

Written 2026-12-02 ~21:20, **before any E6 training job ran**. Branch `e6-intention`, worktree `RL-e6`. Code commit: 496246a (env and observations) plus the gate runner committed with this file.

E6 answers reviewer R3 (R-13 in `docs/knowledge/REVIEWER_ALIGNMENT.md`):
- **The critique:** the Master's global state [x, y, vx, vy, type] omits each car's turning intention, so it is not Markov.
- **The second purpose:** E6 is also the first scenario family designed so the deciding information is held only by the infrastructure. That is the plan's family F2 ("hidden routes").

## 1. How this scenario was chosen

This record is kept for every experiment.
- **The design was planned before we saw any E6 data.** F2 has been in `EXPERIMENT_PLAN_Z_COORDINATION.md` since 11-30 and was promoted on 12-02 because reviewer R3 asked for intentions.
- **It was chosen knowing that every earlier scenario failed G3.** The usable global information there was +0.05 to +0.08 (RESEARCH_STATE §3.1). We are therefore deliberately looking for a scenario where global information matters.
- **Pre-registered gates guard against reading too much into it.** The scenario counts only if a privileged learner can use the intention (§3, G3 and G5) before any MAPS arm is trained on it. If it fails the gates, we report that.
- **Two variants are candidates, in this fixed order:** SCI, then SCIS. SCHI was built as well, but is **not** a candidate in this gate. Using it later would be labelled post hoc.

## 2. Scenario

**Base and what is new**
- **Base:** layout SC (72 conflict configs = 18 bases × 4 rotations, 3 controlled + 2 background cars) with the same manifests and splits.
- **New:** every placed background car follows a route whose turn (left / straight / right) is drawn uniformly at random each episode.

**The three layouts**
| layout | background turns |
|---|---|
| **SCI** | {L, S, R} |
| **SCIS** | {S, R} |
| SCHI | {L, S, R} plus the SCH shift; not in this gate |

**Background cars**
- They are `RouteVehicle`s: constant speed, steering along the route, and no braking, as before.
- They are exempt from highway-env's `RegulatedRoad` yielding rules.
- With straight-only routes, SCI reproduces SC exactly (max position difference 2e-14).

**Who sees the intention**
- **Exposure:** a car's announced turn is the V2I route. It is visible **only** to arms run with `--intent`.
- **Encoding:** the turn goes in the id field of each Master slot: right 1/3, straight 2/3, left 1, and 0 for an absent car.
- **Which arms see it:** the Master, `full`-observation Workers (`vdn_full`) and the mixer state.
- **Which arms never see it:** Worker own observations (egof), `nbr:` sensing and CommNet / TarMAC. A background car's turn is visible to them only once the car physically turns.

**Observation clip (bug fix, RESEARCH_STATE §3.3)**
- On SCI-family layouts, positions are scaled to ±150 m and speeds to ±30 m/s, instead of ±100 m and ±20 m/s.
- The old clip hid cars spawned 100–131 m out and every speed above 20 m/s; "go" is about 24 m/s.
- It is set through `MAPS_POS_RANGE` / `MAPS_VEL_RANGE` from `layout_env_vars`. Every earlier layout is unchanged.
- This also applies the own-frame and canonical-Master settings from P9.

**Evaluation**
- Each config gets 10 reps.
- Rep r draws the background turns from `route_seed = env_seed`, so the draws are identical for every method and seed.

## 3. Stage G: gate (runs tonight, 2 spare cores next to P10)

**Runner:** `scripts/nightly/e6_gate.py --width 2`.
- It uses its own pool and calls the trainer and evaluator through aliases (`RUNJOB_ALIAS`), so P10's slot count is not reduced.
- P10 runs 8 jobs on this 10-core machine.

**Settings:** P9 settings (egof, lr 1e-3, ε-decay 450, 3600 episodes), tune_train → eval_val, seeds 0–4.

| arm | flags |
|---|---|
| vdn | `--method vdn --own-obs egof` |
| vdn_full | `--method vdn_full --own-obs egof` |
| vdn_full_I | `--method vdn_full --own-obs egof --intent` |

**Gates per layout** (seed bootstrap of the mean difference, as in P7–P9):
- **G3** vdn_full_I − vdn ≥ **0.15** (usable global information; same threshold as every earlier night).
- **G4** vdn mean ≤ **0.80** (headroom).
- **G5** vdn_full_I − vdn_full ≥ **0.05**, and the 95% CI lower bound > 0. *New:* it checks that the gain comes from the intention itself, not from positions.

**The rule**
- The **primary layout** is the first of [SCI, SCIS] that passes G3, G4 and G5.
- **Stop rule:** if neither passes, there is no MAPS screen on these layouts. We report "intention is not usable information here", and E6 is reduced to the writing answer to R-13 plus the `--intent` code path.
- Open-loop oracle gates G1/G2 are **not** run for E6. Earlier nights showed that the oracle gap overstates the learnable gap (RESEARCH_STATE §3.2 item 3), while the RL gate measures the learnable gap directly and fits on the spare cores. That deviates from the plan's G1/G2 and is disclosed here.

## 4. Stage S: MAPS test (after P10 finishes and only if a layout passes)

**Runs on:** 8 cores, primary layout only. Training is on `id_train`; evaluation is on **eval_id** (held-out config × rotation cells, 10 route draws each), with eval_all co-primary as in P10. Seeds 0–9 for every arm.

| arm | role |
|---|---|
| M2_I = M2_plain + `--intent` (egof, `--master-canon`) | MAPS with intention in the Master input |
| M2 = M2_plain | MAPS without intention (the Master sees positions only) |
| C_zero_z | same architecture, z = 0 in training (the no-channel control; E0 showed it is VDN up to init) |
| C_randproj_I | frozen random Master on the intention-bearing state |
| vdn | own-state reference |
| vdn_full_I | privileged reference (raw global state with intention to every Worker) |
| tarmac | learned communication (Workers cannot announce routes they do not observe) |

**Confirmatory family** (hierarchical bootstrap over seeds and scenarios; Holm within each eval split; α = 0.05; Δ > 0 required):
- **H_E6a** M2_I − C_zero_z > 0: the z channel helps when the Master holds the deciding information.
- **H_E6b** M2_I − M2 > 0: the intention in the Master input is what helps (R3's Markov point).
- **H_E6c** M2_I − C_randproj_I > 0: a learned plan beats a random projection of the same information.

**Secondary:**
- M2_I vs vdn (+ the pooled no-channel class), vdn_full_I and tarmac.
- z probes (zero / random z at eval) on M2_I and C_randproj_I.

**How P10 is used** (fixed now, so the P10 read-out cannot be tuned into E6):
1. **If P10 confirms its H1 (z used and useful on held-out SCH data),** E6 stage S runs as written.
2. **If P10's H1 fails,** stage S still runs as written. E6 is the pre-gated scenario test, and P10's failure on an ungated scenario is the reason a gated one is needed. The E6 write-up then states that MAPS's z gain did not hold out on SCH.
3. **If P10 shows C_randproj ≥ M2_plain (no learned-plan benefit),** H_E6c stays in the family. In that case M2_I is also probed for what z encodes (does it decode background intentions?) as part of E1.
4. **Seeds:** P10's hierarchical-bootstrap CI half-width for H1 at 20 seeds sets the E6 seed count:
   - if it is > 0.05, the three arms in the H_E6 family get 20 seeds (seeds 0–19), as in P10;
   - otherwise 10 seeds.
5. **P10 changes nothing else:** not the arms, the gates or the thresholds.

## 5. Deviations

Any deviation is written as a timestamped addendum below before the affected jobs run.
