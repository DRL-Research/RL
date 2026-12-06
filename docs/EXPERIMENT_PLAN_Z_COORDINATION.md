# Experiment plan: does the Master's z help coordination?

Draft, 2026-12-01. Nothing here has been run.

## 0. Goal, and the line this plan must not cross
**Paper claim to test:**
- A Master reads the global state and broadcasts a compact embedding z.
- Parameter-shared Workers that act on [own state, z] coordinate better because of z.
- This scales to more cars and intersections with one checkpoint.

**What the plan can and cannot do:**
- It gives that claim its **best fair chance**:
  - scenarios where global information is genuinely needed;
  - MAPS variants that cannot simply ignore z;
  - equal tuning for every method;
  - tests that would detect the effect if it exists.
- It **cannot guarantee** the claim is confirmed, and it is built so that it can't be rigged into confirming it:
  - Scenarios are admitted by gates that are fixed in advance and computed *without* running MAPS (§2).
  - Every scenario that is run is reported.
  - The null on SC is a *predicted* outcome, not something to hide.
- If z does not help where it should, that is the paper's result.

**What four nights already established** (P2–P6):
1. **On SC / SC4 / SC6, z adds nothing.**
   - MAPS-Q v3 ties VDN and QMIX.
   - A z ≡ 0 copy trained the same way does as well.
   - Explanation: the configs are fixed, Workers see absolute [x, y, vx, vy], so an own-state policy can memorise each config.
2. **On SCH / SC4H (hidden background shift), z still adds nothing.**
   - Every learner stays *below the h-blind ceiling* (0.75 vs 0.87), so information was not the binding constraint.
   - The oracle gap was also small (0.12).
3. **The v3 design (residual zero-init z, z dropout 0.3) makes ignoring z easy, and the Workers do ignore it.** At eval, zero z = Master z.
4. **The README's "zero_master" ablation is weak evidence.** It zeroes z at eval for Workers *trained with* z, which proves that dependence, not usefulness. The valid test is a same-architecture model **trained without z**. Reviewers will expect it, and it is the primary control below.

**So the three missing ingredients are:**
1. a scenario with a large information gap;
2. proof that RL can actually exploit that information within the training budget;
3. a Worker that must use z.

## 1. Claims to test (each one becomes a pre-registered hypothesis)

| ID | Claim | Primary test | Supports the paper if |
|---|---|---|---|
| C1 | **z is necessary** | MAPS vs the same architecture trained with z ≡ 0 (`zero_z`) and with a Master that can't see the other cars (`blind`) | ΔSR > 0, Holm p < 0.05, on ≥ 2 gated scenarios |
| C2 | **z carries coordination information and is used causally** | Eval interventions: Master z vs zero, shuffled and counterfactual z; linear probes on z | Master z > all three interventions (CI > 0); counterfactual z shifts yielding in the predicted direction |
| C3 | **Compression helps** | MAPS (z ∈ ℝ⁴) vs the same algorithm fed raw global state (concat, attention/GNN encoder, uncompressed) at matched parameters; z-size sweep | MAPS ≥ the best raw-global arm (non-inferiority margin 0.03), with fewer bits per step; better on held-out configs and scale transfer |
| C4 | **MAPS beats decentralised coordination** | vs own-state VDN/QMIX/MAPPO, local-sensing variants, learned communication (CommNet, TarMAC) | MAPS > each family, Holm p < 0.05 on gated scenarios |
| C5 | **The benefit scales** | Dose–response over density, information gap, number of cars and intersections; zero-shot transfer to more cars | The MAPS − own-state gap correlates positively with the oracle information gap (pre-registered slope > 0); one checkpoint transfers N = 3 → 4 → 6 |
| C0 | **Negative control** | SC (memorisable) | Predicted **no** gain. Already observed; reported as consistent with the mechanism |

C0 matters. A method that "helps everywhere", even where no information is missing, would point to a tuning artefact. A gain that appears exactly where the information gap is, and grows with it, is the strongest evidence z helps coordination.

## 2. Scenarios

### 2.1 Admission gates (fixed now, computed before any MAPS run on the scenario)

| gate                              | criterion                                                                                                                                                                                           | why                                                                                               |
| --------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| G1 information gap                | global oracle − own-state bound ≥ **0.25** SR (SCH was 0.12)                                                                                                                                        | room for z to matter                                                                              |
| G2 solvable                       | global oracle ≥ 0.90                                                                                                                                                                                | the gap is not noise from infeasible episodes                                                     |
| G3 learnable with the information | a **privileged learner** beats own-state VDN by ≥ **0.15** on eval_val (3 seeds). The privileged learner is VDN whose Workers directly receive the hidden variables (one-hot / true arrival times). | Night 4's failure: if RL cannot use the information even when handed it, no Master can deliver it |
| G4 not saturated                  | own-state VDN ≤ 0.80                                                                                                                                                                                | headroom                                                                                          |

- **Oracle:** open-loop delay search, as in `scripts/hidden_oracle.py`. For stochastic scenarios it is estimated on 200 sampled episodes per family.
- **Own-state bound:** the best plan conditioned only on what one car observes.
- **Use of G3:**
  - The privileged learner also becomes the C3 reference.
  - G3 is the only learned quantity in the gate, and it never involves MAPS.

### 2.2 Candidate families, ranked by expected value

**F1. SCR: stochastic arrivals (primary candidate)**
- Per episode, every car gets:
  - a random spawn offset (uniform over [−40, +30] m, with the 10 m spawn rule);
  - a random initial speed (8–14 m/s);
  - a random background count (0–2).
- Controlled cars' own states vary too, but each car sees only itself. Memorising configs is impossible.
- **Why it should pass G1:** with continuous timing, any own-state rule must hedge, and hedging fails when arrivals collide in time.
- **Density knob λ** (spawn window width) gives the C5 dose–response.
- **Change needed:** a `_reset` extension modelled on `hidden_bg`.

**F2. SCI: hidden intentions**
- The destinations (turns) of the *other* cars are random per episode.
- Conflict depends on routes, and routes are invisible in [x, y, vx, vy] until the car turns.
- The Master's global slots get a route feature (the V2I "announced route"; it changes the Master input to N_SLOTS × 6).
- **Motivation:** the classic case for an intersection manager.
- **Fairness:** the local-sensing baselines cannot see routes either (realistic), and the global-observation baselines *do* get the route feature.

**F3. SCO: occlusion / limited sensing**
- The same scenarios, but the realistic decentralised baseline is local sensing within radius r (building corners occlude cross traffic until about r m from the box).
- **Sweep:** r ∈ {15, 30, 60, ∞}.
- **What it measures:** when z beats on-board sensing. This is the infrastructure-coordination argument of the paper.
- At r = ∞ local sensing equals global observation, which is a built-in sanity check.
- **Change needed:** an obs kind `neighbors_r` in `local_obs`.

**F4. CH2 / CH3: chains of 2–3 intersections (the paper's own topology)**
- Arrival times at intersection k depend on what happened at k−1. Only the Master tree sees upstream traffic.
- This is where the paper makes its scaling claims, and where z should matter most.
- **Cost:** the biggest engineering item (baselines and protocol-v1 eval for multi-zone). Phase 4 only.

**F5. Density sweep on F1 (λ: sparse → saturated)**
- Not a separate scenario: it gives the dose–response curve for C5.

**Dropped:** SCH (G1 fails, gap 0.12, and it is already run). Symmetric simultaneous arrivals (a fixed convention like yield-to-right solves it, so the gap is time only).

Every candidate goes through the gates. Scenarios that fail are listed in the paper's appendix with their gate numbers.

## 3. MAPS architectures

Every variant keeps the paper's core: a Master over global slots → compact z → parameter-shared Workers on [own state, z].

| ID | variant | flag / change | hypothesis |
|---|---|---|---|
| M0 | MAPS-PPO (paper original) | `train_single_master.py` | reference for the paper |
| M1 | MAPS-Q v3 (P5 winner) | `--z-residual --z-dropout 0.3 --z-warmup-frac 0.3` | z ignorable; expected to underuse z |
| M2 | **MAPS-Q, z required** | plain concatenation, no residual, no dropout (P5 v1/v2) | Workers must read z |
| M3 | **Per-agent z, attention Master** | `--per-agent-z` + a transformer Master over slots that emits z_i per agent (queried by slot) | a broadcast z must encode everyone's plan in 4 numbers; an addressed z_i only has to say "you: yield / go" |
| M4 | **Discrete z (plan tokens)** | Gumbel-softmax, K ∈ {4, 8} codes | interpretable go/yield/priority codes; easy to analyse causally |
| M5 | Grounded z (auxiliary) | an extra head predicts arrival order / time-to-conflict from z (self-supervised from the global state, no oracle labels) | forces z to encode the coordination-relevant variables. Disclosed as an extra loss |
| M6 | z-conditioned mixer | `--mixer-z` (QMIX) | credit assignment conditioned on the plan |
| M7 | Plan period | `--z-period` ∈ {1, 5, 10} | how stable the plan is; communication cost |
| M8 | z size and bottleneck | `--embedding-size` ∈ {1, 2, 4, 8, 16}, `--z-ib` | the compression curve (C3) |
| M9 | Hierarchy depth | LM → GM for CH2 / CH3 | the paper's tree |

**Phase 1 screens M1–M6 on the primary gated scenario.** The **selection rule is fixed in advance**: the highest eval_val SR among variants whose eval_val probe "Master z − zero z" is > 0. That way we select for a variant that *uses* z, not just one that scores high. M7–M9 are analyses, not selection candidates.

## 4. Baselines (every one tuned with the same budget, §6)

| family | arms | what it rules out |
|---|---|---|
| Own-state | VDN, QMIX, MAPPO, IPPO | "coordination emerges without information" |
| Local sensing | VDN-r, MAPPO-r (k nearest cars within r) | "on-board sensors suffice" (the realistic AV baseline) |
| Global observation, raw | vdn_full, qmix_full, uncompressed, central_ppo | "just give everyone the global state" |
| Global observation, strong encoder | **VDN-attn**: Workers get the global slots through the *same* encoder as the Master, but with no bottleneck | removes the excuse that raw concatenation optimises badly; a fair C3 test |
| Privileged | VDN with the true hidden variables | upper reference (from G3) |
| Learned communication | **CommNet**, **TarMAC**, message dim = z dim | "peer-to-peer messages match a central compact plan" (bandwidth-matched) |
| Classical intersection management | **FCFS reservation (AIM-style)**, fixed-time traffic light, priority-to-right + IDM (`src/baseline/idm.py`) | "a hand-written central manager does as well" |
| Planner ceiling | open-loop search oracle | the attainable ceiling |
| **MAPS controls** | `zero_z` (trained without z), `blind` (Master can't see the other cars), **`randproj`** (frozen random Master: z = a fixed random projection of the global state), **`shuffled_z`** (z from another episode at train and eval) | `randproj` separates "z carries information" from "the Master learned a plan". `zero_z` is the main C1 control |

`randproj` is new and important. If a frozen random projection does as well as the trained Master, the claim reduces to "a compressed global state helps", not "the Master plans". That is still useful, but it is a different sentence in the paper.

## 5. Mechanism analyses (C2): eval-only, cheap

1. **Interventions at eval:** Master z vs zero, random, shuffled-across-episodes and swapped-across-agents (for per-agent z). Paired per episode.
2. **Counterfactual z:** recompute z from a global state where one conflicting car is moved earlier or later. Predicted: the Worker that should yield raises P(slow). Scored as the sign agreement of Δaction with the oracle's preferred order.
3. **Linear probes on z:** decode arrival order, time-to-conflict and the hidden variables. Compare with probes on the hidden layer of own-state VDN (which should fail) and on `randproj` z.
4. **Information measures:** I(z; joint action) and I(z; oracle plan). z variance across states vs within a state.
5. **Figures:** z trajectories coloured by conflict type; Worker P(slow) as a function of z.

## 6. Protocol (unchanged rigour, one change)
- Seeds are the unit of analysis.
- **Primary test:** the paired hierarchical bootstrap + Holm in `compare.py`.
- **Splits:** eval_id and eval_all as primary, LOTO folds as secondary. Selection uses eval_val only.
- **Seeds:** 5 per arm, escalated to 10 when the CI crosses 0 with |Δ| ≥ 0.05 (standing permission).
- **Change: equal tuning budget per method on each new scenario.** For example, 12 random configs × 2 seeds on eval_val per method, with the same search space size; the best one is then run with 5 seeds.
  - Previous nights reused SC settings. On new scenarios that biases toward whatever SC favoured.
- **Pre-registration per phase,** written before the phase runs, including the predicted nulls (C0).

## 7. Phases, gates and stop rules

| phase | content | jobs (est.) | nights | gate to continue |
|---|---|---:|---:|---|
| P0 build | env extensions F1 / F2 / F3, obs kind `neighbors_r`, `randproj` / `shuffled_z` controls, M3 / M4 / M5 code, tests | – | 2–3 days of code | tests pass; the oracle runs |
| P1 gates | oracle G1 / G2 for F1 (3 densities), F2, F3; G3 / G4: own-state VDN vs privileged VDN, 3 seeds | ~60 | 1 | ≥ 1 scenario passes **all** gates, else **stop** and report |
| P2 make z usable | M1–M6 on the best gated scenario, 3 seeds, eval_val + probe | ~80 | 1 | some variant has Master z − zero z > 0 (CI) on val, else **stop**: "z is not exploitable in this environment" |
| P3 equal tuning | every method in §4 + the selected MAPS variant, 12 configs × 2 seeds, on up to 2 gated scenarios | ~350 | 2 | – |
| P4 main comparison | ~16 arms × 5 seeds × 2–3 scenarios (+ escalation) | ~250 | 1–2 | – |
| P5 dose–response and scale | F1 density sweep (4 levels) × {MAPS, zero_z, VDN, best global arm}; zero-shot N = 3 → 4 → 6; z-size sweep | ~200 | 1 | – |
| P6 mechanism | §5 analyses on P4 checkpoints | eval only | <1 | – |
| P7 chain (optional) | CH2 / CH3 with M9; the paper's topology | ~150 + code | 2 | only if P4 confirms C1 |

**Total:** about 7–9 nights plus 2–3 days of engineering. At about 200 jobs per night on 8 cores, P3 is the most expensive. It can be cut to 8 configs per method if needed.

**Stop rules are part of the plan.**
- If P1 admits no scenario, or P2 finds no variant that uses z, we report that.
- We do not invent new scenarios until one works. Any scenario added after P1 is labelled post hoc.

## 8. What the paper can say at each outcome

| outcome | claim the paper can make |
|---|---|
| C1 + C2 + C4 hold on gated scenarios, null on SC | "z helps exactly when coordination needs information the cars can't observe, and the gain grows with the information gap": the strongest version, matching the paper |
| C1 holds, C3 fails (VDN-attn ≥ MAPS) | the global information helps; the compact bottleneck is about bandwidth and scale transfer, not performance. Lean on C5 transfer |
| C1 holds only with `randproj` ≈ Master | "compressed global state helps"; the "learned plan" wording must soften |
| C1 fails everywhere | MAPS = a strong own-state learner; the hierarchy's value is not established in this environment |

## 9. Risks
- **Engineering scope:** F4, CommNet / TarMAC and AIM are each 0.5–1 day. Recommended order: F1 → F3 → F2; then CommNet before TarMAC; then AIM.
- **G3 may fail on F1** (as on SCH) if the training budget is the bottleneck. The fallback is a longer budget (2×) for *all* arms, decided in P1 and not per method.
- **Auxiliary loss (M5) is extra supervision.** It is a reported variant, never silently merged into "MAPS".

## 10. Immediate next step
P0 for F1 (stochastic arrivals) and F3 (local sensing), plus the `randproj` / `shuffled_z` controls and M2 / M3. Then a P1 gate night. Nothing goes to training until the gates are computed and this plan is approved.
