# Why privileged VDN does not beat own-state VDN on SCR (P7 diagnosis)

Written 2026-12-01, after the P7 gate night stopped at stop rule 1. No held-out split was touched; everything below uses the oracle's own SCR episodes (18 configs × 40 jitter seeds) and the P7 training logs.

## The question
In the P7 gate night, VDN with every other car's relative state (`--sense-radius inf`) scored 0.720 on eval_val, against 0.737 for own-state VDN. The global oracle is 0.986, so the information exists. Is the learner failing to use it, or is the information hard to use for any decentralised policy?

## 1. Training curves (P7 stage L, 3 seeds, success rate per 450-episode block, ε-greedy)

| layout | arm | 0–450 | 450–900 | … | 3150–3600 |
|---|---|---:|---:|---|---:|
| SCR | VDN | 0.58 | 0.74 | flat | 0.80 |
| SCR | VDN-priv | 0.53 | 0.70 | flat | 0.73 |
| SCR_J10 | VDN | 0.53 | 0.71 | flat | 0.77 |
| SCR_J10 | VDN-priv | 0.46 | 0.65 | slowly rising | 0.78 |

Both arms plateau by about episode 900. The privileged arm starts slower (larger input) and never overtakes. Nothing suggests that a bigger budget would open a 0.15 gap.

## 2. Supervised check: how much is learnable, given perfect labels? (`scripts/diag_priv.py`)
- **Setup:** a parameter-shared per-car MLP maps the step-0 observation to that car's open-loop delay (6 classes). It is trained against the oracle's full success table: loss = −log Σ over successful plans of Π p_i.
- **Scoring:** the joint argmax plan, on held-out episodes (2-fold by episode × 3 seeds).
- **Replay check:** step-0 replay matches the oracle's jitter exactly (max |diff| 0).

| input | dim | train | held-out |
|---|---:|---:|---:|
| own state (= VDN) | 4 | 0.759 | 0.758 |
| own + agent id | 7 | 0.778 | 0.748 |
| own + others, nearest-first (= VDN-priv) | 24 | 0.953 | 0.805 |
| own + id + global state, fixed slots (= vdn_full) | 32 | 0.965 | 0.808 |
| config one-hot + every car's true shift | 26 | 0.986 | 0.824 |
| *global oracle (any plan)* | | | *0.986* |

Learning curve (held-out = episodes 20–39):

| training episodes | 90 | 180 | 360 |
|---|---:|---:|---:|
| own | 0.669 | 0.753 | 0.753 |
| nearest-first | 0.683 | 0.780 | 0.795 |
| true shifts | 0.743 | 0.798 | 0.818 |
| 1-NN in shift space | 0.717 | 0.797 | 0.811 |

What this shows:
- **Perfect labels add little:** even with perfect labels and perfect features, the other cars' information adds only about **+0.05–0.07** over own state on held-out episodes.
- **The fit doesn't generalise:** every privileged input fits its training set (0.95–0.99) but not new episodes.
- **The encoding is not the problem:** nearest-first ordering is as good as fixed slots.
- **More data helps very slowly:** about +0.02 per doubling.
- **Why:** plan success is a rough function of the shifts. A plan that solves one episode solves an episode 10–20 m away (L1 over 5 shifts) only 77% of the time, and one 40–80 m away 55% of the time, close to the 27% base rate of a random plan succeeding.

## 3. A simple closed-loop rule with full information (`scripts/diag_fcfs.py`)
- **The rule:** first-come-first-served by time to the centre. A car commits within 15 m. It never yields when a car is closing in from behind in its lane, because background cars do not brake and rear-end a yielding car.
- **Tuning and scoring:** parameters were picked on episodes 0–3 and scored on episodes 4–39 (648 episodes).

| rule | success |
|---|---:|
| FCFS over every car (controlled + background) | **0.858** |
| FCFS over controlled cars only | 0.778 |
| FCFS without the rear guard | 0.296 |
| *own-state oracle estimate / config-only plan* | *0.775 / 0.776* |

The information a simple rule can exploit is worth about **+0.08**. Almost all of it is about the **background cars**: ignoring them gives 0.778, the own-state level.

## Diagnosis
1. **The learners are not the main bottleneck on SCR.** Own-state VDN (0.737 on val) is already near the own-state ceiling (0.775). The *usable* value of the other cars' state is about +0.05 (supervised, with perfect labels) to +0.08 (hand-written rule), not the 0.21 the oracle gap suggested.
2. **The oracle gap is mostly unlearnable precision.** The 0.986 global oracle picks among 216 open-loop timings per episode, and success depends sharply on exact shifts. That is information in principle, but not a smooth function a few thousand episodes can learn.
3. **G3 (≥ 0.15) could not have passed on SCR with any learner we have.** Neither could a Master's z, whose ceiling is the same information.
4. **Extra inputs hurt RL in some layouts.** On SCR_J10 and SCR_J20, VDN-priv was clearly worse (−0.13 to −0.16), although the supervised check shows the extra inputs are harmless there. The cost is in RL with ε-exploration and a larger Q-input. If the information is weak, a high-dimensional channel is a net loss. This matches night 4, where z went unused.

## Implication for the plan
- **Gate scenarios on usable information, not open-loop oracle information.** A cheap pre-training gate: *simple privileged rule − best own-state rule ≥ 0.2*. Both are measurable in minutes, as above.
- **Make the hidden variable coarse and consequential.** Promising variants, all one-flag environment changes:
  - **Background car presence:** whether a non-braking background car exists at all in a lane, decided per episode and visible only beyond a controlled car's sensing range. This is already where the +0.08 comes from.
  - **Hidden routes (plan F2):** whether a car turns left across others' paths or goes straight.
  - **Arrival time far apart in discrete steps:** for example, each car is "early" or "late" by 30 m.
- **The rest of the pipeline is ready:** the gates, screen and report run unchanged on a new layout once it passes.
