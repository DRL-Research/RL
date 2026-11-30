# Hidden-traffic oracle for SCH (pre-run, 2026-11-30)

**Question.** In SC, a car's own state is enough to act well: VDN with own-state agents reaches 0.87. Can a hidden per-episode traffic variable make the global state necessary, while every episode stays solvable?

**Method.**
- Script: `scripts/hidden_oracle.py`; raw rows in `hidden_oracle_rows.csv`.
- For every SC config and each hidden value h, run all 512 open-loop delay plans: car i yields for k_i ∈ {0, 2, 4, 6, 9, 12, 16, 20} steps, then goes.
- Runs go through the production `hidden_bg` code path.
- Success = all 3 controlled cars arrive with no crash within 50 steps.
- **Global oracle:** fraction of (config, h) pairs that some plan solves. This is reachable by a policy that sees h, i.e. the global state.
- **h-blind bound:** for each config, the best single plan's success fraction over h, averaged over configs. This is an optimistic bound for a policy that cannot see h: it still knows the config and acts open-loop.

## Candidate hidden variables (rotation-0 configs, n = 18)

| hidden variable | values | global oracle | h-blind bound / robust | verdict |
|---|---|---:|---:|---|
| background speed | 8 / 12 / 16 m/s | 0.93 | robust plan exists for 89% of configs | rejected: one plan covers all speeds |
| background shift, first version (no clearance) | ±15 m, ±20 m | 0.70–0.80 | – | **artifact**: +15/+20 put a background car on top of a controlled car (start-of-episode crash). Fixed: shifts are shortened to keep the env's 10 m spawn gap |
| background shift, with clearance | 6 values in [−40, +30] m, all 2–4-value subsets searched | – | – | best subset below |
| **background shift {−40, 0, +30} m** | | **1.00** | **0.87** | **selected** |

## Selected: H = {−40, 0, +30} m, all 72 SC configs (4 rotations)

**Overall** (identical on every rotation, as the geometry is symmetric):

| | value |
|---|---:|
| global oracle | 0.991 (0.981–1.00 per rotation) |
| h-blind bound | 0.870 |
| configs with one plan that works for every h | 61% |

**Configs on the eval_id split** (18):

| | value |
|---|---:|
| global oracle | 1.00 |
| h-blind bound | 0.87 |

**Per-config h-blind bound:**
- 44 configs: 1.0, i.e. hedging is possible;
- 28 configs: 0.67, i.e. any h-blind plan fails on one of the three values.

**Fraction of plans that succeed, per h:**

| h | fraction |
|---|---:|
| −40 m | 0.29 |
| 0 m | 0.10 |
| +30 m | 0.37 |

Each value calls for different timing.

## What this means for tonight
- **Size of the gap.** The information gap available to a planner is about **0.12–0.13 SR**: 0.99 with global information vs 0.87 h-blind. The bound is optimistic for h-blind policies, since a real own-state Worker also cannot see the config, so the true gap may be larger.
- **Detectability.** With 5 seeds a 0.1 gap is detectable but not guaranteed. The escalation rule (|Δ| ≥ 0.05 with a CI crossing 0 → seeds 5–9) covers this.
- **A modest scenario.** It does not make own-state policies fail outright, and a large SR gap should not be expected. The pre-registered H2/H3 tests check whether z carries h.
- **SC4H** uses the same values but was **not** oracle-checked (8⁴ plans per config is too slow today). It is secondary.
