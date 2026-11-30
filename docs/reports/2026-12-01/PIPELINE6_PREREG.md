# Pipeline 6 (night 2026-11-30 → 12-01): pre-registered plan

Written 2026-11-30, before any training run on the hidden-traffic layouts.

- **Request (author, 2026-11-30):** "Yes, plan it": plan a night on a scenario where a car's own state is not enough, so the Master's global view can matter.
- **Code:** `scripts/nightly/pipeline6.py` and `pipeline6_report.py`.
- **Env:** `IntersectionEnv._reset` (`hidden_bg`) and `scenario_registry.HIDDEN_BG`.
- **Branch / worktree:** `maps-q` / `RL-mq`.
- **Budget:** 3600 episodes per arm.
- **Seeds:** 0–4, plus the escalation below.
- **Weights:** final weights only.
- **Deadline:** no job starts after 07:50; hard limit 08:30.

## Why
- **Night 3 (P5):** MAPS-Q v3 tied VDN and QMIX on SC (0.867 each), and z ≡ 0 at eval was as good as the Master's z.
- **Diagnosis:** on SC, a car's own state already tells it when to go. The configs are fixed, so an own-state policy can memorise them, and the Master has nothing to add.
- **What SCH tests:** keep the configs and add one hidden traffic variable per episode that only the global state reveals. This tests the paper's core claim (a Master that sees the whole scene and sends a compact plan) where it should matter.
- **No MAPS idea changes.** The only change is to the scenario.

## Layouts
- **SCH = SC + hidden background timing.**
  - Same 72 configs and the same split membership as SC (`scripts/make_hidden_manifests.py`).
  - Each episode, both background cars are shifted by h metres along their lanes, h ∈ **H_SCH = −40, 0, +30 m**.
  - The shift is shortened 1 m at a time so no car starts within 10 m of another (the env's spawn rule).
  - Training: h is uniform per episode.
  - Eval: rep r plays h = H[r]. A deterministic policy is evaluated on every config once per h: eval_id = 18 configs × 3, eval_all = 72 × 3.
- **SC4H = the same on SC4** (4 controlled + 2 background, the same H).
- **Who sees h:**
  - Controlled cars observe only their own 4-D state, which is identical across h at t = 0 (`tests/test_hidden_layouts.py`).
  - h is visible only in the global state: the Master, `*_full`, `uncompressed` and `central_ppo`.

### Oracle check (done before the run; `HIDDEN_ORACLE.md`)
- **Method:** open-loop delay plans (delays {0, 2, 4, 6, 9, 12, 16, 20} steps per car, 512 plans) on all 72 SC configs, run through the production code path. Background speed was tried first and rejected (one plan covered every speed in 89% of configs).
- **Global oracle** (best plan per (config, h)): 0.99 of (config, h) pairs (1.00 on the eval_id configs).
- **Blind bound** (best single plan per config, averaged over h): 0.87; 28 of the 72 configs have no plan that works for every h. This approximates what a policy that cannot see h can reach.
- The gap between the two is the room a planner has.

## Arms (identical on SCH and SC4H; nothing is re-tuned, every arm keeps its SC-selected hyperparameters)

| group | arm | args |
|---|---|---|
| own-state execution | vdn, qmix, mappo, ippo | P2 selections |
| global state at execution | vdn_full, qmix_full, uncompressed, central_ppo | P2 / P3 / P4 selections |
| MAPS-Q v3 | **maps_q3** (primary) | P5 C1 winner A: VDN, residual zero-init z, z dropout 0.3, z warm-up 0.3, Master lr 1e-4 |
| MAPS-Q v3 | maps_q3_mixz | P5 runner-up AB_qmix_mixz (per-agent z, z-conditioned QMIX mixer) |
| control | maps_q3_zero_z | maps_q3 trained and run with z ≡ 0 (no channel) |
| control | maps_q3_blind | maps_q3 with `--hide-background`: the Master cannot see the background cars, so it cannot see h |

**Eval probes** on maps_q3, maps_q3_mixz and maps_q3_blind (eval_id):
- z ≡ 0;
- random z (3 reps = one per h).

## Hypotheses and tests
- **Primary test:** `compare.py`, the paired hierarchical bootstrap with Holm correction, reference `maps_q3`.
- **Primary splits:** SCH eval_id and eval_all.

| # | hypothesis | supported if |
|---|---|---|
| H1 (surpass) | maps_q3 > vdn **and** maps_q3 > qmix on SCH | ΔSR > 0, Holm p < 0.05, on eval_id **and** eval_all |
| H2 (the channel carries the information) | maps_q3 > maps_q3_zero_z, and maps_q3 > maps_q3_blind | Holm p < 0.05 |
| H3 (z is used) | on maps_q3, Master z > zero z, and Master z > random z | seed-bootstrap CI > 0 |
| H4 (compression) | maps_q3 vs vdn_full / qmix_full / uncompressed | reported both ways; no directional claim pre-registered |
| H5 (replication) | H1–H3 on SC4H | secondary; reported as is |

- **Per-h breakdown:** SR per h per arm is reported. If the effect is real, own-state arms lose on some h and maps_q3 does not.
- **Secondary metric:** censored travel time (an own-state policy can hedge by waiting, which costs time).
- Negative results are reported as such.

## Stages
1. **H + H4:** 12 arms × 5 seeds × 2 layouts = 120 jobs, SCH first in the queue; then 60 probe evals.
2. **E (escalation, standing permission, once, at most 20 jobs):** on SCH, for maps_q3 vs each of {vdn, qmix, maps_q3_zero_z, maps_q3_blind}, if the seed-bootstrap 95% CI on eval_id crosses 0 with |Δ| ≥ 0.05, add seeds 5–9 for maps_q3 and that arm.
3. **G:** SCH loto_f0..3 × 5 seeds for maps_q3, vdn, qmix and vdn_full (80 jobs, fills the remaining night). Means are reported; G is not a primary test.
4. **R:** stats files `SCH_*_stats.md` and `SC4H_*_stats.md`, plus `REPORT_P6.md`.

**Estimated wall clock on 8 cores:** H + H4 about 4 h, probes about 10 min, E up to 40 min, G about 2.5 h.

## Caveats known in advance
- H was chosen with an oracle on SC's configs (not on any learned policy and not on eval results). This is a design choice about the scenario, made before training, and it is disclosed here.
- Giving the Master the global state at execution is MAPS's design. The fair comparators for "global information" are the `*_full`, `uncompressed` and `central_ppo` arms, which are included.
- Every method keeps its SC hyperparameters. No one is re-tuned on SCH.
