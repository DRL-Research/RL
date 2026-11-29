# Pipeline 5 (night 2026-11-29 → 30): pre-registered plan

Written 2026-11-29 22:00, before any MAPS-Q v3 or SC4/SC6 result exists.

The author's request (2026-11-29) was to run all three improvement groups (A, B, C) for MAPS / MAPS-Q, and to start testing settings with more controlled cars or denser conflicts.
- **Code:** `scripts/nightly/pipeline5.py` (rules: `rule_c`, plus the escalation in `stage_f4`) and `pipeline5_report.py`.
- **Branch and worktree:** branch `maps-q`, worktree `RL-mq`.
- **Budget:** 3600 episodes for every arm.
- **Seeds:** 5 per arm.
- **Splits:** selection on `eval_val` only; `eval_id` is touched only in F4 and the pilot.
- **Weights:** final weights only.
- **Deadline:** no job starts after 2026-11-30 07:50 (hard limit 08:30).

## What MAPS-Q v3 keeps from MAPS
- One Master reads the global state s and sends a low-dimensional proto-plan z.
- Parameter-shared Workers act from [own state, z].
- The Master is trained end to end through the Workers' TD loss (as in MAPS-Q, P4).
- Every new option is off by default. With all options off, the code reproduces P4's MAPS-Q exactly (`tests/test_maps_q.py`).

## Options (flags of `train_baseline.py --method maps_q`)

| group | flag | what it does | why (from P4) |
|---|---|---|---|
| A1 | `--z-residual` | Q(o,z) = base(o) + delta(o,z). delta's output layer starts at zero, so at initialisation the agent is the own-state VDN/QMIX agent. | z ≡ 0 scored 0.88 vs 0.70 for MAPS-Q: the z input cost about 0.18. |
| A2 | `--z-dropout 0.3` | During training, a sample's whole z is zeroed with p = 0.3. | Zero-z at eval collapsed to 0.43: Workers relied on z being in its usual range. |
| A3 | `--z-warmup-frac 0.3`, `--master-lr 0.1×lr` | Training only: z ≡ 0 for the first 30% of episodes, then a slow Master. | Workers first learn the best own-state policy, then the Master adds to it. |
| B4 | `--per-agent-z` | The Master outputs one z_i per controlled car (slot i ↔ Worker i). | A broadcast z forced every Worker to decode its own part; random z ≈ Master z. |
| B5 | `--mixer-z` (QMIX mixer) | The QMIX hyper-network is conditioned on z instead of s, so the Master also shapes credit assignment. | Gives the Master a second gradient path. |
| C6 | `--z-period k` | The Master refreshes z every k steps and holds it in between. Replay stores the plan state. | A plan is held over time and is less non-stationary. P3 showed z latency costs nothing. |
| C7 | `--z-ib 0.01` | Adds β·E[z²] as a bottleneck penalty. | Pushes z toward a few meaningful values (the compression story). |

## Track 1: layout SC

### C1: screen
- **Setup:** seeds 100–104; train on tune_train, eval on eval_val, plus eval-time zero-z and random-z probes.
- **Bases:**
  - W = P4 winner: `--method maps_q --mixer vdn --lr 0.001 --eps-decay-episodes 450 --z-noise 0.1`.
  - Wq = the same with `--mixer qmix --lr 0.0001 --eps-decay-episodes 900`.
- **Configs:**

  | config | flags |
  |---|---|
  | A | W + A1 + A2 + A3 |
  | A_res_only | W + A1 |
  | AB | A + B4 |
  | AB_qmix | Wq + A + B4 |
  | AB_qmix_mixz | AB_qmix + B5 |
  | ABC_k2 | AB + C6 with k = 2 |
  | ABC_k4 | AB + C6 with k = 4 |
  | ABC_k4_ib | ABC_k4 + C7 |

- **Reference, reported but not selectable:** `ref_zero_z` = W + `--z-override zero`.
- **R-C (same as P4's R-B):**
  1. Highest mean val SR (a missing seed counts as 0).
  2. Within 0.03 of the best: the largest mean (SR − random-z SR).
  3. Then fewer seeds below 0.5.
  4. Then config order.

### F4: final comparison
- **Setup:** seeds 0–4; train on id_train, eval on eval_id and eval_all.
- **New arms:**
  - `maps_q3` = the C1 winner;
  - `maps_q3_zero_z` = the same config with z ≡ 0.
- **Linked read-only, same code and budget:**
  - from P3/F2: the baselines, `maps_v2` and `maps_v2_zero_z`;
  - from P4/F3: `maps_q`, `maps_q_zero_z` and `vdn_full`.
- **Probes on maps_q3:** zero z and random z (5 reps).
- **Primary test:** `compare.py`, the paired hierarchical bootstrap with Holm correction, reference `maps_q3`.
  - "Surpass" = held-out ΔSR > 0 against VDN **and** QMIX, with Holm p < 0.05.
  - "Matches" = TOST within ±0.05.
- **Escalation (standing permission, used once, at most 10 jobs):** if maps_q3 vs the best baseline, or maps_q3 vs maps_q3_zero_z, has a seed-bootstrap CI that crosses 0 with |Δ| ≥ 0.10, add seeds 5–9 for those arms.

### G4: generalisation
- loto_f0..3 × 5 seeds for maps_q3.
- Compared with P4's maps_q and P3's maps_v2 / qmix / mappo.

## Track 2: more-cars pilot (at most 3 concurrent jobs until C1 is decided)

**Layouts**, built by `scripts/build_conflict_pool_n.py` with the same selection logic as SC:
- **SC4:** 4 controlled + 2 background cars.
- **SC6:** 6 controlled cars, no background.

In both, always-go and always-yield fail, the controlled cars really conflict, and the pool is solvable by open-loop delay plans. The pool sizes and reference-policy success rates are in `eval_manifests/SC4|SC6/`.

- **Phase 1** (starts at launch): vdn, qmix, mappo, ippo with their SC-selected hyperparameters, plus `maps_q` (the P4 winner). Seeds 0–4; train on id_train, eval on eval_id and eval_all.
- **Phase 2** (after C1): `maps_q3` and `maps_q3_zero_z`.
- **Status:** an **untuned pilot**. No method is re-tuned on SC4/SC6 and no selection is made on them. It tells us whether more cars open a gap where a planner helps. It does not support a final claim.
- Phase-2 jobs share the gate with track 1 (track 1 has priority by order), so the deadline may cut phase 2 short. Missing arms are reported as missing.

## Reporting
- `docs/reports/2026-11-30/REPORT_P5.md`, plus `F4_*_stats.md` and `PILOT_*_stats.md`.
- Negative results are reported as such.
