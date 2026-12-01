# Pipeline 7 (plan phases P1 + P2): pre-registered rules

Draft, written 2026-12-01, before any training on the stochastic-arrival layouts.

- **Plan:** `docs/EXPERIMENT_PLAN_Z_COORDINATION.md` (sections 2–3, 7).
- **Code:** `scripts/nightly/pipeline7.py`.
- **Results:** `results/P7`.
- **Branch / worktree:** `maps-q` / `RL-mq`.
- **Budget:** 3600 episodes per job.
- **Seeds:** 0–2. This is a screening night; 5-seed tests come in P4.
- **Data:** selection data only (train on `tune_train`, evaluate on `eval_val`). No held-out split is touched.
- **Hyper-parameters:** the SC selections (VDN: lr 1e-3, ε-decay 450; MAPS-Q workers = P5 `W_VDN`). Equal-budget re-tuning of every method is phase P3, after this night.

## Candidate layouts (P0)
Stochastic arrivals: the SC / SC4 configs and splits, with every car independently shifted along its lane per episode (10 m spawn rule kept). A controlled car sees its own shift but not the others'.

| layout | cars (controlled + background) | jitter range |
|---|---|---|
| SCR | 3 + 2 | [−40, +30] m |
| SC4R | 4 + 2 | [−40, +30] m |
| SCR_J20 | 3 + 2 | [−20, +20] m |
| SCR_J10 | 3 + 2 | [−10, +10] m |

Priority order, used to choose the primary layout: SCR, SC4R, SCR_J20, SCR_J10.

## Stage L + D: admission gates
No MAPS run is involved in the gate decision.

| gate | rule | source |
|---|---|---|
| G1 | global oracle − own-state estimate ≥ 0.25 | `jitter_oracle_<L>.json` (pre-run). The own-state estimate is a lower bound on the decentralised optimum, so G1 is lenient; G3 is the binding gate |
| G2 | global oracle ≥ 0.90 | same |
| G3 | VDN-privileged − VDN ≥ 0.15 on eval_val (seed means, 3 seeds) | stage L |
| G4 | own-state VDN ≤ 0.80 on eval_val | stage L |

- **VDN-privileged:** VDN whose Workers also see every other car's relative state (`--sense-radius inf`), with identical hyper-parameters.
- **Gated layouts:** the first two (in priority order) that pass all four gates.
- **Stop rule 1:** if none pass, stages S and K do not run, and the result is reported as "no admissible scenario".

## Stage S: P2 screen on the gated layouts

| arm | what it is |
|---|---|
| M1_v3 | MAPS-Q v3 (P5 winner: residual zero-init z, z dropout 0.3, warm-up 0.3) |
| M2_plain | MAPS-Q with z concatenated (no residual / dropout / warm-up), Master lr 1e-4 |
| M3_attn_pa | M2 + attention Master over slots + per-agent z_i (an addressed plan) |
| M4_disc_pa | M3 with discrete plan tokens (K = 8, straight-through Gumbel) |
| M6_mixz | QMIX workers, per-agent z, z-conditioned mixer (P5 runner-up) |
| C_zero_z | M2 trained and run with z ≡ 0 (no channel) |
| C_randproj | M2 with a frozen random Master (z = a fixed random function of s) |
| C_shuffled | M2 with z computed from another episode's state (train and act) |
| vdn, vdn_priv | shared with stage L |
| vdn_full | own state ++ raw global state |
| commnet, tarmac | learned peer-to-peer messages, message size 4 = z size |

**Probes** (eval_val): z ≡ 0 and random z, on M1–M6 and C_randproj.

**Selection rule (fixed now).**
- **Who qualifies:** a MAPS candidate (M1, M2, M3, M4, M6) qualifies only if both hold:
  - its "Master z − zero z" probe difference has a seed mean ≥ 0.02;
  - the bootstrap 95% CI of that difference has a lower bound > 0.
- **Selected variant:** the qualifying candidate with the highest eval_val SR.
- **Stop rule 2:** if none qualify, the plan stops at P2 and reports that z is not exploitable in this environment.

The control and reference arms are descriptive tonight. They are tested in P4 with 5 seeds on held-out splits.

## Stage K: sensing radius
VDN with `--sense-radius` 15, 30 and 60 m on the primary gated layout. This is descriptive: where on-board sensing stands between own-state and privileged.

## What will be reported regardless of outcome
- The gate table for all four candidates.
- Every screen arm's eval_val SR and probes.
- The selection decision.
- Every failure or deadline skip.

The night's numbers decide P3's design. No P4 hypothesis is tested tonight.
