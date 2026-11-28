# Pipeline 4 (extension): pre-registered plan (written 2026-11-28 23:25, before any MAPS-Q result)

The author's request (2026-11-28 23:14) was to extend tonight's run until 08:30, with the goal of surpassing the baselines.
- **Code:** `scripts/nightly/pipeline4.py` (rules: `rule_b`, plus the escalation in `stage_f3`), run from the `maps-q` worktree.
- **Data reuse:** baseline final runs are reused from `RL-sb/results/P3/F2`, which ran the same baseline code.
- **Budget:** 3600 episodes for every arm.
- **Seeds:** 5 per arm by default.
- **Splits:** selection on `eval_val` only.
- **Deadline:** no job starts after 2026-11-29 08:05.

## Why MAPS-Q
- **Last night's numbers (SC, held-out):** VDN 0.86, QMIX 0.85, MAPS 0.42.
- **The Workers' inputs are not the problem:** VDN/QMIX actors see only their own state, the same as a MAPS Worker without z.
- **The diagnosis (`WHY_MAPS_WEAK_AND_NIGHT2_PLAN.md`):** MAPS loses on *learning* — throttled PPO Workers, and a Master trained by a high-variance policy gradient.
- **MAPS-Q keeps the MAPS architecture:**
  - one Master sees the global state s and broadcasts z ∈ R^4;
  - parameter-shared Workers see [own state, z].
- **MAPS-Q swaps the learning rule:**
  - the Workers become Q-learners mixed by VDN or QMIX;
  - the Master is trained end to end by the TD loss (a differentiable channel, DIAL-style).
- **Fair comparison:** the method (MAPS-Q vs the VDN/QMIX baselines) differs from them only by the z channel.

## B1: screen
- **Setup:** seeds 100–104; train on tune_train, eval on eval_val, plus eval-time z = 0 and random-z probes.
- **Configs:**
  - **MAPS-Q (VDN mixer and QMIX mixer):** start from the hyperparameters tonight's re-tune selected for VDN/QMIX, then run them at lr × {0.5, 1, 2}, plus z-noise 0.1 at lr × 1. That is 8 configs.
  - **MAPS-v2 (PPO):** tonight's A winner with the gradient clip raised to 10.
- **R-B:**
  1. Highest mean val SR.
  2. Within 0.03 of the best: the largest mean (SR − random-z SR).
  3. Then fewer seeds below 0.5.
  4. Then list order.

## F3: final comparison
- **Setup:** seeds 0–4; train on id_train, eval on eval_id (primary) and eval_all.
- **Arms:**
  - `maps_q`: the B1 winner.
  - `maps_q_zero_z`: identical, but z ≡ 0 in training and eval. This is the architecture-matched no-channel control.
  - `<mixer>_full`: the same learner, with agents seeing the full 25-D state. This is the uncompressed control.
  - Compared against tonight's tuned baselines and maps_v2 (linked from P3/F2).
- **Eval probes on maps_q:** z = 0 and random z.
- **Escalation (standing permission):** compare maps_q against the best baseline and against maps_q_zero_z. If either 95% CI crosses 0 with |Δ| ≥ 0.10, add seeds 5–9, once, for at most 10 jobs.

## G3: generalisation (if time allows)
- MAPS-Q winner on loto_f0..3, 5 seeds.
- Compared with P3's maps_v2 / QMIX / MAPPO on the same folds.

## What counts as "surpassing"
MAPS-Q beats a baseline when the eval_id difference is > 0 **and** its 95% CI excludes 0. Otherwise we report "not distinguishable", or "worse".

## Declared limitations
- **Uneven tuning:** MAPS-Q gets 8 configs × 5 seeds on val. The baselines got 8 configs × 2 seeds (last night's grid plus tonight's edge extension).
- **The Master changes:** MAPS-Q's Master is no longer the paper's policy-gradient Master. If MAPS-Q wins, the method section must describe the end-to-end channel and relate it to DIAL/CommNet.

## Interaction with pipeline 3 (`scripts/nightly/chain_p4.py`)
- **Gating:** pipeline 4 starts when pipeline 3's A decision exists. It launches a job only while fewer than 8 training/eval processes are alive, so mostly after pipeline 3 drains.
- **Soft-skips:** nothing running is ever killed.
  - At 04:45, pipeline 3's not-yet-started lobo jobs are soft-skipped.
  - At 05:15, if pipeline 3 is still running, its not-yet-started loto and d-sweep jobs are soft-skipped too.
- **Labelling:** skipped jobs carry `SKIPPED_BY_P4` and are reported as not run.
