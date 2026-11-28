# Pipeline 2: pre-registered plan (written 2026-11-28 14:55, before any SC training result)

Code: `scripts/nightly/pipeline2.py` (rules are the functions `rule_s1` and `rule_t`). Layout **SC**:
18 conflict-requiring templates × 4 rotations. Always-go, always-yield and every constant policy fail
on all 72 configs. Built by `scripts/build_conflict_pool.py`. Layout S is kept only as a reference,
because always-go solves it (SR 1.0).

Splits (all frozen files under `eval_manifests/SC/`):
- `id_train` (54 configs) / `eval_id` (18 held-out configs × 5 reps; 1 rep for deterministic policies).
- `tune_train` (36) / `eval_val` (18). Carved from `id_train` by `scripts/make_val_split.py --seed 20261128`.
- **Every selection is made on `eval_val`.** `eval_id` is only looked at in stage F.

## S1: stability confirmation (MAPS)
- **Configs:** 7, each = MAPS\* hyperparameters + flags.
  - legacy
  - fixlp_rs
  - ppo_rs
  - fixlp_lin
  - fixlp_rs_lin
  - fixlp
  - fixlp_wsample
- **Runs:** seeds 100–107, 3600 episodes, `--ema 0.995 --save-at 1800,3600`.
- **Candidates:** {1800, 3600} × {EMA, raw}.
- **Rule R-S1:**
  - Within a config: raw unless EMA is better by > 0.02; 1800 unless 3600 is better by > 0.03.
  - Across configs: highest mean val SR. Within 0.02 of the best, the tie-break order is:
    1. lower across-seed std
    2. fewer seeds with SR < 0.5
    3. list order
  - A missing run counts as SR 0.

## T: equal tuning (every method gets the same grid size and seeds)
- **Runs:** seeds 100–101, budget = the S1 budget, train on `tune_train`, select on `eval_val`.
- **Grids:**
  - MAPS-fixed (S1 winner) and central_ppo / mappo / ippo / uncompressed: lr {1e-4, 3e-4, 1e-3} × ent {0.01, 0.05}.
  - qmix / vdn: lr {1e-4, 5e-4, 1e-3} × ε-decay {450, 900}.
  - IDM: headway {0.5, 1, 1.5, 2.5}.
- **Rule R-T:** highest mean val SR. Within 0.02 of the best, lower censored travel time, then grid order.
- **Known asymmetry:** MAPS also had the S1 choice of stability flags (8 extra seeds × 7 configs). The baselines already use a correct clipped PPO / double-Q implementation with reward scale 0.01.

## F: final comparison
- **Arms:**
  - maps_fixed
  - maps_fixed_zero_z: same args, z = 0 during training and eval, i.e. the no-communication control
  - maps_legacy: MAPS\* as submitted to the night, at its canonical 1800 episodes
  - central_ppo, mappo, ippo, uncompressed, qmix, vdn
  - idm: deterministic, 1 run
- **Runs:** seeds 0–15, train on `id_train`, eval on `eval_id` (primary) and `eval_all`. Final weights, no checkpoint picking.
- **Statistics:**
  - Seed is the unit of analysis.
  - Percentile bootstrap CIs.
  - Paired hierarchical bootstrap + Holm (`compare.py`, reference maps_fixed).
  - TOST equivalence at ±0.05 SR (90% CI).
- **Primary claims tested:**
  1. maps_fixed vs maps_legacy (does the fix fix instability?)
  2. maps_fixed vs maps_fixed_zero_z (does the channel matter on a pool that needs coordination?)
  3. maps_fixed vs each baseline (difference or equivalence)
