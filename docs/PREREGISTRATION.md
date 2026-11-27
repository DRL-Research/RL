---
protocol_version: v1
status: draft        # the human changes this to "frozen" and tags `protocol-v1`; preflight refuses nights until then
drafted: 2026-11-27
---

# Evaluation protocol v1 (pre-registration DRAFT)

Pending decisions are marked **[DECIDE]**. Nothing in the results tables may
change this file once it is frozen; changes need a v2 and a CHANGELOG entry.

## Code
- Branch `resubmission`; every night runs from a clean, committed tree (preflight enforces it).
- Environment: `requirements-resub.lock.txt`, Python 3.12.

## Task
- Layouts: S (single intersection) now. D and R are **[DECIDE]**: port to 3 controlled + 2 background, or keep the 6-car pools and say so.
- S pool: 18 base templates × 4 rotations = 72 configs, 3 controlled + 2 constant-speed background vehicles (`scenario_registry.py`).
- Episode cap 50 steps (policy 1 Hz). Binary longitudinal action.
- Position feature range ±100 m, clipped. **[DECIDE]** widen or state.
- Worker step reward: the code gives +5 above 12 m/s, −5 otherwise; the paper text says −5 per step. **[DECIDE]** which one is canonical, then make the paper match.
- Initial speed: the code has 10 m/s, the paper says 20. **[DECIDE]**.

## Splits (frozen manifests, `eval_manifests/S/INDEX.json`, generated with `make_splits.py --seed 20261127`)
- Headline: `all` (every config, Table 1 protocol) and `id` (80/20, in-distribution).
- Generalisation: `lobo_f0..5` (unseen base templates), `loto_f0..3` (unseen turn classes), `loro_r0..3`.

## Training
- Seeds 0–7 for every arm, plus 8–9 for the headline table.
- Same episode budget for every method: **[DECIDE]** after WP0 (1,800 in the paper).
- The canonical MAPS hyperparameters are fixed by the WP0 sweep: **[DECIDE]**, recorded here with the sweep's results path.
- The evaluated checkpoint is the FINAL one. No best-checkpoint selection.

## Evaluation
- `scripts/eval_job.py`, deterministic Master z and argmax Workers.
- 1 rep per config for deterministic conditions; 5 reps (paired `env_seed`) for stochastic conditions.
- Metrics:
  - success / collision / timeout, which sum to 1
  - censored travel time (failures = 50)
  - joint-solved travel time, labelled as such
  - min gap and min TTC
  - collision pair type (cc / cb)
  - training collisions
  - wall clock

## Statistics (`scripts/analysis/compare.py`)
- Unit = training seed. CIs: t-interval for n ≥ 8, otherwise percentile bootstrap.
- Method differences: paired hierarchical bootstrap over seeds (per method) and scenarios (shared), B = 10,000; Holm correction within each table.
- Equivalence claims use TOST with a ±5 pt SR margin.
- No episode-level pooling tests (the submission's Fisher test is retired).
