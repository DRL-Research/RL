# E1-hj note: does the jittered E1H set shift every arm, or only MAPS?

Written 2026-12-04 ~04:20 (IST), **before any E1-hj episode has run**. Descriptive extension of E1-h; nothing here is confirmatory and no claim will be made from it. Trains nothing.

## Why
E1-h (`E1H_PREREG.md`, `REPORT_E1H.md`) evaluated P10 checkpoints on a new jittered episode set and found M2_plain − C_zero_z = 0.767 − 0.760 = **+0.007** there, against **+0.061** on P10 eval_all (0.802 − 0.741). In E1-h M2_plain fell (−0.035) while C_zero_z and C_randproj rose slightly. That is three arms. E1-hj adds the other P10 arms to see whether the jittered set is uniformly harder/easier or whether it specifically erodes MAPS's advantage.

## Material
- **Episodes:** exactly E1-h's set. The 72 SCH eval_all cells × h ∈ {−40, 0, +30} × J = 3 arrival-jitter draws (every placed car moved U[−5, 5] m along its lane by the env's `arrival_jitter`), `jitter_seed` = 70 000 000 + row, the same per-row random / numpy / torch seeds, 648 episodes per (arm, seed). The rows come from `e1h_mechanism.episode_rows()` (imported, not copied).
- **Policy:** each run's greedy policy as `scripts/eval_job.py` builds it (`load_policy`, `torch.manual_seed(0)` before loading, `run_episode` with the run's team-reward settings, no observation noise). No counterfactuals or probes, behaviour only.
- **New arms (P10 checkpoints, seeds 100–109):** vdn, vdn_full, vdn_priv, tarmac, C_shuffled. 50 jobs.
  - C_shuffled draws z from a bank of states of earlier episodes in the same eval run, as in P10's eval_job; its bank fills over the 648 rows in row order, as P10's did over its manifest.
- **Reused from `results/E1H/`:** M2_plain, C_zero_z, C_randproj (seeds 100–119) jittered SRs.
- **P10 eval_all SR:** `results/P10/<arm>/seed_<s>/eval_all_trained/episodes.csv` (216 episodes per seed).

## Pipeline check (before the 50 jobs)
Run M2_plain seed 100 through the E1-hj pipeline. It must reproduce E1-h's `results/E1H/M2_plain/seed_100/episodes.csv` success **row for row** (SR 0.7222). If it does not, stop and fix before running anything else.

## What is reported (all descriptive, unadjusted)
1. **SR per arm** on the jittered set: mean over seeds, seed-bootstrap 95% CI (B = 10 000, `e1_mechanism.boot_mean`).
2. **Change per arm** = jittered SR − P10 eval_all SR, **paired by seed** (same checkpoint), seed-bootstrap mean and 95% CI.
3. **Contrasts on the jittered set:** M2_plain − {vdn, vdn_full, vdn_priv, tarmac, C_zero_z}, independent seed bootstrap per arm (`boot_diff`), unadjusted p. M2_plain uses all 20 seeds; a sensitivity row restricts it to seeds 100–109. The same contrasts on P10 eval_all are shown next to them.
4. SR by h per arm (context).

## Pre-stated reading
- **If all arms shift similarly**, the jitter set is just a different difficulty, and the shrunken M2_plain − C_zero_z gap is not specific to MAPS.
- **If M2_plain drops while the others don't**, MAPS's P10 advantage is fragile to timing perturbations.
- "Similarly" is judged by eye from the per-arm changes and their CIs; no test is attached. Ten seeds per new arm give CIs of a few points, so differences in change below ~0.02–0.03 will not be distinguishable.
