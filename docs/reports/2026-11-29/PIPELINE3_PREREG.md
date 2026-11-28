# Pipeline 3: pre-registered plan (written 2026-11-28 22:35, before any MAPS-v2 result beyond the 2-seed probes)

Approved by the author on 2026-11-28 (option A + B). Code: `scripts/nightly/pipeline3.py`; the rules are `rule_a` and `rule_t_ext`, and the escalation is in `stage_f2`. Layout SC, 3600 episodes for every trained arm.

- **Seeds:** 5 per arm by default.
- **Splits:** selection on `eval_val` only. `eval_id` is first used in F2.
- **Deadline:** 2026-11-29 10:30. After it, no new job starts, but reports are still written.

## A: MAPS-v2 screen (seeds 100–104; train tune_train, eval eval_val, plus z = 0 and random-z eval probes)
- **Base:** MAPS\* hyperparameters + real PPO (4 epochs, batch 64, target-KL 0.02) + reward scale 0.01 + `--separate-clip`.
- **Configs:**

| config | Worker lr | Master std | diff-z |
|---|---|---|---|
| lr1e-3_std0.2 | 1e-3 | learned, init 0.2 | – |
| lr3e-3_std0.2 | 3e-3 | learned, init 0.2 | – |
| lr1e-3_sched | 1e-3 | schedule 1.0→0.05 | – |
| lr3e-3_sched | 3e-3 | schedule 1.0→0.05 | – |
| diffz_lr1e-3_std0.2 | 1e-3 | learned, init 0.2 | yes |
| diffz_lr1e-3_sched | 1e-3 | schedule 1.0→0.05 | yes |

- **R-A:** pick the config with the highest mean val SR. Among configs within 0.03 of the best, pick the one with the largest mean (SR − random-z SR), i.e. the one whose Workers use z most. Then fewer seeds below 0.5, then table order.

## A′: grid-edge extension for the baselines (equal-tuning fairness; seeds 100–101; runs alongside A)
- **Extra points:** central_ppo, mappo, ippo and uncompressed get lr 3e-3 × ent {0.01, 0.05}. VDN gets lr 3e-3 × ε {450, 900}. QMIX gets lr 3e-5 × ε {450, 900}.
- **R-T′:** last night's R-T applied to the old grid plus these points. A baseline is retrained in F2 only if its selected config changes. Otherwise its seeds 0–4 from last night (same protocol, same budget) are reused.

## F2: final comparison (seeds 0–4; train id_train, eval eval_id and eval_all)
- **Arms:**
  - maps_v2 (the A winner)
  - maps_v2_zero_z (z = 0 in training and eval)
  - maps_v2_random_z (i.i.d. random z in training and eval)
  - the six learned baselines
  - IDM, taken from last night's results
- **Eval probes on maps_v2:** z = 0, random z, the Master's z sampled as in training, and a swapped Master (seed i's Workers with seed i+1's Master).
- **Escalation (standing permission from the author):** after F2, compare maps_v2 against (i) the baseline with the best eval_id mean and (ii) maps_v2_zero_z. If the 95% bootstrap CI of a difference crosses 0 and |Δ| ≥ 0.10, add seeds 5–9 for maps_v2 and that arm. Last night's runs are reused where they exist. This happens once, for at most 10 jobs.

## G: last night's science redone on SC with MAPS-v2 (run whatever F2 shows)
1. Robustness (eval only, on the F2 maps_v2 runs, 5 reps):
   - position noise σ {2, 4, 8} m
   - velocity noise σ {0.5, 1, 2} m/s
   - z latency {1, 3, 5} steps
   - z packet loss {0.1, 0.5, 0.9}
2. Generalisation:
   - loto_f0..3 for maps_v2, qmix and mappo (5 seeds).
   - Then the d-sweep: d ∈ {1, 2, 8} on id, 5 seeds; d = 4 is maps_v2 itself.
   - Then lobo_f0..1 for the same three methods.
   - Jobs start in this order, so the deadline cuts lobo first.

## Known limitations, declared in advance
- MAPS gets more tuning than the baselines: the S1 stability choice, then A (6 configs × 5 seeds), against a 6–8 point grid × 2 seeds for each baseline.
- `--diff-z` changes the method: the channel becomes end-to-end differentiable. If it wins, the paper must describe it as such, and compare it to DIAL/CommNet in related work.
- A′ uses only 2 seeds per point, so baseline selection stays noisy.
