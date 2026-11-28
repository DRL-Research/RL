# Does the proto-plan z carry information? (night 2026-11-27→28)

All numbers: layout S, `eval_all` manifest (72 configs), deterministic Master and argmax Workers, final checkpoints.
MAPS\* = return_min Master objective + team Worker reward, lr 3e-4, ent 0.05, γ 0.99, λ 0.95, 1,800 episodes, d = 4.
Unit = training seed. MAPS\*, train_zero_z and train_random_z have 20 seeds each.

**Status:**
- **Pre-registered:** the 8-seed tables (phases B–E), in `autopilot_report.md`.
- **Agent-added extra seeds:** seeds 8–19, in `results/X_extension`, queued at 03:20 before any of their results were seen.
- **Exploratory, post hoc:** the matched-condition evals and the Master swap.

## 1. Training-time channel ablation (z replaced for the whole of training)

| arm (training) | eval condition | n | SR [95% CI] |
|---|---|---:|---|
| MAPS\* | own Master z | 20 | 0.685 [0.514, 0.855] |
| train_zero_z | zero z (matched) | 20 | 0.216 [0.167, 0.265] |
| train_zero_z | Master z (mismatched) | 20 | 0.258 [0.130, 0.387] |
| train_random_z | random z (matched) | 20 | 0.152 [0.043, 0.260] |
| train_random_z | zero z | 20 | 0.549 [0.334, 0.763] |
| train_random_z | (decoupled) Master z | 20 | 0.765 [0.593, 0.936] |

- Matched comparison, MAPS\* against train_zero_z, from the paired hierarchical bootstrap: ΔSR ≈ −0.43 [−0.62, −0.22] (Holm p ≈ 0.0005). That figure is for the mismatched eval; the matched eval is lower still (0.216).
- **Caveat:** `eval_job.py` takes the z override only from its own `--proto-plan` flag. The run_job "trained" eval of a zero/random-trained run therefore feeds Workers the Master's z. That's why the matched rows were added. *Fix for v2:* default the eval override to the training run's `proto_plan`.
- **train_random_z is odd.** Workers trained on i.i.d. U(−1, 1) z per step perform poorly under that same noise (0.15). They perform well whenever z is steady: 0.55 with zero z, 0.77 with a Master whose output they never saw. Per-step noise in training looks like a regulariser or exploration aid here, not a channel ablation.
- **So "train_random_z ≈ MAPS\*" must not be read as "z content is useless".** The clean no-communication control is train_zero_z under matched eval.

## 2. Eval-time ablation and cross-seed Master swap (MAPS\*, 20 seeds)

| Workers of seed i receive | SR (mean over 20 seeds) | among 17 seeds with own SR > 0.2 |
|---|---:|---:|
| their own Master's z | 0.685 | 0.806 |
| zero z | 0.515 | 0.582 |
| the Master of seed i+1 (swap) | 0.390 | 0.442 |
| i.i.d. random z | 0.114 | — |

- Own Master minus swapped Master, paired by seed: **+0.295 [+0.123, +0.482]** (percentile bootstrap over seeds). Own > swap in 11/20 seeds; own < swap in 4/20.
- A foreign Master's z hurts *more* than no z at all. Workers are tuned to the specific code their own Master emits. z therefore carries seed-specific, learned information; it is not merely a bias input.
- The effect varies across seeds: in about 7/20 seeds the swap or zeroing barely matters (those seeds' Workers largely ignore z). It belongs in the paper as a distribution, not just a mean.

## What this means for the paper (draft wording, for the human to judge)

- **Claim supported:** with the canonical config, removing the channel during training costs ≈ 45 points of success. At test time, a Master from another seed hurts more than silence. Together that is evidence z is used and carries learned content.
- **Claims not supported:**
  - "z carries information in every seed": several seeds ignore it.
  - Any interpretation of what z encodes: not tested tonight.
  - The submission's Table 3a, as worded: it used eval-time zeroing on a different config.
- **Suggested follow-ups:**
  - Fix the eval-override default.
  - Rerun section 1 matched evals inside run_job.
  - Probe z (linear decode of conflict order / time-to-conflict).
  - A same-seed "shuffled-in-time z" control, which separates "steady input" from "informative input".

Files:
- `results/X_pooled` (symlinked seeds)
- `results/X_swap/maps_star_swap` (pairs in `results/autopilot/swap_pairs.txt`)
- `results/autopilot/X_pooled_eval_*.md`
- `results/autopilot/X_swap_eval_all.md`
- `results/autopilot/swap_eval.py`
