# Night 2026-11-27 → 28: summary for the resubmission

Unattended run, 19:56 → 05:15, on branch `night-2026-11-27` (worktree `RL-night`), layout S (3 controlled + 2 background vehicles, 72 configs), protocol v1 (draft, not yet frozen).

**What ran.** 392 training jobs, each followed by its evals:
- 334 from the autopilot, phases B, C, D, E and H.
- 58 agent-added extra seeds (`X_extension`).

On top of that, 129 robustness evals (phase G), the WP-S0 run of the shipped checkpoints, and 80 post-hoc evals (matched-condition and Master swap). **0 failures** and no relaunches. The plan's compute finished by 04:53, and the machine was idle for the rest of the window.

Detailed tables:
- `autopilot_report.md`
- `B_stability_stats.md`, `C_objective_stats.md` (paired hierarchical bootstrap + Holm)
- `z_channel_findings.md`, `X_pooled_*.md`, `X_swap_eval_all.md`
- `checkins.md`: the timeline

## Pre-registered decisions (rules in `scripts/nightly/autopilot.py`)

| rule | outcome |
|---|---|
| **R-B**: top 4 of the WP0 sweep (16 configs × 2 seeds) | All four have lr 3e-4 and γ 0.99, with step_min or return_min × ent 0.01 or 0.05. The submission's hyperparameters (lr 3e-3, γ 0.90) ranked lower: 0.65 against 0.96 on 2 seeds. |
| **R-C**: canonical config and budget | lr 3e-4, ent 0.05, γ 0.99, λ 0.95, **1,800 episodes**. SR 0.675 [0.44, 0.88], n = 8. |
| **R-M**: MAPS\* objective | **return_min Master objective + team Worker reward**, SR 0.675 (n = 8). |
| **R-G** | No gate stopped the night. |

## Findings by phase

**1. Reproduction and stability (B): weak, and it is the main problem.**
- The 2-seed sweep suggested ≈ 0.96 success. With 8 seeds, the best configs sit at 0.63–0.68, with 95% CIs about ±0.3. Outcomes are bimodal: each seed solves almost everything or almost nothing.
- The t-intervals in `compare.py` run below 0 and above 1. With n = 8 bimodal seeds a t-interval is a poor fit, and bootstrap CIs (as in `autopilot_report.md`) should be reported instead.
- More training is not reliably better. return_min with ent 0.05 drops from 0.675 at 1,800 episodes to 0.189 at 3,600 (paired Δ −0.49, Holm p = 0.053). step_min improves with budget. Phase H agrees: MAPS\* at 3,600 episodes gets 0.19, and with 5 episodes per update it gets 0.26.
- **Implication:** the submission's single-number results (Table 1) are not reproducible as stated. The paper needs seed distributions, and the training instability should be named as a limitation or fixed before submission.

**2. Master objective × Worker reward (C).**
- return_min + team (0.675) is best. softmin + team (0.568, Δ −0.11, n.s.) and step_min + team (0.443, Δ −0.23, n.s.) cannot be distinguished from it with 8 seeds.
- **Team reward against own reward:** every own-reward arm is significantly worse after Holm correction (Δ −0.33 to −0.48, p ≤ 0.042). The one robust, publishable ablation here is that **a shared team reward for Workers matters**.
- The objective itself (return_min vs softmin vs step_min) is **not** settled. The maximin story in the paper needs more seeds or softer wording.

**3. Channel dependence: does z carry information?** This is the reviewers' core question. Details are in `z_channel_findings.md`.
- **Removing the channel during training** (z fixed at zero, n = 20): SR **0.216** against MAPS\* **0.685** (paired Δ ≈ −0.43 [−0.62, −0.22], Holm p ≈ 0.0005).
- **Swapping in another seed's Master at eval time** (exploratory): 0.390, against 0.515 with zero z. Paired own − swap = +0.295 [+0.12, +0.48]. Workers depend on the specific code their own Master learned.
- **Eval-time zeroing depends on config and seed.**
  - MAPS\*: 0.685 → 0.515 over 20 seeds; 6/20 seeds collapse to 0, and about 7/20 ignore z.
  - Some configs do better with z zeroed, e.g. return_min ent 0.01 at 3,600 episodes: 0.27 trained against 0.83 zeroed.
  - The shipped checkpoints (old harness, 6-car suite) also show zero_master ≥ normal in the parallel layouts.
  - **So the channel is used, but not in every seed.**
- The **random-z training control is uninformative:** Workers trained on per-step noise do badly under that noise (0.15) but well with any steady z. Don't cite it as "z content does not matter".
- **Bug found:** `eval_job.py` takes the z override only from its own `--proto-plan` flag, not from the training run. Matched evals were rerun by hand and the conclusion holds. Fix this before the next night.

**4. Robustness (G), MAPS\*, 8 seeds.**
- Flat under every perturbation tested:
  - z latency of 1–5 steps
  - z packet loss of 10–90%
  - position noise up to σ = 8 m
  - velocity noise up to σ = 2 m/s
- SR stays at 0.665–0.678 against 0.675 clean. The noise hooks are active (outcomes do change across reps), so this is real robustness.
- The flatness under latency and loss alongside the sensitivity to zeroing suggests z changes little within an episode. It acts more like a per-episode code than a step-by-step command, which is worth stating and probing.
- This answers the V2I-imperfection concern positively.

**5. Generalisation (D).**
- Held-out SR is consistently below the same configs when they are in training:
  - unseen base templates (lobo): mean gap ≈ −0.23 (range −0.03 to −0.41)
  - unseen rotations (loro, n = 5): −0.07 to −0.45
  - unseen turn classes (loto): −0.19 to −0.51; loto_f2 (LRS, RSS) is worst at 0.146
- loto_f0 (all-straight, SSS) is the exception: +0.09, the easiest class.
- **Implication:** report the generalisation gap honestly. The present method largely memorises its scenario pool, and that answers the reviewers' "only 18 scenarios" concern only partly.

**6. Embedding size d (E, 8 seeds; d1, d2 and d4 also 16 or 20 seeds).**

| d | SR |
|---|---:|
| 1 | 0.565 (n = 16) |
| 2 | 0.576 (n = 16) |
| 4 (MAPS\*) | 0.685 (n = 20) |
| 8 | 0.32 |
| 16 | 0.36 |
| 32 | 0.23 |

d ≤ 4 is not distinguishable from d = 4. Larger d is clearly worse, likely because it is harder to optimise. Recommend keeping d = 4 and showing the curve.

**7. Controls.**
- **Master hides the background vehicles:** 0.569 (n = 16, Δ −0.12, n.s.). Removing background observations from the Master costs little, so its role in handling uncontrolled traffic is not demonstrated.

## Mapping to the reviewers' concerns

| concern | status after tonight |
|---|---|
| Statistical rigour and seeds | Infrastructure done (8–20 seeds, paired hierarchical bootstrap, Holm). It reveals wide CIs and bimodal seeds, which the paper must show. |
| Does the Master or z actually help? | Yes, with caveats. Training without z: −0.43 to −0.47. A swapped Master hurts. Several seeds ignore z. |
| Objective and reward choice | Team reward is clearly needed. The specific maximin objective is not separable from softmin or step_min at n = 8. |
| Robustness to communication imperfections | Strong positive result (flat curves). |
| Generalisation and scenario diversity | Negative to mixed: gaps of 0.2–0.5 on held-out structure. |
| Baselines (MAPPO, QMIX, etc.) | **Not run tonight.** Still open. |
| Larger and denser layouts (D/R) | **Not run.** Still open; a decision is pending in PREREGISTRATION. |

## Recommended next steps (in priority order)

1. **Fix training instability before adding experiments.** Bimodal seeds and the budget collapse undermine every comparison. Options to test:
   - learning-rate annealing
   - larger batch (the episodes-per-update effect seen in H)
   - checkpoint-averaged or EMA weights (pre-registered, not "best-checkpoint")
   - reward normalisation
2. **Fix the eval-override default** in `eval_job.py` / `run_job.py`, so a run is evaluated under its training `proto_plan` unless told otherwise.
3. **Freeze PREREGISTRATION v1.** Decide the remaining [DECIDE] items (initial speed 10 vs 20, step reward, position range), filling in tonight's numbers for the canonical config and budget.
4. **Baselines** under the same protocol, as the largest remaining reviewer gap.
5. **Probe z:** linear decoding of conflict order and time-to-conflict, plus a time-shuffled z control within a seed. This would turn the swap result into an interpretable claim.
6. More seeds (n ≥ 16) for the C objective comparison, if the maximin claim stays in the paper.
7. The D/R layouts and the turning-intention input.

## Not done or caveats

- PREREGISTRATION is still `draft`. Tonight ran under `ALLOW_UNFROZEN=1`, so every result is provisional until v1 is frozen.
- The extension seeds and the post-hoc evals (matched z, swap) were not pre-registered. They are labelled as such.
- The WP-S0 shipped-checkpoint run used the old scalability harness, not protocol v1.
- Nothing was pushed or merged. The night branch still needs review before any merge into `resubmission`.
