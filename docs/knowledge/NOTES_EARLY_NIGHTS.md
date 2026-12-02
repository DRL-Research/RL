# MAPS resubmission: notes on the early experimental nights (2026-11-27 to 2026-11-30)

Compiled 2026-12-02 from the reports as written (read-only). Abbreviations for cited files:

- `R28/` = `/Users/gil/PycharmProjects/RL-mq/docs/reports/2026-11-28/`
- `R28b/` = `/Users/gil/PycharmProjects/RL-mq/docs/reports/2026-11-28b/`
- `R29/` = `/Users/gil/PycharmProjects/RL-mq/docs/reports/2026-11-29/`
- `R29sb/` = `/Users/gil/PycharmProjects/RL-sb/docs/reports/2026-11-29/`. These files exist only in RL-sb: `REPORT.md` (the P3 auto-report), `F2_eval_id_trained_stats.md` and `F2_eval_all_trained_stats.md`.
- `R30/` = `/Users/gil/PycharmProjects/RL-mq/docs/reports/2026-11-30/`
- `RUNBOOK` = `RL-mq/docs/NIGHTLY_RUNBOOK.md`; `PREREG` = `RL-mq/docs/PREREGISTRATION.md`; `OBS` = `RL-mq/docs/obs_spec.md`

Cross-checks:
- The RL-night copy of 2026-11-28 and the RL-sb copies of 2026-11-28 / 2026-11-28b are identical to the RL-mq copies (diff found no differences).
- RL-night and RL-sb have older versions of `NIGHTLY_RUNBOOK.md`, and RL-sb has an older `obs_spec.md`. These were not compared line by line. The RL-mq versions, which carry the latest revisions, were used.

SR = success rate (all controlled cars arrive, no crash). Unless stated otherwise, CIs are 95%.
- "Seed bootstrap CI" = percentile bootstrap over training seeds.
- "Paired hierarchical" = the paired hierarchical bootstrap in `compare.py`: seeds resampled per method, scenarios shared, B = 10,000, Holm correction within each table.
- The `*_stats.md` files are the pre-registered primary test.

---

## 0. Pre-night context (2026-11-27, Night-0 setup; RUNBOOK §1.2a–1.2c, PREREG)

- **Base.** Branch `resubmission`, created from `origin/scalability-suite` (5928d83). The branch's own training entry point crashed as committed. A single-Master refactor (`HIERARCHY_MODE='single'`, `train_single_master.py`) was written (RUNBOOK §1.2a–b).
- **Layout S.** 18 base templates × 4 rotations = 72 configs, 3 controlled + 2 constant-speed background cars, 50-step cap at 1 Hz, binary action (0 = SLOWER/yield, 1 = FASTER/go) (PREREG; OBS).
- **S splits** (RUNBOOK §1.2c): `id` 57/15 (80/20, stratified by turn combination); `lobo_f0..5` 60/12; `loto_f0..3` ({SSS}=32, {RRR}=16, {LRS,RSS}=12, {LLL,LLR,LRR}=12); `loro_r0..3` 54/18; `all` 72. Generated with `make_splits.py --seed 20261127`.
- **Protocol facts found** (RUNBOOK §1.2c):
  1. With a deterministic policy and dynamics, reps are exact copies. Eval runs 1 rep for deterministic conditions and 5 for stochastic ones, so seeds are the only lever for CIs.
  2. Worker weights were never loaded in the old eval helpers: SB3 `load()` was called on an instance. Old evals ran a trained Master with random Workers. Fixed with `set_parameters`.
  3. Collisions were undercounted: `info["crashed"]` is car 0 only.
  4. The Master action is clipped to [−1, 1], not tanh.
- **Other paper/code mismatches** (RUNBOOK §1.2b):
  - Per-step reward: code gives +5 above 12 m/s and −5 otherwise; the paper says −5.
  - Initial speed: code 10 m/s, paper 20.
  - Positions are clipped at ±100 m.
  - Kinematics row ordering gave old-path Workers the wrong vehicle's state.
  - The original maximin was a per-step min.
- **WP0 calibration** (RUNBOOK §1.2c):
  - With the scalability-suite hyperparameters (agent_lr 3e-3, ent 0.05, γ 0.9), MAPS on S takes 291 s per 1,800 episodes on 1 core (≈0.08 core-h).
  - Success peaks at 0.43 (episodes 1,001–1,200), then collapses to ≈0.07. **It does not reproduce the paper's 99%.**
  - WP0 sweep: agent_lr {3e-3, 3e-4} × ent {0.05, 0.01} × γ {0.90, 0.99} × master-reward {step_min, return_min} × 2 seeds, on `eval_all`.
- **PREREGISTRATION v1** stayed `status: draft` for all of these nights. Every night ran with `ALLOW_UNFROZEN=1`, so all results are provisional (`R28/SUMMARY.md`; `R28b/REVIEW_SUMMARY.md` §5).
  - Open [DECIDE] items: D/R layouts, position range, step reward, initial speed, episode budget, canonical hyperparameters.
  - Statistics plan: seed = unit; t-interval for n ≥ 8, else percentile bootstrap; paired hierarchical bootstrap B = 10,000 + Holm; TOST ±5 pt; no episode pooling (the submission's Fisher test is retired).

---

## 1. Night 1: 2026-11-27 → 28 (autopilot on layout S, legacy trainer)

Files: `R28/SUMMARY.md`, `autopilot_report.md`, `checkins.md`, `z_channel_findings.md`, `B_stability_stats.md`, `C_objective_stats.md`, `X_pooled_*.md`, `X_swap_eval_all.md`.

### Goal
Reproduce MAPS under protocol v1 on S. Pick canonical hyperparameters, budget and objective (MAPS\*). Then run objective ablations, generalisation, controls (z channel), d-sweep and robustness.

### Setup
- Unattended run, 19:56 → 05:15, on branch `night-2026-11-27` (worktree `RL-night`), layout S (72 configs).
- 392 training jobs with their evals:
  - 334 from the autopilot (phases B, C, D, E, H);
  - 58 agent-added extension seeds (`X_extension`).
- Also: 129 robustness evals (G), the WP-S0 shipped-checkpoint eval, and 80 post-hoc evals (matched-condition and Master swap).
- 0 failures (`R28/SUMMARY.md`).
- Eval: `eval_all` (72 configs), deterministic Master z, argmax Workers, final checkpoints.
- **Later relabelled "legacy trainer, degenerate S"; not method evidence** (RUNBOOK Revision 2026-11-28).

### Pre-registered decisions (rules in `scripts/nightly/autopilot.py`; `R28/SUMMARY.md`, `R28/autopilot_report.md`)

| Rule | Outcome |
|---|---|
| **R-B** | Top 4 of the WP0 sweep (16 configs × 2 seeds): `lr3e-4_ent0.01_g0.99_step_min`, `lr3e-4_ent0.05_g0.99_step_min`, `lr3e-4_ent0.01_g0.99_return_min`, `lr3e-4_ent0.05_g0.99_return_min`. The submission's hyperparameters (lr 3e-3, γ 0.90) ranked lower: 0.65 vs 0.96 on 2 seeds. |
| **R-C** | Canonical = `lr3e-4_ent0.05_g0.99_return_min`, 1,800 episodes, mean SR 0.6753 (n = 8), "1800 within 0.05 of best 3600". The best 3,600-episode arm (step_min ent 0.01, 0.681) did not clear the +0.05 margin (`checkins.md` 22:05). |
| **R-M** | MAPS\* = `return_min__team`, i.e. `--agent-lr 3e-4 --ent-coef 0.05 --gamma 0.99 --gae-lambda 0.95 --master-reward return_min --worker-reward team`, budget 1800, SR 0.675, `below_reproduction_threshold: false`. |
| **R-G** | No gate stops the night. If MAPS\* mean SR < 0.5 the later phases still run (`autopilot.py` line 17). No gate stopped this night. |

### Phase B: stability (4 configs × {1800, 3600} × 8 seeds)

Eval_all, trained z. Seed-bootstrap CIs are from `autopilot_report.md`; t-intervals and paired tests are from `B_stability_stats.md`.

| arm | SR [boot CI] | t-CI (B_stats) | collision |
|---|---|---|---|
| ent0.01 return_min ep1800 | 0.352 [0.083, 0.663] | [-0.031, 0.736] | 0.648 |
| ent0.01 return_min ep3600 | 0.273 [0.042, 0.578] | [-0.070, 0.615] | 0.727 |
| ent0.01 step_min ep1800 | 0.627 [0.340, 0.870] | [0.280, 0.974] | 0.373 |
| ent0.01 step_min ep3600 (ref) | 0.681 [0.372, 0.938] | [0.305, 1.056] | 0.319 |
| **ent0.05 return_min ep1800 (MAPS\*)** | **0.675 [0.436, 0.882]** | [0.388, 0.963] | 0.326 |
| ent0.05 return_min ep3600 | 0.189 [0.028, 0.439] | [-0.096, 0.474] | 0.812 |
| ent0.05 step_min ep1800 | 0.443 [0.182, 0.708] | [0.100, 0.785] | 0.557 |
| ent0.05 step_min ep3600 | 0.613 [0.298, 0.899] | [0.233, 0.993] | 0.387 |

- Paired vs the `step_min ep3600 ent0.01` ref (`B_stability_stats.md`):
  - ent0.05 return_min ep3600: Δ −0.491 [−0.828, −0.106], p = 0.0075, Holm 0.0525.
  - ent0.01 return_min ep3600: Δ −0.408, Holm 0.279.
  - All others n.s. (Holm ≥ 0.6).
- Eval-time **zero z** and **random z** (`autopilot_report.md`):
  - Zero z was often ≥ trained z. Example: ent0.01 return_min ep3600 got 0.825 zeroed vs 0.273 trained; step_min ep3600 got 0.776–0.773 zeroed.
  - Random z collapses at 1,800 episodes (0.027–0.061) but much less at 3,600 (0.32–0.59).
- **Conclusions at the time** (`SUMMARY.md` §1, `checkins.md` 22:05):
  - The 2-seed sweep suggested ≈0.96. With 8 seeds the best configs sit at 0.63–0.68 with CIs of about ±0.3.
  - Outcomes are **bimodal**: each seed solves almost everything or almost nothing.
  - More training is not reliably better: return_min ent 0.05 drops 0.675 → 0.189 at 3,600; step_min improves with budget.
  - t-intervals are a poor fit (they run below 0 and above 1); use bootstrap.
  - "The submission's single-number results (Table 1) are not reproducible as stated."

### Exploratory sampled-z eval (64 phase-B runs; `checkins.md` 22:40)

Mean SR by eval-time z: trained (deterministic) 0.482, zero 0.539, random 0.245, sampled 0.205.

- The train/eval mismatch hypothesis was **rejected**: sampled z is worse.
- Zero z ≥ trained z on 46/64 seeds. Zero led by more than 0.1 on 20 seeds and trailed by more than 0.1 on 17.
- Conclusion then: "Workers get no measurable benefit from the Master's information"; z only has to look in-distribution. The first checkpoint tested scored 0.00 sampled, 0.00 trained, 1.00 zero, 0.90 random.

### Phase C: Master objective × Worker reward (canonical hyperparameters, 8 seeds; `C_objective_stats.md`, `autopilot_report.md`)

| arm | SR [boot CI] | Δ vs return_min__team [CI] | Holm p |
|---|---|---|---|
| return_min__team (ref) | 0.675 [0.436, 0.882] | – | – |
| softmin__team | 0.568 [0.335, 0.799] | −0.108 [−0.429, +0.229] | 0.5183 |
| step_min__team | 0.443 [0.182, 0.708] | −0.233 [−0.573, +0.123] | 0.3822 |
| mean__team | 0.332 [0.062, 0.625] | −0.344 [−0.689, +0.045] | 0.1974 |
| cvar__team | 0.253 [0.062, 0.486] | −0.422 [−0.722, −0.087] | 0.0420 |
| step_min__own | 0.349 [0.278, 0.425] | −0.326 [−0.564, −0.069] | 0.0420 |
| softmin__own | 0.321 [0.229, 0.441] | −0.354 [−0.599, −0.090] | 0.0385 |
| cvar__own | 0.295 [0.155, 0.453] | −0.380 [−0.642, −0.087] | 0.0420 |
| return_min__own | 0.220 [0.168, 0.280] | −0.455 [−0.679, −0.203] | 0.0036 |
| mean__own | 0.194 [0.076, 0.344] | −0.481 [−0.727, −0.203] | 0.0064 |

- Every own-reward arm is significantly worse after Holm (Δ −0.33 to −0.48, p ≤ 0.042). "The one robust, publishable ablation here is that a shared team reward for Workers matters" (`SUMMARY.md` §2).
- return_min vs softmin vs step_min is **not settled** at n = 8. The maximin story needs more seeds or softer wording.
- Zero-z SR per arm is in `autopilot_report.md`. Examples: return_min__team 0.264 zeroed; step_min__team 0.566 zeroed.

### Phase G: robustness of MAPS\* (eval-time, 8 seeds; `autopilot_report.md`)

- Clean 0.675.
- Latency 1/2/3/5 steps: 0.667 / 0.665 / 0.672 / 0.668.
- Packet loss 0.1–0.9: 0.668–0.673.
- Position noise σ 1/2/4/8 m: 0.672 / 0.668 / 0.666 / 0.670.
- Velocity noise σ 0.5/1/2 m/s: 0.666 / 0.668 / 0.678.
- Overall range 0.665–0.678.

Interpretation then (`SUMMARY.md` §4): "flat under every perturbation". The noise hooks are active, so this was read as real robustness and as a positive answer to the V2I-imperfection concern. Flatness under latency and loss alongside sensitivity to zeroing suggested z behaves like a per-episode code rather than a step-by-step command. This reading was later revised: night 2 called flat robustness "consistent with z carrying little information" (`R29/NIGHT2_REVIEW_SUMMARY.md` §1).

### Phase D: generalisation (held-out SR vs the same configs when trained on all; `autopilot_report.md`)

| split | n | held-out SR [CI] | trained-on-all | gap |
|---|---|---|---|---|
| lobo_f0 | 8 | 0.354 [0.083, 0.615] | 0.698 | −0.344 |
| lobo_f1 | 8 | 0.500 [0.167, 0.833] | 0.688 | −0.188 |
| lobo_f2 | 8 | 0.594 [0.344, 0.833] | 0.625 | −0.031 |
| lobo_f3 | 8 | 0.250 [0.052, 0.500] | 0.656 | −0.406 |
| lobo_f4 | 8 | 0.448 [0.146, 0.750] | 0.688 | −0.240 |
| lobo_f5 | 8 | 0.500 [0.167, 0.833] | 0.698 | −0.198 |
| loro_r0 | 5 | 0.589 [0.189, 0.989] | 0.660 | −0.071 |
| loro_r1 | 5 | 0.200 [0.000, 0.578] | 0.653 | −0.453 |
| loro_r2 | 5 | 0.533 [0.156, 0.911] | 0.708 | −0.175 |
| loro_r3 | 5 | 0.478 [0.133, 0.822] | 0.681 | −0.203 |
| loto_f0 (SSS) | 8 | 0.762 [0.492, 0.965] | 0.676 | **+0.086** |
| loto_f1 | 8 | 0.336 [0.078, 0.625] | 0.688 | −0.352 |
| loto_f2 (LRS, RSS) | 8 | 0.146 [0.021, 0.312] | 0.656 | −0.510 |
| loto_f3 | 8 | 0.490 [0.146, 0.833] | 0.677 | −0.187 |

Conclusion then: the mean lobo gap is ≈ −0.23. "The present method largely memorises its scenario pool" (`SUMMARY.md` §5).

### Phase E: controls and d-sweep (8 seeds pre-registered; `autopilot_report.md`)

- Trained z, eval_all:
  - train_zero_z 0.255 [0.095, 0.488]
  - train_random_z 0.498 [0.201, 0.783]
  - master_hides_background 0.566 [0.243, 0.868]
- d-sweep:
  - trained z: d1 0.622, d2 0.470, d4 (MAPS\*) 0.675, d8 0.321, d16 0.356, d32 0.231
  - zero z: d1 0.748, d2 0.490, d8 0.300, d16 0.255, d32 0.337

### Extension seeds and post-hoc z analysis (not pre-registered; `z_channel_findings.md`, `X_pooled_*.md`, `X_swap_eval_all.md`)

Extra seeds were queued at 03:20, before any of their results were seen: MAPS\* seeds 10–19, train_zero_z / train_random_z seeds 8–19, and d1 / d2 / master_hides_background seeds 8–15 (`checkins.md` 03:20).

Pooled results, eval_all, trained-eval z (`X_pooled_eval_all_trained.md`):

| arm | n | SR [CI] | Δ vs maps_star [CI] | Holm p |
|---|---|---|---|---|
| maps_star | 20 | 0.685 [0.514, 0.855] | – | – |
| train_random_z | 20 | 0.765 [0.593, 0.936] | +0.080 [−0.145, +0.300] | 1.0 |
| d2 | 16 | 0.576 [0.342, 0.809] | −0.109 [−0.373, +0.155] | 1.0 |
| master_hides_background | 16 | 0.569 [0.319, 0.818] | −0.116 [−0.392, +0.154] | 1.0 |
| d1 | 16 | 0.565 [0.394, 0.736] | −0.120 [−0.341, +0.099] | 1.0 |
| train_zero_z | 20 | 0.258 [0.130, 0.387] | **−0.426 [−0.617, −0.217]** | **0.0005** |

- On eval_id (`X_pooled_eval_id_trained.md`):
  - maps_star 0.673
  - train_zero_z 0.263 (Δ −0.410 [−0.613, −0.193], Holm 0.0006)
  - train_random_z 0.753 (+0.080, Holm 0.9672)
  - master_hides_background 0.583 (−0.090, Holm 0.9672)
- Eval_all, zero z (`X_pooled_eval_all_zero.md`; ref d1 0.597):
  - d2 0.591, maps_star 0.515, train_random_z 0.549, train_zero_z 0.216
  - train_zero_z vs d1: Δ −0.381, Holm 0.0004
- Eval_all, random z (`X_pooled_eval_all_random.md`): maps_star 0.114 [0.013, 0.215]; train_random_z 0.152 [0.043, 0.260] (Δ −0.038, Holm 0.5841).
- **Bug found:** `eval_job.py` took the z override only from its own `--proto-plan` flag. The "trained" eval of train_zero_z / train_random_z therefore fed those Workers the decoupled Master's z. Matched evals were rerun by hand (60 evals) (`checkins.md` 04:55, 05:20).
- **Training-time ablation, matched conditions** (`z_channel_findings.md` §1):

  | arm | eval | n | SR |
  |---|---|---|---|
  | MAPS\* | own Master z | 20 | 0.685 [0.514, 0.855] |
  | train_zero_z | zero (matched) | 20 | 0.216 [0.167, 0.265] |
  | train_zero_z | Master z (mismatched) | 20 | 0.258 [0.130, 0.387] |
  | train_random_z | random (matched) | 20 | 0.152 [0.043, 0.260] |
  | train_random_z | zero | 20 | 0.549 [0.334, 0.763] |
  | train_random_z | decoupled Master z | 20 | 0.765 [0.593, 0.936] |

  ΔSR ≈ −0.43 [−0.62, −0.22], Holm p ≈ 0.0005. That figure is for the mismatched eval; the matched value is lower still.
- **Eval-time ablation and Master swap on MAPS\*** (20 seeds; `z_channel_findings.md` §2):

  | Workers receive | all 20 seeds | 17 seeds with own SR > 0.2 |
  |---|---|---|
  | own Master z | 0.685 | 0.806 |
  | zero z | 0.515 | 0.582 |
  | swapped Master (seed i+1) | 0.390 | 0.442 |
  | i.i.d. random z | 0.114 | – |

  - Own − swap = **+0.295 [+0.123, +0.482]** (percentile bootstrap over seeds). Own > swap in 11/20 seeds, own < swap in 4/20.
  - 6/20 seeds collapse to 0 under zero z; about 7/20 seeds largely ignore z.
  - `X_swap_eval_all.md`: maps_star_swap 0.390 [0.174, 0.605], collision 0.610.
- **Conclusions at the time:**
  - z is used and carries seed-specific learned content: training without it costs ≈45 pt, and a foreign Master hurts more than silence.
  - It is not used in every seed.
  - train_random_z is an odd control (a noise regulariser, not an ablation) and must not be cited as "z content does not matter".
  - The submission's Table 3a (eval-time zeroing on a different config) is not supported as worded.
  - SUMMARY's reviewer map: "Does the Master or z actually help? Yes, with caveats."
- **These conclusions were superseded the next day.** The legacy trainer had a Worker log-prob bug and S is degenerate (`R28b/REVIEW_SUMMARY.md`).

### Phase H: filler (`autopilot_report.md`)
- maps_star_ep3600: 0.189 [0.028, 0.439]
- maps_star_seeds8_9: 0.264 (n = 2)
- maps_star_update1: 0.601 [0.314, 0.870]
- maps_star_update5: 0.262 [0.043, 0.542]

`SUMMARY.md` reports "with 5 episodes per update it gets 0.26".

### WP-S0: shipped checkpoints (old scalability harness, 6-car suite, not protocol v1)
- In `RL-night/results/S0_shipped_checkpoints/SUMMARY.md`, zero_master ≥ normal in every parallel layout (benefit −3.3% to −0.6%).
- In chain layouts the benefit is mixed: −19.4% at 2 intersections, then +2.2 / +2.8 / +8.0% at 3–5 intersections.
- `R28/SUMMARY.md` notes only that "zero_master ≥ normal in the parallel layouts".

### Recommended next steps recorded (`R28/SUMMARY.md`)
1. Fix the training instability: lr annealing, larger batch, EMA/checkpoint averaging, reward normalisation.
2. Fix the eval-override default.
3. Freeze PREREG v1.
4. Run the baselines.
5. Probe z (linear decode; time-shuffled z).
6. Use n ≥ 16 seeds for the objective comparison.
7. D/R layouts and the turning-intention input.

---

## 2. Day/Pipeline 2: 2026-11-28 (branch `stab-baselines`, worktree `RL-sb`): instability fix, SC benchmark, baselines

Files: `R28b/PIPELINE2_PREREG.md` (written 14:55, before any SC result), `REPORT.md`, `REVIEW_SUMMARY.md`, `F_eval_{id,all}_trained_stats.md`, `reference_policies_eval_id.txt`, `WHY_MAPS_WEAK_AND_NIGHT2_PLAN.md`.

### Diagnosis of the instability (`REVIEW_SUMMARY.md` §1; commit `430f3e8`)

- **Root cause (a bug).** In `train_agents_with_bootstrap`, actions reach `evaluate_actions` as (T, 1) floats. The log-prob broadcasts to a T×T matrix and row 0 is taken, so every advantage multiplied log π(a₀ | sⱼ).
  - Workers never really learned: p(go) stayed at about 0.5, a knife-edge under argmax.
  - This explains the bimodal seeds. Late drift toward "yield" explains the 3,600-episode collapse.
- **Also found:**
  - The "PPO" was one full-batch vanilla PG step: the clip range and epochs were never used.
  - Value-head gradient norms of ~2,000–5,000 swamped the 0.5 grad-clip, scaling policy gradients by ~1e-4.
  - The Master std barely moved.
- **Flags added** (legacy behaviour by default, bit-exact): `--fix-worker-logprob`, `--reward-scale 0.01`, real clipped PPO (`--n-epochs/--batch-size/--target-kl`), `--lr-schedule linear`, `--ema`, `--save-at`, `--diag-log`.

### The benchmark problem: S is degenerate; SC is built (`REVIEW_SUMMARY.md` §2; commit `9e94d86`)

- **On S `eval_all`:** always-go 1.000, IDM 0.917, always-yield 0.000. Every learned method reaches ≈1.0 there too.
- **SC** = 18 conflict-requiring templates × 4 rotations = 72 configs, 3 controlled + 2 background, 10 turn combos. 16 of 18 templates have a controlled-vs-controlled conflict.
- **Per-rotation filters:** always-go crashes; always-yield fails; 13–43% of 216 open-loop delay plans succeed; the best plan is collision-free.
- **Reference policies on SC:**

  | policy | eval_all | eval_id |
  |---|---|---|
  | always-go | 0.00 | 0.00 |
  | always-yield | 0.00 | 0.00 |
  | random | 0.34 | 0.37 (per rep 0.333–0.444, sd 0.050) |
  | IDM | 0.69 | 0.722 (team_time 8.077) |
  | oracle best plan | 1.00 | 1.00 (team_time 7.556) |

  Sources: `REVIEW_SUMMARY.md`; `reference_policies_eval_id.txt`.
- **Caveats:**
  - Best plans are short: one car yields for one step in 16 of 18 templates, so SC tests *who yields*.
  - Rotations 1 and 3 behave differently from 0 and 2 (an env asymmetry), so the filters are applied per rotation.
- **SC splits:** `id_train` 54 / `eval_id` 18 (× 5 reps; 1 rep for deterministic policies). `tune_train` 36 / `eval_val` 18, carved from `id_train` by `make_val_split.py --seed 20261128`. All selection is on `eval_val` (`PIPELINE2_PREREG.md`).

### Stage S1: stability confirmation on SC (7 configs, seeds 100–107, 3,600 episodes, `--ema 0.995 --save-at 1800,3600`)

**Rule R-S1:**
- Within a config: raw unless EMA is better by > 0.02; 1,800 unless 3,600 is better by > 0.03.
- Across configs: highest mean val SR. Within 0.02 of the best, tie-break on lower std, then fewer seeds below 0.5, then list order.

Val SR (`R28b/REPORT.md`):

| config | 1800 EMA | 1800 raw | 3600 EMA | 3600 raw | chosen | std | seeds < 0.5 |
|---|---|---|---|---|---|---|---|
| legacy | 0.076 | 0.097 | 0.076 | 0.181 | 3600_raw | 0.257 | 7 |
| fixlp_rs | 0.160 | 0.264 | 0.410 | 0.403 | 3600_raw | 0.165 | 4 |
| **ppo_rs** | 0.194 | 0.361 | 0.389 | **0.417** | 3600_raw | 0.142 | 6 |
| fixlp_lin | 0.000 | 0.007 | 0.236 | 0.201 | 3600_ema | 0.235 | 7 |
| fixlp_rs_lin | 0.076 | 0.146 | 0.201 | 0.187 | 3600_raw | 0.136 | 8 |
| fixlp | 0.042 | 0.139 | 0.222 | 0.167 | 3600_ema | 0.126 | 8 |
| fixlp_wsample | 0 | 0 | 0 | 0 | 1800_raw | 0 | 8 |

- **Decision:** `ppo_rs` (real PPO + reward scale 0.01), 3,600 episodes, raw weights. EMA gave no benefit.
- Worker action sampling in training fails outright: it drives p(go) → 1.
- On S (4-seed screen), every fixed variant gets ≈1.0, vs 0.07 for legacy at 3,600.

### Stage T: equal tuning (seeds 100–101, 3,600 episodes, train tune_train, select on eval_val)

**Rule R-T:** highest val SR. Within 0.02 of the best, lower censored travel time, then grid order.

| method | selected | val SR |
|---|---|---|
| MAPS | lr 1e-4, ent 0.01 | 0.58 (tied with lr 3e-4 ent 0.01) |
| central_ppo | lr 1e-3, ent 0.01 | 0.33 |
| mappo | lr 1e-3, ent 0.01 | 0.81 |
| ippo | lr 1e-3, ent 0.05 | 0.75 |
| uncompressed | lr 1e-3, ent 0.01 | 0.31 |
| qmix | lr 1e-4, ε-decay 900 | 0.81 |
| vdn | lr 1e-3, ε-decay 450 | 0.89 |
| IDM | headway 1.5 | 0.72 |

Source: `R28b/REPORT.md`.

- Grids: PPO family lr {1e-4, 3e-4, 1e-3} × ent {0.01, 0.05}; QMIX/VDN lr {1e-4, 5e-4, 1e-3} × ε-decay {450, 900}; IDM headway {0.5, 1, 1.5, 2.5}.
- Known asymmetry: MAPS also had the S1 selection, which amounted to 56 extra runs.

### Stage F: final comparison (seeds 0–7; the plan was 16, cut to 8 at the author's request)

Training on `id_train`. eval_id = 18 configs × 5 reps. Paired hierarchical results are from `F_eval_id_trained_stats.md` (Holm vs maps_fixed); seed-bootstrap results are from `REPORT.md`.

| method | eval_id SR [boot CI] | seeds < 0.5 | eval_all SR | Δ vs maps_fixed, eval_id [CI], Holm p | eval_all Holm p |
|---|---|---|---|---|---|
| vdn | 0.861 [0.806, 0.917] | 0 | 0.851 | +0.438 [+0.250, +0.618], 0.0009 | 0.0009 |
| qmix | 0.854 [0.792, 0.910] | 0 | 0.833 | +0.431 [+0.236, +0.625], 0.0009 | 0.0009 |
| idm (1 run) | 0.722 | – | 0.694 | +0.299 [+0.014, +0.556], 0.1570 | 0.0009 |
| mappo | 0.625 [0.556, 0.701] | 0 | 0.620 | +0.201 [+0.021, +0.396], 0.1570 | 0.0050 |
| ippo | 0.583 [0.382, 0.750] | 2 | 0.552 | +0.160, 0.4314 | 0.7052 |
| **maps_fixed** | **0.424 [0.299, 0.521]** (std 0.176, min 0.06, max 0.56) | 3 | 0.415 | – | – |
| maps_fixed_zero_z | 0.368 [0.278, 0.458] | 5 | 0.384 | −0.056 [−0.285, +0.174], 0.6361 | 1.0 |
| uncompressed | 0.257 [0.139, 0.375] | 7 | 0.345 | −0.167, 0.3720 | 1.0 |
| central_ppo | 0.194 [0.111, 0.278] | 8 | 0.399 | −0.229, 0.1218 | 1.0 |
| maps_legacy (1,800 episodes) | 0.035 [0.007, 0.076] | 8 | 0.040 | −0.389 [−0.562, −0.215], 0.0009 | 0.0009 |

- TOST at ±0.05: no method is equivalent to maps_fixed (`REPORT.md`).
- MAPS failures: 64 of 144 held-out episodes are cc crashes and 19 are cb crashes; 0 timeouts. Joint-solved travel time is 9.3 steps for MAPS vs 8.6 for QMIX (`REVIEW_SUMMARY.md` §3).
- **Primary claims** (`PIPELINE2_PREREG.md`):
  1. Fixed vs legacy: the fix works (0.04 → 0.42, Holm p < 0.001).
  2. Fixed vs zero_z: no z effect on SC (Δ +0.06, CI [−0.10, +0.19]). Detecting it would need on the order of 100 seeds per arm.
  3. vs baselines: QMIX/VDN are significantly better; MAPPO/IDM are significantly better on eval_all (Holm ≤ 0.005); on eval_id they reach Holm p 0.16.
- **Conclusions at the time** (`REVIEW_SUMMARY.md` TL;DR, §4): "the paper's central claims (MAPS beats alternatives, and the proto-plan is what helps) are **not supported** on a non-degenerate benchmark". The options raised:
  - (a) reposition MAPS as interpretable/communication-light;
  - (b) investigate why MAPS is weak;
  - (c) make the benchmark/protocol finding the contribution.

### Diagnosis: why MAPS is weak (`R28b/WHY_MAPS_WEAK_AND_NIGHT2_PLAN.md`)

- **Information is not the problem.** MAPPO/IPPO/QMIX/VDN actors see only their own 4-D state and reach 0.58–0.86. End-of-training no-crash rate: MAPS 0.40, IPPO 0.67, QMIX 0.81.
- **Cause 1: throttled Worker updates.** Policy and value heads share one optimiser and one 0.5 grad-clip. The value gradient (norm about 10) shrinks policy steps about 20×. Per-update KL ≈ 0.0000, clip fraction 0.
- **Cause 2: the Master std never shrinks** (1.0 → 0.94–1.14), so training-time z is mostly noise. Eval probes on the 8 maps_fixed runs (held-out):
  - Master z 0.42
  - random z **0.48**
  - Master z sampled as in training 0.46
  - z = 0 0.19 ("a distribution-shift artefact")
- **Probes** (seeds 100–101, 3,600 episodes, val SR):

  | variant | val SR | z = 0 at eval | random z at eval |
  |---|---|---|---|
  | S1 reference | 0.17, 0.44 | – | – |
  | grad-clip 10 | 0.44, 0.44 | 0.39, 0.22 | 0.23, 0.24 |
  | Master std 0.2 | 0.56, 0.39 | 0.44, 0.33 | 0.37, 0.34 |
  | clip 10 + std 0.2 | 0.33, 0.61 | – | – |
  | **clip 10 + std 0.2 + lr 1e-3** | **0.72, 0.67** | 0.56, 0.78 | 0.47, 0.54 |

  With the last variant, random z hurts (0.50 vs 0.69), so Workers do read z. But z = 0 ≈ Master z (0.67 vs 0.69).
- **Cause 3: structural.** The Master learns through a high-variance PG on a 4-D Gaussian from a sparse min-return. The remedy proposed was a differentiable channel (DIAL/CommNet/TarMAC style).
- **Fairness issue:** the selected baseline lrs sat on the grid edge (1e-3 at the top for MAPPO/IPPO/central PPO/uncompressed/VDN; 1e-4 at the bottom for QMIX). This prompted the grid-edge extension.
- **Night-2 plan:** 5 seeds per arm by default, with the escalation rule. Option A (separate clip + Master std schedule) or A + B (adds `--diff-z`). The author approved **A + B** (`R29/PIPELINE3_PREREG.md`).

---

## 3. Night 2 (2026-11-28 → 29): Pipeline 3 (MAPS-v2, PPO path) and Pipeline 4 (MAPS-Q extension)

Both pipelines finished at 06:32 with 0 failed jobs. No soft-skips were needed, and the escalation did not trigger (`R29/NIGHT2_REVIEW_SUMMARY.md`). Layout SC, 3,600 episodes, 5 seeds per arm.

### Pipeline 3 (`R29/PIPELINE3_PREREG.md`, written 22:35; report `R29sb/REPORT.md`; stats `R29sb/F2_*`)

- **A: MAPS-v2 screen** (seeds 100–104, tune_train → eval_val).
  - Base: MAPS\* hyperparameters + real PPO (4 epochs, batch 64, target-KL 0.02) + reward scale 0.01 + `--separate-clip`.
  - **R-A:** highest val SR. Within 0.03 of the best, prefer the largest (SR − random-z SR), then fewer seeds below 0.5, then order.

  | config | val SR | random z | zero z | z-use | seeds < 0.5 |
  |---|---|---|---|---|---|
  | lr1e-3_std0.2 | 0.433 | 0.371 | 0.389 | +0.062 | 3 |
  | lr3e-3_std0.2 | 0.300 | 0.367 | 0.378 | −0.067 | 4 |
  | **lr1e-3_sched** (chosen) | 0.411 | 0.311 | 0.333 | **+0.100** | 4 |
  | lr3e-3_sched | 0.411 | 0.436 | 0.378 | −0.024 | 3 |
  | diffz_lr1e-3_std0.2 | 0.389 | 0.429 | 0.400 | −0.040 | 4 |
  | diffz_lr1e-3_sched | 0.356 | 0.391 | 0.411 | −0.036 | 4 |

  The chosen config is lr 1e-3 with the Master std scheduled 1.0 → 0.05. The z-use tie-break picked it over lr1e-3_std0.2, which had the higher val SR (0.433), because that was within 0.03. **The 2-seed 0.70 probe did not replicate.** Diff-z did not help and showed negative z-use.
- **A′: grid-edge extension** (seeds 100–101).
  - Only central_ppo changed: lr 3e-3 ent 0.01, val 0.44. It still scores 0.178 held-out.
  - The other methods kept their configs. 3e-3 scored lower for MAPPO (0.31/0.28), IPPO (0.28/0.47), uncompressed (0.14/0.22) and VDN (0.75/0.78); lr 3e-5 scored lower for QMIX (0.56/0.75).
  - Conclusion: the baselines were not under-tuned.
- **F2: final** (seeds 0–4). Seed-bootstrap results are from `R29sb/REPORT.md`; paired Holm p values (vs maps_v2) from `R29sb/F2_eval_id_trained_stats.md` and `F2_eval_all_trained_stats.md`.

  | method | eval_id SR [CI] | Holm p (id) | eval_all SR | Holm p (all) |
  |---|---|---|---|---|
  | vdn | 0.867 [0.79, 0.94] | 0.0147 | 0.847 | 0.0008 |
  | qmix | 0.867 [0.81, 0.91] | 0.0072 | 0.831 | 0.0008 |
  | mappo | 0.644 [0.54, 0.76] | 1.0 | 0.658 | 0.2515 |
  | ippo | 0.633 [0.46, 0.79] | 1.0 | 0.572 | 0.9720 |
  | maps_v2_random_z (trained and evaluated with random z) | 0.596 [0.48, 0.67] | 1.0 | 0.618 | 0.4020 |
  | **maps_v2** | **0.500 [0.33, 0.64]** | – | 0.494 | – |
  | maps_v2_zero_z | 0.500 [0.40, 0.61] (Δ +0.000 [−0.267, +0.267]) | 1.0 | 0.531 | 0.9720 |
  | uncompressed | 0.200 [0.07, 0.37] | 0.1850 | 0.275 | 0.2515 |
  | central_ppo | 0.178 [0.12, 0.23] | 0.0714 | 0.258 | 0.0144 |

- **Eval-time z probes on maps_v2** (eval_id; `R29sb/REPORT.md`):
  - Master z 0.500 [0.33, 0.64]
  - zero z 0.411
  - random z 0.400
  - Master z sampled 0.487
  - swapped Master (seed i+1) 0.344 [0.18, 0.58]
- Escalation: `{"best_baseline": "vdn", "triggered": []}`.
- **G: robustness** (eval_id, 5 reps):
  - clean 0.500
  - latency 1/3/5: 0.522 / 0.489 / 0.511
  - loss 0.1/0.5/0.9: 0.498 / 0.502 / 0.502
  - position σ 2/4/8: 0.473 / 0.462 / 0.456
  - velocity σ 0.5/1/2: 0.491 / 0.487 / 0.500

  Interpretation: "consistent with z carrying little information, so it is not evidence of robustness" (NIGHT2 §1).
- **G: generalisation** (`R29sb/REPORT.md`):

  | fold | maps_v2 | qmix | mappo |
  |---|---|---|---|
  | lobo_f0 | 0.683 | 0.850 | 0.767 |
  | lobo_f1 | 0.500 | 0.783 | 0.667 |
  | loto_f0 | 0.560 | 0.750 | 0.820 |
  | loto_f1 | 0.500 | 0.790 | 0.430 |
  | loto_f2 | 0.475 | 0.762 | 0.738 |
  | loto_f3 | 0.350 | 0.863 | 0.700 |

- **G: d-sweep** (eval_id): d1 0.356 [0.20, 0.44], d2 0.344 [0.20, 0.52], d8 0.367 [0.17, 0.53], d4 = maps_v2 0.500 [0.36, 0.64]. Overlapping CIs, no clear trend.
- **Conclusion:** the PPO path is still seed-unstable (3–4 of 5 seeds below 0.5 on most screen configs). Workers read z a little, but training with z = 0 performs the same, so z adds no information.

### Pipeline 4: MAPS-Q (`R29/PIPELINE4_PREREG.md`, written 23:25; `R29/REPORT_P4.md`; `R29/F3_*_stats.md`)

- **Motivation:** the author asked to extend the night to 08:30 "with the goal of surpassing the baselines".
- **MAPS-Q design.** It keeps the Master(s) → z ∈ R^4 → shared Workers [o_i, z] architecture. The Workers become Q-learners with a VDN/QMIX mixer, and the Master is trained end to end by the TD loss (DIAL-style). It differs from VDN/QMIX only by the z channel. Branch `maps-q`, worktree `RL-mq`.
- **B1 screen** (seeds 100–104, val). **R-B:** highest val SR; within 0.03 of the best, the largest (SR − random z); then fewer seeds below 0.5; then order.

  | config | val SR | random z | zero z | z-use | seeds < 0.5 |
  |---|---|---|---|---|---|
  | mapsq_vdn | 0.611 | 0.540 | 0.267 | +0.071 | 0 |
  | mapsq_vdn_lrx0.5 | 0.556 | 0.384 | 0.544 | +0.171 | 2 |
  | mapsq_vdn_lrx2 | 0.567 | 0.529 | 0.411 | +0.038 | 1 |
  | **mapsq_vdn_znoise0.1** (chosen) | 0.633 | 0.576 | 0.422 | +0.058 | 0 |
  | mapsq_qmix | 0.589 | 0.260 | 0.522 | +0.329 | 0 |
  | mapsq_qmix_lrx0.5 | 0.544 | 0.293 | 0.711 | +0.251 | 1 |
  | mapsq_qmix_lrx2 | 0.556 | 0.316 | 0.467 | +0.240 | 0 |
  | mapsq_qmix_znoise0.1 | 0.656 | 0.604 | 0.578 | +0.051 | 0 |
  | mapsv2_clip10 | 0.256 | 0.182 | 0.167 | +0.073 | 5 |

  - Chosen args: `--method maps_q --mixer vdn --lr 0.001 --eps-decay-episodes 450 --z-noise 0.1`.
  - qmix_znoise0.1 had the higher SR (0.656). The z-use tie-break picked vdn_znoise0.1, because it was within 0.03 (+0.058 vs +0.051).
  - QMIX-mixer variants without z-noise showed the largest z-use (random z cost 0.24–0.33). Z-noise removed that dependence.
- **F3: final** (seeds 0–4; paired Holm p values from `F3_eval_*_trained_stats.md`, reference maps_q):

  | method | eval_id SR [boot CI] | Δ vs maps_q, eval_id [paired CI], Holm p | eval_all SR | Holm p (all) |
  |---|---|---|---|---|
  | maps_q_zero_z | **0.878** [0.84, 0.91] | +0.178 [+0.011, +0.356], 0.3003 | 0.819 | 0.4647 |
  | vdn | 0.867 [0.79, 0.96] | +0.167 [0.000, +0.344], 0.3195 | 0.847 | 0.4125 |
  | qmix | 0.867 [0.81, 0.91] | +0.167 [0.000, +0.333], 0.3003 | 0.831 | 0.4647 |
  | **maps_q** | **0.700** [0.64, 0.74] | – | **0.767** | – |
  | mappo | 0.644 | −0.056, 1.0 | 0.658 | 0.4125 |
  | ippo | 0.633 | −0.067, 1.0 | 0.572 | 0.2070 |
  | maps_v2 | 0.500 | −0.200, 0.3760 | 0.494 | **0.0048** |
  | maps_v2_zero_z | 0.500 | −0.200, 0.3760 | 0.531 | 0.0420 |
  | vdn_full (25-D s) | 0.356 [0.26, 0.43] | −0.344 [−0.600, −0.089], 0.0648 | 0.678 | 0.4647 |
  | uncompressed | 0.200 | −0.500, **0.0010** | 0.275 | 0.0010 |
  | central_ppo | 0.178 | −0.522, **0.0010** | 0.258 | 0.0010 |

  - The seed-bootstrap Δs in `REPORT_P4.md` are narrower. Example: maps_q − maps_q_zero_z = −0.178 [−0.233, −0.122]; maps_q − vdn = −0.167 [−0.267, −0.067].
  - **"Surpass" criterion** (eval_id Δ > 0 with CI excluding 0): not met against any of vdn/qmix.
- **Eval-time z probes on maps_q** (eval_id): Master z 0.700; zero z 0.433 [0.14, 0.71] (seed-dependent); random z 0.682 [0.58, 0.76]. "Workers rely on z being *in distribution*, not on its content."
- Escalation: `{"best_baseline": "vdn", "triggered": []}`.
- **G3: loto** (maps_q / maps_v2 / qmix / mappo):
  - f0: 0.750 / 0.560 / 0.750 / 0.820
  - f1: 0.630 / 0.500 / 0.790 / 0.430
  - f2: 0.575 / 0.475 / 0.762 / 0.738
  - f3: 0.713 / 0.350 / 0.863 / 0.700
- **Night-2 conclusions** (`R29/NIGHT2_REVIEW_SUMMARY.md`):
  - "The goal of surpassing the baselines was not met."
  - MAPS-Q is the best MAPS variant (0.70 held-out / 0.77 eval_all). It ties or beats MAPPO/IPPO and is below VDN/QMIX (Δ ≈ −0.17, Holm 0.30–0.32).
  - **The proto-plan z does not help.** z ≡ 0 gets 0.88, and random z ≈ Master z.
  - **One positive:** 4-D Master compression beats the raw 25-D state. MAPS-Q 0.70 vs VDN-full 0.36 held-out (Holm p = 0.065); eval_all 0.77 vs 0.68. But no global input at all is best on SC.
  - The value-based path is far more stable: B1 configs 0.54–0.66 with 0–2 weak seeds, vs 0.26 for mapsv2_clip10. MAPS-Q held-out CI is 0.64–0.74 with no failed seeds.
  - Novelty risk: DIAL-like.
  - Suggested next step: a layout where own-state agents provably fail (e.g. occluded/delayed perception).

---

## 4. Night 3 (2026-11-29 → 30): Pipeline 5 (MAPS-Q v3 on SC + more-cars pilot SC4/SC6)

Files: `R30/PIPELINE5_PREREG.md` (written 22:00), `R30/REPORT_P5.md`, `R30/NIGHT3_REVIEW_SUMMARY.md`, `R30/F4_*_stats.md`, `R30/PILOT_SC{4,6}_*_stats.md`.

### Setup
- Pipeline ran 22:32 → 03:39, 145 jobs, all rc = 0. No deadline cut, and no escalation.
- Author's request: "run all three groups (A, B, C)" and start testing more controlled cars or denser conflicts.
- Budget: 3,600 episodes, 5 seeds, selection on eval_val, final weights only.
- With all options off, the code reproduces P4's MAPS-Q exactly (`tests/test_maps_q.py`).
- **Options:**

| group | flag | meaning |
|---|---|---|
| A1 | `--z-residual` | Q(o,z) = base(o) + delta(o,z). delta's output starts at zero, so at init the agent is the own-state agent. |
| A2 | `--z-dropout 0.3` | The whole z of a sample is zeroed with p = 0.3 during training. |
| A3 | `--z-warmup-frac 0.3`, `--master-lr 0.1×lr` | z ≡ 0 for the first 30% of episodes, then a slow Master. |
| B4 | `--per-agent-z` | The Master outputs one z_i per controlled car. |
| B5 | `--mixer-z` | The QMIX hyper-network is conditioned on z instead of s. |
| C6 | `--z-period k` | z is refreshed every k steps and held in between. |
| C7 | `--z-ib 0.01` | Bottleneck penalty β·E[z²]. |

### C1 screen (seeds 100–104, SC val)

Bases: W = the P4 winner; Wq = `--mixer qmix --lr 1e-4 --eps-decay 900`. **R-C** = P4's R-B.

| config | flags | val SR | per seed | random z | zero z | z-use | seeds < 0.5 |
|---|---|---|---|---|---|---|---|
| **A** (chosen) | W + A1 + A2 + A3 | 0.811 | 0.72, 0.78, 0.94, 0.89, 0.72 | 0.716 | 0.778 | **+0.096** | 0 |
| A_res_only | W + A1 | 0.711 | | 0.631 | 0.622 | +0.080 | 0 |
| AB | A + B4 | 0.778 | | 0.729 | 0.789 | +0.049 | 0 |
| AB_qmix | Wq + A + B4 | 0.789 | | 0.731 | 0.789 | +0.058 | 0 |
| AB_qmix_mixz | AB_qmix + B5 | **0.822** | 0.89, 0.83, 0.89, 0.67, 0.83 | 0.729 | 0.833 | +0.093 | 0 |
| ABC_k2 | AB + C6 (k = 2) | 0.744 | | 0.676 | 0.756 | +0.069 | 0 |
| ABC_k4 | AB + C6 (k = 4) | 0.733 | | 0.658 | 0.767 | +0.076 | 0 |
| ABC_k4_ib | ABC_k4 + C7 | 0.711 | | 0.680 | 0.800 | +0.031 | 1 |
| ref_zero_z (not selectable) | W, z ≡ 0 | 0.844 | 0.83, 0.83, 0.83, 0.83, 0.89 | – | – | – | 0 |

Source: `REPORT_P5.md`. P4 MAPS-Q scored 0.633 on the same split.

- Chosen args: `--method maps_q --mixer vdn --lr 0.001 --eps-decay-episodes 450 --z-noise 0.1 --z-residual --z-dropout 0.3 --z-warmup-frac 0.3 --master-lr 0.0001`.
- AB_qmix_mixz lost the z-use tie-break (+0.093 vs +0.096) and is effectively tied with A.
- **Readings** (NIGHT3 summary):
  - Group A did the work (0.633 → 0.811); the residual alone gave 0.711.
  - Group B was neutral or slightly negative with VDN.
  - **Group C hurt: drop it.**
  - No variant beat the z ≡ 0 reference (0.844).

### F4: final on SC (seeds 0–4). Paired Holm vs maps_q3 from `F4_eval_*_trained_stats.md`; seed-bootstrap results from `REPORT_P5.md`.

| method | eval_id SR [CI] | paired Δ (other − maps_q3), eval_id [CI], Holm | eval_all SR | paired Δ, eval_all [CI], Holm |
|---|---|---|---|---|
| maps_q_zero_z | 0.878 | +0.011 [−0.089, +0.122], 1.0 | 0.819 | −0.033, 1.0 |
| **maps_q3** | **0.867 [0.83, 0.91]** | – | **0.853 [0.84, 0.87]** | – |
| vdn | 0.867 | +0.000 [−0.133, +0.122], 1.0 | 0.847 | −0.006 [−0.078, +0.061], 1.0 |
| qmix | 0.867 | +0.000 [−0.122, +0.111], 1.0 | 0.831 | −0.022 [−0.086, +0.039], 1.0 |
| maps_q3_zero_z | 0.811 [0.79, 0.83] | −0.056 [−0.200, +0.067], 1.0 | 0.825 | −0.028, 1.0 |
| maps_q | 0.700 | −0.167 [−0.322, −0.011], 0.2275 | 0.767 | −0.086, 0.3325 |
| mappo | 0.644 | −0.222 [−0.433, −0.022], 0.2275 | 0.658 | −0.194 [−0.308, −0.086], **0.0040** |
| ippo | 0.633 | −0.233 [−0.478, −0.033], 0.2275 | 0.572 | −0.281, **0.0077** |
| maps_v2 | 0.500 | −0.367, **0.0090** | 0.494 | −0.358, 0.0012 |
| maps_v2_zero_z | 0.500 | −0.367, 0.0090 | 0.531 | −0.322, 0.0012 |
| vdn_full | 0.356 | −0.511 [−0.722, −0.289], **0.0012** | 0.678 | −0.175 [−0.286, −0.069], **0.0096** |
| uncompressed | 0.200 | −0.667, 0.0012 | 0.275 | −0.578, 0.0012 |
| central_ppo | 0.178 | −0.689, 0.0012 | 0.258 | −0.594, 0.0012 |

- Seed-bootstrap Δ (maps_q3 − other), `REPORT_P5.md`:
  - vs maps_q +0.167 [+0.111, +0.233]
  - vs maps_q3_zero_z +0.056 [+0.011, +0.100] on eval_id; +0.028 [+0.003, +0.056] on eval_all
  - vs vdn +0.000 [−0.089, +0.089]
  - vs qmix +0.000 [−0.067, +0.067]
- **Pre-registered outcome:**
  - "Surpass" (Δ > 0 vs VDN and QMIX, Holm < 0.05): **not met**.
  - "Matches" (TOST ±0.05): **not shown**, because the paired CIs are about ±0.07 to ±0.13 with 5 seeds.
  - Escalation `{"best_baseline": "vdn", "triggered": []}`.
- **z probes on maps_q3** (eval_id): Master z 0.867; **zero z 0.900 [0.87, 0.93]**; random z 0.829 [0.78, 0.88].
  - The v3 fix makes Workers robust to z, but z adds no measurable value.
  - maps_q3_zero_z is 0.056 below maps_q3: "training with the Master may help a little, e.g. as structured exploration noise", but this is not significant.
- **G4: loto** (maps_q3 / maps_q / maps_v2 / qmix / mappo):
  - f0: 0.860 / 0.750 / 0.560 / 0.750 / 0.820
  - f1: 0.720 / 0.630 / 0.500 / 0.790 / 0.430
  - f2: 0.775 / 0.575 / 0.475 / 0.762 / 0.738
  - f3: 0.825 / 0.713 / 0.350 / 0.863 / 0.700
  - **mean: 0.795 / 0.667 / 0.471 / 0.791 / 0.672**
  - maps_q3 beats maps_q on every fold, ties QMIX on average (wins 2/4), and is ahead of MAPPO (+0.12) and maps_v2 (+0.32). No significance test was run.

### More-cars pilot (untuned: every method uses its SC hyperparameters; seeds 0–4)

Layouts are built by `scripts/build_conflict_pool_n.py`. Both are 20 templates × 4 rotations; eval_id n = 100, eval_val n = 100, eval_all n = 400; always-go and always-yield score 0.000 and best-plan 1.000 on both.
- **SC4** (4 controlled + 2 background): delay-plan success fraction min 0.06, median 0.20, max 0.43 ("as hard as SC").
- **SC6** (6 controlled, no background): delay-plan success fraction min 0.43, median 0.68, max 0.74 ("easier than intended").

| method | SC4 eval_id | SC4 eval_all | SC6 eval_id | SC6 eval_all |
|---|---|---|---|---|
| vdn | 0.690 [0.67, 0.70] | 0.715 | 0.810 | 0.828 |
| maps_q3_zero_z | 0.690 | 0.688 | 0.830 | 0.832 |
| qmix | 0.660 | 0.703 | 0.630 [0.45, 0.78] | 0.643 |
| maps_q3 | 0.650 [0.60, 0.71] | 0.672 | **0.840** [0.79, 0.89] | 0.795 |
| maps_q | 0.580 | 0.668 | 0.660 | 0.727 |
| mappo | 0.580 | 0.547 | 0.710 | 0.728 |
| ippo | 0.260 | 0.258 | 0.050 | 0.040 |

Sources: `REPORT_P5.md`; `PILOT_SC4_*`, `PILOT_SC6_*`.

- Paired Holm vs maps_q3:
  - SC4 eval_id: ippo −0.390 (Holm 0.018); all others Holm 1.0.
  - SC4 eval_all: ippo −0.415 (0.0006); mappo −0.125 (0.496); others 1.0.
  - SC6 eval_id: ippo −0.790 (0.0006); qmix −0.210 [−0.450, 0.000] (0.3115); maps_q −0.180 (0.3115); mappo −0.130 (0.5667); vdn −0.030 (1.0); zero_z −0.010 (1.0).
  - SC6 eval_all: ippo −0.755 (0.0006); qmix −0.153 (0.516); others 0.9.
- **Conclusions** (NIGHT3 summary):
  - More cars did not open a gap for the planner: every maps_q3 vs VDN/QMIX difference is within ±0.04, except QMIX collapsing on some SC6 seeds.
  - VDN slightly leads on eval_all in both layouts.
  - IPPO collapses as N grows.
  - MAPS-Q v3 is the most robust across N without re-tuning ("weak, untuned observation").
  - **Keep SC4; SC6 is too easy to carry weight.**

### Night-3 conclusions and diagnosis (`R30/NIGHT3_REVIEW_SUMMARY.md`)

1. MAPS-Q v3 closes the gap to VDN/QMIX but does not surpass them.
2. It gains a lot over P4 MAPS-Q (+0.167; Holm 0.23 on eval_id, 0.33 on eval_all) and over MAPS-v2 (+0.37, Holm 0.009).
3. Significant eval_all wins over MAPPO (+0.19), IPPO (+0.28), vdn_full (+0.18), MAPS-v2, central PPO and uncompressed. On eval_id these are directional only (Holm 0.23).
4. A paper-relevant positive: vdn_full (global state given directly) loses badly. Routing the same information through Master → low-d z does not hurt, which supports the compression/hierarchy design.
5. **Why z still does not help:** an own-state VDN Worker already reaches 0.87. On SC, conflict configurations are recognisable from a car's own state, so a reactive policy can memorise when to yield, and the Master has nothing to add.
   - Candidate fixes: randomised background timing/speeds per episode, or asymmetric information where only the global state reveals scenario variation.
   - These led to SCH/SC4H (RUNBOOK Revision 2026-11-30). Pipeline 6 is outside the scope of these notes.
6. **Options for the author:**
   - (a) report honestly: matches VDN/QMIX, beats the rest, disclose the z probes;
   - (b) one more night on an information-dependent scenario variant (VDN, QMIX, MAPPO, maps_q3, maps_q3_zero_z × 5 seeds);
   - (c) promote `AB_qmix_mixz` as a second arm in (b).

---

## 5. Cross-cutting findings

1. **"Is z used?" The answer reversed once the trainer was fixed and the benchmark made non-trivial.**
   - Legacy/S: training without z cost −0.43 (Holm 0.0005), and a swapped Master hurt (+0.295 own − swap) (`R28/z_channel_findings.md`). Even then, eval-time zero ≥ trained z on 46/64 phase-B seeds (`R28/checkins.md`).
   - SC with the fixed PPO: maps_fixed vs zero_z Δ +0.056 (Holm 0.64; `R28b`). Eval random z (0.48) ≥ Master z (0.42) (`WHY_MAPS_WEAK`).
   - maps_v2: zero_z Δ 0.000, Holm 1.0 (`R29sb/F2`).
   - maps_q: z ≡ 0 is *better* (0.878 vs 0.700), and random ≈ Master z (`R29/REPORT_P4.md`).
   - maps_q3: zero z at eval 0.900 ≥ Master 0.867; trained zero_z 0.811 (n.s.) (`R30/REPORT_P5.md`).
   - Pattern across all of these: Workers need z *in distribution*, not its content.
2. **Swap control:** a foreign Master hurt more than zero z on S/legacy (0.390 vs 0.515) and on maps_v2 (0.344 vs 0.411). This was read as seed-specific coding, but it is weak evidence once zero z ≈ trained z (inferred from juxtaposing the reports).
3. **Random-z training control** is uninformative or odd: it acts as a regulariser (S: 0.765 with Master z, 0.152 matched). On SC, maps_v2_random_z scored 0.596, above maps_v2 0.500 (n.s.).
4. **Stability.**
   - Legacy: bimodal seeds caused by the Worker log-prob bug, the vanilla-PG "PPO" and value-gradient swamping.
   - Fixed PPO (maps_fixed / maps_v2): still 3–5 of 5–8 seeds below 0.5.
   - Value-based MAPS-Q / q3: 0 weak seeds, tight CIs.
5. **Objective / reward.** The team Worker reward clearly matters (own reward Δ −0.33 to −0.48, Holm ≤ 0.042). return_min vs softmin vs step_min is not separable at n = 8. return_min team was used throughout (baselines also use the `return_min` team reward; OBS).
6. **Benchmark.** S is degenerate (always-go 1.0). SC requires a "who yields" decision, but one-step yields suffice, and own state reveals the configuration. SC4 is as hard as SC; SC6 is too easy.
7. **Generalisation.**
   - Legacy/S: large held-out gaps (−0.03 to −0.51; loto_f2 worst; loto_f0/SSS +0.09).
   - SC loto: maps_q3 mean 0.795 ≈ QMIX 0.791 > MAPPO 0.672 > maps_v2 0.471.
8. **Robustness** to latency, packet loss and noise is flat in both legacy/S and maps_v2/SC. Re-read on night 2 as a sign that z carries little information, not as robustness.
9. **d-sweep.** S/legacy: d4 best, d ≥ 8 clearly worse; d ≤ 4 indistinguishable at n = 16–20. SC/maps_v2: d4 0.50 vs 0.34–0.37 for the others, with overlapping CIs.
10. **Compression vs full state.** 4-D Master z beats the raw 25-D state for agents: vdn_full 0.356 held-out vs maps_q 0.700 / maps_q3 0.867 (Holm 0.0012 vs q3). Uncompressed (PPO, 29-D input) and central PPO are poor everywhere. **This is the only consistent positive for the architecture.**
11. **master_hides_background** (S/legacy): 0.569, n.s. vs 0.685. The Master's role in handling background traffic is not demonstrated.
12. **Baselines.** VDN and QMIX are the strongest (≈0.85–0.87 on SC), with IDM at 0.72. Grid-edge extension changed only central PPO.

## 6. Decisions taken and why

| When | Decision | Why / source |
|---|---|---|
| Night 1 (R-B) | Keep lr 3e-4, γ 0.99 configs; drop the submission's lr 3e-3 / γ 0.90 | ranked lower in WP0 (0.65 vs 0.96 on 2 seeds) (`R28/SUMMARY.md`) |
| Night 1 (R-C) | Canonical lr 3e-4, ent 0.05, γ 0.99, λ 0.95, 1,800 episodes | 1,800 within 0.05 of the best 3,600 (`autopilot_report.md`) |
| Night 1 (R-M) | MAPS\* = return_min Master + team Worker reward | best of the 10-arm C grid, SR 0.675 |
| Night 1 (agent) | Add extension seeds (MAPS\* to 20, zero/random z to 20, d1/d2/hide-bg to 16) | idle machine; headline z comparison (`checkins.md` 03:20) |
| Night 1 (agent) | Keep d = 4 | d ≤ 4 indistinguishable, larger d worse (`SUMMARY.md` §6) |
| 2026-11-28 | Fix the Worker log-prob bug; add real PPO + reward scale and other flags | root cause of the instability (`REVIEW_SUMMARY.md`) |
| 2026-11-28 | Make **SC** the primary layout; keep S only as a degenerate reference | always-go solves S (RUNBOOK Revision 2026-11-28) |
| P2 (R-S1) | `ppo_rs`, 3,600 episodes, raw weights; EMA not used; worker-sampling abandoned | best val SR 0.417; EMA no benefit; sampling → p(go) → 1 |
| P2 (R-T) | Baseline configs as in the stage T table | equal-tuning rule |
| 2026-11-28 | Stage F cut from 16 to 8 seeds | author's request (`REVIEW_SUMMARY.md` §5) |
| 2026-11-28 | **5 seeds per arm by default**, with an escalation rule (CI crosses 0 and \|Δ\| ≥ 0.10 → add seeds 5–9, once, at most 10 jobs) | standing permission from H (RUNBOOK; matches user memory "5 seeds per arm") |
| 2026-11-28 | Label all night-1 results "legacy trainer, degenerate S"; not method evidence | RUNBOOK Revision 2026-11-28 |
| 2026-11-28 | Add the grid-edge extension rule (R-T′) | baseline lrs on the grid edge (`WHY_MAPS_WEAK…`) |
| P3 (R-A) | MAPS-v2 = lr1e-3_sched (lr 1e-3, Master std schedule 1.0 → 0.05, separate clip) | z-use tie-break among configs within 0.03 |
| P3 | Diff-z on the PPO path abandoned | 0.36–0.39 val, negative z-use |
| P4 (R-B) | MAPS-Q = VDN mixer, lr 1e-3, ε-decay 450, z-noise 0.1 | z-use tie-break over qmix_znoise0.1 |
| 2026-11-29 | **MAPS-Q becomes the main method candidate**; MAPS-v2 kept only as an ablation; perception out of scope | P3: v2 is seed-unstable and 0.2–0.37 behind (RUNBOOK Revision 2026-11-29) |
| P5 (R-C) | maps_q3 = config A (residual + dropout 0.3 + warm-up 0.3 + Master lr 1e-4) | z-use tie-break over AB_qmix_mixz |
| P5 | Drop group C (z-period, IB) | hurt (0.71–0.74) |
| P5 | Keep SC4, drop SC6 | SC6 too easy (random delay plan solves 43–74%) |
| 2026-11-30 | Plan SCH/SC4H (hidden background shift h ∈ {−40, 0, +30} m visible only in s) | own-state is sufficient on SC (RUNBOOK Revision 2026-11-30) |

## 7. Open questions and caveats recorded in these reports

- PREREG v1 was never frozen; every result is provisional (`ALLOW_UNFROZEN=1`) (`R28/SUMMARY.md`; `R28b/REVIEW_SUMMARY.md` §5). Open [DECIDE] items: initial speed 10 vs 20, step reward, position range, D/R layouts.
- Night-1 extension seeds and post-hoc evals (matched z, swap) were not pre-registered.
- WP-S0 used the old harness.
- The eval-override bug in `eval_job.py` was fixed in commit `4591024` ("baselines + eval-override fix").
- **Tuning asymmetry favours MAPS** at every stage:
  - S1 (56 extra runs);
  - A: 6 configs × 5 seeds;
  - B1 / C1: 8–9 configs × 5 seeds;
  - versus 6–8 points × 2 seeds per baseline.

  maps_q_zero_z / maps_q3_zero_z reused the winner's config without their own tuning.
- Only 2 tuning seeds per point and a small val split (18 configs), so tuned settings are noisy (`R28b/REVIEW_SUMMARY.md` §5).
- IDM is a single deterministic run, so its CI is undefined and its Holm p uses scenario resampling only.
- maps_legacy ran at 1,800 episodes; every other method used 3,600.
- **Seed-only bootstrap CIs in the auto-reports ignore scenario variance and are narrower.** The paired hierarchical `*_stats.md` files are primary (`R29/NIGHT2_REVIEW_SUMMARY.md`).
- 5 seeds per arm: the MAPS-Q vs VDN/QMIX gaps are consistent in direction but not significant. Equivalence (TOST ±0.05) was not shown for maps_q3.
- MAPS vs zero_z on SC (Δ 0.06, seed SD ≈ 0.16) would need about 100 seeds per arm (`R28b/REVIEW_SUMMARY.md` §3).
- **Novelty risk:** MAPS-Q / q3 trains the Master through the TD loss (DIAL/CommNet-like). The method section would have to describe it and relate it to DIAL/CommNet (PIPELINE4/5 prereg).
- SC templates mostly need a one-step yield; harder or larger pools are untested. D/R layouts were never ported in this period.
- The more-cars pilot was untuned and supports no final claim.
- Open z questions never run in this period:
  - z probing (linear decode of conflict order / time-to-conflict);
  - a time-shuffled z control;
  - the turning-intention input.
- Not ported: COMA, VN-MADDPG, MA-GA-DDPG (OBS).
- Nothing was pushed or merged. Reports are committed on the night/feature branches (`night-2026-11-27`, `stab-baselines`, `maps-q`).

## 8. Glossary

| term | definition (as in the docs) |
|---|---|
| **S** | Single intersection, 18 base templates × 4 rotations = 72 configs, 3 controlled + 2 constant-speed background cars. Degenerate: always-go SR 1.0 (PREREG; `R28b/REVIEW_SUMMARY.md`). |
| **D / R** | Double intersection / roundabout layouts from the original paper; not ported in this period (RUNBOOK §3; PREREG [DECIDE]). |
| **SC** | 72 conflict-requiring configs (18 templates × 4 rotations, 3 controlled + 2 background) where every constant policy fails and a per-config yield plan succeeds; `scripts/build_conflict_pool.py` (`R28b/PIPELINE2_PREREG.md`). |
| **SC4** | 4 controlled + 2 background cars, 20 templates × 4 rotations; delay-plan success 6–43%; `build_conflict_pool_n.py` (`R30/REPORT_P5.md`). |
| **SC6** | 6 controlled cars, no background, 20 × 4; delay-plan success 43–74% (too easy) (`R30/REPORT_P5.md`). |
| **SCH / SC4H** | SC / SC4 plus one hidden per-episode background shift h ∈ {−40, 0, +30} m, visible only in the global state; planned 2026-11-30 (RUNBOOK Revision 2026-11-30). |
| **id / id_train / eval_id** | In-distribution 80/20 split. S: 57/15; SC: 54 train / 18 test (× 5 reps). eval_id is touched only in final stages. |
| **tune_train / eval_val** | 36 / 18 configs carved from SC id_train (`make_val_split.py --seed 20261128`); all selection is done here. |
| **eval_all / all** | All 72 configs (the paper's Table 1 protocol); on SC, 54 of them are seen in training. |
| **lobo_f0..5** | Leave-bases-out: all 4 rotations of held-out base templates (S: 60/12). |
| **loto_f0..3** | Leave-turn-class-out. S: f0 {SSS}, f1 {RRR}, f2 {LRS, RSS}, f3 {LLL, LLR, LRR}. |
| **loro_r0..3** | Leave-one-rotation-out (54/18). |
| **MAPS\*** | Canonical legacy MAPS after night 1: lr 3e-4, ent 0.05, γ 0.99, λ 0.95, return_min Master objective, team Worker reward, 1,800 episodes, d = 4. |
| **maps_legacy** | MAPS\* as run on night 1 (buggy trainer), at 1,800 episodes. |
| **maps_fixed** | P2 MAPS after the fix: ppo_rs (real PPO + reward scale 0.01), 3,600 episodes, tuned lr 1e-4 ent 0.01. |
| **legacy / fixlp / fixlp_rs / ppo_rs / fixlp_lin / fixlp_rs_lin / fixlp_wsample** | S1 configs: fix-logprob (fixlp), reward scale (rs), real PPO (ppo), linear lr (lin), Workers sample actions (wsample). |
| **maps_v2 (MAPS-v2)** | PPO-path MAPS: real PPO + reward scale + `--separate-clip` + Master std schedule 1.0 → 0.05, lr 1e-3 (P3 winner `lr1e-3_sched`). |
| **diffz** | `--diff-z`: differentiable channel; the Worker loss gradient flows into the Master (PPO path). |
| **maps_q (MAPS-Q)** | Value-based MAPS: Q-learning Workers [o_i, z] with a VDN/QMIX mixer, Master trained end to end through the TD loss. P4 winner: VDN, lr 1e-3, ε-decay 450, z-noise 0.1. |
| **maps_q3 (MAPS-Q v3)** | maps_q + group A (`--z-residual`, `--z-dropout 0.3`, `--z-warmup-frac 0.3`, `--master-lr 1e-4`). |
| **AB, AB_qmix, AB_qmix_mixz, ABC_k2/k4, ABC_k4_ib, A_res_only** | P5 C1 screen variants (groups A / B / C; see the option table in §4). |
| **\*_zero_z** | The same arm with z ≡ 0 in training and eval (no-channel control). |
| **train_zero_z / train_random_z** | Night 1: z replaced by 0 / i.i.d. U(−1,1) per step for all of training. |
| **maps_v2_random_z** | z random in training and eval. |
| **master_hides_background** | The Master's background slots (3–4 of s) are zeroed. |
| **d1 … d32** | Embedding dimension of z. |
| **vdn_full / qmix_full** | VDN / QMIX with agents seeing [o_i, s] (29-D): full-state, no-bottleneck control. |
| **uncompressed** | PPO agents with [o_i, s] (29-D), no Master. |
| **central_ppo** | Centralised PPO: s → 3 Bernoulli heads. |
| **mappo / ippo** | Own-state actors; critic V(s, onehot) / V(o_i). |
| **qmix / vdn** | Own-state Q-nets with a monotonic hyper-mixer on s / a sum mixer. |
| **idm** | Rule-based Intelligent Driver Model on s (tuned headway 1.5). |
| **always-go / always-yield / random / oracle (best) plan** | Reference policies; the oracle is the per-config best open-loop delay plan. |
| **step_min / return_min / softmin / mean / cvar** | Team-reward aggregations. return_min: r_t = m_t − m_{t−1}, with m_t = min_i G_i(t), so Σr = min_i G_i. step_min is the original per-step min. |
| **team / own (Worker reward)** | Workers get the team signal or their own env reward. |
| **z probes** | Eval-time z replacement: zero, random, Master-sampled, swapped Master (seed i Workers + seed i+1 Master). "z-use" = SR − random-z SR. |
| **rob_lat_k / rob_loss_p / rob_pos_σ / rob_vel_σ** | Eval-time z latency (steps), z packet loss, position / velocity noise. |
| **Phases B / C / D / E / G / H / X** | Night-1 autopilot phases: B stability, C objective, D generalisation, E controls + d-sweep, G robustness, H filler, X extension/post-hoc. |
| **R-B / R-C / R-M / R-G** | Night-1 rules: top-4 sweep configs / canonical config and budget / MAPS\* objective / no gate stops the night (later phases run even if MAPS\* < 0.5). |
| **S1 / T / F (P2)** | Stability confirmation / equal tuning / final comparison. Rules R-S1, R-T. |
| **A / A′ / F2 / G (P3)** | MAPS-v2 screen / grid-edge extension / final / generalisation, robustness, d-sweep. Rules R-A, R-T′. |
| **B1 / F3 / G3 (P4)** | MAPS-Q screen / final / loto. Rule R-B. |
| **C1 / F4 / G4 / pilot (P5)** | MAPS-Q v3 screen / final / loto / SC4–SC6 pilot. Rule R-C. |
| **Escalation rule** | If a key comparison's CI crosses 0 with \|Δ\| ≥ 0.10, add seeds 5–9, once, at most 10 jobs. Never triggered in P3–P5. |
| **"Surpass" / "Matches"** | Δ > 0 vs VDN **and** QMIX with Holm p < 0.05 / TOST within ±0.05 (P5 prereg; P4 used "CI excludes 0"). |
| **Gates G-pre, G0, G1, G1b–d, G2, G3, G4** | RUNBOOK §4. G-pre: no jobs while N0 is open. G0: rewrite Eq. 6 if the WP-F winner ≠ step_min. G1: reframe if uncompressed ≥ MAPS on ≥ 2 layouts. G1b: stop if no-Master is within TOST ±3 pt. G1c: coach better. G1d: centralised > MAPS by > 5 pt. G2: drop "best everywhere" claims. G3: transfer gap. G4: hard-layout SR < 60%. |
| **WP-S0, WP-F, WP-M, WP-B, WP-T, WP-O, WP-S, WP-R, WP-X, WP-H, WP-G** | RUNBOOK work packages: legacy reality check, objective × state, matched controls, baselines, transfer, OOD, statistics, robustness, failure taxonomy + z probe, hard layout, fidelity. |
| **censored TT / joint-solved TT** | Travel time with failures = 50 / over each method's own successes only. |
| **cc / cb crash** | Controlled-vs-controlled / controlled-vs-background collision. |
| **P2–P5** | Pipelines 2–5 (`scripts/nightly/pipeline{2..5}.py`); results in `results/P2..P5`. |
