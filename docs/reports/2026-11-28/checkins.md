# Overnight check-ins (2026-11-27 → 28)

## 22:05 — phase B done (64 runs: 4 configs × 2 budgets × 8 seeds)
- **R-C decision:** canonical = `lr3e-4_ent0.05_g0.99_return_min`, 1,800 episodes, mean SR 0.675 over 8 seeds. The best 3,600-episode arm (0.681, step_min, ent 0.01) did not clear the +0.05 margin.
- **Bimodal seeds.** Per seed, success is mostly ~0 or ~1, so 8-seed means are 0.19–0.68, while the 2-seed sweep suggested 0.96. Training stability, not peak performance, is the reproducibility problem.
- **Channel test contradicts the submission's Table 3a.** Replacing z with zeros at eval often matches or beats the trained z. In step_min at 3,600 episodes, zero z gets 1.00 on 6 of 8 seeds. Random z collapses performance. Workers need z in-distribution but don't benefit from the trained Master's deterministic z.
- **Hypothesis:** train/eval mismatch. The Master samples z during training (high-variance PPO), and eval uses its mean. An exploratory `--master-sampled` eval of all 64 phase-B runs is running on 2 spare cores (`x_eval_all_sampled/`). The first checkpoint tested scored 0.00 sampled, 0.00 trained, 1.00 zero and 0.90 random.
- **Fix:** d-sweep crash for d > 4 (`8951e33`), found by the dry run before the real phase E.

## 22:40 — exploratory sampled-z eval (64 phase-B runs) done
Mean SR over all 64 runs, by eval-time z:

| z | trained (deterministic) | zero | random | sampled |
|---|---:|---:|---:|---:|
| SR | 0.482 | 0.539 | 0.245 | 0.205 |

- **Train/eval mismatch is rejected.** Sampling z as in training is *worse* than the deterministic z.
- **Zero z ≈ trained z.** Zero is ≥ trained on 46 of 64 seeds: it leads by more than 0.1 on 20 and trails by more than 0.1 on 17. In this setup the Workers get no measurable benefit from the Master's information. The channel matters only in that z must look in-distribution.
- **Random z** collapses SR at 1,800 episodes (~0.05) but much less at 3,600 (0.3–0.6), so longer training teaches the Workers to ignore z.
- **Implication for the paper:** the submission's "Workers use the broadcast" evidence (Table 3a) does not survive the seed-level protocol here. Phase E's `train_zero_z` control (8 seeds) is the decisive test: if training without a Master matches MAPS*, the method claim needs reframing.

## 23:17 — check-in
- Autopilot alive (screen `night`), phase C (objective grid) in progress: 50/80 done, 8 running; 0 failed jobs so far overall (114 done).
- No intervention needed. Expected: C ends ≈ 23:55, then G (robustness) → D → E → H.

## 00:25 — phase G done
- Phase C finished 00:00 (0 failures). R-M picked **MAPS\* = return_min + team reward** (mean SR 0.675 over 8 seeds; next best softmin+team 0.568). Own-reward arms are all worse than their team-reward counterparts.
- Phase G (robustness grid + WP-S0 checkpoint eval) finished 00:24: 129/129 eval tasks rc=0.
- Phase D (generalisation: lobo/loto/loro, 100 jobs) started 00:24. No intervention needed.

## 02:09 — phase D done
- Phase D (generalisation: lobo/loto/loro) finished 02:08: 100/100 jobs done, 0 failed.
- Phase E (controls: train_zero_z, train_random_z, master_hides_background, d-sweep; 64 jobs) started 02:08 — this holds the decisive "does z matter" test. No intervention needed.

## 02:17 — check-in
- Autopilot alive (screen `night`), phase E (controls + d-sweep, 64 jobs) in progress since 02:08; 8 running.
- Job statuses overall: 249 done, 8 running, 0 failed / failed_permanent.
- No intervention needed. Watcher armed for end of phase E; then H (filler) until the 10:15 deadline.

## 03:20 — phase E done; extension queued
- Phase E finished 03:14 (308 done, 0 failed). Key control: **train_zero_z SR 0.255 [0.095, 0.488] vs MAPS\* 0.675** (n=8 each) — training with the z channel ablated hurts, so the channel matters at training time even though eval-time zeroing does not (Workers apparently learn to work without z once trained with it). train_random_z 0.498, master_hides_background 0.566. d-sweep: d1 0.622, d2 0.470, d4 (MAPS\*) 0.675, d8 0.321, d16 0.356, d32 0.231.
- Phase H (26 filler jobs) running; ends ≈ 04:00, which would leave the machine idle ≈ 6 h.
- Decision (agent, before seeing any extension result): queued `results/autopilot/queue_X.yaml` → `results/X_extension/` — extra seeds for the headline z comparison (MAPS\* 10–19, train_zero_z & train_random_z 8–19) plus d1, d2, master_hides_background seeds 8–15 (58 jobs ≈ 1.3 h). Runs in screen `ext`, starts automatically after "autopilot finished", stops by 10:05. Labelled as extra seeds; pre-registered 8-seed tables are not changed.

## 04:55 — autopilot + extension finished
- Autopilot finished 03:50 (phase H done); extension (screen `ext`, 58 jobs) finished 04:53: 58 ok, 0 failed. Overall 392 jobs done, 0 failed.
- Pooled seeds (`results/X_pooled`, symlinks; `results/autopilot/X_pooled_eval_{all,id}_trained.md`), eval_all, paired hierarchical bootstrap vs MAPS\* (n=20, SR 0.685): train_zero_z 0.258 (Δ −0.43, Holm p 0.0005); **train_random_z 0.765 (Δ +0.08, n.s.)**; d1 0.565, d2 0.576, master_hides_background 0.569 (all n.s., n=16).
- Eval-time ablation on the 20 MAPS\* seeds: trained 0.685, zero z 0.515 (6/20 seeds collapse to 0), random z 0.114.
- **CAVEAT found:** `eval_job.py` sets the z override only from its own `--proto-plan` flag, so the "trained" eval of train_zero_z / train_random_z fed those Workers the (decoupled) Master's z — a train/eval mismatch. Running matched-condition evals now (zero-trained→zero, random-trained→random and →zero; 60 evals, `results/autopilot/matched_evals.log`). The train_zero_z "−0.43" must not be cited until this is resolved.

## 05:20 — z-channel follow-ups done (exploratory)
- Matched-condition evals (60, all rc=0): train_zero_z with zero z 0.216 → the mismatch did NOT cause the gap; training without the channel genuinely costs ≈ 0.45 SR vs MAPS\* 0.685. train_random_z is an odd control (0.15 under its own noise, 0.55–0.77 with any steady z) — reads as noise-regularisation, not an ablation.
- Cross-seed Master swap (seed i Workers + seed i+1 Master, 20 evals): SR 0.390 vs own 0.685 (paired Δ +0.295 [+0.12, +0.48]); worse than zero z (0.515) → Workers rely on their own Master's learned code. Write-up: `docs/reports/2026-11-28/z_channel_findings.md`.
- Machine now idle; no further jobs queued (remaining questions need code changes the human should review). Final review at 10:22 as scheduled.

## 05:17 — check-in (scheduled)
- No screen sessions: expected — autopilot.log ends with "autopilot finished" (03:50); extension finished 04:53. No relaunch needed.
- Job statuses: 392 done, 0 failed / failed_permanent / running.
- Machine idle until the 10:22 final review (SUMMARY.md + commit on night-2026-11-27). (Note: the "05:20" heading above was written at ≈05:15.)

## 08:17 — check-in (scheduled)
- No screen sessions (expected; autopilot finished 03:50, extension 04:53). No relaunch needed.
- Job statuses: 392 done, 0 failed.
- Idle until the 10:22 final review.

## 10:22 — final review
- Nothing running; report regenerated; B/C compare.py stats written. SUMMARY.md written.
- Committed `59ca2fc` on night-2026-11-27 (reports + 4.9k small metadata files, no checkpoints). Not pushed, not merged.
- Recurring check-in cron deleted. Night closed.
