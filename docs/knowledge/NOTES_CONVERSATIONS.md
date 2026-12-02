# MAPS resubmission: institutional memory from the conversation transcripts

Sources (read-only):
- A = `321d0ca5-…jsonl` (2026-11-27 16:15 → 11-28 ~21:13)
- B = `1c56c6d3-…jsonl` (11-28 21:14 → 12-02 07:00; it starts with a copy of A's last compaction summary)
- C = `2027350d-…jsonl` (current session). It is a fork or resume of B, identical to it except for one new user message at 12-02 07:39 (the request for this summary).

Timestamps are as logged (UTC). The assistant's own wording of local times ("22:40", "07:50 deadline") is about 2 h later, i.e. the user's local time is about UTC+2. Where both appear, local time is marked "(local)".

SECURITY NOTE: a leaked token exists (see the security rules in section 2). Its contents never appear in these notes, and the transcripts never displayed it.

---

## 1. Chronological timeline (user messages; responses summarised)

### Session A

| when (UTC) | user said (≤25 words) | what was done |
|---|---|---|
| 11-27 16:15 | Shared the PDF and three reviews (R1 BMY2 4/10 conf 1; R2 vkDr 4/10 conf 4; AI reviewer). "create a runbook for a nightly run to improve the paper… (mostly emphasise the evaluation). Use sub-agent for each task" | 4 subagents (paper summary, review analysis, repo map, runbook writer) produced `docs/NIGHTLY_RUNBOOK.md` (739 lines, criteria S1–S13, work packages, about 1,585 core-h estimate). Found: no branch implements the paper (`aaai_submission` HEAD has no Master; `scalability-suite` is closest); `logger/token.json` leaked on 4 remote branches; paper inconsistencies (Fig 4 PCA axis impossible for tanh, Fig 3 ATT panel mislabelled, COMA = IPPO roundabout rows, SR + coll = 100 everywhere, Fisher p only significant with seeds pooled (per-seed p 0.12–0.20), no appendix in the PDF). |
| 11-27 16:37 | "scalability-suite" | Chosen as the base branch; runbook updated. |
| 11-27 16:38 | "Yes, start setup" | Created local branch `resubmission` from `origin/scalability-suite` with the upstream removed; venv `~/.venvs/maps-resub` (Py 3.12, SB3 2.8.0a2 installs). Training crashed as committed ("master not available", built for 6 cars and 2 local Masters). |
| 11-27 17:00 | "Yes, refactor" | Single-Master mode behind a config flag (`HIERARCHY_MODE`). Master input 25-D (5 slots × [x, y, vx, vy, id]); 72 configs (18 × 4 rotations); buffers now really collect 3 episodes; bootstrap fixed; per-episode logging. 100 episodes ≈ 20 s. |
| 11-27 17:10 | "Commit the working tree changes with a sensible message." | Commit `294d7db` on `resubmission`. |
| 11-27 17:11 | "continue with the runbook" | Calibration run: success peaked at 0.43, then collapsed to about 0.07 (paper says 99%). Built scenario registry, frozen splits (`eval_manifests/S/`, seed 20261127), `eval_job.py`, Master reward modes (return_min / softmin / cvar), nightly runner, scheduler, `compare.py` (seed-level, hierarchical bootstrap, Holm), draft `docs/PREREGISTRATION.md`, `requirements-resub.txt` (numpy 2.4.0 → 2.4.6). Found 3 bugs (section 5). Launched a 32-run hyperparameter sweep. |
| 11-27 17:34 | "What are you waiting for? what are the next steps? What is the plan for tonight?" | Explained the sweep and the night plan; flagged huge seed variance (0.00 vs 0.83 on the same config). |
| 11-27 17:39 | "Plan a run that is un-attendted until tommorow at 11:00 am… you have full remote access and the premission to decide yourself." | Autopilot with pre-registered decision rules (R-B, R-C, R-M, R-G) in a pinned worktree `../RL-night` (branch `night-2026-11-27`), run under screen + caffeinate. A dry run at 3-episode budgets found the d > 4 bug. Session cron check-ins. Commit `8d92574` on `resubmission`. |
| 11-27 → 11-28 (cron / notifications) | — | Night 1: 392 jobs, 0 failed, plus 58 extra-seed jobs added autonomously (maps_star and z controls to 20 seeds). Swap-Master test. SUMMARY committed as `59ca2fc` on the night branch. |
| 11-28 10:44 | "Please do several things: Fix instability; Implement (if needed) and compare the baselines; Create a summary markdown… runs should be unattended… sub-agents" | Worktree `RL-sb`, branch `stab-baselines`. Subagents: stability (`430f3e8`), baselines (`4591024`), SC conflict pool (`9e94d86`). Found that S is degenerate (always-go = 1.0). Pipeline 2 (`e83655f`) launched in screen `p2`. |
| 11-28 17:12 | "What is the current status?" | Stage 1 (stability on SC) and stage 2 (equal tuning) done; MAPS trails most baselines on validation. |
| 11-28 19:00 | "What is the current status?" | Interim finals: VDN 0.86, QMIX 0.85, IDM 0.72, MAPPO 0.63, IPPO 0.58, MAPS-fixed 0.43. |
| 11-28 19:02 | "No need for more seeds. In general run for 5 seeds - unless there is a need for statistical significance and then you have permission to run more seeds." | Stopped P2 at 8 seeds per arm; wrote `REVIEW_SUMMARY.md` (`3d09f17`). Saved memory `seed-budget.md`. |
| 11-28 19:05 | "As of right now what is the status against the reviewers notes, and the planned runs?" | S1–S13 status table (section 6). Stated that all Night-1 results came from the buggy trainer on degenerate S, so they are legacy. |
| 11-28 19:12 | "Investigate why MAPS is weak on SC. Suggest a refactor… present for me to approve to trigger the run for tonight." | Diagnosis: throttled Worker updates (shared clip, value gradient dominates), Master std stuck at about 1 (z = noise), noisy PG Master. `WHY_MAPS_WEAK_AND_NIGHT2_PLAN.md`; options A or A + B. |
| 11-28 20:25 | "Approve A + B" | Subagent added `--separate-clip`, `--master-std-schedule`, `--diff-z` (`df6b39b`); pipeline 3 launched 22:40 local (`10d92fe`); runbook revision (SC primary, 5 seeds, legacy labels, grid-edge rule). |
| 11-28 21:08 | "What is the current status?" | Early MAPS-v2 screen is below the 2-seed probe's 0.69; suspected cause: `--separate-clip` clips at 0.5 where the probe used clip 10. |
| 11-28 21:13 | (interrupted) "If the run is about to finish at 5:00, extend the plan…" | — |

### Session B

| when (UTC) | user said | what was done |
|---|---|---|
| 11-28 21:14 | "If the run is about to finish at 5:00, extend the plan for tonights run. (you have until 8:30), the goal is to surpass the other baseline results." | Subagent built MAPS-Q (value-based Workers, VDN/QMIX mixer, Master trained by TD loss; branch `maps-q`, worktree `RL-mq`, `b38b405`). Pipeline 4 (`6ab5688`) chained after P3 via `chain_p4.py` (soft-skips low-priority P3 jobs at 04:45 / 05:15 local). |
| 11-28 22:03 | "What is the current status? Continue the plan for tonight" | P3 stage A at 40/54; P4 armed. |
| 11-29 04:34 (notif) | — | Night 2 result: goal not met (section 3). `NIGHT2_REVIEW_SUMMARY.md` (`c8b58cc` / `60405da`). |
| 11-29 15:53 | "perception is not relavent for this paper. Think of ways to improve the MAPS / MAPS-Q algorithm… preserving the main ideas… then nightly runbook" | Proposed groups A (stop z hurting: residual z, z dropout, warm-up + slow Master), B (per-agent z, z-conditioned mixer), C (z held for k steps, information bottleneck). Recommended dropping MAPS-v2 (PPO path). |
| 11-29 19:44 | "Run all three groups, in addition start testing settings with more controlled cars or denser conflicts." | v3 flags (`c4c7aee`), subagent built SC4 / SC6 (`3ce5f86`), pipeline 5 launched 22:32 local; prereg `PIPELINE5_PREREG.md`. |
| 11-30 01:41 (notif) | — | Night 3: MAPS-Q v3 ties VDN/QMIX (0.867). z still unused. `NIGHT3_REVIEW_SUMMARY.md` (`aa3640a`). Offered: write up as-is, or a scenario where own state is insufficient. |
| 11-30 03:54 | "Yes, plan it" | Built the hidden-background-shift layouts SCH / SC4H, the oracle (`HIDDEN_ORACLE.md`), pipeline 6 and its prereg (`5501a00`). Presented it for approval; not launched. |
| 11-30 21:52 | "Launch tonight" | P6 launched 23:53 local. Result negative (`afaab6f`, `SUMMARY_NIGHT4.md`). |
| 12-01 12:07 | "The goal should be proving that the z embedding of the global state is helpful for coordination (as the paper states)… elaborate experiment plan… scenarios… architectures… baselines" | `docs/EXPERIMENT_PLAN_Z_COORDINATION.md` (`1cc19fa`): gates G1–G4, stop rules, candidate scenarios, MAPS variants, comm baselines, controls. Said plainly that the plan cannot guarantee confirmation. |
| 12-01 12:16 | "Start P0" | Built P0: sensing radius, AttnMaster, discrete z, z controls (randproj, shuffled), pipeline7, prereg. |
| 12-01 12:17 | "You can use sub-agents if possible" | Subagents: SCR jitter layouts + oracle; CommNet / TarMAC. P0 committed `13cf0d1` (148 tests). |
| 12-01 15:22 (notif) | — | SCR 40-episode cross-validated oracle gap 0.211 < G1 0.25. Offered: lower G1 to 0.20, or run the SC4R oracle first (`1ad9106`). |
| 12-01 15:34 | "Lower G1 to 0.20" | Amendment recorded as a user decision after seeing the oracle, before any training (`016d0ff`). |
| 12-01 15:53 | "Launch tonight" | P7 (gate night) launched 17:53 local. |
| 12-01 18:37 | "what is the status?" | P7 had ended at 18:47 local: no layout passed G3; privileged VDN never beat VDN (`0d9a046`). |
| 12-01 18:46 | "Yes, diagnose it" | Diagnosis (`b5cc79e`, `DIAGNOSIS_P7.md`): usable information is only about +0.05–0.08; the oracle gap is mostly unlearnable precise timing. |
| 12-01 19:16 | "Yes, design it" | Coarse oracles A/B failed; designed the rotation-invariant "ego" Worker observation (gap SC 0.333, SCH 0.278). Pipeline 8 prereg (`f589374`). |
| 12-01 21:03 | "Launch tonight" | P8 launched 23:03 local; finished 23:29 local with stop rule 1 (`d321ac3`). |
| 12-01 22:11 | "what is the status?" | Reported P8: privileged VDN is worse (−0.22 / −0.12). |
| 12-01 22:12 | "Yes, diagnose it" | Found the rotation-transfer confound. Added `--own-obs egof` and `--master-canon` (171 tests). Mid-turn the user wrote: "I will leave you unattended for 8 hours, continue with your recommended plan with my automatic approval". Under that standing approval, pipeline 9 was launched at 00:20 local. (Corrected by the main session: the transcript extraction had missed this mid-turn message.) Gate failed again (SCH +0.111 < 0.15), but the MAPS screen was run anyway, labelled exploratory, and then extended to 10 seeds. First positive z result (section 3). `SUMMARY_P9.md`, commits `549f8b6`…`d7f8f81`. |
| 12-02 06:27 | "Yes, pre-register it" | `PIPELINE10_PREREG.md` + `scripts/nightly/p10_confirm.py` (`4690cb7`): held-out confirmation, H1–H3, 20 seeds for the 3 key arms and 10 for the other 5. |
| 12-02 06:59 | "Launch tonight" | P10 scheduled in screen `p10` to start 22:00 local on 12-02, deadline 12-03 07:50 local. It had not started at the time of the transcript. |

### Session C
| 12-02 07:39 | "summarise and collect all conclusions… key results from all experiments… input to help for next experiments planning… Go deep and use sub-agents… help me understand the current files structure… create a file that will help you in future planning." | 4 subagents started (this note is one of them). |

---

## 2. Standing rules and preferences (with origin)

**Seeds and statistics**
- **5 seeds per arm by default.** More only when statistical significance needs it, and the user gave standing permission for that (11-28 19:02). Stored in memory `seed-budget.md`. Applied since: escalation rules in P3/P4/P5/P6 and the P9 10-seed extension.
- The seed (training run) is the unit of analysis. Use the paired hierarchical bootstrap with Holm correction (`compare.py`); select only on `eval_val`; touch held-out `eval_id` / `eval_all` only in finals. Percentile bootstrap CIs, not t-CIs (t-CIs ran outside [0, 1] with bimodal n = 8). Equivalence tests (TOST ±0.05) where relevant. "Surpass" was defined as held-out Δ > 0 with a 95% CI excluding 0 (P4). In P10, a hypothesis is not confirmed if a family arm ends with fewer than 15 seeds.
- Pre-register decision rules before results exist (PREREG docs per night). Any post-hoc change must be disclosed as an amendment (G1 change on 12-01) and post-hoc analyses must be labelled exploratory (swap test on night 1, P9 screen).

**Approvals and launching**
- Night 1 (11-27): the user granted full autonomy for that one night ("you have the premission to decide yourself").
- From 11-28 19:12: **present each night's plan for approval before launching** ("present for me to approve to trigger the run"). Since then every launch followed an explicit "Launch tonight" or "Approve A + B", P9 is the one exception. It ran under the user's explicit 8-hour automatic approval ("continue with your recommended plan with my automatic approval"), a message sent mid-turn after "Yes, diagnose it".
- Unattended runs use `screen -dmS <name> caffeinate -i …` with a hard deadline (usually 07:50 local, no new job after it). Keep the Mac plugged in with the lid open. Prefer leaving cores free during the day (P10 was deferred to 22:00).
- Daytime check-ins are session-only crons. The pipeline runs regardless.

**Git**
- **Never push, never merge, never touch other branches.** Each line of work gets its own worktree and branch: `RL` (`resubmission`), `RL-night` (`night-2026-11-27`), `RL-sb` (`stab-baselines`), `RL-mq` (`maps-q`). Nothing has ever been pushed or merged.
- Never commit `.pth` / `.pt` checkpoints or `results/`. Commit reports with `git add -f` for docs.
- Leave the user's own edits alone: re-padding of `docs/EXPERIMENT_PLAN_Z_COORDINATION.md`, and the `diag_obs_cache.npz` cache, were left uncommitted.
- Commit only when asked, or as part of approved night wrap-ups.

**Security**
- `logger/token.json` (a leaked token) is committed on remote branches `paper_version`, `exp6_paper_comparation`, `exp6_3_agents_100_scenarios` and `stable_version`. Only the human may revoke or rotate it and purge history. The agent must never open, print, copy or delete it, and never check out those branches; only `git show <branch>:<specific .py>` is allowed. Status: the user has never said it was revoked. **Open item.**

**Code safety**
- **Do NOT edit code that running jobs import while they run** (src/, highwayenv/, scripts/training, eval_job.py, run_job.py, pipeline files). Launches were held until subagents finished env edits.
- New behaviour goes behind flags that default to legacy behaviour, and a test checks that defaults reproduce bit-for-bit (pinned eval hash, `test_defaults_unchanged`).

**Scope**
- **Perception (occlusion, sensing noise as the story) is out of scope for this paper** (11-29 15:53). The assistant had proposed occluded/delayed perception to make z useful; the user rejected it. Note: the P0 "local sensing radius" baseline was built after this as a baseline knob, not as the paper's story.
- Preserve the paper's main ideas: one Master reads the global state and broadcasts a low-dimensional z to Workers that otherwise see only their own state.
- **Goal (12-01 12:07):** prove that the z embedding of the global state helps coordination, as the paper states. The assistant's stated stance: the plan can only give z its best fair chance; it cannot guarantee confirmation, and nulls get reported.

**Working style**
- Use subagents for parallel work when allowed (stated 11-27 and 11-28, again 12-01, and 12-02).
- Write a review summary markdown after each night. Copy reports to `/Users/gil/PycharmProjects/RL/docs/reports/<date>/` (untracked there).
- Status answers should give tables of numbers and say plainly when results are negative.

---

## 3. Scientific conclusions in chronological order (later reversals marked)

**C0, 11-27 (paper audit and repo).** The submission's numbers aren't reproducible from any branch. Per-seed Fisher tests aren't significant. Table 3a's channel test (zero z −304.7, random 25.7, trained 56.6 reward) is in-paper only.

**C1, 11-27 sweep.** Hyperparameters from the scalability-suite (lr 3e-3, γ 0.9) collapse. lr 3e-4, ent 0.01–0.05, γ 0.99 reaches 0.965 on 2 seeds. → Overturned within hours: at 8 seeds, outcomes are bimodal (means 0.19–0.68).

**C2, Night 1 (11-27/28, S layout, legacy trainer), 392 + 58 jobs.**
- Canonical "MAPS*": lr 3e-4, ent 0.05, γ 0.99, λ 0.95, return_min Master reward, team Worker reward, 1,800 episodes. SR 0.675 (8 seeds), 0.685 (20 seeds). Training to 3,600 episodes collapses it to 0.19.
- z channel: trained with zero z (matched eval) 0.216 (Δ ≈ −0.43, Holm p ≈ 0.0005). Swapped Master 0.390 vs own 0.685 (paired +0.295 [0.12, 0.48], exploratory). Eval zero z 0.515, random z 0.114. About 7 of 20 seeds ignore z. train_random_z is unusable as a control.
- Team reward beats own reward by 0.33–0.48. return_min, softmin and step_min can't be separated.
- Robustness flat (0.665–0.678) under latency 1–5, z loss up to 90%, and position/velocity noise.
- Generalisation gaps −0.2 to −0.5 (loto_f2 0.146).
- d-sweep: d1 0.565, d2 0.576, d4 0.685, d8 0.32, d16 0.36, d32 0.23. d ≥ 8 is worse.
- Master hides background: 0.569 (n.s.).
- **ALL OVERTURNED / LEGACY:** S is degenerate (always-go = 1.0), and every Night-1 run had the Worker log-prob bug. The "z matters" claim on S did not replicate on SC (C4) and was later explained as distribution shift (C5).

**C3, 11-28 (S degenerate).** Always-go SR 1.0 on all 72 S configs; always-yield 0 (background cars rear-end stopped cars). Every baseline scores about 1.0 on S. Bimodality was explained as seeds learning go vs drifting into a yield basin. The main cause of instability was the Worker log-prob bug; with it fixed, S reaches about 1.0 at both 1,800 and 3,600 episodes.

**C4, Pipeline 2 (SC, 8 seeds, held-out 18 configs).** VDN 0.86, QMIX 0.85, IDM 0.72, MAPPO 0.63, IPPO 0.58, MAPS-fixed 0.42, MAPS z = 0 0.37, uncompressed 0.26, central PPO 0.19, MAPS original 0.04.
- Fix effect 0.04 → 0.42 (Holm p < 0.001). QMIX/VDN beat MAPS by about 0.43 (p = 0.001). MAPPO/IDM beat MAPS on eval_all (p ≤ 0.005), but not after Holm on held-out (p ≈ 0.16).
- z effect +0.06 [−0.10, 0.19], n.s.
- Conclusion: the two central paper claims (MAPS beats alternatives; z drives coordination) are unsupported on a benchmark that needs coordination.

**C5, 11-28 diagnosis on SC.** Eval probes: Master z 0.42, random z 0.48, sampled z 0.46, zero z 0.19. Workers treat z as noise; "removing z hurts" is distribution shift (Workers never saw z = 0). The cause is training, not information: own-state baselines reach 0.58–0.86. Probe fix (clip 10, Master std 0.2, lr 1e-3; 2 seeds): about 0.70. → That 0.70 did not hold at 5 seeds (C6).

**C6, Night 2 (P3 + P4, 5 seeds, held-out).** MAPS-Q z = 0 0.878, VDN 0.867, QMIX 0.867, MAPS-Q 0.70, MAPPO 0.644, IPPO 0.633, MAPS-v2 (PPO) 0.50, VDN-full 0.356.
- MAPS-Q vs VDN/QMIX: −0.17, Holm p ≈ 0.30.
- MAPS-Q is stable across seeds (CI 0.64–0.74). MAPS-v2 is still unstable.
- Random z ≈ Master z (0.68 vs 0.70); zero z at eval 0.43. Adding z costs about 0.18.
- Fairness re-tune (grid-edge extension) changed only central PPO, so the baselines were not under-tuned.
- MAPS-v2 is insensitive to delayed or dropped z, consistent with z carrying no information.
- Reading: SC doesn't need global information.

**C7, Night 3 (P5, 5 seeds).** MAPS-Q v3 (config A: `--z-residual --z-dropout 0.3 --z-warmup-frac 0.3 --master-lr 1e-4`, on W_VDN `--lr 1e-3 --eps-decay-episodes 450 --z-noise 0.1`) scores held-out 0.867 / all 0.853, vs VDN 0.867 / 0.847 and QMIX 0.867 / 0.831.
- Tie (Holm p = 1.0); equivalence within ±0.05 not shown.
- Significantly better than MAPPO, IPPO, MAPS-v2, central PPO and vdn_full on eval_all (p < 0.01).
- Group A drove the gain; C hurt; B was neutral (QMIX + B lost only on the tie-break).
- loto mean: v3 0.795, QMIX 0.791, MAPPO 0.672.
- **z still unused:** zero z 0.900, Master z 0.867, random z 0.829.
- Pilot (untuned): SC4 VDN 0.69, QMIX 0.66, v3 0.65. SC6 v3 0.84, VDN 0.81, QMIX 0.63 (SC6 too easy). IPPO collapses with more cars (0.26 at 4, 0.05 at 6).

**C8, SCH oracle (11-30).** Hidden background shift {−40, 0, +30} m: global oracle 0.991, h-blind 0.87, gap about 0.12. 28/72 configs have no robust plan. Speed variant rejected (a robust plan exists for 89% of configs).

**C9, Night 4 (P6, SCH / SC4H): negative.** H1 Δ vs VDN / QMIX −0.006 / +0.057 (p = 1.0). H2 vs zero z +0.017 (10 seeds after escalation; the 5-seed −0.056 flipped), vs blind +0.080 (p ≥ 0.80). H3 eval probes n.s. H4: beats global-observation baselines by 0.18–0.44, but not own-state VDN. H5 SC4H: zero z and blind numerically better.
- Every arm drops when background cars arrive early (+30), which the oracle rated easiest. The best arm reaches 0.75, below the 0.87 h-blind ceiling, so learning, not information, is the bottleneck.
- Paper-safe claim at this point: compact Master + own-state Workers beat all global-state-at-execution baselines and match the best own-state baselines. It cannot claim that the Master's global view improves performance.

**C10, 12-01 analysis behind the plan.** SC is memorisable: absolute own position fingerprints the config, so own-state VDN learns per-config conventions. The README's "zero_master" evidence is weak (eval-time zeroing shows dependence, not benefit). The valid control is the same architecture trained without z.

**C11, SCR oracle (P0).** 10-episode in-sample gap 0.039, 10-episode CV 0.30 (noise). 40-episode CV gap 0.211 (global 0.986, config-only 0.776, own-state 0.775). All of the gap is other cars' shifts; deadlines had no effect (max success step 26).

**C12, P7 gate night (3 seeds).** Privileged VDN − VDN on val: SCR −0.017, SC4R −0.045, SCR_J20 −0.13, SCR_J10 −0.163. No layout passes G3. Stop rule 1.

**C13, P7 diagnosis.**
- Curves plateau by about episode 900.
- Supervised with perfect labels, held-out: own state 0.758, nearest-first neighbours 0.805, fixed-slot global 0.808, true shifts 0.824. Encoding isn't the problem; plan success is too sensitive to the exact continuous shifts (a plan transfers only 77% to an episode 10–20 m different).
- FCFS rule with full information 0.858; ignoring background cars 0.778.
- Usable information is about +0.05–0.08; plain VDN at 0.737 is near the own-state ceiling of 0.775.
- Extra inputs hurt RL when the information is weak.
- Proposed new gate: "a simple full-information rule beats the best own-state rule by ≥ 0.2".

**C14, coarse designs (12-01 19:xx).** A (all cars early/late, 32 combos): gap 0.04. B (background early/on time/late, 9 combos): gap 0.099. Deadlines ≤ 0.105. One cautious plan covers 61–67% of configs.
- "Ego" rotation-invariant own state [r, v_radial, v_tangential, |v|]: SC gap 0.333 (1.00 vs 0.667), SCH gap 0.278.

**C15, P8 (ego, 3 seeds): negative.** SC: VDN 0.833 vs privileged 0.611 (−0.22 [−0.44, −0.04]), failing G3 and G4. SCH: 0.685 vs 0.568 (−0.12). The open-loop oracle underestimated the reactive own-state ceiling (0.833 > 0.667). "Extra inputs hurt in 6/6 layouts." → **Partially overturned by C16:** the negative gains were a rotation-transfer artefact (validation episodes are training configs at unseen rotations; privileged inputs were in world axes).

**C16, P9 (egof + master-canon, SCH), exploratory.** Gate: privileged − VDN on SCH +0.111 [0.078, 0.148] at 5 seeds, below 0.15, so stop rule 1 fired; SC was level and failed G4. Screen run anyway (exploratory), key arms extended to 10 seeds. eval_val contrasts:
- M2_plain vs own zero z at test: +0.157 [0.083, 0.239]
- M2_plain vs the same network trained with z = 0: **+0.070 [0.024, 0.117]** (seeds 5–9 alone also exclude 0)
- vs frozen random Master: +0.035 [0.002, 0.070]
- vs shuffled-episode z: +0.035 [−0.004, 0.074]
- vs own-state VDN: +0.019 [−0.017, 0.057]
- vs privileged VDN: −0.043 [−0.072, −0.011]
- privileged vs own-state VDN: +0.061 [0.024, 0.100] (shrank from +0.111 at 5 seeds)

**First time z is used and helps against the same architecture without it.** Defensible claim: "z carries episode information and is used." Not supported: "MAPS beats VDN or TarMAC". The zero-z network is 0.05 below VDN, and z mostly recovers that loss. The simulator is not exactly rotation-symmetric (even and odd rotations diverge).

**C17, P10 power note.** With 18 held-out scenarios resampled, P9's +0.07 would not reach significance at 10 seeds ([−0.017, 0.154]). So: 20 seeds for the key arms, and eval_all as a co-primary split. Power for H1 is about 0.8 on eval_all and about 0.45 on eval_id. **Result pending** (P10 scheduled 12-02 22:00 local).

---

## 4. Decisions made and alternatives rejected

| date | decision | alternatives / reason |
|---|---|---|
| 11-27 | Base = `scalability-suite`, cut to a single Master (user) | `aaai_submission` has no Master; `paper_version` uses 5 cars and 3 cycles |
| 11-27 | Single-Master mode behind a flag; keep the 6-car path | Rewrite in place rejected so the old path still runs |
| 11-27 | Deterministic eval: 1 rep per config, 5 only when stochastic | 5 identical reps were wasted copies |
| 11-27 | Autopilot with pre-registered rules in a pinned worktree | Ad-hoc decisions rejected so selection can't be cherry-picked |
| 11-27 | R-C: budget 1,800 unless 3,600 is better by > 0.05; R-M tie-break favours return_min | — |
| 11-28 | Extra seeds go in a separate dir (`X_extension`) so pre-registered 8-seed tables stay intact | — |
| 11-28 | Build SC (conflict-requiring pool: always-go and always-yield fail, some delay plan succeeds); S kept only as a reference | A timing-sensitive reward, or reporting only travel time, rejected |
| 11-28 | Filters applied per rotation (0/2 and 1/3 behave differently) | — |
| 11-28 | P2 stability pick: "real PPO + reward scale" (val 0.42 at 3,600) | `--worker-sample` failed (biases to go); lr schedule weak |
| 11-28 | Stop P2 at 8 seeds (user: 5-seed default) | Adding about 8 seeds for MAPS vs MAPPO/IDM was offered and not run |
| 11-28 | Option A + B (separate clip, std schedule, diff-z) (user) | A only |
| 11-28 | Pursue value-based MAPS-Q as the main bet (DIAL-style Master through the TD loss) | Continuing PPO MAPS-v2; caveats noted: more tuning than baselines, DIAL/CommNet novelty question |
| 11-29 | Drop MAPS-v2 (PPO path) from compute; keep it as an ablation | — |
| 11-29 | Perception out of scope (user) | Occluded / delayed perception scenario proposed and rejected |
| 11-29 | Run groups A, B and C, plus a more-cars pilot (user) | — |
| 11-30 | Hidden variable = background shift {−40, 0, +30} m | Background speed rejected (robust plan for 89%); +15/+20 shifts created spawn crashes |
| 11-30 | SC4H as secondary replication only (no oracle, too slow) | — |
| 12-01 | Gated plan: scenarios must pass G1–G4 before any MAPS run; stop rules; selection only among variants that use z | — |
| 12-01 | Lower G1 0.25 → 0.20 (user), disclosed as a post-oracle amendment | Running the SC4R oracle first (would cost a day) |
| 12-01 | After P7: gate on usable information (a simple full-info rule beats the best own-state rule by ≥ 0.2), not the oracle gap (proposed) | Lengthening training (curves plateau); changing the encoding (supervised check showed it's fine) |
| 12-01 | Coarse hidden-variable designs A/B rejected (gaps 0.04 / 0.10); chose the ego Worker observation | — |
| 12-01 | P9: canonicalise the Master input and rotate neighbour states into the car's own frame (`egof`, `--master-canon`) | — |
| 12-01/02 | P9: keep gates unchanged but run the screen anyway, labelled exploratory | Strict stop, as pre-registered |
| 12-02 | P10: held-out confirmation on SCH with fresh seeds; H1–H3 must all pass Holm within each split; 20 seeds for the key arms; eval_all co-primary | — |
| 12-02 | P10 start deferred to 22:00 local to keep daytime cores free | Starting at 09:00 |

---

## 5. Bugs, environment quirks and fixes (lessons)

**Code and pipeline bugs**
1. **Worker log-prob bug (root cause of instability).** In `train_agents_with_bootstrap`, actions are (T, 1) floats, so the Categorical log-prob broadcasts to T×T and `[:T]` takes row 0. Every transition was credited with the buffer's first action. Fix: `--fix-worker-logprob`, or the real PPO path. Every Night-1 result had this bug.
2. **"PPO" was not PPO:** one full-batch vanilla policy-gradient step; `CLIP_RANGE` and `N_PPO_EPOCHS` were unused; Workers argmax during training, so the only exploration was the Master's z noise. Fix: `--n-epochs 4 --batch-size 64 --target-kl 0.02`.
3. **Value gradient swamps the shared clip:** value-head gradient norm about 2,200 (Worker) and 5,000 (Master) against 0.23 for the policy; global clip 0.5 scales the policy step by about 2e-4. Fix: `--reward-scale 0.01`, `--separate-clip`. Caveat: `--separate-clip` at 0.5 was still too restrictive compared with the clip-10 probe.
4. **Master std never learns:** stays at about 1, so z is noise during training. Fix: `--master-log-std-init`, `--master-std-schedule`.
5. **Trained Worker weights were never loaded:** SB3 `load()` is a classmethod that returns a new model. Every `load_models*` eval (including `run_full_evaluation.py` and the README scalability numbers) used random Workers. Fix: `set_parameters`.
6. **Collision undercount:** highway-env `info["crashed"]` covers only car 0. Now any controlled car crashing counts.
7. **Wrong car rows:** the old code assumed kinematics row i = car i, but rows are sorted by distance from car 0, mix in background cars, and can drop a car. The Master input is now built from simulator objects.
8. **Positions clipped at ±100 m** (`features_range`). Cars beyond that look identical. SC spawns are 71–131 m out, and jittered cars often start invisible. Never fixed; it is a limit to disclose.
9. **Code vs paper mismatches:** step reward is −5 below a speed threshold and +5 above it (paper: −5 per step); initial speed 10 m/s (paper: 20); old maximin was a per-step min with crashed cars kept active (fixed with `return_min` via differencing).
10. **Eval z-override bug:** `eval_job.py` fed the Master's z to runs trained with zero / random z. Fix: `--proto-plan auto`. Old `train_zero_z` / `train_random_z` eval dirs still carry the bug (re-run them with `--force`).
11. **d > 4 slot overflow** in Master input (shapes 45/85/165 vs 25), found by the dry run. Slot width fixed at 4.
12. **Eval hash** included the wallclock column (excluded now), and the MAPS eval hash test pins eval SHA `d92ed2c`.
13. **Deterministic eval with hidden variables** saw only rep 0, i.e. one h per config. Fix: `hidden_bg_index = rep % n`, with reps = n_values (SCH eval_id = 54 episodes). The jitter layouts use 10 reps and `jitter_seed = env_seed`.
14. **Spawn artefact:** forward shifts put background cars on top of controlled cars (crash at t = 0). Fix: shorten the shift 1 m at a time until there is ≥ 10 m clearance.
15. **SCR got the wrong env config** (12 m/s background car via `make_env_config_n`). It had to be added to the exp5 tuple in `env_config_for_layout`.
16. **Warm-up would zero z at eval** (episodes = 0 in eval). Fix: `_training` flag that `eval_mode()` clears.
17. **pipeline7 read the wrong oracle key** (`own_state_estimate`, `config_only_bound`). Fixed.
18. **Dry or mini runs wrote stray reports or results** into real dirs (REPORT_P7, results/P8). Removed before launch; always clean up after dry runs.
19. **Report bugs:** the P2 header said "Seeds 0-15"; `pipeline3_report` listed `.log` files as conditions.
20. **Rotation non-symmetry:** rotations 0/2 and 1/3 behave differently in highway-env, and even and odd rotations can diverge mid-episode. Pools are filtered per rotation, and this confounds rotation-held-out validation (the P8 lesson).
21. **Oracle pitfalls:** in-sample own-state tables overstate own-state performance (use CV); small episode counts are noisy (10-episode gap 0.30 vs 40-episode 0.211); open-loop oracles underestimate reactive policies (P8: VDN 0.833 > oracle own-state 0.667).
22. **Privileged inputs in world axes** don't transfer across rotations, while the ego own state does. Use `egof` / canonical frames.
23. **Background cars never brake** (constant-speed `Vehicle`), so yielding cars get rear-ended. The yield action only slows to about 5 m/s; go is about 24 m/s. The FCFS heuristic needed a rear guard (never yield with a car within 25 m behind).
24. **Stopping a pipeline:** killing the screen left `run_job` retries recreating dirs. Use `pkill -9 -f "pipeline|run_job|…"`, then move incomplete seed dirs aside.

**Environment and tooling quirks**
- zsh doesn't word-split `$args`: use `${=args}`, or drive commands from Python with `split()` or a subprocess.
- macOS has no `timeout` command; use background runs or Monitor.
- Foreground `sleep` is blocked, and until-loops hit the 600 s limit; use background waiters or Monitor.
- `xargs` "command line too long" and empty array elements broke shell loops; use Python drivers (ThreadPoolExecutor).
- `screen -ls` exits 1 (harmless).
- `--values -40,30` is parsed as a flag; write `--values=-40,30`.
- `requirements.txt` was UTF-16 and missing tensorboard; numpy 2.4.0 had been yanked. Use `requirements-resub.txt` and its lock file.
- Throughput: 8 cores. An 1,800-episode MAPS run takes about 5–10 min per core; 3,600-episode jobs take about 13 min alone and 19–20 min under load. SC4 is about 1.3× SC. Night 1 managed about 46 jobs/h.
- Concurrent subagent edits caused transient test failures; re-run before concluding.
- An Edit requires a prior Read of the file.

---

## 6. Open questions and promised follow-ups not done

**Pending or scheduled**
- **P10 held-out confirmation** (scheduled 12-02 22:00 local, screen `p10`, `P7_VARIANT=egof`, deadline 12-03 07:50 local). Outputs: `RL-mq/results/P10/analysis.json` and `docs/reports/2026-12-02/p10/REPORT_P10.md`. Needs read-out and a summary.
- Disclosed P10 limitations: SCH was chosen after failing G3 (post hoc); no per-method tuning on SCH; `eval_id` cells share base configs with training at other rotations.

**Needing the user**
- Revoke the leaked token and purge history.
- Freeze `docs/PREREGISTRATION.md` (still a draft since 11-27). Its [DECIDE] items: initial speed 10 vs 20 m/s, step reward, position range, budget.
- Branch consolidation: 4 unmerged branches. S1 ("every number from one commit") is not met. Decide whether and how to merge `stab-baselines` / `maps-q` into `resubmission`.
- Paper direction or framing: reposition, or use the benchmark finding as a contribution (offered 11-28). Writing fixes (S13) not started. The ego observation must be disclosed, with the absolute-coordinate SC 0.87 reported alongside.

**Experiments promised or planned but never run**
- Runbook items: direct-command hierarchy and COPA-style coach controls (S4); clean 3→5 transfer with V+/V− background visibility and the Master input spec (S6); intention (turning) input (S8); failure taxonomy and z linear probe (S10, only the crash-type split exists); hard layout ≥ 70% success (S11); SUMO / rounD (S12); Kaplan-Meier curves (S3); GLMM (S2); occlusion and heterogeneous-dynamics robustness (S9).
- Double-intersection and roundabout layouts were never ported to the single-Master setup.
- Night-1 experiments to redo on SC with the fixed trainer: objective / reward comparison, master-swap. Robustness, loto, the d-sweep and lobo were partially redone in P3 on MAPS-v2 only.
- WP-S0 (re-eval of shipped 6-car checkpoints with the fixed loader) ran on night 1; its result was never discussed in the transcripts.
- About 8 more seeds to settle MAPS vs MAPPO / IDM on held-out (P2). Not done; superseded.
- From the plan doc (`EXPERIMENT_PLAN_Z_COORDINATION.md`): M5 grounded-z auxiliary loss (arrival order), F2 hidden routes, 2–3-intersection chain topology, AIM / FCFS-manager and traffic-light baselines, equal per-scenario tuning (P3), P4 5-seed held-out confirmation (now P10).
- Proposed after P7 but not adopted as a formal gate: "a full-information rule beats the best own-state rule by ≥ 0.2". Coarse decisive hidden facts (presence of a non-braking car, hidden routes, large early/late shifts) were only partly explored.
- Oracles never run for SC4R, SCR_J10 and SCR_J20 (so they can't pass G1). SC4H was not oracle-checked. Dose levels are not seed-paired.
- The position clip at ±100 m was never fixed (widen `features_range` or move spawn windows).
- An earlier note said "what z encodes" would need code (probe); it was never done. Only z-intervention probes exist.
- Equivalence (TOST ±0.05) of MAPS-Q v3 vs VDN was not shown at 5 seeds.
- Novelty risk: MAPS-Q / diff-z are DIAL / CommNet-like. A related-work comparison vs AIM, CommNet, TarMAC, FeUdal and COPA is still to write.
- Tuning asymmetry: MAPS variants received more configs than the baselines in P4 and P5. Must be disclosed.

**Open scientific questions**
- Is z's benefit (P9 +0.07 vs no-z network) real on held-out data? (P10)
- Why does a MAPS network trained with z = 0 lose about 0.05 to plain VDN (architecture or optimisation cost)?
- Can any scenario make global information learnably useful by ≥ 0.15 (G3)? So far 0 of 8 layouts tested pass. The best was SCH-egof at +0.06–0.11.
- Should Workers be prevented from ignoring z (no residual, no dropout: M2_plain was the variant that used z in P9)?
