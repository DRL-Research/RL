# MAPS resubmission repo: file and run map (as of 2026-12-02)

Read-only survey. The active tree is **/Users/gil/PycharmProjects/RL-mq** (branch `maps-q`).
Python: `~/.venvs/maps-resub/bin/python` (hard-coded as `PY` in scripts/nightly/pipeline2.py; every later pipeline reuses it).

---------------------------------------------------------------------------------------------------
## 1. Worktrees and branches

| tree | branch | HEAD | what it holds |
|---|---|---|---|
| /Users/gil/PycharmProjects/RL | `resubmission` | 8d92574 "Add protocol-v1 eval pipeline, splits, reward modes and nightly runner" | Base of everything: single-Master MAPS trainer, protocol-v1 eval (manifests for layout S), run_job/eval_job, runbook. Untracked: `docs/EXPERIMENT_PLAN_Z_COORDINATION.md`, `docs/reports/`, `2026-11-28-collaborative-perception-dataset-review.md`. results/ has only `WP0_reproduce`. |
| /Users/gil/PycharmProjects/RL-night | `night-2026-11-27` | 59ca2fc (resubmission + 6 commits) | Night 1 (2026-11-27): autopilot (`scripts/nightly/autopilot.py`, `launch_autopilot.sh`), eval robustness hooks (sensing noise, z latency, z loss), `--master-sampled`, slot-width fix. Legacy-trainer results (B_stability, C_objective, D_generalisation, E_*, H_filler, X_*, S0_shipped_checkpoints, autopilot) force-committed. Per runbook: label these "legacy", do not cite as method evidence. |
| /Users/gil/PycharmProjects/RL-sb | `stab-baselines` | c8b58cc (night + 9 commits = 15 ahead of resubmission) | Night 2-3: stability knobs (`src/training/stability.py`), baselines under the common protocol (`src/baseline/` IDM/PPO family/QMIX/VDN), conflict pool SC, pipeline 2 + 3 and their reports. **results/P2 and results/P3 live here only** (P4 in RL-mq waited on `RL-sb/results/P3/decisions.json`). |
| /Users/gil/PycharmProjects/RL-mq | `maps-q` (**ACTIVE**) | 4690cb7 "P10 pre-registration: held-out confirmation of the P9 z result on SCH" | Superset of the other branches (night-2026-11-27 is an ancestor; stab-baselines content is included). 37 commits ahead of resubmission. Adds MAPS-Q (`maps_q`), SC4/SC6/SCH/SC4H/SCR family layouts, CommNet/TarMAC, pipelines 4-7 (+P8/P9 variants, p9_extend, p10_confirm), oracles, diag scripts, reports up to 2026-12-03. Working tree: `M docs/EXPERIMENT_PLAN_Z_COORDINATION.md`, `?? docs/reports/2026-12-02/diag/diag_obs_cache.npz`. |

Recent RL-mq log (newest first):
```
4690cb7 P10 pre-registration: held-out confirmation of the P9 z result on SCH
d7f8f81 P9 final report (10 seeds on key arms) and night summary
abd7251 P9: reference arms to 10 seeds (--refs)
55d0304 P9 exploratory screen report (seeds 0-4) and seed 5-9 extension for M2_plain contrasts
aeb9bba P9: gates fail (SCH G3 +0.111 < 0.15); exploratory screen option, P8 diagnosis note
549f8b6 P9: own-frame observations (--own-obs egof) and rotation-canonical Master (--master-canon)
d321ac3 P8 auto-report: ego Worker gates fail (stop rule 1)
f589374 Scenario design: coarse-hidden oracles, rotation-invariant Worker obs (--own-obs ego), pipeline 8 variant + prereg
b5cc79e P7 diagnosis: usable value of others' state on SCR is ~+0.05-0.08, not the 0.21 oracle gap
0d9a046 P7 gate night: stop rule 1 (no layout passes G3)
016d0ff pipeline7: amend G1 to 0.20 after the SCR oracle (disclosed in prereg); fix config-only key
1ad9106 P0: 40-episode CV oracle on SCR (gap 0.211), pipeline7 report script and oracle-key fix
13cf0d1 P0 for the z-coordination plan: stochastic-arrival layouts, local sensing, MAPS variants and controls, CommNet/TarMAC
1cc19fa Experiment plan: testing whether the Master's z helps coordination
afaab6f Night 4 (pipeline 6) reports: SCH/SC4H results, H1-H5 evaluation, summary
```
RL-sb log: c8b58cc Night-2 P3 reports, 10d92fe, ed952f0 Pipeline 3 (MAPS-v2 screen...), df6b39b v2 training flags (--separate-clip, --master-std-schedule, --diff-z), 3d09f17 P2 reports, e83655f Pipeline 2 + SC val split, 9e94d86 conflict pool SC, 4591024 baselines under common protocol, 430f3e8 stability knobs, then the night commits.
RL-night log: 59ca2fc reports + result metadata, d92ed2c --master-sampled, 8951e33 slot-width fix, 0fc770c / 141d867 autopilot, 4430006 robustness hooks, then resubmission.

Diff vs resubmission (`git diff --stat resubmission..<branch>`):
- maps-q: 5411 files, +1.38M lines. Most of the count is force-committed legacy `results/` (C_objective 1536 files, B_stability 1152, D_generalisation 800, X_extension 616, E_dsweep 320, E_controls 240, H_filler 176, X_swap 60, autopilot 31), then docs/reports (83), eval_manifests (~36 per layout x 9), scripts/nightly (17). Code: src/baseline/* (common 430, qmix 466, comm 206, ppo 200, idm 76), src/training/stability.py 449, training_loop_utils +184, episode_utils +62, scenarios.py +317, scenario_registry +142, train_baseline 208, train_single_master +98, run_job +43, tests (13 new files), configs/tuning/*.yaml.
- stab-baselines: 5030 files; same legacy results + baselines (qmix.py only 172 lines there, no maps_q/comm), stability, conflict-pool tests.
- night-2026-11-27: 4946 files; legacy results + autopilot + eval_job hooks + episode_utils.
- Ancestry: night-2026-11-27 is an ancestor of maps-q. Commit counts ahead of resubmission: maps-q 37, stab-baselines 15, night 6.

---------------------------------------------------------------------------------------------------
## 2. Annotated tree of RL-mq (skipping .git, venv, __pycache__)

```
RL-mq/
├── README.md                    old MAPS README (training flow, MASTER/AGENT/ENV passes)
├── setup.py, requirements*.txt  requirements-resub(.lock).txt = pinned env for ~/.venvs/maps-resub
├── .gitignore                   ignores results/, logs/, *.log, logger/token.json, venv/.venv
├── Sandbox/                     legacy scenario UI and sandbox (not used by the protocol)
├── models/agent/agent.pth, models/master/master.pth   shipped legacy checkpoints (tracked, 4.5 MB)
├── logger/                      neptune_logger.py, utils.py (no token.json in this tree; it is gitignored)
├── configs/tuning/*.yaml        tuning grids per baseline: central_ppo, idm, ippo, mappo, qmix, uncompressed, vdn
│
├── highwayenv/                  custom highway-env envs (registered as RELintersection-v0 etc. by utils.py)
│   ├── intersection_class.py    IntersectionEnv (777 lines): scenario sets, rotations, _reset with
│   │                            hidden_bg (SCH/SC4H), arrival_jitter (continuous lo/hi or discrete
│   │                            "values"+"cars"+jitter_code = coarse mode), jitter_seed, reward terms
│   ├── custom_action.py         CustomMultiAgentAction: per-car 0=SLOWER(yield) / 1=FASTER(go)
│   ├── CustomControlledVehicle.py
│   ├── roundabout_class.py, double_intersection_class.py, chain_intersection_class.py  (other topologies, still 6-car pools)
│   └── utils.py                 env registration
│
├── src/
│   ├── baseline/                ALL learners for the z-coordination study (train_baseline.py path)
│   │   ├── __init__.py          METHODS registry (see section 4)
│   │   ├── common.py            env harness: N_CTRL/N_SLOTS from env vars, BaselineEnv, run_episode
│   │   │                        (mirrors MAPS _run_episode_single), env_config_for_layout, obs kinds
│   │   │                        (local/full/nbr:R, ego/, egof/), canon_gs/canon_k, build_learner, load_policy
│   │   ├── qmix.py              QMixLearner: qmix, vdn, qmix_full, vdn_full, maps_q; Master / AttnMaster,
│   │   │                        QMixer / VDNMixer, ResidualAgentQ; z options (override/control/discrete/per-agent/mixer-z/canon)
│   │   ├── comm.py              CommLearner: commnet, tarmac (VDN mixer, --msg-dim, --comm-rounds)
│   │   ├── ppo.py               PPOLearner: central_ppo, mappo, ippo, uncompressed
│   │   └── idm.py               IDMPolicy rule (eval only)
│   ├── model/                   original MAPS (SB3) models: master_model.py (MasterModel, proto action),
│   │                            agent_handler.py, model_handler.py
│   ├── training/                original MAPS PPO trainer internals: training_handler.py,
│   │                            training_loop_utils.py, episode_utils.py (_run_episode_single, _single_master_views),
│   │                            stability.py (StabilityConfig, std schedules, lr schedule), team_reward.py
│   │                            (step_min/mean/return_min/softmin/cvar), general_utils.py
│   ├── experiment/              scenario_registry.py (LAYOUTS, LAYOUT_CARS, HIDDEN_BG, ARRIVAL_JITTER,
│   │                            scenario_id, env_seed, apply_train_manifest), scenarios.py (1793 lines:
│   │                            base + conflict pools 3/4/6 cars), scenarios_config.py (make_env_config_exp5,
│   │                            make_env_config_n), experiment_config.py, scenario_geometry.py, ...
│   ├── diagnostics/             collision_audit.py, collision_step_analysis.py, full_collision_dataset.py (legacy)
│   ├── plotting_utils/, experiment_run_paths.py, project_globals.py
│
├── scripts/
│   ├── run_job.py               ONE job = train (+ evals) in one run dir; job-hash idempotency (see section 3)
│   ├── eval_job.py              frozen-protocol eval of a run dir on a manifest (MAPS or baseline)
│   ├── training/train_baseline.py      trainer for every src/baseline method (incl. maps_q)
│   ├── training/train_single_master.py MAPS PPO (paper) single-Master trainer, "MAPS-v2" flags
│   ├── training/main_final.py          legacy production launcher
│   ├── nightly/pipeline2..7.py         unattended night pipelines (+ *_report.py auto-reports)
│   ├── nightly/p9_extend.py            P9 seeds 5-9 (and --refs) on SCH
│   ├── nightly/p10_confirm.py          P10 held-out confirmation on SCH (stages T, P, A)
│   ├── nightly/chain_p4.py             chained P4 after P3 (soft-skipped P3 jobs via JOB_DONE+SKIPPED_BY_P4)
│   ├── nightly/autopilot.py, launch_autopilot.sh   night-1 autopilot (legacy)
│   ├── nightly/scheduler.py, run_night.sh, preflight.sh, morning_report.py   runbook queue machinery (early)
│   ├── analysis/compare.py      WP-S stats: hierarchical bootstrap paired comparisons from episodes.csv
│   ├── evaluation/reference_policies.py  non-learned reference policies on a manifest (+ legacy scalability suites)
│   ├── make_splits.py           generate frozen split manifests (run once per layout)
│   ├── make_val_split.py        carve eval_val / tune_train from id_train
│   ├── make_hidden_manifests.py derive SCH/SC4H/SCR/SCR_J10/SCR_J20/SC4R manifests from SC/SC4
│   ├── build_conflict_pool.py   build SC pool (3_cars_conflict); build_conflict_pool_n.py for SC4/SC6
│   ├── hidden_oracle.py         pre-run open-loop-plan oracle for SCH
│   ├── jitter_oracle.py         oracle for SCR family (gap global vs own-state vs config-only)
│   ├── coarse_oracle.py         exact oracle for discrete (coarse) arrival jitter
│   ├── ego_oracle.py            own-state bound for rotation-invariant (ego) Workers
│   ├── diag_fcfs.py             P7 diag: FCFS-by-TTC rule with full info on SCR
│   ├── diag_priv.py             P7 diag: supervised learnability of others' state
│   └── visualization/visualize_hierarchy.py
│
├── eval_manifests/<LAYOUT>/     frozen protocol-v1 CSVs (section 5)
├── tests/                       16 pytest files: test_baselines, test_comm, test_maps_q(_v3), test_p0_variants,
│                                test_ego_obs, test_jitter_layouts, test_coarse_jitter, test_hidden_layouts,
│                                test_n_car_layouts, test_conflict_pool, test_protocol, test_single_master,
│                                test_stability_flags, test_v2_flags, test_scalability_regression
├── docs/
│   ├── EXPERIMENT_PLAN_Z_COORDINATION.md   current plan (gates G1-G4, arms M1-M6, controls); locally modified
│   ├── NIGHTLY_RUNBOOK.md       runbook (revision 2026-11-28 block at top supersedes older text)
│   ├── PREREGISTRATION.md       protocol-v1 prereg
│   ├── obs_spec.md              obs / reward / param-count table per method
│   ├── figures/                 2 legacy scalability PNGs
│   └── reports/<date>/          per-night prereg, REPORT, stats, SUMMARY:
│       2026-11-28   night 1 (legacy autopilot): SUMMARY, B/C stats, X_pooled, z_channel_findings
│       2026-11-28b  P2: PIPELINE2_PREREG, REPORT, REVIEW_SUMMARY, WHY_MAPS_WEAK_AND_NIGHT2_PLAN, F_* stats
│       2026-11-29   P3/P4: PIPELINE3/4_PREREG, REPORT_P4, F3 stats, NIGHT2_REVIEW_SUMMARY
│       2026-11-30   P5: PIPELINE5_PREREG, REPORT_P5, F4 + PILOT_SC4/SC6 stats, NIGHT3_REVIEW_SUMMARY
│       2026-12-01   P6: PIPELINE6_PREREG, REPORT_P6, SCH/SC4H stats, HIDDEN_ORACLE, SUMMARY_NIGHT4, p0/ (SCR jitter oracle + sweep W1-3)
│       2026-12-02   P7: PIPELINE7_PREREG, REPORT_P7; coarse/ (SCENARIO_DESIGN, coarse + jitter oracles SC/SCH);
│                    diag/ (DIAGNOSIS_P7, diag_fcfs, diag_priv_supervised); p9/ (PIPELINE9_PREREG, REPORT_P9,
│                    REPORT_P9_seeds0-4, SUMMARY_P9); p10/ (PIPELINE10_PREREG, REPORT_P10 = stage-A auto-report + manual read-out)
│       2026-12-03   P8: PIPELINE8_PREREG, REPORT_P8, DIAGNOSIS_P8 (dated ahead; written night of 12-01/02)
└── results/                     gitignored outputs (section 6)
```

### Run directory layout (e.g. results/P9/S/SCH/M2_plain/seed_0)
```
job.json            resolved job (train args, evals, layout, manifest INDEX splits) + job_hash, git_sha, git_dirty
config.json         trainer's resolved config (method, args, git_sha, env_config, param_counts)
stdout.log          trainer + eval stdout (run_job appends "$ cmd" lines)
pipeline_run.log    one-line per-attempt status from pipeline5.run_job
episode_metrics.csv training episodes: episode,reward,arrival_pct,collision,scenario_index,static_placed,
                    n_background_observed,steps,truncated,arrived,team_return
summary.json        method, episodes, training_collisions, arrival_rate_avg_pct, arrival_rate_last50_pct, wallclock_min
model.pt            baseline / maps_q weights (MAPS PPO runs instead save trained_model_*.pth)
DONE                trainer finished;  JOB_DONE = run_job finished (contains job hash)
eval_<split>_<arm>/ from run_job: episodes.csv (per-episode schema: success, collision, timeout,
                    min_ttc, z_mean_abs, hidden_h, train/eval git sha, ...), eval.csv (one-row summary:
                    success_rate, collision_rate, timeout_rate, travel times, episodes_sha256), DONE
probe_<split>_{zero,random}/ (+ .log)  test-time z probes (eval_job --proto-plan zero/random)
```
Pipeline dirs: `results/P<n>/{pipeline.log, decisions.json, PIPELINE_DONE, <stage>/<layout>/<arm>/seed_<s>/}`.

---------------------------------------------------------------------------------------------------
## 3. Entry points and how to run

### scripts/training/train_baseline.py (all src/baseline methods)
`--method {idm,central_ppo,mappo,ippo,uncompressed,qmix,vdn,qmix_full,vdn_full,maps_q,commnet,tarmac}` (required), `--out` (req), `--seed` (req), `--episodes 1800`, `--train-manifest`,
`--team-reward {step_min,mean,return_min*,softmin,cvar}`, `--softmin-beta 0.05`, `--cvar-alpha 0.34`, `--agent-reward {team,own}`, `--reward-scale 0.01`, `--hide-background`, `--agent-id`, `--hidden`, `--lr`, `--gamma 0.99`,
PPO: `--ent-coef --gae-lambda 0.95 --clip 0.2 --n-epochs 5 --minibatch 128 --batch-episodes 3 --max-grad-norm 0.5`,
Q: `--eps-decay-episodes 900 --eps-final 0.05 --q-batch 128 --updates-per-episode 2 --learning-starts 20 --target-update-episodes 50 --buffer-transitions 100000 --mixer-embed 32 --q-grad-clip 10 --no-double-q`,
MAPS-Q: `--mixer {vdn,qmix} --embedding-size 4 --master-lr --z-noise`, v3: `--z-residual --z-dropout --z-warmup-frac --per-agent-z --mixer-z --z-period --z-ib --z-override {none,zero,random}`,
P0+: `--own-obs {abs,ego,egof} --sense-radius R|inf --master-arch {mlp,attn} --z-discrete K --master-canon --z-control {none,randproj,shuffled} --msg-dim 4 --comm-rounds 1`,
IDM: `--idm-headway --idm-radius --idm-box`; env reward: `--collision-reward -300 --arrived-reward 50 --starvation-reward -5 --high-speed-reward 5`; `--log-every`.
Per-method defaults in METHOD_DEFAULTS (Q methods lr 5e-4, hidden 128,128; PPO lr 3e-4, ent 0.05).
Skips if `<out>/DONE` exists.

### scripts/training/train_single_master.py (MAPS PPO, paper method)
`--out --seed --episodes 1800 --cycles --no-joint --embedding-size 4 --master-hides-background --proto-plan {trained,zero,random} --train-manifest --master-reward step_min --worker-reward {team,own} --episodes-per-update 3 --warmup-episodes --ent-coef --agent-lr 3e-3 --master-lr 3e-4 --gamma 0.9 --gae-lambda 0.9 --agent-arch wide` + stability group (`--lr-schedule --lr-floor --reward-scale --ent-coef-final --vf-coef --max-grad-norm --n-epochs --clip-range --target-kl --batch-size --master-log-std-init --worker-sample --fix-worker-logprob --ema --save-at --diag-log --separate-clip --master-std-schedule --diff-z --diff-z-master-pg`).

### scripts/run_job.py
`python scripts/run_job.py --out DIR --seed S [--episodes 1800] [--layout S] [--train-split id|tune|lobo_f0...] [--eval all,id,val] [--eval-arms trained,zero,random] [--trainer auto|maps|baseline] -- <trainer args>`
- trainer = baseline if passthrough contains `--method`, else MAPS PPO.
- trains on `eval_manifests/<layout>/<split>_train.csv` (or `configs.csv` for non-S layouts), then eval_job per (split, arm) on `eval_<split>.csv` into `eval_<split>_<arm>/`. Baselines get only `trained` arm unless method is maps_q.
- Idempotency: job hash in job.json; DONE+same hash -> skip (exit 0); different hash -> exit 3 (config drift); NaN in summary -> exit 4.
- Sets OMP/MKL threads = 1.

### scripts/eval_job.py
`--run DIR --manifest CSV --out DIR [--proto-plan auto|trained|zero|random] [--method idm] [--obs-noise-pos σ] [--obs-noise-vel σ] [--z-latency k] [--z-loss-p p] [--master-sampled] [--reps N] [--limit N] [--force]`.
Default reps: 1 deterministic, 5 for random z, one per hidden value for SCH/SC4H, 10 for SCR family. `auto` = channel used at training.

### Nightly pipelines (scripts/nightly)
Common pattern: `~/.venvs/maps-resub/bin/python scripts/nightly/pipelineN.py --ncores 8 --deadline YYYY-MM-DDTHH:MM [--stages ...] [--dry-run]`.
Stages run in order, each in try/except ("keep the night going"); decisions written to `results/P<n>/decisions.json` before later stages; R calls `pipelineN_report.py` which writes `docs/reports/<date>/REPORT_Pn.md`. `PIPELINE_DONE` written at end (not in dry-run).
Concurrency: pipeline5.gated() waits until `pgrep -f "train_single_master.py|train_baseline.py|eval_job.py"` < NCORES and stops launching past --deadline (returns -9). pipeline5.run_job retries once, adds env `ALLOW_UNFROZEN=1` and the layout's MAPS_N_CTRL/MAPS_N_SLOTS.

| pipeline | default stages | night / purpose | out |
|---|---|---|---|
| pipeline2 | S1,T,F,R | stability confirm, equal tuning, final comparison on SC | RL-sb/results/P2 |
| pipeline3 | A,F2,G,R | MAPS-v2 screen, grid-edge tuning, F2 with z controls, generalisation | RL-sb/results/P3 |
| pipeline4 | B1,F3,G3,R | MAPS-Q (maps_q) vs baselines on SC; `--wait-for` P3 | results/P4 |
| pipeline5 | C1,F4,G4,R | MAPS-Q v3 + SC4/SC6 pilot; defines W_VDN/W_QMIX/A_VDN arm strings and shared helpers | results/P5 |
| pipeline6 | H,H4,E,G,R | hidden-traffic layouts SCH / SC4H | results/P6 |
| pipeline7 | L,D,S,K,R | z-coordination plan: L = learnability gate (vdn vs vdn_priv `--sense-radius inf`), D = gate decision G1-G4 (oracle JSON + L), S = MAPS-Q screen M1-M4, M6 + controls C_zero_z/C_randproj/C_shuffled + refs (vdn, vdn_priv, vdn_full, commnet, tarmac) + z probes, K = sense-radius sweep 15/30/60 m, R = report. S/K skip if no layout gated (stop rule) unless P7_EXPLORE. | results/P7 |
| pipeline7 + P7_VARIANT=ego | same | P8: SC/SCH with `--own-obs ego` | results/P8, reports 2026-12-03 |
| pipeline7 + P7_VARIANT=egof | same | P9: SCH/SC with `--own-obs egof` + `--master-canon` on maps_q arms, 5 seeds, 1 screen layout | results/P9, reports 2026-12-02/p9 |
| p9_extend.py (P7_VARIANT=egof) | — | seeds 5-9 for M2_plain + controls + vdn; `--refs` = vdn_priv, vdn_full, tarmac | results/P9 |
| p10_confirm.py (P7_VARIANT=egof asserted) | T,P,A | held-out confirmation on SCH: train id_train, eval eval_id + eval_all; seeds 100-119 for M2_plain/C_zero_z/C_randproj, 100-109 for C_shuffled/vdn/vdn_priv/vdn_full/tarmac; probes on M2_plain/C_randproj; A -> results/P10/analysis.json + REPORT_P10.md | results/P10 |

pipeline7 jobs: `jobs_for(root, layout, arms, seeds)` -> `(root/arm/seed_s, s, EPISODES=3600, train_split="tune", evals="val", argstr, layout)` — i.e. train on `tune_train.csv`, eval on `eval_val.csv`. Gates: G1_GAP 0.20 (amended from 0.25), G2_GLOBAL 0.90, G3_GAIN 0.15, G4_OWN_MAX 0.80. Selection rule: MAPS candidate with z−zero-z ≥ 0.02 and bootstrap CI lower > 0, highest val SR.

Env vars:
- `MAPS_N_CTRL`, `MAPS_N_SLOTS`: read once at import by src/baseline/common.py (default 3/5; SC4/SC4H/SC4R 4/6; SC6 6/6). Must match the layout (check_layout_n_ctrl raises). Use `scenario_registry.layout_env_vars(layout)`.
- `P7_VARIANT` ∈ {"", ego, egof}: switches pipeline7 output dir, layouts and flags (also required by p9_extend / p10_confirm).
- `P7_EXPLORE=SCH`: run S/K on listed layouts even when gates fail (recorded as `exploratory_layouts`).
- `ALLOW_UNFROZEN=1`: set by pipelines; lets preflight/run on an unfrozen prereg.
- OMP_NUM_THREADS=MKL_NUM_THREADS=1 set per job.

Result naming: `results/P<n>/<stage>/<layout>/<arm>/seed_<s>/` (P10: `results/P10/<arm>/seed_<s>/`); evals `eval_<split>_<arm>`, probes `probe_<split>_<zero|random>`; reports `docs/reports/<date>/{PIPELINEn_PREREG,REPORT_Pn,SUMMARY*}.md`.

Currently scheduled: a detached `screen -S p10` (caffeinate) waits until 2026-12-02 22:00 then runs `~/.venvs/maps-resub/bin/python scripts/nightly/p10_confirm.py --ncores 8 --deadline 2026-12-03T07:50`. Its command line does not show `P7_VARIANT=egof`; p10_confirm asserts it, so confirm the screen's environment exported it (could not verify read-only).

---------------------------------------------------------------------------------------------------
## 4. Methods registry (src/baseline/__init__.py METHODS)

| method | implemented in | obs kind / notes |
|---|---|---|
| idm | src/baseline/idm.py (IDMPolicy) | rule on global state; eval-only |
| central_ppo | src/baseline/ppo.py | one policy on global state, factorised Bernoulli heads |
| mappo | ppo.py | actor "local", centralised critic V(s, id) |
| ippo | ppo.py | actor+critic "local" |
| uncompressed | ppo.py | "full" = own state ++ global state (MAPS Worker with s instead of z) |
| qmix / vdn | src/baseline/qmix.py (QMixLearner) | "local", monotonic / additive mixer |
| qmix_full / vdn_full | qmix.py | "full" |
| maps_q | qmix.py | "local" + Master M(s)->z, Q(o_i, z), trained by TD; mixer `--mixer vdn|qmix` |
| commnet / tarmac | src/baseline/comm.py (CommLearner) | "local" + learned messages, VDN mixer |
| (MAPS PPO) | scripts/training/train_single_master.py + src/model, src/training | not in METHODS; run_job trainer "maps" |

Observation kinds (common.py local_obs): `local` = own [x,y,vx,vy]; `full` = own ++ 25-D global (N_SLOTS*5); `nbr:R` = own ++ relative states of other cars within R m, nearest first (`--sense-radius R`; `nbr:inf` = privileged learner "vdn_priv"); prefix `ego/` (`--own-obs ego`: own block -> [r, v_radial, v_tangential, speed], rotation invariant); prefix `egof/` (`--own-obs egof`: ego own state + every other block rotated into the car's own frame). `--agent-id` appends one-hot id.

Master options (maps_q only): `--master-arch mlp|attn` (AttnMaster over slots), `--per-agent-z` (one z_i per controlled car; with attn read out at slot i), `--z-discrete K` (Gumbel-softmax plan tokens), `--mixer-z` (QMIX hypernet conditioned on z; requires --mixer qmix), `--z-control randproj|shuffled` (frozen random Master / z from another episode's state), `--z-override zero|random` (no channel / iid U(-1,1) z), `--master-canon` (rotate global state so controlled car 0 starts on +x), `--z-noise`, `--z-residual`, `--z-dropout`, `--z-warmup-frac`, `--z-period`, `--z-ib`, `--embedding-size`, `--master-lr`.

Named arms (pipeline7 SCREEN_ARMS, base W = `--method maps_q --mixer vdn --lr 0.001 --eps-decay-episodes 450 --z-noise 0.1`):
M1_v3 = W + `--z-residual --z-dropout 0.3 --z-warmup-frac 0.3 --master-lr 0.0001`; M2_plain = W + `--master-lr 0.0001`; M3_attn_pa = M2 + `--master-arch attn --per-agent-z`; M4_disc_pa = M3 + `--z-discrete 8`; M6_mixz = qmix-mixer maps_q (lr 1e-4, eps 900) + `--master-lr 0.00001 --per-agent-z --mixer-z`; C_zero_z / C_randproj / C_shuffled = M2 + override/control; refs vdn, vdn_priv, vdn_full, commnet, tarmac (all lr 1e-3, eps 450). P8 adds `--own-obs ego` to all; P9/P10 add `--own-obs egof` to all and `--master-canon` to maps_q arms.

---------------------------------------------------------------------------------------------------
## 5. Layout registry (src/experiment/scenario_registry.py + eval_manifests/<L>/INDEX.json)

| layout | scenario_set | ctrl / bg / Master slots | configs | eval reps | hidden variable | derived from |
|---|---|---|---|---|---|---|
| S | 3_cars | 3 / 2 / 5 | 72 (18 base x 4 rot) | 5 | none; degenerate (always-go solves it) | — |
| SC | 3_cars_conflict | 3 / 2 / 5 | 72 | 5 | none; conflict-requiring pool (PRIMARY per runbook) | — |
| SC4 | 4_cars_conflict | 4 / 2 / 6 | 80 | 5 | none | — |
| SC6 | 6_cars_conflict | 6 / 0 / 6 | 80 | 5 | none | — |
| SCH | 3_cars_conflict | 3 / 2 / 5 | 72 | 5 (one per hidden value via hidden_bg_index = rep % 3) | hidden_bg shift of background cars h ∈ {-40, 0, +30} m per episode | SC |
| SC4H | 4_cars_conflict | 4 / 2 / 6 | 80 | 5 | same hidden_bg shift | SC4 |
| SCR | 3_cars_conflict | 3 / 2 / 5 | 72 | 10 | arrival_jitter: every car shifted U[-40, +30] m, seeded by jitter_seed = env_seed | SC |
| SC4R | 4_cars_conflict | 4 / 2 / 6 | 80 | 10 | arrival_jitter U[-40, +30] | SC4 |
| SCR_J10 | 3_cars_conflict | 3 / 2 / 5 | 72 | 10 | U[-10, +10] | SC |
| SCR_J20 | 3_cars_conflict | 3 / 2 / 5 | 72 | 10 | U[-20, +20] | SC |

Coarse/discrete jitter (arrival_jitter with "values" + "cars": all|bg|ctrl + jitter_code) is implemented in intersection_class.py and used by scripts/coarse_oracle.py, but is not a registered layout.
Every layout dir has: `INDEX.json` (layout, seed 20261127, reps, n_configs, splits with sha256, derived), `configs.csv`, `eval_{all,id,val,lobo_f0-5,loto_f0-3,loro_r0-3}.csv`, matching `*_train.csv`, `tune_train.csv` (all but S), `pool_build.json` (all but S), `reference_policies.txt` (SC4, SC6). Row schema: layout, scenario_index, base_idx, rotation, turns, turn_combo, offsets, n_controlled, n_background, scenario_id (`<L>:<base>:r<rot>:<combo>`), rep, env_seed. Splits: id (held-out config x rotation cells; SC: 54 train / 18 test), lobo (leave-one-base-out folds), loto (leave-one-turn-combo), loro (leave-one-rotation), val/tune (carved from id_train).

---------------------------------------------------------------------------------------------------
## 6. Results registry (RL-mq/results; gitignored, but legacy dirs are force-tracked)

| dir | size | what |
|---|---|---|
| B_stability | 26M | night 1 legacy: MAPS PPO lr/ent/gamma/master-reward x 1800/3600 ep on S (tracked) |
| C_objective | 33M | night 1 legacy: team-reward objective x worker reward (team/own) (tracked) |
| D_generalisation | 12M | night 1 legacy: lobo/loto/loro splits (tracked) |
| E_controls | 4.1M | legacy: master_hides_background, train_random_z, train_zero_z (tracked) |
| E_dsweep | 5.3M | legacy: z dimension d ∈ {1,2,8,16,32} (tracked) |
| H_filler | 3.8M | legacy MAPS* extra seeds/updates (tracked) |
| X_extension | 11M | legacy extension arms (tracked) |
| X_swap | 560K | legacy z-swap eval (tracked) |
| autopilot | 2.9M | night-1 autopilot logs, decisions (R-B_top_configs, R-C_canonical, R-M_maps_star), report (tracked) |
| P4 | 85M | pipeline4 (night 11-28/29): B1 maps_q (vdn/qmix x lr/z-noise) + mapsv2_clip10, F3, G3; decisions B1_configs, B1, F3_arms, escalation |
| P5 | 74M | pipeline5 (11-29/30): C1 MAPS-Q v3 configs, F4, G4, PILOT SC4/SC6; decisions C1_configs, C1, F4_arms, escalation |
| P6 | 110M | pipeline6 (11-30/12-01): SCH and SC4H (central_ppo, ippo, mappo, maps_q3(+_blind/_mixz/_zero_z), qmix(_full), uncompressed, vdn(_full)), G loto folds; decisions: escalation |
| P7 | 8.4M | pipeline7 (12-01): only stage L ran on SCR, SC4R, SCR_J20, SCR_J10; gated_layouts = [] (stop rule 1) |
| P8 | 3.7M | pipeline7 variant ego (12-01 night): L on SC, SCH; gated_layouts = [] |
| P9 | 48M | pipeline7 variant egof (12-02): L, S, K on SCH (exploratory, gates failed: SCH G3 +0.111 < 0.15), seeds 0-9 on key arms; decisions gates, gated_layouts, exploratory_layouts=[SCH], P2 selection (M2_plain z−zero +0.185) |
| P10 | `<arm>/seed_1xx/` (8 arms; model.pt, eval_id_trained, eval_all_trained, probe_{id,all}_{zero,random}), analysis.json, pipeline.log, PIPELINE_DONE | p10_confirm, ran 12-02 20:50 → 12-03 01:10; done. Checkpoints are the E1 inputs |
P2 and P3 results are in /Users/gil/PycharmProjects/RL-sb/results (also stab_screen there). RL-night/results has S0_shipped_checkpoints and X_pooled. RL/results has WP0_reproduce.

---------------------------------------------------------------------------------------------------
## 7. Gotchas

1. **Don't edit imported code during a run.** Nightly jobs are fresh subprocesses that import src/baseline/*, src/experiment/*, highwayenv/* and the pipeline modules (pipeline7 imports pipeline2 and pipeline5; p10_confirm imports pipeline2, pipeline7, analysis/compare). Editing any of these while P10 is queued or running changes later jobs. The job hash in job.json only covers arguments, not code. git_sha/git_dirty are recorded, so commit before launching.
2. **results/ is gitignored** (also *.log, logs/). Never commit model.pt / .pth / .pt checkpoints. Only small metadata goes in, and only with `git add -f`. Legacy night-1 results are already force-tracked, which is why diffs between branches show about 5,000 files.
3. **docs/reports needs care.** It is untracked on `resubmission`. On maps-q, new report files (including .npz/.json) must be added explicitly; check `git add -f` for anything matching *.log (e.g. coarse/*.log, p0/SCR_e40cv.log are ignored). `docs/reports/2026-12-02/diag/diag_obs_cache.npz` is currently untracked.
4. **`--dry-run` is not side-effect free.** pipeline7 creates `results/P<n>/` and appends "start ... dry=True" to `pipeline.log` (P9's log starts with a dry-run line). It skips decisions, PIPELINE_DONE and R. A dry run of p10_confirm would write into results/P10, so don't run it now.
5. **MAPS_N_CTRL/MAPS_N_SLOTS are read at import.** Set them in the environment before Python starts (pipelines do this through LAYOUT_ENV / PILOT_LAYOUTS). A mismatch raises in check_layout_n_ctrl / apply_train_manifest.
6. **run_job hash drift.** Re-running a job dir with different args exits 3 and won't overwrite. To change an arm, use a new arm name or dir. JOB_DONE short-circuits pipelines (chain_p4 abused this with SKIPPED_BY_P4).
7. **Module-global OUT/LOG rebinding.** pipeline7 sets `P2.OUT/P2.LOG` at import, and variants rebind them again (P8/P9). p10_confirm then rebinds them to P10. Importing pipeline7 with a different P7_VARIANT writes to a different results dir.
8. **Selection vs held-out.** Pipelines 7-9 use only tune_train -> eval_val. eval_id/eval_all are reserved for confirmation (P10). Don't evaluate screen runs on held-out splits.
9. **Seed budget.** The default is 5 seeds per arm; add more only when a pre-registered comparison is inconclusive (user memory + runbook revision). P10 uses 20/10 per its prereg.
10. **Episode budget.** pipeline7 family uses EPISODES = 3600 (not the 1800 default). Each job takes about 13-16 min on 1 thread.
11. **Secrets.** `logger/token.json` is gitignored, and is not present in RL-mq's logger/. The runbook notes it was committed on remote branches in the past. Never read it.
12. **SCH eval reps.** Hidden layouts evaluate one rep per hidden value, and SCR-family layouts default to 10 reps. eval_val on SCH gives 54 episodes per run.
13. **Legacy results.** Anything from night 1 / RL-night / shipped checkpoints came from the legacy trainer (worker log-prob bug, degenerate layout S). Don't cite it as method evidence.
14. `.DS_Store` and `.pytest_cache` exist in the tree. Keep them out of commits.
