# MAPS Resubmission — Nightly Run Runbook (evaluation-first)

Status: draft v1, 2026-11-27. Owner: paper author (human, "H") + autonomous agent ("A").
Scope: turn the AAAI-rejected MAPS paper (proto-plan embeddings, hierarchical MARL at unsignalized intersections, HighwayEnv) into a resubmission whose **evaluation** survives R2-level scrutiny. This file is the single source of truth for what runs each night. It is meant to be executed unattended, across many nights, by an agent or by the author.

Sources this runbook is built from:
- the paper summary: 8-page PDF, **no appendix**
- the deduplicated review analysis: issue IDs I1–I23, with R1 = BMY2, R2 = vkDr (conf 4, most influential), R3 = AI reviewer
- a repo map plus read-only spot checks made on 2026-11-27

Claims about the repo are marked **[verified]** (spot-checked) or **[verify]** (from the repo map, not yet re-checked).


> **Revision 2026-11-28 (supersedes conflicting text below; approved by H).**
> - **Primary layout is SC** (`eval_manifests/SC/`, 72 conflict-requiring configs; `scripts/build_conflict_pool.py`). Layout S is degenerate (always-go SR 1.0) and is kept only as a reference.
> - **Seeds: 5 per arm by default.** Add more only when a pre-registered comparison is inconclusive: 95% CI crosses 0 and |Δ| ≥ 0.10. H gave standing permission for that.
> - **Canonical MAPS trainer is "MAPS-v2":** `--fix-worker-logprob` or real PPO (`--n-epochs 4 --batch-size 64 --target-kl 0.02`), `--reward-scale 0.01`, `--separate-clip`, a Master std init/schedule, and optionally `--diff-z`. The exact winning args are in `results/P3/decisions.json`.
> - **Legacy results:** every result from the 2026-11-27 night (branch `night-2026-11-27`) and the shipped checkpoints came from the legacy trainer, which had the Worker log-prob bug, the throttled policy step and a Master with std about 1, on the degenerate S layout. Label them "legacy" in the WP → paper map (§5.1) and do not cite them as method evidence.
> - **Equal tuning:** after selection, if any method's chosen value sits on a grid edge, extend that axis by one point and re-select (rule R-T′). Selection always uses `eval_val` (carved from `id_train`); `eval_id` is used only for final tables.
> - **Night pipelines:**
>   - `scripts/nightly/pipeline2.py`: S1 stability check, T equal tuning, F final comparison (2026-11-28).
>   - `scripts/nightly/pipeline3.py`: A MAPS-v2 screen, A′ grid-edge tuning, F2 final, G generalisation/d-sweep/robustness (night of 2026-11-28 → 29).
>   - Each night's pre-registration lives in `docs/reports/<date>/PIPELINE*_PREREG.md`.

> **Revision 2026-11-29 (approved by H: "Run all three groups, in addition start testing settings with more controlled cars or denser conflicts").**
> - **Main method candidate is now MAPS-Q** (branch `maps-q`, worktree `RL-mq`).
>   - The architecture is MAPS: one Master reads s → proto-plan z → parameter-shared Workers on [own state, z].
>   - Workers are value learners with a VDN/QMIX mixer; the Master is trained end to end by the TD loss.
>   - MAPS-v2 (PPO) is kept only as an ablation: P3 showed it is seed-unstable and 0.2–0.37 behind on SC.
> - **Night-2 facts that drive the plan** (`docs/reports/2026-11-29/NIGHT2_REVIEW_SUMMARY.md`):
>   - MAPS-Q 0.70 held-out vs VDN/QMIX 0.87;
>   - MAPS-Q with z ≡ 0 gets 0.88, so the z input currently hurts;
>   - random z ≈ Master z.
> - **MAPS-Q v3 options:** groups A (z can't hurt), B (z worth reading) and C (plan horizon). All are off by default. Flags and rationale are in `docs/reports/2026-11-30/PIPELINE5_PREREG.md`.
> - **Perception is out of scope for this paper.**
> - **Coordination-heavy settings:** new layouts SC4 (4 controlled + 2 background) and SC6 (6 controlled). Car counts come from `MAPS_N_CTRL` / `MAPS_N_SLOTS`, which `pipeline5.run_job` sets per layout. The first night is an untuned pilot.
> - **Night pipelines:** `scripts/nightly/pipeline4.py` (MAPS-Q screen and final, 2026-11-28 → 29) and `scripts/nightly/pipeline5.py` (MAPS-Q v3 screen C1 → final F4 → loto G4 on SC, plus the SC4/SC6 pilot; 2026-11-29 → 30).
> - **Launch (unattended):**
>
>   ```bash
>   cd ~/PycharmProjects/RL-mq
>   screen -dmS p5 caffeinate -i ~/.venvs/maps-resub/bin/python scripts/nightly/pipeline5.py --ncores 8 --deadline <date>T07:50
>   ```
>
>   Monitor `results/P5/pipeline.log`. The night is done when `results/P5/PIPELINE_DONE` exists. The report is `docs/reports/2026-11-30/REPORT_P5.md`.

> **Revision 2026-11-30 (H: "Yes, plan it": a night on a scenario where own state is not enough; launch pending H's approval).**
> - **Night-3 facts** (`docs/reports/2026-11-30/NIGHT3_REVIEW_SUMMARY.md`):
>   - MAPS-Q v3 (`maps_q3`) ties VDN/QMIX on SC (0.867);
>   - it beats MAPPO, IPPO, MAPS-v2 and vdn_full;
>   - z ≡ 0 at eval is as good as the Master's z;
>   - SC4/SC6 opened no gap.
> - **New layouts SCH / SC4H:** SC / SC4 plus one hidden background-traffic value per episode. Both background cars are shifted h ∈ {−40, 0, +30} m along their lanes, keeping the 10 m spawn gap (`scenario_registry.HIDDEN_BG`, `IntersectionEnv._reset`).
>   - Configs and splits are SC's / SC4's (`scripts/make_hidden_manifests.py`).
>   - Eval plays every config once per h (rep r → h index r).
>   - h is visible only in the global state.
>   - Pre-run oracle (`docs/reports/2026-12-01/HIDDEN_ORACLE.md`): global plan oracle 1.00 vs best h-blind plan 0.87.
> - **Pipeline:** `scripts/nightly/pipeline6.py`. Pre-registration: `docs/reports/2026-12-01/PIPELINE6_PREREG.md`.
>   - 12 arms × 5 seeds on SCH and SC4H: own-state, full-state, maps_q3, maps_q3_mixz, maps_q3_zero_z and maps_q3_blind.
>   - z probes;
>   - escalation (at most 20 jobs);
>   - SCH loto.
> - **Launch (unattended):**
>
>   ```bash
>   cd ~/PycharmProjects/RL-mq
>   screen -dmS p6 caffeinate -i ~/.venvs/maps-resub/bin/python scripts/nightly/pipeline6.py --ncores 8 --deadline 2026-12-01T07:50
>   ```
>
>   Monitor `results/P6/pipeline.log`. The night is done when `results/P6/PIPELINE_DONE` exists. The report is `docs/reports/2026-12-01/REPORT_P6.md`.

---

## 0. Purpose and success criteria

**Why the paper was rejected.** Nobody disputed the idea. The evaluation did not let a reader do three things:
- (a) attribute the gains to the proto-plan,
- (b) trust the statistics,
- (c) believe the transfer and scalability claims.

Realism is secondary: only R1 asked for it, at confidence 1. Fix (a)–(c) first.

### 0.1 Resubmission success criteria (all "must" criteria must hold before writing starts)

| # | Criterion (measurable) | Reviewer | Issue IDs | Produced by |
|---|---|---|---|---|
| S1 | Every number in the paper comes from one commit on branch `resubmission`, through the frozen eval protocol (§1.6), with a table→script→config→seed→SHA map | R2 | I13, I15 | N0, WP-S |
| S2 | Seed is the unit of analysis. Report ≥8 training seeds (10 for headline Table 1) and 95% CIs from a hierarchical bootstrap. Inference uses a GLMM with seed and scenario random effects, with Holm correction within each table. No pooled Fisher tests | R2, R3 | I2 | WP-S |
| S3 | Travel time is reported censored (failure = T_max), on the jointly-solved subset, and as Kaplan-Meier. Timeouts are reported as their own column | R2, R3 | I3, I20 | WP-S |
| S4 | Matched controls run on one PPO trainer with the same budget, worker net and information set. They show whether the compressed broadcast beats no channel, direct commands, uncompressed context and a COPA-style coach, and how it compares with centralized PPO | R2, R3 | I1, I12, I18 | WP-M |
| S5 | Baselines are re-run under a common protocol, with an equal tuning budget and a published observation-space table. QMIX and MAPPO are added | R2 | I1, I14 | WP-B |
| S6 | Transfer claims rest only on the clean protocol: total vehicles fixed, background visibility V+/V−, seed CIs. The Master obs tensor and padding are stated exactly | R1, R2, R3 | I4, I5, I23 | WP-T |
| S7 | At least one held-out-template OOD result (ID split + LOTO), with the generalization gap and its CI | R1, R2 | I6 | WP-O |
| S8 | The Master objective in the paper is the one the code optimizes (true return-level min or soft-min), and an intention-input variant is evaluated | R3 | I8, I9 | WP-F |
| S9 (should) | Robustness curves cover noise, occlusion, latency/stale z, packet loss and heterogeneous dynamics | R1, R3 | I10 | WP-R |
| S10 (should) | A failure taxonomy and a linear probe of z replace Fig 4 | R3 | I16, I18 | WP-X |
| S11 (should) | Hard-layout SR improves meaningfully (target ≥70%; ≥+10 pt is acceptable with the taxonomy) | R1, R3 | I7 | WP-H |
| S12 (nice) | One higher-fidelity layout (SUMO or rounD/inD replay) | R1 | I11 | WP-G |
| S13 | Writing fixes are done (§5): novelty vs AIM/CommNet/TarMAC/FeUdal/COPA, claim tiers, scalability qualification, a real appendix, the listed inconsistencies | R1, R2, R3 | I5, I12, I17, I19–I22 | §5 |

**Rule.** The paper reports whatever the frozen protocol produces. If MAPS loses a comparison, the text changes (gates G1–G3, §4), not the protocol.

---

## 1. Night-0 prerequisites and blockers (before any nightly job)

None of the nightly loop is valid until every row of §1.0 is DONE. The agent must refuse to launch jobs while any **blocking** row is open.

### 1.0 Checklist

| ID | Task | Owner | Blocking | Est. |
|---|---|---|---|---|
| N0.1 | Rotate the leaked Neptune token and purge `logger/token.json` from history | **H only** | yes (before any push) | 1 h |
| N0.2 | Base decided: `origin/scalability-suite` (H, 2026-11-27). Remaining: create branch `resubmission`, reduce to a single Master, port baselines, fill RECONCILE.md | A | yes | 0.5–1 day |
| N0.3 | Reproducible env (Py3.11 venv, new pinned `requirements-resub.txt`) | A | yes | 2 h |
| N0.4 | Smoke test: 1 episode per layout per method, plus 20-episode train and eval | A | yes | 1 h |
| N0.5 | Fix scenario registry and counts (roundabout 72 vs 90); freeze split manifests | A + H review | yes | 0.5 day |
| N0.6 | Per-episode and per-step logging schema | A | yes | 0.5 day |
| N0.7 | Separate eval from training; frozen eval protocol (`scripts/eval_job.py`) | A | yes | 0.5 day |
| N0.8 | Seed all RNGs; check determinism | A | yes | 2 h |
| N0.9 | Make every knob a CLI/config option (§1.5) | A | yes | 1 day |
| N0.10 | Fix the maximin objective option; add turning-intention flag; fix crashed-vehicle "active" handling | A | yes (WP-F needs it) | 0.5 day |
| N0.11 | Fix the social_attention routing and the MAPS `history.items()` crash | A | yes | 2 h |
| N0.12 | Unified job runner, queue file, morning report (§2) | A | yes | 1 day |
| N0.13 | Pre-register the protocol in `docs/PREREGISTRATION.md` and freeze it (tag `protocol-v1`) | H signs off | yes | 1 h |

### 1.1 N0.1: secrets (HUMAN ONLY; the agent never opens, prints, copies or deletes these files)

`logger/token.json` is committed on **four** remote branches **[verified 2026-11-27]**. The repo map listed only two.

- `origin/paper_version`
- `origin/highway/feature/exp6_paper_comparation`
- `origin/highway/feature/exp6_3_agents_100_scenarios`
- `origin/highway/experiments/stable_version`

`.gitignore` on HEAD already lists `logger/token.json` **[verified]**.

Human steps:
1. Revoke and rotate the token in the Neptune UI.
2. Decide whether to rewrite history: `git filter-repo --path logger/token.json --invert-paths` on a fresh mirror clone, then force-push the affected branches. This is a human decision and a human action.
3. Ask GitHub support to purge cached views if the repo is or was public.
4. Store new credentials only in env vars (`NEPTUNE_API_TOKEN`), never in files.

The agent may only run `git ls-tree -r --name-only <branch> | grep token.json` to report whether a branch is clean.

### 1.2 N0.2: reconcile the implementation (which code produced the paper?)

Known facts:
- **HEAD (`aaai_submission`, 107d16d) does not implement the paper's Master** **[verify]**. Its "MAPS" path is one centralized SB3 PPO with joint actions. `MasterModel` is never instantiated, and the alternating schedule never runs.
- `origin/scalability-suite` (5928d83, 2026-06-08) **[verified]** has a PPO Master and agent `.pth` checkpoints, `scripts/training/main_final.py`, and `scripts/evaluation/{run_full_evaluation,run_proto_action_sweep,run_scalability_suite,run_chain_scalability,run_dynamic_hierarchy}.py`. Its `zero_master`/`negate_master`/`swap_local_masters` conditions are relevant here. It also has `tests/test_scalability_regression.py` and a clean UTF-8 `requirements.txt`.
  - That branch has drifted toward a *local-master/global-master tree* and `CARS_AMOUNT=6`, at 375 eps × 4 cycles = 1,500 eps in `main_final.py` **[verified]**.
- `origin/paper_version` **[verified]** has `CARS_AMOUNT=5`, `EMBEDDING_SIZE=4`, `STATE_INPUT_SIZE=8`, and 300 × 3 cycles. It also has `benchmark_comparison/{qmix,maddpg,MAPS_without_master}`, which contains QMIX and MAPPO-like code. It carries the leaked token.
- The paper says 1,800 training episodes. The HEAD launcher uses `--episodes 2700`; old results in commit `2389742` are `experiments_results/rerun_all_2700/` **[verified]**. **No branch obviously matches 1,800 episodes with 3 controlled + 2 background vehicles.** [verify]

Agent procedure (read-only; write the output to `docs/reconcile/`):
```bash
mkdir -p docs/reconcile
for pair in "origin/paper_version origin/scalability-suite" "origin/paper_version aaai_submission" "origin/scalability-suite aaai_submission"; do
  set -- $pair; git diff --stat $1 $2 -- highwayenv src scripts > docs/reconcile/diff_${1##*/}__${2##*/}.txt
done
git log --oneline --all --since=2025-06-01 --until=2025-09-15 > docs/reconcile/log_submission_window.txt   # adjust window to AAAI deadline [verify]
# For each candidate branch, record: Master class used? input dim? N controlled? episodes? reward per step? init speed?
for b in origin/paper_version origin/scalability-suite aaai_submission; do
  echo "== $b"; git show $b:src/experiment/experiment_config.py | grep -nE "CARS|EMBED|EPISODE|CYCLE|REWARD|SPEED"
done > docs/reconcile/config_matrix.txt
```
Then fill `docs/reconcile/RECONCILE.md`. It has one column per branch and one row per paper fact:
- Eq. 2 input of 20 values
- Worker input of 8
- d = 4
- tanh
- 3 controlled + 2 background
- 1,800 eps
- −5 per step (HEAD has +5 if speed > 12 else −5 **[verify]**)
- initial speed 20 m/s (the last HEAD commit sets 10.0 **[verify]**)
- PPO Master (128, 256, 128)
- Workers (64, 32, 16, 8)
- the alternating schedule

**Human decision: DECIDED 2026-11-27. Base = `origin/scalability-suite`.** The agent may create `resubmission` from it. The plan is `origin/scalability-suite`, reduced to a *single* Master with N_max = 5 slots, plus the HEAD baselines (`src/baseline/{coma,idm,ippo,ma_ga_ddpg,vdn,vn_maddpg}.py`) and the QMIX code from `paper_version`, minus `logger/`.
```bash
git switch -c resubmission origin/scalability-suite   # approved by H on 2026-11-27
git checkout aaai_submission -- src/baseline run_parallel_experiment.py   # port baselines; resolve conflicts by hand
```
If the paper's numbers cannot be traced to a commit, the resubmission says so: "results regenerated from scratch under protocol v1". The rebuttal FAQ (§5.3) covers this.

### 1.2a Setup status (2026-11-27)

| Item | Status |
|---|---|
| Branch `resubmission` | Created locally from `origin/scalability-suite` (5928d83). Upstream unset on purpose, so a bare `git push` can't land on `scalability-suite`. Not pushed. `logger/token.json` is absent from this tree. |
| Env (N0.3) | `~/.venvs/maps-resub`: Python 3.12 (`~/.local/bin/python3.12`), `pip install -r requirements.txt && pip install -e . pytest tensorboard`. Everything installed, including `stable-baselines3==2.8.0a2`. |
| Requirement gaps | `tensorboard` is missing from `requirements.txt` but required by `setup_loggers`; installed 2.21.0. `numpy==2.4.0` is a **yanked** release; bump it to 2.4.x when writing `requirements-resub.txt`. |
| Unit tests | `pytest tests/` → 3 passed (131 s). |
| Eval smoke | `run_full_evaluation.py --smoke` **fails with the default checkpoints** because `models/*/ckpt_*6.pth` are absent. It passes with `--agent models/agent/agent.pth --master models/master/master.pth` (≈9 s; the normal and zero_master conditions run). This covers intersection/chain topologies only. |
| Train smoke | **FAILS.** `main_final.py`, cut to 6 episodes, finishes episode 1 (reward 55, 100% arrival), then crashes in the bootstrap `env.reset()` at `src/training/training_handler.py:166`:<br>1. `Driver.reset` raises `"master not available"` (`src/model/agent_handler.py:149`), because the training loop computes embeddings externally but `reset()` demands a master. `step()` falls back to zeros.<br>2. Patching that just exposes `IndexError: index 5 … size 5`: the 6-car / 2-local-master training path runs against a 5-row observation.<br>The patch was reverted; the tree is unmodified. |
| Roundabout / double smoke | Not run: no script on this branch drives them yet. They are registered in `highwayenv/utils.py`. |

**Consequence:** the branch's own training entry point does not run as committed. The single-Master reduction in N0.2 is therefore a real refactor of `training_handler.py`, `episode_utils.py` and `agent_handler.py`, not a config change. Do it before N0.4 can pass.

### 1.2b Single-Master refactor (2026-11-27, uncommitted on `resubmission`)

What changed:
- `Experiment.HIERARCHY_MODE` is `'two_level'` (default, the old 6-car tree) or `'single'` (the paper's MAPS). `Experiment.MASTER_SEES_BACKGROUND` sets whether background cars fill Master slots; this is the WP-T C2 knob.
- `scenarios_config.make_env_config_exp5()` builds the 3 controlled + 2 background config. The intersection env's `scenario_set="3_cars"` selects the 18 × 4 = **72**-config pool and skips the 6-car exclusion, held-out and conflict index sets. `use_held_out_scenarios` raises in this mode; splits go through `custom_regular_scenarios`.
- `episode_utils._run_episode_single()` works as follows:
  - **Master input** is built from the simulator, not from Kinematics rows. Slots hold the controlled cars in index order (slot i = Worker i), then background cars by distance to the centre, as `[x, y, vx, vy, id=0]` zero-padded to 5. Scaling matches Kinematics normalisation.
  - **z broadcast:** one z_t per step goes to all Workers. `PROTO_PLAN_OVERRIDE` (`zero` / `random`) can replace it, for the WP-M A2/A3 arms.
  - **Buffers** fill across `EPISODE_AMOUNT_FOR_TRAIN` episodes with SB3 `episode_start` semantics. A Worker contributes its arrival transition, then stops.
  - **Bootstrap** comes from the true final state. Truncation is bootstrapped; termination is not.
  - **Per-episode info** records `scenario_index`, `static_placed`, `n_background_observed`, `steps`, `truncated` and `arrived`, written to `episode_metrics.csv`. This is part of N0.6.
- `training_handler.training_loop` no longer does an extra `env.reset()` for bootstrapping; both modes use `process_episode(collect_bootstrap=True)` and pass `last_done`. This fixes the two-level crash too. `main_final.py` now unpacks the 7-tuple `training_loop` returns; it used to crash at the end of training.
- New CLI `scripts/training/train_single_master.py` (`--out --seed --episodes --embedding-size --master-hides-background --proto-plan {trained,zero,random} --episodes-per-update`, reward and learning-rate flags). It writes `config.json` (args, git SHA, env config), `episode_metrics.csv`, `summary.json`, checkpoints and a `DONE` marker, and skips the run if `DONE` already exists.
- New `tests/test_single_master.py`: 3 tests for the 72-config pool, the slot order and background hiding.

Verified:
- `pytest tests/`: 6 passed.
- Single-Master smoke: 6 and 9 episodes. The Master and agent parameters both change at every update, and the Master update sees all accumulated steps (19 = 6+6+7).
- 6-car `main_final.py` smoke (6 episodes) now runs to DONE.
- The eval smoke gives the same numbers as before the refactor.
- **Measured cost:** 100 single-Master episodes take 20 s of wall-clock on one core of this Mac, about 11 steps per episode early on. Even at the 50-step cap, 1,800 episodes is ≤ 30 min, so per-run figures in §3.x are probably 3–6× too high. Re-measure on a full run.

Findings to put in the paper or rebuttal:
1. **Kinematics row order:** highway-env Kinematics rows are ordered by distance from car 0, and background cars are mixed in. With 5 vehicles, one row was missing (zeros) in the check. The old path, which read "car i" as row i, gave Workers the wrong vehicle's state. This bears on R2 Q1; the new path does not use these rows.
2. **Position clipping:** positions are clipped to ±1 by `features_range` [−100, 100], so spawn positions beyond 100 m are saturated. **[decide before protocol freeze]**: either widen the range or state it.
3. **Per-step reward:** the reward is +5 if speed > 12, else −5 (`intersection_class._agent_reward`); the paper says −5 per step. Initial speed is `THROTTLE_SLOW` = 10 in the 3-car config; the paper says 20 m/s.
4. **Maximin:** unchanged, still a per-step min over active vehicles. WP-F fixes it.
5. **Roundabout / double intersection:** not ported yet. Their env classes still need `scenario_set` support or 3-car pools.
6. **Two-level path:** it still resets buffers every episode, so only the last of every 3 episodes is trained. This was left as it was, because it isn't the paper's method.

### 1.2c Night-0 progress (2026-11-27, session 2)

| ID | Status | Where |
|---|---|---|
| N0.3 env | **done**. `~/.venvs/maps-resub` (Py 3.12). `requirements-resub.txt` + `requirements-resub.lock.txt`. numpy is bumped 2.4.0 → 2.4.6, because 2.4.0 was yanked. Added tensorboard, pyarrow, PyYAML, statsmodels. | repo root |
| N0.4 smoke | **done for S**. Train, eval and the scheduler all run end to end. D and R are not ported. | |
| N0.5 scenarios/splits | **done for S**. | `src/experiment/scenario_registry.py`, `scripts/make_splits.py`, `eval_manifests/S/` |
| N0.6/N0.7 eval + schema | **done for S**. Per-episode CSV with the §1.5 schema, except `per_vehicle_return` and `collision_turn_pair`. | `scripts/eval_job.py` |
| N0.8 seeding/determinism | **done**. `tests/test_protocol.py::test_eval_is_deterministic`. | |
| N0.10 objective | **done**: `--master-reward {step_min,mean,return_min,softmin,cvar}` and `--worker-reward {team,own}`, with the Σr = min G identity test. **Turning-intention input is not done.** | `src/training/team_reward.py` |
| N0.12 runner | **done**. `scripts/run_job.py`, `scripts/nightly/{scheduler.py,morning_report.py,preflight.sh,run_night.sh}`. Tested on a toy queue: dependencies, retry, then permanent failure, the report, and an idempotent rerun all work. `docs/nightly_queue.yaml` is not written yet; it waits on the WP0 decision. | |
| N0.11 baselines | **not started**. The baselines on this branch still need porting to the single-Master protocol. | |
| N0.13 pre-registration | **human**. `preflight.sh` exits 16 until `docs/PREREGISTRATION.md` has `status: frozen`. `ALLOW_UNFROZEN=1` allows calibration nights. | |

**Split design for S.** 72 configs, reps = 5.

| Split | Train / test configs | Notes |
|---|---|---|
| `id` | 57 / 15 | 80/20 stratified by turn combination. In-distribution: rotations of one base can fall on both sides. |
| `lobo_f0..5` | 60 / 12 | Leave-bases-out. All 4 rotations of a base template stay together. **This is the "distinct templates" split R1 asked for.** |
| `loto_f0..3` | | Leave-turn-class-out: {SSS} = 32, {RRR} = 16, {LRS, RSS} = 12, {LLL, LLR, LRR} = 12. |
| `loro_r0..3` | 54 / 18 | Leave-one-rotation-out. |
| `all` | 72 | Every config; the paper's Table 1 protocol. |

Turn combos are unbalanced: SSS is 8 of the 18 bases. The `timing_ood` split is not generated, because it needs new spawn configs.

**Protocol facts found while building this (update §1.6 at freeze):**
1. **Reps are copies.** With deterministic dynamics and a deterministic policy, reps of a config are exact copies (verified: 0 of 8 configs varied). `eval_job.py` therefore runs 1 rep by default and 5 only for stochastic conditions: random z now, and noise or packet loss once added. Eval variance comes from configs × training seeds, so *seeds are the only lever for CIs*.
2. **Worker weights were never loaded.** `load_models` and `load_models_from_paths` called SB3 `model.load()`, a classmethod, on an instance, so **Worker weights were never loaded**. The policy L2 norm stayed at its init value of 32.51; after the fix it is 40.94. Every eval through those helpers ran a trained Master with random Workers, including `run_full_evaluation.py` and the README's scalability tables. Fixed with `set_parameters`. **[verify]** which path produced the paper's tables.
3. **Collisions were undercounted.** `info["crashed"]` is highway-env's ego flag (car 0 only), so crashes of cars 1–2 were never counted and those episodes were logged as neither success nor collision. Fixed in both training paths and in eval. Old collision counts are undercounts. **[verify]** against the paper's Table 1 code path.
4. **Master action is clipped, not tanh.** It is an SB3 Box action clipped to [−1, 1] in `predict`. The paper says tanh, and R3 flagged the action-space wording. State this precisely in the paper.

**Calibration (WP0):**
- **Cost:** MAPS single-Master on S with the scalability-suite hyperparameters (agent_lr 3e-3, ent 0.05, γ 0.9) takes **291 s wall-clock for 1,800 episodes on 1 core**, which is ≈ 0.08 core-h, not the 1.5 in §2.3.
- **Learning is unstable:** success peaks at 0.43 (episodes 1,001–1,200), then collapses to about 0.07. **It does not reproduce the paper's 99%.**
- **Gate G-pre:** no WP-M/B/T/O jobs until a canonical MAPS config reaches the paper's level, or the paper is re-scoped.
- **Sweep:** `results/WP0_reproduce/` is running agent_lr {3e-3, 3e-4} × ent {0.05, 0.01} × γ {0.90, 0.99} × master-reward {step_min, return_min} × 2 seeds, each evaluated on `eval_all`. It was launched with an uncommitted tree; `code_state.patch` and `base_sha.txt` are saved alongside.

### 1.3 N0.3: environment

HEAD's `requirements.txt` cannot be used **[verified]**. It is UTF-16 with CRLF line endings and pins gym 0.21, while the code uses gymnasium. It also includes airsim/keras and lacks highway-env. The local venvs are Py3.9 **[verify]**. scalability-suite pins `stable-baselines3==2.8.0a2` (a pre-release), `gymnasium==1.2.3`, `highway-env==1.10.2`, `torch==2.9.1`, `numpy==2.4.0` **[verified]**.
```bash
python3.11 -m venv .venv-resub && source .venv-resub/bin/activate
pip install -U pip wheel
# requirements-resub.txt (new, UTF-8). Start from scalability-suite pins, then freeze what actually works:
pip install "stable-baselines3==2.8.0a2" "gymnasium==1.2.3" "highway-env==1.10.2" "torch==2.9.1" \
            numpy scipy pandas pyarrow matplotlib pyyaml statsmodels lifelines rliable pytest
pip freeze > requirements-resub.lock.txt     # commit both; record `python -V`, `uname -a`, torch threads
python -c "import highwayenv.utils as u; u.register_intersection_env(); u.register_roundabout_env(); u.register_double_intersection_env(); import gymnasium as g; [g.make(e) for e in ['RELintersection-v0','RELroundabout-v0','RELdouble-intersection-v0']]; print('OK')"
```
Env IDs `RELintersection-v0`, `RELroundabout-v0` and `RELdouble-intersection-v0` are registered in `highwayenv/utils.py` on HEAD **[verified]**. If sb3 2.8.0a2 is not installable, pin the latest stable 2.x and log the change in `docs/CHANGELOG_DEVIATIONS.md`. Set `OMP_NUM_THREADS=1` and `torch.set_num_threads(1)` per job, so that N parallel jobs use N cores.

### 1.4 N0.5: scenarios and splits

Current state **[verify]**:
- `src/experiment/scenarios.py` has 18 intersection base scenarios × 4 rotations = 72.
- The roundabout reuses the intersection list, giving 72. The "conflict" duplicate has `conflict_ratio=0`. **The paper says 90 for double and 72 for roundabout.**
- The double intersection has 20 regular + 10 conflict scenarios and *no rotations*: 30, not 90.
- `*_HELD_OUT_INDICES` (scenarios.py:471, 573) and `extra_solvable_scenarios.py` are unused.
- Scenario selection is `random.choice`.

Tasks:
1. Build `src/experiment/scenario_registry.py` (TODO). Each scenario gets a stable `scenario_id = f"{layout}:{base_idx:02d}:r{rot}:{turn_combo}:{timing_bin}"`. Each layout gets `list_configs(layout) -> DataFrame`.
2. Write the true counts into `docs/scenarios/COUNTS.md`, and change the paper to match the code, never the reverse. If the double intersection gets rotations (20 × 4 + 10 = 90), that is a method change: log it in the CHANGELOG.
3. Check that every config is solvable. Run the rule-based solver the paper mentions (if it exists anywhere: `grep -rn solvab` on all branches [verify]), and store a `solvable` flag. Drop unsolvable configs from all splits and record them.
4. Freeze the split manifests in `eval_manifests/`, generated once by `scripts/make_splits.py --seed 20261127` (TODO):

| Manifest | Contents |
|---|---|
| `<layout>_id_train.csv` / `_id_test.csv` | stratified 80/20 by turn combination; no config overlap |
| `<layout>_loto_fold{k}.csv` | leave one turn-combination class out (e.g. all permutations of {L, L, S}); 4 folds chosen to balance size |
| `<layout>_loro_r{r}.csv` | leave one rotation out (single and roundabout only) |
| `<layout>_timing_ood.csv` | spawn gaps from a disjoint (denser) range |
| `eval_<layout>_<split>.csv` | rows `(scenario_id, rep ∈ 0..4, env_seed = crc32(scenario_id) * 10 + rep)`, the same for every method and training seed (paired design) |

### 1.5 N0.6–N0.11: logging, eval separation, seeding, knobs, fixes

**Per-episode schema.** `episodes.parquet` (CSV fallback), one row per episode:
`exp_id, method, arm, layout, split, train_seed, eval_flag(0/1), episode_idx, scenario_id, rep, env_seed, success, collision, timeout, n_controlled, n_background, steps, per_vehicle_arrival_step[list], per_vehicle_return[list], censored_travel_time, min_ttc, min_gap, collision_pair_type(cc|cb|none), collision_turn_pair, collision_stage, wallclock_s, git_sha`.

**Per-step trace** (eval only, opt-in `--trace`): `traces/<scenario_id>_<rep>.npz` with positions, speeds, actions, `z_t` (pre- and post-tanh), and the pairwise TTC.

**Eval separation.** `run_evaluation` at `training_handler.py:159` runs 5 episodes and saves nothing **[verify]**. The old stats used the last 100 *training* episodes (`run_stats.py:72` in 2389742 **[verify]**). Replace it with `scripts/eval_job.py`:
- loads a checkpoint
- runs a deterministic policy (argmax worker, mean Master z, no exploration)
- covers every row of the eval manifest
- writes `eval.csv` and `episodes.parquet` with `eval_flag=1`

Training never touches eval manifests other than its own train split.

**Seeding.** One `set_all_seeds(seed)` (pattern exists in `run_proto_action_sweep.py:147` **[verified]**) covering python, numpy, torch, `env.reset(seed=)`, `action_space.seed`, the background-vehicle RNG and the scenario sampler. Determinism test: two eval runs of one checkpoint produce identical `episodes.parquet` hashes.

**Knobs.** All CLI/YAML, with nothing hard-coded. Today the agent count is fixed at `scenarios_config.py:72-131`, `EMBEDDING_SIZE` at `experiment_config.py:44` (unused) and `mean_reward_type=False` at `intersection_class.py:84`, and the launcher always uses `full_env_config_exp5` **[verify]**.

| Knob | Flag | Values used |
|---|---|---|
| controlled count k | `--n-controlled` | 1–5 |
| total vehicles | `--n-total` | 3–8 |
| background visible to Master | `--bg-visible {0,1}` | V+/V− |
| N_max slots | `--n-max` | 5, 8, 12 |
| Master encoder | `--master-encoder {mlp,set}` | |
| embedding dim d | `--z-dim` | 1, 2, 4, 8, 16, 32 |
| channel mode | `--channel {learned,zero,random,none,direct_cmd,uncompressed,coach,shuffled,stale}` | WP-M |
| reward mode | `--master-reward {step_min,mean,return_min,softmin,cvar}` + `--softmin-beta`, `--cvar-alpha` | WP-F |
| worker step reward | `--step-reward {paper_minus5,code_speed_pm5}` | default must match the paper text |
| intention input | `--intention {0,1}` | |
| recurrence | `--recurrent {none,worker,master,both}` | |
| action set / policy freq | `--actions {binary,5level}`, `--policy-freq {1,2,5}` | |
| init speed | `--init-speed` | 20 (paper) [HEAD = 10, verify] |
| budget | `--episodes`, `--env-steps` | report both |
| obs noise | `--obs-noise-pos`, `--obs-noise-vel` | eval-time |
| occlusion | `--occlusion-p` | eval-time |
| latency | `--z-latency` | eval-time |
| packet loss | `--z-loss-p`, `--z-loss-model {iid,ge}`, `--z-loss-fill {hold,zero}` | eval-time |
| hetero dynamics | `--hetero-eps`, `--veh-length` | eval-time |
| background policy | `--bg-policy {const,idm}` | eval-time |

**Method fixes.**
- **Maximin (N0.10).** The current objective is the per-step `min` over the active set, and crashed vehicles stay active (TODO in `_reward`) **[verify]**. Implement `return_min`: track per-vehicle returns G_i with per-vehicle termination, and emit `r_t = m_t − m_{t−1}` where `m_t` = running min of partial returns. The episode sum then equals min_i G_i. Also add `softmin` and `cvar`. Keep `step_min` and `mean` for comparison. A unit test checks that Σ_t r_t == min_i G_i on a synthetic trajectory.
- **Turning intention.** Add a one-hot L/S/R and the distance-to-conflict-point to the Worker and Master obs when `--intention 1`.
- **Social attention (N0.11).** The `social_attention` routing at `training_handler.py:226-246` falls through to the MAPS path and imports a missing dir. Route it, or port it from the branch that has it [verify which].
- **MAPS history crash (N0.11).** The MAPS path returns `(model, None, collisions)`, which crashes `history.items()` at `run_parallel_experiment.py:77` **[verify]**. Return the history.
- **Worker obs indexing.** `Driver._prepare_state` (`agent_handler.py:131-157`) may take nearest rows rather than controlled car i **[verify]**. Write a test asserting that worker i's obs equals controlled vehicle i's kinematics.

### 1.6 Frozen evaluation protocol v1 (pre-registered; changes need a new version and a CHANGELOG entry)

- **Training seeds.** `[0,1,2,3,4,5,6,7]`, plus `[8,9]` for the headline Table 1. Expensive arms use a minimum of `[0..4]`.
- **Eval.** Every config in the split's eval manifest × 5 reps, deterministic. That is the same `env_seed` for all methods; the evaluated checkpoint is the **final** one (no best-checkpoint picking). If early stopping is used, it is the same rule for all methods and is applied on a *validation* manifest disjoint from the test manifest.
- **Budget.** The same env-step budget for every method; the default is the canonical MAPS budget decided at N0.2. Episodes are reported too.
- **Metrics.**
  - SR, collision rate and timeout rate (three columns that sum to 100)
  - censored travel time (failure = T_max = 50)
  - joint-solved travel time
  - KM time-to-all-arrived
  - min-TTC distribution
  - worst-vehicle delay
  - Jain index
  - training collisions
  - wall clock
- **Statistics.** See WP-S.

---

## 2. Nightly loop protocol

### 2.1 Preflight (`scripts/nightly/preflight.sh`, TODO; abort the night on any failure)
```bash
set -euo pipefail
cd /Users/gil/PycharmProjects/RL
[ "$(git rev-parse --abbrev-ref HEAD)" = "resubmission" ] || { echo "WRONG BRANCH"; exit 10; }
git diff --quiet && git diff --cached --quiet || { echo "DIRTY TREE"; exit 11; }   # results/ is gitignored except metadata
git ls-files | grep -q 'token.json' && { echo "SECRET IN TREE"; exit 12; }
source .venv-resub/bin/activate && python -c "import highway_env, gymnasium, stable_baselines3, torch" || exit 13
python -m pytest -q tests/test_protocol.py -x || exit 14          # determinism, reward identity, obs indexing (TODO)
free_gb=$(df -g . | awk 'NR==2{print $4}'); [ "$free_gb" -ge 20 ] || { echo "LOW DISK"; exit 15; }
NCORES=${NCORES:-$(( $(sysctl -n hw.ncpu) - 2 ))}; echo "NCORES=$NCORES"
python -c "import torch;print('cuda',torch.cuda.is_available(),'mps',torch.backends.mps.is_available())"
grep -q "protocol_version: v1" docs/PREREGISTRATION.md || exit 16
```

### 2.2 Queue file: `docs/nightly_queue.yaml`
```yaml
protocol_version: v1
defaults: {eval_split: id_test, eval_reps: 5, episodes: 1800, retries: 2, ncores_per_job: 1}
jobs:
  - id: WPM-A4-double-s3          # unique; also the run-dir key
    wp: WP-M
    priority: 10                  # lower = earlier
    kind: train+eval              # train+eval | eval | analysis
    method: maps_ctrl
    arm: A4_uncompressed
    layout: double
    seeds: [3]                    # one seed per job (expanded by the scheduler from seeds: [0..7])
    args: "--channel uncompressed --z-dim 4 --master-reward return_min --intention 1"
    expected_hours: 2.0
    depends_on: [N0-ALL, WPF-decision]
    status: pending               # pending|running|done|failed|failed_permanent|skipped
    attempts: 0
    note: ""
```
- The scheduler (`scripts/nightly/scheduler.py`, TODO) expands `seeds` lists into one job per seed.
- It writes status back atomically: write to a temp file, then `os.replace`.
- It never edits `args` of a job that is `done`.

### 2.3 Budget per night
- Measured cost (HEAD, single intersection, 2,700 eps): IPPO 3,892 s, COMA 2,927 s, VDN 5,981 s **[verify]**. Use **1.5 core-h per (method, layout, seed) train+eval** for the single intersection and **2.0 core-h** for the double intersection and roundabout, until N0.4 measures MAPS. Eval-only jobs cost about 0.1–0.3 core-h each, depending on manifest size × grid points.
- The night window W is 10 h by default. Capacity per night is `C = NCORES × W × 0.85` core-h. The 0.85 covers stragglers and reporting.

| NCORES | core-h/night | train runs/night (≈1.75 h each) |
|---|---|---|
| 4 | 34 | ~19 |
| 8 | 68 | ~39 |
| 16 | 136 | ~78 |
| 32 | 272 | ~155 |

- Greedy fill: sort runnable jobs by (priority, expected_hours desc), pack until `C`, and never start a job whose expected end is after W + 1 h.

### 2.4 Launch
```bash
tmux new -d -s nightly "cd /Users/gil/PycharmProjects/RL && bash scripts/nightly/preflight.sh && \
  nohup python scripts/nightly/scheduler.py --queue docs/nightly_queue.yaml --ncores \$NCORES --window-hours 10 \
  >> logs/nightly/$(date +%F).log 2>&1; python scripts/nightly/morning_report.py --date $(date +%F)"
# macOS: prevent sleep for the window
caffeinate -dimsu -t 39600 &
```
- Each job runs `scripts/run_job.py` (TODO; the single entry point that wraps the canonical trainer and `eval_job.py`):
```bash
OMP_NUM_THREADS=1 python scripts/run_job.py --exp-id WPM --method maps_ctrl --arm A4_uncompressed \
  --layout double --seed 3 --episodes 1800 --eval-split id_test --eval-reps 5 \
  --out results/WPM/maps_ctrl-A4_uncompressed/double/seed_3 -- --channel uncompressed --z-dim 4
```

### 2.5 Run-dir layout, idempotency, checkpoint/resume
```
results/<exp_id>/<method>[-<arm>]/<layout>/seed_<s>/
  config.yaml        # fully resolved args + protocol_version + manifest hashes
  git_sha.txt        # `git rev-parse HEAD` + `git diff --stat` (must be empty)
  env.txt            # pip freeze hash, python -V, host, NCORES
  train_episodes.parquet   # eval_flag=0
  episodes.parquet         # eval_flag=1, frozen manifest
  eval.csv           # one-row summary per eval split / grid point
  ckpt/last.pt  ckpt/final.pt   # NOT committed (gitignored)
  traces/            # optional, NOT committed
  stdout.log
  DONE               # written last, contains sha256 of episodes.parquet
```
- **Idempotency.** If `DONE` exists and `config.yaml` matches the job's resolved config hash, skip and mark `done`. If the hash differs, *never overwrite*: mark the job `failed_permanent`, note "config drift", and report it.
- **Checkpointing.** `run_job.py` saves `ckpt/last.pt` (model, optimizer, RNG states, episode counter, partial `train_episodes`) every 100 episodes.
- **Resume.** On restart, if `ckpt/last.pt` exists and no `DONE`, resume from it. If the trainer cannot resume (the legacy SB3 custom loop), delete the partial dir contents *except* `stdout.log.prev` and restart; the cost is bounded at about 2 h.
- **Eval-only jobs** write into `<run_dir>/eval_<grid_id>/` with their own `DONE`.

### 2.6 Failure handling
| Event | Action |
|---|---|
| non-zero exit / exception | retry up to `retries` (2) with the same seed; append `stdout.log` |
| NaN loss / reward | do not retry; mark `failed_permanent`, attach the last 200 log lines |
| run exceeds 2× expected_hours | kill it; mark `failed` (timeout); counts as an attempt |
| the same job fails 3× | `failed_permanent`; dependents → `skipped` |
| >25% of tonight's jobs failed, or ≥3 distinct jobs failed with the same traceback signature | **stop the night**, write the report, do not start new jobs |
| disk < 10 GB mid-night | stop launching; finish running jobs |
| preflight fails | no jobs; the report says why |

### 2.7 Morning report (`scripts/nightly/morning_report.py` → `docs/reports/<date>.md`, TODO)
Contents, generated from `results/**/eval.csv` and the queue:
1. A queue summary: done, failed, skipped, pending; core-h used vs `C`.
2. For each WP touched: a table of method × layout with SR mean and a 95% seed-level CI (t-interval for n ≥ 8, otherwise a percentile bootstrap), n_seeds, collision, timeout and censored TT.
3. New failures, each with its traceback signature and the last log lines.
4. Gate status (§4): any gate whose inputs are now complete is evaluated and flagged for the human.
5. Proposed next-night queue, by priority, fitting `C`.
6. Deviations appended to `docs/CHANGELOG_DEVIATIONS.md` that night.

Commit only `docs/reports/`, `docs/nightly_queue.yaml`, `results/**/{config.yaml,git_sha.txt,env.txt,eval.csv,episodes.parquet,DONE}` (small) to `resubmission`. Never commit checkpoints or traces; put them in `results_store/` outside git or on external storage.

---

## 3. Experiment catalogue (work packages, priority order)

Common symbols:
- **Layouts:** S = single, D = double, R = roundabout.
- **Seeds:** 8 = `[0..7]`.
- **Eval:** the frozen manifest × 5 reps.
- **Cost:** in core-h, at 1.5 (S) / 2.0 (D, R) per train run.
- **Must-tier order:** WP-S0 → WP-F → (freeze canonical MAPS) → WP-M ∥ WP-B → WP-T → WP-O → WP-S (final).
- **Arm "MAPS\*"** = the canonical MAPS after the WP-F decision (objective + intention setting).

### WP-S0 (MUST, first night after N0): existing-result reality check
- **Issue:** I2, I13, I15. **Hypothesis:** the Table 1 ranking survives the proper protocol.
- **What:**
  1. Recompute Table 1 from the old `experiments_results/rerun_all_2700/histories*` (commit `2389742`), *as the paper did* (last 100 training episodes), using `git show 2389742:<path>` into `results/legacy/`. This documents what was reported.
  2. If checkpoints exist (`models/agent/agent.pth`, `models/master/master.pth` on scalability-suite **[verified]**), run `eval_job.py` on the full S manifest.
- **Cost:** under 5 core-h. **Output:** `docs/reports/legacy_vs_v1.md`.
- **Accept:** a written discrepancy table. This feeds the R2 "code doesn't match paper" answer.

### WP-F (MUST, before the big reruns): objective × state (I8, I9; R3)
- **Hypothesis.** The true return-level min or soft-min ≥ per-step min on SR and worst-vehicle delay, and intention input raises SR on D/R.
- **Arms.** `--master-reward` ∈ {step_min (paper-as-implemented), mean, return_min, softmin β=5} × `--intention` ∈ {0,1} = 8 arms.
  - CVaR α=0.4 and softmin β ∈ {1,20} are should-tier, run on D only.
- **Layouts / seeds.** D and R × 5 seeds, giving 8 × 2 × 5 = 80 runs, plus S confirmation of the top-2 arms × 5 seeds = 10 runs.
- **Cost.** About 80 × 2.0 + 10 × 1.5 = **175 core-h**.
- **Command:**
```bash
python scripts/run_job.py --exp-id WPF --method maps --arm obj-${OBJ}_int-${INT} --layout double --seed $S \
  --episodes $BUDGET --eval-split id_test -- --master-reward $OBJ --softmin-beta 5 --intention $INT --z-dim 4
```
- **Analysis.**
  - GLMM `success ~ objective * intention + (1|seed) + (1|scenario)` per layout, Holm across contrasts
  - a worst-vehicle delay and Jain index plot (efficiency-fairness trade-off)
- **Decision (gate G0).** MAPS\* = the best arm on pooled D+R SR. A tie within 2 pt goes to `return_min` for fidelity to Eq. 6.
  - If MAPS\* ≠ step_min: rewrite Eq. 6 to the implemented objective.
  - Freeze MAPS\* in `docs/PREREGISTRATION.md` (amendment v1.1, dated, *before* any WP-M/B results exist).
- **Paper.** Replaces Table 3b with a 4 × 2 table plus CIs, and a fairness subplot.

### WP-M (MUST): matched controls isolating the proto-plan (I1, I12, I18; R2, R3)
- **Hypothesis H1.** At a fixed trainer, budget, worker net and information set, MAPS\* > no channel and ≥ direct commands, uncompressed context and a COPA-style coach, within ±5 pt of centralized PPO.
- **Arms.** All arms use the same PPO, the same worker trunk, parameter sharing, reward = MAPS\* objective, and budget. They differ only in the channel. The parameter count must be within ±10% of MAPS\*, or the difference is reported.

| Arm | `--channel` | Implementation status |
|---|---|---|
| A0 MAPS\* | `learned` | after N0 |
| A1 no Master | `none` (worker = MAPS worker, local obs only; = IPPO with the MAPS net) | TODO small |
| A2 zero (train-time) | `zero` | exists as an eval condition `zero_master` in scalability-suite **[verified]**; add train-time |
| A2′ random (train-time) | `random` (z ~ U(−1,1)^d each step) | TODO small |
| A3 direct command | `direct_cmd`: Master emits N_max × 2 logits; worker i gets its own go/yield bit | TODO medium |
| A4 uncompressed | `uncompressed`: worker gets the padded global state (20 or 25-D) + own state; no Master | TODO small |
| A5 centralized PPO | `--method central_ppo`: global state → N_max factorized Bernoulli heads | HEAD "MAPS" path is roughly this **[verify]**; adapt |
| A6 COPA-style coach | `coach`: attention over agents, per-agent strategy vector every K ∈ {1,4} steps | TODO large (~2 days) |
| A7 TarMAC-lite (nice) | V2V signature attention, no Master | TODO large |
| A8 d sweep | `learned --z-dim` ∈ {1,2,4,8,16,32} | knob |

- **Eval-only channel interventions** on A0 checkpoints: `zero`, `random`, `shuffled` (z from another episode, same step), `stale Δ ∈ {1,3,5}`, `negate`. The last is in `run_proto_action_sweep.py` **[verified]**.
- **Layouts / seeds.**
  - A0–A6 (8 arms, with A6 at K=4 only and K=1 on D only) × S, D, R × 8 seeds = 192 runs, plus A6 K=1 on D × 8 = 8.
  - The A8 sweep: 5 extra d values × {S, D} × 5 seeds = 50.
- **Cost.** 192 runs ≈ 64 × 1.5 + 128 × 2.0 = 352. A6-K1: 16. A8 (should-tier part): 50 × 1.75 = 88. Interventions: about 20. **Must part: ~390 core-h.** The A8 sweep is ~88 core-h, should-tier.
- **Commands:**
```bash
python scripts/run_job.py --exp-id WPM --method maps_ctrl --arm $ARM --layout $L --seed $S --episodes $BUDGET \
  --eval-split id_test -- --channel $CH --z-dim 4 $MAPS_STAR_ARGS
python scripts/eval_job.py --run-dir results/WPM/maps_ctrl-A0/$L/seed_$S --split id_test \
  --channel-override {zero,random,shuffled,stale:1,stale:3,stale:5,negate} --out-subdir eval_interv
```
- **Analysis.**
  - GLMM per layout, with planned contrasts A0 vs {A1, A2, A3, A4, A6}: Holm over 5 × 3 = 15
  - A0 vs A5: TOST with a ±5 pt margin
  - communication table: uplink and downlink bytes per step for each arm
  - d-sweep curve: SR vs d with seed CIs (replaces the missing App. G)
- **Accept / paper.**
  - New **Table 2, "Matched controls"** (arm × layout: SR [CI], Coll, Timeout, censored TT, downlink bytes)
  - New **Fig. "d sweep"**
  - Table 3a is replaced by intervention bars with CIs
- **Gate G1** (§4) applies once WP-M finishes.

### WP-B (MUST): baselines re-run under the common protocol (I1, I14; R2)
- **Hypothesis.** The Table 1 ranking holds under equal budget, equal tuning and documented observations.
- **Methods.**
  - HEAD baselines: IDM, IPPO, VDN, COMA, VN-MADDPG, MA-GA-DDPG, Social-Attention (after the N0.11 fix) **[verify the files exist: `src/baseline/*.py` verified]**
  - **QMIX:** port from `origin/paper_version:benchmark_comparison/qmix/qmix_testing.py` **[verified path]**, or use a clean reimplementation; the branch commit says "not finished"
  - **MAPPO:** shared actor with centralized critic on the global state; `benchmark_comparison/MAPS_without_master/` may contain MAPPO-like code **[verify]**
- **Tuning (equal budget).**
  - 20-trial random search per learned method
  - S layout, `id_train` with an inner validation split (10% of train configs)
  - 0.5× budget, 1 seed
  - search space per method in `configs/tuning/<method>.yaml` (lr, entropy/ε schedule, batch, net width)
  - selection by validation SR; frozen before the final runs
  - MAPS\* gets the same 20 trials
  - 9 learned methods × 20 × 0.75 ≈ **135 core-h**
- **Final runs.** 9 learned methods × S, D, R × 8 seeds (10 seeds on S/D/R for MAPS\*, and for the best baseline once known) = 216 + 6 = 222 runs ≈ **400 core-h**. IDM is eval-only: 3 layouts × 1 (deterministic), with background RNG varying by eval seed.
- **Observation-space table (deliverable `docs/obs_spec.md`).** For every method:
  - features
  - frame (fix global vs ego-centric, I22)
  - dim
  - neighbour count
  - padding
  - background visibility
  - whether it sees global state at train and at execution time
  - Define "identical inputs" as the same per-step information set I_t, routed differently. If a baseline natively cannot use global info, also run a variant that gets the A4 input ("+global") on S, D × 5 seeds as a should-tier item, ~70 core-h.
- **Command:**
```bash
python scripts/tune.py --method $M --layout single --trials 20 --budget-frac 0.5 --seed 0   # TODO: random search, writes configs/tuned/$M.yaml
python scripts/run_job.py --exp-id WPB --method $M --layout $L --seed $S --episodes $BUDGET --config configs/tuned/$M.yaml --eval-split id_test
```
- **Paper.**
  - **Table 1 (rebuilt):** method × layout, SR [95% CI], Coll, Timeout, censored TT, joint-solved TT, n seeds and episodes in the caption
  - appendix: tuning table + obs table
  - learning curves for all three layouts (fixes I21, Figs 9–10)

### WP-T (MUST): clean transfer and scalability (I4, I5, I23; R1, R2, R3)
- **First, write** `docs/master_obs_spec.md`: the Master input tensor N_max × F, slot ordering ("descending proximity" is ambiguous: state closest-first or farthest-first), padding value, presence mask, and whether background vehicles occupy slots and how they are flagged.
- **C1 (must).** Total = 5 vehicles, controlled k ∈ {1..5}, background = 5 − k.
  - Train arms: T3, T5, Tmix (k ~ U{1..5}) × visibility V+ (background in slots, flagged) / V− (background zero-padded).
  - Evaluate every arm at every k (a 3 × 5 matrix per visibility).
  - S × 8 seeds; D, R × 5 seeds.
  - Train runs: 6 × (8 + 5 + 5) = 108. Eval: 6 arms × 5 k × seeds, cheap (~25 core-h).
  - **Cost ≈ 6 × 8 × 1.5 + 6 × 10 × 2.0 + 25 = 217 core-h.**
  - Baseline transfer: Social-Attention and MA-GA-DDPG (the transferable ones) trained at k=3, plus their own k=5 from-scratch reference, on S × 8 seeds = 32 runs ≈ 48 core-h (must, closes the Table 2 gap).
- **C2 (should).** Total ∈ {3,4,5}, all controlled (S × 5 seeds, eval-only on T3/Tmix checkpoints). Total ∈ {6,8} with extra background requires C3's set encoder.
- **C3 N_max ablation (should).** `--n-max` ∈ {5, 8, 12} × `--master-encoder` ∈ {mlp, set} on S × 5 seeds = 30 runs ≈ 45 core-h. Report SR vs N, Master wall clock and uplink bytes vs N. scalability-suite's multi-master tree (`run_dynamic_hierarchy.py` **[verified]**) may serve as the >N_max path; label it as a separate architecture.
- **Commands:**
```bash
python scripts/run_job.py --exp-id WPT --method maps --arm T${K}_V${VIS} --layout $L --seed $S -- --n-controlled $K --n-total 5 --bg-visible $VIS $MAPS_STAR_ARGS
python scripts/eval_job.py --run-dir results/WPT/maps-T3_V0/$L/seed_$S --split id_test --override "--n-controlled {1,2,3,4,5} --n-total 5" --out-subdir eval_k
```
- **Analysis.**
  - GLMM `success ~ train_arm * eval_k + visibility + (1|seed) + (1|scenario)`
  - transfer gap (T3 evaluated at k=5 minus T5 at k=5), with a hierarchical-bootstrap CI and TOST at ±5 pt
- **Paper.**
  - **New Table 3, "Transfer matrix"**, as a heatmap with CIs, replacing old Table 2
  - the "98% recovery" sentence is deleted unless C1 supports it with a CI
  - scalability claim rewritten per §5.1

### WP-O (MUST: ID + LOTO; SHOULD: LORO, timing; NICE: cross-layout): OOD held-out templates (I6; R1, R2)
- **Hypothesis.** The generalization gap (ID-test SR − OOD SR) is modest for MAPS\* and not larger than for A4 or A1.
- **ID.** All WP-M/B runs already train on `id_train` and evaluate on `id_test`; also log `id_train` eval for the seen-vs-held-out gap. Cost is zero extra.
- **LOTO.** 4 folds × {A0, A1, A4} × {S, D} × 5 seeds = 120 runs ≈ **210 core-h**. Add A6 if G1 says the coach is competitive (+70).
- **LORO (should).** 4 rotations × {A0, A4} × {S, R} × 3 seeds = 48 runs ≈ 84 core-h. This tests rotation invariance and the global frame.
- **Timing shift (should).** Eval-only on ID checkpoints with `timing_ood` manifests: ~10 core-h.
- **Cross-layout (nice).** Train on S+D, evaluate zero-shot on R: {A0, A4} × 5 seeds = 10 runs ≈ 20 core-h.
- **Command:**
```bash
python scripts/run_job.py --exp-id WPO --method maps_ctrl --arm A0 --layout $L --seed $S --train-split loto_fold$K --eval-split loto_fold${K}_test -- $MAPS_STAR_ARGS
```
- **Paper.** **Table 4, "Generalization"**: split × arm, SR [CI], gap [CI]. Publish the split lists in the appendix.

### WP-S (MUST; runs continuously, final pass after all must WPs): statistics re-analysis (I2, I3, I15, I20, I21)
`analysis/stats.py` (TODO) reads `results/**/episodes.parquet` and outputs `analysis/out/<table>.{csv,tex}`:
1. **Seed-level.** Per seed, rates over the full manifest. Then mean ± 95% CI across seeds: a t-interval if n ≥ 8, otherwise a percentile bootstrap. Also IQM and performance profiles via `rliable`.
2. **Hierarchical bootstrap.** Resample seeds → scenarios within seed → reps; 10,000 replicates; used for all differences.
3. **Mixed-effects logistic.** `success ~ method + (1|seed) + (1|scenario_id)`. Use `statsmodels BinomialBayesMixedGLM`, and as a check either R `lme4::glmer` via `Rscript analysis/glmm.R` (optional) or GEE with seed clusters. Report odds ratios and risk differences with CIs.
4. **Multiplicity.** Holm within each table family (T1, T2, T3, T4, WP-F); BH-FDR for the robustness and taxonomy grids.
5. **Travel time.**
   - censored mean (failure = 50) with a bootstrap CI
   - the jointly-solved subset: (scenario_id, rep) solved by *all* compared methods for that seed index
   - Kaplan-Meier time-to-all-arrived, with a log-rank test stratified by seed (`lifelines`)
   - Hodges-Lehmann shift
6. **Timeouts** get their own column; SR + Coll + Timeout = 100. Check whether the old "SR + Coll = 100 everywhere" pattern persists. If it does, verify that the timeout is reachable (I20).
7. **Learning curves** for S/D/R: mean ± 95% CI over seeds, from `train_episodes.parquet` (I21).
8. Every caption lists n_seeds, n_episodes per seed, the split and the protocol version.
- **Cost:** CPU minutes. **Accept:** every paper table is regenerated by `make tables` (TODO Makefile target) from committed `episodes.parquet` alone.

### WP-R (SHOULD): robustness (I10; R1, R3)
- **Hypothesis H2.** SR degrades gradually and z-hold under loss keeps most of the performance; MAPS\* is no worse than A1/A4/A6.
- **Eval-only grids** on 8-seed checkpoints of A0, A1, A4, A6, on S and D (R optional):

| Family | Grid | Hook (TODO in env/obs wrapper) |
|---|---|---|
| obs noise | σ_pos {0, 0.5, 1, 2, 4} m × σ_vel {0, 0.25, 0.5, 1, 2} m/s (diagonal: 5 points) | Gaussian added to Master and worker obs |
| occlusion | p ∈ {0, 0.1, 0.2, 0.4} | zero the Master slot |
| latency / stale z | Δ ∈ {0, 1, 2, 3, 5} steps | FIFO on z |
| packet loss iid | p ∈ {0, 0.1, 0.25, 0.5, 0.75}, fill ∈ {hold, zero} | Bernoulli on z |
| packet loss bursty | Gilbert-Elliott, mean burst 3, loss ∈ {0.1, 0.25, 0.5} | |
| hetero dynamics | ε ∈ {0, 0.1, 0.2, 0.3} on accel/decel/target speed; length {4.5, 6, 10} m | `CustomControlledVehicle` |
| background behaviour | const → IDM with random aggressiveness | `--bg-policy idm` |

- **Size.** About 33 grid points × 4 arms × 2 layouts × 8 seeds ≈ 2,100 eval jobs × ~0.1 core-h ≈ **210 core-h**. Halve this by using 5 seeds for A6.
- **Robust-training arm.** MAPS\* with domain randomization at mid severity, S, D × 8 seeds = 16 runs ≈ 28 core-h.
- **Command:**
```bash
python scripts/eval_job.py --run-dir results/WPM/maps_ctrl-A0/$L/seed_$S --split id_test --perturb "z_loss_p=0.25,z_loss_fill=hold" --out-subdir eval_rob/zloss_0.25_hold
```
- **Analysis.** SR vs severity curves with bootstrap bands, AURC per arm, AURC differences with Holm (or BH) across families.
- **Paper.** **Fig. "Robustness"**, a 2 × 3 panel grid, plus a limitations paragraph tied to it.

### WP-X (SHOULD): failure taxonomy + z probe; replaces Fig 4 (I16, I18; R3)
- **Data.** Rerun eval with `--trace` on A0 (and A1, A4) for D and R × 8 seeds, ~15 core-h.
- **Taxonomy.** `analysis/taxonomy.py` (TODO) labels each failed episode with:
  - the turn pair (L/S/R × L/S/R)
  - the conflict topology (crossing, merging, rear-end, roundabout-entry)
  - the min-TTC bin before the event
  - the stage (approach, entry, inside, exit)
  - the parties (controlled–controlled vs controlled–background)
  - the type (collision vs timeout/deadlock)

  Outputs: a stacked bar per layout × arm, a collision heatmap by turn pair, and shares with bootstrap CIs. `src/diagnostics/{collision_audit,collision_step_analysis,full_collision_dataset}.py` on scalability-suite **[verified]** may be reusable.
- **Probe.** A linear/logistic probe on **post-tanh z** (and separately on pre-tanh logits) that predicts:
  - (i) "dangerous" (min gap < 5 m within the next 3 s)
  - (ii) which vehicle crosses next
  - (iii) the turn pair

  Use 5-fold CV grouped by scenario. Report AUC with a seed CI, against a control probe on the raw Master input and a shuffled-label baseline.
- **Fig 4 fix.** Old Fig 4 has PC axes of about −70…180, which is impossible for z ∈ (−1,1)^4, and only about 30 points. Replace it with a PCA of post-tanh z over all eval steps, axes labelled, n stated, plus the probe-AUC bar. State in the CHANGELOG what old Fig 4 actually plotted, if it can be found [verify in `run_proto_action_sweep.py` or the notebooks in 2389742].

### WP-H (SHOULD): hard-layout improvement (I7; R1, R3)
- **Goal.** D and R SR ≥ 70%, or at least +10 pt with the taxonomy explaining the rest.
- **Cumulative ablation** on D and R × 5 seeds, each step adding to the best so far:
  1. MAPS\* (has the intention input if WP-F chose it)
  2. + GRU (`--recurrent both`)
  3. + 2× and 4× budget: report the plateau; equal-budget baselines are rerun at 4× for the top-2 only if MAPS uses 4× in Table 1
  4. + `--actions 5level --policy-freq 2` (and 5 Hz)
  5. + curriculum (S → D; k = 1 → 5)
  6. TTC safety-shield variant, reported separately as residual risk
- **Cost.** About 6 steps × 2 layouts × 5 seeds = 60 runs; with the 4× budget ≈ **200 core-h**.
- **Paper.** A "MAPS\*-full" row in Table 1 only if the same budget and tuning rules were applied to the top-2 baselines; otherwise a separate table.

### WP-G (NICE): fidelity
| Option | Cost | Deliverable |
|---|---|---|
| SUMO via TraCI (`setSpeed` longitudinal), S and D replicas | 2–4 weeks engineering; training 3–10× slower | MAPS\*, A1, A4, A5 × 5 seeds |
| rounD / inD log-replay background (rounD ↔ roundabout) | 2–3 weeks (Lanelet2 → env, non-reactive background caveat) | MAPS\* vs A1/A4 × 5 seeds |
| CARLA | 1–2 months | do not do it |

The minimum substitute is proof-of-concept framing + WP-R + a 10 Hz control variant (part of WP-H).

### 3.x Compute summary

| Tier | WPs | core-h (approx.) |
|---|---|---|
| Must | S0 5 + F 175 + M 390 + B 135 + 400 + T 265 + O 210 + S ~5 | **≈ 1,585** |
| Should | M-d-sweep 88, B+global 70, T-C2/C3 60, O-LORO/timing 94, R 238, X 15, H 200 | ≈ 765 |
| Nice | O cross-layout 20, A7 TarMAC-lite ~50, G (engineering-bound) | ≈ 70 + G |

- The must tier at 16 cores is about **12 nights**; at 32 cores about 6 nights; at 4 cores about 47 nights.
- **Lean must** (5 seeds everywhere except Table 1, A6 on D only, LOTO on S only) costs ≈ 950 core-h, about 7 nights at 16 cores. Every cut goes in the CHANGELOG and the caption.

---

## 4. Suggested night-by-night schedule (16 cores ≈ 136 core-h/night; scale linearly)

| Night | Content | core-h | Gate |
|---|---|---|---|
| N0 (days, human + agent) | §1 checklist, N0.1–N0.13; tag `protocol-v1` | engineering | **G-pre:** all N0 rows DONE, smoke + determinism tests pass, H signed the pre-registration |
| 1 | WP-S0 (legacy reality check) + WP-F on D (first 40 runs) + pilot timing for every method (1 seed each, S) | ~130 | timing table updates `expected_hours` |
| 2 | WP-F rest (R + S confirmation) | ~115 | **G0:** choose MAPS\*, freeze (prereg v1.1) |
| 3 | WP-B tuning (all methods, S) | ~135 | freeze `configs/tuned/` |
| 4–6 | WP-M A0–A6 × 3 layouts × 8 seeds | ~390 | **G1** (below) |
| 7–9 | WP-B final runs (Table 1) | ~400 | **G2:** stats-only interim Table 1 |
| 10–11 | WP-T C1 + baseline transfer | ~265 | **G3** |
| 12–13 | WP-O LOTO (+ A6 if G1 says so) | ~210 | must tier complete → WP-S final pass |
| 14–15 | WP-R eval grids + robust-training arm | ~240 | |
| 16 | WP-X traces, taxonomy and probe; WP-M d sweep | ~105 | |
| 17–18 | WP-H cumulative ablation | ~200 | **G4** |
| 19+ | should/nice leftovers (LORO, C3, +global baselines, WP-G if chosen) | — | writing freeze |

**Decision gates.** Gates are evaluated automatically in the morning report. Acting on a gate needs the human.

| Gate | Condition | Action |
|---|---|---|
| G-pre | any N0 item open | no training jobs at all |
| G0 | the WP-F winner differs from the paper's step_min | rewrite Eq. 6; all later WPs use MAPS\* |
| **G1** | A4 (uncompressed) ≥ A0 (its CI lower bound ≥ A0 − 2 pt) on ≥ 2 layouts | **reframe**: "the compressed broadcast reaches X% of uncompressed-context performance at constant downlink/worker input". The contribution becomes cost/bandwidth, not accuracy |
| G1b | A1 (no Master) within TOST ±3 pt of A0 on all layouts | the channel adds nothing → stop the reruns; H rethinks (scenario difficulty? `zero_master` results ~60% vs ~87% on scalability-suite suggest it does matter [verify]) |
| G1c | A6 coach > A0 significantly | position MAPS as the constant-downlink special case of coach-player; add A6 to LOTO |
| G1d | A5 centralized > A0 by more than 5 pt | report the cost of decentralization honestly |
| G2 | MAPS\* no longer best in some Table 1 cell | remove "best on every metric in every layout" from the abstract, intro and conclusion |
| G3 | T3→k5 gap CI excludes 0 by more than 5 pt | restate transfer as degradation-with-a-number; Tmix becomes the recommended training regime |
| G4 | hard-layout SR < 60% after WP-H | proof-of-concept framing; the taxonomy figure goes into the main text |

---

## 5. Analysis and paper-update checklist

### 5.1 WP → paper artifact map
| Paper artifact | Replaces | Source WP | Script (TODO) |
|---|---|---|---|
| Table 1: main results (SR / Coll / Timeout / cens. TT / joint TT, CIs) | old Table 1 | WP-B, WP-S | `analysis/make_table1.py` |
| Fig: learning curves for S/D/R with CI bands | Fig 3 (ATT panel inconsistent), missing Figs 9–10 | WP-B | `analysis/plot_curves.py` |
| Fig: KM time-to-all-arrived | — | WP-S | `analysis/plot_km.py` |
| Table 2: matched controls + comm bytes | Table 3a, "seven baselines" framing | WP-M | `analysis/make_table_matched.py` |
| Fig: channel interventions (zero/random/shuffled/stale) | Table 3a | WP-M | |
| Fig: d sweep | missing App. G | WP-M A8 | |
| Table: objective × intention + fairness plot | Table 3b | WP-F | |
| Table 3: transfer matrix (heatmap) + N_max | old Table 2 | WP-T | |
| Table 4: generalization (ID / LOTO / LORO) | — | WP-O | |
| Fig: robustness curves + AURC | — | WP-R | |
| Fig: failure taxonomy + probe AUC + corrected z-PCA | Fig 4 | WP-X | |
| App: scenario specs + split lists + counts | missing App. A | N0.5 | `scripts/make_splits.py` |
| App: obs spec table, baseline details, tuning | missing App. B, Table 4 | WP-B | |
| App: Algorithm 1 (actual training loop of `resubmission`) | missing App. C | N0.2 | |
| App: training collisions per method × layout | missing App. E | WP-B | |
| App: statistical protocol | missing App. H | WP-S | |
| App: reproducibility map (table → script → config → seeds → commit SHA → manifest hash) | — | all | `analysis/repro_map.py` |

### 5.2 Writing changes
- [ ] **Novelty paragraph and comparison table.** Columns: coordinator, message content, message size vs N, learned?, broadcast vs per-agent, execution.
  - AIM (Dresner & Stone): rule-based reservations
  - CommNet / TarMAC: peer-to-peer V2V
  - FeUdal: single-agent temporal hierarchy
  - **COPA**: per-agent coach messages, the closest work, backed by A6
  - also options/HIRO, MAPPO, QMIX
- [ ] **Narrowed contribution statement**, per the review analysis §5.1.
- [ ] **Claim tiers.** Label each claim as one of:
  - *Guarantee*: downlink size, worker input dim and worker params are constant in N
  - *Observation*: measured, with a CI
  - *Hypothesis*: z encodes priority (probe-supported)
- [ ] **Scalability qualification.** "Uplink and Master input scale with N and are capped at N_max=5; only the downlink and worker input are constant". Add the C3 results.
- [ ] **"Explicitly not CTDE"** becomes "centralized training; the Master persists at execution as an RSU". "No privileged information" is qualified as applying at execution.
- [ ] **Remove the absolutes** ("best on every metric in every layout", "98%") unless G2/G3 support them.
- [ ] **Evaluation section.** Define the splits, the manifest, the seeds, the episodes per table and the statistics. Delete the pooled Fisher tests.
- [ ] **Inconsistencies to fix:**
  - Fig 3 ATT panel levels match the *double* layout's Table 1 ATTs
  - Fig 4 PCA scale is impossible for tanh outputs
  - COMA = IPPO duplicate roundabout row (39±4 / 61±4 / 16.1±4.9)
  - SR + Coll = 100 in every cell (add a Timeout column)
  - zero-variance cells (MAPS roundabout ATT 9.3±0.0)
  - the frame (global vs "ego-centric", I22)
  - A_M = R^d → (−1,1)^d with a stated Gaussian+tanh or deterministic parameterization (I19)
  - Δv = ±5 m/s bounds, speed limits and the low-level controller stated
  - initial speed 20 vs code 10 [verify]
  - per-step reward −5 vs code ±5 [verify]
  - "seven baselines in four paradigms" (lists five)
  - Fig 1 shows 4 Workers and an uplink arrow inconsistent with the text
  - ATT notation clashes with W_active
  - "descending proximity"
  - "train until convergence" vs the fixed budget
  - the "1,800 episodes" contradictions
  - Table 3: give its layout, seeds and variance, and remove the "single-phase setup" incomparability
  - Table 2: add std, seed count and baseline references
- [ ] **The appendix is actually included in the submitted PDF.** Check the page count before upload.
- [ ] **Limitations:** idealized perception, 1 Hz binary longitudinal control, no lateral decisions, synthetic scenarios, N_max. Each item links to WP-R/WP-H results.
- [ ] **Code release:** commit SHA, `requirements-resub.lock.txt`, `results/**/episodes.parquet`, and `make tables` reproduces every table.

### 5.3 Rebuttal-prep FAQ (fill the numbers from the reports)
| Q (reviewer) | Answer skeleton | Evidence |
|---|---|---|
| Is the gain due to the proto-plan, or to the algorithm, network or information? (R2, R3) | Same trainer, budget, worker and information set; only the channel differs. A0 vs A1/A3/A4/A6 = … [CI], Holm-adjusted | Table 2 |
| Statistics: pooled Fisher, seeds, multiplicity? (R2, R3) | Unit = seed, n = 8–10; hierarchical bootstrap; GLMM with seed and scenario effects; Holm | App. H, all captions |
| Travel time only on successes? (R2, R3) | Censored TT, joint-solved TT, KM, log-rank | Table 1, KM fig |
| How many episodes per seed, and how were scenarios assigned? (R2) | Every config × 5 reps, fixed env seeds, manifest published | App. A |
| Is 3→5 transfer confounded by background? Does the Master see background or padding? (R1, R2, R3) | Exact tensor spec; total fixed, V+/V−; gap = … [CI] | Table 3, `master_obs_spec` |
| What happens with more than 5 vehicles? Is it hard-capped? (R1, R2) | The slot MLP is capped at N_max; the set encoder results are …; the downlink stays constant, the uplink is O(N) | C3, §5.2 qualification |
| Train and test drawn from the same scenarios? (R1, R2) | ID split with no config overlap; LOTO/LORO gaps = … | Table 4 |
| Low hard-layout success? (R1, R3) | Taxonomy: X% of failures are …; WP-H raises SR to … | WP-X, WP-H |
| Is the maximin really maximin? (R3) | Eq. 6 now states the implemented return-level min / soft-min; comparison included | WP-F table |
| Turning intention missing (non-Markov)? (R3) | Intention input arm + GRU arm | WP-F, WP-H |
| Robustness to noise, latency, packet loss? (R1, R3) | Curves + AURC; z-hold under loss | Robustness fig |
| Realism and SUMO? (R1) | Proof-of-concept framing; heterogeneous dynamics + IDM background; [SUMO/rounD if WP-G was done] | WP-R, WP-G |
| Novelty vs AIM, CommNet, TarMAC, FeUdal, COPA? (R1, R3) | Comparison table; COPA-style A6 run | Related work, Table 2 |
| Code does not match the paper (R2) | Results regenerated at commit `<sha>` under protocol v1; legacy discrepancy documented | `legacy_vs_v1.md`, repro map |
| Baseline hyperparameters and tuning? (R2) | Equal 20-trial search per method; tables in the appendix | App. B |
| Fig 4 meaning? (R3) | Replaced: post-tanh z PCA + probe AUC vs control probes | WP-X |

---

## 6. Guardrails for the autonomous agent

1. **Branches.** Work only on `resubmission`. Never commit to or push `main`, `aaai_submission` or any `origin/*` branch other than `resubmission`. Never force-push. Never rebase or rewrite history; history rewriting for secrets is human-only (§1.1). Push only if the human has enabled it for this branch.
2. **Secrets.** Never open, print, copy, move or delete `logger/token.json` or any credential file, and never read them on other branches. Never put tokens in configs, logs or reports. Neptune stays off (`--logger none`) unless a human sets the env var. If preflight finds a secret in the tree, stop.
3. **Commits.** Commit metadata only: queue, reports, `config.yaml`, `git_sha.txt`, `env.txt`, `eval.csv`, `episodes.parquet` (≤ 5 MB each; otherwise keep it in `results_store/` and record its sha256), and `DONE`. Never commit checkpoints, traces, videos or `.DS_Store`. Use one commit per morning, with the message `nightly <date>: <n> jobs done, <m> failed`.
4. **Code changes during nights.** The nightly loop runs code; it does not change method code. A bug fix that affects results needs:
   - its own commit with a CHANGELOG entry (`docs/CHANGELOG_DEVIATIONS.md`: date, what, why, affected run dirs, and whether reruns are needed)
   - invalidation, by moving affected run dirs to `results/_invalidated/<date>/`, never deleting them
   - human acknowledgement in the next morning report, before dependents run
5. **Protocol freeze.** After tag `protocol-v1`, the following are immutable without a dated amendment in `docs/PREREGISTRATION.md` that the human signs (in chat or by commit):
   - the eval manifests, metrics and seeds
   - the checkpoint-selection rule
   - the budget
   - the statistical tests

   Never change the protocol after seeing results in order to improve them. Never select seeds, checkpoints or scenarios post hoc. Failed seeds are rerun, never dropped; if a seed cannot complete, report it as missing.
6. **Stop and report** (no further launches) when:
   - preflight fails
   - more than 25% of jobs fail in a night
   - the same traceback appears 3×
   - a determinism test fails
   - config drift is detected on a DONE dir
   - disk is below 10 GB
   - a gate (G1–G4) fires

   Gates are reported, not acted on: the human decides reframes.
7. **Honesty in reports.**
   - Report CIs and n.
   - Never round toward a target.
   - Label pilot or partial-seed results "PARTIAL".
   - Never copy old paper numbers into new tables.
8. **Resource hygiene.**
   - `OMP_NUM_THREADS=1` per job, total jobs ≤ NCORES
   - honour the night window
   - leave 2 cores free
   - don't run eval and train on the same run dir concurrently
9. **No external side effects.** No uploads, emails, issue or PR comments, or package publishing. Downloads only from PyPI (the pinned requirements); anything else (rounD/inD datasets, SUMO) needs human approval.
10. **Deviation log.** Every departure from this runbook goes in `docs/CHANGELOG_DEVIATIONS.md`, with the morning report linking to it. Departures include a cut seed count, a skipped arm, a changed pin or a changed budget.
