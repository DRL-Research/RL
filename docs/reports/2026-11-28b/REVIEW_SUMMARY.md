# Review summary: instability fix, harder benchmark, baselines (2026-11-28)

Branch `stab-baselines` (worktree `RL-sb`). Nothing pushed or merged.

- **Rules fixed before the results:** `PIPELINE2_PREREG.md`.
- **Auto tables:**
  - `REPORT.md`
  - `F_eval_id_trained_stats.md`, `F_eval_all_trained_stats.md` (paired hierarchical bootstrap + Holm)
- **Raw results:** `results/P2/` (gitignored).

## TL;DR

1. **The instability was mainly a bug, which is now fixed.** The Worker policy gradient used the log-probability of the *first* action in the buffer for every transition. With the fix and reward scaling, MAPS no longer collapses. On the harder pool it goes from **0.04 to 0.42** success (Holm p < 0.001, 8 seeds).
2. **The original benchmark S is degenerate.** A constant "always go" policy solves all 72 S configs (SR 1.0), so S cannot rank methods. I built **SC**: 72 configs where every constant policy fails and a per-config yield plan succeeds. All comparisons below use SC.
3. **On SC, MAPS loses to standard baselines.** After equal tuning, on held-out configs:
   - VDN 0.86, QMIX 0.85, IDM 0.72, MAPPO 0.63, IPPO 0.58
   - **MAPS 0.42**
   - uncompressed-message 0.26, centralised PPO 0.19

   QMIX and VDN beat MAPS significantly after Holm correction. MAPPO and IDM beat it significantly on `eval_all` (Holm p ≤ 0.005); on `eval_id` they reach p ≈ 0.03 before correction and p = 0.16 after.
4. **On SC, the z channel is not shown to matter.** MAPS trained with z = 0 scores 0.37, against 0.42 for MAPS with z (Δ +0.06, 95% CI [−0.10, +0.19]). The ~0.45-point effect of z on S does not carry over to a pool that actually needs coordination.

Taken together, the paper's central claims (MAPS beats alternatives, and the proto-plan is what helps) are **not supported** on a non-degenerate benchmark at present. See "What this means" below.

## 1. Instability: diagnosis and fix

Commit `430f3e8`, flags in `train_single_master.py`. Every flag defaults to the legacy behaviour, which reproduces last night's runs bit for bit.

**Diagnosis:**
- **Root cause.** In `train_agents_with_bootstrap`, the actions reach `evaluate_actions` as (T, 1) floats. The log-prob broadcasts to a T×T matrix, and row 0 is taken. Every advantage therefore multiplied log π(a₀ | sⱼ). Workers never really learned: p(go) stayed at about 0.5. With argmax actions that is a knife-edge, which explains the bimodal seeds, and late drift toward "yield" explains the 3600-episode collapse.
- **Also found:**
  - The "PPO" was one full-batch vanilla PG step: the clip range and epochs were never used.
  - Value-head gradients (norm ~2000–5000) swamped the global 0.5 grad-clip, scaling policy gradients by ~1e-4.
  - The Master's std barely moved.

**Fixes available:**

| flag | effect |
|---|---|
| `--fix-worker-logprob` | each transition uses its own action's log-prob |
| `--reward-scale 0.01` | rescales rewards so the value gradient no longer swamps the clip |
| real clipped PPO | `--n-epochs/--batch-size/--target-kl` |
| `--lr-schedule linear` | linear learning-rate anneal |
| `--ema` | EMA of the weights |
| `--save-at` | intermediate checkpoints |
| `--diag-log` | per-update diagnostics |

**Stage S1 confirmation on SC** (validation split, 8 seeds, 3600 episodes):

| config | val SR @1800 (best weights) | val SR @3600 (best weights) |
|---|---:|---:|
| legacy (MAPS\* from last night) | 0.10 | 0.18 |
| **real PPO + reward scale 0.01 (selected)** | 0.36 | **0.42** |
| fix-logprob + reward scale 0.01 | 0.26 | 0.41 |
| fix-logprob + linear lr | 0.01 | 0.24 |
| fix-logprob only | 0.14 | 0.22 |
| fix-logprob + linear lr + reward scale | 0.15 | 0.20 |
| fix-logprob + Workers sample actions | 0.00 | 0.00 |

- The rule picked real PPO + reward scale, raw weights, 3600 episodes. EMA gave no benefit.
- Sampling Worker actions in training fails outright on SC: it drives p(go) toward 1.
- **On S** (4-seed screen): every fixed variant gets SR ≈ 1.0 at both budgets, against 0.07 for legacy at 3600. That only shows the fix learns "go"; S cannot show anything more.

**The fix works, but it is not sufficient.** Even fixed, MAPS seeds range 0.06–0.56 on held-out SC configs (std 0.18), and 3 of 8 seeds are below 0.5.

## 2. The benchmark problem and SC

**S is degenerate.** On S `eval_all`:
- always-go SR 1.000
- IDM 0.917
- always-yield 0.000

Every learned method reaches ≈ 1.0 there too, so the submission's headline table cannot discriminate methods.

**SC** (`scripts/build_conflict_pool.py`, commit `9e94d86`):
- **Size:** 18 templates × 4 rotations, 3 controlled + 2 background cars, 10 turn combos. 16 of 18 templates have a controlled-vs-controlled conflict.
- **Filters, per rotation:**
  - always-go crashes
  - always-yield fails
  - 13–43% of 216 open-loop delay plans succeed
  - the best plan is collision-free

**Reference policies on SC:**

| policy | eval_all | eval_id |
|---|---:|---:|
| always-go | 0.00 | 0.00 |
| always-yield | 0.00 | 0.00 |
| random | 0.34 | 0.37 |
| IDM | 0.69 | 0.72 |
| oracle best plan | 1.00 | 1.00 |

**Caveats:**
- Best plans are short: one car yields for one step in 16 of 18 templates. SC tests *who yields*, not long negotiation.
- Rotations 1 and 3 behave differently from 0 and 2, an env asymmetry, so the filters are applied per rotation.

**Splits:**
- `id`: 54 train / 18 test.
- Selection used a validation split (36 / 18) carved from `id_train`, so `eval_id` was touched only in the final stage.

## 3. Baselines and the final comparison

Baselines are in commit `4591024`: `src/baseline/`, `scripts/training/train_baseline.py`. They share the env, observations, team reward (return_min), reward scale, episode budget and eval harness with MAPS.

**Equal tuning (stage T):** a 6-point grid per method, plus 4 headways for IDM, 2 seeds, 3600 episodes, selected on validation SR. Tuned settings:

| method | tuned setting |
|---|---|
| MAPS | lr 1e-4, ent 0.01 |
| central PPO | lr 1e-3, ent 0.01 |
| MAPPO | lr 1e-3, ent 0.01 |
| IPPO | lr 1e-3, ent 0.05 |
| uncompressed | lr 1e-3, ent 0.01 |
| QMIX | lr 1e-4, ε-decay 900 |
| VDN | lr 1e-3, ε-decay 450 |
| IDM | headway 1.5 |

MAPS additionally had the S1 stability-flag selection: 56 extra runs. The tuning asymmetry favours MAPS.

**Final (stage F):** train on `id_train`, seeds 0–7. The plan was 16 seeds; it was stopped at 8 at your request.

| method | held-out SR (eval_id) [95% CI] | seeds < 0.5 | all-72 SR (eval_all) | Δ vs MAPS, eval_id (Holm p) |
|---|---|---:|---:|---|
| VDN | **0.861** [0.81, 0.92] | 0/8 | 0.851 | +0.44 (0.001) |
| QMIX | 0.854 [0.79, 0.91] | 0/8 | 0.833 | +0.43 (0.001) |
| IDM (deterministic) | 0.722 | – | 0.694 | +0.30 (0.16; eval_all p 0.001) |
| MAPPO | 0.625 [0.56, 0.70] | 0/8 | 0.620 | +0.20 (0.16; eval_all p 0.005) |
| IPPO | 0.583 [0.38, 0.75] | 2/8 | 0.552 | +0.16 (0.43) |
| **MAPS (fixed)** | 0.424 [0.30, 0.52] | 3/8 | 0.415 | – |
| MAPS, z = 0 in training and eval | 0.368 [0.28, 0.46] | 5/8 | 0.384 | −0.06 (0.64) |
| uncompressed messages | 0.257 [0.14, 0.38] | 7/8 | 0.345 | −0.17 (0.37) |
| centralised PPO | 0.194 [0.11, 0.28] | 8/8 | 0.399 | −0.23 (0.12) |
| MAPS legacy (last night's MAPS\*, 1800 episodes) | 0.035 [0.01, 0.08] | 8/8 | 0.040 | −0.39 (0.001) |

**Notes:**
- MAPS failures are mostly controlled-vs-controlled crashes: 64 of 144 held-out episodes are cc crashes and 19 are cb crashes. Timeouts are 0. When MAPS succeeds, it takes 9.3 steps against 8.6 for QMIX.
- No method is equivalent to MAPS within ±0.05 under TOST.
- **Seed count.** With n = 8 the big gaps are already significant. Two are not:
  - **MAPS vs z = 0** (Δ 0.06, seed SD ≈ 0.16) would need on the order of 100 seeds per arm. More seeds would not change the practical conclusion, so I did not add any.
  - **MAPS vs MAPPO and IDM on eval_id** sits at Holm p ≈ 0.16. If that comparison matters for the paper, adding seeds (about 8 more per arm) is the cheapest way to settle it.

## 4. What this means for the paper (my reading, for you to judge)

- **What holds up:**
  - The stability bug and its fix (a genuine correctness issue; must be fixed in the released code).
  - The evaluation infrastructure.
  - The finding that S is degenerate. That is an important and honest point to make, and the submission's main table on S does not support method claims.
- **What does not hold up on SC:**
  - "MAPS outperforms MARL baselines": value-decomposition methods and MAPPO are clearly better.
  - "The proto-plan z is what enables coordination": no detectable effect of z on SC.
- **Possible directions:**
  - **(a)** Reposition MAPS as an interpretable, communication-light hierarchy and report honestly that QMIX/VDN win on SC. This is a weak paper.
  - **(b)** Investigate *why* MAPS is weak on SC before resubmitting. Candidates:
    - The Master still barely learns (std ≈ 1 throughout).
    - z is d = 4 per step at 1 Hz.
    - The Master's objective (return_min) gives it a sparse signal.

    The cheapest diagnostic is to train the Master with a value-decomposition critic, or to give Workers z plus a QMIX-style mixer.
  - **(c)** Consider whether the paper's contribution should be the benchmark/protocol finding instead.

## 5. Caveats

- PREREGISTRATION v1 is still a draft. All runs used `ALLOW_UNFROZEN`.
- The final stage was cut from 16 to 8 seeds by your instruction. Partial runs (seeds 8–9) are set aside in `results/P2/F_incomplete` and `F_extra` and excluded, so every arm has exactly seeds 0–7.
- Every method's selection used only 2 tuning seeds, and the validation split is small (18 configs). Tuned settings are noisy.
- IDM is a single deterministic run. Its "CI" is undefined, and the Holm p uses only the scenario resampling.
- MAPS legacy was run at its canonical 1800 episodes; every other method used 3600.
- SC templates mostly need only a one-step yield. A harder or larger pool (D/R layouts) is still untested.

## Commits on `stab-baselines`

| commit | content |
|---|---|
| `430f3e8` | stability flags |
| `4591024` | baselines + eval-override fix |
| `9e94d86` | SC pool |
| `e83655f` | val split, MAPS on SC manifests, pipeline + prereg |
| next commit | reports |
