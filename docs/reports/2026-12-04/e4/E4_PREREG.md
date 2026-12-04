# E4 pre-registration: equal-budget tuning (stage T) and final comparison (stage F) on SCH-egof

Written 2026-12-04 ~02:30, before any E4 job ran. Script: `scripts/nightly/e4_tune.py`; it runs exactly what this document describes. Answers reviewer request R-8 (equal tuning protocol, R2 Q2) and is the precondition for any "MAPS vs baselines" claim (`docs/knowledge/REVIEWER_ALIGNMENT.md`, E4 row; plan `docs/EXPERIMENT_PLAN_Z_COORDINATION.md` §6 "equal tuning budget per method").

## 0. How the scenario was chosen

- **SCH-egof** (layout SCH, `--own-obs egof` on every arm, `--master-canon` on MAPS arms) is the only scenario on which the Master's z is used (P9 exploratory, P10 confirmed on eval_all, probe confirmed on both splits).
- It was **selected post hoc**: SCH failed gate G3 in P9 (priv − VDN +0.111 < 0.15) and was run anyway as an explicitly exploratory layout. The pre-gated scenario search (E6) ended at its stop rule.
- **Every E4 result carries this label:** "on a scenario selected after its gate failed". No E4 result is presented as evidence on a pre-gated scenario.

## 1. Stage T (tonight, 2026-12-04): equal-budget random search

**Budget, identical for every method:** 8 configs × 2 seeds (200, 201) = 16 training runs per method, 3600 episodes each, train on `tune_train`, evaluate on `eval_val` (the SCH eval_val manifest, as in P9/E23) only. `eval_val` is the selection split; **`eval_id`, `eval_all`, lobo/loto/loro are not touched in stage T.**

### Methods (8) and their base flags

Base flags are exactly the P10 / E23 ones (`scripts/nightly/pipeline7.py` `SCREEN_ARMS` under `P7_VARIANT=egof`, `scripts/nightly/e23_screen.py`). The tuned hyper-parameters below replace the corresponding values in these strings; all other flags are kept.

| method | base flags (P10 default = config 0) | search space |
|---|---|---|
| vdn | `--method vdn --lr 0.001 --eps-decay-episodes 450 --own-obs egof` | common |
| vdn_full | `--method vdn_full --lr 0.001 --eps-decay-episodes 450 --own-obs egof` | common |
| vdn_priv | `--method vdn --lr 0.001 --eps-decay-episodes 450 --sense-radius inf --own-obs egof` | common |
| tarmac | `--method tarmac --lr 0.001 --eps-decay-episodes 450 --own-obs egof` | common + comm |
| commnet | `--method commnet --lr 0.001 --eps-decay-episodes 450 --own-obs egof` | common + comm |
| M2_plain (maps_q) | `--method maps_q --mixer vdn --lr 0.001 --eps-decay-episodes 450 --z-noise 0.1 --master-lr 0.0001 --own-obs egof --master-canon` | common + MAPS |
| C_zero_z (maps_q, z = 0 control) | M2_plain + `--z-override zero` | common (Master-only params removed: they have no effect when z ≡ 0) |
| E3_copa_k4 (COPA-style coach) | M2_plain + `--master-arch attn --per-agent-z --z-period 4` | common + MAPS |

**E3 coach decision (made before launch):** included as the 8th method. Estimated stage T load is 128 jobs ≈ 4.5–5 h on 7 slots (P9/E23 tune jobs took ~14–15 min each at 8 parallel), which fits before the 08:30 deadline. Jobs are ordered config-major (config 0 of every method first, then config 1, …), so if the deadline bites, every method loses the same configs.

Hidden size and target update are not in the P10 strings; their P10 values are the trainer defaults for these methods (`--hidden 128,128`, `--target-update-episodes 50`) and are written explicitly in every E4 config.

### Search space

| dimension | values | applies to |
|---|---|---|
| `--lr` | 3e-4, 1e-3, 3e-3 | all |
| `--eps-decay-episodes` | 300, 450, 900 | all |
| `--hidden` | 64,64 / 128,128 / 256,256 | all |
| `--target-update-episodes` | 25, 50, 100 | all |
| `--master-lr` | 3e-5, 1e-4, 3e-4 | MAPS (M2_plain, E3_copa_k4) |
| `--z-noise` | 0.0, 0.1, 0.2 | MAPS (M2_plain, E3_copa_k4) |
| `--msg-dim` | 2, 4, 8 | comm (tarmac, commnet) |
| `--comm-rounds` | 1, 2 | comm (tarmac, commnet) |

- `--msg-dim` and `--comm-rounds` are the only existing communication flags of `train_baseline.py` for TarMAC/CommNet; no other method-specific flag is tuned.
- **Disclosure:** MAPS and the comm methods have 2 extra dimensions in their space (MAPS: 4 + 2; comm: 4 + 2; others: 4). **The trial count is the same for every method (8 configs × 2 seeds).**

### Sampling

- **Config 0** of every method is its P10 default (lr 1e-3, eps 450, hidden 128,128, target 50; MAPS master-lr 1e-4, z-noise 0.1; comm msg-dim 4, comm-rounds 1). The default is therefore always in the pool.
- **Configs 1–7:** common dimensions drawn with `numpy.random.default_rng(20261204)`: 7 distinct grid points of the common 4-D grid (81 points), none equal to the default common point. The **same 7 common points are used for every method** (common random numbers across methods).
- Extra dimensions (MAPS / comm) are drawn per config, uniformly with replacement, from `default_rng([20261204, 1])` (MAPS) and `default_rng([20261204, 2])` (comm). M2_plain and E3_copa_k4 therefore get identical configs; tarmac and commnet get identical configs.
- The resulting table of configs is printed by `e4_tune.py --dry-run` and written to `results/E4/T/configs.json` before training starts.

### Selection rule

- **Score:** mean eval_val SR (trained z / own policy, `eval_val_trained/eval.csv`) over the 2 seeds.
- **Best config per method** = highest score among configs with both seeds completed; ties → the lower config index.
- A config with a failed or deadline-skipped seed is not eligible. If a method has no eligible config, stage F uses its config 0 (P10 default), disclosed.
- Output: `results/E4/T/selection.json` and `docs/reports/2026-12-04/e4/REPORT_E4_T.md` (method × config: params, per-seed SR, mean, selected).
- Stage T makes **no inferential claim**; its numbers are selection data only.

### Deadline handling

Jobs not started by **2026-12-04 08:30** are skipped and listed in the report (`skip (deadline)` lines of `results/E4/pipeline.log`). At most 7 training/eval processes run at once on the machine (the pipeline5 slot gate counts other sessions' processes too).

## 2. Stage F (next night, NOT run tonight): final comparison

- **Arms:** best stage-T config per method (8 methods above), **10 seeds (300–309)**, train `id_train`, evaluate `eval_id` (held-out config × rotation cells) and `eval_all`, both primary as in P10.
- **Plus a variance-matched frozen random Master control `C_randproj_vm`:** E1 showed that the current C_randproj z is close to constant (per-dimension variance 0.004 vs 0.58 for M2_plain), so P10's H3 was closer to "learned z vs a constant". C_randproj_vm = the frozen random projection rescaled so that each z dimension has the same std as M2_plain's z (scale estimated on training states from the selected M2_plain config). Same tuned config as M2_plain. **Needs code; not implemented tonight.**
- **Plus the E5 rule baselines** (AIM/FCFS reservation manager, fixed-time light), eval-only, if E5 has landed.
- **Confirmatory family for stage F (pre-registered now):**

| id | contrast | prediction |
|---|---|---|
| F-H1 | M2_plain − C_zero_z | > 0 |
| F-H2 | M2_plain − C_randproj_vm | > 0 |
| F-H3 | M2_plain − vdn | not predicted (P10 S1 ≈ 0); two-sided |

  Hierarchical bootstrap as in `scripts/analysis/compare.py` (seeds per arm resampled, scenarios shared, B = 10 000, two-sided p), Holm within each split (eval_id, eval_all), α = 0.05; "confirmed" requires the predicted sign and Holm p < 0.05. Every other pairwise contrast (vs tarmac, commnet, vdn_priv, vdn_full, E3_copa_k4, rules) is descriptive with 95% CIs.
- Stage F's own run plan and deadline are fixed in an addendum before it runs; the arms, seeds, splits and family above do not change after stage T results are seen.

## 3. What is not done

- No re-runs of stage T configs, no additional configs or seeds after the results are seen.
- No use of eval_id / eval_all / LOTO in any selection.

## 4. Addendum (2026-12-04 06:35, written before stage F runs and before stage T is read out)
**What is added to stage F:** a third evaluation split, `eval_jit`. It is built as in E1-h: SCH eval_all cells × 3 h × 3 arrival-jitter draws (±5 m, `jitter_seed` = 70M + row), giving 648 episodes per seed.

**The confirmatory family grows** from 3 contrasts to the same 3 contrasts on each of the three splits. Holm is applied within each split, as before.

**Why it is added:** E1-hj (`docs/reports/2026-12-04/e1h/REPORT_E1HJ.md`) found that on jittered episodes the P10 MAPS advantage over z = 0 shrinks from +0.061 to +0.006. On those episodes, arms that don't receive other cars' state did not change. A final comparison that leaves this split out would overstate any eval_all gain.

**Two constraints on the new split:**
- **It is not used for selection.** Stage T still selects on eval_val only.
- **It does not demote the existing splits.** eval_id and eval_all stay primary, and eval_jit is a third primary split.
