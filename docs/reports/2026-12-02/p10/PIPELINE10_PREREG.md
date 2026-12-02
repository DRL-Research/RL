# Pipeline 10 pre-registration: held-out confirmation on SCH

Written 2026-12-02 08:30, before any P10 job ran. Script: `scripts/nightly/p10_confirm.py`; it runs exactly what this document describes.

## What is being confirmed
- **The P9 exploratory result** (SCH, eval_val, 10 seeds, `SUMMARY_P9.md`) showed that M2_plain, a MAPS-Q with canonical Master, uses its z:
  - **Probe:** Master z − zero z at test = +0.157.
  - **Ablation:** it beats the same architecture trained with z = 0 by +0.070, and a frozen random-projection Master by +0.035.
- **What P10 asks:** whether this holds on data that played no part in any selection, with fresh seeds.
- **Selection was post hoc:** SCH did not pass gate G3 (+0.111 < 0.15) in P9. Any confirmed result is reported as *confirmed on a scenario chosen after the gate failed*.

## Data
- **Training:** `id_train`, 54 SCH configs, 3600 episodes per run. It contains the 36 tune_train configs.
- **Primary eval 1: `eval_id`.** 18 configs × 5 reps = 90 episodes. These are **held-out config × rotation cells**, absent from id_train, tune_train and eval_val. Their base config and turn combo do appear in training at other rotations.
- **Primary eval 2: `eval_all`.** All 72 configs × 5 reps = 360 episodes, mostly configs seen in training, on the manifest's episode seeds.
- **No other split is touched.** That includes lobo, loto, loro and eval_val.

## Arms (flags exactly as in P9)
All arms use `--own-obs egof`. MAPS arms also use `--master-canon`. Hyper-parameters are the SC-selected ones used since P7; there is no per-method tuning on SCH (plan phase P3 was skipped, disclosed as a limitation).

| arm | role | seeds |
|---|---|---|
| M2_plain | MAPS-Q, VDN mixer, master lr 1e-4, z-noise 0.1 | 100–119 |
| C_zero_z | M2_plain with z = 0 during training and test | 100–119 |
| C_randproj | M2_plain with a frozen random Master | 100–119 |
| C_shuffled | M2_plain fed z from other episodes | 100–109 |
| vdn | own-state VDN | 100–109 |
| vdn_priv | VDN + every other car's state (own frame) | 100–109 |
| vdn_full | VDN + full global state (own frame) | 100–109 |
| tarmac | learned communication | 100–109 |

**z probes** (z replaced by zeros, or by uniform random z, at test only) run on M2_plain and C_randproj, on both evals, for every seed.

**Why 20 seeds for the family arms:** under the protocol's hierarchical bootstrap, which resamples seeds per arm and scenarios shared, the P9 value of H1 (+0.070 on 18 scenarios, 10 seeds) has CI [−0.017, +0.154]. Rough power for H1 at Δ = 0.07:

| split | 10 seeds | 20 seeds |
|---|---|---|
| eval_id | about 0.4 | about 0.45 (scenario variance dominates) |
| eval_all | about 0.6 | about 0.8 |

Both splits are therefore primary, as in plan §6.

## Hypotheses
- **Confirmatory family:** three tests, Holm-adjusted **within each split**, α = 0.05. A hypothesis is *confirmed* on a split if Δ > 0 and the Holm p < 0.05.
- **Statistics:** two-sided p from the hierarchical bootstrap in `scripts/analysis/compare.py`, B = 10 000. For probes, seeds and scenarios are resampled jointly for both conditions, because the model is the same.

| id | contrast | P9 value (val) | prediction |
|---|---|---|---|
| **H1** | M2_plain − C_zero_z | +0.070 | > 0 |
| **H2** | M2_plain: Master z − zero z (probe) | +0.157 | > 0 |
| **H3** | M2_plain − C_randproj | +0.035 | > 0 (weakest; may fail) |

**Secondary, descriptive, predictions stated:**

| id | contrast | prediction |
|---|---|---|
| S1 | M2_plain − VDN | about 0; non-inferiority at margin 0.03 (CI lower > −0.03) is reported, **superiority is not predicted** |
| S2 | M2_plain − C_shuffled | > 0, small |
| S3 | M2_plain − vdn_priv | < 0 |
| S4 | M2_plain − vdn_full | ≤ 0 |
| S5 | M2_plain − TarMAC | ≤ 0 |
| S6 | vdn_priv − VDN | > 0, about +0.06 (the usable value of the global state on SCH) |
| S7 | C_randproj probe | about 0 (a frozen Master's z should carry no learned use) |

## What each outcome lets the paper say
- **H1 and H2 confirmed on at least one primary split:** "The Master's learned z is used by the Workers and improves coordination over the same architecture without it." This is claimed for SCH only, a scenario selected post hoc.
  - If H3 also holds: "…and over a random projection of the same state, so the learning matters, not just access to the state."
- **H2 confirmed, H1 not:** "z is used at test time, but training with it does not beat training without it." That is a mechanism result, not a performance claim.
- **Neither confirmed:** P9 was a selection effect. The paper reports the null.
- **Under any outcome,** S1, S3, S4 and S5 are reported as measured. No claim that MAPS beats VDN, TarMAC or full-state baselines is made unless S1 shows superiority with a CI above 0. That is not predicted.

## Run plan
- **Size:** 110 training jobs plus 160 probe evals, about 5–5.5 h on 8 cores; one night.
- **Deadline:** jobs not started by the deadline are skipped and listed in the report. A hypothesis with fewer than 15 seeds on a family arm is reported but not marked confirmed.
- **Outputs:** `results/P10/analysis.json` and `docs/reports/2026-12-02/p10/REPORT_P10.md`.
- **Not done:** no re-runs, no additional seeds and no change of contrasts after the results are seen.
