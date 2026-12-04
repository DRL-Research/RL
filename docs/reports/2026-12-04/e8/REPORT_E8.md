# E8 report: robustness to z latency, z loss and observation noise (P10 checkpoints, SCH-egof)

## Setup
- **Rules:** `E8_PREREG.md`, committed in b848cde before the sweep.
- **Code:**
  - `scripts/analysis/e8_eval_job.py` is eval_job.py plus in-process perturbation patches, with no `src/` edits.
  - `scripts/analysis/e8_robustness.py` runs and analyses the sweep.
- **Run:** 2026-12-04 02:28–06:07. Eval only: 760 jobs, 0 failures, nothing cut.
- **Outputs:** `results/E8/` (`analysis.json` and `run.log` are committed in d9b590c).
- **Write-up:** the sub-agent that ran E8 could not write this file, so it was written from the sub-agent's report, and its Q1 numbers were checked against `results/E8/analysis.json`.

**Scenario label.** SCH was selected post hoc after P9. Every E8 result inherits that label.

**Material.**
- **Arms:** M2_plain and C_zero_z, seeds 100–119; vdn and tarmac, seeds 100–109.
- **Splits:** eval_id (54 episodes per seed) and eval_all (216 per seed). Same episodes and env seeds as P10.
- **Statistics:** the unit is the seed; bootstrap B = 10 000.

**Sanity check.** The clean condition reproduces P10's `episodes.csv` row for row: 3 240 + 12 960 episodes, 0 differ. The realised z-loss fraction is 0.09 / 0.28 / 0.46 for nominal 0.1 / 0.3 / 0.5. Step 0 is never lost, which is why it sits a little below nominal.

**Definitions.**
- **Lost z:** a lost z becomes the last received z (stale, held), not zero.
- **Latency K:** Workers get z_{max(0, t−K)}.
- **Episode length:** mean 8.6 steps.
- **TarMAC:** noise only, because there is no hook for message latency or loss.
- **Noise levels:** L0 = 0; L1 = 1 m and 0.5 m/s; L2 = 3 m and 1.5 m/s. Each level is applied to all inputs, to Workers only, or to the Master only.

## 1. Q1 (confirmatory): is a degraded z still no worse than no z?
Δ = SR(M2_plain, perturbed) − SR(C_zero_z, clean). Seed bootstrap, one-sided test of Δ > 0, Holm over the 2 conditions within each split.

| split | condition | SR M2 perturbed | SR C_zero_z clean | Δ | 95% CI | p (Holm) | confirmed | M2's own drop vs clean |
|---|---|---:|---:|---:|---|---:|---|---|
| eval_id | z loss 0.3 | 0.782 | 0.763 | +0.019 | [−0.014, +0.059] | 0.286 | no | 0.009 [−0.004, +0.023] |
| eval_id | latency 2 | 0.755 | 0.763 | −0.008 | [−0.044, +0.032] | 0.646 | no | 0.037 [+0.011, +0.062] |
| eval_all | z loss 0.3 | 0.791 | 0.741 | +0.049 | [+0.021, +0.083] | 0.0072 | **yes** | 0.011 [+0.004, +0.019] |
| eval_all | latency 2 | 0.768 | 0.741 | +0.026 | [−0.000, +0.059] | 0.052 | no | 0.034 [+0.014, +0.053] |

**Which prereg sentence applies:**
- **Sentence 1, graceful degradation:** eval_all with 30% z loss. The hierarchical-bootstrap sensitivity check agrees (p = 0.012).
- **Sentence 2, indistinguishable from no z:** the other three cells. On eval_id that was expected, since the clean gain there was already not significant in P10.
- **Sentence 3, degraded z worse than no z:** applies to no Q1 cell.

**Outside the family (descriptive only).**
- **Latency 4 vs C_zero_z clean:** −0.054 [−0.088, −0.014] on eval_id and −0.014 [−0.044, +0.019] on eval_all. A z that is half an episode out of date misleads Workers that rely on z, as the shuffled z did in E1.
- **Latency 1:** +0.014 on eval_id; +0.045 [+0.016, +0.078] on eval_all.
- **Loss 0.1:** +0.019 / +0.056.
- **Loss 0.5:** +0.014 / +0.037.

## 2. Q2 (descriptive): SR against each perturbation
![eval_id](fig/e8_curves_id.png) ![eval_all](fig/e8_curves_all.png)

| split | family | arm | SR by level | slope [95% CI] |
|---|---|---|---|---|
| eval_id | latency 0/1/2/4 | M2_plain | 0.792 / 0.777 / 0.755 / 0.709 | −0.021 [−0.027, −0.015] per step |
| eval_id | loss 0/0.1/0.3/0.5 | M2_plain | 0.792 / 0.782 / 0.782 / 0.777 | −0.025 [−0.060, +0.011] per unit p |
| eval_id | noise, all inputs | M2_plain | 0.792 / 0.769 / 0.743 | −0.025 [−0.038, −0.013] |
| eval_id | noise, all inputs | C_zero_z | 0.763 / 0.703 / 0.658 | −0.052 [−0.071, −0.034] |
| eval_id | noise, all inputs | vdn | 0.770 / 0.728 / 0.713 | −0.029 [−0.044, −0.014] |
| eval_id | noise, all inputs | tarmac | 0.819 / 0.798 / 0.722 | −0.048 [−0.081, −0.020] |
| eval_id | noise, Workers only | M2_plain | 0.792 / 0.769 / 0.754 | −0.019 [−0.029, −0.007] |
| eval_id | noise, Master only | M2_plain | 0.792 / 0.793 / 0.789 | −0.001 [−0.009, +0.007] |
| eval_all | latency 0/1/2/4 | M2_plain | 0.802 / 0.786 / 0.768 / 0.727 | −0.019 [−0.025, −0.013] per step |
| eval_all | loss 0/0.1/0.3/0.5 | M2_plain | 0.802 / 0.797 / 0.791 / 0.778 | −0.046 [−0.066, −0.025] per unit p |
| eval_all | noise, all inputs | M2_plain | 0.802 / 0.784 / 0.745 | −0.028 [−0.036, −0.021] |
| eval_all | noise, all inputs | C_zero_z | 0.741 / 0.704 / 0.650 | −0.046 [−0.061, −0.031] |
| eval_all | noise, all inputs | vdn | 0.766 / 0.724 / 0.694 | −0.036 [−0.049, −0.024] |
| eval_all | noise, all inputs | tarmac | 0.779 / 0.779 / 0.702 | −0.038 [−0.062, −0.020] |
| eval_all | noise, Workers only | M2_plain | 0.802 / 0.785 / 0.745 | −0.028 [−0.036, −0.021] |
| eval_all | noise, Master only | M2_plain | 0.802 / 0.802 / 0.793 | −0.005 [−0.009, −0.000] |

Every failure is a collision; there are no timeouts.

**Readings (descriptive):**
- **Losing z while holding the last one is nearly free.**
  - p = 0.5 costs 0.015–0.024 SR.
  - This fits E1: z is mostly a slow, episode-level code.
  - It does not mean z is unimportant; E1c showed that z is used.
- **Latency costs about 0.02 SR per step.**
  - A lagged z is the z of an earlier state, and for t < K the Workers act on z₀ during the decisive early steps.
  - The gain over no z is gone by latency 2, and reverses on eval_id at latency 4.
- **Noise on the Master's input is harmless (≤ 0.009).** Noise on the Workers alone costs as much as noise on everything. So the channel is not the sensitive part; the Workers' own sensing is.
- **Under sensing noise, M2_plain degrades about half as fast as C_zero_z.**
  - The same-noise gap therefore widens: on eval_id from +0.029 clean to +0.067 [+0.028, +0.106] at L1 and +0.084 [+0.043, +0.130] at L2; on eval_all from +0.061 to +0.080 and +0.095.
  - M2_plain's slope is close to VDN's.
  - TarMAC starts highest on eval_id but falls to M2_plain's level at L2.
  - These between-arm comparisons are descriptive. Their CIs overlap, except M2_plain vs C_zero_z on eval_id.

## 3. Deviations
- **No design changes.** All 760 jobs ran.
- **One interim run of the analysis code,** at 03:19 on the Q1 jobs, to test the code. Nothing was changed afterwards.
- **Extra contrasts not in the prereg:**
  - latency 1 and 4, and loss 0.1 and 0.5, against C_zero_z clean;
  - M2_plain − C_zero_z at the same noise level.

  They use the same bootstrap and are labelled descriptive.
- **Implementation:** eval_job.py exits on z latency or z loss for maps_q runs. The runner therefore applies these patches inside its own process, copying the rules of the original MAPS episode loop.
