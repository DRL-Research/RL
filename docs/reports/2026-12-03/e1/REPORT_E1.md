# E1 report: what does the Master's z do? (P10 checkpoints, SCH-egof)

Rules: `E1_PREREG.md` (this folder; written before any analysis code; operationalisation and deviations in its §5, committed before the full run). Code: `scripts/analysis/e1_mechanism.py`. Raw outputs: `results/E1/` (`analysis.json`, `per_seed_{id,all}.csv`, per-job episodes / counterfactual files). Run 2026-12-03 09:35–09:48, eval-only, nothing trained.

**Scenario label.** SCH was selected post hoc after P9. Every E1 result inherits that label; nothing here is evidence on a pre-specified scenario.

**Material.** M2_plain and C_randproj seeds 100–119 (20 each; E1a/b/c, S1, S2); vdn seeds 100–109 (S1 only). Splits: eval_id (54 episodes/seed = 18 held-out cells × 3 h) and eval_all (216/seed = 72 × 3). Unit = seed; seed bootstrap, B = 10 000; Holm over E1a/E1b/E1c within each split; confirmed = Δ in the pre-registered direction (> 0) and Holm p < 0.05 (p is the two-sided bootstrap p of `compare.py`, as in REPORT_P10).

**Sanity (both splits, all 100 jobs).** Pass A replays the P10 eval exactly: 0 episodes (of 13 500) whose success differs from P10's `episodes.csv`; recomputed z identical, recomputed Q within 6e-7 of the eval Q. In the smoke test, E1c with the identity permutation reproduced pass A exactly (M2_plain and C_randproj, seed 100).

## 1. Confirmatory family

| split | test | contrast | Δ | 95% CI | p | p (Holm) | confirmed |
|---|---|---|---:|---|---:|---:|---|
| eval_id | E1a | agreement M2_plain − C_randproj | −0.031 | [−0.062, +0.001] | 0.051 | 0.051 | no |
| eval_id | E1b | probe acc M2_plain − C_randproj | −0.091 | [−0.142, −0.038] | 0.0006 | 0.0012 | no (wrong sign) |
| eval_id | E1c | SR(Master z) − SR(shuffled z), M2_plain | +0.113 | [+0.073, +0.151] | 0.0001 | 0.0003 | **yes** |
| eval_all | E1a | agreement M2_plain − C_randproj | −0.019 | [−0.047, +0.008] | 0.174 | 0.174 | no |
| eval_all | E1b | probe acc M2_plain − C_randproj | −0.052 | [−0.097, −0.006] | 0.025 | 0.049 | no (wrong sign) |
| eval_all | E1c | SR(Master z) − SR(shuffled z), M2_plain | +0.153 | [+0.128, +0.178] | 0.0001 | 0.0003 | **yes** |

![per-seed statistics](fig/e1_per_seed.png)

## 2. Interpretation under the prereg (§4)

- **E1c confirmed on both splits → the "learned bias" reading is rejected.** Giving the Workers the z sequence of a *different* episode (right marginal distribution, wrong state) costs M2_plain 0.11 (eval_id) / 0.15 (eval_all) SR. For comparison, P10's z = 0 probe cost 0.19 on eval_id. So most of the zero-z cost is due to z being **episode-specific**, not to "z ≠ 0". The same shuffle does nothing to C_randproj (−0.003 / −0.001).
- **E1a not confirmed: no evidence that z carries order information that shifts yielding in the predicted direction.** M2_plain agreement is 0.487 (eval_id) / 0.502 (eval_all), indistinguishable from 0.5, and slightly *below* C_randproj. The S5 curve is flat: moving another controlled car between −20 and +20 m changes P(slow) of the other waiting cars by < 0.01. Moving a car 10 m changes M2_plain's Q(slow) − Q(go) by 0.005 on average (5% of |gap|), and it flips the greedy action in 1.4% of triples, in no consistent direction.
- **E1b not confirmed, and the sign is reversed.** The learned z does *not* select arrival-order information beyond a random projection. On eval_id, C_randproj's z decodes arrival order significantly better (0.67 vs 0.58). With cell-grouped CV (sensitivity, §5 item 3), both arms fall to around the majority rate (eval_id: M2 0.35, C_randproj 0.34, majority 0.44). So most of the episode-level CV accuracy comes from recognising the cell, not from decoding order.
- **Which §4 sentence applies.** Of the pre-registered sentences, only the negative half of the C2 claim is settled:
  - The C2 sentence ("z carries state-specific, order-relevant information that changes the Workers' yielding in the right direction") needs E1a **and** E1c. It does **not** apply, because E1a fails.
  - The E1b sentence (selection of order information) does **not** apply.
  - The "E1c fails → learned bias" sentence does **not** apply, because E1c is confirmed.
  - So the honest summary is: *z is state-specific and the Workers depend on the episode-specific z (not just on a non-zero input), but E1 found no evidence that what z carries is arrival order or who should go first. The mechanism of P10's gain is therefore still unidentified, beyond "state-specific".* The paper should not claim an order or yielding mechanism (C2) on the basis of E1.

## 3. Secondary results (descriptive, no claims)

- **What z might carry instead (S1, exploratory).** The hidden background shift h is the one target the learned z decodes better than the random projection: eval_all 0.43 vs 0.27 (chance 0.33); eval_id 0.29 vs 0.16. h is exactly what the Workers cannot see and the Master can (background cars). This fits E1c (z is episode-specific) and E1a (z barely responds to *controlled*-car positions). It is a post hoc hint only, not a tested claim. A pre-registered follow-up could test whether z moves with background-car positions.
- **Probe caveat.** The 3 reps of a cell share the controlled-car geometry. Episode-level CV therefore lets a cell appear in both train and test, which inflates the order, ttc and turn-combo targets for every input:
  - VDN's hidden layer reaches 1.00 on ttc_first_pair (eval_id).
  - For h it pushes accuracy *below* chance for inputs that cannot see h. VDN scores 0.08: the held-out rep's h is never the h of the training reps with identical features.
  - Read S1 differences between arms, not absolute levels.
- **S2 z variance.** M2_plain z varies much more across episodes at t = 0 than within an episode over time (total variance 0.55–0.61 vs 0.14; median ratio ≈ 4.3). So z is mostly an episode-level code that drifts slowly. C_randproj's frozen random Master outputs an almost constant z (variance 0.004, about 150× smaller). That explains why shuffling it is harmless and why its probe still works after standardisation. In practice, the "matched control" gives its Workers a near-constant input.
- **S3 per-cell eval_id H1** (P10 episodes, M2_plain − C_zero_z): 8 cells > 0, 7 < 0, 3 = 0; sign test p = 1.0. 3 cells have a CI excluding 0: LLS r2 +0.25, LRS r2 +0.17, RRS r3 +0.25, all positive. The eval_id gain (+0.029) is not broad. It is carried by a few LLS/LRS/RRS cells and offset by losses in RRR (−0.10, two cells) and RRS r0 (−0.12).
- **S4 failure taxonomy** (P10 episodes): there are no timeouts in any arm. All failures are crashes.
  - On eval_all, M2_plain crashes less than C_zero_z: 42.8 vs 55.9 crashes per seed out of 216. The drop is mainly controlled–background crashes (18.1 vs 27.7), with controlled–controlled at 24.8 vs 28.2. It is concentrated at h = +30 (25.3 vs 34.3).
  - This is the same direction as the S1 hint: the Master's z helps with the background traffic the Workers cannot see more than with ordering among the controlled cars.
  - RRR is the worst combo for every arm.
- **S5 figure** below; the z PCA figure (`fig/z0_pca_arrival.png`) shows no visible separation by arrival class (visual only).

![S5](fig/s5_offset_curve.png)
![S3](fig/s3_per_cell.png)

## 4. Full tables (generated: `results/E1/tables.md`)

### eval_id (seeds: {'M2_plain': 20, 'C_randproj': 20, 'vdn': 10})

| test | contrast | Δ | 95% CI | p | p (Holm) | confirmed |
|---|---|---:|---|---:|---:|---|
| E1a | agreement M2_plain - C_randproj | -0.031 | [-0.062, +0.001] | 0.0510 | 0.0510 | no |
| E1b | probe acc M2_plain - C_randproj | -0.091 | [-0.142, -0.038] | 0.0006 | 0.0012 | no |
| E1c | SR(Master z) - SR(shuffled z), M2_plain | +0.113 | [+0.073, +0.151] | 0.0001 | 0.0003 | yes |

| arm | E1a agreement | E1a vs 0.5 (Δ, p) | mean Δ gap | triples/seed | ties/seed | E1b acc (episode CV) | E1b acc (cell-grouped CV) | majority | SR Master z | SR shuffled z | E1c drop [CI] |
|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---|
| M2_plain | 0.487 [0.473, 0.501] | -0.013, p=0.0681 | -0.0001 | 1553 | 31 | 0.580 [0.546, 0.615] | 0.354 [0.319, 0.390] | 0.444 | 0.792 | 0.679 | 0.113 [0.073, 0.150] |
| C_randproj | 0.518 [0.491, 0.545] | +0.018, p=0.1954 | +0.0000 | 1421 | 39 | 0.670 [0.631, 0.708] | 0.337 [0.293, 0.379] | 0.444 | 0.768 | 0.770 | -0.003 [-0.014, 0.006] |

E1b sensitivity, cell-grouped CV: M2_plain - C_randproj = +0.017 [-0.038, +0.074], p = 0.5784 (not in the family).

S1 probes (CV accuracy, mean [95% CI] over seeds; majority-class rate in brackets):

| target | M2_plain | C_randproj | vdn |
|---|---|---|---|
| arrival | 0.580 [0.546, 0.616] (0.44) | 0.670 [0.631, 0.707] (0.44) | 0.759 [0.759, 0.759] (0.44) |
| ttc_first_pair | 0.577 [0.531, 0.619] (0.33) | 0.606 [0.540, 0.672] (0.33) | 1.000 [1.000, 1.000] (0.33) |
| hidden_h | 0.291 [0.274, 0.309] (0.33) | 0.164 [0.146, 0.182] (0.33) | 0.083 [0.076, 0.091] (0.33) |
| turn_combo | 0.553 [0.504, 0.598] (0.11) | 0.636 [0.601, 0.672] (0.11) | 0.574 [0.530, 0.617] (0.11) |
| first_entry | 0.613 [0.565, 0.663] (0.49) | 0.666 [0.634, 0.699] (0.49) | 0.639 [0.611, 0.667] (0.48) |

S2 z variance (mean over seeds): M2_plain: across episodes at t=0 0.6059, within episode over time 0.1362, median ratio 4.38; C_randproj: across episodes at t=0 0.0036, within episode over time 0.0013, median ratio 2.72

S5 (offset m: P(slow) / mean gap): M2_plain: -20: 0.271/-0.044, -15: 0.271/-0.044, -10: 0.271/-0.044, -5: 0.271/-0.044, +0: 0.270/-0.044, +5: 0.269/-0.044, +10: 0.268/-0.044, +15: 0.268/-0.044, +20: 0.266/-0.044; C_randproj: -20: 0.210/-0.078, -15: 0.210/-0.078, -10: 0.210/-0.078, -5: 0.210/-0.078, +0: 0.210/-0.078, +5: 0.210/-0.078, +10: 0.210/-0.078, +15: 0.210/-0.078, +20: 0.210/-0.078

Sanity: max |Q recomputed - Q eval| = 5.96e-07; episodes whose success differs from P10 = 0.

### eval_all (seeds: {'M2_plain': 20, 'C_randproj': 20, 'vdn': 10})

| test | contrast | Δ | 95% CI | p | p (Holm) | confirmed |
|---|---|---:|---|---:|---:|---|
| E1a | agreement M2_plain - C_randproj | -0.019 | [-0.047, +0.008] | 0.1738 | 0.1738 | no |
| E1b | probe acc M2_plain - C_randproj | -0.052 | [-0.097, -0.006] | 0.0246 | 0.0492 | no |
| E1c | SR(Master z) - SR(shuffled z), M2_plain | +0.153 | [+0.128, +0.178] | 0.0001 | 0.0003 | yes |

| arm | E1a agreement | E1a vs 0.5 (Δ, p) | mean Δ gap | triples/seed | ties/seed | E1b acc (episode CV) | E1b acc (cell-grouped CV) | majority | SR Master z | SR shuffled z | E1c drop [CI] |
|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---|
| M2_plain | 0.502 [0.488, 0.515] | +0.002, p=0.7868 | -0.0001 | 6305 | 117 | 0.518 [0.489, 0.548] | 0.439 [0.402, 0.478] | 0.389 | 0.802 | 0.649 | 0.153 [0.128, 0.177] |
| C_randproj | 0.521 [0.497, 0.545] | +0.021, p=0.0858 | +0.0000 | 5828 | 149 | 0.570 [0.537, 0.606] | 0.486 [0.452, 0.518] | 0.389 | 0.755 | 0.756 | -0.001 [-0.010, 0.005] |

E1b sensitivity, cell-grouped CV: M2_plain - C_randproj = -0.047 [-0.097, +0.003], p = 0.0657 (not in the family).

S1 probes (CV accuracy, mean [95% CI] over seeds; majority-class rate in brackets):

| target | M2_plain | C_randproj | vdn |
|---|---|---|---|
| arrival | 0.518 [0.489, 0.548] (0.39) | 0.570 [0.536, 0.606] (0.39) | 0.692 [0.651, 0.728] (0.39) |
| ttc_first_pair | 0.535 [0.504, 0.565] (0.33) | 0.544 [0.511, 0.579] (0.33) | 0.862 [0.848, 0.876] (0.33) |
| hidden_h | 0.428 [0.409, 0.447] (0.33) | 0.268 [0.248, 0.287] (0.33) | 0.219 [0.215, 0.222] (0.33) |
| turn_combo | 0.554 [0.518, 0.595] (0.11) | 0.614 [0.575, 0.655] (0.11) | 0.630 [0.584, 0.663] (0.11) |
| first_entry | 0.631 [0.598, 0.661] (0.52) | 0.585 [0.557, 0.613] (0.46) | 0.567 [0.533, 0.597] (0.44) |

S2 z variance (mean over seeds): M2_plain: across episodes at t=0 0.5538, within episode over time 0.1361, median ratio 4.23; C_randproj: across episodes at t=0 0.0039, within episode over time 0.0012, median ratio 2.97

S5 (offset m: P(slow) / mean gap): M2_plain: -20: 0.272/-0.045, -15: 0.273/-0.045, -10: 0.273/-0.045, -5: 0.273/-0.045, +0: 0.272/-0.045, +5: 0.271/-0.045, +10: 0.270/-0.045, +15: 0.270/-0.045, +20: 0.269/-0.045; C_randproj: -20: 0.214/-0.075, -15: 0.214/-0.075, -10: 0.214/-0.075, -5: 0.214/-0.075, +0: 0.214/-0.075, +5: 0.214/-0.075, +10: 0.214/-0.075, +15: 0.214/-0.075, +20: 0.214/-0.075

Sanity: max |Q recomputed - Q eval| = 5.96e-07; episodes whose success differs from P10 = 0.

### S3 per-cell eval_id H1 (M2_plain - C_zero_z, P10 episodes)

Cells with Δ > 0: 8, Δ < 0: 7, Δ = 0: 3; sign test p = 1.000; cells whose 95% CI excludes 0: 3.

| cell | SR M2_plain | SR C_zero_z | Δ [95% CI] |
|---|---:|---:|---|
| SCH:00:r3:LLL | 1.000 | 1.000 | +0.000 [+0.000, +0.000] |
| SCH:01:r2:LLL | 0.983 | 0.983 | +0.000 [-0.050, +0.050] |
| SCH:03:r0:LLR | 1.000 | 1.000 | +0.000 [+0.000, +0.000] |
| SCH:03:r1:LLR | 0.983 | 0.967 | +0.017 [-0.050, +0.100] |
| SCH:05:r2:LLS | 0.917 | 0.667 | +0.250 [+0.150, +0.350] |
| SCH:05:r3:LLS | 0.767 | 0.667 | +0.100 [+0.000, +0.217] |
| SCH:07:r2:LRR | 0.867 | 0.917 | -0.050 [-0.150, +0.067] |
| SCH:07:r3:LRR | 0.867 | 0.917 | -0.050 [-0.150, +0.067] |
| SCH:08:r2:LRS | 0.767 | 0.600 | +0.167 [+0.050, +0.300] |
| SCH:09:r3:LRS | 0.967 | 1.000 | -0.033 [-0.083, +0.000] |
| SCH:10:r0:LSS | 0.750 | 0.717 | +0.033 [-0.083, +0.150] |
| SCH:11:r2:LSS | 0.983 | 1.000 | -0.017 [-0.050, +0.000] |
| SCH:12:r1:RRR | 0.217 | 0.317 | -0.100 [-0.300, +0.100] |
| SCH:12:r3:RRR | 0.217 | 0.317 | -0.100 [-0.300, +0.117] |
| SCH:14:r3:RRS | 0.817 | 0.567 | +0.250 [+0.117, +0.383] |
| SCH:15:r0:RRS | 0.667 | 0.783 | -0.117 [-0.333, +0.083] |
| SCH:16:r1:RSS | 0.817 | 0.717 | +0.100 [-0.083, +0.300] |
| SCH:17:r2:SSS | 0.667 | 0.600 | +0.067 [-0.033, +0.183] |

### S4 failure taxonomy (P10 episodes; counts per seed)

**eval_id**

| arm | seeds | episodes/seed | crashes/seed | timeouts/seed | cc / cb | crashes by h (-40 / 0 / +30) | crashes by turn combo |
|---|---:|---:|---:|---:|---|---|---|
| M2_plain | 20 | 54 | 11.25 | 0.00 | 6.85 / 4.40 | 2.20 / 2.90 / 6.15 | LLL 0.05, LLR 0.05, LLS 0.95, LRR 0.80, LRS 0.80, LSS 0.80, RRR 4.70, RRS 1.55, RSS 0.55, SSS 1.00 |
| C_zero_z | 20 | 54 | 12.80 | 0.00 | 5.70 / 7.10 | 2.05 / 3.05 / 7.70 | LLL 0.05, LLR 0.10, LLS 2.00, LRR 0.50, LRS 1.20, LSS 0.85, RRR 4.10, RRS 1.95, RSS 0.85, SSS 1.20 |
| C_randproj | 20 | 54 | 12.55 | 0.00 | 6.10 / 6.45 | 2.10 / 3.10 / 7.35 | LLS 2.00, LRR 0.40, LRS 1.40, LSS 0.65, RRR 4.80, RRS 1.50, RSS 0.60, SSS 1.20 |
| vdn | 10 | 54 | 12.40 | 0.00 | 4.60 / 7.80 | 1.60 / 2.60 / 8.20 | LLS 1.90, LRR 0.60, LRS 1.50, LSS 0.80, RRR 4.00, RRS 1.90, RSS 0.50, SSS 1.20 |

**eval_all**

| arm | seeds | episodes/seed | crashes/seed | timeouts/seed | cc / cb | crashes by h (-40 / 0 / +30) | crashes by turn combo |
|---|---:|---:|---:|---:|---|---|---|
| M2_plain | 20 | 216 | 42.80 | 0.00 | 24.75 / 18.05 | 8.00 / 9.50 / 25.30 | LLL 0.40, LLR 2.60, LLS 3.20, LRR 3.20, LRS 4.00, LSS 3.80, RRR 14.10, RRS 5.10, RSS 1.80, SSS 4.60 |
| C_zero_z | 20 | 216 | 55.90 | 0.00 | 28.20 / 27.70 | 8.90 / 12.70 / 34.30 | LLL 0.40, LLR 4.00, LLS 6.60, LRR 4.70, LRS 6.30, LSS 3.90, RRR 15.10, RRS 6.60, RSS 3.00, SSS 5.30 |
| C_randproj | 20 | 216 | 53.00 | 0.00 | 26.60 / 26.40 | 9.20 / 11.80 / 32.00 | LLL 0.10, LLR 2.80, LLS 7.00, LRR 4.40, LRS 6.90, LSS 2.90, RRR 15.70, RRS 5.20, RSS 2.40, SSS 5.60 |
| vdn | 10 | 216 | 50.60 | 0.00 | 23.00 / 27.60 | 6.40 / 9.20 / 35.00 | LLR 3.60, LLS 6.20, LRR 5.40, LRS 5.40, LSS 3.60, RRR 13.20, RRS 5.60, RSS 1.80, SSS 5.80 |


## 5. Deviations (all recorded in `E1_PREREG.md` §5 at 09:40, before the full run)

1. The E1b target was kept: `--master-canon` is a quarter-turn rotation only and does not sort slots by time-to-centre, so the fallback was not needed.
2. scikit-learn is not installed. The probe solves the identical L2 multinomial logistic objective (C = 1, unpenalised intercept, standardised features) with torch L-BFGS.
3. A cell-grouped CV sensitivity was added for E1b. It is not in the family.
4. E1a was operationalised as follows:
   - t = 0..10, 0-based.
   - "Not entered" means on an incoming `o→ir` lane.
   - Cars are shifted along the lane heading in world metres, then re-scaled.
   - Slow = action 0 (SLOWER) and go = action 1 (FASTER).
   - Δ uses the same batched forward for both z's.
5. E1c uses one fixed derangement per split (seed 20261203). It was also run on C_randproj, descriptively.
6. S1 "time-to-conflict of the first pair" = the second-smallest time-to-centre at t = 0, binned into within-seed tertiles.
7. p is two-sided, as in REPORT_P10. A test is confirmed only with Δ > 0 and Holm p < 0.05.

No deviation from the step limit: the full run took ~13 min, so E1a was not reduced to t ≤ 5.
