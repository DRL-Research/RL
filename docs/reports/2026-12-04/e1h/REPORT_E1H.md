# E1-h report: does the Master's z carry the hidden background timing h?

**Status: post hoc follow-up.** The hypothesis was picked from E1's exploratory results and is re-tested on the same P10 checkpoints. The episodes are new: 648 jittered SCH episodes per seed, which never occurred in P10 or E1. SCH itself was chosen post hoc after P9.
- **Pre-registration:** `E1H_PREREG.md`, commit 7f319a8, with deviations committed in e40eb33 before the full run.
- **Code:** `scripts/analysis/e1h_mechanism.py`, test `tests/test_e1h_mechanism.py`.
- **Data:** `results/E1H/`, with `analysis.json`, `per_seed.csv`, `tables.md` and the per-job raw outputs.
- **Figure:** `fig/e1h_summary.png`.
- **Run:** 2026-12-04, 02:38–04:00, 60 jobs, 2 workers.

## Setup in one paragraph
- **Arms:** M2_plain, C_zero_z and C_randproj, seeds 100–119 each (20 per arm).
- **Episodes:** each arm plays 72 eval_all cells × 3 h × 3 jitter draws. Every car is moved U[−5, 5] m along its lane by the env's own `arrival_jitter`.
- **Why the jitter:** SCH is deterministic given (cell, h), so new env seeds alone would have replayed E1's episodes. All 648 t = 0 states are distinct.
- **Probes:** they decode h (3 classes, chance 1/3) with 5-fold CV grouped by **base configuration**. The 4 rotations of a base give the same canonical z, so grouping by cell leaks.
- **Sanity checks:**
  - the rebuilt Master state equals the env state exactly;
  - recomputed z matches the learner's z within 2.4e-7;
  - there were 0 canon-k mismatches.

## Confirmatory family (Holm over 4, α = 0.05; seed bootstrap, B = 10 000)

| test | contrast | Δ | 95% CI | p | p (Holm) | confirmed |
|---|---|---:|---|---:|---:|---|
| H1h-a | probe acc(M2_plain z at t=0) − 1/3 | +0.136 | [+0.115, +0.157] | 0.0001 | 0.0004 | **yes** |
| H1h-b | probe acc(M2_plain z) − acc(random 4-d projection of the Master input) | +0.113 | [+0.091, +0.135] | 0.0001 | 0.0004 | **yes** |
| H2h | sign agreement of crossing Workers under a counterfactual background shift − 0.5 | −0.026 | [−0.058, +0.005] | 0.108 | 0.216 | no |
| H3h | [SR(h=+30) − SR(other h)], M2_plain − C_zero_z | +0.034 | [−0.018, +0.084] | 0.186 | 0.216 | no |

## Interpretation (the pre-registered sentences that apply)
- **H1h-a and H1h-b confirmed.** On new episodes, z carries information about the hidden background timing h beyond what an unlearned 4-d view of the same input carries. The Master *selects* hidden-traffic information.
  - This is the first positive "what z encodes" result. Its label: post hoc hypothesis taken from E1's exploration, SCH chosen post hoc, same checkpoints, new episodes.
- **H2h not confirmed while H1h-a holds.** z carries h, but there is no evidence that the Workers act on it in the predicted direction. The content may be epiphenomenal, or it may be used in a way the geometry-based prediction misses (see the surprises below).
- **H3h not confirmed.** The stratum pattern seen in E1 S4 does not replicate as an interaction on new episodes. The point estimate is in the predicted direction but small.

What the paper can say:
- **Can say:** "the learned Master's z linearly encodes the hidden background timing, well above chance and above a random projection of its input (post hoc, on new episodes)".
- **Cannot say:** that the Workers use this content to yield correctly, or that it explains M2_plain's behavioural advantage.

## Descriptive results (not in the family)

**Probe accuracy for h** (mean [95% CI] over seeds):

| feature | CV | M2_plain | C_randproj |
|---|---|---|---|
| z at t=0 | base-grouped (confirmatory) | 0.469 [0.448, 0.491] | 0.355 [0.346, 0.365] |
| mean z, t=0..2 | base-grouped | 0.507 [0.486, 0.528] | 0.362 [0.349, 0.376] |
| z at t=0 | cell-grouped | 0.498 [0.478, 0.517] | 0.363 [0.355, 0.371] |
| z at t=0 | episode (leaky) | 0.487 [0.467, 0.507] | 0.329 [0.320, 0.338] |
| random 4-d projection of the Master input | base-grouped (comparator) | 0.356 [0.354, 0.358] | (same states) |
| full 25-d Master input | base-grouped ("upper bound") | 0.306 | (same states) |
| full 25-d Master input | cell-grouped | 0.438 | (same states) |

**H2h counterfactual.** Only z changes. Δ = change in Q(slow) − Q(go); agreement means sign(Δ) = sign(h′ − h).

| arm | crossing: agreement | records/seed (ties) | mean \|Δ\| | non-crossing: agreement | P(Δ > 0 \| background moved closer), non-crossing |
|---|---|---:|---:|---|---|
| M2_plain | 0.474 [0.441, 0.504] | 8847 (200) | 0.046 | 0.374 [0.338, 0.412] | 0.382 [0.343, 0.422] |
| C_randproj | 0.529 [0.498, 0.559] | 8856 (227) | 0.0008 | 0.519 [0.484, 0.554] | 0.525 [0.482, 0.564] |

**Behaviour on the E1H set.** SR is mean [95% CI]. Crashes are controlled–controlled / controlled–background per seed, out of 216 episodes per h. There were no timeouts.

| arm | SR all | SR P10 eval_all | SR h=−40 | SR h=0 | SR h=+30 | crashes cc/cb at −40 · 0 · +30 |
|---|---|---:|---|---|---|---|
| M2_plain | 0.767 [0.755, 0.777] | 0.802 | 0.863 | 0.828 | 0.608 | 29.5/0.1 · 29.2/7.8 · 25.8/58.9 |
| C_zero_z | 0.760 [0.742, 0.773] | 0.741 | 0.860 | 0.841 | 0.579 | 30.3/0.0 · 32.3/2.0 · 23.6/67.4 |
| C_randproj | 0.763 [0.755, 0.772] | 0.755 | 0.866 | 0.841 | 0.583 | 28.8/0.1 · 31.3/3.1 · 22.9/67.1 |

M2_plain − C_zero_z SR by stratum:
- at h = −40: +0.002 [−0.030, +0.040];
- at h = 0: −0.012 [−0.038, +0.018];
- at h = +30: +0.029 [−0.003, +0.061], p = 0.076.

## Surprises and caveats (honest reading)
1. **The linear probe on the full Master input does worse than chance under base-grouped CV (0.306).**
   - The full input is the information bound, but h is not *linearly* readable from it across unseen base geometries: where a background car sits means different things in different bases, and clipping makes h = −40 and h = 0 collide.
   - z (a nonlinear function of the state) decodes h at 0.47 and the random linear projections at 0.36.
   - So H1h-b's "selection" means the Master computes a nonlinear, geometry-general feature that tracks background timing. It does not mean it copies a linearly available signal.
   - A nonlinear unlearned comparator (e.g. random MLP features) was not pre-registered. Whether *any* nonlinear 4-d summary would do as well is open.
2. **The counterfactual moves non-crossing Workers in the opposite direction from "yield more".**
   - Moving the background car closer in the Master state makes M2_plain's non-crossing Workers *less* inclined to slow: only 38% of non-tie records have Δ > 0 (exploratory; the CI excludes 0.5).
   - Crossing Workers show the same tilt, more weakly (0.47).
   - The effect is real in size: mean |Δ| is about 50× C_randproj's.
   - So z's background-timing content does reach the Workers' Q, but not in the "crossing car yields" direction we pre-registered. One possible reading is "background early → go now, before it arrives"; this is a hypothesis for a future test, not a finding.
3. **The jitter erased most of M2_plain's overall advantage.**
   - On the E1H set, M2_plain − C_zero_z = +0.007 overall, against about +0.06 on P10 eval_all.
   - M2_plain dropped (0.802 → 0.767) while C_zero_z rose (0.741 → 0.760) under a ±5 m perturbation.
   - This is descriptive, but it suggests P10's z benefit is fragile to small timing changes on the controlled cars, and a reviewer would ask about it.
4. **The controlled–background crash pattern from E1 S4 replicates descriptively.** At h = +30, M2_plain has about 59 cb crashes per seed against about 67 for C_zero_z. As a pre-registered interaction on SR (H3h), it is not significant.
5. **E1's own h-probe lead was partly inflated.** E1's eval_all copied each t = 0 state 4 times (canon rotations), and its probe used episode-level CV. Here the honest base-grouped estimate on new episodes is 0.47, slightly above E1's 0.43. The lead survives, but only because z really carries the signal, not because of E1's analysis.

## Deviations
These are listed in prereg §5, committed before the full run:
- the header time was wrong (the commit is authoritative);
- the background cars' junction path is the straight lane, because they are plain `Vehicle`s that ignore their route;
- H2h counterfactual operational details;
- the smoke outputs were deleted and recomputed.

The §5 entry header says 02:40; it was committed at about 02:37 (e40eb33).
