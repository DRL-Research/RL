# E1-h pre-registration: does the Master's z carry the hidden background timing h?

Written 2026-12-04 ~02:35 (local time, IST), **before any E1-h analysis code exists or has run**. E1-h is eval-only and trains nothing.

## 0. Status of the hypothesis (post hoc label)
- **The hypothesis is post hoc.** It was picked from E1's *exploratory* results (`docs/reports/2026-12-03/e1/REPORT_E1.md`, S1 / S4), not from E1's confirmatory family. E1 found:
  - on eval_all, the hidden h decodes from z at about 0.43 against 0.27 for C_randproj (chance 0.33);
  - M2_plain's crash reduction against C_zero_z is mostly controlled–background crashes, at h = +30.
- **Same checkpoints.** E1-h re-tests that lead on the same P10 checkpoints. To avoid re-testing it on the very data that produced it, E1-h uses **new episodes** (§1). It is a confirmatory re-test of an exploratory lead, on new episodes and the same models. The scenario (SCH) was chosen post hoc after P9, and every result inherits that label too.
- **Why the E1 lead may be weaker than it looks** (checked before writing this, on E1's stored seed-100 data and a 3-seed determinism run; no E1-h statistic was computed):
  1. **SCH episodes are deterministic given (cell, h).** On scenarios 5 and 20, three different env seeds gave identical states and outcomes at every step. *Fresh env seeds alone would therefore replay E1's episodes exactly*, so new seeds are not enough to make new episodes.
  2. **The 4 rotations of a base configuration give the same z.** Because of `--master-canon`, z at t = 0 is identical across the 4 rotations of a base config at the same h, so E1's eval_all holds only 18 × 3 = 54 distinct t = 0 states, each copied 4 times. E1's S1 hidden_h probe used episode-level CV, so the copies leak across folds. Grouping folds by `scenario_id` (config × rotation) does not stop this leak.
  3. **h = −40 and h = 0 can give identical states.** In some bases (e.g. base 00) they give an identical Master state at t = 0, because positions clip to the feature range or the spawn-gap rule shortens the shift. h is therefore not fully decodable even from the full state.

## 1. Material
- **Checkpoints** (all from `results/P10/<arm>/seed_<s>/model.pt`):
  - M2_plain, seeds 100–119;
  - C_zero_z, seeds 100–119 (trained with z ≡ 0, an independent model, not paired with M2_plain by seed);
  - C_randproj, seeds 100–119 (descriptive only).
- **New episodes ("E1H set").**
  - Every one of the 72 SCH cells of eval_all (18 bases × 4 rotations) × the 3 h values (−40, 0, +30) × **J = 3 jitter draws** gives 648 episodes per (arm, seed).
  - Each episode adds a small arrival jitter: every placed car, controlled and background, is moved d ~ U[−5, +5] m along its lane. This uses the env's existing `arrival_jitter` mechanism (applied after the hidden shift, with the same 10 m spawn-gap shortening), set through `inner.config` at eval time with no code change in `src/` or `highwayenv/`.
  - `jitter_seed` = 70 000 000 + row index; rows are ordered by (manifest row of the eval_all cell, h index, jitter draw). The global random / numpy / torch seeds are set to the same value per row.
  - Neither P10 nor E1 ever used jitter, so none of these states occurred in P10 eval or E1.
- **Cost of new episodes.** The jitter is a mild shift from the training distribution, which had no jitter. Mean SR on the E1H set is reported next to P10's eval_all SR per arm, so its size is visible.
- **Unit of analysis:** the training seed. Statistics are computed per seed and compared across seeds with a seed bootstrap (B = 10 000), reusing `boot_mean` / `boot_diff` from `scripts/analysis/e1_mechanism.py`. The two-sided bootstrap p is the one used in E1 and REPORT_P10.

## 2. Confirmatory family (4 tests, Holm, α = 0.05, direction fixed; one episode set, so no split)
A test is confirmed only if Δ is in the predicted direction (> 0) and Holm-adjusted p < 0.05.

**Common to the probes.**
- **Target:** h of the episode (3 classes, balanced by design, so majority = chance = 1/3).
- **Probe:** E1's `logreg_cv_acc` (multinomial logistic regression, L2, C = 1, features standardised on the training fold).
- **CV:** 5-fold CV **grouped by base configuration** (18 groups; a base's 4 rotations × 3 h × 3 jitters are always in the same fold). This is the honest grouping given §0.2.
- **Feature:** z at decision step t = 0.

**H1h-a: z decodes h above chance.**
- **Statistic:** per seed, acc(M2_plain z) − 1/3.
- **Test:** seed-bootstrap mean > 0.

**H1h-b: z decodes h better than an unlearned 4-d view of the same input (the confirmatory comparator).**
- **Comparator:** for training seed s, R = 20 random Gaussian projections P_r ∈ ℝ^{25×4} of the Master input at t = 0.
  - The input is the canonicalised global state, exactly what the Master receives.
  - The projections are drawn with `np.random.default_rng(1000·s + r)`, computed in the analysis, not trained.
  - Each projection is normalised to unit variance per dimension, which the probe's per-fold standardisation also does.
  - acc_rp(s) = mean over r of the grouped-CV probe accuracy.
- **Why not C_randproj's z:** C_randproj's z is nearly constant (E1 S2: variance 0.004 against 0.58), so it is a weak control.
- **Statistic:** per seed, acc(M2_plain z) − acc_rp(s). The pair is the same episodes and the same seed.
- **Test:** seed-bootstrap mean > 0.

**H2h: a counterfactual background shift moves the Workers through z in the mechanistically predicted direction.**
- **Where it is measured:** at decision steps t = 0, 1, 2 (k = 3) of each M2_plain episode.
  - Eligible background cars: not arrived, on an incoming lane `o{c} → ir{c}`.
  - Eligible controlled cars j: waiting (E1's `is_waiting`), and *crossing*.
  - "Crossing": j's junction path (its route lane `ir{a} → il{b}`) comes within 2.0 m of the junction path of at least one eligible background car, sampled at 50 points each. Pairs that enter from the same approach are never crossing.
- **Counterfactual:** for each h′ ≠ h (2 per episode):
  - move every eligible background car (h′ − h) m along its current lane heading, in raw world metres, with speed unchanged;
  - rebuild the Master state as the env does (background slots re-sorted by distance to the origin, slot scaling with clipping);
  - recompute z only, and feed it to all Workers with **their own observations unchanged**.
- **Score:** Δ_j = [Q_j(slow) − Q_j(go)] under z(s_h′) minus the same under z(s), computed in the same batched forward. Slow = action 0, go = action 1, as in E1.
- **Predicted sign:** sign(Δ_j) = sign(h′ − h).
  - h′ > h moves the background car closer to the conflict, so the car whose path it crosses should yield more.
  - Ties (|Δ_j| < 1e-6) are dropped.
- **Statistic:** per seed, the fraction of (episode, t, h′, j) records with sign agreement, minus 0.5.
- **Test:** seed-bootstrap mean > 0.

**H3h: M2_plain's gain over C_zero_z is larger at h = +30 than at the other h (behavioural interaction).**
- **Per-seed quantity:** for each arm, G_s = SR(h = +30) − mean(SR(h = −40), SR(h = 0)), on the E1H set.
- **Statistic:** mean_M2_plain(G) − mean_C_zero_z(G). The arms are bootstrapped independently, since they are different trained models.
- **Test:** the difference > 0.

## 3. Secondary (descriptive; no claims)
- **S1 Probe feature and CV variants.** Each is run for M2_plain z, C_randproj z, the full 25-d Master input (an information upper bound) and the random-projection comparator:
  - feature = mean z over the first k = 3 decision steps;
  - CV grouped by `scenario_id` (config × rotation);
  - episode-level CV (leaky, for comparison with E1).
- **S2 H2h variants:**
  - H2h on *non-crossing* waiting cars (no predicted sign; the fraction with Δ > 0 under h′ > h is reported);
  - H2h for C_randproj;
  - mean |Δ_j|.
- **S3 SR by h per arm, on the E1H set:** crash counts per seed split into controlled–controlled and controlled–background (E1's / eval_job's `EpisodeProbe` rule), and timeouts. Plus SR on the E1H set against P10 eval_all, per arm.
- **S4 Sanity checks:**
  - the rebuilt Master state with zero shift equals the env's state (max abs difference, must be 0);
  - z recomputed through our path equals the learner's z;
  - the J = 3 jitter draws produce distinct t = 0 states.

## 4. Interpretation, fixed now
- **H1h-a and H1h-b confirmed:** on new episodes, z carries information about the hidden background timing h beyond what an unlearned 4-d view of the same input carries. The Master *selects* hidden-traffic information. This is the first positive "what z encodes" result, labelled post hoc (hypothesis from E1's exploration, SCH chosen post hoc).
- **H1h-a confirmed, H1h-b not:** h is linearly present in z, but no more than in a random 4-d projection of the Master input. This is *availability*, not learned selection, and the paper may not say the Master "learned to encode h".
- **H1h-a not confirmed:** E1's h-decoding lead does not replicate on new episodes with honest grouping. It is reported as an artefact of the leaky, duplicated exploratory analysis (§0.2).
- **H2h confirmed:** changing only z, as the Master would compute it under an earlier or later background, moves the crossing Workers' yielding in the direction the geometry predicts. The Workers *use* z's background-timing content.
  - **H2h not confirmed while H1h-a holds:** z carries h, but there is no evidence the Workers act on it in the predicted direction. The content may be epiphenomenal, or it may be used in a way this geometry-based prediction misses.
- **H3h confirmed:** M2_plain's advantage over the no-z model concentrates in the hardest stratum, where background cars arrive early (h = +30). This is consistent with z helping where hidden traffic matters.
  - **H3h not confirmed:** the stratum pattern seen in E1 S4 does not replicate as an interaction on new episodes.
- **Nothing confirmed:** the hypothesis "z carries the hidden background timing" is not supported, and P10's z effect remains without an identified mechanism (as after E1).
- **H2h / H3h confirmed without H1h:** reported as is. A behavioural or causal effect without linear decodability means the information may be nonlinear in z. No mechanism claim is made beyond the confirmed test.

## 5. Deviations
Any change is recorded below, with a timestamp, before the affected analysis runs on the full set. The smoke test uses seed 100 of each arm only, to check that the code runs; its numbers are not read as results.

### 2026-12-04 02:40 (after the seed-100 smoke of all 3 arms, before the full run)
Code: `scripts/analysis/e1h_mechanism.py` (reuses `scripts/analysis/e1_mechanism.py`: learner loading, z / Q recomputation, slot scaling, `is_waiting`, `lane_direction`, probe, bootstrap, Holm). Test: `tests/test_e1h_mechanism.py`.

1. **Header time.** The header's "~02:35" is wrong. The prereg was written about 02:20–02:26, and the commit 7f319a8 (02:26:41) is authoritative. No E1-h code existed then.
2. **The background cars' junction path is the straight lane.** The prereg described every car's path as "its route lane `ir{a} → il{b}`".
   - Background cars are plain highway-env `Vehicle`s, and their stored route has no junction lane (e.g. `[('o3','ir3',0), ('o0','ir0',0)]`).
   - A trajectory trace (scenario 0, h = +30) shows they keep their heading and speed and drive straight through the junction.
   - Their path for the "crossing" test is therefore the straight lane `ir{a} → il{(a+2) % 4}` of their approach. Controlled cars keep their route's junction lane.
   - This fixes the geometry the prediction is about. Before the fix (route-based) no car was ever "crossing", which is how the problem showed up on a 9-episode code check. No statistic was read.
3. **H2h counterfactual details.** All eligible background cars are moved together by the nominal (h′ − h).
   - The spawn-gap shortening the env applies at reset is not re-applied, and the episode's own jitter is kept.
   - Background slots are rebuilt from the vehicles and re-sorted by distance to the origin.
   - Records are (episode, t ∈ {0, 1, 2}, h′, waiting controlled car j). "Crossing" means crossing at least one moved background car.
   - S2's "non-crossing agreement" uses the same sign(h′ − h) rule, descriptively.
4. **Smoke results (seed 100, M2_plain / C_zero_z / C_randproj, full 648-episode set).**
   - Sanity checks:
     - the rebuilt Master state with zero shift equals the env state exactly (max abs difference 0.0);
     - z recomputed through our path matches the learner's z within 1.9e-7;
     - there were 0 canon-k mismatches;
     - all 648 t = 0 states are distinct (so the jitter makes every episode new);
     - there are about 8.9k crossing and 2.8k non-crossing H2h records per seed.
   - `analyse` was run once on the smoke data with stdout discarded, only to check that it runs. No probe, H2h or H3h number was read.
   - The per-job overall SR line in `job.json` (not split by h) was seen in the log; it is not interpreted.
   - Runtime is about 200 s per job on the loaded machine.
5. **Smoke outputs are deleted** and recomputed by the full run with the same code: 60 jobs (3 arms × 20 seeds), 2 worker processes.
