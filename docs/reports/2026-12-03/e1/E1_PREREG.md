# E1 pre-registration: what does the Master's z do? (mechanism on P10 checkpoints)

Written 2026-12-03 ~09:25 (the original header said ~01:45; that was wrong, and the git commit e3f644a at 09:29 is authoritative), **before any E1 analysis code ran on P10 checkpoints**. E1 is eval-only and trains nothing.

**What it answers:** reviewer R-18 ("what z encodes", failure taxonomy) and the mechanism half of R-1. It also asks whether P10's small held-out gain (eval_id H1 +0.029, n.s.) is broad or carried by a few cells.

## 0. How the scenario was chosen
- E1 runs on SCH-egof only, because that is where the P10 checkpoints exist. SCH was chosen post hoc after P9, and every E1 result inherits that label.
- E1 is not a new scenario choice.

## 1. Material
- **Checkpoints:**
  - `results/P10/M2_plain/seed_100..119/model.pt` (20 seeds);
  - `results/P10/C_randproj/seed_100..119` (20 seeds: frozen random Master on the same input, the matched control);
  - `results/P10/vdn/seed_100..109` (10 seeds), for the secondary probe only.
- **Episodes:** the P10 manifests, eval_id (18 held-out cells × 3 h = 54 per seed) and eval_all (72 × 3 = 216 per seed). Same env seeds as P10.
- **Unit of analysis:** the seed. A statistic is computed per seed, and arms are compared with a seed-bootstrap 95% CI (10 000 resamples). Analyses that pair arms on the same episodes still treat the seed as the unit.

## 2. Confirmatory family (Holm over the 3 tests, run separately on eval_id and eval_all, α = 0.05, direction fixed)

**E1a. Counterfactual z (z encodes who should go first).**
- **Procedure:**
  - At every decision step t ≤ 10 of each episode where at least 2 controlled cars have not yet entered the intersection, take the Master's global state s.
  - For each such car i, build s⁺ᵢ: s with car i moved 10 m **closer** to the intersection centre along its lane, speed unchanged.
  - Recompute z on s⁺ᵢ and feed it to every *other* waiting car j **with j's own observation unchanged**. Only z changes.
- **Score:** Δⱼ = [Q_j(slow) − Q_j(go)] under z(s⁺ᵢ) minus the same under z(s).
  - Predicted sign: Δⱼ > 0. If i now arrives earlier, j should be more inclined to yield.
  - Per seed, the statistic is the fraction of (t, i, j) triples with Δⱼ > 0, with ties (|Δ| < 1e-6) dropped.
  - If the action set has several "slow" or "go" actions, the slow / go groups are fixed in code from the action meanings before results are read, and Q is the max within each group.
- **Test:** M2_plain agreement − C_randproj agreement > 0. Also reported: M2_plain agreement vs 0.5.
- C_randproj Workers also receive z, so they make a fair control: same input path, unlearned projection.

**E1b. Linear probe: z decodes arrival order.**
- **Target:** at t = 0, the index of the controlled car with the smallest time-to-centre (distance to intersection centre / speed). Of 3 cars, this is a 3-class target with chance about 1/3.
- **Probe:** a multinomial logistic regression (L2, C = 1.0) on standardised z.
  - The input is z alone (4-d). z is a broadcast and is not tied to a car index, so the target is defined in the Master's canonical slot order: the class is the slot index after `--master-canon` ordering. If the canonical order already sorts by time-to-centre, that makes the target trivial. In that case the target becomes "the car that enters the intersection first in the episode"; the switch is recorded under §5 before any full run.
  - 5-fold CV across episodes within a seed; the per-seed statistic is CV accuracy.
- **Test:** M2_plain accuracy − C_randproj accuracy > 0.
- C_randproj z is a random 4-d projection of the same state, so it carries about the same linear information. A positive difference therefore means **learned selection** of order-relevant information, not mere availability.

**E1c. Eval-time shuffled z (z is state-specific, not a constant bias).**
- **Procedure:** at eval, each episode's z sequence is replaced by the z sequence of a different episode (a fixed derangement of episode order, the same for every seed).
- **Statistic:** per-seed SR(Master z) − SR(shuffled z). These are paired episodes.
- **Test:** M2_plain drop > 0.
- **Why it is in the family:** P10 already showed that z = 0 at eval costs 0.19. That could be a "z ≠ 0 bias" effect, and E1c separates the two. If the shuffled-z drop is ≈ 0 while the zero-z drop is large, z works as a learned bias, not as a coordination signal. That would be reported as **against** C2.

## 3. Secondary (reported; no claims beyond description)
- **S1 Probe targets.** These are run beyond arrival order:
  - time-to-conflict of the first pair;
  - the hidden shift h (3 classes);
  - turn combo.
  Run on M2_plain, C_randproj and the VDN Worker last hidden layer (mean over agents, 128-d, same probe). VDN has no global state, so its probe is a floor for "what local observation already gives".
- **S2 z-variance.** Variance of z across episodes at t = 0, against variance within an episode over time, per seed.
- **S3 Per-cell split of eval_id H1.** M2_plain − C_zero_z per cell (18 cells, seed-bootstrap CI each). Reports how many cells have Δ > 0, plus a sign test. This is descriptive: the 18 cells are underpowered individually.
- **S4 Failure taxonomy.**
  - Crashed episodes for M2_plain, C_zero_z, C_randproj and vdn, split by turn combo, by which pair collided (controlled–controlled vs controlled–background), and by h.
  - Each count is reported per arm, normalised per seed.
- **S5 Figures.**
  - P(slow) of each waiting car as a function of the counterfactual offset (−20 … +20 m in 5 m steps), averaged over seeds;
  - z at t = 0 coloured by arrival-order class (2-d PCA of the 4-d z; reported as a visual only, since PCA directions of tanh outputs carry no meaning by themselves; R3's Fig. 4 point).

## 4. Interpretation, fixed now
- **E1a and E1c confirmed on at least one split:** "z carries state-specific, order-relevant information that changes the Workers' yielding in the right direction." This is C2 on SCH (post hoc scenario).
- **E1b confirmed:** the learned Master *selects* order information beyond a random projection.
- **E1c fails (shuffled ≈ Master z):** z acts as a learned bias. P10's H2 then means "z is needed as an input", not "z coordinates". This is reported prominently.
- **Nothing confirmed:** the P10 gain has no identified mechanism, and the paper says so.

## 5. Deviations
Any change is written below with a timestamp before the affected analysis is run on the full set. The smoke test uses **seed 100 of each arm, eval_id only**, to check that the code runs. Its numbers are not read as results.

### 2026-12-03 09:40 (after the seed-100 eval_id smoke, before the full run)
Code: `scripts/analysis/e1_mechanism.py`. Smoke checks passed (recomputed z identical, recomputed Q within 2.4e-7 of the eval Q; pass A success equals P10's eval_id episodes.csv row for row; E1c with the identity permutation reproduces pass A exactly). No smoke number was read as a result.

1. **E1b target unchanged (no switch to the fallback).** `--master-canon` is a fixed quarter-turn rotation of the whole scene (`canon_k` / `canon_gs` in `src/baseline/common.py`); it does not reorder slots, so slot i stays controlled car i and the canonical order does not sort by time-to-centre. The primary target (slot index of the car with the smallest distance-to-centre / speed at t = 0, Euclidean distance to the origin) is kept. The "first car to enter the intersection" target is reported only under S1.
2. **Probe implementation.** scikit-learn is not installed in the project venv (nor system python). The probe minimises the same objective as `LogisticRegression(C=1.0, multinomial, lbfgs)` — Σ cross-entropy + ‖W‖²/2C, unpenalised intercept — on features standardised with the training fold's mean/std, with torch L-BFGS (convex, unique optimum). 5-fold CV = shuffled KFold (fixed seed 0) over episodes within a seed.
3. **Added sensitivity (not in the family):** the 3 reps of a cell (one per h) share the same controlled-car geometry and hence the same E1b label, so episode-level KFold lets a cell appear in train and test. A cell-grouped 5-fold CV accuracy is also reported for E1b. The confirmatory E1b test is the prereg's episode-level CV.
4. **E1a operationalisation.** Decision steps t = 0..10 (0-based; t = 0 is the first action). "Not yet entered" = not arrived and on an incoming lane `o{c} -> ir{c}`. The move is along the car's lane heading (toward the centre on incoming lanes) in raw world metres, then re-scaled with the Master's slot scaling (clip to [-1, 1]); velocity slots unchanged; background slots unchanged. z is recomputed through the learner's own Master input path (episode's canon rotation). Slow / go groups: action 0 = SLOWER (slow), action 1 = FASTER (go) (`highwayenv/custom_action.py`), one action per group. Δ uses the same batched forward for z(s) and z(s⁺ᵢ). S5 P(slow) = fraction of (t, i, j) where the greedy action of j is slow (argmax ties → slow).
5. **E1c details.** One derangement per split (numpy seed 20261203) of the split's episode list (54 / 216), the same for every arm and seed; a donor can be another h of the same cell. E1c is also run on C_randproj and reported descriptively (not in the family).
6. **S1 "time-to-conflict of the first pair"** = the second-smallest time-to-centre at t = 0 (when the two earliest cars can both be at the centre), binned into within-seed tertiles (3 classes) so the same logistic probe applies. S1 also reports the "first to enter" target.
7. **Statistics reporting.** Seed bootstrap (B = 10 000; arms resampled independently, E1c paired within seed). p is the two-sided bootstrap p of `scripts/analysis/compare.py` (as in REPORT_P10); a test is confirmed only if Δ > 0 (the pre-registered direction) and Holm-adjusted p < 0.05. This is at least as strict as the one-sided test.
