# E1 pre-registration: what does the Master's z do? (mechanism on P10 checkpoints)

Written 2026-12-03 ~01:45, **before any E1 analysis code ran on P10 checkpoints**. E1 is eval-only and trains nothing.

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
