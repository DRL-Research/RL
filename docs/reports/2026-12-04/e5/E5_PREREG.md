# E5 pre-registration: rule-based infrastructure baselines (AIM/FCFS, fixed-time light)

Written 2026-12-04 ~02:45, before any tuning or evaluation run on eval_val / eval_id / eval_all.
Reviewer R-7 (R1): "compare to centralized intersection management (AIM)". Eval-only; no training.

## Baselines
All rules act through the same binary action as every learner: 0 = SLOWER (target speed −5 m/s,
floor 5 m/s, so a car can never stop), 1 = FASTER (target +5 m/s, cap 30 m/s), once per 1 s step
(`highwayenv/CustomControlledVehicle.py`). Background cars obey no rule (constant-velocity,
straight-line `Vehicle`, as in the env). Same-lane safety overrides are shared by (a) and (b):
FOLLOW (slower vehicle ahead within 15 m → SLOWER) and REAR (faster vehicle closing from behind
within 25 m while the rule says SLOWER → FASTER; from `scripts/diag_fcfs.py`). These two gaps are
fixed, not tuned.

**(a) AIM/FCFS reservation manager** — `src/baseline/fcfs.py`.
* Information: exactly the Master's 25-D global state `gs` (controlled slots + background slots,
  [x, y, vx, vy]). It does **not** see the hidden shift h of SCH directly, only its effect on the
  background cars' positions — the same as the Master. It does not see routes / turn intents or
  controller target speeds.
* Conflict zone: one tile |x|,|y| ≤ B (AIM with a single tile, because turns are unobservable).
  Every path is assumed to sweep the whole box (length 2B + 5 m).
* Reservation table, rebuilt every step (receding horizon): background cars' exact straight-line
  box intervals first (immovable, absolute priority); controlled cars inside the box reserve their
  remaining occupancy and always GO; approaching controlled cars are processed FCFS (already
  granted cars first, then by predicted GO-plan box-entry time, ties by slot). A car is granted iff
  its GO-plan interval keeps ≥ `margin` s separation from every reserved interval of a car on a
  different approach arm. Granted cars GO and keep the grant unless a background car conflicts.
  Cars without a reservation slow down (SLOWER) and post a soft reservation
  [entry if it yields one step, exit if it crawls] because they cannot stop.
* Prediction of controlled cars: 1-D rollout of the env's speed controller (τ = 0.6 s, ±5 m/s per
  decision) from the current speed and distance to the box edge.
* Tuned parameters: `margin` ∈ {0.25, 0.75, 1.5} s × `box` B ∈ {11, 14, 18} m (9 combos).

**(b) Fixed-time 2-phase light** — `src/baseline/traffic_light.py`.
N–S green for `split·cycle` s, then E–W green for the rest, starting with N–S at step 0. An
approaching car outside the box goes FASTER iff its axis is green and its predicted GO-plan box
entry falls before the green ends; otherwise SLOWER. Inside the box / past the centre: FASTER.
Tuned: `cycle` ∈ {6, 10, 16} s × `split` (N–S share) ∈ {0.35, 0.5, 0.65} (9 combos). Box 11 m
(the env's geometric box).

**(c) Existing "IDM" rule** (`src/baseline/idm.py`; despite the name it is an ETA-to-centre FCFS
yield rule with P2-tuned headway 1.5 s). Reference only; also re-run here on all four
(layout, split) cells with the same runner as a reproduction check against `results/IDM_SCH`
(eval_id SCH: SR 72.2%).

## Tuning (disclosed)
Once, on **SC eval_val** (18 configs × 1 episode; configs are part of id_train, disjoint from the
eval_id configs), for (a) and (b) separately. Selection: max SR, then min collision rate, then min
ATT, then grid order (listed above, margin/cycle outer). The selected values are applied unchanged
to SC and SCH, both splits. Output: `results/E5/tune/<rule>/tune.json`.

Development before this prereg (bug-fixing / sanity only): smoke runs on a scratch manifest made
from SC / SCH **tune_train** configs (36 configs; not eval_val, not eval_id configs, but they are part
of eval_all) with untuned parameters. Results seen: FCFS (margin 0.75, B 11) SR 0.92 (SC, 36 ep),
0.90 (SCH, 108 ep); light (cycle 10, split 0.5) 0.67 / 0.75; IDM 0.67 / 0.68. The design above is exactly the
one that produced these numbers; nothing was changed after seeing them.

## Evaluation
* Layouts: SC and SCH. SCH-egof is identical for the rules (they ignore the Worker obs frame,
  like IDM), so SCH eval_id fills the SCH-egof† column.
* Splits: eval_id and eval_all, the same manifests / env seeds as P5 (SC), P6 (SCH), P10 (SCH-egof),
  run through `scripts/eval_job.py`'s baseline loop (deterministic policy: SC 1 rep per config →
  18 / 72 episodes; SCH one rep per hidden value → 54 / 216 episodes).
* Metrics (RESULTS_TABLE definitions): SR (all controlled cars arrive, no crash), collision %,
  timeout %, ATT = mean per-vehicle arrival step over the rule's own successful episodes.
* Rules are deterministic → one run each; 95% Wilson CIs over episodes for SR and collision %.
* Comparison: learners' SR as mean ± sd over seeds from `docs/knowledge/RESULTS_TABLE.md` (eval_id)
  and computed from the learners' `eval_all_trained/episodes.csv` (P5 SC, P6 SCH) and
  `results/P10/analysis.json` table (SCH-egof eval_all). A rule's Wilson CI vs a learner's seed mean is
  descriptive (different variance sources), not a formal test.
* Reporting commitment: if the FCFS manager beats every learner, the report says so plainly.

## Outputs
`results/E5/<rule>/<layout>/<split>/{episodes.csv, eval.csv, DONE, config.json}`,
`docs/reports/2026-12-04/e5/REPORT_E5.md`, optional `paper_table_with_rules.md` (RESULTS_TABLE.md is
not modified).
