# Analysis plan, 2026-12-26: round RW12, realistic conditions (12 cars, single intersection)

Written and pushed before any run of this round started.

## Question
The hand-built scheduler is made for an ideal world. Does MAPS do better than it in realistic conditions, if MAPS may train in them? The same
question against QMIX, which trains in them too.

## What is already known
- MAPS trained in ideal conditions, 12 cars: level with the scheduler undisturbed; better with commands 1 or 2 steps late and with 25% or 50% lost
  (SD); not better with sensor noise (SD) or 1 to 4 uncontrolled cars (DT; clearly worse with 1 or 2). The conditions below are the ones already
  used in ER, SD and DT, at their usual levels, not new ones chosen because the scheduler fails in them. Two of the five go against MAPS so far.

## Training (40 runs, Gil's Mac, 12,000 episodes, never pooled with cluster runs)
- `maps_real` and `qmix_real`: the main settings of each method, untouched, plus these conditions, drawn anew for every training episode:
  - sensor noise: one level per episode, uniform between 0 and (2 m, 1 m/s), on what the Master and the Workers read;
  - car dynamics: each car's acceleration gain times U[0.5, 1.5];
  - 0, 1 or 2 uncontrolled cars, driven by the IDM rule, unknown to the policy, left out of the team value and of the labels;
  - messages: 0, 1 or 2 steps late and a loss rate from U[0, 50%] (MAPS only; QMIX sends nothing).
- MAPS's labels: the scheduler's decision in the true state, told which cars are uncontrolled, for the step in which the message is used. This is
  expert knowledge in training only; at test time MAPS gets what the scheduler gets. Nothing was tuned for these conditions.
- Seeds 4860-4879 for both arms, new. No exclusions. One step is one second.

## Test
- `mix`: every episode draws all five at once from the ranges above. 160 episodes of `eval_id` (SC12RW) x 5 draws. The noise level, cars, gains, delay
  and lost steps come from a generator seeded with the episode and the draw, so all methods and seeds meet the same ones. The scheduler's commands pass
  the same channel as MAPS's messages; a car that receives nothing keeps its last command. The scheduler is not told about any condition, and
  the paper says so.
- **Primary family, final models, one-sided, Holm over 2, alpha 0.025:** `maps_real` better than the scheduler; `maps_real` better than `qmix_real`.
- **Secondary family, same rule:** the same two on the 24 new traffic patterns of round NP (960 episodes, 1 draw) under `mix`.
- Significant only if the seed bootstrap (100,000 draws) and the t-test (one-sample against the scheduler, Welch against QMIX) both pass. The interval
  that also resamples the scenario templates is printed beside each, and if it includes 0 while the test passes, the text says so.
- Described, no tests: `mild` (half of every range), each condition alone at the ends of `mix` (2 draws), no disturbance at all, and the models trained in
  ideal conditions (30 MAPS and 20 QMIX seeds, trained on the cluster) under `mix`, `mild` and the new patterns. All are reported, including any where MAPS loses
  and any price MAPS pays in ideal conditions.
- Everything runs on the Mac and is read once, when all 40 models and 1,452 evaluations are complete.

## Reading
- Both primary tests pass: the paper may say that MAPS, trained in realistic conditions, does better there than the scheduler and QMIX.
- The scheduler test fails: no claim beyond late and lost commands. This is reported as such.

Code: `src/baseline/realworld.py`, `tests/test_realworld.py`, `scripts/cluster/2026-12-26-realistic.py`; checked on toy models and validation scenarios only.
