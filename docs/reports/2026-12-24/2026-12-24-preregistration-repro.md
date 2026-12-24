# Plan, 2026-12-24: does the code reproduce the paper's numbers? (RP8, RP10, RP12; 6 runs)

Written before any job named here was submitted.

- **Why.** Reviewer vkDr doubted that the supplied code matches the paper.
- **Runs.** MAPS (`q_both`) and tuned QMIX, the first seed of each main round: C9 seed 120 (8 cars), C7 seed 70 (10), C8 seed 100 (12).
  Same flags, seeds, configurations, library versions and CPU type (cpu128) as the originals, trained and evaluated again from the
  current code of this branch, which contains every later addition.
- **Reading.** Success at 2k / 4k / 8k / 12k episodes on the held-out configurations, and at 12k on validation. Reproduced means that
  all five rates are identical. Any difference is reported with its size and its cause is looked for; no run is replaced.
- **Condition.** The released package must keep `src/`, `highwayenv/`, `scripts/training/` and `scripts/eval_job.py` as they are at
  this commit. If any of them changes, these runs are repeated.
- These runs are not added to any reported average.

Submit: `DATE=2026-12-24 bash scripts/cluster/2026-12-23-submit.sh RP10 RP12 RP8`
