# Preregistration: tests of finished models for the comments on v19

Written on 2027-01-01, before any of these evaluations. Approved by Gil on 2027-01-01 at 21:48 Israel time (items 6, 9, 10 and 13 of the plan for the v19 comments).
Script: `scripts/cluster/2027-01-01-v19-tests.py`, scheduler: `src/baseline/delay_sched.py`. 2,508 evaluations, no training, on Gil's Mac, after the training rounds of
`2027-01-01-preregistration-v19-rounds.md`. All models were trained on that Mac.

## The delay-aware scheduler
Every command is stamped for K steps later and the car carries it out then. The scheduler predicts the state K steps ahead from the commands it has already sent, and applies its
unchanged rule to that state. Two versions: `sched_plan2` always plans for 2 steps, the largest delay of the realistic conditions; `sched_known` is told the real delay of
each episode, which no roadside unit knows, so it is an upper bound. No setting was tuned. Before this was written, both were run once on 80 *validation* episodes per condition (12 cars):
with a fixed delay of 2 s the original solves 50%, both new ones 65%; in all conditions together 57.5% against 60%. Nothing was changed after that.
Gil had ruled such a scheduler out on 26 December. He approved this plan, which brings it back because the professor and any reviewer will ask for it.

## Tests (one-sided, alpha 0.025, Holm within a family, bootstrap over seeds and t-test must both pass)
1. **Delay-aware scheduler, all conditions, usual patterns (3 tests):** MAPS at 12 cars (RW12), copying at 10 cars (IZ10), copying at 10 cars on the double intersection (IZD10), each
   against `sched_plan2`.
2. **The same on new traffic patterns (2 tests):** 12 and 10 cars, single intersection.
3. **New traffic patterns, 12 cars, no disturbances (3 tests):** MAPS (MC12, 50 seeds) against central control, COPA and HAMMER (20 seeds each).

If a test of family 1 fails, the paper says for that setting that the lead over the scheduler comes from the scheduler's ignorance of the delay, and claims no lead over a scheduler
that plans for it. The results against `sched_known` are reported next to it in any case.

## Described, no tests
- Success against a fixed delay of 0 to 4 s, 12 cars, with only the delay and with everything else drawn as in the main test: MAPS, copying, central control (all trained in realistic
  conditions with delays up to 2 s, so 3 and 4 s were never seen), the three schedulers, and QMIX, which uses no channel.
- One disturbance at a time for central control, COPA, HAMMER and copying, 12 cars.
- HighwayEnv's own right-of-way rule on and off, for MAPS, copying, central control, QMIX and the scheduler, 20 seeds each. None was trained without the rule. Known already:
  the scheduler alone solves 91.2% without it and 86.9% with it.
- Travel time over episodes that both methods of a pair solve.
- WT12: how often MAPS and the copy do what their flawed teacher says, when it is right and when it is wrong.

## Not possible on this Mac
COMA, VN-MADDPG and MA-GA-DDPG, and the 8- and 10-car models trained in ideal conditions, are on the cluster, so their runs on new patterns wait until the cluster may be used.
The single-disturbance HAMMER models are those of its final setting (HR12).

Everything is read once, when complete, and every outcome is reported.
