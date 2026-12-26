# Analysis plan, 2026-12-26 evening: rounds RZ12, RW10 and RWD10, realistic conditions beyond RW12

Written and pushed before any run of these rounds started. They run only if Gil says yes.

## Why
RW12 found MAPS ahead of the scheduler (+13.8) and of QMIX (+11.5) at 12 cars on the single intersection when all conditions act together. Two questions are
open: does the message itself help there, and does the result hold at another size and on another road? All conditions, ranges, settings and rules
are those of `2026-12-26-preregistration-realistic.md`; nothing was tuned.

## Known before
RW12's scores, all of them, among them the 20 `maps_real` models that RZ12 uses again. SD and DT: at 10 cars and in ideal conditions the scheduler is far ahead of
MAPS (99.4 against 92.7), so RW10 is a harder case than RW12. The scheduler of the double intersection has not been scored in these conditions, except for a
20-episode trial of the code on validation scenarios (55%).

## Rounds (140 runs, Gil's Mac, 12,000 episodes, 20 new seeds per arm)
| round | cars, road | arms | seeds |
|---|---|---|---|
| RZ12 | 12, single | `zero_real` (MAPS with its message set to zero in training and test); against RW12's `maps_real` | 4900-4919 |
| RW10 | 10, single | `maps_real`, `qmix_real`, `zero_real` | 4920-4939 |
| RWD10 | 10, double | the same three; labels from the scheduler of that road (margin 1.0, as in D10) | 4940-4959 |

On the double intersection a car that nobody controls yields by the IDM rule at the junction ahead of it.

## Tests (final models, one-sided, alpha 0.025, seed bootstrap and t-test must both pass)
- **Primary, `mix`, 5 draws of the 160 held-out episodes.** RZ12: MAPS better than `zero_real` (1 test). RW10 and RWD10: MAPS better than the scheduler, than
  `qmix_real`, and than `zero_real` (Holm over 3 in each round).
- **Secondary, `mix` on the new traffic patterns:** the same comparisons in RZ12 and RW10. The double intersection has no such pool.
- The interval that also resamples the traffic patterns is printed beside each; if it includes 0 while the test passes, the text says so.
- Described, no tests: `mild`, each condition alone, no disturbance, `zero_real` against the scheduler, and at 10 cars the models trained in ideal
  conditions (from the cluster) under `mix`. There are no such models for the double intersection on the Mac, and the paper says so.

## Reading
- The paper says "the message helps in realistic conditions" only for the setups where MAPS beats `zero_real`.
- It says "MAPS holds up where the scheduler breaks" only for the setups where MAPS beats the scheduler, and names those where it does not.
- Each round is read once, when complete. All results are reported.

Code: `scripts/cluster/2026-12-26-realistic-more.py`, `src/baseline/realworld.py` (junction ahead), `src/baseline/di_sched.py` (both boxes know the uncontrolled cars).
