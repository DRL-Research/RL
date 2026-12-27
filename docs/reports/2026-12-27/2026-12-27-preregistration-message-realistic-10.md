# Preregistration, 2026-12-27: does the message help in realistic conditions at 10 cars? (RM10, 100 runs)
Written before any run of it started, and after RW10 and RWD10 were read. It runs only if Gil says yes.

## Why
RW10 (20 seeds per arm) gave MAPS +5.3 points over MAPS without its message in realistic conditions at 10 cars, 95% interval 0.6 to 10.6. It missed the limit after Holm over 3 tests (p 0.026 bootstrap, 0.053 t-test, limit 0.025). RWD10 on the double intersection gave +3.6 and missed it too. This round repeats the 10-car question on the single intersection with more runs. It is planned because the first test failed, and the paper says so.

## Design
- 10 cars, single intersection, Gil's Mac, 12,000 episodes. Settings, training conditions and test episodes are those of RW10; nothing is tuned.
- Arms: `maps_real` and `zero_real` (message set to zero in training and test), 50 new seeds each (5500-5549).
- Only these runs enter the test. RW10's runs are not added.

## Tests (final models, one-sided, alpha 0.025, seed bootstrap and t-test must both pass)
- Primary: MAPS better than `zero_real` in `mix`, 5 draws of the 160 held-out episodes. One test.
- Secondary: the same on the new traffic patterns. One test.
- The interval that also resamples the traffic patterns is printed; if it includes 0 while the test passes, the text says so.
- Described, no tests: no disturbance, and both arms against the scheduler.
- With RW10's spread between seeds, a true gain of 5 points passes in about 87% of repetitions, 4 points in 69%, 3 points in 46%.

## Reading
- Passed: the paper may say that the message helps in realistic conditions at 10 cars on the single intersection, and reports RW10's failed test beside it.
- Not passed: the paper says that this is not shown at 10 cars. No further round on this question.
- The round is read once, when complete: `scripts/cluster/2026-12-26-realistic-more.py --test RM10`, then `--read RM10`.
