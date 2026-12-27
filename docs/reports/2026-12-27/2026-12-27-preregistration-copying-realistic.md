# Preregistration, 2026-12-27: is copying the scheduler enough in realistic conditions? (IMR12, 20 runs)
Written after IM10 was read and before any run of this round started.

## Why
IM10 (10 cars, ideal conditions): the same networks trained only to copy the scheduler reach 96.5% final success, MAPS 92.7% (difference -3.8, 95% interval -5.2 to -2.5). There the scheduler itself reaches 99.4%, so it is a very good teacher. The paper reports this. The open question is whether copying is also enough in realistic conditions, where the scheduler itself does worse (58.5% at 12 cars in RW12, MAPS 72.3%). IMM12 does not answer it, because it is trained and tested in ideal conditions.

## Design
- 12 cars, single intersection, Gil's Mac, 12,000 episodes, 20 new seeds (5600-5619). Nothing is tuned.
- Arm `imitate_real`: `maps_real` of RW12 with `--imitate sched`: same networks, message, label losses, noise, dynamics, uncontrolled cars and message channel, but the loss on the reward is replaced by copying the scheduler. The cars act on the message they hold, and the target is the scheduler's action, from the true state, for the step in which they act. This is the most favourable teacher we can give: it sees no noise and no delay.
- Compared with RW12's 20 MAPS models, as in RZ12 and CMR12. RW12's scores are known.

## Tests (final models, one-sided, alpha 0.025, seed bootstrap and t-test must both pass)
- Primary: MAPS better than `imitate_real` in `mix`, 5 draws of the 160 held-out episodes. One test.
- Secondary: the same on the new traffic patterns. One test.
- Every difference is printed with its two-sided interval, so a copy that beats MAPS is seen and reported. Described: ideal test conditions, and both against the scheduler.

## Reading
- Passed: the paper may say that at 12 cars in realistic conditions learning from the reward adds something over copying the scheduler.
- Not passed: the paper says that this is not shown, and does not present learning from the reward as the reason for MAPS's robustness.
- Interval fully below zero: the paper says that copying is better there too, and the method section must be rethought before submission.
- Read once, when complete: `scripts/cluster/2026-12-26-realistic-more.py --test IMR12`, then `--read IMR12` (needs MAPS_RW12). No further round on this question.
