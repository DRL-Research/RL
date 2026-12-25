# Analysis plan, 2026-12-25: round DT (evaluation only, no training)

Written before any trained MAPS or QMIX model of the main comparison ran under these conditions. Everything is reported whatever the outcome.
Models: the final MAPS and QMIX models that round NP uses (MAPS 10 / 30 / 20 seeds and QMIX 20 / 30 / 20 seeds at 8 / 10 / 12 cars), and the
scheduler that makes MAPS's training labels (margin 0.25 s, box 11 m). Test episodes: `eval_id` of SC8RW, SC10RW, SC12RW (160 each).

Known beforehand: undisturbed success on these episodes (MAPS 93.9 / 93.7 / 89.0%, scheduler 97.5 / 99.4 / 86.9%) and MAPS's success with late
and lost messages. For debugging, the scheduler ran on 48 training scenarios with 8 cars: 97.9% undisturbed, 91.7 / 85.4 / 64.6% with 1 / 2 / 4
uncontrolled cars, and 56.3 / 83.3 / 89.6% (last command kept) or 79.2 / 100 / 79.2% (IDM fallback) with the roadside failing at 25% / 50% / a
random step. No setting was chosen on test episodes.

## Primary question

**Does MAPS beat the scheduler when 2 cars are uncontrolled?** Asked at 8, 10 and 12 cars (2 of 12 is the case of most interest).

- Success = all cars arrive, the uncontrolled ones too. MAPS minus scheduler, paired over the same 160 episodes, one value per MAPS seed.
- One-sided, alpha 0.025. One-sided seed bootstrap (100,000 draws) and one-sided one-sample t-test over seeds, each with Holm over 8 / 10 / 12.
  Significant only if both pass. The scheduler is deterministic and has no seeds, so this speaks about these 160 episodes. The interval that
  also resamples the 16 scenario templates is reported beside it, and if it includes 0 while the test passes, the text says so.
- Fixed size, read once. No model or seed is excluded. A negative answer is reported as such.

Everything below is descriptive: numbers and intervals, no significance claims.

## Conditions

1. **Uncontrolled cars** (1, 2 or 4). They are driven by the repository's IDM rule (`src/baseline/idm.py`, default settings) and ignore the
   message or command. The other side is not told and sees them as before. The cars are drawn per episode from the episode's seed, the same for
   every method and training seed, and nested (the car for 1 is among those for 2). Also reported: every obeying car arrived; an obeying car
   crashed. An episode ends at the first crash, so a crash between two uncontrolled cars also stops the obeying ones.
   Extra for the scheduler: an informed variant that treats these cars like background traffic with a fixed predicted crossing. Reference: all
   cars driven by the IDM rule. QMIX gets the same conditions.
2. **Roadside failure.** From step t0 on no message arrives (t0 messages did). t0 = 25% and 50% of the typical episode, and a random step per
   episode, uniform from 1 to the typical length minus 1. Typical length = mean steps of the scheduler's successful episodes on training
   scenarios: 17 / 22 / 28, so t0 = 4 / 6 / 7 and 8 / 11 / 14. MAPS: message set to 0, or the last one kept (the rule already used for lost
   messages). Scheduler: every car keeps its last command (the rule of round SD). A command raises or lowers the target speed, so a kept command
   goes on doing so up to 30 or down to 5 m/s. That is a weak fallback, so the scheduler is also reported with all cars falling back to the
   IDM rule. A claim that MAPS degrades more gracefully must hold against the better of the two. QMIX receives nothing and is its undisturbed self.
3. **Safety**, for every condition above. Read at each of the 15 simulation frames per second; reading does not change the episode (tested).
   Time to collision: both cars keep speed and heading, 5 x 2 m rectangles, minimum over pairs. Reported: minimum per episode, share of episodes
   below 1.5 s (all, and successes only), share of time below 1.5 s. On training scenarios nearly every episode of the scheduler falls below
   1.5 s once, because crossing gaps are about 1 m here, so the share of time is the more informative number. Minimum gap: distance between the
   rectangles. Hard braking: a car loses at least 4.5 m/s within one 1 s decision step. One "slower" command costs 4.1 m/s, two in a row 4.8, so
   this marks sustained braking. highway-env's road also has a priority rule that can stop a car for about half a second, for every method
   alike; braking with and without those steps is reported. Failures: turns and relative approaches of the first two cars to collide, as a share
   of collisions and per 1000 pairs of that kind.
4. **Car order.** Three random orders per episode, outputs mapped back: everything the Master reads (its frame follows the new first car), and
   the network's rows only. The attention Master adds a learned embedding to each row, so it is not equivariant by construction. QMIX's cars
   share one network without an index, so their order cannot matter.
5. **Computation time** of the Master per step, one CPU thread, mean and 95th percentile, 8 / 10 / 12 cars. Without simulator or radio delay.

## Change of machine (25 December, 22:10 Israel time, before any evaluation ran)

After five hours in the queue no DT task had started on the cluster. The cluster tasks are cancelled and the whole round runs on one Mac
instead, on copies of the same trained models. Every condition, the undisturbed one included, comes from that machine, so all comparisons stay
within one machine. The undisturbed scores are compared with the ones measured on the cluster, and any difference is reported. Questions,
conditions, tests and the rule of a single read-out are unchanged. The computation-time measurement stays on the cluster.

## MAPS seeds (25 December, 22:15 Israel time, before any evaluation of this round ran)

The later MAPS seeds with the main settings are added: 15 at 10 cars (DS10C) and 10 at 12 cars (DS12C). They ended lower than the first ones, so
leaving them out would favour MAPS. MAPS now has 10 / 45 / 30 seeds at 8 / 10 / 12 cars.

## Files

`src/baseline/disturb.py`, `scripts/cluster/2026-12-25-disturbances.{py,sh}`, `scripts/evaluation/2026-12-25-master-timing.py`,
`scripts/analysis/2026-12-25-disturbances-analyse.py`, `tests/test_eval_disturbances.py`.
