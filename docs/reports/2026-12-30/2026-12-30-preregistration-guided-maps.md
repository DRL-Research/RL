# Preregistration: guided MAPS, rounds GA10 and GA12 (written before any of the 64 runs)

Approved by Gil on 2026-12-29 (these 64 runs only). Everything here uses the tuning scenarios (`tune_train`) and the validation
episodes (`eval_val`). No test episode is touched, and no number from these rounds goes into a results table of the paper.

## Why
Copying the scheduler with MAPS's own networks beats MAPS in several settings (realistic, 10 cars: +7.4 points; ideal, 8 and 10 cars:
+4.2 and +3.8). Copying is limited by its teacher; learning from reward is not. **This method was designed after seeing those results**,
and the paper must say so.

## Method
MAPS unchanged (reward loss, message, label losses), plus a loss on each car's two action values: the scheduler's action must lead the
other by a margin m (the large-margin loss of DQfD, Hester et al. 2018), times a weight that moves linearly from W to F over N training
episodes. The scheduler drives at the start, with a share that falls from 1 to 0 over the first 450 episodes, exactly as in the copying arm.
Flags `--guide-weight W --guide-final F --guide-episodes N --guide-margin m`. After fading to 0 the update equals MAPS's (tested).

## Rounds (12,000 episodes, 4 seeds per arm, all arms of a round on the same seeds)
| round | cars, training | teacher | seeds | arms | runs |
|---|---|---|---|---|---:|
| GA10 | 10, all realistic conditions | the scheduler | 6600-6603 | maps, copy, guided_0-5 | 32 |
| GA12 | 12, no disturbances | wrong in 20% of the scenarios' plans (as in round WT12) | 6610-6613 | maps, copy, guided_0-5 | 32 |

| setting | W | F | N | m |
|---|---:|---:|---:|---:|
| guided_0 | 1 | 0 | 6,000 | 0.1 |
| guided_1 | 1 | 0 | 12,000 | 0.1 |
| guided_2 | 0.3 | 0 | 12,000 | 0.1 |
| guided_3 | 1 | 0.1 | 6,000 | 0.1 |
| guided_4 | 1 | 0.3 | 6,000 | 0.1 |
| guided_5 | 1 | 0.1 | 6,000 | 0.5 |

Both rounds train and are evaluated on Gil's Mac.

## What is read
- GA10: final success on the 160 validation episodes under all realistic conditions, mean of 5 independent draws (`mix0`-`mix4`).
- GA12: final success on the 160 validation episodes without disturbances.
- For each setting, its room to the limits: the smaller of (its GA10 mean - copying's GA10 mean + 1) and (its GA12 mean - MAPS's GA12 mean + 2).
- The one setting with the most room is chosen, for both cases together. No setting per case.

**Gate: PASS if the chosen setting's room is at least 0**, so at most 1 point below copying with the good teacher and at most 2 points
below MAPS with the wrong teacher.
- PASS: Gil decides on the remaining runs, with fresh seeds and the chosen setting fixed.
- FAIL: no further tuning of this method. The paper then presents one network with two trainings, and the failed attempt is reported in the appendix.

`python scripts/cluster/2026-12-30-guided-maps.py --read` computes this and refuses while any run is missing.

## Limits, stated in advance
- Four seeds are few, and the best of six settings looks better than it is. The gate is a decision rule, not evidence: no significance is claimed.
- MAPS's total tuning grows by these six settings; the paper's tuning table must count them.
- Before fixing the settings, four short runs (10 cars, seed 90001, tuning scenarios, no disturbances, about 450 to 700 of 12,000 episodes:
  MAPS, W 1 with m 0.1, W 1 with m 0.5, W 0.3 with m 0.1) were made on another machine, only to see the size of the losses. With m 0.1 the
  copying loss was about 0.02 and the reward loss 0.01 to 0.05, so weights of 0.3 to 1 are of the same order. No final success was seen.
