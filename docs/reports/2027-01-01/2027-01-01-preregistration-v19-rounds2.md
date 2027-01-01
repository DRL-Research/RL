# Preregistration: second batch for the comments on v19 (350 runs)

Written on 2027-01-01, before any of these runs and before any result of the first batch. Gil approved the plan at 21:48 Israel time and allowed the grid as a new environment (instead of a
second simulator). Everything runs on Gil's Mac after the first batch, on fresh seeds, with all methods of a comparison trained there.
Script: `scripts/cluster/2027-01-01-v19-rounds2.py`. All tests: one-sided, alpha 0.025, bootstrap over seeds and t-test must both pass, Holm within a family. Each round is read once and
reported whatever it shows. No setting is tuned.

## GRR12: the grid of one-way lanes (16 junctions), 12 cars, realistic conditions, seeds 7300-7319, 100 runs
Question: does a third road layout repeat what the two others show? Conditions and training are those of the single and double intersection.
- Family *copying* (Holm over 2): copying beats the scheduler; copying beats copying without the message.
- Family *reward* (Holm over 2): MAPS beats QMIX; MAPS beats central control.
- Described: all methods against the scheduler, in realistic and in ideal conditions.

**MAPS and central control use the yield label only here** (`--aux-target sched`). The second label, arrival order, measures the distance to the centre of the map, which on a grid is not the
next junction. Known before this was written: a first look in ideal conditions (3 seeds, 29 December; scheduler 84.4, copying 81.2, central control 59.0, MAPS with both labels 58.3,
QMIX 56.9) showed that MAPS does not lead there. That look led to this change, and the paper must say so. The scheduler solves 48.1% of one draw of the 160 validation episodes in
realistic conditions. No model has been trained on the grid in these conditions, apart from two 12-episode checks that the code runs.

## MXS: one model for 8, 10 and 12 cars, ideal conditions, seeds 7320-7339, 100 runs of 12,000 episodes
MAPS, copying, central control, QMIX and CommNet, each trained on a mixture of the three sizes.
- Two families, for the usual and for new traffic patterns (Holm over 3 each): on the average of the three sizes, MAPS beats QMIX, central control and CommNet.
- Described: each size alone, and copying.
Known: in an earlier round on the cluster (10 seeds, other methods absent) MAPS led QMIX on the usual patterns.

## GRI12: the grid in ideal conditions, seeds 7340-7359, 100 runs
- One family (Holm over 2): MAPS with the yield label only beats QMIX and central control (same label).
- Described: what the second label does on the grid (MAPS with both), and copying.

## LW12: weight of the label losses, 12 cars, ideal conditions, seeds 7360-7369, 50 runs
Weights 0.1, 0.3, 1 (used everywhere), 3 and 10. Described only. The weight used in the paper does not change after this, whatever it shows.

## What the paper does with it
- The grid goes into the paper as the third layout, with all methods of GRR12 and GRI12, also if MAPS or copying do not lead.
- MXS replaces the statement on mixed sizes, with its new baselines. If MAPS does not beat one of them, the claim is limited to the others.
