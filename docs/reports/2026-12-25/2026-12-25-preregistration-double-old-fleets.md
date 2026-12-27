# Analysis plan, 2026-12-25: double intersection, four older methods, late messages, larger fleets

Written before any run named here was submitted. 12,000 episodes, existing settings, nothing retuned. Cluster rounds on cpu128. Every
round is read once, when complete, and reported whatever the outcome. Final success (`id_12k`) is primary, average success (`auc_id`) secondary.

## DD8, DD10, DD12: equal seeds on the double intersection (345 runs)
- 20 seeds for MAPS and each of the seven baselines: 10 new for MAPS, 15 new per baseline, pooled with D8, D10 and D12. No old seed is dropped.
- The earlier results are known, so these are precision top-ups, not independent confirmations. The paper says that seeds were added.
- Per car count and endpoint: MAPS against the seven baselines, Holm over 7.

## OB8/10/12 and OD8/10/12: COMA, VN-MADDPG, MA-GA-DDPG, Social-Attention (280 + 240 runs)
- Settings: the ones that OBT chooses (tuning screen at 10 cars on the single intersection), the same for every car count and road.
- Seeds per method: 20 at 8 and 12 cars, 30 at 10 cars, 20 on the double intersection. MAPS: all its seeds with the main settings.
- Replaces the 10-seed plans in `2026-12-24-preregistration-sizes-old-baselines.md`, which were never written or submitted.
- Per car count, road and endpoint: MAPS against the four methods, Holm over 4. Plans are written after OBT is read (`old`).
- OB8 needs EQ8's MAPS seeds and OD8/10/12 need DD8/10/12's; the read-out waits until those rounds are complete.

## LC10: MAPS trained with late and lost messages (20 runs)
- Every training episode draws a delay of 0, 1 or 2 steps and a loss rate between 0 and 50% (`--z-train-latency 2 --z-train-loss 0.5`).
- Tests: better than the main MAPS (C7, 30 seeds) with messages 2 steps late, and with 50% lost. One-sided, alpha 0.0125 each.
- Described, not tested: normal conditions, 1 step late, 25% lost. A loss under normal conditions is reported next to any gain.

## QL10, QL12: do the labels and MAPS's training settings explain the lead? (40 runs, added before submission)
- LB10 and LB12 gave QMIX the labels but kept QMIX's own training settings. Here QMIX gets the labels and MAPS's settings (learning rate,
  target update, batch size, four updates per episode), so only the Master and its message are missing. 20 seeds at 10 and at 12 cars.
- Test: MAPS (all its seeds with the main settings) better. If it is not significant at a car count, the paper does not claim that the
  message, rather than labels and settings, explains the lead there.

## FL14, FL16: larger fleets (120 runs)
- MAPS and QMIX trained at 14 and at 16 cars, and both trained on 8, 10, 12 and 14 cars together and tested on 16, which they never saw. 20 seeds each.
- Tests: MAPS better than QMIX at 14; at 16, separately for training at 16 and for mixed training (Holm over 2).
- They start only if the scenario pools exist and the hand-built scheduler, which gives the training labels, solves at least 85% of the
  configurations at that size (the rule used for the double intersection). Otherwise we decide first.

## MZ8: does the message help on the double intersection? (40 runs, Gil's Mac)
- MAPS against the zero-message control, 8 cars, 20 seeds each, both trained on the Mac and never pooled with cluster runs. 8 cars because
  those runs are the shortest. One test per endpoint. Read once all 40 are complete, over as many nights as it takes.

Significance everywhere: one-sided, alpha 0.025 unless stated, Holm within the family, seed bootstrap and Welch both.

## Change of 26 December, before any run of these rounds started: WR10 and DC12 are dropped

- WR10 (worst-vehicle reward, 20 runs) and DC12 (design choices at 12 cars, 60 runs) are not run, to free machines for rounds in realistic
  conditions. Decided by Gil. No score of any of these runs existed. For a few hours COMA was out of the OB and OD plans too; Gil keeps it, so
  OB and OD stand as first written, Holm over 4 included, last in the queue.

## Change of 27 December, before any run of FL14 started: FL14 moves to the Mac

- The 14-car scenario check is run on Gil's Mac, because the cluster has no free place for it. The rule stays: the scheduler must solve at least 85%.
- If it passes, all 40 runs of FL14 (20 seeds each of MAPS and QMIX) are trained on the Mac, instead of the cluster's cpu128 nodes. Nothing else changes, and
  none of them is pooled with cluster runs. If the cluster repeats the check later, the Mac's result counts.
- FL16 and the mixed training are not run: the 16-car scenarios could not be built (4 of 64 recorded plans never succeed on replay).
