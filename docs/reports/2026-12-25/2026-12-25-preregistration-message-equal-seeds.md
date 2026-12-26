# Analysis plan, 2026-12-25: message test at 10 cars, and equal seeds (MC10, EQ8, EQ10, EQ12, WR10; 465 runs)

Written before any run named here was submitted. BGU cluster, cpu128, 12,000 episodes, existing settings, nothing retuned. Each round
is read once, when complete, and reported whatever the outcome.

## MC10: does the message improve final success at 10 cars? (150 runs)
- Why: MAPS ended at 93.7% with 30 seeds (C7) and at 90.8% with 15 fresh ones (DS10C). The gain over the zero-message control was 3.4
  points with the first set and 0.5 with the second. Commands: 5.8 and 2.8.
- 50 new seeds each for MAPS, the zero-message control and go/yield commands. Only these seeds enter the test.
- Two tests per endpoint: MAPS better than the control, MAPS better than commands. Final success is primary, average secondary.
- With a seed deviation of about 4.4 points, 50 against 50 seeds detect a true gain of 2.5 points in roughly 8 of 10 repetitions.
- Reading: if MAPS is not significantly better than the control on final success, the paper does not claim that the message raises final success at
  10 cars. The same rule holds for commands.

## EQ8, EQ10, EQ12: the same number of seeds for every method (295 runs)
- Goal: 20 seeds per method at 8 and 12 cars, 30 per baseline at 10 cars. All existing seeds are kept and pooled with the new ones; none is dropped.
  MAPS has 45 seeds at 10 cars (C7 and DS10C) and all are used. MC10's seeds are added to the paper's estimate for MAPS and the
  control after MC10 is read.
- The earlier results are known, so these are precision top-ups, not independent confirmations. The paper says that seeds were added.
- Families per car count and endpoint: MAPS against the seven baselines (Holm over 7); at 8 and 12 also MAPS against the zero-message control.

## WR10: worst-vehicle reward (20 runs)
- 20 new seeds with the mean reward, against MAPS's 45 seeds. The first test (MR10, on another machine) had p 0.058 on final success; it is not pooled.

Significance everywhere: one-sided, alpha 0.025, Holm within the family, seed bootstrap and Welch both.
Submit: `DATE=2026-12-25 bash scripts/cluster/2026-12-23-submit.sh MC10 EQ8 EQ10 EQ12 WR10`

## Change of 26 December, 21:15 Israel time: no more seeds for MAPPO, IPPO and central PPO (EQ8/10/12 and DD8/10/12)
- Gil approved this after the mock review of draft v13. MAPS leads these three by 15 to 86 points with five seeds each, so more seeds can't change a conclusion.
- Only runs that had not started when the cut reached the cluster (21:00) stay removed: 188. The other 82 had started, so they finish and count: all of EQ8 (20 seeds per method at 8 cars) and most of EQ10 (27 to 28 of 30 seeds at 10 cars).
- At 12 cars and on the double intersection the three keep their five seeds. This is an exception to the rule of equal seeds, and the paper says so.
- No score of EQ or DD had been read. Tests, families and Holm corrections stay as planned.
