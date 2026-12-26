# Analysis plan, 2026-12-25 evening: rounds that answer a critical review

Written before any run named here was submitted. 12,000 episodes, final success (`id_12k`) primary, average success (`auc_id`) secondary.
Cluster rounds on cpu128. Every round is read once, when complete, and reported whatever the outcome.
Significance: one-sided, alpha 0.025, Holm within the family, seed bootstrap and Welch both, unless stated.

## Known beforehand, and a change to earlier plans
- DS12C trained MAPS's main settings on 10 new seeds at 12 cars: 83.1% final success, against 89.0% for the 20 seeds of C8. No setting
  differs. DS10C showed the same direction at 10 cars (90.8 against 93.7%). The published estimates were therefore probably too high.
- EQ12, QL12 and OB12 now compare against all 30 seeds of MAPS (C8 and DS12C), not the 20 higher ones. No run of these rounds had
  finished. Only `sources` changed in their plans. A read-out made with the old list is replaced by one with the new list.

## MC12: do the message and the method help at 12 cars? (150 runs)
- 50 new seeds each for MAPS, the zero-message control and QMIX. Only these seeds enter the tests. Built like MC10.
- Two tests per endpoint: MAPS better than the control; MAPS better than QMIX.
- If a test on final success fails, the paper does not make that claim at 12 cars. The paper's estimate at 12 cars uses all seeds.

## DZ10, DZ12: does the message help on the double intersection? (40 runs)
- 20 seeds of the zero-message control at each size, against MAPS's 20 (D10 / D12 and DD10 / DD12). One test per size and endpoint. The
  read-out waits for DD10 / DD12. Ten of the MAPS seeds are known. MZ8 answers the same question at 8 cars on another machine.

## DC12: design choices at 12 cars (60 runs)
- 20 seeds each: one shared message; no labels; message renewed every four steps. MAPS (30 seeds) against each, Holm over 3.

## IM10, IM12: why learn from rewards at all? (40 runs)
- The same networks and label losses, but the TD loss is replaced by copying the scheduler's action, with the learner driving and the
  scheduler labelling (DAgger). No reward is used. 20 seeds per size.
- Test: MAPS (45 and 30 seeds) better. If it is not, the paper says that copying does as well. The opposite direction is reported with its
  interval; no claim is made from it.

## WT12: can MAPS do better than a teacher that makes mistakes? (40 runs, Gil's Mac)
- The scheduler gets a fixed table of wrong decisions, by car row and distance, 20% of the cells, drawn from the training seed. The same
  situation is always labelled wrongly, so a faithful copy repeats the mistakes. On training scenarios this teacher solved 53.5% (38 to 71%).
- Arms, same 20 seeds and so the same 20 teachers: MAPS with decision labels only (no arrival-order labels, so every label comes from the
  weak teacher); and the same networks trained only to copy that teacher.
- Tests, paired by seed, Holm over 2, bootstrap and paired t both: MAPS better than its own teacher; MAPS better than the copy.
- Reading: the first alone could come from averaging out mistakes; the second shows what the reward adds. Neither says that MAPS beats the
  intact scheduler.

## HMT, CPT, CQT: tuning three new baselines (72 runs)
- HAMMER (12 settings, as many as CommNet and TarMAC had), COPA with its variational objective (6), and a central network that picks every
  car's action, trained like MAPS (6). 3 seeds each, tuning scenarios, scored on validation episodes, 10 cars, single intersection.
- Chosen: highest average validation success over the four checkpoints, ties by the final one, the rule of the older methods.
- The test rounds with the chosen settings get their own plan before they start: 20 / 30 / 20 new seeds at 8 / 10 / 12 cars.

## OB8/10/12 and OD8/10/12
- As planned in `2026-12-25-preregistration-double-old-fleets.md`, with the settings OBT chose: social_attention_2, ma_ga_ddpg_4,
  vn_maddpg_2, coma_5. No COMA setting got beyond 9.7% final validation success; this is reported with the result.

Submit: `DATE=2026-12-25 bash scripts/cluster/2026-12-23-submit.sh MC12 HMT CPT CQT DZ10 DZ12 IM10 IM12 DC12 OB8 OB10 OB12 OD8 OD10 OD12`

## Notes on WT12, 26 December, before its read-out

- Runs that started after 14:18 Israel use a faster simulator (577478c5f, `src/fastsim.py`). It gave bit-identical episodes and weights for both WT12
  arms on the same machine, so the round stays one round.
- While checking that the round was healthy, the last log line of 9 unfinished runs was printed, with their training arrival over the last 100 episodes.
  These are not evaluation scores and nothing was changed because of them.

## Change to MC12, 26 December, before any of its runs started: the whole round runs on Gil's Mac

- Reason: time. With the faster simulator the Mac finishes it in about half a day, while no task of it had started on the cluster. Seeds, arms, settings, tests
  and rules stay as written. All three arms run on the same machine, and the cluster array stays on hold. If a task of it has started on the cluster by the time
  of the hold, this change is void and the round stays there.
- "The paper's estimate at 12 cars uses all seeds" no longer holds, because runs of the two machines are not pooled. The paper gives the cluster's estimate and MC12's
  side by side, and the claims at 12 cars rest on MC12's tests.
