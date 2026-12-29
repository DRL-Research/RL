# Preregistration, 29 December 2026: the cells of the paper that are still empty, and two more tuning rounds for HAMMER
Written on 29 December, about 00:45 Israel time, before any run of these rounds started. Gil asked for all of them on 29 December at 00:08.
Plans: `scripts/cluster/2026-12-29-make-plans-gaps.py`. Tests are one-sided at 0.025; seed bootstrap and Welch t-test must both pass, with Holm inside a round, unless said otherwise. Two-sided intervals are printed for every difference, so a method that beats MAPS is seen and reported. Mac and cluster runs are never pooled or compared. Each round is read once, when complete. Nothing is retuned for a setting after its scores are seen, and every round is reported whatever its outcome.

## Rounds
| Round | Where | Setup | New runs | Compared with |
|---|---|---|---:|---|
| CD8, CD10, CD12 | cluster | double intersection, ideal: COPA and central control | 3 x 40 | the 20 MAPS seeds of DD8/10/12 |
| IM8 | cluster | single, 8 cars, ideal: copying the scheduler | 20 | the 20 MAPS seeds of EQ8 |
| CMM12 | Mac | single, 12 cars, ideal: COPA and central control (HAMMER moves to HM12, see below) | 40 | MC12's first 20 MAPS seeds |
| QT12 | Mac | tests only: the 50 QMIX models of MC12, trained in ideal conditions, tested in realistic conditions | 0 | RW12's 20 MAPS seeds |
| QT10 | Mac | the same at 10 cars, with new QMIX models trained in ideal conditions | 40 | RM10's 50 MAPS seeds |
| QTD10 | Mac | the same at 10 cars on the double intersection | 20 | RWD10's 20 MAPS seeds |
| CR10, CRD10 | Mac | 10 cars, single and double, trained and tested in realistic conditions: COPA, central control, copying the scheduler | 2 x 60 | the 20 MAPS seeds of RW10 and RWD10 |
| HMT3, HMT4 | Mac | tuning rounds for HAMMER, 10 cars, tuning scenarios and validation episodes only | 36, then at most 24 | nothing |
| HM12, HR12, HR10, HRD10 | Mac | HAMMER with its final setting: 12 cars ideal; realistic at 12, 10 and 10 on the double | 4 x 20 | the MAPS seeds of CMM12, RW12, RW10, RWD10 |
| HC8, HC10, HE8, HE10, HE12 | cluster | only if the setting changes: HAMMER in the ideal cells that hold hammer_18 today | 5 x 20 | the MAPS seeds of CM8, CM10, HD8/10/12 |

The scores of all MAPS runs in the last column are known, as in the earlier rounds against finished MAPS models.

## Tests
- CD, IM8: final and average success are separate families; one family per round, MAPS better than each method.
- CMM12 and HM12 were one round of three comparisons at 0.025. They are now tested at 0.0166 (two comparisons) and 0.0083 (one), which together is no more generous. No run of CMM12 had started.
- QT12, QT10, QTD10, CR10, CRD10, HR12, HR10, HRD10: final models only. Primary: all conditions together (`mix`, 5 draws). Secondary, on the single intersection: the same on new traffic patterns. Ideal test conditions are described.

## What each outcome means
- QT rounds: if MAPS (trained in realistic conditions) is not better than QMIX trained in ideal conditions, the paper says that it is not shown there that training MAPS in realistic conditions beats a plain QMIX. The two differ in method and in training conditions, so a lead is a statement about the whole recipe, and the paper says so. QMIX trained in realistic conditions stays in the table.
- CD rounds, CR10, CRD10: a cell where the lead is not significant is named in the text. Central control level or better on the double intersection, or at 10 cars in realistic conditions, limits the claim about messages to the other settings.
- Copying the scheduler: the preregistration of IMR12 (27 December) said that there is no further round on the question whether copying is enough in realistic conditions. CR10 and CRD10 fill the same row at 10 cars because Gil asked for every empty cell. They do not reopen the answer at 12 cars (not shown that MAPS is better, +1.7 [-0.2, 3.6]), and the paper reports all three cells together. IM8 can only show whether copying wins at 8 cars too, as it does at 10.

## HAMMER
The preregistration of 26 December said that tuning had ended after HMT2. Gil asked for two more rounds because HAMMER's scores are poor. The paper states the number of settings tried.
- The chosen setting hammer_18 reached 69% final validation success with 3 seeds, but only 37.6% in the test round CM10 with 30 seeds. The choice rested on few seeds, so hammer_18 runs again on new seeds.
- HMT3: 4 new seeds (5940-5943) for hammer_18 and 8 settings that change one or two things in it: message without noise (v2), attention network as central agent, 10 passes over the data instead of 5, 8 episodes per update with 10 passes, learning rate 0.001, a faster central agent, less exploration bonus, and each car's own reward instead of the team's.
- HMT4: 4 new seeds (6200-6203) for the two best settings of HMT3 by final validation success, for hammer_18 if it is not one of them, and for at most three settings that combine what helped. At most 24 runs.
- Final setting: highest final validation success over the new seeds of HMT3 and HMT4 together, among settings with 8 seeds; a setting that ran only in HMT4 is compared on HMT4's seeds and wins only if it is best there. The setting replaces hammer_18 only if it is better on the same seeds.
- Then tuning ends. If the setting changes, HAMMER is run again in every cell of the paper and all cells show the new setting. If it does not, HM12, HR10 and HRD10 run with hammer_18 and HR12 is not needed (CMR12 has it).
- Diagnosis, for the explanation in the paper and not for any claim: success over training of each setting on validation, and the comparison with IPPO, which is HAMMER without messages.

# Note, 29 December, after HMT3 was read and before any run of HMT4
- HMT3, final validation success over 4 seeds: faster central agent (hammer_25) 53.9%, each car's own reward (hammer_27) 52.5%, 10 passes (hammer_22) 44.7%, the current setting (hammer_18) 43.4% with seeds from 20.6 to 76.9%. The other five are below 38%.
- HMT4 has the six settings that the rules above allow: hammer_25, hammer_27 and hammer_18 again, and three combinations: 25 + 27 (hammer_28), 27 + 22 (hammer_29) and all three (hammer_30).
- Own reward means that HAMMER's cars learn from their own reward while the other methods learn from the team's. HAMMER's paper allows both. If such a setting is chosen, the paper says so.

# Note, 29 December, after HMT4 was read and before any test round of the new setting
- Final validation success over the 8 new seeds: hammer_27 (own reward) 52.6%, hammer_18 40.5%, hammer_25 38.5%. On HMT4's 4 seeds: hammer_27 52.7%, hammer_30 48.8%, hammer_29 46.4%, hammer_28 45.2%. By the rules above the final setting is hammer_27, and tuning has ended.
- HAMMER now has 32 settings in total. It runs again in every cell of the paper: HM12, HR12, HR10, HRD10 (Mac), HC8, HC10, HE8, HE10, HE12 (cluster). The old results with hammer_18 are replaced and the paper says why.
- HAMMER's cars learn from their own reward. All other methods keep the team reward.
