# Preregistration: tests against the closest methods, and copying the scheduler at 12 cars
Written 26 December 2026, before the tuning rounds HMT, CPT and CQT were read. Approved by Gil as part of the adjusted run plan.

## Question
Is MAPS better than the three methods closest to it, in ideal and in realistic conditions? And does learning from the reward add something over copying the scheduler at 12 cars?
- HAMMER: a central agent sends each car its own message, trained with PPO.
- COPA: a coach sends each car a strategy that it keeps for some steps.
- Central control: one network sees everything and picks every car's action, trained like MAPS.

## Settings
The choice of HMT, CPT and CQT (10 cars, tuning scenarios, validation episodes): highest average validation success over the four checkpoints, ties by the final one. The plan files are written from that choice by `2026-12-26-make-plans-closest.py final`; nothing else is chosen.

## Rounds
| Round | Where | Setup | New runs | Compared with |
|---|---|---|---:|---|
| CMM12 | Mac | 12 cars, ideal | 3 x 20 | MC12's first 20 MAPS seeds (4300-4319) |
| CMR12 | Mac | 12 cars, trained and tested in RW12's realistic conditions | 3 x 20 | RW12's 20 MAPS seeds |
| CM8 | cluster | 8 cars | 3 x 20 | the 20 MAPS seeds of EQ8 |
| CM10 | cluster | 10 cars | 3 x 30 | MAPS seeds 70-99 |
| HD8, HD10, HD12 | cluster | double intersection, HAMMER only | 3 x 20 | the 20 MAPS seeds of DD8/10/12 |
| IMM12 | Mac | 12 cars, ideal, the same networks trained only to copy the scheduler | 20 | MC12's first 20 MAPS seeds |

IMM12 replaces the cluster round IM12, which is on hold and had not started. Mac and cluster runs are never pooled or compared with each other. COPA and central control are not run on the double intersection, to save time; the paper says so.

## Realistic conditions for these methods
- They get the same training conditions as MAPS: noise, vehicle dynamics, uncontrolled cars, and a channel with 0 to 2 steps of delay and up to 50% loss.
- HAMMER and COPA: the messages pass the channel. Learning uses the message that the cars really held.
- COPA's coach has a strategy ready at every step, and cars take the newest that arrived when their window starts. That is more than the original coach sends.
- Central control: the commands pass the channel, and a car that gets nothing keeps its last command. Learning uses the state that the command was computed from, and its labels are the right decision for the step in which the command is used, as for MAPS.

## Tests
- Final success and average success over training are separate families, as in all rounds. In CMR12 only final success is tested.
- One family per round: MAPS better than each method (3 tests; 1 in the HD rounds and IMM12). One-sided, alpha 0.025, bootstrap and Welch t-test must both pass, Holm.
- CMR12: primary = all conditions together (5 draws); secondary = the same on new traffic patterns; ideal test conditions are described.
- Every difference is printed with its two-sided interval, so a method that beats MAPS is seen and reported.

## What each outcome means (fixed now)
- MAPS better than HAMMER and COPA: the paper may say that it beats the closest message methods, naming the sizes where this is significant.
- Central control level with MAPS or better in ideal conditions: reported. The argument for messages then rests on the realistic conditions, if MAPS leads in CMR12. If it leads in neither, the paper says that messages are not better than central control here.
- Copying level or better at 12 cars: the paper says that at 12 cars in ideal conditions the reward adds nothing over copying a good scheduler, and points to the round with a faulty scheduler (WT12), where it did.
- No setting is changed after a test round has started.

## Read-out
Once per round, when all its runs exist: `scripts/analysis/2026-12-25-equal-seeds-analyse.py --plan <plan>`; CMR12: `scripts/cluster/2026-12-26-realistic-more.py --test CMR12`, then `--read CMR12` (567 evaluations).

# Amendment, 27 December, 01:05 Israel time: a second tuning round for HAMMER (HMT2)
Written after HMT was read and before CPT, CQT or any test round. No test score of HAMMER exists.
- What HMT showed: HAMMER reaches at most 26% average and 39% final validation success. That is weak for a method that adds messages to IPPO (50.5% in our test at 10 cars). The chosen setting has the highest learning rate tried, and more episodes per update helped but were never combined with a higher rate. Beating a badly tuned HAMMER would prove little.
- HMT2: 8 more settings, 3 seeds each, on the Mac, same tuning scenarios, validation episodes and seeds: learning rates 0.001, 0.003 and 0.01 with 8 episodes per update, 16 episodes per update, message size 1, the attention network as central agent, and two settings with the ReLU layers of our IPPO instead of the paper's tanh.
- Choice: highest average validation success over HMT and HMT2 together, ties by the final one. The two rounds ran on different machines. This is accepted for the choice of a setting only; test rounds are never compared across machines.
- HAMMER then has 20 settings, more than any baseline except QMIX. The paper gives this number and the validation score. If HAMMER stays weak, the paper says so and does not present the lead over it as strong evidence.
- "Nothing else is chosen" in the section on settings now holds for HMT, HMT2, CPT and CQT together.

# Amendment, 27 December, 03:49 Israel time: the setting is chosen by final validation success
Written after HMT2 was read, before CPT and CQT were read and before any test round.
- What HMT2 showed: the old rule (best average over the four checkpoints) picks hammer_16, with 40.3% on average but 35.4% at the end. hammer_18 has 36.3% on average and 69.2% at the end, in all three seeds. It learns late. Our main test is on final success, so the old rule would send the weaker HAMMER to the test.
- New rule for HAMMER, COPA and central control: highest final validation success, ties by the average. HAMMER's setting is therefore hammer_18 (message size 8, learning rate 0.0003, 3 episodes per update, ReLU layers).
- For HAMMER this change was made after its validation scores were seen. It makes HAMMER stronger in the main test, so it works against MAPS. For COPA and central control it was fixed before their scores were seen.
- In the average over training, the new choice is 4 points lower on validation than the old one. A lead of MAPS over HAMMER in that family is reported with this remark.
- The setting chosen for each of the four older methods tuned in OBT has the highest final score too (for COMA, a tie at 9.7%).
- The paper states the rule, the change, and the number of settings tried. There is no further tuning.

# Note on the 14 and 16 car scenarios (FL14, FL16)
The check of the 14-car scenarios stopped at 62 of 64 on 26 December at 21:01. The two others are solved by their recorded plan in all 5 repeats, but 1 to 2 steps faster or slower than recorded. The check is there to show that a scenario can be solved, so from now on another number of steps is listed (`steps_off`) and is no failure. A plan that does not solve its scenario still fails. No 14 or 16 car score existed when this was changed.
