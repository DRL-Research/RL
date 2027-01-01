# Preregistration: the rounds that answer the professor's comments on v19

Written on 2027-01-01, before any of these runs. Approved by Gil on 2027-01-01 at 21:48 Israel time (plan for the v19 comments, items 3, 4, 5 and 8;
his Mac only). Script: `scripts/cluster/2027-01-01-v19-rounds.py`. 460 runs, 12,000 episodes each. Nothing here is pooled with cluster runs.

## Runs, in this order
| round | setting | arms | seeds | runs |
|---|---|---|---|---:|
| TQ10 | single, 12 cars, no disturbances, scheduler wrong in 10% of the situations | MAPS, copying, central control | 7100-7119 | 60 |
| XC10 | single, 10 cars, realistic | central control trained by copying | 7120-7139 | 20 |
| XCD10 | double, 10 cars, realistic | the same | 7140-7159 | 20 |
| TQ20 | as TQ10, 20% wrong | central control (MAPS and copying exist: WT12) | 4800-4819 | 20 |
| TQ00 | as TQ10, 0% wrong | MAPS, copying, central control | 7100-7119 | 60 |
| F14 | single, 14 cars, no disturbances | MAPS, copying, central control, QMIX | 7200-7219 | 80 |
| OS10 | single, 10 cars, realistic, every car also senses the cars within 50 m | copying with and without the message | 7160-7179 | 40 |
| OSD10 | double, the same | the same | 7180-7199 | 40 |
| TQ40, TQ05 | as TQ10, 40% and 5% wrong | MAPS, copying, central control | 7100-7119 | 120 |

Settings are those of earlier rounds: WT12 (MAPS, copying), CMM12 and CR10 (central control), IZ10 and IZD10 (copying, realistic), MC12 (QMIX). Nothing is tuned.
In the TQ rounds all labels come from the flawed scheduler (`--aux-target sched`), for all three methods. Seed s is one table of mistakes, the same for the three
methods, and the tables of one seed are nested: what is wrong at 5% is also wrong at 10% and 40%. The 20% point uses other tables (seeds of WT12).

## Tests (final success, one-sided, alpha 0.025, bootstrap over seeds and t-test must both pass)
1. **TQ, primary: at 10%, MAPS beats copying, and MAPS beats central control.** Paired by seed, Holm over two. All other points of the curve are described.
2. **XC10 and XCD10, each:** copying with MAPS's networks (a message, the decision in the car; models of IZ10 and IZD10) beats central control trained by copying,
   on the mix of all conditions. Secondary, XC10 only: the same on new traffic patterns.
3. **F14: MAPS beats QMIX, and MAPS beats central control.** Holm over two. Copying is described.
4. **OS10 and OSD10, each:** with its own sensors, copying with the message beats copying without it, on the mix. Secondary, OS10 only: on new traffic patterns.

Each round is read once, when complete; the curve is read when all five TQ rounds are complete. No seeds are added, whatever the result.

## What each outcome means
- TQ: both pass: "MAPS keeps its lead when the scheduler is wrong in 10% of the situations" may be written. One fails: the lead is claimed only for 20% (WT12), and
  the curve shows where it starts. If copying leads at 10%, the paper says so.
- XC: passes: leaving the decision to the car helps under copying, in that setting. Fails: the paper may not say that the decision in the car is what helps there, and says
  that a central network trained the same way does as well (or better).
- F14: limited to 14 cars on the single intersection. If copying beats MAPS, this is stated next to the result.
- OS: fails: once cars can sense each other, no gain of the message is shown there, and the paper says so next to the message claim.
- Every outcome goes into the paper.

## Disclosed
- The older rule was to train at 14 cars only if the scheduler solves at least 85% there; it solves 75.5%. The rule is dropped because the professor asks for 14 cars, and because
  a weak scheduler is a case the paper is about.
- Known when this was written: at 20%, MAPS 78.5 and copying 46.4 (WT12); with a correct scheduler at 12 cars, copying and MAPS are level on other seeds;
  the comparison models of XC and the means of IZ10 (85.0) and IZD10 (79.3); central control trained by reward in the same conditions (66.7 and 52.7).
- In XC the delay hits the whole input of central control, while a car with MAPS's networks always reads its own state on time. That difference is the point of the
  comparison: it is what a decision in the car buys.
- In OS the 50 m view shows the other cars with the same errors as the roadside's sensors at that moment (positions up to 2 m, speeds up to 1 m/s), without delay or loss, and nothing
  blocks the view. The radius was fixed before any run, with no trial of other values. The Worker's input layer is larger; nothing else differs.
