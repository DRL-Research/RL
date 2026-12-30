# Preregistration: guided MAPS on new seeds (rounds GZD10, GZ10, GW12)

Approved by Gil on 2026-12-30 at 08:55 Israel time, together with the 120 copying runs. Written before any of these 60 runs and before any
result of the copying rounds.

## This departs from our own written rule
The gate (`2026-12-30-preregistration-guided-maps.md`) was missed by 0.3 points, and the rule said: no further tuning of this method.
Nothing is tuned here: one setting, guided_3, stays exactly as the gate chose it. But the decision to test it was made after the miss.
**The paper must say this wherever it reports these rounds.** The six settings tried still count in the tuning table.

## Runs (Gil's Mac only; 12,000 episodes; setting: weight 1 to 0.1 over 6,000 episodes, margin 0.1)
| round, in this order | setting | compared with | seeds | runs |
|---|---|---|---|---:|
| GZD10 | double intersection, 10 cars, realistic | copying (IZD10, same seeds), scheduler | 7040-7059 | 20 |
| GW12 | single, 12 cars, no disturbances, teacher wrong in 20% of the cells | MAPS and copying of WT12, same 20 teachers | 4800-4819 | 20 |
| GZ10 | single intersection, 10 cars, realistic | copying (IZ10, same seeds), scheduler | 7020-7039 | 20 |

The settings are the two where copying leads MAPS most and the case the gate missed. Realistic conditions with 12 cars are left out, because
60 runs are approved; the paper may make no claim for it. In GW12 only guided MAPS is new: the results of its two rivals (78.5 and 46.4) were known.

## Tests (per round, final success, one-sided, alpha 0.025, Holm over two, bootstrap and t-test must both pass)
- GZD10, GZ10, mix of all conditions: guided MAPS beats the scheduler; guided MAPS is less than 2 points below copying.
  Secondary, GZ10 only: the same two on new traffic patterns.
- GW12, paired by teacher: guided MAPS beats copying; guided MAPS is less than 2 points below MAPS.

Each round is read once, when complete: `python scripts/cluster/2026-12-30-guided-new-seeds.py --read ROUND`.

## What each outcome means
- All six primary tests pass: the paper may present guided MAPS as one method that holds with a good and with a flawed teacher, in these three
  settings, with the disclosure above.
- Any of them fails: guided MAPS is not the main method. The paper keeps one network with two trainings and reports this in the appendix.
- No second attempt, no added seeds, no other setting, whatever the result.
