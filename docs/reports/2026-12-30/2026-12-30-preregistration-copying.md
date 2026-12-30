# Preregistration: copying the scheduler with and without the message (rounds IZD10, IZ10, IZ12)

Written on 2026-12-30, after the gate of `2026-12-30-preregistration-guided-maps.md` was read (FAIL by 0.3 points) and before any of these
120 runs. **Not to be started before Gil approves them.**

## Why
The paper now presents one network with two trainings: copying the scheduler, and learning from reward. Two things are open for copying:
its lead over the scheduler was seen but never a planned test, and nobody has checked that it needs the message. If copying does as well
without the message, the message cannot be the paper's main idea, and the paper must say so.

## Runs (Gil's Mac only; 12,000 episodes; the same seeds for both arms of a round)
| round, in this order | setting, all realistic conditions | arms | seeds | runs |
|---|---|---|---|---:|
| IZD10 | double intersection, 10 cars | copying; copying without the message | 7040-7059 | 40 |
| IZ10 | single intersection, 10 cars | the same | 7020-7039 | 40 |
| IZ12 | single intersection, 12 cars | the same | 7000-7019 | 40 |

Training commands are those of CRD10, CR10 and IMR12; "without the message" adds `--z-override zero`. The older copying runs
are not pooled with these. Test conditions, episodes and draws are those of the earlier realistic rounds.

## Tests
Per round, final success, one-sided, alpha 0.025, Holm over two, bootstrap and Welch t must both pass (as in the earlier realistic rounds):
1. copying beats the scheduler;
2. copying beats copying without the message.
Primary: the mix of all conditions. Secondary, IZ10 and IZ12 only: the same two tests on new traffic patterns, with an interval that also resamples patterns.
Each round is read once, when complete: `python scripts/cluster/2026-12-30-copying.py --read ROUND`.

## What each outcome means
- A test that passes in a setting supports the claim in that setting only.
- Test 2 fails in all three settings: the paper may not say that copying needs the message; the message claim is then limited to reward training.
- Test 1 fails in a setting: no claim there that the student passes its teacher.
- Every outcome is reported. No seeds are added.

## Disclosed
An earlier plan (IMR12) promised no further round on whether copying is enough compared with MAPS. These rounds do not compare copying with MAPS.
The earlier copying results in the same three settings were known when this was written.
