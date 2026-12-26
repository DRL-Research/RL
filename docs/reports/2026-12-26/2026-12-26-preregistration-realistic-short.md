# Preregistration: realistic conditions with delays of 0 to 0.4 seconds (round RS12)
Written 26 December 2026, before any evaluation of this round. Approved by Gil as part of the adjusted run plan.

## Question
RW12 found MAPS ahead of the hand-built scheduler with all realistic conditions together (72.3 against 58.5), and the delay of 0 to 2 s drove it. Real radio links are usually faster. Does the lead hold when the delay is 0 to 0.4 s and everything else stays as it was?

## What we already know
- With delay as the only disturbance (round DL, networks trained without it), MAPS is behind the scheduler or level below 0.6 s at 12 cars.
- RW12's single conditions: the scheduler leads with noise, changed vehicle dynamics and uncontrolled cars. So a loss here is quite possible, and it will be reported.

## Setup
- No training. The 20 finished models per method of RW12 (MAPS, QMIX) and RZ12 (MAPS without a message), trained with delays of 0 to 2 s. 12 cars, single intersection, Mac.
- Same test episodes, 5 draws, and the same draws of noise, dynamics, uncontrolled cars and message loss as RW12's test. Only the delay differs: 0 to 6 simulation frames of 1/15 s, uniform, one value per episode.
- Scheduler: its commands take effect that much later. It isn't told, as in all earlier rounds.
- MAPS, two readings, because its cars can either act at once or wait:
  - `short`: cars act on time with the last message that arrived, one second old whenever there is a delay.
  - `short_wait`: cars wait for the new message and act as late as the scheduler's cars.
- Uncontrolled cars are never delayed.
- QMIX and MAPS without a message use no messages, so delay and loss can't touch them. Their scores are those of RW12 and RZ12 (checked: identical episodes).

## Tests
One-sided, alpha 0.025, seed and scenario bootstrap and t-test must both pass, Holm within each family.
1. Primary: MAPS against the scheduler in `short` and in `short_wait` (2 tests).
2. Secondary: the same two on new traffic patterns, 1 draw (2 tests).
3. Described without tests: no delay at all; MAPS against QMIX and against MAPS without a message in every condition.

## What each outcome means (fixed now)
- MAPS leads in at least one primary test and the message helps in RZ12: "MAPS holds up where an ideal scheduler breaks" may become the main claim, naming the delay range, and RW10 and RWD10 (120 runs) start.
- No lead here: the claim is limited to longer delays. The main text says so, and RW10 and RWD10 don't start in their present form.
- The scheduler leads: reported in the main text in the same table as RW12.

## Read-out
Once, when all 351 evaluations exist: `scripts/cluster/2026-12-26-realistic-short.py --read`. The script refuses earlier.
