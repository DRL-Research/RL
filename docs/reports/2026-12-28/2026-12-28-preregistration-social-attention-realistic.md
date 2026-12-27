# Preregistration, 2026-12-28: is MAPS more robust than Social-Attention? (SA12, SA10, SAD10, 60 runs)
Written after OB8/10/12 and OD8/10/12 were read, and before any run of these rounds started. Gil approved the 60 runs on 27 December.

## Why
In ideal conditions Social-Attention is the strongest baseline on the double intersection (78.7, 77.4 and 56.5% final success at 8, 10 and 12 cars; MAPS 82.5, 80.0 and 73.5%, and at 8 and 10 cars the lead is not significant). The paper's main claim is that MAPS is the most robust reinforcement learner we tested, in realistic conditions, and Social-Attention has not been tested there.

## Design
- Gil's Mac, 12,000 episodes, 20 new seeds per setting: SA12 (12 cars, single, 5700-5719), SA10 (10 cars, single, 5720-5739), SAD10 (10 cars, double, 5740-5759).
- Arm `social_real`: Social-Attention with the setting chosen for OB and OD (nothing is retuned), trained with the noise, dynamics and uncontrolled cars of RW12. Every car sees all other cars at every step, with sensing noise.
- It receives no message, so the delays and losses of the channel do not touch it. This favours Social-Attention: in practice cars would learn about distant cars over a link too. The paper says so.
- Compared with the finished MAPS models of RW12, RW10 and RWD10 (20 seeds each), whose scores are known.

## Tests (final models, one-sided, alpha 0.025, seed bootstrap and t-test must both pass)
- Per setting, one primary test: MAPS better than `social_real` in `mix`, 5 draws of the 160 held-out episodes.
- At 12 and 10 cars on the single intersection, one secondary test: the same on the new traffic patterns.
- Every difference is printed with its two-sided interval, also with the traffic patterns resampled. Described: ideal test conditions, and both against the scheduler.

## Reading
- Primary passed in all three settings: the paper may keep "the most robust reinforcement learner we tested", with Social-Attention included.
- Passed in some: the paper names the settings where the lead is shown and those where it is not, and the claim is limited to them.
- Any interval fully below zero: the paper says that Social-Attention is better there, and the main claim must be changed before submission.
- All three are reported whatever the outcome. Each is read once, when complete: `scripts/cluster/2026-12-26-realistic-more.py --test SA12`, then `--read SA12`. No further seeds are added on this question.
