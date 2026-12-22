# Pre-registration, 2026-12-22: Mac round MR10 and timing

Written and pushed before any job named here was started. Everything here runs on Gil's Mac, because training differs between
processor types. MR10 trains its own MAPS arm there and is never pooled with cluster runs.

## MR10: worst-car reward and turning intentions (30 jobs, 10 cars, seeds 540-549)
- **Why.** The AI reviewer says the worst-car objective was not what Equation 6 computed, and that the Master's state is not
  Markov because it leaves out turning intentions. The submitted paper also claimed that the worst-car reward beats the mean.
- **Arms.** `maps_ref`: C7's MAPS (reward = change in the worst return). `reward_mean`: the same, team reward = mean.
  `intent`: the same, and the Master also sees each car's turn (left, straight, right).
- **Tests.** `maps_ref` better than `reward_mean`; `intent` better than `maps_ref`. Both on `auc_id` and `id_12k`, one-sided
  seed bootstrap, Holm over 4, alpha 0.025. Fixed n = 10, read once when all 30 jobs are complete.
- **Order.** Seeds run in order, all three arms of a seed together. If the first night ends early, the same queue resumes from
  its checkpoints; nothing is read in between.
- **Reading, fixed now.** If the mean reward is not worse, the paper drops the claim that the worst-car reward helps. If intentions
  help, the paper says what leaving them out costs.

## Timing
`scripts/analysis/2026-12-22-timing.py`, before MR10, with nothing else running: all eight methods at 10 cars, one after the
other, 400 episodes, two repeats. Reports seconds per episode, time per decision and network size. No success rates are read.

## Commands
On the Mac, plugged in, lid open, from a fresh clone: `bash scripts/cluster/2026-12-22-mac-night.sh`
