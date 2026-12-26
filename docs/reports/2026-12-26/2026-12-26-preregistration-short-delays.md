# Analysis plan, 2026-12-26: rounds DL (delays under one second) and RB12 (baselines in realistic conditions)

Evaluation of finished models only, on Gil's Mac. Written and pushed before any of these evaluations ran.

## Already known
SD: with commands a full second late MAPS beats the scheduler by 9 points at 10 cars and 21 at 12 (first seeds), and by nothing at 8. A second is a
long delay for a radio link, so DL asks how short the delay can be. MAPS's own score with a message one step old is known for its first seeds.

## DL: 8, 10 and 12 cars, single intersection, `eval_id`, every MAPS seed of the main comparison (10 / 45 / 30)
- Delays of 0.2, 0.4, 0.6 and 0.8 s (3, 6, 9 and 12 frames of 1/15 s). The scheduler decides every second; each command after the first takes effect
  that much later, and until then the car keeps its target speed.
- **MAPS, main reading:** cars act on time, from their own sensors, with the last message that arrived, which is one step old for any delay up to a second.
  One score per seed, compared with the scheduler at each delay.
- **Tested:** MAPS better than the scheduler at 10 and 12 cars at each delay: 8 one-sided tests, Holm over 8, alpha 0.025, seed bootstrap (100,000 draws)
  and one-sample t-test must both pass. The interval that also resamples the scenario templates is printed beside each.
- Described: 8 cars; MAPS whose cars also wait for the message and act 0.4 or 0.8 s late.
- The paper reports the shortest delay at which MAPS is ahead, and every shorter one at which it is not.

## RB12: 12 cars, the `mix` conditions of RW12 with its 5 draws
MAPS without a message (10 seeds), CommNet, TarMAC, VDN, MAPPO, IPPO and central PPO (5 each), all trained in ideal conditions, 200 evaluations. Described
only: they did not train in these conditions as `maps_real` did, and the paper says so.

Each round is read once, when complete.
Code: `--action-delay` of `scripts/eval_job.py`, `IntersectionEnv._simulate`, `tests/test_action_delay.py`, `scripts/cluster/2026-12-26-short-delays.py`.
