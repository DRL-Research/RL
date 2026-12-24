# Pre-registration, 2026-12-24: embedding size, and the four old baselines (DS10C, DS12C, OBT, OB8 / OB10 / OB12)

Written and pushed before any job named here was submitted. BGU cluster, cpu128 for training and evaluation, no time limit, no `--nice`,
12 000 episodes, weights saved at 2k / 4k / 8k. Failed jobs rerun with the same seed; none is dropped or replaced.
DS10B (Mac, `2026-12-24-preregistration-mac.md`) was never started and is replaced by DS10C, because Gil wants these runs on the cluster only.

## 1. Embedding size of the proto-plan (100 runs, for the ablation section)
- **Why.** The earlier comparison (DS10) used arrival-order labels only, a version in which the message does not help at 10 cars.
- **Arms.** The main method, both label types, with d = 2, 4, 8, 16. All four are trained anew, so no arm is compared with older runs.
  Nothing is tuned per size. DS10C: 10 cars, 15 seeds per size (1000-1059). DS12C: 12 cars, 10 seeds per size (1060-1099).
- **Tests per round.** Family A: d = 8 better than each other size (6 tests). Family B: each size better than the no-message control
  (CZ10, 20 seeds; CZ12, 10 seeds; 8 tests). Endpoints: average (`auc_id`) and final (`id_12k`) held-out success.
- **Reading, fixed now.** d = 8 stays the paper's size whatever the outcome. The message is called robust to its size at a car count if
  every size beats no message there on average success. A size that does not is named. "Not significant" in family A is not
  evidence of equality; the intervals are reported.

## 2. COMA, VN-MADDPG, MA-GA-DDPG, Social-Attention (48 + 120 runs)
- **Why.** The submitted paper compared against them; they have not been run in the current setup. The old scores are withdrawn.
- **Code.** `src/baseline/classic.py`, written for the current setup from our submitted implementations and the papers. All get the
  same environment, team reward, budget and evaluation as every other method, and one network shared by all cars. COMA and VN-MADDPG
  see the car's own state. MA-GA-DDPG and Social-Attention see all cars, which is more than a MAPS Worker sees.
- **Screen first (OBT, 48 runs).** Six settings per method, seeds 1100-1101, 10 cars, trained on the tuning split and scored on the validation split only;
  no held-out test scene is evaluated. Chosen: the highest success averaged over the four checkpoints and both seeds, ties by final
  success. Six settings is what VDN, MAPPO and IPPO got; MAPS and QMIX got more (34 and 33), to be stated.
- **Then OB8, OB10, OB12 (120 runs).** The chosen setting of each method, 10 new seeds per method and car count (1120-1239), no tuning
  at 8 or 12 cars. The plans are written by `2026-12-24-make-plans-sizes-old-baselines.py final` from the screen's result and pushed before submission.
- **Tests.** MAPS (C9 10 seeds, C7 30, C8 20; read before) better than each method on both endpoints, 8 tests per car count.
- **Reading, fixed now.** MAPS beats a method at a car count if the average-success test is significant; final success is reported next to it.
  All 12 comparisons are recorded in the results folder whatever their sign, and all methods are treated alike in the paper.

## Test used in these rounds
One-sided, alpha 0.025, Holm within each family, fixed n, each round read once when complete. A simulation made today
(`scripts/analysis/2026-12-24-bootstrap-simulation.py`) shows that the seed bootstrap used so far gives about 3% false positives per test
at 10 seeds or more, and clearly more below that. So a difference counts here only if the bootstrap and a Welch t-test are both
significant after Holm.

## Limits, to disclose
- The ports are ours, not the authors' code. Binary actions need Gumbel-softmax in the two DDPG methods.
- The MA-GA-DDPG inspector predicts straight paths, as turns are not observable, and needs every car's position at test time.

Submit, from a fresh clone: `DATE=2026-12-24 bash scripts/cluster/2026-12-23-submit.sh OBT DS10C DS12C`
