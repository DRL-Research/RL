# Pre-registration, 2026-12-23: how large must a car's message be? (DS10, Mac, 36 runs)

Written and pushed before any run named here was started.

- **Question.** The submitted paper chose the embedding size d from an ablation that is being withdrawn. Is d = 8 a reasonable size?
- **Arms.** MAPS with arrival-order labels only (`--aux-target order`), 10 cars (SC10RW), d = 8 (own reference), 2, 4 and 16.
  Everything else is unchanged and nothing is tuned per size.
- **Runs.** 9 seeds per arm, 760-768, 12 000 episodes, all on Gil's Mac, 9 in parallel. Never pooled with cluster runs. The night
  stops at 06:50 Israel time; runs that are not finished continue from their checkpoint on another night. None is dropped.
- **Tests.** d = 8 better than each other size on `auc_id` and `id_12k`: one-sided seed bootstrap (`ss_confirm.boot`), Holm over
  6, alpha 0.025, fixed n, read once when all 36 runs are complete.
- **Rule, fixed now.** d = 8 stays the paper's size whatever the outcome, because every other result uses it. The paper reports
  all four sizes, and says so if a smaller size is not distinguishable or another size has a higher mean.
- **Labels.** Run before the choice of labels (OL rounds) is known. If the main method keeps the scheduler's labels, this is reported
  as measured with arrival-order labels.
- **Limit.** 9 seeds find only large differences; "not significant" is not evidence that the sizes are equal.

Start: `<venv python> scripts/cluster/2026-12-23-mac-night.py --until 2026-12-24T06:50`
