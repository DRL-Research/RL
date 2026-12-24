# Pre-registration, 2026-12-24: embedding size in the main method (DS10B, Mac, 30 runs)

Written and pushed before any run named here was started. The runs start only if Gil says so.

- **Why.** DS10 compared sizes with arrival-order labels only. OL then showed that the scheduler's labels are needed and that, without
  them, the message does not help at 10 cars. DS10 therefore says little about the size the main method needs.
- **Arms.** The main method (both label types), 10 cars (SC10RW), with embedding size d = 2, 4 and 16. Nothing is tuned per size.
- **Runs.** 10 new seeds per arm, 840-849, 12 000 episodes, on Gil's Mac, 9 in parallel. Unfinished runs continue from their
  checkpoint on another night. None is dropped.
- **Reference.** d = 8 is MR10 `maps_ref`, 10 seeds (540-549), same Mac, flags and library versions. Its scores were read before.
- **Tests.** d = 8 better than each other size on `auc_id` and `id_12k`: one-sided seed bootstrap, Holm over 6, alpha 0.025, fixed n,
  read once when all 30 runs are complete.
- **Rule, fixed now.** d = 8 stays the paper's size whatever the outcome. The paper reports all four sizes with these runs, mentions DS10,
  and says so if a smaller size is not distinguishable or another size has a higher mean.
- **Limit.** 10 seeds find only large differences; "not significant" is not evidence that the sizes are equal.

Start: `<venv python> scripts/cluster/2026-12-23-mac-night.py --until 2026-12-25T06:50 --specs docs/reports/2026-12-24/2026-12-24-DS10B.json:0-9`

**Replaced, 2026-12-24:** never started. DS10C and DS12C (`2026-12-24-preregistration-sizes-old-baselines.md`) take its place, on the cluster.
