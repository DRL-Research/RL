# Scalability Evaluation — Hierarchical Multi-Agent Coordination

- Checkpoint (agent): `/Users/gil/PycharmProjects/RL-night/models/agent/agent.pth`
- Checkpoint (master): `/Users/gil/PycharmProjects/RL-night/models/master/master.pth`
- Scenarios per scale: **30**
- Conditions: **normal** (full hierarchy) vs **zero_master** (no master signal)

A meaningful master benefit means `normal` clearly beats `zero_master`. If `zero_master` is high, scenarios are too easy (no coordination needed).

## Parallel (independent intersections)

| N agents | M local masters | normal arrival | zero_master arrival | benefit | normal crash/cell | zero crash/cell |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 1 | 96.7% | 100.0% | -3.3% | 3.3% | 0.0% |
| 6 | 2 | 92.2% | 95.0% | -2.8% | 13.3% | 6.7% |
| 12 | 4 | 89.2% | 91.9% | -2.8% | 18.3% | 10.0% |
| 18 | 6 | 92.4% | 94.6% | -2.2% | 13.3% | 6.7% |
| 24 | 8 | 92.6% | 93.9% | -1.2% | 13.3% | 7.5% |
| 36 | 12 | 94.8% | 95.5% | -0.6% | 9.4% | 5.6% |
| 48 | 16 | 94.3% | 94.9% | -0.6% | 9.6% | 6.2% |

## Chain (connected intersections, multi-hop routing)

| Intersections | N agents | normal arrival | zero_master arrival | benefit | normal crash | zero crash |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 6 | 70.0% | 89.4% | -19.4% | 30.0% | 13.3% |
| 3 | 9 | 100.0% | 97.8% | +2.2% | 0.0% | 3.3% |
| 4 | 12 | 100.0% | 97.2% | +2.8% | 0.0% | 3.3% |
| 5 | 15 | 100.0% | 92.0% | +8.0% | 0.0% | 10.0% |

## Folder layout

- `hierarchy_overview/` — one full-picture spec per scale (top: the GM -> merge-masters -> LMs -> agents tree; bottom: all intersections together).
- `parallel/` — results JSON, summary/benefit/compute plots, CSV+LaTeX tables, `scenarios/<MxK_N>/` with per-layout scenario JSON.
- `chain/` — results JSON, scalability plot, `scale_<L>LM_<N>agents/` with scenario JSON and a per-scenario layout plot for every scale (all agent levels).
- `master_summary.json` — combined machine-readable highlights.
