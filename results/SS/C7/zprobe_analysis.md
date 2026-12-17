# Z1 probes, C7

| arm | n | target | own | z | own+z | gain own+z − own [95% CI] | p | p Holm |
|---|---:|---|---:|---:|---:|---|---:|---:|
| q_both | 10 | rank | 0.572 | 0.966 | 0.966 | +0.394 [+0.382, +0.406] | 0.0000 | 0.0000 |
| q_both | 10 | gap | 0.268 | 0.822 | 0.823 | +0.555 [+0.530, +0.577] | 0.0000 | 0.0000 |
| q_both | 10 | go | 0.747 | 0.924 | 0.927 | +0.180 [+0.165, +0.197] | 0.0000 | 0.0000 |

rank/gap: out-of-fold R²; go: balanced accuracy. One-sided seed bootstrap of the per-seed gain vs 0, Holm over the 3 targets per arm, alpha 0.025 (pre-registered, SS_PLAN Z1).
