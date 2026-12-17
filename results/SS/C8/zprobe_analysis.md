# Z1 probes, C8

| arm | n | target | own | z | own+z | gain own+z − own [95% CI] | p | p Holm |
|---|---:|---|---:|---:|---:|---|---:|---:|
| q_both | 10 | rank | 0.586 | 0.964 | 0.964 | +0.378 [+0.359, +0.397] | 0.0000 | 0.0000 |
| q_both | 10 | gap | 0.248 | 0.795 | 0.796 | +0.548 [+0.531, +0.564] | 0.0000 | 0.0000 |
| q_both | 10 | go | 0.713 | 0.931 | 0.934 | +0.221 [+0.200, +0.243] | 0.0000 | 0.0000 |

rank/gap: out-of-fold R²; go: balanced accuracy. One-sided seed bootstrap of the per-seed gain vs 0, Holm over the 3 targets per arm, alpha 0.025 (pre-registered, SS_PLAN Z1).
