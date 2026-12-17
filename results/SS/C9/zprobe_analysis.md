# Z1 probes, C9

| arm | n | target | own | z | own+z | gain own+z − own [95% CI] | p | p Holm |
|---|---:|---|---:|---:|---:|---|---:|---:|
| q_both | 10 | rank | 0.511 | 0.954 | 0.955 | +0.444 [+0.430, +0.458] | 0.0000 | 0.0000 |
| q_both | 10 | gap | 0.303 | 0.810 | 0.810 | +0.508 [+0.476, +0.536] | 0.0000 | 0.0000 |
| q_both | 10 | go | 0.749 | 0.911 | 0.913 | +0.164 [+0.153, +0.174] | 0.0000 | 0.0000 |

rank/gap: out-of-fold R²; go: balanced accuracy. One-sided seed bootstrap of the per-seed gain vs 0, Holm over the 3 targets per arm, alpha 0.025 (pre-registered, SS_PLAN Z1).
