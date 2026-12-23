# CZ10 (SC10RW): MAPS vs the zero proto-plan control, look n = 20, alpha 0.025

| endpoint | MAPS (n) | control (n) | MAPS − control [95% CI] | p at test | p Holm | status |
|---|---:|---:|---|---:|---:|---|
| auc_id | 0.922 (30) | 0.861 (20) | +0.061 [+0.041, +0.080] | 0.0000 (n = 10) | 0.0000 | significant |
| id_12k | 0.937 (30) | 0.903 (20) | +0.034 [+0.012, +0.056] | 0.0015 (n = 20) | 0.0015 | significant |

Control − tuned QMIX (descriptive, what the training settings add without a proto-plan):

- auc_id: +0.054 [+0.032, +0.076] (QMIX n = 30)
- id_12k: +0.040 [+0.009, +0.072] (QMIX n = 30)

Next look: none
