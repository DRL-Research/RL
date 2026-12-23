# CZ10 (SC10RW): MAPS vs the zero proto-plan control, look n = 10, alpha 0.005

| endpoint | MAPS (n) | control (n) | MAPS − control [95% CI] | p at test | p Holm | status |
|---|---:|---:|---|---:|---:|---|
| auc_id | 0.922 (30) | 0.855 (10) | +0.067 [+0.041, +0.092] | 0.0000 (n = 10) | 0.0000 | significant |
| id_12k | 0.937 (30) | 0.904 (10) | +0.033 [+0.002, +0.066] | 0.0185 (n = 10) | 0.0185 | running |

Control − tuned QMIX (descriptive, what the training settings add without a proto-plan):

- auc_id: +0.048 [+0.021, +0.076] (QMIX n = 30)
- id_12k: +0.041 [+0.002, +0.080] (QMIX n = 30)

Next look: 20
