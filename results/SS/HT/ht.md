# HT0-HT2 (SC10RW): success on templates held out of training, 3 folds x 5 seeds

| MAPS vs | endpoint | MAPS | other | MAPS − other [95% CI] | p | p Holm | significant? |
|---|---|---:|---:|---|---:|---:|---|
| qmix | auc_held | 0.908 | 0.764 | +0.145 [+0.105, +0.181] | 0.0000 | 0.0000 | yes |
| qmix | held_12k | 0.899 | 0.824 | +0.075 [-0.014, +0.146] | 0.0461 | 0.0923 | no |
| qb_zero | auc_held | 0.908 | 0.846 | +0.063 [+0.030, +0.092] | 0.0001 | 0.0003 | yes |
| qb_zero | held_12k | 0.899 | 0.858 | +0.042 [-0.045, +0.109] | 0.1595 | 0.1595 | no |

Descriptive, 12k model:

| arm | trained templates | held-out templates | held-out by fold |
|---|---:|---:|---|
| q_both | 0.906 | 0.899 | 0.949 / 0.808 / 0.941 |
| qmix | 0.826 | 0.824 | 0.835 / 0.823 / 0.815 |
| qb_zero | 0.863 | 0.858 | 0.904 / 0.786 / 0.882 |
