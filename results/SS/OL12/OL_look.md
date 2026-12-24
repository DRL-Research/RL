# OL: MAPS with arrival-order labels only, one-sided alpha 0.025, Holm over 9

| cars | against | endpoint | MAPS, order only | other | difference [95% CI] | p Holm | significant? |
|---:|---|---|---:|---:|---|---:|---|
| 8 | tuned QMIX | auc_id | 0.923 (20) | 0.808 (5) | +0.115 [+0.087, +0.142] | 0.0000 | yes |
| 8 | no message | auc_id | 0.923 (20) | 0.834 (10) | +0.090 [+0.074, +0.107] | 0.0000 | yes |
| 8 | no message | id_12k | 0.932 (20) | 0.857 (10) | +0.075 [+0.041, +0.107] | 0.0000 | yes |
| 8 | tuned QMIX | id_12k | 0.932 (20) | 0.839 (5) | +0.093 [+0.032, +0.152] | – | descriptive |
| 8 | MAPS with scheduler labels | auc_id | 0.923 (20) | 0.932 (10) | -0.008 [-0.022, +0.006] | – | descriptive |
| 8 | MAPS with scheduler labels | id_12k | 0.932 (20) | 0.939 (10) | -0.008 [-0.033, +0.019] | – | descriptive |
| 10 | tuned QMIX | auc_id | 0.862 (20) | 0.807 (30) | +0.054 [+0.031, +0.078] | 0.0000 | yes |
| 10 | no message | auc_id | 0.862 (20) | 0.861 (20) | +0.000 [-0.024, +0.026] | 1.0000 | no |
| 10 | no message | id_12k | 0.897 (20) | 0.903 (20) | -0.005 [-0.032, +0.022] | 1.0000 | no |
| 10 | tuned QMIX | id_12k | 0.897 (20) | 0.863 (30) | +0.034 [-0.000, +0.070] | – | descriptive |
| 10 | MAPS with scheduler labels | auc_id | 0.862 (20) | 0.922 (30) | -0.061 [-0.081, -0.041] | – | descriptive |
| 10 | MAPS with scheduler labels | id_12k | 0.897 (20) | 0.937 (30) | -0.040 [-0.066, -0.012] | – | descriptive |
| 12 | tuned QMIX | auc_id | 0.757 (20) | 0.721 (20) | +0.035 [-0.013, +0.082] | 0.3583 | no |
| 12 | no message | auc_id | 0.757 (20) | 0.792 (10) | -0.035 [-0.080, +0.008] | 1.0000 | no |
| 12 | no message | id_12k | 0.809 (20) | 0.814 (10) | -0.005 [-0.055, +0.044] | 1.0000 | no |
| 12 | tuned QMIX | id_12k | 0.809 (20) | 0.818 (20) | -0.009 [-0.052, +0.028] | – | descriptive |
| 12 | MAPS with scheduler labels | auc_id | 0.757 (20) | 0.846 (20) | -0.090 [-0.131, -0.052] | – | descriptive |
| 12 | MAPS with scheduler labels | id_12k | 0.809 (20) | 0.890 (20) | -0.081 [-0.121, -0.049] | – | descriptive |

Rule met at 8 cars: yes, 10 cars: no, 12 cars: no.
Arrival-order labels only become the main method: NO.
