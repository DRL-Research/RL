# LB10 (SC10RW): every arm trained with both label types, one-sided alpha 0.025, Holm over 6

| a − b | endpoint | a (n) | b (n) | difference [95% CI] | p Holm | significant? |
|---|---|---:|---:|---|---:|---|
| MAPS − qmix_labels | auc_id | 0.922 (30) | 0.769 (10) | +0.153 [+0.121, +0.187] | 0.0000 | yes |
| MAPS − qmix_labels | id_12k | 0.937 (30) | 0.819 (10) | +0.118 [+0.076, +0.161] | 0.0000 | yes |
| MAPS − copa_k4 | auc_id | 0.922 (30) | 0.825 (10) | +0.097 [+0.070, +0.130] | 0.0000 | yes |
| MAPS − copa_k4 | id_12k | 0.937 (30) | 0.842 (10) | +0.095 [+0.048, +0.149] | 0.0000 | yes |
| MAPS − command | auc_id | 0.922 (30) | 0.870 (20) | +0.052 [+0.032, +0.074] | 0.0000 | yes |
| MAPS − command | id_12k | 0.937 (30) | 0.879 (20) | +0.058 [+0.021, +0.097] | 0.0009 | yes |
| qmix_labels − no message | auc_id | 0.769 (10) | 0.861 (20) | -0.093 [-0.129, -0.057] | – | descriptive |
| qmix_labels − QMIX | auc_id | 0.769 (10) | 0.807 (30) | -0.039 [-0.074, -0.005] | – | descriptive |
| qmix_labels − no message | id_12k | 0.819 (10) | 0.903 (20) | -0.083 [-0.128, -0.042] | – | descriptive |
| qmix_labels − QMIX | id_12k | 0.819 (10) | 0.863 (30) | -0.044 [-0.093, +0.004] | – | descriptive |
| copa_k4 − no message | auc_id | 0.825 (10) | 0.861 (20) | -0.036 [-0.072, -0.004] | – | descriptive |
| copa_k4 − QMIX | auc_id | 0.825 (10) | 0.807 (30) | +0.018 [-0.017, +0.047] | – | descriptive |
| copa_k4 − no message | id_12k | 0.842 (10) | 0.903 (20) | -0.061 [-0.116, -0.013] | – | descriptive |
| copa_k4 − QMIX | id_12k | 0.842 (10) | 0.863 (30) | -0.021 [-0.079, +0.032] | – | descriptive |
| command − no message | auc_id | 0.870 (20) | 0.861 (20) | +0.008 [-0.018, +0.034] | – | descriptive |
| command − QMIX | auc_id | 0.870 (20) | 0.807 (30) | +0.062 [+0.038, +0.086] | – | descriptive |
| command − no message | id_12k | 0.879 (20) | 0.903 (20) | -0.023 [-0.063, +0.014] | – | descriptive |
| command − QMIX | id_12k | 0.879 (20) | 0.863 (30) | +0.016 [-0.029, +0.060] | – | descriptive |
