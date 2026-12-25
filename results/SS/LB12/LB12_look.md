# LB12 (SC12RW): every arm trained with both label types, one-sided alpha 0.025, Holm over 4

| a − b | endpoint | a (n) | b (n) | difference [95% CI] | p Holm | significant? |
|---|---|---:|---:|---|---:|---|
| MAPS − qmix_labels | auc_id | 0.846 (20) | 0.670 (10) | +0.176 [+0.121, +0.234] | 0.0000 | yes |
| MAPS − qmix_labels | id_12k | 0.890 (20) | 0.791 (10) | +0.099 [+0.069, +0.131] | 0.0000 | yes |
| MAPS − command | auc_id | 0.846 (20) | 0.831 (20) | +0.016 [-0.005, +0.038] | 0.0683 | no |
| MAPS − command | id_12k | 0.890 (20) | 0.843 (20) | +0.047 [+0.020, +0.076] | 0.0004 | yes |
| qmix_labels − no message | auc_id | 0.670 (10) | 0.792 (10) | -0.121 [-0.183, -0.062] | – | descriptive |
| qmix_labels − QMIX | auc_id | 0.670 (10) | 0.721 (20) | -0.051 [-0.115, +0.009] | – | descriptive |
| qmix_labels − no message | id_12k | 0.791 (10) | 0.814 (10) | -0.024 [-0.068, +0.024] | – | descriptive |
| qmix_labels − QMIX | id_12k | 0.791 (10) | 0.818 (20) | -0.028 [-0.063, +0.007] | – | descriptive |
| command − no message | auc_id | 0.831 (20) | 0.792 (10) | +0.039 [+0.010, +0.068] | – | descriptive |
| command − QMIX | auc_id | 0.831 (20) | 0.721 (20) | +0.109 [+0.077, +0.143] | – | descriptive |
| command − no message | id_12k | 0.843 (20) | 0.814 (10) | +0.029 [-0.013, +0.073] | – | descriptive |
| command − QMIX | id_12k | 0.843 (20) | 0.818 (20) | +0.025 [-0.008, +0.057] | – | descriptive |
