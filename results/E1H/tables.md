Seeds: {'M2_plain': 20, 'C_zero_z': 20, 'C_randproj': 20}

| test | contrast | Δ | 95% CI | p | p (Holm) | confirmed |
|---|---|---:|---|---:|---:|---|
| H1h-a | probe acc(M2_plain z0) - 1/3 | +0.136 | [+0.115, +0.157] | 0.0001 | 0.0004 | yes |
| H1h-b | probe acc(M2_plain z0) - acc(random 4-d proj of Master input) | +0.113 | [+0.091, +0.135] | 0.0001 | 0.0004 | yes |
| H2h | sign agreement (crossing Workers) - 0.5, M2_plain | -0.026 | [-0.058, +0.005] | 0.1079 | 0.2158 | no |
| H3h | [SR(+30) - SR(other h)] M2_plain - C_zero_z | +0.034 | [-0.018, +0.084] | 0.1862 | 0.2158 | no |

Probe accuracy for h (3 classes, chance 1/3), mean [95% CI] over seeds:

| feature | CV | M2_plain | C_randproj |
|---|---|---|---|
| z at t=0 | base-grouped (confirmatory) | 0.469 [0.448, 0.491] | 0.355 [0.346, 0.365] |
| mean z, t=0..2 | base-grouped | 0.507 [0.486, 0.528] | 0.362 [0.349, 0.376] |
| z at t=0 | cell-grouped | 0.498 [0.478, 0.517] | 0.363 [0.355, 0.371] |
| z at t=0 | episode (leaky) | 0.487 [0.467, 0.507] | 0.329 [0.320, 0.338] |
| random 4-d proj of Master input | base-grouped (comparator) | 0.356 [0.354, 0.358] | 0.356 [0.354, 0.358] |
| full 25-d Master input | base-grouped (upper bound) | 0.306 [0.306, 0.306] | 0.306 [0.306, 0.306] |
| full 25-d Master input | cell-grouped | 0.438 [0.438, 0.438] | 0.438 [0.438, 0.438] |
| full 25-d Master input | episode (leaky) | 0.401 [0.401, 0.401] | 0.401 [0.401, 0.401] |

H2h counterfactual background shift (fraction of non-tie records with sign(Δ gap) = sign(h' - h)):

| arm | crossing agree | records/seed (ties) | mean abs Δ | non-crossing agree | non-crossing records/seed | non-crossing P(Δ>0 | closer) | mean abs Δ (non-crossing) |
|---|---|---:|---:|---|---:|---|---:|
| M2_plain | 0.474 [0.441, 0.504] | 8847 (200) | 0.0458 | 0.374 [0.338, 0.412] | 2807 | 0.382 [0.343, 0.422] | 0.0389 |
| C_randproj | 0.529 [0.498, 0.559] | 8856 (227) | 0.0008 | 0.519 [0.484, 0.554] | 2808 | 0.525 [0.482, 0.564] | 0.0007 |

Behaviour on the E1H set (SR mean [95% CI]; crashes / timeouts per seed out of 216 episodes per h):

| arm | SR all | SR P10 eval_all | SR h=-40 | SR h=0 | SR h=+30 | G = SR(+30) - SR(others) | crashes cc / cb (-40, 0, +30) | timeouts (-40, 0, +30) |
|---|---|---:|---|---|---|---|---|---|
| M2_plain | 0.767 [0.755, 0.777] | 0.802 | 0.863 [0.843, 0.882] | 0.828 [0.814, 0.843] | 0.608 [0.584, 0.628] | -0.237 [-0.266, -0.209] | 29.5/0.1, 29.2/7.8, 25.8/58.9 | 0.0, 0.0, 0.0 |
| C_zero_z | 0.760 [0.742, 0.773] | 0.741 | 0.860 [0.828, 0.885] | 0.841 [0.814, 0.862] | 0.579 [0.555, 0.604] | -0.272 [-0.313, -0.226] | 30.3/0.0, 32.3/2.0, 23.6/67.4 | 0.0, 0.0, 0.0 |
| C_randproj | 0.763 [0.755, 0.772] | 0.755 | 0.866 [0.847, 0.886] | 0.841 [0.828, 0.855] | 0.583 [0.557, 0.608] | -0.270 [-0.309, -0.233] | 28.8/0.1, 31.3/3.1, 22.9/67.1 | 0.0, 0.0, 0.0 |

Secondary contrasts (not in the family):

- mean-z (t=0..2) probe - random projection, M2_plain: +0.151 [+0.130, +0.173], p = 0.0001
- z0 probe M2_plain - C_randproj: +0.114 [+0.092, +0.138], p = 0.0001
- H2h agreement - 0.5, C_randproj: +0.029 [-0.002, +0.059], p = 0.0620
- SR M2_plain - C_zero_z at h=-40: +0.002 [-0.030, +0.040], p = 0.9010
- SR M2_plain - C_zero_z at h=+0: -0.012 [-0.038, +0.018], p = 0.3790
- SR M2_plain - C_zero_z at h=+30: +0.029 [-0.003, +0.061], p = 0.0760

Sanity: max |rebuilt Master state - env state| = 0.00e+00; max |z recomputed - z| = 2.38e-07; canon k mismatches = 0; distinct t=0 states per seed (M2_plain) = 648 of 648; z0 total variance M2_plain 0.565, C_randproj 0.0039.

