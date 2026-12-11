### eval_id (seeds: {'M2_plain': 20, 'C_randproj': 20, 'vdn': 10})

| test | contrast | Δ | 95% CI | p | p (Holm) | confirmed |
|---|---|---:|---|---:|---:|---|
| E1a | agreement M2_plain - C_randproj | -0.031 | [-0.062, +0.001] | 0.0510 | 0.0510 | no |
| E1b | probe acc M2_plain - C_randproj | -0.091 | [-0.142, -0.038] | 0.0006 | 0.0012 | no |
| E1c | SR(Master z) - SR(shuffled z), M2_plain | +0.113 | [+0.073, +0.151] | 0.0001 | 0.0003 | yes |

| arm | E1a agreement | E1a vs 0.5 (Δ, p) | mean Δ gap | triples/seed | ties/seed | E1b acc (episode CV) | E1b acc (cell-grouped CV) | majority | SR Master z | SR shuffled z | E1c drop [CI] |
|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---|
| M2_plain | 0.487 [0.473, 0.501] | -0.013, p=0.0681 | -0.0001 | 1553 | 31 | 0.580 [0.546, 0.615] | 0.354 [0.319, 0.390] | 0.444 | 0.792 | 0.679 | 0.113 [0.073, 0.150] |
| C_randproj | 0.518 [0.491, 0.545] | +0.018, p=0.1954 | +0.0000 | 1421 | 39 | 0.670 [0.631, 0.708] | 0.337 [0.293, 0.379] | 0.444 | 0.768 | 0.770 | -0.003 [-0.014, 0.006] |

E1b sensitivity, cell-grouped CV: M2_plain - C_randproj = +0.017 [-0.038, +0.074], p = 0.5784 (not in the family).

S1 probes (CV accuracy, mean [95% CI] over seeds; majority-class rate in brackets):

| target | M2_plain | C_randproj | vdn |
|---|---|---|---|
| arrival | 0.580 [0.546, 0.616] (0.44) | 0.670 [0.631, 0.707] (0.44) | 0.759 [0.759, 0.759] (0.44) |
| ttc_first_pair | 0.577 [0.531, 0.619] (0.33) | 0.606 [0.540, 0.672] (0.33) | 1.000 [1.000, 1.000] (0.33) |
| hidden_h | 0.291 [0.274, 0.309] (0.33) | 0.164 [0.146, 0.182] (0.33) | 0.083 [0.076, 0.091] (0.33) |
| turn_combo | 0.553 [0.504, 0.598] (0.11) | 0.636 [0.601, 0.672] (0.11) | 0.574 [0.530, 0.617] (0.11) |
| first_entry | 0.613 [0.565, 0.663] (0.49) | 0.666 [0.634, 0.699] (0.49) | 0.639 [0.611, 0.667] (0.48) |

S2 z variance (mean over seeds): M2_plain: across episodes at t=0 0.6059, within episode over time 0.1362, median ratio 4.38; C_randproj: across episodes at t=0 0.0036, within episode over time 0.0013, median ratio 2.72

S5 (offset m: P(slow) / mean gap): M2_plain: -20: 0.271/-0.044, -15: 0.271/-0.044, -10: 0.271/-0.044, -5: 0.271/-0.044, +0: 0.270/-0.044, +5: 0.269/-0.044, +10: 0.268/-0.044, +15: 0.268/-0.044, +20: 0.266/-0.044; C_randproj: -20: 0.210/-0.078, -15: 0.210/-0.078, -10: 0.210/-0.078, -5: 0.210/-0.078, +0: 0.210/-0.078, +5: 0.210/-0.078, +10: 0.210/-0.078, +15: 0.210/-0.078, +20: 0.210/-0.078

Sanity: max |Q recomputed - Q eval| = 5.96e-07; episodes whose success differs from P10 = 0.

### eval_all (seeds: {'M2_plain': 20, 'C_randproj': 20, 'vdn': 10})

| test | contrast | Δ | 95% CI | p | p (Holm) | confirmed |
|---|---|---:|---|---:|---:|---|
| E1a | agreement M2_plain - C_randproj | -0.019 | [-0.047, +0.008] | 0.1738 | 0.1738 | no |
| E1b | probe acc M2_plain - C_randproj | -0.052 | [-0.097, -0.006] | 0.0246 | 0.0492 | no |
| E1c | SR(Master z) - SR(shuffled z), M2_plain | +0.153 | [+0.128, +0.178] | 0.0001 | 0.0003 | yes |

| arm | E1a agreement | E1a vs 0.5 (Δ, p) | mean Δ gap | triples/seed | ties/seed | E1b acc (episode CV) | E1b acc (cell-grouped CV) | majority | SR Master z | SR shuffled z | E1c drop [CI] |
|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---|
| M2_plain | 0.502 [0.488, 0.515] | +0.002, p=0.7868 | -0.0001 | 6305 | 117 | 0.518 [0.489, 0.548] | 0.439 [0.402, 0.478] | 0.389 | 0.802 | 0.649 | 0.153 [0.128, 0.177] |
| C_randproj | 0.521 [0.497, 0.545] | +0.021, p=0.0858 | +0.0000 | 5828 | 149 | 0.570 [0.537, 0.606] | 0.486 [0.452, 0.518] | 0.389 | 0.755 | 0.756 | -0.001 [-0.010, 0.005] |

E1b sensitivity, cell-grouped CV: M2_plain - C_randproj = -0.047 [-0.097, +0.003], p = 0.0657 (not in the family).

S1 probes (CV accuracy, mean [95% CI] over seeds; majority-class rate in brackets):

| target | M2_plain | C_randproj | vdn |
|---|---|---|---|
| arrival | 0.518 [0.489, 0.548] (0.39) | 0.570 [0.536, 0.606] (0.39) | 0.692 [0.651, 0.728] (0.39) |
| ttc_first_pair | 0.535 [0.504, 0.565] (0.33) | 0.544 [0.511, 0.579] (0.33) | 0.862 [0.848, 0.876] (0.33) |
| hidden_h | 0.428 [0.409, 0.447] (0.33) | 0.268 [0.248, 0.287] (0.33) | 0.219 [0.215, 0.222] (0.33) |
| turn_combo | 0.554 [0.518, 0.595] (0.11) | 0.614 [0.575, 0.655] (0.11) | 0.630 [0.584, 0.663] (0.11) |
| first_entry | 0.631 [0.598, 0.661] (0.52) | 0.585 [0.557, 0.613] (0.46) | 0.567 [0.533, 0.597] (0.44) |

S2 z variance (mean over seeds): M2_plain: across episodes at t=0 0.5538, within episode over time 0.1361, median ratio 4.23; C_randproj: across episodes at t=0 0.0039, within episode over time 0.0012, median ratio 2.97

S5 (offset m: P(slow) / mean gap): M2_plain: -20: 0.272/-0.045, -15: 0.273/-0.045, -10: 0.273/-0.045, -5: 0.273/-0.045, +0: 0.272/-0.045, +5: 0.271/-0.045, +10: 0.270/-0.045, +15: 0.270/-0.045, +20: 0.269/-0.045; C_randproj: -20: 0.214/-0.075, -15: 0.214/-0.075, -10: 0.214/-0.075, -5: 0.214/-0.075, +0: 0.214/-0.075, +5: 0.214/-0.075, +10: 0.214/-0.075, +15: 0.214/-0.075, +20: 0.214/-0.075

Sanity: max |Q recomputed - Q eval| = 5.96e-07; episodes whose success differs from P10 = 0.

### S3 per-cell eval_id H1 (M2_plain - C_zero_z, P10 episodes)

Cells with Δ > 0: 8, Δ < 0: 7, Δ = 0: 3; sign test p = 1.000; cells whose 95% CI excludes 0: 3.

| cell | SR M2_plain | SR C_zero_z | Δ [95% CI] |
|---|---:|---:|---|
| SCH:00:r3:LLL | 1.000 | 1.000 | +0.000 [+0.000, +0.000] |
| SCH:01:r2:LLL | 0.983 | 0.983 | +0.000 [-0.050, +0.050] |
| SCH:03:r0:LLR | 1.000 | 1.000 | +0.000 [+0.000, +0.000] |
| SCH:03:r1:LLR | 0.983 | 0.967 | +0.017 [-0.050, +0.100] |
| SCH:05:r2:LLS | 0.917 | 0.667 | +0.250 [+0.150, +0.350] |
| SCH:05:r3:LLS | 0.767 | 0.667 | +0.100 [+0.000, +0.217] |
| SCH:07:r2:LRR | 0.867 | 0.917 | -0.050 [-0.150, +0.067] |
| SCH:07:r3:LRR | 0.867 | 0.917 | -0.050 [-0.150, +0.067] |
| SCH:08:r2:LRS | 0.767 | 0.600 | +0.167 [+0.050, +0.300] |
| SCH:09:r3:LRS | 0.967 | 1.000 | -0.033 [-0.083, +0.000] |
| SCH:10:r0:LSS | 0.750 | 0.717 | +0.033 [-0.083, +0.150] |
| SCH:11:r2:LSS | 0.983 | 1.000 | -0.017 [-0.050, +0.000] |
| SCH:12:r1:RRR | 0.217 | 0.317 | -0.100 [-0.300, +0.100] |
| SCH:12:r3:RRR | 0.217 | 0.317 | -0.100 [-0.300, +0.117] |
| SCH:14:r3:RRS | 0.817 | 0.567 | +0.250 [+0.117, +0.383] |
| SCH:15:r0:RRS | 0.667 | 0.783 | -0.117 [-0.333, +0.083] |
| SCH:16:r1:RSS | 0.817 | 0.717 | +0.100 [-0.083, +0.300] |
| SCH:17:r2:SSS | 0.667 | 0.600 | +0.067 [-0.033, +0.183] |

### S4 failure taxonomy (P10 episodes; counts per seed)

**eval_id**

| arm | seeds | episodes/seed | crashes/seed | timeouts/seed | cc / cb | crashes by h (-40 / 0 / +30) | crashes by turn combo |
|---|---:|---:|---:|---:|---|---|---|
| M2_plain | 20 | 54 | 11.25 | 0.00 | 6.85 / 4.40 | 2.20 / 2.90 / 6.15 | LLL 0.05, LLR 0.05, LLS 0.95, LRR 0.80, LRS 0.80, LSS 0.80, RRR 4.70, RRS 1.55, RSS 0.55, SSS 1.00 |
| C_zero_z | 20 | 54 | 12.80 | 0.00 | 5.70 / 7.10 | 2.05 / 3.05 / 7.70 | LLL 0.05, LLR 0.10, LLS 2.00, LRR 0.50, LRS 1.20, LSS 0.85, RRR 4.10, RRS 1.95, RSS 0.85, SSS 1.20 |
| C_randproj | 20 | 54 | 12.55 | 0.00 | 6.10 / 6.45 | 2.10 / 3.10 / 7.35 | LLS 2.00, LRR 0.40, LRS 1.40, LSS 0.65, RRR 4.80, RRS 1.50, RSS 0.60, SSS 1.20 |
| vdn | 10 | 54 | 12.40 | 0.00 | 4.60 / 7.80 | 1.60 / 2.60 / 8.20 | LLS 1.90, LRR 0.60, LRS 1.50, LSS 0.80, RRR 4.00, RRS 1.90, RSS 0.50, SSS 1.20 |

**eval_all**

| arm | seeds | episodes/seed | crashes/seed | timeouts/seed | cc / cb | crashes by h (-40 / 0 / +30) | crashes by turn combo |
|---|---:|---:|---:|---:|---|---|---|
| M2_plain | 20 | 216 | 42.80 | 0.00 | 24.75 / 18.05 | 8.00 / 9.50 / 25.30 | LLL 0.40, LLR 2.60, LLS 3.20, LRR 3.20, LRS 4.00, LSS 3.80, RRR 14.10, RRS 5.10, RSS 1.80, SSS 4.60 |
| C_zero_z | 20 | 216 | 55.90 | 0.00 | 28.20 / 27.70 | 8.90 / 12.70 / 34.30 | LLL 0.40, LLR 4.00, LLS 6.60, LRR 4.70, LRS 6.30, LSS 3.90, RRR 15.10, RRS 6.60, RSS 3.00, SSS 5.30 |
| C_randproj | 20 | 216 | 53.00 | 0.00 | 26.60 / 26.40 | 9.20 / 11.80 / 32.00 | LLL 0.10, LLR 2.80, LLS 7.00, LRR 4.40, LRS 6.90, LSS 2.90, RRR 15.70, RRS 5.20, RSS 2.40, SSS 5.60 |
| vdn | 10 | 216 | 50.60 | 0.00 | 23.00 / 27.60 | 6.40 / 9.20 / 35.00 | LLR 3.60, LLS 6.20, LRR 5.40, LRS 5.40, LSS 3.60, RRR 13.20, RRS 5.60, RSS 1.80, SSS 5.80 |

