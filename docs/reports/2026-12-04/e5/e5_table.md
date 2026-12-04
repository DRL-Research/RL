| Approach | SC eval_id | SC eval_all | SCH eval_id | SCH eval_all | SCH-egof eval_id (P10) | SCH-egof eval_all (P10) |
|---|---:|---:|---:|---:|---:|---:|
| AIM/FCFS (rule) | 100.0 [82, 100] (n=18) | 100.0 [95, 100] (n=72) | 90.7 [80, 96] (n=54) | 92.6 [88, 95] (n=216) | 90.7 [80, 96] (n=54) | 92.6 [88, 95] (n=216) |
| Fixed-time light (rule) | 72.2 [49, 88] (n=18) | 81.9 [72, 89] (n=72) | 74.1 [61, 84] (n=54) | 81.9 [76, 87] (n=216) | 74.1 [61, 84] (n=54) | 81.9 [76, 87] (n=216) |
| IDM (rule, re-run) | 72.2 [49, 88] (n=18) | 69.4 [58, 79] (n=72) | 72.2 [59, 82] (n=54) | 69.4 [63, 75] (n=216) | 72.2 [59, 82] (n=54) | 69.4 [63, 75] (n=216) |
| VDN | 86.7 ± 10.8 (5 s) | 84.7 ± 3.7 (5 s) | 74.8 ± 4.5 (5 s) | 72.0 ± 6.1 (5 s) | 77.0 ± 4.5 (10 s) | 76.6 ± 2.0 (10 s) |
| QMIX | 86.7 ± 6.3 (5 s) | 83.1 ± 2.5 (5 s) | 68.5 ± 9.3 (5 s) | 68.2 ± 4.2 (5 s) | – | – |
| MAPPO | 64.4 ± 13.4 (5 s) | 65.8 ± 9.3 (5 s) | 71.1 ± 7.2 (5 s) | 66.9 ± 8.0 (5 s) | – | – |
| IPPO | 63.3 ± 21.0 (5 s) | 57.2 ± 20.3 (5 s) | 44.8 ± 22.8 (5 s) | 43.7 ± 17.8 (5 s) | – | – |
| VDN-full | 35.6 ± 11.5 (5 s) | 67.8 ± 6.7 (5 s) | 44.1 ± 9.1 (5 s) | 64.5 ± 5.1 (5 s) | 78.3 ± 8.4 (10 s) | 80.4 ± 6.9 (10 s) |
| MAPS-Q, z = 0 | 81.1 ± 3.0 (5 s) | 82.5 ± 2.3 (5 s) | 72.6 ± 8.9 (10 s) | 71.4 ± 3.7 (10 s) | 76.3 ± 6.9 (20 s) | 74.1 ± 6.0 (20 s) |
| MAPS-Q (ours) | 86.7 ± 5.0 (5 s) | 85.3 ± 2.3 (5 s) | 74.3 ± 5.2 (10 s) | 71.0 ± 3.4 (10 s) | 79.2 ± 5.0 (20 s) | 80.2 ± 4.2 (20 s) |
| VDN-priv | – | – | – | – | 82.4 ± 7.1 (10 s) | 82.4 ± 5.1 (10 s) |
| TarMAC | – | – | – | – | 81.9 ± 5.9 (10 s) | 77.9 ± 4.2 (10 s) |

| Rule | column | SR % [Wilson 95%] | Coll. % [Wilson 95%] | Timeout % | ATT (s, own successes) | episodes |
|---|---|---:|---:|---:|---:|---:|
| AIM/FCFS (rule) | SC eval_id | 100.0 [82.4, 100.0] | 0.0 [0.0, 17.6] | 0.0 | 8.22 | 18 |
| AIM/FCFS (rule) | SC eval_all | 100.0 [94.9, 100.0] | 0.0 [0.0, 5.1] | 0.0 | 8.78 | 72 |
| AIM/FCFS (rule) | SCH eval_id | 90.7 [80.1, 96.0] | 9.3 [4.0, 19.9] | 0.0 | 8.42 | 54 |
| AIM/FCFS (rule) | SCH eval_all | 92.6 [88.3, 95.4] | 7.4 [4.6, 11.7] | 0.0 | 8.76 | 216 |
| AIM/FCFS (rule) | SCH-egof eval_id (P10) | 90.7 [80.1, 96.0] | 9.3 [4.0, 19.9] | 0.0 | 8.42 | 54 |
| AIM/FCFS (rule) | SCH-egof eval_all (P10) | 92.6 [88.3, 95.4] | 7.4 [4.6, 11.7] | 0.0 | 8.76 | 216 |
| Fixed-time light (rule) | SC eval_id | 72.2 [49.1, 87.5] | 27.8 [12.5, 50.9] | 0.0 | 12.62 | 18 |
| Fixed-time light (rule) | SC eval_all | 81.9 [71.5, 89.1] | 18.1 [10.9, 28.5] | 0.0 | 13.33 | 72 |
| Fixed-time light (rule) | SCH eval_id | 74.1 [61.1, 83.9] | 25.9 [16.1, 38.9] | 0.0 | 13.33 | 54 |
| Fixed-time light (rule) | SCH eval_all | 81.9 [76.3, 86.5] | 18.1 [13.5, 23.7] | 0.0 | 13.91 | 216 |
| Fixed-time light (rule) | SCH-egof eval_id (P10) | 74.1 [61.1, 83.9] | 25.9 [16.1, 38.9] | 0.0 | 13.33 | 54 |
| Fixed-time light (rule) | SCH-egof eval_all (P10) | 81.9 [76.3, 86.5] | 18.1 [13.5, 23.7] | 0.0 | 13.91 | 216 |
| IDM (rule, re-run) | SC eval_id | 72.2 [49.1, 87.5] | 27.8 [12.5, 50.9] | 0.0 | 6.64 | 18 |
| IDM (rule, re-run) | SC eval_all | 69.4 [58.0, 78.9] | 30.6 [21.1, 42.0] | 0.0 | 6.83 | 72 |
| IDM (rule, re-run) | SCH eval_id | 72.2 [59.1, 82.4] | 27.8 [17.6, 40.9] | 0.0 | 7.18 | 54 |
| IDM (rule, re-run) | SCH eval_all | 69.4 [63.0, 75.2] | 30.6 [24.8, 37.0] | 0.0 | 7.21 | 216 |
| IDM (rule, re-run) | SCH-egof eval_id (P10) | 72.2 [59.1, 82.4] | 27.8 [17.6, 40.9] | 0.0 | 7.18 | 54 |
| IDM (rule, re-run) | SCH-egof eval_all (P10) | 69.4 [63.0, 75.2] | 30.6 [24.8, 37.0] | 0.0 | 7.21 | 216 |

| Learner | column | Coll. % | ATT (s) | seeds | source |
|---|---|---:|---:|---:|---|
| VDN | SC eval_id | 13.3 | 7.55 | 5 | `results/P5/F4/vdn` |
| VDN | SC eval_all | 15.6 | 7.64 | 5 | `results/P5/F4/vdn` |
| VDN | SCH eval_id | 25.2 | 7.44 | 5 | `results/P6/SCH/vdn` |
| VDN | SCH eval_all | 28.0 | 7.40 | 5 | `results/P6/SCH/vdn` |
| VDN | SCH-egof eval_id (P10) | 23.0 | 7.40 | 10 | `results/P10/vdn` |
| VDN | SCH-egof eval_all (P10) | 23.4 | 7.44 | 10 | `results/P10/vdn` |
| QMIX | SC eval_id | 13.3 | 7.48 | 5 | `results/P5/F4/qmix` |
| QMIX | SC eval_all | 16.9 | 7.41 | 5 | `results/P5/F4/qmix` |
| QMIX | SCH eval_id | 31.5 | 7.83 | 5 | `results/P6/SCH/qmix` |
| QMIX | SCH eval_all | 31.8 | 7.76 | 5 | `results/P6/SCH/qmix` |
| MAPPO | SC eval_id | 35.6 | 7.19 | 5 | `results/P5/F4/mappo` |
| MAPPO | SC eval_all | 34.2 | 7.24 | 5 | `results/P5/F4/mappo` |
| MAPPO | SCH eval_id | 28.9 | 7.54 | 5 | `results/P6/SCH/mappo` |
| MAPPO | SCH eval_all | 33.1 | 7.51 | 5 | `results/P6/SCH/mappo` |
| IPPO | SC eval_id | 36.7 | 7.18 | 5 | `results/P5/F4/ippo` |
| IPPO | SC eval_all | 42.8 | 7.14 | 5 | `results/P5/F4/ippo` |
| IPPO | SCH eval_id | 55.2 | 7.74 | 5 | `results/P6/SCH/ippo` |
| IPPO | SCH eval_all | 56.4 | 7.73 | 5 | `results/P6/SCH/ippo` |
| VDN-full | SC eval_id | 64.4 | 8.88 | 5 | `results/P5/F4/vdn_full` |
| VDN-full | SC eval_all | 32.5 | 9.05 | 5 | `results/P5/F4/vdn_full` |
| VDN-full | SCH eval_id | 55.9 | 9.36 | 5 | `results/P6/SCH/vdn_full` |
| VDN-full | SCH eval_all | 35.5 | 9.34 | 5 | `results/P6/SCH/vdn_full` |
| VDN-full | SCH-egof eval_id (P10) | 21.7 | 8.83 | 10 | `results/P10/vdn_full` |
| VDN-full | SCH-egof eval_all (P10) | 19.9 | 9.10 | 10 | `results/P10/vdn_full` |
| MAPS-Q, z = 0 | SC eval_id | 18.9 | 7.36 | 5 | `results/P5/F4/maps_q3_zero_z` |
| MAPS-Q, z = 0 | SC eval_all | 17.8 | 7.45 | 5 | `results/P5/F4/maps_q3_zero_z` |
| MAPS-Q, z = 0 | SCH eval_id | 27.4 | 7.56 | 10 | `results/P6/SCH/maps_q3_zero_z` |
| MAPS-Q, z = 0 | SCH eval_all | 28.7 | 7.52 | 10 | `results/P6/SCH/maps_q3_zero_z` |
| MAPS-Q, z = 0 | SCH-egof eval_id (P10) | 23.7 | 7.37 | 20 | `results/P10/C_zero_z` |
| MAPS-Q, z = 0 | SCH-egof eval_all (P10) | 25.9 | 7.40 | 20 | `results/P10/C_zero_z` |
| MAPS-Q (ours) | SC eval_id | 13.3 | 7.59 | 5 | `results/P5/F4/maps_q3` |
| MAPS-Q (ours) | SC eval_all | 14.7 | 7.73 | 5 | `results/P5/F4/maps_q3` |
| MAPS-Q (ours) | SCH eval_id | 25.7 | 7.88 | 10 | `results/P6/SCH/maps_q3` |
| MAPS-Q (ours) | SCH eval_all | 29.1 | 7.88 | 10 | `results/P6/SCH/maps_q3` |
| MAPS-Q (ours) | SCH-egof eval_id (P10) | 20.8 | 7.78 | 20 | `results/P10/M2_plain` |
| MAPS-Q (ours) | SCH-egof eval_all (P10) | 19.8 | 7.82 | 20 | `results/P10/M2_plain` |
| VDN-priv | SCH-egof eval_id (P10) | 17.6 | 8.46 | 10 | `results/P10/vdn_priv` |
| VDN-priv | SCH-egof eval_all (P10) | 17.7 | 8.72 | 10 | `results/P10/vdn_priv` |
| TarMAC | SCH-egof eval_id (P10) | 18.1 | 7.53 | 10 | `results/P10/tarmac` |
| TarMAC | SCH-egof eval_all (P10) | 22.2 | 7.54 | 10 | `results/P10/tarmac` |
