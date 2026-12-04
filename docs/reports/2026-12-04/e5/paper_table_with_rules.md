# Paper Table 1 with the E5 rule rows (generated 2026-12-04)

`scripts/analysis/paper_table.py docs/reports/2026-12-04/e5` + `paper_table_render.py` (rows "AIM/FCFS (rule)" and
"Fixed-time light (rule)" added; E5 runs `results/E5/{fcfs,traffic_light}/{SC,SCH}/eval_id`). Rules are deterministic
(one run, no ±) and are included in the bold/underline ranking. SCH-egof* (P9 eval_val) has no rule run: the rules
were not evaluated on SCH eval_val. Column definitions as in `docs/knowledge/RESULTS_TABLE.md` (not modified).

| Approach | SC SR ↑ | SC Coll. ↓ | SC ATT ↓ | SCH SR ↑ | SCH Coll. ↓ | SCH ATT ↓ | SCH-egof* SR ↑ | SCH-egof* Coll. ↓ | SCH-egof* ATT ↓ | SCH-egof† SR ↑ | SCH-egof† Coll. ↓ | SCH-egof† ATT ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IDM | 72 | 28 | **6.6** | 72 | 28 | **7.2** | 70 | 30 | **7.2** | 72 | 28 | **7.2** |
| AIM/FCFS (rule) | **100** | **0** | 8.2 | **91** | **9** | 8.4 | – | – | – | **91** | **9** | 8.4 |
| Fixed-time light (rule) | 72 | 28 | 12.6 | 74 | 26 | 13.3 | – | – | – | 74 | 26 | 13.3 |
| IPPO | 63 ± 21 | 37 ± 21 | <u>7.2 ± 0.6</u> | 45 ± 23 | 55 ± 23 | 7.7 ± 1.2 | – | – | – | – | – | – |
| MAPPO | 64 ± 13 | 36 ± 13 | <u>7.2 ± 0.4</u> | 71 ± 7 | 29 ± 7 | 7.5 ± 0.4 | – | – | – | – | – | – |
| VDN | <u>87 ± 11</u> | <u>13 ± 11</u> | 7.5 ± 0.4 | <u>75 ± 4</u> | <u>25 ± 4</u> | <u>7.4 ± 0.2</u> | 75 ± 5 | 25 ± 5 | <u>7.5 ± 0.2</u> | 77 ± 4 | 23 ± 4 | <u>7.4 ± 0.2</u> |
| QMIX | <u>87 ± 6</u> | <u>13 ± 6</u> | 7.5 ± 0.1 | 69 ± 9 | 31 ± 9 | 7.8 ± 0.4 | – | – | – | – | – | – |
| Central PPO (global) | 18 ± 7 | 82 ± 7 | 10.1 ± 1.6 | 30 ± 7 | 70 ± 8 | 9.3 ± 1.3 | – | – | – | – | – | – |
| Uncompressed (own+global) | 20 ± 19 | 80 ± 19 | 7.7 ± 0.9 | 33 ± 10 | 67 ± 10 | 8.3 ± 0.8 | – | – | – | – | – | – |
| VDN-full (own+global) | 36 ± 12 | 64 ± 12 | 8.9 ± 0.8 | 44 ± 9 | 56 ± 9 | 9.4 ± 0.5 | **81 ± 8** | **19 ± 8** | 9.5 ± 0.8 | 78 ± 8 | 22 ± 8 | 8.8 ± 0.7 |
| VDN-priv (all cars' states) | – | – | – | – | – | – | **81 ± 4** | **19 ± 4** | 8.8 ± 0.4 | <u>82 ± 7</u> | <u>18 ± 7</u> | 8.5 ± 0.9 |
| CommNet | – | – | – | – | – | – | 76 ± 5 | 24 ± 5 | 7.6 ± 0.2 | – | – | – |
| TarMAC | – | – | – | – | – | – | <u>80 ± 5</u> | <u>20 ± 5</u> | 7.7 ± 0.1 | <u>82 ± 6</u> | <u>18 ± 6</u> | 7.5 ± 0.3 |
| Direct per-car commands (E2) | – | – | – | – | – | – | 73 ± 6 | 27 ± 6 | 7.6 ± 0.3 | – | – | – |
| COPA-style coach, K = 4 (E3) | – | – | – | – | – | – | 78 ± 8 | 22 ± 8 | 8.1 ± 0.4 | – | – | – |
| MAPS, PPO (paper method, fixed) | 50 ± 20 | 51 ± 19 | 8.1 ± 1.5 | – | – | – | – | – | – | – | – | – |
| MAPS-Q, shuffled z (control) | – | – | – | – | – | – | – | – | – | 76 ± 5 | 24 ± 5 | <u>7.4 ± 0.2</u> |
| MAPS-Q, frozen random Master (control) | – | – | – | – | – | – | – | – | – | 77 ± 4 | 23 ± 4 | <u>7.4 ± 0.2</u> |
| MAPS-Q, z = 0 (control) | 81 ± 3 | 19 ± 3 | 7.4 ± 0.1 | 73 ± 9 | 27 ± 9 | 7.6 ± 0.3 | 70 ± 7 | 30 ± 7 | 7.6 ± 0.4 | 76 ± 7 | 24 ± 7 | <u>7.4 ± 0.2</u> |
| MAPS-Q (ours) | <u>87 ± 5</u> | <u>13 ± 5</u> | 7.6 ± 0.4 | 74 ± 5 | 26 ± 5 | 7.9 ± 0.4 | 77 ± 4 | 23 ± 4 | 8.3 ± 0.4 | 79 ± 5 | 21 ± 5 | 7.8 ± 0.3 |
