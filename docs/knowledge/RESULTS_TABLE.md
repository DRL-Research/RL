# Current best results in the paper's Table 1 format

Generated 2026-12-02 (updated 11:45 with E2/E3; 2026-12-03 with the P10 held-out SCH-egof† column) by `scripts/analysis/paper_table.py <outdir>` + `paper_table_render.py <outdir>/paper_table.json <md> <tex>` from the per-episode eval files.

**Metrics:**
- **SR:** success rate, %. All controlled cars arrive and none crash.
- **Coll.:** episodes with any controlled-car collision, %.
- **ATT:** average traversal time in seconds (policy runs at 1 Hz) of the controlled cars, over each method's *own* successful episodes.
- **Format:** mean ± std (ddof 1) across training seeds.
- **Marking:** bold = best, underline = second-best in each column, on the rounded mean. Ties are all marked.
- **IDM** is a deterministic rule (one run), so it has no ±.

**Columns.** All are single intersections. Double intersection and roundabout have not been ported to the single-Master setup.

| column | layout | split | seeds | episodes / seed | source |
|---|---|---|---|---|---|
| **SC** | 3 controlled + 2 background, conflict-requiring configs, absolute Worker obs | eval_id, held-out config × rotation cells (pre-registered final, P2/P5) | 5 | 18 | `results/P5/F4/*` (links into P2/P3/P4), IDM `RL-sb/results/P2/F/idm` |
| **SCH** | SC + hidden background-car shift h ∈ {−40, 0, +30} m, absolute obs | eval_id (pre-registered final, P6) | 5; MAPS-Q and z = 0 have 10 | 54 | `results/P6/SCH/*` |
| **SCH-egof\*** | SCH with rotation-invariant own-frame Worker obs and a canonical Master | **eval_val, selection data; exploratory** (P9) | 10; CommNet 5 | 54 | `results/P9/{L,S}/SCH/*` |
| **SCH-egof†** | same as SCH-egof\*, trained on id_train | **eval_id, held-out config × rotation cells; P10 pre-registered confirmation** (SCH itself chosen post hoc after P9) | 20 for MAPS-Q, z = 0, frozen random Master; 10 for the rest | 54 (18 cells × 3 h) | `results/P10/*` |

IDM on SCH (both splits) was evaluated on 2026-12-02 for this table, with P2's tuned headway 1.5 → `results/IDM_SCH`. IDM ignores the obs frame, and its eval_id episodes are the same 54 (scenario, env seed) pairs as P10's, so the IDM eval_id run fills the SCH-egof† column too.

**Which run is "MAPS-Q (ours)" in each column:**
- SC, SCH: MAPS-Q v3 (`maps_q3`: residual z, z dropout 0.3, warm-up 0.3, Master lr 1e-4).
- SCH-egof\*, SCH-egof†: `M2_plain` (plain z concatenation, canonical Master).
- Frozen random Master = `C_randproj` (untrained Master, z is a random projection of the state); shuffled z = `C_shuffled` (z from another episode). P10 only.
- "MAPS-Q, z = 0" is the same network trained and run with z ≡ 0.
- E2 = MAPS-Q whose attention Master sends each car a learned 1-bit command. E3 = MAPS-Q whose attention Master sends each car its own strategy vector, held for 4 steps (COPA analogue). Both are from the E23 screen and use the P9 settings.
- "MAPS, PPO" is the paper's original training path after the bug fixes (MAPS-v2, P3).

| Approach | SC SR ↑ | SC Coll. ↓ | SC ATT ↓ | SCH SR ↑ | SCH Coll. ↓ | SCH ATT ↓ | SCH-egof* SR ↑ | SCH-egof* Coll. ↓ | SCH-egof* ATT ↓ | SCH-egof† SR ↑ | SCH-egof† Coll. ↓ | SCH-egof† ATT ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IDM | 72 | 28 | **6.6** | 72 | 28 | **7.2** | 70 | 30 | **7.2** | 72 | 28 | **7.2** |
| IPPO | 63 ± 21 | 37 ± 21 | <u>7.2 ± 0.6</u> | 45 ± 23 | 55 ± 23 | 7.7 ± 1.2 | – | – | – | – | – | – |
| MAPPO | 64 ± 13 | 36 ± 13 | <u>7.2 ± 0.4</u> | 71 ± 7 | 29 ± 7 | 7.5 ± 0.4 | – | – | – | – | – | – |
| VDN | **87 ± 11** | **13 ± 11** | 7.5 ± 0.4 | **75 ± 4** | **25 ± 4** | <u>7.4 ± 0.2</u> | 75 ± 5 | 25 ± 5 | <u>7.5 ± 0.2</u> | 77 ± 4 | 23 ± 4 | <u>7.4 ± 0.2</u> |
| QMIX | **87 ± 6** | **13 ± 6** | 7.5 ± 0.1 | 69 ± 9 | 31 ± 9 | 7.8 ± 0.4 | – | – | – | – | – | – |
| Central PPO (global) | 18 ± 7 | 82 ± 7 | 10.1 ± 1.6 | 30 ± 7 | 70 ± 8 | 9.3 ± 1.3 | – | – | – | – | – | – |
| Uncompressed (own+global) | 20 ± 19 | 80 ± 19 | 7.7 ± 0.9 | 33 ± 10 | 67 ± 10 | 8.3 ± 0.8 | – | – | – | – | – | – |
| VDN-full (own+global) | 36 ± 12 | 64 ± 12 | 8.9 ± 0.8 | 44 ± 9 | 56 ± 9 | 9.4 ± 0.5 | **81 ± 8** | **19 ± 8** | 9.5 ± 0.8 | 78 ± 8 | 22 ± 8 | 8.8 ± 0.7 |
| VDN-priv (all cars' states) | – | – | – | – | – | – | **81 ± 4** | **19 ± 4** | 8.8 ± 0.4 | **82 ± 7** | **18 ± 7** | 8.5 ± 0.9 |
| CommNet | – | – | – | – | – | – | 76 ± 5 | 24 ± 5 | 7.6 ± 0.2 | – | – | – |
| TarMAC | – | – | – | – | – | – | <u>80 ± 5</u> | <u>20 ± 5</u> | 7.7 ± 0.1 | **82 ± 6** | **18 ± 6** | 7.5 ± 0.3 |
| Direct per-car commands (E2) | – | – | – | – | – | – | 73 ± 6 | 27 ± 6 | 7.6 ± 0.3 | – | – | – |
| COPA-style coach, K = 4 (E3) | – | – | – | – | – | – | 78 ± 8 | 22 ± 8 | 8.1 ± 0.4 | – | – | – |
| MAPS, PPO (paper method, fixed) | 50 ± 20 | 51 ± 19 | 8.1 ± 1.5 | – | – | – | – | – | – | – | – | – |
| MAPS-Q, shuffled z (control) | – | – | – | – | – | – | – | – | – | 76 ± 5 | 24 ± 5 | <u>7.4 ± 0.2</u> |
| MAPS-Q, frozen random Master (control) | – | – | – | – | – | – | – | – | – | 77 ± 4 | 23 ± 4 | <u>7.4 ± 0.2</u> |
| MAPS-Q, z = 0 (control) | <u>81 ± 3</u> | <u>19 ± 3</u> | 7.4 ± 0.1 | 73 ± 9 | 27 ± 9 | 7.6 ± 0.3 | 70 ± 7 | 30 ± 7 | 7.6 ± 0.4 | 76 ± 7 | 24 ± 7 | <u>7.4 ± 0.2</u> |
| MAPS-Q (ours) | **87 ± 5** | **13 ± 5** | 7.6 ± 0.4 | <u>74 ± 5</u> | <u>26 ± 5</u> | 7.9 ± 0.4 | 77 ± 4 | 23 ± 4 | 8.3 ± 0.4 | <u>79 ± 5</u> | <u>21 ± 5</u> | 7.8 ± 0.3 |

\* SCH-egof\* is selection data (P9 eval_val), not a held-out split.
† SCH-egof† is P10 eval_id (held-out). Pre-registered test, but SCH was selected post hoc after failing gate G3 in P9. The episode count is 54 (18 × 3 h), not the 90 the prereg text states; the pipeline ran the manifest as-is.

## Reading the table
- **SC:** MAPS-Q ties VDN and QMIX (87%). The pre-registered test: Δ = 0.000, Holm p = 1.0. It is far ahead of every arm that feeds the raw global state to the agents (18–36%). That compression result is the one consistent positive.
- **SCH:** MAPS-Q (74%) ≈ VDN (75%) ≈ its own z = 0 control (73%). z is not used.
- **SCH-egof\* (exploratory, P9 val):**
  - MAPS-Q (77%) beats its z = 0 control by +7 points (CI excludes 0 at 10 seeds) and ties VDN.
  - It is below privileged VDN, raw-global VDN and TarMAC (80–81%).
  - Direct per-car commands (E2, 73%) do no better than having no channel. The COPA-style coach (E3, 78%) ≈ the broadcast proto-plan.
- **SCH-egof† (held-out, P10):**
  - MAPS-Q 79% vs its z = 0 control 76%: H1 +0.029 [−0.039, +0.097], Holm p 0.78, **not confirmed** on this split. H3 (vs frozen random Master) +0.024, not confirmed. The z probe (H2) is confirmed: +0.190 [+0.078, +0.313].
  - MAPS-Q is below VDN-priv and TarMAC (82%) and level with VDN-full (78%) and VDN (77%). Not non-inferior to VDN at margin 0.03 on this split.
- **P10 eval_all (the second primary split; hand-made table at the end):** H1 +0.061 and H3 +0.047 confirmed there, so the pre-registered claim holds on one primary split (see `RESEARCH_STATE.md` §1).
- **ATT:** the cautious IDM rule is fastest when it succeeds. Among learners, the differences are under 1 s, except central PPO and the full-state arms.
- **Mismatch with the paper:** the paper's Table 1 reports 99% for MAPS. That came from the legacy setup: degenerate layout S, where always-go succeeds 100%, and a buggy trainer. It does not reproduce on SC (see `RESEARCH_STATE.md`).
- **Rounding quirk:** MAPS-PPO shows SR 50 + Coll. 51 > 100. A few episodes are counted as both a success and a collision in its eval files. The values are reported as found.

## LaTeX (booktabs)
```latex
\begin{tabular}{l ccc ccc ccc ccc}
\toprule
 & \multicolumn{3}{c}{SC (held-out)} & \multicolumn{3}{c}{SCH (held-out)} & \multicolumn{3}{c}{SCH-egof$^{*}$ (val)} & \multicolumn{3}{c}{SCH-egof$^{\dagger}$ (held-out)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}
Approach & $SR\uparrow$ & Coll.$\downarrow$ & $ATT\downarrow$ & $SR\uparrow$ & Coll.$\downarrow$ & $ATT\downarrow$ & $SR\uparrow$ & Coll.$\downarrow$ & $ATT\downarrow$ & $SR\uparrow$ & Coll.$\downarrow$ & $ATT\downarrow$ \\
\midrule
IDM & 72 & 28 & \textbf{6.6} & 72 & 28 & \textbf{7.2} & 70 & 30 & \textbf{7.2} & 72 & 28 & \textbf{7.2} \\
IPPO & 63 $\pm$ 21 & 37 $\pm$ 21 & \underline{7.2 $\pm$ 0.6} & 45 $\pm$ 23 & 55 $\pm$ 23 & 7.7 $\pm$ 1.2 & -- & -- & -- & -- & -- & -- \\
MAPPO & 64 $\pm$ 13 & 36 $\pm$ 13 & \underline{7.2 $\pm$ 0.4} & 71 $\pm$ 7 & 29 $\pm$ 7 & 7.5 $\pm$ 0.4 & -- & -- & -- & -- & -- & -- \\
VDN & \textbf{87 $\pm$ 11} & \textbf{13 $\pm$ 11} & 7.5 $\pm$ 0.4 & \textbf{75 $\pm$ 4} & \textbf{25 $\pm$ 4} & \underline{7.4 $\pm$ 0.2} & 75 $\pm$ 5 & 25 $\pm$ 5 & \underline{7.5 $\pm$ 0.2} & 77 $\pm$ 4 & 23 $\pm$ 4 & \underline{7.4 $\pm$ 0.2} \\
QMIX & \textbf{87 $\pm$ 6} & \textbf{13 $\pm$ 6} & 7.5 $\pm$ 0.1 & 69 $\pm$ 9 & 31 $\pm$ 9 & 7.8 $\pm$ 0.4 & -- & -- & -- & -- & -- & -- \\
Central PPO (global) & 18 $\pm$ 7 & 82 $\pm$ 7 & 10.1 $\pm$ 1.6 & 30 $\pm$ 7 & 70 $\pm$ 8 & 9.3 $\pm$ 1.3 & -- & -- & -- & -- & -- & -- \\
Uncompressed (own+global) & 20 $\pm$ 19 & 80 $\pm$ 19 & 7.7 $\pm$ 0.9 & 33 $\pm$ 10 & 67 $\pm$ 10 & 8.3 $\pm$ 0.8 & -- & -- & -- & -- & -- & -- \\
VDN-full (own+global) & 36 $\pm$ 12 & 64 $\pm$ 12 & 8.9 $\pm$ 0.8 & 44 $\pm$ 9 & 56 $\pm$ 9 & 9.4 $\pm$ 0.5 & \textbf{81 $\pm$ 8} & \textbf{19 $\pm$ 8} & 9.5 $\pm$ 0.8 & 78 $\pm$ 8 & 22 $\pm$ 8 & 8.8 $\pm$ 0.7 \\
VDN-priv (all cars' states) & -- & -- & -- & -- & -- & -- & \textbf{81 $\pm$ 4} & \textbf{19 $\pm$ 4} & 8.8 $\pm$ 0.4 & \textbf{82 $\pm$ 7} & \textbf{18 $\pm$ 7} & 8.5 $\pm$ 0.9 \\
CommNet & -- & -- & -- & -- & -- & -- & 76 $\pm$ 5 & 24 $\pm$ 5 & 7.6 $\pm$ 0.2 & -- & -- & -- \\
TarMAC & -- & -- & -- & -- & -- & -- & \underline{80 $\pm$ 5} & \underline{20 $\pm$ 5} & 7.7 $\pm$ 0.1 & \textbf{82 $\pm$ 6} & \textbf{18 $\pm$ 6} & 7.5 $\pm$ 0.3 \\
Direct per-car commands (E2) & -- & -- & -- & -- & -- & -- & 73 $\pm$ 6 & 27 $\pm$ 6 & 7.6 $\pm$ 0.3 & -- & -- & -- \\
COPA-style coach, K = 4 (E3) & -- & -- & -- & -- & -- & -- & 78 $\pm$ 8 & 22 $\pm$ 8 & 8.1 $\pm$ 0.4 & -- & -- & -- \\
MAPS, PPO (paper method, fixed) & 50 $\pm$ 20 & 51 $\pm$ 19 & 8.1 $\pm$ 1.5 & -- & -- & -- & -- & -- & -- & -- & -- & -- \\
MAPS-Q, shuffled z (control) & -- & -- & -- & -- & -- & -- & -- & -- & -- & 76 $\pm$ 5 & 24 $\pm$ 5 & \underline{7.4 $\pm$ 0.2} \\
MAPS-Q, frozen random Master (control) & -- & -- & -- & -- & -- & -- & -- & -- & -- & 77 $\pm$ 4 & 23 $\pm$ 4 & \underline{7.4 $\pm$ 0.2} \\
MAPS-Q, z = 0 (control) & \underline{81 $\pm$ 3} & \underline{19 $\pm$ 3} & 7.4 $\pm$ 0.1 & 73 $\pm$ 9 & 27 $\pm$ 9 & 7.6 $\pm$ 0.3 & 70 $\pm$ 7 & 30 $\pm$ 7 & 7.6 $\pm$ 0.4 & 76 $\pm$ 7 & 24 $\pm$ 7 & \underline{7.4 $\pm$ 0.2} \\
\midrule
MAPS-Q (ours) & \textbf{87 $\pm$ 5} & \textbf{13 $\pm$ 5} & 7.6 $\pm$ 0.4 & \underline{74 $\pm$ 5} & \underline{26 $\pm$ 5} & 7.9 $\pm$ 0.4 & 77 $\pm$ 4 & 23 $\pm$ 4 & 8.3 $\pm$ 0.4 & \underline{79 $\pm$ 5} & \underline{21 $\pm$ 5} & 7.8 $\pm$ 0.3 \\
\bottomrule
\end{tabular}
```

## P10 eval_all (hand-made from `results/P10/analysis.json`; not produced by the scripts)
SCH-egof, all 72 configs (mostly seen in training), 216 episodes per seed. SR mean [95% CI over seeds]; contrasts are hierarchical bootstrap, Holm within split.

| arm | seeds | SR [95% CI] |
|---|---:|---|
| VDN-priv | 10 | 0.824 [0.788, 0.860] |
| VDN-full | 10 | 0.804 [0.755, 0.853] |
| MAPS-Q (M2_plain) | 20 | 0.802 [0.782, 0.822] |
| TarMAC | 10 | 0.779 [0.749, 0.808] |
| VDN | 10 | 0.766 [0.751, 0.780] |
| frozen random Master (C_randproj) | 20 | 0.755 [0.740, 0.769] |
| shuffled z (C_shuffled) | 10 | 0.749 [0.718, 0.779] |
| z = 0 (C_zero_z) | 20 | 0.741 [0.713, 0.769] |

- H1 M2_plain − z = 0: +0.061 [+0.020, +0.104], Holm p 0.015, confirmed.
- H3 M2_plain − frozen random Master: +0.047 [+0.010, +0.082], confirmed.
- H2 z probe: +0.201 [+0.119, +0.294], confirmed.
- M2_plain − VDN +0.036 [−0.004, +0.073] (non-inferior at 0.03, not superior); − VDN-full −0.002; − VDN-priv −0.022.
