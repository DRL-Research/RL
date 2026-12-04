# E5: rule-based infrastructure baselines (AIM/FCFS reservation, fixed-time light)

2026-12-04. Reviewer R-7 (R1): "compare to centralized intersection management (AIM)".
Pre-registration: `E5_PREREG.md` (commit ac89d3c, before any tuning or eval run). Eval-only, deterministic, one run each.
Code: `src/baseline/fcfs.py`, `src/baseline/traffic_light.py`, runner `scripts/evaluation/eval_rules.py`
(the unchanged `scripts/eval_job.py` baseline loop with the policy injected), table `scripts/analysis/e5_table.py`,
tests `tests/test_e5_rules.py` (13 pass). Raw: `results/E5/<rule>/<layout>/<split>/episodes.csv`, tuning `results/E5/tune/`.

## Headline (plain)
**The AIM-style FCFS reservation manager beats every learner, MAPS-Q included, on every split.** It uses exactly the Master's
global state and nothing more. SC: 100% SR on both eval_id (18/18) and eval_all (72/72). SCH: 90.7% eval_id and 92.6% eval_all.
The best learner reaches 85–87% on SC and 72–82% on SCH. On SCH eval_all the FCFS Wilson lower bound (88.3%) is above every
learner's seed mean. On SC eval_id and SCH eval_id (n = 18 / 54) the CIs are wide ([82, 100], [80, 96]), but the point
estimates are still above every learner.
It pays for this with time: its ATT is 8.2–8.8 s, against 7.4–7.9 s for the VDN / MAPS-Q learners.
The fixed-time light is no better than the learners: SR 72–82%, ATT 12.6–13.9 s.

## Tuned parameters (once, SC eval_val, 18 episodes, ≤ 9 combos each; disclosed)
- **FCFS:** grid margin {0.25, 0.75, 1.5} s × box B {11, 14, 18} m.
  - 7 of 9 combos reach 100% SR on eval_val; the two misses are margin 0.75 and 1.5 with B = 11 (94.4%).
  - The tie-break (collisions, then ATT) selected **margin 0.25 s, B 11 m** (ATT 9.13 s).
  - Fixed, not tuned: follow gap 15 m, rear gap 25 m.
- **Light:** grid cycle {6, 10, 16} s × N–S split {0.35, 0.5, 0.65}.
  - Selected **cycle 6 s, split 0.5** (SR 83.3% on eval_val).
  - The other combos ranged 50–78%.
- **IDM:** the existing P2-tuned rule (headway 1.5 s), re-run with the same runner. It reproduces the existing results exactly:
  - SC eval_id 72.2% and eval_all 69.4% (`RL-sb/results/P2/F/idm`).
  - SCH eval_id 72.2% (`results/IDM_SCH`).
  - Its SCH eval_all (69.4%) is new.

## SR table (rules: SR % [Wilson 95%] (episodes); learners: mean ± sd over seeds)
Learner numbers are computed from the per-seed `episodes.csv` files with the RESULTS_TABLE definitions. The eval_id cells
equal `docs/knowledge/RESULTS_TABLE.md`.
- **Sources:**
  - SC: P5 (`results/P5/F4/*`).
  - SCH: P6 (`results/P6/SCH/*`).
  - SCH-egof: P10 (`results/P10/*`); P10 eval_all matches the `results/P10/analysis.json` table in RESULTS_TABLE.md.
- **Rule cells in the SCH-egof columns:** these repeat the SCH runs. The rules ignore the Worker obs frame, and the
  manifests / episode seeds are identical.

| Approach | SC eval_id | SC eval_all | SCH eval_id | SCH eval_all | SCH-egof eval_id (P10) | SCH-egof eval_all (P10) |
|---|---:|---:|---:|---:|---:|---:|
| **AIM/FCFS (rule)** | **100.0** [82, 100] (18) | **100.0** [95, 100] (72) | **90.7** [80, 96] (54) | **92.6** [88, 95] (216) | **90.7** [80, 96] (54) | **92.6** [88, 95] (216) |
| Fixed-time light (rule) | 72.2 [49, 88] (18) | 81.9 [72, 89] (72) | 74.1 [61, 84] (54) | 81.9 [76, 87] (216) | 74.1 [61, 84] (54) | 81.9 [76, 87] (216) |
| IDM (rule) | 72.2 [49, 88] (18) | 69.4 [58, 79] (72) | 72.2 [59, 82] (54) | 69.4 [63, 75] (216) | 72.2 [59, 82] (54) | 69.4 [63, 75] (216) |
| MAPS-Q (ours) | 86.7 ± 5.0 (5 s) | 85.3 ± 2.3 (5 s) | 74.3 ± 5.2 (10 s) | 71.0 ± 3.4 (10 s) | 79.2 ± 5.0 (20 s) | 80.2 ± 4.2 (20 s) |
| MAPS-Q, z = 0 | 81.1 ± 3.0 | 82.5 ± 2.3 | 72.6 ± 8.9 | 71.4 ± 3.7 | 76.3 ± 6.9 | 74.1 ± 6.0 |
| VDN | 86.7 ± 10.8 | 84.7 ± 3.7 | 74.8 ± 4.5 | 72.0 ± 6.1 | 77.0 ± 4.5 | 76.6 ± 2.0 |
| QMIX | 86.7 ± 6.3 | 83.1 ± 2.5 | 68.5 ± 9.3 | 68.2 ± 4.2 | – | – |
| MAPPO | 64.4 ± 13.4 | 65.8 ± 9.3 | 71.1 ± 7.2 | 66.9 ± 8.0 | – | – |
| IPPO | 63.3 ± 21.0 | 57.2 ± 20.3 | 44.8 ± 22.8 | 43.7 ± 17.8 | – | – |
| VDN-full | 35.6 ± 11.5 | 67.8 ± 6.7 | 44.1 ± 9.1 | 64.5 ± 5.1 | 78.3 ± 8.4 | 80.4 ± 6.9 |
| VDN-priv | – | – | – | – | 82.4 ± 7.1 | 82.4 ± 5.1 |
| TarMAC | – | – | – | – | 81.9 ± 5.9 | 77.9 ± 4.2 |

## Rules: collisions, timeouts, ATT

| Rule | cell | Coll. % [Wilson 95%] | Timeout % | ATT s (own successes) |
|---|---|---:|---:|---:|
| AIM/FCFS | SC eval_id / eval_all | 0.0 [0, 17.6] / 0.0 [0, 5.1] | 0 / 0 | 8.22 / 8.78 |
| AIM/FCFS | SCH eval_id / eval_all | 9.3 [4.0, 19.9] / 7.4 [4.6, 11.7] | 0 / 0 | 8.42 / 8.76 |
| Fixed-time light | SC eval_id / eval_all | 27.8 / 18.1 | 0 / 0 | 12.62 / 13.33 |
| Fixed-time light | SCH eval_id / eval_all | 25.9 / 18.1 | 0 / 0 | 13.33 / 13.91 |
| IDM | SC eval_id / eval_all | 27.8 / 30.6 | 0 / 0 | 6.64 / 6.83 |
| IDM | SCH eval_id / eval_all | 27.8 / 30.6 | 0 / 0 | 7.18 / 7.21 |

For comparison, learner ATT is 7.4–7.9 s (VDN, MAPS-Q) and 8.5–9.4 s (VDN-priv, VDN-full); full list in `e5_table.md`.
No rule times out: every failure is a collision.

## Where FCFS fails (SCH)
- **All 21 FCFS failures are at hidden shift h = +30** (background cars 30 m closer, so they arrive early).
  - eval_id: 5/18 failed at h = +30 (72.2% SR there); 100% at h = −40 and h = 0.
  - eval_all: 16/72 failed at h = +30 (77.8% there).
- Every failure is a controlled–background collision. Background cars do not yield, and a controlled car cannot go below
  5 m/s.
- These episodes are solvable: on the 16 eval_all episodes FCFS fails, the learners succeed in about half on average
  (MAPS-Q P6 48%, VDN 46%, M2_plain 49%, VDN-priv 43%, best single seed 62–75%).
- The likely cause is the single-tile, turn-agnostic conflict model plus the speed floor. A finer conflict model would
  probably close some of the gap. We did not try one: it would be a post-prereg design change.

## Interpretation
- **A hand-written centralised rule beats all learners.** It sees the same global state as the Master and uses a
  reservation table, a model of the speed controller and background-first priority. It is ~13 points above MAPS-Q on SC
  and ~10–20 points above on SCH.
- **So the coordination problem is not information-limited at the Master level.** The learned controllers leave a large
  margin. Arms that feed the full global state to the agents (VDN-full, VDN-priv, central PPO) are also far below the rule.
  This is consistent with the existing finding that learning, not information, is the bottleneck.
- **The rule's edge is safety bought with delay.** ATT is 8.2–8.8 s against 7.4–7.9 s for VDN / MAPS-Q, and it has zero
  collisions on SC.
- **The fixed-time light is not a strong competitor.** It cannot stop cars (speed floor 5 m/s), so "red" only slows them.
  It ignores background cars and pays ~5 s ATT.
- **Wording for the paper.** Do not claim MAPS-Q is competitive with centralised intersection management. In this env an
  AIM-style FCFS manager with the Master's information is a clear upper reference, not a beaten baseline. The defensible
  framing is that MAPS-Q is a decentralised learner with a compressed broadcast, and the rule needs a centralised
  controller issuing per-car commands every step.

## Deviations / caveats
- **Pre-prereg smoke runs.** These were on tune_train configs, which are part of eval_all, with untuned parameters, and
  were disclosed in the prereg. No design change followed them.
- **Tuning set size.** Tuning used only 18 episodes, and 7 of the 9 FCFS combos tied at 100%. The selected combo
  (margin 0.25, B 11) won on ATT. Other tied combos would probably be safer but slower; this was not tested on the eval
  splits.
- **IDM SCH eval_all is new.** The prereg said IDM was "already run". It was re-run on all cells; the existing cells
  reproduced exactly.
- **Ranking in `paper_table_with_rules.md`.** The rule rows are included in the bold / underline ranking. The SCH-egof*
  (P9 eval_val) column has no rule entry: the rules were not run on SCH eval_val.
- **Rule vs learner comparison.** It is descriptive: Wilson CIs over episodes against seed mean ± sd, as pre-registered,
  with no formal test.
- **Shared scripts edited.** `scripts/analysis/paper_table.py` and `paper_table_render.py` gained the two rule rows.
  `docs/knowledge/RESULTS_TABLE.md` is untouched; regenerating it with the scripts would now include the rule rows.
