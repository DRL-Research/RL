# Analysis plan, 2026-12-25: rounds SD and NP (evaluation only, no training)

Written and pushed before any number of either round was computed. Everything is reported whatever the outcome.

## SD: does the hand-built scheduler survive disturbances?

- The scheduler that makes MAPS's training labels (margin 0.25 s, box 11 m) drives all cars itself on the test episodes of the main
  comparison (SC8RW, SC10RW, SC12RW, 160 episodes). Undisturbed it reaches 97.5 / 99.4 / 86.9%; MAPS 93.9 / 93.7 / 89.0%.
- Conditions, as already used for MAPS: sensor noise (2 m, 1 m/s and 5 m, 2 m/s), commands 1 or 2 steps late, 25% or 50% of the
  commands lost, wider arrival shifts, mixed vehicle dynamics. Noise and loss are repeated with 10 draws.
- MAPS's numbers under these conditions are known already (C7, C7z, C8R, C9R, ER). The scheduler's are not.
- Tested: MAPS minus scheduler for the noise, delay and loss rows, one-sided seed bootstrap over MAPS's seeds, Holm over the six rows
  per car count, alpha 0.025. The other rows are descriptive. Reading: rows where MAPS is not better are stated as such.
- `scripts/evaluation/2026-12-25-scheduler-under-disturbance.py`

## NP: finished models on unseen traffic patterns

- Question left open by round HT: MAPS's final lead over QMIX on unseen patterns was 7.5 points, 95% interval [-1.4, 14.6], with 15
  seeds. We do not add seeds to that test. NP is a new, independent test on scenarios made for it.
- Scenarios: up to 24 new templates per car count (layouts SC8N, SC10N, SC12N), made with the builder, filters and settings of the
  training pools and a new seed (20261225). A template is admitted only if its combination of turns occurs in no template of the
  training pool. 4 rotations x 10 arrival draws per template. No model was trained, tuned or selected on them. The pools are frozen when
  committed, before any trained model runs on them.
- Models: every final model (12,000 episodes) of the main comparison and of the zero-message control, 325 in total. No exclusions.
- Endpoint: success rate per seed. Primary family: MAPS minus QMIX at 8, 10 and 12 cars. Second family: MAPS minus the zero-message control
  at 8, 10 and 12. Third: the other baselines, one family per car count.
- A difference counts as significant only if the one-sided seed bootstrap and the one-sided Welch test both pass after Holm within the family
  at alpha 0.025. The interval that resamples seeds and templates together is reported beside it.
- Fixed size, read once. If a primary difference fails, the paper says so, next to HT.
- `scripts/cluster/2026-12-25-new-patterns.py`

## MAPS seeds (25 December, 22:15 Israel time, before any evaluation of this round ran)

The later MAPS seeds with the main settings are added: 15 at 10 cars (DS10C) and 10 at 12 cars (DS12C). They ended lower than the first ones, so
leaving them out would favour MAPS. MAPS now has 10 / 45 / 30 seeds at 8 / 10 / 12 cars.

The cluster queue has not started this round. If the scenarios are ready first, it runs on one Mac instead, all methods on the same machine,
on copies of the same trained models. Tests and the rule of a single read-out are unchanged.

## One scenario at 12 cars (26 December, 00:45 Israel time, before any model ran on the 12-car patterns)

Replayed on the Mac, one of the 96 scenarios (SC12N:16, rotation 3) is solved when every car keeps driving, so it does not test coordination on
that machine. All 96 stay in the tests, as planned. The 12-car numbers without that scenario are reported beside them, without tests.

## Round SD moves to one Mac (26 December, before any number of SD was read)

The 12-car task of SD has waited on the cluster since 25 December, and the connection to the cluster is down. No SD result has been read or
pushed. SD therefore runs once more, whole (8, 10 and 12 cars, all conditions), on one Mac, and only that run is used. The cluster's files are not
read. In round DT that Mac reproduced the cluster's undisturbed scores of all MAPS and QMIX models exactly, so the comparison with MAPS's stored
scores stands. MAPS's scores under these conditions exist for the first 10 / 30 / 20 seeds only, not for the later seeds of DS10C and DS12C,
which ended lower. If a row favours MAPS, the text says so. Conditions, tests and the single read-out are unchanged.

## Follow-up to SD: MAPS's later seeds (26 December, after SD was read)

SD was read with MAPS's first 10 / 30 / 20 seeds: MAPS beats the scheduler significantly in 7 of 18 rows (late commands and 50% loss at 10 cars;
late commands, 25% and 50% loss at 12). The later seeds (15 of DS10C, 10 of DS12C) ended lower undisturbed and were never run under these
conditions, so the result may favour MAPS. This follow-up was decided after seeing SD; its purpose is to check that result, not to add rows.

- The 25 later seeds run under all six tested conditions (small and large noise, 1 and 2 steps late, 25% and 50% loss), with the episodes, draws
  and settings the first seeds had. No exclusions, read once when all are complete. The scheduler's scores are those of SD.
- Reported: the same six rows with all 45 / 30 seeds, same bootstrap and Holm, plus a one-sided one-sample t-test; and the later seeds alone,
  described. The paper uses the numbers with all seeds. A row counts as a win only if it passes in SD and with all seeds, in both tests.
- Beside each row: the interval that also resamples the 16 scenario templates, if the per-episode files of all seeds are at hand.
