# Pre-registration, 2026-12-23: final success at 8 cars against QMIX and CommNet (BL8, 30 runs)

Written and pushed before any job named here was submitted.

- **Why.** C9 read these two final gaps with 3 baseline seeds (+5.2 and +5.6 points) and neither was significant.
- **Runs.** Tuned QMIX and CommNet with C9's flags, 8 cars, 15 new seeds each (610-624). Same cluster settings as OL.
- **Test.** Final success (`id_12k`), main method minus each baseline, one-sided seed bootstrap, Holm over 2, alpha 0.025, read once.
  The main method is the one chosen by the OL rule: OL8 `maps_order` (20 seeds) if accepted, otherwise C9 `q_both` (10 seeds).
  The five older seeds per baseline were read before and are not pooled into the test.
- **Descriptive.** `auc_id`, which C9 already found significant.
- **Reading.** Reported next to the C9 result whatever the outcome. C9's non-significant result is not deleted.
- **Limit.** The C9 `q_both` scores were known when this was written.

Submit: `bash scripts/cluster/2026-12-23-submit.sh OL8 OL10 OL12 BL8`
