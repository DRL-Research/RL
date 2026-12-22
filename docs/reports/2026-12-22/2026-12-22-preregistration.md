# Pre-registration, 2026-12-22: zero proto-plan control and template holdout

Written and pushed before any job named here was submitted. Gil approved both runs on 2026-12-22 (gap analysis, runs 1 and 2).
Common to both: 12 000 episodes; weights saved at 2k / 4k / 8k and evaluated with the final model; arm flags copied from the
C7 / C8 / C9 / C7c plans by `scripts/cluster/2026-12-22-make-plans.py`; no tuning. BGU cluster, AMD cpu128 nodes for all
training and evaluation, no time limit, no `--nice`. All seeds are new to the project. Failed or pre-empted jobs resume or
rerun with the same seed and flags; no seed is dropped or replaced. Results are reported whatever their sign.

## Run 1: how much does the proto-plan add? (CZ10, CZ12, CZ8; 50 jobs at most)
- **Question.** The control is MAPS with z = 0, i.e. QMIX trained with MAPS's settings. C7c (3 seeds, 10 cars) left the
  final-success gap at 1.6 points [-0.1, 3.1]. C7c stays as read; its seeds are not pooled into the test.
- **Arm.** `qb_zero`. Seeds: CZ10 (SC10RW) 300-319, CZ12 (SC12RW) 320-339, CZ8 (SC8RW) 340-349.
- **Comparator.** q_both of C7 (30 seeds), C8 (20), C9 (10): existing runs, same flags except `--z-override zero`, same CPU type.
- **Co-primary endpoints, per layout.** `auc_id`: mean eval_id success over the four checkpoints. `id_12k`: eval_id success of
  the final model. MAPS minus control, one-sided seed bootstrap (`ss_confirm.boot`), Holm over the two endpoints.
- **Looks.** 10 and 12 cars: n = 10 at alpha 0.005, n = 20 at 0.025. 8 cars: n = 10 at 0.025. An endpoint that passes at a look
  is significant and keeps that p. A layout stops when both endpoints pass; otherwise it goes on to n = 20.
- **Reading, fixed now.** Both pass: the proto-plan improves learning speed and final success at that car count. Only
  `auc_id` passes: it speeds up learning; no final-success claim. Neither passes: no claim at that car count.
  Each non-significant gap is reported with its 95% CI and is not called "no effect".
- **Descriptive.** Control minus tuned QMIX, both endpoints.

## Run 2: does the lead hold on unseen templates? (HT0, HT1, HT2; 45 jobs)
- **Question.** eval_id contains only rotations of training templates. Here whole templates are absent from training.
- **Design.** SC10RW, existing `loto` folds 0-2. Each fold trains on 12 templates (48 configurations, the same number as the id
  split) and tests on the other 4 (16 configurations, 160 episodes). The 16 templates all have different turn combinations, so
  the test turn combinations are unseen too. Fold 3 (templates 3, 7, 11, 15) is not run: 12 of the 16 templates get tested.
- **Arms.** q_both, tuned QMIX, `qb_zero`. Seeds per arm: 400-404 (fold 0), 405-409 (fold 1), 410-414 (fold 2).
- **Tests.** q_both minus QMIX and q_both minus control, each on `auc_held` (four checkpoints) and `held_12k`. Mean over folds
  of the within-fold difference, one-sided bootstrap resampling seeds within fold and arm, Holm over the 4, alpha 0.025.
- **Stopping.** Fixed n, read once when all 45 jobs are complete. No interim look: with 3 seeds per fold the bootstrap at 0.005
  gave about 3% false positives in simulation.
- **Descriptive.** Each fold; success on trained against held-out templates (from eval_all).

## Known limits, to disclose
- Run 1's comparators were read before this plan was written, so only the control seeds are fresh.
- No correction across the three car counts of run 1, or between the two runs.
- The seed bootstrap is too lenient with few seeds. In simulations from C7's seed spread, run 2's nominal 2.5% gives
  about 3 to 6% false positives per single test (before Holm).
- Power (earlier simulation, 10 cars, 20 control seeds): about 70% for a true 3-point final gap, 25% for 1.6 points.
- Hyperparameters were tuned on SC10RW configurations that include every template. Run 2 holds templates out of training, not
  out of tuning, and its test uncertainty covers seeds, not the choice of templates.
- MAPS's training labels come from the hand-built scheduler, in run 2 only on the training templates.

## Commands
Submit, on the cluster login node: `bash scripts/cluster/2026-12-22-submit.sh`. Controllers run the analyses below and submit
run 1's second look when it is needed; results are pushed to this branch only at a look, so nothing is read early.
- `python scripts/analysis/2026-12-22-zero-control-analyse.py --plan docs/reports/2026-12-22/2026-12-22-CZ10-zero-control.json --look 10`
- `python scripts/analysis/2026-12-22-template-holdout-analyse.py`
