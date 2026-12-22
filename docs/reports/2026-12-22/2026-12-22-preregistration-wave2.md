# Pre-registration, 2026-12-22, wave 2: shared proto-plan, mixed car counts, label ablation, reviewer arms

Written and pushed before any job named here was submitted. No score of the CZ10, CZ12 or HT runs was known when this was
written (CZ8 was). Common to all: 12 000 episodes; weights saved at 2k / 4k / 8k; C7's flags unless stated
(`scripts/cluster/2026-12-22-make-plans-wave2.py`); no tuning; new seeds; fixed n = 10 per arm, read once when the round is
complete; one-sided seed bootstrap (`ss_confirm.boot`), Holm inside each round, alpha 0.025. BGU cluster, AMD cpu128 nodes
for training and evaluation, no time limit, no `--nice`. Failed jobs resume or rerun with the same seed; no seed is dropped.
Results are reported whatever their sign.

## SZ10: is one proto-plan for all cars enough? (30 jobs, 10 cars, seeds 500-509)
- **Why.** The submitted paper broadcasts one proto-plan, so its message size does not depend on the number of cars. The
  current MAPS sends one per car. The reviewed claim stands or falls with this comparison.
- **Arms.** `shared8`: one z (d = 8), same labels for all cars read from it, Workers unchanged. `shared8_id`: the same, and
  each Worker also gets a one-hot car number, so that a broadcast can address it. `shared80_id`: as `shared8_id` with d = 80,
  the same total message size as ten 8-number proto-plans.
- **Tests.** C7 q_both (30 seeds) minus each arm on `auc_id` and `id_12k`; Holm over 6.
- **Reading, fixed now.** An arm is *as good as per-car proto-plans* on an endpoint if the 95% CI of the gap lies below 3
  points. If `shared8` or `shared8_id` is as good on both endpoints, the paper returns to one broadcast. If only
  `shared80_id` is, one message is enough but its size grows with the cars. Otherwise the paper keeps per-car proto-plans
  and drops the constant-message-size claim.

## MX: train on several car counts, test on the count you want (40 jobs, seeds 510-519)
- **Why.** MAPS trained on 8 cars fails on 10 and 12 (TX). Its Master never saw a car in the spare rows.
- **Arms.** MAPS and tuned QMIX, each trained on `small` = {8, 10} or `all` = {8, 10, 12} cars. Every episode draws the car
  count uniformly and puts the cars in random rows of a 12-row table (`src/baseline/mixed.py`). The total stays 12 000
  episodes, so a mixed model sees each count less often than a single-count model.
- **Tests** (final success on held-out configurations, MAPS minus QMIX, Holm over 4): `small` on 12 cars, a count never
  seen in training; `all` on 8, 10 and 12.
- **Descriptive.** `small` on 8 and 10; each mixed MAPS minus the MAPS trained only on the test count (C9 / C7 / C8), with CI.
- **Limit.** Mixing and random rows change together, so MX does not tell which of the two repairs transfer up.

## AB10: what do the training labels add? (30 jobs, 10 cars, seeds 520-529)
- `aux_none` (no labels), `aux_order` (arrival order and gap only), `aux_sched` (hand-built scheduler's go / yield only).
  C7 q_both minus each arm on `auc_id` and `id_12k`; Holm over 6.

## RV10: the alternatives the reviewers named (30 jobs, 10 cars, seeds 530-539)
- `command`: the Master sends one of two learned codes per car, a go / yield style command. `copa_k4`: a COPA-style coach,
  one vector per car held for 4 steps, no traffic labels. `peers_attn`: no Master; every car sees all others through
  attention (uncompressed information, close to the Social-Attention baseline of the submitted paper), QMIX mixer, MAPS's
  optimiser settings.
- C7 q_both minus each arm on `auc_id` and `id_12k`; Holm over 6. The arms get MAPS's settings and no tuning of their own.

## Known limits, to disclose
- The comparator seeds (C7, C8, C9) were read before this plan was written; only the new arms are fresh.
- No correction across the four rounds.
- With 10 seeds the 95% CI half-width at 10 cars is about 2 points on `auc_id` and 3 on `id_12k`, so equivalence on
  `id_12k` can only be shown if the arm does at least as well as MAPS.

## Commands
On the cluster login node, from a fresh clone: `bash scripts/cluster/2026-12-22-submit-wave2.sh SZ10 MX AB10 RV10`
