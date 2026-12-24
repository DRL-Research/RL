# Pre-registration, 2026-12-24: the same labels for everyone (LB10, LB12; 70 runs)

Written and pushed before any job named here was submitted.

- **Why.** The OL rule was not met: with arrival-order labels only, MAPS does not beat the no-message control at 10 or 12 cars, so
  the main method keeps both label types (arrival order and the go / yield decisions of the hand-built scheduler). As fixed in the
  round 2 plan, commands and QMIX with labels are now repeated with both. The coach arm is added because its earlier runs had
  no labels (RV10) or arrival order only (V10).
- **Arms, all with both label types.** `qmix_labels`: tuned QMIX plus the two label losses, weight 1, on the last hidden layer of each
  car's own network. `copa_k4`: MAPS with the message refreshed every 4 steps. `command`: MAPS sending one of 2 learned codes.
- **Runs.** 10 cars (LB10): qmix_labels 770-779, copa_k4 780-789, command 790-809. 12 cars (LB12): qmix_labels 810-819, command 820-839.
  12 000 episodes, nothing tuned, BGU cluster cpu128 for training and evaluation, no time limit, no `--nice`. Failed jobs rerun with
  the same seed; none is dropped or replaced.
- **Tests.** Main method (C7 `q_both`, 30 seeds; C8 `q_both`, 20 seeds) better than each arm on `auc_id` and `id_12k`. One-sided seed
  bootstrap (`ss_confirm.boot`), Holm within each round (6 and 4 tests), alpha 0.025, fixed n, each round read once when complete.
- **Descriptive.** Each arm minus the no-message control and minus tuned QMIX without labels.

## Rules, fixed now
- QMIX: if MAPS is not better on either endpoint at a car count, the paper says that the scheduler's labels, not the message, explain
  the gain over QMIX there.
- Commands: if MAPS is not better on either endpoint at a car count, the paper says that a go / yield command does as well there as far
  as we can tell, and does not claim that a richer message is needed.
- All results are reported either way.

## Known limits, to disclose
- The reference scores and RV10 (commands with both label types at 10 cars, 10 seeds: average significantly below MAPS, final not) were
  read before. Those seeds are not reused or pooled.
- A QMIX car sees only its own state. The arm tests whether the extra training signal helps it, not whether it could use the
  scheduler's decision if it were told.
- `copa_k4` borrows COPA's refresh period; it is not a full COPA implementation.
- "Not significant" is not evidence of equality; intervals are reported.

Submit, from a fresh clone: `DATE=2026-12-24 bash scripts/cluster/2026-12-23-submit.sh LB10 LB12`
