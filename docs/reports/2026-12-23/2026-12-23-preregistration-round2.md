# Pre-registration, 2026-12-23: round 2 (V10, V12, MO, HO0-HO2, TO; 135 runs)

Written and pushed before any job named here was submitted, and before any OL result was available.

- **Why now.** Which labels the main method uses is decided by the OL rounds, which are still queued. To save a day, these runs
  start in parallel and assume arrival-order labels only. "MAPS" below is that version (`maps_order`).
- **If the OL rule is not met,** the main method keeps both label types. These rounds are then reported as measured, as
  ablations with arrival-order labels, and V10 / V12 commands and QMIX with labels are repeated against the main method.
- **Common to all.** 12 000 episodes, weights saved at 2k / 4k / 8k, nothing tuned, new seeds. BGU cluster, AMD cpu128 for
  training and evaluation, no time limit, no `--nice`. Failed jobs rerun with the same seed; none is dropped or replaced.
  One-sided seed bootstrap (`ss_confirm.boot`), Holm within each family, alpha 0.025, fixed n, each family read once.

| Round | Cars | Arm | Seeds | Question |
|---|---|---|---|---|
| V10 | 10 | `command`: 2 learned codes instead of a vector | 630-649 | is a go / yield command enough? |
| V10 | 10 | `qmix_order`: QMIX, same labels on each car's own network | 650-659 | is it only the labels? |
| V10 | 10 | `copa_k4`: message refreshed every 4 steps, as in COPA | 660-669 | fair repeat with labels (RV10 had none) |
| V10 | 10 | `shared8`: one message for all cars | 670-679 | repeat of SZ10 with these labels |
| V10 | 10 | `shuffled`: message from another episode | 680-689 | does the content of the message matter? |
| V12 | 12 | `command` | 690-709 | as above |
| V12 | 12 | `qmix_order` | 710-719 | as above |
| MO | 12 | MAPS trained on 8+10+12 and on 8+10 | 720-729 | mixed car counts |
| HO0-HO2 | 10 | MAPS, templates of fold k held out | 730-744 | traffic patterns never seen |
| TO | 8 | MAPS with 12 rows in the Master | 745-754 | 8-car model on 10 and 12 cars |

## Tests
- **V10** (Holm over 10) and **V12** (Holm over 4): MAPS (OL10 / OL12, 20 seeds) better than each arm, on `auc_id` and `id_12k`.
  Read only after all OL rounds are. Descriptive: each arm minus no message (CZ10 / CZ12) and minus tuned QMIX (C7 / C8).
- **MO** (Holm over 4): MAPS minus QMIX trained on the same counts (MX, seeds 510-519), final model: 8+10 tested on 12, and
  8+10+12 tested on 8, 10 and 12.
- **HO** (Holm over 4): MAPS minus QMIX and minus no message (HT0-HT2, seeds 400-414) on held-out templates, average over training and
  final, bootstrap stratified by fold. Read when all three folds are complete.
- **TO**: descriptive, 95% CIs only.

## Rules, fixed now
- Commands: if MAPS is not significantly better on either endpoint at a car count, the paper says a go / yield command does as well there
  as far as we can tell, and makes no claim that a richer message is needed.
- QMIX with labels: if MAPS is not better on either endpoint, the paper says that the labels explain the gain at that car count.
- `shared8` and `shuffled` do not change the method. All results are reported either way.

## Known limits, to disclose
- The QMIX, no-message, MX and HT comparators, and the same questions with both label types (RV10, SZ10, MX, HT), were read before.
- A QMIX car sees only its own state, so its network cannot fully predict the arrival order of cars it does not see. This arm tests
  whether the extra training signal helps, not whether QMIX could use the order if it were told.
- `copa_k4` borrows COPA's refresh period; it is not a full COPA implementation.
- "Not significant" is not evidence of equality; intervals are reported.

On the login node, from a fresh clone: `bash scripts/cluster/2026-12-23-submit.sh V10 V12 MO HO0 HO1 HO2 TO`
