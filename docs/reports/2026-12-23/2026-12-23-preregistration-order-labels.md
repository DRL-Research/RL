# Pre-registration, 2026-12-23: can MAPS drop the hand-built scheduler's labels? (OL8, OL10, OL12; 60 runs)

Written and pushed before any job named here was submitted.

- **Question.** MAPS's Master is trained with two label types: arrival order (computed from positions and speeds) and the go / yield
  decision of a hand-built traffic scheduler. Gil decided on 2026-12-23: try without the scheduler's labels, and if the
  results are still significant, make that the main method. "No labels at all" was tested in AB10 and fails (73.3% final).
- **Arm.** `maps_order`: the main method's flags with `--aux-target order` instead of `both`. No tuning.
- **Runs.** 20 new seeds per car count: 8 cars 550-569, 10 cars 570-589, 12 cars 590-609. 12 000 episodes; weights saved at
  2k / 4k / 8k; BGU cluster, AMD cpu128 nodes for training and evaluation, no time limit, no `--nice`. Failed jobs rerun with the
  same seed; none is dropped or replaced.
- **Comparators.** Existing runs: tuned QMIX (C9 5 seeds, C7 30, C8 20) and the same network without a message (CZ8 10, CZ10 20,
  CZ12 10). With a zero message the labels have no effect, so the same control serves both versions of MAPS.
- **Tests.** At each car count: against QMIX on `auc_id`; against no message on `auc_id` and on `id_12k`. One-sided seed bootstrap
  (`ss_confirm.boot`), Holm over all 9, alpha 0.025, fixed n, read once when all 60 runs are complete.
- **Rule, fixed now.** Arrival-order labels only become the main method if, at every car count, MAPS beats QMIX on `auc_id`
  and beats the no-message control on `auc_id` or `id_12k`. Otherwise the main method keeps both label types and this is
  reported as an ablation. All results are reported either way.
- **Descriptive.** Against QMIX on `id_12k`; against full MAPS on both endpoints, with 95% CIs.

## Known limits, to disclose
- The 10-car case was seen before this plan (AB10, 10 seeds: `auc_id` 88.5%, `id_12k` 94.2%). Those seeds are not reused, but the
  rule accepts either endpoint against the control because that `auc_id` gap was small (2.4 points, estimated power below 20%).
- All comparators were read before this plan was written. QMIX has only 5 seeds at 8 cars.
- If the rule is met, results obtained with full MAPS (unseen patterns, mixed counts, transfer, robustness, double
  intersection, probes) must be repeated with the new main method before the paper reports them for it.

## Commands
On the cluster login node, from a fresh clone: `bash scripts/cluster/2026-12-23-submit.sh OL8 OL10 OL12`
