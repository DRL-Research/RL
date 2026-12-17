# Scenario search: disclosures for the paper (draft, 2026-12-11)

Draft wording for the disclosures that the scenario search (rounds R1–R9, C1–C4; log in `SS_PLAN.md`) needs in the paper or its appendix. Each item has a paper-ready paragraph, then a short note on its source. The wording avoids internal round names where the paper will not use them; swap in the paper's own labels.

Terminology: the rule-based reference is described as "a hand-built traffic scheduler" throughout.

**Status:** C4 is finished (final look 5, n = 10, 12-12); its numbers are filled in below.

---

## 1. Two pre-registered selection rules gave conflicting answers (aux-target screen)

**Paper text.** Before the auxiliary-target screen we fixed a two-part rule for choosing which variant to carry forward. Part one sent the best variant (highest mean over both layouts) to confirmation if it scored no lower than the current recipe minus 0.01 on both layouts and at least 0.05 above QMIX on the 10-car layout. Part two kept the current recipe if no new variant beat it by at least 0.02 on the 10-car layout. The best variant, which combines the arrival-order and scheduler-decision targets, met part one on 10 cars (0.923 vs 0.875 for the current recipe and 0.808 for QMIX) but missed it on 8 cars (0.925 vs the 0.940 threshold), while part two did not apply (+0.048 on 10 cars). The rule did not cover this case. We kept the already-confirmed recipe for 8 cars and took the combined variant forward as the candidate for 10 cars only. This choice was made on three selection seeds and the validation split. The confirmatory test that followed used fresh seeds and the held-out split, and it ran the previous recipe alongside as a reference so that readers can see what the alternative choice would have given. On the fresh seeds the two recipes were statistically indistinguishable (final look, ten seeds: 0.904 vs 0.897, +0.007 [−0.036, +0.059], n.s.).

**Source.** SS_PLAN "R8 pre-registration" and "R8 results"; `results/SS/R8/tables.md`; `results/SS/C4/tables_look5.md`.

## 2. The privileged QMIX reference uses the tuned own-state QMIX settings

**Paper text.** In the 10-car confirmatory test, the privileged QMIX reference (QMIX whose agents observe every car) uses the hyperparameters selected for own-state QMIX in the equal-budget tuning round (target network updated every 100 episodes instead of 50). It was not tuned separately. In earlier rounds both QMIX variants used the earlier configuration (target update 50), so privileged-QMIX numbers from the final round and from earlier rounds are not directly comparable. The privileged learner is a descriptive reference and is not part of the Holm-corrected family of baselines. Because its settings were chosen for a smaller input, a comparison of our method with privileged QMIX should be read as a comparison with a privileged learner that shares own-state QMIX's tuning, not with a separately tuned privileged learner.

**Source.** SS_PLAN "R9 results" (last line); `C4.json` (`ref_priv_qmix`, `--target-update-episodes 100`); `C1.json`, `C3a.json`, `C3b.json` (`--target-update-episodes 50`).

## 3. Clearly beaten baselines were not extended with more seeds (compute saving)

**Paper text.** The 10-car confirmatory test follows a sequential seed rule: looks at 3, 5, 7, 9 and 10 seeds per arm, significance at one-sided p < 0.005 before 10 seeds and p < 0.025 at 10 seeds, with Holm correction over the five baselines at every look. This is a Haybittle–Peto-type boundary (a fixed strict threshold at the interim looks and a near-nominal one at the final look). It is not an O'Brien–Fleming boundary. Summed over the five looks, the nominal one-sided level per contrast is at most 0.045 (Bonferroni bound: 4 × 0.005 + 0.025), not 0.025. The pre-registered rule extended all arms until all five contrasts were significant. After the second look (5 seeds), four baselines (VDN, MAPPO, IPPO, central PPO) were already significant with Holm-adjusted p < 10⁻⁴, far below the look threshold, and the privileged reference was also clearly below our method (+0.087). To save compute we stopped adding seeds to these five arms and extended only our method, QMIX, and the previous-recipe reference. This was decided after the second look and before any later results were seen. It was not part of the pre-registration. Holm correction still covers all five baselines at every look, and each contrast uses all seeds available for that arm. Fewer seeds for an arm generally widen its confidence interval, so this choice tends to make those four contrasts more conservative, not less. At every later look, including the final one at 10 seeds, all four remained significant (Holm p < 10⁻⁴). This saved 25 training runs.

**Source.** SS_PLAN "C4 launch", look 2 → look 3 note; `C4_ext.json` (arms q_both, qmix, ref_maps_sched_q only); `results/SS/C4/tables_look3.md` (n = 5 for the stopped arms, n = 7 for the extended ones).

## 4. A hand-built traffic scheduler is used as a training-time teacher

**Paper text.** In the final 10-car recipe, the Master has an auxiliary head with two targets for each car. The first is computed from the current global state alone: the car's arrival-order rank and its time gap to the car ahead. The second is the go/yield decision of a hand-built traffic scheduler, a reservation-based rule with a fixed safety margin (0.25 s) and conflict box (11 m), whose two parameters were set once on the validation split of an earlier, simpler layout and never changed. The scheduler is used only to produce training targets. At execution time it is not run: each car acts on its own observation plus the message the Master sends it. This makes the final 10-car recipe a form of teacher-guided training, unlike the 8-car recipe, whose auxiliary target uses only the current state and no expert. On its own, the scheduler target was unstable (one of three screening seeds reached only 0.563 success); it helped only in combination with the arrival-order target. We report the scheduler's own success rate (which uses global information at execution time) as a reference, not as a baseline.

**Source.** SS_PLAN "R8 pre-registration" (disclosure line) and "R8 results"; `C4.json` (`--aux-target both`). Rule parameters and their tuning: `docs/reports/2026-12-04/e5/REPORT_E5.md`.

---

## Earlier disclosures the paper also needs (short form, already in SS_PLAN)

- **Scenario selection.** The jittered 8- and 10-car layouts were chosen after a sequence of gate rounds in which no layout passed once QMIX was on the own-state side. Every candidate and round is listed in SS_PLAN, and MAPS results never decided which layouts were kept.
- **Post hoc recipe choice before C3.** The pre-registered selection rule did not trigger; the QMIX-mixer recipe with lr 1e-3 was taken forward because it was best on both layouts, a criterion not written down in advance. Selection used seeds 0–2; confirmation used fresh seeds.
- **Tuning budget.** MAPS 22 configurations; QMIX 21 (after the equal-budget round); VDN 6; MAPPO 6; IPPO 6; central PPO 2. The PPO-family configurations were tuned on a 6-car layout at 3,600 episodes.
- **8-car results and the QMIX configuration.** The first two 8-car confirmations (C1, C3b) compared against QMIX with target update 50. The later equal-budget round found that target update 100 improves QMIX by about +0.10 on 10 cars (validation, 3 seeds). A third 8-car confirmation (C5, fresh seeds 60–69, sequential rule) used the tuned QMIX and stopped at look 2 (5 seeds): our method 0.934 vs tuned QMIX 0.818, +0.116 [+0.044, +0.176], Holm-adjusted p 0.0011 against the 0.005 interim threshold; VDN, MAPPO, IPPO and central PPO were also significant (3 seeds each). The tuned setting did not help QMIX on 8 cars.
- **C3b was paused and resumed.** It was stopped at 45 of 80 jobs and later finished unchanged; no partial results were analysed. It ran at a fixed 10 seeds, before the sequential seed rule was adopted.
- **Order auxiliary target.** Arrival-order rank and time gap are a hand-chosen inductive bias, computed from the current global state only.
