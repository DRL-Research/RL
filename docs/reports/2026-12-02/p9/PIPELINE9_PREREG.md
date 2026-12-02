# Pipeline 9 pre-registration: own-frame observations + rotation-canonical Master

Written 2026-12-02 00:20 before any P9 job ran. Launched unattended under the user's standing approval for the night ("continue with your recommended plan").

## Why P8 failed G3 (diagnosis)
- **Training curves end level.** In P8, privileged VDN and own-state VDN reached the same training success. SC: 0.82 vs 0.81. SCH: 0.73 vs 0.74. These are the last 450 episodes, 3 seeds.
- **Validation tests unseen rotations.** On both layouts, all 18 eval_val configs appear in tune_train with the same base config and turn combination, but **0 of 18** at the same rotation.
- **The privileged block depends on the world frame.** The ego own state is rotation-invariant, so it carries over to an unseen rotation. The privileged block holds the other cars' relative [dx, dy, dvx, dvy] in world axes, so a rotated scene is a new input. The Master's 25-D global state has the same problem.
- **Conclusion:** the −0.22 and −0.12 "gains" in P8 measure failure to generalise across rotation, not the value of the information.
- **Simulator asymmetry (disclosed, not fixed):** the env is not exactly symmetric under 90° rotation. Step-0 observations match exactly, and even rotations (r0 and r2) stay identical, and so do odd ones (r1 and r3). Between even and odd rotations, some episodes diverge after about 2–10 steps under the same open-loop plan. In 5 of 18 checked (config, plan) pairs the outcome flips, crash vs no crash. That is hidden variation no observation can remove.

## Changes (everything else = P8 / P7 prereg)
1. **`--own-obs egof`, on every arm.** The own block is the ego features [r, v_rad, v_tan, |v|], as in P8. Every other-car block (`nbr:*`) and the `full` global block is rotated by −θ_i, where θ_i is the angle of car i's position. Verified invariant under 90° rotation, by unit tests and on real env step-0 states.
2. **`--master-canon`, MAPS-Q arms only.** The Master reads the global state rotated by −k·90°, with k set from controlled car 0's position at the episode's first step and fixed for the episode. It is applied both when acting and to the replayed plan states. The information is the same; only the frame is canonical.
3. **Seeds 0–4 (5 seeds)**, per the standing rule.
4. **Candidates in order: SCH, then SC.** The screen runs on **one** gated layout, the first that passes (time budget about 8 h). SC needs own-state VDN ≤ 0.80 (G4); P8 measured 0.833 with 3 seeds.

## Unchanged
- **Gates:** G1 ≥ 0.20, G2 ≥ 0.90, G3 privileged − own ≥ 0.15 (eval_val, seed means), G4 own-state VDN ≤ 0.80.
- **Oracle files:** `docs/reports/2026-12-02/coarse/jitter_oracle_{SC,SCH}.json`. The own state is unchanged from P8, so the own-state oracle is the same.
- **Screen arms, z probes and selection rule** as P7. Stop rule 2: no MAPS variant with Master z − zero z ≥ 0.02 and CI lower bound > 0.
- **Data:** selection data only (tune_train → eval_val). No held-out split is touched.

## Addendum, 01:05, after the gate decision
- **Gate results:** no layout passed.
  - **SCH:** G3 gain +0.111 [0.078, 0.148], against −0.12 in P8, so the fix worked but the gain is below 0.15.
  - **SC:** gain −0.011, and SC fails G4 (own-state VDN 0.833).
  - **The gates are not changed.**
- **What runs next:** the S screen, z probes and K sweep on SCH, as an **exploratory** run (`P7_EXPLORE=SCH`). Arms, seeds and the selection rule are as above.
  - Its results are labelled exploratory everywhere.
  - Its z-probe "selection" is **not** a pre-registered P2 selection.
  - Any claim from it needs a fresh pre-registered confirmation.

## Addendum 2, 03:22: seed extension, declared before any seed 5–9 job ran
- **Screen result (exploratory, seeds 0–4):** M2_plain was selected by the P2 rule, with z − zero z = +0.185 [0.07, 0.30]. M2_plain − C_zero_z = +0.067 [−0.011, +0.144], an interval that includes 0.
- **The extension:** under the standing seed rule, seeds 5–9 run for M2_plain, C_zero_z, C_shuffled, C_randproj and VDN on SCH, plus z probes for M2_plain and C_randproj (`scripts/nightly/p9_extend.py`).
- **Primary contrast (10 seeds, unpaired bootstrap over seeds):** M2_plain − C_zero_z on eval_val.
- **Secondary contrasts:** M2_plain − C_shuffled, M2_plain − C_randproj, M2_plain − VDN, and M2_plain's z − zero z probe.
- **Status:** still exploratory, because the layout did not pass G3, and still eval_val only.

## Addendum 3, 04:15: reference arms to 10 seeds
- **Why:** VDN seeds 5–9 averaged 0.789, against 0.707 for seeds 0–4.
- **What runs:** seeds 5–9 for vdn_priv, vdn_full and TarMAC on SCH (`p9_extend.py --refs`), so every reference comparison uses 10 seeds.
- **The G3 decision recorded at 01:01 stands.** The 10-seed privileged − own gap is reported descriptively only.
