# Why privileged VDN lost to own-state VDN in P8 (diagnosis)

Written 2026-12-02 00:30. It uses only P8 training logs, the eval_val episode lists, and env replays.

## Findings
1. **No learning deficit.** Both arms reach the same training success; per 450-episode block, ε-greedy, 3 seeds:

   | layout | arm | first block | last block |
   |---|---|---:|---:|
   | SC | VDN | 0.53 | 0.82 |
   | SC | VDN-priv | 0.46 | 0.81 |
   | SCH | VDN | 0.56 | 0.73 |
   | SCH | VDN-priv | 0.52 | 0.74 |

   The privileged arm only learns a little slower at first.
2. **eval_val is a rotation-transfer test.** All 18 eval_val configs share their base config and turn combination with a tune_train config. **None** share its rotation.
3. **Only the privileged input changes under rotation.** The ego own state [r, v_rad, v_tan, |v|] is rotation-invariant. The privileged block [dx, dy, dvx, dvy] of the other cars is in world axes. Replaying the same config at rotations r0–r3 gives identical ego inputs at step 0. The privileged inputs differ by up to 4.0 normalised units.
4. **So the P8 "gains" measure rotation generalisation,** not the value of the other cars' information: SC −0.22 [−0.44, −0.04], SCH −0.12 [−0.17, −0.07]. The same flaw would hit any arm whose extra input is in world axes, including the MAPS Master's 25-D global state. That may also contribute to the earlier P5/P6 finding that "z is ignored".
5. **Side finding: the simulator is not exactly symmetric under rotation.**
   - **What matches:** step-0 states are exact 90° rotations, and r0/r2 (and r1/r3) episodes stay identical throughout.
   - **What diverges:** even and odd rotations diverge 2–10 steps in under the same open-loop plan.
   - **How often it matters:** in 5 of 18 (config, plan) pairs checked, the outcome flips, crash vs no crash.
   - **Consequence:** this is irreducible noise for any rotation-invariant policy. It is disclosed, not fixed.

## Fix (pipeline 9, `docs/reports/2026-12-02/p9/PIPELINE9_PREREG.md`)
- **`--own-obs egof`:** the other-car and global blocks are rotated into each car's own frame.
- **`--master-canon`:** the Master reads the global state rotated so that car 0 starts on +x.

Both are unit-tested for invariance under 90° rotation (`tests/test_ego_obs.py`).
