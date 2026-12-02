# Night of 2026-12-01/02: summary (P8 → diagnosis → P9)

Everything is on selection data only (tune_train → eval_val, SCH/SC). No held-out split was touched. Rules: `PIPELINE9_PREREG.md` and its three addenda.

## 1. P8 failure diagnosed: rotation transfer, not information
- **Rotations:** eval_val holds every training config at an unseen rotation.
- **The broken input:** privileged VDN's other-car block was in world axes, so it failed to transfer, −0.22 and −0.12. Training success was equal for both arms.
- **The fix:** with own-frame blocks (`--own-obs egof`), the privileged arm flipped to **+0.111 [0.078, 0.148]** on SCH (5 seeds).
- **Gate outcome:** that is below G3's 0.15, so stop rule 1 held. See `docs/reports/2026-12-03/DIAGNOSIS_P8.md`.
- **Side finding:** the simulator is not exactly symmetric under rotation. Even and odd rotations can diverge mid-episode.

## 2. Exploratory MAPS screen on SCH (gate not met, so labelled exploratory)

eval_val success; 95% bootstrap CI over seeds:

| arm | seeds | val SR |
|---|---:|---|
| vdn_priv (every car, own frame) | 10 | 0.809 |
| vdn_full (global state, own frame) | 10 | 0.806 |
| TarMAC | 10 | 0.800 |
| **M2_plain (MAPS-Q, canonical Master)** | 10 | **0.767** |
| CommNet | 5 | 0.759 |
| VDN (own state) | 10 | 0.748 |
| C_shuffled (z from other episodes) | 10 | 0.731 |
| C_randproj (frozen random Master) | 10 | 0.731 |
| C_zero_z (same net, z = 0 when training) | 10 | 0.696 |

Key contrasts (10 v 10 seeds):

| contrast | Δ | 95% CI |
|---|---:|---|
| M2_plain: Master z − zero z (probe, same model) | **+0.157** | [+0.083, +0.239] |
| M2_plain − C_zero_z | **+0.070** | [+0.024, +0.117] (seeds 5–9 alone: +0.074 [+0.030, +0.115]) |
| M2_plain − C_randproj | +0.035 | [+0.002, +0.070] |
| M2_plain − C_shuffled | +0.035 | [−0.004, +0.074] |
| M2_plain − VDN | +0.019 | [−0.017, +0.057] |
| M2_plain − vdn_priv | −0.043 | [−0.072, −0.011] |
| vdn_priv − VDN (the G3 quantity, descriptive) | +0.061 | [+0.024, +0.100] |

## 3. What this supports
- **Supported (exploratory):** the Master's z is *used* and carries episode-specific information.
  - **Probe:** zeroing z costs 0.16 at test time, while the frozen random Master shows no probe effect (−0.006).
  - **Ablations:** M2_plain beats the same architecture trained without z (+0.07, replicated across two independent seed sets) and the random-projection control.
- **Not supported:** that MAPS beats simpler baselines.
  - **Against VDN:** M2_plain is level with own-state VDN.
  - **Against the stronger baselines:** it is below privileged VDN and roughly level with TarMAC and full-state VDN, though the CIs touch 0 for those two.
  - **Where z goes:** the z channel recovers about a third of the +0.06 that global information is worth here. Most of it goes to offsetting the cost of the MAPS architecture without z: C_zero_z is 0.05 below VDN.
- **Smaller effect than first measured:** the global-information gain on SCH is smaller at 10 seeds (+0.06) than at 5 (+0.11). VDN seeds 5–9 were stronger.

## 4. What would turn this into a paper claim (needs your decision)
1. **Pre-registered held-out confirmation:** M2_plain vs C_zero_z vs VDN on eval_id or loto. It needs its own prereg; I did not touch held-out splits unattended.
2. **A scenario with a larger usable gap:** the own-frame gate is now the right tool. SCH gives only +0.06.
3. **Paper framing:** "z is used and helps relative to the same architecture without it" is defensible from this. "MAPS beats VDN/TarMAC" is not.
