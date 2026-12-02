# E2 / E3 screen pre-registration: broadcast proto-plan vs direct commands vs COPA-style coach

Written 2026-12-02 10:45, before any E23 job. Run autonomously under the user's instruction to run the next planned experiment without approval. Script: `scripts/nightly/e23_screen.py`.

## Why
- **R3's request:** a matched hierarchy with *direct commands*, plus COPA as the closest precedent. Both use the same trainer, budget and network as MAPS (`REVIEWER_ALIGNMENT.md` R-2, R-5).
- **What E0 found** (`E0_ZERO_Z_AUDIT.md`, `scripts/analysis/zero_z_equiv_check.py`): MAPS-Q with z = 0 is *functionally identical* to VDN. The training paths match bit for bit when given the same weights; the only difference is the random initial draw of the Q-net's first layer. The P9 gap (VDN 0.748 vs C_zero_z 0.696) is not significant (Welch p = 0.08) and comes entirely from seeds 5–9. **There is no architecture cost to fix.** C_zero_z and VDN are two samples of the same model class.

## Design
- **Data and settings:** SCH, `--own-obs egof`, canonical Master, 3600 episodes; tune_train → eval_val (selection data); P9 hyper-parameters.
- **E2_cmd:** attention Master, per-car z restricted to **2 discrete codes** (straight-through Gumbel). This is a learned 1-bit go/yield command addressed to each car, and the Worker conditions on its command. Seeds 0–9.
- **E3_copa_k4:** attention Master, per-car continuous strategy vector **held for 4 steps**. This is the COPA analogue (coach broadcasts every K steps). Seeds 0–9.
- **M3_attn_pa (K = 1):** seeds 5–9 added to P9's 0–4.
- **z probes** (zero / random z at test) for all three arms.
- **References from P9** (same settings, seeds 0–9): M2_plain (continuous broadcast proto-plan), C_zero_z and VDN (pooled as the no-channel class, given E0), vdn_priv, TarMAC.

## Contrasts (descriptive; 10 v 10 seed bootstrap, also the hierarchical bootstrap)
1. M2_plain (broadcast proto-plan) vs E2_cmd (direct commands): R3's matched comparison.
2. M2_plain vs E3_copa_k4 and M3 (COPA-style addressed strategies).
3. Each of the three vs the no-channel class (VDN + C_zero_z, 20 seeds), and their z probes.

**No prediction of direction.** This is selection data; any claim needs P10-style held-out confirmation.
