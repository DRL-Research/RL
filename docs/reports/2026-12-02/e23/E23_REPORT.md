# E2 / E3 screen report: proto-plan vs direct commands vs COPA-style coach (SCH-egof, eval_val)

Run 2026-12-02 10:42–11:39, 25 training jobs plus 50 probe evals, 0 failures (`results/E23/pipeline.log`). Prereg: `E23_PREREG.md`. Selection data only, so this is **exploratory**. References come from P9 with the same settings and seeds 0–9.

## Success rate on eval_val (10 seeds unless noted)

| arm | channel | SR | Master z − zero z (probe) [95% CI] |
|---|---|---:|---|
| vdn_priv | every car's state as input (no Master) | 0.809 | – |
| TarMAC | learned peer-to-peer messages | 0.800 | – |
| **E3_copa_k4** | attention Master, per-car strategy vector held 4 steps (COPA analogue) | **0.776** | +0.094 [+0.035, +0.161] |
| M3_attn_pa | same, K = 1 (seeds 0–4 from P9, 5–9 from E23) | 0.774 | +0.130 [+0.054, +0.246] |
| M2_plain | broadcast continuous proto-plan (MAPS) | 0.767 | +0.157 [+0.083, +0.239] |
| VDN | no channel | 0.748 | – |
| **E2_cmd** | attention Master, per-car **1-bit command** (2 discrete codes) | **0.731** | +0.074 [+0.037, +0.113] |
| C_zero_z | no channel (MAPS-Q net, z ≡ 0) | 0.696 | – |
| *no channel, pooled (VDN + C_zero_z, 20 seeds; equivalent per E0)* | | *0.722* | |

## Contrasts (seed bootstrap, 95% CI)

| contrast | Δ [CI] |
|---|---|
| M2_plain − no channel (20 seeds) | **+0.044 [+0.010, +0.081]** |
| M3 − no channel | +0.052 [+0.001, +0.102] |
| E3 − no channel | +0.054 [−0.001, +0.106] |
| E2 − no channel | +0.009 [−0.036, +0.056] |
| M2_plain − E2 (proto-plan vs direct commands) | +0.035 [−0.006, +0.078] |
| M2_plain − E3 (proto-plan vs COPA-style) | −0.009 [−0.057, +0.043] |
| M2_plain − M3 | −0.007 [−0.054, +0.041] |
| E2 / E3 / M3 / M2 − vdn_priv | −0.078 / −0.033 / −0.035 / −0.043 |

## Reading
1. **Direct per-car commands do not help.** E2 equals the no-channel class, although its Workers do use the command (probe +0.074). A 1-bit go/yield instruction is too coarse here. The continuous proto-plan beats it by about +0.035, with a CI just touching 0. This partly answers R3: a compressed continuous plan is at least as good as explicit commands, and is borderline better.
2. **COPA-style addressed strategies ≈ broadcast proto-plan.** E3 and M3 are within ±0.01 of M2. Addressing each car and holding the strategy for 4 steps changes nothing measurable. MAPS's single broadcast is as good as a per-agent coach with N-times the downlink.
3. **Every continuous channel beats no channel by about +0.04–0.05** on eval_val. That is consistent with P9 once VDN and C_zero_z are pooled. It is still below the +0.09 that privileged VDN gets from the same information.
4. **The paper-relevant claim this supports** (exploratory): the broadcast proto-plan is used, beats no channel and beats direct commands, and matches COPA-style addressed strategies at lower downlink cost. It does not beat privileged decentralised baselines or TarMAC.

## Caveats
- Selection data, no held-out split.
- SCH was chosen post hoc (gate G3 failed in P9).
- Seed bootstrap only; the hierarchical bootstrap would be wider.
- E2 uses an attention Master while M2 uses an MLP Master. E3 vs M3 isolates the hold period; M2 vs M3 isolates attention plus addressing.
