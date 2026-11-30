# Night 3 (2026-11-29 → 30): MAPS-Q v3 and the more-cars pilot

Pipeline 5 ran from 22:32 to 03:39 with all 145 jobs at rc=0. No deadline cut, and the significance escalation did not trigger.
- **Pre-registration:** `PIPELINE5_PREREG.md`
- **Auto-report:** `REPORT_P5.md`
- **Primary tests (paired hierarchical bootstrap + Holm):** `F4_*_stats.md` and `PILOT_*_stats.md`
- **Seeds:** 5 per arm throughout.

## Bottom line

1. **MAPS-Q v3 closes the gap to the best baselines but does not surpass them.**
   - On held-out eval_id, `maps_q3` scores 0.867, tied with VDN (0.867) and QMIX (0.867): Δ = 0.000, Holm p = 1.0.
   - On eval_all, `maps_q3` is first at 0.853, against VDN 0.847 and QMIX 0.831. The differences are not significant (Holm p = 1.0).
   - The pre-registered "surpass" criterion (ΔSR > 0 vs VDN **and** QMIX, Holm p < 0.05) is **not met**.
   - Equivalence within ±0.05 is not shown either: with 5 seeds, the paired CIs are about ±0.07 to ±0.13.
2. **Large gain over the earlier MAPS variants.**
   - Over P4 MAPS-Q (0.70 → 0.867, Δ = +0.167): seed-bootstrap CI [+0.11, +0.23]; Holm p = 0.23 on eval_id and 0.33 on eval_all.
   - Over MAPS-v2 (+0.37, Holm p = 0.009).
3. **Significant wins:**
   - **On eval_all (Holm p < 0.01):** over MAPPO (+0.19), IPPO (+0.28), `vdn_full` (+0.18), MAPS-v2, centralised PPO and the uncompressed variant.
   - **On eval_id:** the wins over MAPPO and IPPO are directional (bootstrap p ≈ 0.03–0.04), but not significant after Holm (p = 0.23).
4. **A paper-relevant positive:** `vdn_full` gives Workers the global state directly and loses badly (0.356 on eval_id, 0.678 on eval_all; Holm p ≤ 0.01). Routing the same global information through a Master → low-dimensional z channel does not hurt. This supports the compression/hierarchy design choice over naive full observation.
5. **Honest caveat on the Master's contribution.** The z probes on `maps_q3` (eval_id):

   | Workers receive | SR |
   |---|---:|
   | Master z | 0.867 |
   | zero z | **0.900** |
   | random z | 0.829 |

   - Master z beats random z by +0.04, but zeroing z at eval is slightly *better* still.
   - The v3 fix (residual zero-init z path, z dropout, warm-up, slow Master) makes the Workers **robust** to z. The z signal itself still adds no measurable value.
   - A pure z ≡ 0 version trained with the same flags (`maps_q3_zero_z`) scored 0.811: below `maps_q3` by 0.056 (bootstrap CI [+0.01, +0.10], Holm p = 1.0). Training *with* the Master may help a little, for example as structured exploration noise, but this is not significant.

## C1 screen (SC eval_val, seeds 100–104)

| config | groups | val SR | z-use (Master − random) |
|---|---|---:|---:|
| AB_qmix_mixz | A + per-agent z + z-conditioned QMIX mixer | **0.822** | +0.093 |
| **A (selected)** | residual + dropout + warm-up + slow Master | 0.811 | **+0.096** |
| AB_qmix | A + per-agent z, QMIX | 0.789 | +0.058 |
| AB | A + per-agent z | 0.778 | +0.049 |
| ABC_k2 | AB + z held 2 steps | 0.744 | +0.069 |
| ABC_k4 | AB + z held 4 steps | 0.733 | +0.076 |
| A_res_only | residual only | 0.711 | +0.080 |
| ABC_k4_ib | ABC_k4 + bottleneck | 0.711 | +0.031 |
| ref_zero_z (not selectable) | P4 MAPS-Q, z ≡ 0 | 0.844 | – |

P4 MAPS-Q scored 0.633 on the same split.

- **Group A did the work** (0.633 → 0.811). The residual alone gave 0.711; dropout, warm-up and the slow Master added the rest.
- **Group B** (per-agent z) was neutral to slightly negative with VDN. With QMIX plus the z-conditioned mixer, it had the best val SR. It lost the pre-registered tie-break (z-use +0.093 vs +0.096) and is effectively tied with A.
- **Group C** (held plans, information bottleneck) **hurt** (0.71–0.74). Drop it.
- No variant beat the z ≡ 0 reference on val (0.844).

## G4: held-out turn classes (loto, 5 seeds each; means, no significance test)

| fold | maps_q3 | maps_q (P4) | maps_v2 | qmix | mappo |
|---|---:|---:|---:|---:|---:|
| f0 | **0.860** | 0.750 | 0.560 | 0.750 | 0.820 |
| f1 | 0.720 | 0.630 | 0.500 | **0.790** | 0.430 |
| f2 | **0.775** | 0.575 | 0.475 | 0.762 | 0.738 |
| f3 | 0.825 | 0.713 | 0.350 | **0.863** | 0.700 |
| mean | **0.795** | 0.667 | 0.471 | 0.791 | 0.672 |

- `maps_q3` beats P4 MAPS-Q on every fold.
- It is tied with QMIX on average, winning 2 of the 4 folds.
- It is clearly ahead of MAPPO (+0.12) and MAPS-v2 (+0.32).

## More-cars pilot (untuned: all methods use their SC hyperparameters)

**SC4: 4 controlled + 2 background cars** (as hard as SC; a random delay plan solves 6–43% of each template)

| eval_id | SR |
|---|---:|
| vdn | 0.690 |
| maps_q3_zero_z | 0.690 |
| qmix | 0.660 |
| maps_q3 | 0.650 |
| mappo | 0.580 |
| maps_q | 0.580 |
| ippo | 0.260 |

**SC6: 6 controlled cars, no background** (easier than intended: a random delay plan solves 43–74%)

| eval_id | SR |
|---|---:|
| **maps_q3** | **0.840** |
| maps_q3_zero_z | 0.830 |
| vdn | 0.810 |
| mappo | 0.710 |
| maps_q | 0.660 |
| qmix | 0.630 |
| ippo | 0.050 |

- **More cars did not open a gap for the planner.**
  - Every `maps_q3` vs VDN/QMIX difference is within ±0.04 and Holm p = 1.0, except QMIX on SC6, where QMIX collapses on some seeds with its SC settings (Holm p = 0.31).
  - On eval_all, VDN slightly leads on both layouts.
- **IPPO collapses as N grows** (0.26 on SC4, 0.05 on SC6). MAPS-Q v3 is the most robust of the PPO/Q methods across N without re-tuning. That is a weak, untuned observation.
- **SC4 is the layout to keep.** SC6 is too easy to carry weight.

## Why z still does not help (diagnosis)

- An own-state VDN Worker (4-D: its own position and speed) already reaches 0.87.
- On SC, the conflict configurations are recognisable from a car's own state, so a per-car reactive policy can memorise when to yield. The global state then adds little *that the Worker cannot already infer*, and the Master has nothing to contribute.
- Making the Workers robust to z was necessary. Making z *useful* needs a task where own-state alone is ambiguous. Two candidates:
  1. **Randomised background traffic timing or speeds per episode**, so the same own state can call for go or yield depending on the others.
  2. **Asymmetric information:** Workers observe only themselves while the Master observes everyone (already the case), plus scenario variation that only the global state reveals.

  This is the scenario-side analogue of night 2's finding, and it does not change any MAPS idea.

## Options for the paper (decision for the author)

- **(a) Report the current results honestly.**
  - MAPS-Q v3 *matches* state-of-the-art value decomposition (VDN/QMIX).
  - It significantly beats MAPPO, IPPO, centralised PPO and full-state VDN.
  - It generalises to held-out turn classes as well as QMIX.
  - It keeps the Master/Worker hierarchy.
  - Disclose the z-probe result.
- **(b) One more night on an information-dependent scenario variant** (randomised background timing on SC/SC4), where own-state policies are provably insufficient. Re-run VDN, QMIX, MAPPO, `maps_q3` and `maps_q3_zero_z` × 5 seeds. This is the only route I see to a genuine "surpass" that the z-probes would also support.
- **(c) Promote `AB_qmix_mixz`** (tied on val; the Master also shapes credit assignment) as a second pre-registered arm in (b).

Nothing has been pushed or merged. The reports are committed on `maps-q`.
