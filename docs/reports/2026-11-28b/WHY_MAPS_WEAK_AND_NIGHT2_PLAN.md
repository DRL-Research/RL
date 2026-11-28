# Why MAPS is weak on SC, and the proposed plan for tonight (awaiting approval)

All numbers are success rate (SR) on layout SC.
- "val" = the 18 validation configs (selection split).
- "held-out" = the 18 `eval_id` test configs.
- Diagnostic runs are in `results/P2/diag/`.

## 1. Diagnosis

### Information is not the problem
MAPPO, IPPO, QMIX and VDN actors see **only their own 4-D state** (`docs/obs_spec.md`), the same as a MAPS Worker with no z. They still reach 0.58–0.86 held-out, against 0.42 for MAPS. So the gap is in *how MAPS learns*, not in what it can see.

Even without z, MAPS Workers learn slowly. Training no-crash rate at the end of training is 0.40 for MAPS against 0.67 for IPPO (same inputs) and 0.81 for QMIX.

### Cause 1: Worker updates are throttled (optimisation bug-level issue)
- Policy and value heads share one optimiser and one global gradient-norm clip of 0.5.
- The value gradient (norm about 10, even with reward scale 0.01) dominates the clip, so every policy step is scaled down about 20×.
- In the selected S1 config, the Worker's per-update KL is about 0.0000 and the clip fraction is 0. The policy barely moves, and p(go) stays near 0.5.
- The baselines use separate actor and critic optimisers, so they don't have this problem.

### Cause 2: Master exploration noise never shrinks, so z is noise during training
- The Master's Gaussian std starts at 1.0 and stays at 0.94–1.14 for the whole run, because Adam moves log-std by at most about lr per step. On a [−1, 1] channel, training-time z is mostly noise.
- So Workers learn to ignore z, and the Master gets almost no learning signal. Eval-time probes on the 8 final `maps_fixed` runs (held-out SR) show this:

| z given to the Workers at eval | SR |
|---|---:|
| the Master's z (normal) | 0.42 |
| random z | **0.48** |
| the Master's z sampled as in training | 0.46 |
| z = 0 (never seen in training) | 0.19 |

The Master's z carries no information beyond noise. The −0.23 from zeroing it is a distribution-shift artefact, not evidence of communication.

### Probes that fix both causes
Seeds 100–101, 3600 episodes, val SR. All rows start from the selected S1 config (real PPO + reward scale).

| variant | val SR (2 seeds) | z = 0 at eval | random z at eval |
|---|---|---|---|
| S1 selected config (reference) | 0.17, 0.44 | – | – |
| grad-clip 10 | 0.44, 0.44 | 0.39, 0.22 | 0.23, 0.24 |
| Master std 0.2 | 0.56, 0.39 | 0.44, 0.33 | 0.37, 0.34 |
| clip 10 + Master std 0.2 | 0.33, 0.61 | – | – |
| **clip 10 + Master std 0.2 + lr 1e-3** | **0.72, 0.67** | 0.56, 0.78 | 0.47, 0.54 |

- With both fixes and a larger learning rate, MAPS reaches about 0.70 val. That is in the range of the tuned baselines on val: IPPO 0.75, MAPPO 0.81, QMIX 0.81, VDN 0.89.
- Random z now *hurts* (0.50 against 0.69), so Workers do read z.
- But z = 0 does about as well as the Master's z (0.67 against 0.69). The Master still adds little *content*. Most of the gain comes from Workers that now learn properly.
- This is 2 seeds and must be confirmed.

### Cause 3: structural (the open research question)
The Master learns z only through a policy-gradient estimate on a 4-D Gaussian action, from a sparse min-over-cars return, routed through Workers that may ignore z. That is a weak, high-variance learning signal. Fixing causes 1–2 makes MAPS a competitive IPPO-like learner. It does not yet make the *proto-plan* useful.

The standard remedy in learned-communication work (DIAL, CommNet, TarMAC) is a **differentiable channel**. The Worker's PPO loss back-propagates through z into the Master, and the Master's own PG term is kept or dropped. This is the most promising change for the paper's central claim, but it is new code (see option B).

### Fairness issue in last night's tuning
- The best learning rate for MAPPO, IPPO, central PPO, uncompressed and VDN was **1e-3, the top of the grid**. QMIX's was **1e-4, the bottom**.
- The baseline grids were cut off at the edge, so the baselines may be under-tuned too.

## 2. Proposed run for tonight (5 seeds by default, 8 cores, about 9 h, unattended)
Seeds are 5 per arm unless a pre-registered comparison needs more. All selection is on val. `eval_id` is used only in phase F2.

| phase | what | jobs | estimated time |
|---|---|---:|---:|
| **0. Code (before launch, about 1 h; tests must pass)** | (a) separate actor and critic gradient clipping for the MAPS Worker and Master, as `--separate-clip`, which replaces the clip-10 hack; (b) a **Master std schedule**, `--master-std-schedule 1.0→0.05` (annealed, not learned); (c) *option B only*: `--diff-z`, a differentiable channel where the Worker loss gradient flows into the Master | – | – |
| **A. MAPS-v2 screen** | Base = S1 selected config + `--separate-clip`. Grid: lr {1e-3, 3e-3} × Master std {init 0.2 learned, schedule 1→0.05} = 4 configs, plus `--diff-z` at lr 1e-3 with both std options (option B: +2). Seeds 100–104, 3600 episodes, tune_train → val. Each run also gets eval-time z probes (zero, random). | 20 (+10) | 1.7 h (+0.8) |
| **A′. Grid-edge extension for baselines (fairness)** | A rule: any method whose selected value sits on a grid edge gets the next grid point. PPO family: lr 3e-3 × ent {0.01, 0.05}. VDN: lr 3e-3 × 2 ε. QMIX: lr 3e-5 × 2 ε. Seeds 100–101, same rule R-T. Runs concurrently with A. | 24 | 0.7 h |
| **F2. Final comparison (held-out)** | MAPS-v2 (the A winner) + **MAPS-v2 with z = 0 in training** + **MAPS-v2 with random z in training**. Baselines rerun only if A′ changed their selected config. Seeds 0–4, id_train → eval_id + eval_all. Eval probes on MAPS-v2: zero, random, Master-sampled, **swapped Master** (seed i's Workers with seed i+1's Master). | 15 + ≤ 35 | 2.0 h |
| **G. Redo last night's science on SC (MAPS-v2)** | Generalisation: loto_f0..3 and lobo_f0..1 for MAPS-v2, QMIX and MAPPO (5 seeds). d-sweep {1, 2, 8} (d4 is reused from F2). Robustness, eval-only on the F2 runs: position/velocity noise, z latency 1–5, z loss 10–90%. | 90 + 15 | 3.5 h |
| **R. Reports** | `compare.py` (bootstrap + Holm), auto-report, and an updated review summary | – | – |

**Pre-registered decisions** (written into `PIPELINE3_PREREG.md` before launch):
- **R-A:** the S1-style rule on val SR, with one addition. Among configs within 0.03 of the best, prefer the one whose **random-z eval drop is largest**, i.e. whose Workers actually use z.
- **R-T′:** the same rule as last night, applied after the grid extension.
- **Significance escalation:**
  - If MAPS-v2 vs its best baseline, or MAPS-v2 vs MAPS-v2 trained with z = 0, has a held-out 95% CI that crosses 0 with |Δ| ≥ 0.10, add seeds 5–9 for those two arms only.
  - That is your standing permission, used once, for at most 10 jobs.
- Phase G runs **whatever F2 shows**, so negative results are reported too.

**Runbook refactor** (in `docs/NIGHTLY_RUNBOOK.md` on `stab-baselines`):
- SC becomes the primary layout, with S kept as a degenerate reference.
- 5 seeds per arm by default, with the escalation rule above.
- The "MAPS-v2" trainer flags become canonical, and last night's MAPS\* is marked legacy and buggy.
- A grid-edge extension rule is added to the equal-tuning protocol.
- Every result from the 2026-11-27 night is labelled "legacy trainer, degenerate S" in the WP → paper map.

## 3. Options to approve

- **Option A (recommended for reliability):** phases 0(a, b), A, A′, F2, G, R.
  - Uses only small, low-risk code changes (gradient clipping and std schedule).
  - Answers "is MAPS competitive once trained properly?" and "does z matter after the fix?".
- **Option A + B:** additionally implement and screen the differentiable channel `--diff-z`.
  - Highest upside for the paper's central claim (a Master that actually communicates).
  - Adds about 1 h of implementation and about 1 h of compute; G shrinks to fit.
  - It changes the method. The paper would describe a "MAPS-v2" with an end-to-end-trained channel, and the reviewers' "is it just CommNet/DIAL?" novelty question gets sharper.
