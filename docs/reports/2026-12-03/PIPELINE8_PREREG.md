# Pipeline 8: P1 gates + P2 screen with rotation-invariant Workers (pre-registered)

Written 2026-12-01, before any training with `--own-obs ego`.

- **Design rationale:** `docs/reports/2026-12-02/coarse/SCENARIO_DESIGN.md`.
- **Code:** `P7_VARIANT=ego scripts/nightly/pipeline7.py`, which is pipeline 7 with these changes:
  - outputs in `results/P8`;
  - candidates SC, then SCH;
  - `--own-obs ego` appended to every arm.
- **Unchanged from pipeline 7** (`docs/reports/2026-12-02/PIPELINE7_PREREG.md`, G1 as amended):
  - stages, gates G1 ≥ 0.20, G2 ≥ 0.90, G3 ≥ 0.15, G4 ≤ 0.80;
  - selection rule and both stop rules;
  - screen arms, probes and sensing-radius sweep;
  - seeds 0–2, 3600 episodes, tune_train → eval_val.
- **Held-out splits:** none touched.

## Oracle inputs (fixed now)

| layout | file | global | own-state estimate (ego) | gap | G1 | G2 |
|---|---|---:|---:|---:|---|---|
| SC | `docs/reports/2026-12-02/coarse/jitter_oracle_SC.json` | 1.000 | 0.667 | 0.333 | pass | pass |
| SCH | `docs/reports/2026-12-02/coarse/jitter_oracle_SCH.json` | 1.000 | 0.722 | 0.278 | pass | pass |

Priority: SC (primary), then SCH. Both can be gated (MAX_SCREEN_LAYOUTS = 2).

## What would count as a positive night
- A gated layout, i.e. G3: VDN-priv (ego) − VDN (ego) ≥ 0.15 on eval_val.
- At least one MAPS variant qualifying under the P2 rule: Master z − zero z ≥ 0.02, CI lower bound > 0.

The 5-seed held-out confirmation (P4) comes after, with its own prereg.
