# E6 gate read-out: the stop rule fires

Rules: `E6_PREREG.md` §3 (written before any E6 job). Runner: `scripts/nightly/e6_gate.py`, 2 cores next to P10, 2026-12-02 21:03 → 12-03 01:25. 30 of 30 jobs ok, with no deadline skips. Decision file: `results/E6/gate_decisions.json`.

P9 settings: egof Workers, tune_train → eval_val, 3600 episodes, seeds 0–4. SR is the mean over seeds; CIs are seed-bootstrap 95%.

| layout | vdn | vdn_full | vdn_full_I | G3 full_I − vdn (≥ 0.15) | G4 vdn (≤ 0.80) | G5 full_I − full (≥ 0.05, CI > 0) | pass |
|---|---:|---:|---:|---|---|---|---|
| SCI  | 0.917 | 0.878 | 0.894 | −0.022 [−0.082, +0.043] ✗ | 0.917 ✗ | +0.017 [−0.037, +0.073] ✗ | no |
| SCIS | 0.844 | 0.920 | 0.927 | +0.082 [+0.017, +0.149] ✗ | 0.844 ✗ | +0.007 [−0.028, +0.036] ✗ | no |

**Decision: primary = none, so the stop rule fires.** Under the prereg, no MAPS stage S runs on these layouts. E6 shrinks to two parts: the written answer to R-13 and the `--intent` code path.

## What this says

- **The announced intention is not usable information here.** Giving every Worker every car's turn adds +0.017 on SCI and +0.007 on SCIS over the same full-state learner without intentions. Both CIs include 0.
- **The scenarios are too easy for own-state Workers.** VDN reaches 0.92 on SCI and 0.84 on SCIS, both above the 0.80 headroom bar. Random background turns mostly take the background cars *out* of conflict paths, compared with SC's straight-only background.
- **Full-state information does help on SCIS (positions and speeds, not intention):** +0.076 over own-state, with CI [+0.017, +0.149]. That is still below the 0.15 bar, in the same +0.05 to +0.08 band as every earlier scenario.
- **Implication for the R-13 critique:** on these SC-derived layouts, the missing-intention part of the Markov gap has no measurable cost. The paper can say this, with this table as evidence.

## Not done, and why

- **Stage S (7 arms, held-out eval) did not run.** The prereg stop rule rules it out. P10 had set its family seed count to 20 (H1 eval_id CI half-width 0.068 > 0.05), but that is now moot.
- **SCHI (intention + the SCH shift) was built but was not a gate candidate.** Running it now would be a post-hoc scenario choice made after seeing these results, and would have to be labelled that way.
