# Scenario design after P7: where can the global state matter? (2026-12-01)

Follows `docs/reports/2026-12-02/diag/DIAGNOSIS_P7.md`. That diagnosis found that on SCR the other cars' state is worth only about +0.05–0.08 to any decentralised policy, so gates should measure usable information, not an open-loop oracle over continuous noise. Here every hidden quantity is discrete and the env is deterministic given (config, hidden value). Each bound is therefore exact, or a lower bound found by search, and the global optimum is a lookup a learner can represent.

## Tools
- `arrival_jitter` discrete mode: `{"values": [...], "cars": "all"|"bg"|"ctrl"}`, with `jitter_code` fixing the combination. Tests: `tests/test_coarse_jitter.py`.
- `scripts/coarse_oracle.py`: every config × combination × open-loop delay plan (delays {0, 3, 6, 10, 15} per car), on the 18 SC rotation-0 configs. The own-state table is optimised exactly.
- `scripts/ego_oracle.py`: own-state bound for rotation-invariant Workers. One shared table maps (initial distance to centre [, own turn]) to a delay, optimised by coordinate ascent from many starts. That makes it a lower bound on the own-state optimum.
- `--own-obs ego`: every learner's own-state block becomes [r, v_radial, v_tangential, speed] instead of [x, y, vx, vy]. Tests: `tests/test_ego_obs.py`.

## Results

| design | hidden information | global | best own-state | gap | configs hedgeable by one plan |
|---|---|---:|---:|---:|---:|
| A: every car early / late {−40, +30} m (32 combos), absolute own state | others' arrival | 0.990 | 0.950 | 0.040 | 61% |
| B: background cars independently {−40, 0, +30} m (9 combos) | background traffic | 0.988 | 0.889 | 0.099 | 67% |
| A, B with a deadline T = 14–24 steps | | | | ≤ 0.105 | |
| SC, absolute own state (reference) | none beyond config | 1.000 | 1.000 (position identifies config) | 0 | |
| **SC, ego own state** | **which approach each car is on, and the others' distances** | **1.000** | **0.667** (0.556 without own turn) | **0.333** | |
| **SCH, ego own state** | the above + hidden background shift {−40, 0, +30} | **1.000** | **0.722** | **0.278** | |

## Why only the ego designs work
- **Plain SC:** a Worker's absolute start position is a fingerprint of the config. Plain VDN therefore learns a per-config convention, which is why it reaches 0.87.
- **Timing noise (A, B, SCR):** the convention barely breaks, because a cautious open-loop timing hedges most cases. The minimum speed (5 m/s) and wide spacing make hedging cheap, and deadlines do not change that.
- **Rotation-invariant Workers:** a car knows how far it is from the centre and how fast it moves, but not which approach it is on. Rotations and configs with the same distances then look identical to it. Who must yield depends on the *other* cars, so a shared own-state rule cannot reproduce the config conventions (0.56–0.67). The global state resolves it exactly (1.00).
- **Coordination, not perception:** the missing information is about the other controlled agents, which is what the paper's z is claimed to carry.

## Disclosures (go into the paper if this is used)
- **The ego observation is a design choice.** It is standard for rotation-invariant intersection agents, and absolute coordinates only identify the config because the pool is small and fixed.
- **It applies to every method equally.** VDN, VDN-priv, vdn_full, CommNet, TarMAC, MAPPO and all MAPS arms get the same ego own-state block. Privileged and global inputs are unchanged.
- **The 0.87 result stays in the paper.** The absolute-coordinate result (VDN 0.87 on SC) is reported alongside, not hidden.
- **The own-state numbers are lower bounds.** They come from search over open-loop tables on rotation-0 configs, so the real gaps may be somewhat smaller. G3 (learned) remains the binding gate.
