# Many-car layouts (SC8 / SC10 / SC12 families) and the double intersection

Branch `scenario-search` (worktree `RL-ss`), 2026-12-04. Companion to `SS_PLAN.md`.

## A. Many-car jittered wide layouts

(filled in below once the pools, manifests, rule evals and smokes are done)

## B. Double intersection (DI): assessment and plan

**Status: assessed, not implemented.** The port is about 1 to 1.5 days of code. On top of that, its pool build needs several CPU-hours, and the many-car pool builds were using the one CPU slot this session had. One piece of the port also touches `src/baseline/common.py`, which the running R1 screen imports. The plan below is concrete enough to implement directly.

### What exists
- **`highwayenv/double_intersection_class.py`** (`DoubleIntersectionEnv`, gym id `RELdouble-intersection-v0`) has two 4-way junctions, A at (−51, 0) and B at (+51, 0), joined by an 80 m two-way connector.
  - A's east arm and B's west arm are replaced by the connector, so there are 6 outer approaches: `A_o0, A_o1, A_o2, B_o0, B_o2, B_o3`.
  - Outer approaches are 111 m long from each junction centre.
- **`_reset` is legacy.** It picks from `double_intersection_base_scenarios` (the old 6-car pool plus `EXTRA_DOUBLE_INTERSECTION_50`) and 10 hand-made conflict templates. It has no rotations and no `scenario_set` / `scenario_index_pool` (protocol) support. It also lacks the protocol hooks: `arrival_jitter`, `hidden_bg`, `intent_turn` and `last_jitter` / `last_static_placed` are all missing.
- **`BaselineEnv` (`src/baseline/common.py`) hard-codes `ENV_ID = "RELintersection-v0"`.** The baseline harness therefore cannot build the DI env today.

### Geometry facts that drive the design
- **Symmetry:** the layout has an exact 2-fold (180°) rotational symmetry about the origin, mapping `A_<x>k ↔ B_<x>(k+2)`. Check: A's skipped corner 3 maps to B's skipped corner 1, and connector A→B maps to connector B→A. It has no 4-fold symmetry. So each base gets **2 rotations**, not 4, and `--master-canon` (quarter turns) must be off or replaced by a half-turn canon. The half-turn canon would be k ∈ {0, 2}: car 0 on the +x or −x half-plane.
- **Range:** the farthest spawn is about 51 + 111 − (40 + off) − jitter. With off = −40 and jitter −40 that is about 202 m along x, so **±200 m is not quite enough**. Use `MAPS_POS_RANGE=250`, `MAPS_VEL_RANGE=30` (a new `WIDE250` set in the registry).
- **Routes:** a car either stays local (L/S/R at one junction) or crosses the connector, which means two conflict zones in sequence. The registry's `turn_label` (arm-index arithmetic) is meaningless for cross routes. DI needs its own turn code, e.g. `L/S/R` local and `X` crossing. `X` is invariant under the half-turn, as `turn_combo` must be.

### Work items (estimate)
1. **Env (about 3 h).** Port the protocol branch of `IntersectionEnv._reset` into `DoubleIntersectionEnv._reset`, gated on a new `scenario_set` "di_6_cars_conflict" so legacy behaviour is unchanged:
   - all configs = base × {r0, r180} with `scenario_index = 2·b + r`;
   - `force_scenario_index` / `scenario_index_pool`;
   - `last_scenario_index`, `last_static_placed`, `intent_turn`;
   - the arrival-jitter block, copied verbatim: it is geometry-agnostic, since it moves cars along `lane_index` with the 10 m rule.
   - Add a `rotate_di(template)` helper (A↔B, corner +2).
2. **Harness (about 1 h).** `BaselineEnv` must pick the gym id per layout. Make it additive with a config key, e.g. `env_config["env_id"]` defaulting to `ENV_ID`, so that every existing layout is unchanged. This edits `common.py`, so do it when no screen is running from the worktree, or accept it as purely additive. Also check `make_env_config_n` placeholders for DI lanes: `_N_LANES` are `o0..o3` lanes that do not exist in DI, so a DI placeholder list is needed.
3. **Registry (about 1 h).**
   - `LAYOUTS["DI6"] = ("di_6_cars_conflict", conflict_scenarios_di_6)`, plus `DI6R` (jitter U[−40, +30]) and `DI6RW` (wide 250 / 30).
   - `LAYOUT_CARS = (6, 0, 6)`.
   - A per-layout `ROTATIONS_OF` (default 4, DI 2) used in `list_configs`. This is additive: existing layouts keep 4.
   - DI turn labels.
4. **Pool builder (about 3 h code, 3–5 CPU-h).** Add a DI variant of `build_conflict_pool_n.py`:
   - **Candidates:** 6 cars on the 6 outer approaches. Destinations are any outer exit except the car's own arm. Force at least 2 crossers in each direction, so that both junctions and the connector are loaded.
   - **Two-junction conflict criterion:** always-go fails, always-yield fails, and the delay-plan search succeeds for between 3 and max_frac of the plans (as now). In addition:
     - **"conflict at A":** always-go restricted to the cars whose route passes A (A-origin cars plus B→A crossers) still crashes;
     - **"conflict at B":** likewise for B.

     This guarantees coordination is needed at both junctions, not only at one.
   - Search rotations r0 and r180 (SEARCH_ROTATIONS = (0, 2) in DI terms).
5. **Rules (about 3 h).** Both FCFS and IDM assume one conflict box at the origin. Generalise them to "next junction centre". For each car, the relevant centre is the nearer junction ahead along its velocity: centre A if x < 0 and moving toward A, and so on. A car inside the connector heads to the junction it is driving towards.
   - **FCFS:** keep one reservation table per junction. A crossing car reserves at its next junction only (receding horizon), which is the natural AIM-with-two-managers reading.
   - **IDM:** compute the ETA to its own next centre and compare only cars sharing that centre.
   - Gate this on an env var / layout flag (`MAPS_JUNCTIONS="-51,0;51,0"`) so single-junction behaviour stays bit-identical.
6. **Manifests (about 0.5 h).** `make_splits.py` works unchanged once `list_configs` knows the rotations. Its `loro_r{r}` loop runs r in range(4) and must use the layout's rotation count, otherwise r2/r3 splits come out empty. Then run `make_val_split` and `make_hidden_manifests` (DI6R: 10 reps; DI6RW: wide).
7. **Learners.** `egof` own-frame rotation (`_to_own_frame`) rotates about the origin. On DI that is a well-defined but unprincipled feature map, because the origin is the connector midpoint and not a junction. Two options, run without `--master-canon` either way:
   - use plain `--own-obs abs` or `ego`;
   - or add a junction-relative ego frame (own position relative to the next junction centre).
8. **Tests and smoke (about 2 h).** Cover registration, the 2-fold rotation round-trip, manifest consistency, jitter placement and the two-junction criterion on the chosen pool. Run the same smoke as for SC<N>RW.

Total is about 1–1.5 days of focused work plus a pool build. Recommendation: do it only if the many-car family does not already give a clear information gap.
