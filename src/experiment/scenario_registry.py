"""
Stable scenario identifiers for the resubmission evaluation protocol.

Every configuration the env can sample gets a ``scenario_id`` that does not
depend on list position, plus the index the env accepts as
``force_scenario_index``. Split manifests (scripts/make_splits.py) and the eval
job (scripts/eval_job.py) only ever refer to configs through this registry.

Layouts covered so far: ``S`` (single intersection, 3 controlled + 2
background, 18 base × 4 rotations = 72) and ``SC`` (same env / structure, the
conflict-requiring pool ``conflict_scenarios_3_cars`` built by
scripts/build_conflict_pool.py, env ``scenario_set="3_cars_conflict"``).
``SC4`` / ``SC6``: 4 controlled + 2 background / 6 controlled + 0 background,
conflict pools from scripts/build_conflict_pool_n.py (scenario_set
"4_cars_conflict" / "6_cars_conflict"); jobs on them must run with
``layout_env_vars(layout)`` (MAPS_N_CTRL / MAPS_N_SLOTS) set.
Roundabout / double intersection are TODO (their env classes still use the
6-car pools).

A layout's configs only exist in the env under its ``scenario_set``: an env
config must carry ``scenario_set_for_layout(layout)`` (eval_job.py sets it per
manifest row; trainers use ``apply_train_manifest``).
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, asdict
from typing import List

from src.experiment.scenarios import (
    base_complete_scenarios_3_cars, conflict_scenarios_3_cars, conflict_scenarios_4_cars, conflict_scenarios_6_cars,
    conflict_scenarios_8_cars, conflict_scenarios_10_cars, conflict_scenarios_12_cars,
    conflict_scenarios_8_cars_new, conflict_scenarios_10_cars_new, conflict_scenarios_12_cars_new,
    conflict_scenarios_14_cars, conflict_scenarios_16_cars,
    conflict_scenarios_rb8, conflict_scenarios_rb10, conflict_scenarios_rb12,
    conflict_scenarios_di8, conflict_scenarios_di10, conflict_scenarios_di12, conflict_scenarios_gr12,
)

ROTATIONS = 4
TURN_CODE = {"left": "L", "straight": "S", "right": "R", "same_arm": "U"}

# layout -> (env scenario_set, base template list)
LAYOUTS = {
    "S": ("3_cars", base_complete_scenarios_3_cars),
    "SC": ("3_cars_conflict", conflict_scenarios_3_cars),
    "SC4": ("4_cars_conflict", conflict_scenarios_4_cars),
    "SC6": ("6_cars_conflict", conflict_scenarios_6_cars),
    # Hidden-traffic variants: same configs as SC / SC4, plus one hidden background-traffic
    # value per episode (HIDDEN_BG; applied by IntersectionEnv._reset via config["hidden_bg"]).
    "SCH": ("3_cars_conflict", conflict_scenarios_3_cars),
    "SC4H": ("4_cars_conflict", conflict_scenarios_4_cars),
    # Stochastic-arrival variants (SCR family): same configs as SC / SC4, plus an independent
    # per-episode along-lane shift of every car (ARRIVAL_JITTER; IntersectionEnv._reset via
    # config["arrival_jitter"]). SCR_J10 / SCR_J20 are narrower dose-response levels of SCR.
    "SCR": ("3_cars_conflict", conflict_scenarios_3_cars),
    "SC4R": ("4_cars_conflict", conflict_scenarios_4_cars),
    "SCR_J10": ("3_cars_conflict", conflict_scenarios_3_cars),
    "SCR_J20": ("3_cars_conflict", conflict_scenarios_3_cars),
    "SC6R": ("6_cars_conflict", conflict_scenarios_6_cars),   # 6 controlled, 0 background, jittered
    # Hidden-intention variants (E6): same configs as SC (SCHI: as SCH), plus a per-episode turn
    # of every background car (BG_ROUTES; IntersectionEnv._reset via config["bg_routes"]).
    "SCI": ("3_cars_conflict", conflict_scenarios_3_cars),
    "SCIS": ("3_cars_conflict", conflict_scenarios_3_cars),
    "SCHI": ("3_cars_conflict", conflict_scenarios_3_cars),
}
# Many-car layouts (scenario search, 2026-12-04): N controlled cars, 0 background, conflict pools
# from scripts/build_conflict_pool_n.py (scenario_set "<N>_cars_conflict"). "SC<N>" = the
# deterministic pool (manifest source), "SC<N>R" = every car's arrival jittered U[-40, +30] m like
# SC6R, "SC<N>RW" = SC<N>R with the +-200 m / +-30 m/s clip (the layout meant for experiments).
MANY_CAR_N = (8, 10, 12)
for _n, _pool in zip(MANY_CAR_N, (conflict_scenarios_8_cars, conflict_scenarios_10_cars, conflict_scenarios_12_cars)):
    LAYOUTS[f"SC{_n}"] = (f"{_n}_cars_conflict", _pool)
    LAYOUTS[f"SC{_n}R"] = (f"{_n}_cars_conflict", _pool)
# Added 2026-12-25, same families: "SC<N>N" = test-only templates with turn combinations that no
# training template has; "SC14" / "SC16" = larger fleets.
EXTRA_MANY = {"SC8N": (8, "8_cars_conflict_new", conflict_scenarios_8_cars_new),
              "SC10N": (10, "10_cars_conflict_new", conflict_scenarios_10_cars_new),
              "SC12N": (12, "12_cars_conflict_new", conflict_scenarios_12_cars_new),
              "SC14": (14, "14_cars_conflict", conflict_scenarios_14_cars),
              "SC16": (16, "16_cars_conflict", conflict_scenarios_16_cars)}
for _b, (_n, _set, _pool) in EXTRA_MANY.items():
    LAYOUTS[_b] = LAYOUTS[_b + "R"] = (_set, _pool)
# Roundabout layouts (second geometry, 2026-12-17): same protocol as SC<N> / SC<N>R / SC<N>RW on the
# one-lane 40 m roundabout of highwayenv/roads.py (env config["road"] = "roundabout"). Node names match
# the intersection, so rotations, turn labels, splits and manifests carry over unchanged.
for _n, _pool in zip(MANY_CAR_N, (conflict_scenarios_rb8, conflict_scenarios_rb10, conflict_scenarios_rb12)):
    LAYOUTS[f"RB{_n}"] = (f"rb{_n}_conflict", _pool)
    LAYOUTS[f"RB{_n}R"] = (f"rb{_n}_conflict", _pool)
# Double-intersection layouts (second geometry, 2026-12-17): two junctions joined by an 80 m connector
# (highwayenv/roads.py, env config["road"] = "double"), 2 symmetric variants per base (identity and
# the half-turn that swaps junctions A and B) instead of 4 rotations.
for _n, _pool in zip(MANY_CAR_N, (conflict_scenarios_di8, conflict_scenarios_di10, conflict_scenarios_di12)):
    LAYOUTS[f"DI{_n}"] = (f"di{_n}_conflict", _pool)
    LAYOUTS[f"DI{_n}R"] = (f"di{_n}_conflict", _pool)

# Grid of 4 x 4 one-way lanes (2026-12-29, first look only): 12 cars, 2 symmetric variants per base, as on the double intersection.
LAYOUTS["GR12"] = LAYOUTS["GR12R"] = ("gr12_conflict", conflict_scenarios_gr12)

# layout -> env config["hidden_bg"] (absent = no hidden context)
# Values chosen by the pre-run oracle (docs/reports/2026-12-01/HIDDEN_ORACLE.md): background cars
# 40 m later / as placed / 30 m earlier along their lanes (shortened to keep the 10 m spawn gap).
HIDDEN_BG = {
    "SCH": {"kind": "shift", "values": [-40.0, 0.0, 30.0]},
    "SCHI": {"kind": "shift", "values": [-40.0, 0.0, 30.0]},
    "SC4H": {"kind": "shift", "values": [-40.0, 0.0, 30.0]},
}

# Stochastic-arrival layouts (SCR family): every placed car (controlled and background) gets an
# independent along-lane shift d ~ U[lo, hi] m per episode (negative = later / further from the
# junction), shortened toward 0 to keep the 10 m spawn gap. A controlled car sees only its own
# shift; the other cars' timing is visible only in the global state. Eval: config["jitter_seed"]
# = manifest env_seed per row (scripts/eval_job.py); training: global `random` stream.
ARRIVAL_JITTER = {
    "SCR": {"lo": -40.0, "hi": 30.0},
    "SC4R": {"lo": -40.0, "hi": 30.0},
    "SCR_J10": {"lo": -10.0, "hi": 10.0},
    "SCR_J20": {"lo": -20.0, "hi": 20.0},
    "SC6R": {"lo": -40.0, "hi": 30.0},
    **{f"SC{_n}R": {"lo": -40.0, "hi": 30.0} for _n in MANY_CAR_N},
    **{f"{_b}R": {"lo": -40.0, "hi": 30.0} for _b in EXTRA_MANY},
    **{f"RB{_n}R": {"lo": -40.0, "hi": 30.0} for _n in MANY_CAR_N},
    "GR12R": {"lo": -40.0, "hi": 30.0},
    **{f"DI{_n}R": {"lo": -40.0, "hi": 30.0} for _n in MANY_CAR_N},
}
# Hidden-intention layouts (E6): every placed background car follows a route whose turn is drawn
# uniformly from "turns" per episode (background cars are route-following, constant speed, never
# brake). Eval: config["route_seed"] = manifest env_seed per row (scripts/eval_job.py).
BG_ROUTES = {
    "SCI": {"turns": ["left", "straight", "right"]},
    "SCIS": {"turns": ["straight", "right"]},
    "SCHI": {"turns": ["left", "straight", "right"]},
}
# Layouts that need the widened observation clip (positions +-150 m, speeds +-30 m/s) instead of
# the legacy +-100 m / +-20 m/s, which hid cars spawned 100-131 m out and every car above 20 m/s.
WIDE_RANGE = {"SCI", "SCIS", "SCHI"}

# Default eval reps per config for a deterministic policy on a jitter layout (eval_job.py).
JITTER_EVAL_REPS = 10

# layout -> (controlled cars, background cars, Master slots = MAPS_N_SLOTS)
LAYOUT_CARS = {
    "S": (3, 2, 5),
    "SC": (3, 2, 5),
    "SC4": (4, 2, 6),
    "SC6": (6, 0, 6),
    "SCH": (3, 2, 5),
    "SC4H": (4, 2, 6),
    "SCR": (3, 2, 5),
    "SC4R": (4, 2, 6),
    "SCR_J10": (3, 2, 5),
    "SCR_J20": (3, 2, 5),
    "SCI": (3, 2, 5),
    "SCIS": (3, 2, 5),
    "SCHI": (3, 2, 5),
    "SC6R": (6, 0, 6),
    **{f"SC{_n}{_s}": (_n, 0, _n) for _n in MANY_CAR_N for _s in ("", "R")},
    **{f"{_b}{_s}": (_v[0], 0, _v[0]) for _b, _v in EXTRA_MANY.items() for _s in ("", "R")},
    **{f"RB{_n}{_s}": (_n, 0, _n) for _n in MANY_CAR_N for _s in ("", "R")},
    "GR12": (12, 0, 12), "GR12R": (12, 0, 12),
    **{f"DI{_n}{_s}": (_n, 0, _n) for _n in MANY_CAR_N for _s in ("", "R")},
}

# Wide-clip family (scenario search, 2026-12-04): "<base>W" = the base layout's configs, hidden
# context, jitter and manifests, but with the observation clip widened to +-200 m / +-30 m/s.
# The legacy +-100 m / +-20 m/s clip hid every car spawned beyond 100 m (95-100 % of episodes on
# SC / SCH / SCR / SC4R / SC6 have one) and every speed above 20 m/s (cars cruise at up to 30), so
# own-state and global-state inputs were both partly blind. Base layouts are unchanged.
WIDE_BASES = ["SC", "SCH", "SCR", "SC4", "SC4H", "SC4R", "SC6", "SC6R"] + [f"SC{_n}{_s}" for _n in MANY_CAR_N for _s in ("R", "")]
WIDE_BASES += [f"{_b}{_n}{_s}" for _b in ("RB", "DI") for _n in MANY_CAR_N for _s in ("R", "")]
WIDE_BASES += [f"{_b}{_s}" for _b in EXTRA_MANY for _s in ("R", "")]
WIDE_BASES += ["GR12R", "GR12"]
BASE_OF = {}
for _b in WIDE_BASES:
    _w = _b + "W"
    LAYOUTS[_w] = LAYOUTS[_b]
    LAYOUT_CARS[_w] = LAYOUT_CARS[_b]
    BASE_OF[_w] = _b
    if _b in HIDDEN_BG:
        HIDDEN_BG[_w] = dict(HIDDEN_BG[_b])
    if _b in ARRIVAL_JITTER:
        ARRIVAL_JITTER[_w] = dict(ARRIVAL_JITTER[_b])
WIDE200 = {_b + "W" for _b in WIDE_BASES}
# Double-intersection W layouts clip at 250 m: the farthest spawn (outer arm 111 m from a junction
# 51 m off-centre, offset -55, jitter -40) is about 217 m from the origin.
WIDE250 = {_b + "W" for _b in WIDE_BASES if _b.startswith("DI")}
# The grid: the farthest start is about 255 m from the origin.
WIDE300 = {"GR12RW", "GR12W"}


# layout -> env config["road"] (highwayenv/roads.py); absent = the 4-way intersection.
ROAD = {**{name: "roundabout" for name in LAYOUTS if name.startswith("RB")},
        **{name: "double" for name in LAYOUTS if name.startswith("DI")},
        **{name: "grid" for name in LAYOUTS if name.startswith("GR")}}


# Episode length (steps of 1 s) per road; the intersection keeps its 50.
ROAD_DURATION = {"roundabout": 60, "double": 60, "grid": 60}


def road_for_layout(layout: str) -> str:
    return ROAD.get(layout, "intersection")


def base_layout(layout: str) -> str:
    """The layout whose env construction a derived layout reuses (SCRW -> SCR, else itself)."""
    return BASE_OF.get(layout, layout)


def layout_cars(layout: str):
    """(n_controlled, n_background, scenario_set) for a layout."""
    scenario_set = scenario_set_for_layout(layout)
    n_ctrl, n_bg, _ = LAYOUT_CARS[layout]
    return n_ctrl, n_bg, scenario_set


def layout_env_vars(layout: str) -> dict:
    """Environment variables a job on ``layout`` must run with (read by src.baseline.common
    at import): {"MAPS_N_CTRL": "4", "MAPS_N_SLOTS": "6"} for SC4, etc."""
    scenario_set_for_layout(layout)
    n_ctrl, _, n_slots = LAYOUT_CARS[layout]
    out = {"MAPS_N_CTRL": str(n_ctrl), "MAPS_N_SLOTS": str(n_slots)}
    if layout in WIDE_RANGE:
        out.update({"MAPS_POS_RANGE": "150", "MAPS_VEL_RANGE": "30"})
    elif layout in WIDE250:
        out.update({"MAPS_POS_RANGE": "250", "MAPS_VEL_RANGE": "30"})
    elif layout in WIDE300:
        out.update({"MAPS_POS_RANGE": "300", "MAPS_VEL_RANGE": "30"})
    elif layout in WIDE200:
        out.update({"MAPS_POS_RANGE": "200", "MAPS_VEL_RANGE": "30"})
    if road_for_layout(layout) != "intersection":   # selects the road's hand-built scheduler (rb_sched)
        out["MAPS_ROAD"] = road_for_layout(layout)
    return out


def check_env_n_ctrl(layout: str, environ=None) -> None:
    """Raise if MAPS_N_CTRL / MAPS_N_SLOTS in ``environ`` (default os.environ; unset = 3 / 5)
    disagree with the layout."""
    import os
    env = os.environ if environ is None else environ
    want = layout_env_vars(layout)
    n_ctrl = env.get("MAPS_N_CTRL", "3")
    n_slots = env.get("MAPS_N_SLOTS", {"3": "5", "4": "6", "6": "6"}.get(n_ctrl, str(int(n_ctrl) + 2)))
    if (int(n_ctrl), int(n_slots)) != (int(want["MAPS_N_CTRL"]), int(want["MAPS_N_SLOTS"])):
        raise RuntimeError(
            f"layout {layout!r} has {want['MAPS_N_CTRL']} controlled cars / {want['MAPS_N_SLOTS']} Master slots, "
            f"but MAPS_N_CTRL={n_ctrl} MAPS_N_SLOTS={n_slots}; run the job with "
            f"scenario_registry.layout_env_vars({layout!r})")


def scenario_set_for_layout(layout: str) -> str:
    if layout not in LAYOUTS:
        raise NotImplementedError(f"layout {layout!r} not ported to the 3-car protocol yet")
    return LAYOUTS[layout][0]


def n_rotations(layout: str) -> int:
    """Symmetric variants per base template (4 quarter turns; 2 on the double intersection)."""
    from highwayenv.roads import N_ROTATIONS
    return N_ROTATIONS[road_for_layout(layout)]


def turn_label(start_lane: tuple, destination: str) -> str:
    """Same convention as scenario_geometry._turn_label (outer arm index arithmetic). Double
    intersection ("A_o1", ...): the turn at the FIRST junction; a destination at the other junction
    means the turn into the connector (A's corner 3, B's corner 1)."""
    if start_lane[0].startswith("E_"):
        from highwayenv.roads import grid_turn
        return grid_turn(start_lane[0], destination)
    origin = int(start_lane[0][-1])
    dest = int(destination[-1])
    if start_lane[0][:2] in ("A_", "B_") and destination[:2] != start_lane[0][:2]:
        dest = 3 if start_lane[0][:2] == "A_" else 1
    diff = (dest - origin) % 4
    return {2: "straight", 1: "right", 3: "left"}.get(diff, "same_arm")


@dataclass(frozen=True)
class ScenarioConfig:
    layout: str
    scenario_index: int      # value for env config "force_scenario_index"
    base_idx: int
    rotation: int
    turns: str               # per controlled car, in index order, e.g. "RRS"
    turn_combo: str          # order-free multiset, e.g. "RRS" sorted → "RRS"
    offsets: str             # controlled-car spawn offsets, e.g. "0|0|-25"
    n_controlled: int
    n_background: int

    @property
    def scenario_id(self) -> str:
        return f"{self.layout}:{self.base_idx:02d}:r{self.rotation}:{self.turn_combo}"

    def env_seed(self, rep: int) -> int:
        """Paired-design env seed: identical for every method and training seed."""
        return (zlib.crc32(self.scenario_id.encode()) % 10_000_000) * 10 + int(rep)

    def as_row(self) -> dict:
        d = asdict(self)
        d["scenario_id"] = self.scenario_id
        return d


def list_configs(layout: str = "S") -> List[ScenarioConfig]:
    scenario_set_for_layout(layout)  # raises for unknown layouts
    out = []
    for b, base in enumerate(LAYOUTS[layout][1]):
        # Turn labels are rotation invariant, so compute them on the base scenario.
        turns = "".join(TURN_CODE[turn_label(lane, dest)] for lane, dest, _ in base["agents"])
        offsets = "|".join(str(off) for _, _, off in base["agents"])
        n_rot = n_rotations(layout)
        for r in range(n_rot):
            out.append(ScenarioConfig(
                layout=layout,
                # IntersectionEnv builds all_scenarios as [base, rot1, rot2, rot3] per base
                # (double intersection: [base, half-turn]).
                scenario_index=b * n_rot + r,
                base_idx=b,
                rotation=r,
                turns=turns,
                turn_combo="".join(sorted(turns)),
                offsets=offsets,
                n_controlled=len(base["agents"]),
                n_background=len(base["static"]),
            ))
    return out


def by_id(layout: str = "S") -> dict:
    return {c.scenario_id: c for c in list_configs(layout)}


def manifest_layout(manifest_path: str) -> str:
    """The single layout a manifest (train or eval csv) refers to."""
    import pandas as pd
    layouts = sorted(set(pd.read_csv(manifest_path)["layout"].astype(str)))
    if len(layouts) != 1:
        raise ValueError(f"{manifest_path}: expected one layout, got {layouts}")
    return layouts[0]


def apply_train_manifest(env_config: dict, manifest_path: str) -> dict:
    """Restrict an env config to a manifest's configs: sets ``scenario_index_pool``
    and the layout's ``scenario_set`` (indices are only meaningful within it)."""
    import pandas as pd
    pool = pd.read_csv(manifest_path)["scenario_index"].astype(int).tolist()
    layout = manifest_layout(manifest_path)
    check_env_n_ctrl(layout)
    n_cfg = len(env_config.get("controlled_cars") or {})
    if n_cfg and n_cfg != LAYOUT_CARS[layout][0]:
        raise RuntimeError(f"{manifest_path}: layout {layout!r} has {LAYOUT_CARS[layout][0]} controlled cars "
                           f"but the env config has {n_cfg} (build it with env_config_for_layout)")
    env_config["scenario_index_pool"] = sorted(set(pool))
    env_config["scenario_set"] = scenario_set_for_layout(layout)
    return env_config
