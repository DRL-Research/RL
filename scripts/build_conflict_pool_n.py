"""
Build the conflict-requiring N-car pools "SC4" (4 controlled + 2 background,
scenario_set "4_cars_conflict") and "SC6" (6 controlled + 0 background,
scenario_set "6_cars_conflict").

Same procedure as scripts/build_conflict_pool.py (layout SC; read its docstring),
with N controlled cars and these differences:
  * candidates: N controlled cars on random approaches (same-lane spacing >= 15 m,
    offsets on a 5 m grid in [-40, 0]), B background cars as in SC (straight,
    offsets on a 10 m grid in [-60, -10]);
  * the open-loop delay-plan grid {0,1,2,3,4,6}^N is too large (1296 / 46656
    plans), so a FIXED seeded random subset of --n-plans plans is searched for every
    template (the all-zero plan excluded, it is always-go); recorded: number of
    successful plans in the subset, the successful plans, and the best plan (min
    team time, ties -> smallest total delay);
  * cc_conflict for B = 0 is "always-go crashes >= 2 controlled cars" (no
    background to move away).
Selection per rotation parity: always-go fails, always-yield fails, best plan
clean (no background crash), 3 <= n_success <= max_frac * n_plans; cc_conflict
first, then success fraction closest to 20 %; round-robin over turn combos.

--verify replays every rotation of every selected template on the registered
env path (force_scenario_index, layout scenario_set) with the manifest seeds
(reps 0..4): always-go fails, always-yield fails, best plan succeeds with the
recorded team time (another time is listed under steps_off and is no failure).

SC6 note: with no background traffic a random delay plan solves most 6-car
templates (60-90 % of the 200-plan subset; none of 48 searched was <= 50 %), so
SC6 was built with --max-success-frac 0.75 (selection still prefers the lowest
success fraction). --hard-screen (reject templates solved by delaying one car)
is available but did not lower the fraction in a pilot and was not used.

Usage (as run for the committed pools; ~12 / ~17 min with 3 workers):
  export MAPS_N_CTRL=4 MAPS_N_SLOTS=6
  python scripts/build_conflict_pool_n.py --layout SC4 --n-candidates 400 --n-plans 200 --max-search 42
  export MAPS_N_CTRL=6 MAPS_N_SLOTS=6
  python scripts/build_conflict_pool_n.py --layout SC6 --n-candidates 600 --n-plans 200 \
      --max-success-frac 0.75 --per-combo-search 4 --max-search 75
then per layout: --from-json (write scenarios.py), scripts/make_splits.py --layouts L,
scripts/make_val_split.py --layout L, --verify, --reference (reference_policies.txt).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import numpy as np

K_GRID = (0, 1, 2, 3, 4, 6)
CTRL_OFFSETS = list(range(-40, 1, 5))
BG_OFFSETS = list(range(-60, -9, 10))
MIN_SAME_LANE_GAP = 15
TURN_DIFF = {"L": 3, "S": 2, "R": 1}
FAR_BG = [(("o0", "ir0", 0), "o2", -1000), (("o2", "ir2", 0), "o0", -1100)]
SEARCH_ROTATIONS = (0, 1)
PLAN_SEED = 7

# layout -> (n_ctrl, n_bg, scenario_set, scenarios.py list name)
SPECS = {
    "SC4": (4, 2, "4_cars_conflict", "conflict_scenarios_4_cars"),
    "SC6": (6, 0, "6_cars_conflict", "conflict_scenarios_6_cars"),
    # many-car pools (scenario search 2026-12-04; registered as SC<N> / SC<N>R / SC<N>RW)
    "SC8": (8, 0, "8_cars_conflict", "conflict_scenarios_8_cars"),
    "SC10": (10, 0, "10_cars_conflict", "conflict_scenarios_10_cars"),
    "SC12": (12, 0, "12_cars_conflict", "conflict_scenarios_12_cars"),
    # 2026-12-25: test-only templates with unseen turn combinations (--exclude-layout), larger fleets
    "SC8N": (8, 0, "8_cars_conflict_new", "conflict_scenarios_8_cars_new"),
    "SC10N": (10, 0, "10_cars_conflict_new", "conflict_scenarios_10_cars_new"),
    "SC12N": (12, 0, "12_cars_conflict_new", "conflict_scenarios_12_cars_new"),
    "SC14": (14, 0, "14_cars_conflict", "conflict_scenarios_14_cars"),
    "SC16": (16, 0, "16_cars_conflict", "conflict_scenarios_16_cars"),
    # roundabout pools (second geometry, 2026-12-17; registered as RB<N> / RB<N>R / RB<N>RW)
    "RB8": (8, 0, "rb8_conflict", "conflict_scenarios_rb8"),
    "RB10": (10, 0, "rb10_conflict", "conflict_scenarios_rb10"),
    "RB12": (12, 0, "rb12_conflict", "conflict_scenarios_rb12"),
    # double-intersection pools (second geometry, 2026-12-17; registered as DI<N> / DI<N>R / DI<N>RW)
    "DI8": (8, 0, "di8_conflict", "conflict_scenarios_di8"),
    "DI10": (10, 0, "di10_conflict", "conflict_scenarios_di10"),
    "DI12": (12, 0, "di12_conflict", "conflict_scenarios_di12"),
}
# Double intersection: six outer arms (junction prefix, corner); a car may leave by any other arm.
DI_ARMS = [("A_", 0), ("A_", 1), ("A_", 2), ("B_", 0), ("B_", 2), ("B_", 3)]


def _is_double():
    return bool(_LAYOUT) and _LAYOUT.startswith("DI")
# Controlled-car offset grid per layout (default CTRL_OFFSETS = [-40, 0] on a 5 m grid). With the
# 15 m same-lane gap [-40, 0] holds at most 3 cars per approach (12 on the junction), so the
# many-car pools spread over a longer stretch: at most 4 per approach for SC10 / SC12.
CTRL_OFFSETS_BY_LAYOUT = {
    "SC10": list(range(-50, 1, 5)),
    "SC12": list(range(-55, 1, 5)),
    "SC10N": list(range(-50, 1, 5)),
    "SC12N": list(range(-55, 1, 5)),
    "SC14": list(range(-65, 1, 5)),
    "SC16": list(range(-75, 1, 5)),
    "RB10": list(range(-50, 1, 5)),
    "RB12": list(range(-55, 1, 5)),
    "DI10": list(range(-50, 1, 5)),
    "DI12": list(range(-55, 1, 5)),
}
# Above this many plans the full grid is not enumerated (6^8 = 1.7 M); a seeded random sample of
# distinct non-zero plans is drawn instead (N <= 6 keep the original enumerate-and-sample path).
_ENUM_MAX = 50_000

_ENV = None
_LAYOUT = None
_HARD = False
HARD_KS = (1, 2, 3)


def _init(layout, hard=False):
    global _LAYOUT, _HARD
    _LAYOUT = layout
    _HARD = bool(hard)


def single_delay_solves(rt, n_ctrl) -> bool:
    """--hard-screen: does delaying ONE car by k in HARD_KS (others go) already solve it?"""
    for i in range(n_ctrl):
        for k in HARD_KS:
            p = [0] * n_ctrl
            p[i] = k
            if simulate(plan_policy(tuple(p)), scenario=rt)["success"]:
                return True
    return False


def spec():
    return SPECS[_LAYOUT]


def plan_subset(n_ctrl: int, n_plans: int, seed: int = PLAN_SEED):
    rng = random.Random(seed * 1000 + n_ctrl)
    if len(K_GRID) ** n_ctrl > _ENUM_MAX:
        out = set()
        while len(out) < n_plans:
            p = tuple(rng.choice(K_GRID) for _ in range(n_ctrl))
            if any(p):
                out.add(p)
        return sorted(out)
    allp = [p for p in itertools.product(K_GRID, repeat=n_ctrl) if any(p)]
    if n_plans >= len(allp):
        return allp
    return sorted(rng.sample(allp, n_plans))


def _env():
    global _ENV
    if _ENV is None:
        import warnings
        warnings.filterwarnings("ignore")
        from src.baseline.common import BaselineEnv, N_CTRL, env_config_for_layout
        n_ctrl = spec()[0]
        if N_CTRL != n_ctrl:
            raise RuntimeError(f"run with MAPS_N_CTRL={n_ctrl}")
        cfg = env_config_for_layout(_LAYOUT)
        # The registered pool may still be empty while building: reset on a placeholder.
        cfg["custom_regular_scenarios"] = [sample_candidate(random.Random(0), n_ctrl, spec()[1])]
        cfg["custom_regular_only"] = True
        _ENV = BaselineEnv(cfg)
    return _ENV


def plan_policy(plan):
    t = [0]

    def act(gs, ctrl, active):
        t[0] += 1
        return [0 if t[0] <= k else 1 for k in plan]
    return act


def simulate(act_fn, *, scenario=None, scenario_index=None, seed=0):
    from src.baseline.common import run_episode
    n_ctrl, n_bg, scen_set, _ = spec()
    env = _env()
    inner = env.inner
    cfg = inner.config
    cfg["scenario_set"] = scen_set
    if scenario is not None:
        cfg["force_scenario_index"] = None
        cfg["custom_regular_scenarios"] = [scenario]
        cfg["custom_regular_only"] = True
        cfg["custom_regular_episode_index"] = 0
    else:
        cfg["force_scenario_index"] = int(scenario_index)
        cfg["custom_regular_scenarios"] = []
        cfg["custom_regular_only"] = False
    random.seed(seed)
    np.random.seed(seed)
    arrival = [None] * n_ctrl

    def probe(inn, step, z, acts, info):
        for i, v in enumerate(inn.controlled_vehicles[:n_ctrl]):
            if arrival[i] is None and getattr(v, "is_arrived", False):
                arrival[i] = step
    _, _, steps, crashed, _, _, info = run_episode(env, act_fn, on_step=probe)
    ctrl = inner.controlled_vehicles
    n_cc = sum(bool(getattr(v, "crashed", False)) for v in ctrl)
    n_bg_crash = sum(bool(getattr(v, "crashed", False)) for v in inner.road.vehicles if v not in ctrl)
    success = info["arrived"] == n_ctrl and not crashed
    return {"success": bool(success), "crashed": bool(crashed), "steps": int(steps), "cc": n_cc >= 2,
            "n_bg_crash": int(n_bg_crash), "static_placed": int(info["static_placed"]),
            "arrival": arrival, "team_time": max(arrival) if success else None,
            "scenario_index": info["scenario_index"]}


def rotate_template(t, r):
    from highwayenv.intersection_class import rotate_scenario_clockwise
    if r == 0:
        return t
    if _is_double():      # the only symmetry: the half-turn swapping junctions A and B
        from highwayenv.roads import half_turn_scenario
        return {"agents": half_turn_scenario(t["agents"]), "static": half_turn_scenario(t["static"])}
    return {"agents": rotate_scenario_clockwise(t["agents"], r),
            "static": rotate_scenario_clockwise(t["static"], r) if t["static"] else []}


def _entry(arm, turn, off):
    return (("o%d" % arm, "ir%d" % arm, 0), "o%d" % ((arm + TURN_DIFF[turn]) % 4), int(off))


def _di_entry(rng, offs):
    (p, k) = rng.choice(DI_ARMS)
    (q, m) = rng.choice([a for a in DI_ARMS if a != (p, k)])
    return ((f"{p}o{k}", f"{p}ir{k}", 0), f"{q}o{m}", int(rng.choice(offs)))


def sample_candidate(rng, n_ctrl, n_bg):
    offs = CTRL_OFFSETS_BY_LAYOUT.get(_LAYOUT, CTRL_OFFSETS)
    if _is_double():
        if n_bg:
            raise ValueError("double-intersection pools have no background cars")
        while True:
            agents = [_di_entry(rng, offs) for _ in range(n_ctrl)]
            if all(not (a[0] == b[0] and abs(a[2] - b[2]) < MIN_SAME_LANE_GAP)
                   for a, b in itertools.combinations(agents, 2)):
                return {"agents": agents, "static": []}
    while True:
        agents = [_entry(rng.randrange(4), rng.choice("LSR"), rng.choice(offs)) for _ in range(n_ctrl)]
        statics = [_entry(rng.randrange(4), "S", rng.choice(BG_OFFSETS)) for _ in range(n_bg)]
        if all(not (a[0] == b[0] and abs(a[2] - b[2]) < MIN_SAME_LANE_GAP)
               for a, b in itertools.combinations(agents + statics, 2)):
            return {"agents": agents, "static": statics}


def canonical_key(t):
    keys = []
    for r in range(2 if _is_double() else 4):
        rt = rotate_template(t, r)
        keys.append((tuple(sorted(map(repr, rt["agents"]))), tuple(sorted(map(repr, rt["static"])))))
    return min(keys)


def turns_of(t):
    from src.experiment.scenario_registry import TURN_CODE, turn_label
    return "".join(TURN_CODE[turn_label(lane, dest)] for lane, dest, _ in t["agents"])


def screen(t):
    n_ctrl, n_bg, _, _ = spec()
    out = {"go_fail": False, "yield_fail": False, "cc_conflict": False}
    zeros = tuple([0] * n_ctrl)
    for r in SEARCH_ROTATIONS:
        rt = rotate_template(t, r)
        go = simulate(plan_policy(zeros), scenario=rt)
        out["static_placed"] = min(out.get("static_placed", n_bg), go["static_placed"])
        if go["static_placed"] != n_bg or not go["crashed"]:
            out["go_fail"] = False
            return out
        yl = simulate(lambda g, c, a: [0] * n_ctrl, scenario=rt)
        if yl["success"]:
            return out
        if n_bg:
            nobg = simulate(plan_policy(zeros), scenario={"agents": rt["agents"], "static": FAR_BG[:n_bg]})
            cc = bool(nobg["cc"])
        else:
            cc = bool(go["cc"])
        out["cc_conflict"] = out.get("_cc", True) and cc
        out["_cc"] = out["cc_conflict"]
        if _HARD and single_delay_solves(rt, n_ctrl):
            out.pop("_cc", None)
            out["single_delay_solves"] = True
            return out
    out.pop("_cc", None)
    out.update(go_fail=True, yield_fail=True)
    return out


def plan_search_rot(t, plans, max_succ):
    succ = []
    n_fail = 0
    for p in plans:
        o = simulate(plan_policy(p), scenario=t)
        if o["success"]:
            succ.append((o["team_time"], sum(p), p, o["n_bg_crash"]))
        else:
            n_fail += 1
        if len(succ) > max_succ:     # too easy: stop early (cannot be selected)
            return {"n_success": len(succ), "early_stop": True, "success_plans": [], "best_plan": None,
                    "best_team_time": None, "best_clean": False}
    best = min(succ) if succ else None
    return {"n_success": len(succ), "early_stop": False,
            "success_plans": [list(x[2]) for x in sorted(succ, key=lambda x: x[2])],
            "best_plan": list(best[2]) if best else None, "best_team_time": best[0] if best else None,
            "best_clean": bool(best and best[3] == 0)}


def plan_search(t, plans, max_succ, min_succ):
    per = {}
    for r in SEARCH_ROTATIONS:
        per[f"r{r}"] = plan_search_rot(rotate_template(t, r), plans, max_succ)
        v = per[f"r{r}"]
        if v["early_stop"] or v["n_success"] < min_succ or not v["best_clean"]:
            break   # rejected already: skip the other parity
    ok = len(per) == len(SEARCH_ROTATIONS)
    return {"per_rotation": per,
            "n_success": min(v["n_success"] for v in per.values()),
            "n_success_max": max(v["n_success"] for v in per.values()),
            "best_clean": ok and all(v["best_clean"] for v in per.values()),
            "complete": ok}


def rotation_record(rec, rotation):
    return rec["per_rotation"][f"r{rotation % 2}"]


def _screen_job(args):
    i, t = args
    return i, screen(t)


def _plan_job(args):
    i, t, plans, max_succ, min_succ = args
    return i, plan_search(t, plans, max_succ, min_succ)


def _json_template(t):
    return {"agents": [[list(l), d, o] for l, d, o in t["agents"]],
            "static": [[list(l), d, o] for l, d, o in t["static"]]}


def _from_json(t):
    return {"agents": [(tuple(l), d, o) for l, d, o in t["agents"]],
            "static": [(tuple(l), d, o) for l, d, o in t["static"]]}


def build(a):
    n_ctrl, n_bg, _, _ = SPECS[a.layout]
    plans = plan_subset(n_ctrl, a.n_plans)
    max_succ = int(a.max_success_frac * len(plans))
    rng = random.Random(a.seed)
    cands, seen, taken = [], set(), set()
    if a.exclude_layout:
        from src.experiment.scenario_registry import list_configs
        taken = {c.turn_combo for c in list_configs(a.exclude_layout)}
    while len(cands) < a.n_candidates:
        t = sample_candidate(rng, n_ctrl, n_bg)
        if "".join(sorted(turns_of(t))) in taken:
            continue
        k = canonical_key(t)
        if k in seen:
            continue
        seen.add(k)
        cands.append(t)
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a.layout, a.hard_screen)) as pool:
        scr = dict(pool.map(_screen_job, list(enumerate(cands)), chunksize=4))
    passed = [i for i in range(len(cands)) if scr[i].get("yield_fail")]
    print(f"[screen] {len(cands)} candidates in {time.time() - t0:.0f}s; "
          f"bg placed {sum(s['static_placed'] == n_bg for s in scr.values())}, +go&yield fail {len(passed)}, "
          f"+cc_conflict {sum(scr[i]['cc_conflict'] for i in passed)}", flush=True)

    by_combo = defaultdict(list)
    for i in passed:
        by_combo["".join(sorted(turns_of(cands[i])))].append(i)
    # Combo-balanced search order (cc_conflict first), round-robin so a wall-clock
    # budget still covers many combos.
    lists = {c: sorted(v, key=lambda i: (not scr[i]["cc_conflict"], i))[: a.per_combo_search]
             for c, v in sorted(by_combo.items())}
    order, depth = [], 0
    while any(len(v) > depth for v in lists.values()):
        order += [v[depth] for c, v in sorted(lists.items()) if len(v) > depth]
        depth += 1
    order = order[: a.max_search]
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a.layout, a.hard_screen)) as pool:
        ps = dict(pool.map(_plan_job, [(i, cands[i], plans, max_succ, a.min_success) for i in order], chunksize=1))
    print(f"[plans] {len(order)} candidates x {len(plans)} plans in {time.time() - t0:.0f}s", flush=True)

    ok = [i for i in order if ps[i]["complete"] and a.min_success <= ps[i]["n_success"]
          and ps[i]["n_success_max"] <= max_succ and ps[i]["best_clean"]]
    combos = defaultdict(list)
    for i in ok:
        combos["".join(sorted(turns_of(cands[i])))].append(i)
    for c in combos:
        combos[c].sort(key=lambda i: (not scr[i]["cc_conflict"],
                                      abs((ps[i]["n_success"] + ps[i]["n_success_max"]) / 2 / len(plans) - 0.2), i))
    chosen, depth = [], 0
    while len(chosen) < a.n_templates and any(len(v) > depth for v in combos.values()):
        for c in sorted(combos):
            if len(combos[c]) > depth and len(chosen) < a.n_templates:
                chosen.append(combos[c][depth])
        depth += 1
    chosen.sort(key=lambda i: ("".join(sorted(turns_of(cands[i]))), i))
    records = []
    for b, i in enumerate(chosen):
        t = cands[i]
        records.append({"base_idx": b, "candidate": i, "turns": turns_of(t),
                        "turn_combo": "".join(sorted(turns_of(t))), "template": _json_template(t),
                        **scr[i], **ps[i]})
    stats = {"n_candidates": len(cands), "n_screen_pass": len(passed),
             "n_cc_conflict": int(sum(scr[i]["cc_conflict"] for i in passed)),
             "n_plan_searched": len(order), "n_eligible": len(ok), "n_selected": len(records),
             "eligible_by_combo": {c: len(v) for c, v in sorted(combos.items())}}
    out = {"layout": a.layout, "seed": a.seed, "hard_screen": bool(a.hard_screen),
           "argv": sys.argv[1:], "k_grid": list(K_GRID), "plan_seed": PLAN_SEED,
           "n_plans": len(plans), "plans": [list(p) for p in plans],
           "filters": {"min_success": a.min_success, "max_success": max_succ, "require_best_clean": True},
           "stats": stats, "templates": records}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(stats))
    if a.write_scenarios:
        write_scenarios(a.layout, records, len(plans))


def pool_literal(layout, records, n_plans) -> str:
    lines = []
    for r in records:
        t = _from_json(r["template"])
        lines.append(f"    # {layout}:{r['base_idx']:02d}  {r['turns']} ({r['turn_combo']})  cc_conflict={r['cc_conflict']}  "
                     "delay plans solving it (r0/r1): " + " / ".join(
                         f"{v['n_success']}/{n_plans} best {tuple(v['best_plan'])} T={v['best_team_time']}"
                         for v in r["per_rotation"].values()))
        lines.append("    {")
        lines.append("        \"agents\": [" + ", ".join(repr(x) for x in t["agents"]) + "],")
        lines.append("        \"static\": [" + ", ".join(repr(x) for x in t["static"]) + "],")
        lines.append("    },")
    return "\n".join(lines)


def write_scenarios(layout, records, n_plans) -> None:
    path = os.path.join(_REPO, "src", "experiment", "scenarios.py")
    src = open(path).read()
    head = SPECS[layout][3] + " = [\n"
    i = src.index(head) + len(head)
    j = src.index("\n]", i - 1)
    body = pool_literal(layout, records, n_plans)
    src = src[:i] + body + src[j:] if body else src[:i] + src[j + 1:]
    with open(path, "w") as f:
        f.write(src)
    print(f"[write] {len(records)} templates -> {path}")


def _verify_job(args):
    sid, rec = args
    from src.experiment.scenario_registry import by_id
    n_ctrl, n_bg, _, _ = spec()
    c = by_id(_LAYOUT)[sid]
    rr = rotation_record(rec, c.rotation)
    problems, slower = [], []
    for rep in range(5):
        kw = dict(scenario_index=c.scenario_index, seed=c.env_seed(rep))
        go = simulate(plan_policy(tuple([0] * n_ctrl)), **kw)
        yl = simulate(lambda g, cc, a: [0] * n_ctrl, **kw)
        best = simulate(plan_policy(tuple(rr["best_plan"])), **kw)
        if go["scenario_index"] != c.scenario_index:
            problems.append("index")
        if go["static_placed"] != n_bg:
            problems.append("bg not placed")
        if go["success"]:
            problems.append(f"always-go succeeds rep {rep}")
        if yl["success"]:
            problems.append(f"always-yield succeeds rep {rep}")
        if best["success"] and best["team_time"] != rr["best_team_time"]:      # solved, but not in the recorded time: a rounding
            slower.append(best["team_time"] - rr["best_team_time"])              # difference of the rotated copy; reported, no failure
        elif not best["success"]:
            problems.append(f"best plan rep {rep}: success={best['success']} T={best['team_time']}")
    return {"scenario_id": sid, "ok": not problems, "problems": problems, "steps_off": slower}


def verify(a):
    from src.experiment.scenario_registry import list_configs
    data = json.load(open(a.out))
    recs = {r["base_idx"]: r for r in data["templates"]}
    jobs = [(c.scenario_id, recs[c.base_idx]) for c in list_configs(a.layout)]
    with Pool(a.workers, initializer=_init, initargs=(a.layout, a.hard_screen)) as pool:
        res = pool.map(_verify_job, jobs, chunksize=1)
    bad = [r for r in res if not r["ok"]]
    for r in bad:
        print("[FAIL]", r)
    off = {r["scenario_id"]: r["steps_off"] for r in res if r["steps_off"]}
    if off:
        print("[verify] solved, but not in the recorded number of steps (difference per rep):", off)
    print(f"[verify] {len(res) - len(bad)}/{len(res)} configs pass (5 reps each)")
    data["verify"] = {"n_configs": len(res), "n_pass": len(res) - len(bad), "failures": bad, "steps_off": off}
    with open(a.out, "w") as f:
        json.dump(data, f, indent=1)
    return 0 if not bad else 1


def _ref_job(args):
    sid, rep, rec = args
    from src.experiment.scenario_registry import by_id
    n_ctrl = spec()[0]
    c = by_id(_LAYOUT)[sid]
    kw = dict(scenario_index=c.scenario_index, seed=c.env_seed(rep))
    rr = rotation_record(rec, c.rotation)
    return {"go": simulate(plan_policy(tuple([0] * n_ctrl)), **kw)["success"],
            "yield": simulate(lambda g, cc, a: [0] * n_ctrl, **kw)["success"],
            "best_plan": simulate(plan_policy(tuple(rr["best_plan"])), **kw)["success"]}


def reference(a):
    """SR of always-go / always-yield / per-config best open-loop plan on eval manifests."""
    import pandas as pd
    data = json.load(open(a.out))
    recs = {r["base_idx"]: r for r in data["templates"]}
    d = os.path.dirname(os.path.abspath(a.out))
    lines = [f"Reference policies on layout {a.layout} (scripts/build_conflict_pool_n.py --reference).",
             "SR = fraction of manifest episodes (config x rep, frozen env seeds) where every controlled car",
             f"arrives without a crash. best_plan = the config's best open-loop delay plan from the "
             f"{data['n_plans']}-plan search (an oracle per config, not a single policy).", ""]
    for name in ("eval_id", "eval_val", "eval_all"):
        m = pd.read_csv(os.path.join(d, name + ".csv"))
        jobs = [(r.scenario_id, int(r.rep), recs[int(r.base_idx)]) for r in m.itertuples(index=False)]
        with Pool(a.workers, initializer=_init, initargs=(a.layout, a.hard_screen)) as pool:
            res = pool.map(_ref_job, jobs, chunksize=2)
        sr = {k: sum(r[k] for r in res) / len(res) for k in ("go", "yield", "best_plan")}
        lines.append(f"{name:9s} n={len(res):4d}  always-go SR={sr['go']:.3f}  always-yield SR={sr['yield']:.3f}  "
                     f"best-plan SR={sr['best_plan']:.3f}")
    txt = "\n".join(lines) + "\n"
    open(os.path.join(d, "reference_policies.txt"), "w").write(txt)
    print(txt)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layout", required=True, choices=sorted(SPECS))
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--n-candidates", type=int, default=600)
    p.add_argument("--n-plans", type=int, default=300)
    p.add_argument("--per-combo-search", type=int, default=6)
    p.add_argument("--max-search", type=int, default=60, help="cap on plan-searched candidates (wall clock)")
    p.add_argument("--n-templates", type=int, default=20)
    p.add_argument("--min-success", type=int, default=3)
    p.add_argument("--max-success-frac", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", default=None)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--write-scenarios", action="store_true")
    p.add_argument("--hard-screen", action="store_true",
                   help="also reject templates solved by delaying a single car k in {1,2,3} steps (used for SC6)")
    p.add_argument("--from-json", action="store_true", help="only write --out's templates into scenarios.py")
    p.add_argument("--exclude-layout", default="", help="skip candidates whose turn combination this layout contains")
    p.add_argument("--reference", action="store_true", help="write reference_policies.txt (needs manifests)")
    a = p.parse_args()
    a.out = a.out or os.path.join(_REPO, "eval_manifests", a.layout, "pool_build.json")
    _init(a.layout, a.hard_screen)
    if a.from_json:
        d = json.load(open(a.out))
        write_scenarios(a.layout, d["templates"], d["n_plans"])
        return
    if a.reference:
        sys.exit(reference(a))
    sys.exit(verify(a) if a.verify else build(a))


if __name__ == "__main__":
    main()
