"""
Build the conflict-requiring 3-car pool "SC" (scenario_set "3_cars_conflict").

Why: on layout S a constant always-go policy solves all 72 configs, so S does not
need coordination. SC keeps everything about S (env, dynamics, binary go/yield
action at 1 Hz, reward, 50-step cap, 3 controlled + 2 constant-speed background
cars, 4 rotations per template) and only changes the templates.

Procedure (deterministic, --seed):
  1. Sample candidate templates: 3 controlled cars on random approaches (shared
     approaches allowed, same-lane spacing >= 15 m) with random left/straight/right
     destinations and offsets on a 5 m grid in [-40, 0]; 2 background cars on random
     approaches with offsets on a 10 m grid in [-60, -10]. Background cars are
     highway-env kinematic ``Vehicle``s: they drive straight through at constant
     speed (their route is never used), so their destination is set to the
     straight-through exit. Candidates equal up to rotation / car permutation are
     deduplicated.
  2. Cheap screen on rotations 0 AND 1 (the dynamics are not exactly symmetric
     under a 90-degree rotation - vertical vs horizontal approaches give different
     outcomes near collision boundaries - while rotations 2 / 3 reproduce 0 / 1;
     --verify checks this on every config):
       - both background cars are placed (env 10 m spawn filter),
       - always-go FAILS (a controlled car crashes),
       - always-yield FAILS,
       - cc_conflict (recorded, preferred): always-go with both background cars
         moved 1 km up-stream (never reach the box in 50 s) still crashes two
         CONTROLLED cars, i.e. the controlled cars genuinely conflict.
  3. Open-loop delay plans on rotations 0 and 1: vehicle i yields (action 0) for
     k_i steps then goes (action 1), k_i in {0,1,2,3,4,6}: 216 plans. Record per
     rotation parity the successful plans (difficulty) and the best plan (min team
     travel time = step of the last arrival; ties -> smallest total delay).
  4. Selection (per rotation parity, i.e. per config): 3 <= n_success_plans <=
     0.5*216 (solvable, not a single exotic plan, still hard) and best plan clean
     (no vehicle at all crashes); cc_conflict first, then success fraction closest
     to 20 %; round-robin over turn combos.
  5. --verify: every rotation of every selected template, on the registered env
     path the eval job uses (force_scenario_index, scenario_set 3_cars_conflict)
     with the manifest's paired env seeds (ScenarioConfig.env_seed(rep), rep 0..4):
     always-go fails, always-yield fails, the parity's best plan succeeds with the
     recorded team time, and (rep 0) the set of successful plans equals the search.

Usage:
  python scripts/build_conflict_pool.py --seed 20261128 --n-candidates 3000 --per-combo-search 8 \\
      --write-scenarios --out eval_manifests/SC/pool_build.json   # steps 1-4 (~45 min, 6 workers)
  python scripts/build_conflict_pool.py --verify --out eval_manifests/SC/pool_build.json   # step 5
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
PLANS = list(itertools.product(K_GRID, repeat=3))
CTRL_OFFSETS = list(range(-40, 1, 5))
BG_OFFSETS = list(range(-60, -9, 10))
MIN_SAME_LANE_GAP = 15
TURN_DIFF = {"L": 3, "S": 2, "R": 1}          # dest arm = (origin + diff) % 4 (scenario_registry.turn_label)
FAR_BG = [(("o0", "ir0", 0), "o2", -1000), (("o2", "ir2", 0), "o0", -1100)]

# ── simulation ───────────────────────────────────────────────────────────────

_ENV = None


def _env():
    global _ENV
    if _ENV is None:
        import warnings
        warnings.filterwarnings("ignore")
        from src.baseline.common import BaselineEnv
        from src.experiment import scenarios_config as sc
        _ENV = BaselineEnv(sc.make_env_config_exp5())
    return _ENV


def plan_policy(plan):
    """Open-loop: vehicle i plays 0 (yield) for plan[i] steps, then 1 (go)."""
    t = [0]

    def act(gs, ctrl, active):
        t[0] += 1
        return [0 if t[0] <= k else 1 for k in plan]
    return act


def simulate(act_fn, *, scenario=None, scenario_index=None, scenario_set="3_cars", seed=0):
    """One episode; returns outcome dict. ``scenario`` = template dict (custom path)
    or ``scenario_index`` (registered path, as eval_job uses)."""
    from src.baseline.common import run_episode
    env = _env()
    inner = env.inner
    cfg = inner.config
    cfg["scenario_set"] = scenario_set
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
    arrival = [None, None, None]

    def probe(inn, step, z, acts, info):
        for i, v in enumerate(inn.controlled_vehicles[:3]):
            if arrival[i] is None and getattr(v, "is_arrived", False):
                arrival[i] = step
    _, _, steps, crashed, _, _, info = run_episode(env, act_fn, on_step=probe)
    ctrl = inner.controlled_vehicles
    n_cc = sum(bool(getattr(v, "crashed", False)) for v in ctrl)
    n_bg_crash = sum(bool(getattr(v, "crashed", False)) for v in inner.road.vehicles if v not in ctrl)
    success = info["arrived"] == 3 and not crashed
    return {"success": bool(success), "crashed": bool(crashed), "steps": int(steps),
            "cc": n_cc >= 2, "n_bg_crash": int(n_bg_crash), "static_placed": int(info["static_placed"]),
            "arrival": arrival, "team_time": max(a for a in arrival) if success else None,
            "scenario_index": info["scenario_index"]}


def rotate_template(t, r):
    from highwayenv.intersection_class import rotate_scenario_clockwise
    if r == 0:
        return t
    return {"agents": rotate_scenario_clockwise(t["agents"], r), "static": rotate_scenario_clockwise(t["static"], r)}


# ── candidates ───────────────────────────────────────────────────────────────

def _entry(arm, turn, off):
    return (("o%d" % arm, "ir%d" % arm, 0), "o%d" % ((arm + TURN_DIFF[turn]) % 4), int(off))


def sample_candidate(rng):
    while True:
        agents = [_entry(rng.randrange(4), rng.choice("LSR"), rng.choice(CTRL_OFFSETS)) for _ in range(3)]
        statics = [_entry(rng.randrange(4), "S", rng.choice(BG_OFFSETS)) for _ in range(2)]
        ok = True
        allv = agents + statics
        for a, b in itertools.combinations(allv, 2):
            if a[0] == b[0] and abs(a[2] - b[2]) < MIN_SAME_LANE_GAP:
                ok = False
        if ok:
            return {"agents": agents, "static": statics}


def canonical_key(t):
    keys = []
    for r in range(4):
        rt = rotate_template(t, r)
        keys.append((tuple(sorted(map(repr, rt["agents"]))), tuple(sorted(map(repr, rt["static"])))))
    return min(keys)


def turns_of(t):
    from src.experiment.scenario_registry import TURN_CODE, turn_label
    return "".join(TURN_CODE[turn_label(lane, dest)] for lane, dest, _ in t["agents"])


SEARCH_ROTATIONS = (0, 1)   # rotations 2 / 3 reproduce 0 / 1 exactly (checked by --verify);
                           # 0 vs 1 do differ (vertical vs horizontal approaches).


def screen(t):
    out = {"go_fail": False, "yield_fail": False}
    for r in SEARCH_ROTATIONS:
        rt = rotate_template(t, r)
        go = simulate(plan_policy((0, 0, 0)), scenario=rt)
        out.update(static_placed=min(out.get("static_placed", 2), go["static_placed"]))
        if go["static_placed"] != 2 or not go["crashed"]:
            out["go_fail"] = False
            return out
        yl = simulate(lambda g, c, a: [0, 0, 0], scenario=rt)
        if yl["success"]:
            out["yield_fail"] = False
            return out
        nobg = simulate(plan_policy((0, 0, 0)), scenario={"agents": rt["agents"], "static": FAR_BG})
        out["cc_conflict"] = out.get("cc_conflict", True) and bool(nobg["cc"])
    out.update(go_fail=True, yield_fail=True)
    return out


def plan_search_rot(t):
    res = []
    for p in PLANS:
        o = simulate(plan_policy(p), scenario=t)
        res.append((p, o["success"], o["team_time"], o["n_bg_crash"]))
    succ = [(tt, sum(p), p, nb) for p, s, tt, nb in res if s]
    best = min(succ) if succ else None
    return {"n_success": len(succ), "success_plans": [list(x[2]) for x in sorted(succ, key=lambda x: x[2])],
            "best_plan": list(best[2]) if best else None, "best_team_time": best[0] if best else None,
            "best_clean": bool(best and best[3] == 0)}


def plan_search(t):
    """Per rotation parity ("r0" covers rotations 0 & 2, "r1" covers 1 & 3) + aggregates."""
    per = {f"r{r}": plan_search_rot(rotate_template(t, r)) for r in SEARCH_ROTATIONS}
    return {"per_rotation": per,
            "n_success": min(v["n_success"] for v in per.values()),
            "n_success_max": max(v["n_success"] for v in per.values()),
            "best_clean": all(v["best_clean"] for v in per.values())}


def rotation_record(rec, rotation):
    return rec["per_rotation"][f"r{rotation % 2}"]


def _screen_job(args):
    i, t = args
    return i, screen(t)


def _plan_job(args):
    i, t = args
    return i, plan_search(t)


def _json_template(t):
    return {"agents": [[list(l), d, o] for l, d, o in t["agents"]], "static": [[list(l), d, o] for l, d, o in t["static"]]}


def _from_json(t):
    return {"agents": [(tuple(l), d, o) for l, d, o in t["agents"]], "static": [(tuple(l), d, o) for l, d, o in t["static"]]}


def build(a):
    rng = random.Random(a.seed)
    cands, seen = [], set()
    while len(cands) < a.n_candidates:
        t = sample_candidate(rng)
        k = canonical_key(t)
        if k in seen:
            continue
        seen.add(k)
        cands.append(t)
    t0 = time.time()
    with Pool(a.workers) as pool:
        scr = dict(pool.map(_screen_job, list(enumerate(cands)), chunksize=8))
    passed = [i for i in range(len(cands)) if scr[i].get("yield_fail")]
    print(f"[screen] {len(cands)} candidates in {time.time() - t0:.0f}s; "
          f"bg placed {sum(s['static_placed'] == 2 for s in scr.values())}, "
          f"go fails {sum(s['static_placed'] == 2 and s['go_fail'] for s in scr.values())}, "
          f"+yield fails {len(passed)}, +cc_conflict {sum(scr[i]['cc_conflict'] for i in passed)}", flush=True)

    # Plan search on a combo-balanced subset of the screened candidates (cc_conflict first).
    by_combo = defaultdict(list)
    for i in passed:
        by_combo["".join(sorted(turns_of(cands[i])))].append(i)
    order = []
    for combo in sorted(by_combo):
        lst = sorted(by_combo[combo], key=lambda i: (not scr[i]["cc_conflict"], i))
        order += lst[: a.per_combo_search]
    t0 = time.time()
    with Pool(a.workers) as pool:
        ps = dict(pool.map(_plan_job, [(i, cands[i]) for i in order], chunksize=1))
    print(f"[plans] {len(order)} candidates in {time.time() - t0:.0f}s", flush=True)

    max_succ = int(a.max_success_frac * len(PLANS))
    ok = [i for i in order if a.min_success <= ps[i]["n_success"] and ps[i]["n_success_max"] <= max_succ
          and ps[i]["best_clean"]]
    combos = defaultdict(list)
    for i in ok:
        combos["".join(sorted(turns_of(cands[i])))].append(i)
    for c in combos:  # cc_conflict first, then moderate difficulty (closest to 20 % success), then index
        combos[c].sort(key=lambda i: (not scr[i]["cc_conflict"], abs((ps[i]["n_success"] + ps[i]["n_success_max"]) / 2 / len(PLANS) - 0.2), i))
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
             "n_plan_searched": len(order), "n_eligible": len(ok),
             "eligible_by_combo": {c: len(v) for c, v in sorted(combos.items())}}
    out = {"seed": a.seed, "k_grid": list(K_GRID), "n_plans": len(PLANS),
           "filters": {"min_success": a.min_success, "max_success": max_succ, "require_best_clean": True},
           "stats": stats, "templates": records}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(stats))
    print(pool_literal(records))
    if a.write_scenarios:
        write_scenarios(records)


def pool_literal(records) -> str:
    lines = []
    for r in records:
        t = _from_json(r["template"])
        lines.append(f"    # SC:{r['base_idx']:02d}  {r['turns']} ({r['turn_combo']})  cc_conflict={r['cc_conflict']}  "
                     "delay plans solving it (r0/r1): " + " / ".join(
                         f"{v['n_success']}/{len(PLANS)} best {tuple(v['best_plan'])} T={v['best_team_time']}"
                         for v in r["per_rotation"].values()))
        lines.append("    {")
        lines.append("        \"agents\": [" + ", ".join(repr(x) for x in t["agents"]) + "],")
        lines.append("        \"static\": [" + ", ".join(repr(x) for x in t["static"]) + "],")
        lines.append("    },")
    return "\n".join(lines)


def write_scenarios(records) -> None:
    """Replace the body of ``conflict_scenarios_3_cars`` in src/experiment/scenarios.py."""
    path = os.path.join(_REPO, "src", "experiment", "scenarios.py")
    src = open(path).read()
    head = "conflict_scenarios_3_cars = [\n"
    i = src.index(head) + len(head)
    j = src.index("\n]", i - 1)
    src = src[:i] + pool_literal(records) + src[j:]
    with open(path, "w") as f:
        f.write(src)
    print(f"[write] {len(records)} templates -> {path}")


# ── verification on the registered pool ──────────────────────────────────────

def _verify_job(args):
    cfg_row, rec = args
    from src.experiment.scenario_registry import by_id
    c = by_id("SC")[cfg_row]
    out = {"scenario_id": c.scenario_id, "ok": True, "problems": []}
    rr = rotation_record(rec, c.rotation)
    succ_set = {tuple(p) for p in rr["success_plans"]}
    for rep in range(5):
        seed = c.env_seed(rep)
        kw = dict(scenario_index=c.scenario_index, scenario_set="3_cars_conflict", seed=seed)
        go = simulate(plan_policy((0, 0, 0)), **kw)
        yl = simulate(lambda g, cc, a: [0, 0, 0], **kw)
        best = simulate(plan_policy(tuple(rr["best_plan"])), **kw)
        if go["scenario_index"] != c.scenario_index:
            out["problems"].append("index")
        if go["static_placed"] != 2:
            out["problems"].append("bg not placed")
        if go["success"]:
            out["problems"].append(f"always-go succeeds rep {rep}")
        if yl["success"]:
            out["problems"].append(f"always-yield succeeds rep {rep}")
        if not best["success"] or best["team_time"] != rr["best_team_time"]:
            out["problems"].append(f"best plan {best} rep {rep}")
        if rep == 0:
            got = {p for p in PLANS if simulate(plan_policy(p), **kw)["success"]}
            if got != succ_set:
                out["problems"].append(f"plan set differs from search: {len(got)} vs {len(succ_set)}")
    out["ok"] = not out["problems"]
    return out


def verify(a):
    from src.experiment.scenario_registry import list_configs
    data = json.load(open(a.out))
    recs = {r["base_idx"]: r for r in data["templates"]}
    jobs = [(c.scenario_id, recs[c.base_idx]) for c in list_configs("SC")]
    with Pool(a.workers) as pool:
        res = pool.map(_verify_job, jobs, chunksize=1)
    bad = [r for r in res if not r["ok"]]
    for r in bad:
        print("[FAIL]", r)
    print(f"[verify] {len(res) - len(bad)}/{len(res)} configs pass (5 reps each)")
    data["verify"] = {"n_configs": len(res), "n_pass": len(res) - len(bad), "failures": bad}
    with open(a.out, "w") as f:
        json.dump(data, f, indent=1)
    return 0 if not bad else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=20261128)
    p.add_argument("--n-candidates", type=int, default=4000)
    p.add_argument("--per-combo-search", type=int, default=16, help="plan-search at most N screened per combo")
    p.add_argument("--n-templates", type=int, default=18)
    p.add_argument("--min-success", type=int, default=3)
    p.add_argument("--max-success-frac", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", default=os.path.join(_REPO, "eval_manifests", "SC", "pool_build.json"))
    p.add_argument("--verify", action="store_true")
    p.add_argument("--write-scenarios", action="store_true",
                   help="also write the selected templates into src/experiment/scenarios.py")
    p.add_argument("--from-json", action="store_true",
                   help="skip the search: re-select nothing, just write --out's templates into scenarios.py")
    a = p.parse_args()
    if a.from_json:
        write_scenarios(json.load(open(a.out))["templates"])
        return
    sys.exit(verify(a) if a.verify else build(a))


if __name__ == "__main__":
    main()
