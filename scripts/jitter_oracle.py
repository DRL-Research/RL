"""Pre-run oracle for the stochastic-arrival layouts (SCR / SC4R / SCR_J10 / SCR_J20).

Mirrors scripts/hidden_oracle.py: runs every open-loop delay plan (car i yields for k_i steps,
then goes; k_i in --delays) through the production env code path (BaselineEnv + run_episode, the
base layout's env config + ``arrival_jitter`` from scenario_registry.ARRIVAL_JITTER), on E jittered
episodes per config (jitter_seed fixed per (layout, config, episode), so reruns are identical).

Reported (per config and pooled):
  global      fraction of (config, episode) pairs that SOME plan solves. Choosing that plan needs
              the episode's jitter of every car, i.e. global information.
  config_only per config, the best single plan's success fraction over its episodes (knows the
              config, nothing about this episode's jitter), averaged over configs.
  own_state   per config, a decentralised table delay[car][bin], bin = tertile of the car's OWN
              applied shift in [lo, hi] (what its own start state reveals), fitted by coordinate
              ascent from the best config-only plan (max 5 sweeps). This is a LOWER BOUND on the
              decentralised (own-state) optimum (coarse bins, open-loop, local search), so
              global - own_state is an UPPER estimate of the information gap.

  python scripts/jitter_oracle.py --layout SCR --episodes 20 --rotations 0 --procs 6 \\
      --out-dir docs/reports/2026-12-01/p0
  python scripts/jitter_oracle.py --layout SC4R --delays 0,4,9,16 ...   # 4^4 = 256 plans
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
import time
import warnings
import zlib
from multiprocessing import Pool

import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

K_GRID = (0, 2, 4, 6, 9, 12, 16, 20)
# jitter layout -> base layout whose env config / configs it reuses
BASE = {"SCR": "SC", "SC4R": "SC4", "SCR_J10": "SC", "SCR_J20": "SC"}
N_BINS = 3
MAX_SWEEPS = 5

_E = None
_ARGS = None


def episode_seed(layout: str, scenario_index: int, e: int) -> int:
    """Deterministic jitter seed per (layout, config, episode); disjoint from manifest env_seeds
    (those are crc*10 + rep < 1e8; these are >= 1e9)."""
    return 1_000_000_000 + (zlib.crc32(f"oracle|{layout}|{scenario_index}".encode()) % 10_000_000) * 100 + int(e)


def _init(args):
    global _ARGS
    _ARGS = args


def env():
    global _E
    if _E is None:
        warnings.filterwarnings("ignore")
        from src.baseline.common import BaselineEnv, env_config_for_layout
        from src.experiment.scenario_registry import ARRIVAL_JITTER, scenario_set_for_layout
        cfg = env_config_for_layout(BASE[_ARGS.layout])          # = SC / SC4 env ...
        cfg["arrival_jitter"] = {"lo": _ARGS.lo, "hi": _ARGS.hi}   # ... + this layout's (or --lo/--hi) jitter
        _E = BaselineEnv(cfg)
        _E.inner.config["scenario_set"] = scenario_set_for_layout(_ARGS.layout)
    return _E


def run(idx: int, seed: int, plan) -> tuple[int, list]:
    """Arrival step of the whole team under ``plan`` (-1 = not solved) and the applied shifts."""
    from src.baseline.common import run_episode
    e = env()
    c = e.inner.config
    c["force_scenario_index"] = int(idx)
    c["jitter_seed"] = int(seed)
    random.seed(0)
    np.random.seed(0)
    t = [0]

    def act(gs, ct, a):
        t[0] += 1
        return [0 if t[0] <= k else 1 for k in plan]

    _, _, steps, crashed, _, _, info = run_episode(e, act)
    ok = info["arrived"] == len(plan) and not crashed
    return (int(steps) if ok else -1), list(e.inner.last_jitter)


def job(idx: int):
    a = _ARGS
    n = a.n_ctrl
    plans = list(itertools.product(a.delays, repeat=n))
    steps = np.full((a.episodes, len(plans)), -1, dtype=np.int32)
    shifts = []
    t0 = time.time()
    for ep in range(a.episodes):
        seed = episode_seed(a.layout, idx, ep)
        for p, plan in enumerate(plans):
            steps[ep, p], j = run(idx, seed, plan)
        shifts.append(j)
    return idx, steps, shifts, time.time() - t0


def tertile_bin(d: float, lo: float, hi: float) -> int:
    return int(min(N_BINS - 1, max(0, np.floor((d - lo) / (hi - lo) * N_BINS))))


def analyse(steps: np.ndarray, shifts: list, delays, n: int, lo: float, hi: float, deadline: int = 0,
            cv: bool = False) -> dict:
    """global / config-only / own-state success for one config (steps: episodes x plans).

    deadline T > 0: success = all cars arrived without a crash within T steps (an efficiency
    requirement; T = 0 keeps the env's own time limit). cv: config-only and own-state are fitted on
    half of the episodes and scored on the other half (both ways, averaged), removing the in-sample
    optimism of the fitted tables."""
    if cv:
        E = len(steps)
        a_, b_ = np.arange(0, E, 2), np.arange(1, E, 2)
        outs = [_fit_score(steps, shifts, delays, n, lo, hi, deadline, f, t) for f, t in ((a_, b_), (b_, a_))]
        ok = (steps >= 0) & ((steps <= deadline) if deadline else True)
        return {"global": float(ok.any(axis=1).mean()),
                "config_only": float(np.mean([o["config_only"] for o in outs])),
                "own_state": float(np.mean([o["own_state"] for o in outs])),
                "best_plan": outs[0]["best_plan"], "own_state_table": outs[0]["own_state_table"],
                "sweeps": max(o["sweeps"] for o in outs)}
    idx = np.arange(len(steps))
    r = _fit_score(steps, shifts, delays, n, lo, hi, deadline, idx, idx)
    ok = (steps >= 0) & ((steps <= deadline) if deadline else True)
    r["global"] = float(ok.any(axis=1).mean())
    return r


def _fit_score(steps, shifts, delays, n, lo, hi, deadline, fit_idx, score_idx) -> dict:
    """Fit the config-only plan and the own-state table on fit_idx episodes, score on score_idx."""
    ok_all = (steps >= 0) & ((steps <= deadline) if deadline else True)
    bins_all = np.array([[tertile_bin(d, lo, hi) for d in s[:n]] for s in shifts])
    res = {}
    fit_ok, sc_ok = ok_all[fit_idx], ok_all[score_idx]
    fit_bins, sc_bins = bins_all[fit_idx], bins_all[score_idx]
    r = _analyse_in(fit_ok, fit_bins, delays, n)
    plans = list(itertools.product(delays, repeat=n))
    pidx = {p: i for i, p in enumerate(plans)}
    tab = r["own_state_table"]
    res["config_only"] = float(sc_ok[:, pidx[tuple(r["best_plan"])]].mean())
    res["own_state"] = float(np.mean([sc_ok[e, pidx[tuple(tab[i][sc_bins[e, i]] for i in range(n))]]
                                      for e in range(len(sc_ok))]))
    res.update({k: r[k] for k in ("best_plan", "own_state_table", "sweeps")})
    return res


def _analyse_in(ok: np.ndarray, bins: np.ndarray, delays, n: int) -> dict:
    """In-sample fit on (episodes x plans) success matrix ok and own-shift bins."""
    plans = list(itertools.product(delays, repeat=n))
    pidx = {p: i for i, p in enumerate(plans)}
    plans = list(itertools.product(delays, repeat=n))
    pidx = {p: i for i, p in enumerate(plans)}
    glob = float(ok.any(axis=1).mean())
    per_plan = ok.mean(axis=0)
    best = int(per_plan.argmax())
    cfg_only = float(per_plan[best])
    table = [[plans[best][i]] * N_BINS for i in range(n)]

    def score(tab):
        return float(np.mean([ok[e, pidx[tuple(tab[i][bins[e, i]] for i in range(n))]] for e in range(len(ok))]))

    cur, sweeps = score(table), 0
    for sweeps in range(1, MAX_SWEEPS + 1):
        changed = False
        for i in range(n):
            for b in range(N_BINS):
                if not (bins[:, i] == b).any():
                    continue
                for k in delays:
                    if k == table[i][b]:
                        continue
                    trial = [row[:] for row in table]
                    trial[i][b] = k
                    s = score(trial)
                    if s > cur + 1e-12:
                        table, cur, changed = trial, s, True
        if not changed:
            break
    return {"global": glob, "config_only": cfg_only, "own_state": cur, "best_plan": list(plans[best]),
            "own_state_table": table, "sweeps": sweeps}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layout", default="SCR", choices=sorted(BASE))
    p.add_argument("--episodes", type=int, default=20, help="jittered episodes per config")
    p.add_argument("--rotations", default="0", help="comma list of rotations to include")
    p.add_argument("--configs", type=int, default=0, help="only the first N configs (timing)")
    p.add_argument("--delays", default=",".join(map(str, K_GRID)),
                   help="per-car delay set (steps); use fewer values for 4 cars")
    p.add_argument("--procs", type=int, default=6)
    p.add_argument("--out-dir", default="docs/reports/2026-12-01/p0")
    p.add_argument("--tag", default="", help="suffix for the output file names")
    p.add_argument("--lo", type=float, default=None, help="override the layout's jitter lower bound (m)")
    p.add_argument("--hi", type=float, default=None, help="override the layout's jitter upper bound (m)")
    p.add_argument("--deadlines", default="0", help="comma list of deadlines T (0 = env limit) to analyse")
    p.add_argument("--cv", action="store_true", help="fit config-only / own-state on half the episodes, score on the rest")
    a = p.parse_args(argv)
    from src.experiment.scenario_registry import ARRIVAL_JITTER, LAYOUT_CARS, layout_env_vars, list_configs
    os.environ.update(layout_env_vars(a.layout))   # before any src.baseline.common import (workers too)
    a.delays = tuple(int(x) for x in a.delays.split(","))
    a.n_ctrl = LAYOUT_CARS[a.layout][0]
    rots = {int(x) for x in a.rotations.split(",")}
    cfgs = [c for c in list_configs(a.layout) if c.rotation in rots]
    if a.configs:
        cfgs = cfgs[: a.configs]
    lo = a.lo if a.lo is not None else ARRIVAL_JITTER[a.layout]["lo"]
    hi = a.hi if a.hi is not None else ARRIVAL_JITTER[a.layout]["hi"]
    a.lo, a.hi = lo, hi
    deadlines = [int(x) for x in a.deadlines.split(",")]
    by_idx = {c.scenario_index: c for c in cfgs}
    n_plans = len(a.delays) ** a.n_ctrl
    print(f"{a.layout}: {len(cfgs)} configs x {a.episodes} episodes x {n_plans} plans, {a.procs} procs", flush=True)
    t0 = time.time()
    rows, per_cfg_s, raw = [], [], {}
    with Pool(a.procs, initializer=_init, initargs=(a,)) as pool:
        for idx, steps, shifts, dt in pool.imap_unordered(job, sorted(by_idx)):
            c = by_idx[idx]
            per_cfg_s.append(dt)
            raw[idx] = (steps, shifts)
            for T in deadlines:
                r = analyse(steps, shifts, a.delays, a.n_ctrl, lo, hi, T, a.cv)
                rows.append({"layout": a.layout, "deadline": T, "scenario_id": c.scenario_id, "scenario_index": idx,
                             "turn_combo": c.turn_combo, "episodes": a.episodes, "n_plans": n_plans,
                             "global": r["global"], "config_only": r["config_only"], "own_state": r["own_state"],
                             "best_plan": json.dumps(r["best_plan"]),
                             "own_state_table": json.dumps(r["own_state_table"]),
                             "sweeps": r["sweeps"], "seconds": round(dt, 1),
                             "shifts": json.dumps([[round(x, 2) for x in s] for s in shifts])})
            print(f"  {len(raw)}/{len(cfgs)} {c.scenario_id} ({dt:.0f}s): " + "; ".join(
                f"T={rw['deadline']} g {rw['global']:.2f} c {rw['config_only']:.2f} o {rw['own_state']:.2f}"
                for rw in rows if rw["scenario_index"] == idx), flush=True)
    import pandas as pd
    df_all = pd.DataFrame(rows).sort_values(["deadline", "scenario_index"])
    os.makedirs(a.out_dir, exist_ok=True)
    stem = os.path.join(a.out_dir, f"jitter_oracle_{a.layout}{a.tag}")
    df_all.to_csv(stem + ".csv", index=False)
    ks = sorted(raw)
    np.savez_compressed(stem + "_raw.npz", scenario_index=np.array(ks),
                        steps=np.stack([raw[k][0] for k in ks]),
                        shifts=np.array([raw[k][1] for k in ks], dtype=float), delays=np.array(a.delays))
    per_deadline = {}
    for T, df in df_all.groupby("deadline"):
        per_deadline[str(T)] = {"global_oracle": float(df["global"].mean()),
                                "config_only_bound": float(df["config_only"].mean()),
                                "own_state_estimate": float(df["own_state"].mean()),
                                "info_gap_estimate": float(df["global"].mean() - df["own_state"].mean())}
    df = df_all[df_all.deadline == deadlines[0]]
    summary = {
        "deadlines": deadlines, "cv": bool(a.cv), "per_deadline": per_deadline,
        "layout": a.layout, "jitter": {"lo": lo, "hi": hi}, "n_configs": len(df), "rotations": sorted(rots),
        "episodes_per_config": a.episodes, "delays": list(a.delays), "n_plans": n_plans,
        "global_oracle": float(df["global"].mean()),
        "config_only_bound": float(df["config_only"].mean()),
        "own_state_estimate": float(df["own_state"].mean()),
        "info_gap_upper_estimate": float(df["global"].mean() - df["own_state"].mean()),
        "global_minus_config_only": float(df["global"].mean() - df["config_only"].mean()),
        "note": ("own_state_estimate is a LOWER bound on the decentralised (own-state) optimum (tertile bins "
                 "of each car's own shift, open-loop delays, coordinate ascent), so global_oracle - "
                 "own_state_estimate is an UPPER estimate of the information gap. global_oracle needs every "
                 "car's jitter; config_only_bound knows only the config."),
        "wallclock_s": round(time.time() - t0, 1), "procs": a.procs,
        "mean_config_cpu_s": float(np.mean(per_cfg_s)) if per_cfg_s else None,
        "seed_rule": "jitter_seed = 1e9 + (crc32('oracle|<layout>|<scenario_index>') % 1e7) * 100 + episode",
    }
    with open(stem + ".json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "note"}))
    print("NOTE:", summary["note"])
    return summary


if __name__ == "__main__":
    main()
