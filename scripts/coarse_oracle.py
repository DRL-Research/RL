"""Exact pre-run oracle for coarse hidden arrivals (discrete `arrival_jitter` mode).

Every affected car starts at one of a few discrete along-lane shifts (e.g. {-40, +30} m), so an
episode is fully described by (config, combination). For every SC rotation-0 config, every
combination and every open-loop delay plan (car i yields for k_i steps, then goes) we record the
team's arrival step (-1 = failed). Because the hidden variable is discrete and the env is
deterministic given (config, combination), every bound below is exact and *learnable as a lookup*
(unlike the continuous SCR oracle, docs/reports/2026-12-02/diag/DIAGNOSIS_P7.md):

  global       some plan solves (config, combination)         -> needs every car's value
  own_state    best decentralised table: car i's delay = f_i(config, own value), optimised
               exactly per config (= config_only when only background cars are affected)
  config_only  best single plan per config (sees no value at all)
  hedge_frac   configs where one plan solves every combination (the own-state agent can hedge)

  python scripts/coarse_oracle.py --name A --cars all --values -40,30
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
from multiprocessing import Pool

import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, _REPO)
N_CTRL, N_BG = 3, 2
_E = None
_A = None


def _init(a):
    global _A
    _A = a


def env():
    global _E
    if _E is None:
        warnings.filterwarnings("ignore")
        from src.baseline.common import BaselineEnv, env_config_for_layout
        cfg = env_config_for_layout("SC")
        cfg["arrival_jitter"] = {"values": _A.values, "cars": _A.cars}
        _E = BaselineEnv(cfg)
        _E.inner.config["scenario_set"] = "3_cars_conflict"
    return _E


def run(idx, code, plan):
    from src.baseline.common import run_episode
    e = env()
    c = e.inner.config
    c["force_scenario_index"] = int(idx)
    c["jitter_code"] = int(code)
    random.seed(0)
    np.random.seed(0)
    t = [0]

    def act(gs, ct, a):
        t[0] += 1
        return [0 if t[0] <= k else 1 for k in plan]

    _, _, steps, crashed, _, _, info = run_episode(e, act)
    ok = info["arrived"] == N_CTRL and not crashed
    return (int(steps) if ok else -1), list(e.inner.last_jitter)


def n_aff(cars):
    return {"all": N_CTRL + N_BG, "bg": N_BG, "ctrl": N_CTRL}[cars]


def job(idx):
    t0 = time.time()
    a = _A
    nc = len(a.values) ** n_aff(a.cars)
    plans = list(itertools.product(a.delays, repeat=N_CTRL))
    steps = np.full((nc, len(plans)), -1, np.int32)
    applied = np.zeros((nc, N_CTRL + N_BG))
    for code in range(nc):
        for p, plan in enumerate(plans):
            steps[code, p], j = run(idx, code, plan)
        applied[code] = j
    return idx, steps, applied, time.time() - t0


def digits(code, n, base):
    out = []
    for _ in range(n):
        out.append(code % base); code //= base
    return out


def analyse(steps, values, cars, delays):
    """steps: (combos, plans) for one config -> dict of exact bounds."""
    ok = steps >= 0
    nv, na = len(values), n_aff(cars)
    plans = list(itertools.product(range(len(delays)), repeat=N_CTRL))
    P = np.array(plans)
    res = {"global": float(ok.any(1).mean()), "config_only": float(ok.mean(0).max()),
           "hedge": bool(ok.all(0).any())}
    if cars == "bg":
        res["own_state"] = res["config_only"]
        return res
    # own value of controlled car i for each combination (cars placed controlled first)
    own = np.array([digits(c, na, nv)[:N_CTRL] for c in range(len(ok))])        # (combos, 3)
    # table per car: own value -> delay index; enumerate all tables jointly (|D|^nv per car)
    D = len(delays)
    tabs = list(itertools.product(range(D), repeat=nv))
    pidx = {p: i for i, p in enumerate(plans)}
    best = 0.0
    # chosen plan per combination for a triple of tables
    for t0 in tabs:
        d0 = np.array(t0)[own[:, 0]]
        for t1 in tabs:
            d1 = np.array(t1)[own[:, 1]]
            for t2 in tabs:
                d2 = np.array(t2)[own[:, 2]]
                pi = (d0 * D + d1) * D + d2
                s = ok[np.arange(len(ok)), pi].mean()
                if s > best:
                    best = s
    res["own_state"] = float(best)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--cars", choices=["all", "bg", "ctrl"], default="all")
    p.add_argument("--values", default="-40,30")
    p.add_argument("--delays", default="0,3,6,10,15")
    p.add_argument("--procs", type=int, default=8)
    p.add_argument("--configs", default="docs/reports/2026-12-01/p0/jitter_oracle_SCR_e40cv_raw.npz",
                   help="npz with scenario_index (the 18 SC rotation-0 configs)")
    p.add_argument("--max-configs", type=int, default=0)
    p.add_argument("--out-dir", default="docs/reports/2026-12-02/coarse")
    a = p.parse_args()
    a.values = [float(x) for x in a.values.split(",")]
    a.delays = [int(x) for x in a.delays.split(",")]
    idxs = [int(x) for x in np.load(a.configs)["scenario_index"]]
    if a.max_configs:
        idxs = idxs[: a.max_configs]
    os.makedirs(a.out_dir, exist_ok=True)
    nc = len(a.values) ** n_aff(a.cars)
    print(f"{a.name}: cars={a.cars} values={a.values} -> {nc} combos x {len(idxs)} configs x "
          f"{len(a.delays) ** N_CTRL} plans", flush=True)
    t0 = time.time()
    raw, rows = {}, []
    with Pool(a.procs, initializer=_init, initargs=(a,)) as pool:
        for idx, steps, applied, dt in pool.imap_unordered(job, idxs):
            raw[idx] = (steps, applied)
            r = analyse(steps, a.values, a.cars, a.delays)
            rows.append({"scenario_index": idx, **r})
            print(f"  {len(rows)}/{len(idxs)} cfg {idx} ({dt:.0f}s): global {r['global']:.2f} "
                  f"own {r['own_state']:.2f} cfg-only {r['config_only']:.2f} hedge {r['hedge']}", flush=True)
    ks = sorted(raw)
    np.savez_compressed(os.path.join(a.out_dir, f"coarse_{a.name}_raw.npz"), scenario_index=np.array(ks),
                        steps=np.stack([raw[k][0] for k in ks]), applied=np.stack([raw[k][1] for k in ks]),
                        delays=np.array(a.delays), values=np.array(a.values))
    m = lambda k: float(np.mean([r[k] for r in rows]))
    out = {"name": a.name, "cars": a.cars, "values": a.values, "delays": a.delays, "combos": nc,
           "n_configs": len(rows), "global": m("global"), "own_state": m("own_state"),
           "config_only": m("config_only"), "hedge_frac": m("hedge"),
           "gap_global_minus_own": m("global") - m("own_state"), "wallclock_s": time.time() - t0,
           "per_config": sorted(rows, key=lambda r: r["scenario_index"])}
    json.dump(out, open(os.path.join(a.out_dir, f"coarse_{a.name}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "per_config"}), flush=True)


if __name__ == "__main__":
    main()
