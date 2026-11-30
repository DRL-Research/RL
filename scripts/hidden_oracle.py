"""Pre-run oracle for the hidden-traffic layout SCH (docs/reports/2026-12-01/HIDDEN_ORACLE.md).

Runs every open-loop delay plan (per-car delay in K_GRID steps, then go) on SC configs under each
hidden background shift h, through the production hidden_bg code path, and stores the team arrival
step (or -1) per (config, h, plan). Global oracle = some plan solves (config, h); h-blind bound =
best single plan per config, averaged over h.

  python scripts/hidden_oracle.py out.json -40,0,30 0,1,2,3     # values, rotations (~1.5 h on 8 cores)
"""
import itertools, json, os, random, sys, time, warnings
from multiprocessing import Pool
import numpy as np
REPO = "/Users/gil/PycharmProjects/RL-mq"; sys.path.insert(0, REPO); os.chdir(REPO)
K_GRID = (0, 2, 4, 6, 9, 12, 16, 20)
PLANS = list(itertools.product(K_GRID, repeat=3))
VALUES = [float(x) for x in sys.argv[2].split(",")]
ROT = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0]
_E = None
def env():
    global _E
    if _E is None:
        warnings.filterwarnings("ignore")
        from src.baseline.common import BaselineEnv
        from src.experiment import scenarios_config as sc
        _E = BaselineEnv(sc.make_env_config_exp5())
        _E.inner.config["hidden_bg"] = {"kind": "shift", "values": VALUES}
    return _E
def run(idx, plan, hi):
    from src.baseline.common import run_episode
    e = env(); c = e.inner.config
    c["scenario_set"] = "3_cars_conflict"; c["force_scenario_index"] = int(idx); c["hidden_bg_index"] = hi
    random.seed(0); np.random.seed(0); t = [0]
    def act(gs, ct, a):
        t[0] += 1
        return [0 if t[0] <= k else 1 for k in plan]
    _, _, steps, crashed, _, _, info = run_episode(e, act)
    return int(steps) if (info["arrived"] == 3 and not crashed) else -1
def job(idx):
    return idx, {str(VALUES[i]): [run(idx, p, i) for p in PLANS] for i in range(len(VALUES))}
if __name__ == "__main__":
    import pandas as pd
    cf = pd.read_csv("eval_manifests/SC/configs.csv")
    idxs = cf[cf.rotation.isin(ROT)].scenario_index.tolist()
    res = {}
    with Pool(8) as p:
        for idx, out in p.imap_unordered(job, idxs):
            res[idx] = out; print(len(res), flush=True)
    json.dump({"long": res}, open(sys.argv[1], "w"))
