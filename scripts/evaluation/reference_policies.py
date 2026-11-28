"""
Reference (non-learned) policies on a frozen eval manifest.

  python scripts/evaluation/reference_policies.py --manifest eval_manifests/SC/eval_all.csv \\
      [--pool-json eval_manifests/SC/pool_build.json] [--out ref.csv] [--workers 6]

Policies (same env path / paired env seeds as scripts/eval_job.py):
  always_go     every vehicle plays 1 (go) every step                      rep 0
  always_yield  every vehicle plays 0 (yield) every step                   rep 0
  idm           src/baseline/idm.py with default args                      rep 0
  oracle_plan   best open-loop delay plan of the config's template          rep 0
                for its rotation (from --pool-json; SC only) = open-loop oracle
  random        iid Bernoulli(0.5) actions, numpy seeded with env_seed      reps 0..4

Prints success / collision / timeout rates and mean team time (step of the last
arrival, successful episodes only) per policy.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "scripts"))

import numpy as np
import pandas as pd


def _job(args):
    row, policy, plan = args
    from build_conflict_pool import plan_policy, simulate
    from src.experiment.scenario_registry import scenario_set_for_layout
    if policy == "always_go":
        fn = lambda g, c, a: [1, 1, 1]
    elif policy == "always_yield":
        fn = lambda g, c, a: [0, 0, 0]
    elif policy == "idm":
        from src.baseline.idm import IDMPolicy
        fn = IDMPolicy.from_args({}).greedy_act
    elif policy == "oracle_plan":
        fn = plan_policy(tuple(plan))
    elif policy == "random":
        fn = lambda g, c, a: [int(x) for x in np.random.randint(0, 2, size=3)]
    else:
        raise ValueError(policy)
    o = simulate(fn, scenario_index=row["scenario_index"], scenario_set=scenario_set_for_layout(row["layout"]),
                 seed=int(row["env_seed"]))
    assert o["scenario_index"] == row["scenario_index"]
    return {"policy": policy, "scenario_id": row["scenario_id"], "rep": row["rep"], "success": int(o["success"]),
            "collision": int(o["crashed"]), "timeout": int(not o["success"] and not o["crashed"]),
            "team_time": o["team_time"], "steps": o["steps"]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--pool-json", default="")
    p.add_argument("--out", default="")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    man = pd.read_csv(a.manifest)
    best = {}
    if a.pool_json:
        from build_conflict_pool import rotation_record
        recs = {r["base_idx"]: r for r in json.load(open(a.pool_json))["templates"]}
        best = {(b, rot): rotation_record(rec, rot)["best_plan"] for b, rec in recs.items() for rot in range(4)}
    jobs = []
    for r in man.to_dict("records"):
        if r["rep"] == 0:
            for pol in ("always_go", "always_yield", "idm"):
                jobs.append((r, pol, None))
            if best:
                jobs.append((r, "oracle_plan", best[(r["base_idx"], r["rotation"])]))
        jobs.append((r, "random", None))
    with Pool(a.workers) as pool:
        df = pd.DataFrame(pool.map(_job, jobs, chunksize=4))
    if a.out:
        df.to_csv(a.out, index=False)
    summ = df.groupby("policy").agg(n=("success", "size"), success=("success", "mean"),
                                    collision=("collision", "mean"), timeout=("timeout", "mean"),
                                    team_time=("team_time", "mean"))
    if "random" in summ.index:
        per_rep = df[df.policy == "random"].groupby("rep").success.mean()
        print(f"random success per rep: {per_rep.round(3).tolist()} (sd {per_rep.std(ddof=1):.3f})")
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
