"""The weak teacher of --aux-corrupt driving every car itself (no training): its own success rate.

  python scripts/evaluation/2026-12-25-weak-scheduler.py --layout SC12RW --p 0.2,0.4 --draws 10 --workers 4
  python scripts/evaluation/2026-12-25-weak-scheduler.py --layout SC12RW --p 0.2 --draws 2 --train-scenarios 1

Same scheduler (margin 0.25 s, box 11 m), corruption (src/baseline/weak_sched.py) and episodes as the runs it is
compared with. Every draw is one seed of the mistakes on all episodes of the manifest. In mode fixed, draw s is the
teacher of training seed s, so use --draw-list with the training seeds and compare run by run.
--train-scenarios N plays the layout's training scenarios (id_train.csv), N arrival draws each, instead of eval_id: use
it to choose P without looking at a test manifest. p = 0 is the clean scheduler (one draw, it is deterministic).
Writes <out>/<layout>/<split>/<mode>_h<hold>_p<P>_d<draw>/ and a summary.json beside them.
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
sys.path.insert(0, R)
from src.experiment.scenario_registry import layout_env_vars  # noqa: E402


def one(spec):
    sys.path[:0] = [os.path.join(R, "scripts"), os.path.join(R, "scripts/evaluation")]
    import eval_rules
    eval_rules.evaluate("fcfs", spec["layout"], spec["split"], spec["params"], spec["out"], manifest=spec["manifest"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--one", help=argparse.SUPPRESS)
    ap.add_argument("--layout", default="SC12RW")
    ap.add_argument("--split", default="eval_id")
    ap.add_argument("--train-scenarios", type=int, default=0, metavar="N")
    ap.add_argument("--p", default="0,0.2,0.4")
    ap.add_argument("--mode", choices=("random", "fixed"), default="random")
    ap.add_argument("--hold", type=int, default=4)
    ap.add_argument("--draws", type=int, default=10, help="draws 0..N-1")
    ap.add_argument("--draw-list", default="", help="explicit draws, e.g. the training seeds 100,101,102")
    ap.add_argument("--margin", type=float, default=0.25)
    ap.add_argument("--box", type=float, default=11.0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(R, "results/weak_scheduler"))
    a = ap.parse_args()
    if a.one:
        return one(json.loads(a.one))
    split = f"train_x{a.train_scenarios}" if a.train_scenarios else a.split
    root = os.path.join(os.path.abspath(a.out), a.layout, split)
    os.makedirs(root, exist_ok=True)
    manifest = os.path.join(R, "eval_manifests", a.layout, f"{a.split}.csv")
    if a.train_scenarios:
        m = pd.read_csv(os.path.join(R, "eval_manifests", a.layout, "id_train.csv"))
        m = pd.concat([m.assign(rep=r) for r in range(a.train_scenarios)], ignore_index=True)
        m["env_seed"] = 900_000_000 + np.arange(len(m))      # arrival draws of no manifest and no run
        manifest = os.path.join(root, "manifest.csv")
        m.to_csv(manifest, index=False)
    draws = [int(x) for x in a.draw_list.split(",")] if a.draw_list else list(range(a.draws))
    jobs = []
    for p in (float(x) for x in a.p.split(",")):
        for d in (draws if p else [0]):
            tag = f"{a.mode}_h{a.hold}_p{p:g}_d{d}" if p else "clean"
            params = {"margin": a.margin, "box": a.box}
            if p:
                params.update(corrupt=p, corrupt_seed=d, corrupt_hold=a.hold, corrupt_mode=a.mode)
            jobs.append((p, d, {"layout": a.layout, "split": split, "params": params, "manifest": manifest,
                                "out": os.path.join(root, tag)}))
    env = {**os.environ, "OMP_NUM_THREADS": "1", **layout_env_vars(a.layout)}

    def go(j):
        return subprocess.call([sys.executable, os.path.abspath(__file__), "--one", json.dumps(j[2])], env=env,
                               stdout=subprocess.DEVNULL)
    with ThreadPoolExecutor(a.workers) as ex:
        if any(ex.map(go, jobs)):
            sys.exit("a job failed")
    path = os.path.join(root, "summary.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for p in sorted({j[0] for j in jobs}):
        ev = {j[1]: pd.read_csv(os.path.join(j[2]["out"], "eval.csv")).iloc[0] for j in jobs if j[0] == p}
        s = {d: float(e.success_rate) for d, e in ev.items()}
        key = f"{a.mode}_h{a.hold}_p{p:g}" if p else "clean"
        res[key] = {"success": float(np.mean(list(s.values()))), "sd_draws": float(np.std(list(s.values()), ddof=1)) if len(s) > 1 else None,
                    "collision": float(np.mean([e.collision_rate for e in ev.values()])), "per_draw": s,
                    "episodes_per_draw": int(next(iter(ev.values())).n_episodes)}
        print(f"{key}: success {100 * res[key]['success']:.1f}%  sd over draws {100 * (res[key]['sd_draws'] or 0):.1f}  "
              f"({len(s)} draws x {res[key]['episodes_per_draw']} episodes)", flush=True)
    json.dump(res, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
