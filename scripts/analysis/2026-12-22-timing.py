"""Training time, decision time and network size of all methods on one idle machine, one process at a time.

  python scripts/analysis/2026-12-22-timing.py [--episodes 400] [--repeats 2] [--out results/SS/TIMING]

10 cars (SC10RW), C7 / C7f settings. Training time = wall clock of a short run / episodes. Decision time = one call of the
greedy policy for all cars (MAPS: Master and Workers), median over 5 played episodes, one CPU thread.
"""
import argparse
import json
import os
import subprocess
import sys
import time

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
SS = os.path.join(R, "docs/reports/2026-12-04/ss")
MAN = os.path.join(R, "eval_manifests/SC10RW")
ENV = {"MAPS_N_CTRL": "10", "MAPS_N_SLOTS": "10", "MAPS_POS_RANGE": "200", "MAPS_VEL_RANGE": "30",
       "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def decision_ms(run_dir):
    import numpy as np
    import pandas as pd
    import torch
    sys.path.insert(0, R)
    from src.baseline.common import BaselineEnv, env_config_for_layout, load_policy, run_episode
    from src.experiment.scenario_registry import scenario_set_for_layout
    torch.set_num_threads(1)
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    env, act = BaselineEnv(env_config_for_layout("SC10RW", cfg["args"])), load_policy(run_dir, cfg)
    ts = []

    def timed(*x):
        t = time.perf_counter()
        out = act(*x)
        ts.append(time.perf_counter() - t)
        return out
    man = pd.read_csv(os.path.join(MAN, "eval_id.csv"))
    for m in man[man.rep == 0].head(5).itertuples():
        env.inner.config.update(scenario_set=scenario_set_for_layout("SC10RW"), force_scenario_index=int(m.scenario_index),
                                jitter_seed=int(m.env_seed))
        run_episode(env, timed)
    env.close()
    print(json.dumps({"ms": 1000 * float(np.median(ts)), "n": len(ts)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(R, "results/SS/TIMING"))
    ap.add_argument("--decision", help="internal: time one trained run")
    a = ap.parse_args()
    if a.decision:
        return decision_ms(a.decision)
    arms = {k: v for f in ("C7f.json", "C7.json") for k, v in json.load(open(os.path.join(SS, f)))["arms"].items()
            if not k.startswith("ref_")}
    env, res = {**os.environ, **ENV}, {k: {"s_per_episode": [], "decision_ms": []} for k in arms}
    for rep in range(a.repeats):
        for k, flags in arms.items():
            d = os.path.join(a.out, k, f"rep_{rep}")
            t = time.time()
            subprocess.run([sys.executable, os.path.join(R, "scripts/training/train_baseline.py"), *flags.split(), "--out", d,
                            "--seed", str(rep), "--episodes", str(a.episodes), "--train-manifest",
                            os.path.join(MAN, "id_train.csv")], env=env, cwd=R, check=True, stdout=subprocess.DEVNULL)
            res[k]["s_per_episode"].append((time.time() - t) / a.episodes)
            o = subprocess.run([sys.executable, __file__, "--decision", d], env=env, cwd=R, check=True, capture_output=True,
                               text=True).stdout
            res[k]["decision_ms"].append(json.loads(o.strip().splitlines()[-1])["ms"])
            res[k]["params"] = json.load(open(os.path.join(d, "config.json"))).get("param_counts")
            print(k, rep, res[k], flush=True)
            json.dump({"episodes": a.episodes, "machine": os.uname().machine, "methods": res},
                      open(os.path.join(a.out, "timing.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
