"""Computation time per decision step on one CPU thread: the Master alone, MAPS's whole step, and the scheduler's.

  python scripts/evaluation/2026-12-25-master-timing.py --run RUN --cars N [--episodes 20] [--out FILE.json]

States come from episodes that the policy itself drives on training scenarios (eval_manifests/SC<N>RW/id_train.csv), after one
warm-up episode. The time covers the network from the state vector to the messages; it excludes the simulator and any radio delay.
"""
import argparse
import json
import os
import platform
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--cars", type=int, required=True)
ap.add_argument("--episodes", type=int, default=20)
ap.add_argument("--out", default="")
a = ap.parse_args()
os.environ.update(MAPS_N_CTRL=str(a.cars), MAPS_N_SLOTS=str(a.cars), MAPS_POS_RANGE="200", MAPS_VEL_RANGE="30", OMP_NUM_THREADS="1",
                  MKL_NUM_THREADS="1")
R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
sys.path.insert(0, R)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.baseline.common import BaselineEnv, env_config_for_layout, load_policy, run_episode  # noqa: E402
from src.baseline.fcfs import FCFSReservationPolicy  # noqa: E402
from src.experiment.scenario_registry import scenario_set_for_layout  # noqa: E402


def main():
    torch.set_num_threads(1)
    layout = f"SC{a.cars}RW"
    cfg = json.load(open(os.path.join(a.run, "config.json")))
    policy = load_policy(a.run, cfg)
    learner, sched = policy.__self__, FCFSReservationPolicy(margin=0.25, box=11.0)
    env = BaselineEnv(env_config_for_layout(layout, cfg["args"]))
    rows = pd.read_csv(os.path.join(R, f"eval_manifests/{layout}/id_train.csv"))
    ms = {"master": [], "maps_step": [], "scheduler_step": []}

    def clock(name, f, *args):
        t = time.perf_counter()
        out = f(*args)
        ms[name].append(1000 * (time.perf_counter() - t))
        return out

    def act(gs, ctrl, active):
        x = torch.as_tensor(learner._master_input(gs)).view(1, -1)
        with torch.no_grad():
            clock("master", learner.master, x)
        clock("scheduler_step", sched.decide, gs, active)
        return clock("maps_step", policy, gs, ctrl, active)

    for e in range(a.episodes + 1):
        r = rows.iloc[e % len(rows)]
        env.inner.config.update(scenario_set=scenario_set_for_layout(layout), force_scenario_index=int(r.scenario_index), jitter_seed=e)
        learner.episode_reset()
        sched.episode_reset()
        run_episode(env, act)
        if e == 0:
            ms = {k: [] for k in ms}
    out = {"cars": a.cars, "threads": torch.get_num_threads(), "machine": platform.processor() or platform.machine(), "steps": len(ms["master"]),
           **{k: {"mean_ms": round(float(np.mean(v)), 4), "p95_ms": round(float(np.percentile(v, 95)), 4)} for k, v in ms.items()}}
    print(json.dumps(out))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
