"""Learning curves of the main comparison for the paper's travel-time and reward figures. Reads finished runs, trains nothing.

  python scripts/figures/2026-12-25-collect-curves.py      on the BGU login node (reads the round folders of the earlier clones)

Writes results/SS/CURVES/checkpoints.csv: one row per run and checkpoint (2k, 4k, 8k, 12k episodes; same 160 test episodes for everyone):
         success, collision, mean episode reward, and mean travel time per vehicle, over the run's successful episodes
         (travel_time) and over all episodes with vehicles that never arrive counted at the time limit (travel_time_all, as in the tables)
       results/SS/CURVES/training.csv: one row per run and block of 250 training episodes (includes exploration)
"""
import json
import os

import pandas as pd

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
OUT = os.path.join(R, "results/SS/CURVES")
P = os.path.expanduser(os.environ.get("MAPS_CLONES", "~/projects"))
ROUNDS = [("single", 8, "RL-seq", "C9"), ("single", 8, "RL-r1", "BL8"), ("single", 8, "RL-cz", "CZ8"), ("single", 10, "RL-qx", "C7"),
          ("single", 10, "RL-seq", "C7f"), ("single", 10, "RL-cz", "CZ10"), ("single", 12, "RL-c8", "C8"), ("single", 12, "RL-seq", "C8f"),
          ("single", 12, "RL-cz", "CZ12"), ("single", 10, "RL-ds", "DS10C"), ("single", 12, "RL-ds", "DS12C"),
          ("double", 8, "RL-dr", "D8"), ("double", 10, "RL-dr", "D10"), ("double", 12, "RL-dr", "D12")]
CHECKPOINTS = {2000: "eval_id_s2000_trained", 4000: "eval_id_s4000_trained", 8000: "eval_id_s8000_trained", 12000: "eval_id_trained"}


def travel_time(e):
    v = [x for s in e.loc[e.success == 1, "per_vehicle_arrival_step"] for x in json.loads(str(s)) if x is not None]
    return sum(v) / len(v) if v else None


def main():
    ck, tr, missing = [], [], []
    for road, n, clone, rnd in ROUNDS:
        top = os.path.join(P, clone, "results/SS", rnd)
        for arm in sorted(os.listdir(top)):
            for run in sorted(os.listdir(os.path.join(top, arm))) if os.path.isdir(os.path.join(top, arm)) else []:
                d = os.path.join(top, arm, run)
                if not run.startswith("seed_") or not os.path.exists(os.path.join(d, "JOB_DONE")):
                    continue
                key = dict(road=road, cars=n, round=rnd, method=arm, seed=int(run[5:]))
                for k, f in CHECKPOINTS.items():
                    p = os.path.join(d, f, "episodes.csv")
                    if not os.path.exists(p):
                        missing.append(p)
                        continue
                    e = pd.read_csv(p)
                    ck.append(dict(key, episode=k, success=e.success.mean(), collision=e.collision.mean(),
                                   reward=e.episode_reward.mean(), travel_time=travel_time(e),
                                   travel_time_all=e.censored_travel_time.mean()))
                p = os.path.join(d, "episode_metrics.csv")
                if not os.path.exists(p):
                    missing.append(p)
                    continue
                m = pd.read_csv(p, usecols=["reward", "collision", "steps", "arrival_pct"])
                m["episode"] = (m.index // 250 + 1) * 250
                m["success"] = (m.arrival_pct >= 100) & (m.collision == 0)
                g = m.groupby("episode")
                b = pd.DataFrame(dict(reward=g.reward.mean(), collision=g.collision.mean(), success=g.success.mean(),
                                      steps_success=m[m.success].groupby("episode").steps.mean())).reset_index()
                tr.append(b.assign(**key))
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(ck).round(4).to_csv(os.path.join(OUT, "checkpoints.csv"), index=False)
    pd.concat(tr).round(4).to_csv(os.path.join(OUT, "training.csv"), index=False)
    print(len(ck), "checkpoint rows,", len(tr), "training logs,", len(missing), "files missing", missing[:5])


if __name__ == "__main__":
    main()
