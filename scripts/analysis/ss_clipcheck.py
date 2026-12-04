import os, sys, numpy as np
L = sys.argv[1]
sys.path.insert(0, os.getcwd())
from src.baseline.common import BaselineEnv, env_config_from_args
cfg = env_config_from_args({}, f"eval_manifests/{L}/tune_train.csv")
env = BaselineEnv(cfg)
maxpos, maxspd, steps = [], [], []
for ep in range(60):
    env.highway_env.reset(seed=ep)
    inner = env.inner
    vs = list(inner.road.vehicles)
    maxpos.append(max(np.abs(v.position).max() for v in vs))
    ms = max(v.speed for v in vs); n = 0
    done = False
    while not done and n < 40:
        _, _, te, tr, _ = env.highway_env.step(tuple([1] * len(inner.controlled_vehicles)))
        done = te or tr; n += 1
        if inner.road.vehicles: ms = max(ms, max(v.speed for v in inner.road.vehicles))
    maxspd.append(ms); steps.append(n)
mp = np.array(maxpos); msd = np.array(maxspd)
print(L, f"maxpos t0: median {np.median(mp):.0f} p90 {np.percentile(mp,90):.0f} max {mp.max():.0f} frac>100 {np.mean(mp>100):.2f} | maxspeed med {np.median(msd):.1f} frac>20 {np.mean(msd>20):.2f} | steps {np.mean(steps):.1f}")
