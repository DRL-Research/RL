"""Cross-seed Master swap: seed i Workers + seed i+1 Master (MAPS*, eval_all). Exploratory, 2026-11-28 05:10."""
import os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
R = "/Users/gil/PycharmProjects/RL-night"
src = f"{R}/results/X_pooled/maps_star"; S = f"{R}/results/X_swap/maps_star_swap"
shutil.rmtree(f"{R}/results/X_swap", ignore_errors=True); os.makedirs(S)
seeds = sorted(os.listdir(src), key=lambda s: int(s.split("_")[1]))
jobs = []
with open(f"{R}/results/autopilot/swap_pairs.txt", "w") as f:
    for i, a in enumerate(seeds):
        m = seeds[(i + 1) % len(seeds)]
        A, M = os.path.realpath(f"{src}/{a}"), os.path.realpath(f"{src}/{m}")
        d = f"{S}/{a}"; os.makedirs(d)
        shutil.copy(f"{A}/config.json", d)
        os.symlink(f"{A}/trained_model_agent.pth", f"{d}/trained_model_agent.pth")
        os.symlink(f"{M}/trained_model_master.pth", f"{d}/trained_model_master.pth")
        os.symlink(f"{M}/master_custom_params.pt", f"{d}/master_custom_params.pt")
        f.write(f"{a} workers + {m} master\n"); jobs.append(d)
def run(d):
    with open(f"{d}/eval.log", "w") as log:
        return subprocess.call([f"{os.environ['HOME']}/.venvs/maps-resub/bin/python", f"{R}/scripts/eval_job.py", "--run", d,
                                "--manifest", f"{R}/eval_manifests/S/eval_all.csv", "--out", f"{d}/eval_all_trained"],
                               stdout=log, stderr=log, cwd=R)
with ThreadPoolExecutor(8) as ex: rcs = list(ex.map(run, jobs))
print("rcs", rcs)
