"""Run plan of docs/reports/2026-12-23/2026-12-23-preregistration-bl8.md (deterministic): QMIX and CommNet, 8 cars, new seeds.

  python scripts/cluster/2026-12-23-make-plan-bl8.py
"""
import json
import os

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
C9 = json.load(open(os.path.join(R, "docs/reports/2026-12-04/ss/C9.json")))
seeds = list(range(610, 625))
jobs = [[a, s] for s in seeds for a in ("qmix", "commnet")]
p = {"round": "BL8", "layout": "SC8RW", "episodes": 12000, "train_split": "id", "evals": "id,val",
     "snapshot_at": [2000, 4000, 8000], "snapshot_evals": ["id"], "seeds": seeds,
     "arms": {a: C9["arms"][a] for a in ("qmix", "commnet")}, "alpha_one_sided": 0.025,
     "analyse": "scripts/analysis/2026-12-23-bl8-analyse.py",
     "cpu_pin": "BGU cluster AMD cpu128 only (--constraint=cpu128), no time limit, no --nice, 2 CPUs per 2-job shard",
     "shards": [jobs[i:i + 2] for i in range(0, len(jobs), 2)]}
json.dump(p, open(os.path.join(R, "docs/reports/2026-12-23/2026-12-23-BL8.json"), "w"), indent=1)
print(len(jobs), "jobs", len(p["shards"]), "shards", p["arms"])
