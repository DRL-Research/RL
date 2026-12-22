"""Plan MR10 for the Mac: team-reward aggregation and turning intentions (pre-registration: 2026-12-22-preregistration-mac.md).

  python scripts/cluster/2026-12-22-make-plan-mac.py

Self-contained: the comparator is trained on the Mac too, because a seed is a different run on another CPU family.
"""
import json
import os

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
MAPS = json.load(open(os.path.join(R, "docs/reports/2026-12-04/ss/C7.json")))["arms"]["q_both"]
SEEDS = range(540, 550)
ARMS = {"maps_ref": MAPS, "reward_mean": MAPS + " --team-reward mean", "intent": MAPS + " --intent"}

plan = {"round": "MR10", "layout": "SC10RW", "episodes": 12000, "train_split": "id", "evals": "id,val",
        "snapshot_at": [2000, 4000, 8000], "snapshot_evals": ["id"], "seeds": list(SEEDS), "arms": ARMS,
        "endpoints": ["auc_id", "id_12k"], "alpha_one_sided": 0.025,
        "contrasts": [["maps_ref", "reward_mean"], ["intent", "maps_ref"]],
        "cpu_pin": "Gil's Mac only (all arms); never pooled with cluster runs",
        "analyse": "scripts/analysis/2026-12-22-mac-analyse.py",
        "shards": [[[a, s] for a in ARMS] for s in SEEDS]}
json.dump(plan, open(os.path.join(R, "docs/reports/2026-12-22/2026-12-22-MR10.json"), "w"), indent=1)
print("MR10", len(ARMS) * len(SEEDS), "jobs", len(plan["shards"]), "shards")
