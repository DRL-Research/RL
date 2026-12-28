"""Plan of the first look at the grid of one-way lanes (GRID): 13 methods, 3 seeds each, 12 cars, 6,000 episodes. Not for the paper, no tests.

Every method keeps the settings it has in the paper; nothing is tuned for the grid.
"""
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("gaps", os.path.join(HERE, "2026-12-29-make-plans-gaps.py"))
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
MAIN = g.eq.FLAGS
CMM = json.load(open(os.path.join(g.cl.OUT, "2026-12-26-CMM12.json")))["arms"]
ARMS = {**{a: MAIN[a] for a in ("q_both", "qb_zero", "qmix", "commnet", "tarmac", "vdn", "mappo", "ippo", "central_ppo")}, **CMM,
        "imitate": json.load(open(os.path.join(g.cl.OUT, "2026-12-26-IMM12.json")))["arms"]["imitate"]}
SEEDS = [6500, 6501, 6502]

if __name__ == "__main__":
    jobs = [(a, s) for s in SEEDS for a in ARMS]
    p = {"round": "GRID", "layout": "GR12RW", "episodes": 6000, "train_split": "id", "evals": "id", "snapshot_at": [2000, 4000], "snapshot_evals": ["id"],
         "arms": ARMS, "seeds": SEEDS, "arm_seeds": {a: SEEDS for a in ARMS}, "alpha_one_sided": 0.025, "families": [], "sources": {},
         "cpu_pin": "one processor type for all methods (cpu256 on the cluster)", "shards": [[j] for j in jobs]}
    json.dump(p, open(os.path.join(g.OUT, "2026-12-29-GRID.json"), "w"), indent=1)
    print(len(jobs), "runs", list(ARMS))
