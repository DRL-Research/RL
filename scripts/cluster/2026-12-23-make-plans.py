"""Run plans of docs/reports/2026-12-23/2026-12-23-preregistration-order-labels.md (deterministic).

  python scripts/cluster/2026-12-23-make-plans.py

OL8 / OL10 / OL12: MAPS trained with arrival-order labels only, no hand-built scheduler. Flags come from the C7 plan.
"""
import json
import os

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
OUT = os.path.join(R, "docs/reports/2026-12-23")
SS = os.path.join(R, "docs/reports/2026-12-04/ss")
MAPS = json.load(open(os.path.join(SS, "C7.json")))["arms"]["q_both"]
# cars: seeds of the new arm, main round, QMIX seeds, zero control round and seeds
ROUNDS = {8: (range(550, 570), "C9", range(120, 125), "CZ8", range(340, 350)),
          10: (range(570, 590), "C7", range(70, 100), "CZ10", range(300, 320)),
          12: (range(590, 610), "C8", range(100, 120), "CZ12", range(320, 330))}


def main():
    assert MAPS.count("--aux-target both") == 1
    arm = MAPS.replace("--aux-target both", "--aux-target order")
    for n, (seeds, main_round, q, zero_round, z) in ROUNDS.items():
        jobs = [["maps_order", s] for s in seeds]
        full = json.load(open(os.path.join(SS, f"{main_round}.json")))["seeds"]
        p = {"round": f"OL{n}", "layout": f"SC{n}RW", "episodes": 12000, "train_split": "id", "evals": "id,val",
             "snapshot_at": [2000, 4000, 8000], "snapshot_evals": ["id"], "seeds": list(seeds), "arms": {"maps_order": arm},
             "alpha_one_sided": 0.025, "analyse": "scripts/analysis/2026-12-23-order-labels-analyse.py",
             "cpu_pin": "BGU cluster AMD cpu128 only (--constraint=cpu128), no time limit, no --nice, 2 CPUs per 2-job shard",
             "qmix": [main_round, "qmix", list(q)], "zero": [zero_round, "qb_zero", list(z)],
             "full_maps": [main_round, "q_both", full], "shards": [jobs[i:i + 2] for i in range(0, len(jobs), 2)]}
        json.dump(p, open(os.path.join(OUT, f"2026-12-23-OL{n}.json"), "w"), indent=1)
        print(p["round"], len(jobs), "jobs", len(p["shards"]), "shards")


if __name__ == "__main__":
    main()
