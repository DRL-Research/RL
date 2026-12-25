"""Plans of docs/reports/2026-12-25/2026-12-25-preregistration-message-equal-seeds.md: MC10, EQ8, EQ10, EQ12, WR10.

  python scripts/cluster/2026-12-25-make-plans-equal-seeds.py
"""
import glob
import json
import os

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
D = os.path.join(R, "docs/reports/2026-12-25")


def arms_of(name):
    return json.load(open(glob.glob(os.path.join(R, "docs/reports/*", "**", name), recursive=True)[0]))["arms"]


MAIN = arms_of("C9.json")
FLAGS = {**MAIN, "qb_zero": arms_of("2026-12-22-CZ10-zero-control.json")["qb_zero"], "command": arms_of("2026-12-24-LB10.json")["command"],
         "reward_mean": arms_of("2026-12-22-MR10.json")["reward_mean"]}
LIGHT = ["vdn", "mappo", "ippo", "central_ppo"]
BASE = ["qmix", "commnet", "tarmac", *LIGHT]
r = lambda a, n: list(range(a, a + n))  # noqa: E731


def write(rnd, n, new, first, tests, old):
    """new: {arm: number of new seeds}; tests: families of (a, b); old: {arm: [[round, folder, seeds], ...]} pooled with the new seeds."""
    seeds = {}
    for a, k in new.items():
        seeds[a], first = r(first, k), first + k
    jobs = [(a, s[k]) for k in range(max(new.values())) for a, s in seeds.items() if k < len(s)]
    p = {"round": rnd, "layout": f"SC{n}RW", "episodes": 12000, "train_split": "id", "evals": "id", "snapshot_at": [2000, 4000, 8000],
         "snapshot_evals": ["id"], "arms": {a: FLAGS[a] for a in new}, "arm_seeds": seeds, "seeds": sorted(sum(seeds.values(), [])),
         "alpha_one_sided": 0.025, "analyse": "scripts/analysis/2026-12-25-equal-seeds-analyse.py", "families": tests,
         "sources": {a: old.get(a, []) + ([[rnd, a, seeds[a]]] if a in seeds else []) for a in {x for f in tests for t in f for x in t}},
         "cpu_pin": "BGU cluster AMD cpu128 only (--constraint=cpu128), no time limit, no --nice, 2 CPUs per 2-job shard",
         "shards": [jobs[i:i + 2] for i in range(0, len(jobs), 2)]}
    json.dump(p, open(os.path.join(D, f"2026-12-25-{rnd}.json"), "w"), indent=1)
    print(rnd, len(jobs), "runs", len(p["shards"]), "tasks", {a: sum(len(s) for _, _, s in v) for a, v in sorted(p["sources"].items())})


def main():
    write("MC10", 10, {"q_both": 50, "qb_zero": 50, "command": 50}, 1300, [[["q_both", "qb_zero"], ["q_both", "command"]]], {})
    vs = [[["q_both", b] for b in BASE], [["q_both", "qb_zero"]]]
    c9 = {b: [["C9", b, r(120, 5)]] for b in BASE}
    for b in ("qmix", "commnet"):
        c9[b].append(["BL8", b, r(610, 15)])
    write("EQ8", 8, {"q_both": 10, "qb_zero": 10, **{b: 15 for b in ["tarmac", *LIGHT]}}, 1500, vs,
          {"q_both": [["C9", "q_both", r(120, 10)]], "qb_zero": [["CZ8", "qb_zero", r(340, 10)]], **c9})
    maps10 = [["C7", "q_both", r(70, 30)], ["DS10C", "d8", json.load(open(os.path.join(
        R, "docs/reports/2026-12-24/2026-12-24-DS10C.json")))["arm_seeds"]["d8"]]]
    write("EQ10", 10, {b: 25 for b in LIGHT}, 1600, vs[:1], {"q_both": maps10, **{b: [["C7", b, r(70, 30)]] for b in BASE[:3]},
                                                             **{b: [["C7f", b, r(70, 5)]] for b in LIGHT}})
    write("EQ12", 12, {"qb_zero": 10, **{b: 15 for b in BASE[1:]}}, 1700, vs,
          {"q_both": [["C8", "q_both", r(100, 20)], ["DS12C", "d8", json.load(open(os.path.join(
              R, "docs/reports/2026-12-24/2026-12-24-DS12C.json")))["arm_seeds"]["d8"]]], "qmix": [["C8", "qmix", r(100, 20)]], "qb_zero": [["CZ12", "qb_zero", r(320, 10)]],
           **{b: [["C8f", b, r(100, 5)]] for b in BASE[1:]}})
    write("WR10", 10, {"reward_mean": 20}, 1800, [[["q_both", "reward_mean"]]], {"q_both": maps10})


if __name__ == "__main__":
    main()
