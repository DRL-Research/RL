"""Write the double-intersection round plans D8 / D10 / D12 (docs/reports/2026-12-04/ss/D<N>.json).

Same arms, flags, episodes, checkpoints, endpoint and Holm family as C9 (configs tuned on SC10RW,
carried over unchanged); layout DI<N>RW; fresh seeds; sequential looks n = 5, 10 (first look at 5 on a
new layout, pre-registered in the plan doc). q_both runs all 10 seeds in the first batch (comparator).

  python scripts/analysis/di_plans.py
"""

import copy
import json
import os

SS = os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, "docs", "reports", "2026-12-04", "ss")
ROUNDS = {"D8": ("DI8RW", 140), "D10": ("DI10RW", 150), "D12": ("DI12RW", 160)}
LOOKS = [5, 10]
ALPHA = {"5": 0.005, "10": 0.025}


def make(name, layout, seed0, c9):
    seeds = list(range(seed0, seed0 + 10))
    fam = list(c9["family"])
    p = copy.deepcopy(c9)
    # q_both's aux teacher on this road: di_sched.DoubleIntersectionPolicy with the DI-tuned margin
    # (1.0; cap 20 m/s is its default) instead of the intersection's 0.25 (disclosed).
    p["arms"]["q_both"] = c9["arms"]["q_both"] + " --aux-fcfs-margin 1.0"
    shards = [[["q_both", s]] for s in seeds]
    shards += [[[a, s]] for s in seeds[:5] for a in fam]
    b5 = len(shards) - 1
    shards += [[[a, s]] for s in seeds[5:] for a in fam]
    p.update({
        "round": name, "layout": layout, "seeds": seeds,
        "comparator": {"round": name, "arm": "q_both", "seeds": seeds},
        "looks": LOOKS, "alpha_one_sided": ALPHA,
        "shards": shards, "batches": {"5": [0, b5], "10": [b5 + 1, len(shards) - 1]},
        "note": (f"Pre-registered 2026-12-17 (Gil approved the second-geometry plan 12-17 11:10 UTC and chose "
                 f"the double intersection first) before any {name} job. Double intersection (road 'double', "
                 f"two junctions 102 m apart joined by an 80 m connector), {layout[2:-2]} controlled cars, fresh "
                 f"seeds {seeds[0]}-{seeds[-1]}, one CPU family. Arms and flags as C9 (configs tuned on SC10RW, "
                 "carried over unchanged, no DI tuning for any method; disclosed). --master-canon uses the "
                 "half-turn (k in {0, 2}) on this road; egof's own frame rotates about the road centre. "
                 "q_both's aux teacher is the two-junction scheduler (src/baseline/di_sched.py: one reservation "
                 "box per junction, speed cap 20 m/s, margin 1.0, tuned on DI8RW/DI12RW eval_val, gate >= 0.85 "
                 "passed: 0.969 / 0.944; DI10RW checked before submission). "
                 "q_both runs all 10 seeds in batch 1 (comparator); the other 7 arms are sequential at looks "
                 "n=5, 10, Holm over 7."),
    })
    p["endpoint"] = dict(c9["endpoint"])
    p["endpoint"]["stopping"] = ("sequential per arm: at look L each active arm uses its first L seeds, stopped arms "
                                 "keep their stopping p; Holm over the whole family; an active arm stops (significant) "
                                 "when p_Holm < alpha[L] (0.005 at n=5); at n=10 an arm not below 0.025 is not significant")
    return p


def main():
    c9 = json.load(open(os.path.join(SS, "C9.json")))
    for name, (layout, seed0) in ROUNDS.items():
        p = make(name, layout, seed0, c9)
        with open(os.path.join(SS, f"{name}.json"), "w") as f:
            json.dump(p, f, indent=1)
        print(name, layout, len(p["shards"]), "shards", p["batches"])


if __name__ == "__main__":
    main()
