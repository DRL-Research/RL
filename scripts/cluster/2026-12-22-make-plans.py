"""Write the six run plans of the 2026-12-22 pre-registration (deterministic; rerun gives identical files).

  python scripts/cluster/2026-12-22-make-plans.py

CZ10 / CZ12 / CZ8: the zero proto-plan control (q_both with z = 0) on fresh seeds. HT0-HT2: q_both, QMIX and the
zero control trained with whole templates held out (loto folds 0-2). Arm flags are copied from the C7 / C8 / C9 / C7c
plans, never retyped. Shards hold at most two jobs, and both jobs of a shard belong to the same look.
"""
import json
import os

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
SS = os.path.join(R, "docs/reports/2026-12-04/ss")
OUT = os.path.join(R, "docs/reports/2026-12-22")
CPU = "BGU cluster AMD cpu128 only (--constraint=cpu128), no time limit, no --nice, 2 CPUs per 2-job shard"


def plan(name):
    return json.load(open(os.path.join(SS, name + ".json")))


def pairs(jobs):
    return [jobs[i:i + 2] for i in range(0, len(jobs), 2)]


def write(name, p):
    json.dump(p, open(os.path.join(OUT, f"2026-12-22-{name}.json"), "w"), indent=1)
    print(name, sum(len(s) for s in p["shards"]), "jobs", len(p["shards"]), "shards")


def main():
    zero = plan("C7c")["arms"]["qb_zero"]
    for rnd, src, seeds, looks in (("CZ10", "C7", range(300, 320), [10, 20]), ("CZ12", "C8", range(320, 340), [10, 20]),
                                   ("CZ8", "C9", range(340, 350), [10])):
        s = plan(src)
        assert zero == s["arms"]["q_both"] + " --z-override zero", src
        seeds, shards, batches = list(seeds), [], {}
        for a, b in zip([0] + looks, looks):
            new = pairs([["qb_zero", x] for x in seeds[a:b]])
            batches[str(b)] = [len(shards), len(shards) + len(new) - 1]
            shards += new
        write(f"{rnd}-zero-control", {
            "round": rnd, "layout": s["layout"], "episodes": 12000, "train_split": "id", "evals": "id,val",
            "snapshot_at": [2000, 4000, 8000], "snapshot_evals": ["id"], "seeds": seeds, "arms": {"qb_zero": zero},
            "comparator": {"round": src, "arm": "q_both", "seeds": s["seeds"]},
            "descriptive_qmix": {"round": src, "arm": "qmix"},
            "endpoints": ["auc_id", "id_12k"], "looks": looks,
            "alpha_one_sided": {str(n): (0.025 if n == looks[-1] else 0.005) for n in looks},
            "cpu_pin": CPU, "batches": batches, "shards": shards})
    c7 = plan("C7")["arms"]
    arms = {"q_both": c7["q_both"], "qmix": c7["qmix"], "qb_zero": zero}
    for k in range(3):
        seeds = list(range(400 + 5 * k, 405 + 5 * k))
        write(f"HT{k}-template-holdout", {
            "round": f"HT{k}", "layout": "SC10RW", "episodes": 12000, "train_split": f"loto_f{k}",
            "evals": f"loto_f{k},all", "snapshot_at": [2000, 4000, 8000], "snapshot_evals": [f"loto_f{k}"],
            "seeds": seeds, "arms": arms, "endpoints": ["auc_held", "held_12k"], "alpha_one_sided": 0.025,
            "cpu_pin": CPU, "shards": pairs([[a, x] for x in seeds for a in arms])})


if __name__ == "__main__":
    main()
