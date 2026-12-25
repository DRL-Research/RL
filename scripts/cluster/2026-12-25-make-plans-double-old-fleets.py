"""Plans of docs/reports/2026-12-25/2026-12-25-preregistration-double-old-fleets.md.

  python scripts/cluster/2026-12-25-make-plans-double-old-fleets.py now    DD8/10/12, LC10, QL10/12, FL14/16 and the Mac round MZ8
  python scripts/cluster/2026-12-25-make-plans-double-old-fleets.py old    OB8/10/12 and OD8/10/12, from results/SS/OBT/OBT_look.json
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("eq", os.path.join(HERE, "2026-12-25-make-plans-equal-seeds.py"))
eq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eq)
r, BASE = eq.r, eq.BASE
CPU = "BGU cluster AMD cpu128 only (--constraint=cpu128), no time limit, no --nice, 2 CPUs per 2-job shard"
DOUBLE = {n: (f"D{n}", first) for n, first in ((8, 140), (10, 150), (12, 160))}
MAPS_SINGLE = {8: [["C9", "q_both", r(120, 10)], ["EQ8", "q_both", r(1500, 10)]],
               10: [["C7", "q_both", r(70, 30)], ["DS10C", "d8", r(1030, 15)]], 12: [["C8", "q_both", r(100, 20)], ["DS12C", "d8", eq.json.load(open(os.path.join(
                   eq.R, "docs/reports/2026-12-24/2026-12-24-DS12C.json")))["arm_seeds"]["d8"]]]}


def write(rnd, layout, arms, new, first, families, old, **kw):
    """new: {arm: number of new seeds}, seeds counted up from `first`; old: {arm: [[round, folder, seeds], ...]} pooled with them."""
    seeds = {}
    for a, k in new.items():
        seeds[a], first = r(first, k), first + k
    jobs = [(a, s[k]) for k in range(max(new.values())) for a, s in seeds.items() if k < len(s)]
    p = {"round": rnd, "layout": layout, "episodes": 12000, "train_split": "id", "evals": "id", "snapshot_at": [2000, 4000, 8000],
         "snapshot_evals": ["id"], "arms": {a: arms[a] for a in new}, "arm_seeds": seeds, "seeds": sorted(sum(seeds.values(), [])),
         "alpha_one_sided": 0.025, "analyse": "scripts/analysis/2026-12-25-equal-seeds-analyse.py", "families": families,
         "sources": {a: old.get(a, []) + ([[rnd, a, seeds[a]]] if a in seeds else []) for a in {x for f in families for t in f for x in t}},
         "cpu_pin": CPU, **kw, "shards": [jobs[i:i + 2] for i in range(0, len(jobs), 2)]}
    json.dump(p, open(os.path.join(eq.D, f"2026-12-25-{rnd}.json"), "w"), indent=1)
    print(rnd, len(jobs), "runs", len(p["shards"]), "tasks,", min(p["seeds"]), "to", max(p["seeds"]),
          {a: sum(len(s) for _, _, s in v) for a, v in sorted(p["sources"].items())})


def now():
    vs = [[["q_both", b] for b in BASE]]
    for i, (n, (rnd, s0)) in enumerate(DOUBLE.items()):
        write(f"DD{n}", f"DI{n}RW", eq.arms_of(f"{rnd}.json"), {"q_both": 10, **{b: 15 for b in BASE}}, 2000 + 200 * i, vs,
              {"q_both": [[rnd, "q_both", r(s0, 10)]], **{b: [[rnd, b, r(s0, 5)]] for b in BASE}})
    maps = eq.MAIN["q_both"]
    checks = {"lat1": ["--z-latency", "1"], "lat2": ["--z-latency", "2"], "loss25": ["--z-loss-p", "0.25"], "loss50": ["--z-loss-p", "0.5"]}
    write("LC10", "SC10RW", {"maps_channel": maps + " --z-train-latency 2 --z-train-loss 0.5"}, {"maps_channel": 20}, 2600,
          [[["maps_channel", "q_both"]]], {"q_both": [["C7", "q_both", r(70, 30)]]}, alpha_one_sided=0.0125,
          endpoints=["lat2", "loss50"], described=["id", "auc_id", "lat1", "loss25"],
          shift_evals={k: {"manifest": "SC10RW/eval_id.csv", "args": a} for k, a in checks.items()})
    labels = ("--method qmix --own-obs egof --eps-decay-episodes 450 --lr 0.001 --hidden 128,128 --target-update-episodes 50 "
              "--updates-per-episode 4 --agent-aux 1.0 --aux-target both")     # MAPS's training settings and labels, no message
    for n, first in ((10, 2640), (12, 2660)):
        write(f"QL{n}", f"SC{n}RW", {"qmix_maps_settings": labels}, {"qmix_maps_settings": 20}, first, [[["q_both", "qmix_maps_settings"]]],
              {"q_both": MAPS_SINGLE[n]})
    pair = {a: eq.MAIN[a] for a in ("q_both", "qmix")}
    write("FL14", "SC14RW", pair, {a: 20 for a in pair}, 2700, [[["q_both", "qmix"]]], {})
    mix = " --mix-layouts SC8RW,SC10RW,SC12RW,SC14RW"
    write("FL16", "SC16RW", {**pair, "maps_mix": pair["q_both"] + mix, "qmix_mix": pair["qmix"] + mix},
          {a: 20 for a in ("q_both", "qmix", "maps_mix", "qmix_mix")}, 2800, [[["q_both", "qmix"], ["maps_mix", "qmix_mix"]]], {})
    di = eq.arms_of("D8.json")["q_both"]
    write("MZ8", "DI8RW", {"q_both": di, "qb_zero": di + " --z-override zero"}, {"q_both": 20, "qb_zero": 20}, 2900,
          [[["q_both", "qb_zero"]]], {}, cpu_pin="Gil's Mac only (both arms); never pooled with cluster runs")


def old():
    best = json.load(open(os.path.join(eq.R, "results/SS/OBT/OBT_look.json")))["chosen"]
    flags = eq.arms_of("2026-12-24-OBT.json")
    arms = {m: flags[a] for m, a in best.items()}
    fam = [[["q_both", m] for m in arms]]
    for i, n in enumerate((8, 10, 12)):
        write(f"OB{n}", f"SC{n}RW", arms, {m: 30 if n == 10 else 20 for m in arms}, 3000 + 200 * i, fam, {"q_both": MAPS_SINGLE[n]})
        rnd, s0 = DOUBLE[n]
        write(f"OD{n}", f"DI{n}RW", arms, {m: 20 for m in arms}, 3600 + 200 * i, fam,
              {"q_both": [[rnd, "q_both", r(s0, 10)], [f"DD{n}", "q_both", r(2000 + 200 * i, 10)]]})


if __name__ == "__main__":
    {"now": now, "old": old}[sys.argv[1]]()
