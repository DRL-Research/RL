"""Plans of docs/reports/2026-12-24/2026-12-24-preregistration-sizes-old-baselines.md.

  python scripts/cluster/2026-12-24-make-plans-sizes-old-baselines.py sizes      DS10C, DS12C (embedding size)
  python scripts/cluster/2026-12-24-make-plans-sizes-old-baselines.py screen     OBT (tuning screen of the four old baselines)
  python scripts/cluster/2026-12-24-make-plans-sizes-old-baselines.py final      OB8, OB10, OB12, from the choice in results/SS/OBT/OBT_look.json
"""
import json
import os
import sys

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
D = os.path.join(R, "docs/reports/2026-12-24")
ANALYSE = "scripts/analysis/2026-12-24-sizes-old-baselines-analyse.py"
LAYOUT = {8: "SC8RW", 10: "SC10RW", 12: "SC12RW"}
MAPS = {8: ["C9", "q_both", list(range(120, 130))], 10: ["C7", "q_both", list(range(70, 100))],
        12: ["C8", "q_both", list(range(100, 120))]}
ZERO = {10: ["CZ10", "qb_zero", list(range(300, 320))], 12: ["CZ12", "qb_zero", list(range(320, 330))]}
CPU = "BGU cluster AMD cpu128 only (--constraint=cpu128), no time limit, no --nice, 2 CPUs per 2-job shard"


def write(rnd, n, arm_seeds, arms, **kw):
    jobs = [(a, s) for k in range(max(map(len, arm_seeds.values()))) for a in arms for s in arm_seeds[a][k:k + 1]]
    split = kw.pop("split", "id")
    p = {"round": rnd, "layout": LAYOUT[n], "episodes": 12000, "train_split": kw.pop("train_split", "id"), "evals": split,
         "snapshot_at": [2000, 4000, 8000], "snapshot_evals": [split.split(",")[0]], "arms": arms, "arm_seeds": arm_seeds,
         "seeds": sorted({s for v in arm_seeds.values() for s in v}), "alpha_one_sided": 0.025, "cpu_pin": CPU, "analyse": ANALYSE,
         **kw, "shards": [jobs[i:i + 2] for i in range(0, len(jobs), 2)]}
    json.dump(p, open(os.path.join(D, f"2026-12-24-{rnd}.json"), "w"), indent=1)
    print(rnd, len(jobs), "runs", len(p["shards"]), "tasks")


def sizes():
    full = json.load(open(os.path.join(R, "docs/reports/2026-12-22/2026-12-22-MR10.json")))["arms"]["maps_ref"]
    assert full.count("--embedding-size 8") == 1
    arms = {f"d{d}": full.replace("--embedding-size 8", f"--embedding-size {d}") for d in (2, 4, 8, 16)}
    for n, first, k in ((10, 1000, 15), (12, 1060, 10)):
        s = {a: list(range(first + i * k, first + (i + 1) * k)) for i, a in enumerate(arms)}
        write(f"DS{n}C", n, s, arms, external={"no message": ZERO[n]},
              families=[[["d8", a] for a in ("d2", "d4", "d16")], [[a, "no message"] for a in arms]])


def screen():
    base = "--own-obs egof"
    q = f"{base} --eps-decay-episodes 450 --updates-per-episode 4"
    grid = {
        "coma": [f"{base} --eps-decay-episodes 450 --gae-lambda 0.8 --critic-lr 0.001 --lr {lr} --n-epochs {k} --batch-episodes {b}"
                 for lr, k, b in ((3e-4, 1, 3), (1e-3, 1, 3), (3e-4, 5, 8), (1e-3, 5, 8), (3e-4, 5, 3), (3e-4, 10, 8))],
        "vn_maddpg": [f"{q} --q-batch 256 --lr {lr} --noise-init {n} --noise-final 0.1 --tau {t}"
                      for lr, n, t in ((5e-4, 1, .01), (5e-4, 3, .01), (1e-3, 1, .01), (1e-3, 3, .01), (3e-4, 1, .01), (5e-4, 1, .002))],
        "ma_ga_ddpg": [f"{q} --q-batch 128 --lr {lr} --hidden {h} --noise-final 1.0 --tau {t}"
                       for lr, h, t in ((5e-4, 64, .01), (1e-3, 64, .01), (3e-4, 64, .01), (5e-4, 128, .01), (1e-3, 128, .01), (5e-4, 64, .002))],
        "social_attention": [f"{q} --q-batch {b} --lr {lr} --hidden {h} --target-update-episodes {t}"
                             for lr, h, t, b in ((5e-4, 64, 100, 256), (1e-3, 64, 100, 256), (5e-4, 128, 100, 256), (1e-3, 128, 100, 256),
                                                 (5e-4, 64, 50, 128), (1e-3, 64, 50, 128))]}
    arms = {f"{m}_{i}": f"--method {m} {f}" for m, fs in grid.items() for i, f in enumerate(fs)}
    write("OBT", 10, {a: [1100, 1101] for a in arms}, arms, split="val", train_split="tune")


def final():
    best = json.load(open(os.path.join(R, "results/SS/OBT/OBT_look.json")))["chosen"]
    flags = json.load(open(os.path.join(D, "2026-12-24-OBT.json")))["arms"]
    arms = {m: flags[a] for m, a in best.items()}
    for n, first in ((8, 1120), (10, 1160), (12, 1200)):
        s = {a: list(range(first + 10 * i, first + 10 * (i + 1))) for i, a in enumerate(arms)}
        write(f"OB{n}", n, s, arms, external={"MAPS": MAPS[n]}, families=[[["MAPS", a] for a in arms]])


if __name__ == "__main__":
    {"sizes": sizes, "screen": screen, "final": final}[sys.argv[1]]()
