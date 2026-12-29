"""Rounds GA10 and GA12: guided MAPS (MAPS's reward loss plus a copying loss that fades), 6 settings, and the gate.

  python scripts/cluster/2026-12-30-guided-maps.py --plan     writes the two training plans
  python scripts/cluster/2026-12-30-guided-maps.py --read     applies the gate (refuses while a run is missing)

Preregistration: docs/reports/2026-12-30/2026-12-30-preregistration-guided-maps.md. Tuning scenarios and validation episodes only.
The validation under all realistic conditions is part of each plan ("shift_evals"), so there is no separate test step.
"""
import argparse
import json
import os
import sys

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
OUT = os.path.join(R, "docs/reports/2026-12-30")
MIX = [f"mix{d}" for d in range(5)]
G = "--guide-weight {} --guide-final {} --guide-episodes {} --guide-margin {}"
GUIDED = {"guided_0": G.format(1, 0, 6000, 0.1), "guided_1": G.format(1, 0, 12000, 0.1), "guided_2": G.format(0.3, 0, 12000, 0.1),
          "guided_3": G.format(1, 0.1, 6000, 0.1), "guided_4": G.format(1, 0.3, 6000, 0.1), "guided_5": G.format(1, 0.1, 6000, 0.5)}
# round -> layout, seeds, what decides, the reference arm, the points a setting may end below it
ROUNDS = {"GA10": ("SC10RW", range(6600, 6604), MIX, "copy", 1.0), "GA12": ("SC12RW", range(6610, 6614), ["val"], "maps", 2.0)}


def arms(rnd):
    f = lambda day, r: json.load(open(os.path.join(R, f"docs/reports/{day}/{day}-{r}.json")))["arms"]  # noqa: E731
    maps = f("2026-12-26", "RW10")["maps_real"] if rnd == "GA10" else f("2026-12-25", "WT12")["maps_weak"]
    copy = f("2026-12-29", "CR10")["imitate_real"] if rnd == "GA10" else f("2026-12-25", "WT12")["copy_weak"]
    assert sorted(copy.split()) == sorted((maps + " --imitate sched").split())      # the same method as in the paper's rounds
    return {"maps": maps, "copy": copy, **{k: f"{maps} {v}" for k, v in GUIDED.items()}}


def plan():
    for rnd, (layout, seeds, *_) in ROUNDS.items():
        a, seeds = arms(rnd), list(seeds)
        jobs = [(m, s) for s in seeds for m in a]
        shifts = {m: {"manifest": f"{layout}/eval_val.csv", "args": ["--world", "mix", "--world-draw", m[3:]]} for m in MIX} if rnd == "GA10" else {}
        p = {"round": rnd, "layout": layout, "episodes": 12000, "train_split": "tune", "evals": "val", "snapshot_at": [2000, 4000, 8000],
             "snapshot_evals": ["val"], "shift_evals": shifts, "screen": True, "arms": a, "arm_seeds": {m: seeds for m in a}, "seeds": seeds,
             "cpu_pin": "Gil's Mac only (all arms); never pooled with cluster runs", "analyse": "scripts/cluster/2026-12-30-guided-maps.py",
             "shards": [jobs[k:k + 2] for k in range(0, len(jobs), 2)]}
        json.dump(p, open(os.path.join(OUT, f"2026-12-30-{rnd}.json"), "w"), indent=1)
        print(rnd, len(jobs), "runs", len(p["shards"]), "shards")


def score(sr):
    return 100 * float(sr["sr"] if isinstance(sr, dict) else sr)


def gate(table):
    """table: round -> arm -> success per seed (points). Returns the chosen setting, its room to the limits, and whether it passes."""
    room = {}
    for g in GUIDED:
        room[g] = min(np.mean(table[r][g]) - np.mean(table[r][ref]) + limit for r, (_, _, _, ref, limit) in ROUNDS.items())
    best = max(room, key=room.get)
    return best, room, bool(room[best] >= -1e-9)


def read(root):
    table, gone, notes = {}, [], []
    for rnd, (_, seeds, splits, *_) in ROUNDS.items():
        table[rnd] = {}
        for m in arms(rnd):
            rows = []
            for s in seeds:
                f = os.path.join(root, rnd, m, f"seed_{s}", "sr.json")
                d = json.load(open(f)) if os.path.exists(f) else {}
                if any(d.get(k) is None for k in [*splits, "val"]):
                    gone.append(f)
                    continue
                rows.append((np.mean([score(d[k]) for k in splits]), score(d["val"])))
            table[rnd][m] = [r[0] for r in rows]
            notes.append((rnd, m, rows))
    if gone:
        sys.exit(f"{len(gone)} runs are missing or not evaluated, e.g. {gone[0]}; nothing is read")
    best, room, ok = gate(table)
    lines = ["# Guided MAPS: the gate (validation episodes, 4 seeds per arm)", "",
             "| round | arm | deciding success | per seed | without disturbances |", "|---|---|---:|---|---:|"]
    lines += [f"| {r} | {m} | {np.mean([x[0] for x in v]):.1f} | {', '.join(f'{x[0]:.1f}' for x in v)} | {np.mean([x[1] for x in v]):.1f} |" for r, m, v in notes]
    lines += ["", "Room to the limits (points; the smaller of the two rounds): " + ", ".join(f"{k} {v:+.1f}" for k, v in room.items()),
              "", f"Chosen setting: {best} (`{GUIDED[best]}`). Gate: {'PASS' if ok else 'FAIL'}"]
    res = {"table": table, "room": room, "chosen": best, "flags": GUIDED[best], "pass": ok}
    os.makedirs(os.path.join(root, "GA"), exist_ok=True)
    json.dump(res, open(os.path.join(root, "GA", "gate.json"), "w"), indent=1)
    open(os.path.join(root, "GA", "gate.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--read", action="store_true")
    a = ap.parse_args()
    if a.plan:
        plan()
    elif a.read:
        read(os.path.join(R, "results/SS"))
