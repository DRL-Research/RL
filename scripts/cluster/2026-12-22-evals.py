"""Evaluation-only round ER: late and lost messages at 8 and 12 cars, mixed vehicle dynamics, and crash details.

  python scripts/cluster/2026-12-22-evals.py --list               number of tasks, and any missing model
  python scripts/cluster/2026-12-22-evals.py --task K             one model, all its conditions (skips finished ones)
  python scripts/cluster/2026-12-22-evals.py --read               tables (refuses while evaluations are missing)
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
OUT = os.path.join(R, "results/SS/ER")
P = os.path.expanduser(os.environ.get("MAPS_CLONES", "~/projects"))
ROUNDS = {8: ("C9", "RL-seq", range(120, 130), range(120, 125)), 10: ("C7", "RL-qx", range(70, 100), range(70, 100)),
          12: ("C8", "RL-c8", range(100, 120), range(100, 120))}
CRASH, DYN = ("crash", [], {"MAPS_CRASH_DETAIL": "1"}), ("dyn50", [], {"MAPS_DYN_SPREAD": "0.5"})
LATE = [("lat1", ["--z-latency", "1"], {}), ("lat2", ["--z-latency", "2"], {}),
        ("loss25", ["--z-loss-p", "0.25"], {}), ("loss50", ["--z-loss-p", "0.5"], {})]


def tasks():
    out = []
    for n, (rnd, clone, maps, qmix) in ROUNDS.items():
        for arm, seeds in (("q_both", maps), ("qmix", qmix)):
            conds = [CRASH, DYN] + (LATE if arm == "q_both" and n != 10 else [])
            out += [(n, arm, s, os.path.join(P, clone, "results/SS", rnd, arm, f"seed_{s}"), conds) for s in seeds]
    return out


def folder(n, arm, s, cond):
    return os.path.join(OUT, str(n), arm, f"seed_{s}", cond)


def evaluate(n, arm, s, model, cond):
    name, args, extra = cond
    out = folder(n, arm, s, name)
    if os.path.exists(os.path.join(out, "DONE")):
        return 0
    env = {**os.environ, "MAPS_N_CTRL": str(n), "MAPS_N_SLOTS": str(n), "MAPS_POS_RANGE": "200", "MAPS_VEL_RANGE": "30",
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", **extra}
    return subprocess.call([sys.executable, os.path.join(R, "scripts/eval_job.py"), "--run", model, "--manifest",
                            os.path.join(R, f"eval_manifests/SC{n}RW/eval_id.csv"), "--out", out, *args], env=env, cwd=R)


def ci(v, B=20000):
    v = np.asarray(v, float)
    b = np.random.default_rng(0).choice(v, (B, len(v))).mean(1)
    return f"{100 * v.mean():.1f} [{100 * np.percentile(b, 2.5):.1f}, {100 * np.percentile(b, 97.5):.1f}]"


def crash_table(df):
    """Shares of collisions by the turns involved, how the cars met, and when."""
    c = df[df.collision == 1]
    cars = c.crash_cars.map(json.loads)
    turns = cars.map(lambda v: "+".join(sorted(str(x["turn"]) for x in v)) or "unknown")
    d = cars.map(lambda v: min((np.hypot(x["x"], x["y"]) for x in v), default=np.nan))
    ang = cars.map(lambda v: abs(np.angle(np.exp(1j * (v[0]["heading"] - v[1]["heading"])))) if len(v) > 1 else np.nan)
    kind = np.select([ang < np.pi / 6, ang > 5 * np.pi / 6], ["same direction", "head-on"], "crossing or merging")
    when = pd.cut(c.collision_step, [0, 5, 10, 15, 50], labels=["1-5", "6-10", "11-15", "16+"])
    return {"collisions": len(c), "turns": turns.value_counts(normalize=True).round(3).head(8).to_dict(),
            "meeting": pd.Series(kind).value_counts(normalize=True).round(3).to_dict(),
            "step": when.value_counts(normalize=True).round(3).to_dict(), "median_distance_m": float(d.median())}


def read():
    T, lines, res = tasks(), ["# ER: evaluation-only conditions, final models, success % [95% seed bootstrap]", ""], {}
    miss = [folder(n, a, s, c[0]) for n, a, s, _, cs in T for c in cs if not os.path.exists(os.path.join(folder(n, a, s, c[0]), "DONE"))]
    if miss:
        sys.exit(f"{len(miss)} evaluations missing, first: {miss[0]}")
    lines += ["| cars | method | condition | success | seeds |", "|---|---|---|---|---|"]
    for n in ROUNDS:
        for arm in ("q_both", "qmix"):
            mine = [t for t in T if t[0] == n and t[1] == arm]
            for c in mine[0][4]:
                v = [float(pd.read_csv(os.path.join(folder(*t[:3], c[0]), "eval.csv")).success_rate[0]) for t in mine]
                res[f"{n}/{arm}/{c[0]}"] = v
                lines.append(f"| {n} | {arm} | {'none' if c[0] == 'crash' else c[0]} | {ci(v)} | {len(v)} |")
            eps = pd.concat([pd.read_csv(os.path.join(folder(*t[:3], "crash"), "episodes.csv")) for t in mine])
            res[f"{n}/{arm}/taxonomy"] = crash_table(eps)
    lines += ["", "## Collisions", "```", json.dumps({k: v for k, v in res.items() if k.endswith("taxonomy")}, indent=1), "```"]
    json.dump(res, open(os.path.join(OUT, "ER.json"), "w"), indent=1)
    open(os.path.join(OUT, "ER.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--read", action="store_true")
    a = ap.parse_args()
    T = tasks()
    if a.list:
        for t in T:
            if not os.path.exists(os.path.join(t[3], "model.pt")):
                print("missing", t[3], file=sys.stderr)
        print(len(T))
    elif a.read:
        read()
    else:
        n, arm, s, model, conds = T[a.task]
        with ThreadPoolExecutor(a.workers) as ex:
            sys.exit(max(ex.map(lambda c: evaluate(n, arm, s, model, c), conds)))


if __name__ == "__main__":
    main()
