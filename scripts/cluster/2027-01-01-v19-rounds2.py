"""Second batch for the comments on v19 (docs/reports/2027-01-01/2027-01-01-preregistration-v19-rounds2.md). Gil's Mac only, after the first batch.

  GRR12   grid of one-way lanes, 12 cars, realistic conditions: copying with and without the message, MAPS, QMIX, central control
  MXS     one model for 8, 10 and 12 cars, no disturbances: MAPS, copying, central control, QMIX, CommNet
  GRI12   the grid without disturbances: MAPS with both labels and with the yield label only, copying, central control, QMIX
  LW12    weight of the label losses, 12 cars, no disturbances (described only)

  python scripts/cluster/2027-01-01-v19-rounds2.py --plan
  python scripts/cluster/2027-01-01-v19-rounds2.py --test GRR12 --workers W
  python scripts/cluster/2027-01-01-v19-rounds2.py --missing GRR12
  python scripts/cluster/2027-01-01-v19-rounds2.py --read ROUND        (refuses while anything is missing)
  python scripts/cluster/2027-01-01-v19-rounds2.py --run               detached: waits for the first batch, then trains, tests, reads and pushes
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
spec = importlib.util.spec_from_file_location("rounds", os.path.join(R, "scripts/cluster/2027-01-01-v19-rounds.py"))
first = importlib.util.module_from_spec(spec)
spec.loader.exec_module(first)
more, rw, DAY, STATE = first.more, first.rw, first.DAY, first.STATE

G = {**more._S, "n": 12, "layout": "GR12RW", "new": None}
GRID = {"GRR12": {**G, "arms": ("imitate_real", "imitate_zero", "maps_yield", "qmix_real", "central_yield"), "seeds": range(7300, 7320)}}
more.ROUNDS.update(GRID)
more.GAPS.update(GRID)
SEEDS = {"GRR12": range(7300, 7320), "MXS": range(7320, 7340), "GRI12": range(7340, 7360), "LW12": range(7360, 7370)}
ORDER = list(SEEDS)
SIZES = {"usual patterns": {8: "t8", 10: "t10", 12: "id"}, "new patterns": {8: "n8", 10: "n10", 12: "n12"}}
WEIGHTS = (0.1, 0.3, 1, 3, 10)


def plan_path(r):
    return os.path.join(DAY, f"2027-01-01-{r}.json")


def plans():
    g = json.load(open(os.path.join(R, "docs/reports/2026-12-29/2026-12-29-GRID.json")))["arms"]
    main = json.load(open(os.path.join(R, "docs/reports/2026-12-25/2026-12-25-MC12.json")))
    swap = lambda a: a.replace("--aux-target both", "--aux-target sched")  # noqa: E731
    assert main["arms"]["q_both"] == g["q_both"] and swap(g["q_both"]) != g["q_both"] and swap(g["central_q"]) != g["central_q"]
    full, cp = rw.WORLD + rw.CHANNEL, " --imitate sched"
    mix = " --mix-layouts SC8RW,SC10RW,SC12RW"
    size = lambda n: {"env": {"MAPS_TRANSFER": "1", "MAPS_N_CTRL": str(n), "MAPS_N_SLOTS": str(n)}}  # noqa: E731
    shifts = {"t8": {"manifest": "SC8RW/eval_id.csv", **size(8)}, "t10": {"manifest": "SC10RW/eval_id.csv", **size(10)}, "n8": {"manifest": "SC8NRW/eval_all.csv", **size(8)},
              "n10": {"manifest": "SC10NRW/eval_all.csv", **size(10)}, "n12": {"manifest": "SC12NRW/eval_all.csv"}}
    base = {k: main[k] for k in ("episodes", "train_split", "evals", "snapshot_at", "snapshot_evals")}
    out = {
        "GRR12": ("GR12RW", {"imitate_real": g["q_both"] + full + cp, "imitate_zero": g["q_both"] + full + cp + " --z-override zero", "maps_yield": swap(g["q_both"]) + full,
                             "qmix_real": g["qmix"] + rw.WORLD, "central_yield": swap(g["central_q"]) + full}, {}),
        "MXS": ("SC12RW", {"maps": g["q_both"] + mix, "imitate": g["q_both"] + cp + mix, "central_q": g["central_q"] + mix, "qmix": g["qmix"] + mix, "commnet": g["commnet"] + mix},
                {"episodes": 12000, "snapshot_at": [], "shift_evals": shifts}),
        "GRI12": ("GR12RW", {"maps_yield": swap(g["q_both"]), "maps_both": g["q_both"], "imitate": g["q_both"] + cp, "central_yield": swap(g["central_q"]), "qmix": g["qmix"]}, {}),
        "LW12": ("SC12RW", {f"w{w:g}": g["q_both"].replace("--master-aux 1.0", f"--master-aux {w:g}") for w in WEIGHTS}, {}),
    }
    for r, (layout, arms, extra) in out.items():
        seeds = list(SEEDS[r])
        jobs = [(a, s) for s in seeds for a in arms]
        p = {**base, **extra, "round": r, "layout": layout, "arms": arms, "seeds": seeds, "arm_seeds": {a: seeds for a in arms}, "alpha_one_sided": rw.ALPHA,
             "analyse": "scripts/cluster/2027-01-01-v19-rounds2.py", "families": [], "sources": {}, "cpu_pin": "Gil's Mac only; never pooled with cluster runs",
             "shards": [jobs[k:k + 2] for k in range(0, len(jobs), 2)]}
        json.dump(p, open(plan_path(r), "w"), indent=1)
        print(r, layout, len(jobs), "runs", len(p["shards"]), "shards")


def scores(r, arm, split):
    f = [os.path.join(R, "results/SS", r, arm, f"seed_{s}", "sr.json") for s in SEEDS[r]]
    bad = [x for x in f if not os.path.exists(x) or split not in json.load(open(x))]
    if bad:
        sys.exit(f"{len(bad)} results are missing, e.g. {bad[0]} ({split}); nothing is read")
    return np.array([json.load(open(x))[split] for x in f])


def read_grr12():
    import pandas as pd
    left = more.missing("GRR12")
    if left:
        sys.exit(f"{len(left)} evaluations are missing; nothing is read")
    cond, ms = more.conditions("GR12RW", None), more.models("GRR12")
    csv = lambda m, s, c, d: pd.read_csv(os.path.join(more.folder("GRR12", m, s, c, d), "episodes.csv"))  # noqa: E731
    rw.scores = lambda m, c: np.array([np.concatenate([csv(m, s, c, d).success.to_numpy() for d in range(cond[c][3])]) for mm, s, _, cs in ms if mm == m and c in cs], float)
    rw.templates = lambda c: np.tile(pd.factorize(csv("scheduler", 0, c, 0).scenario_id.astype(str).str.split(":").str[1])[0], cond[c][3])
    rng, res, lines, names = np.random.default_rng(0), {}, ["# GRR12: the grid in realistic conditions, 12 cars, 20 seeds", ""], list(GRID["GRR12"]["arms"])
    for name, pairs in (("copying", [("imitate_real", "scheduler"), ("imitate_real", "imitate_zero")]), ("reward", [("maps_yield", "qmix_real"), ("maps_yield", "central_yield")])):
        res[name] = first.family([rw.compare("mix", a, b, rng) for a, b in pairs])
        lines += [f"## Family: {name} (one-sided, alpha {rw.ALPHA}, Holm over 2)", "", *rw.table(res[name], True), ""]
    rest = [rw.compare("mix", a, b, rng) for a, b in (("maps_yield", "scheduler"), ("maps_yield", "imitate_real"), ("qmix_real", "scheduler"), ("central_yield", "scheduler"))]
    rest += [rw.compare("ideal", a, "scheduler", rng) for a in names]
    res["described"], res["per_seed"] = rest, {c: {m: rw.scores(m, c).mean(1).tolist() for m in ["scheduler", *names]} for c in ("mix", "ideal")}
    first.finish("GRR12", res, lines + ["## Everything else (described, no tests)", "", *rw.table(rest, False)])


def table(x):
    return ["| method | success |", "|---|---:|"] + [f"| {a} | {100 * v.mean():.1f} ± {100 * v.std(ddof=1):.1f} |" for a, v in x.items()] + [""]


def read_sr(r):
    rng, arms, res, lines = np.random.default_rng(0), list(json.load(open(plan_path(r)))["arms"]), {}, []
    row = lambda x, a, b, t="": {"what": f"{t}{a} - {b}", **first.contrast(x[a], x[b], False, rng)}  # noqa: E731
    if r == "MXS":
        lines = ["# MXS: one model for 8, 10 and 12 cars, no disturbances, 20 seeds", ""]
        for name, splits in SIZES.items():
            by = {n: {a: scores(r, a, s) for a in arms} for n, s in splits.items()}
            by["average"] = {a: np.mean([by[n][a] for n in splits], 0) for a in arms}
            fam = first.family([row(by["average"], "maps", b) for b in ("qmix", "central_q", "commnet")])
            rest = [row(x, "maps", b, f"{n}: ") for n, x in by.items() for b in arms[1:] if n != "average" or b == "imitate"]
            lines += [f"## {name}", "", "| method | " + " | ".join(map(str, by)) + " |", "|---|" + "---:|" * len(by)]
            lines += [f"| {a} | " + " | ".join(f"{100 * x[a].mean():.1f} ± {100 * x[a].std(ddof=1):.1f}" for x in by.values()) + " |" for a in arms]
            lines += ["", f"Tests on the average of the three sizes (one-sided, alpha {rw.ALPHA}, Holm over 3)", "", *first.table(fam, True), "", "Described, no tests", "", *first.table(rest, False), ""]
            res[name] = {"tests": fam, "described": rest, "per_seed": {str(n): {a: v.tolist() for a, v in x.items()} for n, x in by.items()}}
    else:
        x = {a: scores(r, a, "id") for a in arms}
        res["per_seed"] = {a: v.tolist() for a, v in x.items()}
        lines = [f"# {r}: " + ("the grid without disturbances, 12 cars, 20 seeds" if r == "GRI12" else "weight of the label losses, 12 cars, 10 seeds (described only)"), "", *table(x)]
        if r == "GRI12":
            fam = first.family([row(x, "maps_yield", b) for b in ("qmix", "central_yield")])
            rest = [row(x, a, b) for a, b in (("maps_yield", "maps_both"), ("maps_yield", "imitate"), ("imitate", "qmix"), ("imitate", "central_yield"))]
            lines += [f"## Tests (one-sided, alpha {rw.ALPHA}, Holm over 2)", "", *first.table(fam, True), "", "## Described, no tests", "", *first.table(rest, False)]
            res.update(tests=fam, described=rest)
    first.finish(r, res, lines)


def read(r):
    read_grr12() if r == "GRR12" else read_sr(r)


def trained(r):
    p = json.load(open(plan_path(r)))
    return all(os.path.exists(os.path.join(R, "results/SS", r, a, f"seed_{s}", "JOB_DONE")) for a, ss in p["arm_seeds"].items() for s in ss)


def first_batch_busy():
    """True while the first batch still trains, or its tests without training are still running or about to start (at most 12 h)."""
    alive = lambda name: subprocess.run(["pgrep", "-f", name], capture_output=True).returncode == 0  # noqa: E731
    if alive("2027-01-01-v19-rounds.py --detached") or alive("scripts/nightly/mac_queue.py"):
        return True
    done = all(first.trained(r) for r in ("TQ", "F14", *first.REAL))
    return done and alive("2027-01-01-v19-tests.py --detached")


def run(workers):
    quiet = 0
    while quiet < 3:          # three quiet looks in a row, so that the pause between training and testing does not count
        quiet = 0 if first_batch_busy() else quiet + 1
        time.sleep(120)
    print(time.strftime("%d %b %H:%M"), "the first batch is over, training", flush=True)
    shards = [f"docs/reports/2027-01-01/2027-01-01-{r}.json:0-{len(json.load(open(plan_path(r)))['shards']) - 1}" for r in ORDER]
    q = subprocess.Popen([sys.executable, "scripts/nightly/mac_queue.py", "--ncores", "9", *shards], cwd=R, env={**os.environ, "MAPS_PY": sys.executable})
    me, left, tries = os.path.abspath(__file__), list(ORDER), dict.fromkeys(ORDER, 0)
    while left:
        ended = q.poll() is not None
        for r in [r for r in left if trained(r)]:
            print(time.strftime("%d %b %H:%M"), r, "trained", flush=True)
            bad = r in GRID and subprocess.call(["nice", "-n", "5", sys.executable, me, "--test", r, "--workers", str(workers)], cwd=R)
            if not bad and not subprocess.call([sys.executable, me, "--read", r], cwd=R):
                first.push(r, os.environ["BRANCH"])
                left.remove(r)
            else:
                tries[r] += 1
                print(r, "FAILED, attempt", tries[r], flush=True)
                if tries[r] == 3:
                    left.remove(r)
        if ended and not any(trained(r) for r in left):
            print("queue ended, never trained:", left, flush=True)
            break
        time.sleep(60)
    q.wait()
    print(time.strftime("%d %b %H:%M"), "finished", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for x in ("plan", "run", "detached"):
        ap.add_argument("--" + x, action="store_true")
    for x in ("test", "missing"):
        ap.add_argument("--" + x, choices=tuple(GRID))
    ap.add_argument("--read", choices=ORDER)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.plan:
        plans()
    elif a.test:
        sys.exit(first.test(a.test, a.workers))
    elif a.missing:
        print(len(more.missing(a.missing)), "of", len(more.evaluations(a.missing)), "missing")
    elif a.read:
        read(a.read)
    elif a.detached:
        run(a.workers)
    elif a.run:
        assert os.environ.get("BRANCH"), "set BRANCH"
        p = subprocess.Popen(["caffeinate", "-dims", sys.executable, os.path.abspath(__file__), "--detached", "--workers", str(a.workers)], cwd=R,
                             stdin=subprocess.DEVNULL, start_new_session=True, stdout=open(os.path.join(STATE, "v19rounds2.out"), "a"), stderr=subprocess.STDOUT)
        print("started, pid", p.pid)
