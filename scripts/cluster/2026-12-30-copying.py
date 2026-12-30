"""Rounds IZ12, IZ10, IZD10: copying the scheduler with and without the message, realistic conditions, new seeds.

  python scripts/cluster/2026-12-30-copying.py --plan
  python scripts/cluster/2026-12-30-copying.py --test IZD10 --workers W      (same for --missing, --read; --read refuses while a test is missing)

Preregistration: docs/reports/2026-12-30/2026-12-30-preregistration-copying.md. Conditions, tests and scheduler are those of 2026-12-26-realistic-more.py.
"""
import argparse
import importlib.util
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
spec = importlib.util.spec_from_file_location("realistic_more", os.path.join(R, "scripts/cluster/2026-12-26-realistic-more.py"))
more = importlib.util.module_from_spec(spec)
spec.loader.exec_module(more)
rw, ARMS = more.rw, ("imitate_real", "imitate_zero")
# round -> the round whose copying arm has the same training command
SRC = {"IZ12": ("2026-12-27", "IMR12"), "IZ10": ("2026-12-29", "CR10"), "IZD10": ("2026-12-29", "CRD10")}
MINE = {"IZ12": {**more._S, "n": 12, "layout": "SC12RW", "new": "SC12NRW", "arms": ARMS, "seeds": range(7000, 7020)},
        "IZ10": {**more._S, "arms": ARMS, "seeds": range(7020, 7040)}, "IZD10": {**more._D, "arms": ARMS, "seeds": range(7040, 7060)}}
more.ROUNDS.update(MINE)
more.GAPS.update(MINE)          # evaluates the mix, ideal conditions and new patterns only


def plan():
    for rnd, (day, src) in SRC.items():
        old, c = json.load(open(os.path.join(R, f"docs/reports/{day}/{day}-{src}.json"))), MINE[rnd]
        seeds, copy = list(c["seeds"]), old["arms"]["imitate_real"]
        arms = {"imitate_real": copy, "imitate_zero": copy + " --z-override zero"}
        jobs = [(a, s) for s in seeds for a in arms]
        p = {**{k: old[k] for k in ("episodes", "train_split", "evals", "snapshot_at", "snapshot_evals")}, "round": rnd, "layout": c["layout"], "arms": arms,
             "seeds": seeds, "arm_seeds": {a: seeds for a in arms}, "alpha_one_sided": rw.ALPHA, "analyse": "scripts/cluster/2026-12-30-copying.py",
             "families": [], "sources": {}, "cpu_pin": "Gil's Mac only (both arms); never pooled with cluster runs",
             "shards": [jobs[k:k + 2] for k in range(0, len(jobs), 2)]}
        assert old["layout"] == c["layout"]
        json.dump(p, open(os.path.join(R, f"docs/reports/2026-12-30/2026-12-30-{rnd}.json"), "w"), indent=1)
        print(rnd, len(jobs), "runs", len(p["shards"]), "shards")


def read(rnd):
    if more.missing(rnd):
        sys.exit(f"{len(more.missing(rnd))} evaluations are missing; nothing is read")
    cond, ms = more.conditions(MINE[rnd]["layout"], MINE[rnd]["new"]), more.models(rnd)
    csv = lambda m, s, c, d: pd.read_csv(os.path.join(more.folder(rnd, m, s, c, d), "episodes.csv"))  # noqa: E731
    rw.scores = lambda m, c: np.array([np.concatenate([csv(m, s, c, d).success.to_numpy() for d in range(cond[c][3])]) for mm, s, _, cs in ms if mm == m and c in cs], float)
    rw.templates = lambda c: np.tile(pd.factorize(csv("scheduler", 0, c, 0).scenario_id.astype(str).str.split(":").str[1])[0], cond[c][3])
    rng, res = np.random.default_rng(0), {}
    lines = [f"# {rnd}: copying the scheduler in realistic conditions, {MINE[rnd]['n']} cars, {MINE[rnd]['layout']}", ""]
    for name, c in (("primary", "mix"), ("secondary", "new_patterns_mix")):
        if c not in cond:
            continue
        rows = [rw.compare(c, "imitate_real", b, rng) for b in ("scheduler", "imitate_zero")]
        for r, hb, ht in zip(rows, rw.holm([r["p_boot"] for r in rows]), rw.holm([r["p_t"] for r in rows])):
            r.update(h_boot=hb, h_t=ht, significant=bool(hb < rw.ALPHA and ht < rw.ALPHA))
        res[name] = rows
        lines += [f"## {name} family (one-sided, alpha {rw.ALPHA}, Holm over {len(rows)})", "", *rw.table(rows, True), ""]
    res["described"] = [rw.compare("ideal", "imitate_real", b, rng) for b in ("scheduler", "imitate_zero")]
    res["described"] += [rw.compare(c, "imitate_zero", "scheduler", rng) for c in cond if c in ("mix", "ideal", "new_patterns_mix")]
    lines += ["## Everything else (described, no tests)", "", *rw.table(res["described"], False)]
    root = os.path.join(R, "results/SS", rnd + "T")
    json.dump(res, open(os.path.join(root, f"{rnd}T.json"), "w"), indent=1)
    open(os.path.join(root, f"{rnd}T.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    for x in ("test", "missing", "read"):
        ap.add_argument("--" + x, choices=tuple(MINE))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.plan:
        plan()
    elif a.test:
        absent = [t[2] for t in more.models(a.test) if t[2] and not os.path.exists(os.path.join(t[2], "model.pt"))]
        if absent:
            sys.exit(f"{len(absent)} models are missing, e.g. {absent[0]}")
        with ThreadPoolExecutor(a.workers) as ex:
            sys.exit(max(ex.map(lambda t: more.evaluate(a.test, t), more.missing(a.test)), default=0))
    elif a.missing:
        print(len(more.missing(a.missing)), "of", len(more.evaluations(a.missing)), "missing")
    elif a.read:
        read(a.read)
