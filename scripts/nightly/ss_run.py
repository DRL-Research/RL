"""Scenario search (branch scenario-search): generic job runner + gate analysis.

A round is a JSON plan (docs/reports/2026-12-04/ss/<round>.json) listing arms
{name: flags}, layouts, seeds, episodes and splits. Jobs run through pipeline5's
machine-wide slot gate (counts train_*/eval_job processes), so other sessions' jobs
share the cores instead of oversubscribing them.

  python scripts/nightly/ss_run.py --plan docs/reports/2026-12-04/ss/R1.json --ncores 9
  python scripts/nightly/ss_run.py --plan ... --analyse-only
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline2 as P2  # noqa: E402
import pipeline5 as P5  # noqa: E402

R = P2.R
sys.path.insert(0, R)
from src.experiment.scenario_registry import layout_env_vars  # noqa: E402


def load(plan_path):
    plan = json.load(open(plan_path))
    out = os.path.join(R, "results", "SS", plan["round"])
    P2.OUT, P2.LOG = out, os.path.join(out, "pipeline.log")
    P5.OUT = out
    os.makedirs(out, exist_ok=True)
    return plan, out


def jobs_of(plan, out):
    seeds = plan["seeds"]
    js = []
    # seed-major inside each layout so every layout's gate fills in evenly
    for L in plan["layouts"]:
        for s in seeds:
            for arm, flags in plan["arms"].items():
                js.append((os.path.join(out, L, arm, f"seed_{s}"), s, L, flags))
    return js


def run_one(plan, job):
    d, s, L, flags = job
    return P5.run_job(d, s, plan["episodes"], plan.get("train_split", "tune"),
                      plan.get("eval", "val"), flags, layout=L)


def per_seed(out, L, arm, split):
    d = os.path.join(out, L, arm)
    if not os.path.isdir(d):
        return []
    vals = []
    for s in sorted(os.listdir(d)):
        v = P5.sr(os.path.join(d, s, f"eval_{split}_trained"))
        if v is not None:
            vals.append(v)
    return vals


def analyse(plan, out):
    split = plan.get("eval", "val").split(",")[0]
    gate = plan.get("gate", {})
    res = {"round": plan["round"], "split": split, "layouts": {}}
    for L in plan["layouts"]:
        arms = {a: per_seed(out, L, a, split) for a in plan["arms"]}
        r = {"per_seed": arms, "mean": {a: (float(np.mean(v)) if v else None) for a, v in arms.items()}}
        if gate:
            own = [a for a in gate["own"] if arms.get(a)]
            priv = [a for a in gate["priv"] if arms.get(a)]
            if own and priv:
                bo = max(own, key=lambda a: np.mean(arms[a]))
                bp = max(priv, key=lambda a: np.mean(arms[a]))
                g = P5.boot_diff_ci(arms[bp], arms[bo])
                r.update(best_own=bo, best_priv=bp, own_sr=float(np.mean(arms[bo])), priv_sr=float(np.mean(arms[bp])),
                         gap=g[0], gap_ci=[g[1], g[2]],
                         G3=bool(g[0] >= gate["G3"] and g[1] > 0), G4=bool(np.mean(arms[bo]) <= gate["G4"]))
                r["pass"] = bool(r["G3"] and r["G4"])
        res["layouts"][L] = r
    json.dump(res, open(os.path.join(out, "analysis.json"), "w"), indent=2, default=float)
    lines = [f"# {plan['round']} ({split}) auto-table", "",
             "| layout | " + " | ".join(plan["arms"]) + " | best own | best priv | gap [95% CI] | G3 | G4 | pass |",
             "|---|" + "---:|" * len(plan["arms"]) + "---|---|---|---|---|---|"]
    for L, r in res["layouts"].items():
        cells = [("%.3f (%d)" % (r["mean"][a], len(r["per_seed"][a])) if r["mean"][a] is not None else "–")
                 for a in plan["arms"]]
        if "gap" in r:
            tail = f"{r['best_own']} | {r['best_priv']} | {r['gap']:+.3f} [{r['gap_ci'][0]:+.3f}, {r['gap_ci'][1]:+.3f}] | {r['G3']} | {r['G4']} | **{r['pass']}**"
        else:
            tail = "– | – | – | – | – | –"
        lines.append(f"| {L} | " + " | ".join(cells) + " | " + tail + " |")
    open(os.path.join(out, "tables.md"), "w").write("\n".join(lines) + "\n")
    P2.log("analysis written")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--ncores", type=int, default=9)
    ap.add_argument("--deadline", default="")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    plan, out = load(a.plan)
    P5.NCORES = a.ncores
    P5.PILOT_LAYOUTS = {L: layout_env_vars(L) for L in plan["layouts"]}   # set once: threads share it
    P5.DEADLINE = dt.datetime.fromisoformat(a.deadline) if a.deadline else None
    if not a.analyse_only:
        js = jobs_of(plan, out)
        P2.log(f"{plan['round']} start: {len(js)} jobs, ncores {a.ncores}")
        if a.dry_run:
            for j in js[:: max(1, len(js) // 12)]:
                print("would run", os.path.relpath(j[0], out), j[3])
            print(len(js), "jobs")
            return
        P5.pmap(lambda *j: run_one(plan, j), js, False)
        P2.log(f"{plan['round']} jobs done")
    analyse(plan, out)
    if not a.analyse_only:   # interim analyses must not signal completion
        open(os.path.join(out, "ROUND_DONE"), "w").write(dt.datetime.now().isoformat())


if __name__ == "__main__":
    main()
