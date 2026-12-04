"""Scenario search: confirmatory MAPS-vs-baselines comparison on fresh seeds.

Plan JSON keys: round, layout, seeds, episodes, train_split, evals ("id,all"),
extra_evals {name: "<layout>/<manifest>.csv"} (e.g. a jittered copy of the configs),
arms {name: flags}, primary (the MAPS arm), baselines [arm names], references [arm names].

Per split: mean SR per arm with a seed-bootstrap CI; primary - arm with a seed-bootstrap 95% CI and a
one-sided bootstrap p (P[diff <= 0]); Holm over the baselines within each split (references are
descriptive, no correction).

  python scripts/nightly/ss_confirm.py --plan docs/reports/2026-12-04/ss/C1.json --ncores 9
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


def load(path):
    plan = json.load(open(path))
    out = os.path.join(R, "results", "SS", plan["round"])
    P2.OUT, P2.LOG, P5.OUT = out, os.path.join(out, "pipeline.log"), out
    os.makedirs(out, exist_ok=True)
    return plan, out


def job(plan, out, arm, seed):
    d = os.path.join(out, arm, f"seed_{seed}")
    rc = P5.run_job(d, seed, plan["episodes"], plan.get("train_split", "id"), plan.get("evals", "id,all"),
                    plan["arms"][arm], layout=plan["layout"])
    if rc != 0:
        return rc
    for name, rel in plan.get("extra_evals", {}).items():
        rc = P5.eval_probe(d, os.path.join(R, "eval_manifests", rel), os.path.join(d, f"eval_{name}_trained"),
                           ["--proto-plan", "trained"], layout=plan["layout"]) or rc
    return rc


def splits(plan):
    return plan.get("evals", "id,all").split(",") + list(plan.get("extra_evals", {}))


def per_seed(out, arm, split):
    d = os.path.join(out, arm)
    if not os.path.isdir(d):
        return {}
    res = {}
    for s in sorted(os.listdir(d)):
        v = P5.sr(os.path.join(d, s, f"eval_{split}_trained"))
        if v is not None:
            res[s] = v
    return res


def boot(a, b, B=20000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = rng.choice(a, (B, len(a))).mean(1) - rng.choice(b, (B, len(b))).mean(1)
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), \
        float((d <= 0).mean())


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def analyse(plan, out):
    P_ = plan["primary"]
    res = {"round": plan["round"], "primary": P_, "splits": {}}
    lines = [f"# {plan['round']} confirmatory comparison ({plan['layout']}, primary {P_})", ""]
    for sp in splits(plan):
        arms = {a: per_seed(out, a, sp) for a in plan["arms"]}
        pv = list(arms[P_].values())
        r = {"mean": {a: (float(np.mean(list(v.values()))) if v else None) for a, v in arms.items()},
             "n": {a: len(v) for a, v in arms.items()}, "vs": {}}
        if pv:
            base = [b for b in plan["baselines"] if arms[b]]
            for b in base + [x for x in plan.get("references", []) if arms[x]]:
                r["vs"][b] = dict(zip(("diff", "lo", "hi", "p"), boot(pv, list(arms[b].values()))))
            for b, pa in zip(base, holm([r["vs"][b]["p"] for b in base])):
                r["vs"][b]["p_holm"] = pa
        res["splits"][sp] = r
        lines += [f"## eval_{sp}", "", "| arm | SR (n seeds) | primary − arm [95% CI] | p one-sided | p Holm | sig |",
                  "|---|---:|---|---:|---:|---|"]
        for a in plan["arms"]:
            m = r["mean"][a]
            cell = "–" if m is None else f"{m:.3f} ({r['n'][a]})"
            v = r["vs"].get(a)
            if v:
                ph = v.get("p_holm")
                sig = "yes" if (ph is not None and ph < 0.05) else ("ref" if ph is None else "no")
                lines.append(f"| {a} | {cell} | {v['diff']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] | {v['p']:.4f} | "
                             f"{'–' if ph is None else f'{ph:.4f}'} | {sig} |")
            else:
                lines.append(f"| {a} | {cell} | – | – | – | – |")
        lines.append("")
    json.dump(res, open(os.path.join(out, "analysis.json"), "w"), indent=2)
    open(os.path.join(out, "tables.md"), "w").write("\n".join(lines) + "\n")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--ncores", type=int, default=9)
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args()
    plan, out = load(a.plan)
    P5.NCORES = a.ncores
    P5.PILOT_LAYOUTS = {plan["layout"]: layout_env_vars(plan["layout"])}
    P5.DEADLINE = None
    if not a.analyse_only:
        js = [(arm, s) for s in plan["seeds"] for arm in plan["arms"]]   # seed-major: every arm fills evenly
        P2.log(f"{plan['round']} start: {len(js)} jobs")
        P5.pmap(lambda arm, s: job(plan, out, arm, s), js, False)
        P2.log(f"{plan['round']} jobs done")
    analyse(plan, out)
    if not a.analyse_only:
        open(os.path.join(out, "ROUND_DONE"), "w").write(dt.datetime.now().isoformat())


if __name__ == "__main__":
    main()
