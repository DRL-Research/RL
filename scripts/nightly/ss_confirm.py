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
import claims  # noqa: E402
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


def write_sr(plan, d):
    """Small per-job conclusion file (committed in place of the eval CSVs)."""
    res = {sp: P5.sr(os.path.join(d, f"eval_{sp}_trained")) for sp in splits(plan)}
    json.dump(res, open(os.path.join(d, "sr.json"), "w"), indent=2)


def job(plan, out, arm, seed):
    d = os.path.join(out, arm, f"seed_{seed}")
    rc = job_inner(plan, out, arm, seed, d)
    if rc == 0:
        write_sr(plan, d)
    return rc


def job_inner(plan, out, arm, seed, d):
    for k, v in plan.get("env", {}).items():   # TXp: e.g. MAPS_MODEL_SLOTS=12 (padded-row Master)
        os.environ[k] = str(v)
    if plan.get("snapshot_at"):   # C7: keep weights at these episodes (train_baseline.py MAPS_SNAPSHOT_AT)
        os.environ["MAPS_SNAPSHOT_AT"] = ",".join(str(e) for e in plan["snapshot_at"])
    rc = P5.run_job(d, seed, plan["episodes"], plan.get("train_split", "id"), plan.get("evals", "id,all"),
                    plan["arms"][arm], layout=plan["layout"])
    if rc != 0:
        return rc
    for name, rel in plan.get("extra_evals", {}).items():
        rc = P5.eval_probe(d, os.path.join(R, "eval_manifests", rel), os.path.join(d, f"eval_{name}_trained"),
                           ["--proto-plan", "trained"], layout=plan["layout"]) or rc
    # C7: snapshot evals (eval_<split>_s<ep>_trained) and eval-time robustness shifts on the final model
    # (eval_<name>_trained); each shift = {"manifest", "args" (eval_job flags), "env" (extra env vars)}.
    for ep in plan.get("snapshot_at", []):
        for sp in plan.get("snapshot_evals", ["id"]):
            rc = eval_run(plan, os.path.join(d, f"snap_{ep}"), f"{plan['layout']}/eval_{sp}.csv",
                          os.path.join(d, f"eval_{sp}_s{ep}_trained"), [], {}) or rc
    for name, sh in plan.get("shift_evals", {}).items():
        rc = eval_run(plan, d, sh["manifest"], os.path.join(d, f"eval_{name}_trained"), sh.get("args", []),
                      sh.get("env", {})) or rc
    return rc


def eval_run(plan, run_dir, rel_manifest, ev_out, args, extra_env):
    """scripts/eval_job.py with per-call env vars (no shared os.environ edits across parallel jobs)."""
    import subprocess
    if os.path.exists(os.path.join(ev_out, "DONE")):
        return 0
    if not os.path.exists(os.path.join(run_dir, "model.pt")):
        P2.log(f"FAIL eval {os.path.relpath(ev_out, R)}: no model.pt in {run_dir}")
        return 1
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", **P5.PILOT_LAYOUTS.get(plan["layout"], {}),
           **{k: str(v) for k, v in extra_env.items()}}
    with open(ev_out + ".log", "w") as f:
        rc = subprocess.call([P5.PY, os.path.join(R, "scripts/eval_job.py"), "--run", run_dir, "--manifest",
                              os.path.join(R, "eval_manifests", rel_manifest), "--out", ev_out] + list(args),
                             stdout=f, stderr=subprocess.STDOUT, env=env, cwd=R)
    if rc != 0:
        P2.log(f"FAIL eval {os.path.relpath(ev_out, R)} rc={rc}")
    return rc


def splits(plan):
    return (plan.get("evals", "id,all").split(",") + list(plan.get("extra_evals", {}))
            + [f"{sp}_s{ep}" for ep in plan.get("snapshot_at", []) for sp in plan.get("snapshot_evals", ["id"])]
            + list(plan.get("shift_evals", {})))


def per_seed(out, arm, split, seeds=None):
    """SR per seed; reads eval.csv, else the committed sr.json. seeds: restrict to these (a look)."""
    d = os.path.join(out, arm)
    if not os.path.isdir(d):
        return {}
    res = {}
    for s in sorted(os.listdir(d)):
        if seeds is not None and s not in {f"seed_{x}" for x in seeds}:
            continue
        v = P5.sr(os.path.join(d, s, f"eval_{split}_trained"))
        if v is None and os.path.exists(os.path.join(d, s, "sr.json")):
            v = json.load(open(os.path.join(d, s, "sr.json"))).get(split)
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


def analyse(plan, out, look=None):
    """look=n: use only the first n plan seeds (sequential look); writes analysis_look{n}.json / tables_look{n}.md."""
    P_ = plan["primary"]
    seeds = plan["seeds"][:look] if look else None
    res = {"round": plan["round"], "primary": P_, "look_n": look, "seeds": seeds, "splits": {}}
    title = f" — look n={look} (seeds {seeds[0]}–{seeds[-1]})" if look else ""
    lines = [f"# {plan['round']} confirmatory comparison ({plan['layout']}, primary {P_}){title}", ""]
    for sp in splits(plan):
        arms = {a: per_seed(out, a, sp, seeds) for a in plan["arms"]}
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
    sfx = f"_look{look}" if look else ""
    json.dump(res, open(os.path.join(out, f"analysis{sfx}.json"), "w"), indent=2)
    open(os.path.join(out, f"tables{sfx}.md"), "w").write("\n".join(lines) + "\n")
    return res


def speedups(rnd):
    """What cluster-speedups.txt switches on for this round: a line is '<round> fast', '<round> claims' or '<round> fast claims'."""
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cluster-speedups.txt")
    rows = [line.split("#")[0].split() for line in open(f)] if os.path.exists(f) else []
    return {word for r in rows if r and r[0] == rnd for word in r[1:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--ncores", type=int, default=9)
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--look", type=int, help="analyse only the first N plan seeds (sequential look)")
    ap.add_argument("--shard", type=int, help="run only plan['shards'][K] ([arm, seed] pairs); no analysis")
    a = ap.parse_args()
    plan, out = load(a.plan)
    if a.shard is not None:   # per-shard log so parallel sessions never share a file
        P2.LOG = os.path.join(out, f"pipeline_shard{a.shard:02d}.log")
    P5.NCORES = a.ncores
    P5.PILOT_LAYOUTS = {plan["layout"]: layout_env_vars(plan["layout"])}
    P5.DEADLINE = None
    if not a.analyse_only:
        js = [(arm, s) for s in plan["seeds"] for arm in plan["arms"]]   # seed-major: every arm fills evenly
        if a.shard is not None:
            js = [tuple(j) for j in plan["shards"][a.shard]]
        P2.log(f"{plan['round']} start: {len(js)} jobs")
        on = speedups(plan["round"])
        if "fast" in on:
            os.environ["MAPS_FAST_SIM"] = "1"       # inherited by every training and evaluation of this task
        P2.log(f"{plan['round']} speedups: {sorted(on)}")
        if "claims" in on and a.shard is not None and claims.me():   # a cluster task: when its own runs are done it takes unstarted ones of this plan
            ran = claims.run_all(js, [r for sh in plan["shards"] for r in sh], claims.Claims(out, claims.me(), log=P2.log),
                                 lambda r: P5.gated(job, plan, out, *r), P2.log)
            js = list(ran)
        else:
            P5.pmap(lambda arm, s: job(plan, out, arm, s), js, False)
        P2.log(f"{plan['round']} jobs done")
        if a.shard is not None:
            bad = [j for j in js if not os.path.exists(os.path.join(out, j[0], f"seed_{j[1]}", "sr.json"))]
            if bad:
                P2.log(f"shard {a.shard}: FAILED jobs {bad}")
            sys.exit(1 if bad else 0)
    analyse(plan, out, a.look)
    if not a.analyse_only:
        open(os.path.join(out, "ROUND_DONE"), "w").write(dt.datetime.now().isoformat())


if __name__ == "__main__":
    main()
