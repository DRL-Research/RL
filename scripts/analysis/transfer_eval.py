"""Car-count transfer (TX): evaluate trained models on a layout with a different number of cars.

Plan: docs/reports/2026-12-04/ss/TX.json. Every task = (source round, arm, seed, target layout):
the source run's final model (results/SS/<round>/<arm>/seed_<s>/model.pt, read from the plan's
``src_roots``) is evaluated with scripts/eval_job.py on <target>/eval_id.csv and eval_all.csv, in a
process whose MAPS_N_CTRL / MAPS_N_SLOTS / clip are the TARGET layout's and MAPS_TRANSFER=1
(src.baseline.common._build_transfer_learner: execution nets only; the attention Master keeps its
trained rows and the env's rows are zero-padded up to them).

  python scripts/analysis/transfer_eval.py --plan TX.json --list                 # tasks and shards
  python scripts/analysis/transfer_eval.py --plan TX.json --shard K              # run shard K (1 CPU)
  python scripts/analysis/transfer_eval.py --plan TX.json --analyse --family down  # tests

Outputs: results/SS/TX/<round>/<arm>/seed_<s>/eval_<target>_<split>/ (eval.csv, DONE) and sr.json
{"<target>_<split>": SR} per model dir.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
sys.path.insert(0, R)
sys.path.insert(0, os.path.join(R, "scripts", "nightly"))
from src.experiment.scenario_registry import layout_env_vars  # noqa: E402

OUT = os.path.join(R, "results", "SS", "TX")
PY = sys.executable


def tasks(plan):
    """Deterministic task list: (family, transfer name, round, arm, seed, target)."""
    out = []
    for fam, trs in plan["families"].items():
        for tr in trs:
            for arm, (rnd, seeds) in tr["models"].items():
                for s in seeds:
                    out.append((fam, tr["name"], rnd, arm, int(s), tr["target"]))
    return out


def shards(plan):
    """Chunks of tasks_per_shard tasks, never mixing families (family order as in the plan)."""
    k, out = int(plan.get("tasks_per_shard", 10)), []
    for fam in plan["families"]:
        ts = [t for t in tasks(plan) if t[0] == fam]
        out += [ts[i:i + k] for i in range(0, len(ts), k)]
    return out


def src_dir(plan, rnd, arm, seed):
    root = plan["src_roots"].get(rnd, os.path.join(R, "results", "SS", rnd))
    return os.path.join(os.path.expanduser(root), arm, f"seed_{seed}")


def sr_of(ev):
    import pandas as pd
    p = os.path.join(ev, "eval.csv")
    return float(pd.read_csv(p)["success_rate"].iloc[0]) if os.path.exists(p) else None


def run_task(plan, t):
    fam, name, rnd, arm, seed, target = t
    run = src_dir(plan, rnd, arm, seed)
    d = os.path.join(OUT, rnd, arm, f"seed_{seed}")
    os.makedirs(d, exist_ok=True)
    if not os.path.exists(os.path.join(run, "model.pt")):
        print(f"FAIL {t}: no model.pt in {run}", flush=True)
        return 1
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "MAPS_TRANSFER": "1",
           **layout_env_vars(target)}
    env.pop("MAPS_MODEL_SLOTS", None)   # taken from the checkpoint
    rc = 0
    res = json.load(open(os.path.join(d, "sr.json"))) if os.path.exists(os.path.join(d, "sr.json")) else {}
    for sp in plan.get("splits", ["id", "all"]):
        ev = os.path.join(d, f"eval_{target}_{sp}")
        if not os.path.exists(os.path.join(ev, "DONE")):
            with open(ev + ".log", "w") as f:
                r = subprocess.call([PY, os.path.join(R, "scripts", "eval_job.py"), "--run", run, "--manifest",
                                     os.path.join(R, "eval_manifests", target, f"eval_{sp}.csv"), "--out", ev],
                                    stdout=f, stderr=subprocess.STDOUT, env=env, cwd=R)
            if r:
                print(f"FAIL {t} split {sp} rc={r} (log {ev}.log)", flush=True)
                rc = r
                continue
        res[f"{target}_{sp}"] = sr_of(ev)
    json.dump(res, open(os.path.join(d, "sr.json"), "w"), indent=2)
    print(f"done {t}: {res}", flush=True)
    return rc


def native(rnd, arm, seeds, key="id"):
    vals = []
    for s in seeds:
        p = os.path.join(R, "results", "SS", rnd, arm, f"seed_{s}", "sr.json")
        if os.path.exists(p) and json.load(open(p)).get(key) is not None:
            vals.append(json.load(open(p))[key])
    return vals


def analyse(plan, fam):
    from ss_confirm import boot, holm
    split = plan["primary_split"]
    comp = plan["comparator_arm"]
    rows, ps = [], []
    for tr in plan["families"][fam]:
        tgt = tr["target"]

        def get(arm):
            rnd, seeds = tr["models"][arm]
            ps_ = [os.path.join(OUT, rnd, arm, f"seed_{s}", "sr.json") for s in seeds]
            vals = [json.load(open(p)).get(f"{tgt}_{split}") if os.path.exists(p) else None for p in ps_]
            return [v for v in vals if v is not None], len(seeds)

        q, nq = get(comp)
        for arm in tr["models"]:
            if arm == comp:
                continue
            b, nb = get(arm)
            if len(q) < nq or len(b) < nb:
                rows.append({"transfer": tr["name"], "arm": arm, "n": [len(q), len(b)], "status": "incomplete"})
                continue
            d, lo, hi, p = boot(q, b)
            rows.append({"transfer": tr["name"], "arm": arm, "q_both": float(np.mean(q)), "arm_sr": float(np.mean(b)),
                         "n": [len(q), len(b)], "diff": d, "lo": lo, "hi": hi, "p": p})
            ps.append(len(rows) - 1)
        nat = tr.get("native")
        if nat and q:
            nv = native(nat["round"], comp, nat["seeds"], nat.get("key", "id"))
            if nv:
                d, lo, hi, _ = boot(q, nv)
                rows.append({"transfer": tr["name"], "arm": f"transfer cost vs native {nat['round']} {comp}",
                             "native": float(np.mean(nv)), "q_both": float(np.mean(q)), "n": [len(q), len(nv)],
                             "diff": d, "lo": lo, "hi": hi, "descriptive": True})
    complete = all(r.get("status") != "incomplete" for r in rows)
    if ps:
        for i, ph in zip(ps, holm([rows[i]["p"] for i in ps])):
            rows[i]["p_holm"] = ph
            rows[i]["significant"] = bool(complete and ph < plan["alpha_one_sided"])
    res = {"family": fam, "complete": complete, "alpha": plan["alpha_one_sided"], "split": split, "rows": rows}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f"analysis_{fam}.json"), "w"), indent=2)
    lines = [f"# TX transfer, family {fam} (eval_{split} of the target layout, 12k models)", "",
             "| transfer | arm | q_both | arm | n | q_both − arm [95% CI] | p | p Holm | significant? |",
             "|---|---|---:|---:|---|---|---:|---:|---|"]
    for r in rows:
        if r.get("status"):
            lines.append(f"| {r['transfer']} | {r['arm']} | | | {r['n']} | incomplete | | | |")
        elif r.get("descriptive"):
            lines.append(f"| {r['transfer']} | {r['arm']} | {r['q_both']:.3f} | {r['native']:.3f} | {r['n']} | "
                         f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | – | – | descriptive |")
        else:
            lines.append(f"| {r['transfer']} | {r['arm']} | {r['q_both']:.3f} | {r['arm_sr']:.3f} | {r['n']} | "
                         f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['p']:.4f} | {r['p_holm']:.4f} | "
                         f"{'yes' if r.get('significant') else 'no'} |")
    open(os.path.join(OUT, f"tables_{fam}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--shard", type=int)
    ap.add_argument("--family", help="with --analyse: only this family")
    ap.add_argument("--analyse", action="store_true")
    a = ap.parse_args()
    plan = json.load(open(a.plan))
    if a.analyse:
        for fam in ([a.family] if a.family else plan["families"]):
            analyse(plan, fam)
        return
    sh = shards(plan)
    if a.list:
        for k, s in enumerate(sh):
            print(k, s[0][0], len(s), s[0][1:5], "...")
        print(f"{len(tasks(plan))} tasks, {len(sh)} shards")
        return
    bad = sum(run_task(plan, t) != 0 for t in sh[a.shard])
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
