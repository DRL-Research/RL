"""Scenario search: confirmatory MAPS-vs-baselines comparison on fresh seeds.

Plan JSON keys: round, layout, seeds, episodes, train_split, evals ("id,all"),
extra_evals {name: "<layout>/<manifest>.csv"} (e.g. a jittered copy of the configs),
arms {name: flags}, primary (the MAPS arm), baselines [arm names], references [arm names].

Optional keys: looks [n, ...], alpha_one_sided {n: threshold} (sequential rule), alpha (fixed-n rounds,
default 0.05), analysis_seeds (seed order for looks when extension seeds live in another plan, e.g. C4).

Per split, primary - arm (test "welch", the default since 12-12): one-sided Welch t-test p, two-sided 95%
Welch CI, probability of improvement P(primary seed > arm seed) (ties count 1/2), and the seed-bootstrap
CI as a robustness column; Holm over the baselines within each split (references are descriptive, no
correction). The "sig" column applies the plan's threshold for this look. Welch outputs are written to
analysis_welch[_look{n}].json / tables_welch[_look{n}].md.

--test boot reproduces the original pre-registered statistic (one-sided seed-bootstrap p = P[diff <= 0])
and writes the legacy analysis[_look{n}].json / tables[_look{n}].md. It was replaced on 12-12 because in
simulation it gives ~10% false positives under the sequential rule where 2.5% is intended (SS_PLAN,
"Statistical test revision").

  python scripts/nightly/ss_confirm.py --plan docs/reports/2026-12-04/ss/C1.json --ncores 9
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np
from scipy import stats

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


def welch(a, b):
    """primary a vs arm b: diff, two-sided 95% Welch CI, one-sided p (H1: mean a > mean b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = float(a.mean() - b.mean())
    if len(a) < 2 or len(b) < 2:
        return d, float("nan"), float("nan"), float("nan")
    if a.var(ddof=1) + b.var(ddof=1) == 0:   # no spread at all: the sign decides
        return d, d, d, (0.0 if d > 0 else 1.0)
    r = stats.ttest_ind(a, b, equal_var=False, alternative="greater")
    ci = stats.ttest_ind(a, b, equal_var=False).confidence_interval(0.95)
    return d, float(ci.low), float(ci.high), float(r.pvalue)


def p_improve(a, b):
    """Probability of improvement: P(random primary seed > random arm seed), ties 1/2 (Agarwal et al. 2021)."""
    a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[None, :]
    return float(((a > b) + 0.5 * (a == b)).mean())


def threshold(plan, look):
    """One-sided significance threshold for p_Holm at this look (sequential rounds) or for a fixed-n round."""
    al = plan.get("alpha_one_sided")
    if al:
        n = look or max(plan.get("looks", [len(plan["seeds"])]))
        return float(al.get(str(n), al[max(al, key=int)]))
    return float(plan.get("alpha", 0.05))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def analyse(plan, out, look=None, test="welch"):
    """look=n: use only the first n seeds (sequential look). test: welch (default) or boot (original)."""
    P_ = plan["primary"]
    order = plan.get("analysis_seeds", plan["seeds"])
    seeds = order[:look] if look else None
    thr = threshold(plan, look)
    res = {"round": plan["round"], "primary": P_, "look_n": look, "seeds": seeds, "test": test,
           "threshold_p_holm": thr, "splits": {}}
    title = f" — look n={look} (seeds {seeds[0]}–{seeds[-1]})" if look else ""
    tname = "one-sided Welch t-test" if test == "welch" else "one-sided seed bootstrap (original statistic)"
    lines = [f"# {plan['round']} confirmatory comparison ({plan['layout']}, primary {P_}){title}", "",
             f"Test: {tname}; Holm over {len(plan['baselines'])} baselines; significant if p Holm < {thr:g}.", ""]
    for sp in splits(plan):
        arms = {a: per_seed(out, a, sp, seeds) for a in plan["arms"]}
        pv = list(arms[P_].values())
        r = {"mean": {a: (float(np.mean(list(v.values()))) if v else None) for a, v in arms.items()},
             "n": {a: len(v) for a, v in arms.items()}, "vs": {}}
        if pv:
            base = [b for b in plan["baselines"] if arms[b]]
            for b in base + [x for x in plan.get("references", []) if arms[x]]:
                bv = list(arms[b].values())
                bd, blo, bhi, bp = boot(pv, bv)
                if test == "welch":
                    d, lo, hi, p = welch(pv, bv)
                    r["vs"][b] = {"diff": d, "lo": lo, "hi": hi, "p": p, "p_improve": p_improve(pv, bv),
                                  "boot_lo": blo, "boot_hi": bhi, "boot_p": bp}
                else:
                    r["vs"][b] = {"diff": bd, "lo": blo, "hi": bhi, "p": bp}
            for b, pa in zip(base, holm([r["vs"][b]["p"] for b in base])):
                r["vs"][b]["p_holm"] = pa
                r["vs"][b]["sig"] = bool(pa < thr)
            r["all_baselines_sig"] = bool(base) and all(r["vs"][b]["sig"] for b in base) \
                and len(base) == len(plan["baselines"])
        res["splits"][sp] = r
        if test == "welch":
            lines += [f"## eval_{sp}", "", "| arm | SR (n seeds) | primary − arm [Welch 95% CI] | p one-sided | "
                      "p Holm | sig | P(improve) | bootstrap 95% CI |", "|---|---:|---|---:|---:|---|---:|---|"]
        else:
            lines += [f"## eval_{sp}", "", "| arm | SR (n seeds) | primary − arm [95% CI] | p one-sided | p Holm | sig |",
                      "|---|---:|---|---:|---:|---|"]
        for a in plan["arms"]:
            m = r["mean"][a]
            cell = "–" if m is None else f"{m:.3f} ({r['n'][a]})"
            v = r["vs"].get(a)
            if v:
                ph = v.get("p_holm")
                sig = ("yes" if v["sig"] else "no") if ph is not None else "ref"
                row = (f"| {a} | {cell} | {v['diff']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] | {v['p']:.4f} | "
                       f"{'–' if ph is None else f'{ph:.4f}'} | {sig} |")
                if test == "welch":
                    row += f" {v['p_improve']:.2f} | [{v['boot_lo']:+.3f}, {v['boot_hi']:+.3f}] |"
                lines.append(row)
            else:
                lines.append(f"| {a} | {cell} | – | – | – | – |" + (" – | – |" if test == "welch" else ""))
        lines += ["", f"All {len(plan['baselines'])} baselines significant on eval_{sp}: "
                  f"{'yes' if r.get('all_baselines_sig') else 'no'}", ""]
    sfx = ("_welch" if test == "welch" else "") + (f"_look{look}" if look else "")
    json.dump(res, open(os.path.join(out, f"analysis{sfx}.json"), "w"), indent=2)
    open(os.path.join(out, f"tables{sfx}.md"), "w").write("\n".join(lines) + "\n")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--ncores", type=int, default=9)
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--look", type=int, help="analyse only the first N plan seeds (sequential look)")
    ap.add_argument("--test", choices=["welch", "boot"], default="welch",
                    help="welch (default since 12-12) or boot (the original pre-registered statistic)")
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
        P5.pmap(lambda arm, s: job(plan, out, arm, s), js, False)
        P2.log(f"{plan['round']} jobs done")
        if a.shard is not None:
            bad = [j for j in js if not os.path.exists(os.path.join(out, j[0], f"seed_{j[1]}", "sr.json"))]
            if bad:
                P2.log(f"shard {a.shard}: FAILED jobs {bad}")
            sys.exit(1 if bad else 0)
    analyse(plan, out, a.look, a.test)
    if not a.analyse_only:
        open(os.path.join(out, "ROUND_DONE"), "w").write(dt.datetime.now().isoformat())


if __name__ == "__main__":
    main()
