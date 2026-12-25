"""Read-out for DS10C, DS12C, OBT and OB8 / OB10 / OB12 (docs/reports/2026-12-24/2026-12-24-preregistration-sizes-old-baselines.md).

  python scripts/analysis/2026-12-24-sizes-old-baselines-analyse.py --plan docs/reports/2026-12-24/2026-12-24-DS10C.json

Test rounds: one-sided seed bootstrap and one-sided Welch t-test, each with Holm inside every family; a difference counts as
significant only if both are below alpha. OBT: validation success of every setting, and the best setting per method.
Writes results/SS/<round>/<round>_look.{json,md}.
"""
import argparse
import importlib.util
import json
import os

import numpy as np
from scipy.stats import ttest_ind

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("r2", os.path.join(HERE, "2026-12-23-round2-analyse.py"))
r2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r2)
CPS = ["val_s2000", "val_s4000", "val_s8000", "val"]


def screen(plan):
    rows = []
    for a, s in plan["arm_seeds"].items():
        v = np.array([r2.split(plan["round"], a, sp, s) for sp in CPS])          # (checkpoint, seed)
        rows.append({"arm": a, "avg": float(v.mean()), "final": float(v[-1].mean()), "seeds": v.mean(0).tolist()})
    chosen = {}
    for r in sorted(rows, key=lambda r: (-r["avg"], -r["final"])):
        chosen.setdefault(r["arm"].rsplit("_", 1)[0], r["arm"])
    L = ["| setting | validation, average | validation, final | chosen |", "|---|---:|---:|---|"]
    L += [f"| {r['arm']} | {r['avg']:.3f} | {r['final']:.3f} | {'yes' if r['arm'] in chosen.values() else ''} |" for r in rows]
    return {"round": plan["round"], "rows": rows, "chosen": chosen}, L


def tests(plan):
    where = {a: [plan["round"], a, s] for a, s in plan["arm_seeds"].items()} | plan["external"]
    val = {(a, e): r2.zc.values(*w, e) for a, w in where.items() for e in ("auc_id", "id_12k")}
    rows = []
    for k, fam in enumerate(plan["families"]):
        fr = [r2.row(f"{a} − {b}", e, val[a, e], val[b, e], True) | {"family": k, "p_welch": float(
            ttest_ind(val[a, e], val[b, e], equal_var=False, alternative="greater").pvalue)}
            for a, b in fam for e in ("auc_id", "id_12k")]
        for r, h, w in zip(fr, r2.zc.holm([r["p"] for r in fr]), r2.zc.holm([r["p_welch"] for r in fr])):
            r["p_holm"], r["p_welch_holm"] = h, w
            r["significant"] = max(h, w) < plan["alpha_one_sided"]
        rows += fr
    L = ["| a − b | endpoint | a (n) | b (n) | difference [95% CI] | p Holm, bootstrap | p Holm, Welch | significant? |",
         "|---|---|---:|---:|---|---:|---:|---|"]
    L += [f"| {r['what']} | {r['endpoint']} | {r['a']:.3f} ({r['n'][0]}) | {r['b']:.3f} ({r['n'][1]}) | {r['diff']:+.3f} "
          f"[{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['p_holm']:.4f} | {r['p_welch_holm']:.4f} | {'yes' if r['significant'] else 'no'} |"
          for r in rows]
    return {"round": plan["round"], "rows": rows}, L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    plan = json.load(open(ap.parse_args().plan))
    res, L = screen(plan) if plan["round"] == "OBT" or plan.get("screen") else tests(plan)
    base = os.path.join(r2.SS, plan["round"], f"{plan['round']}_look")
    json.dump(res, open(base + ".json", "w"), indent=1)
    text = "\n".join([f"# {plan['round']} ({plan['layout']}), one-sided alpha {plan['alpha_one_sided']}", ""] + L) + "\n"
    open(base + ".md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
