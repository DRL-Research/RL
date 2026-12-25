"""Read-out for the rounds of docs/reports/2026-12-25/: preregistration-message-equal-seeds and preregistration-double-old-fleets.

  python scripts/analysis/2026-12-25-equal-seeds-analyse.py --plan docs/reports/2026-12-25/2026-12-25-MC10.json

Every method uses all the seeds that the plan lists for it under "sources". Final and average success are separate families. One-sided
seed bootstrap and Welch t-test, each with Holm; significant only if both are below alpha. Writes results/SS/<round>/<round>_look.{json,md}.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    plan = json.load(open(ap.parse_args().plan))
    rows = []
    described = plan.get("described", [])     # endpoints reported without a test
    for e in plan.get("endpoints", ["id_12k", "auc_id"]) + described:
        r2.zc.CPS.setdefault(e, [e])          # any other name is one evaluation split, e.g. lat2
        val = {a: np.concatenate([r2.zc.values(*s, e) for s in src]) for a, src in plan["sources"].items()}
        for fam in plan["families"]:
            fr = [r2.row(f"{a} − {b}", e, val[a], val[b], True) | {"p_welch": float(
                ttest_ind(val[a], val[b], equal_var=False, alternative="greater").pvalue)} for a, b in fam]
            for r, h, w in zip(fr, r2.zc.holm([r["p"] for r in fr]), r2.zc.holm([r["p_welch"] for r in fr])):
                r.update(p_holm=float(h), p_welch_holm=float(w), significant=None if e in described else bool(max(h, w) < plan["alpha_one_sided"]))
            rows += fr
    lines = [f"# {plan['round']} ({plan['layout']}), one-sided alpha {plan['alpha_one_sided']}", "",
             "| a − b | endpoint | a (n) | b (n) | difference [95% CI] | p Holm, bootstrap | p Holm, Welch | significant? |",
             "|---|---|---:|---:|---|---:|---:|---|"]
    lines += [f"| {r['what']} | {r['endpoint']} | {r['a']:.3f} ({r['n'][0]}) | {r['b']:.3f} ({r['n'][1]}) | {r['diff']:+.3f} "
              f"[{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['p_holm']:.4f} | {r['p_welch_holm']:.4f} | { {True: 'yes', False: 'no', None: 'not tested'}[r['significant']]} |" for r in rows]
    base = os.path.join(r2.SS, plan["round"], f"{plan['round']}_look")
    json.dump({"round": plan["round"], "rows": rows}, open(base + ".json", "w"), indent=1)
    open(base + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
