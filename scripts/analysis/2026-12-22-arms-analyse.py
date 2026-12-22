"""Read-out for SZ10, AB10 and RV10 (docs/reports/2026-12-22/2026-12-22-preregistration-wave2.md).

  python scripts/analysis/2026-12-22-arms-analyse.py --plan docs/reports/2026-12-22/2026-12-22-SZ10.json

C7 q_both (30 seeds) - arm on auc_id and id_12k. One-sided seed bootstrap (ss_confirm.boot), Holm over arms x endpoints,
alpha 0.025, fixed n. With a noninferiority margin: the arm is as good as MAPS within the margin if the 95% CI of the gap
stays below it. Refuses to run on incomplete rounds. Writes results/SS/<round>/<round>_look.{json,md}.
"""
import argparse
import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("zc", os.path.join(HERE, "2026-12-22-zero-control-analyse.py"))
zc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    plan = json.load(open(ap.parse_args().plan))
    rnd, c, alpha, margin = plan["round"], plan["comparator"], plan["alpha_one_sided"], plan.get("noninferiority_margin")
    rows = []
    for e in plan["endpoints"]:
        ref = zc.values(c["round"], c["arm"], c["seeds"], e)
        for arm in plan["arms"]:
            v = zc.values(rnd, arm, plan["seeds"], e)
            d, lo, hi, p = zc.boot(ref, v)
            rows.append({"arm": arm, "endpoint": e, "maps": float(np.mean(ref)), "mean": float(np.mean(v)),
                         "n": [len(ref), len(v)], "diff": d, "lo": lo, "hi": hi, "p": p,
                         "noninferior": None if margin is None else hi < margin})
    for r, ph in zip(rows, zc.holm([r["p"] for r in rows])):
        r["p_holm"], r["significant"] = ph, ph < alpha
    L = [f"# {rnd} ({plan['layout']}): full MAPS minus each arm, one-sided alpha {alpha}, Holm over {len(rows)}", "",
         "| arm | endpoint | MAPS | arm | MAPS − arm [95% CI] | p Holm | MAPS better? |"
         + (f" within {margin:g} of MAPS? |" if margin else ""), "|---|---|---:|---:|---|---:|---|" + ("---|" if margin else "")]
    for r in rows:
        L.append(f"| {r['arm']} | {r['endpoint']} | {r['maps']:.3f} ({r['n'][0]}) | {r['mean']:.3f} ({r['n'][1]}) | "
                 f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['p_holm']:.4f} | {'yes' if r['significant'] else 'no'} |"
                 + (f" {'yes' if r['noninferior'] else 'not shown'} |" if margin else ""))
    base = os.path.join(zc.R, "results/SS", rnd, f"{rnd}_look")
    json.dump({"round": rnd, "rows": rows}, open(base + ".json", "w"), indent=1)
    open(base + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
