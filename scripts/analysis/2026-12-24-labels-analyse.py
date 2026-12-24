"""Read-out for LB10 and LB12 (docs/reports/2026-12-24/2026-12-24-preregistration-labels.md).

  python scripts/analysis/2026-12-24-labels-analyse.py --plan docs/reports/2026-12-24/2026-12-24-LB10.json

The main method minus each arm, all trained with both label types: one-sided seed bootstrap, Holm over the round, alpha 0.025,
fixed n. Each arm minus no message and minus tuned QMIX is descriptive. Writes results/SS/<round>/<round>_look.{json,md}.
"""
import argparse
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("r2", os.path.join(HERE, "2026-12-23-round2-analyse.py"))
r2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r2)
ENDPOINTS = ("auc_id", "id_12k")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    plan = json.load(open(ap.parse_args().plan))
    rnd, n = plan["round"], int(plan["round"][2:])
    val = {(a, e): r2.zc.values(rnd, a, s, e) for a, s in plan["arm_seeds"].items() for e in ENDPOINTS}
    ref = {e: r2.zc.values(*plan["reference"], e) for e in ENDPOINTS}
    rows = [r2.row(f"MAPS − {a}", e, ref[e], val[a, e], True) for a in plan["arm_seeds"] for e in ENDPOINTS]
    for r, ph in zip(rows, r2.zc.holm([r["p"] for r in rows])):
        r["p_holm"], r["significant"] = ph, ph < plan["alpha_one_sided"]
    for a in plan["arm_seeds"]:
        for e in ENDPOINTS:
            for name, (r, arm, s) in (("no message", r2.ZERO[n]), ("QMIX", r2.QMIX[n])):
                rows.append(r2.row(f"{a} − {name}", e, val[a, e], r2.zc.values(r, arm, list(s), e), False))
    L = [f"# {rnd} ({plan['layout']}): every arm trained with both label types, one-sided alpha {plan['alpha_one_sided']}, "
         f"Holm over {sum(r['tested'] for r in rows)}", "",
         "| a − b | endpoint | a (n) | b (n) | difference [95% CI] | p Holm | significant? |", "|---|---|---:|---:|---|---:|---|"]
    for r in rows:
        L.append(f"| {r['what']} | {r['endpoint']} | {r['a']:.3f} ({r['n'][0]}) | {r['b']:.3f} ({r['n'][1]}) | {r['diff']:+.3f} "
                 f"[{r['lo']:+.3f}, {r['hi']:+.3f}] | "
                 + (f"{r['p_holm']:.4f} | {'yes' if r['significant'] else 'no'} |" if r["tested"] else "– | descriptive |"))
    base = os.path.join(r2.SS, rnd, f"{rnd}_look")
    json.dump({"round": rnd, "rows": rows}, open(base + ".json", "w"), indent=1)
    open(base + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
