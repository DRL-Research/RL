"""Read-out for BL8 (docs/reports/2026-12-23/2026-12-23-preregistration-bl8.md).

  python scripts/analysis/2026-12-23-bl8-analyse.py --plan docs/reports/2026-12-23/2026-12-23-BL8.json

Final success at 8 cars, main method minus QMIX and CommNet (15 new seeds each). One-sided seed bootstrap, Holm over 2.
The main method is the one chosen by the OL rule, so nothing is read before OL is. Writes results/SS/BL8/BL8_look.{json,md}.
"""
import argparse
import glob
import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("zc", os.path.join(HERE, "2026-12-22-zero-control-analyse.py"))
zc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zc)


def read(plan, main, alpha):
    rows = []
    for e in ("id_12k", "auc_id"):
        m = zc.values(*main, e)
        for arm in plan["arms"]:
            v = zc.values(plan["round"], arm, plan["seeds"], e)
            d, lo, hi, p = zc.boot(m, v)
            rows.append({"arm": arm, "endpoint": e, "main": float(np.mean(m)), "mean": float(np.mean(v)), "n": [len(m), len(v)],
                         "diff": d, "lo": lo, "hi": hi, "p": p, "tested": e == "id_12k"})
    t = [r for r in rows if r["tested"]]
    for r, ph in zip(t, zc.holm([r["p"] for r in t])):
        r["p_holm"], r["significant"] = ph, ph < alpha
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    path = ap.parse_args().plan
    plan = json.load(open(path))
    look = glob.glob(os.path.join(zc.R, "results/SS/OL*/OL_look.json"))
    if not look:
        print("the OL rounds are not read yet, nothing read")
        return
    if json.load(open(look[0]))["accept"]:
        main_ = ("OL8", "maps_order", json.load(open(os.path.join(os.path.dirname(path), "2026-12-23-OL8.json")))["seeds"])
    else:
        main_ = ("C9", "q_both", list(range(120, 130)))
    rows = read(plan, main_, plan["alpha_one_sided"])
    L = [f"# BL8: {main_[0]}/{main_[1]} minus baselines, 8 cars, one-sided alpha {plan['alpha_one_sided']}, Holm over 2", "",
         "| baseline | endpoint | MAPS | baseline | difference [95% CI] | p Holm | significant? |", "|---|---|---:|---:|---|---:|---|"]
    for r in rows:
        L.append(f"| {r['arm']} | {r['endpoint']} | {r['main']:.3f} ({r['n'][0]}) | {r['mean']:.3f} ({r['n'][1]}) | {r['diff']:+.3f} "
                 f"[{r['lo']:+.3f}, {r['hi']:+.3f}] | "
                 + (f"{r['p_holm']:.4f} | {'yes' if r['significant'] else 'no'} |" if r["tested"] else "– | descriptive |"))
    base = os.path.join(zc.R, "results/SS/BL8/BL8_look")
    json.dump({"main": main_[:2], "rows": rows}, open(base + ".json", "w"), indent=1)
    open(base + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
