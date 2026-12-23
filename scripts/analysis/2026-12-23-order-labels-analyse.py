"""Read-out for OL8 / OL10 / OL12 (docs/reports/2026-12-23/2026-12-23-preregistration-order-labels.md).

  python scripts/analysis/2026-12-23-order-labels-analyse.py --plan docs/reports/2026-12-23/2026-12-23-OL8.json

The three rounds are one test family, so nothing is computed until all three are complete; the controller of the last
round to finish does it. One-sided seed bootstrap (ss_confirm.boot), Holm over 9, alpha 0.025, fixed n.
Writes results/SS/<round of --plan>/OL_look.{json,md}.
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
TESTS = [("qmix", "auc_id"), ("zero", "auc_id"), ("zero", "id_12k")]      # the nine tests: these three at every car count
DESCRIPTIVE = [("qmix", "id_12k"), ("full_maps", "auc_id"), ("full_maps", "id_12k")]
NAMES = {"qmix": "tuned QMIX", "zero": "no message", "full_maps": "MAPS with scheduler labels"}


def read(plans, alpha):
    rows = []
    for p in plans:
        for tested, pairs in ((True, TESTS), (False, DESCRIPTIVE)):
            for other, e in pairs:
                a, b = zc.values(p["round"], "maps_order", p["seeds"], e), zc.values(*p[other], e)
                d, lo, hi, pv = zc.boot(a, b)
                rows.append({"cars": int(p["round"][2:]), "other": other, "endpoint": e, "maps_order": float(np.mean(a)),
                             "mean": float(np.mean(b)), "n": [len(a), len(b)], "diff": d, "lo": lo, "hi": hi,
                             "tested": tested, "p": pv})
    t = [r for r in rows if r["tested"]]
    for r, ph in zip(t, zc.holm([r["p"] for r in t])):
        r["p_holm"], r["significant"] = ph, ph < alpha
    accept = {}
    for n in sorted({r["cars"] for r in rows}):
        sig = {(r["other"], r["endpoint"]): r["significant"] for r in t if r["cars"] == n}
        accept[n] = sig["qmix", "auc_id"] and (sig["zero", "auc_id"] or sig["zero", "id_12k"])
    return rows, accept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    path = ap.parse_args().plan
    plans = [json.load(open(f)) for f in glob.glob(os.path.join(os.path.dirname(path), "2026-12-23-OL*.json"))]
    plans.sort(key=lambda p: int(p["round"][2:]))
    assert [p["round"] for p in plans] == ["OL8", "OL10", "OL12"]
    left = [f"{p['round']}/{s}" for p in plans for s in p["seeds"]
            if not os.path.exists(os.path.join(zc.R, "results/SS", p["round"], "maps_order", f"seed_{s}", "sr.json"))]
    if left:
        print(f"{len(left)} runs of the family are not finished, nothing read")
        return
    alpha = plans[0]["alpha_one_sided"]
    rows, accept = read(plans, alpha)
    L = [f"# OL: MAPS with arrival-order labels only, one-sided alpha {alpha}, Holm over 9", "",
         "| cars | against | endpoint | MAPS, order only | other | difference [95% CI] | p Holm | significant? |",
         "|---:|---|---|---:|---:|---|---:|---|"]
    for r in rows:
        L.append(f"| {r['cars']} | {NAMES[r['other']]} | {r['endpoint']} | {r['maps_order']:.3f} ({r['n'][0]}) | "
                 f"{r['mean']:.3f} ({r['n'][1]}) | {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | "
                 + (f"{r['p_holm']:.4f} | {'yes' if r['significant'] else 'no'} |" if r["tested"] else "– | descriptive |"))
    ok = all(accept.values())
    L += ["", "Rule met at " + ", ".join(f"{n} cars: {'yes' if v else 'no'}" for n, v in accept.items()) + ".",
          f"Arrival-order labels only become the main method: {'YES' if ok else 'NO'}."]
    base = os.path.join(zc.R, "results/SS", os.path.basename(path)[11:-5], "OL_look")
    json.dump({"rows": rows, "rule_met": accept, "accept": ok}, open(base + ".json", "w"), indent=1)
    open(base + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
