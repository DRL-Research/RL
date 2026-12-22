"""Read-out for MX, training on several car counts (docs/reports/2026-12-22/2026-12-22-preregistration-wave2.md).

  python scripts/analysis/2026-12-22-mixed-analyse.py --plan docs/reports/2026-12-22/2026-12-22-MX.json

Final models, held-out configurations of each car count. Tests: MAPS - QMIX, both trained on 8+10 and tested on 12 (a car
count never seen), and both trained on 8+10+12 at each count. One-sided seed bootstrap, Holm over the four, alpha 0.025,
fixed n. Descriptive: MAPS minus the MAPS trained on the test count only. Writes results/SS/MX/MX_look.{json,md}.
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
SPLIT = {8: "t8", 10: "t10", 12: "id"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    plan = json.load(open(ap.parse_args().plan))
    rnd, seeds = plan["round"], plan["seeds"]

    def get(arm, n):
        v = zc.per_seed(os.path.join(zc.R, "results/SS", rnd), arm, SPLIT[n], seeds)
        if len(v) != len(seeds):
            raise SystemExit(f"{rnd}/{arm} at {n} cars: {len(v)} of {len(seeds)} seeds")
        return list(v.values())
    rows = []
    for mix, n in (("small", 12), ("all", 8), ("all", 10), ("all", 12), ("small", 8), ("small", 10)):
        m, q = get(f"maps_{mix}", n), get(f"qmix_{mix}", n)
        nr, ns = plan["native"][str(n)]
        nat = zc.values(nr, "q_both", ns, "id_12k")
        d, lo, hi, p = zc.boot(m, q)
        rows.append({"train": {"small": "8+10", "all": "8+10+12"}[mix], "test": n, "maps": float(np.mean(m)),
                     "qmix": float(np.mean(q)), "diff": d, "lo": lo, "hi": hi, "p": p, "tested": len(rows) < 4,
                     "native": float(np.mean(nat)), "vs_native": zc.boot(m, nat)[:3]})
    for r, ph in zip(rows[:4], zc.holm([r["p"] for r in rows[:4]])):
        r["p_holm"], r["significant"] = ph, ph < plan["alpha_one_sided"]
    L = [f"# {rnd}: training on several car counts, final success, n = {len(seeds)} seeds per arm", "",
         "| trained on | tested on | MAPS | QMIX | MAPS − QMIX [95% CI] | p Holm | significant? | single-count MAPS | mixed − single [95% CI] |",
         "|---|---:|---:|---:|---|---:|---|---:|---|"]
    for r in rows:
        t = (f"{r['p_holm']:.4f} | {'yes' if r['significant'] else 'no'}") if r["tested"] else "– | descriptive"
        v = r["vs_native"]
        L.append(f"| {r['train']} | {r['test']} | {r['maps']:.3f} | {r['qmix']:.3f} | {r['diff']:+.3f} [{r['lo']:+.3f}, "
                 f"{r['hi']:+.3f}] | {t} | {r['native']:.3f} | {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] |")
    base = os.path.join(zc.R, "results/SS", rnd, f"{rnd}_look")
    json.dump({"round": rnd, "rows": rows}, open(base + ".json", "w"), indent=1)
    open(base + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
