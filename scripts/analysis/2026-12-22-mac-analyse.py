"""Read-out for MR10 (docs/reports/2026-12-22/2026-12-22-preregistration-mac.md); refuses incomplete rounds.

  python scripts/analysis/2026-12-22-mac-analyse.py --plan docs/reports/2026-12-22/2026-12-22-MR10.json

Each contrast [a, b] tests a > b on every endpoint: one-sided seed bootstrap, Holm over all, fixed n.
Writes results/SS/<round>/<round>_look.{json,md}.
"""
import argparse
import importlib.util
import json
import os

import numpy as np

spec = importlib.util.spec_from_file_location(
    "zc", os.path.join(os.path.dirname(os.path.abspath(__file__)), "2026-12-22-zero-control-analyse.py"))
zc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    plan = json.load(open(ap.parse_args().plan))
    rnd, rows = plan["round"], []
    ext = plan.get("external", {})      # arms taken from another round: name -> [round, arm, seeds]
    for e in plan["endpoints"]:
        for a, b in plan["contrasts"]:
            va, vb = (zc.values(*ext.get(x, (rnd, x, plan["seeds"])), e) for x in (a, b))
            d, lo, hi, p = zc.boot(va, vb)
            rows.append({"a": a, "b": b, "endpoint": e, "mean_a": float(np.mean(va)), "mean_b": float(np.mean(vb)),
                         "n": len(va), "n_b": len(vb), "diff": d, "lo": lo, "hi": hi, "p": p})
    for r, ph in zip(rows, zc.holm([r["p"] for r in rows])):
        r["p_holm"], r["significant"] = ph, ph < plan["alpha_one_sided"]
    L = [f"# {rnd} ({plan['layout']}), Mac, one-sided alpha {plan['alpha_one_sided']}, Holm over {len(rows)}", "",
         "| a − b | endpoint | a | b | difference [95% CI] | p Holm | a better? |", "|---|---|---:|---:|---|---:|---|"]
    L += [f"| {r['a']} − {r['b']} | {r['endpoint']} | {r['mean_a']:.3f} | {r['mean_b']:.3f} | {r['diff']:+.3f} "
          f"[{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['p_holm']:.4f} | {'yes' if r['significant'] else 'no'} |" for r in rows]
    base = os.path.join(zc.R, "results/SS", rnd, f"{rnd}_look")
    json.dump({"round": rnd, "rows": rows}, open(base + ".json", "w"), indent=1)
    open(base + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
