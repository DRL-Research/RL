"""Read-outs for the eval-only plans pre-registered 2026-12-17 (SS_PLAN "R8, R9 and C7z").

  # robustness shifts on 8 and 12 cars (C9R, C8R): q_both - QMIX per shift, Holm over the plan's shifts
  python scripts/analysis/robust_analyse.py --plan docs/reports/2026-12-04/ss/C8R.json
  # eval-time z interventions on C7's q_both models (C7z): trained - intervention, paired by seed, Holm over all
  python scripts/analysis/robust_analyse.py --plan docs/reports/2026-12-04/ss/C7z.json

Both use the 12 000-episode models' eval_<name>_trained/eval.csv (or the committed sr.json) and alpha 0.025, one-sided.
"between" (C8R / C9R): ss_confirm.boot over seeds, independent arms (same as C7's robustness family).
"paired" (C7z): per-seed difference id - <intervention> on the same model, one-sided bootstrap of its mean vs 0.
Writes results/SS/<round>/<plan name>.{json,md}.
"""
import argparse
import json
import os
import sys

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
sys.path.insert(0, os.path.join(R, "scripts", "nightly"))
from ss_confirm import boot, holm, per_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    a = ap.parse_args()
    plan = json.load(open(a.plan))
    name = os.path.splitext(os.path.basename(a.plan))[0]
    out = os.path.join(R, "results/SS", plan["round"])
    mode = plan["readout"]["mode"]
    shifts = plan["readout"].get("splits", list(plan["shift_evals"]))
    seeds = plan["readout"]["seeds"]          # {arm: [seeds]}
    rows, ps = [], []
    if mode == "between":
        A, Bn = plan["readout"]["arms"]
        for s in shifts:
            x = per_seed(out, A, s, seeds[A])
            y = per_seed(out, Bn, s, seeds[Bn])
            if len(x) < len(seeds[A]) or len(y) < len(seeds[Bn]):
                sys.exit(f"{s}: {len(x)}/{len(seeds[A])} {A}, {len(y)}/{len(seeds[Bn])} {Bn} seeds complete")
            d, lo, hi, p = boot(list(x.values()), list(y.values()))
            rows.append({"shift": s, A: float(np.mean(list(x.values()))), Bn: float(np.mean(list(y.values()))),
                         "n": [len(x), len(y)], "diff": d, "lo": lo, "hi": hi, "p": p})
            ps.append(p)
        hdr = f"| shift | {A} | {Bn} | n | {A} − {Bn} [95% CI] | p | p Holm | significant? |"
    else:
        (A,) = plan["readout"]["arms"]
        base = per_seed(out, A, "id", seeds[A])
        for s in shifts:
            x = per_seed(out, A, s, seeds[A])
            if len(x) < len(seeds[A]):
                sys.exit(f"{s}: {len(x)}/{len(seeds[A])} seeds complete")
            dd = [base[k] - x[k] for k in x]
            d, lo, hi, p = boot(dd, [0.0] * len(dd))
            rows.append({"shift": s, "trained": float(np.mean([base[k] for k in x])), "intervention": float(np.mean(list(x.values()))),
                         "n": len(x), "diff": d, "lo": lo, "hi": hi, "p": p})
            ps.append(p)
        hdr = "| intervention | trained | with intervention | n | trained − intervention [95% CI] | p | p Holm | significant? |"
    lines = [f"# {name} ({plan['layout']})", "", hdr, "|---|---:|---:|---|---|---:|---:|---|"]
    for r, ph in zip(rows, holm(ps)):
        r["p_holm"], r["sig"] = ph, ph < 0.025
        v = list(r.values())
        lines.append(f"| {r['shift']} | {v[1]:.3f} | {v[2]:.3f} | {r['n']} | {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | "
                     f"{r['p']:.4f} | {ph:.4f} | {'yes' if ph < 0.025 else 'no'} |")
    json.dump({"plan": name, "mode": mode, "rows": rows}, open(os.path.join(out, f"{name}.json"), "w"), indent=1)
    open(os.path.join(out, f"{name}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
