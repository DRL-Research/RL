"""Write 2026-12-22-table-main-results.tex (booktabs) from data/2026-12-22-figure-data.json.

Success, collision and travel time of the final 12k model on eval_id, mean over all committed seeds (descriptive),
and MAPS - baseline on the primary endpoint at the seeds the pre-registered test read (hierarchical bootstrap H1).
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "data", "2026-12-22-figure-data.json")))
NAMES = [("q_both", "MAPS (ours)"), ("qmix", "QMIX"), ("commnet", "CommNet"), ("tarmac", "TarMAC"), ("vdn", "VDN"),
         ("mappo", "MAPPO"), ("ippo", "IPPO"), ("central_ppo", "Central PPO")]
H1 = {(f.split()[0].rstrip("f"), a): v for f, arms in D["analysis"]["H1/h1.json"]["families"].items()
      for a, v in arms.items()}
out = [r"\begin{tabular}{llrrrrl}", r"\toprule",
       r"Cars & Method & Seeds & Success & Collision & Travel & MAPS $-$ method, primary [95\% CI] \\"]
for cars, rounds in ((8, ("C9",)), (10, ("C7", "C7f")), (12, ("C8", "C8f"))):
    out.append(r"\midrule")
    for i, (arm, name) in enumerate(NAMES):
        runs = list(next(D["final"][r][arm] for r in rounds if arm in D["final"][r]).values())
        s, c, t = (np.mean([x[k] for x in runs]) for k in ("success_rate", "collision_rate", "censored_travel_time"))
        if arm == "q_both":
            diff, name, s = "--", rf"\textbf{{{name}}}", rf"\textbf{{{s:.3f}}}"
        else:
            e = H1[(rounds[0], arm)]["auc_id"]
            diff, s = f"${e['diff']:+.3f}$ [${e['lo']:+.3f}$, ${e['hi']:+.3f}$] ({e['n']})", f"{s:.3f}"
        out.append(f"{cars if i == 0 else ''} & {name} & {len(runs)} & {s} & {c:.3f} & {t:.1f} & {diff} \\\\")
out += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(HERE, "2026-12-22-table-main-results.tex"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
