"""E5 table: rule baselines (Wilson CIs over episodes) vs learners (mean ± sd over seeds), from
per-episode eval files. Writes docs/reports/2026-12-04/e5/e5_table.{json,md}.

  python scripts/analysis/e5_table.py
"""
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
sys.path.insert(0, os.path.join(_REPO, "scripts", "evaluation"))
from eval_rules import att_own_successes  # noqa: E402

R = os.path.join(_REPO, "results")
SB = "/Users/gil/PycharmProjects/RL-sb/results"
OUT = os.path.join(_REPO, "docs", "reports", "2026-12-04", "e5")

RULES = {"AIM/FCFS (rule)": "fcfs", "Fixed-time light (rule)": "traffic_light", "IDM (rule, re-run)": "idm"}
# column -> (layout, split, {learner row: glob of seed eval dirs})
COLS = {
    "SC eval_id": ("SC", "eval_id", "P5/F4", {
        "VDN": "vdn", "QMIX": "qmix", "MAPPO": "mappo", "IPPO": "ippo", "VDN-full": "vdn_full",
        "MAPS-Q, z = 0": "maps_q3_zero_z", "MAPS-Q (ours)": "maps_q3"}),
    "SC eval_all": ("SC", "eval_all", "P5/F4", None),
    "SCH eval_id": ("SCH", "eval_id", "P6/SCH", {
        "VDN": "vdn", "QMIX": "qmix", "MAPPO": "mappo", "IPPO": "ippo", "VDN-full": "vdn_full",
        "MAPS-Q, z = 0": "maps_q3_zero_z", "MAPS-Q (ours)": "maps_q3"}),
    "SCH eval_all": ("SCH", "eval_all", "P6/SCH", None),
    "SCH-egof eval_id (P10)": ("SCH", "eval_id", "P10", {
        "VDN": "vdn", "VDN-full": "vdn_full", "VDN-priv": "vdn_priv", "TarMAC": "tarmac",
        "MAPS-Q, z = 0": "C_zero_z", "MAPS-Q (ours)": "M2_plain"}),
    "SCH-egof eval_all (P10)": ("SCH", "eval_all", "P10", None),
}
for k, (lay, sp, src, rows) in list(COLS.items()):
    if rows is None:
        COLS[k] = (lay, sp, src, COLS[k.replace("eval_all", "eval_id")][3])


def wilson(k, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def stats(e):
    n = len(e)
    return {"n": n, "sr": float(e.success.mean()), "sr_ci": wilson(int(e.success.sum()), n),
            "coll": float(e.collision.mean()), "coll_ci": wilson(int(e.collision.sum()), n),
            "timeout": float(e.timeout.mean()), "att": att_own_successes(e)}


def main():
    res = {"rules": {}, "learners": {}, "idm_reference": {}}
    for col, (lay, sp, src, rows) in COLS.items():
        for name, rule in RULES.items():
            p = os.path.join(R, "E5", rule, lay, sp, "episodes.csv")
            if os.path.exists(p):
                res["rules"].setdefault(name, {})[col] = stats(pd.read_csv(p))
        for name, arm in rows.items():
            srs, atts, colls = [], [], []
            for d in sorted(glob.glob(os.path.join(R, src, arm, "seed_*", f"{sp}_trained"))):
                p = os.path.join(d, "episodes.csv")
                if not os.path.exists(p):
                    continue
                e = pd.read_csv(p)
                srs.append(e.success.mean()); colls.append(e.collision.mean()); atts.append(att_own_successes(e))
            if srs:
                res["learners"].setdefault(name, {})[col] = {
                    "seeds": len(srs), "sr": float(np.mean(srs)), "sr_sd": float(np.std(srs, ddof=1)) if len(srs) > 1 else 0.0,
                    "coll": float(np.mean(colls)), "att": float(np.nanmean(atts)), "source": f"results/{src}/{arm}"}
    # existing IDM runs (reproduction check)
    for col, p in {"SC eval_id": f"{SB}/P2/F/idm/seed_0/eval_id_trained/episodes.csv",
                   "SC eval_all": f"{SB}/P2/F/idm/seed_0/eval_all_trained/episodes.csv",
                   "SCH eval_id": f"{R}/IDM_SCH/seed_0/eval_id_trained/episodes.csv"}.items():
        if os.path.exists(p):
            res["idm_reference"][col] = stats(pd.read_csv(p))
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "e5_table.json"), "w"), indent=1, default=float)

    md = []
    cols = list(COLS)
    md.append("| Approach | " + " | ".join(cols) + " |")
    md.append("|---|" + "---:|" * len(cols))
    for name in RULES:
        cells = []
        for c in cols:
            x = res["rules"].get(name, {}).get(c)
            cells.append("–" if x is None else
                         f"{100*x['sr']:.1f} [{100*x['sr_ci'][0]:.0f}, {100*x['sr_ci'][1]:.0f}] (n={x['n']})")
        md.append(f"| {name} | " + " | ".join(cells) + " |")
    for name in sorted(res["learners"], key=lambda r: list(res["learners"]).index(r)):
        cells = []
        for c in cols:
            x = res["learners"][name].get(c)
            cells.append("–" if x is None else f"{100*x['sr']:.1f} ± {100*x['sr_sd']:.1f} ({x['seeds']} s)")
        md.append(f"| {name} | " + " | ".join(cells) + " |")
    md.append("")
    md.append("| Rule | column | SR % [Wilson 95%] | Coll. % [Wilson 95%] | Timeout % | ATT (s, own successes) | episodes |")
    md.append("|---|---|---:|---:|---:|---:|---:|")
    for name in RULES:
        for c in cols:
            x = res["rules"].get(name, {}).get(c)
            if x is None:
                continue
            md.append(f"| {name} | {c} | {100*x['sr']:.1f} [{100*x['sr_ci'][0]:.1f}, {100*x['sr_ci'][1]:.1f}] | "
                      f"{100*x['coll']:.1f} [{100*x['coll_ci'][0]:.1f}, {100*x['coll_ci'][1]:.1f}] | "
                      f"{100*x['timeout']:.1f} | {x['att']:.2f} | {x['n']} |")
    md.append("")
    md.append("| Learner | column | Coll. % | ATT (s) | seeds | source |")
    md.append("|---|---|---:|---:|---:|---|")
    for name, d in res["learners"].items():
        for c, x in d.items():
            md.append(f"| {name} | {c} | {100*x['coll']:.1f} | {x['att']:.2f} | {x['seeds']} | `{x['source']}` |")
    open(os.path.join(OUT, "e5_table.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(json.dumps(res["idm_reference"], indent=1, default=float))


if __name__ == "__main__":
    main()
